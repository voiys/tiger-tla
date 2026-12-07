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
const intern = @import("intern.zig");
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const eval = @import("eval.zig");
const packed_row = @import("packed_row.zig");
const jit_rt = @import("jit_rt.zig");
const jit_x64 = @import("jit_x64.zig");
const module_loader = @import("module_loader.zig");

const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

pub const invalid_pc: u32 = std.math.maxInt(u32);
pub const invalid_u16: u16 = std.math.maxInt(u16);

const max_code_per_unit: usize = 16384;
const max_compile_tasks: usize = 512;
const max_inline_depth: u8 = 32;
pub const max_vm_stack: usize = 512;
const max_unit_locals: usize = 192;
const max_vm_locals: usize = 1024;
const max_vm_calls: usize = 128;
const max_vm_thunks: usize = 64;
const max_rec_defs: usize = 256;
const rec_memo_size: usize = 8192;
const rec_memo_mask: usize = rec_memo_size - 1;
const rec_memo_arena_cap: u32 = 16_384;
const inv_memo_size: usize = 4096;
const inv_memo_mask: usize = inv_memo_size - 1;
const inv_memo_sites: usize = 128;
const max_ps_filters: usize = 64;
pub const max_vm_loops: usize = 32;
const max_vm_cps: usize = 64;
pub const max_vm_steps: u64 = 500_000_000;
pub const max_mask_vars: u32 = 64;
const max_inst_cache: u16 = 16;
const max_env_thunks: u16 = 32;
const const_fold_budget: u64 = 4096;

pub const Op = enum(u8) {
    load_const,
    load_def_cache,
    load_cur_var,
    load_nxt_var,
    load_cur_var_idx1,
    load_cur_var_idx2,
    load_cur_var_field,
    load_cur_var_idx1_field,
    load_cur_var_idx2_field,
    load_cur_slot,
    check_cur_fcn,
    bit_test_slot,
    in_cur_bitset,
    check_packed_type,
    check_packed_type_idx1,
    load_packed_const,
    load_schema_dom_idx1,
    load_local,
    store_local,
    clear_locals,
    jmp_if_cached,
    load_or_call_thunk,
    ret_thunk,
    pop,
    dup,
    eq,
    ne,
    eqv,
    lt,
    le,
    gt,
    ge,
    add,
    sub,
    mul,
    div_floor,
    mod_op,
    pow_op,
    neg,
    dot_dot,
    not_op,
    to_bool,
    check_set,
    jmp,
    jmp_false,
    jmp_true,
    jmp_false_keep,
    jmp_true_keep,
    imp_check,
    case_fail,
    in_set,
    not_in_set,
    in_domain,
    subseteq,
    set_enum_subseteq,
    set_cup,
    set_cap,
    set_diff,
    powerset,
    big_union,
    domain,
    seq_cat,
    fcn_single,
    fcn_combine,
    cross,
    fcn_set,
    call_builtin,
    fcn_apply,
    field_access,
    except_step,
    except_unwind,
    except_var_begin,
    except_var_step,
    except_var_slot,
    except_var_write,
    except_var_end,
    mk_tuple,
    mk_record,
    mk_rec_set,
    mk_set,
    quant_init,
    quant_init_bitset,
    pair_quant_init,
    quant_next,
    choose_init,
    choose_next,
    build_begin,
    iter_push,
    iter_push_bitset,
    pair_iter_push,
    iter_next,
    build_push_filter,
    build_push_val,
    build_push_kv,
    build_end,
    choice_disj,
    choice_iter_init,
    choice_iter_bitset,
    choice_powerset_init,
    guard_check,
    assign_nxt,
    assign_nxt_set_add,
    assign_nxt_in,
    unchanged_var,
    unchanged_mask,
    emit_action,
    fallback_ast,
    assert_true,
    check_in_set,
    seq_iter_push,
    select_idx_next,
    sort_begin,
    sort_step,
    eval_enabled,
    call_def,
    ret_def,
    ret_val,
    ret_bool,
};

pub const Inst = packed struct(u64) {
    op: Op,
    flags: u8 = 0,
    a: u16 = 0,
    b: u16 = 0,
    c: u16 = 0,
};

comptime {
    assert(@sizeOf(Inst) == 8);
    assert(@typeInfo(Op).@"enum".fields.len <= 255);
}

pub const ClauseKind = enum(u8) {
    general,
    forall_fcn1,
    forall_fcn2,
    forall_pair,
    fcn_set1,
    fcn_set2,
    subset_univ,
    forall_set_grow,
};

pub const CompiledInvClause = struct {
    kind: ClauseKind = .general,
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    single_entry: u32 = invalid_pc,
    single_len: u32 = 0,
    read_cur_mask: u64 = 0,
    other_read_mask: u64 = 0,
    target_mask: u64 = 0,
    target_mask2: u64 = 0,
    target_var: u16 = invalid_u16,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    dom1: ValueId = none,
    dom2: ValueId = none,
    range_set: ValueId = none,
    range_cache_idx: u16 = invalid_u16,
    value_only: bool = false,
};

pub const CompiledPred = struct {
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    source_node: NodeId = invalid,
    read_cur_mask: u64 = 0,
    read_nxt_mask: u64 = 0,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    all_covered: bool = false,
    clause_start: u32 = 0,
    clause_len: u16 = 0,
};

pub const DispatchOp = enum(u8) { none, eq, ne, elem_in_var, head_field_eq };

pub const CompiledAction = struct {
    action_id: u32 = 0,
    guard_entry: u32 = invalid_pc,
    guard_len: u32 = 0,
    fast_body_entry: u32 = invalid_pc,
    fast_body_len: u32 = 0,
    read_cur_mask: u64 = 0,
    read_nxt_mask: u64 = 0,
    write_mask: u64 = 0,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    /// Optional exact sound dispatch filter on `cur[index_var]` / `[index_key]` / `[index_key2]`.
    index_var: u16 = invalid_u16,
    index_op: DispatchOp = .none,
    index_key: ValueId = none,
    index_key2: ValueId = none,
    index_val: ValueId = none,
    index_head_field: StrId = invalid,
    index_head_val: ValueId = none,
};

pub const PowersetProj = enum(u8) { none, tuple_idx, rec_field };

pub const PowersetFilter = struct {
    proj: PowersetProj = .none,
    tuple_idx: u16 = 0,
    field_name: StrId = invalid,
    univ_len: u8 = 0,
    univ_elems: [12]ValueId = .{none} ** 12,
    accept_bits: [64]u64 = .{0} ** 64,

    inline fn accepts(self: *const PowersetFilter, mask: u16) bool {
        assert(self.univ_len <= 12);
        assert(mask < 4096);
        const w: usize = mask >> 6;
        const b: u6 = @intCast(mask & 63);
        return (self.accept_bits[w] & (@as(u64, 1) << b)) != 0;
    }
};

pub const DefKind = enum(u8) { def, rec_fcn, enabled_act };

pub const CompiledDef = struct {
    kind: DefKind = .def,
    def_id: DefId = invalid,
    scope: u32 = invalid,
    node: NodeId = invalid,
    env: u32 = invalid,
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    arity: u8 = 0,
    num_locals: u16 = 0,
    read_cur_mask: u64 = 0,
    is_pure: bool = false,
    is_recursive: bool = false,
    rec_fcn_name: StrId = invalid,
    param_names: [4]StrId = .{invalid} ** 4,
};

pub const DeadRange = struct {
    start: u32,
    end: u32,
};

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
    range_var_masks: [packed_row.max_range_caches]u64 = .{0} ** packed_row.max_range_caches,
    rec_defs: []const CompiledDef = &.{},
    ps_filters: []const PowersetFilter = &.{},
    dead_ranges: []const DeadRange = &.{},
    var_read_inv_mask: [64]u64 = .{0} ** 64,
    var_subset_univ: [max_mask_vars]ValueId = .{none} ** max_mask_vars,
    inv_always_check_mask: u64 = 0,
    parallel_safe: bool = false,
    jit: jit_x64.NativeJit = .empty,

    pub const empty: CompiledModel = .{};

    pub fn deinit(self: *CompiledModel, gpa: std.mem.Allocator) void {
        assert(self.code.len == self.spans.len);
        assert(self.var_read_inv_mask.len == 64);
        if (self.code.len > 0) gpa.free(self.code);
        if (self.spans.len > 0) gpa.free(self.spans);
        if (self.consts.len > 0) gpa.free(self.consts);
        if (self.def_keys.len > 0) gpa.free(self.def_keys);
        if (self.field_names.len > 0) gpa.free(self.field_names);
        if (self.invariants.len > 0) gpa.free(self.invariants);
        if (self.constraints.len > 0) gpa.free(self.constraints);
        if (self.action_constraints.len > 0) gpa.free(self.action_constraints);
        if (self.implied_actions.len > 0) gpa.free(self.implied_actions);
        if (self.actions.len > 0) gpa.free(self.actions);
        if (self.inv_clauses.len > 0) gpa.free(self.inv_clauses);
        if (self.range_sets.len > 0) gpa.free(self.range_sets);
        if (self.rec_defs.len > 0) gpa.free(self.rec_defs);
        if (self.ps_filters.len > 0) gpa.free(self.ps_filters);
        if (self.dead_ranges.len > 0) gpa.free(self.dead_ranges);
        self.jit.deinit(gpa);
        self.* = .empty;
    }

    pub fn build(gpa: std.mem.Allocator, env: *ModelEnv) error{OutOfMemory}!CompiledModel {
        assert(env.frozen);
        assert(env.pool.consistent());
        var c = Compiler.init(gpa, env);
        defer c.deinit();
        var res = try c.compile_model();
        errdefer res.deinit(gpa);
        res.jit = try jit_x64.NativeJit.build_model(gpa, &res, &env.pool);
        return res;
    }
};

/// Metadata for a specialized bitset loop. When `mask_off != invalid_u16`,
/// `bitset_masks[mask_off..][0..cnt]` holds a sound static bitmask of universe
/// elements that can satisfy leading constant field-equality guards.
pub const BitsetLoopDesc = struct {
    vi: u16,
    mask_off: u16 = invalid_u16,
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

/// Schema-specialized bytecode for packed-row BFS action and predicate execution.
pub const PackedCode = struct {
    code: []Inst = &.{},
    spans: []NodeId = &.{},
    action_entries: []u32 = &.{},
    rec_entries: []u32 = &.{},
    inv_entries: []u32 = &.{},
    con_entries: []u32 = &.{},
    acon_entries: []u32 = &.{},
    imp_entries: []u32 = &.{},
    clause_entries: []u32 = &.{},
    clause_single_entries: []u32 = &.{},
    clause_type_check: []u16 = &.{},
    clause_slot_masks: []packed_row.SlotMask = &.{},
    inv_slot_masks: []packed_row.SlotMask = &.{},
    con_slot_masks: []packed_row.SlotMask = &.{},
    bitset_descs: []BitsetLoopDesc = &.{},
    bitset_masks: []packed_row.LeafId = &.{},
    type_checks: []PackedTypeCheck = &.{},
    type_slots: []PackedTypeSlot = &.{},
    type_sets: []ValueId = &.{},
    type_var_masks: [packed_row.max_range_caches]u64 = .{0} ** packed_row.max_range_caches,
    extra_consts: []ValueId = &.{},
    jit: jit_x64.NativeJit = .empty,

    pub const empty: PackedCode = .{};

    pub fn deinit(self: *PackedCode, gpa: std.mem.Allocator) void {
        assert(self.code.len <= std.math.maxInt(u32) and self.spans.len <= std.math.maxInt(u32));
        assert(self.type_sets.len <= packed_row.max_range_caches);
        if (self.code.len > 0) gpa.free(self.code);
        if (self.spans.len > 0) gpa.free(self.spans);
        if (self.action_entries.len > 0) gpa.free(self.action_entries);
        if (self.rec_entries.len > 0) gpa.free(self.rec_entries);
        if (self.inv_entries.len > 0) gpa.free(self.inv_entries);
        if (self.con_entries.len > 0) gpa.free(self.con_entries);
        if (self.acon_entries.len > 0) gpa.free(self.acon_entries);
        if (self.imp_entries.len > 0) gpa.free(self.imp_entries);
        if (self.clause_entries.len > 0) gpa.free(self.clause_entries);
        if (self.clause_single_entries.len > 0) gpa.free(self.clause_single_entries);
        if (self.clause_type_check.len > 0) gpa.free(self.clause_type_check);
        if (self.clause_slot_masks.len > 0) gpa.free(self.clause_slot_masks);
        if (self.inv_slot_masks.len > 0) gpa.free(self.inv_slot_masks);
        if (self.con_slot_masks.len > 0) gpa.free(self.con_slot_masks);
        if (self.bitset_descs.len > 0) gpa.free(self.bitset_descs);
        if (self.bitset_masks.len > 0) gpa.free(self.bitset_masks);
        if (self.type_checks.len > 0) gpa.free(self.type_checks);
        if (self.type_slots.len > 0) gpa.free(self.type_slots);
        if (self.type_sets.len > 0) gpa.free(self.type_sets);
        if (self.extra_consts.len > 0) gpa.free(self.extra_consts);
        self.jit.deinit(gpa);
        self.* = .empty;
    }

    const BuildOut = struct {
        gpa: std.mem.Allocator,
        def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
        code: std.ArrayList(Inst) = .empty,
        spans: std.ArrayList(NodeId) = .empty,
        descs: std.ArrayList(BitsetLoopDesc) = .empty,
        masks: std.ArrayList(packed_row.LeafId) = .empty,
        type_checks: std.ArrayList(PackedTypeCheck) = .empty,
        type_slots: std.ArrayList(PackedTypeSlot) = .empty,
        type_sets: std.ArrayList(ValueId) = .empty,
        type_var_masks: [packed_row.max_range_caches]u64 = .{0} ** packed_row.max_range_caches,
        extra_consts: std.ArrayList(ValueId) = .empty,

        fn deinit(self: *BuildOut) void {
            assert(self.code.items.len <= std.math.maxInt(u32));
            assert(self.type_sets.items.len <= packed_row.max_range_caches);
            self.code.deinit(self.gpa);
            self.spans.deinit(self.gpa);
            self.descs.deinit(self.gpa);
            self.masks.deinit(self.gpa);
            self.type_checks.deinit(self.gpa);
            self.type_slots.deinit(self.gpa);
            self.type_sets.deinit(self.gpa);
            self.extra_consts.deinit(self.gpa);
        }

        fn intern_extra_const(self: *BuildOut, val: ValueId) error{OutOfMemory}!?u16 {
            assert(val != none and !ValuePool.is_scratch(val));
            assert(self.extra_consts.items.len <= std.math.maxInt(u16));
            for (self.extra_consts.items, 0..) |v, idx| {
                if (v == val) return @intCast(idx);
            }
            if (self.extra_consts.items.len >= std.math.maxInt(u16)) return null;
            const idx: u16 = @intCast(self.extra_consts.items.len);
            try self.extra_consts.append(self.gpa, val);
            return idx;
        }

        fn intern_type_set(self: *BuildOut, set_vid: ValueId, vi: u16) error{OutOfMemory}!?u16 {
            assert(set_vid != none and !ValuePool.is_scratch(set_vid));
            assert(vi < packed_row.max_vars);
            const vbit = @as(u64, 1) << @intCast(vi);
            for (self.type_sets.items, 0..) |existing, idx| {
                if (existing == set_vid) {
                    self.type_var_masks[idx] |= vbit;
                    return @intCast(idx);
                }
            }
            if (self.type_sets.items.len >= packed_row.max_range_caches) return null;
            const idx: u16 = @intCast(self.type_sets.items.len);
            try self.type_sets.append(self.gpa, set_vid);
            self.type_var_masks[idx] = vbit;
            return idx;
        }
    };

    pub fn build(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
    ) error{OutOfMemory}!PackedCode {
        assert(schema.active);
        assert(model.code.len == model.spans.len);
        var out: BuildOut = .{ .gpa = gpa, .def_cache = def_cache };
        errdefer out.deinit();
        var res: PackedCode = .empty;
        errdefer res.deinit(gpa);
        res.action_entries = try build_action_entries(model, schema, pool, &out);
        const rec_info = try build_rec_entries_ext(model, schema, pool, &out);
        defer gpa.free(rec_info.lens);
        res.rec_entries = rec_info.entries;
        const inv_info = try build_pred_entries_ext(model, schema, pool, model.invariants, &out);
        defer gpa.free(inv_info.lens);
        res.inv_entries = inv_info.entries;
        const con_info = try build_pred_entries_ext(model, schema, pool, model.constraints, &out);
        defer gpa.free(con_info.lens);
        res.con_entries = con_info.entries;
        res.acon_entries = try build_pred_entries(
            model,
            schema,
            pool,
            model.action_constraints,
            &out,
        );
        res.imp_entries = try build_pred_entries(
            model,
            schema,
            pool,
            model.implied_actions,
            &out,
        );
        try build_clause_entries(model, schema, pool, &out, &res, rec_info.lens);
        try attach_pred_slot_masks(
            gpa,
            model,
            schema,
            &out,
            &res,
            rec_info.lens,
            inv_info.lens,
            con_info.lens,
        );
        if (out.code.items.len == 0) {
            res.deinit(gpa);
            out.deinit();
            return .empty;
        }
        res.code = try out.code.toOwnedSlice(gpa);
        res.spans = try out.spans.toOwnedSlice(gpa);
        res.bitset_descs = try out.descs.toOwnedSlice(gpa);
        res.bitset_masks = try out.masks.toOwnedSlice(gpa);
        res.type_checks = try out.type_checks.toOwnedSlice(gpa);
        res.type_slots = try out.type_slots.toOwnedSlice(gpa);
        res.type_sets = try out.type_sets.toOwnedSlice(gpa);
        res.type_var_masks = out.type_var_masks;
        res.extra_consts = try out.extra_consts.toOwnedSlice(gpa);
        res.jit = try jit_x64.NativeJit.build_packed(gpa, model, pool, &res, schema);
        return res;
    }

    fn build_action_entries(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        out: *BuildOut,
    ) error{OutOfMemory}![]u32 {
        assert(schema.active and out.code.items.len == out.spans.items.len);
        if (model.actions.len == 0) return &.{};
        const entries = try out.gpa.alloc(u32, model.actions.len);
        errdefer out.gpa.free(entries);
        @memset(entries, invalid_pc);
        for (model.actions, 0..) |ca, ai| {
            if (ca.fast_body_entry == invalid_pc or ca.fast_body_len == 0) continue;
            entries[ai] = try specialize_unit(
                model,
                schema,
                pool,
                ca.fast_body_entry,
                ca.fast_body_len,
                out,
            );
        }
        return entries;
    }

    const UnitEntries = struct { entries: []u32, lens: []u32 };

    fn build_pred_entries_ext(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        preds: []const CompiledPred,
        out: *BuildOut,
    ) error{OutOfMemory}!UnitEntries {
        assert(schema.active and out.code.items.len == out.spans.items.len);
        if (preds.len == 0) return .{ .entries = &.{}, .lens = &.{} };
        const entries = try out.gpa.alloc(u32, preds.len);
        errdefer out.gpa.free(entries);
        const lens = try out.gpa.alloc(u32, preds.len);
        errdefer out.gpa.free(lens);
        @memset(entries, invalid_pc);
        @memset(lens, 0);
        for (preds, 0..) |cp, pi| {
            if (cp.entry == invalid_pc or cp.code_len == 0) continue;
            const pe = try specialize_unit(model, schema, pool, cp.entry, cp.code_len, out);
            entries[pi] = pe;
            lens[pi] = @as(u32, @intCast(out.code.items.len)) - pe;
        }
        return .{ .entries = entries, .lens = lens };
    }

    fn build_pred_entries(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        preds: []const CompiledPred,
        out: *BuildOut,
    ) error{OutOfMemory}![]u32 {
        assert(schema.active);
        assert(out.code.items.len == out.spans.items.len);
        const info = try build_pred_entries_ext(model, schema, pool, preds, out);
        if (info.lens.len > 0) out.gpa.free(info.lens);
        return info.entries;
    }

    fn try_lift_forall_type_check(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        cl: CompiledInvClause,
        single_slice: []const Inst,
        out: *BuildOut,
    ) error{OutOfMemory}!?u16 {
        assert(schema.active);
        assert(cl.kind == .forall_fcn1);
        if (cl.other_read_mask != 0 or @popCount(cl.target_mask) != 1) return null;
        if (cl.target_var >= schema.n_vars or cl.dom1 == none) return null;
        if (single_slice.len != 3 or single_slice[0].op != .load_local or
            single_slice[0].a != 0 or single_slice[1].op != .check_packed_type_idx1 or
            single_slice[1].flags != 0 or single_slice[2].op != .ret_bool) return null;
        const root_idx = schema.var_roots[cl.target_var];
        const nd = schema.nodes[root_idx];
        if (nd.kind == .leaf or nd.kind == .bitset_set or !nd.uniform or nd.len == 0) return null;
        if (!try schema_dom_exact_eq(pool, schema, root_idx, cl.dom1)) return null;
        const tc = out.type_checks.items[single_slice[1].a];
        if (tc.var_idx != cl.target_var or tc.child_stride == 0) return null;
        const total = @as(usize, nd.len) * tc.slot_len;
        if (total == 0 or total > packed_row.max_flat_slots) return null;
        if (out.type_checks.items.len >= std.math.maxInt(u16)) return null;
        const sbase: u32 = @intCast(out.type_slots.items.len);
        try out.type_slots.ensureUnusedCapacity(out.gpa, total);
        const tmpl_start: usize = tc.slot_start;
        var k: u16 = 0;
        while (k < nd.len) : (k += 1) {
            const off: u16 = k * tc.child_stride;
            for (0..tc.slot_len) |j| {
                const ts = out.type_slots.items[tmpl_start + j];
                out.type_slots.appendAssumeCapacity(.{
                    .rel_slot = off + ts.rel_slot,
                    .set_idx = ts.set_idx,
                });
            }
        }
        const id: u16 = @intCast(out.type_checks.items.len);
        try out.type_checks.append(out.gpa, .{
            .var_idx = cl.target_var,
            .slot_start = sbase,
            .slot_len = @intCast(total),
        });
        return id;
    }

    fn build_clause_entries(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        out: *BuildOut,
        res: *PackedCode,
        rec_lens: []const u32,
    ) error{OutOfMemory}!void {
        assert(schema.active and out.code.items.len == out.spans.items.len);
        const n = model.inv_clauses.len;
        if (n == 0) return;
        res.clause_entries = try out.gpa.alloc(u32, n);
        @memset(res.clause_entries, invalid_pc);
        res.clause_single_entries = try out.gpa.alloc(u32, n);
        @memset(res.clause_single_entries, invalid_pc);
        res.clause_type_check = try out.gpa.alloc(u16, n);
        @memset(res.clause_type_check, invalid_u16);
        res.clause_slot_masks = try out.gpa.alloc(packed_row.SlotMask, n);
        for (model.inv_clauses, 0..) |cl, ci| {
            var pe: u32 = invalid_pc;
            var plen: u32 = 0;
            if (cl.entry != invalid_pc and cl.code_len > 0) {
                pe = try specialize_unit(model, schema, pool, cl.entry, cl.code_len, out);
                plen = @as(u32, @intCast(out.code.items.len)) - pe;
                res.clause_entries[ci] = pe;
                const slice = out.code.items[pe..][0..plen];
                if (slice.len == 2 and slice[0].op == .check_packed_type and
                    slice[0].flags == 0 and slice[1].op == .ret_bool)
                {
                    res.clause_type_check[ci] = slice[0].a;
                }
            }
            if (cl.single_entry != invalid_pc and cl.single_len > 0) {
                const se = try specialize_unit(
                    model,
                    schema,
                    pool,
                    cl.single_entry,
                    cl.single_len,
                    out,
                );
                res.clause_single_entries[ci] = se;
                if (cl.kind == .forall_fcn1 and res.clause_type_check[ci] == invalid_u16) {
                    const s_sl = out.code.items[se..];
                    if (try try_lift_forall_type_check(schema, pool, cl, s_sl, out)) |tc| {
                        res.clause_type_check[ci] = tc;
                    }
                }
            }
            res.clause_slot_masks[ci] = compute_unit_slot_mask(
                model,
                schema,
                out,
                res.rec_entries,
                rec_lens,
                pe,
                plen,
                cl.read_cur_mask,
            );
        }
    }

    fn add_field_depth2_slots(
        schema: *const packed_row.PackedSchema,
        node1: u16,
        base1: usize,
        fname: StrId,
        m: *packed_row.SlotMask,
    ) bool {
        assert(schema.active and node1 < schema.nodes.len);
        const nd1 = schema.nodes[node1];
        if (nd1.kind == .leaf or nd1.kind == .bitset_set) return false;
        var k2: u16 = 0;
        while (k2 < nd1.len) : (k2 += 1) {
            const s2 = schema.child_at(node1, k2);
            const nd2 = schema.nodes[s2.child_node];
            if (nd2.kind != .fixed_record) return false;
            const d3 = schema.lookup_field(s2.child_node, fname) orelse return false;
            const s3 = schema.child_at(s2.child_node, d3);
            packed_row.slot_mask_add_range(
                m,
                base1 + s2.rel_slot + s3.rel_slot,
                schema.nodes[s3.child_node].slot_count,
            );
        }
        return true;
    }

    fn add_var_field_slots(
        schema: *const packed_row.PackedSchema,
        model: *const CompiledModel,
        vi: u16,
        fi: u16,
        depth: u8,
        m: *packed_row.SlotMask,
    ) void {
        assert(schema.active and depth <= 2);
        assert(m.len == 4);
        if (vi >= schema.n_vars or fi >= model.field_names.len) return;
        const fname = model.field_names[fi];
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        if (depth == 0) {
            if (schema.nodes[root].kind == .fixed_record) {
                if (schema.lookup_field(root, fname)) |d1| {
                    const s1 = schema.child_at(root, d1);
                    packed_row.slot_mask_add_range(
                        m,
                        start + s1.rel_slot,
                        schema.nodes[s1.child_node].slot_count,
                    );
                    return;
                }
            }
            packed_row.slot_mask_add_range(m, start, cnt);
            return;
        }
        const nd0 = schema.nodes[root];
        if (nd0.kind == .leaf or nd0.kind == .bitset_set) {
            packed_row.slot_mask_add_range(m, start, cnt);
            return;
        }
        var ok_all = true;
        var k1: u16 = 0;
        while (k1 < nd0.len) : (k1 += 1) {
            const s1 = schema.child_at(root, k1);
            if (depth == 1) {
                const nd1 = schema.nodes[s1.child_node];
                if (nd1.kind == .fixed_record) {
                    if (schema.lookup_field(s1.child_node, fname)) |d2| {
                        const s2 = schema.child_at(s1.child_node, d2);
                        packed_row.slot_mask_add_range(
                            m,
                            start + s1.rel_slot + s2.rel_slot,
                            schema.nodes[s2.child_node].slot_count,
                        );
                        continue;
                    }
                }
                ok_all = false;
                break;
            }
            if (!add_field_depth2_slots(schema, s1.child_node, start + s1.rel_slot, fname, m)) {
                ok_all = false;
                break;
            }
        }
        if (!ok_all) packed_row.slot_mask_add_range(m, start, cnt);
    }

    const SlotFrame = struct { s: u32, n: u32 };

    fn add_var_slots(
        schema: *const packed_row.PackedSchema,
        vi: u16,
        m: *packed_row.SlotMask,
    ) bool {
        assert(schema.active);
        assert(schema.n_vars <= packed_row.max_vars);
        if (vi >= schema.n_vars) return false;
        packed_row.slot_mask_add_range(m, schema.var_slot_start[vi], schema.var_slot_count[vi]);
        return true;
    }

    fn step_slot_mask_inst(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        out: *const BuildOut,
        rec_entries: []const u32,
        rec_lens: []const u32,
        inst: Inst,
        m: *packed_row.SlotMask,
        stk: *[16]SlotFrame,
        sp: *usize,
        visited: *u64,
    ) bool {
        assert(schema.active and sp.* <= stk.len);
        assert(rec_entries.len == rec_lens.len);
        switch (inst.op) {
            .load_cur_slot => packed_row.slot_mask_set(m, inst.a),
            .bit_test_slot => if (inst.b != invalid_u16) packed_row.slot_mask_set(m, inst.a),
            .load_cur_var_field, .load_cur_var_idx1_field, .load_cur_var_idx2_field => {
                if (inst.flags != 0) return false;
                const d: u8 = if (inst.op == .load_cur_var_field)
                    0
                else if (inst.op == .load_cur_var_idx1_field) 1 else 2;
                add_var_field_slots(schema, model, inst.a, inst.b, d, m);
            },
            .load_cur_var, .load_cur_var_idx1 => {
                if (inst.flags != 0 or !add_var_slots(schema, inst.a, m)) return false;
            },
            .load_cur_var_idx2 => {
                if ((inst.flags & 1) != 0 or !add_var_slots(schema, inst.a, m)) return false;
            },
            .in_cur_bitset, .check_cur_fcn => if (!add_var_slots(schema, inst.a, m)) return false,
            .check_packed_type => {
                if (inst.flags != 0 or inst.a >= out.type_checks.items.len) return false;
                const tc = out.type_checks.items[inst.a];
                const base = schema.var_slot_start[tc.var_idx];
                for (out.type_slots.items[tc.slot_start..][0..tc.slot_len]) |ts| {
                    packed_row.slot_mask_set(m, base + ts.rel_slot);
                }
            },
            .check_packed_type_idx1 => {
                if (inst.flags != 0 or inst.a >= out.type_checks.items.len) return false;
                return add_var_slots(schema, out.type_checks.items[inst.a].var_idx, m);
            },
            .choice_iter_bitset => {
                if (inst.b >= out.descs.items.len) return false;
                return add_var_slots(schema, out.descs.items[inst.b].vi, m);
            },
            .quant_init_bitset, .iter_push_bitset => {
                if (inst.c >= out.descs.items.len) return false;
                return add_var_slots(schema, out.descs.items[inst.c].vi, m);
            },
            .call_def => {
                if (inst.flags != 0 or inst.a >= rec_entries.len) return false;
                const re = rec_entries[inst.a];
                const rl = rec_lens[inst.a];
                if (re == invalid_pc or rl == 0 or sp.* >= stk.len) return false;
                if (inst.a < 64) {
                    const bit = @as(u64, 1) << @intCast(inst.a);
                    if ((visited.* & bit) != 0) return true;
                    visited.* |= bit;
                }
                stk[sp.*] = .{ .s = re, .n = rl };
                sp.* += 1;
            },
            .load_nxt_var, .eval_enabled, .fallback_ast => return false,
            else => {},
        }
        return true;
    }

    fn compute_unit_slot_mask(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        out: *const BuildOut,
        rec_entries: []const u32,
        rec_lens: []const u32,
        entry: u32,
        len: u32,
        fallback_vars: u64,
    ) packed_row.SlotMask {
        assert(schema.active);
        assert(rec_entries.len == rec_lens.len);
        const fb = packed_row.slot_mask_from_var_mask(schema, fallback_vars);
        if (entry == invalid_pc or len == 0) return fb;
        var stk: [16]SlotFrame = undefined;
        var sp: usize = 1;
        stk[0] = .{ .s = entry, .n = len };
        var visited: u64 = 0;
        var m = packed_row.slot_mask_empty;
        while (sp > 0) {
            sp -= 1;
            const fr = stk[sp];
            for (out.code.items[fr.s..][0..fr.n]) |inst| {
                if (!step_slot_mask_inst(
                    model,
                    schema,
                    out,
                    rec_entries,
                    rec_lens,
                    inst,
                    &m,
                    &stk,
                    &sp,
                    &visited,
                )) return fb;
            }
        }
        return m;
    }

    fn attach_pred_slot_masks(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        out: *const BuildOut,
        res: *PackedCode,
        rec_lens: []const u32,
        inv_lens: []const u32,
        con_lens: []const u32,
    ) error{OutOfMemory}!void {
        assert(schema.active);
        assert(res.rec_entries.len == rec_lens.len);
        res.inv_slot_masks = try build_pred_slot_masks(
            gpa,
            model,
            schema,
            out,
            res.rec_entries,
            rec_lens,
            model.invariants,
            res.inv_entries,
            inv_lens,
        );
        res.con_slot_masks = try build_pred_slot_masks(
            gpa,
            model,
            schema,
            out,
            res.rec_entries,
            rec_lens,
            model.constraints,
            res.con_entries,
            con_lens,
        );
    }

    fn build_pred_slot_masks(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        out: *const BuildOut,
        rec_entries: []const u32,
        rec_lens: []const u32,
        preds: []const CompiledPred,
        entries: []const u32,
        lens: []const u32,
    ) error{OutOfMemory}![]packed_row.SlotMask {
        assert(schema.active);
        assert(preds.len == entries.len and preds.len == lens.len);
        if (preds.len == 0) return &.{};
        const masks = try gpa.alloc(packed_row.SlotMask, preds.len);
        for (preds, 0..) |cp, pi| {
            masks[pi] = if (cp.masks_closed and cp.is_pure_total)
                compute_unit_slot_mask(
                    model,
                    schema,
                    out,
                    rec_entries,
                    rec_lens,
                    entries[pi],
                    lens[pi],
                    cp.read_cur_mask,
                )
            else
                packed_row.slot_mask_all;
        }
        return masks;
    }

    fn specialize_unit(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        entry: u32,
        body_len: u32,
        out: *BuildOut,
    ) error{OutOfMemory}!u32 {
        assert(entry + body_len <= model.code.len and body_len > 0);
        assert(out.code.items.len == out.spans.items.len);
        const out_entry: u32 = @intCast(out.code.items.len);
        try specialize_body(model, schema, pool, entry, body_len, out);
        if (schema.has_raw_slots and body_len <= 4096) {
            try attach_bitset_masks(
                out.gpa,
                model,
                schema,
                pool,
                out.code.items[out_entry..],
                &out.descs,
                &out.masks,
            );
        }
        return out_entry;
    }

    fn build_rec_entries_ext(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        out: *BuildOut,
    ) error{OutOfMemory}!UnitEntries {
        assert(schema.active and out.code.items.len == out.spans.items.len);
        if (model.rec_defs.len == 0) return .{ .entries = &.{}, .lens = &.{} };
        const rec_entries = try out.gpa.alloc(u32, model.rec_defs.len);
        errdefer out.gpa.free(rec_entries);
        const rec_lens = try out.gpa.alloc(u32, model.rec_defs.len);
        errdefer out.gpa.free(rec_lens);
        @memset(rec_entries, invalid_pc);
        @memset(rec_lens, 0);
        for (model.rec_defs, 0..) |rd, ri| {
            if (rd.entry == invalid_pc or rd.code_len == 0) continue;
            const pe = try specialize_unit(model, schema, pool, rd.entry, rd.code_len, out);
            rec_entries[ri] = pe;
            rec_lens[ri] = @as(u32, @intCast(out.code.items.len)) - pe;
        }
        return .{ .entries = rec_entries, .lens = rec_lens };
    }

    fn mark_jump_targets(body: []const Inst, is_target: []bool) void {
        assert(is_target.len == body.len + 1);
        assert(body.len > 0);
        for (body) |inst| {
            switch (inst.op) {
                .jmp,
                .jmp_false,
                .jmp_true,
                .jmp_false_keep,
                .jmp_true_keep,
                .imp_check,
                .choice_disj,
                .iter_next,
                => if (inst.a <= body.len) {
                    is_target[inst.a] = true;
                },
                .jmp_if_cached,
                .load_or_call_thunk,
                .except_step,
                .except_var_step,
                .quant_init,
                .quant_init_bitset,
                .pair_quant_init,
                .iter_push,
                .iter_push_bitset,
                .pair_iter_push,
                => if (inst.b <= body.len) {
                    is_target[inst.b] = true;
                },
                .choose_init => if ((inst.flags & 0x40) == 0 and inst.b <= body.len) {
                    is_target[inst.b] = true;
                },
                .except_var_begin => if (inst.flags == 1 and inst.b <= body.len) {
                    is_target[inst.b] = true;
                },
                .quant_next, .choose_next => {
                    if (inst.a <= body.len) is_target[inst.a] = true;
                    if (inst.b <= body.len) is_target[inst.b] = true;
                },
                else => {},
            }
        }
    }

    fn remap_jump_targets(out: []Inst, old_to_new: []const u16) void {
        assert(out.len > 0);
        assert(old_to_new.len > 0);
        for (out) |*inst| {
            switch (inst.op) {
                .jmp,
                .jmp_false,
                .jmp_true,
                .jmp_false_keep,
                .jmp_true_keep,
                .imp_check,
                .choice_disj,
                .iter_next,
                => inst.a = old_to_new[inst.a],
                .jmp_if_cached,
                .load_or_call_thunk,
                .except_step,
                .except_var_step,
                .quant_init,
                .quant_init_bitset,
                .pair_quant_init,
                .iter_push,
                .iter_push_bitset,
                .pair_iter_push,
                => inst.b = old_to_new[inst.b],
                .choose_init => if ((inst.flags & 0x40) == 0) {
                    inst.b = old_to_new[inst.b];
                },
                .except_var_begin => if (inst.flags == 1) {
                    inst.b = old_to_new[inst.b];
                },
                .quant_next, .choose_next => {
                    inst.a = old_to_new[inst.a];
                    inst.b = old_to_new[inst.b];
                },
                else => {},
            }
        }
    }

    const FoldMatch = struct { inst: Inst, consumed: usize };

    fn try_fold_bitset_const(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        is_target: []const bool,
        i: usize,
    ) ?FoldMatch {
        assert(i < body.len);
        assert(is_target.len == body.len + 1);
        const cur = body[i];
        if (cur.op == .load_const and i + 1 < body.len and !is_target[i + 1] and
            body[i + 1].op == .assign_nxt_set_add and (body[i + 1].flags & 1) == 0 and
            body[i + 1].a < schema.n_vars)
        {
            const vi = body[i + 1].a;
            const is_del = (body[i + 1].flags & 2) != 0;
            if (schema.bitset_univ_of_var(vi)) |univ| {
                const k = model.consts[cur.a];
                const b_opt = univ.lookup(pool, k) catch return null;
                if (b_opt) |bit| {
                    return .{
                        .inst = .{
                            .op = .assign_nxt_set_add,
                            .flags = body[i + 1].flags | 1,
                            .a = vi,
                            .b = bit,
                        },
                        .consumed = 2,
                    };
                } else if (is_del) {
                    return .{
                        .inst = .{ .op = .unchanged_var, .a = vi },
                        .consumed = 2,
                    };
                }
            }
        }
        if (cur.op != .load_const or i + 2 >= body.len or
            is_target[i + 1] or is_target[i + 2] or
            body[i + 1].op != .load_cur_var or body[i + 1].a >= schema.n_vars or
            (body[i + 2].op != .in_set and body[i + 2].op != .not_in_set)) return null;
        const vi = body[i + 1].a;
        const univ = schema.bitset_univ_of_var(vi) orelse return null;
        const neg: u8 = @intFromBool(body[i + 2].op == .not_in_set);
        const k = model.consts[cur.a];
        const bit_opt = univ.lookup(pool, k) catch return null;
        if (bit_opt) |bit| {
            return .{
                .inst = .{
                    .op = .bit_test_slot,
                    .flags = neg,
                    .a = schema.var_slot_start[vi] + (bit >> 5),
                    .b = bit & 31,
                },
                .consumed = 3,
            };
        }
        return .{
            .inst = .{
                .op = .bit_test_slot,
                .flags = neg,
                .a = schema.var_slot_start[vi],
                .b = invalid_u16,
            },
            .consumed = 3,
        };
    }

    fn try_fold_bitset(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        is_target: []const bool,
        i: usize,
    ) ?FoldMatch {
        assert(i < body.len);
        assert(is_target.len == body.len + 1);
        if (try_fold_bitset_const(model, schema, pool, body, is_target, i)) |m| return m;
        const cur = body[i];
        if (cur.op != .load_cur_var or cur.a >= schema.n_vars or
            i + 1 >= body.len or is_target[i + 1]) return null;
        const vi = cur.a;
        if (schema.bitset_univ_of_var(vi) == null) return null;
        const skip_chk = body[i + 1].op == .check_set and
            i + 2 < body.len and !is_target[i + 2];
        const nx_idx = if (skip_chk) i + 2 else i + 1;
        const cons: usize = if (skip_chk) 3 else 2;
        const nx = body[nx_idx];
        return switch (nx.op) {
            .in_set, .not_in_set => if (skip_chk) null else .{
                .inst = .{
                    .op = .in_cur_bitset,
                    .flags = @intFromBool(nx.op == .not_in_set),
                    .a = vi,
                },
                .consumed = 2,
            },
            .choice_iter_init => if ((nx.flags & domain_loop_flag) != 0) null else .{
                .inst = .{ .op = .choice_iter_bitset, .flags = nx.flags, .a = nx.a, .b = vi },
                .consumed = cons,
            },
            .quant_init => if ((nx.flags & domain_loop_flag) != 0) null else .{
                .inst = .{
                    .op = .quant_init_bitset,
                    .flags = nx.flags,
                    .a = nx.a,
                    .b = nx.b,
                    .c = vi,
                },
                .consumed = cons,
            },
            .iter_push => if ((nx.flags & domain_loop_flag) != 0) null else .{
                .inst = .{
                    .op = .iter_push_bitset,
                    .flags = nx.flags,
                    .a = nx.a,
                    .b = nx.b,
                    .c = vi,
                },
                .consumed = cons,
            },
            else => null,
        };
    }

    fn try_fold_ctor_write(
        schema: *const packed_row.PackedSchema,
        body: []const Inst,
        is_target: []const bool,
        i: usize,
    ) ?FoldMatch {
        assert(i < body.len);
        assert(is_target.len == body.len + 1);
        if (i + 1 >= body.len or is_target[i + 1]) return null;
        const cur = body[i];
        const nxt = body[i + 1];
        if (cur.op == .mk_record and cur.a >= 1 and cur.a <= 16) {
            if (nxt.op == .except_var_write and nxt.flags == 0 and nxt.a >= 1 and nxt.a <= 16) {
                return .{
                    .inst = .{
                        .op = .except_var_write,
                        .flags = 1,
                        .a = nxt.a,
                        .b = cur.b,
                        .c = cur.a,
                    },
                    .consumed = 2,
                };
            }
            if (nxt.op == .assign_nxt and nxt.flags == 0 and nxt.a < schema.n_vars) {
                const root = schema.nodes[schema.var_roots[nxt.a]];
                if (root.kind == .fixed_record and root.len == cur.a) {
                    return .{
                        .inst = .{
                            .op = .assign_nxt,
                            .flags = @intCast(cur.a),
                            .a = nxt.a,
                            .b = cur.b,
                        },
                        .consumed = 2,
                    };
                }
            }
        }
        if (cur.op == .mk_tuple and cur.a >= 1 and cur.a <= 16 and
            nxt.op == .except_var_write and nxt.flags == 0 and nxt.a >= 1 and nxt.a <= 16)
        {
            return .{
                .inst = .{
                    .op = .except_var_write,
                    .flags = 2,
                    .a = nxt.a,
                    .c = cur.a,
                },
                .consumed = 2,
            };
        }
        return null;
    }

    fn try_fold_load_or_except(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        is_target: []const bool,
        i: usize,
        cur_ev: u16,
    ) ?FoldMatch {
        assert(i < body.len);
        assert(is_target.len == body.len + 1);
        if (try_fold_ctor_write(schema, body, is_target, i)) |m| return m;
        if (schema.has_raw_slots) {
            if (try_fold_bitset(model, schema, pool, body, is_target, i)) |m| return m;
        }
        const cur = body[i];
        if (cur.op == .load_cur_var_idx2 and cur.a < schema.n_vars and
            i + 1 < body.len and !is_target[i + 1] and body[i + 1].op == .field_access)
        {
            return .{
                .inst = .{
                    .op = .load_cur_var_idx2_field,
                    .flags = cur.flags,
                    .a = cur.a,
                    .b = body[i + 1].a,
                },
                .consumed = 2,
            };
        }
        if (cur.op == .load_cur_var and cur.a < schema.n_vars) {
            if (schema.resolve_leaf_slot(pool, cur.a, none, none)) |slot| {
                return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 1 };
            }
        }
        if (cur.op == .load_cur_var_field and cur.flags == 0 and cur.a < schema.n_vars) {
            const fld = model.field_names[cur.b];
            if (schema.resolve_field_leaf_slot(pool, cur.a, none, fld)) |slot| {
                return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 1 };
            }
        }
        if (cur.op == .load_const) {
            const k1 = model.consts[cur.a];
            if (i + 2 < body.len and !is_target[i + 1] and !is_target[i + 2] and
                body[i + 1].op == .load_const and
                body[i + 2].op == .load_cur_var_idx2 and body[i + 2].flags == 0)
            {
                const k2 = model.consts[body[i + 1].a];
                if (schema.resolve_leaf_slot(pool, body[i + 2].a, k1, k2)) |slot| {
                    return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 3 };
                }
            }
            if (i + 1 < body.len and !is_target[i + 1]) {
                if (body[i + 1].op == .load_cur_var_idx1 and body[i + 1].flags == 0) {
                    if (schema.resolve_leaf_slot(pool, body[i + 1].a, k1, none)) |slot| {
                        return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 2 };
                    }
                } else if (body[i + 1].op == .load_cur_var_idx1_field and body[i + 1].flags == 0) {
                    const fld = model.field_names[body[i + 1].b];
                    if (schema.resolve_field_leaf_slot(pool, body[i + 1].a, k1, fld)) |slot| {
                        return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 2 };
                    }
                }
            }
            if (cur_ev != invalid_u16) {
                return try_fold_except(model, schema, pool, body, is_target, i, cur_ev, k1);
            }
        }
        return try_fold_unchanged(body, is_target, i);
    }

    fn try_fold_except(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *const ValuePool,
        body: []const Inst,
        is_target: []const bool,
        i: usize,
        cur_ev: u16,
        k1: ValueId,
    ) ?FoldMatch {
        assert(cur_ev < schema.n_vars);
        assert(i < body.len and body[i].op == .load_const);
        if (i + 3 < body.len and !is_target[i + 1] and !is_target[i + 2] and !is_target[i + 3] and
            body[i + 1].op == .except_var_step and body[i + 1].c == 0 and body[i + 1].flags == 0 and
            body[i + 2].op == .load_const and
            body[i + 3].op == .except_var_step and body[i + 3].c == 1 and body[i + 3].flags != 0)
        {
            const k2 = model.consts[body[i + 2].a];
            if (schema.resolve_leaf_slot(pool, cur_ev, k1, k2)) |flat| {
                const rel: u16 = flat - schema.var_slot_start[cur_ev];
                return .{
                    .inst = .{
                        .op = .except_var_slot,
                        .flags = body[i + 3].flags,
                        .a = body[i + 3].a,
                        .b = rel,
                        .c = 1,
                    },
                    .consumed = 4,
                };
            }
        }
        if (i + 1 < body.len and !is_target[i + 1] and
            body[i + 1].op == .except_var_step and body[i + 1].c == 0 and body[i + 1].flags != 0)
        {
            if (schema.resolve_leaf_slot(pool, cur_ev, k1, none)) |flat| {
                const rel: u16 = flat - schema.var_slot_start[cur_ev];
                return .{
                    .inst = .{
                        .op = .except_var_slot,
                        .flags = body[i + 1].flags,
                        .a = body[i + 1].a,
                        .b = rel,
                        .c = 0,
                    },
                    .consumed = 2,
                };
            }
        }
        return null;
    }

    fn try_fold_unchanged(body: []const Inst, is_target: []const bool, i: usize) ?FoldMatch {
        assert(i < body.len);
        assert(is_target.len == body.len + 1);
        if (body[i].op != .unchanged_var or body[i].a >= 32) return null;
        var mask: u32 = @as(u32, 1) << @intCast(body[i].a);
        var k: usize = i + 1;
        while (k < body.len and !is_target[k] and body[k].op == .unchanged_var and body[k].a < 32) {
            const bit: u32 = @as(u32, 1) << @intCast(body[k].a);
            if ((mask & bit) != 0) break;
            mask |= bit;
            k += 1;
        }
        const run_len = k - i;
        if (run_len < 2) return null;
        return .{
            .inst = .{
                .op = .unchanged_mask,
                .a = @truncate(mask),
                .b = @truncate(mask >> 16),
            },
            .consumed = run_len,
        };
    }

    fn try_emit_bitset_build(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        body: []const Inst,
        spans: []const NodeId,
        is_target: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out_code: *std.ArrayList(Inst),
        out_spans: *std.ArrayList(NodeId),
    ) error{OutOfMemory}!bool {
        assert(i < body.len);
        assert(is_target.len == body.len + 1);
        if (!schema.has_raw_slots or i + 3 >= body.len) return false;
        if (is_target[i + 1] or is_target[i + 2] or is_target[i + 3]) return false;
        if (body[i].op != .load_cur_var or body[i].a >= schema.n_vars) return false;
        if (schema.bitset_univ_of_var(body[i].a) == null) return false;
        if (body[i + 1].op != .check_set or body[i + 2].op != .build_begin or
            body[i + 3].op != .iter_push or (body[i + 3].flags & domain_loop_flag) != 0)
        {
            return false;
        }
        const vi = body[i].a;
        const nx = body[i + 3];
        for (0..4) |d| old_to_new[i + d] = new_rel;
        try out_code.append(gpa, body[i + 2]);
        try out_spans.append(gpa, spans[i + 2]);
        try out_code.append(gpa, .{
            .op = .iter_push_bitset,
            .flags = nx.flags,
            .a = nx.a,
            .b = nx.b,
            .c = vi,
        });
        try out_spans.append(gpa, spans[i + 3]);
        return true;
    }

    fn next_except_var(schema: *const packed_row.PackedSchema, cur_ev: u16, inst: Inst) u16 {
        assert(schema.active);
        assert(cur_ev == invalid_u16 or cur_ev < schema.n_vars);
        if (inst.op == .except_var_begin) {
            return if (inst.a < schema.n_vars and
                schema.nodes[schema.var_roots[inst.a]].kind != .leaf)
                inst.a
            else
                invalid_u16;
        }
        return switch (inst.op) {
            .except_var_end,
            .emit_action,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .choice_powerset_init,
            .fallback_ast,
            .ret_val,
            .ret_bool,
            => invalid_u16,
            else => cur_ev,
        };
    }

    fn is_false_exit(out: []const Inst, idx: usize, term_op: Op) bool {
        assert(idx < out.len);
        assert(term_op == .guard_check or term_op == .quant_next or term_op == .build_push_filter);
        const op = out[idx].op;
        if (op == term_op) return true;
        if (op != .jmp_false_keep) return false;
        var cur: usize = out[idx].a;
        var hops: u8 = 0;
        while (cur < out.len and hops < 16) : (hops += 1) {
            if (out[cur].op == term_op) return true;
            if (out[cur].op != .jmp_false_keep) return false;
            cur = out[cur].a;
        }
        return false;
    }

    const FieldEqGuard = struct { fi: u16, ci: u16, is_in_set: bool, stop: bool };

    fn match_field_eq_guard(
        out: []const Inst,
        p: usize,
        slot: u16,
        term_op: Op,
    ) ?FieldEqGuard {
        assert(p < out.len);
        assert(slot < max_unit_locals);
        if (p + 4 >= out.len or (out[p + 3].op != .eq and out[p + 3].op != .in_set)) return null;
        const is_in_set = out[p + 3].op == .in_set;
        var fi: u16 = 0;
        var ci: u16 = 0;
        if (out[p].op == .load_local and out[p].a == slot and
            out[p + 1].op == .field_access and out[p + 2].op == .load_const)
        {
            fi = out[p + 1].a;
            ci = out[p + 2].a;
        } else if (!is_in_set and out[p].op == .load_const and
            out[p + 1].op == .load_local and out[p + 1].a == slot and
            out[p + 2].op == .field_access)
        {
            ci = out[p].a;
            fi = out[p + 2].a;
        } else {
            return null;
        }
        if (!is_false_exit(out, p + 4, term_op)) return null;
        const stop = (out[p + 4].op != .guard_check and out[p + 4].op != .jmp_false_keep);
        return .{ .fi = fi, .ci = ci, .is_in_set = is_in_set, .stop = stop };
    }

    fn refine_mask_field_eq(
        pool: *ValuePool,
        univ: *const packed_row.BitsetUniv,
        fld: StrId,
        cval: ValueId,
        is_in_set: bool,
        mask: []packed_row.LeafId,
    ) bool {
        assert(mask.len > 0 and mask.len <= packed_row.max_bitset_words);
        assert(fld != invalid and cval != none);
        var next: [packed_row.max_bitset_words]packed_row.LeafId =
            .{0} ** packed_row.max_bitset_words;
        var cur_bit: u16 = 0;
        while (packed_row.BitsetUniv.next_set_bit(mask, cur_bit)) |b| {
            const fv = pool.record_field_fast(univ.elems[b], fld) orelse return false;
            const eq = if (is_in_set)
                (packed_row.fast_set_mem(pool, fv, cval) catch return false) orelse return false
            else
                pool.value_eq(fv, cval) catch return false;
            if (eq) next[b >> 5] |= @as(packed_row.LeafId, 1) << @intCast(b & 31);
            cur_bit = b + 1;
        }
        @memcpy(mask, next[0..mask.len]);
        return true;
    }

    fn build_bitset_mask(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        out: []const Inst,
        pc: usize,
        vi: u16,
        slot: u16,
        term_op: Op,
        out_masks: *std.ArrayList(packed_row.LeafId),
    ) error{OutOfMemory}!u16 {
        assert(pc < out.len and vi < schema.n_vars);
        assert(slot < max_unit_locals);
        const univ = schema.bitset_univ_of_var(vi).?;
        const cnt = schema.var_slot_count[vi];
        var mask: [packed_row.max_bitset_words]packed_row.LeafId =
            .{0} ** packed_row.max_bitset_words;
        for (0..univ.elems.len) |b| {
            mask[b >> 5] |= @as(packed_row.LeafId, 1) << @intCast(b & 31);
        }
        var refined = false;
        var p: usize = pc + 1;
        while (p < out.len) {
            const g = match_field_eq_guard(out, p, slot, term_op) orelse break;
            if (g.fi >= model.field_names.len or g.ci >= model.consts.len) break;
            if (!refine_mask_field_eq(
                pool,
                univ,
                model.field_names[g.fi],
                model.consts[g.ci],
                g.is_in_set,
                mask[0..cnt],
            )) break;
            refined = true;
            if (g.stop) break;
            p += 5;
        }
        if (!refined or out_masks.items.len + cnt >= invalid_u16) return invalid_u16;
        const off: u16 = @intCast(out_masks.items.len);
        try out_masks.appendSlice(gpa, mask[0..cnt]);
        return off;
    }

    fn attach_bitset_masks(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        out: []Inst,
        out_descs: *std.ArrayList(BitsetLoopDesc),
        out_masks: *std.ArrayList(packed_row.LeafId),
    ) error{OutOfMemory}!void {
        assert(out.len > 0);
        assert(schema.active);
        for (out, 0..) |*inst, pc| {
            var vi: u16 = 0;
            var slot: u16 = 0;
            var can_mask = false;
            var term_op: Op = .guard_check;
            switch (inst.op) {
                .choice_iter_bitset => {
                    vi = inst.b;
                    slot = inst.a;
                    can_mask = (inst.flags == 0);
                    term_op = .guard_check;
                },
                .quant_init_bitset => {
                    vi = inst.c;
                    slot = inst.a;
                    can_mask = (inst.flags == 0);
                    term_op = .quant_next;
                },
                .iter_push_bitset => {
                    vi = inst.c;
                    slot = inst.a;
                    can_mask = (inst.flags == 0);
                    term_op = .build_push_filter;
                },
                else => continue,
            }
            assert(out_descs.items.len < invalid_u16);
            const mask_off: u16 = if (can_mask)
                try build_bitset_mask(
                    gpa,
                    model,
                    schema,
                    pool,
                    out,
                    pc,
                    vi,
                    slot,
                    term_op,
                    out_masks,
                )
            else
                invalid_u16;
            const desc_idx: u16 = @intCast(out_descs.items.len);
            try out_descs.append(gpa, .{ .vi = vi, .mask_off = mask_off });
            if (inst.op == .choice_iter_bitset) {
                inst.b = desc_idx;
            } else {
                inst.c = desc_idx;
            }
        }
    }

    fn build_node_dom_val(
        pool: *ValuePool,
        schema: *const packed_row.PackedSchema,
        node_idx: u16,
    ) error{OutOfMemory}!?ValueId {
        assert(schema.active and node_idx < schema.nodes.len);
        assert(pool.empty_set != none);
        const nd = schema.nodes[node_idx];
        const saved_err = pool.err_msg.items.len;
        defer pool.restore_err_len(saved_err);
        return switch (nd.kind) {
            .fixed_tuple => pool.mk_interval(1, nd.len) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            },
            .fixed_fcn => switch (nd.dom_kind) {
                .int_range => pool.mk_interval(
                    nd.int_lo,
                    nd.int_lo + @as(i64, nd.len) - 1,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => null,
                },
                .perm_keys => pool.mk_set(
                    schema.dom_keys[nd.key_start..][0..nd.len],
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => null,
                },
                else => null,
            },
            .fixed_record => blk: {
                if (nd.len > 64) break :blk null;
                var ks: [64]ValueId = undefined;
                for (schema.field_names[nd.key_start..][0..nd.len], 0..) |fid, k| {
                    ks[k] = pool.mk_str(fid) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => break :blk null,
                    };
                }
                break :blk pool.mk_set(ks[0..nd.len]) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => null,
                };
            },
            else => null,
        };
    }

    fn schema_dom_exact_eq(
        pool: *ValuePool,
        schema: *const packed_row.PackedSchema,
        node_idx: u16,
        dom: ValueId,
    ) error{OutOfMemory}!bool {
        assert(schema.active and node_idx < schema.nodes.len);
        assert(dom != none);
        if (!pool.is_set(dom) or !pool.get(dom).fin) return false;
        const saved_err = pool.err_msg.items.len;
        defer pool.restore_err_len(saved_err);
        const nd_dom = (try build_node_dom_val(pool, schema, node_idx)) orelse return false;
        return pool.value_eq(nd_dom, dom) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => false,
        };
    }

    fn bitset_in_subset_univ(
        pool: *ValuePool,
        univ: *const packed_row.BitsetUniv,
        target_univ: ValueId,
    ) error{OutOfMemory}!bool {
        assert(univ.elems.len > 0 and target_univ != none);
        assert(pool.empty_set != none);
        if (univ.univ_set == target_univ) return true;
        const saved_err = pool.err_msg.items.len;
        defer pool.restore_err_len(saved_err);
        for (univ.elems) |ev| {
            const m = packed_row.fast_set_mem(pool, ev, target_univ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (m != true) return false;
        }
        return true;
    }

    const TypeWork = struct { node_idx: u16, set_vid: ValueId, rel_slot: u16 };

    fn push_shape_children(
        schema: *const packed_row.PackedSchema,
        fr: TypeWork,
        n: u16,
        sub_fn_val: ValueId,
        pool: *const ValuePool,
        kids_base: u32,
        stk: *[256]TypeWork,
        sp: *usize,
    ) void {
        assert(fr.node_idx < schema.nodes.len and sp.* + n <= stk.len);
        var k: u16 = n;
        while (k > 0) {
            k -= 1;
            const ch = schema.child_at(fr.node_idx, k);
            const sv = if (sub_fn_val != none) sub_fn_val else pool.kid(fr.set_vid, kids_base + k);
            stk[sp.*] = .{
                .node_idx = ch.child_node,
                .set_vid = sv,
                .rel_slot = fr.rel_slot + ch.rel_slot,
            };
            sp.* += 1;
        }
    }

    fn match_shape_step(
        pool: *ValuePool,
        schema: *const packed_row.PackedSchema,
        fr: TypeWork,
        stk: *[256]TypeWork,
        sp: *usize,
        raw_rel: *[packed_row.max_flat_slots]u16,
        raw_set: *[packed_row.max_flat_slots]ValueId,
        n_slots: *u16,
    ) error{OutOfMemory}!bool {
        assert(fr.node_idx < schema.nodes.len and fr.set_vid != none);
        assert(sp.* <= stk.len);
        if (ValuePool.is_scratch(fr.set_vid)) return false;
        const e = pool.get(fr.set_vid);
        if (!ValuePool.is_set_tag(e.tag) or e.tag == .filter_set) return false;
        const nd = schema.nodes[fr.node_idx];
        switch (nd.kind) {
            .leaf => {
                if (n_slots.* >= packed_row.max_flat_slots) return false;
                raw_rel[n_slots.*] = fr.rel_slot;
                raw_set[n_slots.*] = fr.set_vid;
                n_slots.* += 1;
                return true;
            },
            .bitset_set => {
                if (e.tag != .subset) return false;
                return bitset_in_subset_univ(pool, &schema.bitset_univs[nd.key_start], e.a);
            },
            .fixed_record => {
                if (e.tag != .rec_set or e.n != nd.len or sp.* + nd.len > stk.len) return false;
                for (schema.field_names[nd.key_start..][0..nd.len], 0..) |fid, k| {
                    if (pool.kid(fr.set_vid, @intCast(k)) != fid) return false;
                }
                push_shape_children(schema, fr, nd.len, none, pool, e.n, stk, sp);
                return true;
            },
            .fixed_fcn => {
                if (e.tag != .fcn_set or sp.* + nd.len > stk.len) return false;
                if (!try schema_dom_exact_eq(pool, schema, fr.node_idx, e.a)) return false;
                push_shape_children(schema, fr, nd.len, e.b, pool, 0, stk, sp);
                return true;
            },
            .fixed_tuple => {
                if (sp.* + nd.len > stk.len) return false;
                if (e.tag == .cross and e.n == nd.len) {
                    push_shape_children(schema, fr, nd.len, none, pool, 0, stk, sp);
                    return true;
                }
                if (e.tag == .seq_set) {
                    push_shape_children(schema, fr, nd.len, e.a, pool, 0, stk, sp);
                    return true;
                }
                if (e.tag == .fcn_set and
                    try schema_dom_exact_eq(pool, schema, fr.node_idx, e.a))
                {
                    push_shape_children(schema, fr, nd.len, e.b, pool, 0, stk, sp);
                    return true;
                }
                return false;
            },
        }
    }

    fn build_packed_type_check(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        vi: u16,
        index_depth: u8,
        node_idx: u16,
        child_stride: u16,
        set_vid: ValueId,
        out: *BuildOut,
    ) error{OutOfMemory}!?u16 {
        assert(vi < schema.n_vars and node_idx < schema.nodes.len);
        assert(index_depth <= 1);
        if (out.type_checks.items.len >= std.math.maxInt(u16)) return null;
        var stk: [256]TypeWork = undefined;
        var sp: usize = 1;
        stk[0] = .{ .node_idx = node_idx, .set_vid = set_vid, .rel_slot = 0 };
        var raw_rel: [packed_row.max_flat_slots]u16 = undefined;
        var raw_set: [packed_row.max_flat_slots]ValueId = undefined;
        var n_slots: u16 = 0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 512) : (steps += 1) {
            sp -= 1;
            const ok = try match_shape_step(
                pool,
                schema,
                stk[sp],
                &stk,
                &sp,
                &raw_rel,
                &raw_set,
                &n_slots,
            );
            if (!ok) return null;
        }
        if (sp > 0) return null;
        const saved_sets = out.type_sets.items.len;
        const saved_masks = out.type_var_masks;
        const slot_start: u32 = @intCast(out.type_slots.items.len);
        var j: usize = 0;
        while (j < n_slots) : (j += 1) {
            const sid = (try out.intern_type_set(raw_set[j], vi)) orelse {
                out.type_sets.shrinkRetainingCapacity(saved_sets);
                out.type_var_masks = saved_masks;
                out.type_slots.shrinkRetainingCapacity(slot_start);
                return null;
            };
            try out.type_slots.append(out.gpa, .{ .rel_slot = raw_rel[j], .set_idx = sid });
        }
        const check_id: u16 = @intCast(out.type_checks.items.len);
        try out.type_checks.append(out.gpa, .{
            .var_idx = vi,
            .index_depth = index_depth,
            .child_stride = child_stride,
            .slot_start = slot_start,
            .slot_len = n_slots,
        });
        return check_id;
    }

    fn try_fold_schema_dom(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        cur: Inst,
        out: *BuildOut,
    ) error{OutOfMemory}!?FoldMatch {
        assert(cur.op == .load_cur_var or cur.op == .load_cur_var_idx1);
        assert(cur.a < schema.n_vars);
        const vi = cur.a;
        const root_idx = schema.var_roots[vi];
        const root = schema.nodes[root_idx];
        const target_ni: u16 = if (cur.op == .load_cur_var) root_idx else blk: {
            if (root.kind == .leaf or root.kind == .bitset_set or !root.uniform) return null;
            break :blk root.child_node;
        };
        const raw_dom = (try build_node_dom_val(pool, schema, target_ni)) orelse return null;
        const saved_err = pool.err_msg.items.len;
        defer pool.restore_err_len(saved_err);
        const prom = pool.promote(raw_dom) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const ci = (try out.intern_extra_const(prom)) orelse return null;
        return if (cur.op == .load_cur_var)
            .{ .inst = .{ .op = .load_packed_const, .a = ci }, .consumed = 2 }
        else
            .{ .inst = .{ .op = .load_schema_dom_idx1, .a = vi, .b = ci }, .consumed = 2 };
    }

    fn resolve_packed_const(
        model: *const CompiledModel,
        inst: Inst,
        out: *const BuildOut,
    ) ?ValueId {
        assert(model.code.len == model.spans.len);
        assert(out.code.items.len == out.spans.items.len);
        return switch (inst.op) {
            .load_const => model.consts[inst.a],
            .load_def_cache => out.def_cache.get(model.def_keys[inst.a]),
            else => null,
        };
    }

    fn try_fold_packed_type_or_dom(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        is_target: []const bool,
        i: usize,
        out: *BuildOut,
    ) error{OutOfMemory}!?FoldMatch {
        assert(i < body.len and is_target.len == body.len + 1);
        assert(schema.active);
        const cur = body[i];
        if (cur.op == .load_def_cache) {
            const cv = out.def_cache.get(model.def_keys[cur.a]) orelse return null;
            if (ValuePool.is_scratch(cv)) return null;
            const ci = (try out.intern_extra_const(cv)) orelse return null;
            return .{ .inst = .{ .op = .load_packed_const, .a = ci }, .consumed = 1 };
        }
        if ((cur.op != .load_cur_var and
            !(cur.op == .load_cur_var_idx1 and cur.flags == 0)) or
            cur.a >= schema.n_vars or i + 1 >= body.len or is_target[i + 1]) return null;
        if (body[i + 1].op == .domain) return try_fold_schema_dom(schema, pool, cur, out);
        if (i + 2 >= body.len or is_target[i + 2]) return null;
        const set_vid = resolve_packed_const(model, body[i + 1], out) orelse return null;
        const op2 = body[i + 2].op;
        if (op2 != .in_set and op2 != .not_in_set) return null;
        const vi = cur.a;
        const root_idx = schema.var_roots[vi];
        const root = schema.nodes[root_idx];
        const neg: u8 = @intFromBool(op2 == .not_in_set);
        if (cur.op == .load_cur_var) {
            const cid = (try build_packed_type_check(
                schema,
                pool,
                vi,
                0,
                root_idx,
                0,
                set_vid,
                out,
            )) orelse return null;
            return .{
                .inst = .{ .op = .check_packed_type, .flags = neg, .a = cid },
                .consumed = 3,
            };
        }
        if (root.kind == .leaf or root.kind == .bitset_set or !root.uniform) return null;
        const stride = schema.nodes[root.child_node].slot_count;
        const cid = (try build_packed_type_check(
            schema,
            pool,
            vi,
            1,
            root.child_node,
            stride,
            set_vid,
            out,
        )) orelse return null;
        return .{
            .inst = .{ .op = .check_packed_type_idx1, .flags = neg, .a = cid },
            .consumed = 3,
        };
    }

    fn emit_fold_match(
        m: FoldMatch,
        i: usize,
        new_rel: u16,
        spans: []const NodeId,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!usize {
        assert(m.consumed > 0 and i + m.consumed <= spans.len);
        assert(out.code.items.len == out.spans.items.len);
        for (0..m.consumed) |d| old_to_new[i + d] = new_rel;
        try out.code.append(out.gpa, m.inst);
        try out.spans.append(out.gpa, spans[i + m.consumed - 1]);
        return i + m.consumed;
    }

    fn try_emit_folded_dom_build(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        spans: []const NodeId,
        is_target: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!usize {
        assert(i < body.len and is_target.len == body.len + 1);
        assert(out.code.items.len == out.spans.items.len);
        const cur = body[i];
        if (i + 2 < body.len and !is_target[i + 2] and
            body[i + 1].op == .build_begin and body[i + 2].op == .iter_push and
            (body[i + 2].flags & domain_loop_flag) != 0)
        {
            const m = (try try_fold_schema_dom(schema, pool, cur, out)) orelse return 0;
            var ip = body[i + 2];
            ip.flags &= ~domain_loop_flag;
            old_to_new[i] = new_rel;
            old_to_new[i + 1] = new_rel + 1;
            old_to_new[i + 2] = new_rel + 2;
            try out.code.appendSlice(out.gpa, &.{ m.inst, body[i + 1], ip });
            try out.spans.appendSlice(out.gpa, &.{ spans[i], spans[i + 1], spans[i + 2] });
            return 3;
        }
        if (i + 5 < body.len and !is_target[i + 2] and !is_target[i + 3] and
            !is_target[i + 4] and !is_target[i + 5] and
            body[i + 1].op == .check_set and body[i + 1].flags == 1 and
            body[i + 2].op == .store_local and body[i + 3].op == .build_begin and
            body[i + 4].op == .load_local and body[i + 4].a == body[i + 2].a and
            body[i + 5].op == .iter_push and (body[i + 5].flags & domain_loop_flag) != 0 and
            (i + 6 == body.len or body[i + 6].op != .load_local or
                body[i + 6].a != body[i + 2].a))
        {
            const m = (try try_fold_schema_dom(schema, pool, cur, out)) orelse return 0;
            var ip = body[i + 5];
            ip.flags &= ~domain_loop_flag;
            old_to_new[i] = new_rel;
            old_to_new[i + 1] = new_rel;
            old_to_new[i + 2] = new_rel;
            old_to_new[i + 3] = new_rel + 1;
            old_to_new[i + 4] = new_rel + 1;
            old_to_new[i + 5] = new_rel + 2;
            try out.code.appendSlice(out.gpa, &.{ m.inst, body[i + 3], ip });
            try out.spans.appendSlice(out.gpa, &.{ spans[i], spans[i + 3], spans[i + 5] });
            return 6;
        }
        return 0;
    }

    fn try_emit_folded_dom_pair(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        spans: []const NodeId,
        is_target: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!usize {
        assert(i < body.len and is_target.len == body.len + 1);
        assert(out.code.items.len == out.spans.items.len);
        const cur = body[i];
        if ((cur.op != .load_cur_var and !(cur.op == .load_cur_var_idx1 and cur.flags == 0)) or
            cur.a >= schema.n_vars or i + 1 >= body.len or is_target[i + 1]) return 0;
        const bstep = try try_emit_folded_dom_build(
            schema,
            pool,
            body,
            spans,
            is_target,
            i,
            new_rel,
            old_to_new,
            out,
        );
        if (bstep > 0) return bstep;
        var next = body[i + 1];
        switch (next.op) {
            .in_domain => next = .{
                .op = if (next.flags == 0) .in_set else .not_in_set,
                .a = 2,
            },
            .quant_init, .choose_init, .iter_push, .choice_iter_init => {
                if ((next.flags & domain_loop_flag) == 0) return 0;
                next.flags &= ~domain_loop_flag;
            },
            else => return 0,
        }
        const m = (try try_fold_schema_dom(schema, pool, cur, out)) orelse return 0;
        old_to_new[i] = new_rel;
        old_to_new[i + 1] = new_rel + 1;
        try out.code.appendSlice(out.gpa, &.{ m.inst, next });
        try out.spans.appendSlice(out.gpa, &.{ spans[i], spans[i + 1] });
        return 2;
    }

    fn try_emit_multi_fold(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        spans: []const NodeId,
        tgt: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!usize {
        assert(i < body.len and tgt.len == body.len + 1);
        assert(out.code.items.len == out.spans.items.len);
        if (try try_emit_bitset_build(
            out.gpa,
            schema,
            body,
            spans,
            tgt,
            i,
            new_rel,
            old_to_new,
            &out.code,
            &out.spans,
        )) return 4;
        return try_emit_folded_dom_pair(
            schema,
            pool,
            body,
            spans,
            tgt,
            i,
            new_rel,
            old_to_new,
            out,
        );
    }

    const AbsTag = enum(u8) {
        unknown,
        bool_t,
        int_t,
        set_t,
        set_of_dom,
        dom_elem,
        fixed_node,
        leaf_slot,
        const_val,
    };

    const AbsVal = struct {
        tag: AbsTag = .unknown,
        aux: u16 = 0,
        slot: u16 = invalid_u16,
        vid: ValueId = none,
    };

    const DeadVerify = struct {
        stk: [64]AbsVal = .{AbsVal{}} ** 64,
        sp: usize = 0,
        locs: [64]AbsVal = .{AbsVal{}} ** 64,
        loops: [8]AbsVal = .{AbsVal{}} ** 8,
        lp: usize = 0,
        bstack: [8]u8 = .{0} ** 8,
        bp: usize = 0,
        req_slots: [4]u16 = .{0} ** 4,
        n_req: usize = 0,
        exc_stack: [8]AbsVal = .{AbsVal{}} ** 8,
        exc_slot: [8]u16 = .{invalid_u16} ** 8,
        ep: usize = 0,
        mut_slots: [8]u16 = .{invalid_u16} ** 8,
        n_mut: u8 = 0,
        all_mut: bool = false,

        fn is_mut(self: *const DeadVerify, s: u16) bool {
            assert(self.n_mut <= self.mut_slots.len and s != invalid_u16);
            if (self.all_mut) return true;
            for (self.mut_slots[0..self.n_mut]) |ms| if (ms == s) return true;
            return false;
        }

        fn mark_mut(self: *DeadVerify, s: u16) void {
            assert(self.n_mut <= self.mut_slots.len);
            if (s == invalid_u16) {
                self.all_mut = true;
                return;
            }
            for (self.mut_slots[0..self.n_mut]) |ms| if (ms == s) return;
            if (self.n_mut >= self.mut_slots.len) {
                self.all_mut = true;
                return;
            }
            self.mut_slots[self.n_mut] = s;
            self.n_mut += 1;
        }
    };

    fn add_req_set_slot(dv: *DeadVerify, slot: u16) bool {
        assert(dv.n_req <= dv.req_slots.len);
        assert(slot < packed_row.max_flat_slots);
        for (dv.req_slots[0..dv.n_req]) |s| if (s == slot) return true;
        if (dv.n_req >= dv.req_slots.len) return false;
        dv.req_slots[dv.n_req] = slot;
        dv.n_req += 1;
        return true;
    }

    fn const_set_dom_var(
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        vid: ValueId,
    ) ?u16 {
        assert(schema.active and vid != none);
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            const ni = schema.var_roots[vi];
            const nd = schema.nodes[ni];
            if (nd.kind != .fixed_fcn and nd.kind != .fixed_tuple) continue;
            const dom = (build_node_dom_val(pool, schema, ni) catch null) orelse continue;
            if (pool.value_eq(dom, vid) catch false) return vi;
        }
        return null;
    }

    fn dead_check_set(dv: *DeadVerify, v: AbsVal) bool {
        assert(dv.n_req <= dv.req_slots.len);
        assert(dv.sp <= dv.stk.len);
        if (v.tag == .set_t or v.tag == .set_of_dom) return true;
        if (v.tag == .leaf_slot) return add_req_set_slot(dv, v.aux);
        return false;
    }

    fn dead_step_load(
        dv: *DeadVerify,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        inst: Inst,
    ) bool {
        assert(dv.sp <= dv.stk.len and schema.active);
        switch (inst.op) {
            .load_const => {
                if (dv.sp >= dv.stk.len) return false;
                const cv = model.consts[inst.a];
                var av: AbsVal = .{ .tag = .const_val, .vid = cv };
                if (pool.is_set(cv)) {
                    av = if (const_set_dom_var(schema, pool, cv)) |vi|
                        .{ .tag = .set_of_dom, .aux = vi, .vid = cv }
                    else
                        .{ .tag = .set_t, .vid = cv };
                } else if (ValuePool.is_bool(cv)) {
                    av = .{ .tag = .bool_t, .vid = cv };
                } else if (ValuePool.is_small_int(cv)) {
                    av = .{ .tag = .int_t, .vid = cv };
                }
                dv.stk[dv.sp] = av;
                dv.sp += 1;
                return true;
            },
            .load_local => {
                if (dv.sp >= dv.stk.len or inst.a >= dv.locs.len) return false;
                dv.stk[dv.sp] = dv.locs[inst.a];
                dv.sp += 1;
                return true;
            },
            .store_local => {
                if (dv.sp == 0 or inst.a >= dv.locs.len) return false;
                dv.sp -= 1;
                dv.locs[inst.a] = dv.stk[dv.sp];
                return true;
            },
            .load_cur_var => {
                if (dv.sp >= dv.stk.len or inst.a >= schema.n_vars) return false;
                const ni = schema.var_roots[inst.a];
                const nd = schema.nodes[ni];
                const s0 = schema.var_slot_start[inst.a];
                dv.stk[dv.sp] = switch (nd.kind) {
                    .bitset_set => .{ .tag = .set_t },
                    .leaf => .{ .tag = .leaf_slot, .aux = s0 },
                    else => .{ .tag = .fixed_node, .aux = ni, .slot = s0 },
                };
                dv.sp += 1;
                return true;
            },
            .load_cur_var_idx1 => return dead_step_idx1(dv, schema, pool, inst, invalid),
            .load_cur_var_idx1_field => {
                return dead_step_idx1(dv, schema, pool, inst, model.field_names[inst.b]);
            },
            .field_access => return dead_step_field(dv, schema, model.field_names[inst.a]),
            else => return false,
        }
    }

    fn dead_step_field(
        dv: *DeadVerify,
        schema: *const packed_row.PackedSchema,
        fld: StrId,
    ) bool {
        assert(schema.active and dv.sp <= dv.stk.len);
        if (dv.sp == 0) return false;
        const base = dv.stk[dv.sp - 1];
        if (base.tag != .fixed_node) return false;
        if (schema.nodes[base.aux].kind != .fixed_record) return false;
        const df = schema.lookup_field(base.aux, fld) orelse return false;
        const sf = schema.child_at(base.aux, df);
        const cnd = schema.nodes[sf.child_node];
        const cslot: u16 = if (base.slot != invalid_u16) base.slot + sf.rel_slot else invalid_u16;
        dv.stk[dv.sp - 1] = if (cnd.kind == .leaf)
            (if (cslot != invalid_u16 and !dv.is_mut(cslot))
                .{ .tag = .leaf_slot, .aux = cslot }
            else
                .{ .tag = .unknown })
        else if (cnd.kind == .bitset_set)
            .{ .tag = .set_t }
        else
            .{ .tag = .fixed_node, .aux = sf.child_node, .slot = cslot };
        return true;
    }

    fn dead_step_idx1(
        dv: *DeadVerify,
        schema: *const packed_row.PackedSchema,
        pool: *const ValuePool,
        inst: Inst,
        fld: StrId,
    ) bool {
        assert(schema.active and dv.sp <= dv.stk.len);
        if (dv.sp == 0 or inst.flags != 0 or inst.a >= schema.n_vars) return false;
        const key = dv.stk[dv.sp - 1];
        const root = schema.var_roots[inst.a];
        const rnd = schema.nodes[root];
        if (rnd.kind != .fixed_fcn and rnd.kind != .fixed_tuple) return false;
        var cni: u16 = 0;
        var exact_slot: u16 = invalid_u16;
        if (key.vid != none) {
            const d = schema.lookup_key(root, pool, key.vid) orelse return false;
            const st = schema.child_at(root, d);
            cni = st.child_node;
            exact_slot = schema.var_slot_start[inst.a] + st.rel_slot;
        } else if (key.tag == .dom_elem and key.aux == inst.a and rnd.uniform) {
            cni = rnd.child_node;
        } else {
            return false;
        }
        if (fld != invalid) {
            if (schema.nodes[cni].kind != .fixed_record) return false;
            const df = schema.lookup_field(cni, fld) orelse return false;
            const sf = schema.child_at(cni, df);
            cni = sf.child_node;
            if (exact_slot != invalid_u16) exact_slot += sf.rel_slot;
        }
        const cnd = schema.nodes[cni];
        dv.stk[dv.sp - 1] = if (cnd.kind == .leaf)
            (if (exact_slot != invalid_u16)
                .{ .tag = .leaf_slot, .aux = exact_slot }
            else
                .{ .tag = .unknown })
        else if (cnd.kind == .bitset_set)
            .{ .tag = .set_t }
        else
            .{ .tag = .fixed_node, .aux = cni, .slot = exact_slot };
        return true;
    }

    fn dead_step_except(
        dv: *DeadVerify,
        schema: *const packed_row.PackedSchema,
        pool: *const ValuePool,
        inst: Inst,
    ) bool {
        assert(schema.active and dv.sp <= dv.stk.len);
        if (inst.op == .except_step) {
            if (dv.sp < 2 or dv.ep >= dv.exc_stack.len) return false;
            const key = dv.stk[dv.sp - 1];
            const base = dv.stk[dv.sp - 2];
            if (base.tag != .fixed_node) return false;
            var child_av: AbsVal = .{ .tag = .unknown };
            var cslot: u16 = invalid_u16;
            if (key.vid != none) {
                const d = schema.lookup_key(base.aux, pool, key.vid) orelse return false;
                const st = schema.child_at(base.aux, d);
                const cnd = schema.nodes[st.child_node];
                if (base.slot != invalid_u16) cslot = base.slot + st.rel_slot;
                if (cnd.kind == .leaf) {
                    if (cslot != invalid_u16 and !dv.is_mut(cslot)) {
                        child_av = .{ .tag = .leaf_slot, .aux = cslot };
                    }
                } else if (cnd.kind == .bitset_set) {
                    child_av = .{ .tag = .set_t };
                } else {
                    child_av = .{ .tag = .fixed_node, .aux = st.child_node, .slot = cslot };
                }
            } else if (key.tag == .dom_elem and schema.nodes[base.aux].uniform and
                schema.var_roots[key.aux] == base.aux)
            {
                const cni = schema.nodes[base.aux].child_node;
                const cnd = schema.nodes[cni];
                child_av = if (cnd.kind == .bitset_set)
                    .{ .tag = .set_t }
                else if (cnd.kind == .leaf)
                    .{ .tag = .unknown }
                else
                    .{ .tag = .fixed_node, .aux = cni };
            } else {
                return false;
            }
            dv.exc_stack[dv.ep] = base;
            dv.exc_slot[dv.ep] = cslot;
            dv.ep += 1;
            dv.sp -= 1;
            if (inst.flags != 0) {
                if (inst.a >= dv.locs.len) return false;
                dv.locs[inst.a] = child_av;
            } else {
                if (dv.sp >= dv.stk.len) return false;
                dv.stk[dv.sp] = child_av;
                dv.sp += 1;
            }
            return true;
        }
        const n: usize = inst.a;
        if (dv.sp < n + 1 or dv.ep < n) return false;
        dv.mark_mut(dv.exc_slot[dv.ep - 1]);
        dv.sp -= n;
        dv.ep -= n;
        dv.stk[dv.sp - 1] = dv.exc_stack[dv.ep];
        return true;
    }

    fn dead_step_build(dv: *DeadVerify, inst: Inst) bool {
        assert(dv.sp <= dv.stk.len and dv.bp <= dv.bstack.len);
        switch (inst.op) {
            .build_begin => {
                if (inst.flags == 1 or dv.bp >= dv.bstack.len) return false;
                dv.bstack[dv.bp] = inst.flags;
                dv.bp += 1;
                return true;
            },
            .iter_push => {
                if (dv.sp == 0 or inst.flags != 0 or dv.lp >= dv.loops.len) return false;
                if (inst.a >= dv.locs.len) return false;
                dv.sp -= 1;
                const sv = dv.stk[dv.sp];
                if (!dead_check_set(dv, sv)) return false;
                const elem: AbsVal = if (sv.tag == .set_of_dom)
                    .{ .tag = .dom_elem, .aux = sv.aux }
                else
                    .{ .tag = .unknown };
                dv.locs[inst.a] = elem;
                dv.loops[dv.lp] = elem;
                dv.lp += 1;
                return true;
            },
            .build_push_filter => {
                if (dv.sp == 0 or dv.stk[dv.sp - 1].tag != .bool_t) return false;
                dv.sp -= 1;
                return true;
            },
            .build_push_val => {
                if (dv.sp == 0) return false;
                dv.sp -= 1;
                return true;
            },
            .build_push_kv => {
                if (dv.sp < 2) return false;
                dv.sp -= 2;
                return true;
            },
            .iter_next => {
                if (dv.lp == 0) return false;
                dv.lp -= 1;
                return true;
            },
            .build_end => {
                if (dv.bp == 0 or dv.sp >= dv.stk.len) return false;
                dv.bp -= 1;
                dv.stk[dv.sp] = .{ .tag = if (dv.bstack[dv.bp] == 0) .set_t else .unknown };
                dv.sp += 1;
                return true;
            },
            else => return false,
        }
    }

    fn dead_step_logic_or_set(dv: *DeadVerify, inst: Inst) bool {
        assert(dv.sp <= dv.stk.len and dv.n_req <= dv.req_slots.len);
        switch (inst.op) {
            .pop => {
                if (dv.sp == 0) return false;
                dv.sp -= 1;
                return true;
            },
            .dup => {
                if (dv.sp == 0 or dv.sp >= dv.stk.len) return false;
                dv.stk[dv.sp] = dv.stk[dv.sp - 1];
                dv.sp += 1;
                return true;
            },
            .in_set, .not_in_set => {
                if (dv.sp < 2 or !dead_check_set(dv, dv.stk[dv.sp - 1])) return false;
                dv.sp -= 1;
                dv.stk[dv.sp - 1] = .{ .tag = .bool_t };
                return true;
            },
            .set_cup, .set_diff, .set_cap => {
                if (dv.sp < 2) return false;
                if (!dead_check_set(dv, dv.stk[dv.sp - 2]) or
                    !dead_check_set(dv, dv.stk[dv.sp - 1])) return false;
                dv.sp -= 1;
                dv.stk[dv.sp - 1] = .{ .tag = .set_t };
                return true;
            },
            .check_set => return dv.sp > 0 and inst.flags == 0 and
                dead_check_set(dv, dv.stk[dv.sp - 1]),
            .not_op, .to_bool => return dv.sp > 0 and dv.stk[dv.sp - 1].tag == .bool_t,
            .jmp => return true,
            .jmp_false, .jmp_true => {
                if (dv.sp == 0 or dv.stk[dv.sp - 1].tag != .bool_t) return false;
                dv.sp -= 1;
                return true;
            },
            else => return false,
        }
    }

    fn dead_step_inst(
        dv: *DeadVerify,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        inst: Inst,
        call_depth: u8,
    ) bool {
        assert(schema.active and dv.sp <= dv.stk.len);
        switch (inst.op) {
            .load_const,
            .load_local,
            .store_local,
            .load_cur_var,
            .load_cur_var_idx1,
            .load_cur_var_idx1_field,
            .field_access,
            => return dead_step_load(dv, model, schema, pool, inst),
            .except_step, .except_unwind => return dead_step_except(dv, schema, pool, inst),
            .build_begin,
            .iter_push,
            .build_push_filter,
            .build_push_val,
            .build_push_kv,
            .iter_next,
            .build_end,
            => return dead_step_build(dv, inst),

            .mk_record, .mk_tuple, .mk_set => {
                const n: usize = inst.a;
                if (dv.sp < n or dv.sp - n >= dv.stk.len) return false;
                if (inst.op == .mk_set and n > 1) return false;
                dv.sp -= n;
                dv.stk[dv.sp] = .{ .tag = if (inst.op == .mk_set) .set_t else .unknown };
                dv.sp += 1;
                return true;
            },

            .load_or_call_thunk => {
                if (call_depth >= 2 or inst.a >= dv.locs.len or dv.sp >= dv.stk.len) return false;
                const prev = dv.locs[inst.a];
                const res = if (prev.tag != .unknown)
                    prev
                else
                    verify_thunk_slice(
                        model,
                        schema,
                        pool,
                        body,
                        inst.b,
                        dv,
                        call_depth + 1,
                    ) orelse return false;
                dv.locs[inst.a] = res;
                dv.stk[dv.sp] = res;
                dv.sp += 1;
                return true;
            },
            else => return dead_step_logic_or_set(dv, inst),
        }
    }

    fn verify_thunk_slice(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        start_rel: u16,
        parent: *DeadVerify,
        call_depth: u8,
    ) ?AbsVal {
        assert(schema.active and call_depth <= 2);
        var dv: DeadVerify = .{ .locs = parent.locs };
        var pc: usize = start_rel;
        var steps: u32 = 0;
        while (pc < body.len and steps < 64) : (steps += 1) {
            const inst = body[pc];
            if (inst.op == .ret_thunk) {
                if (dv.sp != 1 or dv.bp != 0 or dv.lp != 0 or dv.ep != 0) return null;
                for (dv.req_slots[0..dv.n_req]) |rs| {
                    if (!add_req_set_slot(parent, rs)) return null;
                }
                return dv.stk[0];
            }
            if (inst.op == .jmp or inst.op == .jmp_false or inst.op == .jmp_true) return null;
            if (!dead_step_inst(&dv, model, schema, pool, body, inst, call_depth)) return null;
            pc += 1;
        }
        return null;
    }

    fn inst_jmp_target(bi: Inst) usize {
        return switch (bi.op) {
            .jmp,
            .jmp_false,
            .jmp_true,
            .jmp_false_keep,
            .jmp_true_keep,
            .imp_check,
            .choice_disj,
            .iter_next,
            => bi.a,
            .jmp_if_cached,
            .except_step,
            .except_var_step,
            .quant_init,
            .quant_init_bitset,
            .pair_quant_init,
            .iter_push,
            .iter_push_bitset,
            .pair_iter_push,
            => bi.b,
            .choose_init => if ((bi.flags & 0x40) == 0) bi.b else invalid,
            .except_var_begin => if (bi.flags == 1) bi.b else invalid,
            else => invalid,
        };
    }

    fn has_ext_jump_into(body: []const Inst, i: usize, i_end: usize, k: usize) bool {
        assert(i <= k and k < i_end and i_end <= body.len);
        for (body, 0..) |bi, bp| {
            if (bp >= i and bp < i_end) continue;
            if (bi.op == .load_or_call_thunk and bi.b == k) return true;
            if (inst_jmp_target(bi) == k) return true;
        }
        return false;
    }

    fn dead_verify_set_filter_loc(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        prefix_end: usize,
        dv: *DeadVerify,
    ) void {
        assert(prefix_end <= body.len and schema.active);
        for (body[0..prefix_end], 0..) |inst, ki| {
            if (inst.op != .load_or_call_thunk or inst.a >= dv.locs.len) continue;
            var dominated = true;
            for (body[0..ki]) |prev| {
                const t = inst_jmp_target(prev);
                if (t != invalid and t > ki and t <= prefix_end) {
                    dominated = false;
                    break;
                }
            }
            if (!dominated) continue;
            const tr: usize = inst.b;
            var k: usize = tr;
            const lim = @min(tr + 64, body.len);
            var is_set_build = false;
            var dom_var: ?u16 = null;
            while (k < lim) : (k += 1) {
                if (body[k].op == .ret_thunk) {
                    if (is_set_build and k > tr and body[k - 1].op == .build_end) {
                        dv.locs[inst.a] = if (dom_var) |vi|
                            .{ .tag = .set_of_dom, .aux = vi }
                        else
                            .{ .tag = .set_t };
                    }
                    break;
                }
                if (body[k].op == .build_begin and body[k].flags <= 1) {
                    is_set_build = true;
                    if (k >= 2 and body[k - 2].op == .load_const and
                        body[k - 1].op == .check_set)
                    {
                        const cv = model.consts[body[k - 2].a];
                        if (pool.is_set(cv)) dom_var = const_set_dom_var(schema, pool, cv);
                    }
                }
            }
        }
    }

    fn dead_verify_if(
        dv: *DeadVerify,
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        k: usize,
        i_end: usize,
    ) ?usize {
        assert(k < i_end and i_end <= body.len);
        const inst = body[k];
        if (dv.sp == 0 or dv.stk[dv.sp - 1].tag != .bool_t) return null;
        dv.sp -= 1;
        const saved_sp = dv.sp;
        const else_k: usize = inst.a;
        var p1 = k + 1;
        var end_k: usize = else_k;
        while (p1 < else_k) : (p1 += 1) {
            if (body[p1].op == .jmp and p1 + 1 == else_k and body[p1].a <= i_end) {
                end_k = body[p1].a;
                break;
            }
            if (!dead_step_inst(dv, model, schema, pool, body, body[p1], 0)) return null;
        }
        const sp_after_then = dv.sp;
        dv.sp = saved_sp;
        var p2 = else_k;
        while (p2 < end_k) : (p2 += 1) {
            if (!dead_step_inst(dv, model, schema, pool, body, body[p2], 0)) return null;
        }
        if (dv.sp != sp_after_then) return null;
        return end_k;
    }

    fn try_strip_dead_range(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        entry: u32,
        body: []const Inst,
        spans: []const NodeId,
        tgt: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!?usize {
        assert(i < body.len and tgt.len == body.len + 1);
        const abs_pc: u32 = entry + @as(u32, @intCast(i));
        var dr_opt: ?DeadRange = null;
        for (model.dead_ranges) |dr| {
            if (dr.start == abs_pc) {
                dr_opt = dr;
                break;
            }
        }
        const dr = dr_opt orelse return null;
        if (dr.end <= dr.start or dr.end > entry + body.len) return null;
        const i_end: usize = dr.end - entry;
        if (body[i_end - 1].op != .pop) return null;
        var dv: DeadVerify = .{};
        dead_verify_set_filter_loc(model, schema, pool, body, i, &dv);
        var k: usize = i;
        while (k < i_end) : (k += 1) {
            if (k > i and tgt[k] and has_ext_jump_into(body, i, i_end, k)) return null;
            const inst = body[k];
            if (inst.op == .jmp_false and inst.a > k and inst.a <= i_end) {
                const end_k = dead_verify_if(&dv, model, schema, pool, body, k, i_end) orelse
                    return null;
                k = end_k - 1;
                continue;
            }
            if (!dead_step_inst(&dv, model, schema, pool, body, inst, 0)) return null;
        }
        if (dv.sp != 0 or dv.lp != 0 or dv.ep != 0 or dv.bp != 0) return null;
        for (i..i_end) |d| old_to_new[d] = new_rel;
        for (dv.req_slots[0..dv.n_req]) |rs| {
            try out.code.append(out.gpa, .{ .op = .load_cur_slot, .a = rs });
            try out.spans.append(out.gpa, spans[i]);
            try out.code.append(out.gpa, .{ .op = .check_set });
            try out.spans.append(out.gpa, spans[i]);
            try out.code.append(out.gpa, .{ .op = .pop });
            try out.spans.append(out.gpa, spans[i]);
        }
        return i_end;
    }

    fn try_fold_const_var_dom_eq(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        body: []const Inst,
        spans: []const NodeId,
        tgt: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!?usize {
        assert(i < body.len);
        assert(tgt.len == body.len + 1);
        if (i + 2 >= body.len or tgt[i + 1] or tgt[i + 2]) return null;
        if (body[i + 1].op != .check_set or body[i + 1].flags != 0) return null;
        if (body[i + 2].op != .except_var_begin or body[i + 2].flags != 1) return null;
        const vi = body[i + 2].a;
        if (vi >= schema.n_vars) return null;
        const cv = resolve_packed_const(model, body[i], out) orelse return null;
        const ni = schema.var_roots[vi];
        const nd = schema.nodes[ni];
        if (nd.kind != .fixed_fcn and nd.kind != .fixed_tuple) return null;
        const dom = (build_node_dom_val(pool, schema, ni) catch null) orelse return null;
        if (!(pool.value_eq(dom, cv) catch false)) return null;
        old_to_new[i] = new_rel;
        old_to_new[i + 1] = new_rel;
        old_to_new[i + 2] = new_rel + 1;
        try out.code.append(out.gpa, body[i]);
        try out.spans.append(out.gpa, spans[i]);
        try out.code.append(out.gpa, .{ .op = .except_var_begin, .a = vi });
        try out.spans.append(out.gpa, spans[i + 2]);
        return i + 3;
    }

    fn try_strip_or_multi_fold(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        entry: u32,
        body: []const Inst,
        spans: []const NodeId,
        tgt: []const bool,
        i: usize,
        new_rel: u16,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    ) error{OutOfMemory}!?usize {
        assert(i < body.len and tgt.len == body.len + 1);
        if (try try_strip_dead_range(
            model,
            schema,
            pool,
            entry,
            body,
            spans,
            tgt,
            i,
            new_rel,
            old_to_new,
            out,
        )) |next_i| return next_i;
        if (try try_fold_const_var_dom_eq(
            model,
            schema,
            pool,
            body,
            spans,
            tgt,
            i,
            new_rel,
            old_to_new,
            out,
        )) |next_i| return next_i;
        const ms = try try_emit_multi_fold(
            schema,
            pool,
            body,
            spans,
            tgt,
            i,
            new_rel,
            old_to_new,
            out,
        );
        return if (ms > 0) i + ms else null;
    }

    fn specialize_body(
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        entry: u32,
        body_len: u32,
        out: *BuildOut,
    ) error{OutOfMemory}!void {
        assert(entry + body_len <= model.code.len and body_len > 0);
        const body = model.code[entry..][0..body_len];
        const spans = model.spans[entry..][0..body_len];
        if (body_len > 4096) {
            try out.code.appendSlice(out.gpa, body);
            try out.spans.appendSlice(out.gpa, spans);
            return;
        }
        var is_target: [4097]bool = .{false} ** 4097;
        var old_to_new: [4097]u16 = undefined;
        const tgt = is_target[0 .. body_len + 1];
        mark_jump_targets(body, tgt);
        const out_base = out.code.items.len;
        var cur_ev: u16 = invalid_u16;
        var i: usize = 0;
        while (i < body.len) {
            const new_rel: u16 = @intCast(out.code.items.len - out_base);
            if (try try_strip_or_multi_fold(
                model,
                schema,
                pool,
                entry,
                body,
                spans,
                tgt,
                i,
                new_rel,
                &old_to_new,
                out,
            )) |next_i| {
                i = next_i;
                continue;
            }
            if ((try try_fold_packed_type_or_dom(model, schema, pool, body, tgt, i, out)) orelse
                try_fold_load_or_except(model, schema, pool, body, tgt, i, cur_ev)) |m|
            {
                i = try emit_fold_match(m, i, new_rel, spans, &old_to_new, out);
                continue;
            }
            old_to_new[i] = new_rel;
            try out.code.append(out.gpa, body[i]);
            try out.spans.append(out.gpa, spans[i]);
            cur_ev = next_except_var(schema, cur_ev, body[i]);
            i += 1;
        }
        old_to_new[body_len] = @intCast(out.code.items.len - out_base);
        remap_jump_targets(out.code.items[out_base..], old_to_new[0 .. body_len + 1]);
    }
};

pub const LiveAtomKind = enum(u8) { state_pred, action_pred, enabled, skip };

pub const LiveAtomSpec = struct {
    kind: LiveAtomKind,
    node: NodeId,
    env: u32,
};

pub const LiveAtomPlan = struct {
    entry: u32 = invalid_pc,
    is_enabled: bool = false,
    enabled_plain: bool = false,
    changed_vars: [max_mask_vars]u8 = undefined,
    changed_len: u8 = 0,
};

/// Compiled bytecode table for temporal/liveness atoms (state preds, action preds, ENABLED).
pub const LiveCompiled = struct {
    model: CompiledModel = .empty,
    atoms: []LiveAtomPlan = &.{},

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

    pub fn deinit(self: *LiveCompiled, gpa: std.mem.Allocator) void {
        assert(self.model.code.len == self.model.spans.len);
        assert(self.atoms.len <= std.math.maxInt(u32));
        if (self.atoms.len > 0) gpa.free(self.atoms);
        self.model.deinit(gpa);
        self.* = .empty;
    }
};

/// Compiles and evaluates a level-0 constant AST node (e.g., a heavy constant `set_filter` or
/// `set_map` definition during `Init`) in the bytecode VM without touching `env`'s active
/// evaluator stacks or resetting scratch. Returns `null` to fall back to `ModelEnv`.
pub fn eval_const_node(
    env: *ModelEnv,
    node: NodeId,
    env_id: u32,
) error{OutOfMemory}!?ValueId {
    assert(env.frozen);
    assert(node != invalid and env_id < env.cells.items.len);
    if (env.any_shadowed_ops != 0) return null;
    const mi = MaskAnalyzer.analyze(env, node, env_id, false);
    if (!mi.parallel_safe or !mi.closed or mi.read_cur != 0 or mi.read_nxt != 0) return null;
    var c = Compiler.init(env.gpa, env);
    defer c.deinit();
    c.allow_const_fold = false;
    const entry = try c.compile_unit_expr(node, env_id, false, false);
    if (entry == invalid_pc) return null;
    const cm: CompiledModel = .{
        .code = c.code.items,
        .spans = c.spans.items,
        .consts = c.consts.items,
        .def_keys = c.def_keys.items,
        .field_names = c.field_names.items,
    };
    var vm: VmExec = .{};
    defer vm.deinit(env.gpa);
    const res = try vm.eval_val(&cm, entry, env, &.{}, null);
    if (res == .ok) return res.ok;
    env.pool.err_msg.clearRetainingCapacity();
    return null;
}

// ==================================================================== purity helpers

fn is_vm_pure_builtin(info: stdlib.Info) bool {
    assert(info.arity <= 5);
    assert(@intFromEnum(info.id) < std.enums.values(stdlib.Fn).len);
    if (info.kind != .pure or info.ops != 0) return false;
    return switch (info.id) {
        .tlc_get_and_set,
        .tlc_cache,
        .tlc_eval_definition,
        .pick_successor,
        .counter_example,
        .to_trace,
        .tlc_trace,
        .assert_error,
        .io_env,
        .tlc_defer,
        .tlc_model_value,
        => false,
        else => true,
    };
}

fn fold_ast_bin_op(kind: ast.OpKind) ?Op {
    assert(@intFromEnum(kind) < std.enums.values(ast.OpKind).len);
    assert(@intFromEnum(Op.add) < std.enums.values(Op).len);
    return switch (kind) {
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .div_floor => .div_floor,
        .mod_op => .mod_op,
        .pow_op => .pow_op,
        .cup => .set_cup,
        .cap => .set_cap,
        .set_diff => .set_diff,
        .seq_cat => .seq_cat,
        .fcn_combine => .fcn_combine,
        else => null,
    };
}

fn fold_bin_op(env: *const ModelEnv, op_node: NodeId) ?Op {
    assert(op_node != invalid);
    assert(env.frozen);
    if (env.any_shadowed_ops != 0) return null;
    switch (env.node(op_node)) {
        .lambda => |lb| {
            const prms = AstStore.get_slice(ast.Param, &env.store.params, lb.params);
            if (prms.len != 2 or prms[0].arity != 0 or prms[1].arity != 0) return null;
            const bo = switch (env.node(lb.body)) {
                .op => |o| o,
                else => return null,
            };
            const args = env.node_ids(bo.args);
            if (args.len != 2) return null;
            const a0 = switch (env.node(args[0])) {
                .ident => |i| i,
                else => return null,
            };
            const a1 = switch (env.node(args[1])) {
                .ident => |i| i,
                else => return null,
            };
            if (a0.module_alias != invalid or a1.module_alias != invalid) return null;
            if (a0.name != prms[0].name or a1.name != prms[1].name) return null;
            return fold_ast_bin_op(bo.kind);
        },
        .ident => |id| {
            if (id.module_alias != invalid) return null;
            const map = std.StaticStringMap(Op).initComptime(.{
                .{ "+", .add },
                .{ "-", .sub },
                .{ "*", .mul },
                .{ "\\div", .div_floor },
                .{ "%", .mod_op },
                .{ "^", .pow_op },
                .{ "\\cup", .set_cup },
                .{ "\\union", .set_cup },
                .{ "\\cap", .set_cap },
                .{ "\\intersect", .set_cap },
                .{ "\\", .set_diff },
                .{ "\\o", .seq_cat },
                .{ "\\circ", .seq_cat },
                .{ "@@", .fcn_combine },
            });
            return map.get(env.name_text(id.name));
        },
        else => return null,
    }
}

fn is_vm_fold_builtin(env: *const ModelEnv, info: stdlib.Info, args: []const NodeId) bool {
    assert(info.arity <= 5);
    assert(env.frozen);
    const is_fold = info.id == .fold_function_on_set or
        info.id == .fold_function or info.id == .fold_set;
    if (!is_fold or args.len != info.arity or args.len < 3) return false;
    return fold_bin_op(env, args[0]) != null;
}

fn is_parallel_unsafe_builtin(info: stdlib.Info) bool {
    assert(info.arity <= 5);
    assert(@intFromEnum(info.id) < std.enums.values(stdlib.Fn).len);
    if (info.id == .assert_op) return false;
    if (info.kind == .impure) return true;
    return switch (info.id) {
        .tlc_get_and_set,
        .tlc_cache,
        .tlc_eval_definition,
        .pick_successor,
        .counter_example,
        .to_trace,
        .tlc_trace,
        .io_env,
        => true,
        else => false,
    };
}

// ==================================================================== static mask analyzer

const MaskInfo = struct {
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write: u64 = 0,
    closed: bool = true,
    pure_total: bool = true,
    parallel_safe: bool = true,
    has_partial: bool = false,
};

const MaskWorkKind = enum(u8) { expr, action, unchanged, pop_bound, pop_depth, pop_enabled };

const MaskWork = struct {
    kind: MaskWorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    count: u16 = 0,
};

const RecSetExtrema = struct {
    set_node: NodeId,
    base_node: NodeId,
    cmp_op: Op,
};

fn push_expr_children_cap(env: *const ModelEnv, stack: *[128]NodeId, sp: *usize, nid: NodeId) bool {
    assert(sp.* <= stack.len and nid != invalid);
    return switch (env.node(nid)) {
        .apply => |a| push_nodes_cap(stack, sp, env.node_ids(a.args)),
        .op => |o| push_nodes_cap(stack, sp, env.node_ids(o.args)),
        .fcn_apply => |fa| push_nodes_cap(stack, sp, &.{fa.fcn}) and
            push_nodes_cap(stack, sp, env.node_ids(fa.args)),
        .field_access => |fa| push_nodes_cap(stack, sp, &.{fa.rec}),
        .if_expr => |i| push_nodes_cap(stack, sp, &.{ i.cond, i.then_br, i.else_br }),
        .case_expr => |c| blk: {
            if (c.other != invalid and !push_nodes_cap(stack, sp, &.{c.other})) break :blk false;
            for (AstStore.get_slice(ast.CaseArm, &env.store.case_arms, c.arms)) |arm| {
                if (!push_nodes_cap(stack, sp, &.{ arm.guard, arm.body })) break :blk false;
            }
            break :blk true;
        },
        .quant => |q| push_bounds_and_body(env, stack, sp, q.bounds, q.body),
        .set_map => |sm| push_bounds_and_body(env, stack, sp, sm.bounds, sm.elem),
        .fcn_def => |sub| push_bounds_and_body(env, stack, sp, sub.bounds, sub.body),
        .choose => |c| push_nodes_cap(stack, sp, &.{ c.bound.set_node, c.body }),
        .set_filter => |sf| push_nodes_cap(stack, sp, &.{ sf.bound.set_node, sf.pred }),
        .record, .record_set => |r| blk: {
            for (AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, r)) |f| {
                if (!push_nodes_cap(stack, sp, &.{f.node})) break :blk false;
            }
            break :blk true;
        },
        .except => |ex| push_except_nodes(env, stack, sp, ex.base, ex.updates),
        .let_in => |l| blk: {
            if (l.insts.len > 0 or !push_nodes_cap(stack, sp, &.{l.body})) break :blk false;
            for (AstStore.get_slice(DefId, &env.store.def_ids, l.defs)) |did| {
                if (!push_nodes_cap(stack, sp, &.{env.def_of(did).body})) break :blk false;
            }
            break :blk true;
        },
        .label => |lb| push_nodes_cap(stack, sp, &.{lb.body}),
        .lambda => |lb| push_nodes_cap(stack, sp, &.{lb.body}),
        .apply_expr => |ae| push_nodes_cap(stack, sp, &.{ae.callee}) and
            push_nodes_cap(stack, sp, env.node_ids(ae.args)),
        .ident, .bool_lit, .int_lit, .str_lit, .at_val => true,
        .subexpr, .temporal_quant => false,
    };
}

fn fcn_is_self_recursive(env: *const ModelEnv, fd: @FieldType(ast.Expr, "fcn_def")) bool {
    assert(fd.body != invalid);
    assert(env.frozen);
    if (fd.rec_name == invalid) return false;
    var stack: [128]NodeId = undefined;
    var sp: usize = 0;
    if (!push_bounds_and_body(env, &stack, &sp, fd.bounds, fd.body)) return true;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const nid = stack[sp];
        switch (env.node(nid)) {
            .ident => |i| if (i.module_alias == invalid and i.name == fd.rec_name) return true,
            .apply => |a| {
                if (a.module_alias == invalid and a.op_name == fd.rec_name) return true;
            },
            else => {},
        }
        if (!push_expr_children_cap(env, &stack, &sp, nid)) return true;
    }
    return sp > 0;
}

fn push_nodes_cap(stack: *[128]NodeId, sp: *usize, nodes: []const NodeId) bool {
    assert(sp.* <= stack.len);
    assert(nodes.len <= std.math.maxInt(u32));
    for (nodes) |n| {
        if (n == invalid) continue;
        if (sp.* >= stack.len) return false;
        stack[sp.*] = n;
        sp.* += 1;
    }
    return true;
}

fn push_bounds_and_body(
    env: *const ModelEnv,
    stack: *[128]NodeId,
    sp: *usize,
    bounds_r: ast.RangeSlice,
    body: NodeId,
) bool {
    assert(sp.* <= stack.len);
    assert(body != invalid);
    if (!push_nodes_cap(stack, sp, &.{body})) return false;
    for (AstStore.get_slice(ast.Bound, &env.store.bounds, bounds_r)) |b| {
        if (!push_nodes_cap(stack, sp, &.{b.set_node})) return false;
    }
    return true;
}

fn push_except_nodes(
    env: *const ModelEnv,
    stack: *[128]NodeId,
    sp: *usize,
    base: NodeId,
    updates_r: ast.RangeSlice,
) bool {
    assert(sp.* <= stack.len);
    assert(base != invalid);
    if (!push_nodes_cap(stack, sp, &.{base})) return false;
    for (AstStore.get_slice(ast.ExceptUpdate, &env.store.except_updates, updates_r)) |up| {
        if (!push_nodes_cap(stack, sp, &.{up.value})) return false;
        for (AstStore.get_slice(ast.ExceptPathElem, &env.store.except_paths, up.path)) |pe| {
            if (!pe.is_field and !push_nodes_cap(stack, sp, &.{pe.key_node})) return false;
        }
    }
    return true;
}

fn is_plain_ident(env: *const ModelEnv, n: NodeId, name: StrId) bool {
    assert(n != invalid and name != invalid);
    const id = switch (env.node(n)) {
        .ident => |i| i,
        else => return false,
    };
    return id.module_alias == invalid and id.name == name;
}

fn is_empty_set_lit(env: *const ModelEnv, n: NodeId) bool {
    assert(n != invalid);
    assert(env.store.nodes.items.len > 0);
    return switch (env.node(n)) {
        .op => |o| o.kind == .set_enum and o.args.len == 0,
        else => false,
    };
}

fn match_extrema_cmp(
    env: *const ModelEnv,
    ie: anytype,
    n_name: StrId,
    r_name: StrId,
) ?Op {
    assert(n_name != invalid and r_name != invalid);
    assert(ie.cond != invalid);
    const co = switch (env.node(ie.cond)) {
        .op => |o| o,
        else => return null,
    };
    const ca = env.node_ids(co.args);
    if (ca.len != 2) return null;
    const n_then = is_plain_ident(env, ie.then_br, n_name) and
        is_plain_ident(env, ie.else_br, r_name);
    const r_then = is_plain_ident(env, ie.then_br, r_name) and
        is_plain_ident(env, ie.else_br, n_name);
    if (!n_then and !r_then) return null;
    const lhs_n = is_plain_ident(env, ca[0], n_name) and is_plain_ident(env, ca[1], r_name);
    const lhs_r = is_plain_ident(env, ca[0], r_name) and is_plain_ident(env, ca[1], n_name);
    if (!lhs_n and !lhs_r) return null;
    const flip = (r_then != lhs_r);
    return switch (co.kind) {
        .ge => if (flip) .lt else .ge,
        .gt => if (flip) .le else .gt,
        .le => if (flip) .gt else .le,
        .lt => if (flip) .ge else .lt,
        else => null,
    };
}

/// Matches the textbook recursive set-extrema idiom:
/// `LET F[T \in SUBSET S] == IF T = {} THEN base ELSE LET n == CHOOSE x \in T : TRUE;
///  r == F[T \ {n}] IN IF n >= r THEN n ELSE r IN F[S]` (for >=, >, <=, <).
fn match_rec_set_extrema(
    env: *const ModelEnv,
    defs_r: ast.RangeSlice,
    body: NodeId,
) ?RecSetExtrema {
    assert(body != invalid);
    assert(env.frozen);
    if (env.any_shadowed_ops != 0 or defs_r.len != 1) return null;
    const did = AstStore.get_slice(DefId, &env.store.def_ids, defs_r)[0];
    const d = env.def_of(did);
    if (env.def_params(did).len != 0 or d.body == invalid) return null;
    const fd = switch (env.node(d.body)) {
        .fcn_def => |f| f,
        else => return null,
    };
    if (fd.rec_name != d.name or fd.bounds.len != 1) return null;
    const b = AstStore.get_slice(ast.Bound, &env.store.bounds, fd.bounds)[0];
    if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return null;
    const t_name = env.str_ids(b.names)[0];
    const ps = switch (env.node(b.set_node)) {
        .op => |o| o,
        else => return null,
    };
    if (ps.kind != .powerset or ps.args.len != 1) return null;
    const s_node = env.node_ids(ps.args)[0];
    const bfa = switch (env.node(body)) {
        .fcn_apply => |fa| fa,
        else => return null,
    };
    const bargs = env.node_ids(bfa.args);
    if (bargs.len != 1 or !is_plain_ident(env, bfa.fcn, d.name)) return null;
    const s_id = switch (env.node(s_node)) {
        .ident => |i| if (i.module_alias == invalid) i.name else return null,
        else => return null,
    };
    if (!is_plain_ident(env, bargs[0], s_id)) return null;
    return match_rec_set_extrema_body(env, fd.body, d.name, t_name, s_node);
}

fn match_rec_set_extrema_body(
    env: *const ModelEnv,
    fbody: NodeId,
    f_name: StrId,
    t_name: StrId,
    s_node: NodeId,
) ?RecSetExtrema {
    assert(fbody != invalid and s_node != invalid);
    const ie = switch (env.node(fbody)) {
        .if_expr => |i| i,
        else => return null,
    };
    const co = switch (env.node(ie.cond)) {
        .op => |o| o,
        else => return null,
    };
    if (co.kind != .eq) return null;
    const ca = env.node_ids(co.args);
    if (ca.len != 2) return null;
    const is_t_empty = (is_plain_ident(env, ca[0], t_name) and is_empty_set_lit(env, ca[1])) or
        (is_plain_ident(env, ca[1], t_name) and is_empty_set_lit(env, ca[0]));
    if (!is_t_empty) return null;
    const il = switch (env.node(ie.else_br)) {
        .let_in => |l| l,
        else => return null,
    };
    if (il.insts.len != 0 or il.defs.len != 2) return null;
    const idids = AstStore.get_slice(DefId, &env.store.def_ids, il.defs);
    if (env.def_params(idids[0]).len != 0 or env.def_params(idids[1]).len != 0) return null;
    const dn = env.def_of(idids[0]);
    const dr = env.def_of(idids[1]);
    if (dn.body == invalid or dr.body == invalid) return null;
    const ch = switch (env.node(dn.body)) {
        .choose => |c| c,
        else => return null,
    };
    if (ch.bound.is_tuple or ch.bound.names.len != 1 or ch.bound.set_node == invalid) return null;
    if (!is_plain_ident(env, ch.bound.set_node, t_name)) return null;
    if (env.node(ch.body) != .bool_lit or !env.node(ch.body).bool_lit) return null;
    const rfa = switch (env.node(dr.body)) {
        .fcn_apply => |fa| fa,
        else => return null,
    };
    const rargs = env.node_ids(rfa.args);
    if (rargs.len != 1 or !is_plain_ident(env, rfa.fcn, f_name)) return null;
    const diff = switch (env.node(rargs[0])) {
        .op => |o| o,
        else => return null,
    };
    if (diff.kind != .set_diff) return null;
    const da = env.node_ids(diff.args);
    if (da.len != 2 or !is_plain_ident(env, da[0], t_name)) return null;
    const sing = switch (env.node(da[1])) {
        .op => |o| o,
        else => return null,
    };
    if (sing.kind != .set_enum) return null;
    const sa = env.node_ids(sing.args);
    if (sa.len != 1 or !is_plain_ident(env, sa[0], dn.name)) return null;
    const ib = switch (env.node(il.body)) {
        .if_expr => |i| i,
        else => return null,
    };
    const cmp_op = match_extrema_cmp(env, ib, dn.name, dr.name) orelse return null;
    return .{ .set_node = s_node, .base_node = ie.then_br, .cmp_op = cmp_op };
}

const MaskAnalyzer = struct {
    env: *ModelEnv,
    work: [512]MaskWork = undefined,
    wsp: usize = 0,
    bound: [128]StrId = undefined,
    bound_is_thunk: [128]bool = undefined,
    bsp: usize = 0,
    depth: u8 = 0,
    in_enabled: u8 = 0,
    visited_rec: [32]u64 = undefined,
    visited_rec_len: usize = 0,
    info: MaskInfo = .{},

    fn analyze(
        env: *ModelEnv,
        root: NodeId,
        root_env: u32,
        is_action: bool,
    ) MaskInfo {
        return analyze_inner(env, root, root_env, is_action, invalid);
    }

    fn analyze_with_bound(
        env: *ModelEnv,
        root: NodeId,
        root_env: u32,
        bound_name: StrId,
    ) MaskInfo {
        assert(bound_name != invalid);
        return analyze_inner(env, root, root_env, false, bound_name);
    }

    fn analyze_with_bounds(
        env: *ModelEnv,
        root: NodeId,
        root_env: u32,
        is_action: bool,
        bound_names: []const StrId,
    ) MaskInfo {
        assert(root != invalid);
        assert(root_env < env.cells.items.len);
        var a: MaskAnalyzer = .{ .env = env };
        if (bound_names.len > a.bound.len) {
            a.info.closed = false;
            a.info.pure_total = false;
            return a.info;
        }
        for (bound_names, 0..) |nm, k| {
            a.bound[k] = nm;
            a.bound_is_thunk[k] = false;
        }
        a.bsp = bound_names.len;
        return a.run_analyze(root, root_env, is_action);
    }

    fn analyze_inner(
        env: *ModelEnv,
        root: NodeId,
        root_env: u32,
        is_action: bool,
        bound_name: StrId,
    ) MaskInfo {
        assert(root != invalid and root_env < env.cells.items.len);
        const names: []const StrId = if (bound_name != invalid) &.{bound_name} else &.{};
        return analyze_with_bounds(env, root, root_env, is_action, names);
    }

    fn run_analyze(self: *MaskAnalyzer, root: NodeId, root_env: u32, is_action: bool) MaskInfo {
        assert(root != invalid and root_env < self.env.cells.items.len);
        const env = self.env;
        if (env.any_shadowed_ops != 0 or env.var_count() > max_mask_vars) {
            self.info.closed = false;
            self.info.pure_total = false;
        }
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        const saved_mark = if (env.frozen) env.mark_scratch() else null;
        defer if (saved_mark) |m| env.restore_scratch_env(m);
        self.push(.{
            .kind = if (is_action) .action else .expr,
            .node = root,
            .env = root_env,
            .primed = false,
        });
        var steps: u32 = 0;
        while (self.wsp > 0 and steps < 8192) : (steps += 1) {
            self.wsp -= 1;
            const w = self.work[self.wsp];
            switch (w.kind) {
                .pop_bound => self.bsp -= w.count,
                .pop_depth => self.depth -= 1,
                .pop_enabled => self.in_enabled -= 1,
                .unchanged => self.step_unchanged(w.node, w.env),
                .action => self.step_action(w.node, w.env),
                .expr => self.step_expr(w.node, w.env, w.primed),
            }
        }
        if (self.wsp > 0) self.mark_opaque();
        return self.info;
    }

    fn mark_opaque(self: *MaskAnalyzer) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        self.info.closed = false;
        self.info.pure_total = false;
        self.info.has_partial = true;
    }

    fn push(self: *MaskAnalyzer, w: MaskWork) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        if (self.wsp >= self.work.len) {
            self.mark_opaque();
            return;
        }
        self.work[self.wsp] = w;
        self.wsp += 1;
    }

    fn bound_thunk(self: *const MaskAnalyzer, name: StrId) ?bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_is_thunk[k];
        }
        return null;
    }

    fn is_bound(self: *const MaskAnalyzer, name: StrId) bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        return self.bound_thunk(name) != null;
    }

    fn push_bound_names(self: *MaskAnalyzer, names: []const StrId, is_thunk: bool) bool {
        assert(self.bsp <= self.bound.len);
        assert(names.len <= std.math.maxInt(u16));
        if (self.bsp + names.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.mark_opaque();
            return false;
        }
        for (names) |nm| {
            self.bound[self.bsp] = nm;
            self.bound_is_thunk[self.bsp] = is_thunk;
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    fn step_unchanged(self: *MaskAnalyzer, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e == .op and e.op.kind == .tuple) {
            for (self.env.node_ids(e.op.args)) |arg| {
                self.push(.{ .kind = .unchanged, .node = arg, .env = env });
            }
            return;
        }
        if (e == .ident) {
            if (self.resolve_var(e.ident.name, e.ident.module_alias, env)) |vi| {
                self.record_read(vi, false);
                return;
            }
        }
        if ((e == .ident or e == .apply) and self.depth < max_inline_depth and self.bsp == 0) {
            const exp = self.env.expand_goal(n, env) catch {
                self.mark_opaque();
                return;
            };
            if (exp) |ex| {
                if (ex.def != invalid and
                    (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
                {
                    if (self.env.def_impure.items[ex.def]) self.info.parallel_safe = false;
                    self.mark_opaque();
                    return;
                }
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .unchanged, .node = ex.node, .env = ex.env });
                return;
            }
        }
        self.mark_opaque();
        self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
    }

    fn step_action(self: *MaskAnalyzer, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .bool_lit => {},
            .op => |o| self.step_action_op(n, o.kind, self.env.node_ids(o.args), env),
            .if_expr => |i| {
                self.push(.{ .kind = .action, .node = i.else_br, .env = env });
                self.push(.{ .kind = .action, .node = i.then_br, .env = env });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = false });
            },
            .case_expr => |c| {
                if (c.other != invalid) {
                    self.push(.{ .kind = .action, .node = c.other, .env = env });
                }
                const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
                for (arms) |arm| {
                    self.push(.{ .kind = .action, .node = arm.body, .env = env });
                    self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = false });
                }
            },
            .label => |lb| self.push(.{ .kind = .action, .node = lb.body, .env = env }),
            .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, true, false),
            .quant => |q| self.step_quant(q.bounds, q.body, env, true, false),
            .ident, .apply => {
                if (self.try_expand_action_call(n, env)) return;
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
            else => {
                self.mark_opaque();
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
        }
    }

    fn step_action_op(
        self: *MaskAnalyzer,
        n: NodeId,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
    ) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (kind) {
            .and_op, .conj_list, .or_op, .disj_list => {
                for (args) |arg| self.push(.{ .kind = .action, .node = arg, .env = env });
            },
            .imp => {
                self.push(.{ .kind = .action, .node = args[1], .env = env });
                self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            },
            .unchanged => self.push(.{ .kind = .unchanged, .node = args[0], .env = env }),
            .box_act, .angle_act => {
                self.push(.{ .kind = .unchanged, .node = args[1], .env = env });
                self.push(.{ .kind = .action, .node = args[0], .env = env });
            },
            .cdot => {
                self.mark_opaque();
                return;
            },
            .eq, .in_set, .subseteq => {
                if (self.as_primed_var(args[0], env)) |vi| {
                    self.record_write(vi);
                    self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
                    return;
                }
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
            else => self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false }),
        }
    }

    fn try_expand_action_call(self: *MaskAnalyzer, n: NodeId, env: u32) bool {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        if (self.depth >= max_inline_depth) {
            self.mark_opaque();
            return true;
        }
        const name, const alias, const args_r = switch (self.env.node(n)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return false,
        };
        if (alias == invalid and self.is_bound(name)) return false;
        const args = self.env.node_ids(args_r);
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            self.mark_opaque();
            return true;
        };
        if (res.kind == .builtin) {
            const info = stdlib.table[res.builtin].info;
            if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
            return false;
        }
        if (res.kind == .sym and res.sym.kind == .def) {
            const d = res.sym.id;
            if (self.env.def_of(d).is_recursive or self.env.def_impure.items[d]) {
                self.mark_opaque();
                if (self.env.def_impure.items[d]) self.info.parallel_safe = false;
                return true;
            }
        }
        const exp = self.env.expand_goal(n, env) catch {
            self.mark_opaque();
            return true;
        };
        if (exp) |ex| {
            if (ex.def != invalid and
                (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
            {
                if (self.env.def_impure.items[ex.def]) self.info.parallel_safe = false;
                self.mark_opaque();
                return true;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .action, .node = ex.node, .env = ex.env });
            return true;
        }
        return false;
    }

    fn step_expr(self: *MaskAnalyzer, n: NodeId, env: u32, primed: bool) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |i| self.step_ref(i.name, i.module_alias, &.{}, env, primed),
            .apply => |a| self.step_ref(
                a.op_name,
                a.module_alias,
                self.env.node_ids(a.args),
                env,
                primed,
            ),
            .op => |o| self.step_expr_op(o.kind, self.env.node_ids(o.args), env, primed),
            .fcn_apply => |fa| {
                self.push(.{ .kind = .expr, .node = fa.fcn, .env = env, .primed = primed });
                for (self.env.node_ids(fa.args)) |a| {
                    self.push(.{ .kind = .expr, .node = a, .env = env, .primed = primed });
                }
            },
            .field_access => |fa| self.push(
                .{ .kind = .expr, .node = fa.rec, .env = env, .primed = primed },
            ),
            .if_expr => |i| {
                self.push(.{ .kind = .expr, .node = i.else_br, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = i.then_br, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = primed });
            },
            .case_expr => |c| self.step_case(c.arms, c.other, env, primed),
            .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, false, primed),
            .quant => |q| self.step_quant(q.bounds, q.body, env, false, primed),
            .choose => |c| {
                self.info.has_partial = true;
                self.step_single_bound(c.bound, c.body, env, primed);
            },
            .set_filter => |sf| self.step_single_bound(sf.bound, sf.pred, env, primed),
            .set_map => |sm| self.step_quant(sm.bounds, sm.elem, env, false, primed),
            .fcn_def => |fd| {
                if (fcn_is_self_recursive(self.env, fd)) self.mark_opaque();
                self.step_quant(fd.bounds, fd.body, env, false, primed);
            },
            .record, .record_set => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                for (fds) |fd| {
                    self.push(.{ .kind = .expr, .node = fd.node, .env = env, .primed = primed });
                }
            },
            .except => |ex| self.step_except(ex.base, ex.updates, env, primed),
            .label => |lb| self.push(
                .{ .kind = .expr, .node = lb.body, .env = env, .primed = primed },
            ),
            .lambda => |lb| self.step_lambda(lb.params, lb.body, env, primed),
            .apply_expr => |ae| {
                self.mark_opaque();
                self.push_args(self.env.node_ids(ae.args), env, primed);
                self.push(.{ .kind = .expr, .node = ae.callee, .env = env, .primed = primed });
            },
            .subexpr, .temporal_quant => {
                self.mark_opaque();
                self.info.parallel_safe = false;
            },
        }
    }

    fn step_case(
        self: *MaskAnalyzer,
        arms_r: ast.RangeSlice,
        other: NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(env < self.env.cells.items.len);
        assert(arms_r.len <= std.math.maxInt(u32));
        if (other != invalid) {
            self.push(.{ .kind = .expr, .node = other, .env = env, .primed = primed });
        } else {
            self.info.has_partial = true;
        }
        const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, arms_r);
        for (arms) |arm| {
            self.push(.{ .kind = .expr, .node = arm.body, .env = env, .primed = primed });
            self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = primed });
        }
    }

    fn step_expr_op(
        self: *MaskAnalyzer,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(env < self.env.cells.items.len);
        assert(args.len <= std.math.maxInt(u32));
        if (kind == .prime) {
            if (primed) self.mark_opaque();
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
            return;
        }
        if (kind == .cdot) {
            self.mark_opaque();
            return;
        }
        if (kind == .enabled) {
            if (primed or self.in_enabled > 0 or args.len != 1 or self.wsp + 2 > self.work.len) {
                self.mark_opaque();
                return;
            }
            self.in_enabled += 1;
            self.push(.{ .kind = .pop_enabled });
            self.push(.{ .kind = .action, .node = args[0], .env = env });
            return;
        }
        if (kind == .unchanged) {
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
            return;
        }
        if (kind == .box_act or kind == .angle_act) {
            if (primed) self.mark_opaque();
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
            self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = true });
            return;
        }
        if (kind == .div_floor or kind == .mod_op) self.info.has_partial = true;
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    }

    fn step_except(
        self: *MaskAnalyzer,
        base: NodeId,
        updates_r: ast.RangeSlice,
        env: u32,
        primed: bool,
    ) void {
        assert(base != invalid);
        assert(env < self.env.cells.items.len);
        self.push(.{ .kind = .expr, .node = base, .env = env, .primed = primed });
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        for (ups) |up| {
            self.push(.{ .kind = .expr, .node = up.value, .env = env, .primed = primed });
            const path = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                up.path,
            );
            for (path) |pe| {
                if (!pe.is_field) {
                    self.push(
                        .{ .kind = .expr, .node = pe.key_node, .env = env, .primed = primed },
                    );
                }
            }
        }
    }

    fn step_let(
        self: *MaskAnalyzer,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        if (insts_r.len > 0) {
            self.mark_opaque();
            self.info.parallel_safe = false;
            return;
        }
        if (!is_action) {
            if (match_rec_set_extrema(self.env, defs_r, body)) |ex| {
                self.push(.{ .kind = .expr, .node = ex.base_node, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = ex.set_node, .env = env, .primed = primed });
                return;
            }
        }
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        var names_buf: [32]StrId = undefined;
        if (dids.len > names_buf.len) {
            self.mark_opaque();
            return;
        }
        for (dids, 0..) |did, k| {
            const d = self.env.def_of(did);
            names_buf[k] = d.name;
            if (d.is_recursive or d.params.len > 0) self.mark_opaque();
        }
        if (!self.push_bound_names(names_buf[0..dids.len], true)) return;
        self.push(.{
            .kind = if (is_action) .action else .expr,
            .node = body,
            .env = env,
            .primed = primed,
        });
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.body != invalid) {
                self.push(.{ .kind = .expr, .node = d.body, .env = env, .primed = primed });
            }
        }
    }

    fn step_quant(
        self: *MaskAnalyzer,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var names_buf: [32]StrId = undefined;
        var nc: usize = 0;
        for (bs) |b| {
            const nms = self.env.str_ids(b.names);
            if (nc + nms.len > names_buf.len) {
                self.mark_opaque();
                return;
            }
            @memcpy(names_buf[nc .. nc + nms.len], nms);
            nc += nms.len;
        }
        if (self.push_bound_names(names_buf[0..nc], false)) {
            self.push(.{
                .kind = if (is_action) .action else .expr,
                .node = body,
                .env = env,
                .primed = primed,
            });
        }
        for (bs) |b| {
            if (b.set_node != invalid) {
                self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
            }
        }
    }

    fn step_single_bound(
        self: *MaskAnalyzer,
        b: ast.Bound,
        body: NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const nms = self.env.str_ids(b.names);
        if (self.push_bound_names(nms, false)) {
            self.push(.{ .kind = .expr, .node = body, .env = env, .primed = primed });
        }
        if (b.set_node != invalid) {
            self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
        }
    }

    fn step_ref(
        self: *MaskAnalyzer,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        if (alias == invalid) {
            if (self.bound_thunk(name)) |is_thunk| {
                self.push_args(args, env, primed);
                if (primed and is_thunk) self.mark_opaque();
                return;
            }
        }
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            self.push_args(args, env, primed);
            self.mark_opaque();
            return;
        };
        const is_fold = res.kind == .builtin and
            is_vm_fold_builtin(self.env, stdlib.table[res.builtin].info, args);
        self.push_args(if (is_fold) args[1..] else args, env, primed);
        switch (res.kind) {
            .local => self.step_local_ref(res.cell, primed),
            .value => {},
            .builtin => {
                const info = stdlib.table[res.builtin].info;
                if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
                if (info.id == .head or info.id == .tail or info.id == .sub_seq) {
                    self.info.has_partial = true;
                }
                if (!is_fold and !is_vm_pure_builtin(info) and info.kind != .constant) {
                    self.mark_opaque();
                }
            },
            .expr, .lambda => {
                if (self.depth >= max_inline_depth) {
                    self.mark_opaque();
                    if (res.kind == .lambda) self.info.parallel_safe = false;
                    return;
                }
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .expr, .node = res.node, .env = res.env, .primed = primed });
            },
            .sym => self.step_sym(res, env, primed),
            else => self.mark_opaque(),
        }
    }

    fn step_local_ref(self: *MaskAnalyzer, cell_idx: u32, primed: bool) void {
        assert(cell_idx < self.env.cells.items.len);
        assert(self.depth <= max_inline_depth);
        const cell = self.env.cells.items[cell_idx];
        if (cell.kind == .val) return;
        if (cell.kind == .thunk and self.depth < max_inline_depth) {
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .expr, .node = cell.a, .env = cell.b, .primed = primed });
            return;
        }
        if (primed) {
            self.mark_opaque();
            return;
        }
        if ((cell.kind == .let_val or cell.kind == .op_let) and self.depth < max_inline_depth) {
            const def = self.env.def_of(cell.a);
            if (def.body != invalid and !def.is_recursive) {
                self.step_local_let(cell.a, cell.b, false);
                return;
            }
        }
        self.mark_opaque();
    }

    fn step_lambda(
        self: *MaskAnalyzer,
        params_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        self.mark_opaque();
        const prms = AstStore.get_slice(ast.Param, &self.env.store.params, params_r);
        var names_buf: [32]StrId = undefined;
        if (prms.len > names_buf.len) {
            self.info.parallel_safe = false;
            return;
        }
        for (prms, 0..) |p, k| names_buf[k] = p.name;
        if (!self.push_bound_names(names_buf[0..prms.len], true)) {
            self.info.parallel_safe = false;
            return;
        }
        self.push(.{ .kind = .expr, .node = body, .env = env, .primed = primed });
    }

    fn push_args(self: *MaskAnalyzer, args: []const NodeId, env: u32, primed: bool) void {
        assert(env < self.env.cells.items.len);
        assert(args.len <= std.math.maxInt(u32));
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    }

    fn step_local_let(self: *MaskAnalyzer, d: DefId, env: u32, primed: bool) void {
        const def = self.env.def_of(d);
        assert(def.body != invalid);
        assert(env < self.env.cells.items.len);
        const prms = self.env.def_params(d);
        if (self.bsp + prms.len > self.bound.len) {
            self.mark_opaque();
            return;
        }
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        if (prms.len > 0) {
            self.push(.{ .kind = .pop_bound, .count = @intCast(prms.len) });
            for (prms) |p| {
                self.bound[self.bsp] = p.name;
                self.bound_is_thunk[self.bsp] = true;
                self.bsp += 1;
            }
        }
        self.push(.{ .kind = .expr, .node = def.body, .env = env, .primed = primed });
    }

    fn step_sym(self: *MaskAnalyzer, res: ModelEnv.Res, env: u32, primed: bool) void {
        assert(res.kind == .sym);
        assert(env < self.env.cells.items.len);
        switch (res.sym.kind) {
            .variable => {
                if (self.env.var_index.get(res.name)) |vi| {
                    self.record_read(vi, primed);
                } else self.mark_opaque();
            },
            .constant => {
                if (self.env.const_vals.get(res.name)) |ov| {
                    if (ov.val != none) return;
                    if (ov.table_len > 0) {
                        self.mark_opaque();
                        return;
                    }
                    if (ov.builtin != invalid) {
                        const info = stdlib.table[ov.builtin].info;
                        if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
                        if (info.kind == .impure or info.kind == .higher_order or
                            (!is_vm_pure_builtin(info) and info.kind != .constant))
                        {
                            self.mark_opaque();
                        }
                        return;
                    }
                    if (ov.def != invalid) {
                        self.step_def_sym(ov.def, self.env.over_scope(ov), primed);
                        return;
                    }
                    self.mark_opaque();
                }
            },
            .def => self.step_def_sym(res.sym.id, res.scope, primed),
            else => self.mark_opaque(),
        }
    }

    fn step_def_sym(self: *MaskAnalyzer, d: DefId, scope: u32, primed: bool) void {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes.items.len);
        var target_d = d;
        var target_scope = scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[target_d]) {
                self.info.parallel_safe = false;
                self.mark_opaque();
                return;
            }
            const ov = self.env.def_over.get(target_d) orelse break;
            if (ov.val != none) return;
            if (ov.table_len > 0) {
                self.mark_opaque();
                return;
            }
            if (ov.builtin != invalid) {
                const info = stdlib.table[ov.builtin].info;
                if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
                if (info.kind == .impure or info.kind == .higher_order or
                    (!is_vm_pure_builtin(info) and info.kind != .constant))
                {
                    self.mark_opaque();
                }
                return;
            }
            if (ov.def == invalid) {
                self.mark_opaque();
                return;
            }
            target_d = ov.def;
            target_scope = self.env.over_scope(ov);
        } else {
            self.mark_opaque();
            return;
        }
        if (self.depth >= max_inline_depth) {
            self.mark_opaque();
            return;
        }
        if (self.env.def_of(target_d).is_recursive) {
            const key = (@as(u64, target_d) << 32) | (@as(u64, target_scope) << 1) |
                @intFromBool(primed);
            for (self.visited_rec[0..self.visited_rec_len]) |seen| {
                if (seen == key) return;
            }
            if (self.visited_rec_len >= self.visited_rec.len) {
                self.mark_opaque();
                return;
            }
            self.visited_rec[self.visited_rec_len] = key;
            self.visited_rec_len += 1;
        }
        self.push_def_body(target_d, target_scope, primed);
    }

    fn push_def_body(self: *MaskAnalyzer, d: DefId, scope: u32, primed: bool) void {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes.items.len);
        const def = self.env.def_of(d);
        if (def.body == invalid) {
            self.mark_opaque();
            return;
        }
        const prms = self.env.def_params(d);
        var pnames: [16]StrId = undefined;
        if (prms.len > pnames.len) {
            self.mark_opaque();
            return;
        }
        for (prms, 0..) |p, k| {
            if (p.arity != 0) {
                self.mark_opaque();
                return;
            }
            pnames[k] = p.name;
        }
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        if (prms.len > 0) {
            if (!self.push_bound_names(pnames[0..prms.len], true)) return;
        }
        const denv = self.env.scopes.items[scope].root;
        self.push(.{ .kind = .expr, .node = def.body, .env = denv, .primed = primed });
    }

    fn resolve_var(self: *MaskAnalyzer, name: StrId, alias: StrId, env: u32) ?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        var cur_name = name;
        var cur_alias = alias;
        var cur_env = env;
        var hop: u32 = 0;
        while (hop < 16) : (hop += 1) {
            if (cur_alias == invalid and self.is_bound(cur_name)) return null;
            const res = self.env.resolve_ref(cur_name, cur_alias, cur_env, &.{}) catch return null;
            if (res.kind == .sym and res.sym.kind == .variable) {
                return self.env.var_index.get(res.name);
            }
            if (res.kind == .expr) {
                const e = self.env.node(res.node);
                if (e == .ident) {
                    cur_name = e.ident.name;
                    cur_alias = e.ident.module_alias;
                    cur_env = res.env;
                    continue;
                }
            }
            return null;
        }
        return null;
    }

    fn as_primed_var(self: *MaskAnalyzer, n: NodeId, env: u32) ?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        return self.resolve_var(ie.ident.name, ie.ident.module_alias, env);
    }

    fn record_read(self: *MaskAnalyzer, vi: u32, primed: bool) void {
        assert(vi < self.env.var_count());
        assert(self.wsp <= self.work.len);
        if (vi >= max_mask_vars) {
            self.info.closed = false;
            return;
        }
        const bit = @as(u64, 1) << @intCast(vi);
        if (primed) {
            if (self.in_enabled == 0) self.info.read_nxt |= bit;
        } else {
            self.info.read_cur |= bit;
        }
    }

    fn record_write(self: *MaskAnalyzer, vi: u32) void {
        assert(vi < self.env.var_count());
        assert(self.wsp <= self.work.len);
        if (self.in_enabled > 0) return;
        if (vi >= max_mask_vars) {
            self.info.closed = false;
            return;
        }
        self.info.write |= @as(u64, 1) << @intCast(vi);
    }
};

// ==================================================================== bytecode compiler

const LexBindKind = enum(u8) { slot, const_val, thunk, let_def, op_lambda, op_def, rec_fcn };

const LexBind = struct {
    name: StrId,
    kind: LexBindKind,
    prev: u16 = 0,
    slot: u16 = 0,
    cache_slot: u16 = invalid_u16,
    aux: u8 = 0,
    val: ValueId = none,
    node: NodeId = invalid,
    env: u32 = invalid,
    bind_base: u16 = 0,
    def_id: DefId = invalid,
};

const FlatBound = struct {
    set_slot: u16,
    val_slot: u16,
    arity: u8,
    is_domain: bool = false,
    names: ast.RangeSlice,
    name_idx: u16,
};

const TaskKind = enum(u8) {
    expr,
    action,
    enabled_guard,
    field_proj,
    fcn_self_update,
    fcn_self_update_br,
    set_empty_cmp,
    set_empty_cup,
    pop_binds,
    pop_local,
    pop_depth,
    pop_fbounds,
    finish_inst_cache,
    finish_thunk_ret,
    emit_let_thunks,
    except_var,
    assign_rhs,
    emit_call_def,
    emit_load_local,
    emit_load_const,
    emit_store_local,
    emit_eval_enabled,
    beta_fcn,
    ho_seq,
    in_filter,
    quant_filter,
    fold_filter,
    set_filter_pair,
    unroll_quant,
    quant_hoist,
    quant_one_point,
    emit_guard_check,
    emit_cmp_guard,
    emit_load_cur_var,
    emit_narrow_check,
    action_second_bound,
};

const OnePointCtx = struct {
    is_forall: bool,
    bound_name: StrId,
    set_node: NodeId,
    eq_node: NodeId,
    eq_env: u32,
    eq_bind: u16,
    body_node: NodeId,
    body_env: u32,
    bind_limit: u16,
    saved_local: u16 = 0,
    set_slot: u16 = 0,
    val_slot: u16 = 0,
    skip_pc: u32 = 0,
    bind_base: u32 = 0,
};

const QuantHoistGuard = struct {
    node: NodeId,
    env: u32,
    bind_limit: u16,
};

const QuantHoistCtx = struct {
    guards: [4]QuantHoistGuard = undefined,
    n_guards: u8 = 0,
    is_forall: bool = false,
    quant_node: NodeId = invalid,
    quant_env: u32 = 0,
    bind_limit: u16 = 0,
};

const BetaFcnCtx = struct {
    fd_bounds: ast.RangeSlice,
    fd_body: NodeId,
    fd_env: u32,
    fd_bl: u16,
    call_env: u32,
    call_bl: u16,
    args_r: ast.RangeSlice,
    n_args: u8,
    n_bounds: u8,
    saved_local: u16 = 0,
    arg_base: u16 = 0,
    set_slot: u16 = 0,
    arg_cursor: u8 = 0,
    empty_cmp: u8 = 0,
};

const HoSeqKind = enum(u8) {
    select_seq,
    select_in_seq,
    select_last_in_seq,
    sort_seq,
    set_to_sort_seq,
};

const HoSeqCtx = struct {
    kind: HoSeqKind,
    seq_node: NodeId,
    op_kind: enum(u8) { lambda, def_ref },
    op_node: NodeId = invalid,
    op_def: DefId = invalid,
    op_env: u32 = invalid,
    op_bl: u16 = 0,
    call_env: u32 = invalid,
    call_bl: u16 = 0,
    primed: bool = false,
    saved_local: u16 = 0,
    slot0: u16 = 0,
    slot1: u16 = 0,
    patch_pc: u32 = 0,
    body_rel: u16 = 0,
    bind_base: u32 = 0,
};

const UnrollQuantCtx = struct {
    is_forall: bool,
    is_action: bool,
    n_vars: u8,
    names: [2]StrId,
    sets: [2]ValueId,
    lens: [2]u16,
    total: u16,
    idx: u16 = 0,
    choice_pc: u32 = 0,
    body: NodeId,
    env: u32,
    bind_limit: u16,
    patch_base: u32,
};

const FoldFilterCtx = struct {
    is_set: bool,
    bin_op: Op,
    base_node: NodeId,
    fun_node: NodeId,
    outer_env: u32,
    outer_bind: u16,
    fvar: u32,
    sf_name: StrId,
    sf_set: NodeId,
    sf_pred: NodeId,
    sf_env: u32,
    sf_bind: u16,
    saved_local: u16 = 0,
    acc_slot: u16 = 0,
    ipc: u32 = 0,
    loop_pc: u16 = 0,
    bind_base: u32 = 0,
};

const QuantFilterCtx = struct {
    is_forall: bool,
    is_pair: bool,
    outer_name: StrId,
    outer_body: NodeId,
    outer_env: u32,
    outer_bind: u16,
    sf_name: StrId,
    sf_set: NodeId,
    sf_pred: NodeId,
    sf_env: u32,
    sf_bind: u16,
    key_node: NodeId = invalid,
    edge_node: NodeId = invalid,
    saved_local: u16 = 0,
    val_slot: u16 = 0,
    set_slot: u16 = 0,
    init_pc: u32 = 0,
    body_rel: u16 = 0,
    skip_pc: u32 = 0,
    bind_base: u32 = 0,
};

const SetFilterPairCtx = struct {
    has_exists: bool,
    vset_node: NodeId,
    key_or_s_node: NodeId,
    edge_node: NodeId,
    env: u32,
    bind_limit: u16,
    primed: bool,
    saved_local: u16 = 0,
    vset_slot: u16 = 0,
    eset_slot: u16 = 0,
    v_slot: u16 = 0,
    c_slot: u16 = 0,
};

const ThunkPatch = struct {
    slot: u16,
    pc: u32,
};

const InstCacheEntry = struct {
    node: NodeId,
    env: u32,
    primed: bool,
    slot: u16,
};

const EnvThunkEntry = struct {
    cell: u32,
    node: NodeId,
    env: u32,
    slot: u16,
    pc: u32 = none,
};

const FlatExceptUpdate = struct {
    path_start: u32,
    path_len: u8,
    value: NodeId,
};

const ExceptVarCtx = struct {
    var_idx: u16,
    ubase: u32,
    uend: u32,
    pbase: u32,
};

const Task = struct {
    kind: TaskKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    lazy: bool = false,
    enum_const_set: bool = false,
    step: u16 = 0,
    aux1: u32 = 0,
    aux2: u32 = 0,
    aux3: u32 = 0,
    aux4: u32 = 0,
    slot: u16 = 0,
    bind_limit: u16 = 0,
};

const Compiler = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    code: std.ArrayList(Inst) = .empty,
    spans: std.ArrayList(NodeId) = .empty,
    consts: std.ArrayList(ValueId) = .empty,
    def_keys: std.ArrayList(u64) = .empty,
    field_names: std.ArrayList(StrId) = .empty,
    tasks: std.ArrayList(Task) = .empty,
    binds: std.ArrayList(LexBind) = .empty,
    patches: std.ArrayList(u32) = .empty,
    thunk_patches: std.ArrayList(ThunkPatch) = .empty,
    flat_bounds: std.ArrayList(FlatBound) = .empty,
    qf_ctxs: std.ArrayList(QuantFilterCtx) = .empty,
    ff_ctxs: std.ArrayList(FoldFilterCtx) = .empty,
    sfp_ctxs: std.ArrayList(SetFilterPairCtx) = .empty,
    unroll_ctxs: std.ArrayList(UnrollQuantCtx) = .empty,
    beta_ctxs: std.ArrayList(BetaFcnCtx) = .empty,
    ho_ctxs: std.ArrayList(HoSeqCtx) = .empty,
    qh_ctxs: std.ArrayList(QuantHoistCtx) = .empty,
    op_ctxs: std.ArrayList(OnePointCtx) = .empty,
    flat_except_ups: std.ArrayList(FlatExceptUpdate) = .empty,
    flat_except_paths: std.ArrayList(ast.ExceptPathElem) = .empty,
    ev_ctxs: std.ArrayList(ExceptVarCtx) = .empty,
    inv_clauses: std.ArrayList(CompiledInvClause) = .empty,
    range_sets: std.ArrayList(ValueId) = .empty,
    rec_defs: std.ArrayList(CompiledDef) = .empty,
    ps_filters: std.ArrayList(PowersetFilter) = .empty,
    dead_ranges: std.ArrayList(DeadRange) = .empty,
    unit_dead_start: usize = 0,
    var_subset_univ: [max_mask_vars]ValueId = .{none} ** max_mask_vars,
    inst_cache: [max_inst_cache]InstCacheEntry = undefined,
    inst_cache_len: u16 = 0,
    inst_cache_enabled: bool = false,
    env_thunks: [max_env_thunks]EnvThunkEntry = undefined,
    env_thunk_len: u16 = 0,
    env_thunk_enabled: bool = false,
    allow_const_fold: bool = true,
    in_enabled_def: bool = false,
    next_local: u16 = 0,
    max_unit_local: u16 = 0,
    inline_depth: u8 = 0,
    aborted: bool = false,
    assigned_mask: u64 = 0,
    all_assigned: bool = true,
    allow_nxt_reads: bool = false,
    is_action_unit: bool = false,
    has_set_def_thunks: bool = false,
    unit_code_start: usize = 0,

    fn model_has_set_def_thunks(env: *const ModelEnv) bool {
        assert(env.frozen);
        assert(env.def_level.items.len == env.store.defs.items.len);
        for (env.store.defs.items, 0..) |def, i| {
            const d: DefId = @intCast(i);
            if (env.def_level.items[i] != 1 or env.def_impure.items[i]) continue;
            if (def.body == invalid or def.is_recursive) continue;
            if (env.def_params(d).len != 0) continue;
            const bn = env.node(def.body);
            if (bn == .set_filter or bn == .set_map) return true;
        }
        return false;
    }

    fn init(gpa: std.mem.Allocator, env: *ModelEnv) Compiler {
        assert(env.frozen);
        assert(env.pool.consistent());
        return .{
            .gpa = gpa,
            .env = env,
            .has_set_def_thunks = model_has_set_def_thunks(env),
        };
    }

    fn deinit(self: *Compiler) void {
        assert(self.code.items.len == self.spans.items.len);
        assert(self.next_local <= max_unit_locals);
        inline for (.{
            &self.code,          &self.spans,       &self.consts,          &self.def_keys,
            &self.field_names,   &self.tasks,       &self.binds,           &self.patches,
            &self.thunk_patches, &self.flat_bounds, &self.qf_ctxs,         &self.ff_ctxs,
            &self.sfp_ctxs,      &self.unroll_ctxs, &self.beta_ctxs,       &self.ho_ctxs,
            &self.qh_ctxs,       &self.op_ctxs,     &self.flat_except_ups, &self.flat_except_paths,
            &self.ev_ctxs,       &self.inv_clauses, &self.range_sets,      &self.rec_defs,
            &self.ps_filters,    &self.dead_ranges,
        }) |list| list.deinit(self.gpa);
    }

    fn compile_model(self: *Compiler) error{OutOfMemory}!CompiledModel {
        assert(self.env.frozen);
        assert(self.code.items.len == 0);
        const env = self.env;
        var parallel_safe = env.any_shadowed_ops == 0 and
            env.possible.items.len == 0 and
            env.postconditions.items.len == 0;
        const invs = try self.compile_preds(env.invariants.items, false, true, &parallel_safe);
        errdefer self.gpa.free(invs);
        const cons = try self.compile_preds(env.constraints.items, false, false, &parallel_safe);
        errdefer self.gpa.free(cons);
        const acons = try self.compile_preds(
            env.action_constraints.items,
            true,
            false,
            &parallel_safe,
        );
        errdefer self.gpa.free(acons);
        const imps = try self.compile_preds(env.implied_actions.items, true, false, &parallel_safe);
        errdefer self.gpa.free(imps);
        var view_c: ?CompiledPred = null;
        if (env.view) |vp| {
            view_c = try self.compile_one_pred(vp, false, false, null, &parallel_safe);
        }
        const acts = try self.compile_actions(&parallel_safe);
        errdefer self.gpa.free(acts);
        if (env.symmetry) |sp| {
            const mi = MaskAnalyzer.analyze(env, sp.node, sp.env, false);
            if (!mi.parallel_safe) parallel_safe = false;
        }
        for (env.init_preds.items) |ip| {
            const mi = MaskAnalyzer.analyze(env, ip.node, ip.env, true);
            if (!mi.parallel_safe) parallel_safe = false;
        }
        try self.compile_pending_rec_defs();
        return self.finish_model(invs, cons, acons, imps, view_c, acts, parallel_safe);
    }

    fn finish_model(
        self: *Compiler,
        invs: []CompiledPred,
        cons: []CompiledPred,
        acons: []CompiledPred,
        imps: []CompiledPred,
        view_c: ?CompiledPred,
        acts: []CompiledAction,
        parallel_safe: bool,
    ) error{OutOfMemory}!CompiledModel {
        assert(self.code.items.len == self.spans.items.len);
        assert(self.range_sets.items.len <= packed_row.max_range_caches);
        const inv_masks = build_var_inv_masks(invs);
        const code = try self.code.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(code);
        const spans = try self.spans.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(spans);
        const consts = try self.consts.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(consts);
        const def_keys = try self.def_keys.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(def_keys);
        const fields = try self.field_names.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(fields);
        const clauses = try self.inv_clauses.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(clauses);
        const rsets = try self.range_sets.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(rsets);
        const rmasks = build_range_var_masks(clauses);
        const rec_defs = try self.rec_defs.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(rec_defs);
        const ps_filters = try self.ps_filters.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(ps_filters);
        const dead_ranges = try self.dead_ranges.toOwnedSlice(self.gpa);
        return .{
            .code = code,
            .spans = spans,
            .consts = consts,
            .def_keys = def_keys,
            .field_names = fields,
            .invariants = invs,
            .constraints = cons,
            .action_constraints = acons,
            .implied_actions = imps,
            .view = view_c,
            .actions = acts,
            .inv_clauses = clauses,
            .range_sets = rsets,
            .range_var_masks = rmasks,
            .rec_defs = rec_defs,
            .ps_filters = ps_filters,
            .dead_ranges = dead_ranges,
            .var_read_inv_mask = inv_masks.var_inv,
            .var_subset_univ = self.var_subset_univ,
            .inv_always_check_mask = inv_masks.always_mask,
            .parallel_safe = parallel_safe,
        };
    }

    fn build_var_inv_masks(invs: []const CompiledPred) struct {
        var_inv: [64]u64,
        always_mask: u64,
    } {
        assert(invs.len <= std.math.maxInt(u32));
        var var_inv: [64]u64 = .{0} ** 64;
        var always_mask: u64 = 0;
        for (invs, 0..) |inv, j| {
            if (j >= 64) break;
            const jbit = @as(u64, 1) << @intCast(j);
            if (!inv.masks_closed or !inv.is_pure_total) {
                always_mask |= jbit;
            } else {
                var m = inv.read_cur_mask;
                while (m != 0) {
                    const v: u6 = @intCast(@ctz(m));
                    var_inv[v] |= jbit;
                    m &= m - 1;
                }
            }
        }
        return .{ .var_inv = var_inv, .always_mask = always_mask };
    }

    fn build_range_var_masks(
        clauses: []const CompiledInvClause,
    ) [packed_row.max_range_caches]u64 {
        assert(clauses.len <= std.math.maxInt(u32));
        var rmasks: [packed_row.max_range_caches]u64 = .{0} ** packed_row.max_range_caches;
        for (clauses) |cl| {
            if (cl.range_cache_idx < packed_row.max_range_caches and cl.target_var < 64) {
                rmasks[cl.range_cache_idx] |= (@as(u64, 1) << @intCast(cl.target_var));
            }
        }
        assert(rmasks.len == packed_row.max_range_caches);
        return rmasks;
    }

    fn compile_live_atoms(
        self: *Compiler,
        specs: []const LiveAtomSpec,
    ) error{OutOfMemory}!LiveCompiled {
        assert(self.env.frozen);
        assert(self.code.items.len == 0);
        const plans = try self.gpa.alloc(LiveAtomPlan, specs.len);
        errdefer self.gpa.free(plans);
        for (specs, 0..) |sp, k| {
            plans[k] = try self.compile_one_live_atom(sp);
        }
        try self.compile_pending_rec_defs();
        const code = try self.code.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(code);
        const spans = try self.spans.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(spans);
        const consts = try self.consts.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(consts);
        const def_keys = try self.def_keys.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(def_keys);
        const fields = try self.field_names.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(fields);
        const rec_defs = try self.rec_defs.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(rec_defs);
        const ps_filters = try self.ps_filters.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(ps_filters);
        const dead_ranges = try self.dead_ranges.toOwnedSlice(self.gpa);
        return .{
            .model = .{
                .code = code,
                .spans = spans,
                .consts = consts,
                .def_keys = def_keys,
                .field_names = fields,
                .rec_defs = rec_defs,
                .ps_filters = ps_filters,
                .dead_ranges = dead_ranges,
            },
            .atoms = plans,
        };
    }

    fn compile_one_live_atom(self: *Compiler, sp: LiveAtomSpec) error{OutOfMemory}!LiveAtomPlan {
        assert(self.env.frozen);
        assert(self.code.items.len == self.spans.items.len);
        var plan: LiveAtomPlan = .{};
        if (sp.kind == .skip or sp.node == invalid or sp.env >= self.env.cells.items.len) {
            return plan;
        }
        if (sp.kind == .enabled) {
            if (self.env.var_count() > max_mask_vars) return plan;
            if (self.env.scopes.items[self.env.scope_of(sp.env)].inst != invalid) return plan;
            const en = self.env.node(sp.node);
            if (en != .op or en.op.kind != .enabled or en.op.args.len != 1) return plan;
            const inner_id = self.env.node_ids(en.op.args)[0];
            const inner = self.env.node(inner_id);
            const act_node: NodeId = if (inner == .op and inner.op.kind == .angle_act and
                inner.op.args.len == 2)
            blk: {
                const aargs = self.env.node_ids(inner.op.args);
                const vlen_opt = self.env.resolve_unchanged_vars(
                    aargs[1],
                    sp.env,
                    &plan.changed_vars,
                ) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    return plan;
                };
                plan.changed_len = vlen_opt orelse return plan;
                break :blk aargs[0];
            } else blk: {
                plan.enabled_plain = true;
                break :blk inner_id;
            };
            const mi = MaskAnalyzer.analyze(self.env, act_node, sp.env, true);
            if (!mi.parallel_safe) return plan;
            const entry = try self.compile_unit_action(act_node, sp.env);
            if (entry != invalid_pc) {
                plan.entry = entry;
                plan.is_enabled = true;
            }
            self.env.reset_scratch();
            return plan;
        }
        const allow_nxt = sp.kind == .action_pred;
        const mi = MaskAnalyzer.analyze(self.env, sp.node, sp.env, allow_nxt);
        if (!mi.parallel_safe) return plan;
        plan.entry = try self.compile_unit_expr(sp.node, sp.env, allow_nxt, true);
        self.env.reset_scratch();
        return plan;
    }

    const SeenClause = struct { node: NodeId, env: u32 };

    fn compile_preds(
        self: *Compiler,
        preds: []const eval.Pred,
        allow_nxt: bool,
        dedup_clauses: bool,
        parallel_safe: *bool,
    ) error{OutOfMemory}![]CompiledPred {
        assert(self.code.items.len == self.spans.items.len);
        assert(preds.len <= std.math.maxInt(u32));
        const out = try self.gpa.alloc(CompiledPred, preds.len);
        var seen: std.ArrayList(SeenClause) = .empty;
        defer seen.deinit(self.gpa);
        for (preds, 0..) |p, k| {
            out[k] = try self.compile_one_pred(
                p,
                allow_nxt,
                true,
                if (dedup_clauses) &seen else null,
                parallel_safe,
            );
        }
        return out;
    }

    fn compile_one_pred(
        self: *Compiler,
        p: eval.Pred,
        allow_nxt: bool,
        want_bool: bool,
        seen: ?*std.ArrayList(SeenClause),
        parallel_safe: *bool,
    ) error{OutOfMemory}!CompiledPred {
        assert(p.node != invalid);
        assert(p.env < self.env.cells.items.len);
        const mi = MaskAnalyzer.analyze(self.env, p.node, p.env, false);
        if (!mi.parallel_safe) parallel_safe.* = false;
        var cp: CompiledPred = .{
            .source_node = p.node,
            .read_cur_mask = mi.read_cur,
            .read_nxt_mask = mi.read_nxt,
            .masks_closed = mi.closed,
            .is_pure_total = mi.pure_total,
        };
        if (self.env.any_shadowed_ops != 0 or !mi.parallel_safe) return cp;
        cp.entry = try self.compile_unit_expr(p.node, p.env, allow_nxt, want_bool);
        if (cp.entry != invalid_pc) {
            cp.code_len = @as(u32, @intCast(self.code.items.len)) - cp.entry;
        }
        if (!allow_nxt and want_bool and cp.entry != invalid_pc and
            cp.masks_closed and cp.is_pure_total)
        {
            try self.compile_pred_clauses(&cp, p.node, p.env, seen);
        }
        self.env.reset_scratch();
        return cp;
    }

    const ClauseItem = struct {
        node: NodeId,
        env: u32,
        q_arity: u8 = 0,
        q_names: [2]StrId = .{ invalid, invalid },
        q_doms: [2]ValueId = .{ none, none },
        q_span: NodeId = invalid,
    };

    fn unwrap_pure_node(self: *Compiler, root: NodeId, root_env: u32) ClauseItem {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var cur: ClauseItem = .{ .node = root, .env = root_env };
        var hops: u32 = 0;
        while (hops < 8) : (hops += 1) {
            const e = self.env.node(cur.node);
            if (e == .label) {
                cur.node = e.label.body;
                continue;
            }
            if (e == .ident) {
                if (self.resolve_var_id(e.ident.name, e.ident.module_alias, cur.env) != null) {
                    return cur;
                }
                const exp = self.env.expand_goal(cur.node, cur.env) catch return cur;
                if (exp) |ex| {
                    if (ex.def != invalid and
                        (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
                    {
                        return cur;
                    }
                    cur = .{ .node = ex.node, .env = ex.env };
                    continue;
                }
            }
            return cur;
        }
        return cur;
    }

    fn collect_pred_conjuncts(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        out: *[32]ClauseItem,
    ) ?usize {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var stk: [64]ClauseItem = undefined;
        var sp: usize = 1;
        stk[0] = .{ .node = root, .env = root_env };
        var count: usize = 0;
        var hops: u32 = 0;
        while (sp > 0 and hops < 128) : (hops += 1) {
            sp -= 1;
            const cur = self.unwrap_pure_node(stk[sp].node, stk[sp].env);
            const e = self.env.node(cur.node);
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                const args = self.env.node_ids(e.op.args);
                if (args.len == 0 or sp + args.len > stk.len) return null;
                var k = args.len;
                while (k > 0) : (sp += 1) {
                    k -= 1;
                    stk[sp] = .{ .node = args[k], .env = cur.env };
                }
                continue;
            }
            if (count >= out.len) return null;
            out[count] = cur;
            count += 1;
        }
        if (sp > 0 or count == 0) return null;
        return count;
    }

    fn eval_promoted_const(
        self: *Compiler,
        node: NodeId,
        env_id: u32,
    ) error{OutOfMemory}!?ValueId {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        const mi = MaskAnalyzer.analyze(self.env, node, env_id, false);
        if (!mi.parallel_safe or !mi.closed or !mi.pure_total or
            mi.read_cur != 0 or mi.read_nxt != 0) return null;
        const raw = (try eval_const_node(self.env, node, env_id)) orelse return null;
        if (!safe_to_promote_const(&self.env.pool, raw, false)) return null;
        return self.env.pool.promote(raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => blk: {
                self.env.pool.err_msg.clearRetainingCapacity();
                break :blk null;
            },
        };
    }

    fn intern_range_set(self: *Compiler, rset: ValueId) error{OutOfMemory}!u16 {
        assert(rset != none and !ValuePool.is_scratch(rset));
        assert(self.range_sets.items.len <= packed_row.max_range_caches);
        for (self.range_sets.items, 0..) |existing, i| {
            if (existing == rset) return @intCast(i);
        }
        if (self.range_sets.items.len >= packed_row.max_range_caches) return invalid_u16;
        const idx: u16 = @intCast(self.range_sets.items.len);
        try self.range_sets.append(self.gpa, rset);
        return idx;
    }

    fn has_seen_clause(seen: []const SeenClause, node: NodeId, env: u32) bool {
        assert(node != invalid);
        assert(seen.len <= 1024);
        for (seen) |sc| {
            if (sc.node == node and sc.env == env) return true;
        }
        return false;
    }

    fn try_split_forall_conj(
        self: *Compiler,
        it: ClauseItem,
        out: *[32]ClauseItem,
        count: *usize,
    ) error{OutOfMemory}!bool {
        assert(it.q_arity == 0 and it.node != invalid);
        assert(count.* <= out.len);
        const qp = self.extract_forall_parts(it) orelse return false;
        const dom1 = (try self.eval_promoted_const(qp.sets[0].node, qp.sets[0].env)) orelse
            return false;
        if (!self.env.pool.is_set(dom1) or !self.env.pool.enumerable(dom1)) return false;
        var dom2: ValueId = none;
        if (qp.arity == 2) {
            dom2 = (try self.eval_promoted_const(qp.sets[1].node, qp.sets[1].env)) orelse
                return false;
            if (!self.env.pool.is_set(dom2) or !self.env.pool.enumerable(dom2)) return false;
        }
        var sub: [32]ClauseItem = undefined;
        const sn = self.collect_pred_conjuncts(qp.body.node, qp.body.env, &sub) orelse return false;
        if (sn < 2 or count.* + sn > out.len) return false;
        var all_mask: u64 = 0;
        var sub_masks: [32]u64 = .{0} ** 32;
        for (sub[0..sn], 0..) |s, si| {
            const smi = MaskAnalyzer.analyze_with_bounds(
                self.env,
                s.node,
                s.env,
                false,
                qp.names[0..qp.arity],
            );
            if (!smi.parallel_safe or !smi.closed or !smi.pure_total) return false;
            sub_masks[si] = smi.read_cur;
            all_mask |= smi.read_cur;
        }
        var n_narrow: usize = 0;
        for (sub_masks[0..sn]) |sm| {
            if (sm != all_mask) n_narrow += 1;
        }
        if (n_narrow < 2) return false;
        for (sub[0..sn]) |s| {
            out[count.*] = .{
                .node = s.node,
                .env = s.env,
                .q_arity = qp.arity,
                .q_names = qp.names,
                .q_doms = .{ dom1, dom2 },
                .q_span = it.node,
            };
            count.* += 1;
        }
        return true;
    }

    fn compile_unit_forall_const(
        self: *Compiler,
        body: NodeId,
        body_env: u32,
        names: []const StrId,
        doms: []const ValueId,
        span: NodeId,
    ) error{OutOfMemory}!u32 {
        assert(body != invalid and names.len >= 1 and names.len <= 2);
        assert(doms.len == names.len and span != invalid);
        self.reset_unit(false, false);
        const entry: u32 = @intCast(self.code.items.len);
        var init_pcs: [2]u32 = undefined;
        var body_rels: [2]u16 = undefined;
        var head: u16 = 0;
        for (names, 0..) |nm, k| {
            const slot = self.alloc_locals(1) orelse return self.rollback_unit();
            const cid = (try self.intern_const(doms[k])) orelse return self.rollback_unit();
            _ = try self.emit(.{ .op = .load_const, .a = cid }, span);
            init_pcs[k] = try self.emit(.{ .op = .quant_init, .flags = 1, .a = slot }, span);
            body_rels[k] = self.rel_pc();
            head = (try self.push_bind(.{
                .name = nm,
                .kind = .slot,
                .slot = slot,
                .prev = head,
            })) orelse return self.rollback_unit();
        }
        try self.push_task(.{ .kind = .expr, .node = body, .env = body_env, .bind_limit = head });
        try self.run_tasks();
        if (self.aborted) return self.rollback_unit();
        var k: usize = names.len;
        while (k > 0) {
            k -= 1;
            const npc = try self.emit(.{ .op = .quant_next, .flags = 1, .b = body_rels[k] }, span);
            const end_rel = self.rel_pc();
            self.code.items[init_pcs[k]].b = end_rel;
            self.code.items[npc].a = end_rel;
        }
        _ = try self.emit(.{ .op = .ret_bool }, body);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn expand_pred_items(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        out: *[32]ClauseItem,
    ) error{OutOfMemory}!?usize {
        assert(root != invalid and root_env < self.env.cells.items.len);
        var raw: [32]ClauseItem = undefined;
        const rn = self.collect_pred_conjuncts(root, root_env, &raw) orelse return null;
        var count: usize = 0;
        for (raw[0..rn]) |it| {
            if (try self.try_split_forall_conj(it, out, &count)) continue;
            if (count >= out.len) return null;
            out[count] = it;
            count += 1;
        }
        assert(count <= out.len);
        return count;
    }

    fn compile_one_clause_item(
        self: *Compiler,
        it: ClauseItem,
        any_special: *bool,
    ) error{OutOfMemory}!?CompiledInvClause {
        assert(it.node != invalid);
        assert(it.q_arity <= 2);
        const cmi = if (it.q_arity > 0)
            MaskAnalyzer.analyze_with_bounds(
                self.env,
                it.node,
                it.env,
                false,
                it.q_names[0..it.q_arity],
            )
        else
            MaskAnalyzer.analyze(self.env, it.node, it.env, false);
        if (!cmi.parallel_safe or !cmi.closed or !cmi.pure_total) return null;
        const centry = if (it.q_arity > 0)
            try self.compile_unit_forall_const(
                it.node,
                it.env,
                it.q_names[0..it.q_arity],
                it.q_doms[0..it.q_arity],
                it.q_span,
            )
        else
            try self.compile_unit_expr(it.node, it.env, false, true);
        if (centry == invalid_pc) return null;
        const clen: u32 = @as(u32, @intCast(self.code.items.len)) - centry;
        var cl: CompiledInvClause = .{
            .entry = centry,
            .code_len = clen,
            .read_cur_mask = cmi.read_cur,
            .masks_closed = true,
            .is_pure_total = true,
        };
        if (it.q_arity > 0) {
            if (try self.match_forall_parts_clause(
                &cl,
                .{ .node = it.node, .env = it.env },
                it.q_arity,
                it.q_names,
                it.q_doms[0],
                it.q_doms[1],
            )) any_special.* = true;
        } else if (try self.match_fcn_set_clause(&cl, it)) {
            any_special.* = true;
        } else if (try self.match_subset_univ_clause(&cl, it)) {
            any_special.* = true;
        } else if (try self.match_forall_fcn_clause(&cl, it)) {
            any_special.* = true;
        } else if (try self.match_forall_set_grow_clause(&cl, it)) {
            any_special.* = true;
        }
        return cl;
    }

    fn compile_pred_clauses(
        self: *Compiler,
        cp: *CompiledPred,
        root: NodeId,
        root_env: u32,
        seen: ?*std.ArrayList(SeenClause),
    ) error{OutOfMemory}!void {
        assert(cp.entry != invalid_pc);
        assert(cp.masks_closed and cp.is_pure_total);
        var items: [32]ClauseItem = undefined;
        const n = (try self.expand_pred_items(root, root_env, &items)) orelse return;
        const base = self.inv_clauses.items.len;
        var any_special = false;
        var skipped: usize = 0;
        for (items[0..n]) |it| {
            if (seen) |sv| {
                if (it.q_arity == 0 and has_seen_clause(sv.items, it.node, it.env)) {
                    skipped += 1;
                    continue;
                }
            }
            const cl = (try self.compile_one_clause_item(it, &any_special)) orelse {
                self.inv_clauses.shrinkRetainingCapacity(base);
                return;
            };
            try self.inv_clauses.append(self.gpa, cl);
        }
        if (seen) |sv| {
            for (items[0..n]) |it| {
                if (it.q_arity == 0 and sv.items.len < 1024 and
                    !has_seen_clause(sv.items, it.node, it.env))
                {
                    try sv.append(self.gpa, .{ .node = it.node, .env = it.env });
                }
            }
        }
        const added = self.inv_clauses.items.len - base;
        if (added == 0 and skipped > 0) {
            cp.all_covered = true;
            return;
        }
        if (added == 1 and skipped == 0 and !any_special) {
            self.inv_clauses.shrinkRetainingCapacity(base);
            return;
        }
        cp.clause_start = @intCast(base);
        cp.clause_len = @intCast(added);
    }

    fn match_fcn_set_clause(
        self: *Compiler,
        cl: *CompiledInvClause,
        it: ClauseItem,
    ) error{OutOfMemory}!bool {
        assert(cl.entry != invalid_pc);
        assert(it.node != invalid);
        const e = self.env.node(it.node);
        if (e != .op or e.op.kind != .in_set) return false;
        const args = self.env.node_ids(e.op.args);
        if (args.len != 2) return false;
        const lhs = self.unwrap_pure_node(args[0], it.env);
        const le = self.env.node(lhs.node);
        if (le != .ident) return false;
        const vi = self.resolve_var_id(le.ident.name, le.ident.module_alias, lhs.env) orelse
            return false;
        if (vi >= max_mask_vars) return false;
        const rhs = self.unwrap_pure_node(args[1], it.env);
        const re = self.env.node(rhs.node);
        if (re != .op or re.op.kind != .fcn_set) return false;
        const fargs = self.env.node_ids(re.op.args);
        if (fargs.len != 2) return false;
        const dom1 = (try self.eval_promoted_const(fargs[0], rhs.env)) orelse return false;
        const inner = self.unwrap_pure_node(fargs[1], rhs.env);
        const ie = self.env.node(inner.node);
        if (ie == .op and ie.op.kind == .fcn_set) {
            const f2 = self.env.node_ids(ie.op.args);
            if (f2.len == 2) {
                if (try self.eval_promoted_const(f2[0], inner.env)) |dom2| {
                    if (try self.eval_promoted_const(f2[1], inner.env)) |rset| {
                        cl.kind = .fcn_set2;
                        cl.target_var = @intCast(vi);
                        cl.dom1 = dom1;
                        cl.dom2 = dom2;
                        cl.range_set = rset;
                        cl.range_cache_idx = try self.intern_range_set(rset);
                        return true;
                    }
                }
            }
        }
        const rset = (try self.eval_promoted_const(fargs[1], rhs.env)) orelse return false;
        cl.kind = .fcn_set1;
        cl.target_var = @intCast(vi);
        cl.dom1 = dom1;
        cl.range_set = rset;
        cl.range_cache_idx = try self.intern_range_set(rset);
        return true;
    }

    fn bounded_set_upper(pool: *const ValuePool, root: ValueId, cap: u64) ?u64 {
        assert(root != none);
        assert(cap > 0);
        var stk: [64]ValueId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var total: u64 = 0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 256) : (steps += 1) {
            sp -= 1;
            const id = stk[sp];
            const e = pool.get(id);
            switch (e.tag) {
                .cup => {
                    if (sp + 2 > stk.len) return null;
                    stk[sp] = e.a;
                    stk[sp + 1] = e.b;
                    sp += 2;
                },
                .diff, .cap => {
                    if (sp + 1 > stk.len) return null;
                    stk[sp] = e.a;
                    sp += 1;
                },
                .union_set => {
                    if (sp + e.n > stk.len) return null;
                    for (0..e.n) |k| {
                        stk[sp] = pool.kid(id, @intCast(k));
                        sp += 1;
                    }
                },
                else => {
                    const sz = pool.known_size(id);
                    if (sz < 0) return null;
                    const u: u64 = @intCast(sz);
                    if (u > cap or total + u > cap) return null;
                    total += u;
                },
            }
        }
        return if (sp == 0) total else null;
    }

    fn eval_promoted_const_set(
        self: *Compiler,
        node: NodeId,
        env_id: u32,
        max_elems: u16,
    ) error{OutOfMemory}!?ValueId {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        const mi = MaskAnalyzer.analyze(self.env, node, env_id, false);
        if (!mi.parallel_safe or !mi.closed or !mi.pure_total or
            mi.read_cur != 0 or mi.read_nxt != 0) return null;
        const raw = (try eval_const_node(self.env, node, env_id)) orelse return null;
        if (!self.env.pool.is_set(raw) or !self.env.pool.enumerable(raw)) return null;
        const ub = bounded_set_upper(&self.env.pool, raw, max_elems) orelse return null;
        if (ub == 0) return null;
        const en = self.env.pool.elems(raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.env.pool.err_msg.clearRetainingCapacity();
                return null;
            },
        };
        const cnt = self.env.pool.elem_count(en);
        if (cnt == 0 or cnt > max_elems) return null;
        return self.env.pool.promote(en) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => blk: {
                self.env.pool.err_msg.clearRetainingCapacity();
                break :blk null;
            },
        };
    }

    fn match_subset_univ_clause(
        self: *Compiler,
        cl: *CompiledInvClause,
        it: ClauseItem,
    ) error{OutOfMemory}!bool {
        assert(cl.entry != invalid_pc);
        assert(it.node != invalid);
        const e = self.env.node(it.node);
        if (e != .op or (e.op.kind != .in_set and e.op.kind != .subseteq)) return false;
        const args = self.env.node_ids(e.op.args);
        if (args.len != 2) return false;
        const lhs = self.unwrap_pure_node(args[0], it.env);
        const le = self.env.node(lhs.node);
        if (le != .ident) return false;
        const vi = self.resolve_var_id(le.ident.name, le.ident.module_alias, lhs.env) orelse
            return false;
        if (vi >= max_mask_vars) return false;
        var u_node = args[1];
        var u_env = it.env;
        if (e.op.kind == .in_set) {
            const rhs = self.unwrap_pure_node(args[1], it.env);
            const re = self.env.node(rhs.node);
            if (re != .op or re.op.kind != .powerset) return false;
            const pargs = self.env.node_ids(re.op.args);
            if (pargs.len != 1) return false;
            u_node = pargs[0];
            u_env = rhs.env;
        }
        const u_set = (try self.eval_promoted_const_set(
            u_node,
            u_env,
            packed_row.max_bitset_elems,
        )) orelse return false;
        cl.kind = .subset_univ;
        cl.target_var = @intCast(vi);
        cl.range_set = u_set;
        const prev = self.var_subset_univ[vi];
        if (prev == none or self.env.pool.get(u_set).n < self.env.pool.get(prev).n) {
            self.var_subset_univ[vi] = u_set;
        }
        return true;
    }

    const QuantParts = struct {
        arity: u8,
        names: [2]StrId,
        sets: [2]ClauseItem,
        body: ClauseItem,
    };

    fn extract_forall_parts(self: *Compiler, it: ClauseItem) ?QuantParts {
        assert(it.node != invalid);
        assert(it.env < self.env.cells.items.len);
        const e = self.env.node(it.node);
        if (e != .quant or !e.quant.is_forall) return null;
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, e.quant.bounds);
        if (bs.len == 1) {
            const b = bs[0];
            if (b.is_tuple or b.set_node == invalid) return null;
            const nms = self.env.str_ids(b.names);
            if (nms.len == 2) {
                if (nms[0] == nms[1]) return null;
                return .{
                    .arity = 2,
                    .names = .{ nms[0], nms[1] },
                    .sets = .{
                        .{ .node = b.set_node, .env = it.env },
                        .{ .node = b.set_node, .env = it.env },
                    },
                    .body = .{ .node = e.quant.body, .env = it.env },
                };
            }
            if (nms.len != 1) return null;
            const b2 = self.unwrap_pure_node(e.quant.body, it.env);
            const e2 = self.env.node(b2.node);
            if (e2 == .quant and e2.quant.is_forall) {
                const bs2 = AstStore.get_slice(ast.Bound, &self.env.store.bounds, e2.quant.bounds);
                if (bs2.len == 1 and !bs2[0].is_tuple and bs2[0].set_node != invalid) {
                    const nms2 = self.env.str_ids(bs2[0].names);
                    if (nms2.len == 1 and nms2[0] != nms[0]) {
                        return .{
                            .arity = 2,
                            .names = .{ nms[0], nms2[0] },
                            .sets = .{
                                .{ .node = b.set_node, .env = it.env },
                                .{ .node = bs2[0].set_node, .env = b2.env },
                            },
                            .body = .{ .node = e2.quant.body, .env = b2.env },
                        };
                    }
                }
            }
            return .{
                .arity = 1,
                .names = .{ nms[0], invalid },
                .sets = .{ .{ .node = b.set_node, .env = it.env }, .{ .node = invalid, .env = 0 } },
                .body = .{ .node = e.quant.body, .env = it.env },
            };
        }
        if (bs.len == 2) {
            if (bs[0].is_tuple or bs[1].is_tuple or
                bs[0].set_node == invalid or bs[1].set_node == invalid) return null;
            const n0 = self.env.str_ids(bs[0].names);
            const n1 = self.env.str_ids(bs[1].names);
            if (n0.len != 1 or n1.len != 1 or n0[0] == n1[0]) return null;
            return .{
                .arity = 2,
                .names = .{ n0[0], n1[0] },
                .sets = .{
                    .{ .node = bs[0].set_node, .env = it.env },
                    .{ .node = bs[1].set_node, .env = it.env },
                },
                .body = .{ .node = e.quant.body, .env = it.env },
            };
        }
        return null;
    }

    fn promote_small_enum_set(self: *Compiler, raw: ValueId, cap: u32) error{OutOfMemory}!?ValueId {
        assert(raw != none and cap > 0);
        const pool = &self.env.pool;
        if (!pool.is_set(raw) or !pool.enumerable(raw)) return null;
        const ub = bounded_set_upper(pool, raw, cap) orelse return null;
        if (ub == 0) return null;
        const en = pool.elems(raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                pool.err_msg.clearRetainingCapacity();
                return null;
            },
        };
        const cnt = pool.elem_count(en);
        if (cnt == 0 or cnt > cap) return null;
        return pool.promote(en) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => blk: {
                pool.err_msg.clearRetainingCapacity();
                break :blk null;
            },
        };
    }

    fn match_forall_parts_clause(
        self: *Compiler,
        cl: *CompiledInvClause,
        body: ClauseItem,
        arity: u8,
        in_names: [2]StrId,
        in_dom1: ValueId,
        in_dom2: ValueId,
    ) error{OutOfMemory}!bool {
        assert(cl.entry != invalid_pc and body.node != invalid);
        assert(arity == 1 or arity == 2);
        const tgt = self.find_indexed_target(body, arity, in_names) orelse return false;
        var names = in_names;
        var dom1 = in_dom1;
        var dom2 = in_dom2;
        if (arity == 2 and tgt.is_pair) {
            const d1 = (try self.promote_small_enum_set(dom1, 32)) orelse return false;
            const d2 = (try self.promote_small_enum_set(dom2, 32)) orelse return false;
            if (@as(u32, self.env.pool.get(d1).n) * @as(u32, self.env.pool.get(d2).n) < 25) {
                return false;
            }
            const single = try self.compile_unit_expr_with_locals(body.node, body.env, names[0..2]);
            if (single == invalid_pc) return false;
            cl.kind = .forall_pair;
            cl.single_entry = single;
            cl.single_len = @as(u32, @intCast(self.code.items.len)) - single;
            cl.target_var = tgt.var_idx;
            cl.target_mask = tgt.target_mask;
            cl.target_mask2 = tgt.target_mask2;
            cl.other_read_mask = cl.read_cur_mask & ~(tgt.target_mask | tgt.target_mask2);
            cl.dom1 = d1;
            cl.dom2 = d2;
            cl.value_only = false;
            return true;
        }
        if (arity == 2 and tgt.swapped) {
            const tn = names[0];
            names[0] = names[1];
            names[1] = tn;
            const td = dom1;
            dom1 = dom2;
            dom2 = td;
        }
        if (arity == 1 and @popCount(tgt.target_mask) > 1) {
            const ub = bounded_set_upper(&self.env.pool, dom1, 64) orelse 0;
            if (ub < 5) return false;
        }
        const single = try self.compile_unit_expr_with_locals(body.node, body.env, names[0..arity]);
        if (single == invalid_pc) return false;
        cl.kind = if (arity == 1) .forall_fcn1 else .forall_fcn2;
        cl.single_entry = single;
        cl.single_len = @as(u32, @intCast(self.code.items.len)) - single;
        cl.target_var = tgt.var_idx;
        const tmask = if (arity == 1) tgt.target_mask else (@as(u64, 1) << @intCast(tgt.var_idx));
        cl.target_mask = tmask;
        cl.other_read_mask = cl.read_cur_mask & ~tmask;
        cl.dom1 = dom1;
        cl.dom2 = dom2;
        cl.value_only = tgt.value_only and cl.other_read_mask == 0 and @popCount(tmask) == 1;
        return true;
    }

    fn match_forall_fcn_clause(
        self: *Compiler,
        cl: *CompiledInvClause,
        it: ClauseItem,
    ) error{OutOfMemory}!bool {
        assert(cl.entry != invalid_pc);
        assert(it.node != invalid);
        const qp = self.extract_forall_parts(it) orelse return false;
        const dom1 = (try self.eval_promoted_const(qp.sets[0].node, qp.sets[0].env)) orelse
            return false;
        var dom2: ValueId = none;
        if (qp.arity == 2) {
            dom2 = (try self.eval_promoted_const(qp.sets[1].node, qp.sets[1].env)) orelse
                return false;
        }
        return self.match_forall_parts_clause(cl, qp.body, qp.arity, qp.names, dom1, dom2);
    }

    fn body_is_mono_wrt_vars(
        self: *Compiler,
        body: NodeId,
        env_id: u32,
        bound_name: StrId,
        other_mask: u64,
    ) bool {
        assert(body != invalid and env_id < self.env.cells.items.len);
        assert(bound_name != invalid and self.env.frozen);
        if (other_mask == 0) return true;
        var items: [32]ClauseItem = undefined;
        const n = self.collect_pred_conjuncts(body, env_id, &items) orelse return false;
        for (items[0..n]) |c| {
            const mi = MaskAnalyzer.analyze_with_bound(self.env, c.node, c.env, bound_name);
            if (!mi.closed or !mi.pure_total) return false;
            if ((mi.read_cur & other_mask) == 0) continue;
            const ce = self.env.node(c.node);
            if (ce != .op or (ce.op.kind != .subseteq and ce.op.kind != .in_set)) return false;
            const ca = self.env.node_ids(ce.op.args);
            if (ca.len != 2) return false;
            const lmi = MaskAnalyzer.analyze_with_bound(self.env, ca[0], c.env, bound_name);
            if (!lmi.closed or (lmi.read_cur & other_mask) != 0) return false;
            const rhs = self.unwrap_pure_node(ca[1], c.env);
            const re = self.env.node(rhs.node);
            if (re != .ident) return false;
            const wvi = self.resolve_var_id(re.ident.name, re.ident.module_alias, rhs.env) orelse
                return false;
            if (wvi >= max_mask_vars) return false;
        }
        return true;
    }

    fn match_forall_set_grow_clause(
        self: *Compiler,
        cl: *CompiledInvClause,
        it: ClauseItem,
    ) error{OutOfMemory}!bool {
        assert(cl.entry != invalid_pc);
        assert(it.node != invalid);
        const qp = self.extract_forall_parts(it) orelse return false;
        if (qp.arity != 1) return false;
        const sn = self.unwrap_pure_node(qp.sets[0].node, qp.sets[0].env);
        var vi: u32 = invalid;
        var excl: ValueId = none;
        switch (self.env.node(sn.node)) {
            .ident => |id| {
                vi = self.resolve_var_id(id.name, id.module_alias, sn.env) orelse return false;
            },
            .op => |o| {
                if (o.kind != .set_diff) return false;
                const da = self.env.node_ids(o.args);
                if (da.len != 2) return false;
                const lhs = self.unwrap_pure_node(da[0], sn.env);
                const le = self.env.node(lhs.node);
                if (le != .ident) return false;
                vi = self.resolve_var_id(le.ident.name, le.ident.module_alias, lhs.env) orelse
                    return false;
                excl = (try self.eval_promoted_const(da[1], sn.env)) orelse return false;
            },
            else => return false,
        }
        if (vi >= max_mask_vars) return false;
        const other = cl.read_cur_mask & ~(@as(u64, 1) << @intCast(vi));
        if (!self.body_is_mono_wrt_vars(qp.body.node, qp.body.env, qp.names[0], other)) {
            return false;
        }
        const single = try self.compile_unit_expr_with_locals(
            qp.body.node,
            qp.body.env,
            qp.names[0..1],
        );
        if (single == invalid_pc) return false;
        cl.kind = .forall_set_grow;
        cl.single_entry = single;
        cl.single_len = @as(u32, @intCast(self.code.items.len)) - single;
        cl.target_var = @intCast(vi);
        cl.other_read_mask = other;
        cl.dom1 = excl;
        return true;
    }

    fn compile_unit_expr_with_locals(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        names: []const StrId,
    ) error{OutOfMemory}!u32 {
        assert(root != invalid and names.len >= 1 and names.len <= 2);
        assert(root_env < self.env.cells.items.len);
        self.reset_unit(false, false);
        const entry: u32 = @intCast(self.code.items.len);
        const has_hdr = try self.begin_unit_top_cache(root_env, root);
        var head: u16 = 0;
        for (names, 0..) |nm, k| {
            head = (try self.push_bind(.{
                .name = nm,
                .kind = .slot,
                .prev = head,
                .slot = @intCast(k),
            })) orelse return self.rollback_unit();
        }
        self.next_local = @intCast(names.len);
        self.max_unit_local = self.next_local;
        try self.push_task(.{
            .kind = .expr,
            .node = root,
            .env = root_env,
            .primed = false,
            .bind_limit = head,
        });
        try self.run_tasks();
        if (self.aborted) return self.rollback_unit();
        try self.finish_unit_top_cache(entry, has_hdr, root);
        if (self.aborted) return self.rollback_unit();
        _ = try self.emit(.{ .op = .ret_bool }, root);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    const IndexedTarget = struct {
        var_idx: u16,
        target_mask: u64 = 0,
        target_mask2: u64 = 0,
        is_pair: bool = false,
        swapped: bool = false,
        value_only: bool = false,
    };
    const IdxWork = struct {
        kind: enum(u8) { expr, pop_shadow, pop_depth },
        node: NodeId = invalid,
        env: u32 = 0,
        count: u16 = 0,
    };

    const IdxWalker = struct {
        c: *Compiler,
        root_env: u32,
        arity: u8,
        names: [2]StrId,
        work: [128]IdxWork = undefined,
        wsp: usize = 0,
        shadow: [64]StrId = undefined,
        ssp: usize = 0,
        depth: u8 = 0,
        indexed_mask: u64 = 0,
        swapped_mask: u64 = 0,
        idx1_mask: u64 = 0,
        idx2_mask: u64 = 0,
        unindexed_mask: u64 = 0,
        uses_key_directly: bool = false,

        fn is_shadowed(self: *const IdxWalker, nm: StrId) bool {
            assert(nm != invalid);
            assert(self.ssp <= self.shadow.len);
            for (self.shadow[0..self.ssp]) |s| {
                if (s == nm) return true;
            }
            return false;
        }

        fn push(self: *IdxWalker, w: IdxWork) void {
            assert(self.wsp <= self.work.len);
            if (self.wsp >= self.work.len) {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
            self.work[self.wsp] = w;
            self.wsp += 1;
        }

        fn matches_arg(self: *const IdxWalker, arg: NodeId, env: u32, idx: u8) bool {
            assert(arg != invalid and idx < self.arity);
            const target = self.names[idx];
            if (self.is_shadowed(target)) return false;
            const e = self.c.env.node(arg);
            if (e != .ident or e.ident.module_alias != invalid) return false;
            if (e.ident.name == target) return true;
            if (env != self.root_env) {
                const res = self.c.env.resolve_ref(
                    e.ident.name,
                    invalid,
                    env,
                    &.{},
                ) catch return false;
                if (res.kind == .expr and res.env == self.root_env) {
                    const re = self.c.env.node(res.node);
                    return re == .ident and re.ident.module_alias == invalid and
                        re.ident.name == target;
                }
            }
            return false;
        }

        fn try_match_fcn_apply(self: *IdxWalker, fa: anytype, env: u32) bool {
            assert(fa.fcn != invalid);
            assert(self.arity == 1 or self.arity == 2);
            const args = self.c.env.node_ids(fa.args);
            if (args.len != 1) return false;
            if (self.arity == 1) {
                const fe = self.c.env.node(fa.fcn);
                if (fe != .ident) return false;
                if (fe.ident.module_alias == invalid and
                    (fe.ident.name == self.names[0] or self.is_shadowed(fe.ident.name)))
                {
                    return false;
                }
                const vi = self.c.resolve_var_id(
                    fe.ident.name,
                    fe.ident.module_alias,
                    env,
                ) orelse return false;
                if (vi >= max_mask_vars or !self.matches_arg(args[0], env, 0)) return false;
                self.indexed_mask |= @as(u64, 1) << @intCast(vi);
                return true;
            }
            const fe = self.c.env.node(fa.fcn);
            if (fe == .ident) {
                if (fe.ident.module_alias == invalid and
                    (fe.ident.name == self.names[0] or fe.ident.name == self.names[1] or
                        self.is_shadowed(fe.ident.name)))
                {
                    return false;
                }
                const vi = self.c.resolve_var_id(
                    fe.ident.name,
                    fe.ident.module_alias,
                    env,
                ) orelse return false;
                if (vi >= max_mask_vars) return false;
                const bit = @as(u64, 1) << @intCast(vi);
                if (self.matches_arg(args[0], env, 0)) {
                    self.idx1_mask |= bit;
                    return true;
                }
                if (self.matches_arg(args[0], env, 1)) {
                    self.idx2_mask |= bit;
                    return true;
                }
                return false;
            }
            if (fe != .fcn_apply) return false;
            const args1 = self.c.env.node_ids(fe.fcn_apply.args);
            if (args1.len != 1) return false;
            const be = self.c.env.node(fe.fcn_apply.fcn);
            if (be != .ident) return false;
            const vi = self.c.resolve_var_id(
                be.ident.name,
                be.ident.module_alias,
                env,
            ) orelse return false;
            if (vi >= max_mask_vars) return false;
            if (self.matches_arg(args1[0], env, 0) and self.matches_arg(args[0], env, 1)) {
                self.indexed_mask |= @as(u64, 1) << @intCast(vi);
                return true;
            }
            if (self.matches_arg(args1[0], env, 1) and self.matches_arg(args[0], env, 0)) {
                self.swapped_mask |= @as(u64, 1) << @intCast(vi);
                return true;
            }
            return false;
        }

        fn push_bounds_and_body(
            self: *IdxWalker,
            bs: []const ast.Bound,
            body: NodeId,
            env: u32,
        ) void {
            assert(body != invalid);
            var added: u16 = 0;
            for (bs) |b| {
                const nms = self.c.env.str_ids(b.names);
                if (self.ssp + added + nms.len > self.shadow.len) {
                    self.unindexed_mask = std.math.maxInt(u64);
                    return;
                }
                @memcpy(self.shadow[self.ssp + added ..][0..nms.len], nms);
                added += @intCast(nms.len);
            }
            self.ssp += added;
            self.push(.{ .kind = .pop_shadow, .count = added });
            self.push(.{ .kind = .expr, .node = body, .env = env });
            for (bs) |b| {
                if (b.set_node != invalid) {
                    self.push(.{ .kind = .expr, .node = b.set_node, .env = env });
                }
            }
        }

        fn step_expr(self: *IdxWalker, n: NodeId, env: u32) void {
            assert(n != invalid);
            assert(env < self.c.env.cells.items.len);
            switch (self.c.env.node(n)) {
                .bool_lit, .int_lit, .str_lit, .at_val => {},
                .ident => |id| self.step_ident(n, id.name, id.module_alias, env),
                .apply => |a| self.expand_ref(n, env, self.c.env.node_ids(a.args)),
                .op => |o| for (self.c.env.node_ids(o.args)) |arg| {
                    self.push(.{ .kind = .expr, .node = arg, .env = env });
                },
                .fcn_apply => |fa| {
                    if (self.try_match_fcn_apply(fa, env)) return;
                    self.push(.{ .kind = .expr, .node = fa.fcn, .env = env });
                    for (self.c.env.node_ids(fa.args)) |a| {
                        self.push(.{ .kind = .expr, .node = a, .env = env });
                    }
                },
                .field_access => |fa| self.push(.{ .kind = .expr, .node = fa.rec, .env = env }),
                .if_expr => |i| {
                    self.push(.{ .kind = .expr, .node = i.else_br, .env = env });
                    self.push(.{ .kind = .expr, .node = i.then_br, .env = env });
                    self.push(.{ .kind = .expr, .node = i.cond, .env = env });
                },
                .case_expr => |c| {
                    if (c.other != invalid) {
                        self.push(.{ .kind = .expr, .node = c.other, .env = env });
                    }
                    const arms = AstStore.get_slice(
                        ast.CaseArm,
                        &self.c.env.store.case_arms,
                        c.arms,
                    );
                    for (arms) |arm| {
                        self.push(.{ .kind = .expr, .node = arm.body, .env = env });
                        self.push(.{ .kind = .expr, .node = arm.guard, .env = env });
                    }
                },
                .quant => |q| self.push_bounds_and_body(
                    AstStore.get_slice(ast.Bound, &self.c.env.store.bounds, q.bounds),
                    q.body,
                    env,
                ),
                .choose => |c| self.push_bounds_and_body(&.{c.bound}, c.body, env),
                .set_filter => |sf| self.push_bounds_and_body(&.{sf.bound}, sf.pred, env),
                .set_map => |sm| self.push_bounds_and_body(
                    AstStore.get_slice(ast.Bound, &self.c.env.store.bounds, sm.bounds),
                    sm.elem,
                    env,
                ),
                .record, .record_set => |r| {
                    const fds = AstStore.get_slice(ast.FieldNode, &self.c.env.store.field_nodes, r);
                    for (fds) |fd| self.push(.{ .kind = .expr, .node = fd.node, .env = env });
                },
                .let_in => |l| self.step_let(l, env),
                .label => |lb| self.push(.{ .kind = .expr, .node = lb.body, .env = env }),
                else => self.unindexed_mask = std.math.maxInt(u64),
            }
        }

        fn step_let(self: *IdxWalker, l: anytype, env: u32) void {
            assert(l.body != invalid);
            assert(env < self.c.env.cells.items.len);
            if (l.insts.len != 0) {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
            const dids = AstStore.get_slice(DefId, &self.c.env.store.def_ids, l.defs);
            if (self.ssp + dids.len > self.shadow.len) {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
            for (dids) |did| {
                const d = self.c.env.def_of(did);
                if (d.is_recursive or d.body == invalid or self.c.env.def_params(did).len != 0) {
                    self.unindexed_mask = std.math.maxInt(u64);
                    return;
                }
            }
            var added: u16 = 0;
            for (dids) |did| {
                self.shadow[self.ssp + added] = self.c.env.def_of(did).name;
                added += 1;
            }
            self.ssp += added;
            self.push(.{ .kind = .pop_shadow, .count = added });
            self.push(.{ .kind = .expr, .node = l.body, .env = env });
            for (dids) |did| {
                self.push(.{ .kind = .expr, .node = self.c.env.def_of(did).body, .env = env });
            }
        }

        fn step_ident(self: *IdxWalker, n: NodeId, name: StrId, alias: StrId, env: u32) void {
            assert(n != invalid and name != invalid);
            if (alias == invalid) {
                if (self.is_shadowed(name)) return;
                if (name == self.names[0] or (self.arity == 2 and name == self.names[1])) {
                    self.uses_key_directly = true;
                    return;
                }
            }
            if (self.c.resolve_var_id(name, alias, env)) |vi| {
                if (vi < max_mask_vars) {
                    self.unindexed_mask |= @as(u64, 1) << @intCast(vi);
                } else {
                    self.unindexed_mask = std.math.maxInt(u64);
                }
                return;
            }
            self.expand_ref(n, env, &.{});
        }

        fn expand_ref(self: *IdxWalker, n: NodeId, env: u32, args: []const NodeId) void {
            assert(n != invalid);
            assert(self.depth <= max_inline_depth);
            for (args) |a| self.push(.{ .kind = .expr, .node = a, .env = env });
            if (self.depth >= 6) {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
            const exp = self.c.env.expand_goal(n, env) catch {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            };
            if (exp) |ex| {
                if (ex.def != invalid and
                    (self.c.env.def_of(ex.def).is_recursive or self.c.env.def_impure.items[ex.def]))
                {
                    self.unindexed_mask = std.math.maxInt(u64);
                    return;
                }
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .expr, .node = ex.node, .env = ex.env });
            }
        }
    };

    fn find_indexed_target(
        self: *Compiler,
        body: ClauseItem,
        arity: u8,
        names: [2]StrId,
    ) ?IndexedTarget {
        assert(body.node != invalid and (arity == 1 or arity == 2));
        assert(body.env < self.env.cells.items.len);
        var w: IdxWalker = .{
            .c = self,
            .root_env = body.env,
            .arity = arity,
            .names = names,
        };
        w.push(.{ .kind = .expr, .node = body.node, .env = body.env });
        var steps: u32 = 0;
        const all_bad = std.math.maxInt(u64);
        while (w.wsp > 0 and steps < 512 and w.unindexed_mask != all_bad) : (steps += 1) {
            w.wsp -= 1;
            const cur = w.work[w.wsp];
            switch (cur.kind) {
                .expr => w.step_expr(cur.node, cur.env),
                .pop_shadow => w.ssp -= cur.count,
                .pop_depth => w.depth -= 1,
            }
        }
        if (w.wsp > 0 or w.unindexed_mask == std.math.maxInt(u64)) return null;
        const bad2 = w.unindexed_mask | w.idx1_mask | w.idx2_mask;
        if (arity == 1) {
            const good = w.indexed_mask & ~w.unindexed_mask;
            if (good != 0) {
                return .{
                    .var_idx = @intCast(@ctz(good)),
                    .target_mask = good,
                    .value_only = !w.uses_key_directly,
                };
            }
            return null;
        }
        const good = w.indexed_mask & ~bad2;
        if (good != 0) {
            return .{
                .var_idx = @intCast(@ctz(good)),
                .target_mask = @as(u64, 1) << @intCast(@ctz(good)),
                .swapped = false,
                .value_only = !w.uses_key_directly,
            };
        }
        const good_sw = w.swapped_mask & ~bad2;
        if (good_sw != 0) {
            return .{
                .var_idx = @intCast(@ctz(good_sw)),
                .target_mask = @as(u64, 1) << @intCast(@ctz(good_sw)),
                .swapped = true,
                .value_only = !w.uses_key_directly,
            };
        }
        const bad1 = w.unindexed_mask | w.indexed_mask | w.swapped_mask;
        const g1 = w.idx1_mask & ~bad1;
        const g2 = w.idx2_mask & ~bad1;
        if ((g1 | g2) != 0) {
            return .{
                .var_idx = @intCast(@ctz(g1 | g2)),
                .target_mask = g1,
                .target_mask2 = g2,
                .is_pair = true,
            };
        }
        return null;
    }

    fn compile_actions(
        self: *Compiler,
        parallel_safe: *bool,
    ) error{OutOfMemory}![]CompiledAction {
        assert(self.code.items.len == self.spans.items.len);
        const acts = self.env.actions.items;
        assert(acts.len <= std.math.maxInt(u32));
        const out = try self.gpa.alloc(CompiledAction, acts.len);
        for (acts, 0..) |a, ai| {
            const mi = MaskAnalyzer.analyze(self.env, a.node, a.env, true);
            if (!mi.parallel_safe) parallel_safe.* = false;
            var ca: CompiledAction = .{
                .action_id = @intCast(ai),
                .read_cur_mask = mi.read_cur,
                .read_nxt_mask = mi.read_nxt,
                .write_mask = mi.write,
                .masks_closed = mi.closed,
                .is_pure_total = mi.pure_total,
            };
            if (self.env.any_shadowed_ops == 0 and mi.parallel_safe) {
                self.extract_dispatch_index(&ca, a.node, a.env);
                self.env.reset_scratch();
                if (self.env.var_count() <= max_mask_vars) {
                    const c_start = self.code.items.len;
                    ca.fast_body_entry = try self.compile_unit_action(a.node, a.env);
                    if (ca.fast_body_entry != invalid_pc) {
                        ca.fast_body_len = @intCast(self.code.items.len - c_start);
                    }
                }
                if (ca.fast_body_entry == invalid_pc) {
                    const g_start = self.code.items.len;
                    ca.guard_entry = try self.compile_guard_prefix(a.node, a.env);
                    if (ca.guard_entry != invalid_pc) {
                        ca.guard_len = @intCast(self.code.items.len - g_start);
                    }
                }
            }
            self.env.reset_scratch();
            out[ai] = ca;
        }
        return out;
    }

    const VarPath = struct {
        var_idx: u16,
        key1: ValueId = none,
        key2: ValueId = none,
    };

    fn match_var_path(self: *Compiler, node: NodeId, env: u32) ?VarPath {
        assert(node != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(node)) {
            .ident => |id| {
                const vi = self.resolve_var_id(id.name, id.module_alias, env) orelse return null;
                if (vi >= invalid_u16) return null;
                return .{ .var_idx = @intCast(vi) };
            },
            .fcn_apply => |fa| {
                const args = self.env.node_ids(fa.args);
                if (args.len != 1) return null;
                const pkey = (self.eval_promoted_const(args[0], env) catch return null) orelse
                    return null;
                switch (self.env.node(fa.fcn)) {
                    .ident => |id| {
                        const vi = self.resolve_var_id(id.name, id.module_alias, env) orelse
                            return null;
                        if (vi >= invalid_u16) return null;
                        return .{ .var_idx = @intCast(vi), .key1 = pkey };
                    },
                    .fcn_apply => |fa1| {
                        const a1 = self.env.node_ids(fa1.args);
                        if (a1.len != 1) return null;
                        const fn1 = self.env.node(fa1.fcn);
                        if (fn1 != .ident) return null;
                        const vi = self.resolve_var_id(
                            fn1.ident.name,
                            fn1.ident.module_alias,
                            env,
                        ) orelse return null;
                        if (vi >= invalid_u16) return null;
                        const pk1 = (self.eval_promoted_const(a1[0], env) catch return null) orelse
                            return null;
                        return .{ .var_idx = @intCast(vi), .key1 = pk1, .key2 = pkey };
                    },
                    else => return null,
                }
            },
            .field_access => |fa| {
                const rnode = self.env.node(fa.rec);
                if (rnode != .ident) return null;
                const vi = self.resolve_var_id(
                    rnode.ident.name,
                    rnode.ident.module_alias,
                    env,
                ) orelse return null;
                if (vi >= invalid_u16) return null;
                const s_val = self.env.pool.mk_str(fa.field) catch return null;
                const pkey = self.env.pool.promote(s_val) catch return null;
                return .{ .var_idx = @intCast(vi), .key1 = pkey };
            },
            else => return null,
        }
    }

    fn extract_dispatch_index(
        self: *Compiler,
        ca: *CompiledAction,
        root: NodeId,
        root_env: u32,
    ) void {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var n = root;
        var env = root_env;
        var second: NodeId = invalid;
        var second_env: u32 = 0;
        var hops: u32 = 0;
        while (hops < 16) : (hops += 1) {
            switch (self.env.node(n)) {
                .op => |o| {
                    if (o.kind == .and_op or o.kind == .conj_list) {
                        const args = self.env.node_ids(o.args);
                        if (args.len == 0) return;
                        if (args.len >= 2 and second == invalid) {
                            second = args[1];
                            second_env = env;
                        }
                        n = args[0];
                        continue;
                    }
                    const args = self.env.node_ids(o.args);
                    if (args.len != 2) return;
                    if (o.kind == .eq or o.kind == .ne) {
                        const dop: DispatchOp = if (o.kind == .eq) .eq else .ne;
                        if (self.match_index_cmp(ca, dop, args[0], args[1], env) and
                            dop == .ne and ca.index_val == self.env.pool.empty_tuple and
                            second != invalid)
                        {
                            self.try_refine_head_field(ca, second, second_env);
                        }
                    } else if (o.kind == .in_set) {
                        self.match_index_in_set(ca, args[0], args[1], env);
                    }
                    return;
                },
                .label => |lb| n = lb.body,
                .ident, .apply => {
                    const exp = self.env.expand_goal(n, env) catch return;
                    if (exp) |ex| {
                        n = ex.node;
                        env = ex.env;
                        continue;
                    }
                    return;
                },
                else => return,
            }
        }
    }

    fn match_index_cmp(
        self: *Compiler,
        ca: *CompiledAction,
        dop: DispatchOp,
        lhs: NodeId,
        rhs: NodeId,
        env: u32,
    ) bool {
        assert(lhs != invalid and rhs != invalid);
        assert(dop == .eq or dop == .ne);
        if (self.match_index_side(ca, dop, lhs, rhs, env)) return true;
        return self.match_index_side(ca, dop, rhs, lhs, env);
    }

    fn match_index_side(
        self: *Compiler,
        ca: *CompiledAction,
        dop: DispatchOp,
        var_side: NodeId,
        val_side: NodeId,
        env: u32,
    ) bool {
        assert(var_side != invalid and val_side != invalid);
        assert(env < self.env.cells.items.len);
        const vp = self.match_var_path(var_side, env) orelse return false;
        const pval = (self.eval_promoted_const(val_side, env) catch return false) orelse
            return false;
        ca.index_var = vp.var_idx;
        ca.index_op = dop;
        ca.index_key = vp.key1;
        ca.index_key2 = vp.key2;
        ca.index_val = pval;
        return true;
    }

    fn match_index_in_set(
        self: *Compiler,
        ca: *CompiledAction,
        elem_node: NodeId,
        set_node: NodeId,
        env: u32,
    ) void {
        assert(elem_node != invalid and set_node != invalid);
        assert(env < self.env.cells.items.len);
        const vp = self.match_var_path(set_node, env) orelse return;
        const pelem = (self.eval_promoted_const(elem_node, env) catch return) orelse return;
        ca.index_var = vp.var_idx;
        ca.index_op = .elem_in_var;
        ca.index_key = vp.key1;
        ca.index_key2 = vp.key2;
        ca.index_val = pelem;
    }

    fn is_head_of_path(self: *Compiler, ca: *const CompiledAction, n: NodeId, env: u32) bool {
        assert(n != invalid);
        assert(ca.index_var != invalid_u16);
        const e = self.env.node(n);
        if (e != .apply) return false;
        const args = self.env.node_ids(e.apply.args);
        if (args.len != 1) return false;
        const res = self.env.resolve_ref(
            e.apply.op_name,
            e.apply.module_alias,
            env,
            args,
        ) catch return false;
        if (res.kind != .builtin or stdlib.table[res.builtin].info.id != .head) return false;
        const vp = self.match_var_path(args[0], env) orelse return false;
        return vp.var_idx == ca.index_var and vp.key1 == ca.index_key and vp.key2 == ca.index_key2;
    }

    fn try_refine_head_field(
        self: *Compiler,
        ca: *CompiledAction,
        node: NodeId,
        env: u32,
    ) void {
        assert(node != invalid);
        assert(ca.index_op == .ne and ca.index_var != invalid_u16);
        var head_alias: StrId = invalid;
        var cur = node;
        const e0 = self.env.node(cur);
        if (e0 == .let_in and e0.let_in.insts.len == 0) {
            const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, e0.let_in.defs);
            for (dids) |did| {
                const d = self.env.def_of(did);
                if (d.params.len == 0 and !d.is_recursive and d.body != invalid and
                    self.is_head_of_path(ca, d.body, env))
                {
                    head_alias = d.name;
                    break;
                }
            }
            cur = e0.let_in.body;
        }
        var hops: u32 = 0;
        while (hops < 8) : (hops += 1) {
            const e = self.env.node(cur);
            if (e == .label) {
                cur = e.label.body;
                continue;
            }
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                const args = self.env.node_ids(e.op.args);
                if (args.len == 0) return;
                cur = args[0];
                continue;
            }
            if (e != .op or e.op.kind != .eq) return;
            const args = self.env.node_ids(e.op.args);
            if (args.len != 2) return;
            if (self.match_head_field_eq(ca, args[0], args[1], head_alias, env)) return;
            _ = self.match_head_field_eq(ca, args[1], args[0], head_alias, env);
            return;
        }
    }

    fn match_head_field_eq(
        self: *Compiler,
        ca: *CompiledAction,
        field_side: NodeId,
        val_side: NodeId,
        head_alias: StrId,
        env: u32,
    ) bool {
        assert(field_side != invalid and val_side != invalid);
        assert(env < self.env.cells.items.len);
        const fe = self.env.node(field_side);
        if (fe != .field_access) return false;
        const rec = self.env.node(fe.field_access.rec);
        const rec_ok = if (head_alias != invalid and rec == .ident and
            rec.ident.module_alias == invalid and rec.ident.name == head_alias)
            true
        else
            self.is_head_of_path(ca, fe.field_access.rec, env);
        if (!rec_ok) return false;
        const pval = (self.eval_promoted_const(val_side, env) catch return false) orelse
            return false;
        ca.index_op = .head_field_eq;
        ca.index_head_field = fe.field_access.field;
        ca.index_head_val = pval;
        return true;
    }

    fn resolve_var_id(self: *Compiler, name: StrId, alias: StrId, env: u32) ?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        const res = self.env.resolve_ref(name, alias, env, &.{}) catch return null;
        if (res.kind == .sym and res.sym.kind == .variable) return self.env.var_index.get(res.name);
        if (res.kind == .expr) {
            const e = self.env.node(res.node);
            if (e == .ident) {
                const res2 = self.env.resolve_ref(
                    e.ident.name,
                    e.ident.module_alias,
                    res.env,
                    &.{},
                ) catch return null;
                if (res2.kind == .sym and res2.sym.kind == .variable) {
                    return self.env.var_index.get(res2.name);
                }
            }
        }
        return null;
    }

    fn expand_frozen_goal(self: *Compiler, node: NodeId, env: u32) ?ModelEnv.Expansion {
        assert(node != invalid);
        assert(env < self.env.cells.items.len);
        const mark = self.env.mark_scratch();
        const exp = self.env.expand_goal(node, env) catch {
            self.env.restore_scratch_env(mark);
            return null;
        };
        if (exp) |ex| {
            if (ex.env < self.env.cells_frozen) return ex;
        }
        self.env.restore_scratch_env(mark);
        return null;
    }

    fn compile_guard_prefix(self: *Compiler, root: NodeId, root_env: u32) error{OutOfMemory}!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        const GuardItem = struct { node: NodeId, env: u32 };
        var guards: [16]GuardItem = undefined;
        var gcount: usize = 0;
        var stack: [32]GuardItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = root_env };
        var hops: u32 = 0;
        while (sp > 0 and gcount < guards.len and hops < 64) : (hops += 1) {
            sp -= 1;
            const cur = stack[sp];
            const e = self.env.node(cur.node);
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                const args = self.env.node_ids(e.op.args);
                if (sp + args.len > stack.len) break;
                var k = args.len;
                while (k > 0) : (sp += 1) {
                    k -= 1;
                    stack[sp] = .{ .node = args[k], .env = cur.env };
                }
                continue;
            }
            if (e == .label) {
                stack[sp] = .{ .node = e.label.body, .env = cur.env };
                sp += 1;
                continue;
            }
            if (e == .ident or e == .apply) {
                if (self.expand_frozen_goal(cur.node, cur.env)) |ex| {
                    stack[sp] = .{ .node = ex.node, .env = ex.env };
                    sp += 1;
                    continue;
                }
            }
            const mi = MaskAnalyzer.analyze(self.env, cur.node, cur.env, true);
            if (!mi.closed or !mi.parallel_safe or mi.write != 0 or mi.read_nxt != 0) break;
            if (e == .op) switch (e.op.kind) {
                .unchanged, .or_op, .disj_list, .box_act, .angle_act => break,
                else => {},
            };
            guards[gcount] = cur;
            gcount += 1;
        }
        if (gcount == 0) return invalid_pc;
        self.reset_unit(false, false);
        const entry: u32 = @intCast(self.code.items.len);
        var need_lt = self.has_local_thunks(root_env);
        for (guards[0..gcount]) |g| {
            if (self.has_local_thunks(g.env)) need_lt = true;
        }
        const has_hdr = try self.begin_unit_top_cache_flags(false, need_lt, guards[0].node);
        const pbase = self.patches.items.len;
        for (guards[0..gcount], 0..) |g, i| {
            try self.compile_subexpr(g.node, g.env, false);
            if (self.aborted) return self.rollback_unit();
            if (i + 1 < gcount) {
                const jpc = try self.emit(.{ .op = .jmp_false_keep }, g.node);
                try self.patches.append(self.gpa, jpc);
            }
        }
        const end_rel = self.rel_pc();
        for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = end_rel;
        self.patches.shrinkRetainingCapacity(pbase);
        try self.finish_unit_top_cache(entry, has_hdr, guards[gcount - 1].node);
        if (self.aborted) return self.rollback_unit();
        _ = try self.emit(.{ .op = .ret_bool }, guards[gcount - 1].node);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn reset_unit(self: *Compiler, allow_nxt: bool, is_action: bool) void {
        assert(self.code.items.len == self.spans.items.len);
        self.tasks.clearRetainingCapacity();
        self.binds.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.thunk_patches.clearRetainingCapacity();
        self.flat_bounds.clearRetainingCapacity();
        self.qf_ctxs.clearRetainingCapacity();
        self.ff_ctxs.clearRetainingCapacity();
        self.sfp_ctxs.clearRetainingCapacity();
        self.unroll_ctxs.clearRetainingCapacity();
        self.beta_ctxs.clearRetainingCapacity();
        self.ho_ctxs.clearRetainingCapacity();
        self.qh_ctxs.clearRetainingCapacity();
        self.op_ctxs.clearRetainingCapacity();
        self.flat_except_ups.clearRetainingCapacity();
        self.flat_except_paths.clearRetainingCapacity();
        self.ev_ctxs.clearRetainingCapacity();
        self.next_local = 0;
        self.max_unit_local = 0;
        self.inst_cache_len = 0;
        self.inst_cache_enabled = false;
        self.env_thunk_len = 0;
        self.env_thunk_enabled = false;
        self.inline_depth = 0;
        self.aborted = false;
        self.assigned_mask = 0;
        self.all_assigned = true;
        self.allow_nxt_reads = allow_nxt;
        self.is_action_unit = is_action;
        self.unit_code_start = self.code.items.len;
        self.unit_dead_start = self.dead_ranges.items.len;
        assert(self.tasks.items.len == 0);
    }

    fn rollback_unit(self: *Compiler) u32 {
        assert(self.unit_code_start <= self.code.items.len);
        self.code.shrinkRetainingCapacity(self.unit_code_start);
        self.spans.shrinkRetainingCapacity(self.unit_code_start);
        self.dead_ranges.shrinkRetainingCapacity(self.unit_dead_start);
        self.tasks.clearRetainingCapacity();
        self.binds.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.thunk_patches.clearRetainingCapacity();
        self.flat_bounds.clearRetainingCapacity();
        self.qf_ctxs.clearRetainingCapacity();
        self.ff_ctxs.clearRetainingCapacity();
        self.sfp_ctxs.clearRetainingCapacity();
        self.unroll_ctxs.clearRetainingCapacity();
        self.beta_ctxs.clearRetainingCapacity();
        self.ho_ctxs.clearRetainingCapacity();
        self.qh_ctxs.clearRetainingCapacity();
        self.op_ctxs.clearRetainingCapacity();
        self.flat_except_ups.clearRetainingCapacity();
        self.flat_except_paths.clearRetainingCapacity();
        self.ev_ctxs.clearRetainingCapacity();
        self.next_local = 0;
        self.max_unit_local = 0;
        self.inst_cache_len = 0;
        self.inst_cache_enabled = false;
        self.env_thunk_len = 0;
        self.env_thunk_enabled = false;
        self.inline_depth = 0;
        self.is_action_unit = false;
        assert(self.code.items.len == self.spans.items.len);
        return invalid_pc;
    }

    fn top_local_len(self: *const Compiler) usize {
        assert(self.inst_cache_len <= max_inst_cache);
        assert(self.env_thunk_len <= max_env_thunks);
        return @as(usize, self.inst_cache_len) + self.env_thunk_len;
    }

    fn has_local_thunks(self: *const Compiler, env0: u32) bool {
        assert(env0 < self.env.cells.items.len);
        assert(self.env.frozen);
        var cur = env0;
        var hops: u32 = 0;
        while (cur != invalid and hops < 64) : (hops += 1) {
            const c = self.env.cells.items[cur];
            if (c.kind == .let_val or c.kind == .thunk) return true;
            if (c.kind == .root) return false;
            cur = c.next;
        }
        return false;
    }

    fn begin_unit_top_cache(
        self: *Compiler,
        root_env: u32,
        span: NodeId,
    ) error{OutOfMemory}!bool {
        assert(root_env < self.env.cells.items.len);
        assert(span != invalid);
        const is_inst = self.env.scopes.items[self.env.scope_of(root_env)].inst != invalid;
        const has_lt = self.has_local_thunks(root_env) or
            (self.is_action_unit and self.has_set_def_thunks);
        return self.begin_unit_top_cache_flags(is_inst, has_lt, span);
    }

    fn begin_unit_top_cache_flags(
        self: *Compiler,
        is_inst: bool,
        has_lt: bool,
        span: NodeId,
    ) error{OutOfMemory}!bool {
        assert(span != invalid);
        assert(self.code.items.len == self.spans.items.len);
        if (!is_inst and !has_lt) return false;
        _ = try self.emit(.{ .op = .clear_locals, .a = 0, .b = 0 }, span);
        self.inst_cache_enabled = is_inst;
        self.env_thunk_enabled = has_lt;
        return true;
    }

    fn finish_unit_top_cache(
        self: *Compiler,
        entry: u32,
        has_hdr: bool,
        span: NodeId,
    ) error{OutOfMemory}!void {
        assert(entry <= self.code.items.len);
        assert(span != invalid);
        if (self.env_thunk_len > 0) {
            const jpc = try self.emit(.{ .op = .jmp }, span);
            var idx: usize = 0;
            while (idx < self.env_thunk_len and !self.aborted) : (idx += 1) {
                const next_l = @max(self.next_local, self.max_unit_local);
                if (@as(usize, next_l) + self.top_local_len() > max_unit_locals) {
                    self.aborted = true;
                    return;
                }
                self.next_local = next_l;
                self.env_thunks[idx].pc = self.rel_pc();
                const et = self.env_thunks[idx];
                try self.push_task(.{
                    .kind = .finish_thunk_ret,
                    .node = span,
                    .slot = et.slot,
                });
                try self.push_task(.{
                    .kind = .expr,
                    .node = et.node,
                    .env = et.env,
                    .primed = false,
                    .lazy = false,
                    .bind_limit = 0,
                });
                try self.run_tasks();
            }
            if (self.aborted) return;
            self.code.items[jpc].a = self.rel_pc();
            for (self.thunk_patches.items) |p| {
                for (self.env_thunks[0..self.env_thunk_len]) |et| {
                    if (et.slot == p.slot) {
                        assert(et.pc != none);
                        self.code.items[p.pc].b = @intCast(et.pc);
                        break;
                    }
                }
            }
            self.thunk_patches.clearRetainingCapacity();
        }
        if (has_hdr) {
            const top_len: u16 = @intCast(self.top_local_len());
            if (top_len > 0) {
                self.code.items[entry].a = @intCast(max_unit_locals - top_len);
                self.code.items[entry].b = top_len;
            }
        }
    }

    fn rel_pc(self: *const Compiler) u16 {
        assert(self.code.items.len >= self.unit_code_start);
        const off = self.code.items.len - self.unit_code_start;
        assert(off <= max_code_per_unit);
        return @intCast(off);
    }

    fn alloc_locals(self: *Compiler, count: u16) ?u16 {
        assert(count > 0);
        assert(self.next_local <= max_unit_locals);
        if (@as(usize, self.next_local) + count + self.top_local_len() > max_unit_locals) {
            self.aborted = true;
            return null;
        }
        const base = self.next_local;
        self.next_local += count;
        self.max_unit_local = @max(self.max_unit_local, self.next_local);
        return base;
    }

    fn alloc_inst_cache_slot(self: *Compiler, node: NodeId, env_id: u32, primed: bool) ?u16 {
        assert(node != invalid);
        assert(self.inst_cache_len <= max_inst_cache);
        for (self.inst_cache[0..self.inst_cache_len]) |e| {
            if (e.node == node and e.env == env_id and e.primed == primed) return e.slot;
        }
        if (self.inst_cache_len >= max_inst_cache) return null;
        const used = @as(usize, @max(self.next_local, self.max_unit_local));
        const top = self.top_local_len();
        if (used + top + 1 > max_unit_locals) return null;
        const slot: u16 = @intCast(max_unit_locals - 1 - top);
        self.inst_cache[self.inst_cache_len] = .{
            .node = node,
            .env = env_id,
            .primed = primed,
            .slot = slot,
        };
        self.inst_cache_len += 1;
        return slot;
    }

    fn alloc_env_thunk_slot(self: *Compiler, cell: u32, node: NodeId, env_id: u32) ?u16 {
        assert(node != invalid);
        assert(self.env_thunk_len <= max_env_thunks);
        for (self.env_thunks[0..self.env_thunk_len]) |e| {
            if (e.cell == cell) return e.slot;
        }
        if (self.env_thunk_len >= max_env_thunks) return null;
        const used = @as(usize, @max(self.next_local, self.max_unit_local));
        const top = self.top_local_len();
        if (used + top + 1 > max_unit_locals) return null;
        const slot: u16 = @intCast(max_unit_locals - 1 - top);
        self.env_thunks[self.env_thunk_len] = .{
            .cell = cell,
            .node = node,
            .env = env_id,
            .slot = slot,
        };
        self.env_thunk_len += 1;
        return slot;
    }

    fn release_locals(self: *Compiler, saved: u16) void {
        assert(saved <= self.next_local);
        assert(self.next_local <= max_unit_locals);
        self.next_local = saved;
    }

    fn emit(self: *Compiler, inst: Inst, span: NodeId) error{OutOfMemory}!u32 {
        assert(self.code.items.len == self.spans.items.len);
        assert(span != invalid);
        if (self.code.items.len >= invalid_pc - 2 or
            self.code.items.len - self.unit_code_start >= max_code_per_unit)
        {
            self.aborted = true;
            return 0;
        }
        const pc: u32 = @intCast(self.code.items.len);
        try self.code.append(self.gpa, inst);
        try self.spans.append(self.gpa, span);
        return pc;
    }

    fn intern_const(self: *Compiler, v: ValueId) error{OutOfMemory}!?u16 {
        assert(v != none);
        assert(self.env.pool.consistent());
        const p = self.env.pool.promote(v) catch {
            self.aborted = true;
            return null;
        };
        for (self.consts.items, 0..) |c, k| {
            if (c == p) return @intCast(k);
        }
        if (self.consts.items.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return null;
        }
        const idx: u16 = @intCast(self.consts.items.len);
        try self.consts.append(self.gpa, p);
        return idx;
    }

    fn intern_def_key(self: *Compiler, key: u64) error{OutOfMemory}!?u16 {
        assert(self.code.items.len == self.spans.items.len);
        assert(self.def_keys.items.len <= std.math.maxInt(u16));
        for (self.def_keys.items, 0..) |k, idx| {
            if (k == key) return @intCast(idx);
        }
        if (self.def_keys.items.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return null;
        }
        const idx: u16 = @intCast(self.def_keys.items.len);
        try self.def_keys.append(self.gpa, key);
        return idx;
    }

    fn intern_field(self: *Compiler, s: StrId) error{OutOfMemory}!?u16 {
        assert(s != invalid);
        assert(self.field_names.items.len <= std.math.maxInt(u16));
        for (self.field_names.items, 0..) |f, k| {
            if (f == s) return @intCast(k);
        }
        if (self.field_names.items.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return null;
        }
        const idx: u16 = @intCast(self.field_names.items.len);
        try self.field_names.append(self.gpa, s);
        return idx;
    }

    fn push_task(self: *Compiler, t: Task) error{OutOfMemory}!void {
        assert(self.code.items.len == self.spans.items.len);
        if (self.tasks.items.len >= max_compile_tasks) {
            self.aborted = true;
            return;
        }
        try self.tasks.append(self.gpa, t);
        assert(self.tasks.items.len <= max_compile_tasks);
    }

    fn compile_unit_expr(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        allow_nxt: bool,
        want_bool: bool,
    ) error{OutOfMemory}!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        self.reset_unit(allow_nxt, false);
        const entry: u32 = @intCast(self.code.items.len);
        const has_hdr = try self.begin_unit_top_cache(root_env, root);
        try self.compile_subexpr(root, root_env, false);
        if (self.aborted) return self.rollback_unit();
        try self.finish_unit_top_cache(entry, has_hdr, root);
        if (self.aborted) return self.rollback_unit();
        _ = try self.emit(.{ .op = if (want_bool) .ret_bool else .ret_val }, root);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn compile_unit_action(self: *Compiler, root: NodeId, root_env: u32) error{OutOfMemory}!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        self.reset_unit(true, true);
        const entry: u32 = @intCast(self.code.items.len);
        const has_hdr = try self.begin_unit_top_cache(root_env, root);
        try self.push_task(.{
            .kind = .action,
            .node = root,
            .env = root_env,
            .bind_limit = 0,
        });
        try self.run_tasks();
        if (self.aborted) return self.rollback_unit();
        try self.finish_unit_top_cache(entry, has_hdr, root);
        if (self.aborted) return self.rollback_unit();
        _ = try self.emit(.{ .op = .emit_action }, root);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn compile_subexpr(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        primed: bool,
    ) error{OutOfMemory}!void {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        try self.push_task(.{
            .kind = .expr,
            .node = root,
            .env = root_env,
            .primed = primed,
            .bind_limit = 0,
        });
        try self.run_tasks();
    }

    fn run_tasks(self: *Compiler) error{OutOfMemory}!void {
        assert(self.code.items.len == self.spans.items.len);
        var steps: u32 = 0;
        while (self.tasks.items.len > 0 and !self.aborted) : (steps += 1) {
            if (steps >= 32768) {
                self.aborted = true;
                return;
            }
            const ti = self.tasks.items.len - 1;
            const t = self.tasks.items[ti];
            switch (t.kind) {
                .pop_binds, .pop_local, .pop_depth, .pop_fbounds => self.step_pop_task(t),
                .finish_inst_cache, .finish_thunk_ret => try self.step_finish_cache_task(t),
                .emit_let_thunks => try self.step_emit_let_thunks(ti),
                .emit_call_def,
                .emit_load_local,
                .emit_load_const,
                .emit_store_local,
                .emit_eval_enabled,
                => try self.step_emit_simple(t),
                .beta_fcn => try self.step_beta_fcn(ti),
                .ho_seq => try self.step_ho_seq(ti),
                .in_filter => try self.step_compile_in_filter(ti),
                .quant_filter => try self.step_quant_filter(ti),
                .fold_filter => try self.step_fold_filter(ti),
                .set_filter_pair => try self.step_set_filter_pair(ti),
                .unroll_quant => try self.step_unroll_quant(ti),
                .quant_hoist => try self.step_quant_hoist(ti),
                .quant_one_point => try self.step_quant_one_point(ti),
                .emit_guard_check,
                .emit_cmp_guard,
                .emit_load_cur_var,
                .emit_narrow_check,
                .action_second_bound,
                => try self.step_action_helper(ti),
                .action => try self.step_compile_action(ti),
                .enabled_guard => try self.step_compile_enabled_guard(ti),
                .field_proj => try self.step_compile_field_proj(ti),
                .fcn_self_update => try self.step_compile_fcn_self_update(ti),
                .fcn_self_update_br => try self.step_compile_fcn_self_update_br(ti),
                .set_empty_cmp => try self.step_compile_set_empty_cmp(ti),
                .set_empty_cup => try self.step_compile_set_empty_cup(ti),
                .expr => try self.step_compile_expr(ti),
                .except_var => try self.step_compile_except_var(ti),
                .assign_rhs => try self.step_compile_assign_rhs(ti),
            }
        }
        assert(self.aborted or self.tasks.items.len == 0);
    }

    fn step_pop_task(self: *Compiler, t: Task) void {
        assert(self.tasks.items.len > 0);
        assert(self.code.items.len == self.spans.items.len);
        switch (t.kind) {
            .pop_binds => self.binds.shrinkRetainingCapacity(t.aux1),
            .pop_local => self.release_locals(t.slot),
            .pop_depth => self.inline_depth -= 1,
            .pop_fbounds => self.flat_bounds.shrinkRetainingCapacity(t.aux1),
            else => unreachable,
        }
        _ = self.tasks.pop();
    }

    fn step_finish_cache_task(self: *Compiler, t: Task) error{OutOfMemory}!void {
        assert(self.tasks.items.len > 0 and t.node != invalid);
        assert(t.kind == .finish_inst_cache or t.kind == .finish_thunk_ret);
        _ = try self.emit(.{ .op = .dup }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = t.slot }, t.node);
        if (t.kind == .finish_inst_cache) {
            self.code.items[t.aux1].b = self.rel_pc();
        } else {
            _ = try self.emit(.{ .op = .ret_thunk }, t.node);
        }
        _ = self.tasks.pop();
    }

    fn step_emit_simple(self: *Compiler, t: Task) error{OutOfMemory}!void {
        assert(self.tasks.items.len > 0 and t.node != invalid);
        const inst: Inst = switch (t.kind) {
            .emit_call_def => .{
                .op = .call_def,
                .flags = @intFromBool(t.primed),
                .a = t.slot,
                .b = 0,
            },
            .emit_load_local => .{ .op = .load_local, .a = t.slot },
            .emit_load_const => .{ .op = .load_const, .a = t.slot },
            .emit_store_local => .{ .op = .store_local, .a = t.slot },
            .emit_eval_enabled => .{ .op = .eval_enabled, .a = t.slot, .b = @intCast(t.aux1) },
            else => unreachable,
        };
        _ = try self.emit(inst, t.node);
        _ = self.tasks.pop();
    }

    fn step_compile_action(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .action);
        switch (self.env.node(t.node)) {
            .op => |o| try self.compile_action_op(ti, o.kind, self.env.node_ids(o.args)),
            .if_expr => |i| try self.compile_action_if(ti, i.cond, i.then_br, i.else_br),
            .case_expr => |c| try self.compile_case(ti, c.arms, c.other, true),
            .quant => |q| try self.compile_action_quant(ti, q.is_forall, q.bounds, q.body),
            .label => |lb| {
                self.tasks.items[ti].node = lb.body;
            },
            .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, true),
            .ident => |i| {
                if (t.step == 0 and i.module_alias == invalid) {
                    if (self.lookup_bind(i.name, t.bind_limit)) |lb| {
                        if (lb.kind == .thunk) return self.inline_action_thunk(lb);
                        if (lb.kind == .let_def) {
                            if (try self.inline_def_body(
                                lb.def_id,
                                lb.env,
                                &.{},
                                lb.bind_base,
                                true,
                                t,
                            )) return;
                        }
                    }
                }
                if (t.step == 0 and try self.try_inline_call(ti, true)) return;
                try self.compile_action_guard(ti);
            },
            .apply => |a| {
                if (t.step == 0 and a.module_alias == invalid) {
                    if (self.lookup_bind(a.op_name, t.bind_limit)) |lb| {
                        if (lb.kind == .let_def or lb.kind == .op_def) {
                            const args = self.env.node_ids(a.args);
                            if (try self.inline_def_body(
                                lb.def_id,
                                lb.env,
                                args,
                                lb.bind_base,
                                true,
                                t,
                            )) return;
                        } else if (lb.kind == .op_lambda) {
                            if (try self.inline_lambda_body(
                                lb.node,
                                lb.env,
                                self.env.node_ids(a.args),
                                lb.bind_base,
                                true,
                                t,
                            )) return;
                        }
                    }
                }
                if (t.step == 0 and try self.try_inline_call(ti, true)) return;
                try self.compile_action_guard(ti);
            },
            else => try self.compile_action_guard(ti),
        }
    }

    fn inline_action_thunk(self: *Compiler, lb: LexBind) error{OutOfMemory}!void {
        assert(lb.kind == .thunk);
        assert(self.tasks.items.len > 0);
        if (self.inline_depth >= max_inline_depth) {
            self.aborted = true;
            return;
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{
            .kind = .action,
            .node = lb.node,
            .env = lb.env,
            .bind_limit = lb.bind_base,
        });
    }

    const EnWork = struct {
        kind: enum(u8) { act, enter_br, save_br, merge_br, pop_depth, pop_params },
        node: NodeId = invalid,
        env: u32 = invalid,
        bl: u16 = 0,
        saved_w: u64 = 0,
    };

    const EnState = struct {
        work: [64]EnWork = undefined,
        wsp: usize = 0,
        cur_w: u64 = 0,
        br_acc: u64 = 0,
        br_stk: [16]u64 = .{0} ** 16,
        bsp: u8 = 0,
        en_params: [24]StrId = undefined,
        en_n_params: u8 = 0,
        depth: u8 = 0,
        ok: bool = true,
    };

    fn en_push(es: *EnState, w: EnWork) void {
        assert(es.wsp <= es.work.len);
        assert(es.depth <= max_inline_depth + 1);
        if (es.wsp >= es.work.len) {
            es.ok = false;
            return;
        }
        es.work[es.wsp] = w;
        es.wsp += 1;
    }

    fn en_push_param(es: *EnState, name: StrId) void {
        assert(es.en_n_params <= es.en_params.len and name != invalid);
        if (es.en_n_params >= es.en_params.len) {
            es.ok = false;
            return;
        }
        es.en_params[es.en_n_params] = name;
        es.en_n_params += 1;
    }

    fn en_expr_unprimed(
        self: *const Compiler,
        es: *const EnState,
        node: NodeId,
        env: u32,
        bl: u16,
    ) bool {
        assert(node != invalid and env < self.env.cells.items.len);
        var bnames: [32]StrId = undefined;
        var nb: usize = 0;
        if (bl != 0) {
            nb = self.collect_bind_names_any(bl, bnames[0..16]) orelse return false;
        }
        for (es.en_params[0..es.en_n_params]) |pn| {
            if (nb >= bnames.len) return false;
            bnames[nb] = pn;
            nb += 1;
        }
        const mi = MaskAnalyzer.analyze_with_bounds(self.env, node, env, false, bnames[0..nb]);
        return mi.closed and mi.parallel_safe and mi.read_nxt == 0 and mi.write == 0;
    }

    fn collect_bind_names_any(self: *const Compiler, bl: u16, out: *[16]StrId) ?usize {
        assert(bl <= self.binds.items.len);
        assert(out.len == 16);
        var n: usize = 0;
        var cur = bl;
        var steps: u16 = 0;
        while (cur != 0 and steps < 64) : (steps += 1) {
            const b = self.binds.items[cur - 1];
            if (n >= out.len) return null;
            out[n] = b.name;
            n += 1;
            cur = b.prev;
        }
        return if (cur == 0) n else null;
    }

    fn en_mark_unchanged(self: *Compiler, es: *EnState, node: NodeId, env: u32, bl: u16) void {
        assert(node != invalid and env < self.env.cells.items.len);
        var stk: [32]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = node;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            const n = stk[sp];
            const e = self.env.node(n);
            if (e == .op and e.op.kind == .tuple) {
                for (self.env.node_ids(e.op.args)) |a| {
                    if (sp >= stk.len) {
                        es.ok = false;
                        return;
                    }
                    stk[sp] = a;
                    sp += 1;
                }
                continue;
            }
            if (self.as_cur_var_id(n, env, bl)) |vi| {
                const bit = @as(u64, 1) << @intCast(vi);
                if ((es.cur_w & bit) != 0) es.ok = false;
                es.cur_w |= bit;
                continue;
            }
            if (e == .ident) {
                const res = self.env.resolve_ref(
                    e.ident.name,
                    e.ident.module_alias,
                    env,
                    &.{},
                ) catch {
                    es.ok = false;
                    return;
                };
                if (res.kind == .sym and res.sym.kind == .def and
                    self.env.def_params(res.sym.id).len == 0)
                {
                    const d = self.env.def_of(res.sym.id);
                    if (d.body != invalid and !d.is_recursive and sp < stk.len) {
                        stk[sp] = d.body;
                        sp += 1;
                        continue;
                    }
                }
            }
            es.ok = false;
            return;
        }
        if (sp > 0) es.ok = false;
    }

    fn en_step_op(
        self: *Compiler,
        es: *EnState,
        node: NodeId,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
        bl: u16,
    ) void {
        assert(node != invalid and env < self.env.cells.items.len);
        switch (kind) {
            .and_op, .conj_list => {
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    en_push(es, .{ .kind = .act, .node = args[k], .env = env, .bl = bl });
                }
            },
            .or_op, .disj_list => {
                if (args.len == 0) return;
                en_push(es, .{ .kind = .merge_br, .saved_w = es.cur_w });
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    if (k > 0) en_push(es, .{ .kind = .save_br, .saved_w = es.cur_w });
                    en_push(es, .{ .kind = .act, .node = args[k], .env = env, .bl = bl });
                }
                en_push(es, .{ .kind = .enter_br });
            },
            .imp => {
                if (!self.en_expr_unprimed(es, args[0], env, bl)) {
                    es.ok = false;
                    return;
                }
                en_push(es, .{ .kind = .merge_br, .saved_w = es.cur_w });
                en_push(es, .{ .kind = .act, .node = args[1], .env = env, .bl = bl });
                en_push(es, .{ .kind = .enter_br });
            },
            .unchanged => self.en_mark_unchanged(es, args[0], env, bl),
            .eq, .in_set, .subseteq => {
                if (self.as_primed_var_id(args[0], env, bl)) |vi| {
                    const bit = @as(u64, 1) << @intCast(vi);
                    if ((es.cur_w & bit) != 0) es.ok = false;
                    es.cur_w |= bit;
                    if (!self.en_expr_unprimed(es, args[1], env, bl)) es.ok = false;
                } else if (!self.en_expr_unprimed(es, node, env, bl)) {
                    es.ok = false;
                }
            },
            .box_act, .angle_act, .enabled, .cdot => es.ok = false,
            else => if (!self.en_expr_unprimed(es, node, env, bl)) {
                es.ok = false;
            },
        }
    }

    fn en_inline_def(
        self: *Compiler,
        es: *EnState,
        d: DefId,
        body_env: u32,
        args: []const NodeId,
        env: u32,
        bl: u16,
    ) bool {
        assert(d < self.env.store.defs.items.len and body_env < self.env.cells.items.len);
        const def = self.env.def_of(d);
        const ps = self.env.def_params(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d] or
            ps.len != args.len or es.depth >= max_inline_depth) return false;
        for (ps) |pr| if (pr.arity != 0) return false;
        for (args) |a| if (!self.en_expr_unprimed(es, a, env, bl)) {
            es.ok = false;
            return true;
        };
        const old_np = es.en_n_params;
        for (ps) |pr| en_push_param(es, pr.name);
        es.depth += 1;
        en_push(es, .{ .kind = .pop_params, .bl = old_np });
        en_push(es, .{ .kind = .pop_depth });
        en_push(es, .{ .kind = .act, .node = def.body, .env = body_env, .bl = 0 });
        return true;
    }

    fn en_step_call(
        self: *Compiler,
        es: *EnState,
        node: NodeId,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        env: u32,
        bl: u16,
    ) void {
        assert(node != invalid and env < self.env.cells.items.len);
        if (alias == invalid and bl != 0) {
            if (self.lookup_bind(name, bl)) |lb| {
                if (lb.kind == .thunk and args.len == 0 and es.depth < max_inline_depth) {
                    es.depth += 1;
                    en_push(es, .{ .kind = .pop_depth });
                    en_push(es, .{
                        .kind = .act,
                        .node = lb.node,
                        .env = lb.env,
                        .bl = lb.bind_base,
                    });
                    return;
                }
                if (!self.en_expr_unprimed(es, node, env, bl)) es.ok = false;
                return;
            }
        }
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            es.ok = false;
            return;
        };
        if (res.kind == .local) {
            const cell = self.env.cells.items[res.cell];
            if ((cell.kind == .let_val or cell.kind == .op_let) and
                self.en_inline_def(es, cell.a, cell.b, args[res.skip..], env, bl)) return;
        } else if (res.kind == .sym and res.sym.kind == .def and
            !self.env.def_over.contains(res.sym.id))
        {
            const sroot = self.env.scopes.items[res.scope].root;
            if (self.en_inline_def(es, res.sym.id, sroot, args[res.skip..], env, bl)) return;
        }
        if (!self.en_expr_unprimed(es, node, env, bl)) es.ok = false;
    }

    fn can_inline_enabled_guard(self: *Compiler, root: NodeId, env: u32, bl: u16) bool {
        assert(root != invalid and env < self.env.cells.items.len);
        var es: EnState = .{};
        en_push(&es, .{ .kind = .act, .node = root, .env = env, .bl = bl });
        var steps: u32 = 0;
        while (es.wsp > 0 and es.ok and steps < 256) : (steps += 1) {
            es.wsp -= 1;
            const w = es.work[es.wsp];
            switch (w.kind) {
                .pop_depth => es.depth -= 1,
                .pop_params => es.en_n_params = @intCast(w.bl),
                .enter_br => {
                    if (es.bsp >= es.br_stk.len) {
                        es.ok = false;
                    } else {
                        es.br_stk[es.bsp] = es.br_acc;
                        es.bsp += 1;
                        es.br_acc = 0;
                    }
                },
                .save_br => {
                    es.br_acc |= es.cur_w;
                    es.cur_w = w.saved_w;
                },
                .merge_br => {
                    es.cur_w |= es.br_acc | w.saved_w;
                    es.bsp -= 1;
                    es.br_acc = es.br_stk[es.bsp];
                },
                .act => self.en_step_act(&es, w),
            }
        }
        return es.ok and es.wsp == 0;
    }

    fn en_step_let(
        self: *Compiler,
        es: *EnState,
        defs: ast.RangeSlice,
        insts: ast.RangeSlice,
        body: NodeId,
        env: u32,
        bl: u16,
    ) void {
        assert(body != invalid and env < self.env.cells.items.len);
        if (insts.len > 0 or es.depth >= max_inline_depth) {
            es.ok = false;
            return;
        }
        const old_np = es.en_n_params;
        for (AstStore.get_slice(DefId, &self.env.store.def_ids, defs)) |did| {
            const d = self.env.def_of(did);
            if (d.is_recursive or d.body == invalid or self.env.def_params(did).len != 0 or
                !self.en_expr_unprimed(es, d.body, env, bl))
            {
                es.ok = false;
                return;
            }
            en_push_param(es, d.name);
        }
        es.depth += 1;
        en_push(es, .{ .kind = .pop_params, .bl = old_np });
        en_push(es, .{ .kind = .pop_depth });
        en_push(es, .{ .kind = .act, .node = body, .env = env, .bl = bl });
    }

    fn en_step_act(self: *Compiler, es: *EnState, w: EnWork) void {
        assert(w.node != invalid and w.env < self.env.cells.items.len);
        switch (self.env.node(w.node)) {
            .label => |lb| {
                en_push(es, .{ .kind = .act, .node = lb.body, .env = w.env, .bl = w.bl });
            },
            .op => |o| self.en_step_op(es, w.node, o.kind, self.env.node_ids(o.args), w.env, w.bl),
            .if_expr => |ie| {
                if (!self.en_expr_unprimed(es, ie.cond, w.env, w.bl)) {
                    es.ok = false;
                    return;
                }
                en_push(es, .{ .kind = .merge_br, .saved_w = es.cur_w });
                en_push(es, .{ .kind = .act, .node = ie.else_br, .env = w.env, .bl = w.bl });
                en_push(es, .{ .kind = .save_br, .saved_w = es.cur_w });
                en_push(es, .{ .kind = .act, .node = ie.then_br, .env = w.env, .bl = w.bl });
                en_push(es, .{ .kind = .enter_br });
            },
            .let_in => |l| self.en_step_let(es, l.defs, l.insts, l.body, w.env, w.bl),
            .quant => |q| {
                if (q.is_forall) {
                    if (!self.en_expr_unprimed(es, w.node, w.env, w.bl)) es.ok = false;
                    return;
                }
                const old_np = es.en_n_params;
                for (AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)) |b| {
                    if (b.set_node == invalid or
                        !self.en_expr_unprimed(es, b.set_node, w.env, w.bl))
                    {
                        es.ok = false;
                        return;
                    }
                    for (AstStore.get_slice(StrId, &self.env.store.str_ids, b.names)) |vn| {
                        en_push_param(es, vn);
                    }
                }
                en_push(es, .{ .kind = .pop_params, .bl = old_np });
                en_push(es, .{ .kind = .act, .node = q.body, .env = w.env, .bl = w.bl });
            },
            .ident => |i| self.en_step_call(es, w.node, i.name, i.module_alias, &.{}, w.env, w.bl),
            .apply => |a| self.en_step_call(
                es,
                w.node,
                a.op_name,
                a.module_alias,
                self.env.node_ids(a.args),
                w.env,
                w.bl,
            ),
            else => if (!self.en_expr_unprimed(es, w.node, w.env, w.bl)) {
                es.ok = false;
            },
        }
    }

    fn step_compile_enabled_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .enabled_guard);
        switch (self.env.node(t.node)) {
            .op => |o| try self.compile_enabled_guard_op(ti, o.kind, self.env.node_ids(o.args)),
            .if_expr => |i| try self.compile_expr_if(ti, i.cond, i.then_br, i.else_br),
            .quant => |q| {
                if (q.is_forall) {
                    self.tasks.items[ti].kind = .expr;
                    return;
                }
                try self.compile_quant(ti, false, q.bounds, q.body);
            },
            .label => |lb| self.tasks.items[ti].node = lb.body,
            .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
            .ident => |i| {
                if (t.step == 0 and i.module_alias == invalid) {
                    if (self.lookup_bind(i.name, t.bind_limit)) |lb| {
                        if (lb.kind == .thunk and self.inline_depth < max_inline_depth) {
                            self.inline_depth += 1;
                            _ = self.tasks.pop();
                            try self.push_task(.{ .kind = .pop_depth });
                            try self.push_task(.{
                                .kind = .enabled_guard,
                                .node = lb.node,
                                .env = lb.env,
                                .bind_limit = lb.bind_base,
                            });
                            return;
                        }
                    }
                }
                if (t.step == 0 and try self.try_inline_call(ti, false)) return;
                self.tasks.items[ti].kind = .expr;
            },
            .apply => {
                if (t.step == 0 and try self.try_inline_call(ti, false)) return;
                self.tasks.items[ti].kind = .expr;
            },
            else => self.tasks.items[ti].kind = .expr,
        }
    }

    fn compile_enabled_guard_op(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        switch (kind) {
            .and_op, .conj_list => try self.compile_short_circuit(ti, args, true),
            .or_op, .disj_list => try self.compile_short_circuit(ti, args, false),
            .imp => try self.compile_implies(ti, args),
            .unchanged => try self.emit_const_and_pop(self.env.pool.mk_bool(true), t.node),
            .eq, .in_set, .subseteq => try self.compile_enabled_guard_assign(ti, kind, args),
            else => self.tasks.items[ti].kind = .expr,
        }
    }

    fn compile_enabled_guard_assign(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and args.len == 2);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            if (self.as_primed_var_id(args[0], t.env, t.bind_limit) == null) {
                self.tasks.items[ti].kind = .expr;
                return;
            }
            if (kind == .eq and self.is_trivial_total_expr(args[1], t.env, t.bind_limit)) {
                try self.emit_const_and_pop(self.env.pool.mk_bool(true), t.node);
                return;
            }
            self.tasks.items[ti].aux1 = @intCast(self.code.items.len);
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[1],
                .env = t.env,
                .lazy = false,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        if (kind == .eq) {
            _ = try self.emit(.{ .op = .pop }, t.node);
            try self.dead_ranges.append(self.gpa, .{
                .start = t.aux1,
                .end = @intCast(self.code.items.len),
            });
            const ci = (try self.intern_const(self.env.pool.mk_bool(true))) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
        } else if (kind == .in_set) {
            _ = try self.emit(.{ .op = .check_set, .flags = 2 }, t.node);
        } else {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            _ = try self.emit(.{ .op = .pop }, t.node);
            const ci = (try self.intern_const(self.env.pool.mk_bool(true))) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
        }
    }

    fn compile_action_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = t.node,
                .env = t.env,
                .primed = false,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .guard_check }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_action_if(
        self: *Compiler,
        ti: usize,
        cond: NodeId,
        then_br: NodeId,
        else_br: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(cond != invalid);
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = cond,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .action,
                    .node = then_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            2 => {
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                self.code.items[t.aux1].a = self.rel_pc();
                self.tasks.items[ti].aux2 = jend;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .action,
                    .node = else_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                self.code.items[t.aux2].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn is_enabled_guard_node(self: *const Compiler, n: NodeId) bool {
        assert(n != invalid);
        assert(self.env.frozen);
        return switch (self.env.node(n)) {
            .op => |o| if (o.kind == .enabled)
                true
            else if (o.kind == .not_op) blk: {
                const a = self.env.node_ids(o.args);
                break :blk a.len == 1 and self.env.node(a[0]) == .op and
                    self.env.node(a[0]).op.kind == .enabled;
            } else false,
            else => false,
        };
    }

    fn rhs_safe_for_enabled_elide(self: *const Compiler, root: NodeId) bool {
        assert(root != invalid);
        assert(self.env.frozen);
        var stk: [128]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 96) : (steps += 1) {
            sp -= 1;
            const nid = stk[sp];
            switch (self.env.node(nid)) {
                .choose, .case_expr, .apply_expr, .subexpr, .temporal_quant => return false,
                .op => |o| {
                    if (o.kind == .div_floor or o.kind == .mod_op or o.kind == .prime or
                        o.kind == .enabled or o.kind == .cdot) return false;
                    if (!push_nodes_cap(&stk, &sp, self.env.node_ids(o.args))) return false;
                },
                else => {
                    if (!push_expr_children_cap(self.env, &stk, &sp, nid)) return false;
                },
            }
        }
        return sp == 0;
    }

    fn trim_enabled_dead_tail(
        self: *Compiler,
        eff: []const NodeId,
        t: Task,
    ) []const NodeId {
        assert(self.in_enabled_def);
        assert(eff.len >= 2 and eff.len <= 16);
        assert(t.node != invalid);
        var bnames: [16]StrId = undefined;
        const nb = if (t.bind_limit != 0)
            (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return eff)
        else
            0;
        var writes: [16]u64 = .{0} ** 16;
        var is_tail: [16]bool = .{false} ** 16;
        var all_read_nxt: u64 = 0;
        for (eff, 0..) |a, i| {
            const mi = MaskAnalyzer.analyze_with_bounds(
                self.env,
                a,
                t.env,
                true,
                bnames[0..nb],
            );
            if (!mi.closed or !mi.pure_total) return eff;
            all_read_nxt |= mi.read_nxt;
            writes[i] = mi.write;
            const e = self.env.node(a);
            if (e == .op and e.op.kind == .unchanged) {
                is_tail[i] = true;
            } else if (e == .op and e.op.kind == .eq) {
                const ea = self.env.node_ids(e.op.args);
                if (ea.len == 2 and self.as_primed_var_id(ea[0], t.env, t.bind_limit) != null and
                    self.rhs_safe_for_enabled_elide(ea[1]))
                {
                    is_tail[i] = true;
                }
            }
        }
        if (all_read_nxt != 0) return eff;
        var cut = eff.len;
        while (cut > 0 and is_tail[cut - 1]) : (cut -= 1) {}
        if (cut == eff.len) return eff;
        var seen_w: u64 = 0;
        for (0..eff.len) |i| {
            if ((seen_w & writes[i]) != 0) return eff;
            seen_w |= writes[i];
        }
        return eff[0..cut];
    }

    fn is_simple_primed_assign(
        self: *Compiler,
        n: NodeId,
        env_id: u32,
        bind_limit: u16,
    ) bool {
        assert(n != invalid and env_id < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op) return false;
        if (e.op.kind == .unchanged) return true;
        if (e.op.kind == .eq) {
            const args = self.env.node_ids(e.op.args);
            return args.len == 2 and self.as_primed_var_id(args[0], env_id, bind_limit) != null;
        }
        return false;
    }

    fn sort_action_conj_seg(
        out: *[16]NodeId,
        keys: *[16]u8,
        seg_s: usize,
        seg_e: usize,
    ) bool {
        assert(seg_s <= seg_e and seg_e <= 16);
        assert(out.len == keys.len);
        if (seg_e - seg_s < 2) return false;
        var changed = false;
        var i = seg_s + 1;
        while (i < seg_e) : (i += 1) {
            const kv = out[i];
            const kk = keys[i];
            var j = i;
            while (j > seg_s and keys[j - 1] > kk) : (j -= 1) {
                out[j] = out[j - 1];
                keys[j] = keys[j - 1];
                changed = true;
            }
            out[j] = kv;
            keys[j] = kk;
        }
        return changed;
    }

    fn order_action_conj_args(
        self: *Compiler,
        args: []const NodeId,
        t: Task,
        out: *[16]NodeId,
    ) bool {
        assert(args.len >= 2 and args.len <= 16);
        assert(t.node != invalid);
        var bnames: [16]StrId = undefined;
        const nb = if (t.bind_limit != 0)
            (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return false)
        else
            0;
        var keys: [16]u8 = undefined;
        for (args, 0..) |a, i| {
            out[i] = a;
            const mi = MaskAnalyzer.analyze_with_bounds(
                self.env,
                a,
                t.env,
                true,
                bnames[0..nb],
            );
            if (!mi.closed or !mi.pure_total) {
                keys[i] = 255;
            } else if (mi.write == 0 and mi.read_nxt == 0 and
                self.expr_is_pure_guard(a, t.env, t.bind_limit))
            {
                const c = short_circuit_arg_cost(self.env, a, t.env);
                keys[i] = if (c <= 1) 0 else if (c <= 2) 1 else c;
            } else if (mi.write == 0 and mi.read_nxt == 0 and self.is_enabled_guard_node(a)) {
                keys[i] = 15;
            } else if (self.is_simple_primed_assign(a, t.env, t.bind_limit)) {
                keys[i] = 20;
            } else {
                keys[i] = 255;
            }
        }
        var changed = false;
        var seg_s: usize = 0;
        for (0..args.len) |i| {
            if (keys[i] == 255) {
                if (sort_action_conj_seg(out, &keys, seg_s, i)) changed = true;
                seg_s = i + 1;
            }
        }
        if (sort_action_conj_seg(out, &keys, seg_s, args.len)) changed = true;
        return changed;
    }

    fn compile_action_op(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .action);
        switch (kind) {
            .and_op, .conj_list => {
                _ = self.tasks.pop();
                var ord_buf: [16]NodeId = undefined;
                var eff: []const NodeId = if (args.len >= 2 and args.len <= 16 and
                    self.order_action_conj_args(args, t, &ord_buf))
                    ord_buf[0..args.len]
                else
                    args;
                if (self.in_enabled_def and eff.len >= 2 and eff.len <= 16) {
                    eff = self.trim_enabled_dead_tail(eff, t);
                }
                var k = eff.len;
                while (k > 0) {
                    k -= 1;
                    try self.push_task(.{
                        .kind = .action,
                        .node = eff[k],
                        .env = t.env,
                        .bind_limit = t.bind_limit,
                    });
                }
            },
            .or_op, .disj_list => try self.compile_action_disj(ti, args),
            .imp => try self.compile_action_imp(ti, args[0], args[1]),
            .unchanged => {
                _ = self.tasks.pop();
                try self.emit_unchanged(args[0], t.env, t.bind_limit);
            },
            .eq, .in_set, .subseteq => try self.compile_action_assign(ti, kind, args),
            .box_act => try self.compile_action_box(ti, args[0], args[1]),
            .angle_act => try self.compile_action_angle(ti, args[0], args[1]),
            else => try self.compile_action_guard(ti),
        }
    }

    fn compile_action_assign(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(args.len == 2);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            if (self.as_primed_var_id(args[0], t.env, t.bind_limit)) |vi| {
                if (kind == .eq) {
                    _ = self.tasks.pop();
                    try self.push_task(.{
                        .kind = .assign_rhs,
                        .node = args[1],
                        .env = t.env,
                        .bind_limit = t.bind_limit,
                        .slot = @intCast(vi),
                    });
                    return;
                }
                self.tasks.items[ti].step = 2;
                self.tasks.items[ti].aux1 = vi;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[1],
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
                return;
            }
            try self.compile_action_guard(ti);
            return;
        }
        if (t.step == 1) {
            try self.compile_action_guard(ti);
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{
            .op = .assign_nxt_in,
            .flags = @intFromBool(kind == .subseteq),
            .a = @intCast(t.aux1),
        }, t.node);
    }

    fn rhs_has_self_update(
        self: *Compiler,
        root: NodeId,
        vi: u32,
        env_id: u32,
        bl: u16,
    ) bool {
        assert(root != invalid and vi < max_mask_vars);
        assert(env_id < self.env.cells.items.len);
        var stk: [16]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 24) : (steps += 1) {
            sp -= 1;
            const n = stk[sp];
            if (self.as_cur_var_id(n, env_id, bl) == vi or
                self.as_self_except(n, vi, env_id, bl) or
                self.as_self_set_add(n, vi, env_id, bl) != null or
                self.as_self_set_del(n, vi, env_id, bl) != null) return true;
            switch (self.env.node(n)) {
                .if_expr => |ie| if (sp + 2 <= stk.len) {
                    stk[sp] = ie.else_br;
                    stk[sp + 1] = ie.then_br;
                    sp += 2;
                },
                .let_in => |l| if (l.insts.len == 0 and sp < stk.len) {
                    stk[sp] = l.body;
                    sp += 1;
                },
                .label => |lb| if (sp < stk.len) {
                    stk[sp] = lb.body;
                    sp += 1;
                },
                else => {},
            }
        }
        return false;
    }

    fn is_cur_var_idx_bound(
        self: *Compiler,
        n0: NodeId,
        vi: u32,
        x_name: StrId,
        env0: u32,
        bl0: u16,
    ) ?NodeId {
        assert(n0 != invalid);
        assert(x_name != invalid);
        const u = self.unwrap_field_rec_base(n0, env0, bl0);
        var cur = u.node;
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        const fa = switch (self.env.node(cur)) {
            .fcn_apply => |f| f,
            else => return null,
        };
        const args = self.env.node_ids(fa.args);
        if (args.len != 1 or !is_plain_ident(self.env, args[0], x_name)) return null;
        if (self.as_cur_var_id(fa.fcn, u.env, u.bind_limit) != vi) return null;
        return args[0];
    }

    fn is_fcn_self_update_body(
        self: *Compiler,
        body0: NodeId,
        vi: u32,
        x_name: StrId,
        env: u32,
        bl: u16,
    ) bool {
        assert(body0 != invalid);
        assert(x_name != invalid);
        var root = body0;
        while (self.env.node(root) == .label) root = self.env.node(root).label.body;
        if (self.env.node(root) != .if_expr) return false;
        var stk: [16]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var has_noop = false;
        var steps: u32 = 0;
        while (sp > 0 and steps < 32) : (steps += 1) {
            sp -= 1;
            var cur = stk[sp];
            while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
            switch (self.env.node(cur)) {
                .if_expr => |ie| {
                    if (sp + 2 > stk.len) return false;
                    stk[sp] = ie.then_br;
                    stk[sp + 1] = ie.else_br;
                    sp += 2;
                },
                else => {
                    if (self.is_cur_var_idx_bound(cur, vi, x_name, env, bl) != null) {
                        has_noop = true;
                    }
                },
            }
        }
        return has_noop and sp == 0;
    }

    fn try_start_fcn_self_update(self: *Compiler, ti: usize, t: Task, vi: u32) bool {
        assert(ti < self.tasks.items.len);
        assert(vi < max_mask_vars);
        const fd = self.env.node(t.node).fcn_def;
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
        if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].set_node == invalid) return false;
        const names = self.env.str_ids(bounds[0].names);
        if (names.len != 1) return false;
        if (!self.is_fcn_self_update_body(fd.body, vi, names[0], t.env, t.bind_limit)) return false;
        self.tasks.items[ti] = .{
            .kind = .fcn_self_update,
            .node = t.node,
            .env = t.env,
            .bind_limit = t.bind_limit,
            .aux1 = vi,
        };
        return true;
    }

    fn step_compile_fcn_self_update(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(self.env.frozen);
        const t = self.tasks.items[ti];
        const fd = self.env.node(t.node).fcn_def;
        const b = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
        const x_name = self.env.str_ids(b.names)[0];
        switch (t.step) {
            0 => {
                const x_slot = self.alloc_locals(1) orelse return;
                self.tasks.items[ti].slot = x_slot;
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = b.set_node,
                    .env = t.env,
                    .lazy = false,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                _ = try self.emit(.{ .op = .check_set }, t.node);
                const chk_pc = try self.emit(
                    .{ .op = .except_var_begin, .flags = 1, .a = @intCast(t.aux1) },
                    t.node,
                );
                const ipc = try self.emit(.{ .op = .iter_push, .a = t.slot }, t.node);
                const body_rel = self.rel_pc();
                const tk = &self.tasks.items[ti];
                tk.aux2 = chk_pc;
                tk.aux3 = ipc;
                tk.aux4 = body_rel;
                tk.step = 2;
                const bbase: u32 = @intCast(self.binds.items.len);
                const head = (try self.push_bind(.{
                    .name = x_name,
                    .kind = .slot,
                    .prev = t.bind_limit,
                    .slot = t.slot,
                })) orelse return;
                try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
                try self.push_task(.{
                    .kind = .fcn_self_update_br,
                    .node = fd.body,
                    .env = t.env,
                    .bind_limit = head,
                    .slot = t.slot,
                    .aux1 = t.aux1,
                    .aux2 = x_name,
                });
            },
            2 => try self.step_fsu_fallback(ti, t, fd.body, x_name),
            else => {
                _ = try self.emit(.{ .op = .build_push_kv }, t.node);
                _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
                self.code.items[t.aux3].b = self.rel_pc();
                _ = try self.emit(.{ .op = .build_end }, t.node);
                _ = try self.emit(.{ .op = .assign_nxt, .a = @intCast(t.aux1) }, t.node);
                self.code.items[t.aux2].a = self.rel_pc();
                self.release_locals(t.slot);
                _ = self.tasks.pop();
            },
        }
    }

    fn step_fsu_fallback(
        self: *Compiler,
        ti: usize,
        t: Task,
        body: NodeId,
        x_name: StrId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(body != invalid);
        _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
        self.code.items[t.aux3].b = self.rel_pc();
        _ = try self.emit(.{ .op = .except_var_end, .a = @intCast(t.aux1) }, t.node);
        const jend = try self.emit(.{ .op = .jmp }, t.node);
        self.code.items[t.aux2].b = self.rel_pc();
        _ = try self.emit(.{ .op = .build_begin, .flags = 2 }, t.node);
        const f_ipc = try self.emit(.{ .op = .iter_push, .a = t.slot }, t.node);
        const f_body_rel = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
        const tk = &self.tasks.items[ti];
        tk.aux2 = jend;
        tk.aux3 = f_ipc;
        tk.aux4 = f_body_rel;
        tk.step = 3;
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .name = x_name,
            .kind = .slot,
            .prev = t.bind_limit,
            .slot = t.slot,
        })) orelse return;
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = .expr,
            .node = body,
            .env = t.env,
            .bind_limit = head,
        });
    }

    fn step_compile_fcn_self_update_br(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(self.env.frozen);
        const t = self.tasks.items[ti];
        const vi = t.aux1;
        const x_name: StrId = t.aux2;
        if (t.step == 0) {
            if (self.env.node(t.node) == .label) {
                self.tasks.items[ti].node = self.env.node(t.node).label.body;
                return;
            }
            if (self.is_cur_var_idx_bound(t.node, vi, x_name, t.env, t.bind_limit) != null) {
                _ = self.tasks.pop();
                return;
            }
            if (self.env.node(t.node) == .if_expr) {
                const ie = self.env.node(t.node).if_expr;
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ie.cond,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
                return;
            }
            if (self.env.node(t.node) == .except) {
                const ex = self.env.node(t.node).except;
                if (self.is_cur_var_idx_bound(ex.base, vi, x_name, t.env, t.bind_limit)) |xk| {
                    if (self.sub_except_path_ok(ex.updates)) {
                        self.tasks.items[ti] = .{
                            .kind = .except_var,
                            .node = t.node,
                            .env = t.env,
                            .lazy = true,
                            .bind_limit = t.bind_limit,
                            .aux1 = vi,
                            .aux2 = xk,
                        };
                        return;
                    }
                }
            }
            _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
            const spc = try self.emit(
                .{ .op = .except_var_step, .flags = 2, .a = 0, .c = 0 },
                t.node,
            );
            self.tasks.items[ti].aux3 = spc;
            self.tasks.items[ti].step = 4;
            try self.push_task(.{
                .kind = .expr,
                .node = t.node,
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        try self.step_fsu_br_cont(ti, t);
    }

    fn sub_except_path_ok(self: *const Compiler, updates_r: ast.RangeSlice) bool {
        assert(self.env.frozen);
        assert(updates_r.len <= std.math.maxInt(u32));
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        if (ups.len == 0) return false;
        for (ups) |u| if (u.path.len == 0 or u.path.len >= 16) return false;
        return true;
    }

    fn step_fsu_br_cont(self: *Compiler, ti: usize, t: Task) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(t.step >= 1);
        switch (t.step) {
            1 => {
                const ie = self.env.node(t.node).if_expr;
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux3 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .fcn_self_update_br,
                    .node = ie.then_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                    .slot = t.slot,
                    .aux1 = t.aux1,
                    .aux2 = t.aux2,
                });
            },
            2 => {
                const ie = self.env.node(t.node).if_expr;
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                self.code.items[t.aux3].a = self.rel_pc();
                self.tasks.items[ti].aux4 = jend;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .fcn_self_update_br,
                    .node = ie.else_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                    .slot = t.slot,
                    .aux1 = t.aux1,
                    .aux2 = t.aux2,
                });
            },
            3 => {
                self.code.items[t.aux4].a = self.rel_pc();
                _ = self.tasks.pop();
            },
            else => {
                _ = try self.emit(.{ .op = .except_var_write, .a = 1 }, t.node);
                self.code.items[t.aux3].b = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn step_assign_rhs_start(self: *Compiler, ti: usize, t: Task, vi: u32) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and vi < max_mask_vars);
        if (self.as_cur_var_id(t.node, t.env, t.bind_limit) == vi) {
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .unchanged_var, .a = t.slot }, t.node);
            return;
        }
        if (self.as_self_except(t.node, vi, t.env, t.bind_limit)) {
            self.tasks.items[ti] = .{
                .kind = .except_var,
                .node = t.node,
                .env = t.env,
                .bind_limit = t.bind_limit,
                .aux1 = vi,
            };
            return;
        }
        if (self.as_self_set_add(t.node, vi, t.env, t.bind_limit)) |elem_n| {
            self.tasks.items[ti].step = 3;
            try self.push_task(.{
                .kind = .expr,
                .node = elem_n,
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (self.as_self_set_del(t.node, vi, t.env, t.bind_limit)) |elem_n| {
            self.tasks.items[ti].step = 4;
            try self.push_task(.{
                .kind = .expr,
                .node = elem_n,
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        switch (self.env.node(t.node)) {
            .if_expr => |ie| if (self.rhs_has_self_update(t.node, vi, t.env, t.bind_limit)) {
                self.tasks.items[ti].step = 5;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ie.cond,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
                return;
            },
            .let_in => |l| if (l.insts.len == 0 and
                self.rhs_has_self_update(l.body, vi, t.env, t.bind_limit))
            {
                return self.compile_let(ti, l.defs, l.insts, l.body, true);
            },
            .label => |lb| {
                self.tasks.items[ti].node = lb.body;
                return;
            },
            .fcn_def => if (self.try_start_fcn_self_update(ti, t, vi)) return,
            else => {},
        }
        self.tasks.items[ti].step = 2;
        try self.push_task(.{
            .kind = .expr,
            .node = t.node,
            .env = t.env,
            .bind_limit = t.bind_limit,
        });
    }

    fn step_compile_assign_rhs(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const vi: u32 = t.slot;
        assert(vi < max_mask_vars);
        switch (t.step) {
            0 => try self.step_assign_rhs_start(ti, t, vi),
            2 => {
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .assign_nxt, .a = t.slot }, t.node);
            },
            3 => {
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .assign_nxt_set_add, .flags = 0, .a = t.slot }, t.node);
            },
            4 => {
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .assign_nxt_set_add, .flags = 2, .a = t.slot }, t.node);
            },
            5 => {
                const ie = self.env.node(t.node).if_expr;
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 6;
                try self.push_task(.{
                    .kind = .assign_rhs,
                    .node = ie.then_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                    .slot = t.slot,
                });
            },
            6 => {
                const ie = self.env.node(t.node).if_expr;
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                self.code.items[t.aux1].a = self.rel_pc();
                self.tasks.items[ti].aux2 = jend;
                self.tasks.items[ti].step = 7;
                try self.push_task(.{
                    .kind = .assign_rhs,
                    .node = ie.else_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                    .slot = t.slot,
                });
            },
            else => {
                self.code.items[t.aux2].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_action_disj(
        self: *Compiler,
        ti: usize,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .action);
        if (args.len == 0) {
            _ = self.tasks.pop();
            const ci = (try self.intern_const(self.env.pool.mk_bool(false))) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
            _ = try self.emit(.{ .op = .guard_check }, t.node);
            return;
        }
        if (args.len == 1) {
            self.tasks.items[ti].node = args[0];
            return;
        }
        if (t.step == 0) {
            self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
            const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
            self.tasks.items[ti].aux2 = cpc;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .action,
                .node = args[0],
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.step < args.len) {
            const jend = try self.emit(.{ .op = .jmp }, t.node);
            try self.patches.append(self.gpa, jend);
            self.code.items[t.aux2].a = self.rel_pc();
            const next_idx = t.step;
            if (next_idx + 1 < args.len) {
                const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
                self.tasks.items[ti].aux2 = cpc;
            }
            self.tasks.items[ti].step = next_idx + 1;
            try self.push_task(.{
                .kind = .action,
                .node = args[next_idx],
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const end_rel = self.rel_pc();
        for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
        self.patches.shrinkRetainingCapacity(t.aux1);
        _ = self.tasks.pop();
    }

    fn compile_action_imp(
        self: *Compiler,
        ti: usize,
        ante: NodeId,
        conseq: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(ante != invalid and conseq != invalid);
        const t = self.tasks.items[ti];
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ante,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .action,
                    .node = conseq,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                self.code.items[t.aux1].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_action_box(
        self: *Compiler,
        ti: usize,
        act: NodeId,
        sub: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(act != invalid and sub != invalid);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
            self.tasks.items[ti].aux1 = cpc;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .action,
                .node = act,
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const jend = try self.emit(.{ .op = .jmp }, t.node);
        self.code.items[t.aux1].a = self.rel_pc();
        try self.emit_unchanged(sub, t.env, t.bind_limit);
        self.code.items[jend].a = self.rel_pc();
        _ = self.tasks.pop();
    }

    fn compile_action_angle(
        self: *Compiler,
        ti: usize,
        act: NodeId,
        sub: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(act != invalid and sub != invalid);
        const t = self.tasks.items[ti];
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .action,
                    .node = act,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sub,
                    .env = t.env,
                    .primed = false,
                    .bind_limit = t.bind_limit,
                });
            },
            2 => {
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sub,
                    .env = t.env,
                    .primed = true,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                _ = try self.emit(.{ .op = .ne }, t.node);
                _ = try self.emit(.{ .op = .guard_check }, t.node);
                _ = self.tasks.pop();
            },
        }
    }

    fn unwrap_powerset_base(self: *const Compiler, node: NodeId) ?NodeId {
        assert(node != invalid);
        assert(self.env.frozen);
        const e = self.env.node(node);
        if (e != .op or e.op.kind != .powerset) return null;
        const args = self.env.node_ids(e.op.args);
        if (args.len != 1) return null;
        return args[0];
    }

    const UnaryDefRes = struct {
        param: StrId,
        body: NodeId,
        body_env: u32,
        arg: NodeId,
    };

    fn unwrap_unary_pure_def(self: *const Compiler, node: NodeId, env_id: u32) ?UnaryDefRes {
        assert(node != invalid and env_id < self.env.cells.items.len);
        assert(self.env.frozen);
        const ap = switch (self.env.node(node)) {
            .apply => |a| a,
            else => return null,
        };
        const all_args = self.env.node_ids(ap.args);
        const res = self.env.resolve_ref(ap.op_name, ap.module_alias, env_id, all_args) catch
            return null;
        const args = all_args[res.skip..];
        if (args.len != 1) return null;
        var d: DefId = invalid;
        var body_env: u32 = env_id;
        if (res.kind == .local) {
            const cell = self.env.cells.items[res.cell];
            if (cell.kind != .op_let and cell.kind != .let_val) return null;
            d = cell.a;
            body_env = cell.b;
        } else if (res.kind == .sym and res.sym.kind == .def) {
            d = res.sym.id;
            var scope = res.scope;
            var hops: u8 = 0;
            while (hops < 16) : (hops += 1) {
                if (self.env.def_impure.items[d]) return null;
                const ov = self.env.def_over.get(d) orelse break;
                if (ov.val != none or ov.def == invalid or ov.table_len > 0 or
                    ov.builtin != invalid) return null;
                d = ov.def;
                scope = self.env.over_scope(ov);
            } else return null;
            body_env = self.env.scopes.items[scope].root;
        } else return null;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
        const prms = self.env.def_params(d);
        if (prms.len != 1 or prms[0].arity != 0) return null;
        return .{ .param = prms[0].name, .body = def.body, .body_env = body_env, .arg = args[0] };
    }

    const ProjMatch = struct {
        proj: PowersetProj,
        tuple_idx: u16 = 0,
        field_name: StrId = invalid,
    };

    fn match_elem_proj(
        self: *const Compiler,
        expr: NodeId,
        elem_name: StrId,
        env_id: u32,
    ) ?ProjMatch {
        assert(expr != invalid and elem_name != invalid);
        assert(env_id < self.env.cells.items.len);
        var cur = expr;
        var cur_env = env_id;
        var cur_name = elem_name;
        var hops: u8 = 0;
        while (hops < 4) : (hops += 1) {
            switch (self.env.node(cur)) {
                .ident => |id| {
                    if (id.module_alias == invalid and id.name == cur_name) {
                        return .{ .proj = .none };
                    }
                    return null;
                },
                .field_access => |fa| {
                    if (is_plain_ident(self.env, fa.rec, cur_name)) {
                        return .{ .proj = .rec_field, .field_name = fa.field };
                    }
                    return null;
                },
                .fcn_apply => |fa| {
                    const args = self.env.node_ids(fa.args);
                    if (args.len != 1 or !is_plain_ident(self.env, fa.fcn, cur_name)) return null;
                    const idx_e = self.env.node(args[0]);
                    if (idx_e != .int_lit or idx_e.int_lit < 1 or idx_e.int_lit > 64) return null;
                    return .{ .proj = .tuple_idx, .tuple_idx = @intCast(idx_e.int_lit) };
                },
                .apply => {
                    const u = self.unwrap_unary_pure_def(cur, cur_env) orelse return null;
                    if (!is_plain_ident(self.env, u.arg, cur_name)) return null;
                    cur = u.body;
                    cur_env = u.body_env;
                    cur_name = u.param;
                },
                else => return null,
            }
        }
        return null;
    }

    fn build_powerset_filter(
        self: *Compiler,
        proj: ProjMatch,
        family: ValueId,
    ) error{OutOfMemory}!?u16 {
        assert(family != none);
        assert(self.env.frozen);
        if (self.ps_filters.items.len >= max_ps_filters) return null;
        const pool = &self.env.pool;
        if (!pool.is_set(family) or !pool.enumerable(family)) return null;
        const fc = pool.elems(family) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const fn_cnt = pool.elem_count(fc);
        var pf: PowersetFilter = .{
            .proj = proj.proj,
            .tuple_idx = proj.tuple_idx,
            .field_name = proj.field_name,
        };
        var i: u32 = 0;
        while (i < fn_cnt) : (i += 1) {
            const mem_set = pool.elem_at(fc, i);
            if (!pool.is_set(mem_set) or !pool.enumerable(mem_set)) return null;
            const mc = pool.elems(mem_set) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            const mn = pool.elem_count(mc);
            var mask: u16 = 0;
            var j: u32 = 0;
            while (j < mn) : (j += 1) {
                const raw_e = pool.elem_at(mc, j);
                const ev = pool.promote(raw_e) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return null,
                };
                const ui = find_or_add_univ(pool, &pf, ev) orelse return null;
                mask |= @as(u16, 1) << @intCast(ui);
            }
            pf.accept_bits[mask >> 6] |= @as(u64, 1) << @intCast(mask & 63);
        }
        const idx: u16 = @intCast(self.ps_filters.items.len);
        try self.ps_filters.append(self.gpa, pf);
        return idx;
    }

    fn find_or_add_univ(pool: *ValuePool, pf: *PowersetFilter, v: ValueId) ?u8 {
        assert(pf.univ_len <= 12);
        assert(v != none);
        for (pf.univ_elems[0..pf.univ_len], 0..) |u, idx| {
            if (u == v) return @intCast(idx);
            const eq = pool.value_eq(u, v) catch return null;
            if (eq) return @intCast(idx);
        }
        if (pf.univ_len >= 12) return null;
        const idx = pf.univ_len;
        pf.univ_elems[idx] = v;
        pf.univ_len += 1;
        return idx;
    }

    fn match_powerset_guard_expr(
        self: *Compiler,
        bound_name: StrId,
        guard: NodeId,
        env_id: u32,
    ) error{OutOfMemory}!?u16 {
        assert(bound_name != invalid and guard != invalid);
        assert(env_id < self.env.cells.items.len);
        var lhs: NodeId = guard;
        var lhs_env: u32 = env_id;
        var family_node: NodeId = invalid;
        var family_env: u32 = env_id;
        if (self.unwrap_unary_pure_def(guard, env_id)) |u| {
            const be = self.env.node(u.body);
            if (be != .op or be.op.kind != .in_set) return null;
            const ba = self.env.node_ids(be.op.args);
            if (ba.len != 2 or !is_plain_ident(self.env, ba[0], u.param)) return null;
            lhs = u.arg;
            lhs_env = env_id;
            family_node = ba[1];
            family_env = u.body_env;
        } else {
            const ge = self.env.node(guard);
            if (ge != .op or ge.op.kind != .in_set) return null;
            const ga = self.env.node_ids(ge.op.args);
            if (ga.len != 2) return null;
            lhs = ga[0];
            family_node = ga[1];
        }
        const proj: ProjMatch = if (is_plain_ident(self.env, lhs, bound_name))
            .{ .proj = .none }
        else blk: {
            const sm = switch (self.env.node(lhs)) {
                .set_map => |m| m,
                else => return null,
            };
            const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
            if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return null;
            if (!is_plain_ident(self.env, bs[0].set_node, bound_name)) return null;
            const elem_n = self.env.str_ids(bs[0].names)[0];
            break :blk self.match_elem_proj(sm.elem, elem_n, lhs_env) orelse return null;
        };
        const fam = (try self.eval_promoted_const(family_node, family_env)) orelse return null;
        return self.build_powerset_filter(proj, fam);
    }

    fn is_card_of_param(self: *const Compiler, n: NodeId, param: StrId) bool {
        assert(n != invalid and param != invalid);
        const a = switch (self.env.node(n)) {
            .apply => |ap| ap,
            else => return false,
        };
        const args = self.env.node_ids(a.args);
        return a.module_alias == invalid and args.len == 1 and
            std.mem.eql(u8, self.env.name_text(a.op_name), "Cardinality") and
            is_plain_ident(self.env, args[0], param);
    }

    fn eval_card_linear(
        self: *Compiler,
        n: NodeId,
        env_id: u32,
        param: StrId,
    ) error{OutOfMemory}!?i64 {
        assert(n != invalid and env_id < self.env.cells.items.len);
        if (self.is_card_of_param(n, param)) return 1;
        const o = switch (self.env.node(n)) {
            .op => |op| op,
            else => return null,
        };
        if (o.kind != .mul) return null;
        const args = self.env.node_ids(o.args);
        if (args.len != 2) return null;
        const k_node: NodeId = if (self.is_card_of_param(args[0], param))
            args[1]
        else if (self.is_card_of_param(args[1], param))
            args[0]
        else
            return null;
        const kv = (try self.eval_promoted_const(k_node, env_id)) orelse return null;
        const ke = self.env.pool.get(kv);
        return if (ke.tag == .int_v) ke.i else null;
    }

    fn build_card_ps_filter(
        self: *Compiler,
        base_set: ValueId,
        mul_k: i64,
        cmp_kind: ast.OpKind,
        rhs_val: i64,
    ) error{OutOfMemory}!?u16 {
        assert(base_set != none and self.env.frozen);
        if (self.ps_filters.items.len >= max_ps_filters) return null;
        const pool = &self.env.pool;
        if (!pool.is_set(base_set) or !pool.enumerable(base_set)) return null;
        const ub = bounded_set_upper(pool, base_set, 12) orelse return null;
        if (ub == 0) return null;
        const bc = pool.elems(base_set) catch |err| return if (err == error.OutOfMemory)
            error.OutOfMemory
        else
            null;
        const bn = pool.elem_count(bc);
        if (bn == 0 or bn > 12) return null;
        var pf: PowersetFilter = .{ .proj = .none };
        var i: u32 = 0;
        while (i < bn) : (i += 1) {
            const ev = pool.promote(pool.elem_at(bc, i)) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else null;
            _ = find_or_add_univ(pool, &pf, ev) orelse return null;
        }
        const total_m: u32 = @as(u32, 1) << @intCast(pf.univ_len);
        var mask: u32 = 0;
        while (mask < total_m) : (mask += 1) {
            const lhs: i64 = @as(i64, @popCount(mask)) * mul_k;
            const ok = switch (cmp_kind) {
                .gt => lhs > rhs_val,
                .ge => lhs >= rhs_val,
                .lt => lhs < rhs_val,
                .le => lhs <= rhs_val,
                .eq => lhs == rhs_val,
                .ne => lhs != rhs_val,
                else => false,
            };
            if (ok) pf.accept_bits[mask >> 6] |= @as(u64, 1) << @intCast(mask & 63);
        }
        const idx: u16 = @intCast(self.ps_filters.items.len);
        try self.ps_filters.append(self.gpa, pf);
        return idx;
    }

    fn match_card_powerset_guard(
        self: *Compiler,
        bound_name: StrId,
        guard: NodeId,
        env_id: u32,
        base_set: ValueId,
    ) error{OutOfMemory}!?u16 {
        assert(bound_name != invalid and guard != invalid);
        assert(env_id < self.env.cells.items.len);
        var gn = guard;
        var ge_env = env_id;
        var pname = bound_name;
        if (self.unwrap_unary_pure_def(guard, env_id)) |u| {
            if (!is_plain_ident(self.env, u.arg, bound_name)) return null;
            gn = u.body;
            ge_env = u.body_env;
            pname = u.param;
        }
        const e = self.env.node(gn);
        if (e != .op) return null;
        const args = self.env.node_ids(e.op.args);
        if (args.len != 2) return null;
        if (e.op.kind == .ne and is_plain_ident(self.env, args[0], pname)) {
            const rv = (try self.eval_promoted_const(args[1], ge_env)) orelse return null;
            if (self.env.pool.is_set(rv) and self.env.pool.get(rv).n == 0) {
                return self.build_card_ps_filter(base_set, 1, .gt, 0);
            }
            return null;
        }
        switch (e.op.kind) {
            .gt, .ge, .lt, .le, .eq, .ne => {},
            else => return null,
        }
        if (try self.eval_card_linear(args[0], ge_env, pname)) |m0| {
            const rv = (try self.eval_promoted_const(args[1], ge_env)) orelse return null;
            const re = self.env.pool.get(rv);
            if (re.tag == .int_v) {
                return self.build_card_ps_filter(base_set, m0, e.op.kind, re.i);
            }
        }
        return null;
    }

    fn find_ps_filter_in_body(
        self: *Compiler,
        bname: StrId,
        body: NodeId,
        env_id: u32,
        base_node: NodeId,
    ) error{OutOfMemory}!?struct { fid: u16, skip_first: bool } {
        assert(bname != invalid and body != invalid);
        assert(env_id < self.env.cells.items.len);
        var cur = body;
        var cur_env = env_id;
        var cur_name = bname;
        var direct_conj = true;
        var hops: u8 = 0;
        while (hops < 3) : (hops += 1) {
            switch (self.env.node(cur)) {
                .label => |lb| cur = lb.body,
                .quant => |q| if (!q.is_forall) {
                    direct_conj = false;
                    cur = q.body;
                } else break,
                .let_in => |l| if (l.insts.len == 0) {
                    direct_conj = false;
                    cur = l.body;
                } else break,
                .apply => |ap| {
                    const mapped = self.peel_def_with_param(ap, cur_env, cur_name) orelse break;
                    direct_conj = false;
                    cur = mapped.body;
                    cur_env = mapped.body_env;
                    cur_name = mapped.param;
                },
                else => break,
            }
        }
        const be = self.env.node(cur);
        if (be != .op or (be.op.kind != .conj_list and be.op.kind != .and_op)) return null;
        const cargs = self.env.node_ids(be.op.args);
        if (direct_conj and cargs.len >= 2) {
            if (try self.match_powerset_guard_expr(cur_name, cargs[0], cur_env)) |f_idx| {
                return .{ .fid = f_idx, .skip_first = true };
            }
        }
        const base_val = (try self.eval_promoted_const(base_node, env_id)) orelse return null;
        for (cargs) |ca| {
            if (try self.match_card_powerset_guard(cur_name, ca, cur_env, base_val)) |f_idx| {
                return .{ .fid = f_idx, .skip_first = false };
            }
        }
        return null;
    }

    fn finish_action_powerset(
        self: *Compiler,
        ti: usize,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and bounds.len == 1);
        assert(body != invalid);
        const t = self.tasks.items[ti];
        const fb = self.flat_bounds.items[t.aux1];
        const bname = self.env.str_ids(bounds[0].names)[0];
        const ps_base = self.unwrap_powerset_base(bounds[0].set_node) orelse bounds[0].set_node;
        var fid: u16 = invalid_u16;
        var skip_first = false;
        if (try self.find_ps_filter_in_body(bname, body, t.env, ps_base)) |hit| {
            fid = hit.fid;
            skip_first = hit.skip_first;
        }
        _ = try self.emit(.{
            .op = .choice_powerset_init,
            .flags = fb.arity,
            .a = fb.val_slot,
            .b = fid,
        }, t.node);
        const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_fbounds, .aux1 = t.aux1 });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = br.base });
        if (skip_first) {
            const cargs = self.env.node_ids(self.env.node(body).op.args);
            var k = cargs.len;
            while (k > 1) {
                k -= 1;
                try self.push_task(.{
                    .kind = .action,
                    .node = cargs[k],
                    .env = t.env,
                    .bind_limit = br.head,
                });
            }
        } else {
            try self.push_task(.{
                .kind = .action,
                .node = body,
                .env = t.env,
                .bind_limit = br.head,
            });
        }
    }

    fn push_bound_set_expr(self: *Compiler, set_node: NodeId, t: Task) error{OutOfMemory}!void {
        assert(set_node != invalid);
        assert(t.env < self.env.cells.items.len);
        const dom_arg = self.unwrap_domain_arg(set_node);
        try self.push_task(.{
            .kind = .expr,
            .node = dom_arg orelse set_node,
            .env = t.env,
            .primed = t.primed,
            .lazy = dom_arg != null,
            .enum_const_set = dom_arg == null,
            .bind_limit = t.bind_limit,
        });
    }

    const PeeledDefParam = struct {
        body: NodeId,
        body_env: u32,
        param: StrId,
    };

    fn peel_def_with_param(
        self: *const Compiler,
        ap: @FieldType(ast.Expr, "apply"),
        env_id: u32,
        arg_name: StrId,
    ) ?PeeledDefParam {
        assert(env_id < self.env.cells.items.len and arg_name != invalid);
        const all_args = self.env.node_ids(ap.args);
        const res = self.env.resolve_ref(ap.op_name, ap.module_alias, env_id, all_args) catch
            return null;
        const args = all_args[res.skip..];
        if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return null;
        const d = res.sym.id;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
        const prms = self.env.def_params(d);
        if (prms.len != args.len) return null;
        var matched_p: StrId = invalid;
        for (args, 0..) |a, idx| {
            if (prms[idx].arity != 0) return null;
            if (is_plain_ident(self.env, a, arg_name)) {
                if (matched_p != invalid) return null;
                matched_p = prms[idx].name;
            }
        }
        if (matched_p == invalid) return null;
        return .{
            .body = def.body,
            .body_env = self.env.scopes.items[res.scope].root,
            .param = matched_p,
        };
    }

    fn try_find_narrow_bitset_var(
        self: *Compiler,
        set_node: NodeId,
        bname: StrId,
        body: NodeId,
        env_id: u32,
    ) error{OutOfMemory}!?struct { vi: u16, dom_cid: u16 } {
        assert(set_node != invalid and bname != invalid);
        assert(body != invalid and env_id < self.env.cells.items.len);
        if (!self.has_bitset_var()) return null;
        const dom_c = (try self.eval_promoted_const(set_node, env_id)) orelse return null;
        var cur = body;
        var cur_env = env_id;
        var cur_name = bname;
        var hops: u8 = 0;
        while (hops < 3) : (hops += 1) {
            switch (self.env.node(cur)) {
                .label => |lb| cur = lb.body,
                .let_in => |l| if (l.insts.len == 0) {
                    cur = l.body;
                } else break,
                .apply => |ap| {
                    const mapped = self.peel_def_with_param(ap, cur_env, cur_name) orelse break;
                    cur = mapped.body;
                    cur_env = mapped.body_env;
                    cur_name = mapped.param;
                },
                else => break,
            }
        }
        const be = self.env.node(cur);
        if (be != .op or (be.op.kind != .conj_list and be.op.kind != .and_op)) return null;
        for (self.env.node_ids(be.op.args)) |ca| {
            const ce = self.env.node(ca);
            if (ce != .op or ce.op.kind != .in_set) continue;
            const ia = self.env.node_ids(ce.op.args);
            if (ia.len != 2 or !is_plain_ident(self.env, ia[0], cur_name)) continue;
            const id = switch (self.env.node(ia[1])) {
                .ident => |i| i,
                else => continue,
            };
            const res = self.env.resolve_ref(id.name, id.module_alias, cur_env, &.{}) catch
                continue;
            if (res.kind != .sym or res.sym.kind != .variable) continue;
            const vi = self.env.var_index.get(res.name) orelse continue;
            if (vi >= max_mask_vars or self.var_subset_univ[vi] == none) continue;
            const eq = self.env.pool.value_eq(self.var_subset_univ[vi], dom_c) catch false;
            if (!eq) continue;
            const cid = (try self.intern_const(dom_c)) orelse return null;
            return .{ .vi = @intCast(vi), .dom_cid = cid };
        }
        return null;
    }

    const ActionHoistItem = struct {
        kind: enum(u8) { expr, cmp_ne, cmp_le },
        lhs: NodeId,
        rhs: NodeId = invalid,
        env: u32,
        bind_limit: u16,
    };

    fn resolve_hoist_body(
        self: *Compiler,
        root: NodeId,
        env_id: u32,
        bind_limit: u16,
        forbid: *[32]StrId,
        nf: *usize,
    ) ?struct { node: NodeId, env: u32, bl: u16 } {
        assert(root != invalid and env_id < self.env.cells.items.len);
        var cur = root;
        var cur_env = env_id;
        var cur_bl = bind_limit;
        var hops: u8 = 0;
        while (hops < 3) : (hops += 1) {
            switch (self.env.node(cur)) {
                .label => |lb| cur = lb.body,
                .let_in => |l| {
                    if (l.insts.len != 0) break;
                    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, l.defs);
                    if (nf.* + dids.len > forbid.len) break;
                    for (dids) |did| {
                        forbid[nf.*] = self.env.def_of(did).name;
                        nf.* += 1;
                    }
                    cur = l.body;
                },
                .apply => |ap| {
                    const all_args = self.env.node_ids(ap.args);
                    if (ap.module_alias != invalid or str_in_slice(forbid[0..nf.*], ap.op_name)) {
                        break;
                    }
                    const res = self.env.resolve_ref(
                        ap.op_name,
                        ap.module_alias,
                        cur_env,
                        all_args,
                    ) catch break;
                    if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) break;
                    const def = self.env.def_of(res.sym.id);
                    const prms = self.env.def_params(res.sym.id);
                    const args = all_args[res.skip..];
                    if (def.is_recursive or def.body == invalid or prms.len != args.len or
                        self.env.def_impure.items[res.sym.id]) break;
                    if (nf.* + prms.len > forbid.len) break;
                    var need_outer_bl = false;
                    for (prms, 0..) |pr, idx| {
                        if (pr.arity != 0) return null;
                        if (self.is_bound_arg_in_forbid(args[idx], forbid[0..nf.*])) {
                            forbid[nf.*] = pr.name;
                            nf.* += 1;
                        } else if (cur_bl != 0 and
                            is_plain_ident(self.env, args[idx], pr.name) and
                            self.lookup_bind(pr.name, cur_bl) != null)
                        {
                            need_outer_bl = true;
                        } else {
                            return null;
                        }
                    }
                    cur = def.body;
                    cur_env = self.env.scopes.items[res.scope].root;
                    if (!need_outer_bl) cur_bl = 0;
                },
                else => break,
            }
        }
        return .{ .node = cur, .env = cur_env, .bl = cur_bl };
    }

    fn is_bound_arg_in_forbid(self: *const Compiler, n: NodeId, forbid: []const StrId) bool {
        assert(n != invalid);
        assert(forbid.len <= 32);
        return switch (self.env.node(n)) {
            .ident => |i| i.module_alias == invalid and str_in_slice(forbid, i.name),
            else => false,
        };
    }

    fn push_action_hoist_tasks(
        self: *Compiler,
        items: []const ActionHoistItem,
    ) error{OutOfMemory}!void {
        assert(items.len > 0 and items.len <= 4);
        assert(self.tasks.items.len > 0);
        var k: usize = items.len;
        while (k > 0) {
            k -= 1;
            const it = items[k];
            switch (it.kind) {
                .expr => {
                    try self.push_task(.{ .kind = .emit_guard_check, .node = it.lhs });
                    try self.push_task(.{
                        .kind = .expr,
                        .node = it.lhs,
                        .env = it.env,
                        .bind_limit = it.bind_limit,
                    });
                },
                .cmp_ne, .cmp_le => {
                    const op: Op = if (it.kind == .cmp_ne) .ne else .le;
                    try self.push_task(.{
                        .kind = .emit_cmp_guard,
                        .node = it.lhs,
                        .slot = @intFromEnum(op),
                    });
                    try self.push_task(.{
                        .kind = .expr,
                        .node = it.rhs,
                        .env = it.env,
                        .bind_limit = it.bind_limit,
                    });
                    try self.push_task(.{
                        .kind = .expr,
                        .node = it.lhs,
                        .env = it.env,
                        .bind_limit = it.bind_limit,
                    });
                },
            }
        }
    }

    fn try_hoist_action_quant_guards(
        self: *Compiler,
        ti: usize,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.lazy) return false;
        var bnames: [16]StrId = undefined;
        const nb = if (t.bind_limit != 0)
            (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return false)
        else
            0;
        var forbid: [32]StrId = undefined;
        var nf: usize = 0;
        for (bounds) |b| {
            if (b.set_node == invalid) return false;
            const smi = MaskAnalyzer.analyze_with_bounds(
                self.env,
                b.set_node,
                t.env,
                false,
                bnames[0..nb],
            );
            if (!smi.closed or !smi.pure_total) return false;
            const nms = self.env.str_ids(b.names);
            if (nf + nms.len > forbid.len) return false;
            for (nms) |nm| {
                forbid[nf] = nm;
                nf += 1;
            }
        }
        var items: [4]ActionHoistItem = undefined;
        const ni = self.collect_action_hoist_items(body, t.env, t.bind_limit, &forbid, &nf, &items);
        if (ni == 0) return false;
        self.tasks.items[ti].lazy = true;
        try self.push_action_hoist_tasks(items[0..ni]);
        return true;
    }

    fn push_not_in_enum_hoists(
        self: *Compiler,
        ca: NodeId,
        env_id: u32,
        forbid: []const StrId,
        bl: u16,
        out: *[4]ActionHoistItem,
        count: *usize,
    ) void {
        assert(ca != invalid and count.* <= out.len);
        const ce = self.env.node(ca);
        if (ce != .op or ce.op.kind != .not_in_set) return;
        const na = self.env.node_ids(ce.op.args);
        if (na.len != 2 or !self.is_pure_indep_expr(na[0], env_id, forbid, bl)) return;
        const rhs_e = self.env.node(na[1]);
        if (rhs_e != .op or rhs_e.op.kind != .set_enum) return;
        for (self.env.node_ids(rhs_e.op.args)) |ek| {
            if (count.* >= out.len) break;
            if (self.is_pure_indep_expr(ek, env_id, forbid, bl)) {
                out[count.*] = .{
                    .kind = .cmp_ne,
                    .lhs = na[0],
                    .rhs = ek,
                    .env = env_id,
                    .bind_limit = bl,
                };
                count.* += 1;
            }
        }
    }

    fn collect_action_hoist_items(
        self: *Compiler,
        body: NodeId,
        env_id: u32,
        bind_limit: u16,
        forbid: *[32]StrId,
        nf: *usize,
        out: *[4]ActionHoistItem,
    ) usize {
        assert(body != invalid and env_id < self.env.cells.items.len);
        var count: usize = 0;
        if (self.env.node(body) == .quant) {
            const iq = self.env.node(body).quant;
            if (!iq.is_forall) {
                const ibs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, iq.bounds);
                if (ibs.len == 1 and ibs[0].set_node != invalid) {
                    const se = self.env.node(ibs[0].set_node);
                    if (se == .op and se.op.kind == .dot_dot) {
                        const da = self.env.node_ids(se.op.args);
                        if (da.len == 2 and
                            self.is_pure_indep_expr(da[0], env_id, forbid[0..nf.*], bind_limit) and
                            self.is_pure_indep_expr(da[1], env_id, forbid[0..nf.*], bind_limit))
                        {
                            out[0] = .{
                                .kind = .cmp_le,
                                .lhs = da[0],
                                .rhs = da[1],
                                .env = env_id,
                                .bind_limit = bind_limit,
                            };
                            return 1;
                        }
                    }
                }
            }
        }
        const resolved = self.resolve_hoist_body(body, env_id, bind_limit, forbid, nf) orelse
            return 0;
        const re = self.env.node(resolved.node);
        if (re != .op or (re.op.kind != .conj_list and re.op.kind != .and_op)) return 0;
        for (self.env.node_ids(re.op.args)) |ca| {
            if (count >= out.len) break;
            if (self.is_pure_indep_guard(ca, resolved.env, forbid[0..nf.*], resolved.bl)) {
                out[count] = .{
                    .kind = .expr,
                    .lhs = ca,
                    .env = resolved.env,
                    .bind_limit = resolved.bl,
                };
                count += 1;
                continue;
            }
            self.push_not_in_enum_hoists(
                ca,
                resolved.env,
                forbid[0..nf.*],
                resolved.bl,
                out,
                &count,
            );
        }
        return count;
    }

    fn is_pure_indep_expr(
        self: *Compiler,
        root: NodeId,
        env_id: u32,
        forbid: []const StrId,
        bind_limit: u16,
    ) bool {
        assert(root != invalid and env_id < self.env.cells.items.len);
        if (self.expr_refs_any_name(root, env_id, forbid)) return false;
        var bnames: [16]StrId = undefined;
        const nb = if (bind_limit != 0)
            (self.collect_pure_bind_names(bind_limit, &bnames) orelse return false)
        else
            0;
        const mi = MaskAnalyzer.analyze_with_bounds(
            self.env,
            root,
            env_id,
            false,
            bnames[0..nb],
        );
        return mi.closed and mi.pure_total and mi.read_nxt == 0 and mi.write == 0;
    }

    fn is_pure_indep_guard(
        self: *Compiler,
        root: NodeId,
        env_id: u32,
        forbid: []const StrId,
        bind_limit: u16,
    ) bool {
        assert(root != invalid and env_id < self.env.cells.items.len);
        if (!self.is_pure_indep_expr(root, env_id, forbid, bind_limit)) return false;
        return self.expr_is_pure_guard(root, env_id, bind_limit);
    }

    fn expr_refs_any_name(
        self: *const Compiler,
        root: NodeId,
        env_id: u32,
        forbid: []const StrId,
    ) bool {
        assert(root != invalid and env_id < self.env.cells.items.len);
        if (forbid.len == 0) return false;
        var stk: [128]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 192) : (steps += 1) {
            sp -= 1;
            const nid = stk[sp];
            switch (self.env.node(nid)) {
                .ident => |i| {
                    if (i.module_alias == invalid and str_in_slice(forbid, i.name)) return true;
                },
                .apply => |a| {
                    if (a.module_alias == invalid and str_in_slice(forbid, a.op_name)) return true;
                    if (!push_nodes_cap(&stk, &sp, self.env.node_ids(a.args))) return true;
                },
                else => {
                    if (!push_expr_children_cap(self.env, &stk, &sp, nid)) return true;
                },
            }
        }
        return sp > 0;
    }

    fn step_action_helper(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        _ = self.tasks.pop();
        switch (t.kind) {
            .emit_guard_check => _ = try self.emit(.{ .op = .guard_check }, t.node),
            .emit_cmp_guard => {
                _ = try self.emit(.{ .op = @enumFromInt(t.slot) }, t.node);
                _ = try self.emit(.{ .op = .guard_check }, t.node);
            },
            .emit_load_cur_var => {
                _ = try self.emit(.{ .op = .load_cur_var, .a = t.slot }, t.node);
            },
            .emit_narrow_check => {
                _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
                _ = try self.emit(.{ .op = .load_const, .a = @intCast(t.aux1) }, t.node);
                _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
                _ = try self.emit(.{ .op = .guard_check }, t.node);
            },
            .action_second_bound => {
                const fb1 = self.flat_bounds.items[t.aux1 + 1];
                _ = try self.emit(.{ .op = .load_local, .a = fb1.set_slot }, t.node);
                const dflag: u8 = if (fb1.is_domain) domain_loop_flag else 0;
                _ = try self.emit(.{
                    .op = .choice_iter_init,
                    .flags = fb1.arity | dflag,
                    .a = fb1.val_slot,
                }, t.node);
                const br1 = (try self.bind_flat_bounds(t.aux1 + 1, 1, t.bind_limit)) orelse return;
                try self.push_task(.{ .kind = .pop_binds, .aux1 = br1.base });
                try self.push_task(.{
                    .kind = .action,
                    .node = t.node,
                    .env = t.env,
                    .bind_limit = br1.head,
                });
            },
            else => unreachable,
        }
    }

    const InterBoundGuard = struct {
        node: NodeId,
        env: u32,
        param: StrId,
        is_def: bool,
    };

    fn find_inter_bound_guard(
        self: *Compiler,
        body: NodeId,
        env_id: u32,
        bind_limit: u16,
        n0: StrId,
        n1: StrId,
    ) ?InterBoundGuard {
        assert(body != invalid and env_id < self.env.cells.items.len);
        assert(n0 != invalid and n1 != invalid);
        var cur = body;
        var cur_env = env_id;
        var p0 = n0;
        var p1 = n1;
        var is_def = false;
        if (self.env.node(cur) == .apply) {
            const ap = self.env.node(cur).apply;
            const args = self.env.node_ids(ap.args);
            const res = self.env.resolve_ref(ap.op_name, ap.module_alias, cur_env, args) catch
                return null;
            if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return null;
            const def = self.env.def_of(res.sym.id);
            const prms = self.env.def_params(res.sym.id);
            const eff = args[res.skip..];
            if (def.is_recursive or def.body == invalid or prms.len != 2 or eff.len != 2 or
                self.env.def_impure.items[res.sym.id] or prms[0].arity != 0 or prms[1].arity != 0 or
                !is_plain_ident(self.env, eff[0], n0) or !is_plain_ident(self.env, eff[1], n1))
            {
                return null;
            }
            cur = def.body;
            cur_env = self.env.scopes.items[res.scope].root;
            p0 = prms[0].name;
            p1 = prms[1].name;
            is_def = true;
        }
        const ce = self.env.node(cur);
        if (ce != .op or (ce.op.kind != .conj_list and ce.op.kind != .and_op)) return null;
        var bnames: [16]StrId = undefined;
        var nb: usize = if (!is_def and bind_limit != 0)
            (self.collect_pure_bind_names(bind_limit, &bnames) orelse return null)
        else
            0;
        if (nb >= bnames.len) return null;
        bnames[nb] = p0;
        nb += 1;
        for (self.env.node_ids(ce.op.args)) |ca| {
            if (self.match_one_bound_guard(ca, cur_env, p0, p1, bnames[0..nb], is_def)) |hit| {
                return hit;
            }
            if (self.env.node(ca) == .apply) {
                if (self.peel_conj_2arg_guard(ca, cur_env, p0, p1)) |hit| return hit;
            }
        }
        return null;
    }

    fn match_one_bound_guard(
        self: *const Compiler,
        ca: NodeId,
        cur_env: u32,
        p0: StrId,
        p1: StrId,
        bnames: []const StrId,
        is_def: bool,
    ) ?InterBoundGuard {
        assert(ca != invalid and cur_env < self.env.cells.items.len);
        assert(p0 != invalid and p1 != invalid);
        if (!self.expr_refs_any_name(ca, cur_env, &.{p0}) or
            self.expr_refs_any_name(ca, cur_env, &.{p1})) return null;
        const mi = MaskAnalyzer.analyze_with_bounds(self.env, ca, cur_env, false, bnames);
        if (mi.closed and mi.pure_total and mi.read_nxt == 0 and mi.write == 0) {
            return .{ .node = ca, .env = cur_env, .param = p0, .is_def = is_def };
        }
        return null;
    }

    fn peel_conj_2arg_guard(
        self: *const Compiler,
        ca: NodeId,
        cur_env: u32,
        p0: StrId,
        p1: StrId,
    ) ?InterBoundGuard {
        assert(ca != invalid and cur_env < self.env.cells.items.len);
        assert(p0 != invalid and p1 != invalid);
        const ap = self.env.node(ca).apply;
        const args = self.env.node_ids(ap.args);
        const res = self.env.resolve_ref(ap.op_name, ap.module_alias, cur_env, args) catch
            return null;
        if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return null;
        const def = self.env.def_of(res.sym.id);
        const prms = self.env.def_params(res.sym.id);
        const eff = args[res.skip..];
        if (def.is_recursive or def.body == invalid or prms.len != 2 or eff.len != 2 or
            self.env.def_impure.items[res.sym.id] or prms[0].arity != 0 or prms[1].arity != 0 or
            !is_plain_ident(self.env, eff[0], p0) or !is_plain_ident(self.env, eff[1], p1))
        {
            return null;
        }
        const sub_env = self.env.scopes.items[res.scope].root;
        const se = self.env.node(def.body);
        if (se != .op or (se.op.kind != .conj_list and se.op.kind != .and_op)) return null;
        for (self.env.node_ids(se.op.args)) |sa| {
            if (self.match_one_bound_guard(
                sa,
                sub_env,
                prms[0].name,
                prms[1].name,
                &.{prms[0].name},
                true,
            )) |hit| return hit;
        }
        return null;
    }

    fn try_emit_inter_bound_guard(
        self: *Compiler,
        ti: usize,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.aux2 != 2) return false;
        const fbs = self.flat_bounds.items[t.aux1..][0..2];
        if (fbs[0].arity != 0 or fbs[1].arity != 0) return false;
        const n0 = self.env.str_ids(fbs[0].names)[fbs[0].name_idx];
        const n1 = self.env.str_ids(fbs[1].names)[fbs[1].name_idx];
        const hit = self.find_inter_bound_guard(body, t.env, t.bind_limit, n0, n1) orelse
            return false;
        const fb0 = fbs[0];
        _ = try self.emit(.{ .op = .load_local, .a = fb0.set_slot }, t.node);
        const dflag0: u8 = if (fb0.is_domain) domain_loop_flag else 0;
        _ = try self.emit(.{
            .op = .choice_iter_init,
            .flags = fb0.arity | dflag0,
            .a = fb0.val_slot,
        }, t.node);
        const br0 = (try self.bind_flat_bounds(t.aux1, 1, t.bind_limit)) orelse return true;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_fbounds, .aux1 = t.aux1 });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = br0.base });
        try self.push_task(.{
            .kind = .action_second_bound,
            .node = body,
            .env = t.env,
            .aux1 = t.aux1,
            .bind_limit = br0.head,
        });
        const g_bl: u16 = if (hit.is_def) blk: {
            const pbase: u32 = @intCast(self.binds.items.len);
            const ph = (try self.push_bind(.{
                .name = hit.param,
                .kind = .slot,
                .slot = fb0.val_slot,
                .prev = 0,
            })) orelse return true;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = pbase });
            break :blk ph;
        } else br0.head;
        try self.push_task(.{ .kind = .emit_guard_check, .node = hit.node });
        try self.push_task(.{
            .kind = .expr,
            .node = hit.node,
            .env = hit.env,
            .bind_limit = g_bl,
        });
        return true;
    }

    fn start_action_quant(
        self: *Compiler,
        ti: usize,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (try self.try_hoist_action_quant_guards(ti, bounds, body)) return;
        if (try self.try_unroll_bitset_quant(ti, false, true, bounds, body)) return;
        if (try self.try_unroll_const_dep_quant(ti, false, true, bounds, body)) return;
        const prep = (try self.prepare_flat_bounds(bounds)) orelse return;
        const single_var = bounds.len == 1 and prep.fcount == 1 and
            !bounds[0].is_tuple and bounds[0].names.len == 1;
        const ps_base: ?NodeId = if (single_var)
            self.unwrap_powerset_base(bounds[0].set_node)
        else
            null;
        const narrow = if (single_var and ps_base == null)
            try self.try_find_narrow_bitset_var(
                bounds[0].set_node,
                self.env.str_ids(bounds[0].names)[0],
                body,
                t.env,
            )
        else
            null;
        const tk = &self.tasks.items[ti];
        tk.slot = prep.saved_local;
        tk.aux1 = prep.fbase;
        tk.aux2 = prep.fcount;
        tk.aux3 = prep.set_slots_base;
        tk.aux4 = if (ps_base != null) 1 else if (narrow) |nw| 2 + @as(u32, nw.dom_cid) else 0;
        tk.step = 1;
        if (ps_base) |ps| {
            try self.push_task(.{
                .kind = .expr,
                .node = ps,
                .env = t.env,
                .bind_limit = t.bind_limit,
            });
        } else if (narrow) |nw| {
            try self.push_task(.{
                .kind = .emit_load_cur_var,
                .node = bounds[0].set_node,
                .slot = nw.vi,
            });
        } else {
            try self.push_bound_set_expr(bounds[0].set_node, t);
        }
    }

    fn compile_action_quant(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        bounds_r: ast.RangeSlice,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(body != invalid);
        if (is_forall) {
            if (self.expr_is_pure_guard(t.node, t.env, t.bind_limit)) {
                try self.compile_action_guard(ti);
                return;
            }
            self.aborted = true;
            return;
        }
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        if (t.step == 0) return self.start_action_quant(ti, bounds, body);
        if (t.aux4 == 1) return self.finish_action_powerset(ti, bounds, body);
        const direct = bounds.len == 1 and t.aux2 == 1;
        if (!direct) {
            const is_dom = self.unwrap_domain_arg(bounds[t.step - 1].set_node) != null;
            _ = try self.emit(.{ .op = .check_set, .flags = @intFromBool(is_dom) }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = @intCast(t.aux3 + t.step - 1) }, t.node);
            if (t.step < bounds.len) {
                self.tasks.items[ti].step = t.step + 1;
                try self.push_bound_set_expr(bounds[t.step].set_node, t);
                return;
            }
            if (try self.try_emit_inter_bound_guard(ti, body)) return;
        }
        try self.emit_choice_iters(t.aux1, t.aux2, direct, t.node);
        const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_fbounds, .aux1 = t.aux1 });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = br.base });
        try self.push_task(.{
            .kind = .action,
            .node = body,
            .env = t.env,
            .bind_limit = br.head,
        });
        if (t.aux4 >= 2) {
            const fb0 = self.flat_bounds.items[t.aux1];
            try self.push_task(.{
                .kind = .emit_narrow_check,
                .node = t.node,
                .slot = fb0.val_slot,
                .aux1 = t.aux4 - 2,
            });
        }
    }

    fn emit_choice_iters(
        self: *Compiler,
        fbase: u32,
        fcount: u32,
        direct: bool,
        span: NodeId,
    ) error{OutOfMemory}!void {
        assert(fbase + fcount <= self.flat_bounds.items.len);
        assert(span != invalid);
        const fbs = self.flat_bounds.items[fbase..][0..fcount];
        for (fbs) |fb| {
            if (!direct) _ = try self.emit(.{ .op = .load_local, .a = fb.set_slot }, span);
            const dflag: u8 = if (fb.is_domain) domain_loop_flag else 0;
            _ = try self.emit(.{
                .op = .choice_iter_init,
                .flags = fb.arity | dflag,
                .a = fb.val_slot,
            }, span);
        }
    }

    const PureWork = struct {
        kind: enum(u8) { node, pop_bound } = .node,
        node: NodeId = invalid,
        env: u32 = 0,
        bind: u16 = 0,
        depth: u8 = 0,
        count: u16 = 0,
    };

    const PureState = struct {
        stack: [256]PureWork = undefined,
        sp: usize = 0,
        bound: [128]StrId = undefined,
        bsp: usize = 0,

        fn is_bound(self: *const PureState, name: StrId) bool {
            assert(name != invalid);
            assert(self.bsp <= self.bound.len);
            var k = self.bsp;
            while (k > 0) {
                k -= 1;
                if (self.bound[k] == name) return true;
            }
            return false;
        }

        fn push(self: *PureState, item: PureWork) bool {
            assert(self.sp <= self.stack.len);
            assert(self.bsp <= self.bound.len);
            if (self.sp >= self.stack.len) return false;
            self.stack[self.sp] = item;
            self.sp += 1;
            return true;
        }

        fn push_nodes(self: *PureState, ns: []const NodeId, w: PureWork) bool {
            assert(self.sp <= self.stack.len);
            assert(w.node != invalid);
            for (ns) |n| {
                if (!self.push(.{
                    .node = n,
                    .env = w.env,
                    .bind = w.bind,
                    .depth = w.depth,
                })) return false;
            }
            return true;
        }

        fn push_bound_names(self: *PureState, nms: []const StrId) bool {
            assert(self.bsp <= self.bound.len);
            assert(self.sp <= self.stack.len);
            if (nms.len == 0) return true;
            if (self.bsp + nms.len > self.bound.len) return false;
            if (!self.push(.{ .kind = .pop_bound, .count = @intCast(nms.len) })) return false;
            for (nms) |nm| {
                self.bound[self.bsp] = nm;
                self.bsp += 1;
            }
            return true;
        }
    };

    fn expr_is_pure_guard(self: *Compiler, root: NodeId, root_env: u32, root_bind: u16) bool {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var ps: PureState = .{};
        _ = ps.push(.{ .node = root, .env = root_env, .bind = root_bind, .depth = 0 });
        var steps: u32 = 0;
        while (ps.sp > 0 and steps < 2048) : (steps += 1) {
            ps.sp -= 1;
            const w = ps.stack[ps.sp];
            if (w.kind == .pop_bound) {
                ps.bsp -= w.count;
                continue;
            }
            switch (self.env.node(w.node)) {
                .bool_lit, .int_lit, .str_lit, .at_val => {},
                .ident => |i| if (!self.pure_push_ref(
                    &ps,
                    i.name,
                    i.module_alias,
                    &.{},
                    w,
                )) return false,
                .apply => |a| if (!self.pure_push_ref(
                    &ps,
                    a.op_name,
                    a.module_alias,
                    self.env.node_ids(a.args),
                    w,
                )) return false,
                .op => |o| {
                    if (o.kind == .prime or o.kind == .unchanged or o.kind == .box_act or
                        o.kind == .angle_act or o.kind == .enabled)
                    {
                        return false;
                    }
                    if (!ps.push_nodes(self.env.node_ids(o.args), w)) return false;
                },
                else => if (!self.pure_push_compound(&ps, w)) return false,
            }
        }
        return ps.sp == 0;
    }

    fn pure_push_ref(
        self: *Compiler,
        ps: *PureState,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        w: PureWork,
    ) bool {
        assert(name != invalid);
        assert(ps.sp <= ps.stack.len);
        if (!ps.push_nodes(args, w)) return false;
        if (alias == invalid) {
            if (ps.is_bound(name)) return true;
            if (self.lookup_bind(name, w.bind)) |lb| {
                if (lb.kind == .slot or lb.kind == .const_val or lb.cache_slot != invalid_u16) {
                    return true;
                }
                if (w.depth >= max_inline_depth) return false;
                if (lb.kind == .let_def) {
                    if (!self.pure_push_params(ps, lb.def_id)) return false;
                }
                return ps.push(.{
                    .node = lb.node,
                    .env = lb.env,
                    .bind = lb.bind_base,
                    .depth = w.depth + 1,
                });
            }
        }
        const res = self.env.resolve_ref(name, alias, w.env, args) catch return false;
        return switch (res.kind) {
            .value, .builtin => true,
            .local => self.pure_push_local(ps, res.cell, w),
            .expr => w.depth < max_inline_depth and ps.push(.{
                .node = res.node,
                .env = res.env,
                .bind = 0,
                .depth = w.depth + 1,
            }),
            .sym => self.pure_push_sym(ps, res, w.depth),
            else => false,
        };
    }

    fn pure_push_params(self: *Compiler, ps: *PureState, d: DefId) bool {
        assert(d < self.env.store.defs.items.len);
        assert(ps.bsp <= ps.bound.len);
        const prms = self.env.def_params(d);
        if (prms.len == 0) return true;
        if (ps.bsp + prms.len > ps.bound.len) return false;
        if (!ps.push(.{ .kind = .pop_bound, .count = @intCast(prms.len) })) return false;
        for (prms) |p| {
            ps.bound[ps.bsp] = p.name;
            ps.bsp += 1;
        }
        return true;
    }

    fn pure_push_local(self: *Compiler, ps: *PureState, cell_id: u32, w: PureWork) bool {
        assert(cell_id < self.env.cells.items.len);
        assert(ps.sp <= ps.stack.len);
        const cell = self.env.cells.items[cell_id];
        if (cell.kind == .val) return true;
        if (w.depth >= max_inline_depth) return false;
        if (cell.kind == .thunk) return ps.push(.{
            .node = cell.a,
            .env = cell.b,
            .bind = w.bind,
            .depth = w.depth + 1,
        });
        if (cell.kind == .op_builtin) {
            return stdlib.table[cell.a].info.kind != .impure;
        }
        if (cell.kind == .let_val or cell.kind == .op_let or cell.kind == .op_def) {
            const def = self.env.def_of(cell.a);
            if (def.body == invalid) return false;
            if (def.is_recursive) {
                return !self.env.def_impure.items[cell.a] and
                    self.env.def_level.items[cell.a] <= 1;
            }
            if (!self.pure_push_params(ps, cell.a)) return false;
            return ps.push(.{
                .node = def.body,
                .env = cell.b,
                .bind = 0,
                .depth = w.depth + 1,
            });
        }
        return false;
    }

    fn pure_push_sym(self: *Compiler, ps: *PureState, res: ModelEnv.Res, depth: u8) bool {
        assert(res.kind == .sym);
        assert(ps.sp <= ps.stack.len);
        if (res.sym.kind == .variable or res.sym.kind == .constant) return true;
        if (res.sym.kind != .def or depth >= max_inline_depth) return false;
        var d = res.sym.id;
        var scope = res.scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            const ov = self.env.def_over.get(d) orelse break;
            if (ov.val != none) return true;
            if (ov.def == invalid or ov.table_len > 0 or ov.builtin != invalid) return false;
            d = ov.def;
            scope = self.env.over_scope(ov);
        } else return false;
        const def = self.env.def_of(d);
        if (def.body == invalid) return false;
        if (def.is_recursive) {
            return !self.env.def_impure.items[d] and self.env.def_level.items[d] <= 1;
        }
        if (!self.pure_push_params(ps, d)) return false;
        return ps.push(.{
            .node = def.body,
            .env = self.env.scopes.items[scope].root,
            .bind = 0,
            .depth = depth + 1,
        });
    }

    fn pure_push_compound(self: *Compiler, ps: *PureState, w: PureWork) bool {
        assert(w.node != invalid);
        assert(ps.sp <= ps.stack.len);
        const s = self.env.store;
        switch (self.env.node(w.node)) {
            .if_expr => |i| return ps.push_nodes(&.{ i.cond, i.then_br, i.else_br }, w),
            .case_expr => |c| {
                for (AstStore.get_slice(ast.CaseArm, &s.case_arms, c.arms)) |arm| {
                    if (!ps.push_nodes(&.{ arm.guard, arm.body }, w)) return false;
                }
                return c.other == invalid or ps.push_nodes(&.{c.other}, w);
            },
            .fcn_apply => |fa| return ps.push_nodes(&.{fa.fcn}, w) and
                ps.push_nodes(self.env.node_ids(fa.args), w),
            .field_access => |fa| return ps.push_nodes(&.{fa.rec}, w),
            .record, .record_set => |r| {
                for (AstStore.get_slice(ast.FieldNode, &s.field_nodes, r)) |fd| {
                    if (!ps.push_nodes(&.{fd.node}, w)) return false;
                }
                return true;
            },
            .except => |ex| {
                if (!ps.push_nodes(&.{ex.base}, w)) return false;
                for (AstStore.get_slice(ast.ExceptUpdate, &s.except_updates, ex.updates)) |up| {
                    if (!ps.push_nodes(&.{up.value}, w)) return false;
                    for (AstStore.get_slice(ast.ExceptPathElem, &s.except_paths, up.path)) |pe| {
                        if (!pe.is_field and !ps.push_nodes(&.{pe.key_node}, w)) return false;
                    }
                }
                return true;
            },
            .quant => |q| return self.pure_push_bounds(ps, q.bounds, q.body, w),
            .set_map => |sm| return self.pure_push_bounds(ps, sm.bounds, sm.elem, w),
            .fcn_def => |fd| return !fcn_is_self_recursive(self.env, fd) and
                self.pure_push_bounds(ps, fd.bounds, fd.body, w),
            .choose => |c| return self.pure_push_single_bound(ps, c.bound, c.body, w),
            .set_filter => |sf| return self.pure_push_single_bound(ps, sf.bound, sf.pred, w),
            .let_in => |l| return self.pure_push_let(ps, l.defs, l.insts, l.body, w),
            .label => |lb| return ps.push_nodes(&.{lb.body}, w),
            else => return false,
        }
    }

    fn pure_push_let(
        self: *Compiler,
        ps: *PureState,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        w: PureWork,
    ) bool {
        assert(body != invalid);
        assert(ps.sp <= ps.stack.len);
        if (insts_r.len > 0) return false;
        if (match_rec_set_extrema(self.env, defs_r, body)) |ex| {
            return ps.push_nodes(&.{ ex.set_node, ex.base_node }, w);
        }
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        if (ps.bsp + dids.len > ps.bound.len) return false;
        if (dids.len > 0 and !ps.push(.{ .kind = .pop_bound, .count = @intCast(dids.len) })) {
            return false;
        }
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.body == invalid or d.is_recursive) return false;
            ps.bound[ps.bsp] = d.name;
            ps.bsp += 1;
        }
        if (!ps.push_nodes(&.{body}, w)) return false;
        for (dids) |did| {
            if (!self.pure_push_params(ps, did)) return false;
            if (!ps.push_nodes(&.{self.env.def_of(did).body}, w)) return false;
        }
        return true;
    }

    fn pure_push_single_bound(
        self: *Compiler,
        ps: *PureState,
        b: ast.Bound,
        body: NodeId,
        w: PureWork,
    ) bool {
        assert(body != invalid);
        assert(ps.sp <= ps.stack.len);
        if (b.set_node == invalid) return false;
        if (!ps.push_nodes(&.{b.set_node}, w)) return false;
        if (!ps.push_bound_names(self.env.str_ids(b.names))) return false;
        return ps.push_nodes(&.{body}, w);
    }

    fn pure_push_bounds(
        self: *Compiler,
        ps: *PureState,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        w: PureWork,
    ) bool {
        assert(body != invalid);
        assert(ps.sp <= ps.stack.len);
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        for (bs) |b| {
            if (b.set_node == invalid) return false;
            if (!ps.push_nodes(&.{b.set_node}, w)) return false;
        }
        var total: u16 = 0;
        for (bs) |b| total += @intCast(b.names.len);
        if (ps.bsp + total > ps.bound.len) return false;
        if (total > 0 and !ps.push(.{ .kind = .pop_bound, .count = total })) return false;
        for (bs) |b| {
            for (self.env.str_ids(b.names)) |nm| {
                ps.bound[ps.bsp] = nm;
                ps.bsp += 1;
            }
        }
        return ps.push_nodes(&.{body}, w);
    }

    const FlatPrep = struct {
        saved_local: u16,
        fbase: u32,
        fcount: u16,
        set_slots_base: u16,
    };

    fn unwrap_domain_arg(self: *const Compiler, root: NodeId) ?NodeId {
        assert(root != invalid and self.env.frozen);
        var cur = root;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            switch (self.env.node(cur)) {
                .label => |lb| cur = lb.body,
                .op => |o| {
                    if (o.kind != .domain) return null;
                    const args = self.env.node_ids(o.args);
                    return if (args.len == 1) args[0] else null;
                },
                else => return null,
            }
        }
        return null;
    }

    fn unwrap_domain_arg_env(
        self: *const Compiler,
        root: NodeId,
        env0: u32,
        bl0: u16,
    ) ?struct { node: NodeId, env: u32, bl: u16 } {
        assert(root != invalid and env0 < self.env.cells.items.len);
        const u = self.unwrap_thunk(root, env0, bl0) orelse return null;
        const dom_n = self.unwrap_domain_arg(u.node) orelse return null;
        return .{ .node = dom_n, .env = u.env, .bl = u.bl };
    }

    fn prepare_flat_bounds(
        self: *Compiler,
        bounds: []const ast.Bound,
    ) error{OutOfMemory}!?FlatPrep {
        assert(self.next_local <= max_unit_locals);
        if (bounds.len == 0 or bounds.len > 16) {
            self.aborted = true;
            return null;
        }
        const saved = self.next_local;
        const set_base = self.alloc_locals(@intCast(bounds.len)) orelse return null;
        const fbase: u32 = @intCast(self.flat_bounds.items.len);
        for (bounds, 0..) |b, bi| {
            if (b.set_node == invalid or b.names.len == 0) {
                self.aborted = true;
                return null;
            }
            const sslot: u16 = set_base + @as(u16, @intCast(bi));
            const is_dom = self.unwrap_domain_arg(b.set_node) != null;
            if (b.is_tuple) {
                if (b.names.len > 16) {
                    self.aborted = true;
                    return null;
                }
                const vslot = self.alloc_locals(@intCast(1 + b.names.len)) orelse return null;
                try self.flat_bounds.append(self.gpa, .{
                    .set_slot = sslot,
                    .val_slot = vslot,
                    .arity = @intCast(b.names.len),
                    .is_domain = is_dom,
                    .names = b.names,
                    .name_idx = 0,
                });
            } else {
                var k: u16 = 0;
                while (k < b.names.len) : (k += 1) {
                    const vslot = self.alloc_locals(1) orelse return null;
                    try self.flat_bounds.append(self.gpa, .{
                        .set_slot = sslot,
                        .val_slot = vslot,
                        .arity = 0,
                        .is_domain = is_dom,
                        .names = b.names,
                        .name_idx = k,
                    });
                }
            }
        }
        const fcount: u16 = @intCast(self.flat_bounds.items.len - fbase);
        assert(fcount >= bounds.len);
        return .{
            .saved_local = saved,
            .fbase = fbase,
            .fcount = fcount,
            .set_slots_base = set_base,
        };
    }

    const BindRange = struct { base: u32, head: u16 };

    fn push_bind(self: *Compiler, b: LexBind) error{OutOfMemory}!?u16 {
        assert(b.name != invalid);
        assert(b.prev <= self.binds.items.len);
        if (self.binds.items.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return null;
        }
        try self.binds.append(self.gpa, b);
        return @intCast(self.binds.items.len);
    }

    fn bind_flat_bounds(
        self: *Compiler,
        fbase: u32,
        fcount: u32,
        parent_head: u16,
    ) error{OutOfMemory}!?BindRange {
        assert(fbase + fcount <= self.flat_bounds.items.len);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = parent_head;
        for (self.flat_bounds.items[fbase..][0..fcount]) |fb| {
            const nms = self.env.str_ids(fb.names);
            if (fb.arity > 0) {
                var k: u16 = 0;
                while (k < fb.arity) : (k += 1) {
                    head = (try self.push_bind(.{
                        .name = nms[k],
                        .kind = .slot,
                        .prev = head,
                        .slot = fb.val_slot + 1 + k,
                    })) orelse return null;
                }
            } else {
                head = (try self.push_bind(.{
                    .name = nms[fb.name_idx],
                    .kind = .slot,
                    .prev = head,
                    .slot = fb.val_slot,
                })) orelse return null;
            }
        }
        assert(self.binds.items.len >= bbase);
        return .{ .base = bbase, .head = head };
    }

    fn compile_case(
        self: *Compiler,
        ti: usize,
        arms_r: ast.RangeSlice,
        other: NodeId,
        is_action: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, arms_r);
        if (arms.len == 0) {
            self.aborted = true;
            return;
        }
        const kind: TaskKind = if (is_action) .action else .expr;
        if (t.step == 0) {
            self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = arms[0].guard,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const phase = t.step - 1;
        const arm_idx = phase / 2;
        if (arm_idx < arms.len) {
            if ((phase % 2) == 0) {
                const jnext = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux2 = jnext;
                self.tasks.items[ti].step = t.step + 1;
                try self.push_task(.{
                    .kind = kind,
                    .node = arms[arm_idx].body,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = !is_action and t.lazy,
                    .bind_limit = t.bind_limit,
                });
                return;
            }
            const jend = try self.emit(.{ .op = .jmp }, t.node);
            try self.patches.append(self.gpa, jend);
            self.code.items[t.aux2].a = self.rel_pc();
            self.tasks.items[ti].step = t.step + 1;
            const next_node = if (arm_idx + 1 < arms.len) arms[arm_idx + 1].guard else other;
            const next_kind: TaskKind = if (arm_idx + 1 < arms.len) .expr else kind;
            const next_lazy = (arm_idx + 1 >= arms.len) and !is_action and t.lazy;
            if (next_node != invalid) {
                try self.push_task(.{
                    .kind = next_kind,
                    .node = next_node,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = next_lazy,
                    .bind_limit = t.bind_limit,
                });
                return;
            }
            _ = try self.emit(.{ .op = .case_fail }, t.node);
        }
        const end_rel = self.rel_pc();
        for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
        self.patches.shrinkRetainingCapacity(t.aux1);
        _ = self.tasks.pop();
    }

    fn emit_unchanged(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        bind_limit: u16,
    ) error{OutOfMemory}!void {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var stack: [64]struct { node: NodeId, env: u32 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = root_env };
        var steps: u32 = 0;
        while (sp > 0 and steps < 128) : (steps += 1) {
            sp -= 1;
            const cur = stack[sp];
            const e = self.env.node(cur.node);
            if (e == .op and e.op.kind == .tuple) {
                const items = self.env.node_ids(e.op.args);
                if (sp + items.len > stack.len) {
                    self.aborted = true;
                    return;
                }
                var k = items.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp] = .{ .node = items[k], .env = cur.env };
                    sp += 1;
                }
                continue;
            }
            if (e == .ident) {
                if (self.lookup_bind(e.ident.name, bind_limit) == null) {
                    if (self.resolve_var_id(e.ident.name, e.ident.module_alias, cur.env)) |vi| {
                        _ = try self.emit(.{ .op = .unchanged_var, .a = @intCast(vi) }, cur.node);
                        continue;
                    }
                }
            }
            if (e == .ident or e == .apply) {
                const exp = self.env.expand_goal(cur.node, cur.env) catch {
                    self.aborted = true;
                    return;
                };
                if (exp) |ex| {
                    stack[sp] = .{ .node = ex.node, .env = ex.env };
                    sp += 1;
                    continue;
                }
            }
            self.aborted = true;
            return;
        }
        if (sp > 0) self.aborted = true;
    }

    fn as_primed_var_id(self: *Compiler, n: NodeId, env: u32, bind_limit: u16) ?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        if (ie.ident.module_alias == invalid and
            self.lookup_bind(ie.ident.name, bind_limit) != null)
        {
            return null;
        }
        return self.resolve_var_id(ie.ident.name, ie.ident.module_alias, env);
    }

    const VarRef = struct { vi: u32, is_nxt: bool };

    fn as_var_ref(self: *Compiler, n0: NodeId, env0: u32, bl0: u16, primed0: bool) ?VarRef {
        assert(n0 != invalid);
        assert(env0 < self.env.cells.items.len);
        var n = n0;
        var env = env0;
        var bl = bl0;
        var primed = primed0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            const e = self.env.node(n);
            if (e == .op and e.op.kind == .prime) {
                if (primed or !self.allow_nxt_reads) return null;
                const args = self.env.node_ids(e.op.args);
                if (args.len != 1) return null;
                primed = true;
                n = args[0];
                continue;
            }
            if (e != .ident) return null;
            if (e.ident.module_alias == invalid) {
                if (self.lookup_bind(e.ident.name, bl)) |lb| {
                    if (lb.kind != .thunk) return null;
                    n = lb.node;
                    env = lb.env;
                    bl = lb.bind_base;
                    continue;
                }
            }
            const vi = self.resolve_var_id(e.ident.name, e.ident.module_alias, env) orelse
                return null;
            return .{ .vi = vi, .is_nxt = primed };
        }
        return null;
    }

    fn as_cur_var_id(self: *Compiler, n0: NodeId, env0: u32, bl0: u16) ?u32 {
        assert(n0 != invalid);
        assert(env0 < self.env.cells.items.len);
        var n = n0;
        var env = env0;
        var bl = bl0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            const ie = self.env.node(n);
            if (ie != .ident) return null;
            if (ie.ident.module_alias == invalid) {
                if (self.lookup_bind(ie.ident.name, bl)) |lb| {
                    if (lb.kind != .thunk) return null;
                    n = lb.node;
                    env = lb.env;
                    bl = lb.bind_base;
                    continue;
                }
                const res = self.env.resolve_ref(ie.ident.name, invalid, env, &.{}) catch {
                    return null;
                };
                if (res.kind == .local) {
                    const cell = self.env.cells.items[res.cell];
                    if (cell.kind == .thunk and cell.a != invalid) {
                        n = cell.a;
                        env = cell.b;
                        bl = 0;
                        continue;
                    }
                    if (cell.kind == .let_val) {
                        const def = self.env.def_of(cell.a);
                        if (def.body != invalid and !def.is_recursive and
                            !self.env.def_impure.items[cell.a] and
                            self.env.def_params(cell.a).len == 0)
                        {
                            n = def.body;
                            env = cell.b;
                            bl = 0;
                            continue;
                        }
                    }
                    return null;
                }
            }
            return self.resolve_var_id(ie.ident.name, ie.ident.module_alias, env);
        }
        return null;
    }

    fn as_self_set_add(
        self: *Compiler,
        rhs: NodeId,
        vi: u32,
        env_id: u32,
        bl: u16,
    ) ?NodeId {
        assert(rhs != invalid);
        assert(env_id < self.env.cells.items.len);
        if (self.env.any_shadowed_ops != 0) return null;
        const o = switch (self.env.node(rhs)) {
            .op => |op| op,
            else => return null,
        };
        if (o.kind != .cup) return null;
        const cargs = self.env.node_ids(o.args);
        if (cargs.len != 2) return null;
        if (self.as_cur_var_id(cargs[0], env_id, bl) == vi) {
            const se = self.env.node(cargs[1]);
            if (se == .op and se.op.kind == .set_enum) {
                const sargs = self.env.node_ids(se.op.args);
                if (sargs.len == 1) return sargs[0];
            }
        }
        if (self.as_cur_var_id(cargs[1], env_id, bl) == vi) {
            const se = self.env.node(cargs[0]);
            if (se == .op and se.op.kind == .set_enum) {
                const sargs = self.env.node_ids(se.op.args);
                if (sargs.len == 1) return sargs[0];
            }
        }
        return null;
    }

    fn as_self_set_del(
        self: *Compiler,
        rhs: NodeId,
        vi: u32,
        env_id: u32,
        bl: u16,
    ) ?NodeId {
        assert(rhs != invalid);
        assert(env_id < self.env.cells.items.len);
        if (self.env.any_shadowed_ops != 0) return null;
        const o = switch (self.env.node(rhs)) {
            .op => |op| op,
            else => return null,
        };
        if (o.kind != .set_diff) return null;
        const cargs = self.env.node_ids(o.args);
        if (cargs.len != 2 or self.as_cur_var_id(cargs[0], env_id, bl) != vi) return null;
        const se = self.env.node(cargs[1]);
        if (se == .op and se.op.kind == .set_enum) {
            const sargs = self.env.node_ids(se.op.args);
            if (sargs.len == 1) return sargs[0];
        }
        return null;
    }

    fn as_self_except(self: *Compiler, rhs: NodeId, vi: u32, env: u32, bind_limit: u16) bool {
        assert(rhs != invalid);
        assert(vi < max_mask_vars);
        const re = self.env.node(rhs);
        if (re != .except) return false;
        const bvi = self.as_cur_var_id(re.except.base, env, bind_limit) orelse return false;
        if (bvi != vi) return false;
        const ups = AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            re.except.updates,
        );
        if (ups.len == 0) return false;
        for (ups) |up| {
            if (up.path.len == 0 or up.path.len > 16) return false;
        }
        return true;
    }

    fn lookup_bind(self: *const Compiler, name: StrId, head: u16) ?LexBind {
        assert(name != invalid);
        assert(head <= self.binds.items.len);
        var cur = head;
        var steps: u16 = 0;
        while (cur != 0 and steps < 512) : (steps += 1) {
            const b = self.binds.items[cur - 1];
            if (b.name == name) return b;
            cur = b.prev;
        }
        return null;
    }

    fn step_compile_expr(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .expr);
        if (self.allow_const_fold and t.step == 0 and !t.primed and
            (t.bind_limit == 0 or !self.expr_uses_non_const_binds(t.node, t.bind_limit)))
        {
            if (try self.try_const_fold(t)) return;
        }
        switch (self.env.node(t.node)) {
            .bool_lit => |b| try self.emit_const_and_pop(self.env.pool.mk_bool(b), t.node),
            .int_lit => |x| {
                const v = self.env.pool.mk_int(x) catch {
                    self.aborted = true;
                    return;
                };
                try self.emit_const_and_pop(v, t.node);
            },
            .str_lit => |s| {
                const v = self.env.pool.mk_str(s) catch {
                    self.aborted = true;
                    return;
                };
                try self.emit_const_and_pop(v, t.node);
            },
            .at_val => {
                const lb = self.lookup_bind(eval.at_name, t.bind_limit) orelse {
                    self.aborted = true;
                    return;
                };
                assert(lb.kind == .slot);
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .load_local, .a = lb.slot }, t.node);
            },
            .ident => |i| try self.compile_ref(ti, i.name, i.module_alias, &.{}),
            .apply => |a| try self.compile_ref(
                ti,
                a.op_name,
                a.module_alias,
                self.env.node_ids(a.args),
            ),
            .op => |o| try self.compile_expr_op(ti, o.kind, self.env.node_ids(o.args)),
            .fcn_apply => |fa| try self.compile_fcn_apply(ti, fa.fcn, fa.args),
            .field_access => |fa| try self.compile_field_access(ti, fa.rec, fa.field),
            .if_expr => |i| try self.compile_expr_if(ti, i.cond, i.then_br, i.else_br),
            .case_expr => |c| try self.compile_case(ti, c.arms, c.other, false),
            .record => |r| try self.compile_record_like(ti, r, .mk_record),
            .record_set => |r| try self.compile_record_like(ti, r, .mk_rec_set),
            .except => |ex| try self.compile_except(ti, ex.base, ex.updates),
            .quant => |q| try self.compile_quant(ti, q.is_forall, q.bounds, q.body),
            .choose => |c| try self.compile_choose(ti, c.bound, c.body),
            .set_filter => |sf| try self.compile_set_filter(ti, sf.bound, sf.pred),
            .set_map => |sm| try self.compile_build_comp(ti, sm.bounds, sm.elem, false),
            .fcn_def => |fd| if (fcn_is_self_recursive(self.env, fd)) {
                self.aborted = true;
            } else try self.compile_build_comp(ti, fd.bounds, fd.body, true),
            .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
            .label => |lb| {
                self.tasks.items[ti].node = lb.body;
            },
            else => self.aborted = true,
        }
    }

    fn const_fold_candidate(e: ast.Expr) bool {
        return switch (e) {
            .record, .record_set, .apply => true,
            .op => |o| switch (o.kind) {
                .set_enum,
                .dot_dot,
                .fcn_set,
                .powerset,
                .cross,
                .cup,
                .cap,
                .set_diff,
                .tuple,
                => true,
                else => false,
            },
            else => false,
        };
    }

    fn safe_to_promote_const(pool: *const ValuePool, root: ValueId, lazy: bool) bool {
        assert(root != none);
        assert(pool.consistent());
        if (pool.has_lazy_above(root, 0)) return false;
        var stk: [64]ValueId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 256) : (steps += 1) {
            sp -= 1;
            const id = stk[sp];
            const e = pool.get(id);
            switch (e.tag) {
                .lazy_fcn, .filter_set => return false,
                .cup, .cap, .diff, .union_set => {
                    if (!lazy and e.fin) {
                        const sz = pool.known_size(id);
                        if (sz > 256) return false;
                        if (sz < 0) {
                            if (e.tag == .union_set) return false;
                            const sa = pool.known_size(e.a);
                            const sb = pool.known_size(e.b);
                            if (sa < 0 or sa > 256) return false;
                            if (e.tag == .cup and (sb < 0 or sb > 256)) return false;
                        }
                    }
                    if (e.tag == .union_set) {
                        if (sp + e.n > stk.len) return false;
                        for (0..e.n) |k| {
                            stk[sp] = pool.kid(id, @intCast(k));
                            sp += 1;
                        }
                    } else {
                        if (sp + 2 > stk.len) return false;
                        stk[sp] = e.a;
                        stk[sp + 1] = e.b;
                        sp += 2;
                    }
                },
                .set_enum => if (e.b != 0 and e.n > 256) return false,
                .subset, .seq_set, .k_subset => {
                    if (sp >= stk.len) return false;
                    stk[sp] = e.a;
                    sp += 1;
                },
                .fcn_set => {
                    if (sp + 2 > stk.len) return false;
                    stk[sp] = e.a;
                    stk[sp + 1] = e.b;
                    sp += 2;
                },
                .rec_set, .cross => {
                    const start = if (e.tag == .rec_set) e.n else 0;
                    const end = if (e.tag == .rec_set) e.n * 2 else e.n;
                    if (sp + (end - start) > stk.len) return false;
                    for (start..end) |k| {
                        stk[sp] = pool.kid(id, @intCast(k));
                        sp += 1;
                    }
                },
                else => {},
            }
        }
        return sp == 0;
    }

    fn expr_uses_non_const_binds(self: *const Compiler, root: NodeId, bind_limit: u16) bool {
        assert(root != invalid and bind_limit > 0);
        assert(bind_limit <= self.binds.items.len);
        var stk: [128]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            switch (self.env.node(stk[sp])) {
                .bool_lit, .int_lit, .str_lit => {},
                .at_val => return true,
                .ident => |id| {
                    if (id.module_alias == invalid) {
                        if (self.lookup_bind(id.name, bind_limit)) |lb| {
                            if (lb.kind != .const_val) return true;
                        }
                    }
                },
                .apply => |a| {
                    if (a.module_alias == invalid and
                        self.lookup_bind(a.op_name, bind_limit) != null) return true;
                    if (!push_nodes_cap(&stk, &sp, self.env.node_ids(a.args))) return true;
                },
                .op => |o| {
                    if (!push_nodes_cap(&stk, &sp, self.env.node_ids(o.args))) return true;
                },
                .record, .record_set => |r| {
                    const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                    if (sp + fds.len > stk.len) return true;
                    for (fds) |fd| {
                        stk[sp] = fd.node;
                        sp += 1;
                    }
                },
                .fcn_apply => |fa| {
                    if (sp + 1 > stk.len) return true;
                    stk[sp] = fa.fcn;
                    sp += 1;
                    if (!push_nodes_cap(&stk, &sp, self.env.node_ids(fa.args))) return true;
                },
                .field_access => |fa| if (!push_nodes_cap(&stk, &sp, &.{fa.rec})) return true,
                .label => |lb| if (!push_nodes_cap(&stk, &sp, &.{lb.body})) return true,
                else => return true,
            }
        }
        return sp > 0;
    }

    fn push_const_binds_to_env(
        self: *Compiler,
        base_env: u32,
        bind_limit: u16,
    ) error{OutOfMemory}!u32 {
        assert(base_env < self.env.cells.items.len);
        assert(bind_limit <= self.binds.items.len);
        assert(self.env.frozen);
        var chain: [16]LexBind = undefined;
        var n: usize = 0;
        var cur = bind_limit;
        while (cur > 0) {
            const lb = self.binds.items[cur - 1];
            if (lb.kind == .const_val and n < chain.len) {
                chain[n] = lb;
                n += 1;
            }
            cur = lb.prev;
        }
        var eff_env = base_env;
        const scope = self.env.cells.items[base_env].scope;
        var k: usize = n;
        while (k > 0) {
            k -= 1;
            const id: u32 = @intCast(self.env.cells.items.len);
            try self.env.cells.append(self.env.gpa, .{
                .kind = .val,
                .name = chain[k].name,
                .next = eff_env,
                .scope = scope,
                .a = chain[k].val,
                .b = 0,
            });
            eff_env = id;
        }
        return eff_env;
    }

    fn expr_uses_lex_binds(self: *const Compiler, root: NodeId, bind_limit: u16) bool {
        assert(root != invalid and bind_limit > 0);
        assert(bind_limit <= self.binds.items.len);
        var stk: [32]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            switch (self.env.node(stk[sp])) {
                .bool_lit, .int_lit, .str_lit => {},
                .at_val => return true,
                .ident => |id| {
                    if (id.module_alias == invalid and
                        self.lookup_bind(id.name, bind_limit) != null)
                    {
                        return true;
                    }
                },
                .apply => |a| {
                    if (a.module_alias == invalid and
                        self.lookup_bind(a.op_name, bind_limit) != null) return true;
                    const args = self.env.node_ids(a.args);
                    if (sp + args.len > stk.len) return true;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .op => |o| {
                    const args = self.env.node_ids(o.args);
                    if (sp + args.len > stk.len) return true;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .record, .record_set => |r| {
                    const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                    if (sp + fds.len > stk.len) return true;
                    for (fds) |fd| {
                        stk[sp] = fd.node;
                        sp += 1;
                    }
                },
                .fcn_apply => |fa| {
                    const args = self.env.node_ids(fa.args);
                    if (sp + 1 + args.len > stk.len) return true;
                    stk[sp] = fa.fcn;
                    sp += 1;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .field_access => |fa| {
                    if (sp >= stk.len) return true;
                    stk[sp] = fa.rec;
                    sp += 1;
                },
                .label => |lb| {
                    if (sp >= stk.len) return true;
                    stk[sp] = lb.body;
                    sp += 1;
                },
                else => return true,
            }
        }
        return sp > 0;
    }

    fn try_const_fold(self: *Compiler, t: Task) error{OutOfMemory}!bool {
        assert(!t.primed);
        assert(self.allow_const_fold);
        if (self.env.cells.items.len > self.env.cells_frozen or
            self.env.scopes.items.len > self.env.scopes_frozen) return false;
        if (!const_fold_candidate(self.env.node(t.node))) return false;
        const mark = self.env.mark_scratch();
        const eff_env = if (t.bind_limit != 0)
            try self.push_const_binds_to_env(t.env, t.bind_limit)
        else
            t.env;
        const mi = MaskAnalyzer.analyze(self.env, t.node, eff_env, false);
        if (!mi.parallel_safe or !mi.closed or mi.read_cur != 0 or mi.read_nxt != 0) {
            self.env.restore_scratch_env(mark);
            return false;
        }
        var v = self.env.eval_const_bounded(
            t.node,
            eff_env,
            t.lazy,
            const_fold_budget,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.pool.err_msg.clearRetainingCapacity();
            self.env.reset_scratch();
            return false;
        };
        if (t.enum_const_set and !t.lazy and self.env.pool.is_set(v) and
            self.env.pool.get(v).tag != .set_enum and
            self.env.pool.get(v).tag != .interval and
            bounded_set_upper(&self.env.pool, v, 64) != null)
        {
            const en = self.env.pool.elems(v) catch |err| blk: {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                self.env.pool.err_msg.clearRetainingCapacity();
                break :blk v;
            };
            if (self.env.pool.elem_count(en) <= 64) v = en;
        }
        if (!safe_to_promote_const(&self.env.pool, v, t.lazy)) {
            self.env.reset_scratch();
            return false;
        }
        const p = (if (t.lazy)
            self.env.pool.promote_keep_lazy(v)
        else
            self.env.pool.promote(v)) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            self.env.pool.err_msg.clearRetainingCapacity();
            self.env.reset_scratch();
            return false;
        };
        if (t.lazy and self.env.pool.is_set(p)) {
            self.env.pool.ensure(.prep, p) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                self.env.pool.err_msg.clearRetainingCapacity();
                self.env.reset_scratch();
                return false;
            };
        }
        self.env.reset_scratch();
        try self.emit_const_and_pop(p, t.node);
        return true;
    }

    fn emit_const_and_pop(self: *Compiler, v: ValueId, span: NodeId) error{OutOfMemory}!void {
        assert(v != none);
        assert(self.tasks.items.len > 0);
        _ = self.tasks.pop();
        const ci = (try self.intern_const(v)) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = ci }, span);
    }

    fn compile_bind(self: *Compiler, lb: LexBind, t: Task) error{OutOfMemory}!void {
        assert(lb.name != invalid);
        assert(self.tasks.items.len > 0);
        _ = self.tasks.pop();
        switch (lb.kind) {
            .slot => _ = try self.emit(.{ .op = .load_local, .a = lb.slot }, t.node),
            .const_val => {
                const ci = (try self.intern_const(lb.val)) orelse return;
                _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
            },
            .thunk => {
                const use_cache = lb.cache_slot != invalid_u16 and !t.primed and
                    (!t.lazy or self.is_always_eager_let(lb.node));
                if (use_cache) {
                    const pc = try self.emit(
                        .{ .op = .load_or_call_thunk, .a = lb.cache_slot, .b = 0 },
                        t.node,
                    );
                    try self.thunk_patches.append(self.gpa, .{ .slot = lb.cache_slot, .pc = pc });
                    return;
                }
                if (self.inline_depth >= max_inline_depth) {
                    self.aborted = true;
                    return;
                }
                self.inline_depth += 1;
                try self.push_task(.{ .kind = .pop_depth });
                try self.push_task(.{
                    .kind = .expr,
                    .node = lb.node,
                    .env = lb.env,
                    .primed = t.primed,
                    .lazy = t.lazy,
                    .bind_limit = lb.bind_base,
                });
            },
            .let_def, .op_lambda, .op_def, .rec_fcn => self.aborted = true,
        }
    }

    fn compile_ref(
        self: *Compiler,
        ti: usize,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(name != invalid);
        if (alias == invalid) {
            if (self.lookup_bind(name, t.bind_limit)) |lb| {
                if (try self.compile_ref_bind(lb, args, t)) return;
            }
        }
        if (try self.try_inline_call(ti, false)) return;
        const res = self.env.resolve_ref(name, alias, t.env, args) catch {
            self.aborted = true;
            return;
        };
        const eff_args = args[res.skip..];
        switch (res.kind) {
            .local => {
                const cell = self.env.cells.items[res.cell];
                if (cell.kind == .val and eff_args.len == 0) {
                    try self.emit_const_and_pop(cell.a, t.node);
                    return;
                }
                if (cell.kind == .thunk and eff_args.len == 0) {
                    if (try self.try_compile_env_thunk(res.cell, cell.a, cell.b, t)) return;
                    return self.inline_expr_task(cell.a, cell.b, t);
                }
                self.aborted = true;
            },
            .value => if (eff_args.len == 0) {
                try self.emit_const_and_pop(res.node, t.node);
            } else {
                self.aborted = true;
            },
            .sym => try self.compile_sym_ref(ti, res, eff_args),
            .builtin => try self.compile_builtin(ti, res.builtin, eff_args),
            .expr => if (eff_args.len == 0) {
                if (self.inst_cache_enabled and self.env.node(res.node) != .set_filter) {
                    if (try self.try_compile_inst_cached(res.node, res.env, t)) return;
                }
                try self.inline_expr_task(res.node, res.env, t);
            } else {
                self.aborted = true;
            },
            else => self.aborted = true,
        }
    }

    fn compile_ref_bind(
        self: *Compiler,
        lb: LexBind,
        args: []const NodeId,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(lb.name != invalid and self.tasks.items.len > 0);
        if (lb.kind == .let_def or lb.kind == .op_def) {
            if (!(try self.inline_def_body(lb.def_id, lb.env, args, lb.bind_base, false, t))) {
                self.aborted = true;
            }
            return true;
        }
        if (lb.kind == .op_lambda) {
            if (!(try self.inline_lambda_body(lb.node, lb.env, args, lb.bind_base, false, t))) {
                self.aborted = true;
            }
            return true;
        }
        if (args.len == 0) {
            try self.compile_bind(lb, t);
            return true;
        }
        return false;
    }

    fn try_compile_env_thunk(
        self: *Compiler,
        cell_id: u32,
        node: NodeId,
        env_id: u32,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        if (!self.env_thunk_enabled or t.primed or cell_id >= self.env.cells_frozen) return false;
        if (t.lazy and !self.is_always_eager_let(node)) return false;
        if (!self.is_let_cache_worthy(node, env_id, true)) return false;
        if (!self.expr_is_pure_guard(node, env_id, 0)) return false;
        const slot = self.alloc_env_thunk_slot(cell_id, node, env_id) orelse return false;
        _ = self.tasks.pop();
        const pc = try self.emit(.{ .op = .load_or_call_thunk, .a = slot, .b = 0 }, t.node);
        try self.thunk_patches.append(self.gpa, .{ .slot = slot, .pc = pc });
        return true;
    }

    fn try_compile_def_thunk(
        self: *Compiler,
        def_id: DefId,
        node: NodeId,
        env_id: u32,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(node != invalid and env_id < self.env.cells.items.len);
        assert(def_id < self.env.store.defs.items.len);
        if (!self.env_thunk_enabled or t.primed) return false;
        const key: u32 = def_id | 0x8000_0000;
        if (!self.expr_is_pure_guard(node, env_id, 0)) return false;
        const slot = self.alloc_env_thunk_slot(key, node, env_id) orelse return false;
        _ = self.tasks.pop();
        const pc = try self.emit(.{ .op = .load_or_call_thunk, .a = slot, .b = 0 }, t.node);
        try self.thunk_patches.append(self.gpa, .{ .slot = slot, .pc = pc });
        return true;
    }

    fn try_compile_inst_cached(
        self: *Compiler,
        node: NodeId,
        env_id: u32,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        if (self.inline_depth >= max_inline_depth) return false;
        const cslot = self.alloc_inst_cache_slot(node, env_id, t.primed) orelse return false;
        _ = self.tasks.pop();
        const jpc = try self.emit(.{ .op = .jmp_if_cached, .a = cslot, .b = 0 }, t.node);
        self.inline_depth += 1;
        try self.push_task(.{
            .kind = .finish_inst_cache,
            .node = t.node,
            .slot = cslot,
            .aux1 = jpc,
        });
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{
            .kind = .expr,
            .node = node,
            .env = env_id,
            .primed = t.primed,
            .lazy = false,
            .bind_limit = 0,
        });
        return true;
    }

    fn inline_expr_task(self: *Compiler, node: NodeId, env: u32, t: Task) error{OutOfMemory}!void {
        assert(node != invalid);
        assert(env < self.env.cells.items.len);
        if (self.inline_depth >= max_inline_depth) {
            self.aborted = true;
            return;
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{
            .kind = .expr,
            .node = node,
            .env = env,
            .primed = t.primed,
            .lazy = t.lazy,
            .bind_limit = t.bind_limit,
        });
    }

    fn compile_sym_ref(
        self: *Compiler,
        ti: usize,
        res: ModelEnv.Res,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(res.kind == .sym);
        switch (res.sym.kind) {
            .variable => {
                if (args.len != 0) {
                    self.aborted = true;
                    return;
                }
                const vi = self.env.var_index.get(res.name) orelse {
                    self.aborted = true;
                    return;
                };
                if (t.primed and !self.allow_nxt_reads) {
                    self.aborted = true;
                    return;
                }
                _ = self.tasks.pop();
                const op: Op = if (t.primed) .load_nxt_var else .load_cur_var;
                _ = try self.emit(.{ .op = op, .a = @intCast(vi) }, t.node);
            },
            .constant => {
                if (args.len != 0) {
                    self.aborted = true;
                    return;
                }
                const ov = self.env.const_vals.get(res.name) orelse {
                    self.aborted = true;
                    return;
                };
                var cval = ov.val;
                if (cval == none and ov.def != invalid and
                    self.env.def_params(ov.def).len == 0 and !self.env.def_impure.items[ov.def])
                {
                    const key = (@as(u64, ov.def) << 32) | self.env.over_scope(ov);
                    cval = self.env.def_cache.get(key) orelse none;
                }
                if (cval == none) {
                    self.aborted = true;
                    return;
                }
                try self.emit_const_and_pop(cval, t.node);
            },
            else => self.aborted = true,
        }
    }

    const ResolvedOpArg = struct {
        kind: enum(u8) { lambda, def_ref },
        node: NodeId = invalid,
        def_id: DefId = invalid,
        env: u32 = invalid,
        bl: u16 = 0,
    };

    fn resolve_op_arg(
        self: *const Compiler,
        arg: NodeId,
        env: u32,
        bl: u16,
        arity: u8,
    ) ?ResolvedOpArg {
        assert(arg != invalid and arity > 0);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(arg)) {
            .lambda => |lb| {
                const prms = AstStore.get_slice(ast.Param, &self.env.store.params, lb.params);
                if (prms.len != arity) return null;
                for (prms) |p| if (p.arity != 0) return null;
                return .{ .kind = .lambda, .node = arg, .env = env, .bl = bl };
            },
            .ident => |id| {
                if (id.module_alias == invalid) {
                    if (self.lookup_bind(id.name, bl)) |lb| {
                        return self.resolve_op_bind(lb, arity);
                    }
                }
                const res = self.env.resolve_ref(id.name, id.module_alias, env, &.{}) catch
                    return null;
                if (res.kind != .sym or res.sym.kind != .def) return null;
                const d = res.sym.id;
                const def = self.env.def_of(d);
                if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d] or
                    self.env.def_over.contains(d)) return null;
                const ps = self.env.def_params(d);
                if (ps.len != arity) return null;
                for (ps) |p| if (p.arity != 0) return null;
                return .{
                    .kind = .def_ref,
                    .def_id = d,
                    .env = self.env.scopes.items[res.scope].root,
                    .bl = 0,
                };
            },
            else => return null,
        }
    }

    fn resolve_op_bind(self: *const Compiler, lb: LexBind, arity: u8) ?ResolvedOpArg {
        assert(lb.name != invalid and arity > 0);
        if (lb.kind == .op_lambda) {
            const lm = self.env.node(lb.node).lambda;
            const ps = AstStore.get_slice(ast.Param, &self.env.store.params, lm.params);
            if (ps.len != arity) return null;
            return .{ .kind = .lambda, .node = lb.node, .env = lb.env, .bl = lb.bind_base };
        }
        if (lb.kind == .let_def or lb.kind == .op_def) {
            const ps = self.env.def_params(lb.def_id);
            if (ps.len != arity) return null;
            for (ps) |p| if (p.arity != 0) return null;
            return .{
                .kind = .def_ref,
                .def_id = lb.def_id,
                .env = lb.env,
                .bl = lb.bind_base,
            };
        }
        return null;
    }

    fn inline_lambda_body(
        self: *Compiler,
        lam_node: NodeId,
        lam_env: u32,
        args: []const NodeId,
        base_bind: u16,
        is_action: bool,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(lam_node != invalid and lam_env < self.env.cells.items.len);
        const lm = self.env.node(lam_node).lambda;
        const prms = AstStore.get_slice(ast.Param, &self.env.store.params, lm.params);
        if (prms.len != args.len or self.inline_depth >= max_inline_depth) return false;
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = base_bind;
        for (prms, args) |p, a| {
            head = (try self.push_bind(.{
                .name = p.name,
                .kind = .thunk,
                .prev = head,
                .node = a,
                .env = t.env,
                .bind_base = t.bind_limit,
            })) orelse return false;
        }
        const cbase_opt: ?u16 = if (!is_action and !t.primed)
            try self.alloc_let_caches(bbase, t.node, false)
        else
            null;
        try self.push_scoped_body(bbase, cbase_opt, lm.body, lam_env, head, is_action, t);
        return true;
    }

    fn inline_def_body(
        self: *Compiler,
        d: DefId,
        body_env: u32,
        args: []const NodeId,
        base_bind: u16,
        is_action: bool,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(d < self.env.store.defs.items.len);
        assert(body_env < self.env.cells.items.len);
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return false;
        const prms = self.env.def_params(d);
        if (prms.len != args.len or self.inline_depth >= max_inline_depth) return false;
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = base_bind;
        for (prms, args) |p, a| {
            if (p.arity > 0) {
                const ro = self.resolve_op_arg(a, t.env, t.bind_limit, p.arity) orelse {
                    self.binds.shrinkRetainingCapacity(bbase);
                    return false;
                };
                head = (try self.push_bind(switch (ro.kind) {
                    .lambda => .{
                        .name = p.name,
                        .kind = .op_lambda,
                        .prev = head,
                        .node = ro.node,
                        .env = ro.env,
                        .bind_base = ro.bl,
                    },
                    .def_ref => .{
                        .name = p.name,
                        .kind = .op_def,
                        .prev = head,
                        .def_id = ro.def_id,
                        .env = ro.env,
                        .bind_base = ro.bl,
                    },
                })) orelse return false;
            } else {
                head = (try self.push_bind(.{
                    .name = p.name,
                    .kind = .thunk,
                    .prev = head,
                    .node = a,
                    .env = t.env,
                    .bind_base = t.bind_limit,
                })) orelse return false;
            }
        }
        const cbase_opt: ?u16 = if (!is_action and !t.primed)
            try self.alloc_let_caches(bbase, t.node, false)
        else
            null;
        try self.push_scoped_body(bbase, cbase_opt, def.body, body_env, head, is_action, t);
        return true;
    }

    fn try_inline_call(self: *Compiler, ti: usize, is_action: bool) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const name, const alias, const args_r = switch (self.env.node(t.node)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return false,
        };
        if (alias == invalid and self.lookup_bind(name, t.bind_limit) != null) return false;
        const all_args = self.env.node_ids(args_r);
        const res = self.env.resolve_ref(name, alias, t.env, all_args) catch return false;
        const args = all_args[res.skip..];
        if (res.kind == .local) {
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .let_val and !is_action and t.kind != .enabled_guard and
                t.kind != .field_proj and args.len == 0)
            {
                const def = self.env.def_of(cell.a);
                if (def.body != invalid and !def.is_recursive and
                    !self.env.def_impure.items[cell.a] and self.env.def_params(cell.a).len == 0)
                {
                    if (try self.try_compile_env_thunk(res.cell, def.body, cell.b, t)) return true;
                }
            }
            if (cell.kind == .let_val or cell.kind == .op_let) {
                return self.inline_def_body(cell.a, cell.b, args, 0, is_action, t);
            }
            return false;
        }
        if (res.kind != .sym or res.sym.kind != .def) return false;
        var d = res.sym.id;
        var scope = res.scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[d]) return false;
            const ov = self.env.def_over.get(d) orelse break;
            if (ov.val != none) {
                if (!is_action and args.len == 0) {
                    try self.emit_const_and_pop(ov.val, t.node);
                    return true;
                }
                return false;
            }
            if (ov.def == invalid or ov.table_len > 0 or ov.builtin != invalid) return false;
            d = ov.def;
            scope = self.env.over_scope(ov);
        } else return false;
        if (!is_action and args.len == 0 and self.env.def_params(d).len == 0) {
            const key = (@as(u64, d) << 32) | scope;
            if (self.env.def_cache.get(key)) |cv| {
                try self.emit_const_and_pop(cv, t.node);
                return true;
            }
            if (self.env.def_level.items[d] == 0 and !self.env.def_impure.items[d] and
                scope < self.env.scopes_frozen and is_cache_worthy_const(self.env, d))
            {
                const ki = (try self.intern_def_key(key)) orelse return false;
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .load_def_cache, .a = ki }, t.node);
                return true;
            }
        }
        if (!is_action and t.kind != .enabled_guard and t.kind != .field_proj) {
            if (try self.try_compile_def_special(d, scope, args, t)) return true;
        }
        return self.inline_def_body(d, self.env.scopes.items[scope].root, args, 0, is_action, t);
    }

    fn try_compile_def_special(
        self: *Compiler,
        d: DefId,
        scope: u32,
        args: []const NodeId,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes.items.len);
        if (!t.primed) {
            if (try self.try_compile_rec_call(d, scope, args, t)) return true;
            if (try self.try_compile_set_def_thunk(d, scope, args, t)) return true;
            return self.try_compile_memo_def_call(d, scope, args, t);
        }
        if (args.len == 0 and self.allow_nxt_reads and !self.is_action_unit) {
            return self.try_compile_memo_def_call(d, scope, args, t);
        }
        return false;
    }

    fn try_compile_set_def_thunk(
        self: *Compiler,
        d: DefId,
        scope: u32,
        args: []const NodeId,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(d < self.env.store.defs.items.len);
        assert(!t.primed);
        if (args.len != 0 or self.env.def_params(d).len != 0) return false;
        if (self.env.def_level.items[d] != 1 or !self.env_thunk_enabled) return false;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return false;
        const bn = self.env.node(def.body);
        if (bn != .set_filter and bn != .set_map) return false;
        const sroot = self.env.scopes.items[scope].root;
        return self.try_compile_def_thunk(d, def.body, sroot, t);
    }

    fn get_or_register_rec_def(
        self: *Compiler,
        d: DefId,
        scope: u32,
        arity: u8,
        is_recursive: bool,
    ) error{OutOfMemory}!?u16 {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes_frozen);
        for (self.rec_defs.items, 0..) |rd, i| {
            if (rd.kind == .def and rd.def_id == d and rd.scope == scope) return @intCast(i);
        }
        if (self.rec_defs.items.len >= max_rec_defs) return null;
        const idx: u16 = @intCast(self.rec_defs.items.len);
        try self.rec_defs.append(self.gpa, .{
            .def_id = d,
            .scope = scope,
            .arity = arity,
            .is_recursive = is_recursive,
        });
        return idx;
    }

    fn memo_callee_body(env: *const ModelEnv, caller: DefId, name: StrId) NodeId {
        assert(caller < env.store.defs.items.len and name != invalid);
        const mod = env.def_module.items[caller];
        if (mod == invalid) return invalid;
        const sym = env.lookup_sym_with_parent(mod, name) orelse return invalid;
        if (sym.kind != .def or sym.id == caller or env.def_of(sym.id).is_recursive) return invalid;
        return env.def_of(sym.id).body;
    }

    fn is_memo_worthy_op(env: *const ModelEnv, d: DefId) bool {
        assert(d < env.store.defs.items.len);
        assert(env.frozen);
        const def = env.def_of(d);
        if (def.body == invalid or def.is_recursive or env.def_impure.items[d]) return false;
        if (env.def_level.items[d] == 0 and env.def_params(d).len > 0) {
            return switch (env.node(def.body)) {
                .record_set, .fcn_def, .set_filter, .set_map, .let_in => true,
                .op => |o| o.kind == .fcn_set or o.kind == .powerset or o.kind == .cross,
                else => false,
            };
        }
        // Keep set-valued aliases inlined so quantifier-filter fusion and tuple-proj folding fire.
        switch (env.node(def.body)) {
            .set_filter, .set_map, .fcn_def, .op => return false,
            else => {},
        }
        var stack: [32]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = def.body;
        var steps: u32 = 0;
        var def_hops: u8 = 0;
        while (sp > 0 and steps < 48) : (steps += 1) {
            sp -= 1;
            const nid = stack[sp];
            if (nid == invalid) continue;
            switch (env.node(nid)) {
                .set_filter, .set_map, .fcn_def, .record_set, .case_expr, .quant => return true,
                .choose => |c| push_small(&stack, &sp, &.{ c.body, c.bound.set_node }),
                .op => |o| push_small(&stack, &sp, env.node_ids(o.args)),
                .apply => |a| {
                    const txt = env.name_text(a.op_name);
                    if (std.mem.eql(u8, txt, "FoldFunctionOnSet") or
                        std.mem.eql(u8, txt, "FoldFunction") or
                        std.mem.eql(u8, txt, "FoldSet") or
                        std.mem.eql(u8, txt, "Sum")) return true;
                    if (def_hops < 4 and a.module_alias == invalid) {
                        const cb = memo_callee_body(env, d, a.op_name);
                        if (cb != invalid) {
                            def_hops += 1;
                            push_small(&stack, &sp, &.{cb});
                        }
                    }
                    push_small(&stack, &sp, env.node_ids(a.args));
                },
                .let_in => |l| {
                    push_small(&stack, &sp, &.{l.body});
                    for (AstStore.get_slice(DefId, &env.store.def_ids, l.defs)) |ld| {
                        push_small(&stack, &sp, &.{env.def_of(ld).body});
                    }
                },
                .if_expr => |i| push_small(&stack, &sp, &.{ i.cond, i.then_br, i.else_br }),
                .record => |r| {
                    for (AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, r)) |fd| {
                        push_small(&stack, &sp, &.{fd.node});
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn push_small(stack: *[32]NodeId, sp: *usize, nodes: []const NodeId) void {
        assert(sp.* <= stack.len);
        assert(nodes.len <= std.math.maxInt(u32));
        for (nodes) |c| {
            if (c != invalid and sp.* < stack.len) {
                stack[sp.*] = c;
                sp.* += 1;
            }
        }
    }

    fn is_safe_eager_arg(env: *const ModelEnv, node: NodeId) bool {
        assert(node != invalid);
        assert(env.frozen);
        var stack: [24]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = node;
        var steps: u32 = 0;
        while (sp > 0 and steps < 28) : (steps += 1) {
            sp -= 1;
            switch (env.node(stack[sp])) {
                .bool_lit, .int_lit, .str_lit, .ident => {},
                .field_access => |fa| {
                    if (sp >= stack.len) return false;
                    stack[sp] = fa.rec;
                    sp += 1;
                },
                .op => |o| {
                    switch (o.kind) {
                        .add,
                        .sub,
                        .mul,
                        .neg,
                        .cup,
                        .cap,
                        .set_diff,
                        .dot_dot,
                        .set_enum,
                        .tuple,
                        .eq,
                        .ne,
                        .lt,
                        .le,
                        .gt,
                        .ge,
                        .in_set,
                        .not_in_set,
                        .subseteq,
                        => {},
                        else => return false,
                    }
                    for (env.node_ids(o.args)) |c| {
                        if (sp >= stack.len) return false;
                        stack[sp] = c;
                        sp += 1;
                    }
                },
                .apply => |a| {
                    const args = env.node_ids(a.args);
                    if (args.len > 4) return false;
                    for (args) |c| {
                        if (sp >= stack.len) return false;
                        stack[sp] = c;
                        sp += 1;
                    }
                },
                else => return false,
            }
        }
        return sp == 0;
    }

    fn try_compile_memo_def_call(
        self: *Compiler,
        d: DefId,
        scope: u32,
        args: []const NodeId,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(d < self.env.store.defs.items.len);
        assert(!t.primed or args.len == 0);
        if (scope >= self.env.scopes_frozen) return false;
        if (self.env.def_level.items[d] == 2) return false;
        if (args.len == 0 and self.env.def_level.items[d] == 0) return false;
        const prms = self.env.def_params(d);
        if (prms.len != args.len or prms.len > 4) return false;
        for (prms) |p| if (p.arity != 0) return false;
        if (!is_memo_worthy_op(self.env, d)) return false;
        for (args) |a| {
            if (!is_safe_eager_arg(self.env, a)) return false;
        }
        const rec_id = (try self.get_or_register_rec_def(
            d,
            scope,
            @intCast(prms.len),
            false,
        )) orelse return false;
        _ = self.tasks.pop();
        try self.push_task(.{
            .kind = .emit_call_def,
            .node = t.node,
            .slot = rec_id,
            .primed = t.primed,
        });
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[k],
                .env = t.env,
                .primed = false,
                .lazy = false,
                .bind_limit = t.bind_limit,
            });
        }
        return true;
    }

    fn try_compile_rec_call(
        self: *Compiler,
        d: DefId,
        scope: u32,
        args: []const NodeId,
        t: Task,
    ) error{OutOfMemory}!bool {
        assert(d < self.env.store.defs.items.len);
        assert(!t.primed);
        const def = self.env.def_of(d);
        if (!def.is_recursive or def.body == invalid or self.env.def_impure.items[d]) return false;
        if (scope >= self.env.scopes_frozen) return false;
        const prms = self.env.def_params(d);
        if (prms.len != args.len or prms.len == 0 or prms.len > 8) return false;
        for (prms) |p| if (p.arity != 0) return false;
        const rec_id = (try self.get_or_register_rec_def(
            d,
            scope,
            @intCast(prms.len),
            true,
        )) orelse return false;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .emit_call_def, .node = t.node, .slot = rec_id });
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[k],
                .env = t.env,
                .primed = false,
                .lazy = false,
                .bind_limit = t.bind_limit,
            });
        }
        return true;
    }

    fn compile_one_rec_def(self: *Compiler, idx: usize) error{OutOfMemory}!void {
        assert(idx < self.rec_defs.items.len);
        const rd = self.rec_defs.items[idx];
        assert(rd.arity <= 8);
        if (rd.kind == .rec_fcn) return self.compile_rec_fcn_def(idx);
        if (rd.kind == .enabled_act) return self.compile_enabled_act_def(idx);
        assert(rd.scope < self.env.scopes.items.len);
        const def = self.env.def_of(rd.def_id);
        self.reset_unit(false, false);
        const entry: u32 = @intCast(self.code.items.len);
        const prms = self.env.def_params(rd.def_id);
        assert(prms.len == rd.arity);
        if (rd.arity > 0) {
            _ = self.alloc_locals(rd.arity) orelse {
                self.rec_defs.items[idx].entry = invalid_pc;
                _ = self.rollback_unit();
                self.env.reset_scratch();
                return;
            };
        }
        var head: u16 = 0;
        for (prms, 0..) |p, k| {
            head = (try self.push_bind(.{
                .name = p.name,
                .kind = .slot,
                .prev = head,
                .slot = @intCast(k),
            })) orelse {
                self.rec_defs.items[idx].entry = invalid_pc;
                _ = self.rollback_unit();
                self.env.reset_scratch();
                return;
            };
        }
        try self.push_task(.{
            .kind = .expr,
            .node = def.body,
            .env = self.env.scopes.items[rd.scope].root,
            .primed = false,
            .lazy = false,
            .bind_limit = head,
        });
        try self.run_tasks();
        if (!self.aborted) _ = try self.emit(.{ .op = .ret_def }, def.body);
        self.finish_rec_def(idx, entry);
    }

    fn finish_rec_def(self: *Compiler, idx: usize, entry: u32) void {
        assert(idx < self.rec_defs.items.len);
        assert(entry <= self.code.items.len);
        if (!self.aborted) {
            self.rec_defs.items[idx].entry = entry;
            self.rec_defs.items[idx].code_len = @intCast(self.code.items.len - entry);
            self.rec_defs.items[idx].num_locals = self.max_unit_local;
        } else {
            self.rec_defs.items[idx].entry = invalid_pc;
            _ = self.rollback_unit();
        }
        self.env.reset_scratch();
    }

    fn compile_rec_fcn_def(self: *Compiler, idx: usize) error{OutOfMemory}!void {
        assert(idx < self.rec_defs.items.len);
        const rd = self.rec_defs.items[idx];
        assert(rd.kind == .rec_fcn and rd.arity >= 1 and rd.arity <= 4);
        const fd = self.env.node(rd.node).fcn_def;
        const b = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
        self.reset_unit(false, false);
        const entry: u32 = @intCast(self.code.items.len);
        _ = self.alloc_locals(rd.arity) orelse {
            self.aborted = true;
            return self.finish_rec_def(idx, entry);
        };
        const n_cap: u8 = rd.arity - 1;
        var head: u16 = 0;
        for (0..n_cap) |k| {
            head = (try self.push_bind(.{
                .name = rd.param_names[k],
                .kind = .slot,
                .prev = head,
                .slot = @intCast(k),
            })) orelse return self.finish_rec_def(idx, entry);
        }
        const cap_head = head;
        head = (try self.push_bind(.{
            .name = rd.param_names[n_cap],
            .kind = .slot,
            .prev = head,
            .slot = n_cap,
        })) orelse return self.finish_rec_def(idx, entry);
        head = (try self.push_bind(.{
            .name = rd.rec_fcn_name,
            .kind = .rec_fcn,
            .prev = head,
            .def_id = @intCast(idx),
            .slot = 0,
            .aux = n_cap,
        })) orelse return self.finish_rec_def(idx, entry);
        _ = try self.emit(.{ .op = .load_local, .a = n_cap }, rd.node);
        try self.push_task(.{
            .kind = .expr,
            .node = b.set_node,
            .env = rd.env,
            .bind_limit = cap_head,
        });
        try self.run_tasks();
        if (!self.aborted) {
            _ = try self.emit(.{ .op = .check_in_set }, rd.node);
            try self.push_task(.{
                .kind = .expr,
                .node = fd.body,
                .env = rd.env,
                .bind_limit = head,
            });
            try self.run_tasks();
        }
        if (!self.aborted) _ = try self.emit(.{ .op = .ret_def }, fd.body);
        self.finish_rec_def(idx, entry);
    }

    fn compile_enabled_act_def(self: *Compiler, idx: usize) error{OutOfMemory}!void {
        assert(idx < self.rec_defs.items.len);
        const rd = self.rec_defs.items[idx];
        assert(rd.kind == .enabled_act and rd.arity <= 4);
        self.reset_unit(true, true);
        self.in_enabled_def = true;
        defer self.in_enabled_def = false;
        const entry: u32 = @intCast(self.code.items.len);
        if (rd.arity > 0) {
            _ = self.alloc_locals(rd.arity) orelse {
                self.aborted = true;
                return self.finish_rec_def(idx, entry);
            };
        }
        var head: u16 = 0;
        for (0..rd.arity) |k| {
            head = (try self.push_bind(.{
                .name = rd.param_names[k],
                .kind = .slot,
                .prev = head,
                .slot = @intCast(k),
            })) orelse return self.finish_rec_def(idx, entry);
        }
        try self.push_task(.{
            .kind = .action,
            .node = rd.node,
            .env = rd.env,
            .bind_limit = head,
        });
        try self.run_tasks();
        if (!self.aborted) _ = try self.emit(.{ .op = .emit_action }, rd.node);
        self.finish_rec_def(idx, entry);
    }

    fn rec_op_read_var(inst: Inst) ?u16 {
        assert(@intFromEnum(inst.op) < std.enums.values(Op).len);
        assert(max_mask_vars == 64);
        return switch (inst.op) {
            .load_cur_var, .check_cur_fcn => inst.a,
            .load_cur_var_idx1,
            .load_cur_var_idx2,
            .load_cur_var_field,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2_field,
            => if ((inst.flags & 1) == 0) inst.a else null,
            else => null,
        };
    }

    fn rec_op_impure(inst: Inst) bool {
        assert(@intFromEnum(inst.op) < std.enums.values(Op).len);
        assert(max_rec_defs <= std.math.maxInt(u16));
        return switch (inst.op) {
            .load_cur_var_idx1,
            .load_cur_var_idx2,
            .load_cur_var_field,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2_field,
            => (inst.flags & 1) != 0,
            .load_nxt_var,
            .load_cur_slot,
            .bit_test_slot,
            .in_cur_bitset,
            .check_packed_type,
            .check_packed_type_idx1,
            .load_packed_const,
            .load_schema_dom_idx1,
            .assign_nxt,
            .assign_nxt_set_add,
            .assign_nxt_in,
            .unchanged_var,
            .unchanged_mask,
            .emit_action,
            .fallback_ast,
            .eval_enabled,
            .load_def_cache,
            => true,
            .call_builtin => is_parallel_unsafe_builtin(stdlib.table[inst.a].info),
            else => false,
        };
    }

    fn mark_pure_rec_defs(self: *Compiler) void {
        const count = self.rec_defs.items.len;
        assert(count <= max_rec_defs);
        assert(self.code.items.len == self.spans.items.len);
        if (count == 0) return;
        var impure: [max_rec_defs]bool = .{false} ** max_rec_defs;
        var rmask: [max_rec_defs]u64 = .{0} ** max_rec_defs;
        for (self.rec_defs.items, 0..) |rd, i| {
            if (rd.entry == invalid_pc or rd.arity > 4 or rd.kind == .enabled_act) {
                impure[i] = true;
                continue;
            }
            for (self.code.items[rd.entry..][0..rd.code_len]) |inst| {
                if (rec_op_read_var(inst)) |vi| {
                    if (vi >= max_mask_vars) {
                        impure[i] = true;
                        break;
                    }
                    rmask[i] |= @as(u64, 1) << @intCast(vi);
                } else if (rec_op_impure(inst)) {
                    impure[i] = true;
                    break;
                }
            }
        }
        var changed = true;
        while (changed) {
            changed = false;
            for (self.rec_defs.items, 0..) |rd, i| {
                if (impure[i]) continue;
                for (self.code.items[rd.entry..][0..rd.code_len]) |inst| {
                    if (inst.op != .call_def) continue;
                    if (inst.flags != 0 or impure[inst.a]) {
                        impure[i] = true;
                        changed = true;
                        break;
                    }
                    const next_m = rmask[i] | rmask[inst.a];
                    if (next_m != rmask[i]) {
                        rmask[i] = next_m;
                        changed = true;
                    }
                }
            }
        }
        for (self.rec_defs.items, 0..) |*rd, i| {
            rd.is_pure = !impure[i];
            rd.read_cur_mask = if (impure[i]) 0 else rmask[i];
        }
    }

    fn compile_pending_rec_defs(self: *Compiler) error{OutOfMemory}!void {
        assert(self.env.frozen);
        assert(self.rec_defs.items.len <= max_rec_defs);
        var idx: usize = 0;
        while (idx < self.rec_defs.items.len) : (idx += 1) {
            try self.compile_one_rec_def(idx);
        }
        self.mark_pure_rec_defs();
    }

    fn is_cache_worthy_const(env: *const ModelEnv, d: DefId) bool {
        assert(d < env.store.defs.items.len);
        const def = env.def_of(d);
        if (def.body == invalid or def.is_recursive) return false;
        assert(def.body < env.store.nodes.items.len);
        return switch (env.node(def.body)) {
            .set_filter, .set_map, .fcn_def => true,
            .op => |o| o.kind == .big_union,
            else => false,
        };
    }

    fn is_cheap_set_expr(env: *const ModelEnv, n: NodeId) bool {
        assert(n != invalid);
        assert(n < env.store.nodes.items.len);
        return switch (env.node(n)) {
            .ident => true,
            .op => |o| switch (o.kind) {
                .powerset, .dot_dot, .cross, .fcn_set, .set_enum, .cup, .cap, .set_diff => true,
                else => false,
            },
            .record_set => true,
            else => false,
        };
    }

    fn compile_builtin(
        self: *Compiler,
        ti: usize,
        bi: u32,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const info = stdlib.table[bi].info;
        assert(bi < stdlib.table.len);
        if (args.len != info.arity) {
            self.aborted = true;
            return;
        }
        if (info.kind == .constant) {
            const cv = stdlib.call(&self.env.ctx, info.id, &.{}) catch {
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(cv, t.node);
            return;
        }
        if (is_vm_fold_builtin(self.env, info, args)) {
            return self.compile_fold_builtin(ti, info.id, args);
        }
        if (info.id == .cardinality and args.len == 1) {
            if (self.resolve_in_filter(args[0], t.env, t.bind_limit)) |fl| {
                return self.compile_card_filter(ti, fl);
            }
        }
        if (try self.try_compile_ho_seq(ti, info.id, args)) return;
        const is_assert = info.id == .assert_op;
        if (!is_assert and !is_vm_pure_builtin(info)) {
            self.aborted = true;
            return;
        }
        if (t.step == 0) {
            self.tasks.items[ti].step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[k],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            return;
        }
        _ = self.tasks.pop();
        if (is_assert) {
            _ = try self.emit(.{ .op = .assert_true }, t.node);
        } else {
            _ = try self.emit(.{
                .op = .call_builtin,
                .a = @intFromEnum(info.id),
                .b = info.arity,
            }, t.node);
        }
    }

    fn try_compile_ho_seq(
        self: *Compiler,
        ti: usize,
        id: stdlib.Fn,
        args: []const NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        const kind: HoSeqKind = switch (id) {
            .select_seq => .select_seq,
            .select_in_seq => .select_in_seq,
            .select_last_in_seq => .select_last_in_seq,
            .sort_seq => .sort_seq,
            .set_to_sort_seq => .set_to_sort_seq,
            else => return false,
        };
        const t = self.tasks.items[ti];
        assert(args.len == 2);
        const arity: u8 = if (kind == .sort_seq or kind == .set_to_sort_seq) 2 else 1;
        if (self.inline_depth >= max_inline_depth) return false;
        const ro = self.resolve_op_arg(args[1], t.env, t.bind_limit, arity) orelse return false;
        const ci: u32 = @intCast(self.ho_ctxs.items.len);
        try self.ho_ctxs.append(self.gpa, .{
            .kind = kind,
            .seq_node = args[0],
            .op_kind = switch (ro.kind) {
                .lambda => .lambda,
                .def_ref => .def_ref,
            },
            .op_node = ro.node,
            .op_def = ro.def_id,
            .op_env = ro.env,
            .op_bl = ro.bl,
            .call_env = t.env,
            .call_bl = t.bind_limit,
            .primed = t.primed,
        });
        self.tasks.items[ti] = .{
            .kind = .ho_seq,
            .node = t.node,
            .env = t.env,
            .primed = t.primed,
            .aux1 = ci,
            .bind_limit = t.bind_limit,
        };
        return true;
    }

    fn step_ho_seq(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.ho_ctxs.items.len);
        const ctx = self.ho_ctxs.items[ci];
        if (t.step == 0) {
            const saved = self.next_local;
            const is_sort = ctx.kind == .sort_seq or ctx.kind == .set_to_sort_seq;
            const n_slots: u16 = if (is_sort) 2 else 1;
            const s0 = self.alloc_locals(n_slots) orelse return;
            self.ho_ctxs.items[ci].saved_local = saved;
            self.ho_ctxs.items[ci].slot0 = s0;
            self.ho_ctxs.items[ci].slot1 = if (n_slots == 2) s0 + 1 else s0;
            if (ctx.kind == .select_seq) {
                _ = try self.emit(.{ .op = .build_begin, .flags = 3 }, t.node);
            }
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.seq_node,
                .env = ctx.call_env,
                .primed = ctx.primed,
                .bind_limit = ctx.call_bl,
            });
            return;
        }
        if (t.step == 1) return self.step_ho_seq_body(ti, ci);
        self.binds.shrinkRetainingCapacity(ctx.bind_base);
        self.inline_depth -= 1;
        switch (ctx.kind) {
            .select_seq => {
                _ = try self.emit(.{ .op = .build_push_filter, .a = ctx.slot0 }, t.node);
                _ = try self.emit(.{ .op = .iter_next, .a = ctx.body_rel }, t.node);
                self.code.items[ctx.patch_pc].b = self.rel_pc();
                _ = try self.emit(.{ .op = .build_end }, t.node);
            },
            .select_in_seq, .select_last_in_seq => {
                const ipc = try self.emit(.{
                    .op = .select_idx_next,
                    .flags = @intFromBool(ctx.kind == .select_last_in_seq),
                    .a = ctx.body_rel,
                }, t.node);
                const end_rel = self.rel_pc();
                self.code.items[ctx.patch_pc].b = end_rel;
                self.code.items[ipc].b = end_rel;
            },
            .sort_seq, .set_to_sort_seq => {
                _ = try self.emit(.{
                    .op = .sort_step,
                    .a = ctx.body_rel,
                    .b = ctx.slot0,
                    .c = ctx.slot1,
                }, t.node);
                self.code.items[ctx.patch_pc].b = self.rel_pc();
            },
        }
        self.release_locals(ctx.saved_local);
        assert(ci + 1 == self.ho_ctxs.items.len);
        _ = self.ho_ctxs.pop();
        _ = self.tasks.pop();
    }

    fn step_ho_seq_body(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and ci < self.ho_ctxs.items.len);
        const t = self.tasks.items[ti];
        const ctx = self.ho_ctxs.items[ci];
        const ppc: u32 = switch (ctx.kind) {
            .select_seq => try self.emit(.{
                .op = .seq_iter_push,
                .flags = 0,
                .a = ctx.slot0,
            }, t.node),
            .select_in_seq => try self.emit(.{
                .op = .seq_iter_push,
                .flags = 2,
                .a = ctx.slot0,
            }, t.node),
            .select_last_in_seq => try self.emit(.{
                .op = .seq_iter_push,
                .flags = 3,
                .a = ctx.slot0,
            }, t.node),
            .sort_seq, .set_to_sort_seq => try self.emit(.{
                .op = .sort_begin,
                .flags = @intFromBool(ctx.kind == .set_to_sort_seq),
                .a = ctx.slot0,
                .c = ctx.slot1,
            }, t.node),
        };
        self.ho_ctxs.items[ci].patch_pc = ppc;
        self.ho_ctxs.items[ci].body_rel = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        self.ho_ctxs.items[ci].bind_base = bbase;
        const prms, const body_node = switch (ctx.op_kind) {
            .lambda => blk: {
                const lm = self.env.node(ctx.op_node).lambda;
                break :blk .{
                    AstStore.get_slice(ast.Param, &self.env.store.params, lm.params),
                    lm.body,
                };
            },
            .def_ref => .{ self.env.def_params(ctx.op_def), self.env.def_of(ctx.op_def).body },
        };
        var head = ctx.op_bl;
        const slots = [_]u16{ ctx.slot0, ctx.slot1 };
        for (prms, 0..) |p, k| {
            head = (try self.push_bind(.{
                .name = p.name,
                .kind = .slot,
                .prev = head,
                .slot = slots[k],
            })) orelse return;
        }
        self.inline_depth += 1;
        self.tasks.items[ti].step = 2;
        try self.push_task(.{
            .kind = .expr,
            .node = body_node,
            .env = ctx.op_env,
            .primed = ctx.primed,
            .bind_limit = head,
        });
    }

    fn try_compile_fold_filter(
        self: *Compiler,
        ti: usize,
        id: stdlib.Fn,
        bin_op: Op,
        args: []const NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        assert(id == .fold_set or id == .fold_function_on_set);
        const t = self.tasks.items[ti];
        const is_set = id == .fold_set;
        const set_arg = if (is_set) args[2] else args[3];
        const src = (try self.resolve_quant_filter_src(set_arg, t)) orelse return false;
        const sf_name = self.env.str_ids(src.bound.names)[0];
        const fvar: u32 = if (!is_set and !t.primed)
            (self.as_cur_var_id(args[2], t.env, t.bind_limit) orelse invalid)
        else
            invalid;
        const ci: u32 = @intCast(self.ff_ctxs.items.len);
        try self.ff_ctxs.append(self.gpa, .{
            .is_set = is_set,
            .bin_op = bin_op,
            .base_node = args[1],
            .fun_node = if (is_set) invalid else args[2],
            .outer_env = t.env,
            .outer_bind = t.bind_limit,
            .fvar = fvar,
            .sf_name = sf_name,
            .sf_set = src.bound.set_node,
            .sf_pred = src.pred,
            .sf_env = src.env,
            .sf_bind = src.bind,
        });
        _ = self.tasks.pop();
        if (src.pushed_apply) {
            self.inline_depth += 1;
            try self.push_task(.{ .kind = .pop_depth });
            try self.push_task(.{ .kind = .pop_binds, .aux1 = src.apply_bbase });
        }
        try self.push_task(.{
            .kind = .fold_filter,
            .node = t.node,
            .primed = t.primed,
            .aux1 = ci,
        });
        return true;
    }

    fn step_fold_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.ff_ctxs.items.len);
        if (t.step <= 2) return self.step_fold_filter_init(ti, ci);
        if (t.step == 3) return self.step_fold_filter_pred(ti, ci);
        const ctx = self.ff_ctxs.items[ci];
        self.binds.shrinkRetainingCapacity(ctx.bind_base);
        const skip_pc = try self.emit(.{ .op = .jmp_false }, t.node);
        const key_slot = ctx.acc_slot + 1;
        if (ctx.is_set) {
            _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
        } else if (ctx.fvar != invalid) {
            _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
            _ = try self.emit(.{ .op = .load_cur_var_idx1, .a = @intCast(ctx.fvar) }, t.node);
        } else {
            _ = try self.emit(.{ .op = .load_local, .a = ctx.acc_slot + 2 }, t.node);
            _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
            _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, t.node);
        }
        _ = try self.emit(.{ .op = .load_local, .a = ctx.acc_slot }, t.node);
        _ = try self.emit(.{ .op = ctx.bin_op, .a = 2 }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.acc_slot }, t.node);
        self.code.items[skip_pc].a = self.rel_pc();
        _ = try self.emit(.{ .op = .iter_next, .a = ctx.loop_pc }, t.node);
        self.code.items[ctx.ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = ctx.acc_slot }, t.node);
        self.release_locals(ctx.saved_local);
        assert(ci + 1 == self.ff_ctxs.items.len);
        _ = self.ff_ctxs.pop();
        _ = self.tasks.pop();
    }

    fn step_fold_filter_init(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and ci < self.ff_ctxs.items.len);
        const t = self.tasks.items[ti];
        const ctx = self.ff_ctxs.items[ci];
        if (t.step == 0) {
            const saved = self.next_local;
            const vbase = self.alloc_locals(3) orelse return;
            self.ff_ctxs.items[ci].saved_local = saved;
            self.ff_ctxs.items[ci].acc_slot = vbase;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.base_node,
                .env = ctx.outer_env,
                .primed = t.primed,
                .bind_limit = ctx.outer_bind,
            });
            return;
        }
        if (t.step == 1) {
            _ = try self.emit(.{ .op = .store_local, .a = ctx.acc_slot }, t.node);
            if (!ctx.is_set and ctx.fvar == invalid) {
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ctx.fun_node,
                    .env = ctx.outer_env,
                    .primed = t.primed,
                    .bind_limit = ctx.outer_bind,
                });
                return;
            }
            if (!ctx.is_set) {
                _ = try self.emit(.{ .op = .check_cur_fcn, .a = @intCast(ctx.fvar) }, t.node);
            }
        } else {
            _ = try self.emit(.{ .op = .dup }, t.node);
            _ = try self.emit(.{ .op = .domain, .a = 1 }, t.node);
            _ = try self.emit(.{ .op = .pop }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.acc_slot + 2 }, t.node);
        }
        self.tasks.items[ti].step = 3;
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.sf_set,
            .env = ctx.sf_env,
            .primed = t.primed,
            .bind_limit = ctx.sf_bind,
        });
    }

    fn step_fold_filter_pred(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and ci < self.ff_ctxs.items.len);
        const t = self.tasks.items[ti];
        const ctx = self.ff_ctxs.items[ci];
        _ = try self.emit(.{ .op = .check_set }, t.node);
        const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = ctx.acc_slot + 1 }, t.node);
        const loop_pc = self.rel_pc();
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .name = ctx.sf_name,
            .kind = .slot,
            .prev = ctx.sf_bind,
            .slot = ctx.acc_slot + 1,
        })) orelse return;
        self.ff_ctxs.items[ci].ipc = ipc;
        self.ff_ctxs.items[ci].loop_pc = loop_pc;
        self.ff_ctxs.items[ci].bind_base = bbase;
        self.tasks.items[ti].step = 4;
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.sf_pred,
            .env = ctx.sf_env,
            .primed = t.primed,
            .bind_limit = head,
        });
    }

    fn compile_fold_builtin(
        self: *Compiler,
        ti: usize,
        id: stdlib.Fn,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const bin_op = fold_bin_op(self.env, args[0]).?;
        const t = self.tasks.items[ti];
        const is_set = id == .fold_set;
        const is_fcn = id == .fold_function;
        if (t.step == 0) {
            if (!is_fcn and try self.try_compile_fold_filter(ti, id, bin_op, args)) return;
            const saved = self.next_local;
            const vbase = self.alloc_locals(3) orelse return;
            const fvar: u32 = if (!is_set and !is_fcn and !t.primed)
                (self.as_cur_var_id(args[2], t.env, t.bind_limit) orelse invalid)
            else
                invalid;
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vbase;
            self.tasks.items[ti].aux2 = fvar;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[1],
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const acc_slot: u16 = @intCast(t.aux1);
        const fvar = t.aux2;
        if (t.step == 1) {
            _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
            if (!is_set and fvar != invalid) {
                _ = try self.emit(.{ .op = .check_cur_fcn, .a = @intCast(fvar) }, t.node);
            }
            const next_step: u16 = if (is_set or fvar != invalid) 3 else 2;
            const next_node = if (!is_set and fvar != invalid) args[3] else args[2];
            self.tasks.items[ti].step = next_step;
            try self.push_task(.{
                .kind = .expr,
                .node = next_node,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        return self.compile_fold_finish(ti, id, bin_op, args);
    }

    fn compile_fold_finish(
        self: *Compiler,
        ti: usize,
        id: stdlib.Fn,
        bin_op: Op,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const acc_slot: u16 = @intCast(t.aux1);
        const key_slot: u16 = acc_slot + 1;
        const fun_slot: u16 = acc_slot + 2;
        if (t.step == 2) {
            if (id == .fold_function) {
                _ = try self.emit(.{ .op = .dup }, t.node);
                _ = try self.emit(.{ .op = .store_local, .a = fun_slot }, t.node);
                _ = try self.emit(.{ .op = .domain, .a = 1 }, t.node);
            } else {
                _ = try self.emit(.{ .op = .dup }, t.node);
                _ = try self.emit(.{ .op = .domain, .a = 1 }, t.node);
                _ = try self.emit(.{ .op = .pop }, t.node);
                _ = try self.emit(.{ .op = .store_local, .a = fun_slot }, t.node);
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[3],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
                return;
            }
        }
        _ = try self.emit(.{ .op = .check_set }, t.node);
        const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = key_slot }, t.node);
        const loop_pc = self.rel_pc();
        if (id == .fold_set) {
            _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
        } else if (t.aux2 != invalid) {
            _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
            _ = try self.emit(.{ .op = .load_cur_var_idx1, .a = @intCast(t.aux2) }, t.node);
        } else {
            _ = try self.emit(.{ .op = .load_local, .a = fun_slot }, t.node);
            _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
            _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, t.node);
        }
        _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
        _ = try self.emit(.{ .op = bin_op, .a = 2 }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
        _ = try self.emit(.{ .op = .iter_next, .a = loop_pc }, t.node);
        self.code.items[ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }

    fn compile_card_filter(
        self: *Compiler,
        ti: usize,
        fl: InFilter,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(!fl.bound.is_tuple and fl.bound.names.len == 1 and fl.bound.set_node != invalid);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            const saved = self.next_local;
            const vbase = self.alloc_locals(2) orelse return;
            const zero_v = self.env.pool.mk_int(0) catch {
                self.aborted = true;
                return;
            };
            const zci = (try self.intern_const(zero_v)) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = zci }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = vbase }, t.node);
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vbase;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = fl.bound.set_node,
                .env = fl.set_env,
                .primed = t.primed,
                .bind_limit = fl.set_bind,
            });
            return;
        }
        const acc_slot: u16 = @intCast(t.aux1);
        const vslot: u16 = acc_slot + 1;
        if (t.step == 1) {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = vslot }, t.node);
            self.tasks.items[ti].aux2 = ipc;
            self.tasks.items[ti].aux4 = self.rel_pc();
            const br = (try self.bind_single_bound(fl.bound, vslot, 0, fl.set_bind)) orelse return;
            self.tasks.items[ti].aux3 = br.base;
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = fl.pred,
                .env = fl.set_env,
                .primed = t.primed,
                .bind_limit = br.head,
            });
            return;
        }
        self.binds.shrinkRetainingCapacity(t.aux3);
        const jskip = try self.emit(.{ .op = .jmp_false }, t.node);
        const one_v = self.env.pool.mk_int(1) catch {
            self.aborted = true;
            return;
        };
        const oci = (try self.intern_const(one_v)) orelse return;
        _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
        _ = try self.emit(.{ .op = .load_const, .a = oci }, t.node);
        _ = try self.emit(.{ .op = .add, .a = 2 }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
        self.code.items[jskip].a = self.rel_pc();
        _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
        self.code.items[t.aux2].b = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }

    fn expr_op_to_vm(kind: ast.OpKind) ?Op {
        assert(@intFromEnum(kind) <= std.math.maxInt(u8));
        assert(@sizeOf(Op) == 1);
        return switch (kind) {
            .eq => .eq,
            .ne => .ne,
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            .add => .add,
            .sub => .sub,
            .mul => .mul,
            .div_floor => .div_floor,
            .mod_op => .mod_op,
            .pow_op => .pow_op,
            .neg => .neg,
            .dot_dot => .dot_dot,
            .not_op => .not_op,
            .in_set => .in_set,
            .not_in_set => .not_in_set,
            .subseteq => .subseteq,
            .cup => .set_cup,
            .cap => .set_cap,
            .set_diff => .set_diff,
            .powerset => .powerset,
            .big_union => .big_union,
            .domain => .domain,
            .seq_cat => .seq_cat,
            .fcn_single => .fcn_single,
            .fcn_combine => .fcn_combine,
            .cross => .cross,
            .fcn_set => .fcn_set,
            .tuple => .mk_tuple,
            .set_enum => .mk_set,
            else => null,
        };
    }

    fn compile_expr_op(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        switch (kind) {
            .and_op, .conj_list => return self.compile_short_circuit(ti, args, true),
            .or_op, .disj_list => return self.compile_short_circuit(ti, args, false),
            .imp => return self.compile_implies(ti, args),
            .prime => {
                if (t.primed or !self.allow_nxt_reads) {
                    self.aborted = true;
                    return;
                }
                self.tasks.items[ti].node = args[0];
                self.tasks.items[ti].primed = true;
                return;
            },
            .unchanged => return self.compile_expr_unchanged(ti, args[0]),
            .box_act => return self.compile_expr_sub_act(ti, args[0], args[1], true),
            .angle_act => return self.compile_expr_sub_act(ti, args[0], args[1], false),
            .enabled => return self.compile_expr_enabled(ti, args),
            .in_set, .not_in_set => {
                if (self.resolve_in_filter(args[1], t.env, t.bind_limit)) |fl| {
                    return self.compile_in_filter(ti, args[0], fl, kind == .not_in_set);
                }
                if (t.step == 0 and try self.try_compile_in_apply_filter(
                    ti,
                    args[0],
                    args[1],
                    kind == .not_in_set,
                )) {
                    return;
                }
            },
            .subseteq => {
                if (try self.try_compile_set_enum_subseteq(ti, args[0], args[1])) return;
            },
            .eq, .ne => {
                if (t.step == 0 and !t.primed) {
                    if (try self.try_compile_set_empty_cmp(ti, args[0], args[1], kind == .eq)) {
                        return;
                    }
                }
            },
            .eqv => return self.compile_simple_op(ti, .eqv, args),
            else => {},
        }
        const vm_op = expr_op_to_vm(kind) orelse {
            self.aborted = true;
            return;
        };
        try self.compile_simple_op(ti, vm_op, args);
    }

    const CapturedBinds = struct {
        count: u8 = 0,
        names: [4]StrId = .{invalid} ** 4,
        binds: [4]LexBind = undefined,
    };

    const CapFrame = struct {
        node: NodeId,
        restore_sh: u8 = 0,
    };

    fn is_shadowed(shadows: []const StrId, nm: StrId) bool {
        assert(nm != invalid);
        for (shadows) |s| if (s == nm) return true;
        return false;
    }

    fn push_cap_bound_names(
        env: *const ModelEnv,
        shadows: *[64]StrId,
        sh_len: *u8,
        b: ast.Bound,
    ) bool {
        assert(sh_len.* <= shadows.len);
        const names = env.str_ids(b.names);
        if (@as(usize, sh_len.*) + names.len > shadows.len) return false;
        for (names) |nm| {
            shadows[sh_len.*] = nm;
            sh_len.* += 1;
        }
        return true;
    }

    fn push_cap_scoped_bounds(
        env: *const ModelEnv,
        stack: *[128]CapFrame,
        sp: *usize,
        shadows: *[64]StrId,
        sh_len: *u8,
        bounds_r: ast.RangeSlice,
        body: NodeId,
    ) bool {
        assert(sp.* <= stack.len and body != invalid);
        const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, bounds_r);
        if (sp.* + bs.len + 2 > stack.len) return false;
        for (bs) |b| {
            if (b.set_node != invalid) {
                stack[sp.*] = .{ .node = b.set_node };
                sp.* += 1;
            }
        }
        const saved = sh_len.*;
        for (bs) |b| if (!push_cap_bound_names(env, shadows, sh_len, b)) return false;
        stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
        sp.* += 1;
        stack[sp.*] = .{ .node = body };
        sp.* += 1;
        return true;
    }

    fn push_cap_children(
        env: *const ModelEnv,
        stack: *[128]CapFrame,
        sp: *usize,
        shadows: *[64]StrId,
        sh_len: *u8,
        nid: NodeId,
    ) bool {
        assert(sp.* <= stack.len and nid != invalid);
        switch (env.node(nid)) {
            .quant => |q| return push_cap_scoped_bounds(
                env,
                stack,
                sp,
                shadows,
                sh_len,
                q.bounds,
                q.body,
            ),
            .set_map => |sm| return push_cap_scoped_bounds(
                env,
                stack,
                sp,
                shadows,
                sh_len,
                sm.bounds,
                sm.elem,
            ),
            .fcn_def => |fd| return push_cap_scoped_bounds(
                env,
                stack,
                sp,
                shadows,
                sh_len,
                fd.bounds,
                fd.body,
            ),
            .choose => |c| return push_cap_single_bound(
                env,
                stack,
                sp,
                shadows,
                sh_len,
                c.bound,
                c.body,
            ),
            .set_filter => |sf| return push_cap_single_bound(
                env,
                stack,
                sp,
                shadows,
                sh_len,
                sf.bound,
                sf.pred,
            ),
            .lambda => |lb| return push_cap_lambda(env, stack, sp, shadows, sh_len, lb),
            .let_in => |l| return push_cap_let(env, stack, sp, shadows, sh_len, l),
            else => {
                var tmp: [128]NodeId = undefined;
                var tsp: usize = 0;
                if (!push_expr_children_cap(env, &tmp, &tsp, nid)) return false;
                if (sp.* + tsp > stack.len) return false;
                for (tmp[0..tsp]) |c| {
                    stack[sp.*] = .{ .node = c };
                    sp.* += 1;
                }
                return true;
            },
        }
    }

    fn push_cap_single_bound(
        env: *const ModelEnv,
        stack: *[128]CapFrame,
        sp: *usize,
        shadows: *[64]StrId,
        sh_len: *u8,
        b: ast.Bound,
        body: NodeId,
    ) bool {
        assert(sp.* <= stack.len and body != invalid);
        if (sp.* + 3 > stack.len) return false;
        if (b.set_node != invalid) {
            stack[sp.*] = .{ .node = b.set_node };
            sp.* += 1;
        }
        const saved = sh_len.*;
        if (!push_cap_bound_names(env, shadows, sh_len, b)) return false;
        stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
        sp.* += 1;
        stack[sp.*] = .{ .node = body };
        sp.* += 1;
        return true;
    }

    fn push_cap_lambda(
        env: *const ModelEnv,
        stack: *[128]CapFrame,
        sp: *usize,
        shadows: *[64]StrId,
        sh_len: *u8,
        lb: @FieldType(ast.Expr, "lambda"),
    ) bool {
        assert(sp.* <= stack.len and lb.body != invalid);
        const names = env.str_ids(lb.params);
        if (sp.* + 2 > stack.len or @as(usize, sh_len.*) + names.len > shadows.len) return false;
        const saved = sh_len.*;
        for (names) |nm| {
            shadows[sh_len.*] = nm;
            sh_len.* += 1;
        }
        stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
        sp.* += 1;
        stack[sp.*] = .{ .node = lb.body };
        sp.* += 1;
        return true;
    }

    fn push_cap_let(
        env: *const ModelEnv,
        stack: *[128]CapFrame,
        sp: *usize,
        shadows: *[64]StrId,
        sh_len: *u8,
        l: @FieldType(ast.Expr, "let_in"),
    ) bool {
        assert(sp.* <= stack.len and l.body != invalid);
        if (l.insts.len > 0) return false;
        const dids = AstStore.get_slice(DefId, &env.store.def_ids, l.defs);
        if (sp.* + dids.len + 2 > stack.len) return false;
        const saved = sh_len.*;
        for (dids) |did| {
            if (env.def_params(did).len > 0) return false;
            if (sh_len.* >= shadows.len) return false;
            shadows[sh_len.*] = env.def_of(did).name;
            sh_len.* += 1;
        }
        stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
        sp.* += 1;
        stack[sp.*] = .{ .node = l.body };
        sp.* += 1;
        for (dids) |did| {
            const db = env.def_of(did).body;
            if (db == invalid) return false;
            stack[sp.*] = .{ .node = db };
            sp.* += 1;
        }
        return true;
    }

    fn collect_captured_binds(
        self: *const Compiler,
        root: NodeId,
        bind_limit: u16,
        max_caps: u8,
        skip_name: StrId,
    ) ?CapturedBinds {
        assert(root != invalid and max_caps <= 4);
        var out: CapturedBinds = .{};
        if (bind_limit == 0) return out;
        var stack: [128]CapFrame = undefined;
        var shadows: [64]StrId = undefined;
        var sh_len: u8 = 0;
        var sp: usize = 1;
        stack[0] = .{ .node = root };
        var steps: u32 = 0;
        while (sp > 0 and steps < 512) : (steps += 1) {
            sp -= 1;
            const fr = stack[sp];
            if (fr.node == invalid) {
                sh_len = fr.restore_sh;
                continue;
            }
            const nm: StrId = switch (self.env.node(fr.node)) {
                .ident => |i| if (i.module_alias == invalid) i.name else invalid,
                .apply => |a| if (a.module_alias == invalid) a.op_name else invalid,
                else => invalid,
            };
            if (nm != invalid and nm != skip_name and !is_shadowed(shadows[0..sh_len], nm)) {
                if (self.lookup_bind(nm, bind_limit)) |lb| {
                    if (lb.kind != .slot and lb.kind != .const_val and lb.kind != .thunk) {
                        return null;
                    }
                    var dup = false;
                    for (out.names[0..out.count]) |ex| if (ex == nm) {
                        dup = true;
                        break;
                    };
                    if (!dup) {
                        if (out.count >= max_caps) return null;
                        out.names[out.count] = nm;
                        out.binds[out.count] = lb;
                        out.count += 1;
                    }
                }
            }
            if (!push_cap_children(self.env, &stack, &sp, &shadows, &sh_len, fr.node)) {
                return null;
            }
        }
        return if (sp == 0) out else null;
    }

    fn push_captured_eval_task(
        self: *Compiler,
        lb: LexBind,
        span: NodeId,
    ) error{OutOfMemory}!bool {
        assert(span != invalid);
        assert(lb.kind == .slot or lb.kind == .const_val or lb.kind == .thunk);
        switch (lb.kind) {
            .slot => try self.push_task(.{
                .kind = .emit_load_local,
                .node = span,
                .slot = lb.slot,
            }),
            .const_val => {
                const ci = (try self.intern_const(lb.val)) orelse return false;
                try self.push_task(.{
                    .kind = .emit_load_const,
                    .node = span,
                    .slot = ci,
                });
            },
            .thunk => {
                if (self.inline_depth >= max_inline_depth) return false;
                self.inline_depth += 1;
                try self.push_task(.{ .kind = .pop_depth });
                try self.push_task(.{
                    .kind = .expr,
                    .node = lb.node,
                    .env = lb.env,
                    .bind_limit = lb.bind_base,
                });
            },
            else => unreachable,
        }
        return true;
    }

    fn compile_expr_enabled(
        self: *Compiler,
        ti: usize,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.primed or args.len != 1 or self.env.var_count() > max_mask_vars or
            self.rec_defs.items.len >= max_rec_defs)
        {
            self.aborted = true;
            return;
        }
        const mi = MaskAnalyzer.analyze(self.env, args[0], t.env, true);
        if (!mi.parallel_safe) {
            self.aborted = true;
            return;
        }
        if (mi.closed and mi.read_nxt == 0 and
            self.can_inline_enabled_guard(args[0], t.env, t.bind_limit))
        {
            self.tasks.items[ti] = .{
                .kind = .enabled_guard,
                .node = args[0],
                .env = t.env,
                .bind_limit = t.bind_limit,
            };
            return;
        }
        const caps = self.collect_captured_binds(args[0], t.bind_limit, 4, invalid) orelse {
            self.aborted = true;
            return;
        };
        const idx: u16 = @intCast(self.rec_defs.items.len);
        try self.rec_defs.append(self.gpa, .{
            .kind = .enabled_act,
            .node = args[0],
            .env = t.env,
            .arity = caps.count,
            .param_names = caps.names,
        });
        _ = self.tasks.pop();
        try self.push_task(.{
            .kind = .emit_eval_enabled,
            .node = t.node,
            .slot = idx,
            .aux1 = caps.count,
        });
        var k: usize = caps.count;
        while (k > 0) {
            k -= 1;
            if (!(try self.push_captured_eval_task(caps.binds[k], t.node))) {
                self.aborted = true;
                return;
            }
        }
    }

    fn try_compile_set_enum_subseteq(
        self: *Compiler,
        ti: usize,
        lhs: NodeId,
        rhs: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and lhs != invalid and rhs != invalid);
        const t = self.tasks.items[ti];
        const le = self.env.node(lhs);
        if (le != .op or le.op.kind != .set_enum) return false;
        const elems = self.env.node_ids(le.op.args);
        if (elems.len == 0 or elems.len > 4) return false;
        if (t.step == 0) {
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = rhs,
                .env = t.env,
                .primed = t.primed,
                .lazy = true,
                .bind_limit = t.bind_limit,
            });
            var k = elems.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = elems[k],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            return true;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .set_enum_subseteq, .a = @intCast(elems.len) }, t.node);
        return true;
    }

    fn compile_expr_unchanged(self: *Compiler, ti: usize, sub: NodeId) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(sub != invalid);
        const t = self.tasks.items[ti];
        if (!self.allow_nxt_reads or t.primed) {
            self.aborted = true;
            return;
        }
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sub,
                    .env = t.env,
                    .primed = false,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sub,
                    .env = t.env,
                    .primed = true,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .eq }, t.node);
            },
        }
    }

    fn compile_expr_sub_act(
        self: *Compiler,
        ti: usize,
        act_node: NodeId,
        var_node: NodeId,
        is_box: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(act_node != invalid and var_node != invalid);
        const t = self.tasks.items[ti];
        if (!self.allow_nxt_reads or t.primed) {
            self.aborted = true;
            return;
        }
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = act_node,
                    .env = t.env,
                    .primed = false,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jop: Op = if (is_box) .jmp_true_keep else .jmp_false_keep;
                const jpc = try self.emit(.{ .op = jop }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = var_node,
                    .env = t.env,
                    .primed = false,
                    .bind_limit = t.bind_limit,
                });
            },
            2 => {
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .expr,
                    .node = var_node,
                    .env = t.env,
                    .primed = true,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                _ = try self.emit(.{ .op = if (is_box) .eq else .ne }, t.node);
                self.code.items[t.aux1].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    const InFilter = struct {
        bound: ast.Bound,
        pred: NodeId,
        set_env: u32,
        set_bind: u16,
    };

    fn unwrap_thunk(
        self: *const Compiler,
        n0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?struct { node: NodeId, env: u32, bl: u16 } {
        assert(n0 != invalid and env0 < self.env.cells.items.len);
        var n = n0;
        var env = env0;
        var bl = bl0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            const id = switch (self.env.node(n)) {
                .ident => |i| i,
                else => return .{ .node = n, .env = env, .bl = bl },
            };
            if (id.module_alias != invalid) return .{ .node = n, .env = env, .bl = bl };
            if (self.lookup_bind(id.name, bl)) |lb| {
                if (lb.kind != .thunk) return null;
                n = lb.node;
                env = lb.env;
                bl = lb.bind_base;
                continue;
            }
            const res = self.env.resolve_ref(id.name, invalid, env, &.{}) catch {
                return .{ .node = n, .env = env, .bl = bl };
            };
            if (res.kind != .local) return .{ .node = n, .env = env, .bl = bl };
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .thunk) {
                n = cell.a;
                env = cell.b;
                bl = 0;
                continue;
            }
            if (cell.kind == .let_val) {
                const def = self.env.def_of(cell.a);
                if (def.body != invalid and !def.is_recursive and
                    !self.env.def_impure.items[cell.a] and self.env.def_params(cell.a).len == 0)
                {
                    n = def.body;
                    env = cell.b;
                    bl = 0;
                    continue;
                }
            }
            return null;
        }
        return null;
    }

    const SetFilterRef = struct {
        node: NodeId,
        env: u32,
        bl: u16,
    };

    fn unwrap_thunk_or_let(
        self: *const Compiler,
        n0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?SetFilterRef {
        assert(n0 != invalid and env0 < self.env.cells.items.len);
        assert(bl0 <= self.binds.items.len);
        var n = n0;
        var env = env0;
        var bl = bl0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            while (self.env.node(n) == .label) n = self.env.node(n).label.body;
            const id = switch (self.env.node(n)) {
                .ident => |i| i,
                else => return .{ .node = n, .env = env, .bl = bl },
            };
            if (id.module_alias != invalid) return .{ .node = n, .env = env, .bl = bl };
            if (self.lookup_bind(id.name, bl)) |lb| {
                if (lb.kind != .thunk) return null;
                n = lb.node;
                env = lb.env;
                bl = lb.bind_base;
                continue;
            }
            const res = self.env.resolve_ref(id.name, invalid, env, &.{}) catch {
                return .{ .node = n, .env = env, .bl = bl };
            };
            if (res.kind != .local) return .{ .node = n, .env = env, .bl = bl };
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .thunk) {
                n = cell.a;
                env = cell.b;
                bl = 0;
                continue;
            }
            if (cell.kind == .let_val) {
                const def = self.env.def_of(cell.a);
                if (def.body != invalid and !def.is_recursive and
                    !self.env.def_impure.items[cell.a] and self.env.def_params(cell.a).len == 0)
                {
                    n = def.body;
                    env = cell.b;
                    bl = 0;
                    continue;
                }
            }
            return null;
        }
        return null;
    }

    fn is_empty_set_lit(self: *const Compiler, n0: NodeId, env0: u32, bl0: u16) bool {
        assert(n0 != invalid and env0 < self.env.cells.items.len);
        assert(bl0 <= self.binds.items.len);
        const u = self.unwrap_thunk_or_let(n0, env0, bl0) orelse return false;
        return switch (self.env.node(u.node)) {
            .op => |o| o.kind == .set_enum and o.args.len == 0,
            else => false,
        };
    }

    fn resolve_direct_set_filter(
        self: *Compiler,
        n0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?SetFilterRef {
        assert(n0 != invalid and env0 < self.env.cells.items.len);
        assert(bl0 <= self.binds.items.len);
        const u = self.unwrap_thunk_or_let(n0, env0, bl0) orelse return null;
        if (self.env.node(u.node) == .set_filter) {
            const sf = self.env.node(u.node).set_filter;
            if (!sf.bound.is_tuple and sf.bound.names.len == 1 and sf.bound.set_node != invalid) {
                return u;
            }
            return null;
        }
        const id = switch (self.env.node(u.node)) {
            .ident => |i| i,
            else => return null,
        };
        const res = self.env.resolve_ref(id.name, id.module_alias, u.env, &.{}) catch return null;
        if (res.kind != .sym or res.sym.kind != .def) return null;
        var d = res.sym.id;
        var scope = res.scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[d]) return null;
            const ov = self.env.def_over.get(d) orelse break;
            if (ov.val != none or ov.def == invalid or ov.table_len > 0 or ov.builtin != invalid) {
                return null;
            }
            d = ov.def;
            scope = self.env.over_scope(ov);
        } else return null;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or
            self.env.def_params(d).len != 0) return null;
        const key = (@as(u64, d) << 32) | scope;
        if (self.env.def_cache.get(key) != null) return null;
        var body = def.body;
        while (self.env.node(body) == .label) body = self.env.node(body).label.body;
        if (self.env.node(body) != .set_filter) return null;
        const sf = self.env.node(body).set_filter;
        if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
            return null;
        }
        return .{ .node = body, .env = self.env.scopes.items[scope].root, .bl = 0 };
    }

    fn try_compile_set_empty_apply(
        self: *Compiler,
        ti: usize,
        set_arg: NodeId,
        env0: u32,
        bl0: u16,
        want_eq: bool,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and set_arg != invalid);
        assert(env0 < self.env.cells.items.len);
        if (self.inline_depth >= max_inline_depth) return false;
        const tgt = self.resolve_apply_filter_target(set_arg, env0, bl0) orelse return false;
        const prms = self.env.def_params(tgt.def_id);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = tgt.base_bind;
        for (prms, tgt.args) |prm, arg| {
            head = (try self.push_bind(.{
                .name = prm.name,
                .kind = .thunk,
                .prev = head,
                .node = arg,
                .env = tgt.arg_env,
                .bind_base = tgt.arg_bl,
            })) orelse return false;
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = .set_empty_cmp,
            .node = tgt.body,
            .env = tgt.body_env,
            .bind_limit = head,
            .aux1 = @intFromBool(want_eq),
        });
        return true;
    }

    fn try_compile_set_empty_cmp(
        self: *Compiler,
        ti: usize,
        lhs: NodeId,
        rhs: NodeId,
        want_eq: bool,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and lhs != invalid and rhs != invalid);
        assert(self.env.frozen);
        const t = self.tasks.items[ti];
        const set_arg = if (self.is_empty_set_lit(rhs, t.env, t.bind_limit))
            lhs
        else if (self.is_empty_set_lit(lhs, t.env, t.bind_limit))
            rhs
        else
            return false;
        if (self.resolve_direct_set_filter(set_arg, t.env, t.bind_limit)) |sf_ref| {
            self.tasks.items[ti] = .{
                .kind = .set_empty_cmp,
                .node = sf_ref.node,
                .env = sf_ref.env,
                .bind_limit = sf_ref.bl,
                .aux1 = @intFromBool(want_eq),
            };
            return true;
        }
        if (try self.try_compile_set_empty_apply(ti, set_arg, t.env, t.bind_limit, want_eq)) {
            return true;
        }
        const u = self.unwrap_thunk_or_let(set_arg, t.env, t.bind_limit) orelse return false;
        switch (self.env.node(u.node)) {
            .fcn_apply => |fa| {
                const rf = self.resolve_nonrec_fcn_def(fa.fcn, u.env, u.bl) orelse return false;
                var body = rf.body;
                while (self.env.node(body) == .label) body = self.env.node(body).label.body;
                if (self.env.node(body) != .set_filter) return false;
                const sf = self.env.node(body).set_filter;
                if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
                    return false;
                }
                const ec: u8 = if (want_eq) 1 else 2;
                return self.try_compile_beta_fcn_apply_ex(ti, fa.fcn, fa.args, u.env, u.bl, ec);
            },
            .op => |o| {
                if (o.kind != .cup) return false;
                const cargs = self.env.node_ids(o.args);
                if (cargs.len != 2) return false;
                if (self.resolve_direct_set_filter(cargs[0], u.env, u.bl) == null) return false;
                const r1 = self.resolve_direct_set_filter(cargs[1], u.env, u.bl) orelse
                    return false;
                const sf1 = self.env.node(r1.node).set_filter;
                const cs = try self.resolve_small_const_set(sf1.bound.set_node, r1.env, r1.bl, 32);
                if (cs == null) return false;
                self.tasks.items[ti] = .{
                    .kind = .set_empty_cup,
                    .node = u.node,
                    .env = u.env,
                    .bind_limit = u.bl,
                    .aux1 = @intFromBool(want_eq),
                };
                return true;
            },
            else => return false,
        }
    }

    fn step_compile_set_empty_cup(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .set_empty_cup and self.env.node(t.node) == .op);
        const cargs = self.env.node_ids(self.env.node(t.node).op.args);
        switch (t.step) {
            0 => {
                const r0 = self.resolve_direct_set_filter(cargs[0], t.env, t.bind_limit).?;
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .set_empty_cmp,
                    .node = r0.node,
                    .env = r0.env,
                    .bind_limit = r0.bl,
                    .aux1 = t.aux1,
                });
            },
            1 => {
                const jop: Op = if (t.aux1 != 0) .jmp_false_keep else .jmp_true_keep;
                const jpc = try self.emit(.{ .op = jop }, t.node);
                const r1 = self.resolve_direct_set_filter(cargs[1], t.env, t.bind_limit).?;
                self.tasks.items[ti].aux2 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .set_empty_cmp,
                    .node = r1.node,
                    .env = r1.env,
                    .bind_limit = r1.bl,
                    .aux1 = t.aux1,
                });
            },
            else => {
                self.code.items[t.aux2].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn step_compile_set_empty_cmp(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .set_empty_cmp and self.env.node(t.node) == .set_filter);
        const sf = self.env.node(t.node).set_filter;
        switch (t.step) {
            0 => {
                const saved = self.next_local;
                const vslot = self.alloc_locals(1) orelse return;
                const dom0 = self.unwrap_domain_arg(sf.bound.set_node);
                const tk = &self.tasks.items[ti];
                tk.slot = saved;
                tk.aux2 = vslot;
                tk.aux3 = @intFromBool(dom0 != null);
                tk.step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = dom0 orelse sf.bound.set_node,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = dom0 != null,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const vslot: u16 = @intCast(t.aux2);
                const dflag: u8 = if (t.aux3 != 0) domain_loop_flag else 0;
                const init_pc = try self.emit(
                    .{ .op = .quant_init, .flags = dflag, .a = vslot },
                    t.node,
                );
                const body_rel = self.rel_pc();
                const bbase: u32 = @intCast(self.binds.items.len);
                const head = (try self.push_bind(.{
                    .name = self.env.str_ids(sf.bound.names)[0],
                    .kind = .slot,
                    .prev = t.bind_limit,
                    .slot = vslot,
                })) orelse return;
                const tk = &self.tasks.items[ti];
                tk.aux2 = init_pc;
                tk.aux3 = body_rel;
                tk.aux4 = bbase;
                tk.step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sf.pred,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = head,
                });
            },
            else => {
                self.binds.shrinkRetainingCapacity(t.aux4);
                const next_pc = try self.emit(
                    .{ .op = .quant_next, .flags = 0, .b = @intCast(t.aux3) },
                    t.node,
                );
                const end_rel = self.rel_pc();
                self.code.items[t.aux2].b = end_rel;
                self.code.items[next_pc].a = end_rel;
                if (t.aux1 != 0) {
                    _ = try self.emit(.{ .op = .not_op }, t.node);
                }
                self.release_locals(t.slot);
                _ = self.tasks.pop();
            },
        }
    }

    fn resolve_in_filter(self: *Compiler, rhs0: NodeId, env0: u32, bl0: u16) ?InFilter {
        assert(rhs0 != invalid);
        assert(env0 < self.env.cells.items.len);
        const u = self.unwrap_thunk(rhs0, env0, bl0) orelse return null;
        const rhs = u.node;
        const env = u.env;
        if (self.env.node(rhs) == .set_filter) {
            const sf = self.env.node(rhs).set_filter;
            if (!sf.bound.is_tuple and sf.bound.names.len == 1 and sf.bound.set_node != invalid) {
                return .{ .bound = sf.bound, .pred = sf.pred, .set_env = env, .set_bind = u.bl };
            }
            return null;
        }
        const id = switch (self.env.node(rhs)) {
            .ident => |i| i,
            else => return null,
        };
        const res = self.env.resolve_ref(id.name, id.module_alias, env, &.{}) catch return null;
        if (res.kind != .sym or res.sym.kind != .def) return null;
        var d = res.sym.id;
        var scope = res.scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[d]) return null;
            const ov = self.env.def_over.get(d) orelse break;
            if (ov.val != none or ov.def == invalid or ov.table_len > 0 or ov.builtin != invalid) {
                return null;
            }
            d = ov.def;
            scope = self.env.over_scope(ov);
        } else return null;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_params(d).len != 0) return null;
        const key = (@as(u64, d) << 32) | scope;
        if (self.env.def_cache.get(key) != null) return null;
        if (self.env.node(def.body) != .set_filter) return null;
        const sf = self.env.node(def.body).set_filter;
        if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid or
            !is_cheap_set_expr(self.env, sf.bound.set_node))
        {
            return null;
        }
        return .{
            .bound = sf.bound,
            .pred = sf.pred,
            .set_env = self.env.scopes.items[scope].root,
            .set_bind = 0,
        };
    }

    fn compile_in_filter(
        self: *Compiler,
        ti: usize,
        elem_node: NodeId,
        fl: InFilter,
        negate: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(!fl.bound.is_tuple and fl.bound.names.len == 1 and fl.bound.set_node != invalid);
        const t = self.tasks.items[ti];
        switch (t.step) {
            0 => {
                const saved = self.next_local;
                const vslot = self.alloc_locals(1) orelse return;
                self.tasks.items[ti].slot = saved;
                self.tasks.items[ti].aux1 = vslot;
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = elem_node,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const vslot: u16 = @intCast(t.aux1);
                _ = try self.emit(.{ .op = .store_local, .a = vslot }, t.node);
                _ = try self.emit(.{ .op = .load_local, .a = vslot }, t.node);
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = fl.bound.set_node,
                    .env = fl.set_env,
                    .primed = t.primed,
                    .lazy = true,
                    .bind_limit = fl.set_bind,
                });
            },
            2 => {
                _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
                const jskip = try self.emit(.{ .op = .jmp_false_keep }, t.node);
                const br = (try self.bind_single_bound(
                    fl.bound,
                    @intCast(t.aux1),
                    0,
                    fl.set_bind,
                )) orelse return;
                self.tasks.items[ti].aux2 = br.base;
                self.tasks.items[ti].aux3 = jskip;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .expr,
                    .node = fl.pred,
                    .env = fl.set_env,
                    .primed = t.primed,
                    .bind_limit = br.head,
                });
            },
            else => {
                self.binds.shrinkRetainingCapacity(t.aux2);
                _ = try self.emit(.{ .op = .to_bool }, t.node);
                self.code.items[t.aux3].a = self.rel_pc();
                if (negate) _ = try self.emit(.{ .op = .not_op, .a = 1 }, t.node);
                self.release_locals(t.slot);
                _ = self.tasks.pop();
            },
        }
    }

    const ApplyFilterTarget = struct {
        def_id: DefId,
        body: NodeId,
        body_env: u32,
        args: []const NodeId,
        base_bind: u16,
        arg_env: u32,
        arg_bl: u16,
    };

    fn resolve_apply_filter_target(
        self: *Compiler,
        rhs0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?ApplyFilterTarget {
        assert(rhs0 != invalid and env0 < self.env.cells.items.len);
        const u = self.unwrap_thunk(rhs0, env0, bl0) orelse return null;
        const ap = switch (self.env.node(u.node)) {
            .apply => |a| a,
            else => return null,
        };
        const all_args = self.env.node_ids(ap.args);
        var d: DefId = invalid;
        var body_env: u32 = invalid;
        var eff_args = all_args;
        var base_bind: u16 = 0;
        if (ap.module_alias == invalid) {
            if (self.lookup_bind(ap.op_name, u.bl)) |lb| {
                if (lb.kind != .let_def) return null;
                d = lb.def_id;
                body_env = lb.env;
                base_bind = lb.bind_base;
            }
        }
        if (d == invalid) {
            const res = self.env.resolve_ref(ap.op_name, ap.module_alias, u.env, all_args) catch
                return null;
            if (res.kind != .sym or res.sym.kind != .def) return null;
            d = res.sym.id;
            var scope = res.scope;
            var hops: u8 = 0;
            while (hops < 16) : (hops += 1) {
                if (self.env.def_impure.items[d]) return null;
                const ov = self.env.def_over.get(d) orelse break;
                if (ov.val != none or ov.def == invalid or ov.table_len > 0 or
                    ov.builtin != invalid) return null;
                d = ov.def;
                scope = self.env.over_scope(ov);
            } else return null;
            body_env = self.env.scopes.items[scope].root;
            eff_args = all_args[res.skip..];
        }
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
        const prms = self.env.def_params(d);
        if (prms.len != eff_args.len or prms.len == 0) return null;
        for (prms) |p| if (p.arity != 0) return null;
        if (self.env.node(def.body) != .set_filter) return null;
        const sf = self.env.node(def.body).set_filter;
        if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
            return null;
        }
        assert(body_env < self.env.cells.items.len);
        return .{
            .def_id = d,
            .body = def.body,
            .body_env = body_env,
            .args = eff_args,
            .base_bind = base_bind,
            .arg_env = u.env,
            .arg_bl = u.bl,
        };
    }

    fn try_compile_in_apply_filter(
        self: *Compiler,
        ti: usize,
        elem_node: NodeId,
        rhs0: NodeId,
        negate: bool,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and elem_node != invalid and rhs0 != invalid);
        const t = self.tasks.items[ti];
        assert(t.step == 0);
        if (self.inline_depth >= max_inline_depth) return false;
        const tgt = self.resolve_apply_filter_target(rhs0, t.env, t.bind_limit) orelse
            return false;
        const prms = self.env.def_params(tgt.def_id);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = tgt.base_bind;
        for (prms, tgt.args) |p, arg| {
            head = (try self.push_bind(.{
                .name = p.name,
                .kind = .thunk,
                .prev = head,
                .node = arg,
                .env = tgt.arg_env,
                .bind_base = tgt.arg_bl,
            })) orelse return false;
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = .in_filter,
            .node = t.node,
            .env = tgt.body_env,
            .primed = t.primed,
            .lazy = negate,
            .bind_limit = head,
            .aux4 = tgt.body,
        });
        try self.push_task(.{
            .kind = .expr,
            .node = elem_node,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        return true;
    }

    fn step_compile_in_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .in_filter and self.env.node(t.aux4) == .set_filter);
        const sf = self.env.node(t.aux4).set_filter;
        switch (t.step) {
            0 => {
                const saved = self.next_local;
                const vslot = self.alloc_locals(1) orelse return;
                _ = try self.emit(.{ .op = .store_local, .a = vslot }, t.node);
                _ = try self.emit(.{ .op = .load_local, .a = vslot }, t.node);
                self.tasks.items[ti].slot = saved;
                self.tasks.items[ti].aux1 = vslot;
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sf.bound.set_node,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = true,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
                const jskip = try self.emit(.{ .op = .jmp_false_keep }, t.node);
                const br = (try self.bind_single_bound(
                    sf.bound,
                    @intCast(t.aux1),
                    0,
                    t.bind_limit,
                )) orelse return;
                self.tasks.items[ti].aux2 = br.base;
                self.tasks.items[ti].aux3 = jskip;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = sf.pred,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = br.head,
                });
            },
            else => {
                self.binds.shrinkRetainingCapacity(t.aux2);
                _ = try self.emit(.{ .op = .to_bool }, t.node);
                self.code.items[t.aux3].a = self.rel_pc();
                if (t.lazy) _ = try self.emit(.{ .op = .not_op, .a = 1 }, t.node);
                self.release_locals(t.slot);
                _ = self.tasks.pop();
            },
        }
    }

    fn is_lazy_subseteq_rhs(
        self: *const Compiler,
        root: NodeId,
        env_id: u32,
        bl: u16,
    ) bool {
        assert(root != invalid and env_id < self.env.cells.items.len);
        var cur = root;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            switch (self.env.node(cur)) {
                .label => |lb| cur = lb.body,
                .record_set => return true,
                .op => |o| return switch (o.kind) {
                    .fcn_set, .powerset, .cross, .cup, .cap, .set_diff, .big_union => true,
                    else => false,
                },
                .ident => |id| {
                    if (id.module_alias == invalid and self.lookup_bind(id.name, bl) != null) {
                        return false;
                    }
                    const res = self.env.resolve_ref(
                        id.name,
                        id.module_alias,
                        env_id,
                        &.{},
                    ) catch return false;
                    if (res.kind != .sym) return false;
                    if (res.sym.kind == .constant) return true;
                    return res.sym.kind == .def and
                        self.env.def_params(res.sym.id).len == 0 and
                        self.env.def_level.items[res.sym.id] == 0;
                },
                else => return false,
            }
        }
        return false;
    }

    fn single_field_rec_name(
        self: *const Compiler,
        n0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?StrId {
        assert(n0 != invalid);
        assert(env0 < self.env.cells.items.len);
        const u = self.unwrap_field_rec_base(n0, env0, bl0);
        var cur = u.node;
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        switch (self.env.node(cur)) {
            .record => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                return if (fds.len == 1) fds[0].name else null;
            },
            .ident, .apply => {
                const name, const alias, const args_r = switch (self.env.node(cur)) {
                    .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
                    .apply => |a| .{ a.op_name, a.module_alias, a.args },
                    else => unreachable,
                };
                if (alias == invalid and self.lookup_bind(name, u.bind_limit) != null) return null;
                const all_args = self.env.node_ids(args_r);
                const res = self.env.resolve_ref(name, alias, u.env, all_args) catch return null;
                var d: DefId = invalid;
                if (res.kind == .local) {
                    const cell = self.env.cells.items[res.cell];
                    if (cell.kind == .let_val or cell.kind == .op_let) d = cell.a;
                } else if (res.kind == .sym and res.sym.kind == .def and
                    !self.env.def_over.contains(res.sym.id))
                {
                    d = res.sym.id;
                }
                if (d == invalid) return null;
                const def = self.env.def_of(d);
                if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) {
                    return null;
                }
                var b = def.body;
                while (self.env.node(b) == .label) b = self.env.node(b).label.body;
                if (self.env.node(b) == .record) {
                    const fds = AstStore.get_slice(
                        ast.FieldNode,
                        &self.env.store.field_nodes,
                        self.env.node(b).record,
                    );
                    return if (fds.len == 1) fds[0].name else null;
                }
                return null;
            },
            else => return null,
        }
    }

    fn fields_distinct_and_sorted(
        self: *const Compiler,
        names: []const StrId,
    ) ?bool {
        assert(names.len >= 1);
        assert(names.len <= 16);
        var sorted = true;
        for (names, 0..) |na, i| {
            for (names[0..i]) |prev| if (prev == na) return null;
            if (i > 0) {
                const sp = self.env.pool.strings;
                if (std.mem.order(u8, sp.get(names[i - 1]), sp.get(na)) != .lt) sorted = false;
            }
        }
        return sorted;
    }

    fn try_compile_eq_struct(
        self: *Compiler,
        ti: usize,
        neg: bool,
        lhs: NodeId,
        rhs: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        assert(lhs != invalid and rhs != invalid);
        const t = self.tasks.items[ti];
        if (self.single_field_rec_name(lhs, t.env, t.bind_limit)) |fl| {
            if (self.single_field_rec_name(rhs, t.env, t.bind_limit)) |fr| {
                if (fl == fr) {
                    self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
                    self.tasks.items[ti].step = 1;
                    try self.push_task(.{
                        .kind = .field_proj,
                        .node = rhs,
                        .env = t.env,
                        .primed = t.primed,
                        .aux4 = fr,
                        .bind_limit = t.bind_limit,
                    });
                    try self.push_task(.{
                        .kind = .field_proj,
                        .node = lhs,
                        .env = t.env,
                        .primed = t.primed,
                        .aux4 = fl,
                        .bind_limit = t.bind_limit,
                    });
                    return true;
                }
            }
        }
        // Check literal on LHS (RHS trailing ctor is fused by try_fuse_trailing_eq_ctor).
        var lc = lhs;
        while (self.env.node(lc) == .label) lc = self.env.node(lc).label.body;
        if (self.env.node(lc) == .record) {
            return self.try_compile_eq_lhs_rec(ti, neg, self.env.node(lc).record, rhs);
        }
        if (self.env.node(lc) == .op and self.env.node(lc).op.kind == .tuple) {
            const ta = self.env.node_ids(self.env.node(lc).op.args);
            if (ta.len >= 1 and ta.len <= 16) {
                return self.try_compile_eq_lhs_tup(ti, neg, ta, rhs);
            }
        }
        return false;
    }

    fn try_compile_eq_lhs_rec(
        self: *Compiler,
        ti: usize,
        neg: bool,
        fields_r: ast.RangeSlice,
        rhs: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        assert(rhs != invalid);
        const t = self.tasks.items[ti];
        const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, fields_r);
        if (fds.len == 0 or fds.len > 16) return false;
        if (self.field_names.items.len + fds.len >= std.math.maxInt(u16)) return false;
        var names: [16]StrId = undefined;
        var all_lit = true;
        for (fds, 0..) |fd, k| {
            names[k] = fd.name;
            const e = self.env.node(fd.node);
            if (e != .bool_lit and e != .int_lit and e != .str_lit) all_lit = false;
        }
        if (all_lit) return false;
        const sorted = self.fields_distinct_and_sorted(names[0..fds.len]) orelse return false;
        const fbase: u16 = @intCast(self.field_names.items.len);
        try self.field_names.appendSlice(self.gpa, names[0..fds.len]);
        const fl: u8 = 1 | 4 | (@as(u8, @intFromBool(sorted)) << 3);
        const tk = &self.tasks.items[ti];
        tk.aux1 = fbase;
        tk.aux2 = @intCast(fds.len);
        tk.aux3 = fl;
        tk.step = 3;
        _ = neg;
        try self.push_task(.{
            .kind = .expr,
            .node = rhs,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        var k = fds.len;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{
                .kind = .expr,
                .node = fds[k].node,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
        }
        return true;
    }

    fn try_compile_eq_lhs_tup(
        self: *Compiler,
        ti: usize,
        neg: bool,
        elems: []const NodeId,
        rhs: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        assert(elems.len >= 1 and elems.len <= 16);
        const t = self.tasks.items[ti];
        var all_lit = true;
        for (elems) |el| {
            const e = self.env.node(el);
            if (e != .bool_lit and e != .int_lit and e != .str_lit) all_lit = false;
        }
        if (all_lit) return false;
        const tk = &self.tasks.items[ti];
        tk.aux2 = @intCast(elems.len);
        tk.aux3 = 2 | 4;
        tk.step = 4;
        _ = neg;
        try self.push_task(.{
            .kind = .expr,
            .node = rhs,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        var k = elems.len;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{
                .kind = .expr,
                .node = elems[k],
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
        }
        return true;
    }

    fn try_fuse_trailing_eq_ctor(self: *Compiler, start_pc: u32, neg: bool) bool {
        assert(start_pc <= self.code.items.len);
        assert(self.unit_code_start <= start_pc);
        if (self.code.items.len <= start_pc + 1) return false;
        const last_idx = self.code.items.len - 1;
        const last = self.code.items[last_idx];
        if (last.op != .mk_record and last.op != .mk_tuple) return false;
        if (last.a == 0 or last.a > 16) return false;
        const last_rel: u16 = @intCast(last_idx - self.unit_code_start);
        const end_rel: u16 = @intCast(self.code.items.len - self.unit_code_start);
        for (self.code.items[start_pc..last_idx]) |bi| {
            const jt = PackedCode.inst_jmp_target(bi);
            if (jt == last_rel or jt == end_rel) return false;
            if ((bi.op == .quant_next or bi.op == .choose_next) and
                (bi.a == last_rel or bi.a == end_rel or bi.b == last_rel or bi.b == end_rel))
            {
                return false;
            }
        }
        const eop: Op = if (neg) .ne else .eq;
        if (last.op == .mk_record) {
            const names = self.field_names.items[last.b..][0..last.a];
            const sorted = self.fields_distinct_and_sorted(names) orelse return false;
            const fl: u8 = 1 | (@as(u8, @intFromBool(sorted)) << 3);
            self.code.items[last_idx] = .{
                .op = eop,
                .flags = fl,
                .a = last.a,
                .b = last.b,
            };
            return true;
        }
        self.code.items[last_idx] = .{
            .op = eop,
            .flags = 2,
            .a = last.a,
        };
        return true;
    }

    fn emit_simple_op_done(
        self: *Compiler,
        t: Task,
        vm_op: Op,
        argc: usize,
    ) error{OutOfMemory}!void {
        assert(argc <= 64 and self.code.items.len == self.spans.items.len);
        assert(t.node != invalid);
        if (t.step == 2) {
            _ = try self.emit(.{
                .op = .in_domain,
                .flags = @intFromBool(vm_op == .not_in_set),
            }, t.node);
        } else if (t.step == 3) {
            _ = try self.emit(.{
                .op = vm_op,
                .flags = @intCast(t.aux3),
                .a = @intCast(t.aux2),
                .b = @intCast(t.aux1),
            }, t.node);
        } else if (t.step == 4) {
            _ = try self.emit(.{
                .op = vm_op,
                .flags = @intCast(t.aux3),
                .a = @intCast(t.aux2),
            }, t.node);
        } else if ((vm_op == .eq or vm_op == .ne) and
            self.try_fuse_trailing_eq_ctor(t.aux2, vm_op == .ne))
        {} else {
            _ = try self.emit(.{ .op = vm_op, .a = @intCast(argc) }, t.node);
        }
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_simple_op(
        self: *Compiler,
        ti: usize,
        vm_op: Op,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            if (args.len > 64) {
                self.aborted = true;
                return;
            }
            if ((vm_op == .eq or vm_op == .ne) and args.len == 2) {
                if (try self.try_compile_eq_struct(ti, vm_op == .ne, args[0], args[1])) return;
            }
            if ((vm_op == .in_set or vm_op == .not_in_set) and args.len == 2) {
                if (self.unwrap_domain_arg(args[1])) |dom_arg| {
                    self.tasks.items[ti].step = 2;
                    try self.push_task(.{
                        .kind = .expr,
                        .node = dom_arg,
                        .env = t.env,
                        .primed = t.primed,
                        .lazy = true,
                        .bind_limit = t.bind_limit,
                    });
                    try self.push_task(.{
                        .kind = .expr,
                        .node = args[0],
                        .env = t.env,
                        .primed = t.primed,
                        .lazy = false,
                        .bind_limit = t.bind_limit,
                    });
                    return;
                }
            }
            self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
            self.tasks.items[ti].step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                const arg_lazy = (vm_op == .domain and k == 0) or
                    ((vm_op == .in_set or vm_op == .not_in_set) and k == 1) or
                    (vm_op == .subseteq and k == 1 and
                        self.is_lazy_subseteq_rhs(args[k], t.env, t.bind_limit));
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[k],
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = arg_lazy,
                    .bind_limit = t.bind_limit,
                });
            }
            return;
        }
        _ = self.tasks.pop();
        try self.emit_simple_op_done(t, vm_op, args.len);
    }

    const CostItem = struct { node: NodeId, env: u32, depth: u8 };

    fn push_cost_ref(
        env: *ModelEnv,
        name: StrId,
        alias: StrId,
        argc: usize,
        cur: CostItem,
        stack: *[24]CostItem,
        sp: *usize,
        cost: *u8,
    ) void {
        assert(name != invalid and cur.env < env.cells.items.len);
        assert(sp.* <= stack.len);
        if (cur.depth >= 2 or sp.* >= stack.len) return;
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        const res = env.resolve_ref(name, alias, cur.env, &.{}) catch return;
        if (res.kind == .local) {
            const cell = env.cells.items[res.cell];
            if (cell.kind == .thunk and cell.a != invalid and cell.b < env.cells.items.len) {
                stack[sp.*] = .{ .node = cell.a, .env = cell.b, .depth = cur.depth + 1 };
                sp.* += 1;
            }
            return;
        }
        if (res.kind == .sym and res.sym.kind == .def) {
            const d = env.def_of(res.sym.id);
            const next_env = if (res.env < env.cells.items.len) res.env else cur.env;
            if (d.body != invalid and !d.is_recursive and env.def_params(res.sym.id).len == argc) {
                if (argc == 0) cost.* = @min(cost.* +| 1, 15);
                stack[sp.*] = .{ .node = d.body, .env = next_env, .depth = cur.depth + 1 };
                sp.* += 1;
            }
        }
    }

    fn push_cost_node(
        stack: *[24]CostItem,
        sp: *usize,
        node: NodeId,
        env_id: u32,
        depth: u8,
    ) void {
        assert(sp.* <= stack.len);
        assert(depth <= 4);
        if (node != invalid and sp.* < stack.len) {
            stack[sp.*] = .{ .node = node, .env = env_id, .depth = depth };
            sp.* += 1;
        }
    }

    fn step_cost_node(
        env: *ModelEnv,
        cur: CostItem,
        stack: *[24]CostItem,
        sp: *usize,
        cost: *u8,
    ) void {
        assert(cur.node != invalid and cur.env < env.cells.items.len);
        assert(sp.* <= stack.len);
        switch (env.node(cur.node)) {
            .label => |l| push_cost_node(stack, sp, l.body, cur.env, cur.depth),
            .ident => |id| push_cost_ref(env, id.name, id.module_alias, 0, cur, stack, sp, cost),
            .quant, .set_filter, .set_map, .choose, .fcn_def => cost.* = @min(cost.* +| 3, 15),
            .case_expr => cost.* = @min(cost.* +| 2, 15),
            .record, .except => cost.* = @min(cost.* +| 1, 15),
            .let_in => |l| {
                cost.* = @min(cost.* +| 1, 15);
                push_cost_node(stack, sp, l.body, cur.env, cur.depth);
                for (AstStore.get_slice(DefId, &env.store.def_ids, l.defs)) |did| {
                    push_cost_node(stack, sp, env.def_of(did).body, cur.env, cur.depth);
                }
            },
            .apply => |a| {
                const txt = env.name_text(a.op_name);
                const add: u8 = if (std.mem.eql(u8, txt, "Sum") or
                    std.mem.eql(u8, txt, "FoldFunctionOnSet") or
                    std.mem.eql(u8, txt, "FoldFunction") or
                    std.mem.eql(u8, txt, "FoldSet")) 3 else 1;
                cost.* = @min(cost.* +| add, 15);
                const a_ids = env.node_ids(a.args);
                for (a_ids) |c| push_cost_node(stack, sp, c, cur.env, cur.depth);
                push_cost_ref(env, a.op_name, a.module_alias, a_ids.len, cur, stack, sp, cost);
            },
            .op => |o| {
                if (o.kind == .enabled) cost.* = @min(cost.* +| 12, 15);
                for (env.node_ids(o.args)) |c| push_cost_node(
                    stack,
                    sp,
                    c,
                    cur.env,
                    cur.depth,
                );
            },
            .if_expr => |i| {
                cost.* = @min(cost.* +| 1, 15);
                for ([_]NodeId{ i.cond, i.then_br, i.else_br }) |c| push_cost_node(
                    stack,
                    sp,
                    c,
                    cur.env,
                    cur.depth,
                );
            },
            else => {},
        }
    }

    fn short_circuit_arg_cost(env: *ModelEnv, root: NodeId, root_env: u32) u8 {
        assert(root != invalid and env.frozen);
        assert(root_env < env.cells.items.len);
        var stack: [24]CostItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = root_env, .depth = 0 };
        var cost: u8 = 0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 48) : (steps += 1) {
            sp -= 1;
            const cur = stack[sp];
            if (cur.node == invalid) continue;
            step_cost_node(env, cur, &stack, &sp, &cost);
        }
        return cost;
    }

    fn collect_pure_bind_names(
        self: *Compiler,
        bind_limit: u16,
        out: *[16]StrId,
    ) ?usize {
        assert(bind_limit <= self.binds.items.len);
        var chain: [16]LexBind = undefined;
        var n: usize = 0;
        var cur = bind_limit;
        while (cur > 0) {
            if (n >= chain.len) return null;
            const lb = self.binds.items[cur - 1];
            chain[n] = lb;
            n += 1;
            cur = lb.prev;
        }
        var count: usize = 0;
        var k: usize = n;
        while (k > 0) {
            k -= 1;
            const lb = chain[k];
            switch (lb.kind) {
                .slot, .const_val => {},
                .thunk => {
                    const mi = MaskAnalyzer.analyze_with_bounds(
                        self.env,
                        lb.node,
                        lb.env,
                        false,
                        out[0..count],
                    );
                    if (!mi.closed or !mi.pure_total or mi.has_partial) return null;
                },
                else => return null,
            }
            out[count] = lb.name;
            count += 1;
        }
        return count;
    }

    fn order_short_circuit_args(
        self: *Compiler,
        args: []const NodeId,
        t: Task,
        out: *[8]NodeId,
    ) bool {
        assert(args.len >= 2 and args.len <= 8);
        assert(t.node != invalid);
        if (t.primed) return false;
        var bnames: [16]StrId = undefined;
        const nb = if (t.bind_limit != 0)
            (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return false)
        else
            0;
        var costs: [8]u8 = undefined;
        var needs_sort = false;
        for (args, 0..) |a, i| {
            const mi = MaskAnalyzer.analyze_with_bounds(
                self.env,
                a,
                t.env,
                false,
                bnames[0..nb],
            );
            if (!mi.closed or !mi.pure_total or mi.has_partial) return false;
            costs[i] = short_circuit_arg_cost(self.env, a, t.env);
            out[i] = a;
            if (i > 0 and costs[i] < costs[i - 1]) needs_sort = true;
        }
        if (!needs_sort) return false;
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const kv = out[i];
            const kc = costs[i];
            var j = i;
            while (j > 0 and costs[j - 1] > kc) : (j -= 1) {
                out[j] = out[j - 1];
                costs[j] = costs[j - 1];
            }
            out[j] = kv;
            costs[j] = kc;
        }
        return true;
    }

    fn compile_short_circuit(
        self: *Compiler,
        ti: usize,
        args: []const NodeId,
        is_and: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (args.len == 0) {
            try self.emit_const_and_pop(self.env.pool.mk_bool(is_and), t.node);
            return;
        }
        var ord_buf: [8]NodeId = undefined;
        const child_kind: TaskKind = if (t.kind == .enabled_guard) .enabled_guard else .expr;
        const eff: []const NodeId = if (t.kind != .enabled_guard and args.len >= 2 and
            args.len <= 8 and self.order_short_circuit_args(args, t, &ord_buf))
            ord_buf[0..args.len]
        else
            args;
        if (t.step == 0) {
            self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = child_kind,
                .node = eff[0],
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.step < eff.len) {
            const jop: Op = if (is_and) .jmp_false_keep else .jmp_true_keep;
            const jpc = try self.emit(.{ .op = jop }, t.node);
            try self.patches.append(self.gpa, jpc);
            const next_idx = t.step;
            self.tasks.items[ti].step = next_idx + 1;
            try self.push_task(.{
                .kind = child_kind,
                .node = eff[next_idx],
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = try self.emit(.{ .op = .to_bool }, t.node);
        const end_rel = self.rel_pc();
        for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
        self.patches.shrinkRetainingCapacity(t.aux1);
        _ = self.tasks.pop();
    }

    fn compile_implies(self: *Compiler, ti: usize, args: []const NodeId) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(args.len == 2);
        const t = self.tasks.items[ti];
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[0],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .imp_check }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = if (t.kind == .enabled_guard) .enabled_guard else .expr,
                    .node = args[1],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                _ = try self.emit(.{ .op = .to_bool }, t.node);
                self.code.items[t.aux1].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_expr_if(
        self: *Compiler,
        ti: usize,
        cond: NodeId,
        then_br: NodeId,
        else_br: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(cond != invalid);
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = cond,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = if (t.kind == .enabled_guard)
                        .enabled_guard
                    else if (t.kind == .field_proj)
                        .field_proj
                    else
                        .expr,
                    .node = then_br,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = t.lazy,
                    .aux4 = if (t.kind == .field_proj) t.aux4 else 0,
                    .bind_limit = t.bind_limit,
                });
            },
            2 => {
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                self.code.items[t.aux1].a = self.rel_pc();
                self.tasks.items[ti].aux2 = jend;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = if (t.kind == .enabled_guard)
                        .enabled_guard
                    else if (t.kind == .field_proj)
                        .field_proj
                    else
                        .expr,
                    .node = else_br,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = t.lazy,
                    .aux4 = if (t.kind == .field_proj) t.aux4 else 0,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                self.code.items[t.aux2].a = self.rel_pc();
                _ = self.tasks.pop();
            },
        }
    }

    fn try_compile_direct_apply(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        arg0: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        assert(fcn != invalid and arg0 != invalid);
        const t = self.tasks.items[ti];
        if (self.as_var_ref(fcn, t.env, t.bind_limit, t.primed)) |vr| {
            self.tasks.items[ti].step = 2;
            self.tasks.items[ti].aux1 = vr.vi;
            self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
            try self.push_task(.{
                .kind = .expr,
                .node = arg0,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return true;
        }
        const fe = self.env.node(fcn);
        if (fe != .fcn_apply) return false;
        const a2 = self.env.node_ids(fe.fcn_apply.args);
        if (a2.len != 1) return false;
        const vr = self.as_var_ref(fe.fcn_apply.fcn, t.env, t.bind_limit, t.primed) orelse
            return false;
        self.tasks.items[ti].step = 3;
        self.tasks.items[ti].aux1 = vr.vi;
        self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
        try self.push_task(.{
            .kind = .expr,
            .node = arg0,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        try self.push_task(.{
            .kind = .expr,
            .node = a2[0],
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        return true;
    }

    fn is_trivial_total_expr(self: *const Compiler, node: NodeId, env: u32, bl: u16) bool {
        assert(node != invalid and env < self.env.cells.items.len);
        return switch (self.env.node(node)) {
            .bool_lit, .int_lit, .str_lit => true,
            .ident => |id| blk: {
                if (id.module_alias == invalid) {
                    if (self.lookup_bind(id.name, bl)) |lb| {
                        break :blk lb.kind == .slot or lb.kind == .const_val;
                    }
                }
                const res = self.env.resolve_ref(id.name, id.module_alias, env, &.{}) catch
                    break :blk false;
                if (res.kind == .local) break :blk self.env.cells.items[res.cell].kind == .val;
                if (res.kind == .value) break :blk true;
                if (res.kind == .sym) {
                    break :blk res.sym.kind == .variable or res.sym.kind == .constant;
                }
                break :blk false;
            },
            else => false,
        };
    }

    fn resolve_tuple_proj(
        self: *const Compiler,
        fcn0: NodeId,
        arg0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?struct { node: NodeId, env: u32, bl: u16 } {
        assert(fcn0 != invalid and arg0 != invalid and env0 < self.env.cells.items.len);
        const ae = self.env.node(arg0);
        if (ae != .int_lit or ae.int_lit < 1 or ae.int_lit > 16) return null;
        const idx: usize = @intCast(ae.int_lit - 1);
        var cur_n = fcn0;
        var cur_env = env0;
        var cur_bl = bl0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            const u = self.unwrap_thunk(cur_n, cur_env, cur_bl) orelse return null;
            cur_n = u.node;
            cur_env = u.env;
            cur_bl = u.bl;
            const e = self.env.node(cur_n);
            if (e == .op and e.op.kind == .tuple) {
                const items = self.env.node_ids(e.op.args);
                if (idx >= items.len) return null;
                for (items, 0..) |it, j| {
                    if (j != idx and !self.is_trivial_total_expr(it, cur_env, cur_bl)) return null;
                }
                return .{ .node = items[idx], .env = cur_env, .bl = cur_bl };
            }
            if (e != .ident) return null;
            const res = self.env.resolve_ref(
                e.ident.name,
                e.ident.module_alias,
                cur_env,
                &.{},
            ) catch return null;
            if (res.kind == .expr) {
                cur_n = res.node;
                cur_env = res.env;
                cur_bl = 0;
                continue;
            }
            if (res.kind != .sym or res.sym.kind != .def) return null;
            var d = res.sym.id;
            var scope = res.scope;
            var ohops: u8 = 0;
            while (ohops < 16) : (ohops += 1) {
                if (self.env.def_impure.items[d]) return null;
                const ov = self.env.def_over.get(d) orelse break;
                if (ov.val != none or ov.def == invalid or ov.table_len > 0 or
                    ov.builtin != invalid) return null;
                d = ov.def;
                scope = self.env.over_scope(ov);
            } else return null;
            const def = self.env.def_of(d);
            if (def.body == invalid or def.is_recursive or self.env.def_params(d).len != 0) {
                return null;
            }
            cur_n = def.body;
            cur_env = self.env.scopes.items[scope].root;
            cur_bl = 0;
        }
        return null;
    }

    const ResolvedFcnDef = struct {
        bounds: ast.RangeSlice,
        body: NodeId,
        env: u32,
        bl: u16,
    };

    fn resolve_nonrec_fcn_def(
        self: *const Compiler,
        fcn0: NodeId,
        env0: u32,
        bl0: u16,
    ) ?ResolvedFcnDef {
        assert(fcn0 != invalid and env0 < self.env.cells.items.len);
        var cur_n = fcn0;
        var cur_env = env0;
        var cur_bl = bl0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            const u = self.unwrap_thunk(cur_n, cur_env, cur_bl) orelse return null;
            cur_n = u.node;
            cur_env = u.env;
            cur_bl = u.bl;
            const e = self.env.node(cur_n);
            if (e == .fcn_def) {
                if (fcn_is_self_recursive(self.env, e.fcn_def)) return null;
                return .{
                    .bounds = e.fcn_def.bounds,
                    .body = e.fcn_def.body,
                    .env = cur_env,
                    .bl = cur_bl,
                };
            }
            if (e != .ident) return null;
            const res = self.env.resolve_ref(
                e.ident.name,
                e.ident.module_alias,
                cur_env,
                &.{},
            ) catch return null;
            if (res.kind == .expr) {
                cur_n = res.node;
                cur_env = res.env;
                cur_bl = 0;
                continue;
            }
            if (res.kind != .sym or res.sym.kind != .def) return null;
            const d = res.sym.id;
            if (self.env.def_impure.items[d] or self.env.def_over.contains(d)) return null;
            const def = self.env.def_of(d);
            if (def.body == invalid or def.is_recursive or self.env.def_params(d).len != 0) {
                return null;
            }
            cur_n = def.body;
            cur_env = self.env.scopes.items[res.scope].root;
            cur_bl = 0;
        }
        return null;
    }

    fn try_compile_beta_fcn_apply_ex(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        args_r: ast.RangeSlice,
        call_env: u32,
        call_bl: u16,
        empty_cmp: u8,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and empty_cmp <= 2);
        assert(call_env < self.env.cells.items.len);
        const t = self.tasks.items[ti];
        const args = self.env.node_ids(args_r);
        if (t.primed or args.len == 0 or args.len > 8 or self.inline_depth >= max_inline_depth) {
            return false;
        }
        const rf = self.resolve_nonrec_fcn_def(fcn, call_env, call_bl) orelse return false;
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, rf.bounds);
        if (bs.len == 0 or bs.len > 8) return false;
        var total_names: usize = 0;
        for (bs) |b| {
            if (b.is_tuple or b.set_node == invalid or b.names.len == 0) return false;
            total_names += b.names.len;
        }
        if (total_names != args.len) return false;
        const ci: u32 = @intCast(self.beta_ctxs.items.len);
        try self.beta_ctxs.append(self.gpa, .{
            .fd_bounds = rf.bounds,
            .fd_body = rf.body,
            .fd_env = rf.env,
            .fd_bl = rf.bl,
            .call_env = call_env,
            .call_bl = call_bl,
            .args_r = args_r,
            .n_args = @intCast(args.len),
            .n_bounds = @intCast(bs.len),
            .empty_cmp = empty_cmp,
        });
        self.tasks.items[ti] = .{
            .kind = .beta_fcn,
            .node = t.node,
            .env = call_env,
            .aux1 = ci,
            .bind_limit = call_bl,
        };
        return true;
    }

    fn try_compile_beta_fcn_apply(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        args_r: ast.RangeSlice,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.env < self.env.cells.items.len);
        return self.try_compile_beta_fcn_apply_ex(ti, fcn, args_r, t.env, t.bind_limit, 0);
    }

    fn step_beta_fcn(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.beta_ctxs.items.len);
        const ctx = self.beta_ctxs.items[ci];
        const args = self.env.node_ids(ctx.args_r);
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, ctx.fd_bounds);
        if (t.step == 0) {
            const saved = self.next_local;
            const base = self.alloc_locals(@as(u16, ctx.n_args) + 1) orelse return;
            self.beta_ctxs.items[ci].saved_local = saved;
            self.beta_ctxs.items[ci].arg_base = base;
            self.beta_ctxs.items[ci].set_slot = base + ctx.n_args;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[0],
                .env = ctx.call_env,
                .bind_limit = ctx.call_bl,
            });
            return;
        }
        if (t.step <= ctx.n_args) {
            const dst: u16 = ctx.arg_base + @as(u16, @intCast(t.step - 1));
            _ = try self.emit(.{ .op = .store_local, .a = dst }, t.node);
            if (t.step < ctx.n_args) {
                self.tasks.items[ti].step = t.step + 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[t.step],
                    .env = ctx.call_env,
                    .bind_limit = ctx.call_bl,
                });
                return;
            }
            self.tasks.items[ti].step = ctx.n_args + 1;
            try self.push_task(.{
                .kind = .expr,
                .node = bs[0].set_node,
                .env = ctx.fd_env,
                .bind_limit = ctx.fd_bl,
            });
            return;
        }
        const bi: usize = t.step - ctx.n_args - 1;
        if (bi < ctx.n_bounds) {
            const nms = self.env.str_ids(bs[bi].names);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.node);
            var cur_a = ctx.arg_cursor;
            for (nms) |_| {
                _ = try self.emit(.{ .op = .load_local, .a = ctx.arg_base + cur_a }, t.node);
                _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.node);
                _ = try self.emit(.{ .op = .check_in_set }, t.node);
                cur_a += 1;
            }
            self.beta_ctxs.items[ci].arg_cursor = cur_a;
            if (bi + 1 < ctx.n_bounds) {
                self.tasks.items[ti].step = t.step + 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = bs[bi + 1].set_node,
                    .env = ctx.fd_env,
                    .bind_limit = ctx.fd_bl,
                });
                return;
            }
        }
        return self.finish_beta_fcn(ci, t.node);
    }

    fn finish_beta_fcn(self: *Compiler, ci: usize, span: NodeId) error{OutOfMemory}!void {
        assert(ci + 1 == self.beta_ctxs.items.len and span != invalid);
        const ctx = self.beta_ctxs.pop().?;
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, ctx.fd_bounds);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = ctx.fd_bl;
        var slot_off: u16 = 0;
        for (bs) |b| {
            for (self.env.str_ids(b.names)) |nm| {
                head = (try self.push_bind(.{
                    .name = nm,
                    .kind = .slot,
                    .prev = head,
                    .slot = ctx.arg_base + slot_off,
                })) orelse return;
                slot_off += 1;
            }
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{ .kind = .pop_local, .slot = ctx.saved_local });
        if (ctx.empty_cmp != 0) {
            var body = ctx.fd_body;
            while (self.env.node(body) == .label) body = self.env.node(body).label.body;
            assert(self.env.node(body) == .set_filter);
            try self.push_task(.{
                .kind = .set_empty_cmp,
                .node = body,
                .env = ctx.fd_env,
                .bind_limit = head,
                .aux1 = @intFromBool(ctx.empty_cmp == 1),
            });
            return;
        }
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.fd_body,
            .env = ctx.fd_env,
            .bind_limit = head,
        });
    }

    fn try_compile_rec_fcn_apply(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        args: []const NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.primed or args.len != 1) return false;
        const id = switch (self.env.node(fcn)) {
            .ident => |i| i,
            else => return false,
        };
        if (id.module_alias != invalid) return false;
        const lb = self.lookup_bind(id.name, t.bind_limit) orelse return false;
        if (lb.kind != .rec_fcn) return false;
        _ = self.tasks.pop();
        try self.push_task(.{
            .kind = .emit_call_def,
            .node = t.node,
            .slot = @intCast(lb.def_id),
        });
        try self.push_task(.{
            .kind = .expr,
            .node = args[0],
            .env = t.env,
            .bind_limit = t.bind_limit,
        });
        var k: u8 = lb.aux;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{
                .kind = .emit_load_local,
                .node = t.node,
                .slot = lb.slot + k,
            });
        }
        return true;
    }

    fn try_compile_direct_pair_apply(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        args: []const NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        assert(args.len == 2);
        const t = self.tasks.items[ti];
        const vr = self.as_var_ref(fcn, t.env, t.bind_limit, t.primed) orelse return false;
        self.tasks.items[ti].step = 3;
        self.tasks.items[ti].aux1 = vr.vi;
        self.tasks.items[ti].aux2 = 2 | @as(u32, @intFromBool(vr.is_nxt));
        try self.push_task(.{
            .kind = .expr,
            .node = args[1],
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        try self.push_task(.{
            .kind = .expr,
            .node = args[0],
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
        return true;
    }

    fn compile_fcn_apply(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        args_r: ast.RangeSlice,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const args = self.env.node_ids(args_r);
        if (t.step == 0) {
            if (args.len == 0 or args.len > 16) {
                self.aborted = true;
                return;
            }
            if (try self.try_compile_rec_fcn_apply(ti, fcn, args)) return;
            if (args.len == 1) {
                if (self.resolve_tuple_proj(fcn, args[0], t.env, t.bind_limit)) |proj| {
                    self.tasks.items[ti].node = proj.node;
                    self.tasks.items[ti].env = proj.env;
                    self.tasks.items[ti].bind_limit = proj.bl;
                    return;
                }
                if (try self.try_compile_direct_apply(ti, fcn, args[0])) return;
            } else if (args.len == 2) {
                if (try self.try_compile_direct_pair_apply(ti, fcn, args)) return;
            }
            if (try self.try_compile_beta_fcn_apply(ti, fcn, args_r)) return;
            self.tasks.items[ti].step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[k],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            try self.push_task(.{
                .kind = .expr,
                .node = fcn,
                .env = t.env,
                .primed = t.primed,
                .lazy = true,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        if (t.step == 2) {
            _ = try self.emit(.{
                .op = .load_cur_var_idx1,
                .flags = @intCast(t.aux2),
                .a = @intCast(t.aux1),
            }, t.node);
        } else if (t.step == 3) {
            _ = try self.emit(.{
                .op = .load_cur_var_idx2,
                .flags = @intCast(t.aux2),
                .a = @intCast(t.aux1),
            }, t.node);
        } else {
            _ = try self.emit(.{ .op = .fcn_apply, .a = @intCast(args.len) }, t.node);
        }
        assert(self.code.items.len == self.spans.items.len);
    }

    const FusedFieldRec = struct {
        node: NodeId,
        env: u32,
        bind_limit: u16,
        unwrapped: bool,
    };

    fn is_cheap_fused_key(self: *const Compiler, node: NodeId) bool {
        assert(node != invalid and self.env.frozen);
        return switch (self.env.node(node)) {
            .ident, .int_lit, .str_lit, .bool_lit => true,
            .field_access => |fa| self.env.node(fa.rec) == .ident,
            else => false,
        };
    }

    fn unwrap_field_rec_base(
        self: *const Compiler,
        rec: NodeId,
        env_id: u32,
        bind_limit: u16,
    ) FusedFieldRec {
        assert(rec != invalid and env_id < self.env.cells.items.len);
        var cur = rec;
        var cur_env = env_id;
        var cur_bl = bind_limit;
        var unwrapped = false;
        var hops: u8 = 0;
        while (hops < 6) : (hops += 1) {
            const id = switch (self.env.node(cur)) {
                .ident => |i| i,
                else => break,
            };
            if (id.module_alias != invalid) break;
            if (cur_bl != 0) {
                if (self.lookup_bind(id.name, cur_bl)) |lb| {
                    if (lb.kind != .thunk or lb.node == invalid or lb.env == invalid) break;
                    cur = lb.node;
                    cur_env = lb.env;
                    cur_bl = lb.bind_base;
                    unwrapped = true;
                    continue;
                }
            }
            const res = self.env.resolve_ref(id.name, invalid, cur_env, &.{}) catch break;
            if (res.kind != .local) break;
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .thunk and cell.a != invalid) {
                cur = cell.a;
                cur_env = cell.b;
                cur_bl = 0;
                unwrapped = true;
                continue;
            }
            if (cell.kind == .let_val) {
                const def = self.env.def_of(cell.a);
                if (def.body != invalid and !def.is_recursive and
                    !self.env.def_impure.items[cell.a] and self.env.def_params(cell.a).len == 0)
                {
                    cur = def.body;
                    cur_env = cell.b;
                    cur_bl = 0;
                    unwrapped = true;
                    continue;
                }
            }
            break;
        }
        assert(cur_bl <= bind_limit);
        return .{ .node = cur, .env = cur_env, .bind_limit = cur_bl, .unwrapped = unwrapped };
    }

    fn try_compile_fused_field_access(
        self: *Compiler,
        ti: usize,
        rec: NodeId,
        field: StrId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and rec != invalid);
        const t = self.tasks.items[ti];
        const base = self.unwrap_field_rec_base(rec, t.env, t.bind_limit);
        if (self.as_var_ref(base.node, base.env, base.bind_limit, t.primed)) |vr| {
            _ = self.tasks.pop();
            const fi = (try self.intern_field(field)) orelse return true;
            _ = try self.emit(.{
                .op = .load_cur_var_field,
                .flags = @intFromBool(vr.is_nxt),
                .a = @intCast(vr.vi),
                .b = fi,
            }, t.node);
            return true;
        }
        const re = self.env.node(base.node);
        if (re != .fcn_apply) return false;
        const a2 = self.env.node_ids(re.fcn_apply.args);
        if (a2.len != 1) return false;
        if (base.unwrapped and !self.is_cheap_fused_key(a2[0])) return false;
        if (self.as_var_ref(re.fcn_apply.fcn, base.env, base.bind_limit, t.primed)) |vr| {
            self.tasks.items[ti].step = 2;
            self.tasks.items[ti].aux1 = vr.vi;
            self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
            try self.push_task(.{
                .kind = .expr,
                .node = a2[0],
                .env = base.env,
                .primed = t.primed,
                .bind_limit = base.bind_limit,
            });
            return true;
        }
        const inner = self.env.node(re.fcn_apply.fcn);
        if (inner != .fcn_apply) return false;
        const a1 = self.env.node_ids(inner.fcn_apply.args);
        if (a1.len != 1) return false;
        if (base.unwrapped and !self.is_cheap_fused_key(a1[0])) return false;
        const vr = self.as_var_ref(inner.fcn_apply.fcn, base.env, base.bind_limit, t.primed) orelse
            return false;
        self.tasks.items[ti].step = 3;
        self.tasks.items[ti].aux1 = vr.vi;
        self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
        try self.push_task(.{
            .kind = .expr,
            .node = a2[0],
            .env = base.env,
            .primed = t.primed,
            .bind_limit = base.bind_limit,
        });
        try self.push_task(.{
            .kind = .expr,
            .node = a1[0],
            .env = base.env,
            .primed = t.primed,
            .bind_limit = base.bind_limit,
        });
        return true;
    }

    fn body_may_produce_record(self: *const Compiler, n0: NodeId, field: StrId) bool {
        assert(n0 != invalid);
        assert(field != invalid);
        var stk: [16]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = n0;
        var steps: u32 = 0;
        while (sp > 0 and steps < 24) : (steps += 1) {
            sp -= 1;
            var cur = stk[sp];
            while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
            switch (self.env.node(cur)) {
                .record => |r| {
                    const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                    for (fds) |fd| if (fd.name == field) return true;
                },
                .let_in => |l| {
                    if (l.insts.len == 0 and sp < stk.len) {
                        stk[sp] = l.body;
                        sp += 1;
                    }
                },
                .if_expr => |ie| {
                    if (sp + 2 <= stk.len) {
                        stk[sp] = ie.then_br;
                        stk[sp + 1] = ie.else_br;
                        sp += 2;
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn call_returns_record(
        self: *const Compiler,
        node: NodeId,
        env: u32,
        bl: u16,
        field: StrId,
    ) bool {
        assert(node != invalid);
        assert(field != invalid);
        const name, const alias, const args_r = switch (self.env.node(node)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return false,
        };
        if (alias == invalid and self.lookup_bind(name, bl) != null) return false;
        const all_args = self.env.node_ids(args_r);
        const res = self.env.resolve_ref(name, alias, env, all_args) catch return false;
        var d: DefId = invalid;
        if (res.kind == .local) {
            const cell = self.env.cells.items[res.cell];
            if (cell.kind == .let_val or cell.kind == .op_let) d = cell.a;
        } else if (res.kind == .sym and res.sym.kind == .def and
            !self.env.def_over.contains(res.sym.id))
        {
            d = res.sym.id;
        }
        if (d == invalid) return false;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return false;
        return self.body_may_produce_record(def.body, field);
    }

    fn try_start_field_proj(self: *Compiler, ti: usize, rec: NodeId, field: StrId) bool {
        assert(ti < self.tasks.items.len);
        assert(rec != invalid);
        const t = self.tasks.items[ti];
        const base = self.unwrap_field_rec_base(rec, t.env, t.bind_limit);
        var cur = base.node;
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        const ok = switch (self.env.node(cur)) {
            .record => true,
            .if_expr, .let_in => self.body_may_produce_record(cur, field),
            .except => |ex| self.except_proj_other_field(
                ex.updates,
                field,
                base.env,
                base.bind_limit,
            ),
            .ident, .apply => self.call_returns_record(cur, base.env, base.bind_limit, field),
            else => false,
        };
        if (!ok) return false;
        self.tasks.items[ti] = .{
            .kind = .field_proj,
            .node = cur,
            .env = base.env,
            .primed = t.primed,
            .lazy = t.lazy,
            .aux4 = field,
            .bind_limit = base.bind_limit,
        };
        return true;
    }

    fn except_proj_other_field(
        self: *const Compiler,
        updates_r: ast.RangeSlice,
        field: StrId,
        env: u32,
        bl: u16,
    ) bool {
        assert(field != invalid);
        assert(env < self.env.cells.items.len);
        const ups = AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            updates_r,
        );
        if (ups.len != 1) return false;
        const path = AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            ups[0].path,
        );
        if (path.len != 1 or !path[0].is_field or path[0].field_name == field) return false;
        return !self.expr_uses_at(ups[0].value) and
            self.is_trivial_total_expr(ups[0].value, env, bl);
    }

    fn fallback_field_proj(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(self.env.frozen);
        const t = self.tasks.items[ti];
        self.tasks.items[ti].step = 9;
        try self.push_task(.{
            .kind = .expr,
            .node = t.node,
            .env = t.env,
            .primed = t.primed,
            .lazy = true,
            .bind_limit = t.bind_limit,
        });
    }

    fn step_compile_field_proj(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(self.env.frozen);
        const t = self.tasks.items[ti];
        const field: StrId = t.aux4;
        if (t.step == 9) {
            _ = self.tasks.pop();
            const fi = (try self.intern_field(field)) orelse return;
            _ = try self.emit(.{ .op = .field_access, .a = fi }, t.node);
            return;
        }
        switch (self.env.node(t.node)) {
            .label => |lb| self.tasks.items[ti].node = lb.body,
            .record => |fields_r| {
                const fds = AstStore.get_slice(
                    ast.FieldNode,
                    &self.env.store.field_nodes,
                    fields_r,
                );
                var match_n: NodeId = invalid;
                var others_ok = true;
                for (fds) |fd| {
                    if (fd.name == field) {
                        if (match_n != invalid) others_ok = false;
                        match_n = fd.node;
                    } else if (!self.is_trivial_total_expr(fd.node, t.env, t.bind_limit)) {
                        others_ok = false;
                    }
                }
                if (match_n != invalid and others_ok) {
                    self.tasks.items[ti] = .{
                        .kind = .expr,
                        .node = match_n,
                        .env = t.env,
                        .primed = t.primed,
                        .lazy = t.lazy,
                        .bind_limit = t.bind_limit,
                    };
                    return;
                }
                try self.fallback_field_proj(ti);
            },
            .if_expr => |ie| try self.compile_expr_if(ti, ie.cond, ie.then_br, ie.else_br),
            .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
            .except => |ex| {
                if (self.except_proj_other_field(ex.updates, field, t.env, t.bind_limit)) {
                    self.tasks.items[ti].node = ex.base;
                    return;
                }
                try self.fallback_field_proj(ti);
            },
            .ident, .apply => {
                if (t.step == 0 and try self.try_compile_fused_field_access(ti, t.node, field)) {
                    return;
                }
                if (t.step == 0 and
                    self.call_returns_record(t.node, t.env, t.bind_limit, field) and
                    try self.try_inline_call(ti, false)) return;
                try self.fallback_field_proj(ti);
            },
            else => try self.fallback_field_proj(ti),
        }
    }

    fn compile_field_access(
        self: *Compiler,
        ti: usize,
        rec: NodeId,
        field: StrId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            if (try self.try_compile_fused_field_access(ti, rec, field)) return;
            if (self.try_start_field_proj(ti, rec, field)) return;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = rec,
                .env = t.env,
                .primed = t.primed,
                .lazy = true,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        const fi = (try self.intern_field(field)) orelse return;
        if (t.step == 2) {
            _ = try self.emit(.{
                .op = .load_cur_var_idx1_field,
                .flags = @intCast(t.aux2),
                .a = @intCast(t.aux1),
                .b = fi,
            }, t.node);
        } else if (t.step == 3) {
            _ = try self.emit(.{
                .op = .load_cur_var_idx2_field,
                .flags = @intCast(t.aux2),
                .a = @intCast(t.aux1),
                .b = fi,
            }, t.node);
        } else {
            _ = try self.emit(.{ .op = .field_access, .a = fi }, t.node);
        }
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_record_like(
        self: *Compiler,
        ti: usize,
        fields_r: ast.RangeSlice,
        op: Op,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(op == .mk_record or op == .mk_rec_set);
        const t = self.tasks.items[ti];
        const fields = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, fields_r);
        if (t.step == 0) {
            if (fields.len == 0 or fields.len > 32) {
                self.aborted = true;
                return;
            }
            const fbase: u16 = @intCast(self.field_names.items.len);
            if (self.field_names.items.len + fields.len >= std.math.maxInt(u16)) {
                self.aborted = true;
                return;
            }
            for (fields) |fd| try self.field_names.append(self.gpa, fd.name);
            self.tasks.items[ti].aux1 = fbase;
            self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
            self.tasks.items[ti].step = 1;
            var k = fields.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = fields[k].node,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            return;
        }
        _ = self.tasks.pop();
        if (op == .mk_record and try self.try_fold_const_record(t, fields.len)) return;
        _ = try self.emit(.{
            .op = op,
            .a = @intCast(fields.len),
            .b = @intCast(t.aux1),
        }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn try_fold_const_record(
        self: *Compiler,
        t: Task,
        n_fields: usize,
    ) error{OutOfMemory}!bool {
        assert(n_fields > 0 and n_fields <= 32);
        assert(t.aux2 <= self.code.items.len);
        const start: usize = t.aux2;
        if (self.code.items.len != start + n_fields) return false;
        var vals: [32]ValueId = undefined;
        for (self.code.items[start..], 0..) |inst, k| {
            if (inst.op != .load_const) return false;
            vals[k] = self.consts.items[inst.a];
        }
        const names = self.field_names.items[t.aux1..][0..n_fields];
        const raw = self.env.pool.mk_record(names, vals[0..n_fields]) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.env.pool.err_msg.clearRetainingCapacity();
                return false;
            },
        };
        const pvid = self.env.pool.promote(raw) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.env.pool.err_msg.clearRetainingCapacity();
                return false;
            },
        };
        const ci = (try self.intern_const(pvid)) orelse return false;
        self.code.shrinkRetainingCapacity(start);
        self.spans.shrinkRetainingCapacity(start);
        if (self.field_names.items.len == t.aux1 + n_fields) {
            self.field_names.shrinkRetainingCapacity(t.aux1);
        }
        _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
        return true;
    }

    fn compile_except(
        self: *Compiler,
        ti: usize,
        base: NodeId,
        updates_r: ast.RangeSlice,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        if (t.step == 0) return self.compile_except_start(ti, base, ups);
        const u_idx = t.aux3;
        if (u_idx >= ups.len) {
            self.release_locals(t.slot);
            _ = self.tasks.pop();
            return;
        }
        try self.compile_except_update(ti, ups[u_idx]);
    }

    fn compile_except_start(
        self: *Compiler,
        ti: usize,
        base: NodeId,
        ups: []const ast.ExceptUpdate,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(base != invalid);
        const t = self.tasks.items[ti];
        if (ups.len == 0) {
            self.aborted = true;
            return;
        }
        for (ups) |up| {
            if (up.path.len == 0 or up.path.len > 16) {
                self.aborted = true;
                return;
            }
        }
        const at_slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = at_slot;
        self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        self.tasks.items[ti].aux2 = 0;
        self.tasks.items[ti].aux3 = 0;
        self.tasks.items[ti].aux4 = 0;
        self.tasks.items[ti].step = 1;
        try self.push_task(.{
            .kind = .expr,
            .node = base,
            .env = t.env,
            .primed = t.primed,
            .lazy = true,
            .bind_limit = t.bind_limit,
        });
    }

    fn compile_except_update(
        self: *Compiler,
        ti: usize,
        up: ast.ExceptUpdate,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(up.path.len > 0 and up.path.len <= 16);
        const t = self.tasks.items[ti];
        const path = AstStore.get_slice(ast.ExceptPathElem, &self.env.store.except_paths, up.path);
        const p_idx = t.aux4;
        if (t.aux2 == 0) {
            if (p_idx == 0) self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
            self.tasks.items[ti].aux2 = 1;
            return self.compile_except_key(path[p_idx], t);
        }
        if (t.aux2 == 1) {
            const is_last = p_idx + 1 == path.len;
            const spc = try self.emit(.{
                .op = .except_step,
                .flags = @intFromBool(is_last),
                .a = t.slot,
                .c = @intCast(p_idx),
            }, t.node);
            try self.patches.append(self.gpa, spc);
            if (!is_last) {
                self.tasks.items[ti].aux4 = p_idx + 1;
                self.tasks.items[ti].aux2 = 0;
                return;
            }
            self.tasks.items[ti].aux2 = 2;
            const bbase: u32 = @intCast(self.binds.items.len);
            const head = (try self.push_bind(.{
                .name = eval.at_name,
                .kind = .slot,
                .prev = t.bind_limit,
                .slot = t.slot,
            })) orelse return;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
            try self.push_task(.{
                .kind = .expr,
                .node = up.value,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = head,
            });
            return;
        }
        _ = try self.emit(.{ .op = .except_unwind, .a = @intCast(path.len) }, t.node);
        const skip_rel = self.rel_pc();
        for (self.patches.items[t.aux1..]) |spc| self.code.items[spc].b = skip_rel;
        self.patches.shrinkRetainingCapacity(t.aux1);
        const tk = &self.tasks.items[ti];
        tk.aux2 = 0;
        tk.aux4 = 0;
        tk.aux3 = t.aux3 + 1;
    }

    fn compile_except_key(
        self: *Compiler,
        pe: ast.ExceptPathElem,
        t: Task,
    ) error{OutOfMemory}!void {
        assert(t.node != invalid);
        assert(t.env < self.env.cells.items.len);
        if (pe.is_field) {
            const sv = self.env.pool.mk_str(pe.field_name) catch {
                self.aborted = true;
                return;
            };
            const ci = (try self.intern_const(sv)) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
            return;
        }
        try self.push_task(.{
            .kind = .expr,
            .node = pe.key_node,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
    }

    fn is_cheap_except_key(self: *const Compiler, node: NodeId, bind_limit: u16) bool {
        assert(node != invalid and self.env.frozen);
        return switch (self.env.node(node)) {
            .int_lit, .str_lit, .bool_lit => true,
            .ident => |id| blk: {
                if (id.module_alias != invalid or bind_limit == 0) break :blk true;
                const lb = self.lookup_bind(id.name, bind_limit) orelse break :blk true;
                break :blk switch (lb.kind) {
                    .slot, .const_val => true,
                    .thunk => lb.cache_slot != invalid_u16 or
                        (lb.node != invalid and switch (self.env.node(lb.node)) {
                            .int_lit, .str_lit, .bool_lit, .ident => true,
                            else => false,
                        }),
                    else => false,
                };
            },
            else => false,
        };
    }

    fn except_prefix_cheap(
        self: *const Compiler,
        prefix: []const ast.ExceptPathElem,
        bind_limit: u16,
    ) bool {
        assert(prefix.len > 0 and prefix.len <= 16);
        for (prefix) |pe| {
            if (!pe.is_field and !self.is_cheap_except_key(pe.key_node, bind_limit)) return false;
        }
        return true;
    }

    fn append_flat_except_raw(
        self: *Compiler,
        ups: []const ast.ExceptUpdate,
        prefix_key: NodeId,
    ) error{OutOfMemory}!void {
        assert(ups.len > 0 and self.env.frozen);
        assert(self.flat_except_ups.items.len <= std.math.maxInt(u32));
        for (ups) |u| {
            const p = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                u.path,
            );
            const pstart: u32 = @intCast(self.flat_except_paths.items.len);
            if (prefix_key != invalid) {
                try self.flat_except_paths.append(
                    self.gpa,
                    .{ .is_field = false, .key_node = prefix_key, .field_name = invalid },
                );
            }
            try self.flat_except_paths.appendSlice(self.gpa, p);
            const plen: u8 = @intCast(p.len + @intFromBool(prefix_key != invalid));
            try self.flat_except_ups.append(self.gpa, .{
                .path_start = pstart,
                .path_len = plen,
                .value = u.value,
            });
        }
    }

    fn flatten_except_updates(
        self: *Compiler,
        updates_r: ast.RangeSlice,
        bind_limit: u16,
        prefix_key: NodeId,
    ) error{OutOfMemory}!void {
        assert(updates_r.len > 0 and self.env.frozen);
        const Work = struct { elems: [16]ast.ExceptPathElem, len: u8, value: NodeId };
        var work: [32]Work = undefined;
        var sp: usize = 0;
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        if (ups.len > work.len) return self.append_flat_except_raw(ups, prefix_key);
        var k: usize = ups.len;
        while (k > 0) {
            k -= 1;
            const p = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                ups[k].path,
            );
            const off: usize = @intFromBool(prefix_key != invalid);
            assert(p.len > 0);
            assert(p.len + off <= 16);
            var w: Work = .{
                .elems = undefined,
                .len = @intCast(p.len + off),
                .value = ups[k].value,
            };
            if (prefix_key != invalid) {
                w.elems[0] = .{ .is_field = false, .key_node = prefix_key, .field_name = invalid };
            }
            @memcpy(w.elems[off..][0..p.len], p);
            work[sp] = w;
            sp += 1;
        }
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            sp -= 1;
            const cur = work[sp];
            if (steps < 64 and self.try_expand_at_except(
                cur.elems[0..cur.len],
                cur.value,
                bind_limit,
                &work,
                &sp,
            )) {
                continue;
            }
            const pstart: u32 = @intCast(self.flat_except_paths.items.len);
            try self.flat_except_paths.appendSlice(self.gpa, cur.elems[0..cur.len]);
            try self.flat_except_ups.append(self.gpa, .{
                .path_start = pstart,
                .path_len = cur.len,
                .value = cur.value,
            });
        }
    }

    fn try_expand_at_except(
        self: *const Compiler,
        prefix: []const ast.ExceptPathElem,
        val_node: NodeId,
        bind_limit: u16,
        work: anytype,
        sp: *usize,
    ) bool {
        assert(prefix.len > 0 and val_node != invalid);
        const inner = switch (self.env.node(val_node)) {
            .except => |e| e,
            else => return false,
        };
        if (self.env.node(inner.base) != .at_val) return false;
        const in_ups = AstStore.get_slice(
            ast.ExceptUpdate,
            &self.env.store.except_updates,
            inner.updates,
        );
        if (in_ups.len == 0 or sp.* + in_ups.len > work.len) return false;
        if (in_ups.len > 1 and !self.except_prefix_cheap(prefix, bind_limit)) return false;
        for (in_ups) |iu| {
            if (iu.path.len == 0 or prefix.len + iu.path.len > 16) return false;
        }
        var k: usize = in_ups.len;
        while (k > 0) {
            k -= 1;
            const ip = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                in_ups[k].path,
            );
            var w = &work[sp.*];
            @memcpy(w.elems[0..prefix.len], prefix);
            @memcpy(w.elems[prefix.len..][0..ip.len], ip);
            w.len = @intCast(prefix.len + ip.len);
            w.value = in_ups[k].value;
            sp.* += 1;
        }
        return true;
    }

    fn step_compile_except_var(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ex = self.env.node(t.node).except;
        if (t.step == 0) {
            const at_slot = self.alloc_locals(1) orelse return;
            const ubase: u32 = @intCast(self.flat_except_ups.items.len);
            const pbase: u32 = @intCast(self.flat_except_paths.items.len);
            const pkey: NodeId = if (t.lazy) t.aux2 else invalid;
            try self.flatten_except_updates(ex.updates, t.bind_limit, pkey);
            const ci: u32 = @intCast(self.ev_ctxs.items.len);
            try self.ev_ctxs.append(self.gpa, .{
                .var_idx = @intCast(t.aux1),
                .ubase = ubase,
                .uend = @intCast(self.flat_except_ups.items.len),
                .pbase = pbase,
            });
            if (!t.lazy) {
                _ = try self.emit(.{ .op = .except_var_begin, .a = @intCast(t.aux1) }, t.node);
            }
            const tk = &self.tasks.items[ti];
            tk.slot = at_slot;
            tk.aux1 = ci;
            tk.aux2 = 0;
            tk.aux3 = 0;
            tk.aux4 = 0;
            tk.step = 1;
            return;
        }
        const ci: usize = t.aux1;
        assert(ci < self.ev_ctxs.items.len);
        const ctx = self.ev_ctxs.items[ci];
        const u_idx = t.aux3;
        if (u_idx >= ctx.uend - ctx.ubase) {
            if (!t.lazy) {
                _ = try self.emit(.{ .op = .except_var_end, .a = ctx.var_idx }, t.node);
            }
            self.flat_except_ups.shrinkRetainingCapacity(ctx.ubase);
            self.flat_except_paths.shrinkRetainingCapacity(ctx.pbase);
            assert(ci + 1 == self.ev_ctxs.items.len);
            _ = self.ev_ctxs.pop();
            self.release_locals(t.slot);
            _ = self.tasks.pop();
            return;
        }
        const fu = self.flat_except_ups.items[ctx.ubase + u_idx];
        try self.step_except_var_update(ti, fu);
    }

    fn expr_uses_at(self: *const Compiler, root: NodeId) bool {
        assert(root != invalid);
        assert(self.env.frozen);
        var stk: [32]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            switch (self.env.node(stk[sp])) {
                .bool_lit, .int_lit, .str_lit, .ident => {},
                .at_val => return true,
                .apply => |a| {
                    const args = self.env.node_ids(a.args);
                    if (sp + args.len > stk.len) return true;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .op => |o| {
                    const args = self.env.node_ids(o.args);
                    if (sp + args.len > stk.len) return true;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .if_expr => |i| {
                    if (sp + 3 > stk.len) return true;
                    stk[sp] = i.cond;
                    stk[sp + 1] = i.then_br;
                    stk[sp + 2] = i.else_br;
                    sp += 3;
                },
                .fcn_apply => |fa| {
                    const args = self.env.node_ids(fa.args);
                    if (sp + 1 + args.len > stk.len) return true;
                    stk[sp] = fa.fcn;
                    sp += 1;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .field_access => |fa| {
                    if (sp >= stk.len) return true;
                    stk[sp] = fa.rec;
                    sp += 1;
                },
                .record, .record_set => |r| {
                    const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                    if (sp + fds.len > stk.len) return true;
                    for (fds) |fd| {
                        stk[sp] = fd.node;
                        sp += 1;
                    }
                },
                .label => |lb| {
                    if (sp >= stk.len) return true;
                    stk[sp] = lb.body;
                    sp += 1;
                },
                else => return true,
            }
        }
        return sp > 0;
    }

    fn step_except_var_update(
        self: *Compiler,
        ti: usize,
        up: FlatExceptUpdate,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(up.path_len > 0 and up.path_len <= 16);
        const t = self.tasks.items[ti];
        const path = self.flat_except_paths.items[up.path_start..][0..up.path_len];
        const p_idx = t.aux4;
        if (t.aux2 == 0) {
            if (p_idx == 0) self.tasks.items[ti].aux2 = 0;
            if (p_idx == 0) {
                try self.patches.append(self.gpa, @intCast(self.patches.items.len));
                self.tasks.items[ti].step = @intCast(self.patches.items.len);
            }
            self.tasks.items[ti].aux2 = 1;
            return self.compile_except_key(path[p_idx], t);
        }
        if (t.aux2 == 1) {
            const is_last = p_idx + 1 == path.len;
            const fl: u8 = if (!is_last)
                0
            else if (self.expr_uses_at(up.value))
                1
            else
                2;
            const spc = try self.emit(.{
                .op = .except_var_step,
                .flags = fl,
                .a = t.slot,
                .c = @intCast(p_idx),
            }, t.node);
            try self.patches.append(self.gpa, spc);
            if (!is_last) {
                self.tasks.items[ti].aux4 = p_idx + 1;
                self.tasks.items[ti].aux2 = 0;
                return;
            }
            self.tasks.items[ti].aux2 = 2;
            const bbase: u32 = @intCast(self.binds.items.len);
            const head = (try self.push_bind(.{
                .name = eval.at_name,
                .kind = .slot,
                .prev = t.bind_limit,
                .slot = t.slot,
            })) orelse return;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
            try self.push_task(.{
                .kind = .expr,
                .node = up.value,
                .env = t.env,
                .primed = false,
                .bind_limit = head,
            });
            return;
        }
        _ = try self.emit(.{ .op = .except_var_write, .a = @intCast(path.len) }, t.node);
        const skip_rel = self.rel_pc();
        const pbase: usize = t.step;
        for (self.patches.items[pbase..]) |spc| self.code.items[spc].b = skip_rel;
        self.patches.shrinkRetainingCapacity(pbase - 1);
        const tk = &self.tasks.items[ti];
        tk.step = 1;
        tk.aux2 = 0;
        tk.aux4 = 0;
        tk.aux3 = t.aux3 + 1;
    }

    fn node_mentions_name(self: *const Compiler, root: NodeId, name: StrId) bool {
        assert(root != invalid and name != invalid);
        assert(self.env.store.nodes.items.len > 0);
        var stk: [32]NodeId = undefined;
        var sp: usize = 1;
        stk[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            switch (self.env.node(stk[sp])) {
                .bool_lit, .int_lit, .str_lit, .at_val => {},
                .ident => |id| if (id.module_alias == invalid and id.name == name) return true,
                .apply => |a| {
                    if (a.module_alias == invalid and a.op_name == name) return true;
                    const args = self.env.node_ids(a.args);
                    if (sp + args.len > stk.len) return true;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .op => |o| {
                    const args = self.env.node_ids(o.args);
                    if (sp + args.len > stk.len) return true;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .fcn_apply => |fa| {
                    const args = self.env.node_ids(fa.args);
                    if (sp + 1 + args.len > stk.len) return true;
                    stk[sp] = fa.fcn;
                    sp += 1;
                    for (args) |arg| {
                        stk[sp] = arg;
                        sp += 1;
                    }
                },
                .field_access => |fa| {
                    if (sp >= stk.len) return true;
                    stk[sp] = fa.rec;
                    sp += 1;
                },
                .label => |lb| {
                    if (sp >= stk.len) return true;
                    stk[sp] = lb.body;
                    sp += 1;
                },
                .if_expr => |ie| {
                    if (sp + 3 > stk.len) return true;
                    stk[sp] = ie.cond;
                    stk[sp + 1] = ie.then_br;
                    stk[sp + 2] = ie.else_br;
                    sp += 3;
                },
                else => return true,
            }
        }
        return sp > 0;
    }

    const PairPredMatch = struct { key_node: NodeId, edge_node: NodeId };

    fn match_pair_in_edge_set(
        self: *const Compiler,
        pred: NodeId,
        elem_name: StrId,
    ) ?PairPredMatch {
        assert(pred != invalid and elem_name != invalid);
        const pe = self.env.node(pred);
        if (pe != .op or pe.op.kind != .in_set) return null;
        const args = self.env.node_ids(pe.op.args);
        if (args.len != 2) return null;
        const te = self.env.node(args[0]);
        if (te != .op or te.op.kind != .tuple) return null;
        const items = self.env.node_ids(te.op.args);
        if (items.len != 2) return null;
        if (!is_plain_ident(self.env, items[1], elem_name)) return null;
        if (self.node_mentions_name(items[0], elem_name)) return null;
        if (self.node_mentions_name(args[1], elem_name)) return null;
        return .{ .key_node = items[0], .edge_node = args[1] };
    }

    fn match_exists_pair_in_edge_set(
        self: *const Compiler,
        pred: NodeId,
        elem_name: StrId,
    ) ?PairPredMatch {
        assert(pred != invalid and elem_name != invalid);
        const qe = self.env.node(pred);
        if (qe != .quant or qe.quant.is_forall) return null;
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, qe.quant.bounds);
        if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].names.len != 1 or
            bounds[0].set_node == invalid) return null;
        const v_name = self.env.str_ids(bounds[0].names)[0];
        if (v_name == elem_name) return null;
        const pm = self.match_pair_in_edge_set(qe.quant.body, elem_name) orelse return null;
        if (!is_plain_ident(self.env, pm.key_node, v_name)) return null;
        if (self.node_mentions_name(bounds[0].set_node, elem_name)) return null;
        if (self.node_mentions_name(pm.edge_node, v_name)) return null;
        return .{ .key_node = bounds[0].set_node, .edge_node = pm.edge_node };
    }

    const QuantFilterSrc = struct {
        bound: ast.Bound,
        pred: NodeId,
        env: u32,
        bind: u16,
        pushed_apply: bool = false,
        apply_bbase: u32 = 0,
    };

    fn resolve_quant_filter_src(
        self: *Compiler,
        set_node: NodeId,
        t: Task,
    ) error{OutOfMemory}!?QuantFilterSrc {
        assert(set_node != invalid and t.env < self.env.cells.items.len);
        if (self.resolve_in_filter(set_node, t.env, t.bind_limit)) |fl| {
            return .{ .bound = fl.bound, .pred = fl.pred, .env = fl.set_env, .bind = fl.set_bind };
        }
        if (self.inline_depth >= max_inline_depth) return null;
        const tgt = self.resolve_apply_filter_target(set_node, t.env, t.bind_limit) orelse
            return null;
        const sf = self.env.node(tgt.body).set_filter;
        const prms = self.env.def_params(tgt.def_id);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = tgt.base_bind;
        for (prms, tgt.args) |p, arg| {
            head = (try self.push_bind(.{
                .name = p.name,
                .kind = .thunk,
                .prev = head,
                .node = arg,
                .env = tgt.arg_env,
                .bind_base = tgt.arg_bl,
            })) orelse return null;
        }
        return .{
            .bound = sf.bound,
            .pred = sf.pred,
            .env = tgt.body_env,
            .bind = head,
            .pushed_apply = true,
            .apply_bbase = bbase,
        };
    }

    fn try_compile_quant_filter(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].names.len != 1 or
            bounds[0].set_node == invalid) return false;
        const t = self.tasks.items[ti];
        const src = (try self.resolve_quant_filter_src(bounds[0].set_node, t)) orelse return false;
        const outer_name = self.env.str_ids(bounds[0].names)[0];
        const sf_name = self.env.str_ids(src.bound.names)[0];
        const pm = self.match_pair_in_edge_set(src.pred, sf_name);
        const ctx_idx: u32 = @intCast(self.qf_ctxs.items.len);
        try self.qf_ctxs.append(self.gpa, .{
            .is_forall = is_forall,
            .is_pair = pm != null,
            .outer_name = outer_name,
            .outer_body = body,
            .outer_env = t.env,
            .outer_bind = t.bind_limit,
            .sf_name = sf_name,
            .sf_set = src.bound.set_node,
            .sf_pred = src.pred,
            .sf_env = src.env,
            .sf_bind = src.bind,
            .key_node = if (pm) |m| m.key_node else invalid,
            .edge_node = if (pm) |m| m.edge_node else invalid,
        });
        _ = self.tasks.pop();
        if (src.pushed_apply) {
            self.inline_depth += 1;
            try self.push_task(.{ .kind = .pop_depth });
            try self.push_task(.{ .kind = .pop_binds, .aux1 = src.apply_bbase });
        }
        try self.push_task(.{
            .kind = .quant_filter,
            .node = t.node,
            .primed = t.primed,
            .aux1 = ctx_idx,
        });
        return true;
    }

    fn step_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.qf_ctxs.items.len);
        if (t.step <= 1) return self.step_quant_filter_init(ti, ci);
        if (t.step == 2) return self.step_quant_filter_body(ti, ci);
        const ctx = self.qf_ctxs.items[ci];
        self.binds.shrinkRetainingCapacity(ctx.bind_base);
        _ = try self.emit(.{ .op = .to_bool }, t.node);
        self.code.items[ctx.skip_pc].a = self.rel_pc();
        const next_pc = try self.emit(.{
            .op = .quant_next,
            .flags = @intFromBool(ctx.is_forall),
            .b = ctx.body_rel,
        }, t.node);
        const end_rel = self.rel_pc();
        self.code.items[ctx.init_pc].b = end_rel;
        self.code.items[next_pc].a = end_rel;
        self.release_locals(ctx.saved_local);
        assert(ci + 1 == self.qf_ctxs.items.len);
        _ = self.qf_ctxs.pop();
        _ = self.tasks.pop();
    }

    fn step_quant_filter_init(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and ci < self.qf_ctxs.items.len);
        const t = self.tasks.items[ti];
        const ctx = self.qf_ctxs.items[ci];
        if (t.step == 0) {
            const saved = self.next_local;
            const base = self.alloc_locals(if (ctx.is_pair) 2 else 1) orelse return;
            self.qf_ctxs.items[ci].saved_local = saved;
            self.qf_ctxs.items[ci].val_slot = base;
            self.qf_ctxs.items[ci].set_slot = if (ctx.is_pair) base + 1 else 0;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.sf_set,
                .env = ctx.sf_env,
                .primed = t.primed,
                .lazy = ctx.is_pair,
                .bind_limit = ctx.sf_bind,
            });
            return;
        }
        if (ctx.is_pair) {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.node);
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.edge_node,
                .env = ctx.sf_env,
                .primed = t.primed,
                .lazy = true,
                .bind_limit = ctx.sf_bind,
            });
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.key_node,
                .env = ctx.sf_env,
                .primed = t.primed,
                .bind_limit = ctx.sf_bind,
            });
            return;
        }
        const init_pc = try self.emit(.{
            .op = .quant_init,
            .flags = @intFromBool(ctx.is_forall),
            .a = ctx.val_slot,
        }, t.node);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .name = ctx.sf_name,
            .kind = .slot,
            .prev = ctx.sf_bind,
            .slot = ctx.val_slot,
        })) orelse return;
        self.qf_ctxs.items[ci].init_pc = init_pc;
        self.qf_ctxs.items[ci].body_rel = self.rel_pc();
        self.qf_ctxs.items[ci].bind_base = bbase;
        self.tasks.items[ti].step = 2;
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.sf_pred,
            .env = ctx.sf_env,
            .primed = t.primed,
            .bind_limit = head,
        });
    }

    fn step_quant_filter_body(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len and ci < self.qf_ctxs.items.len);
        const t = self.tasks.items[ti];
        const ctx = self.qf_ctxs.items[ci];
        if (ctx.is_pair) {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            const init_pc = try self.emit(.{
                .op = .pair_quant_init,
                .flags = @intFromBool(ctx.is_forall),
                .a = ctx.val_slot,
            }, t.node);
            self.qf_ctxs.items[ci].init_pc = init_pc;
            self.qf_ctxs.items[ci].body_rel = self.rel_pc();
            _ = try self.emit(.{ .op = .load_local, .a = ctx.val_slot }, t.node);
            _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.node);
            _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
        } else {
            self.binds.shrinkRetainingCapacity(ctx.bind_base);
        }
        const skip_op: Op = if (ctx.is_forall) .imp_check else .jmp_false_keep;
        const skip_pc = try self.emit(.{ .op = skip_op }, t.node);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .name = ctx.outer_name,
            .kind = .slot,
            .prev = ctx.outer_bind,
            .slot = ctx.val_slot,
        })) orelse return;
        self.qf_ctxs.items[ci].skip_pc = skip_pc;
        self.qf_ctxs.items[ci].bind_base = bbase;
        self.tasks.items[ti].step = 3;
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.outer_body,
            .env = ctx.outer_env,
            .primed = t.primed,
            .bind_limit = head,
        });
    }

    fn str_in_slice(hay: []const StrId, needle: StrId) bool {
        assert(needle != invalid);
        for (hay) |s| if (s == needle) return true;
        return false;
    }

    fn is_error_free_ident(
        self: *const Compiler,
        id: @FieldType(ast.Expr, "ident"),
        env_id: u32,
        forbid: []const StrId,
        bind_limit: u16,
        next_node: *NodeId,
        next_env: *u32,
    ) bool {
        assert(id.name != invalid and env_id < self.env.cells.items.len);
        next_node.* = invalid;
        if (id.module_alias == invalid and str_in_slice(forbid, id.name)) return false;
        if (id.module_alias == invalid and bind_limit != 0) {
            if (self.lookup_bind(id.name, bind_limit)) |lb| {
                return lb.kind == .slot or lb.kind == .const_val;
            }
        }
        const res = self.env.resolve_ref(id.name, id.module_alias, env_id, &.{}) catch {
            return false;
        };
        if (res.kind == .value or
            (res.kind == .sym and (res.sym.kind == .variable or res.sym.kind == .constant)))
        {
            return true;
        }
        if (res.kind == .sym and res.sym.kind == .def and res.scope != invalid) {
            const d = self.env.def_of(res.sym.id);
            if (d.is_recursive or d.body == invalid or
                self.env.def_params(res.sym.id).len != 0) return false;
            next_node.* = d.body;
            next_env.* = self.env.scopes.items[res.scope].root;
            return true;
        }
        return false;
    }

    fn is_error_free_hoist_guard(
        self: *const Compiler,
        root: NodeId,
        root_env: u32,
        forbid: []const StrId,
        bind_limit: u16,
    ) bool {
        assert(root != invalid and root_env < self.env.cells.items.len);
        switch (self.env.node(root)) {
            .op => |o| switch (o.kind) {
                .eq, .ne, .unchanged, .lt, .le, .gt, .ge, .not_op, .and_op, .conj_list => {},
                else => return false,
            },
            .ident => {},
            else => return false,
        }
        const Frame = struct { node: NodeId, env: u32 };
        var stk: [64]Frame = undefined;
        var sp: usize = 1;
        stk[0] = .{ .node = root, .env = root_env };
        var steps: u32 = 0;
        while (sp > 0 and steps < 96) : (steps += 1) {
            sp -= 1;
            const fr = stk[sp];
            switch (self.env.node(fr.node)) {
                .bool_lit, .int_lit, .str_lit => {},
                .ident => |id| {
                    var dn: NodeId = invalid;
                    var de: u32 = 0;
                    if (!self.is_error_free_ident(id, fr.env, forbid, bind_limit, &dn, &de)) {
                        return false;
                    }
                    if (dn != invalid) {
                        if (sp >= stk.len) return false;
                        stk[sp] = .{ .node = dn, .env = de };
                        sp += 1;
                    }
                },
                .op => |o| {
                    if (!is_safe_hoist_op(o.kind)) return false;
                    const args = self.env.node_ids(o.args);
                    if (sp + args.len > stk.len) return false;
                    for (args) |a| {
                        stk[sp] = .{ .node = a, .env = fr.env };
                        sp += 1;
                    }
                },
                else => return false,
            }
        }
        return sp == 0;
    }

    fn collect_quant_hoist_guards(
        self: *const Compiler,
        guard_root: NodeId,
        root_env: u32,
        bind_limit: u16,
        forbid_init: []const StrId,
        out: *[4]QuantHoistGuard,
    ) u8 {
        assert(guard_root != invalid and root_env < self.env.cells.items.len);
        const Work = struct { node: NodeId, env: u32, bl: u16 };
        var work: [32]Work = undefined;
        var wp: usize = 1;
        work[0] = .{ .node = guard_root, .env = root_env, .bl = bind_limit };
        var forbid: [32]StrId = undefined;
        var nf: usize = @min(forbid_init.len, forbid.len);
        @memcpy(forbid[0..nf], forbid_init[0..nf]);
        var ng: u8 = 0;
        var steps: u32 = 0;
        while (wp > 0 and ng < out.len and steps < 64) : (steps += 1) {
            wp -= 1;
            const w = work[wp];
            switch (self.env.node(w.node)) {
                .op => |o| {
                    if (o.kind == .and_op or o.kind == .conj_list) {
                        const args = self.env.node_ids(o.args);
                        var k: usize = args.len;
                        while (k > 0 and wp < work.len) {
                            k -= 1;
                            work[wp] = .{ .node = args[k], .env = w.env, .bl = w.bl };
                            wp += 1;
                        }
                        continue;
                    }
                },
                .let_in => |l| {
                    if (l.insts.len == 0 and wp < work.len) {
                        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, l.defs);
                        if (nf + dids.len <= forbid.len) {
                            for (dids) |did| {
                                forbid[nf] = self.env.def_of(did).name;
                                nf += 1;
                            }
                            work[wp] = .{ .node = l.body, .env = w.env, .bl = w.bl };
                            wp += 1;
                            continue;
                        }
                    }
                },
                .ident, .apply => {
                    if (self.push_hoist_def_body(w.node, w.env, w.bl, &forbid, &nf, &work, &wp)) {
                        continue;
                    }
                },
                else => {},
            }
            if (self.is_error_free_hoist_guard(w.node, w.env, forbid[0..nf], w.bl)) {
                out[ng] = .{ .node = w.node, .env = w.env, .bind_limit = w.bl };
                ng += 1;
            }
        }
        return ng;
    }

    fn push_hoist_def_body(
        self: *const Compiler,
        nid: NodeId,
        env_id: u32,
        bl: u16,
        forbid: *[32]StrId,
        nf: *usize,
        work: anytype,
        wp: *usize,
    ) bool {
        assert(nid != invalid and env_id < self.env.cells.items.len);
        if (wp.* >= work.len) return false;
        const nm, const alias, const args = switch (self.env.node(nid)) {
            .ident => |i| .{ i.name, i.module_alias, @as([]const NodeId, &.{}) },
            .apply => |a| .{ a.op_name, a.module_alias, self.env.node_ids(a.args) },
            else => return false,
        };
        if (alias != invalid or str_in_slice(forbid[0..nf.*], nm)) return false;
        if (bl != 0 and self.lookup_bind(nm, bl) != null) return false;
        const res = self.env.resolve_ref(nm, alias, env_id, args) catch return false;
        if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return false;
        const d = self.env.def_of(res.sym.id);
        const prms = self.env.def_params(res.sym.id);
        if (d.is_recursive or d.body == invalid or prms.len != args.len or
            self.env.def_impure.items[res.sym.id]) return false;
        if (nf.* + prms.len > forbid.len) return false;
        for (prms) |p| {
            if (p.arity != 0) return false;
            forbid[nf.*] = p.name;
            nf.* += 1;
        }
        work[wp.*] = .{
            .node = d.body,
            .env = self.env.scopes.items[res.scope].root,
            .bl = 0,
        };
        wp.* += 1;
        return true;
    }

    fn peel_quant_bounds(
        self: *const Compiler,
        is_forall: bool,
        bounds: []const ast.Bound,
        body: NodeId,
        env_id: u32,
        bnames: *[16]StrId,
        nb: *usize,
        forbid: *[16]StrId,
        nf: *usize,
    ) ?NodeId {
        assert(body != invalid and env_id < self.env.cells.items.len);
        var cur_bounds = bounds;
        var cur_body = body;
        var depth: u8 = 0;
        while (depth < 3) : (depth += 1) {
            for (cur_bounds) |b| {
                if (b.set_node == invalid) return null;
                const smi = MaskAnalyzer.analyze_with_bounds(
                    self.env,
                    b.set_node,
                    env_id,
                    false,
                    bnames[0..nb.*],
                );
                if (!smi.closed or !smi.pure_total) return null;
                const nms = self.env.str_ids(b.names);
                if (nf.* + nms.len > forbid.len or nb.* + nms.len > bnames.len) return null;
                for (nms) |nm| {
                    forbid[nf.*] = nm;
                    nf.* += 1;
                    bnames[nb.*] = nm;
                    nb.* += 1;
                }
            }
            switch (self.env.node(cur_body)) {
                .quant => |q| if (q.is_forall == is_forall) {
                    cur_bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
                    cur_body = q.body;
                    continue;
                },
                else => {},
            }
            break;
        }
        return cur_body;
    }

    fn try_compile_quant_hoisted_guard(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.primed or t.aux4 != 0) return false;
        var bnames: [16]StrId = undefined;
        var nb: usize = if (t.bind_limit != 0)
            (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return false)
        else
            0;
        var forbid: [16]StrId = undefined;
        var nf: usize = 0;
        const cur_body = self.peel_quant_bounds(
            is_forall,
            bounds,
            body,
            t.env,
            &bnames,
            &nb,
            &forbid,
            &nf,
        ) orelse return false;
        const guard_root: NodeId = if (is_forall) blk: {
            const o = switch (self.env.node(cur_body)) {
                .op => |op| op,
                else => return false,
            };
            if (o.kind != .imp) return false;
            break :blk self.env.node_ids(o.args)[0];
        } else cur_body;
        var guards: [4]QuantHoistGuard = undefined;
        const ng = self.collect_quant_hoist_guards(
            guard_root,
            t.env,
            t.bind_limit,
            forbid[0..nf],
            &guards,
        );
        if (ng == 0) return false;
        const ci: u32 = @intCast(self.qh_ctxs.items.len);
        try self.qh_ctxs.append(self.gpa, .{
            .guards = guards,
            .n_guards = ng,
            .is_forall = is_forall,
            .quant_node = t.node,
            .quant_env = t.env,
            .bind_limit = t.bind_limit,
        });
        self.tasks.items[ti] = .{
            .kind = .quant_hoist,
            .node = t.node,
            .env = t.env,
            .aux1 = ci,
            .bind_limit = t.bind_limit,
        };
        return true;
    }

    fn step_quant_hoist(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.qh_ctxs.items.len);
        const ctx = self.qh_ctxs.items[ci];
        if (t.step == 0) {
            self.tasks.items[ti].aux2 = @intCast(self.patches.items.len);
            self.tasks.items[ti].aux3 = 0;
            self.tasks.items[ti].step = 1;
            const g0 = ctx.guards[0];
            try self.push_task(.{
                .kind = .expr,
                .node = g0.node,
                .env = g0.env,
                .bind_limit = g0.bind_limit,
            });
            return;
        }
        if (t.step == 1) {
            const jpc = try self.emit(.{
                .op = if (ctx.is_forall) .imp_check else .jmp_false_keep,
            }, ctx.quant_node);
            try self.patches.append(self.gpa, jpc);
            const nxt = t.aux3 + 1;
            if (nxt < ctx.n_guards) {
                self.tasks.items[ti].aux3 = nxt;
                const g = ctx.guards[nxt];
                try self.push_task(.{
                    .kind = .expr,
                    .node = g.node,
                    .env = g.env,
                    .bind_limit = g.bind_limit,
                });
                return;
            }
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.quant_node,
                .env = ctx.quant_env,
                .aux4 = 1,
                .bind_limit = ctx.bind_limit,
            });
            return;
        }
        const pbase = t.aux2;
        const done_rel = self.rel_pc();
        for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = done_rel;
        self.patches.shrinkRetainingCapacity(pbase);
        assert(ci + 1 == self.qh_ctxs.items.len);
        _ = self.qh_ctxs.pop();
        _ = self.tasks.pop();
    }

    fn is_safe_hoist_op(kind: ast.OpKind) bool {
        assert(@intFromEnum(kind) <= 255);
        assert(@sizeOf(ast.OpKind) == 1);
        return switch (kind) {
            .prime,
            .unchanged,
            .eq,
            .ne,
            .lt,
            .le,
            .gt,
            .ge,
            .add,
            .sub,
            .mul,
            .neg,
            .not_op,
            .and_op,
            .or_op,
            .conj_list,
            .disj_list,
            .tuple,
            => true,
            else => false,
        };
    }

    fn is_error_free_val_expr(
        self: *const Compiler,
        root: NodeId,
        root_env: u32,
        forbid: []const StrId,
        bind_limit: u16,
    ) bool {
        assert(root != invalid and root_env < self.env.cells.items.len);
        const Frame = struct { node: NodeId, env: u32 };
        var stk: [32]Frame = undefined;
        var sp: usize = 1;
        stk[0] = .{ .node = root, .env = root_env };
        var steps: u32 = 0;
        while (sp > 0 and steps < 48) : (steps += 1) {
            sp -= 1;
            const fr = stk[sp];
            switch (self.env.node(fr.node)) {
                .bool_lit, .int_lit, .str_lit => {},
                .ident => |id| {
                    var dn: NodeId = invalid;
                    var de: u32 = 0;
                    if (!self.is_error_free_ident(id, fr.env, forbid, bind_limit, &dn, &de)) {
                        return false;
                    }
                    if (dn != invalid) {
                        if (sp >= stk.len) return false;
                        stk[sp] = .{ .node = dn, .env = de };
                        sp += 1;
                    }
                },
                .op => |o| {
                    if (o.kind != .prime and o.kind != .tuple) return false;
                    const args = self.env.node_ids(o.args);
                    if (sp + args.len > stk.len) return false;
                    for (args) |a| {
                        stk[sp] = .{ .node = a, .env = fr.env };
                        sp += 1;
                    }
                },
                else => return false,
            }
        }
        return sp == 0;
    }

    fn find_one_point_eq(
        self: *const Compiler,
        root: NodeId,
        root_env: u32,
        bname: StrId,
        bind_limit: u16,
    ) ?struct { node: NodeId, env: u32, bl: u16 } {
        assert(root != invalid and bname != invalid);
        assert(root_env < self.env.cells.items.len);
        var cur = root;
        var cur_env = root_env;
        var cur_name = bname;
        var cur_bl = bind_limit;
        var hops: u8 = 0;
        while (hops < 3) : (hops += 1) {
            switch (self.env.node(cur)) {
                .label => |lb| cur = lb.body,
                .let_in => |l| if (l.insts.len == 0) {
                    cur = l.body;
                } else break,
                .apply => |ap| {
                    const mapped = self.peel_def_with_param(ap, cur_env, cur_name) orelse break;
                    cur = mapped.body;
                    cur_env = mapped.body_env;
                    cur_name = mapped.param;
                    cur_bl = 0;
                },
                else => break,
            }
        }
        const ce = self.env.node(cur);
        const cargs: []const NodeId = if (ce == .op and
            (ce.op.kind == .conj_list or ce.op.kind == .and_op))
            self.env.node_ids(ce.op.args)
        else
            &.{cur};
        const forbid = [_]StrId{cur_name};
        for (cargs) |ca| {
            const e = self.env.node(ca);
            if (e != .op or e.op.kind != .eq) continue;
            const ea = self.env.node_ids(e.op.args);
            if (ea.len != 2) continue;
            const rhs: NodeId = if (is_plain_ident(self.env, ea[0], cur_name))
                ea[1]
            else if (is_plain_ident(self.env, ea[1], cur_name))
                ea[0]
            else
                continue;
            if (self.is_error_free_val_expr(rhs, cur_env, &forbid, cur_bl)) {
                return .{ .node = rhs, .env = cur_env, .bl = cur_bl };
            }
        }
        return null;
    }

    fn try_compile_quant_one_point(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.primed or bounds.len != 1 or bounds[0].is_tuple or
            bounds[0].names.len != 1 or bounds[0].set_node == invalid) return false;
        const bname = self.env.str_ids(bounds[0].names)[0];
        const guard_root: NodeId = if (is_forall) blk: {
            const be = self.env.node(body);
            if (be != .op or be.op.kind != .imp) return false;
            break :blk self.env.node_ids(be.op.args)[0];
        } else body;
        const eq_hit = self.find_one_point_eq(guard_root, t.env, bname, t.bind_limit) orelse
            return false;
        const ci: u32 = @intCast(self.op_ctxs.items.len);
        try self.op_ctxs.append(self.gpa, .{
            .is_forall = is_forall,
            .bound_name = bname,
            .set_node = bounds[0].set_node,
            .eq_node = eq_hit.node,
            .eq_env = eq_hit.env,
            .eq_bind = eq_hit.bl,
            .body_node = body,
            .body_env = t.env,
            .bind_limit = t.bind_limit,
        });
        self.tasks.items[ti] = .{
            .kind = .quant_one_point,
            .node = t.node,
            .env = t.env,
            .aux1 = ci,
            .bind_limit = t.bind_limit,
        };
        return true;
    }

    fn step_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.op_ctxs.items.len);
        const ctx = &self.op_ctxs.items[ci];
        switch (t.step) {
            0 => {
                ctx.saved_local = self.next_local;
                ctx.set_slot = self.alloc_locals(2) orelse return;
                ctx.val_slot = ctx.set_slot + 1;
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ctx.set_node,
                    .env = ctx.body_env,
                    .bind_limit = ctx.bind_limit,
                });
            },
            1 => {
                _ = try self.emit(.{ .op = .check_set, .flags = 0 }, t.node);
                _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.node);
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ctx.eq_node,
                    .env = ctx.eq_env,
                    .bind_limit = ctx.eq_bind,
                });
            },
            2 => {
                _ = try self.emit(.{ .op = .dup }, t.node);
                _ = try self.emit(.{ .op = .store_local, .a = ctx.val_slot }, t.node);
                _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.node);
                _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
                const skip_op: Op = if (ctx.is_forall) .imp_check else .jmp_false_keep;
                ctx.skip_pc = try self.emit(.{ .op = skip_op }, t.node);
                ctx.bind_base = @intCast(self.binds.items.len);
                const head = (try self.push_bind(.{
                    .name = ctx.bound_name,
                    .kind = .slot,
                    .prev = ctx.bind_limit,
                    .slot = ctx.val_slot,
                })) orelse return;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .expr,
                    .node = ctx.body_node,
                    .env = ctx.body_env,
                    .bind_limit = head,
                });
            },
            else => {
                self.binds.shrinkRetainingCapacity(ctx.bind_base);
                _ = try self.emit(.{ .op = .to_bool }, t.node);
                self.code.items[ctx.skip_pc].a = self.rel_pc();
                self.release_locals(ctx.saved_local);
                assert(ci + 1 == self.op_ctxs.items.len);
                _ = self.op_ctxs.pop();
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_quant(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        bounds_r: ast.RangeSlice,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        if (t.step == 0) {
            if (t.kind != .enabled_guard) {
                if (try self.try_compile_quant_hoisted_guard(ti, is_forall, bounds, body)) return;
                if (try self.try_compile_quant_one_point(ti, is_forall, bounds, body)) return;
                if (try self.try_compile_quant_filter(ti, is_forall, bounds, body)) return;
                if (try self.try_unroll_bitset_quant(ti, is_forall, false, bounds, body)) return;
                if (try self.try_unroll_const_dep_quant(ti, is_forall, false, bounds, body)) return;
            }
            const prep = (try self.prepare_flat_bounds(bounds)) orelse return;
            self.tasks.items[ti].slot = prep.saved_local;
            self.tasks.items[ti].aux1 = prep.fbase;
            self.tasks.items[ti].aux2 = prep.fcount;
            self.tasks.items[ti].aux3 = prep.set_slots_base;
            self.tasks.items[ti].step = 1;
            const dom0 = self.unwrap_domain_arg(bounds[0].set_node);
            try self.push_task(.{
                .kind = .expr,
                .node = dom0 orelse bounds[0].set_node,
                .env = t.env,
                .primed = t.primed,
                .lazy = dom0 != null,
                .enum_const_set = dom0 == null,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.step <= bounds.len) {
            const direct = bounds.len == 1 and t.aux2 == 1;
            if (!direct) {
                const is_dom = self.unwrap_domain_arg(bounds[t.step - 1].set_node) != null;
                _ = try self.emit(.{ .op = .check_set, .flags = @intFromBool(is_dom) }, t.node);
                const sslot: u16 = @intCast(t.aux3 + t.step - 1);
                _ = try self.emit(.{ .op = .store_local, .a = sslot }, t.node);
                if (t.step < bounds.len) {
                    self.tasks.items[ti].step = t.step + 1;
                    const dom_k = self.unwrap_domain_arg(bounds[t.step].set_node);
                    try self.push_task(.{
                        .kind = .expr,
                        .node = dom_k orelse bounds[t.step].set_node,
                        .env = t.env,
                        .primed = t.primed,
                        .lazy = dom_k != null,
                        .enum_const_set = dom_k == null,
                        .bind_limit = t.bind_limit,
                    });
                    return;
                }
            }
            return self.compile_quant_body(ti, is_forall, body, direct);
        }
        try self.finish_quant_loops(t, is_forall);
    }

    fn finish_quant_loops(self: *Compiler, t: Task, is_forall: bool) error{OutOfMemory}!void {
        assert(self.tasks.items.len > 0 and t.node != invalid);
        self.binds.shrinkRetainingCapacity(t.aux3);
        const pbase = t.aux4;
        var k: usize = t.aux2;
        while (k > 0) {
            k -= 1;
            const init_pc = self.patches.items[pbase + 2 * k];
            const body_rel: u16 = @intCast(self.patches.items[pbase + 2 * k + 1]);
            const next_pc = try self.emit(.{
                .op = .quant_next,
                .flags = @intFromBool(is_forall),
                .b = body_rel,
            }, t.node);
            const end_rel = self.rel_pc();
            self.code.items[init_pc].b = end_rel;
            self.code.items[next_pc].a = end_rel;
        }
        self.patches.shrinkRetainingCapacity(pbase);
        self.flat_bounds.shrinkRetainingCapacity(t.aux1);
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }

    fn has_bitset_var(self: *const Compiler) bool {
        assert(self.var_subset_univ.len == max_mask_vars);
        const nv = @min(self.env.var_count(), max_mask_vars);
        var i: usize = 0;
        while (i < nv) : (i += 1) {
            if (self.var_subset_univ[i] != none) return true;
        }
        return false;
    }

    fn is_bitset_var_node(self: *const Compiler, node: NodeId, env_id: u32, bind: u16) bool {
        assert(node != invalid and env_id < self.env.cells.items.len);
        const id = switch (self.env.node(node)) {
            .ident => |i| i,
            else => return false,
        };
        if (id.module_alias == invalid and self.lookup_bind(id.name, bind) != null) return false;
        const res = self.env.resolve_ref(id.name, id.module_alias, env_id, &.{}) catch
            return false;
        if (res.kind != .sym or res.sym.kind != .variable) return false;
        const vi = self.env.var_index.get(res.name) orelse return false;
        return vi < max_mask_vars and self.var_subset_univ[vi] != none;
    }

    fn resolve_small_const_set(
        self: *Compiler,
        set_node: NodeId,
        env_id: u32,
        bind: u16,
        max_elems: u16,
    ) error{OutOfMemory}!?ValueId {
        assert(set_node != invalid and max_elems > 0 and max_elems <= 32);
        switch (self.env.node(set_node)) {
            .ident => |id| {
                if (id.module_alias == invalid) {
                    if (self.lookup_bind(id.name, bind)) |lb| {
                        if (lb.kind != .const_val) return null;
                        const pool = &self.env.pool;
                        if (!pool.is_set(lb.val) or !pool.enumerable(lb.val)) return null;
                        if ((bounded_set_upper(pool, lb.val, max_elems) orelse return null) == 0) {
                            return null;
                        }
                        const en = pool.elems(lb.val) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.EvalFailed => {
                                pool.err_msg.clearRetainingCapacity();
                                return null;
                            },
                        };
                        const cnt = pool.elem_count(en);
                        if (cnt == 0 or cnt > max_elems) return null;
                        return pool.promote(en) catch |err| switch (err) {
                            error.OutOfMemory => return error.OutOfMemory,
                            error.EvalFailed => {
                                pool.err_msg.clearRetainingCapacity();
                                return null;
                            },
                        };
                    }
                }
            },
            else => {},
        }
        return self.eval_promoted_const_set(set_node, env_id, max_elems);
    }

    fn let_has_bitset_filter(
        self: *const Compiler,
        defs_r: ast.RangeSlice,
        env_id: u32,
        bind: u16,
    ) bool {
        assert(env_id < self.env.cells.items.len);
        assert(self.var_subset_univ.len == max_mask_vars);
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.body == invalid or self.env.node(d.body) != .set_filter) continue;
            const sf = self.env.node(d.body).set_filter;
            if (sf.bound.set_node != invalid and
                self.is_bitset_var_node(sf.bound.set_node, env_id, bind))
            {
                return true;
            }
        }
        return false;
    }

    fn is_bitset_unroll_body(
        self: *const Compiler,
        root: NodeId,
        root_env: u32,
        root_bind: u16,
        allow_filter: bool,
    ) bool {
        assert(root != invalid and root_env < self.env.cells.items.len);
        const Item = struct { node: NodeId, env: u32, bind: u16, depth: u8 };
        var work: [16]Item = undefined;
        var sp: usize = 1;
        work[0] = .{ .node = root, .env = root_env, .bind = root_bind, .depth = 0 };
        var steps: u32 = 0;
        while (sp > 0 and steps < 32) : (steps += 1) {
            sp -= 1;
            const c = work[sp];
            switch (self.env.node(c.node)) {
                .label => |lb| if (sp < work.len) {
                    work[sp] = .{ .node = lb.body, .env = c.env, .bind = c.bind, .depth = c.depth };
                    sp += 1;
                },
                .quant => |q| if (sp < work.len) {
                    work[sp] = .{ .node = q.body, .env = c.env, .bind = c.bind, .depth = c.depth };
                    sp += 1;
                },
                .let_in => |l| {
                    if (allow_filter and self.let_has_bitset_filter(l.defs, c.env, c.bind)) {
                        return true;
                    }
                },
                .op => |o| {
                    const args = self.env.node_ids(o.args);
                    if ((o.kind == .in_set or o.kind == .not_in_set) and args.len == 2 and
                        self.is_bitset_var_node(args[1], c.env, c.bind)) return true;
                    if (o.kind == .and_op or o.kind == .or_op or o.kind == .not_op) {
                        for (args) |a| if (sp < work.len) {
                            work[sp] = .{
                                .node = a,
                                .env = c.env,
                                .bind = c.bind,
                                .depth = c.depth,
                            };
                            sp += 1;
                        };
                    }
                },
                .apply => |a| if (c.depth < 4 and a.module_alias == invalid) {
                    if (self.lookup_bind(a.op_name, c.bind)) |lb| {
                        if (lb.kind == .let_def and sp < work.len) {
                            work[sp] = .{
                                .node = lb.node,
                                .env = lb.env,
                                .bind = lb.bind_base,
                                .depth = c.depth + 1,
                            };
                            sp += 1;
                        }
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn try_unroll_const_dep_quant(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        is_action: bool,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.primed or self.unroll_ctxs.items.len >= 4) return false;
        if (self.code.items.len - self.unit_code_start > 1500) return false;
        if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].names.len != 1 or
            bounds[0].set_node == invalid) return false;
        const iq = switch (self.env.node(body)) {
            .quant => |q| q,
            else => return false,
        };
        if (iq.is_forall != is_forall) return false;
        const ibs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, iq.bounds);
        if (ibs.len != 1 or ibs[0].set_node == invalid) return false;
        const bname = self.env.str_ids(bounds[0].names)[0];
        if (!self.expr_refs_any_name(ibs[0].set_node, t.env, &.{bname})) return false;
        const dmi = MaskAnalyzer.analyze_with_bounds(
            self.env,
            ibs[0].set_node,
            t.env,
            false,
            &.{bname},
        );
        if (!dmi.parallel_safe or !dmi.closed or !dmi.pure_total or
            dmi.read_cur != 0 or dmi.read_nxt != 0) return false;
        const s = (try self.resolve_small_const_set(
            bounds[0].set_node,
            t.env,
            t.bind_limit,
            6,
        )) orelse return false;
        assert(s != none);
        const slen: u16 = @intCast(self.env.pool.elem_count(s));
        if (slen == 0 or slen > 6) return false;
        const ci: u32 = @intCast(self.unroll_ctxs.items.len);
        try self.unroll_ctxs.append(self.gpa, .{
            .is_forall = is_forall,
            .is_action = is_action,
            .n_vars = 1,
            .names = .{ bname, invalid },
            .sets = .{ s, none },
            .lens = .{ slen, 1 },
            .total = slen,
            .body = body,
            .env = t.env,
            .bind_limit = t.bind_limit,
            .patch_base = @intCast(self.patches.items.len),
        });
        _ = self.tasks.pop();
        try self.push_task(.{
            .kind = .unroll_quant,
            .node = t.node,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
            .aux1 = ci,
        });
        return true;
    }

    fn try_unroll_bitset_quant(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        is_action: bool,
        bounds: []const ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.primed or !self.has_bitset_var()) return false;
        if (self.unroll_ctxs.items.len >= 4) return false;
        if (self.code.items.len - self.unit_code_start > 1500) return false;
        if (bounds.len == 0 or bounds.len > 2) return false;
        var names: [2]StrId = .{ invalid, invalid };
        var sets: [2]ValueId = .{ none, none };
        var lens: [2]u16 = .{ 1, 1 };
        var n_vars: u8 = 0;
        const max_total: u16 = if (is_action) 8 else 12;
        var total: u32 = 1;
        for (bounds) |b| {
            if (b.is_tuple or b.set_node == invalid or b.names.len == 0) return false;
            const bnames = self.env.str_ids(b.names);
            if (n_vars + bnames.len > (if (is_action) @as(usize, 1) else 2)) return false;
            const s = (try self.resolve_small_const_set(b.set_node, t.env, t.bind_limit, 8)) orelse
                return false;
            const slen: u16 = @intCast(self.env.pool.elem_count(s));
            for (bnames) |nm| {
                names[n_vars] = nm;
                sets[n_vars] = s;
                lens[n_vars] = slen;
                n_vars += 1;
                total *= slen;
                if (total > max_total) return false;
            }
        }
        if (n_vars == 0 or !self.is_bitset_unroll_body(body, t.env, t.bind_limit, is_action)) {
            return false;
        }
        const ci: u32 = @intCast(self.unroll_ctxs.items.len);
        try self.unroll_ctxs.append(self.gpa, .{
            .is_forall = is_forall,
            .is_action = is_action,
            .n_vars = n_vars,
            .names = names,
            .sets = sets,
            .lens = lens,
            .total = @intCast(total),
            .body = body,
            .env = t.env,
            .bind_limit = t.bind_limit,
            .patch_base = @intCast(self.patches.items.len),
        });
        _ = self.tasks.pop();
        try self.push_task(.{
            .kind = .unroll_quant,
            .node = t.node,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
            .aux1 = ci,
        });
        return true;
    }

    fn step_unroll_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci = t.aux1;
        assert(ci < self.unroll_ctxs.items.len);
        const ctx = self.unroll_ctxs.items[ci];
        if (ctx.idx >= ctx.total) {
            if (!ctx.is_action) _ = try self.emit(.{ .op = .to_bool }, t.node);
            const end_rel = self.rel_pc();
            for (self.patches.items[ctx.patch_base..]) |jpc| self.code.items[jpc].a = end_rel;
            self.patches.shrinkRetainingCapacity(ctx.patch_base);
            assert(ci + 1 == self.unroll_ctxs.items.len);
            _ = self.unroll_ctxs.pop();
            _ = self.tasks.pop();
            return;
        }
        if (ctx.is_action) {
            if (ctx.idx > 0) {
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                try self.patches.append(self.gpa, jend);
                self.code.items[ctx.choice_pc].a = self.rel_pc();
            }
            if (ctx.idx + 1 < ctx.total) {
                const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
                self.unroll_ctxs.items[ci].choice_pc = cpc;
            }
        } else if (ctx.idx > 0) {
            const jop: Op = if (ctx.is_forall) .jmp_false_keep else .jmp_true_keep;
            const jpc = try self.emit(.{ .op = jop }, t.node);
            try self.patches.append(self.gpa, jpc);
        }
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = ctx.bind_limit;
        const idx0: u32 = if (ctx.n_vars == 1) ctx.idx else ctx.idx / ctx.lens[1];
        head = (try self.push_bind(.{
            .name = ctx.names[0],
            .kind = .const_val,
            .prev = head,
            .val = self.env.pool.elem_at(ctx.sets[0], idx0),
        })) orelse return;
        if (ctx.n_vars == 2) {
            const idx1: u32 = ctx.idx % ctx.lens[1];
            head = (try self.push_bind(.{
                .name = ctx.names[1],
                .kind = .const_val,
                .prev = head,
                .val = self.env.pool.elem_at(ctx.sets[1], idx1),
            })) orelse return;
        }
        self.unroll_ctxs.items[ci].idx = ctx.idx + 1;
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = if (ctx.is_action) .action else .expr,
            .node = ctx.body,
            .env = ctx.env,
            .primed = false,
            .bind_limit = head,
        });
    }

    fn compile_quant_body(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        body: NodeId,
        direct: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(body != invalid);
        const t = self.tasks.items[ti];
        const pbase: u32 = @intCast(self.patches.items.len);
        const fbs = self.flat_bounds.items[t.aux1..][0..t.aux2];
        for (fbs) |fb| {
            if (!direct) _ = try self.emit(.{ .op = .load_local, .a = fb.set_slot }, t.node);
            const dflag: u8 = if (fb.is_domain) domain_loop_flag else 0;
            const init_pc = try self.emit(.{
                .op = .quant_init,
                .flags = (fb.arity << 1) | @intFromBool(is_forall) | dflag,
                .a = fb.val_slot,
            }, t.node);
            try self.patches.append(self.gpa, init_pc);
            try self.patches.append(self.gpa, self.rel_pc());
        }
        const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
        self.tasks.items[ti].aux3 = br.base;
        self.tasks.items[ti].aux4 = pbase;
        self.tasks.items[ti].step = t.step + 1;
        try self.push_task(.{
            .kind = if (t.kind == .enabled_guard) .enabled_guard else .expr,
            .node = body,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = br.head,
        });
    }

    fn match_choose_extrema(self: *const Compiler, b: ast.Bound, body0: NodeId) ?bool {
        assert(body0 != invalid and self.env.frozen);
        if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return null;
        const x_name = self.env.str_ids(b.names)[0];
        var body = body0;
        while (self.env.node(body) == .label) body = self.env.node(body).label.body;
        const q = switch (self.env.node(body)) {
            .quant => |qn| qn,
            else => return null,
        };
        if (!q.is_forall or q.bounds.len != 1) return null;
        const qb = AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)[0];
        if (qb.is_tuple or qb.names.len != 1 or qb.set_node == invalid) return null;
        const y_name = self.env.str_ids(qb.names)[0];
        if (y_name == x_name) return null;
        if (b.set_node != qb.set_node) {
            const s1 = self.env.node(b.set_node);
            const s2 = self.env.node(qb.set_node);
            if (s1 != .ident or s2 != .ident) return null;
            if (s1.ident.name != s2.ident.name or s1.ident.module_alias != s2.ident.module_alias) {
                return null;
            }
        }
        var cmp_n = q.body;
        while (self.env.node(cmp_n) == .label) cmp_n = self.env.node(cmp_n).label.body;
        const o = switch (self.env.node(cmp_n)) {
            .op => |op| op,
            else => return null,
        };
        if (o.args.len != 2) return null;
        const a = self.env.node_ids(o.args);
        if (is_plain_ident(self.env, a[0], x_name) and is_plain_ident(self.env, a[1], y_name)) {
            if (o.kind == .ge) return true;
            if (o.kind == .le) return false;
        } else if (is_plain_ident(self.env, a[0], y_name) and
            is_plain_ident(self.env, a[1], x_name))
        {
            if (o.kind == .le) return true;
            if (o.kind == .ge) return false;
        }
        return null;
    }

    fn try_compile_choose_extrema(
        self: *Compiler,
        ti: usize,
        b: ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const want_max = self.match_choose_extrema(b, body) orelse return false;
        const t = self.tasks.items[ti];
        const dom_e = self.unwrap_domain_arg_env(b.set_node, t.env, t.bind_limit);
        const fl: u8 = @as(u8, @intFromBool(want_max)) |
            (if (dom_e != null) domain_loop_flag else 0);
        self.tasks.items[ti].aux1 = fl;
        self.tasks.items[ti].step = 9;
        try self.push_task(.{
            .kind = .expr,
            .node = if (dom_e) |d| d.node else b.set_node,
            .env = if (dom_e) |d| d.env else t.env,
            .primed = t.primed,
            .lazy = dom_e != null,
            .bind_limit = if (dom_e) |d| d.bl else t.bind_limit,
        });
        return true;
    }

    fn compile_choose(
        self: *Compiler,
        ti: usize,
        b: ast.Bound,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(body != invalid);
        const t = self.tasks.items[ti];
        if (b.set_node == invalid or b.names.len == 0 or
            (b.is_tuple and b.names.len > 16) or (!b.is_tuple and b.names.len != 1))
        {
            self.aborted = true;
            return;
        }
        if (t.step == 9) {
            _ = self.tasks.pop();
            const fl: u8 = 0x40 | @as(u8, @intCast(t.aux1));
            _ = try self.emit(.{ .op = .choose_init, .flags = fl }, t.node);
            return;
        }
        const arity: u8 = if (b.is_tuple) @intCast(b.names.len) else 0;
        if (t.step == 0) {
            if (try self.try_compile_choose_extrema(ti, b, body)) return;
            const saved = self.next_local;
            const vslot = self.alloc_locals(1 + arity) orelse return;
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vslot;
            self.tasks.items[ti].step = 1;
            const dom_arg = self.unwrap_domain_arg(b.set_node);
            try self.push_task(.{
                .kind = .expr,
                .node = dom_arg orelse b.set_node,
                .env = t.env,
                .primed = t.primed,
                .lazy = dom_arg != null,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const vslot: u16 = @intCast(t.aux1);
        if (t.step == 1) {
            const dflag: u8 = if (self.unwrap_domain_arg(b.set_node) != null)
                domain_loop_flag
            else
                0;
            _ = try self.emit(.{ .op = .choose_init, .flags = arity | dflag, .a = vslot }, t.node);
            self.tasks.items[ti].aux2 = self.rel_pc();
            const br = (try self.bind_single_bound(b, vslot, arity, t.bind_limit)) orelse return;
            self.tasks.items[ti].aux3 = br.base;
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = body,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = br.head,
            });
            return;
        }
        self.binds.shrinkRetainingCapacity(t.aux3);
        const npc = try self.emit(.{
            .op = .choose_next,
            .b = @intCast(t.aux2),
            .c = vslot,
        }, t.node);
        self.code.items[npc].a = self.rel_pc();
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }

    fn bind_single_bound(
        self: *Compiler,
        b: ast.Bound,
        vslot: u16,
        arity: u8,
        parent_head: u16,
    ) error{OutOfMemory}!?BindRange {
        assert(b.names.len > 0);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = parent_head;
        const nms = self.env.str_ids(b.names);
        if (arity > 0) {
            var k: u16 = 0;
            while (k < arity) : (k += 1) {
                head = (try self.push_bind(.{
                    .name = nms[k],
                    .kind = .slot,
                    .prev = head,
                    .slot = vslot + 1 + k,
                })) orelse return null;
            }
        } else {
            head = (try self.push_bind(.{
                .name = nms[0],
                .kind = .slot,
                .prev = head,
                .slot = vslot,
            })) orelse return null;
        }
        assert(self.binds.items.len > bbase);
        return .{ .base = bbase, .head = head };
    }

    fn try_compile_set_filter_pair(
        self: *Compiler,
        ti: usize,
        b: ast.Bound,
        pred: NodeId,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and pred != invalid);
        assert(!b.is_tuple and b.names.len == 1);
        const t = self.tasks.items[ti];
        const elem_name = self.env.str_ids(b.names)[0];
        var has_exists = false;
        var pm_opt = self.match_pair_in_edge_set(pred, elem_name);
        if (pm_opt == null) {
            pm_opt = self.match_exists_pair_in_edge_set(pred, elem_name);
            if (pm_opt != null) has_exists = true;
        }
        const pm = pm_opt orelse return false;
        const ci: u32 = @intCast(self.sfp_ctxs.items.len);
        try self.sfp_ctxs.append(self.gpa, .{
            .has_exists = has_exists,
            .vset_node = b.set_node,
            .key_or_s_node = pm.key_node,
            .edge_node = pm.edge_node,
            .env = t.env,
            .bind_limit = t.bind_limit,
            .primed = t.primed,
        });
        _ = self.tasks.pop();
        try self.push_task(.{
            .kind = .set_filter_pair,
            .node = t.node,
            .primed = t.primed,
            .aux1 = ci,
        });
        return true;
    }

    fn step_set_filter_pair(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ci: usize = t.aux1;
        assert(ci < self.sfp_ctxs.items.len);
        const ctx = self.sfp_ctxs.items[ci];
        if (t.step == 0) {
            const saved = self.next_local;
            const base = self.alloc_locals(if (ctx.has_exists) 4 else 2) orelse return;
            self.sfp_ctxs.items[ci].saved_local = saved;
            self.sfp_ctxs.items[ci].vset_slot = base;
            self.sfp_ctxs.items[ci].c_slot = base + 1;
            if (ctx.has_exists) {
                self.sfp_ctxs.items[ci].eset_slot = base + 2;
                self.sfp_ctxs.items[ci].v_slot = base + 3;
            }
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.vset_node,
                .env = ctx.env,
                .primed = ctx.primed,
                .lazy = true,
                .bind_limit = ctx.bind_limit,
            });
            return;
        }
        if (t.step == 1) {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.vset_slot }, t.node);
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.edge_node,
                .env = ctx.env,
                .primed = ctx.primed,
                .lazy = true,
                .bind_limit = ctx.bind_limit,
            });
            if (!ctx.has_exists) {
                try self.push_task(.{
                    .kind = .expr,
                    .node = ctx.key_or_s_node,
                    .env = ctx.env,
                    .primed = ctx.primed,
                    .bind_limit = ctx.bind_limit,
                });
            }
            return;
        }
        if (t.step == 2 and ctx.has_exists) {
            _ = try self.emit(.{ .op = .check_set }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.eset_slot }, t.node);
            self.tasks.items[ti].step = 3;
            try self.push_task(.{
                .kind = .expr,
                .node = ctx.key_or_s_node,
                .env = ctx.env,
                .primed = ctx.primed,
                .bind_limit = ctx.bind_limit,
            });
            return;
        }
        try self.finish_set_filter_pair(ci, t.node);
        self.release_locals(ctx.saved_local);
        assert(ci + 1 == self.sfp_ctxs.items.len);
        _ = self.sfp_ctxs.pop();
        _ = self.tasks.pop();
    }

    fn finish_set_filter_pair(self: *Compiler, ci: usize, span: NodeId) error{OutOfMemory}!void {
        assert(ci < self.sfp_ctxs.items.len and span != invalid);
        const ctx = self.sfp_ctxs.items[ci];
        _ = try self.emit(.{ .op = .check_set }, span);
        _ = try self.emit(.{ .op = .build_begin, .flags = @intFromBool(ctx.has_exists) }, span);
        if (!ctx.has_exists) {
            const ipc = try self.emit(.{ .op = .pair_iter_push, .a = ctx.c_slot }, span);
            const body_rel = self.rel_pc();
            _ = try self.emit(.{ .op = .load_local, .a = ctx.c_slot }, span);
            _ = try self.emit(.{ .op = .load_local, .a = ctx.vset_slot }, span);
            _ = try self.emit(.{ .op = .in_set, .a = 2 }, span);
            _ = try self.emit(.{ .op = .build_push_filter, .a = ctx.c_slot }, span);
            _ = try self.emit(.{ .op = .iter_next, .a = body_rel }, span);
            self.code.items[ipc].b = self.rel_pc();
            _ = try self.emit(.{ .op = .build_end }, span);
            return;
        }
        const outer_ipc = try self.emit(.{ .op = .iter_push, .a = ctx.v_slot }, span);
        const outer_body = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = ctx.v_slot }, span);
        _ = try self.emit(.{ .op = .load_local, .a = ctx.eset_slot }, span);
        const inner_ipc = try self.emit(.{ .op = .pair_iter_push, .a = ctx.c_slot }, span);
        const inner_body = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = ctx.c_slot }, span);
        _ = try self.emit(.{ .op = .load_local, .a = ctx.vset_slot }, span);
        _ = try self.emit(.{ .op = .in_set, .a = 2 }, span);
        _ = try self.emit(.{ .op = .build_push_filter, .a = ctx.c_slot }, span);
        _ = try self.emit(.{ .op = .iter_next, .a = inner_body }, span);
        self.code.items[inner_ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .iter_next, .a = outer_body }, span);
        self.code.items[outer_ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .build_end }, span);
    }

    fn compile_set_filter(
        self: *Compiler,
        ti: usize,
        b: ast.Bound,
        pred: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(pred != invalid);
        const t = self.tasks.items[ti];
        if (t.lazy or b.set_node == invalid or b.names.len == 0 or
            (b.is_tuple and b.names.len > 16) or (!b.is_tuple and b.names.len != 1))
        {
            self.aborted = true;
            return;
        }
        const arity: u8 = if (b.is_tuple) @intCast(b.names.len) else 0;
        if (t.step == 0) {
            if (arity == 0 and try self.try_compile_set_filter_pair(ti, b, pred)) return;
            const saved = self.next_local;
            const vslot = self.alloc_locals(1 + arity) orelse return;
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vslot;
            self.tasks.items[ti].step = 1;
            const dom_arg = self.unwrap_domain_arg(b.set_node);
            try self.push_task(.{
                .kind = .expr,
                .node = dom_arg orelse b.set_node,
                .env = t.env,
                .primed = t.primed,
                .lazy = dom_arg != null,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const vslot: u16 = @intCast(t.aux1);
        if (t.step == 1) {
            const is_dom = self.unwrap_domain_arg(b.set_node) != null;
            if (!is_dom) _ = try self.emit(.{ .op = .check_set }, t.node);
            _ = try self.emit(.{ .op = .build_begin, .flags = 0 }, t.node);
            const dflag: u8 = if (is_dom) domain_loop_flag else 0;
            const ipc = try self.emit(.{
                .op = .iter_push,
                .flags = arity | dflag,
                .a = vslot,
            }, t.node);
            self.tasks.items[ti].aux2 = ipc;
            self.tasks.items[ti].aux4 = self.rel_pc();
            const br = (try self.bind_single_bound(b, vslot, arity, t.bind_limit)) orelse return;
            self.tasks.items[ti].aux3 = br.base;
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = pred,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = br.head,
            });
            return;
        }
        self.binds.shrinkRetainingCapacity(t.aux3);
        _ = try self.emit(.{ .op = .build_push_filter, .a = vslot }, t.node);
        _ = try self.emit(.{ .op = .iter_next, .a = @intCast(t.aux4) }, t.node);
        self.code.items[t.aux2].b = self.rel_pc();
        _ = try self.emit(.{ .op = .build_end }, t.node);
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }

    fn compile_build_comp(
        self: *Compiler,
        ti: usize,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        is_fcn: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        if (t.step == 0) {
            if (try self.try_unroll_bitset_quant(ti, false, true, bounds, body)) return;
            const prep = (try self.prepare_flat_bounds(bounds)) orelse return;
            self.tasks.items[ti].slot = prep.saved_local;
            self.tasks.items[ti].aux1 = prep.fbase;
            self.tasks.items[ti].aux2 = prep.fcount;
            self.tasks.items[ti].aux3 = prep.set_slots_base;
            self.tasks.items[ti].step = 1;
            const dom0 = self.unwrap_domain_arg(bounds[0].set_node);
            try self.push_task(.{
                .kind = .expr,
                .node = dom0 orelse bounds[0].set_node,
                .env = t.env,
                .primed = t.primed,
                .lazy = dom0 != null,
                .enum_const_set = dom0 == null,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.step <= bounds.len) {
            const is_dom = self.unwrap_domain_arg(bounds[t.step - 1].set_node) != null;
            _ = try self.emit(.{ .op = .check_set, .flags = @intFromBool(is_dom) }, t.node);
            _ = try self.emit(.{
                .op = .store_local,
                .a = @intCast(t.aux3 + t.step - 1),
            }, t.node);
            if (t.step < bounds.len) {
                self.tasks.items[ti].step = t.step + 1;
                const dom_k = self.unwrap_domain_arg(bounds[t.step].set_node);
                try self.push_task(.{
                    .kind = .expr,
                    .node = dom_k orelse bounds[t.step].set_node,
                    .env = t.env,
                    .primed = t.primed,
                    .lazy = dom_k != null,
                    .bind_limit = t.bind_limit,
                });
                return;
            }
            try self.compile_build_comp_body(ti, body, is_fcn);
            return;
        }
        self.binds.shrinkRetainingCapacity(t.aux3);
        _ = try self.emit(.{ .op = if (is_fcn) .build_push_kv else .build_push_val }, t.node);
        const pbase = t.aux4;
        var k: usize = t.aux2;
        while (k > 0) {
            k -= 1;
            const ipc = self.patches.items[pbase + 2 * k];
            const body_rel: u16 = @intCast(self.patches.items[pbase + 2 * k + 1]);
            _ = try self.emit(.{ .op = .iter_next, .a = body_rel }, t.node);
            self.code.items[ipc].b = self.rel_pc();
        }
        _ = try self.emit(.{ .op = .build_end }, t.node);
        self.patches.shrinkRetainingCapacity(pbase);
        self.flat_bounds.shrinkRetainingCapacity(t.aux1);
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }

    fn compile_build_comp_body(
        self: *Compiler,
        ti: usize,
        body: NodeId,
        is_fcn: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(body != invalid);
        const t = self.tasks.items[ti];
        _ = try self.emit(.{ .op = .build_begin, .flags = if (is_fcn) 2 else 1 }, t.node);
        const pbase: u32 = @intCast(self.patches.items.len);
        const fbs = self.flat_bounds.items[t.aux1..][0..t.aux2];
        for (fbs) |fb| {
            _ = try self.emit(.{ .op = .load_local, .a = fb.set_slot }, t.node);
            const dflag: u8 = if (fb.is_domain) domain_loop_flag else 0;
            const ipc = try self.emit(.{
                .op = .iter_push,
                .flags = fb.arity | dflag,
                .a = fb.val_slot,
            }, t.node);
            try self.patches.append(self.gpa, ipc);
            try self.patches.append(self.gpa, self.rel_pc());
        }
        if (is_fcn) {
            for (fbs) |fb| _ = try self.emit(.{ .op = .load_local, .a = fb.val_slot }, t.node);
            if (fbs.len > 1) {
                _ = try self.emit(.{ .op = .mk_tuple, .a = @intCast(fbs.len) }, t.node);
            }
        }
        const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
        self.tasks.items[ti].aux3 = br.base;
        self.tasks.items[ti].aux4 = pbase;
        self.tasks.items[ti].step = t.step + 1;
        try self.push_task(.{
            .kind = .expr,
            .node = body,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = br.head,
        });
    }

    fn compile_let(
        self: *Compiler,
        ti: usize,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        is_action: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (insts_r.len > 0 or self.inline_depth >= max_inline_depth) {
            self.aborted = true;
            return;
        }
        if (!is_action and t.kind != .enabled_guard and t.kind != .field_proj) {
            if (match_rec_set_extrema(self.env, defs_r, body)) |ex| {
                return self.compile_rec_set_extrema(ti, ex);
            }
        }
        if (t.kind != .assign_rhs and t.kind != .enabled_guard and t.kind != .field_proj) {
            if (try self.try_compile_rec_fcn_let(ti, defs_r, body, is_action)) return;
        }
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head = t.bind_limit;
        for (dids) |did| {
            const d = self.env.def_of(did);
            const prms = self.env.def_params(did);
            if (d.is_recursive or d.body == invalid) {
                self.aborted = true;
                return;
            }
            for (prms) |p| if (p.arity != 0) {
                self.aborted = true;
                return;
            };
            head = (try self.push_bind(.{
                .name = d.name,
                .kind = if (prms.len == 0) .thunk else .let_def,
                .prev = head,
                .node = d.body,
                .env = t.env,
                .bind_base = 0,
                .def_id = did,
            })) orelse return;
        }
        for (self.binds.items[bbase..]) |*b| b.bind_base = head;
        const cbase_opt: ?u16 = if (!t.primed)
            try self.alloc_let_caches(bbase, t.node, true)
        else
            null;
        try self.push_scoped_body(bbase, cbase_opt, body, t.env, head, is_action, t);
    }

    fn push_scoped_body(
        self: *Compiler,
        bbase: u32,
        cbase_opt: ?u16,
        body: NodeId,
        body_env: u32,
        head: u16,
        is_action: bool,
        t: Task,
    ) error{OutOfMemory}!void {
        assert(bbase <= self.binds.items.len);
        assert(body != invalid);
        const bend: u32 = @intCast(self.binds.items.len);
        const pbase: u32 = @intCast(self.thunk_patches.items.len);
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        if (cbase_opt) |cbase| {
            try self.push_task(.{ .kind = .pop_local, .slot = cbase });
            try self.push_task(.{
                .kind = .emit_let_thunks,
                .node = t.node,
                .slot = cbase,
                .aux1 = bbase,
                .aux2 = bend,
                .aux3 = pbase,
                .aux4 = invalid,
            });
        }
        try self.push_task(.{
            .kind = if (t.kind == .assign_rhs)
                .assign_rhs
            else if (t.kind == .enabled_guard)
                .enabled_guard
            else if (t.kind == .field_proj)
                .field_proj
            else if (is_action)
                .action
            else
                .expr,
            .node = body,
            .env = body_env,
            .primed = t.primed,
            .lazy = !is_action and t.lazy,
            .aux4 = if (t.kind == .field_proj) t.aux4 else 0,
            .bind_limit = head,
            .slot = if (t.kind == .assign_rhs) t.slot else 0,
        });
    }

    fn step_emit_let_thunks(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const bbase: usize = t.aux1;
        const bend: usize = t.aux2;
        const pbase: usize = t.aux3;
        assert(bbase <= bend and bend <= self.binds.items.len);
        assert(pbase <= self.thunk_patches.items.len);
        const patches = self.thunk_patches.items[pbase..];
        for (self.binds.items[bbase..bend], bbase..) |b, bi| {
            if (b.cache_slot == invalid_u16 or b.val != none) continue;
            var used = false;
            for (patches) |p| {
                if (p.slot == b.cache_slot) {
                    used = true;
                    break;
                }
            }
            if (!used) continue;
            if (t.step == 0) {
                const jpc = try self.emit(.{ .op = .jmp }, t.node);
                self.tasks.items[ti].aux4 = jpc;
                self.tasks.items[ti].step = 1;
            }
            const next_l = @max(self.next_local, self.max_unit_local);
            if (@as(usize, next_l) + self.top_local_len() > max_unit_locals) {
                self.aborted = true;
                return;
            }
            self.next_local = next_l;
            self.binds.items[bi].val = self.rel_pc();
            try self.push_task(.{
                .kind = .finish_thunk_ret,
                .node = t.node,
                .slot = b.cache_slot,
            });
            try self.push_task(.{
                .kind = .expr,
                .node = b.node,
                .env = b.env,
                .primed = false,
                .lazy = false,
                .bind_limit = b.bind_base,
            });
            return;
        }
        if (t.step == 1) {
            self.code.items[t.aux4].a = self.rel_pc();
            var write_idx: usize = pbase;
            for (self.thunk_patches.items[pbase..]) |p| {
                var matched = false;
                for (self.binds.items[bbase..bend]) |b| {
                    if (b.cache_slot == p.slot) {
                        assert(b.val != none);
                        self.code.items[p.pc].b = @intCast(b.val);
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    self.thunk_patches.items[write_idx] = p;
                    write_idx += 1;
                }
            }
            self.thunk_patches.shrinkRetainingCapacity(write_idx);
        }
        _ = self.tasks.pop();
    }

    fn is_always_eager_let(self: *const Compiler, node: NodeId) bool {
        assert(node != invalid);
        assert(self.env.store.nodes.items.len > 0);
        return switch (self.env.node(node)) {
            .set_filter, .set_map, .choose, .quant => true,
            .op => |o| switch (o.kind) {
                .cup, .cap, .set_diff, .big_union, .seq_cat, .fcn_combine => true,
                else => false,
            },
            else => false,
        };
    }

    fn is_let_cache_worthy(self: *const Compiler, node: NodeId, env: u32, is_let: bool) bool {
        assert(node != invalid);
        assert(env < self.env.cells.items.len);
        return switch (self.env.node(node)) {
            .set_filter, .set_map, .choose, .quant, .let_in, .if_expr, .case_expr => true,
            .fcn_apply => is_let,
            .ident => |id| blk: {
                if (!is_let) break :blk false;
                const res = self.env.resolve_ref(id.name, id.module_alias, env, &.{}) catch
                    break :blk false;
                if (res.kind != .sym or res.sym.kind != .def) break :blk false;
                const d = self.env.def_of(res.sym.id);
                break :blk d.body != invalid and self.env.def_params(res.sym.id).len == 0;
            },
            .apply => |a| blk: {
                const info = stdlib.find(self.env.strings.get(a.op_name)) orelse break :blk true;
                if (is_let) break :blk true;
                break :blk switch (info.id) {
                    .fold_set, .fold_function, .fold_function_on_set, .sort_seq => true,
                    else => false,
                };
            },
            .op => |o| switch (o.kind) {
                .cup, .cap, .set_diff, .big_union, .powerset, .seq_cat, .fcn_combine => true,
                .set_enum => o.args.len >= 2,
                else => false,
            },
            else => false,
        };
    }

    fn alloc_let_caches(
        self: *Compiler,
        bbase: u32,
        span: NodeId,
        is_let: bool,
    ) error{OutOfMemory}!?u16 {
        assert(bbase <= self.binds.items.len);
        assert(span != invalid);
        const slice = self.binds.items[bbase..];
        const n_chk: usize = @min(slice.len, 32);
        var count: u16 = 0;
        for (slice[0..n_chk], 0..) |b, idx| {
            if (b.kind != .thunk or !self.is_let_cache_worthy(b.node, b.env, is_let)) continue;
            if (!self.expr_is_pure_guard(b.node, b.env, b.bind_base)) continue;
            self.binds.items[bbase + idx].cache_slot = 0;
            count += 1;
        }
        if (count == 0) return null;
        if (@as(usize, self.next_local) + count + self.top_local_len() > max_unit_locals) {
            for (self.binds.items[bbase..][0..n_chk]) |*b| b.cache_slot = invalid_u16;
            return null;
        }
        const cbase = self.alloc_locals(count).?;
        var off: u16 = 0;
        for (self.binds.items[bbase..][0..n_chk]) |*b| {
            if (b.cache_slot == invalid_u16) continue;
            b.cache_slot = cbase + off;
            off += 1;
        }
        assert(off == count);
        _ = try self.emit(.{ .op = .clear_locals, .a = cbase, .b = count }, span);
        return cbase;
    }

    fn try_compile_rec_fcn_let(
        self: *Compiler,
        ti: usize,
        defs_r: ast.RangeSlice,
        body: NodeId,
        is_action: bool,
    ) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len and body != invalid);
        const t = self.tasks.items[ti];
        if (t.primed or defs_r.len != 1 or self.rec_defs.items.len >= max_rec_defs) return false;
        const did = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r)[0];
        const d = self.env.def_of(did);
        if (self.env.def_params(did).len != 0 or d.body == invalid) return false;
        const fd = switch (self.env.node(d.body)) {
            .fcn_def => |f| f,
            else => return false,
        };
        if (!fcn_is_self_recursive(self.env, fd) or fd.bounds.len != 1) return false;
        const b = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
        if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return false;
        const caps = self.collect_captured_binds(d.body, t.bind_limit, 3, d.name) orelse {
            return false;
        };
        var pnames: [4]StrId = .{invalid} ** 4;
        for (0..caps.count) |k| pnames[k] = caps.names[k];
        pnames[caps.count] = self.env.str_ids(b.names)[0];
        const rec_idx: u16 = @intCast(self.rec_defs.items.len);
        try self.rec_defs.append(self.gpa, .{
            .kind = .rec_fcn,
            .node = d.body,
            .env = t.env,
            .arity = caps.count + 1,
            .is_recursive = true,
            .rec_fcn_name = d.name,
            .param_names = pnames,
        });
        try self.emit_rec_fcn_let_tasks(t, d.name, rec_idx, caps, body, is_action);
        return true;
    }

    fn emit_rec_fcn_let_tasks(
        self: *Compiler,
        t: Task,
        name: StrId,
        rec_idx: u16,
        caps: CapturedBinds,
        body: NodeId,
        is_action: bool,
    ) error{OutOfMemory}!void {
        assert(name != invalid and body != invalid);
        const saved = self.next_local;
        const cap_base: u16 = if (caps.count > 0)
            (self.alloc_locals(caps.count) orelse return)
        else
            saved;
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .name = name,
            .kind = .rec_fcn,
            .prev = t.bind_limit,
            .def_id = rec_idx,
            .slot = cap_base,
            .aux = caps.count,
        })) orelse return;
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        if (caps.count > 0) try self.push_task(.{ .kind = .pop_local, .slot = saved });
        try self.push_task(.{
            .kind = if (is_action) .action else .expr,
            .node = body,
            .env = t.env,
            .bind_limit = head,
        });
        var k: usize = caps.count;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{
                .kind = .emit_store_local,
                .node = t.node,
                .slot = cap_base + @as(u16, @intCast(k)),
            });
            if (!(try self.push_captured_eval_task(caps.binds[k], t.node))) {
                self.aborted = true;
                return;
            }
        }
    }

    fn compile_rec_set_extrema(
        self: *Compiler,
        ti: usize,
        ex: RecSetExtrema,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            const saved = self.next_local;
            const vbase = self.alloc_locals(2) orelse return;
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vbase;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = ex.base_node,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        const acc_slot: u16 = @intCast(t.aux1);
        const elem_slot: u16 = acc_slot + 1;
        if (t.step == 1) {
            _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .expr,
                .node = ex.set_node,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = try self.emit(.{ .op = .check_set }, t.node);
        const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = elem_slot }, t.node);
        const loop_pc = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = elem_slot }, t.node);
        _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
        _ = try self.emit(.{ .op = ex.cmp_op }, t.node);
        const jskip = try self.emit(.{ .op = .jmp_false }, t.node);
        _ = try self.emit(.{ .op = .load_local, .a = elem_slot }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
        self.code.items[jskip].a = self.rel_pc();
        _ = try self.emit(.{ .op = .iter_next, .a = loop_pc }, t.node);
        self.code.items[ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
        self.release_locals(t.slot);
        _ = self.tasks.pop();
    }
};

// ==================================================================== stack-allocated VM

pub const EvalBoolResult = union(enum) { ok: bool, fallback, eval_failed };
pub const EvalValResult = union(enum) { ok: ValueId, fallback, eval_failed };
pub const ActionResult = enum(u8) { done, fallback, eval_failed };

const domain_loop_flag: u8 = 0x80;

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

const BuildFrame = struct {
    kind: u8,
    buf_base: usize,
    keys_base: usize,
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
    type_cache: ?*const packed_row.LeafRangeCache = null,
    shape_mismatch: bool = false,
    mismatch_var_mask: u64 = 0,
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
        const lvid = packed_row.WorkerLeafBuf.val_of(pctx.leaves, pctx.wbuf, lid);
        const set_vid = pc.type_sets[ts.set_idx];
        const m = packed_row.fast_set_mem(pool, lvid, set_vid) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .eval_failed,
        };
        if (m) |ok| {
            if (!ok) return .violated;
        } else {
            return .fallback;
        }
    }
    return .hold;
}

const CallFrame = struct {
    ret_pc: usize,
    prev_base: usize,
    prev_local_base: u16,
    def_id: u16,
    lp_base: usize,
    ep_base: usize,
    bp_base: usize,
    cp_base: usize,
    tp_base: usize,
    memo_active: bool = false,
    memo_slot: u16 = 0,
    memo_key: value.Fp128 = value.Fp128.zero,
    primed_swap: bool = false,
    prev_cur: []const ValueId = &.{},
    prev_cur_slots: []const packed_row.LeafId = &.{},
};

const RecMemoSlot = struct {
    gen: u64 = 0,
    key_fp: value.Fp128 = value.Fp128.zero,
    def_id: u16 = 0,
    is_perm: bool = false,
    result: ValueId = none,
    local_epoch: u64 = 0,
    local_pool: ?*const ValuePool = null,
    local_result: ValueId = none,
};

const InvMemoSlot = struct {
    gen: u64 = 0,
    key_fp: value.Fp128 = value.Fp128.zero,
    entry: u32 = invalid_pc,
    is_packed: bool = false,
    result: bool = false,
};

pub const VmExec = struct {
    stack: [max_vm_stack]ValueId = undefined,
    locals: [max_vm_locals]ValueId = undefined,
    calls: [max_vm_calls]CallFrame = undefined,
    thunk_ret: [max_vm_thunks]u32 = undefined,
    loops: [max_vm_loops]LoopFrame = undefined,
    builds: [max_vm_loops]BuildFrame = undefined,
    cps: [max_vm_cps]ChoicePoint = undefined,
    nxt_buf: [max_mask_vars]ValueId = .{none} ** max_mask_vars,
    mat_cur: [max_mask_vars]ValueId = undefined,
    nxt_packed: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    except_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    except_nodes: [16]u16 = undefined,
    except_slots: [16]u16 = undefined,
    except_var: u16 = invalid_u16,
    except_packed: bool = false,
    except_direct: bool = false,
    except_leaf_depth: u16 = 0,
    except_leaf_slot: u16 = 0,
    trail: [max_mask_vars]u8 = undefined,
    except_pos: [64]u32 = undefined,
    build_buf: std.ArrayList(ValueId) = .empty,
    build_keys: std.ArrayList(ValueId) = .empty,
    build_gpa: ?std.mem.Allocator = null,
    rec_memo: []RecMemoSlot = &.{},
    rec_memo_pool: ?*ValuePool = null,
    rec_memo_perm: ?*const value.Arena = null,
    rec_memo_model: ?*const CompiledModel = null,
    rec_memo_gen: u64 = 0,
    rec_memo_probes: [max_rec_defs]u16 = .{0} ** max_rec_defs,
    rec_memo_hits: [max_rec_defs]u16 = .{0} ** max_rec_defs,
    inv_memo: []InvMemoSlot = &.{},
    inv_memo_gpa: ?std.mem.Allocator = null,
    inv_memo_model: ?*const CompiledModel = null,
    inv_memo_pcode: ?*const PackedCode = null,
    inv_memo_perm: ?*const value.Arena = null,
    inv_memo_gen: u64 = 0,
    inv_memo_probes: [inv_memo_sites]u16 = .{0} ** inv_memo_sites,
    inv_memo_hits: [inv_memo_sites]u16 = .{0} ** inv_memo_sites,
    rec_memo_gpa: ?std.mem.Allocator = null,
    nested_vm: ?*VmExec = null,
    nested_vm_gpa: ?std.mem.Allocator = null,
    call0_vals: [64]ValueId = undefined,
    call0_primed_vals: [64]ValueId = undefined,
    ps_elem_bits: [max_vm_cps][16]u16 = undefined,
    err_node: NodeId = invalid,
    disable_jit: bool = false,
    jit_ctx: jit_rt.JitCtx = .{},
    jit_st: VmState = .{},
    jit_rc: RunCtx = undefined,

    pub fn deinit(self: *VmExec, gpa: std.mem.Allocator) void {
        assert(self.build_buf.items.len <= self.build_buf.capacity);
        assert(self.build_keys.items.len <= self.build_keys.capacity);
        const bgpa = self.build_gpa orelse gpa;
        self.build_buf.deinit(bgpa);
        self.build_keys.deinit(bgpa);
        self.build_gpa = null;
        if (self.rec_memo.len > 0) (self.rec_memo_gpa orelse gpa).free(self.rec_memo);
        self.rec_memo = &.{};
        if (self.inv_memo.len > 0) (self.inv_memo_gpa orelse gpa).free(self.inv_memo);
        self.inv_memo = &.{};
        if (self.rec_memo_pool) |mp| {
            mp.deinit();
            (self.rec_memo_gpa orelse gpa).destroy(mp);
            self.rec_memo_pool = null;
        }
        if (self.nested_vm) |nvm| {
            const ngpa = self.nested_vm_gpa orelse gpa;
            nvm.deinit(ngpa);
            ngpa.destroy(nvm);
            self.nested_vm = null;
        }
        self.rec_memo_gpa = null;
        self.inv_memo_gpa = null;
        self.nested_vm_gpa = null;
    }

    pub const RunCtx = struct {
        model: *const CompiledModel,
        code: []const Inst,
        spans: []const NodeId,
        pool: *ValuePool,
        ctx: *stdlib.Ctx,
        def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
        cur: []const ValueId,
        nxt: ?[]const ValueId = null,
        n_vars: u32 = 0,
        rows: ?*std.ArrayList(ValueId) = null,
        acts: ?*std.ArrayList(u32) = null,
        action_id: u32 = 0,
        enabled_vars: ?[]const u8 = null,
        enabled_plain: bool = false,
        packed_ctx: ?*PackedExecCtx = null,
    };

    pub fn eval_bool(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) error{OutOfMemory}!EvalBoolResult {
        assert(entry < model.code.len);
        assert(cur.len <= max_mask_vars);
        const rc: RunCtx = .{
            .model = model,
            .code = model.code,
            .spans = model.spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = cur,
            .nxt = nxt,
        };
        return switch (try self.run(&rc, entry)) {
            .bool_v => |b| .{ .ok = b },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn eval_val(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) error{OutOfMemory}!EvalValResult {
        assert(entry < model.code.len);
        assert(cur.len <= max_mask_vars);
        const rc: RunCtx = .{
            .model = model,
            .code = model.code,
            .spans = model.spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = cur,
            .nxt = nxt,
        };
        return switch (try self.run(&rc, entry)) {
            .val => |v| .{ .ok = v },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn exec_action(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        cur: []const ValueId,
        n_vars: u32,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
        action_id: u32,
    ) error{OutOfMemory}!ActionResult {
        assert(entry < model.code.len);
        assert(n_vars <= max_mask_vars and cur.len == n_vars);
        const rows_base = rows.items.len;
        const acts_base = acts.items.len;
        assert(n_vars == 0 or self.nxt_buf[0] == none);
        const rc: RunCtx = .{
            .model = model,
            .code = model.code,
            .spans = model.spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = cur,
            .n_vars = n_vars,
            .rows = rows,
            .acts = acts,
            .action_id = action_id,
        };
        const out = try self.run(&rc, entry);
        if (out == .action_done) return .done;
        value.truncate_list(rows, rows_base);
        value.truncate_list(acts, acts_base);
        return switch (out) {
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    /// Evaluates `ENABLED <<A>>_v` where `A` is compiled at `entry` and `v` resolves to
    /// `changed_vars`. Returns `.fallback` if any emitted witness is under-specified.
    pub fn exec_enabled(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        cur: []const ValueId,
        n_vars: u32,
        changed_vars: []const u8,
        enabled_plain: bool,
    ) error{OutOfMemory}!EvalBoolResult {
        assert(entry < model.code.len);
        assert(n_vars <= max_mask_vars and cur.len == n_vars);
        assert(n_vars == 0 or self.nxt_buf[0] == none);
        const rc: RunCtx = .{
            .model = model,
            .code = model.code,
            .spans = model.spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = cur,
            .n_vars = n_vars,
            .enabled_vars = if (enabled_plain) null else changed_vars,
            .enabled_plain = enabled_plain,
        };
        return switch (try self.run(&rc, entry)) {
            .bool_v => |b| .{ .ok = b },
            .action_done => .{ .ok = false },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    /// Returns `true` iff `cur` provably fails the action's leading dispatch equality filter.
    pub fn eval_dispatch_val_skip(
        ca: CompiledAction,
        pool: *ValuePool,
        actual: ValueId,
    ) error{OutOfMemory}!bool {
        assert(actual != none);
        assert(ca.index_var != invalid_u16);
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        return switch (ca.index_op) {
            .none => false,
            .eq => blk: {
                if (actual == ca.index_val) break :blk false;
                const eq = pool.value_eq(actual, ca.index_val) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break :blk false,
                };
                break :blk !eq;
            },
            .ne => blk: {
                if (actual == ca.index_val) break :blk true;
                const eq = pool.value_eq(actual, ca.index_val) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break :blk false,
                };
                break :blk eq;
            },
            .elem_in_var => blk: {
                const res = packed_row.fast_set_mem(pool, ca.index_val, actual);
                const m = (res catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break :blk false,
                }) orelse break :blk false;
                break :blk !m;
            },
            .head_field_eq => eval_head_field_skip(ca, pool, actual),
        };
    }

    fn eval_head_field_skip(
        ca: CompiledAction,
        pool: *ValuePool,
        actual: ValueId,
    ) error{OutOfMemory}!bool {
        assert(ca.index_op == .head_field_eq);
        assert(actual != none);
        if (actual == pool.empty_tuple) return true;
        const e = pool.get(actual);
        if (e.tag != .tuple or e.n == 0) return false;
        const hd = pool.kid(actual, 0);
        const he = pool.get(hd);
        if (he.tag != .record) return false;
        const fnames = pool.kids_slice(hd)[0..he.n];
        for (fnames, 0..) |fnm, fi| {
            if (fnm == ca.index_head_field) {
                const fv = pool.kid(hd, he.n + @as(u32, @intCast(fi)));
                if (fv == ca.index_head_val) return false;
                const eq = pool.value_eq(fv, ca.index_head_val) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
                return !eq;
            }
        }
        return false;
    }

    fn lookup_fcn_key(pool: *ValuePool, base: ValueId, key: ValueId) error{OutOfMemory}!?ValueId {
        assert(base != none and key != none);
        assert(pool.empty_set != none);
        if (pool.fcn_apply_fast(base, key)) |v| return v;
        if (!pool.is_fcn_like(base)) return null;
        const pos = pool.fcn_find(base, key) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const p = pos orelse return null;
        return pool.fcn_val_at(base, p);
    }

    pub fn dispatch_skip(
        ca: CompiledAction,
        pool: *ValuePool,
        cur: []const ValueId,
    ) error{OutOfMemory}!bool {
        assert(ca.index_var != invalid_u16);
        assert(ca.index_var < cur.len);
        if (ca.index_op == .none) return false;
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        var actual = cur[ca.index_var];
        if (ca.index_key != none) {
            actual = (try lookup_fcn_key(pool, actual, ca.index_key)) orelse return false;
            if (ca.index_key2 != none) {
                actual = (try lookup_fcn_key(pool, actual, ca.index_key2)) orelse return false;
            }
        }
        return eval_dispatch_val_skip(ca, pool, actual);
    }

    pub fn eval_bool_packed(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        pctx: *PackedExecCtx,
    ) error{OutOfMemory}!EvalBoolResult {
        const code = pctx.code orelse model.code;
        const spans = pctx.spans orelse model.spans;
        assert(entry < code.len);
        assert(pctx.schema.active);
        const rc: RunCtx = .{
            .model = model,
            .code = code,
            .spans = spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = &.{},
            .packed_ctx = pctx,
        };
        return switch (try self.run(&rc, entry)) {
            .bool_v => |b| .{ .ok = b },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn eval_bool_with_locals(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        cur: []const ValueId,
        pctx: ?*PackedExecCtx,
        init_locals: []const ValueId,
    ) error{OutOfMemory}!EvalBoolResult {
        const code = if (pctx) |p| (p.code orelse model.code) else model.code;
        const spans = if (pctx) |p| (p.spans orelse model.spans) else model.spans;
        assert(entry < code.len);
        assert(init_locals.len <= 4);
        for (init_locals, 0..) |v, i| self.locals[i] = v;
        const rc: RunCtx = .{
            .model = model,
            .code = code,
            .spans = spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = cur,
            .packed_ctx = pctx,
        };
        return switch (try self.run(&rc, entry)) {
            .bool_v => |b| .{ .ok = b },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn exec_action_packed(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        pctx: *PackedExecCtx,
        n_vars: u32,
        acts: *std.ArrayList(u32),
        action_id: u32,
    ) error{OutOfMemory}!ActionResult {
        const use_code = pctx.code orelse model.code;
        const use_spans = pctx.spans orelse model.spans;
        assert(entry < use_code.len);
        assert(n_vars <= max_mask_vars and pctx.schema.active);
        const out_rows = pctx.out_packed_rows.?;
        const rows_base = out_rows.items.len;
        const acts_base = acts.items.len;
        const rc: RunCtx = .{
            .model = model,
            .code = use_code,
            .spans = use_spans,
            .pool = &env.pool,
            .ctx = &env.ctx,
            .def_cache = &env.def_cache,
            .cur = &.{},
            .n_vars = n_vars,
            .acts = acts,
            .action_id = action_id,
            .packed_ctx = pctx,
        };
        const out = try self.run(&rc, entry);
        if (out == .action_done) return .done;
        value.truncate_list(out_rows, rows_base);
        value.truncate_list(acts, acts_base);
        return switch (out) {
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn dispatch_skip_packed(
        ca: CompiledAction,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        pool: *ValuePool,
        cur_slots: []const packed_row.LeafId,
    ) error{OutOfMemory}!bool {
        assert(ca.index_var != invalid_u16);
        assert(ca.index_var < schema.n_vars);
        if (ca.index_op == .none) return false;
        const slot = schema.resolve_leaf_slot(
            pool,
            ca.index_var,
            ca.index_key,
            ca.index_key2,
        ) orelse return false;
        const actual = packed_row.WorkerLeafBuf.val_of(leaves, wbuf, cur_slots[slot]);
        return eval_dispatch_val_skip(ca, pool, actual);
    }

    inline fn run(self: *VmExec, rc: *const RunCtx, entry: u32) error{OutOfMemory}!RunOutcome {
        assert(entry < rc.code.len);
        if (comptime jit_rt.supported) {
            if (!self.disable_jit) {
                if (rc.packed_ctx) |pctx| {
                    if (pctx.pcode) |pcode| {
                        if (@intFromPtr(rc.code.ptr) == pcode.jit.buf.code_src_ptr) {
                            if (pcode.jit.entry_addr(entry)) |addr| {
                                return jit_rt.exec_run(self, rc, entry, &pcode.jit.buf, addr);
                            }
                        }
                    }
                }
                if (@intFromPtr(rc.code.ptr) == rc.model.jit.buf.code_src_ptr) {
                    if (rc.model.jit.entry_addr(entry)) |addr| {
                        return jit_rt.exec_run(self, rc, entry, &rc.model.jit.buf, addr);
                    }
                }
            }
        }
        return self.run_interp(rc, entry);
    }

    noinline fn run_interp(
        self: *VmExec,
        rc_ptr: *const RunCtx,
        entry: u32,
    ) error{OutOfMemory}!RunOutcome {
        @setEvalBranchQuota(20000);
        const rc = rc_ptr.*;
        assert(entry < rc.code.len);
        assert(rc.code.len == rc.spans.len);
        assert(rc.pool.empty_set != none);
        self.err_node = invalid;
        var rc_active = rc;
        const orig_cur_slots = if (rc.packed_ctx) |pctx| pctx.cur_slots else &.{};
        if (rc.packed_ctx) |pctx| {
            if (rc.acts != null or rc.enabled_plain) {
                const stride: usize = pctx.schema.total_slots;
                @memcpy(self.nxt_packed[0..stride], pctx.cur_slots[0..stride]);
            }
        }
        var st: VmState = .{ .base = entry, .pc = entry };
        defer self.cleanup_run(rc, orig_cur_slots, st.n_assigned);
        var steps: u64 = 0;
        var cur_pc: usize = st.pc;
        var inst: Inst = rc_active.code[cur_pc];
        st.pc = cur_pc + 1;
        sw: switch (inst.op) {
            inline else => |op| {
                if (try self.step_op(op, &rc, &rc_active, inst, cur_pc, &st)) |out| return out;
                steps += 1;
                if (steps >= max_vm_steps) return .fallback;
                cur_pc = st.pc;
                inst = rc_active.code[cur_pc];
                st.pc = cur_pc + 1;
                continue :sw inst.op;
            },
        }
    }

    pub noinline fn exec_in_domain_jit(
        self: *VmExec,
        want_in: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2 and pool.empty_set != none);
        assert(sp.* <= max_vm_stack);
        return self.exec_in_domain(want_in, pool, sp);
    }

    pub noinline fn exec_binary_stdlib_jit(
        self: *VmExec,
        op: Op,
        rc: RunCtx,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2 and pool.empty_set != none);
        assert(sp.* <= max_vm_stack);
        return switch (op) {
            .set_cup => self.exec_binary_stdlib(.set_cup, rc, pool, sp),
            .set_cap => self.exec_binary_stdlib(.set_cap, rc, pool, sp),
            .set_diff => self.exec_binary_stdlib(.set_diff, rc, pool, sp),
            .seq_cat => self.exec_binary_stdlib(.seq_cat, rc, pool, sp),
            .fcn_single => self.exec_binary_stdlib(.fcn_single, rc, pool, sp),
            .fcn_combine => self.exec_binary_stdlib(.fcn_combine, rc, pool, sp),
            .fcn_set => self.exec_binary_stdlib(.fcn_set, rc, pool, sp),
            else => unreachable,
        };
    }

    pub noinline fn exec_unary_val_jit(
        self: *VmExec,
        op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1 and pool.empty_set != none);
        assert(sp.* <= max_vm_stack);
        return switch (op) {
            .powerset => self.exec_unary_val(.powerset, pool, sp),
            .big_union => self.exec_unary_val(.big_union, pool, sp),
            .domain => self.exec_unary_val(.domain, pool, sp),
            else => unreachable,
        };
    }

    pub noinline fn exec_stack_misc_jit(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* <= max_vm_stack and rc.pool.empty_set != none);
        const pool = rc.pool;
        switch (inst.op) {
            .mk_tuple, .mk_record, .mk_rec_set, .mk_set, .cross => {
                return self.exec_ctor_op(rc.model, inst, pool, sp);
            },
            .subseteq => return self.exec_subseteq(pool, sp),
            .set_enum_subseteq => return self.exec_set_enum_subseteq(inst, pool, sp),
            .check_set => return self.exec_check_set(pool, inst.flags, sp),
            .eq, .ne => {
                assert(inst.flags != 0);
                return if ((inst.flags & 3) == 1)
                    self.exec_eq_record(rc.model, inst, inst.op == .ne, pool, sp)
                else
                    self.exec_eq_tuple(inst, inst.op == .ne, pool, sp);
            },
            .choose_init => {
                assert((inst.flags & 0x40) != 0);
                return self.exec_choose_extrema(inst, pool, sp);
            },
            .check_in_set => {
                assert(sp.* >= 2);
                const s = self.stack[sp.* - 1];
                const v = self.stack[sp.* - 2];
                if (try_inline_contains(pool, s, v)) |has| {
                    sp.* -= 2;
                    return if (has) .ok else .fallback;
                }
                return self.exec_check_in_set(pool, sp);
            },
            .assert_true => return self.exec_assert_true(pool, sp),
            .fcn_apply => return self.exec_fcn_apply_slow(inst.a, pool, sp),
            .call_builtin => return self.exec_builtin_fast(rc, inst, sp),
            else => unreachable,
        }
    }

    pub noinline fn exec_var_load_jit(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp <= max_vm_stack and rc.pool.empty_set != none);
        assert(rc.code.len == rc.spans.len);
        return switch (inst.op) {
            .load_def_cache => blk: {
                if (st.sp >= max_vm_stack) break :blk .fallback;
                const v = rc.def_cache.get(rc.model.def_keys[inst.a]) orelse break :blk .fallback;
                self.stack[st.sp] = v;
                st.sp += 1;
                break :blk .ok;
            },
            .load_cur_var => self.exec_var_load_op(.load_cur_var, rc, inst, st),
            .load_nxt_var => self.exec_var_load_op(.load_nxt_var, rc, inst, st),
            .load_cur_var_idx1 => self.exec_var_load_op(.load_cur_var_idx1, rc, inst, st),
            .load_cur_var_idx2 => self.exec_var_load_op(.load_cur_var_idx2, rc, inst, st),
            .load_cur_var_field => self.exec_var_load_op(.load_cur_var_field, rc, inst, st),
            .load_cur_var_idx1_field => {
                return self.exec_var_load_op(.load_cur_var_idx1_field, rc, inst, st);
            },
            .load_cur_var_idx2_field => {
                return self.exec_var_load_op(.load_cur_var_idx2_field, rc, inst, st);
            },
            .load_cur_slot => self.exec_var_load_op(.load_cur_slot, rc, inst, st),
            .check_cur_fcn => self.exec_var_load_op(.check_cur_fcn, rc, inst, st),
            .bit_test_slot => self.exec_var_load_op(.bit_test_slot, rc, inst, st),
            .in_cur_bitset => self.exec_var_load_op(.in_cur_bitset, rc, inst, st),
            .check_packed_type => self.exec_var_load_op(.check_packed_type, rc, inst, st),
            .check_packed_type_idx1 => {
                return self.exec_var_load_op(.check_packed_type_idx1, rc, inst, st);
            },
            .load_packed_const => self.exec_var_load_op(.load_packed_const, rc, inst, st),
            .load_schema_dom_idx1 => {
                return self.exec_var_load_op(.load_schema_dom_idx1, rc, inst, st);
            },
            else => unreachable,
        };
    }

    pub noinline fn exec_build_jit(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp <= max_vm_stack and st.bp <= max_vm_loops);
        assert(pool.empty_set != none);
        return self.exec_build_op(inst, pool, st);
    }

    pub noinline fn advance_loop_bitset_pub(
        self: *VmExec,
        pool: *ValuePool,
        pc: *const PackedExecCtx,
        lf: *LoopFrame,
    ) AdvanceStatus {
        assert(lf.is_bitset and pool.empty_set != none);
        assert(lf.slot < max_vm_locals);
        return self.advance_loop_bitset(pool, pc, lf);
    }

    pub noinline fn exec_except_jit(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len and st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        return switch (inst.op) {
            .except_var_begin => {
                return self.exec_except_var_dispatch(.except_var_begin, rc, inst, cur_pc, st);
            },
            .except_var_step => {
                return self.exec_except_var_dispatch(.except_var_step, rc, inst, cur_pc, st);
            },
            .except_var_slot => {
                return self.exec_except_var_dispatch(.except_var_slot, rc, inst, cur_pc, st);
            },
            .except_var_write => {
                return self.exec_except_var_dispatch(.except_var_write, rc, inst, cur_pc, st);
            },
            .except_var_end => {
                return self.exec_except_var_dispatch(.except_var_end, rc, inst, cur_pc, st);
            },
            .except_step => blk: {
                const r = try self.exec_except_step(inst, rc.pool, st);
                break :blk if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
            },
            .except_unwind => blk: {
                const r = try self.exec_except_unwind(inst, rc.pool, st);
                break :blk if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
            },
            else => unreachable,
        };
    }

    pub noinline fn exec_action_jit(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len and st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        return switch (inst.op) {
            .guard_check => self.exec_action_op(.guard_check, rc, inst, cur_pc, st),
            .assign_nxt => self.exec_action_op(.assign_nxt, rc, inst, cur_pc, st),
            .assign_nxt_set_add => self.exec_action_op(.assign_nxt_set_add, rc, inst, cur_pc, st),
            .assign_nxt_in => self.exec_action_op(.assign_nxt_in, rc, inst, cur_pc, st),
            .unchanged_var => self.exec_action_op(.unchanged_var, rc, inst, cur_pc, st),
            .unchanged_mask => self.exec_action_op(.unchanged_mask, rc, inst, cur_pc, st),
            .choice_disj => self.exec_action_op(.choice_disj, rc, inst, cur_pc, st),
            .choice_iter_init => self.exec_action_op(.choice_iter_init, rc, inst, cur_pc, st),
            .choice_iter_bitset => self.exec_action_op(.choice_iter_bitset, rc, inst, cur_pc, st),
            .choice_powerset_init => {
                return self.exec_action_op(.choice_powerset_init, rc, inst, cur_pc, st);
            },
            .emit_action => self.exec_action_op(.emit_action, rc, inst, cur_pc, st),
            else => unreachable,
        };
    }

    pub noinline fn exec_loop_jit(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len and st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        const r: StepStatus = switch (inst.op) {
            .quant_init => try self.exec_quant_init(inst, rc.pool, st),
            .quant_init_bitset => self.exec_quant_init_bitset(rc, inst, st),
            .pair_quant_init => try self.exec_pair_quant_init(inst, rc.pool, st),
            .quant_next => try self.exec_quant_next(inst, rc.pool, rc.packed_ctx, st),
            .choose_init => try self.exec_choose_init(inst, rc.pool, st),
            .choose_next => try self.exec_choose_next(inst, rc.pool, rc.packed_ctx, st),
            .iter_push => try self.exec_iter_push(inst, rc.pool, st),
            .iter_push_bitset => self.exec_iter_push_bitset(rc, inst, st),
            .pair_iter_push => try self.exec_pair_iter_push(inst, rc.pool, st),
            .iter_next => try self.exec_iter_next(inst, rc.pool, rc.packed_ctx, st),
            .seq_iter_push => try self.exec_seq_iter_push(inst, rc.pool, st),
            .select_idx_next => try self.exec_select_idx_next(inst, rc.pool, st),
            .sort_begin => try self.exec_sort_begin(inst, rc.pool, st),
            .sort_step => try self.exec_sort_step(inst, rc.pool, st),
            else => unreachable,
        };
        return if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
    }

    pub noinline fn exec_call_ret_jit(
        self: *VmExec,
        rc_orig: *const RunCtx,
        rc: *RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len and st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        switch (inst.op) {
            .call_def => {
                if (self.try_call0_cache(inst, st)) return null;
                return try self.exec_call_def(rc_orig, rc, inst, st);
            },
            .ret_def => try self.exec_ret_def(rc_orig, rc, cur_pc, st),
            .eval_enabled => return try self.exec_eval_enabled(rc.*, inst, cur_pc, st),
            .load_or_call_thunk => {
                if (!self.exec_stack_op(.load_or_call_thunk, rc.*, inst, st)) return .fallback;
            },
            .ret_thunk => {
                if (!self.exec_stack_op(.ret_thunk, rc.*, inst, st)) return .fallback;
            },
            else => unreachable,
        }
        return null;
    }

    pub noinline fn backtrack_pub(
        self: *VmExec,
        rc: RunCtx,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(st.cp <= max_vm_cps and st.n_assigned <= max_mask_vars);
        assert(rc.pool.empty_set != none);
        return self.backtrack(rc, span, st);
    }

    noinline fn step_bool_stack_interp(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) StepStatus {
        assert(st.sp <= max_vm_stack and rc.pool.empty_set != none);
        const p = rc.pool;
        return switch (inst.op) {
            .load_const => if (self.exec_stack_op(.load_const, rc, inst, st)) .ok else .fallback,
            .load_local => if (self.exec_stack_op(.load_local, rc, inst, st)) .ok else .fallback,
            .store_local => if (self.exec_stack_op(.store_local, rc, inst, st)) .ok else .fallback,
            .clear_locals => if (self.exec_stack_op(.clear_locals, rc, inst, st))
                .ok
            else
                .fallback,
            .jmp_if_cached => if (self.exec_stack_op(.jmp_if_cached, rc, inst, st))
                .ok
            else
                .fallback,
            .pop => if (self.exec_stack_op(.pop, rc, inst, st)) .ok else .fallback,
            .dup => if (self.exec_stack_op(.dup, rc, inst, st)) .ok else .fallback,
            .jmp => blk: {
                st.pc = st.base + inst.a;
                break :blk .ok;
            },
            .jmp_false => if (self.exec_bool_op(.jmp_false, inst, p, st.base, &st.pc, &st.sp))
                .ok
            else
                .eval_failed,
            .jmp_true => if (self.exec_bool_op(.jmp_true, inst, p, st.base, &st.pc, &st.sp))
                .ok
            else
                .eval_failed,
            .jmp_false_keep => if (self.exec_bool_op(
                .jmp_false_keep,
                inst,
                p,
                st.base,
                &st.pc,
                &st.sp,
            )) .ok else .eval_failed,
            .jmp_true_keep => if (self.exec_bool_op(
                .jmp_true_keep,
                inst,
                p,
                st.base,
                &st.pc,
                &st.sp,
            )) .ok else .eval_failed,
            .imp_check => if (self.exec_bool_op(.imp_check, inst, p, st.base, &st.pc, &st.sp))
                .ok
            else
                .eval_failed,
            .not_op => if (self.exec_bool_op(.not_op, inst, p, st.base, &st.pc, &st.sp))
                .ok
            else
                .eval_failed,
            .to_bool => if (self.exec_bool_op(.to_bool, inst, p, st.base, &st.pc, &st.sp))
                .ok
            else
                .eval_failed,
            else => unreachable,
        };
    }

    noinline fn step_arith_eq_interp(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp <= max_vm_stack and rc.pool.empty_set != none);
        assert(st.sp >= 1);
        return switch (inst.op) {
            .eq => self.exec_val_op(.eq, rc, inst, st),
            .ne => self.exec_val_op(.ne, rc, inst, st),
            .eqv => self.exec_val_other(.eqv, rc, inst, st),
            .lt => self.exec_arith_fast(.lt, rc.pool, &st.sp),
            .le => self.exec_arith_fast(.le, rc.pool, &st.sp),
            .gt => self.exec_arith_fast(.gt, rc.pool, &st.sp),
            .ge => self.exec_arith_fast(.ge, rc.pool, &st.sp),
            .add => self.exec_arith_fast(.add, rc.pool, &st.sp),
            .sub => self.exec_arith_fast(.sub, rc.pool, &st.sp),
            .dot_dot => self.exec_arith_fast(.dot_dot, rc.pool, &st.sp),
            .mul => self.exec_arith_slow(.mul, rc.pool, &st.sp),
            .div_floor => self.exec_arith_slow(.div_floor, rc.pool, &st.sp),
            .mod_op => self.exec_arith_slow(.mod_op, rc.pool, &st.sp),
            .pow_op => self.exec_arith_slow(.pow_op, rc.pool, &st.sp),
            .neg => self.exec_val_other(.neg, rc, inst, st),
            .in_set => self.exec_membership(true, rc.pool, &st.sp),
            .not_in_set => self.exec_membership(false, rc.pool, &st.sp),
            .field_access => self.exec_val_op(.field_access, rc, inst, st),
            else => unreachable,
        };
    }

    noinline fn step_one_interp_val(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len and st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        const r: StepStatus = switch (inst.op) {
            .load_def_cache,
            .load_cur_var,
            .load_nxt_var,
            .load_cur_var_idx1,
            .load_cur_var_idx2,
            .load_cur_var_field,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2_field,
            .load_cur_slot,
            .check_cur_fcn,
            .bit_test_slot,
            .in_cur_bitset,
            .check_packed_type,
            .check_packed_type_idx1,
            .load_packed_const,
            .load_schema_dom_idx1,
            => try self.exec_var_load_jit(rc, inst, st),
            .in_domain => try self.exec_in_domain_jit(inst.flags == 0, rc.pool, &st.sp),
            .set_cup,
            .set_cap,
            .set_diff,
            .seq_cat,
            .fcn_single,
            .fcn_combine,
            .fcn_set,
            => try self.exec_binary_stdlib_jit(inst.op, rc, rc.pool, &st.sp),
            .powerset, .big_union, .domain => try self.exec_unary_val_jit(inst.op, rc.pool, &st.sp),
            .mk_tuple,
            .mk_record,
            .mk_rec_set,
            .mk_set,
            .cross,
            .subseteq,
            .set_enum_subseteq,
            .check_set,
            .check_in_set,
            .assert_true,
            .fcn_apply,
            .call_builtin,
            => try self.exec_stack_misc_jit(rc, inst, &st.sp),
            .build_begin,
            .build_push_filter,
            .build_push_val,
            .build_push_kv,
            .build_end,
            => try self.exec_build_jit(inst, rc.pool, st),
            .load_const,
            .load_local,
            .store_local,
            .clear_locals,
            .jmp_if_cached,
            .pop,
            .dup,
            .jmp,
            .jmp_false,
            .jmp_true,
            .jmp_false_keep,
            .jmp_true_keep,
            .imp_check,
            .not_op,
            .to_bool,
            => self.step_bool_stack_interp(rc, inst, st),
            else => try self.step_arith_eq_interp(rc, inst, st),
        };
        return if (r != .ok) self.fail_outcome(r, rc.spans[cur_pc]) else null;
    }

    pub noinline fn step_one_interp(
        self: *VmExec,
        rc_orig: *const RunCtx,
        rc: *RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len and st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        return switch (inst.op) {
            .ret_val => .{ .val = self.stack[st.sp - 1] },
            .ret_bool => blk: {
                const v = self.stack[st.sp - 1];
                if (rc.pool.tag(v) != .bool_v) {
                    self.err_node = rc.spans[cur_pc];
                    break :blk .eval_failed;
                }
                break :blk .{ .bool_v = rc.pool.bool_of(v) };
            },
            .case_fail => blk: {
                self.err_node = rc.spans[cur_pc];
                break :blk .eval_failed;
            },
            .fallback_ast => .fallback,
            .except_var_begin,
            .except_var_step,
            .except_var_slot,
            .except_var_write,
            .except_var_end,
            .except_step,
            .except_unwind,
            => self.exec_except_jit(rc.*, inst, cur_pc, st),
            .guard_check,
            .assign_nxt,
            .assign_nxt_set_add,
            .assign_nxt_in,
            .unchanged_var,
            .unchanged_mask,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .choice_powerset_init,
            .emit_action,
            => self.exec_action_jit(rc.*, inst, cur_pc, st),
            .quant_init,
            .quant_init_bitset,
            .pair_quant_init,
            .quant_next,
            .choose_init,
            .choose_next,
            .iter_push,
            .iter_push_bitset,
            .pair_iter_push,
            .iter_next,
            .seq_iter_push,
            .select_idx_next,
            .sort_begin,
            .sort_step,
            => self.exec_loop_jit(rc.*, inst, cur_pc, st),
            .call_def, .ret_def, .eval_enabled, .load_or_call_thunk, .ret_thunk => {
                return self.exec_call_ret_jit(rc_orig, rc, inst, cur_pc, st);
            },
            else => self.step_one_interp_val(rc.*, inst, cur_pc, st),
        };
    }

    pub inline fn cleanup_run(
        self: *VmExec,
        rc: RunCtx,
        orig_cur_slots: []const packed_row.LeafId,
        n_assigned_in: u32,
    ) void {
        assert(n_assigned_in <= max_mask_vars);
        assert(rc.pool.empty_set != none);
        if (rc.packed_ctx) |pctx| {
            pctx.cur_slots = orig_cur_slots;
        } else {
            var n_asg = n_assigned_in;
            while (n_asg > 0) {
                n_asg -= 1;
                self.nxt_buf[self.trail[n_asg]] = none;
            }
        }
        self.except_packed = false;
        self.except_direct = false;
        self.except_leaf_depth = 0;
        if (self.build_buf.items.len != 0) value.truncate_list(&self.build_buf, 0);
        if (self.build_keys.items.len != 0) value.truncate_list(&self.build_keys, 0);
    }

    inline fn step_op(
        self: *VmExec,
        comptime op: Op,
        rc_orig: *const RunCtx,
        rc: *RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        switch (op) {
            .load_const,
            .load_def_cache,
            .load_local,
            .store_local,
            .clear_locals,
            .jmp_if_cached,
            .load_or_call_thunk,
            .ret_thunk,
            .pop,
            .dup,
            => {
                if (!self.exec_stack_op(op, rc.*, inst, st)) return .fallback;
            },
            .load_cur_var,
            .load_nxt_var,
            .load_cur_var_idx1,
            .load_cur_var_idx2,
            .load_cur_var_field,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2_field,
            .load_cur_slot,
            .check_cur_fcn,
            .bit_test_slot,
            .in_cur_bitset,
            .check_packed_type,
            .check_packed_type_idx1,
            .load_packed_const,
            .load_schema_dom_idx1,
            => {
                const r = try self.exec_var_load_op(op, rc.*, inst, st);
                if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
            },
            .jmp => st.pc = st.base + inst.a,
            .jmp_false,
            .jmp_true,
            .jmp_false_keep,
            .jmp_true_keep,
            .imp_check,
            .not_op,
            .to_bool,
            => {
                if (!self.exec_bool_op(op, inst, rc.pool, st.base, &st.pc, &st.sp)) {
                    self.err_node = rc.spans[cur_pc];
                    return .eval_failed;
                }
            },
            else => return self.step_op_rest(op, rc_orig, rc, inst, cur_pc, st),
        }
        return null;
    }

    inline fn try_call0_cache(self: *VmExec, inst: Inst, st: *VmState) bool {
        assert(st.sp <= max_vm_stack);
        assert(inst.op == .call_def);
        if (inst.a >= 64 or st.primed_swap_depth != 0 or st.sp >= max_vm_stack) return false;
        const bit = @as(u64, 1) << @intCast(inst.a);
        if (inst.flags == 0 and (st.call0_mask & bit) != 0) {
            self.stack[st.sp] = self.call0_vals[inst.a];
            st.sp += 1;
            return true;
        }
        if (inst.flags != 0 and (st.call0_primed_mask & bit) != 0) {
            self.stack[st.sp] = self.call0_primed_vals[inst.a];
            st.sp += 1;
            return true;
        }
        return false;
    }

    inline fn exec_check_set(
        self: *VmExec,
        pool: *ValuePool,
        flags: u8,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1);
        assert(flags <= 2);
        if (flags == 2) return self.exec_set_nonempty(pool, sp);
        const top = self.stack[sp.* - 1];
        const ok = if (flags == 0) pool.is_set(top) else pool.is_fcn_like(top);
        return if (ok) .ok else .eval_failed;
    }

    inline fn step_op_rest(
        self: *VmExec,
        comptime op: Op,
        rc_orig: *const RunCtx,
        rc: *RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len);
        assert(st.sp <= max_vm_stack);
        switch (op) {
            .check_set => {
                const r = try self.exec_check_set(rc.pool, inst.flags, &st.sp);
                if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
            },
            .case_fail => {
                self.err_node = rc.spans[cur_pc];
                return .eval_failed;
            },
            .guard_check,
            .assign_nxt,
            .assign_nxt_set_add,
            .assign_nxt_in,
            .unchanged_var,
            .unchanged_mask,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .choice_powerset_init,
            .emit_action,
            => return self.exec_action_op(op, rc.*, inst, cur_pc, st),
            .except_var_begin,
            .except_var_step,
            .except_var_slot,
            .except_var_write,
            .except_var_end,
            => return self.exec_except_var_dispatch(op, rc.*, inst, cur_pc, st),
            .call_def => {
                if (self.try_call0_cache(inst, st)) return null;
                return try self.exec_call_def(rc_orig, rc, inst, st);
            },
            .eval_enabled => return try self.exec_eval_enabled(rc.*, inst, cur_pc, st),
            .ret_def => try self.exec_ret_def(rc_orig, rc, cur_pc, st),
            .ret_val => return .{ .val = self.stack[st.sp - 1] },
            .ret_bool => {
                const v = self.stack[st.sp - 1];
                if (!ValuePool.is_bool(v)) {
                    self.err_node = rc.spans[cur_pc];
                    return .eval_failed;
                }
                return .{ .bool_v = v == value.true_id };
            },
            .fallback_ast => return .fallback,
            else => {
                const vs = try self.exec_val_op(op, rc.*, inst, st);
                if (vs != .ok) return self.fail_outcome(vs, rc.spans[cur_pc]);
            },
        }
        return null;
    }

    pub const VmState = struct {
        base: usize = 0,
        pc: usize = 0,
        sp: usize = 0,
        lp: usize = 0,
        ep: usize = 0,
        bp: usize = 0,
        cp: usize = 0,
        tp: usize = 0,
        call_depth: usize = 0,
        local_base: u16 = 0,
        n_assigned: u32 = 0,
        mat_cur_mask: u64 = 0,
        nxt_packed_mask: u64 = 0,
        call0_mask: u64 = 0,
        call0_primed_mask: u64 = 0,
        primed_swap_depth: u8 = 0,
    };

    inline fn mix_fp_u64(h: *value.Fp128, x: u64) void {
        assert(@sizeOf(value.Fp128) == 16);
        assert(@alignOf(value.Fp128) >= 8);
        h.lo = (h.lo ^ x) *% 0x94D0_49BB_1331_11EB;
        h.hi = (h.hi ^ (x +% 0x9E37_79B9_7F4A_7C15) ^ (h.lo >> 23)) *% 0xBF58_476D_1CE4_E5B9;
        h.lo ^= h.hi >> 29;
    }

    inline fn mix_fp_128(h: *value.Fp128, v: value.Fp128) void {
        assert(@sizeOf(value.Fp128) == 16);
        assert(@alignOf(value.Fp128) >= 8);
        h.lo = (h.lo ^ v.lo) *% 0x94D0_49BB_1331_11EB;
        h.hi = (h.hi ^ v.hi ^ (h.lo >> 21)) *% 0xBF58_476D_1CE4_E5B9;
        h.lo ^= h.hi >> 27;
        h.hi ^= h.lo >> 31;
    }

    fn mix_state_mask_fp(
        pool: *ValuePool,
        cur: []const ValueId,
        pctx: ?*const PackedExecCtx,
        read_mask: u64,
        h: *value.Fp128,
    ) error{OutOfMemory}!bool {
        assert(pool.consistent());
        assert(pctx != null or cur.len <= max_mask_vars);
        if (read_mask == 0) return true;
        if (pctx) |pc| {
            var m = read_mask;
            while (m != 0) {
                const vi: usize = @intCast(@ctz(m));
                m &= m - 1;
                if (vi >= pc.schema.n_vars) return false;
                const st: usize = pc.schema.var_slot_start[vi];
                const cnt: usize = pc.schema.var_slot_count[vi];
                for (0..cnt) |k| {
                    const si = st + k;
                    const lid = pc.cur_slots[si];
                    if (pc.schema.slot_is_raw[si] or (lid & packed_row.local_leaf_bit) == 0) {
                        mix_fp_u64(h, lid);
                    } else {
                        if (lid == packed_row.leaf_none or pc.wbuf == null) return false;
                        mix_fp_u64(h, 0xA5A5_5A5A);
                        mix_fp_128(h, packed_row.WorkerLeafBuf.fp_of(pc.leaves, pc.wbuf, lid));
                    }
                }
            }
            return true;
        }
        const err_len = pool.err_msg.items.len;
        var m = read_mask;
        while (m != 0) {
            const vi: usize = @intCast(@ctz(m));
            m &= m - 1;
            if (vi >= cur.len) return false;
            const v = cur[vi];
            if (!pool.get(v).fin or pool.has_lazy_above(v, 0)) return false;
            const fp = pool.value_fp(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    pool.err_msg.shrinkRetainingCapacity(err_len);
                    return false;
                },
            };
            mix_fp_128(h, fp);
        }
        return true;
    }

    fn compute_def_memo_key(
        rc: *const RunCtx,
        def_id: u16,
        read_mask: u64,
        args: []const ValueId,
    ) error{OutOfMemory}!?value.Fp128 {
        assert(args.len <= 4);
        assert(rc.pool.consistent());
        var h: value.Fp128 = .{
            .lo = (@as(u64, def_id) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
            .hi = (@as(u64, args.len) << 1) | @intFromBool(rc.packed_ctx != null),
        };
        if (!try mix_state_mask_fp(rc.pool, rc.cur, rc.packed_ctx, read_mask, &h)) return null;
        const err_len = rc.pool.err_msg.items.len;
        for (args) |a| {
            if (!rc.pool.get(a).fin or rc.pool.has_lazy_above(a, 0)) return null;
            const fp = rc.pool.value_fp(a) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    rc.pool.err_msg.shrinkRetainingCapacity(err_len);
                    return null;
                },
            };
            mix_fp_128(&h, fp);
        }
        return h;
    }

    fn ensure_rec_memo(self: *VmExec, rc: *const RunCtx) error{OutOfMemory}!void {
        assert(rc.pool.consistent());
        assert(rc.model.rec_defs.len > 0);
        const perm_ptr: *const value.Arena = rc.pool.shared_perm orelse &rc.pool.arenas[0];
        if (self.rec_memo_model != rc.model or self.rec_memo_perm != perm_ptr) {
            if (self.rec_memo_pool) |mp| {
                mp.deinit();
                (self.rec_memo_gpa orelse rc.pool.gpa).destroy(mp);
                self.rec_memo_pool = null;
            }
            self.rec_memo_perm = perm_ptr;
            self.rec_memo_model = rc.model;
            self.rec_memo_gen +%= 1;
            if (self.rec_memo_gen == 0) self.rec_memo_gen = 1;
            @memset(&self.rec_memo_probes, 0);
            @memset(&self.rec_memo_hits, 0);
        }
        if (self.rec_memo.len == 0) {
            const mem = try rc.pool.gpa.alloc(RecMemoSlot, rec_memo_size);
            @memset(mem, .{});
            self.rec_memo = mem;
            self.rec_memo_gpa = rc.pool.gpa;
        }
    }

    fn ensure_rec_memo_pool(self: *VmExec, rc: *const RunCtx) error{OutOfMemory}!*ValuePool {
        assert(rc.pool.consistent());
        assert(self.rec_memo_model == rc.model);
        if (self.rec_memo_pool) |mp| return mp;
        const mgpa = self.rec_memo_gpa orelse rc.pool.gpa;
        const master: *const ValuePool = rc.pool.shared_perm_pool orelse rc.pool;
        const mp = try mgpa.create(ValuePool);
        errdefer mgpa.destroy(mp);
        try ValuePool.init_worker(mp, mgpa, master);
        self.rec_memo_pool = mp;
        self.rec_memo_gpa = mgpa;
        return mp;
    }

    fn probe_rec_memo(
        self: *VmExec,
        rc: *const RunCtx,
        def_id: u16,
        read_mask: u64,
        args: []const ValueId,
        slot_out: *u16,
        key_out: *value.Fp128,
        memo_active_out: *bool,
    ) error{OutOfMemory}!?ValueId {
        assert(args.len <= 4 and def_id < rc.model.rec_defs.len);
        assert(def_id < max_rec_defs);
        memo_active_out.* = false;
        try self.ensure_rec_memo(rc);
        if (self.rec_memo_probes[def_id] >= 512) {
            self.rec_memo_probes[def_id] >>= 1;
            self.rec_memo_hits[def_id] >>= 1;
        }
        const probes = self.rec_memo_probes[def_id];
        if (probes >= 64 and @as(u32, self.rec_memo_hits[def_id]) * 6 < probes) return null;
        const key_fp = (try compute_def_memo_key(rc, def_id, read_mask, args)) orelse return null;
        self.rec_memo_probes[def_id] += 1;
        const s0: usize = @intCast(key_fp.lo & rec_memo_mask);
        const s1 = s0 ^ 1;
        for ([_]usize{ s0, s1 }) |idx| {
            const slot = &self.rec_memo[idx];
            if (slot.gen == self.rec_memo_gen and slot.def_id == def_id and
                slot.key_fp.eql(key_fp))
            {
                if (slot.is_perm) {
                    self.rec_memo_hits[def_id] += 1;
                    return slot.result;
                }
                if (slot.local_epoch == rc.pool.scratch_epoch and slot.local_pool == rc.pool and
                    slot.local_result != none)
                {
                    self.rec_memo_hits[def_id] += 1;
                    return slot.local_result;
                }
                const mp = self.rec_memo_pool orelse return null;
                const err_len = rc.pool.err_msg.items.len;
                const local_res = rc.pool.clone_to_scratch_from(mp, slot.result) catch |err|
                    switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => {
                            rc.pool.err_msg.shrinkRetainingCapacity(err_len);
                            return null;
                        },
                    };
                slot.local_epoch = rc.pool.scratch_epoch;
                slot.local_pool = rc.pool;
                slot.local_result = local_res;
                self.rec_memo_hits[def_id] += 1;
                return local_res;
            }
        }
        const victim = if (self.rec_memo[s0].gen != self.rec_memo_gen)
            s0
        else if (self.rec_memo[s1].gen != self.rec_memo_gen)
            s1
        else if ((self.rec_memo_probes[def_id] & 1) == 0)
            s0
        else
            s1;
        memo_active_out.* = true;
        slot_out.* = @intCast(victim);
        key_out.* = key_fp;
        return null;
    }

    fn ensure_inv_memo(
        self: *VmExec,
        model: *const CompiledModel,
        pcode: ?*const PackedCode,
        pool: *const ValuePool,
    ) error{OutOfMemory}!void {
        assert(pool.consistent());
        assert(inv_memo_size > 0 and std.math.isPowerOfTwo(inv_memo_size));
        const perm_ptr: *const value.Arena = pool.shared_perm orelse &pool.arenas[0];
        const pcode_changed = pcode != null and self.inv_memo_pcode != null and
            self.inv_memo_pcode != pcode;
        if (self.inv_memo_model != model or self.inv_memo_perm != perm_ptr or pcode_changed) {
            self.inv_memo_model = model;
            self.inv_memo_pcode = pcode;
            self.inv_memo_perm = perm_ptr;
            self.inv_memo_gen +%= 1;
            if (self.inv_memo_gen == 0) self.inv_memo_gen = 1;
            @memset(&self.inv_memo_probes, 0);
            @memset(&self.inv_memo_hits, 0);
        } else if (pcode != null and self.inv_memo_pcode == null) {
            self.inv_memo_pcode = pcode;
        }
        if (self.inv_memo.len == 0) {
            const mem = try pool.gpa.alloc(InvMemoSlot, inv_memo_size);
            @memset(mem, .{});
            self.inv_memo = mem;
            self.inv_memo_gpa = pool.gpa;
        }
    }

    fn probe_inv_memo(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        pool: *ValuePool,
        cur: []const ValueId,
        pctx: ?*const PackedExecCtx,
        read_mask: u64,
        slot_out: *u16,
        key_out: *value.Fp128,
        active_out: *bool,
    ) error{OutOfMemory}!?bool {
        const is_packed = pctx != null and pctx.?.code != null;
        const pcode = if (pctx) |p| p.pcode else null;
        const code = if (pctx) |p| (p.code orelse model.code) else model.code;
        assert(entry < code.len);
        assert(read_mask != 0);
        active_out.* = false;
        try self.ensure_inv_memo(model, pcode, pool);
        const site: usize = (@as(usize, entry) ^ (@as(usize, @intFromBool(is_packed)) << 5)) &
            (inv_memo_sites - 1);
        if (self.inv_memo_probes[site] >= 512) {
            self.inv_memo_probes[site] >>= 1;
            self.inv_memo_hits[site] >>= 1;
        }
        const probes = self.inv_memo_probes[site];
        if (probes >= 64 and @as(u32, self.inv_memo_hits[site]) * 5 < probes) return null;
        var key: value.Fp128 = .{
            .lo = (@as(u64, entry) +% 0x9E37_79B9_7F4A_7C15) *% 0xBF58_476D_1CE4_E5B9,
            .hi = (@as(u64, @intFromBool(pctx != null)) << 1) | @intFromBool(is_packed),
        };
        if (!try mix_state_mask_fp(pool, cur, pctx, read_mask, &key)) return null;
        self.inv_memo_probes[site] += 1;
        const s0: usize = @intCast(key.lo & inv_memo_mask);
        const s1 = s0 ^ 1;
        for ([_]usize{ s0, s1 }) |idx| {
            const sl = &self.inv_memo[idx];
            if (sl.gen == self.inv_memo_gen and sl.entry == entry and
                sl.is_packed == is_packed and sl.key_fp.eql(key))
            {
                self.inv_memo_hits[site] += 1;
                return sl.result;
            }
        }
        const victim = if (self.inv_memo[s0].gen != self.inv_memo_gen)
            s0
        else if (self.inv_memo[s1].gen != self.inv_memo_gen)
            s1
        else if ((self.inv_memo_probes[site] & 1) == 0)
            s0
        else
            s1;
        active_out.* = true;
        slot_out.* = @intCast(victim);
        key_out.* = key;
        return null;
    }

    inline fn inv_mask_is_strict_subset(n_vars: u32, read_mask: u64) bool {
        assert(n_vars <= max_mask_vars);
        if (read_mask == 0 or n_vars <= 1) return false;
        const all_mask: u64 = if (n_vars == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(n_vars)) - 1;
        return (read_mask & all_mask) != all_mask;
    }

    pub fn eval_bool_memo(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        cur: []const ValueId,
        read_mask: u64,
    ) error{OutOfMemory}!EvalBoolResult {
        assert(entry < model.code.len);
        assert(cur.len <= max_mask_vars);
        if (!inv_mask_is_strict_subset(@intCast(cur.len), read_mask)) {
            return self.eval_bool(model, entry, env, cur, null);
        }
        var slot: u16 = 0;
        var key = value.Fp128.zero;
        var active = false;
        if (try self.probe_inv_memo(
            model,
            entry,
            &env.pool,
            cur,
            null,
            read_mask,
            &slot,
            &key,
            &active,
        )) |hit| return .{ .ok = hit };
        const res = try self.eval_bool(model, entry, env, cur, null);
        if (active and res == .ok and self.inv_memo_model == model) {
            self.inv_memo[slot] = .{
                .gen = self.inv_memo_gen,
                .key_fp = key,
                .entry = entry,
                .is_packed = false,
                .result = res.ok,
            };
        }
        return res;
    }

    pub fn eval_bool_packed_memo(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        env: *ModelEnv,
        pctx: *PackedExecCtx,
        read_mask: u64,
    ) error{OutOfMemory}!EvalBoolResult {
        const code = pctx.code orelse model.code;
        assert(entry < code.len);
        assert(pctx.schema.active);
        if (!inv_mask_is_strict_subset(pctx.schema.n_vars, read_mask)) {
            return self.eval_bool_packed(model, entry, env, pctx);
        }
        var slot: u16 = 0;
        var key = value.Fp128.zero;
        var active = false;
        if (try self.probe_inv_memo(
            model,
            entry,
            &env.pool,
            &.{},
            pctx,
            read_mask,
            &slot,
            &key,
            &active,
        )) |hit| return .{ .ok = hit };
        const res = try self.eval_bool_packed(model, entry, env, pctx);
        if (active and res == .ok and self.inv_memo_model == model and
            (pctx.pcode == null or self.inv_memo_pcode == pctx.pcode))
        {
            self.inv_memo[slot] = .{
                .gen = self.inv_memo_gen,
                .key_fp = key,
                .entry = entry,
                .is_packed = pctx.code != null,
                .result = res.ok,
            };
        }
        return res;
    }

    fn is_tail_call(self: *const VmExec, rc: *const RunCtx, def_id: u16, st: *const VmState) bool {
        assert(st.call_depth <= max_vm_calls);
        assert(st.pc < rc.code.len);
        if (st.call_depth == 0) return false;
        const top = self.calls[st.call_depth - 1];
        if (top.def_id != def_id or top.memo_active) return false;
        if (st.lp != top.lp_base or st.ep != top.ep_base or
            st.bp != top.bp_base or st.cp != top.cp_base or st.tp != top.tp_base) return false;
        var target = st.pc;
        for (0..3) |_| {
            const nxt = rc.code[target];
            if (nxt.op == .ret_def) return true;
            if (nxt.op != .jmp) return false;
            target = st.base + nxt.a;
        }
        return rc.code[target].op == .ret_def;
    }

    inline fn store_call0(
        self: *VmExec,
        rc: *const RunCtx,
        def_id: u16,
        primed_swap: bool,
        res: ValueId,
        st: *VmState,
    ) void {
        assert(def_id < rc.model.rec_defs.len and res != none);
        const def = rc.model.rec_defs[def_id];
        if (!def.is_pure or def.arity != 0 or def_id >= 64 or st.primed_swap_depth != 0) return;
        const bit = @as(u64, 1) << @intCast(def_id);
        if (!primed_swap) {
            self.call0_vals[def_id] = res;
            st.call0_mask |= bit;
        } else if (rc.acts == null and !rc.enabled_plain) {
            self.call0_primed_vals[def_id] = res;
            st.call0_primed_mask |= bit;
        }
    }

    inline fn apply_primed_swap(
        self: *const VmExec,
        rc: *RunCtx,
        def: CompiledDef,
        st: *const VmState,
    ) bool {
        assert(def.arity == 0);
        if (rc.packed_ctx) |pc| {
            if (pc.nxt_slots) |ns| {
                pc.cur_slots = ns;
                return true;
            }
            if (!def.is_pure or (def.read_cur_mask & ~st.nxt_packed_mask) != 0) return false;
            pc.cur_slots = self.nxt_packed[0..pc.schema.total_slots];
            return true;
        }
        if (rc.nxt) |nxt| {
            rc.cur = nxt;
            return true;
        }
        if (!def.is_pure or rc.n_vars > max_mask_vars) return false;
        var m = def.read_cur_mask;
        while (m != 0) {
            const vi: usize = @intCast(@ctz(m));
            m &= m - 1;
            if (vi >= rc.n_vars or self.nxt_buf[vi] == none) return false;
        }
        rc.cur = self.nxt_buf[0..rc.n_vars];
        return true;
    }

    noinline fn exec_call_def(
        self: *VmExec,
        rc_orig: *const RunCtx,
        rc: *RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(inst.a < rc.model.rec_defs.len);
        const def = rc.model.rec_defs[inst.a];
        if (def.entry == invalid_pc) return .fallback;
        const arity: usize = def.arity;
        assert(st.sp >= arity and def.num_locals >= arity);
        const primed_swap = inst.flags != 0;
        const prev_cur = rc.cur;
        const prev_cur_slots = if (rc.packed_ctx) |pc| pc.cur_slots else &.{};
        if (primed_swap) {
            if (arity != 0 or !self.apply_primed_swap(rc, def, st)) return .fallback;
        }
        const args = self.stack[st.sp - arity .. st.sp];
        var memo_active = false;
        var memo_slot: u16 = 0;
        var memo_key = value.Fp128.zero;
        if (def.is_pure) {
            if (try self.probe_rec_memo(
                rc,
                inst.a,
                def.read_cur_mask,
                args,
                &memo_slot,
                &memo_key,
                &memo_active,
            )) |hit| {
                if (primed_swap) {
                    rc.cur = prev_cur;
                    if (rc.packed_ctx) |pc| pc.cur_slots = prev_cur_slots;
                }
                self.store_call0(rc, inst.a, primed_swap, hit, st);
                st.sp -= arity;
                self.stack[st.sp] = hit;
                st.sp += 1;
                return null;
            }
        }
        const use_packed_rec = if (rc.packed_ctx) |pctx|
            pctx.code != null and rc.code.ptr == pctx.code.?.ptr and
                inst.a < pctx.rec_entries.len and pctx.rec_entries[inst.a] != invalid_pc
        else
            false;
        const target_entry: u32 = if (use_packed_rec)
            rc.packed_ctx.?.rec_entries[inst.a]
        else
            def.entry;
        if (arity > 0 and self.is_tail_call(rc, inst.a, st)) {
            @memcpy(self.locals[st.local_base..][0..arity], args);
            st.sp -= arity;
            if (def.num_locals > arity) {
                @memset(self.locals[st.local_base + arity .. st.local_base + def.num_locals], none);
            }
            st.base = target_entry;
            st.pc = target_entry;
            return null;
        }
        const new_local_base: u16 = if (st.call_depth == 0)
            @as(u16, max_unit_locals)
        else
            st.local_base + rc.model.rec_defs[self.calls[st.call_depth - 1].def_id].num_locals;
        if (st.call_depth >= max_vm_calls or
            @as(usize, new_local_base) + def.num_locals > max_vm_locals)
        {
            return .fallback;
        }
        self.calls[st.call_depth] = .{
            .ret_pc = st.pc,
            .prev_base = st.base,
            .prev_local_base = st.local_base,
            .def_id = inst.a,
            .lp_base = st.lp,
            .ep_base = st.ep,
            .bp_base = st.bp,
            .cp_base = st.cp,
            .tp_base = st.tp,
            .memo_active = memo_active,
            .memo_slot = memo_slot,
            .memo_key = memo_key,
            .primed_swap = primed_swap,
            .prev_cur = prev_cur,
            .prev_cur_slots = prev_cur_slots,
        };
        if (arity > 0) @memcpy(self.locals[new_local_base..][0..arity], args);
        st.sp -= arity;
        if (def.num_locals > arity) {
            @memset(self.locals[new_local_base + arity .. new_local_base + def.num_locals], none);
        }
        if (st.call_depth == 0 and !use_packed_rec) {
            rc.code = rc_orig.model.code;
            rc.spans = rc_orig.model.spans;
        }
        if (primed_swap) st.primed_swap_depth += 1;
        st.call_depth += 1;
        st.local_base = new_local_base;
        st.base = target_entry;
        st.pc = target_entry;
        return null;
    }

    noinline fn exec_ret_def(
        self: *VmExec,
        rc_orig: *const RunCtx,
        rc: *RunCtx,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!void {
        assert(st.call_depth > 0 and st.sp > 0);
        assert(cur_pc < rc.spans.len);
        st.call_depth -= 1;
        const fr = self.calls[st.call_depth];
        assert(st.lp == fr.lp_base and st.ep == fr.ep_base);
        assert(st.bp == fr.bp_base and st.cp == fr.cp_base and st.tp == fr.tp_base);
        if (fr.memo_active and self.rec_memo.len == rec_memo_size and
            self.rec_memo_model == rc.model)
        {
            const res = try normalize_const_memo_set(
                rc.pool,
                rc.model.rec_defs[fr.def_id].read_cur_mask == 0,
                self.stack[st.sp - 1],
            );
            self.stack[st.sp - 1] = res;
            if (!ValuePool.is_scratch(res)) {
                self.rec_memo[fr.memo_slot] = .{
                    .gen = self.rec_memo_gen,
                    .key_fp = fr.memo_key,
                    .def_id = fr.def_id,
                    .is_perm = true,
                    .result = res,
                };
            } else if (!rc.pool.has_lazy_above(res, 0)) {
                const mp = try self.ensure_rec_memo_pool(rc);
                if (mp.scratch_count() >= rec_memo_arena_cap) {
                    mp.reset_scratch();
                    self.rec_memo_gen +%= 1;
                    if (self.rec_memo_gen == 0) self.rec_memo_gen = 1;
                }
                const err_len = mp.err_msg.items.len;
                const cached = mp.clone_to_scratch_from(rc.pool, res) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => blk: {
                        mp.err_msg.shrinkRetainingCapacity(err_len);
                        break :blk none;
                    },
                };
                if (cached != none) {
                    self.rec_memo[fr.memo_slot] = .{
                        .gen = self.rec_memo_gen,
                        .key_fp = fr.memo_key,
                        .def_id = fr.def_id,
                        .is_perm = false,
                        .result = cached,
                        .local_epoch = rc.pool.scratch_epoch,
                        .local_pool = rc.pool,
                        .local_result = res,
                    };
                }
            }
        }
        if (fr.primed_swap) {
            assert(st.primed_swap_depth > 0);
            st.primed_swap_depth -= 1;
            rc.cur = fr.prev_cur;
            if (rc.packed_ctx) |pc| pc.cur_slots = fr.prev_cur_slots;
        }
        self.store_call0(rc, fr.def_id, fr.primed_swap, self.stack[st.sp - 1], st);
        st.pc = fr.ret_pc;
        st.base = fr.prev_base;
        st.local_base = fr.prev_local_base;
        if (st.call_depth == 0) {
            rc.code = rc_orig.code;
            rc.spans = rc_orig.spans;
        }
    }

    fn normalize_const_memo_set(
        pool: *ValuePool,
        is_const: bool,
        res: ValueId,
    ) error{OutOfMemory}!ValueId {
        assert(res != none and pool.consistent());
        if (!is_const or !pool.is_set(res)) return res;
        const tg = pool.tag(res);
        if (tg == .set_enum or tg == .interval or !pool.enumerable(res)) return res;
        const ks = pool.known_size(res);
        if (ks < 0 or ks > 128) return res;
        const err_len = pool.err_msg.items.len;
        return pool.elems(res) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => blk: {
                pool.err_msg.shrinkRetainingCapacity(err_len);
                break :blk res;
            },
        };
    }

    fn fail_outcome(self: *VmExec, st: StepStatus, span: NodeId) RunOutcome {
        assert(st != .ok);
        assert(span != invalid);
        if (st == .eval_failed) {
            self.err_node = span;
            return .eval_failed;
        }
        return .fallback;
    }

    fn bind_loop_val(
        self: *VmExec,
        pool: *ValuePool,
        val_slot: u16,
        arity: u8,
        elem: ValueId,
    ) StepStatus {
        assert(val_slot < max_vm_locals);
        assert(elem != none);
        self.locals[val_slot] = elem;
        if (arity == 0) return .ok;
        assert(@as(usize, val_slot) + 1 + arity <= max_vm_locals);
        if (pool.tag(elem) != .tuple or pool.fcn_len(elem) != arity) return .eval_failed;
        const kids = pool.kids_slice(elem);
        var k: usize = 0;
        while (k < arity) : (k += 1) self.locals[val_slot + 1 + k] = kids[k];
        return .ok;
    }

    inline fn exec_stack_op(
        self: *VmExec,
        comptime op: Op,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) bool {
        const sp = &st.sp;
        switch (op) {
            .load_const => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = rc.model.consts[inst.a];
                sp.* += 1;
            },
            .load_def_cache => {
                if (sp.* >= max_vm_stack) return false;
                const v = rc.def_cache.get(rc.model.def_keys[inst.a]) orelse return false;
                self.stack[sp.*] = v;
                sp.* += 1;
            },

            .load_local => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = self.locals[st.local_base + inst.a];
                sp.* += 1;
            },
            .store_local => {
                sp.* -= 1;
                self.locals[st.local_base + inst.a] = self.stack[sp.*];
            },
            .clear_locals => {
                if (inst.b > 0) @memset(self.locals[st.local_base + inst.a ..][0..inst.b], none);
            },
            .jmp_if_cached => {
                const v = self.locals[st.local_base + inst.a];
                if (v != none) {
                    if (sp.* >= max_vm_stack) return false;
                    self.stack[sp.*] = v;
                    sp.* += 1;
                    st.pc = st.base + inst.b;
                }
            },
            .load_or_call_thunk => {
                const v = self.locals[st.local_base + inst.a];
                if (v != none) {
                    if (sp.* >= max_vm_stack) return false;
                    self.stack[sp.*] = v;
                    sp.* += 1;
                } else {
                    if (st.tp >= max_vm_thunks) return false;
                    self.thunk_ret[st.tp] = @intCast(st.pc);
                    st.tp += 1;
                    st.pc = st.base + inst.b;
                }
            },
            .ret_thunk => {
                assert(st.tp > 0);
                st.tp -= 1;
                st.pc = self.thunk_ret[st.tp];
            },
            .pop => sp.* -= 1,
            .dup => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = self.stack[sp.* - 1];
                sp.* += 1;
            },
            else => unreachable,
        }
        return true;
    }

    fn read_cur_var_packed(
        self: *VmExec,
        pctx: *const PackedExecCtx,
        pool: *ValuePool,
        vi: u16,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(vi < pctx.schema.n_vars);
        assert(st.sp < max_vm_stack);
        const root = pctx.schema.var_roots[vi];
        const start = pctx.schema.var_slot_start[vi];
        if (pctx.schema.nodes[root].kind == .leaf) {
            self.stack[st.sp] = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                pctx.cur_slots[start],
            );
            st.sp += 1;
            return .ok;
        }
        const bit = @as(u64, 1) << @intCast(vi);
        if (st.primed_swap_depth == 0 and (st.mat_cur_mask & bit) != 0) {
            self.stack[st.sp] = self.mat_cur[vi];
            st.sp += 1;
            return .ok;
        }
        const v = packed_row.materialize_node(
            pctx.schema,
            pctx.leaves,
            pctx.wbuf,
            pool,
            root,
            pctx.cur_slots[start..],
        ) catch |err| return map_err(err);
        if (st.primed_swap_depth == 0) {
            self.mat_cur[vi] = v;
            st.mat_cur_mask |= bit;
        }
        self.stack[st.sp] = v;
        st.sp += 1;
        return .ok;
    }

    fn read_nxt_var_packed(
        self: *VmExec,
        pctx: *const PackedExecCtx,
        pool: *ValuePool,
        vi: u16,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(vi < pctx.schema.n_vars);
        assert(st.sp < max_vm_stack);
        const slots: []const packed_row.LeafId = if (pctx.nxt_slots) |ns| ns else blk: {
            if ((st.nxt_packed_mask & (@as(u64, 1) << @intCast(vi))) == 0) return .fallback;
            break :blk self.nxt_packed[0..pctx.schema.total_slots];
        };
        const root = pctx.schema.var_roots[vi];
        const start = pctx.schema.var_slot_start[vi];
        const v = packed_row.materialize_node(
            pctx.schema,
            pctx.leaves,
            pctx.wbuf,
            pool,
            root,
            slots[start..],
        ) catch |err| return map_err(err);
        self.stack[st.sp] = v;
        st.sp += 1;
        return .ok;
    }

    inline fn slots_for_var(
        self: *const VmExec,
        pctx: *const PackedExecCtx,
        vi: u16,
        is_nxt: bool,
        st: *const VmState,
    ) ?[]const packed_row.LeafId {
        assert(vi < pctx.schema.n_vars);
        assert(pctx.cur_slots.len == pctx.schema.total_slots);
        if (!is_nxt) return pctx.cur_slots;
        if (pctx.nxt_slots) |ns| return ns;
        if ((st.nxt_packed_mask & (@as(u64, 1) << @intCast(vi))) == 0) return null;
        return self.nxt_packed[0..pctx.schema.total_slots];
    }

    inline fn unpacked_var_val(
        self: *const VmExec,
        rc: RunCtx,
        vi: u16,
        is_nxt: bool,
    ) ?ValueId {
        assert(vi < rc.cur.len and rc.cur.len <= max_mask_vars);
        assert(rc.nxt == null or rc.nxt.?.len == rc.cur.len);
        if (!is_nxt) return rc.cur[vi];
        const v = if (rc.nxt) |nr| nr[vi] else self.nxt_buf[vi];
        return if (v == none) null else v;
    }

    noinline fn exec_load_cur_var_idx2_field(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        assert(inst.b < rc.model.field_names.len);
        const k2 = self.stack[st.sp - 1];
        const k1 = self.stack[st.sp - 2];
        const fld = rc.model.field_names[inst.b];
        const is_nxt = inst.flags != 0;
        st.sp -= 1;
        if (rc.packed_ctx) |pctx| {
            const slots = self.slots_for_var(pctx, inst.a, is_nxt, st) orelse return .fallback;
            if (pctx.schema.resolve_idx2_field_leaf_slot(rc.pool, inst.a, k1, k2, fld)) |slot| {
                self.stack[st.sp - 1] = packed_row.WorkerLeafBuf.val_of(
                    pctx.leaves,
                    pctx.wbuf,
                    slots[slot],
                );
                return .ok;
            }
            const r = if (is_nxt)
                try self.read_nxt_var_packed(pctx, rc.pool, inst.a, st)
            else
                try self.read_cur_var_packed(pctx, rc.pool, inst.a, st);
            if (r != .ok) return r;
            st.sp -= 1;
            const fv = self.stack[st.sp];
            const m1 = rc.pool.fcn_apply(fv, k1) catch |err| return map_err(err);
            const m2 = rc.pool.fcn_apply(m1, k2) catch |err| return map_err(err);
            self.stack[st.sp - 1] = rc.pool.record_field_fast(m2, fld) orelse
                (rc.pool.fcn_apply(
                    m2,
                    rc.pool.mk_str(fld) catch |err| return map_err(err),
                ) catch |err| return map_err(err));
            return .ok;
        }
        const fv = self.unpacked_var_val(rc, inst.a, is_nxt) orelse return .fallback;
        const m1 = rc.pool.fcn_apply(fv, k1) catch |err| return map_err(err);
        const m2 = rc.pool.fcn_apply(m1, k2) catch |err| return map_err(err);
        self.stack[st.sp - 1] = rc.pool.record_field_fast(m2, fld) orelse
            (rc.pool.fcn_apply(
                m2,
                rc.pool.mk_str(fld) catch |err| return map_err(err),
            ) catch |err| return map_err(err));
        return .ok;
    }

    noinline fn exec_check_cur_fcn(rc: RunCtx, vi: u16) StepStatus {
        assert(vi < max_mask_vars);
        assert(rc.pool.empty_set != none);
        if (rc.packed_ctx) |pctx| {
            const nd = pctx.schema.nodes[pctx.schema.var_roots[vi]];
            if (nd.kind == .fixed_fcn or nd.kind == .fixed_tuple or nd.kind == .fixed_record) {
                return .ok;
            }
            if (nd.kind == .bitset_set) return .fallback;
            const v = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                pctx.cur_slots[pctx.schema.var_slot_start[vi]],
            );
            return if (rc.pool.is_fcn_like(v)) .ok else .fallback;
        }
        return if (rc.pool.is_fcn_like(rc.cur[vi])) .ok else .fallback;
    }

    inline fn exec_bit_test_slot(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) StepStatus {
        const pctx = rc.packed_ctx.?;
        assert(inst.a < pctx.schema.total_slots);
        assert(st.sp <= max_vm_stack);
        if (st.sp >= max_vm_stack) return .fallback;
        const hit = inst.b != invalid_u16 and
            (pctx.cur_slots[inst.a] & (@as(packed_row.LeafId, 1) << @intCast(inst.b))) != 0;
        self.stack[st.sp] = rc.pool.mk_bool(hit != (inst.flags != 0));
        st.sp += 1;
        return .ok;
    }

    noinline fn exec_in_cur_bitset(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const pctx = rc.packed_ctx.?;
        assert(st.sp > 0);
        assert(inst.a < pctx.schema.n_vars);
        const elem = self.stack[st.sp - 1];
        const univ = pctx.schema.bitset_univ_of_var(inst.a).?;
        const b_opt = univ.lookup(rc.pool, elem) catch |err| return map_err(err);
        const hit = if (b_opt) |b| blk: {
            const start = pctx.schema.var_slot_start[inst.a];
            const cnt = pctx.schema.var_slot_count[inst.a];
            break :blk packed_row.BitsetUniv.test_bit(pctx.cur_slots[start..][0..cnt], b);
        } else false;
        self.stack[st.sp - 1] = rc.pool.mk_bool(hit != (inst.flags != 0));
        return .ok;
    }

    noinline fn exec_check_packed_type(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const pctx = rc.packed_ctx.?;
        const pc = pctx.pcode orelse return .fallback;
        assert(inst.a < pc.type_checks.len);
        assert(st.sp <= max_vm_stack);
        if (st.sp >= max_vm_stack) return .fallback;
        const tc = pc.type_checks[inst.a];
        const base = pctx.schema.var_slot_start[tc.var_idx];
        const slots = pc.type_slots[tc.slot_start..][0..tc.slot_len];
        const out = try eval_packed_type_slots(pctx, rc.pool, base, slots, null);
        return switch (out) {
            .hold => blk: {
                self.stack[st.sp] = rc.pool.mk_bool(inst.flags == 0);
                st.sp += 1;
                break :blk .ok;
            },
            .violated => blk: {
                self.stack[st.sp] = rc.pool.mk_bool(inst.flags != 0);
                st.sp += 1;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_check_packed_type_idx1(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const pctx = rc.packed_ctx.?;
        const pc = pctx.pcode orelse return .fallback;
        assert(inst.a < pc.type_checks.len and st.sp >= 1);
        const key = self.stack[st.sp - 1];
        const tc = pc.type_checks[inst.a];
        const root = pctx.schema.var_roots[tc.var_idx];
        const ki = pctx.schema.lookup_key(root, rc.pool, key) orelse return .eval_failed;
        const base: u16 = pctx.schema.var_slot_start[tc.var_idx] + ki * tc.child_stride;
        const slots = pc.type_slots[tc.slot_start..][0..tc.slot_len];
        const out = try eval_packed_type_slots(pctx, rc.pool, base, slots, null);
        return switch (out) {
            .hold => blk: {
                self.stack[st.sp - 1] = rc.pool.mk_bool(inst.flags == 0);
                break :blk .ok;
            },
            .violated => blk: {
                self.stack[st.sp - 1] = rc.pool.mk_bool(inst.flags != 0);
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    inline fn exec_load_schema_dom_idx1(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) StepStatus {
        const pctx = rc.packed_ctx.?;
        const pc = pctx.pcode orelse return .fallback;
        assert(inst.a < pctx.schema.n_vars and inst.b < pc.extra_consts.len);
        assert(st.sp >= 1);
        const root = pctx.schema.var_roots[inst.a];
        const key = self.stack[st.sp - 1];
        if (pctx.schema.lookup_key(root, rc.pool, key) == null) return .eval_failed;
        self.stack[st.sp - 1] = pc.extra_consts[inst.b];
        return .ok;
    }

    inline fn exec_var_load_op(
        self: *VmExec,
        comptime op: Op,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp <= max_vm_stack);
        assert(rc.pool.empty_set != none);
        switch (op) {
            .load_cur_var => {
                if (st.sp >= max_vm_stack) return .fallback;
                if (rc.packed_ctx) |pctx| {
                    return self.read_cur_var_packed(pctx, rc.pool, inst.a, st);
                }
                self.stack[st.sp] = rc.cur[inst.a];
                st.sp += 1;
                return .ok;
            },
            .load_nxt_var => {
                if (st.sp >= max_vm_stack) return .fallback;
                if (rc.packed_ctx) |pctx| {
                    return self.read_nxt_var_packed(pctx, rc.pool, inst.a, st);
                }
                const v = if (rc.nxt) |nr| nr[inst.a] else self.nxt_buf[inst.a];
                if (v == none) return .fallback;
                self.stack[st.sp] = v;
                st.sp += 1;
                return .ok;
            },
            .load_cur_var_idx1 => return self.exec_load_var_idx1(rc, inst.a, inst.flags != 0, st),
            .load_cur_var_idx2 => return self.exec_load_var_idx2(rc, inst.a, inst.flags, st),
            .load_cur_var_field => {
                return self.exec_load_var_field(rc, inst.a, inst.b, inst.flags != 0, st);
            },
            .load_cur_var_idx1_field => {
                return self.exec_load_var_idx1_field(rc, inst.a, inst.b, inst.flags != 0, st);
            },
            .load_cur_var_idx2_field => return self.exec_load_cur_var_idx2_field(rc, inst, st),
            .load_cur_slot => {
                if (st.sp >= max_vm_stack) return .fallback;
                const pctx = rc.packed_ctx.?;
                self.stack[st.sp] = packed_row.WorkerLeafBuf.val_of(
                    pctx.leaves,
                    pctx.wbuf,
                    pctx.cur_slots[inst.a],
                );
                st.sp += 1;
                return .ok;
            },
            .check_cur_fcn => return exec_check_cur_fcn(rc, inst.a),
            .bit_test_slot => return self.exec_bit_test_slot(rc, inst, st),
            .in_cur_bitset => return self.exec_in_cur_bitset(rc, inst, st),
            .check_packed_type => return self.exec_check_packed_type(rc, inst, st),
            .check_packed_type_idx1 => return self.exec_check_packed_type_idx1(rc, inst, st),
            .load_packed_const => {
                if (st.sp >= max_vm_stack) return .fallback;
                const pc = rc.packed_ctx.?.pcode orelse return .fallback;
                self.stack[st.sp] = pc.extra_consts[inst.a];
                st.sp += 1;
                return .ok;
            },
            .load_schema_dom_idx1 => return self.exec_load_schema_dom_idx1(rc, inst, st),
            else => unreachable,
        }
    }

    inline fn exec_load_var_idx1(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        is_nxt: bool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1);
        const key = self.stack[st.sp - 1];
        if (rc.packed_ctx) |pctx| {
            const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
            const schema = pctx.schema;
            const root = schema.var_roots[vi];
            const start = schema.var_slot_start[vi];
            if (schema.nodes[root].kind != .leaf) {
                const d = schema.lookup_key(root, rc.pool, key) orelse return .eval_failed;
                const step = schema.child_at(root, d);
                if (schema.nodes[step.child_node].kind == .leaf) {
                    self.stack[st.sp - 1] = packed_row.WorkerLeafBuf.val_of(
                        pctx.leaves,
                        pctx.wbuf,
                        slots[start + step.rel_slot],
                    );
                    return .ok;
                }
                self.stack[st.sp - 1] = packed_row.materialize_node(
                    schema,
                    pctx.leaves,
                    pctx.wbuf,
                    rc.pool,
                    step.child_node,
                    slots[start + step.rel_slot ..],
                ) catch |err| return map_err(err);
                return .ok;
            }
            const leaf_v = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                slots[start],
            );
            return self.apply_one_val(rc.pool, leaf_v, key, &st.sp);
        }
        const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
        return self.apply_one_val(rc.pool, fv, key, &st.sp);
    }

    noinline fn exec_load_var_pair(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        is_nxt: bool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        assert(rc.pool.empty_set != none);
        const k2 = self.stack[st.sp - 1];
        const k1 = self.stack[st.sp - 2];
        if (rc.packed_ctx) |pctx| {
            const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
            const schema = pctx.schema;
            const root = schema.var_roots[vi];
            const start = schema.var_slot_start[vi];
            if (schema.nodes[root].kind == .fixed_fcn) {
                if (schema.lookup_key_pair(root, rc.pool, k1, k2)) |d| {
                    const step = schema.child_at(root, d);
                    const off = start + step.rel_slot;
                    st.sp -= 1;
                    self.stack[st.sp - 1] = if (schema.nodes[step.child_node].kind == .leaf)
                        packed_row.WorkerLeafBuf.val_of(pctx.leaves, pctx.wbuf, slots[off])
                    else
                        packed_row.materialize_node(
                            schema,
                            pctx.leaves,
                            pctx.wbuf,
                            rc.pool,
                            step.child_node,
                            slots[off..],
                        ) catch |err| return map_err(err);
                    return .ok;
                }
                const pair = rc.pool.mk_tuple(&.{ k1, k2 }) catch |err| return map_err(err);
                st.sp -= 1;
                self.stack[st.sp - 1] = pair;
                return self.exec_load_var_idx1(rc, vi, is_nxt, st);
            }
            if (schema.nodes[root].kind == .leaf) {
                const leaf_v = packed_row.WorkerLeafBuf.val_of(
                    pctx.leaves,
                    pctx.wbuf,
                    slots[start],
                );
                if (rc.pool.fcn_apply_pair_fast(leaf_v, k1, k2)) |r| {
                    st.sp -= 1;
                    self.stack[st.sp - 1] = r;
                    return .ok;
                }
                const pair = rc.pool.mk_tuple(&.{ k1, k2 }) catch |err| return map_err(err);
                st.sp -= 1;
                return self.apply_one_val(rc.pool, leaf_v, pair, &st.sp);
            }
            const pair = rc.pool.mk_tuple(&.{ k1, k2 }) catch |err| return map_err(err);
            st.sp -= 1;
            self.stack[st.sp - 1] = pair;
            return self.exec_load_var_idx1(rc, vi, is_nxt, st);
        }
        const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
        if (rc.pool.fcn_apply_pair_fast(fv, k1, k2)) |r| {
            st.sp -= 1;
            self.stack[st.sp - 1] = r;
            return .ok;
        }
        const pair = rc.pool.mk_tuple(&.{ k1, k2 }) catch |err| return map_err(err);
        st.sp -= 1;
        return self.apply_one_val(rc.pool, fv, pair, &st.sp);
    }

    inline fn exec_load_var_idx2(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        flags: u8,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        const is_nxt = (flags & 1) != 0;
        if ((flags & 2) != 0) return self.exec_load_var_pair(rc, vi, is_nxt, st);
        const k2 = self.stack[st.sp - 1];
        const k1 = self.stack[st.sp - 2];
        if (rc.packed_ctx) |pctx| {
            const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
            const schema = pctx.schema;
            const root = schema.var_roots[vi];
            const start = schema.var_slot_start[vi];
            if (schema.nodes[root].kind != .leaf) {
                const d1 = schema.lookup_key(root, rc.pool, k1) orelse return .eval_failed;
                const s1 = schema.child_at(root, d1);
                if (schema.nodes[s1.child_node].kind != .leaf) {
                    const d2 = schema.lookup_key(s1.child_node, rc.pool, k2) orelse
                        return .eval_failed;
                    const s2 = schema.child_at(s1.child_node, d2);
                    const off = start + s1.rel_slot + s2.rel_slot;
                    st.sp -= 1;
                    if (schema.nodes[s2.child_node].kind == .leaf) {
                        self.stack[st.sp - 1] = packed_row.WorkerLeafBuf.val_of(
                            pctx.leaves,
                            pctx.wbuf,
                            slots[off],
                        );
                        return .ok;
                    }
                    self.stack[st.sp - 1] = packed_row.materialize_node(
                        schema,
                        pctx.leaves,
                        pctx.wbuf,
                        rc.pool,
                        s2.child_node,
                        slots[off..],
                    ) catch |err| return map_err(err);
                    return .ok;
                }
                const mid = packed_row.WorkerLeafBuf.val_of(
                    pctx.leaves,
                    pctx.wbuf,
                    slots[start + s1.rel_slot],
                );
                st.sp -= 1;
                return self.apply_one_val(rc.pool, mid, k2, &st.sp);
            }
            const leaf_v = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                slots[start],
            );
            return self.apply_two_vals(rc.pool, leaf_v, k1, k2, &st.sp);
        }
        const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
        return self.apply_two_vals(rc.pool, fv, k1, k2, &st.sp);
    }

    inline fn exec_load_var_field(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        fi: u16,
        is_nxt: bool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp < max_vm_stack);
        assert(fi < rc.model.field_names.len);
        const fname = rc.model.field_names[fi];
        if (rc.packed_ctx) |pctx| {
            const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
            const schema = pctx.schema;
            const root = schema.var_roots[vi];
            const start = schema.var_slot_start[vi];
            if (schema.nodes[root].kind == .fixed_record) {
                const d = schema.lookup_field(root, fname) orelse return .eval_failed;
                const step = schema.child_at(root, d);
                const off = start + step.rel_slot;
                self.stack[st.sp] = if (schema.nodes[step.child_node].kind == .leaf)
                    packed_row.WorkerLeafBuf.val_of(pctx.leaves, pctx.wbuf, slots[off])
                else
                    packed_row.materialize_node(
                        schema,
                        pctx.leaves,
                        pctx.wbuf,
                        rc.pool,
                        step.child_node,
                        slots[off..],
                    ) catch |err| return map_err(err);
                st.sp += 1;
                return .ok;
            }
            const st_r = if (is_nxt)
                try self.read_nxt_var_packed(pctx, rc.pool, vi, st)
            else
                try self.read_cur_var_packed(pctx, rc.pool, vi, st);
            if (st_r != .ok) return st_r;
            return self.apply_field_top(rc.model, fi, rc.pool, &st.sp);
        }
        const fv = self.unpacked_var_val(rc, vi, is_nxt) orelse return .fallback;
        self.stack[st.sp] = fv;
        st.sp += 1;
        return self.apply_field_top(rc.model, fi, rc.pool, &st.sp);
    }

    inline fn exec_load_var_idx1_field(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        fi: u16,
        is_nxt: bool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1);
        assert(fi < rc.model.field_names.len);
        const key = self.stack[st.sp - 1];
        const fname = rc.model.field_names[fi];
        if (rc.packed_ctx) |pctx| {
            const slots = self.slots_for_var(pctx, vi, is_nxt, st) orelse return .fallback;
            const schema = pctx.schema;
            const root = schema.var_roots[vi];
            const start = schema.var_slot_start[vi];
            if (schema.nodes[root].kind != .leaf) {
                const d1 = schema.lookup_key(root, rc.pool, key) orelse return .eval_failed;
                const s1 = schema.child_at(root, d1);
                if (schema.nodes[s1.child_node].kind == .fixed_record) {
                    const d2 = schema.lookup_field(s1.child_node, fname) orelse
                        return .eval_failed;
                    const s2 = schema.child_at(s1.child_node, d2);
                    const off = start + s1.rel_slot + s2.rel_slot;
                    self.stack[st.sp - 1] = if (schema.nodes[s2.child_node].kind == .leaf)
                        packed_row.WorkerLeafBuf.val_of(
                            pctx.leaves,
                            pctx.wbuf,
                            slots[off],
                        )
                    else
                        packed_row.materialize_node(
                            schema,
                            pctx.leaves,
                            pctx.wbuf,
                            rc.pool,
                            s2.child_node,
                            slots[off..],
                        ) catch |err| return map_err(err);
                    return .ok;
                }
            }
        }
        const r1 = try self.exec_load_var_idx1(rc, vi, is_nxt, st);
        if (r1 != .ok) return r1;
        return self.apply_field_top(rc.model, fi, rc.pool, &st.sp);
    }

    inline fn apply_one_val(
        self: *VmExec,
        pool: *ValuePool,
        f: ValueId,
        arg: ValueId,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1);
        assert(f != none and arg != none);
        if (pool.fcn_apply_fast(f, arg)) |r| {
            self.stack[sp.* - 1] = r;
            return .ok;
        }
        if (pool.tag(f) == .lazy_fcn) return .fallback;
        self.stack[sp.* - 1] = pool.fcn_apply(f, arg) catch |err| return map_err(err);
        return .ok;
    }

    inline fn apply_two_vals(
        self: *VmExec,
        pool: *ValuePool,
        f: ValueId,
        k1: ValueId,
        k2: ValueId,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(f != none and k1 != none);
        const mid = pool.fcn_apply_fast(f, k1) orelse blk: {
            if (pool.tag(f) == .lazy_fcn) return .fallback;
            break :blk pool.fcn_apply(f, k1) catch |err| return map_err(err);
        };
        sp.* -= 1;
        return self.apply_one_val(pool, mid, k2, sp);
    }

    inline fn apply_field_top(
        self: *VmExec,
        model: *const CompiledModel,
        fi: u16,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1);
        assert(fi < model.field_names.len);
        const rec = self.stack[sp.* - 1];
        if (pool.record_field_fast(rec, model.field_names[fi])) |v| {
            self.stack[sp.* - 1] = v;
            return .ok;
        }
        return self.exec_field_access_slow(model, fi, pool, sp);
    }

    inline fn next_bitset_desc_bit(
        pctx: *const PackedExecCtx,
        desc_idx: u16,
        start_bit: u16,
    ) ?u16 {
        assert(desc_idx < pctx.bitset_descs.len);
        const d = pctx.bitset_descs[desc_idx];
        assert(d.vi < pctx.schema.n_vars);
        const start = pctx.schema.var_slot_start[d.vi];
        const cnt = pctx.schema.var_slot_count[d.vi];
        const words = pctx.cur_slots[start..][0..cnt];
        if (d.mask_off != invalid_u16) {
            return packed_row.BitsetUniv.next_set_bit_masked(
                words,
                pctx.bitset_masks[d.mask_off..][0..cnt],
                start_bit,
            );
        }
        return packed_row.BitsetUniv.next_set_bit(words, start_bit);
    }

    noinline fn backtrack_bitset_step(
        pctx: *const PackedExecCtx,
        c: *ChoicePoint,
        cp: *usize,
    ) ValueId {
        const desc_idx: u16 = @intCast(c.set_c);
        assert(desc_idx < pctx.bitset_descs.len);
        assert(cp.* > 0);
        const vi = pctx.bitset_descs[desc_idx].vi;
        const univ = pctx.schema.bitset_univ_of_var(vi).?;
        const sv = univ.elems[c.idx];
        if (next_bitset_desc_bit(pctx, desc_idx, @intCast(c.idx + 1))) |nb| {
            c.idx = nb;
        } else {
            cp.* -= 1;
        }
        return sv;
    }

    noinline fn backtrack(
        self: *VmExec,
        rc: RunCtx,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(st.cp <= max_vm_cps);
        assert(st.n_assigned <= max_mask_vars);
        if (st.cp == 0) {
            if (rc.packed_ctx == null) {
                while (st.n_assigned > 0) {
                    st.n_assigned -= 1;
                    self.nxt_buf[self.trail[st.n_assigned]] = none;
                }
            } else {
                st.n_assigned = 0;
                st.nxt_packed_mask = 0;
            }
            return if (rc.enabled_vars != null or rc.enabled_plain)
                .{ .bool_v = false }
            else
                .action_done;
        }
        const c = &self.cps[st.cp - 1];
        while (st.n_assigned > c.trail_len) {
            st.n_assigned -= 1;
            const vi = self.trail[st.n_assigned];
            if (rc.packed_ctx) |pctx| {
                const start = pctx.schema.var_slot_start[vi];
                const cnt = pctx.schema.var_slot_count[vi];
                @memcpy(self.nxt_packed[start..][0..cnt], pctx.cur_slots[start..][0..cnt]);
                st.nxt_packed_mask &= ~(@as(u64, 1) << @intCast(vi));
            } else {
                self.nxt_buf[vi] = none;
            }
        }
        st.sp = c.sp;
        st.lp = c.lp;
        st.ep = c.ep;
        st.bp = c.bp;
        st.tp = c.tp;
        value.truncate_list(&self.build_buf, 0);
        value.truncate_list(&self.build_keys, 0);
        if (c.kind == .disj) {
            st.pc = c.alt_pc;
            st.cp -= 1;
            return null;
        }
        const v: ValueId = switch (c.kind) {
            .iter_intv, .assign_intv => blk: {
                const iv = rc.pool.mk_int(c.cur_i) catch |err| {
                    return self.fail_outcome(try map_err(err), span);
                };
                if (c.cur_i < c.hi_i) c.cur_i += 1 else st.cp -= 1;
                break :blk iv;
            },
            .iter_set, .assign_set => blk: {
                const sv = rc.pool.elem_at(c.set_c, c.idx);
                c.idx += 1;
                if (c.idx >= c.len) st.cp -= 1;
                break :blk sv;
            },
            .iter_fcn_dom => blk: {
                const sv = rc.pool.kid(c.set_c, c.idx);
                c.idx += 1;
                if (c.idx >= c.len) st.cp -= 1;
                break :blk sv;
            },
            .iter_rec_dom => blk: {
                const sv = rc.pool.mk_str(rc.pool.kid(c.set_c, c.idx)) catch |err| {
                    return self.fail_outcome(try map_err(err), span);
                };
                c.idx += 1;
                if (c.idx >= c.len) st.cp -= 1;
                break :blk sv;
            },
            .iter_bitset => backtrack_bitset_step(rc.packed_ctx.?, c, &st.cp),
            .iter_powerset => try self.backtrack_powerset_step(rc, c, &st.cp, span) orelse
                return .eval_failed,
            .disj => unreachable,
        };
        st.pc = c.alt_pc;
        if (c.kind == .iter_intv or c.kind == .iter_set or c.kind == .iter_fcn_dom or
            c.kind == .iter_rec_dom or c.kind == .iter_bitset or c.kind == .iter_powerset)
        {
            const bs = self.bind_loop_val(rc.pool, c.slot_or_var, c.arity, v);
            if (bs != .ok) return self.fail_outcome(bs, span);
        } else if (rc.packed_ctx) |pctx| {
            const ar = try self.exec_assign_nxt_packed(rc.pool, pctx, c.slot_or_var, v, st);
            if (ar != .val) return if (ar == .eval_failed)
                self.fail_outcome(.eval_failed, span)
            else
                ar;
        } else {
            self.nxt_buf[c.slot_or_var] = v;
            self.trail[st.n_assigned] = @intCast(c.slot_or_var);
            st.n_assigned += 1;
        }
        return null;
    }

    inline fn exec_except_var_dispatch(
        self: *VmExec,
        comptime op: Op,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(cur_pc < rc.spans.len);
        assert(st.sp <= max_vm_stack);
        switch (op) {
            .except_var_begin => {
                if (inst.flags == 1 and !self.check_var_dom_eq_packed(rc, inst.a, st)) {
                    st.pc = st.base + inst.b;
                    return null;
                }
                const r = self.exec_except_var_begin(rc, inst.a, st);
                if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
            },
            .except_var_step => {
                const r = try self.exec_except_var_step(rc, inst, st);
                if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
            },
            .except_var_slot => {
                const pctx = rc.packed_ctx.?;
                assert(self.except_packed and inst.c < 16);
                self.except_leaf_depth = 0;
                self.except_nodes[inst.c] = invalid_u16;
                self.except_slots[inst.c] = inst.b;
                if (inst.flags == 1) {
                    const dst = self.except_dst(pctx);
                    self.locals[st.local_base + inst.a] = packed_row.WorkerLeafBuf.val_of(
                        pctx.leaves,
                        pctx.wbuf,
                        dst[inst.b],
                    );
                }
            },
            .except_var_write => {
                const r = try self.exec_except_var_write(rc, inst, st);
                if (r != .ok) return self.fail_outcome(r, rc.spans[cur_pc]);
            },
            .except_var_end => {
                const res = try self.exec_except_var_end(rc, inst.a, st);
                if (res == .fallback) return .fallback;
                if (res == .eval_failed) {
                    self.err_node = rc.spans[cur_pc];
                    return .eval_failed;
                }
                if (res == .action_done) return self.backtrack(rc, rc.spans[cur_pc], st);
            },
            else => unreachable,
        }
        return null;
    }

    inline fn exec_action_op(
        self: *VmExec,
        comptime op: Op,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        const span = rc.spans[cur_pc];
        switch (op) {
            .guard_check => {
                st.sp -= 1;
                const v = self.stack[st.sp];
                if (!ValuePool.is_bool(v)) return self.fail_outcome(.eval_failed, span);
                if (v == value.false_id) return self.backtrack(rc, span, st);
            },
            .assign_nxt => {
                const res = if (inst.flags != 0)
                    try self.exec_assign_nxt_rec(rc, inst, st)
                else blk: {
                    st.sp -= 1;
                    const val = self.stack[st.sp];
                    break :blk if (rc.packed_ctx) |pctx|
                        try self.exec_assign_nxt_packed(rc.pool, pctx, inst.a, val, st)
                    else
                        try self.exec_assign_nxt(rc.pool, inst.a, val, &st.n_assigned);
                };
                if (res == .fallback) return .fallback;
                if (res == .eval_failed) return self.fail_outcome(.eval_failed, span);
                if (res == .action_done) return self.backtrack(rc, span, st);
            },
            .unchanged_var => {
                const res = if (rc.packed_ctx) |pctx|
                    self.exec_unchanged_packed(pctx, inst.a, st)
                else
                    try self.exec_assign_nxt(rc.pool, inst.a, rc.cur[inst.a], &st.n_assigned);
                if (res == .eval_failed) return self.fail_outcome(.eval_failed, span);
                if (res == .action_done) return self.backtrack(rc, span, st);
            },
            .unchanged_mask => {
                const res = self.exec_unchanged_mask_packed(rc.packed_ctx.?, inst, st);
                if (res == .action_done) return self.backtrack(rc, span, st);
            },
            .choice_disj => {
                if (st.cp >= max_vm_cps) return .fallback;
                self.cps[st.cp] = .{
                    .kind = .disj,
                    .alt_pc = @intCast(st.base + inst.a),
                    .trail_len = st.n_assigned,
                    .sp = @intCast(st.sp),
                    .lp = @intCast(st.lp),
                    .ep = @intCast(st.ep),
                    .bp = @intCast(st.bp),
                    .tp = @intCast(st.tp),
                };
                st.cp += 1;
            },
            .choice_iter_init => return self.exec_choice_iter_init(rc, inst, span, st),
            .choice_iter_bitset => return self.exec_choice_iter_bitset(rc, inst, span, st),
            .choice_powerset_init => return self.exec_choice_powerset_init(rc, inst, span, st),
            .assign_nxt_set_add => return self.exec_assign_nxt_set_add(rc, inst, span, st),
            .assign_nxt_in => return self.exec_assign_nxt_in(rc, inst, span, st),
            .emit_action => return self.exec_emit_action(rc, span, st),
            else => unreachable,
        }
        return null;
    }

    noinline fn exec_emit_action(
        self: *VmExec,
        rc: RunCtx,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(span != invalid);
        assert(st.n_assigned <= rc.n_vars);
        if (rc.enabled_plain) return .{ .bool_v = true };
        if (st.n_assigned != rc.n_vars) return .fallback;
        if (rc.enabled_vars) |evars| {
            var changed = false;
            for (evars) |vi| {
                const cv = rc.cur[vi];
                const nv = self.nxt_buf[vi];
                if (cv == nv) continue;
                const eq = rc.pool.value_eq(cv, nv) catch |err| {
                    return self.fail_outcome(try map_err(err), span);
                };
                if (!eq) {
                    changed = true;
                    break;
                }
            }
            if (changed) return .{ .bool_v = true };
            return self.backtrack(rc, span, st);
        }
        if (rc.packed_ctx) |pctx| {
            try pctx.out_packed_rows.?.appendSlice(
                pctx.out_packed_gpa orelse rc.pool.gpa,
                self.nxt_packed[0..pctx.schema.total_slots],
            );
            try rc.acts.?.append(rc.pool.gpa, rc.action_id);
            while (st.cp > 0 and self.cps[st.cp - 1].trail_len == rc.n_vars) st.cp -= 1;
            if (st.cp == 0) return .action_done;
            return self.backtrack(rc, span, st);
        }
        try rc.rows.?.appendSlice(rc.pool.gpa, self.nxt_buf[0..rc.n_vars]);
        try rc.acts.?.append(rc.pool.gpa, rc.action_id);
        while (st.cp > 0 and self.cps[st.cp - 1].trail_len == rc.n_vars) st.cp -= 1;
        return self.backtrack(rc, span, st);
    }

    noinline fn exec_choice_iter_bitset(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(span != invalid);
        const pctx = rc.packed_ctx.?;
        const desc_idx = inst.b;
        assert(desc_idx < pctx.bitset_descs.len);
        const vi = pctx.bitset_descs[desc_idx].vi;
        const univ = pctx.schema.bitset_univ_of_var(vi).?;
        const first_b = next_bitset_desc_bit(pctx, desc_idx, 0) orelse
            return self.backtrack(rc, span, st);
        const bs = self.bind_loop_val(rc.pool, inst.a, inst.flags, univ.elems[first_b]);
        if (bs != .ok) return self.fail_outcome(bs, span);
        if (next_bitset_desc_bit(pctx, desc_idx, first_b + 1)) |next_b| {
            if (st.cp >= max_vm_cps) return .fallback;
            self.cps[st.cp] = .{
                .kind = .iter_bitset,
                .alt_pc = @intCast(st.pc),
                .trail_len = st.n_assigned,
                .sp = @intCast(st.sp),
                .lp = @intCast(st.lp),
                .ep = @intCast(st.ep),
                .bp = @intCast(st.bp),
                .tp = @intCast(st.tp),
                .slot_or_var = inst.a,
                .arity = inst.flags,
                .set_c = desc_idx,
                .idx = next_b,
            };
            st.cp += 1;
        }
        return null;
    }

    noinline fn exec_assign_nxt_set_add(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(span != invalid);
        const vi = inst.a;
        const is_const = (inst.flags & 1) != 0;
        const is_del = (inst.flags & 2) != 0;
        if (is_const) {
            const pctx = rc.packed_ctx.?;
            assert(vi < pctx.schema.n_vars);
            return self.exec_assign_bitset_bit(rc, pctx, vi, inst.b, is_del, span, st);
        }
        assert(st.sp > 0);
        st.sp -= 1;
        const elem = self.stack[st.sp];
        if (rc.packed_ctx) |pctx| {
            if (pctx.schema.bitset_univ_of_var(vi)) |univ| {
                const b_opt = univ.lookup(rc.pool, elem) catch |err| {
                    return self.fail_outcome(try map_err(err), span);
                };
                if (b_opt) |b| {
                    return self.exec_assign_bitset_bit(rc, pctx, vi, b, is_del, span, st);
                }
                if (is_del) {
                    return self.exec_assign_bitset_bit(
                        rc,
                        pctx,
                        vi,
                        packed_row.BitsetUniv.bit_none,
                        true,
                        span,
                        st,
                    );
                }
                pctx.shape_mismatch = true;
                pctx.mismatch_var_mask |= (@as(u64, 1) << @intCast(vi));
                return .fallback;
            }
        }
        return self.exec_assign_set_add_slow(rc, vi, elem, is_del, span, st);
    }

    noinline fn exec_assign_bitset_bit(
        self: *VmExec,
        rc: RunCtx,
        pctx: *PackedExecCtx,
        vi: u16,
        b: u16,
        is_del: bool,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(vi < pctx.schema.n_vars);
        assert(span != invalid);
        const start = pctx.schema.var_slot_start[vi];
        const cnt = pctx.schema.var_slot_count[vi];
        const no_bit = b == packed_row.BitsetUniv.bit_none;
        const wi: usize = if (no_bit) 0 else (b >> 5);
        const mask: packed_row.LeafId = if (no_bit)
            0
        else
            (@as(packed_row.LeafId, 1) << @intCast(b & 31));
        const vbit = @as(u64, 1) << @intCast(vi);
        if ((st.nxt_packed_mask & vbit) == 0) {
            if (!no_bit) {
                self.nxt_packed[start + wi] = if (is_del)
                    (pctx.cur_slots[start + wi] & ~mask)
                else
                    (pctx.cur_slots[start + wi] | mask);
            }
            st.nxt_packed_mask |= vbit;
            self.trail[st.n_assigned] = @intCast(vi);
            st.n_assigned += 1;
            return null;
        }
        for (0..cnt) |k| {
            const cur_w = pctx.cur_slots[start + k];
            const want = if (!no_bit and k == wi)
                (if (is_del) (cur_w & ~mask) else (cur_w | mask))
            else
                cur_w;
            if (self.nxt_packed[start + k] != want) return self.backtrack(rc, span, st);
        }
        return null;
    }

    noinline fn exec_assign_set_add_slow(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        elem: ValueId,
        is_del: bool,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(elem != none and span != invalid);
        const cur_v: ValueId = if (rc.packed_ctx) |pctx| blk: {
            const r = try self.read_cur_var_packed(pctx, rc.pool, vi, st);
            if (r != .ok) return self.fail_outcome(r, span);
            st.sp -= 1;
            break :blk self.stack[st.sp];
        } else rc.cur[vi];
        const s1 = rc.pool.mk_set_raw(&.{elem}) catch |err| {
            return self.fail_outcome(try map_err(err), span);
        };
        const uval = (if (is_del)
            stdlib.set_difference(rc.pool, cur_v, s1)
        else
            stdlib.set_union(rc.pool, cur_v, s1)) catch |err| {
            return self.fail_outcome(try map_err(err), span);
        };
        const res = if (rc.packed_ctx) |pctx|
            try self.exec_assign_nxt_packed(rc.pool, pctx, vi, uval, st)
        else
            try self.exec_assign_nxt(rc.pool, vi, uval, &st.n_assigned);
        if (res == .fallback) return .fallback;
        if (res == .eval_failed) return self.fail_outcome(.eval_failed, span);
        if (res == .action_done) return self.backtrack(rc, span, st);
        return null;
    }

    noinline fn exec_choice_domain_init(
        self: *VmExec,
        rc: RunCtx,
        slot: u16,
        arity: u8,
        obj: ValueId,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(span != invalid and obj != none);
        const pool = rc.pool;
        const eo = pool.get(obj);
        if (eo.tag == .tuple) {
            if (eo.n == 0) return self.backtrack(rc, span, st);
            const first = pool.mk_int(1) catch |err| {
                return self.fail_outcome(try map_err(err), span);
            };
            const bs = self.bind_loop_val(pool, slot, arity, first);
            if (bs != .ok) return self.fail_outcome(bs, span);
            if (eo.n > 1) {
                if (st.cp >= max_vm_cps) return .fallback;
                self.cps[st.cp] = .{
                    .kind = .iter_intv,
                    .alt_pc = @intCast(st.pc),
                    .trail_len = st.n_assigned,
                    .sp = @intCast(st.sp),
                    .lp = @intCast(st.lp),
                    .ep = @intCast(st.ep),
                    .bp = @intCast(st.bp),
                    .tp = @intCast(st.tp),
                    .slot_or_var = slot,
                    .arity = arity,
                    .cur_i = 2,
                    .hi_i = @intCast(eo.n),
                };
                st.cp += 1;
            }
            return null;
        }
        if ((eo.tag == .fcn and eo.deep) or eo.tag == .record) {
            if (eo.n == 0) return self.backtrack(rc, span, st);
            const first = if (eo.tag == .fcn)
                pool.kid(obj, 0)
            else
                pool.mk_str(pool.kid(obj, 0)) catch |err| {
                    return self.fail_outcome(try map_err(err), span);
                };
            const bs = self.bind_loop_val(pool, slot, arity, first);
            if (bs != .ok) return self.fail_outcome(bs, span);
            if (eo.n > 1) {
                if (st.cp >= max_vm_cps) return .fallback;
                self.cps[st.cp] = .{
                    .kind = if (eo.tag == .fcn) .iter_fcn_dom else .iter_rec_dom,
                    .alt_pc = @intCast(st.pc),
                    .trail_len = st.n_assigned,
                    .sp = @intCast(st.sp),
                    .lp = @intCast(st.lp),
                    .ep = @intCast(st.ep),
                    .bp = @intCast(st.bp),
                    .tp = @intCast(st.tp),
                    .slot_or_var = slot,
                    .arity = arity,
                    .set_c = obj,
                    .idx = 1,
                    .len = eo.n,
                };
                st.cp += 1;
            }
            return null;
        }
        const dom = pool.domain(obj) catch |err| return self.fail_outcome(try map_err(err), span);
        self.stack[st.sp] = dom;
        st.sp += 1;
        return self.exec_choice_iter_init(
            rc,
            .{ .op = .choice_iter_init, .flags = arity, .a = slot },
            span,
            st,
        );
    }

    noinline fn exec_choice_iter_init(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(st.sp > 0);
        assert(span != invalid);
        st.sp -= 1;
        const s = self.stack[st.sp];
        const arity: u8 = inst.flags & ~domain_loop_flag;
        if ((inst.flags & domain_loop_flag) != 0) {
            return self.exec_choice_domain_init(rc, inst.a, arity, s, span, st);
        }
        const pool = rc.pool;
        if (!pool.is_set(s)) {
            self.err_node = span;
            return .eval_failed;
        }
        if (pool.tag(s) == .interval) {
            const lo = pool.get(s).i;
            const hi = pool.interval_hi(s);
            if (hi < lo) return self.backtrack(rc, span, st);
            const first = pool.mk_int(lo) catch |err| {
                return self.fail_outcome(try map_err(err), span);
            };
            const bs = self.bind_loop_val(pool, inst.a, arity, first);
            if (bs != .ok) return self.fail_outcome(bs, span);
            if (lo < hi) {
                if (st.cp >= max_vm_cps) return .fallback;
                self.cps[st.cp] = .{
                    .kind = .iter_intv,
                    .alt_pc = @intCast(st.pc),
                    .trail_len = st.n_assigned,
                    .sp = @intCast(st.sp),
                    .lp = @intCast(st.lp),
                    .ep = @intCast(st.ep),
                    .bp = @intCast(st.bp),
                    .tp = @intCast(st.tp),
                    .slot_or_var = inst.a,
                    .arity = arity,
                    .cur_i = lo + 1,
                    .hi_i = hi,
                };
                st.cp += 1;
            }
            return null;
        }
        if (!pool.enumerable(s)) return .fallback;
        const c = pool.elems(s) catch |err| return self.fail_outcome(try map_err(err), span);
        const n = pool.elem_count(c);
        if (n == 0) return self.backtrack(rc, span, st);
        const bs = self.bind_loop_val(pool, inst.a, arity, pool.elem_at(c, 0));
        if (bs != .ok) return self.fail_outcome(bs, span);
        if (n > 1) {
            if (st.cp >= max_vm_cps) return .fallback;
            self.cps[st.cp] = .{
                .kind = .iter_set,
                .alt_pc = @intCast(st.pc),
                .trail_len = st.n_assigned,
                .sp = @intCast(st.sp),
                .lp = @intCast(st.lp),
                .ep = @intCast(st.ep),
                .bp = @intCast(st.bp),
                .tp = @intCast(st.tp),
                .slot_or_var = inst.a,
                .arity = arity,
                .set_c = c,
                .idx = 1,
                .len = n,
            };
            st.cp += 1;
        }
        return null;
    }

    fn build_subset_from_mask(
        pool: *ValuePool,
        set_c: ValueId,
        mask: u64,
    ) value.Error!ValueId {
        assert(set_c != none);
        assert(pool.consistent());
        if (mask == 0) return pool.empty_set;
        const buf = pool.mat_vals[0..64];
        var k: usize = 0;
        var m = mask;
        while (m != 0) {
            const bit: u32 = @intCast(@ctz(m));
            m &= m - 1;
            buf[k] = pool.elem_at(set_c, bit);
            k += 1;
        }
        return pool.mk_set_sorted(.scratch, buf[0..k]);
    }

    fn next_ps_mask(
        start: u64,
        limit: u64,
        pf: ?*const PowersetFilter,
        ebits: []const u16,
    ) ?u64 {
        assert(start <= limit);
        assert(pf == null or ebits.len <= 16);
        if (pf == null) return if (start < limit) start else null;
        const f = pf.?;
        var m = start;
        while (m < limit) : (m += 1) {
            var umask: u16 = 0;
            var rem = m;
            var ok = true;
            while (rem != 0) {
                const bit: usize = @intCast(@ctz(rem));
                rem &= rem - 1;
                const eb = ebits[bit];
                if (eb == invalid_u16) {
                    ok = false;
                    break;
                }
                umask |= eb;
            }
            if (ok and f.accepts(umask)) return m;
        }
        return null;
    }

    fn proj_powerset_elem(
        pool: *ValuePool,
        pf: *const PowersetFilter,
        elem: ValueId,
    ) error{OutOfMemory}!?u16 {
        assert(elem != none);
        assert(pf.univ_len <= 12);
        const projected: ValueId = switch (pf.proj) {
            .none => elem,
            .tuple_idx => blk: {
                const e = pool.get(elem);
                if (e.tag != .tuple or pf.tuple_idx == 0 or pf.tuple_idx > e.n) return null;
                break :blk pool.kid(elem, pf.tuple_idx - 1);
            },
            .rec_field => blk: {
                const e = pool.get(elem);
                if (e.tag != .record) return null;
                const ks = pool.kids_slice(elem);
                var i: usize = 0;
                while (i < e.n) : (i += 1) {
                    if (ks[i] == pf.field_name) break :blk ks[e.n + i];
                }
                return null;
            },
        };
        for (pf.univ_elems[0..pf.univ_len], 0..) |u, idx| {
            if (u == projected) return @as(u16, 1) << @intCast(idx);
            const eq = pool.value_eq(u, projected) catch return null;
            if (eq) return @as(u16, 1) << @intCast(idx);
        }
        return invalid_u16;
    }

    fn backtrack_powerset_step(
        self: *VmExec,
        rc: RunCtx,
        c: *ChoicePoint,
        cp: *usize,
        span: NodeId,
    ) error{OutOfMemory}!?ValueId {
        assert(c.kind == .iter_powerset);
        assert(cp.* > 0);
        const mask: u64 = @intCast(c.cur_i);
        const limit: u64 = @intCast(c.hi_i);
        const v = build_subset_from_mask(rc.pool, c.set_c, mask) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.err_node = span;
                return null;
            },
        };
        const pf: ?*const PowersetFilter = if (c.idx != invalid_u16)
            &rc.model.ps_filters[c.idx]
        else
            null;
        const ebits = self.ps_elem_bits[cp.* - 1][0..@min(c.len, 16)];
        if (next_ps_mask(mask + 1, limit, pf, ebits)) |nxt| {
            c.cur_i = @intCast(nxt);
        } else {
            cp.* -= 1;
        }
        return v;
    }

    noinline fn exec_choice_powerset_init(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(st.sp > 0 and span != invalid);
        assert(inst.b == invalid_u16 or inst.b < rc.model.ps_filters.len);
        st.sp -= 1;
        const base = self.stack[st.sp];
        const pool = rc.pool;
        if (!pool.is_set(base)) {
            self.err_node = span;
            return .eval_failed;
        }
        if (!pool.enumerable(base)) return .fallback;
        const c = pool.elems(base) catch |err| return self.fail_outcome(try map_err(err), span);
        const n = pool.elem_count(c);
        const pf: ?*const PowersetFilter = if (inst.b != invalid_u16)
            &rc.model.ps_filters[inst.b]
        else
            null;
        if (pf != null and n > 16) return .fallback;
        if (n > 62) return .fallback;
        if (st.cp >= max_vm_cps) return .fallback;
        var ebits: [16]u16 = .{invalid_u16} ** 16;
        if (pf) |f| {
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                ebits[i] = (try proj_powerset_elem(pool, f, pool.elem_at(c, i))) orelse
                    return .fallback;
            }
        }
        const limit: u64 = @as(u64, 1) << @intCast(n);
        const first = next_ps_mask(0, limit, pf, ebits[0..@min(n, 16)]) orelse
            return self.backtrack(rc, span, st);
        const v = build_subset_from_mask(pool, c, first) catch |err| {
            return self.fail_outcome(try map_err(err), span);
        };
        const bs = self.bind_loop_val(pool, inst.a, inst.flags, v);
        if (bs != .ok) return self.fail_outcome(bs, span);
        if (next_ps_mask(first + 1, limit, pf, ebits[0..@min(n, 16)])) |nxt| {
            self.ps_elem_bits[st.cp] = ebits;
            self.cps[st.cp] = .{
                .kind = .iter_powerset,
                .alt_pc = @intCast(st.pc),
                .trail_len = st.n_assigned,
                .sp = @intCast(st.sp),
                .lp = @intCast(st.lp),
                .ep = @intCast(st.ep),
                .bp = @intCast(st.bp),
                .tp = @intCast(st.tp),
                .slot_or_var = inst.a,
                .arity = inst.flags,
                .set_c = c,
                .idx = inst.b,
                .len = n,
                .cur_i = @intCast(nxt),
                .hi_i = @intCast(limit),
            };
            st.cp += 1;
        }
        return null;
    }

    noinline fn exec_assign_nxt_in(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(st.sp > 0);
        assert(inst.a < max_mask_vars);
        st.sp -= 1;
        const pool = rc.pool;
        var s = self.stack[st.sp];
        if (!pool.is_set(s)) {
            self.err_node = span;
            return .eval_failed;
        }
        if (inst.flags != 0) {
            s = pool.mk_subset(s) catch |err| return self.fail_outcome(try map_err(err), span);
        }
        const already = if (rc.packed_ctx != null)
            (st.nxt_packed_mask & (@as(u64, 1) << @intCast(inst.a))) != 0
        else
            self.nxt_buf[inst.a] != none;
        if (already) {
            const prev = if (rc.packed_ctx) |pctx| blk: {
                const root = pctx.schema.var_roots[inst.a];
                const start = pctx.schema.var_slot_start[inst.a];
                break :blk packed_row.materialize_node(
                    pctx.schema,
                    pctx.leaves,
                    pctx.wbuf,
                    pool,
                    root,
                    self.nxt_packed[start..],
                ) catch |err| return self.fail_outcome(try map_err(err), span);
            } else self.nxt_buf[inst.a];
            if (pool.try_fast_contains(s, prev) catch |err| {
                return self.fail_outcome(try map_err(err), span);
            }) |yes| {
                return if (yes) null else self.backtrack(rc, span, st);
            }
            const base = pool.mem_begin(s, prev) catch |err| {
                return self.fail_outcome(try map_err(err), span);
            };
            const step = pool.mem_step(base, null) catch |err| {
                return self.fail_outcome(try map_err(err), span);
            };
            return switch (step) {
                .done => |yes| if (yes) null else self.backtrack(rc, span, st),
                .filter => blk: {
                    value.truncate_list(&pool.mem_stack, base);
                    break :blk .fallback;
                },
            };
        }
        return self.exec_assign_nxt_in_fresh(rc, inst.a, s, span, st);
    }

    fn assign_fresh_first(
        self: *VmExec,
        rc: RunCtx,
        var_idx: u16,
        first: ValueId,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(var_idx < max_mask_vars);
        assert(first != none);
        if (rc.packed_ctx) |pctx| {
            const ar = try self.exec_assign_nxt_packed(rc.pool, pctx, var_idx, first, st);
            if (ar != .val) return if (ar == .eval_failed)
                self.fail_outcome(.eval_failed, span)
            else
                ar;
            return null;
        }
        self.nxt_buf[var_idx] = first;
        self.trail[st.n_assigned] = @intCast(var_idx);
        st.n_assigned += 1;
        return null;
    }

    fn exec_assign_nxt_in_fresh(
        self: *VmExec,
        rc: RunCtx,
        var_idx: u16,
        s: ValueId,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(self.nxt_buf[var_idx] == none);
        assert(span != invalid);
        const pool = rc.pool;
        if (pool.tag(s) == .interval) {
            const lo = pool.get(s).i;
            const hi = pool.interval_hi(s);
            if (hi < lo) return self.backtrack(rc, span, st);
            const first = pool.mk_int(lo) catch |err| {
                return self.fail_outcome(try map_err(err), span);
            };
            const trail_before = st.n_assigned;
            if (try self.assign_fresh_first(rc, var_idx, first, span, st)) |out| return out;
            if (lo < hi) {
                if (st.cp >= max_vm_cps) return .fallback;
                self.cps[st.cp] = .{
                    .kind = .assign_intv,
                    .alt_pc = @intCast(st.pc),
                    .trail_len = trail_before,
                    .sp = @intCast(st.sp),
                    .lp = @intCast(st.lp),
                    .ep = @intCast(st.ep),
                    .bp = @intCast(st.bp),
                    .tp = @intCast(st.tp),
                    .slot_or_var = var_idx,
                    .cur_i = lo + 1,
                    .hi_i = hi,
                };
                st.cp += 1;
            }
            return null;
        }
        if (!pool.enumerable(s)) return .fallback;
        const c = pool.elems(s) catch |err| return self.fail_outcome(try map_err(err), span);
        const n = pool.elem_count(c);
        if (n == 0) return self.backtrack(rc, span, st);
        const trail_before = st.n_assigned;
        if (try self.assign_fresh_first(rc, var_idx, pool.elem_at(c, 0), span, st)) |out| {
            return out;
        }
        if (n > 1) {
            if (st.cp >= max_vm_cps) return .fallback;
            self.cps[st.cp] = .{
                .kind = .assign_set,
                .alt_pc = @intCast(st.pc),
                .trail_len = trail_before,
                .sp = @intCast(st.sp),
                .lp = @intCast(st.lp),
                .ep = @intCast(st.ep),
                .bp = @intCast(st.bp),
                .slot_or_var = var_idx,
                .set_c = c,
                .idx = 1,
                .len = n,
            };
            st.cp += 1;
        }
        return null;
    }

    pub const StepStatus = enum(u8) { ok, fallback, eval_failed };

    inline fn exec_bool_op(
        self: *VmExec,
        comptime op: Op,
        inst: Inst,
        pool: *ValuePool,
        base: usize,
        pc: *usize,
        sp: *usize,
    ) bool {
        assert(sp.* > 0);
        _ = pool;
        const v = self.stack[sp.* - 1];
        if (!ValuePool.is_bool(v)) return false;
        const b = v == value.true_id;
        switch (op) {
            .not_op => self.stack[sp.* - 1] = v ^ 1,
            .to_bool => {},
            .jmp_false => {
                sp.* -= 1;
                if (!b) pc.* = base + inst.a;
            },
            .jmp_true => {
                sp.* -= 1;
                if (b) pc.* = base + inst.a;
            },
            .jmp_false_keep => {
                if (!b) {
                    pc.* = base + inst.a;
                } else sp.* -= 1;
            },
            .jmp_true_keep => {
                if (b) {
                    pc.* = base + inst.a;
                } else sp.* -= 1;
            },
            .imp_check => {
                sp.* -= 1;
                if (!b) {
                    self.stack[sp.*] = value.true_id;
                    sp.* += 1;
                    pc.* = base + inst.a;
                }
            },
            else => unreachable,
        }
        return true;
    }

    inline fn exec_assign_nxt(
        self: *VmExec,
        pool: *ValuePool,
        var_idx: u16,
        val: ValueId,
        n_assigned: *u32,
    ) error{OutOfMemory}!RunOutcome {
        assert(var_idx < max_mask_vars);
        assert(val != none);
        const prev = self.nxt_buf[var_idx];
        if (prev == none) {
            self.nxt_buf[var_idx] = val;
            self.trail[n_assigned.*] = @intCast(var_idx);
            n_assigned.* += 1;
            return .{ .val = val };
        }
        if (prev == val) return .{ .val = val };
        return self.exec_assign_nxt_eq(pool, prev, val);
    }

    noinline fn exec_assign_nxt_eq(
        self: *VmExec,
        pool: *ValuePool,
        prev: ValueId,
        val: ValueId,
    ) error{OutOfMemory}!RunOutcome {
        _ = self;
        assert(prev != none and val != none);
        assert(prev != val);
        const eq = pool.value_eq(prev, val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .eval_failed,
        };
        return if (eq) .{ .val = val } else .action_done;
    }

    fn exec_assign_nxt_packed(
        self: *VmExec,
        pool: *ValuePool,
        pctx: *PackedExecCtx,
        vi: u16,
        val: ValueId,
        st: *VmState,
    ) error{OutOfMemory}!RunOutcome {
        assert(vi < pctx.schema.n_vars);
        assert(val != none);
        const schema = pctx.schema;
        const root = schema.var_roots[vi];
        const start = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        const bit = @as(u64, 1) << @intCast(vi);
        const interner = pctx.interner.?;
        if ((st.nxt_packed_mask & bit) == 0) {
            packed_row.pack_node(
                schema,
                interner,
                pool,
                root,
                val,
                self.nxt_packed[start..][0..cnt],
            ) catch |err| return map_pack_err(pctx, vi, err);
            st.nxt_packed_mask |= bit;
            self.trail[st.n_assigned] = @intCast(vi);
            st.n_assigned += 1;
            return .{ .val = val };
        }
        return self.check_assign_nxt_packed_dup(pctx, pool, vi, root, start, cnt, val);
    }

    noinline fn check_assign_nxt_packed_dup(
        self: *VmExec,
        pctx: *PackedExecCtx,
        pool: *ValuePool,
        vi: u16,
        root: u16,
        start: u16,
        cnt: u16,
        val: ValueId,
    ) error{OutOfMemory}!RunOutcome {
        assert(val != none and cnt > 0 and cnt <= packed_row.max_flat_slots);
        assert(pctx.interner != null);
        var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        packed_row.pack_node(
            pctx.schema,
            pctx.interner.?,
            pool,
            root,
            val,
            tmp[0..cnt],
        ) catch |err| return map_pack_err(pctx, vi, err);
        const same = std.mem.eql(
            packed_row.LeafId,
            tmp[0..cnt],
            self.nxt_packed[start..][0..cnt],
        );
        return if (same) .{ .val = val } else .action_done;
    }

    inline fn except_dst(self: *VmExec, pctx: *const PackedExecCtx) []packed_row.LeafId {
        assert(self.except_packed);
        assert(self.except_var < pctx.schema.n_vars);
        return if (self.except_direct)
            self.nxt_packed[pctx.schema.var_slot_start[self.except_var]..]
        else
            self.except_buf[0..];
    }

    inline fn exec_unchanged_packed(
        self: *VmExec,
        pctx: *const PackedExecCtx,
        vi: u16,
        st: *VmState,
    ) RunOutcome {
        assert(vi < pctx.schema.n_vars);
        assert(st.n_assigned <= max_mask_vars);
        const bit = @as(u64, 1) << @intCast(vi);
        if ((st.nxt_packed_mask & bit) == 0) {
            st.nxt_packed_mask |= bit;
            self.trail[st.n_assigned] = @intCast(vi);
            st.n_assigned += 1;
            return .{ .val = none };
        }
        const start = pctx.schema.var_slot_start[vi];
        const cnt = pctx.schema.var_slot_count[vi];
        const same = std.mem.eql(
            packed_row.LeafId,
            self.nxt_packed[start..][0..cnt],
            pctx.cur_slots[start..][0..cnt],
        );
        return if (same) .{ .val = none } else .action_done;
    }

    inline fn exec_unchanged_mask_packed(
        self: *VmExec,
        pctx: *const PackedExecCtx,
        inst: Inst,
        st: *VmState,
    ) RunOutcome {
        const mask: u64 = @as(u64, inst.a) | (@as(u64, inst.b) << 16);
        assert(mask != 0);
        assert(st.n_assigned <= max_mask_vars);
        if ((st.nxt_packed_mask & mask) == 0) {
            st.nxt_packed_mask |= mask;
            if (st.cp == 0) {
                st.n_assigned += @popCount(mask);
            } else {
                var rem = mask;
                while (rem != 0) {
                    const vi: u8 = @intCast(@ctz(rem));
                    rem &= rem - 1;
                    self.trail[st.n_assigned] = vi;
                    st.n_assigned += 1;
                }
            }
            return .{ .val = none };
        }
        var rem = mask;
        while (rem != 0) {
            const vi: u16 = @intCast(@ctz(rem));
            rem &= rem - 1;
            const r = self.exec_unchanged_packed(pctx, vi, st);
            if (r != .val) return r;
        }
        return .{ .val = none };
    }

    inline fn exec_except_var_begin(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        st: *VmState,
    ) StepStatus {
        assert(vi < max_mask_vars);
        assert(st.sp <= max_vm_stack);
        self.except_var = vi;
        self.except_leaf_depth = 0;
        self.except_direct = false;
        if (rc.packed_ctx) |pctx| {
            const root = pctx.schema.var_roots[vi];
            const start = pctx.schema.var_slot_start[vi];
            const cnt = pctx.schema.var_slot_count[vi];
            if (pctx.schema.nodes[root].kind != .leaf) {
                const bit = @as(u64, 1) << @intCast(vi);
                if (st.cp == 0 and (st.nxt_packed_mask & bit) == 0) {
                    self.except_direct = true;
                } else {
                    @memcpy(self.except_buf[0..cnt], pctx.cur_slots[start..][0..cnt]);
                }
                self.except_packed = true;
                return .ok;
            }
            if (st.sp >= max_vm_stack) return .fallback;
            self.except_packed = false;
            self.stack[st.sp] = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                pctx.cur_slots[start],
            );
            st.sp += 1;
            return .ok;
        }
        if (st.sp >= max_vm_stack) return .fallback;
        self.except_packed = false;
        self.stack[st.sp] = rc.cur[vi];
        st.sp += 1;
        return .ok;
    }

    fn exec_except_var_step(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1);
        assert(inst.c < 16);
        if (!self.except_packed) return self.exec_except_step(inst, rc.pool, st);
        const pctx = rc.packed_ctx.?;
        const schema = pctx.schema;
        const depth = inst.c;
        if (depth == 0) self.except_leaf_depth = 0;
        if (self.except_leaf_depth > 0) {
            return self.exec_except_leaf_step(inst, rc.pool, st);
        }
        const cur_node: u16 = if (depth == 0)
            schema.var_roots[self.except_var]
        else
            self.except_nodes[depth - 1];
        const cur_slot: u16 = if (depth == 0) 0 else self.except_slots[depth - 1];
        if (schema.nodes[cur_node].kind == .leaf) {
            if (st.sp >= max_vm_stack) return .fallback;
            const key = self.stack[st.sp - 1];
            const dst = self.except_dst(pctx);
            self.stack[st.sp - 1] = packed_row.WorkerLeafBuf.val_of(
                pctx.leaves,
                pctx.wbuf,
                dst[cur_slot],
            );
            self.stack[st.sp] = key;
            st.sp += 1;
            self.except_leaf_slot = cur_slot;
            return self.exec_except_leaf_step(inst, rc.pool, st);
        }
        st.sp -= 1;
        const key = self.stack[st.sp];
        const dom_idx = schema.lookup_key(cur_node, rc.pool, key) orelse {
            st.pc = st.base + inst.b;
            return .ok;
        };
        const step = schema.child_at(cur_node, dom_idx);
        const next_slot = cur_slot + step.rel_slot;
        self.except_nodes[depth] = step.child_node;
        self.except_slots[depth] = next_slot;
        if (inst.flags == 1) {
            const dst = self.except_dst(pctx);
            self.locals[st.local_base + inst.a] = if (schema.nodes[step.child_node].kind == .leaf)
                packed_row.WorkerLeafBuf.val_of(
                    pctx.leaves,
                    pctx.wbuf,
                    dst[next_slot],
                )
            else
                packed_row.materialize_node(
                    schema,
                    pctx.leaves,
                    pctx.wbuf,
                    rc.pool,
                    step.child_node,
                    dst[next_slot..],
                ) catch |err| return map_err(err);
        }
        return .ok;
    }

    noinline fn exec_except_leaf_step(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        const leaf_c = self.except_leaf_depth;
        const key = self.stack[st.sp - 1];
        const base = self.stack[st.sp - 2];
        if (pool.tag(base) == .lazy_fcn) return .fallback;
        if (!pool.is_fcn_like(base)) return .eval_failed;
        if (st.ep >= self.except_pos.len) return .fallback;
        const pos = pool.fcn_find_fast(base, key) orelse
            (pool.fcn_find(base, key) catch |err| return map_err(err)) orelse {
            st.sp -= 2 + leaf_c;
            st.ep -= leaf_c;
            self.except_leaf_depth = 0;
            st.pc = st.base + inst.b;
            return .ok;
        };
        const child = pool.fcn_val_at(base, pos);
        self.except_pos[st.ep] = pos;
        st.ep += 1;
        st.sp -= 1;
        self.except_leaf_depth = leaf_c + 1;
        if (inst.flags != 0) {
            self.locals[st.local_base + inst.a] = child;
        } else {
            if (st.sp >= max_vm_stack) return .fallback;
            self.stack[st.sp] = child;
            st.sp += 1;
        }
        return .ok;
    }

    fn pack_record_fields_into(
        schema: *const packed_row.PackedSchema,
        interner: packed_row.LeafInterner,
        pool: *ValuePool,
        target_node: u16,
        fnames: []const StrId,
        vals: []const ValueId,
        dst: []packed_row.LeafId,
    ) packed_row.PackError!bool {
        assert(fnames.len == vals.len);
        assert(fnames.len >= 1 and fnames.len <= 16);
        assert(target_node < schema.nodes.len);
        const nd = schema.nodes[target_node];
        if (nd.kind != .fixed_record or nd.len != fnames.len) return false;
        var idxs: [16]u16 = undefined;
        var seen: u16 = 0;
        for (fnames, 0..) |fnm, k| {
            const d = schema.lookup_field(target_node, fnm) orelse return false;
            const bit = @as(u16, 1) << @intCast(d);
            if ((seen & bit) != 0) return false;
            seen |= bit;
            idxs[k] = d;
        }
        for (vals, 0..) |val, k| {
            const st_ch = schema.child_at(target_node, idxs[k]);
            if (schema.nodes[st_ch.child_node].kind == .leaf) {
                dst[st_ch.rel_slot] = try interner.intern_leaf(pool, val);
            } else {
                try packed_row.pack_node(
                    schema,
                    interner,
                    pool,
                    st_ch.child_node,
                    val,
                    dst[st_ch.rel_slot..],
                );
            }
        }
        return true;
    }

    noinline fn exec_except_var_write_rec(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const depth: u16 = inst.a;
        const n: usize = inst.c;
        assert(depth >= 1);
        assert(depth <= 16 and n >= 1 and n <= 16 and st.sp >= n);
        const base = st.sp - n;
        const vals = self.stack[base .. base + n];
        const fnames = rc.model.field_names[inst.b..][0..n];
        if (self.except_packed and self.except_leaf_depth == 0) {
            const pctx = rc.packed_ctx.?;
            const target_node = self.except_nodes[depth - 1];
            const target_slot = self.except_slots[depth - 1];
            if (target_node != invalid_u16) {
                const dst = self.except_dst(pctx);
                const packed_ok = pack_record_fields_into(
                    pctx.schema,
                    pctx.interner.?,
                    rc.pool,
                    target_node,
                    fnames,
                    vals,
                    dst[target_slot..],
                ) catch |err| return map_pack_step(pctx, self.except_var, err);
                if (packed_ok) {
                    st.sp = base;
                    return .ok;
                }
            }
        }
        const rec = rc.pool.mk_record(fnames, vals) catch |err| return map_err(err);
        self.stack[base] = rec;
        st.sp = base + 1;
        return self.exec_except_var_write(rc, .{ .op = .except_var_write, .a = depth }, st);
    }

    noinline fn exec_except_var_write_tuple(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const depth: u16 = inst.a;
        const n: usize = inst.c;
        assert(depth >= 1);
        assert(depth <= 16 and n >= 1 and n <= 16 and st.sp >= n);
        const base = st.sp - n;
        const vals = self.stack[base .. base + n];
        if (self.except_packed and self.except_leaf_depth == 0) {
            const pctx = rc.packed_ctx.?;
            const target_node = self.except_nodes[depth - 1];
            const target_slot = self.except_slots[depth - 1];
            if (target_node != invalid_u16 and
                pctx.schema.nodes[target_node].kind == .fixed_tuple and
                pctx.schema.nodes[target_node].len == n)
            {
                const dst = self.except_dst(pctx)[target_slot..];
                const interner = pctx.interner.?;
                for (vals, 0..) |val, k| {
                    const st_ch = pctx.schema.child_at(target_node, @intCast(k));
                    if (pctx.schema.nodes[st_ch.child_node].kind == .leaf) {
                        dst[st_ch.rel_slot] = interner.intern_leaf(
                            rc.pool,
                            val,
                        ) catch |err| return map_pack_step(pctx, self.except_var, err);
                    } else {
                        packed_row.pack_node(
                            pctx.schema,
                            interner,
                            rc.pool,
                            st_ch.child_node,
                            val,
                            dst[st_ch.rel_slot..],
                        ) catch |err| return map_pack_step(pctx, self.except_var, err);
                    }
                }
                st.sp = base;
                return .ok;
            }
        }
        const tup = rc.pool.mk_tuple(vals) catch |err| return map_err(err);
        self.stack[base] = tup;
        st.sp = base + 1;
        return self.exec_except_var_write(rc, .{ .op = .except_var_write, .a = depth }, st);
    }

    noinline fn exec_assign_nxt_rec(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!RunOutcome {
        const n: usize = inst.flags;
        const vi = inst.a;
        assert(n >= 1);
        assert(n <= 16 and st.sp >= n);
        const base = st.sp - n;
        const vals = self.stack[base .. base + n];
        const fnames = rc.model.field_names[inst.b..][0..n];
        if (rc.packed_ctx) |pctx| {
            const bit = @as(u64, 1) << @intCast(vi);
            if ((st.nxt_packed_mask & bit) == 0) {
                const root = pctx.schema.var_roots[vi];
                const start = pctx.schema.var_slot_start[vi];
                const packed_ok = pack_record_fields_into(
                    pctx.schema,
                    pctx.interner.?,
                    rc.pool,
                    root,
                    fnames,
                    vals,
                    self.nxt_packed[start..],
                ) catch |err| return map_pack_err(pctx, vi, err);
                if (packed_ok) {
                    st.nxt_packed_mask |= bit;
                    self.trail[st.n_assigned] = @intCast(vi);
                    st.n_assigned += 1;
                    st.sp = base;
                    return .{ .val = value.true_id };
                }
            }
        }
        const rec = rc.pool.mk_record(fnames, vals) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else .eval_failed;
        };
        st.sp = base;
        return if (rc.packed_ctx) |pctx|
            self.exec_assign_nxt_packed(rc.pool, pctx, vi, rec, st)
        else
            self.exec_assign_nxt(rc.pool, vi, rec, &st.n_assigned);
    }

    noinline fn check_var_dom_eq_packed(
        self: *const VmExec,
        rc: RunCtx,
        vi: u16,
        st: *const VmState,
    ) bool {
        assert(st.sp >= 1);
        assert(vi < max_mask_vars);
        const pctx = rc.packed_ctx orelse return false;
        const schema = pctx.schema;
        if (vi >= schema.n_vars) return false;
        const root = schema.var_roots[vi];
        const nd = schema.nodes[root];
        if (nd.kind != .fixed_fcn and nd.kind != .fixed_tuple) return false;
        const top = self.stack[st.sp - 1];
        const eo = rc.pool.get(top);
        if (eo.tag == .interval) {
            const hi = rc.pool.interval_hi(top);
            return (nd.dom_kind == .int_range or nd.dom_kind == .tuple_idx) and
                eo.i == nd.int_lo and hi - eo.i + 1 == nd.len;
        }
        if (eo.tag == .set_enum and eo.b == 0 and eo.n == nd.len) {
            for (rc.pool.set_kids_slice(top)) |el| {
                if (schema.lookup_key(root, rc.pool, el) == null) return false;
            }
            return true;
        }
        return false;
    }

    fn exec_except_var_write(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        if (inst.flags == 1) return self.exec_except_var_write_rec(rc, inst, st);
        if (inst.flags == 2) return self.exec_except_var_write_tuple(rc, inst, st);
        assert(inst.a >= 1 and inst.a <= 16);
        assert(st.sp >= 1);
        if (!self.except_packed) return self.exec_except_unwind(inst, rc.pool, st);
        const pctx = rc.packed_ctx.?;
        const interner = pctx.interner.?;
        const dst = self.except_dst(pctx);
        if (self.except_leaf_depth > 0) {
            const unw = try self.exec_except_unwind(
                .{ .op = .except_unwind, .a = self.except_leaf_depth },
                rc.pool,
                st,
            );
            if (unw != .ok) return unw;
            st.sp -= 1;
            const updated = self.stack[st.sp];
            self.except_leaf_depth = 0;
            dst[self.except_leaf_slot] = interner.intern_leaf(
                rc.pool,
                updated,
            ) catch |err| return map_pack_step(pctx, self.except_var, err);
            return .ok;
        }
        st.sp -= 1;
        const new_val = self.stack[st.sp];
        const target_node = self.except_nodes[inst.a - 1];
        const target_slot = self.except_slots[inst.a - 1];
        if (target_node == invalid_u16 or pctx.schema.nodes[target_node].kind == .leaf) {
            dst[target_slot] = interner.intern_leaf(
                rc.pool,
                new_val,
            ) catch |err| return map_pack_step(pctx, self.except_var, err);
            return .ok;
        }
        packed_row.pack_node(
            pctx.schema,
            interner,
            rc.pool,
            target_node,
            new_val,
            dst[target_slot..],
        ) catch |err| return map_pack_step(pctx, self.except_var, err);
        return .ok;
    }

    fn exec_except_var_end(
        self: *VmExec,
        rc: RunCtx,
        vi: u16,
        st: *VmState,
    ) error{OutOfMemory}!RunOutcome {
        assert(vi < max_mask_vars);
        assert(st.n_assigned <= max_mask_vars);
        if (!self.except_packed) {
            st.sp -= 1;
            const val = self.stack[st.sp];
            return if (rc.packed_ctx) |pctx|
                self.exec_assign_nxt_packed(rc.pool, pctx, vi, val, st)
            else
                self.exec_assign_nxt(rc.pool, vi, val, &st.n_assigned);
        }
        self.except_packed = false;
        const pctx = rc.packed_ctx.?;
        const bit = @as(u64, 1) << @intCast(vi);
        if (self.except_direct) {
            self.except_direct = false;
            st.nxt_packed_mask |= bit;
            self.trail[st.n_assigned] = @intCast(vi);
            st.n_assigned += 1;
            return .{ .val = none };
        }
        const start = pctx.schema.var_slot_start[vi];
        const cnt = pctx.schema.var_slot_count[vi];
        if ((st.nxt_packed_mask & bit) == 0) {
            @memcpy(self.nxt_packed[start..][0..cnt], self.except_buf[0..cnt]);
            st.nxt_packed_mask |= bit;
            self.trail[st.n_assigned] = @intCast(vi);
            st.n_assigned += 1;
            return .{ .val = none };
        }
        const same = std.mem.eql(
            packed_row.LeafId,
            self.except_buf[0..cnt],
            self.nxt_packed[start..][0..cnt],
        );
        return if (same) .{ .val = none } else .action_done;
    }

    fn map_pack_err(
        pctx: *PackedExecCtx,
        vi: u16,
        err: packed_row.PackError,
    ) error{OutOfMemory}!RunOutcome {
        assert(pctx.schema.active and vi < pctx.schema.n_vars);
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ShapeMismatch => blk: {
                pctx.shape_mismatch = true;
                pctx.mismatch_var_mask |= (@as(u64, 1) << @intCast(vi));
                break :blk .fallback;
            },
            error.LeafTableFull => blk: {
                pctx.shape_mismatch = true;
                break :blk .fallback;
            },
            error.EvalFailed => .eval_failed,
        };
    }

    fn map_pack_step(
        pctx: *PackedExecCtx,
        vi: u16,
        err: packed_row.PackError,
    ) error{OutOfMemory}!StepStatus {
        assert(pctx.schema.active and vi < pctx.schema.n_vars);
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.ShapeMismatch => blk: {
                pctx.shape_mismatch = true;
                pctx.mismatch_var_mask |= (@as(u64, 1) << @intCast(vi));
                break :blk .fallback;
            },
            error.LeafTableFull => blk: {
                pctx.shape_mismatch = true;
                break :blk .fallback;
            },
            error.EvalFailed => .eval_failed,
        };
    }

    const LoopStartStatus = enum(u8) { started, empty, fallback, eval_failed };

    fn start_domain_loop(
        self: *VmExec,
        pool: *ValuePool,
        obj: ValueId,
        val_slot: u16,
        arity: u8,
        is_forall: bool,
        lp: *usize,
    ) error{OutOfMemory}!LoopStartStatus {
        assert(lp.* <= max_vm_loops and obj != none);
        if (lp.* >= max_vm_loops) return .fallback;
        const eo = pool.get(obj);
        if (eo.tag == .tuple) {
            if (eo.n == 0) return .empty;
            const first = pool.mk_int(1) catch |err| {
                return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
            };
            if (self.bind_loop_val(pool, val_slot, arity, first) != .ok) return .eval_failed;
            self.loops[lp.*] = .{
                .is_intv = true,
                .is_forall = is_forall,
                .slot = val_slot,
                .arity = arity,
                .cur_i = 1,
                .hi_i = @intCast(eo.n),
            };
            lp.* += 1;
            return .started;
        }
        if ((eo.tag == .fcn and eo.deep) or eo.tag == .record) {
            if (eo.n == 0) return .empty;
            const first = if (eo.tag == .fcn)
                pool.kid(obj, 0)
            else
                pool.mk_str(pool.kid(obj, 0)) catch |err| {
                    return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
                };
            if (self.bind_loop_val(pool, val_slot, arity, first) != .ok) return .eval_failed;
            self.loops[lp.*] = .{
                .is_intv = false,
                .is_fcn_dom = eo.tag == .fcn,
                .is_rec_dom = eo.tag == .record,
                .is_forall = is_forall,
                .slot = val_slot,
                .arity = arity,
                .set_c = obj,
                .idx = 0,
                .len = eo.n,
            };
            lp.* += 1;
            return .started;
        }
        const dom = pool.domain(obj) catch |err| {
            return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
        };
        return self.start_loop(pool, dom, val_slot, arity, is_forall, lp);
    }

    fn start_loop(
        self: *VmExec,
        pool: *ValuePool,
        s: ValueId,
        val_slot: u16,
        arity: u8,
        is_forall: bool,
        lp: *usize,
    ) error{OutOfMemory}!LoopStartStatus {
        assert(lp.* <= max_vm_loops);
        assert(s != none);
        if (!pool.is_set(s)) return .eval_failed;
        if (lp.* >= max_vm_loops) return .fallback;
        if (pool.tag(s) == .interval) {
            const lo = pool.get(s).i;
            const hi = pool.interval_hi(s);
            if (hi < lo) return .empty;
            const first = pool.mk_int(lo) catch |err| {
                return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
            };
            if (self.bind_loop_val(pool, val_slot, arity, first) != .ok) return .eval_failed;
            self.loops[lp.*] = .{
                .is_intv = true,
                .is_forall = is_forall,
                .slot = val_slot,
                .arity = arity,
                .cur_i = lo,
                .hi_i = hi,
            };
            lp.* += 1;
            return .started;
        }
        if (!pool.enumerable(s)) return .fallback;
        const c = pool.elems(s) catch |err| {
            return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
        };
        const n = pool.elem_count(c);
        if (n == 0) return .empty;
        if (self.bind_loop_val(pool, val_slot, arity, pool.elem_at(c, 0)) != .ok) {
            return .eval_failed;
        }
        self.loops[lp.*] = .{
            .is_intv = false,
            .is_forall = is_forall,
            .slot = val_slot,
            .arity = arity,
            .set_c = c,
            .idx = 0,
            .len = n,
        };
        lp.* += 1;
        return .started;
    }

    noinline fn start_bitset_loop(
        self: *VmExec,
        pctx: *const PackedExecCtx,
        pool: *ValuePool,
        desc_idx: u16,
        val_slot: u16,
        arity: u8,
        is_forall: bool,
        lp: *usize,
    ) enum(u8) { started, empty, fallback, eval_failed } {
        assert(lp.* <= max_vm_loops);
        assert(desc_idx < pctx.bitset_descs.len);
        if (lp.* >= max_vm_loops) return .fallback;
        const vi = pctx.bitset_descs[desc_idx].vi;
        const univ = pctx.schema.bitset_univ_of_var(vi).?;
        const first_b = next_bitset_desc_bit(pctx, desc_idx, 0) orelse return .empty;
        if (self.bind_loop_val(pool, val_slot, arity, univ.elems[first_b]) != .ok) {
            return .eval_failed;
        }
        self.loops[lp.*] = .{
            .is_intv = false,
            .is_bitset = true,
            .is_forall = is_forall,
            .slot = val_slot,
            .arity = arity,
            .set_c = desc_idx,
            .idx = first_b,
        };
        lp.* += 1;
        return .started;
    }

    pub const AdvanceStatus = enum(u8) { more, done, eval_failed };

    noinline fn advance_loop_bitset(
        self: *VmExec,
        pool: *ValuePool,
        pc: *const PackedExecCtx,
        lf: *LoopFrame,
    ) AdvanceStatus {
        const desc_idx: u16 = @intCast(lf.set_c);
        assert(desc_idx < pc.bitset_descs.len);
        assert(lf.slot < max_vm_locals);
        const vi = pc.bitset_descs[desc_idx].vi;
        const univ = pc.schema.bitset_univ_of_var(vi).?;
        const nb = next_bitset_desc_bit(pc, desc_idx, @intCast(lf.idx + 1)) orelse return .done;
        lf.idx = nb;
        const v = univ.elems[nb];
        if (lf.arity == 0) {
            self.locals[lf.slot] = v;
            return .more;
        }
        return if (self.bind_loop_val(pool, lf.slot, lf.arity, v) == .ok)
            .more
        else
            .eval_failed;
    }

    fn advance_loop(
        self: *VmExec,
        pool: *ValuePool,
        pctx: ?*const PackedExecCtx,
        lf: *LoopFrame,
    ) error{OutOfMemory}!AdvanceStatus {
        assert(lf.slot < max_vm_locals);
        assert(pool.empty_set != none);
        if (lf.is_bitset) return self.advance_loop_bitset(pool, pctx.?, lf);
        if (lf.is_intv) {
            if (lf.cur_i < lf.hi_i) {
                lf.cur_i += 1;
                const v = pool.mk_int(lf.cur_i) catch |err| {
                    return if (try map_err(err) == .eval_failed) .eval_failed else .eval_failed;
                };
                if (lf.arity == 0) {
                    self.locals[lf.slot] = v;
                    return .more;
                }
                return if (self.bind_loop_val(pool, lf.slot, lf.arity, v) == .ok)
                    .more
                else
                    .eval_failed;
            }
            return .done;
        }
        if (lf.is_seq) {
            lf.idx += 1;
            if (lf.idx < lf.len) {
                self.locals[lf.slot] = pool.fcn_val_at(lf.set_c, lf.idx);
                return .more;
            }
            return .done;
        }
        lf.idx += 1;
        if (lf.idx < lf.len) {
            const v: ValueId = if (lf.is_fcn_dom)
                pool.kid(lf.set_c, lf.idx)
            else if (lf.is_rec_dom)
                pool.mk_str(pool.kid(lf.set_c, lf.idx)) catch |err| {
                    return if (try map_err(err) == .eval_failed) .eval_failed else .eval_failed;
                }
            else blk: {
                const raw = pool.elem_at(lf.set_c, lf.idx);
                break :blk if (lf.is_pair) pool.kid(raw, 1) else raw;
            };
            if (lf.arity == 0) {
                self.locals[lf.slot] = v;
                return .more;
            }
            return if (self.bind_loop_val(pool, lf.slot, lf.arity, v) == .ok)
                .more
            else
                .eval_failed;
        }
        return .done;
    }

    fn start_pair_loop(
        self: *VmExec,
        pool: *ValuePool,
        edges: ValueId,
        key: ValueId,
        val_slot: u16,
        is_forall: bool,
        lp: *usize,
    ) error{OutOfMemory}!enum(u8) { started, empty, fallback, eval_failed } {
        assert(lp.* <= max_vm_loops);
        assert(edges != none and key != none);
        if (!pool.is_set(edges)) return .eval_failed;
        if (lp.* >= max_vm_loops) return .fallback;
        const pr = (pool.pair_prefix_range(edges, key) catch |err| {
            return if (try map_err(err) == .eval_failed) .eval_failed else .fallback;
        }) orelse return .fallback;
        if (pr.lo >= pr.hi) return .empty;
        const first_pair = pool.elem_at(pr.set, pr.lo);
        self.locals[val_slot] = pool.kid(first_pair, 1);
        self.loops[lp.*] = .{
            .is_intv = false,
            .is_pair = true,
            .is_forall = is_forall,
            .slot = val_slot,
            .arity = 0,
            .set_c = pr.set,
            .idx = pr.lo,
            .len = pr.hi,
        };
        lp.* += 1;
        return .started;
    }

    noinline fn exec_pair_quant_init(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        assert(st.lp <= max_vm_loops);
        const edges = self.stack[st.sp - 1];
        const key = self.stack[st.sp - 2];
        st.sp -= 2;
        const is_forall = (inst.flags & 1) != 0;
        const slot = st.local_base + inst.a;
        return switch (try self.start_pair_loop(pool, edges, key, slot, is_forall, &st.lp)) {
            .started => .ok,
            .empty => blk: {
                self.stack[st.sp] = pool.mk_bool(is_forall);
                st.sp += 1;
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_pair_iter_push(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        assert(st.lp <= max_vm_loops);
        const edges = self.stack[st.sp - 1];
        const key = self.stack[st.sp - 2];
        st.sp -= 2;
        const slot = st.local_base + inst.a;
        return switch (try self.start_pair_loop(pool, edges, key, slot, false, &st.lp)) {
            .started => .ok,
            .empty => blk: {
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_quant_init(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp > 0);
        assert(st.lp <= max_vm_loops);
        st.sp -= 1;
        const s = self.stack[st.sp];
        const is_dom = (inst.flags & domain_loop_flag) != 0;
        const is_forall = (inst.flags & 1) != 0;
        const arity: u8 = (inst.flags & ~domain_loop_flag) >> 1;
        const slot = st.local_base + inst.a;
        const res = if (is_dom)
            try self.start_domain_loop(pool, s, slot, arity, is_forall, &st.lp)
        else
            try self.start_loop(pool, s, slot, arity, is_forall, &st.lp);
        return switch (res) {
            .started => .ok,
            .empty => blk: {
                self.stack[st.sp] = pool.mk_bool(is_forall);
                st.sp += 1;
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_quant_init_bitset(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) StepStatus {
        assert(st.lp <= max_vm_loops);
        const pctx = rc.packed_ctx.?;
        const is_forall = (inst.flags & 1) != 0;
        const arity: u8 = inst.flags >> 1;
        return switch (self.start_bitset_loop(
            pctx,
            rc.pool,
            inst.c,
            st.local_base + inst.a,
            arity,
            is_forall,
            &st.lp,
        )) {
            .started => .ok,
            .empty => blk: {
                self.stack[st.sp] = rc.pool.mk_bool(is_forall);
                st.sp += 1;
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    fn exec_quant_next(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pctx: ?*const PackedExecCtx,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp > 0 and st.lp > 0);
        assert(st.lp <= max_vm_loops);
        st.sp -= 1;
        const bv = self.stack[st.sp];
        if (!ValuePool.is_bool(bv)) return .eval_failed;
        const b = bv == value.true_id;
        const lf = &self.loops[st.lp - 1];
        if (b != lf.is_forall) {
            st.lp -= 1;
            self.stack[st.sp] = bv;
            st.sp += 1;
            st.pc = st.base + inst.a;
            return .ok;
        }
        return switch (try self.advance_loop(pool, pctx, lf)) {
            .more => blk: {
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .done => blk: {
                st.lp -= 1;
                self.stack[st.sp] = pool.mk_bool(lf.is_forall);
                st.sp += 1;
                break :blk .ok;
            },
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_choose_init(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        if ((inst.flags & 0x40) != 0) return self.exec_choose_extrema(inst, pool, &st.sp);
        assert(st.sp > 0);
        assert(st.lp <= max_vm_loops);
        st.sp -= 1;
        const s = self.stack[st.sp];
        const is_dom = (inst.flags & domain_loop_flag) != 0;
        const arity: u8 = inst.flags & ~domain_loop_flag;
        const slot = st.local_base + inst.a;
        const res = if (is_dom)
            try self.start_domain_loop(pool, s, slot, arity, false, &st.lp)
        else
            try self.start_loop(pool, s, slot, arity, false, &st.lp);
        return switch (res) {
            .started => .ok,
            .empty, .eval_failed => .eval_failed,
            .fallback => .fallback,
        };
    }

    noinline fn exec_choose_next(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pctx: ?*const PackedExecCtx,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp > 0 and st.lp > 0);
        assert(st.lp <= max_vm_loops);
        st.sp -= 1;
        const bv = self.stack[st.sp];
        if (!ValuePool.is_bool(bv)) return .eval_failed;
        if (bv == value.true_id) {
            st.lp -= 1;
            self.stack[st.sp] = self.locals[st.local_base + inst.c];
            st.sp += 1;
            st.pc = st.base + inst.a;
            return .ok;
        }
        const lf = &self.loops[st.lp - 1];
        return switch (try self.advance_loop(pool, pctx, lf)) {
            .more => blk: {
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .done, .eval_failed => blk: {
                st.lp -= 1;
                break :blk .eval_failed;
            },
        };
    }

    fn scan_int_extrema(
        pool: *const ValuePool,
        items: []const ValueId,
        want_max: bool,
        sorted: bool,
    ) ?ValueId {
        assert(items.len > 0);
        assert(pool.empty_set != none);
        if (sorted) {
            var all_small = true;
            for (items) |v| {
                if (!ValuePool.is_small_int(v)) {
                    all_small = false;
                    break;
                }
            }
            if (all_small) return if (want_max) items[items.len - 1] else items[0];
        }
        var best_id = items[0];
        var best_v: i64 = if (ValuePool.is_small_int(best_id))
            ValuePool.small_int_of(best_id)
        else blk: {
            const e0 = pool.get(best_id);
            if (e0.tag != .int_v) return null;
            break :blk e0.i;
        };
        for (items[1..]) |v| {
            const iv: i64 = if (ValuePool.is_small_int(v))
                ValuePool.small_int_of(v)
            else blk: {
                const ev = pool.get(v);
                if (ev.tag != .int_v) return null;
                break :blk ev.i;
            };
            if (if (want_max) iv > best_v else iv < best_v) {
                best_v = iv;
                best_id = v;
            }
        }
        return best_id;
    }

    noinline fn exec_set_nonempty(
        self: *VmExec,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1 and pool.empty_set != none);
        const s = self.stack[sp.* - 1];
        if (!pool.is_set(s)) return .eval_failed;
        if (s == value.empty_set_id) {
            self.stack[sp.* - 1] = value.false_id;
            return .ok;
        }
        const e = pool.get(s);
        const non_empty: bool = switch (e.tag) {
            .set_enum => e.n > 0,
            .interval => pool.interval_hi(s) >= e.i,
            .subset => true,
            .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => true,
            else => blk: {
                if (!pool.enumerable(s)) return .fallback;
                const c = pool.elems(s) catch |err| return map_err(err);
                break :blk pool.elem_count(c) > 0;
            },
        };
        self.stack[sp.* - 1] = @intFromBool(non_empty);
        return .ok;
    }

    noinline fn exec_choose_extrema(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1 and pool.empty_set != none);
        const obj = self.stack[sp.* - 1];
        const want_max = (inst.flags & 1) != 0;
        const is_dom = (inst.flags & domain_loop_flag) != 0;
        if (is_dom) {
            const eo = pool.get(obj);
            switch (eo.tag) {
                .tuple => {
                    if (eo.n == 0) return .eval_failed;
                    const res = pool.mk_int(if (want_max) eo.n else 1) catch |err| {
                        return map_err(err);
                    };
                    self.stack[sp.* - 1] = res;
                    return .ok;
                },
                .fcn => {
                    if (eo.n == 0) return .eval_failed;
                    const ks = pool.kids_slice(obj)[0..eo.n];
                    self.stack[sp.* - 1] = scan_int_extrema(pool, ks, want_max, true) orelse {
                        return .eval_failed;
                    };
                    return .ok;
                },
                .lazy_fcn => return .fallback,
                else => return .eval_failed,
            }
        }
        if (!pool.is_set(obj)) return .eval_failed;
        const eo = pool.get(obj);
        if (eo.tag == .interval) {
            const lo = eo.i;
            const hi = pool.interval_hi(obj);
            if (hi < lo) return .eval_failed;
            self.stack[sp.* - 1] = pool.mk_int(if (want_max) hi else lo) catch |err| {
                return map_err(err);
            };
            return .ok;
        }
        if (eo.tag == .set_enum and eo.b == 0) {
            if (eo.n == 0) return .eval_failed;
            const ks = pool.set_kids_slice(obj);
            self.stack[sp.* - 1] = scan_int_extrema(pool, ks, want_max, true) orelse {
                return .eval_failed;
            };
            return .ok;
        }
        if (!pool.enumerable(obj)) return .fallback;
        const c = pool.elems(obj) catch |err| return map_err(err);
        const n = pool.elem_count(c);
        if (n == 0) return .eval_failed;
        const ks = pool.set_kids_slice(c);
        self.stack[sp.* - 1] = scan_int_extrema(pool, ks, want_max, true) orelse {
            return .eval_failed;
        };
        return .ok;
    }

    noinline fn exec_iter_push(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp > 0);
        assert(st.lp <= max_vm_loops);
        st.sp -= 1;
        const s = self.stack[st.sp];
        const is_dom = (inst.flags & domain_loop_flag) != 0;
        const arity: u8 = inst.flags & ~domain_loop_flag;
        const slot = st.local_base + inst.a;
        const res = if (is_dom)
            try self.start_domain_loop(pool, s, slot, arity, false, &st.lp)
        else
            try self.start_loop(pool, s, slot, arity, false, &st.lp);
        return switch (res) {
            .started => .ok,
            .empty => blk: {
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_iter_push_bitset(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) StepStatus {
        assert(st.lp <= max_vm_loops);
        const pctx = rc.packed_ctx.?;
        return switch (self.start_bitset_loop(
            pctx,
            rc.pool,
            inst.c,
            st.local_base + inst.a,
            inst.flags,
            false,
            &st.lp,
        )) {
            .started => .ok,
            .empty => blk: {
                st.pc = st.base + inst.b;
                break :blk .ok;
            },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
        };
    }

    fn exec_iter_next(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pctx: ?*const PackedExecCtx,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.lp > 0);
        assert(st.lp <= max_vm_loops);
        const lf = &self.loops[st.lp - 1];
        return switch (try self.advance_loop(pool, pctx, lf)) {
            .more => blk: {
                st.pc = st.base + inst.a;
                break :blk .ok;
            },
            .done => blk: {
                st.lp -= 1;
                break :blk .ok;
            },
            .eval_failed => .eval_failed,
        };
    }

    noinline fn exec_build_op(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.bp <= max_vm_loops);
        assert(st.sp <= max_vm_stack);
        switch (inst.op) {
            .build_begin => {
                if (st.bp >= max_vm_loops) return .fallback;
                self.builds[st.bp] = .{
                    .kind = inst.flags,
                    .buf_base = self.build_buf.items.len,
                    .keys_base = self.build_keys.items.len,
                };
                st.bp += 1;
            },
            .build_push_filter => {
                st.sp -= 1;
                const bv = self.stack[st.sp];
                if (pool.tag(bv) != .bool_v) return .eval_failed;
                if (pool.bool_of(bv)) {
                    const bgpa = self.build_gpa orelse pool.gpa;
                    self.build_gpa = bgpa;
                    try self.build_buf.append(bgpa, self.locals[st.local_base + inst.a]);
                }
            },
            .build_push_val => {
                st.sp -= 1;
                const bgpa = self.build_gpa orelse pool.gpa;
                self.build_gpa = bgpa;
                try self.build_buf.append(bgpa, self.stack[st.sp]);
            },
            .build_push_kv => {
                st.sp -= 2;
                const bgpa = self.build_gpa orelse pool.gpa;
                self.build_gpa = bgpa;
                try self.build_keys.append(bgpa, self.stack[st.sp]);
                try self.build_buf.append(bgpa, self.stack[st.sp + 1]);
            },
            .build_end => {
                st.bp -= 1;
                const bf = self.builds[st.bp];
                const vals = self.build_buf.items[bf.buf_base..];
                const keys = self.build_keys.items[bf.keys_base..];
                const res = switch (bf.kind) {
                    0 => pool.mk_set_sorted(.scratch, vals),
                    1 => pool.mk_set(vals),
                    2 => pool.mk_fcn_sorted(.scratch, keys, vals),
                    3 => pool.mk_tuple(vals),
                    else => unreachable,
                } catch |err| return map_err(err);
                value.truncate_list(&self.build_buf, bf.buf_base);
                value.truncate_list(&self.build_keys, bf.keys_base);
                if (st.sp >= max_vm_stack) return .fallback;
                self.stack[st.sp] = res;
                st.sp += 1;
            },
            else => return .fallback,
        }
        return .ok;
    }

    inline fn exec_eq_fast(
        self: *VmExec,
        want_eq: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.empty_set != none);
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        const eq = if (a == b)
            true
        else if ((ValuePool.is_small_int(a) and ValuePool.is_small_int(b)) or
            (ValuePool.is_bool(a) and ValuePool.is_bool(b)))
            false
        else blk: {
            const ea = pool.get(a);
            const eb = pool.get(b);
            if (ea.tag == eb.tag) {
                if (ea.tag == .int_v or ea.tag == .bool_v) break :blk ea.i == eb.i;
                if (ea.tag == .str_v or (ea.tag == .model_v and ea.b == eb.b)) {
                    break :blk ea.a == eb.a;
                }
            }
            break :blk pool.value_eq(a, b) catch |err| return map_err(err);
        };
        sp.* -= 1;
        self.stack[sp.* - 1] = @intFromBool(if (want_eq) eq else !eq);
        return .ok;
    }

    inline fn exec_val_op(
        self: *VmExec,
        comptime op: Op,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const pool = rc.pool;
        const sp = &st.sp;
        switch (op) {
            .eq, .ne => {
                if (inst.flags != 0) {
                    return if ((inst.flags & 3) == 1)
                        self.exec_eq_record(rc.model, inst, op == .ne, pool, sp)
                    else
                        self.exec_eq_tuple(inst, op == .ne, pool, sp);
                }
                return self.exec_eq_fast(op == .eq, pool, sp);
            },
            .lt, .le, .gt, .ge, .add, .sub, .dot_dot => {
                return self.exec_arith_fast(op, pool, sp);
            },
            .in_set, .not_in_set => return self.exec_membership(op == .in_set, pool, sp),
            .in_domain => return self.exec_in_domain(inst.flags == 0, pool, sp),
            .fcn_apply => {
                if (inst.a == 1) {
                    const f = self.stack[sp.* - 2];
                    const arg = self.stack[sp.* - 1];
                    if (pool.fcn_apply_fast(f, arg)) |r| {
                        sp.* -= 1;
                        self.stack[sp.* - 1] = r;
                        return .ok;
                    }
                } else if (inst.a == 2) {
                    const f = self.stack[sp.* - 3];
                    const k1 = self.stack[sp.* - 2];
                    const k2 = self.stack[sp.* - 1];
                    if (pool.fcn_apply_pair_fast(f, k1, k2)) |r| {
                        sp.* -= 2;
                        self.stack[sp.* - 1] = r;
                        return .ok;
                    }
                }
                return self.exec_fcn_apply_slow(inst.a, pool, sp);
            },
            .field_access => {
                const rec = self.stack[sp.* - 1];
                if (pool.record_field_fast(rec, rc.model.field_names[inst.a])) |v| {
                    self.stack[sp.* - 1] = v;
                    return .ok;
                }
                return self.exec_field_access_slow(rc.model, inst.a, pool, sp);
            },
            .call_builtin => return self.exec_builtin_fast(rc, inst, sp),
            else => return self.exec_val_other(op, rc, inst, st),
        }
        return .ok;
    }

    inline fn exec_eqv_op(self: *VmExec, sp: *usize) StepStatus {
        assert(sp.* >= 2 and sp.* <= max_vm_stack);
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        if (!ValuePool.is_bool(a) or !ValuePool.is_bool(b)) return .eval_failed;
        sp.* -= 1;
        self.stack[sp.* - 1] = @intFromBool(a == b);
        return .ok;
    }

    inline fn exec_val_other(
        self: *VmExec,
        comptime op: Op,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const pool = rc.pool;
        const sp = &st.sp;
        switch (op) {
            .eqv => return self.exec_eqv_op(sp),
            .mul, .div_floor, .mod_op, .pow_op => return self.exec_arith_slow(op, pool, sp),
            .neg => {
                self.stack[sp.* - 1] = stdlib.negate(pool, self.stack[sp.* - 1]) catch |err| {
                    return map_err(err);
                };
            },
            .subseteq => return self.exec_subseteq(pool, sp),
            .set_enum_subseteq => return self.exec_set_enum_subseteq(inst, pool, sp),
            .set_cup, .set_cap, .set_diff, .seq_cat, .fcn_single, .fcn_combine, .fcn_set => {
                return self.exec_binary_stdlib(op, rc, pool, sp);
            },
            .powerset, .big_union, .domain => return self.exec_unary_val(op, pool, sp),
            .except_step => return self.exec_except_step(inst, pool, st),
            .except_unwind => return self.exec_except_unwind(inst, pool, st),
            .mk_tuple, .mk_set, .mk_record, .mk_rec_set, .cross => {
                return self.exec_ctor_op(rc.model, inst, pool, sp);
            },

            .quant_init => return self.exec_quant_init(inst, pool, st),
            .quant_init_bitset => return self.exec_quant_init_bitset(rc, inst, st),
            .pair_quant_init => return self.exec_pair_quant_init(inst, pool, st),
            .quant_next => return self.exec_quant_next(inst, pool, rc.packed_ctx, st),
            .choose_init => return self.exec_choose_init(inst, pool, st),
            .choose_next => return self.exec_choose_next(inst, pool, rc.packed_ctx, st),
            .iter_push => return self.exec_iter_push(inst, pool, st),
            .iter_push_bitset => return self.exec_iter_push_bitset(rc, inst, st),
            .pair_iter_push => return self.exec_pair_iter_push(inst, pool, st),
            .iter_next => return self.exec_iter_next(inst, pool, rc.packed_ctx, st),
            .build_begin,
            .build_push_filter,
            .build_push_val,
            .build_push_kv,
            .build_end,
            => return self.exec_build_op(inst, pool, st),
            .assert_true => return self.exec_assert_true(pool, sp),
            .check_in_set => {
                const s = self.stack[sp.* - 1];
                const v = self.stack[sp.* - 2];
                if (try_inline_contains(pool, s, v)) |has| {
                    sp.* -= 2;
                    return if (has) .ok else .fallback;
                }
                return self.exec_check_in_set(pool, sp);
            },
            .seq_iter_push => return self.exec_seq_iter_push(inst, pool, st),
            .select_idx_next => return self.exec_select_idx_next(inst, pool, st),
            .sort_begin => return self.exec_sort_begin(inst, pool, st),
            .sort_step => return self.exec_sort_step(inst, pool, st),
            else => unreachable,
        }
        return .ok;
    }

    noinline fn exec_assert_true(
        self: *VmExec,
        pool: *ValuePool,
        sp: *usize,
    ) StepStatus {
        assert(sp.* >= 2 and pool.empty_set != none);
        const cond = self.stack[sp.* - 2];
        if (pool.tag(cond) != .bool_v or !pool.bool_of(cond)) return .fallback;
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(true);
        return .ok;
    }

    noinline fn exec_check_in_set(
        self: *VmExec,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2 and pool.empty_set != none);
        const s = self.stack[sp.* - 1];
        const v = self.stack[sp.* - 2];
        sp.* -= 2;
        if (!pool.is_set(s) or pool.tag(s) == .filter_set or pool.tag(s) == .lazy_fcn) {
            return .fallback;
        }
        const fast = pool.try_fast_contains(s, v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        };
        const has = if (fast) |y| y else blk: {
            const mbase = pool.mem_begin(s, v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            };
            switch (pool.mem_step(mbase, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            }) {
                .done => |y| break :blk y,
                .filter => {
                    value.truncate_list(&pool.mem_stack, mbase);
                    return .fallback;
                },
            }
        };
        return if (has) .ok else .fallback;
    }

    noinline fn exec_seq_iter_push(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1 and st.lp <= max_vm_loops);
        st.sp -= 1;
        const seq = self.stack[st.sp];
        if (pool.tag(seq) != .tuple) return .fallback;
        const n = pool.fcn_len(seq);
        if (n == 0) {
            if ((inst.flags & 2) != 0) {
                if (st.sp >= max_vm_stack) return .fallback;
                self.stack[st.sp] = pool.mk_int(0) catch |err| return map_err(err);
                st.sp += 1;
            }
            st.pc = st.base + inst.b;
            return .ok;
        }
        if (st.lp >= max_vm_loops) return .fallback;
        const rev = (inst.flags & 1) != 0;
        const idx: u32 = if (rev) n - 1 else 0;
        const slot = st.local_base + inst.a;
        self.locals[slot] = pool.fcn_val_at(seq, idx);
        self.loops[st.lp] = .{
            .is_intv = false,
            .is_seq = true,
            .is_seq_rev = rev,
            .is_forall = false,
            .slot = slot,
            .set_c = seq,
            .idx = idx,
            .len = n,
        };
        st.lp += 1;
        return .ok;
    }

    noinline fn exec_select_idx_next(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1 and st.lp >= 1);
        st.sp -= 1;
        const bv = self.stack[st.sp];
        if (pool.tag(bv) != .bool_v) return .fallback;
        const lf = &self.loops[st.lp - 1];
        if (pool.bool_of(bv)) {
            const pos: i64 = @intCast(lf.idx + 1);
            st.lp -= 1;
            self.stack[st.sp] = pool.mk_int(pos) catch |err| return map_err(err);
            st.sp += 1;
            st.pc = st.base + inst.b;
            return .ok;
        }
        if (lf.is_seq_rev) {
            if (lf.idx > 0) {
                lf.idx -= 1;
                self.locals[lf.slot] = pool.fcn_val_at(lf.set_c, lf.idx);
                st.pc = st.base + inst.a;
                return .ok;
            }
        } else if (lf.idx + 1 < lf.len) {
            lf.idx += 1;
            self.locals[lf.slot] = pool.fcn_val_at(lf.set_c, lf.idx);
            st.pc = st.base + inst.a;
            return .ok;
        }
        st.lp -= 1;
        self.stack[st.sp] = pool.mk_int(0) catch |err| return map_err(err);
        st.sp += 1;
        return .ok;
    }

    noinline fn exec_sort_begin(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1 and st.lp <= max_vm_loops);
        st.sp -= 1;
        const val = self.stack[st.sp];
        const base = self.build_buf.items.len;
        const bgpa = self.build_gpa orelse pool.gpa;
        self.build_gpa = bgpa;
        if (inst.flags != 0) {
            if (!pool.is_set(val) or !pool.enumerable(val)) return .fallback;
            const c = pool.elems(val) catch |err| return map_err(err);
            const n = pool.elem_count(c);
            try self.build_buf.ensureUnusedCapacity(bgpa, n);
            for (0..n) |k| self.build_buf.appendAssumeCapacity(pool.elem_at(c, @intCast(k)));
        } else {
            if (pool.tag(val) != .tuple) return .fallback;
            const n = pool.fcn_len(val);
            try self.build_buf.ensureUnusedCapacity(bgpa, n);
            for (0..n) |k| self.build_buf.appendAssumeCapacity(pool.fcn_val_at(val, @intCast(k)));
        }
        const elems = self.build_buf.items[base..];
        if (elems.len <= 1) {
            const res = pool.mk_tuple(elems) catch |err| return map_err(err);
            value.truncate_list(&self.build_buf, base);
            self.stack[st.sp] = res;
            st.sp += 1;
            st.pc = st.base + inst.b;
            return .ok;
        }
        if (st.lp >= max_vm_loops or st.bp >= max_vm_loops) {
            value.truncate_list(&self.build_buf, base);
            return .fallback;
        }
        self.builds[st.bp] = .{
            .kind = 4,
            .buf_base = base,
            .keys_base = self.build_keys.items.len,
        };
        st.bp += 1;
        self.locals[st.local_base + inst.a] = elems[1];
        self.locals[st.local_base + inst.c] = elems[0];
        self.loops[st.lp] = .{
            .is_intv = false,
            .is_forall = false,
            .slot = st.local_base + inst.a,
            .sort_phase = 0,
            .set_c = elems[1],
            .idx = 1,
            .len = @intCast(elems.len),
            .sort_j = 1,
            .sort_base = @intCast(base),
        };
        st.lp += 1;
        return .ok;
    }

    noinline fn exec_sort_step(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 1 and st.lp >= 1 and st.bp >= 1);
        st.sp -= 1;
        const bv = self.stack[st.sp];
        if (pool.tag(bv) != .bool_v) return .fallback;
        const res = pool.bool_of(bv);
        const lf = &self.loops[st.lp - 1];
        const elems = self.build_buf.items[lf.sort_base .. lf.sort_base + lf.len];
        if (lf.sort_phase == 0) {
            if (res) {
                lf.sort_phase = 1;
                self.locals[st.local_base + inst.b] = elems[lf.sort_j - 1];
                self.locals[st.local_base + inst.c] = lf.set_c;
                st.pc = st.base + inst.a;
                return .ok;
            }
        } else {
            lf.sort_phase = 0;
            if (!res) {
                elems[lf.sort_j] = elems[lf.sort_j - 1];
                lf.sort_j -= 1;
                if (lf.sort_j > 0) {
                    self.locals[st.local_base + inst.b] = lf.set_c;
                    self.locals[st.local_base + inst.c] = elems[lf.sort_j - 1];
                    st.pc = st.base + inst.a;
                    return .ok;
                }
            }
        }
        elems[lf.sort_j] = lf.set_c;
        lf.idx += 1;
        if (lf.idx < lf.len) {
            lf.sort_j = lf.idx;
            lf.set_c = elems[lf.idx];
            self.locals[st.local_base + inst.b] = lf.set_c;
            self.locals[st.local_base + inst.c] = elems[lf.idx - 1];
            st.pc = st.base + inst.a;
            return .ok;
        }
        const out = pool.mk_tuple(elems) catch |err| return map_err(err);
        value.truncate_list(&self.build_buf, lf.sort_base);
        st.lp -= 1;
        st.bp -= 1;
        self.stack[st.sp] = out;
        st.sp += 1;
        return .ok;
    }

    fn materialize_enabled_cur(
        nvm: *VmExec,
        pctx: *const PackedExecCtx,
        pool: *ValuePool,
        n_vars: u32,
    ) error{OutOfMemory}!?StepStatus {
        assert(n_vars <= pctx.schema.n_vars and n_vars <= max_mask_vars);
        assert(pctx.cur_slots.len == pctx.schema.total_slots);
        for (0..n_vars) |vi| {
            const start = pctx.schema.var_slot_start[vi];
            nvm.mat_cur[vi] = packed_row.materialize_node(
                pctx.schema,
                pctx.leaves,
                pctx.wbuf,
                pool,
                pctx.schema.var_roots[vi],
                pctx.cur_slots[start..],
            ) catch |err| return try map_err(err);
        }
        return null;
    }

    noinline fn exec_eval_enabled(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        cur_pc: usize,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(inst.a < rc.model.rec_defs.len and cur_pc < rc.spans.len);
        if (rc.enabled_plain) return .fallback;
        const def = rc.model.rec_defs[inst.a];
        if (def.entry == invalid_pc or def.kind != .enabled_act) return .fallback;
        const arity: usize = inst.b;
        assert(arity == def.arity and st.sp >= arity);
        const nvm = self.nested_vm orelse blk: {
            const ptr = try rc.pool.gpa.create(VmExec);
            ptr.* = .{};
            self.nested_vm = ptr;
            self.nested_vm_gpa = rc.pool.gpa;
            break :blk ptr;
        };
        const n_vars: u32 = if (rc.packed_ctx) |p| p.schema.n_vars else @intCast(rc.cur.len);
        var sub_pctx: PackedExecCtx = undefined;
        var sub_pctx_ptr: ?*PackedExecCtx = null;
        var cur_slice: []const ValueId = rc.cur;
        var sub_code: []const Inst = rc.model.code;
        var sub_spans: []const NodeId = rc.model.spans;
        var sub_entry: u32 = def.entry;
        if (rc.packed_ctx) |pctx| {
            if (pctx.interner != null) {
                const use_pcode = pctx.code != null and pctx.spans != null and
                    inst.a < pctx.rec_entries.len and pctx.rec_entries[inst.a] != invalid_pc;
                sub_pctx = pctx.*;
                sub_pctx.nxt_slots = null;
                sub_pctx.out_packed_rows = null;
                if (use_pcode) {
                    sub_code = pctx.code.?;
                    sub_spans = pctx.spans.?;
                    sub_entry = pctx.rec_entries[inst.a];
                } else {
                    sub_pctx.code = null;
                    sub_pctx.spans = null;
                    sub_pctx.pcode = null;
                }
                sub_pctx.shape_mismatch = false;
                sub_pctx.mismatch_var_mask = 0;
                sub_pctx_ptr = &sub_pctx;
            } else {
                if (try materialize_enabled_cur(nvm, pctx, rc.pool, n_vars)) |fail_st| {
                    return self.fail_outcome(fail_st, rc.spans[cur_pc]);
                }
                cur_slice = nvm.mat_cur[0..n_vars];
            }
        }
        const args_slice = self.stack[st.sp - arity .. st.sp];
        if (arity > 0) @memcpy(nvm.locals[0..arity], args_slice);
        if (def.num_locals > arity) @memset(nvm.locals[arity..def.num_locals], none);
        st.sp -= arity;
        var out = try nvm.run(&.{
            .model = rc.model,
            .code = sub_code,
            .spans = sub_spans,
            .pool = rc.pool,
            .ctx = rc.ctx,
            .def_cache = rc.def_cache,
            .cur = cur_slice,
            .n_vars = n_vars,
            .enabled_plain = true,
            .packed_ctx = sub_pctx_ptr,
        }, sub_entry);
        if (out == .fallback and sub_pctx_ptr != null and sub_pctx.shape_mismatch) {
            if (try materialize_enabled_cur(nvm, rc.packed_ctx.?, rc.pool, n_vars)) |fail_st| {
                return self.fail_outcome(fail_st, rc.spans[cur_pc]);
            }
            if (arity > 0) @memcpy(nvm.locals[0..arity], args_slice);
            if (def.num_locals > arity) @memset(nvm.locals[arity..def.num_locals], none);
            out = try nvm.run(&.{
                .model = rc.model,
                .code = rc.model.code,
                .spans = rc.model.spans,
                .pool = rc.pool,
                .ctx = rc.ctx,
                .def_cache = rc.def_cache,
                .cur = nvm.mat_cur[0..n_vars],
                .n_vars = n_vars,
                .enabled_plain = true,
                .packed_ctx = null,
            }, def.entry);
        }
        return switch (out) {
            .bool_v => |b| blk: {
                self.stack[st.sp] = rc.pool.mk_bool(b);
                st.sp += 1;
                break :blk null;
            },
            .action_done => blk: {
                self.stack[st.sp] = rc.pool.mk_bool(false);
                st.sp += 1;
                break :blk null;
            },
            .fallback => .fallback,
            .eval_failed => self.fail_outcome(.eval_failed, rc.spans[cur_pc]),
            else => unreachable,
        };
    }

    noinline fn exec_set_enum_subseteq(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        const count: usize = inst.a;
        assert(count >= 1 and count <= 4 and sp.* >= count + 1);
        assert(pool.empty_set != none);
        const s = self.stack[sp.* - 1];
        if (pool.tag(s) == .filter_set or pool.tag(s) == .lazy_fcn) return .fallback;
        if (!pool.is_set(s)) return .eval_failed;
        const base = sp.* - count - 1;
        var ok = true;
        for (self.stack[base..][0..count]) |elem| {
            const fast = pool.try_fast_contains(s, elem) catch |err| return map_err(err);
            const has = if (fast) |y| y else blk: {
                const mbase = pool.mem_begin(s, elem) catch |err| return map_err(err);
                switch (pool.mem_step(mbase, null) catch |err| return map_err(err)) {
                    .done => |y| break :blk y,
                    .filter => {
                        value.truncate_list(&pool.mem_stack, mbase);
                        return .fallback;
                    },
                }
            };
            if (!has) {
                ok = false;
                break;
            }
        }
        sp.* = base + 1;
        self.stack[base] = pool.mk_bool(ok);
        return .ok;
    }

    noinline fn exec_subseteq(
        self: *VmExec,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.empty_set != none);
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        if (pool.tag(b) == .filter_set or pool.tag(a) == .filter_set) return .fallback;
        const r = stdlib.subseteq(pool, a, b) catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    inline fn exec_arith_fast(
        self: *VmExec,
        comptime op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.empty_set != none);
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        if (ValuePool.is_small_int(a) and ValuePool.is_small_int(b)) {
            const r: ValueId = switch (op) {
                .lt => @intFromBool(a < b),
                .le => @intFromBool(a <= b),
                .gt => @intFromBool(a > b),
                .ge => @intFromBool(a >= b),
                .add => blk: {
                    const sum = ValuePool.small_int_of(a) + ValuePool.small_int_of(b);
                    break :blk pool.mk_int(sum) catch |err| return map_err(err);
                },
                .sub => blk: {
                    const diff = ValuePool.small_int_of(a) - ValuePool.small_int_of(b);
                    break :blk pool.mk_int(diff) catch |err| return map_err(err);
                },
                .dot_dot => pool.mk_interval(
                    ValuePool.small_int_of(a),
                    ValuePool.small_int_of(b),
                ) catch |err| return map_err(err),
                else => unreachable,
            };
            sp.* -= 1;
            self.stack[sp.* - 1] = r;
            return .ok;
        }
        const ea = pool.get(a);
        const eb = pool.get(b);
        if (ea.tag == .int_v and eb.tag == .int_v) {
            const r: ValueId = switch (op) {
                .lt => pool.mk_bool(ea.i < eb.i),
                .le => pool.mk_bool(ea.i <= eb.i),
                .gt => pool.mk_bool(ea.i > eb.i),
                .ge => pool.mk_bool(ea.i >= eb.i),
                .add => blk: {
                    const sum = ea.i + eb.i;
                    if (sum < value.tlc_int_min or sum > value.tlc_int_max) {
                        return self.exec_arith_slow(op, pool, sp);
                    }
                    break :blk pool.mk_int(sum) catch |err| return map_err(err);
                },
                .sub => blk: {
                    const diff = ea.i - eb.i;
                    if (diff < value.tlc_int_min or diff > value.tlc_int_max) {
                        return self.exec_arith_slow(op, pool, sp);
                    }
                    break :blk pool.mk_int(diff) catch |err| return map_err(err);
                },
                .dot_dot => pool.mk_interval(ea.i, eb.i) catch |err| return map_err(err),
                else => unreachable,
            };
            sp.* -= 1;
            self.stack[sp.* - 1] = r;
            return .ok;
        }
        return self.exec_arith_slow(op, pool, sp);
    }

    noinline fn exec_arith_slow(
        self: *VmExec,
        op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.empty_set != none);
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        const fn_id: stdlib.Fn = switch (op) {
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            .add => .plus,
            .sub => .minus,
            .mul => .times,
            .div_floor => .div_floor,
            .mod_op => .mod_op,
            .pow_op => .pow_op,
            .dot_dot => .dot_dot,
            else => unreachable,
        };
        const r = stdlib.arith(pool, fn_id, a, b) catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    inline fn exec_builtin_fast(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        const argc = inst.b;
        assert(sp.* >= argc);
        assert(rc.pool.empty_set != none);
        const pool = rc.pool;
        const fn_id: stdlib.Fn = @enumFromInt(inst.a);
        const base = sp.* - argc;
        switch (fn_id) {
            .len => {
                const s = self.stack[base];
                if (pool.tag(s) == .tuple) {
                    self.stack[base] = pool.mk_int(pool.fcn_len(s)) catch |err| return map_err(err);
                    sp.* = base + 1;
                    return .ok;
                }
            },
            .head => {
                const s = self.stack[base];
                if (pool.tag(s) == .tuple and pool.fcn_len(s) > 0) {
                    self.stack[base] = pool.kid(s, 0);
                    sp.* = base + 1;
                    return .ok;
                }
            },
            .tail => {
                const s = self.stack[base];
                if (pool.tag(s) == .tuple and pool.fcn_len(s) > 0) {
                    self.stack[base] = try cached_tail(rc, pool, s) orelse
                        (pool.mk_tuple_tail(s) catch |err| return map_err(err));
                    sp.* = base + 1;
                    return .ok;
                }
            },
            .append => {
                const s = self.stack[base];
                if (pool.tag(s) == .tuple) {
                    const x = self.stack[base + 1];
                    self.stack[base] = try cached_append(rc, pool, s, x) orelse
                        (pool.mk_tuple_append(s, x) catch |err| return map_err(err));
                    sp.* = base + 1;
                    return .ok;
                }
            },
            .sub_seq => {
                if (try self.exec_sub_seq_fast(pool, base, sp)) |st| return st;
            },
            .cardinality => {
                const s = self.stack[base];
                if (pool.is_sorted_set(s)) {
                    self.stack[base] = pool.mk_int(
                        pool.elem_count(s),
                    ) catch |err| return map_err(err);
                    sp.* = base + 1;
                    return .ok;
                }
            },
            else => {},
        }
        return self.exec_builtin_slow(rc, inst, sp);
    }

    inline fn exec_sub_seq_fast(
        self: *VmExec,
        pool: *ValuePool,
        base: usize,
        sp: *usize,
    ) error{OutOfMemory}!?StepStatus {
        assert(base + 3 <= sp.* and pool.empty_tuple != none);
        const s = self.stack[base];
        const mv = self.stack[base + 1];
        const nv = self.stack[base + 2];
        if (pool.tag(s) != .tuple or pool.tag(mv) != .int_v or pool.tag(nv) != .int_v) {
            return null;
        }
        const m_i = pool.int_of(mv);
        const n_i = pool.int_of(nv);
        const slen: i64 = @intCast(pool.get(s).n);
        if (m_i > n_i) {
            self.stack[base] = pool.empty_tuple;
            sp.* = base + 1;
            return .ok;
        }
        if (m_i >= 1 and n_i <= slen) {
            const lo: usize = @intCast(m_i - 1);
            const hi: usize = @intCast(n_i);
            const sub_len = hi - lo;
            if (lo == 0 and hi == @as(usize, @intCast(slen))) {
                self.stack[base] = s;
                sp.* = base + 1;
                return .ok;
            }
            if (sub_len <= 32) {
                var tmp: [32]ValueId = undefined;
                @memcpy(tmp[0..sub_len], pool.kids_slice(s)[lo..hi]);
                self.stack[base] = pool.mk_tuple(tmp[0..sub_len]) catch |err| {
                    return try map_err(err);
                };
                sp.* = base + 1;
                return .ok;
            }
        }
        return null;
    }

    noinline fn exec_builtin_slow(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        const argc = inst.b;
        assert(sp.* >= argc);
        assert(rc.pool.empty_set != none);
        const args = self.stack[sp.* - argc .. sp.*];
        const r = stdlib.call(rc.ctx, @enumFromInt(inst.a), args) catch |err| return map_err(err);
        sp.* -= argc;
        self.stack[sp.*] = r;
        sp.* += 1;
        return .ok;
    }

    inline fn exec_in_domain(
        self: *VmExec,
        want_in: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2 and pool.empty_set != none);
        const obj = self.stack[sp.* - 1];
        const key = self.stack[sp.* - 2];
        const eo = pool.get(obj);
        if (eo.tag == .record) {
            const ek = pool.get(key);
            if (ek.tag == .str_v) {
                const hit = pool.record_field_fast(obj, ek.a) != null;
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
                return .ok;
            }
            if (eo.n == 0 and ek.deep) {
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(!want_in);
                return .ok;
            }
        } else if (eo.tag == .tuple) {
            const ek = pool.get(key);
            if (ek.tag == .int_v) {
                const hit = ek.i >= 1 and ek.i <= eo.n;
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
                return .ok;
            }
        } else if (eo.tag == .fcn and eo.deep) {
            if (pool.fcn_dom_contains_fast(obj, key)) |hit| {
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
                return .ok;
            }
        }
        return self.exec_in_domain_slow(want_in, pool, sp);
    }

    noinline fn exec_in_domain_slow(
        self: *VmExec,
        want_in: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2 and pool.empty_set != none);
        const obj = self.stack[sp.* - 1];
        const key = self.stack[sp.* - 2];
        const eo = pool.get(obj);
        if (eo.tag == .fcn and eo.deep) {
            if (eo.n == 0) {
                if (!pool.get(key).deep) pool.ensure(.deep, key) catch |err| return map_err(err);
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(!want_in);
                return .ok;
            }
            const hit = (pool.fcn_find(obj, key) catch |err| return map_err(err)) != null;
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
            return .ok;
        }
        const dom = pool.domain(obj) catch |err| return map_err(err);
        self.stack[sp.* - 1] = dom;
        return self.exec_membership(want_in, pool, sp);
    }

    inline fn try_inline_contains_scalar(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
        assert(s != none);
        assert(v != none);
        const es0 = pool.get(s);
        if (es0.tag == .interval) {
            const ev = pool.get(v);
            if (ev.tag == .int_v) return ev.i >= es0.i and ev.i <= pool.interval_hi(s);
            return null;
        }
        if (es0.tag == .set_enum) {
            const set_id = if (es0.b == 0) s else blk: {
                const c = pool.enum_slot(s);
                break :blk if (c != none) c else s;
            };
            const es = pool.get(set_id);
            if (es.n <= 8) {
                for (pool.kids_slice(set_id)[0..es.n]) |k| {
                    if (k == v or pool.try_cmp_scalar(k, v) == .eq) return true;
                }
            }
        }
        return null;
    }

    pub inline fn try_inline_contains(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
        assert(s != none);
        assert(v != none);
        if (try_inline_contains_scalar(pool, s, v)) |hit| return hit;
        const es = pool.get(s);
        if (es.tag == .rec_set and es.n <= 4) {
            const ev = pool.get(v);
            if (ev.tag != .record or ev.n != es.n) return false;
            const sk = pool.kids_slice(s);
            const vk = pool.kids_slice(v);
            if (!std.mem.eql(u32, sk[0..es.n], vk[0..ev.n])) return false;
            for (sk[es.n .. es.n * 2], vk[ev.n .. ev.n * 2]) |fs, fv| {
                const ok = try_inline_contains_scalar(pool, fs, fv) orelse return null;
                if (!ok) return false;
            }
            return true;
        }
        return null;
    }

    inline fn exec_membership(
        self: *VmExec,
        want_in: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.empty_set != none);
        const s = self.stack[sp.* - 1];
        const x = self.stack[sp.* - 2];
        if (try_inline_contains(pool, s, x)) |yes| {
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
            return .ok;
        }
        if (pool.tag(s) == .lazy_fcn) return .fallback;
        if (pool.try_fast_contains(s, x) catch |err| return map_err(err)) |yes| {
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
            return .ok;
        }
        return self.exec_membership_slow(want_in, pool, s, x, sp);
    }

    noinline fn exec_membership_slow(
        self: *VmExec,
        want_in: bool,
        pool: *ValuePool,
        s: ValueId,
        x: ValueId,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(s != none and x != none);
        const base = pool.mem_begin(s, x) catch |err| return map_err(err);
        const step = pool.mem_step(base, null) catch |err| return map_err(err);
        switch (step) {
            .done => |yes| {
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
                return .ok;
            },
            .filter => {
                value.truncate_list(&pool.mem_stack, base);
                return .fallback;
            },
        }
    }

    inline fn cached_tail(
        rc: RunCtx,
        pool: *ValuePool,
        s: ValueId,
    ) error{OutOfMemory}!?ValueId {
        assert(s != none);
        assert(pool.tag(s) == .tuple);
        const pctx = rc.packed_ctx orelse return null;
        const oc = pctx.op_cache orelse return null;
        if (ValuePool.is_scratch(s)) return null;
        if (oc.get(packed_row.WorkerOpCache.op_tail, s, none)) |hit| return hit;
        const r = pool.mk_tuple_tail(s) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (!ValuePool.is_scratch(r)) {
            oc.put(packed_row.WorkerOpCache.op_tail, s, none, r);
            return r;
        }
        const lid = (pctx.leaves.lookup_frozen(pool, r) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return r,
        }) orelse return r;
        const pv = pctx.leaves.val_of(lid);
        oc.put(packed_row.WorkerOpCache.op_tail, s, none, pv);
        return pv;
    }

    inline fn lookup_cached_leaf(
        pctx: *const PackedExecCtx,
        pool: *ValuePool,
        r: ValueId,
    ) error{OutOfMemory}!?packed_row.LeafId {
        assert(r != none);
        assert(pctx.schema.active);
        return pctx.leaves.lookup_frozen(pool, r) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => null,
        };
    }

    inline fn cached_append(
        rc: RunCtx,
        pool: *ValuePool,
        s: ValueId,
        x: ValueId,
    ) error{OutOfMemory}!?ValueId {
        assert(s != none and x != none);
        assert(pool.tag(s) == .tuple);
        const pctx = rc.packed_ctx orelse return null;
        const oc = pctx.op_cache orelse return null;
        if (ValuePool.is_scratch(s) or ValuePool.is_scratch(x)) return null;
        if (oc.get(packed_row.WorkerOpCache.op_append, s, x)) |hit| return hit;
        const r = pool.mk_tuple_append(s, x) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const lid = (pctx.leaves.lookup_frozen(pool, r) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return r,
        }) orelse return r;
        const pv = pctx.leaves.val_of(lid);
        oc.put(packed_row.WorkerOpCache.op_append, s, x, pv);
        return pv;
    }

    noinline fn exec_binary_stdlib(
        self: *VmExec,
        op: Op,
        rc: RunCtx,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.empty_set != none);
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        if ((op == .set_cup or op == .set_diff) and
            !ValuePool.is_scratch(a) and !ValuePool.is_scratch(b))
        {
            if (rc.packed_ctx) |pctx| {
                if (pctx.op_cache) |oc| {
                    const cop: u8 = if (op == .set_cup)
                        packed_row.WorkerOpCache.op_cup
                    else
                        packed_row.WorkerOpCache.op_diff;
                    if (oc.get(cop, a, b)) |hit| {
                        sp.* -= 1;
                        self.stack[sp.* - 1] = hit;
                        return .ok;
                    }
                    const r = (if (op == .set_cup)
                        stdlib.set_union(pool, a, b)
                    else
                        stdlib.set_difference(pool, a, b)) catch |err| return map_err(err);
                    const final_r = if (!ValuePool.is_scratch(r)) blk: {
                        oc.put(cop, a, b, r);
                        break :blk r;
                    } else blk: {
                        const lid_opt = try lookup_cached_leaf(pctx, pool, r);
                        const lid = lid_opt orelse break :blk r;
                        const pv = pctx.leaves.val_of(lid);
                        oc.put(cop, a, b, pv);
                        break :blk pv;
                    };
                    sp.* -= 1;
                    self.stack[sp.* - 1] = final_r;
                    return .ok;
                }
            }
        }
        const r = switch (op) {
            .set_cup => stdlib.set_union(pool, a, b),
            .set_cap => stdlib.set_intersect(pool, a, b),
            .set_diff => stdlib.set_difference(pool, a, b),
            .seq_cat => stdlib.seq_concat(pool, a, b),
            .fcn_single => stdlib.colon_gt(pool, a, b),
            .fcn_combine => stdlib.at_at(pool, a, b),
            .fcn_set => blk: {
                if (!pool.is_set(a) or !pool.is_set(b)) return .eval_failed;
                break :blk pool.mk_fcn_set(a, b);
            },
            else => unreachable,
        } catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    noinline fn exec_unary_val(
        self: *VmExec,
        op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1);
        assert(pool.empty_set != none);
        const v = self.stack[sp.* - 1];
        const r = switch (op) {
            .powerset => blk: {
                if (!pool.is_set(v)) return .eval_failed;
                break :blk pool.mk_subset(v);
            },
            .big_union => stdlib.big_union(pool, v),
            .domain => blk: {
                if (pool.tag(v) == .lazy_fcn) return .fallback;
                break :blk pool.domain(v);
            },
            else => unreachable,
        } catch |err| return map_err(err);
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    noinline fn exec_fcn_apply_slow(
        self: *VmExec,
        argc: u16,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* > argc);
        assert(pool.empty_set != none);
        const f = self.stack[sp.* - argc - 1];
        if (pool.tag(f) == .lazy_fcn) return .fallback;
        const arg = if (argc == 1)
            self.stack[sp.* - 1]
        else
            pool.mk_tuple(self.stack[sp.* - argc .. sp.*]) catch |err| return map_err(err);
        const r = pool.fcn_apply(f, arg) catch |err| return map_err(err);
        sp.* -= argc;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    noinline fn exec_field_access_slow(
        self: *VmExec,
        model: *const CompiledModel,
        field_idx: u16,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1);
        assert(field_idx < model.field_names.len);
        const rec = self.stack[sp.* - 1];
        if (pool.tag(rec) == .lazy_fcn) return .fallback;
        const key = pool.mk_str(model.field_names[field_idx]) catch |err| return map_err(err);
        self.stack[sp.* - 1] = pool.fcn_apply(rec, key) catch |err| return map_err(err);
        return .ok;
    }

    fn exec_except_step(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        assert(st.sp >= 2);
        assert(st.ep <= self.except_pos.len);
        const key = self.stack[st.sp - 1];
        const base = self.stack[st.sp - 2];
        if (pool.tag(base) == .lazy_fcn) return .fallback;
        if (!pool.is_fcn_like(base)) return .eval_failed;
        if (st.ep >= self.except_pos.len) return .fallback;
        const pos = pool.fcn_find_fast(base, key) orelse
            (pool.fcn_find(base, key) catch |err| return map_err(err)) orelse {
            st.sp -= 1 + inst.c;
            st.ep -= inst.c;
            st.pc = st.base + inst.b;
            return .ok;
        };
        const child = pool.fcn_val_at(base, pos);
        self.except_pos[st.ep] = pos;
        st.ep += 1;
        st.sp -= 1;
        if (inst.flags != 0) {
            self.locals[st.local_base + inst.a] = child;
        } else {
            if (st.sp >= max_vm_stack) return .fallback;
            self.stack[st.sp] = child;
            st.sp += 1;
        }
        return .ok;
    }

    fn exec_except_unwind(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const path_len = inst.a;
        assert(st.sp >= 1 + path_len and st.ep >= path_len);
        assert(st.ep <= self.except_pos.len);
        st.sp -= 1;
        var v = self.stack[st.sp];
        var k: u16 = 0;
        while (k < path_len) : (k += 1) {
            st.ep -= 1;
            const pos = self.except_pos[st.ep];
            st.sp -= 1;
            const g = self.stack[st.sp];
            v = pool.fcn_replace(g, pos, v) catch |err| return map_err(err);
        }
        self.stack[st.sp] = v;
        st.sp += 1;
        return .ok;
    }

    fn match_unsorted_rec_eq(
        pool: *ValuePool,
        rnames: []const StrId,
        rvals: []const ValueId,
        fnames: []const StrId,
        lvals: []const ValueId,
        lit_first: bool,
    ) value.Error!bool {
        assert(rnames.len == fnames.len);
        assert(rnames.len <= 16);
        var perm: [16]u8 = undefined;
        for (rnames, 0..) |rn, k| {
            var found: u8 = 255;
            for (fnames, 0..) |fnm, j| {
                if (fnm == rn) {
                    found = @intCast(j);
                    break;
                }
            }
            if (found == 255) return false;
            perm[k] = found;
        }
        for (rvals, 0..) |rv, k| {
            const lv = lvals[perm[k]];
            const a = if (lit_first) lv else rv;
            const b = if (lit_first) rv else lv;
            if (!try pool.value_eq(a, b)) return false;
        }
        return true;
    }

    noinline fn exec_eq_record(
        self: *VmExec,
        model: *const CompiledModel,
        inst: Inst,
        neg: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        const n: usize = inst.a;
        assert(n >= 1 and n <= 16);
        assert(sp.* >= n + 1);
        const lit_first = (inst.flags & 4) != 0;
        const sorted = (inst.flags & 8) != 0;
        const base = sp.* - (n + 1);
        const other = if (lit_first) self.stack[sp.* - 1] else self.stack[base];
        const lvals = if (lit_first)
            self.stack[base .. base + n]
        else
            self.stack[base + 1 .. base + 1 + n];
        const fnames = model.field_names[inst.b..][0..n];
        var eq = false;
        if (pool.record_kids(other)) |kids| {
            if (kids.len == n * 2) {
                const rnames = kids[0..n];
                const rvals = kids[n .. 2 * n];
                if (sorted) {
                    eq = std.mem.eql(u32, rnames, fnames);
                    if (eq) {
                        for (rvals, lvals) |rv, lv| {
                            const a = if (lit_first) lv else rv;
                            const b = if (lit_first) rv else lv;
                            if (!(pool.value_eq(a, b) catch |err| return map_err(err))) {
                                eq = false;
                                break;
                            }
                        }
                    }
                } else {
                    eq = match_unsorted_rec_eq(
                        pool,
                        rnames,
                        rvals,
                        fnames,
                        lvals,
                        lit_first,
                    ) catch |err| return map_err(err);
                }
            }
        } else {
            const rec = pool.mk_record(fnames, lvals) catch |err| return map_err(err);
            const a = if (lit_first) rec else other;
            const b = if (lit_first) other else rec;
            eq = pool.value_eq(a, b) catch |err| return map_err(err);
        }
        sp.* = base + 1;
        self.stack[base] = @intFromBool(if (neg) !eq else eq);
        return .ok;
    }

    noinline fn exec_eq_tuple(
        self: *VmExec,
        inst: Inst,
        neg: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        const n: usize = inst.a;
        assert(n >= 1 and n <= 16);
        assert(sp.* >= n + 1);
        const lit_first = (inst.flags & 4) != 0;
        const base = sp.* - (n + 1);
        const other = if (lit_first) self.stack[sp.* - 1] else self.stack[base];
        const lvals = if (lit_first)
            self.stack[base .. base + n]
        else
            self.stack[base + 1 .. base + 1 + n];
        var eq = false;
        if (pool.tuple_kids(other)) |rvals| {
            if (rvals.len == n) {
                eq = true;
                for (rvals, lvals) |rv, lv| {
                    const a = if (lit_first) lv else rv;
                    const b = if (lit_first) rv else lv;
                    if (!(pool.value_eq(a, b) catch |err| return map_err(err))) {
                        eq = false;
                        break;
                    }
                }
            }
        } else {
            const tup = pool.mk_tuple(lvals) catch |err| return map_err(err);
            const a = if (lit_first) tup else other;
            const b = if (lit_first) other else tup;
            eq = pool.value_eq(a, b) catch |err| return map_err(err);
        }
        sp.* = base + 1;
        self.stack[base] = @intFromBool(if (neg) !eq else eq);
        return .ok;
    }

    noinline fn exec_ctor_op(
        self: *VmExec,
        model: *const CompiledModel,
        inst: Inst,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= inst.a);
        assert(pool.empty_set != none);
        const n = inst.a;
        const slice = self.stack[sp.* - n .. sp.*];
        if (inst.op == .cross) {
            for (slice) |s| if (!pool.is_set(s)) return .eval_failed;
        }
        const r = switch (inst.op) {
            .mk_tuple => pool.mk_tuple(slice),
            .mk_set => pool.mk_set_raw(slice),
            .mk_record => blk: {
                const names = model.field_names[inst.b .. inst.b + n];
                const p2 = n == 2 and !ValuePool.is_scratch(slice[0]) and
                    !ValuePool.is_scratch(slice[1]);
                if (p2) {
                    if (pool.find_perm_record2(names[0], names[1], slice[0], slice[1])) |hit| {
                        break :blk hit;
                    }
                }
                break :blk pool.mk_record(names, slice);
            },
            .mk_rec_set => blk: {
                assert(n <= 32);
                const raw_names = model.field_names[inst.b .. inst.b + n];
                var names: [32]StrId = undefined;
                var vals: [32]ValueId = undefined;
                for (raw_names, 0..) |nm, k| {
                    var j = k;
                    while (j > 0 and names[j - 1] > nm) : (j -= 1) {
                        names[j] = names[j - 1];
                        vals[j] = vals[j - 1];
                    }
                    names[j] = nm;
                    vals[j] = slice[k];
                }
                break :blk pool.mk_rec_set(names[0..n], vals[0..n]);
            },
            .cross => pool.mk_cross(slice),
            else => unreachable,
        } catch |err| return map_err(err);
        sp.* -= n;
        self.stack[sp.*] = r;
        sp.* += 1;
        return .ok;
    }

    fn map_err(err: value.Error) error{OutOfMemory}!StepStatus {
        assert(err == error.EvalFailed or err == error.OutOfMemory);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        assert(err == error.EvalFailed);
        return .eval_failed;
    }
};

// ==================================================================== Ordered Emission Oracle

const testing = std.testing;
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");

fn check_oracle_invs(env: *ModelEnv, vm: *VmExec, s: []const ValueId) !bool {
    assert(s.len == env.var_count());
    assert(env.frozen);
    const cm = &env.compiled;
    var parent_inv_ok = true;
    for (env.invariants.items, 0..) |inv, ji| {
        const ast_b = env.eval_pred(inv, s, null);
        if (cm.invariants[ji].entry != invalid_pc) {
            const vr = try vm.eval_bool(cm, cm.invariants[ji].entry, env, s, null);
            switch (vr) {
                .ok => |vb| {
                    const ab = try ast_b;
                    try testing.expectEqual(ab, vb);
                    if (!ab) parent_inv_ok = false;
                },
                .eval_failed => {
                    try testing.expectError(error.EvalFailed, ast_b);
                    parent_inv_ok = false;
                },
                .fallback => if (!(ast_b catch false)) {
                    parent_inv_ok = false;
                },
            }
        } else if (!(ast_b catch false)) {
            parent_inv_ok = false;
        }
    }
    return parent_inv_ok;
}

fn check_oracle_step(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    vm: *VmExec,
    s: []const ValueId,
    next_f: *std.ArrayList(ValueId),
) !void {
    assert(s.len == env.var_count());
    assert(env.frozen);
    const cm = &env.compiled;
    const n = env.var_count();
    const parent_ok = try check_oracle_invs(env, vm, s);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    const ast_err = env.eval_next(s, &ast_rows, &ast_acts);
    const vm_err = run_vm_actions(env, vm, s, &vm_rows, &vm_acts);
    if (ast_err) |_| {
        try vm_err;
        try testing.expectEqualSlices(u32, ast_acts.items, vm_acts.items);
        try testing.expectEqual(ast_rows.items.len, vm_rows.items.len);
        for (ast_rows.items, vm_rows.items) |av, vv| {
            try testing.expect(try env.pool.value_eq(av, vv));
        }
        for (vm_acts.items, 0..) |ai, k| {
            const t = vm_rows.items[k * n .. (k + 1) * n];
            const ca = cm.actions[ai];
            if (parent_ok and ca.masks_closed) {
                for (env.invariants.items, 0..) |inv, ji| {
                    const ci = cm.invariants[ji];
                    if (ci.masks_closed and ci.is_pure_total and
                        (ca.write_mask & ci.read_cur_mask) == 0)
                    {
                        try testing.expect(try env.eval_pred(inv, t, null));
                    }
                }
            }
            if (next_f.items.len / n < 32) {
                for (t) |tv| try next_f.append(gpa, try env.pool.promote(tv));
            }
        }
    } else |ae| {
        try testing.expectError(ae, vm_err);
    }
}

fn run_vm_actions(
    env: *ModelEnv,
    vm: *VmExec,
    s: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    const cm = &env.compiled;
    const n = env.var_count();
    assert(s.len == n);
    assert(cm.actions.len == env.actions.items.len);
    for (env.actions.items, 0..) |_, ai| {
        const ca = cm.actions[ai];
        if (ca.index_var != invalid_u16) {
            if (try VmExec.dispatch_skip(ca, &env.pool, s)) continue;
        }
        if (ca.fast_body_entry != invalid_pc) {
            const ar = try vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                s,
                n,
                rows,
                acts,
                @intCast(ai),
            );
            if (ar == .done) continue;
        } else if (ca.guard_entry != invalid_pc) {
            const gr = try vm.eval_bool(cm, ca.guard_entry, env, s, null);
            if (gr == .ok and !gr.ok) continue;
        }
        try env.eval_next_one(@intCast(ai), s, rows, acts);
    }
}

fn check_oracle_model(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
    expect_compiled_actions: bool,
) !void {
    assert(tla_src.len > 0);
    assert(cfg_src.len > 0);
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root_mod = try parser.parse_module_diagnostic(gpa, &strings, &store, tla_src, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root_mod, &cfg);
    defer env.deinit();
    if (expect_compiled_actions) {
        var any_fast = false;
        for (env.compiled.actions) |a| {
            if (a.fast_body_entry != invalid_pc or a.guard_entry != invalid_pc) any_fast = true;
        }
        try testing.expect(any_fast);
    }
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    try env.eval_init(&init_rows);
    const n = env.var_count();
    var frontier: std.ArrayList(ValueId) = .empty;
    defer frontier.deinit(gpa);
    for (init_rows.items) |v| try frontier.append(gpa, try env.pool.promote(v));
    env.reset_scratch();
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var round: u32 = 0;
    while (round < 2 and frontier.items.len > 0) : (round += 1) {
        var next_f: std.ArrayList(ValueId) = .empty;
        defer next_f.deinit(gpa);
        const fcount = @min(frontier.items.len / n, 32);
        for (0..fcount) |si| {
            try check_oracle_step(gpa, &env, &vm, frontier.items[si * n .. (si + 1) * n], &next_f);
            env.reset_scratch();
        }
        frontier.clearRetainingCapacity();
        try frontier.appendSlice(gpa, next_f.items);
    }
}

test "general_ir Ordered Emission Oracle: PlusCal pc index, EXCEPT @, LET, quantifiers, PINS" {
    const tla =
        \\---- MODULE OraclePlusCal ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES pc, x, y, bag
        \\vars == <<pc, x, y, bag>>
        \\Init == pc = [p \in 1..2 |-> "a"] /\ x = 0 /\ y = [k \in 1..2 |-> 0] /\ bag = {}
        \\StepA(p) ==
        \\  /\ pc[p] = "a"
        \\  /\ x < 3
        \\  /\ LET d == x + 1 IN
        \\     /\ x' = d
        \\     /\ pc' = [pc EXCEPT ![p] = "b"]
        \\     /\ y' = [y EXCEPT ![p] = @ + p]
        \\     /\ UNCHANGED bag
        \\StepB(p) ==
        \\  /\ pc[p] = "b"
        \\  /\ IF y[p] > 1 THEN bag' = bag \cup {p} ELSE UNCHANGED bag
        \\  /\ pc' = [pc EXCEPT ![p] = "a"]
        \\  /\ UNCHANGED <<x, y>>
        \\Nondet ==
        \\  /\ x = 3
        \\  /\ \E v \in 1..2 : x' = v /\ UNCHANGED <<pc, y, bag>>
        \\Next == (\E p \in 1..2 : StepA(p) \/ StepB(p)) \/ Nondet
        \\InvX == x >= 0 /\ x <= 3
        \\InvBag == \A e \in bag : e \in 1..2
        \\InvY == \A k \in 1..2 : y[k] >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS InvX InvBag InvY\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "general_ir Ordered Emission Oracle: short-circuiting call-by-name errors and EXCEPT miss" {
    const tla =
        \\---- MODULE OracleErrors ----
        \\EXTENDS Integers
        \\VARIABLES x, f
        \\SafeDiv(g, d) == g /\ (1 \div d = 1)
        \\Init == x \in 0..2 /\ f = [k \in 1..2 |-> k]
        \\Act1 ==
        \\  /\ SafeDiv(x > 0, x)
        \\  /\ x' = x - 1
        \\  /\ f' = [f EXCEPT ![99] = 1 \div 0, ![1] = @ + 1]
        \\Act2 ==
        \\  /\ x = 0
        \\  /\ x' = 2
        \\  /\ UNCHANGED f
        \\Next == Act1 \/ Act2
        \\Inv == (x = 0) \/ (1 \div x >= 0)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "general_ir Ordered Emission Oracle: randomized multi-action state machines" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x11B_04AC1E);
    const rnd = prng.random();
    var case_idx: u32 = 0;
    while (case_idx < 25) : (case_idx += 1) {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        const bound_hi = rnd.intRangeAtMost(u32, 2, 4);
        const p1 = rnd.intRangeAtMost(u32, 0, bound_hi);
        const p2 = rnd.intRangeAtMost(u32, 0, bound_hi);
        try buf.print(gpa,
            \\---- MODULE Rnd{d} ----
            \\EXTENDS Integers, FiniteSets
            \\VARIABLES a, b, s
            \\Init == a \in 0..{d} /\ b \in 0..1 /\ s = {{}}
            \\A1 == /\ a = {d} /\ a' = (a + 1) % {d} /\ UNCHANGED <<b, s>>
            \\A2 == /\ a # {d}
            \\      /\ IF b = 0 THEN (b' = 1 /\ s' = s \cup {{a}})
            \\         ELSE (b' = 0 /\ s' = s \ {{a}})
            \\      /\ UNCHANGED a
            \\A3 == /\ a = {d} /\ \E k \in 0..1 : b' = k /\ UNCHANGED <<a, s>>
            \\Next == A1 \/ A2 \/ A3
            \\InvA == a >= 0 /\ a <= {d}
            \\InvB == b \in {{0, 1}}
            \\InvS == \A e \in s : e >= 0 /\ e <= {d}
            \\====
            \\
        , .{ case_idx, bound_hi, p1, bound_hi + 1, p2, p2, bound_hi, bound_hi });
        try check_oracle_model(
            gpa,
            buf.items,
            "INIT Init\nNEXT Next\nINVARIANTS InvA InvB InvS\n",
            true,
        );
    }
}

test "general_ir: primed LET marks action mask opaque and forward-ref LET matches AST" {
    const gpa = testing.allocator;
    const tla_let =
        \\---- MODULE ForwardLet ----
        \\EXTENDS Integers
        \\VARIABLES x, b
        \\Init == x = 0 /\ b = 10
        \\Next ==
        \\  /\ x' = (LET a == b + 1  b == 2 IN a)
        \\  /\ b' = b
        \\Inv == x <= 3
        \\====
    ;
    try check_oracle_model(gpa, tla_let, "INIT Init\nNEXT Next\nINVARIANT Inv\n", true);

    const tla_primed_let =
        \\---- MODULE PrimedLetMask ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == LET v == x IN v' = 1 /\ UNCHANGED y
        \\Next == A
        \\Inv == x = 0
        \\====
    ;
    try check_oracle_model(gpa, tla_primed_let, "INIT Init\nNEXT Next\nINVARIANT Inv\n", false);
}

test "general_ir Ordered Emission Oracle: nondet actions, multi-EXCEPT, CASE, CHOOSE, comps" {
    const tla =
        \\---- MODULE OracleWave12Ch2 ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES pc, m, s, x
        \\Procs == {"p1", "p2"}
        \\Init ==
        \\  /\ pc = [p \in Procs |-> "a"]
        \\  /\ m = [p \in Procs |-> [q \in Procs |-> 0]]
        \\  /\ s = {}
        \\  /\ x = 0
        \\ActNondet ==
        \\  \E p, q \in Procs :
        \\    /\ pc[p] = "a"
        \\    /\ \/ /\ m' = [m EXCEPT ![p][q] = @ + 1]
        \\          /\ pc' = [pc EXCEPT ![p] = "b"]
        \\          /\ x' \in 1..2
        \\          /\ s' \subseteq {p, q}
        \\       \/ /\ CASE p = q -> x' = 2
        \\               [] OTHER -> x' = 1
        \\          /\ m' = m
        \\          /\ pc' = [pc EXCEPT ![p] = "b"]
        \\          /\ s' = {k \in Procs : m[p][k] = 0}
        \\ActReset ==
        \\  \E p \in Procs :
        \\    /\ pc[p] = "b"
        \\    /\ LET best == CHOOSE v \in 1..2 : v >= x
        \\           pairs == {<<a, b>> : a \in Procs, b \in 1..2}
        \\           filt == {<<a, b>> \in pairs : b = best}
        \\       IN /\ x' = Cardinality(filt)
        \\          /\ pc' = [pc EXCEPT ![p] = "a"]
        \\          /\ m' = [a \in Procs |-> [b \in Procs |-> 0]]
        \\          /\ s' = {a \in Procs : \E <<u, v>> \in filt : u = a /\ v = best}
        \\Next == ActNondet \/ ActReset
        \\Inv ==
        \\  /\ x \in 0..2
        \\  /\ pc \in [Procs -> {"a", "b"}]
        \\  /\ \A p, q \in Procs : m[p][q] \in 0..2
        \\  /\ <<x, x>> \in (0..2) \X (0..2)
        \\  /\ [a |-> x, b |-> "a"] \in [a : 0..2, b : {"a", "b"}]
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "waveG: Cardinality(filter), LET cache (with primed ref), and Maximum oracle" {
    const tla =
        \\---- MODULE WaveGOracle ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES f, s, x
        \\Dom == 1..3
        \\Maximum(S) ==
        \\  LET Max[T \in SUBSET S] ==
        \\    IF T = {} THEN -1
        \\    ELSE LET n == CHOOSE y \in T : TRUE
        \\             r == Max[T \ {n}]
        \\         IN IF n >= r THEN n ELSE r
        \\  IN Max[S]
        \\Init == f = [i \in Dom |-> 0] /\ s = {} /\ x = 0
        \\Step ==
        \\  \E i \in Dom :
        \\    /\ f[i] < 2
        \\    /\ LET flt == {k \in Dom : f[k] > 0}
        \\           mx == Maximum(flt)
        \\           c == Cardinality({k \in Dom : f[k] = 0})
        \\       IN /\ f' = [f EXCEPT ![i] = @ + 1]
        \\          /\ s' = s \union {i}
        \\          /\ x' = mx + c + Cardinality(flt) + (IF mx = -1 THEN 0 ELSE mx)
        \\Next == Step
        \\Inv == x >= -1 /\ Cardinality({k \in Dom : f[k] >= 0}) = 3
        \\====
    ;
    try check_oracle_model(
        testing.allocator,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        true,
    );
}

test "general_ir: RECURSIVE non-tail memoization and deep tail-call reuse oracle" {
    const tla =
        \\---- MODULE RecOracle ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, next_f, y
        \\RECURSIVE SumUp(_, _)
        \\SumUp(k, acc) == IF k = 0 THEN acc ELSE SumUp(k - 1, acc + k)
        \\RECURSIVE Fib(_)
        \\Fib(k) == IF k <= 1 THEN k ELSE Fib(k - 1) + Fib(k - 2)
        \\RECURSIVE WalkState(_, _)
        \\WalkState(idx, rem) ==
        \\  IF rem = 0 THEN idx
        \\  ELSE WalkState(next_f[idx], rem - 1)
        \\Init ==
        \\  /\ x \in 1..3
        \\  /\ next_f = [i \in 1..3 |-> IF i = 3 THEN 1 ELSE i + 1]
        \\  /\ y = 0
        \\Next ==
        \\  /\ y' = SumUp(x + 2, 0) + Fib(x + 6) + WalkState(x, 200)
        \\  /\ x' = next_f[x]
        \\  /\ UNCHANGED next_f
        \\Inv == y >= 0
        \\====
    ;
    try check_oracle_model(
        testing.allocator,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        true,
    );
}

test "general_ir: RECURSIVE inside parameterized INSTANCE and FilterOp in_set" {
    const src =
        \\---- MODULE RecOuter ----
        \\EXTENDS Integers
        \\VARIABLE acc
        \\Double(k) == k * 2
        \\I == INSTANCE RecInner WITH BaseFn <- Double
        \\MatchSet(S, lo) == {x \in S : x > lo}
        \\Init == acc = 0
        \\Next ==
        \\  IF 4 \in MatchSet(1..5, acc + 2) /\ 2 \notin MatchSet(1..5, acc + 2)
        \\  THEN acc' = I!FoldRange(acc + 1, 5)
        \\  ELSE UNCHANGED acc
        \\Inv == acc \in {0, 30}
        \\====
        \\---- MODULE RecInner ----
        \\EXTENDS Integers
        \\CONSTANT BaseFn(_)
        \\VARIABLE acc
        \\RECURSIVE FoldRange(_, _)
        \\FoldRange(lo, hi) ==
        \\  IF lo > hi THEN 0
        \\  ELSE BaseFn(lo) + FoldRange(lo + 1, hi)
        \\====
    ;
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    try module_loader.load_source(gpa, testing.io, &strings, &store, src, &loaded, &diag);
    const root = loaded.root;
    loaded.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\nINVARIANT Inv\n", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    defer env.deinit();
    try testing.expect(env.compiled.rec_defs.len >= 1);
    try testing.expect(env.compiled.rec_defs[0].entry != invalid_pc);
    try testing.expect(env.compiled.rec_defs[0].is_pure);
    try testing.expect(env.compiled.actions.len > 0);
    try testing.expect(env.compiled.actions[0].fast_body_entry != invalid_pc);
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(gpa);
    try env.eval_init(&inits);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try run_vm_actions(&env, &vm, inits.items[0..1], &vm_rows, &vm_acts);
    try testing.expectEqual(@as(usize, 1), vm_rows.items.len);
    try testing.expectEqual(@as(i64, 30), env.pool.int_of(vm_rows.items[0]));
}

test "general_ir: LET thunks, pair-set fusion, tuple proj, and cross-state rec memo" {
    const tla =
        \\---- MODULE Wave13Oracle ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES vs, es, acc
        \\dag == <<vs, es>>
        \\Verts(d) == d[1]
        \\Edgs(d) == d[2]
        \\Kids(d, v) == {c \in Verts(d) : <<v, c>> \in Edgs(d)}
        \\RECURSIVE Reach(_, _)
        \\Reach(d, s) == IF s = {} THEN {} ELSE
        \\  LET ch == {c \in Verts(d) : \E v \in s : <<v, c>> \in Edgs(d)} IN
        \\    ch \cup Reach(d, ch)
        \\Init ==
        \\  /\ vs = {1, 2, 3, 4}
        \\  /\ es = {<<2, 1>>, <<3, 1>>, <<4, 2>>, <<4, 3>>}
        \\  /\ acc = 0
        \\Step ==
        \\  LET hi == {x \in vs : x >= 2}
        \\      bad == 1 \div acc
        \\      r4 == Reach(dag, {4})
        \\  IN /\ acc < 2
        \\     /\ acc' = IF acc = 0 THEN 1 ELSE acc + bad
        \\     /\ vs' = vs
        \\     /\ es' = es
        \\     /\ \A x \in hi : x >= 2
        \\     /\ 3 \in hi
        \\     /\ {1, 2} \subseteq r4
        \\     /\ \A c \in Kids(dag, 4) : c < 4
        \\Next == Step
        \\Inv ==
        \\  /\ \A v \in vs : \A c \in Kids(dag, v) : c < v
        \\  /\ \A e \in es : {e[1], e[2]} \subseteq vs
        \\  /\ {1, 2, 3} \subseteq Reach(dag, {4})
        \\====
    ;
    try check_oracle_model(
        testing.allocator,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
        true,
    );
}

test "general_ir: wave14 powerset filter, filtered fold, short-circuit order, and forall_set_grow" {
    const stub_fse =
        \\---- MODULE FiniteSetsExt ----
        \\FoldSet(op(_, _), base, S) == base
        \\====
    ;
    const stub_fn =
        \\---- MODULE Functions ----
        \\FoldFunctionOnSet(op(_, _), base, f, S) == base
        \\====
    ;
    const tla =
        \\---- MODULE Wave14Oracle ----
        \\EXTENDS Integers, FiniteSets, FiniteSetsExt, Functions
        \\VARIABLES vs, es, f, flag
        \\N == {1, 2, 3}
        \\IsQuorum(Q) == Q \in {{1, 2}, {1, 3}, {2, 3}, {1, 2, 3}}
        \\Node(v) == v[1]
        \\Rng(a, b) == {i \in N : a <= i /\ i <= b}
        \\HiVerts == {v \in vs : v[2] = 1}
        \\CheckQ(S) == LET big == {v \in S : v[2] = 1} IN IsQuorum({Node(v) : v \in big})
        \\BestV(S) == CHOOSE v \in S : \A w \in S : v[1] >= w[1]
        \\Init ==
        \\  /\ vs = {<<1, 1>>, <<2, 1>>, <<3, 1>>}
        \\  /\ es = {}
        \\  /\ f = [i \in N |-> i]
        \\  /\ flag = FALSE
        \\Step ==
        \\  \E deliv \in SUBSET HiVerts :
        \\    /\ IsQuorum({Node(v) : v \in deliv})
        \\    /\ CheckQ(deliv)
        \\    /\ LET b == BestV(deliv)
        \\           s == FoldFunctionOnSet(+, 0, f, Rng(1, b[1]))
        \\           k == FoldSet(+, 0, {i \in N : i <= b[1]})
        \\       IN /\ es' = es \cup {<<b, p>> : p \in deliv}
        \\          /\ vs' = vs
        \\          /\ f' = [f EXCEPT ![b[1]] = IF s + k > 0 THEN @ ELSE 0]
        \\          /\ flag' = ~flag
        \\Next == Step
        \\Inv ==
        \\  /\ \A e \in es : e = <<e[1], e[2]>> /\ {e[1], e[2]} \subseteq vs
        \\  /\ \/ FoldFunctionOnSet(+, 0, f, Rng(1, 3)) > 0
        \\     \/ flag = TRUE
        \\     \/ flag = FALSE
        \\====
    ;
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    _ = try parser.parse_module_diagnostic(gpa, &strings, &store, stub_fse, &diag);
    _ = try parser.parse_module_diagnostic(gpa, &strings, &store, stub_fn, &diag);
    const root = try parser.parse_module_diagnostic(gpa, &strings, &store, tla, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\nINVARIANT Inv\n", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    defer env.deinit();
    try testing.expect(env.compiled.ps_filters.len >= 1);
    try testing.expect(env.compiled.inv_clauses.len >= 2);
    try testing.expectEqual(ClauseKind.forall_set_grow, env.compiled.inv_clauses[0].kind);
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(gpa);
    try env.eval_init(&inits);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    const cur = inits.items[0..env.var_count()];
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(&env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expect(vm_acts.items.len == 4);
}

test "wave16: compiled Assert, beta-fcn, HO seq, rec_fcn in action, and ENABLED" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Wave16CompiledOps ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLE x, seq
        \\Dist[a, b \in 0..4] == IF a > b THEN a - b ELSE b - a
        \\SafeRec(k, lim) ==
        \\  LET R[n \in 0..4] ==
        \\        IF n = 0 THEN TRUE
        \\        ELSE (\A j \in 0..1 : j <= lim) /\ R[n - 1]
        \\  IN R[k]
        \\Inc == x < 3 /\ x' = x + 1 /\ UNCHANGED seq
        \\Init == x = 0 /\ seq = <<3, 1, 2>>
        \\Next ==
        \\  \/ /\ Assert(x >= 0, "ok")
        \\     /\ SafeRec(x, 2)
        \\     /\ ENABLED Inc
        \\     /\ x' = x + 1
        \\     /\ seq' = SortSeq(SelectSeq(seq, LAMBDA e : Dist[e, 0] > 0), LAMBDA u, v : u <= v)
        \\  \/ /\ ~ENABLED Inc
        \\     /\ UNCHANGED <<x, seq>>
        \\Inv ==
        \\  /\ \A a \in 0..2, j \in 1..2 : SafeRec(a, j)
        \\  /\ ~SafeRec(1, 0)
        \\  /\ Dist[x, 0] = x
        \\  /\ Len(SelectSeq(seq, LAMBDA e : e >= 2)) = 2
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root = try parser.parse_module_diagnostic(gpa, &strings, &store, tla, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\nINVARIANT Inv\n", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    defer env.deinit();
    try testing.expect(env.compiled.parallel_safe);
    for (env.compiled.actions) |a| try testing.expect(a.fast_body_entry != invalid_pc);
    for (env.compiled.invariants) |p| try testing.expect(p.entry != invalid_pc);
    try testing.expect(env.compiled.rec_defs.len >= 2);
    for (env.compiled.rec_defs) |rd| try testing.expect(rd.entry != invalid_pc);

    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(gpa);
    try env.eval_init(&inits);
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    const cur = inits.items[0..env.var_count()];
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(&env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expectEqual(@as(usize, 1), vm_acts.items.len);
    const inv_res = try vm.eval_bool(
        &env.compiled,
        env.compiled.invariants[0].entry,
        &env,
        cur,
        null,
    );
    try testing.expectEqual(EvalBoolResult{ .ok = true }, inv_res);
    // Check x = 3 where ~ENABLED Inc holds (vars are stored in sorted order: seq, x).
    const cur_end = [_]ValueId{ cur[0], try env.pool.mk_int(3) };
    ast_rows.clearRetainingCapacity();
    ast_acts.clearRetainingCapacity();
    vm_rows.clearRetainingCapacity();
    vm_acts.clearRetainingCapacity();
    try env.eval_next(&cur_end, &ast_rows, &ast_acts);
    try run_vm_actions(&env, &vm, &cur_end, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expectEqual(@as(usize, 1), vm_acts.items.len);
}

test "wave17: quant hoist, fast SubSeq, LET var[k] field fusion, nested @-EXCEPT, packed rec_defs" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Wave17IrOpts ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES arr, seq, dirty, y
        \\Node == {1, 2}
        \\SubAct(k) ==
        \\  LET r == arr[k] IN
        \\  /\ r.a < 2
        \\  /\ arr' = [arr EXCEPT ![k] = [@ EXCEPT !.a = @ + 1, !.b = TRUE]]
        \\  /\ UNCHANGED <<seq, dirty, y>>
        \\RecSum(k) ==
        \\  LET F[n \in 0..2] == IF n = 0 THEN 0 ELSE arr[n].a + F[n - 1] IN F[k]
        \\Init ==
        \\  /\ arr = [k \in Node |-> [a |-> 0, b |-> FALSE]]
        \\  /\ seq = <<10, 20, 30>>
        \\  /\ dirty = FALSE
        \\  /\ y = 0
        \\Next ==
        \\  \/ \E k \in Node : SubAct(k)
        \\  \/ /\ ~ENABLED SubAct(1)
        \\     /\ dirty' = TRUE
        \\     /\ seq' = SubSeq(seq, 2, 3) \o SubSeq(seq, 2, 1) \o SubSeq(seq, 1, 1)
        \\     /\ UNCHANGED <<arr, y>>
        \\StepGuard ==
        \\  /\ \A i \in 1..2 : \A j \in 1..2 : (dirty' = TRUE /\ UNCHANGED y) => (i + j >= 2)
        \\  /\ \A e \in {} : (dirty' = TRUE) => FALSE
        \\  /\ \E i \in 1..2 : (dirty' = FALSE /\ UNCHANGED y /\ i = 1)
        \\Inv ==
        \\  /\ LET r == arr[1] IN r.a >= 0 /\ (r.b \in BOOLEAN)
        \\  /\ RecSum(2) >= 0
        \\  /\ SubSeq(seq, 1, 3) = seq
        \\  /\ SubSeq(seq, 3, 1) = <<>>
        \\  /\ SubSeq(seq, 2, 2) = <<20>>
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root = try parser.parse_module_diagnostic(gpa, &strings, &store, tla, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(
        gpa,
        &strings,
        "INIT Init\nNEXT Next\nINVARIANT Inv\nACTION_CONSTRAINT StepGuard\n",
        &cfg,
    );
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    defer env.deinit();

    // Verify LET var[k].field emitted load_cur_var_idx1_field, nested @-EXCEPT flattened,
    // and StepGuard hoisted loop-invariant guards with imp_check.
    var saw_idx1_field = false;
    var saw_nested_except = false;
    var saw_eval_enabled = false;
    var saw_hoist_imp = false;
    for (env.compiled.code) |inst| {
        if (inst.op == .load_cur_var_idx1_field) saw_idx1_field = true;
        if (inst.op == .eval_enabled) saw_eval_enabled = true;
    }
    const a0 = env.compiled.actions[0];
    for (env.compiled.code[a0.fast_body_entry..][0..a0.fast_body_len]) |inst| {
        if (inst.op == .except_step) saw_nested_except = true;
    }
    try testing.expect(saw_idx1_field);
    try testing.expect(!saw_nested_except);
    try testing.expect(!saw_eval_enabled);
    try testing.expect(env.compiled.rec_defs.len >= 1);
    try testing.expectEqual(@as(usize, 1), env.compiled.action_constraints.len);
    const sg_entry = env.compiled.action_constraints[0].entry;
    try testing.expect(sg_entry != invalid_pc);
    for (env.compiled.code[sg_entry..]) |inst| {
        if (inst.op == .imp_check) saw_hoist_imp = true;
    }
    try testing.expect(saw_hoist_imp);

    // Check PackedCode specializes rec_defs too.
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(gpa);
    try env.eval_init(&inits);
    const nv = env.var_count();
    const cur = inits.items[0..nv];
    var schema = try packed_row.PackedSchema.infer_from_inits(gpa, &env.pool, inits.items, nv);
    defer schema.deinit(gpa);
    try testing.expect(schema.active);
    var pcode = try PackedCode.build(gpa, &env.compiled, &schema, &env.pool, &env.def_cache);
    defer pcode.deinit(gpa);
    try testing.expectEqual(env.compiled.rec_defs.len, pcode.rec_entries.len);
    for (pcode.rec_entries) |pe| try testing.expect(pe != invalid_pc);

    // AST vs VM parity on initial state actions and invariants.
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(&env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    try testing.expectEqual(@as(usize, 2), vm_acts.items.len);
    for (0..vm_rows.items.len) |i| {
        try testing.expect(try env.pool.value_eq(ast_rows.items[i], vm_rows.items[i]));
    }
    const inv_res = try vm.eval_bool(
        &env.compiled,
        env.compiled.invariants[0].entry,
        &env,
        cur,
        null,
    );
    try testing.expectEqual(EvalBoolResult{ .ok = true }, inv_res);
}

test "wave18: fused primed-var indexing, assign_rhs IF/LET, and lazy cup const fold oracle" {
    const tla =
        \\---- MODULE Wave18PrimedFused ----
        \\EXTENDS Integers
        \\VARIABLES node, msgs, flag
        \\Nodes == {"a", "b"}
        \\Msgs == [t : {"P"}, n : Nodes, v : 0..2] \cup [t : {"Q"}, v : 0..2]
        \\Init ==
        \\  /\ node = [n \in Nodes |-> [x |-> 0, y |-> 0]]
        \\  /\ msgs = {}
        \\  /\ flag = FALSE
        \\Score == node["a"].x + node["b"].x
        \\Step(n) ==
        \\  /\ node[n].x < 2
        \\  /\ node' = [node EXCEPT ![n].x = @ + 1, ![n].y = @ + 1]
        \\  /\ msgs' = IF node'[n].x = 1
        \\             THEN msgs \cup {[t |-> "P", n |-> n, v |-> node'[n].y]}
        \\             ELSE LET q == [t |-> "Q", v |-> Score'] IN msgs \cup {q}
        \\  /\ flag' = (node'[n].x = node'[n].y)
        \\Drop ==
        \\  /\ msgs # {}
        \\  /\ \E m \in msgs : msgs' = msgs \ {m}
        \\  /\ UNCHANGED <<node, flag>>
        \\Next == (\E n \in Nodes : Step(n)) \/ Drop
        \\TypeOK ==
        \\  /\ \A n \in Nodes : node[n] \in [x : 0..2, y : 0..2]
        \\  /\ \A m \in msgs : m \in Msgs
        \\  /\ flag \in BOOLEAN
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "wave19: fused in_domain, zero-alloc DOMAIN loops, pair lookup, and call0 cache parity" {
    const tla =
        \\---- MODULE Wave19DomainPair ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES seq, fcn, rec, grid
        \\Nodes == {"a", "b"}
        \\CallSet == [k : 1..2, d : {"Up", "Down"}]
        \\CheckCall[c \in CallSet] == c.k >= 1
        \\TotalSeq == IF Len(seq) = 0 THEN 0 ELSE seq[1] + Len(seq)
        \\Init ==
        \\  /\ seq = <<1>>
        \\  /\ fcn = [n \in Nodes |-> 0]
        \\  /\ rec = [a |-> 1, b |-> 2]
        \\  /\ grid = [x, y \in Nodes |-> TRUE]
        \\ActSeq ==
        \\  /\ Len(seq) < 3
        \\  /\ \E i \in DOMAIN seq :
        \\       /\ i \in DOMAIN seq
        \\       /\ 9 \notin DOMAIN seq
        \\       /\ seq' = Append(seq, seq[i] + 1)
        \\       /\ UNCHANGED <<fcn, rec, grid>>
        \\ActGrid ==
        \\  /\ \E x \in DOMAIN fcn : \E y \in DOMAIN rec :
        \\       /\ x \in DOMAIN fcn /\ "z" \notin DOMAIN fcn
        \\       /\ y \in DOMAIN rec /\ "z" \notin DOMAIN rec
        \\       /\ grid[x, x] = TRUE
        \\       /\ grid' = [grid EXCEPT ![x, x] = ~@]
        \\       /\ fcn' = [k \in DOMAIN fcn |-> IF k = x THEN fcn[k] + 1 ELSE fcn[k]]
        \\       /\ UNCHANGED <<seq, rec>>
        \\Next == ActSeq \/ ActGrid
        \\Inv ==
        \\  /\ CheckCall[[k |-> 1, d |-> "Up"]]
        \\  /\ (\A i \in DOMAIN seq : seq[i] >= 1)
        \\  /\ (\A x \in DOMAIN fcn, y \in DOMAIN rec : fcn[x] >= 0 /\ rec[y] >= 1)
        \\  /\ (\E k \in DOMAIN rec : rec[k] = 2)
        \\  /\ (CHOOSE k \in DOMAIN fcn : k = "a") = "a"
        \\  /\ {i \in DOMAIN seq : seq[i] > 0} = 1..Len(seq)
        \\  /\ TotalSeq = TotalSeq
        \\  /\ grid["a", "b"] = TRUE
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "wave19: in_domain preserves TLC EvalFailed on non-function and incomparable key" {
    const gpa = testing.allocator;
    const cases = [_][]const u8{
        "---- MODULE BadDom1 ----\nVARIABLE x\nInit == x = 1\nNext == x' = x\n" ++
            "Inv == 1 \\in DOMAIN [a |-> 1]\n====",
        "---- MODULE BadDom2 ----\nVARIABLE x\nInit == x = 1\nNext == x' = x\n" ++
            "Inv == 1 \\in DOMAIN x\n====",
        "---- MODULE BadDom3 ----\nVARIABLE x\nInit == x = 1\nNext == x' = x\n" ++
            "Inv == \\E k \\in DOMAIN x : TRUE\n====",
    };
    for (cases) |tla| {
        var strings: intern.StringPool = undefined;
        try intern.StringPool.init_in_place(&strings, gpa);
        defer strings.deinit(gpa);
        var store: AstStore = undefined;
        AstStore.init_in_place(&store);
        defer store.deinit(gpa);
        var diag: parser.Diagnostic = .{};
        const root = try parser.parse_module_diagnostic(gpa, &strings, &store, tla, &diag);
        var cfg: ast.CfgSpec = undefined;
        try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\nINVARIANT Inv\n", &cfg);
        defer cfg.deinit(gpa);
        var env: ModelEnv = undefined;
        try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
        defer env.deinit();
        var inits: std.ArrayList(ValueId) = .empty;
        defer inits.deinit(gpa);
        try env.eval_init(&inits);
        var vm: VmExec = .{};
        defer vm.deinit(gpa);
        const res = try vm.eval_bool(
            &env.compiled,
            env.compiled.invariants[0].entry,
            &env,
            inits.items[0..env.var_count()],
            null,
        );
        try testing.expectEqual(EvalBoolResult.eval_failed, res);
    }
}

test "exp2: inline ENABLED, choose_extrema, field_proj, eq_record, fcn_self_update parity" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Exp2ZeroMat ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES ps, ts, done
        \\P == {"p1", "p2"}
        \\Max(S) == CHOOSE x \in S : \A y \in S : x >= y
        \\Min(S) == CHOOSE x \in S : \A y \in S : x <= y
        \\Wrap(s) == [elems |-> s]
        \\StepP(p) ==
        \\  LET st == ps[p] IN
        \\  /\ st.k < 2
        \\  /\ ps' = [q \in P |-> IF q = p THEN [ps[q] EXCEPT !.k = @ + 1] ELSE ps[q]]
        \\  /\ ts' = [ts EXCEPT ![p] = [v |-> st.k + 1, ok |-> TRUE]]
        \\  /\ UNCHANGED done
        \\Init ==
        \\  /\ ps = [p \in P |-> [k |-> 0]]
        \\  /\ ts = [p \in P |-> [v |-> 0, ok |-> FALSE]]
        \\  /\ done = FALSE
        \\Next ==
        \\  \/ \E p \in P : StepP(p)
        \\  \/ /\ ~ENABLED StepP("p1")
        \\     /\ done' = TRUE
        \\     /\ UNCHANGED <<ps, ts>>
        \\Inv ==
        \\  /\ Wrap(<<ts["p1"].v, 2>>).elems = <<ts["p1"].v, 2>>
        \\  /\ Wrap(<<ts["p1"].v, 2>>) = Wrap(<<0, 2>>)
        \\  /\ ts["p1"] = [v |-> ts["p1"].v, ok |-> ts["p1"].ok]
        \\  /\ Max({x \in 1..3 : x <= ts["p1"].v + 2}) = 2
        \\  /\ Min(DOMAIN <<ts["p1"].v, 20, 30>>) = 1
        \\  /\ Max(DOMAIN <<ts["p1"].v, 20, 30>>) = 3
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root = try parser.parse_module_diagnostic(gpa, &strings, &store, tla, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\nINVARIANT Inv\n", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    defer env.deinit();
    var saw_ce = false;
    var saw_eqr = false;
    var saw_fsu = false;
    var saw_ev = false;
    for (env.compiled.code) |inst| {
        if (inst.op == .choose_init and (inst.flags & 0x40) != 0) saw_ce = true;
        if (inst.op == .eq and (inst.flags & 3) == 1) saw_eqr = true;
        if (inst.op == .except_var_begin and inst.flags == 1) saw_fsu = true;
        if (inst.op == .eval_enabled) saw_ev = true;
    }
    try testing.expect(saw_ce and saw_eqr and saw_fsu and !saw_ev);
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(gpa);
    try env.eval_init(&inits);
    const cur = inits.items[0..env.var_count()];
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(&env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    for (0..vm_rows.items.len) |i| {
        try testing.expect(try env.pool.value_eq(ast_rows.items[i], vm_rows.items[i]));
    }
    const inv_res = try vm.eval_bool(
        &env.compiled,
        env.compiled.invariants[0].entry,
        &env,
        cur,
        null,
    );
    try testing.expectEqual(EvalBoolResult{ .ok = true }, inv_res);
}

test "exp2 r3: zero-alloc set_filter empty cmp and singleton @@ parity" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Exp2R3 ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLES x, m
        \\F[k \in 1..3] == {i \in 1..3 : i = k /\ i <= x}
        \\Open == {i \in 1..3 : i > x}
        \\Init == x = 1 /\ m = (10 :> 1) @@ (20 :> 2)
        \\Next ==
        \\  \/ /\ x < 3
        \\     /\ Open /= {}
        \\     /\ F[x] /= {}
        \\     /\ {j \in DOMAIN m : j = 10} /= {}
        \\     /\ ({i \in 1..3 : i = x} \cup {i \in 1..3 : i > 10}) /= {}
        \\     /\ ({i \in 1..3 : i > 10} \cup {i \in 1..3 : i = x}) /= {}
        \\     /\ x' = x + 1
        \\     /\ m' = (m @@ ((10 + x) :> (x + 2))) @@ (20 :> (x + 5))
        \\  \/ /\ x = 3 /\ Open = {} /\ F[3] /= {}
        \\     /\ x' = x /\ m' = ((10 :> 9) @@ m)
        \\Inv ==
        \\  /\ (x < 3 => Open /= {})
        \\  /\ (x = 3 => Open = {})
        \\  /\ ({i \in 1..3 : i > 99} = {})
        \\  /\ (F[1] /= {})
        \\====
    ;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root = try parser.parse_module_diagnostic(gpa, &strings, &store, tla, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\nINVARIANT Inv\n", &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    defer env.deinit();
    var saw_build = false;
    var saw_quant = false;
    for (env.compiled.code) |inst| {
        if (inst.op == .build_begin) saw_build = true;
        if (inst.op == .quant_init) saw_quant = true;
    }
    try testing.expect(!saw_build and saw_quant);
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(gpa);
    try env.eval_init(&inits);
    const cur = inits.items[0..env.var_count()];
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    try env.eval_next(cur, &ast_rows, &ast_acts);
    try run_vm_actions(&env, &vm, cur, &vm_rows, &vm_acts);
    try testing.expectEqual(ast_acts.items.len, vm_acts.items.len);
    for (0..vm_rows.items.len) |i| {
        try testing.expect(try env.pool.value_eq(ast_rows.items[i], vm_rows.items[i]));
    }
    const inv_res = try vm.eval_bool(
        &env.compiled,
        env.compiled.invariants[0].entry,
        &env,
        cur,
        null,
    );
    try testing.expectEqual(EvalBoolResult{ .ok = true }, inv_res);
}

fn check_jit_vs_interp_state(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    vm_jit: *VmExec,
    vm_int: *VmExec,
    cur: []const ValueId,
    next_f: *std.ArrayList(ValueId),
) !void {
    const n = env.var_count();
    assert(cur.len == n and !vm_jit.disable_jit and vm_int.disable_jit);
    const cm = &env.compiled;
    for (cm.invariants) |inv| {
        if (inv.entry == invalid_pc) continue;
        const bj = try vm_jit.eval_bool(cm, inv.entry, env, cur, null);
        const bi = try vm_int.eval_bool(cm, inv.entry, env, cur, null);
        try testing.expectEqual(bi, bj);
        if (bi == .eval_failed) try testing.expectEqual(vm_int.err_node, vm_jit.err_node);
    }
    var r_jit: std.ArrayList(ValueId) = .empty;
    defer r_jit.deinit(gpa);
    var r_int: std.ArrayList(ValueId) = .empty;
    defer r_int.deinit(gpa);
    var a_jit: std.ArrayList(u32) = .empty;
    defer a_jit.deinit(gpa);
    var a_int: std.ArrayList(u32) = .empty;
    defer a_int.deinit(gpa);
    for (cm.actions, 0..) |ca, ai| {
        if (ca.fast_body_entry == invalid_pc) continue;
        r_jit.clearRetainingCapacity();
        r_int.clearRetainingCapacity();
        a_jit.clearRetainingCapacity();
        a_int.clearRetainingCapacity();
        const oj = try vm_jit.exec_action(
            cm,
            ca.fast_body_entry,
            env,
            cur,
            n,
            &r_jit,
            &a_jit,
            @intCast(ai),
        );
        const oi = try vm_int.exec_action(
            cm,
            ca.fast_body_entry,
            env,
            cur,
            n,
            &r_int,
            &a_int,
            @intCast(ai),
        );
        try testing.expectEqual(oi, oj);
        try testing.expectEqualSlices(u32, a_int.items, a_jit.items);
        try testing.expectEqual(r_int.items.len, r_jit.items.len);
        for (r_int.items, r_jit.items) |vi, vj| {
            try testing.expect(try env.pool.value_eq(vi, vj));
        }
        if (next_f.items.len / n < 24 and r_jit.items.len > 0) {
            for (r_jit.items[0..@min(r_jit.items.len, n * 4)]) |v| {
                try next_f.append(gpa, try env.pool.promote(v));
            }
        }
    }
}

fn check_jit_vs_interp_model(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
) !void {
    assert(tla_src.len > 0 and cfg_src.len > 0);
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root_mod = try parser.parse_module_diagnostic(gpa, &strings, &store, tla_src, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root_mod, &cfg);
    defer env.deinit();
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    try env.eval_init(&init_rows);
    const n = env.var_count();
    assert(n > 0);
    var frontier: std.ArrayList(ValueId) = .empty;
    defer frontier.deinit(gpa);
    for (init_rows.items) |v| try frontier.append(gpa, try env.pool.promote(v));
    env.reset_scratch();
    var vm_jit: VmExec = .{ .disable_jit = false };
    defer vm_jit.deinit(gpa);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var round: u32 = 0;
    while (round < 3 and frontier.items.len > 0) : (round += 1) {
        var next_f: std.ArrayList(ValueId) = .empty;
        defer next_f.deinit(gpa);
        const fcount = @min(frontier.items.len / n, 24);
        for (0..fcount) |si| {
            const cur = frontier.items[si * n .. (si + 1) * n];
            try check_jit_vs_interp_state(gpa, &env, &vm_jit, &vm_int, cur, &next_f);
            env.reset_scratch();
        }
        frontier.clearRetainingCapacity();
        try frontier.appendSlice(gpa, next_f.items);
    }
}

fn check_jit_vs_interp_packed_actions(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    pcode: *const PackedCode,
    pctx: *PackedExecCtx,
) !void {
    const n = env.var_count();
    assert(n > 0 and pctx.schema.active);
    var vm_jit: VmExec = .{ .disable_jit = false };
    defer vm_jit.deinit(gpa);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var rj: std.ArrayList(packed_row.LeafId) = .empty;
    defer rj.deinit(gpa);
    var ri: std.ArrayList(packed_row.LeafId) = .empty;
    defer ri.deinit(gpa);
    var aj: std.ArrayList(u32) = .empty;
    defer aj.deinit(gpa);
    var ai_l: std.ArrayList(u32) = .empty;
    defer ai_l.deinit(gpa);
    for (pcode.action_entries, 0..) |entry, ai| {
        if (entry == invalid_pc) continue;
        rj.clearRetainingCapacity();
        ri.clearRetainingCapacity();
        aj.clearRetainingCapacity();
        ai_l.clearRetainingCapacity();
        pctx.out_packed_rows = &rj;
        pctx.out_packed_gpa = gpa;
        const oj = try vm_jit.exec_action_packed(
            &env.compiled,
            entry,
            env,
            pctx,
            n,
            &aj,
            @intCast(ai),
        );
        pctx.out_packed_rows = &ri;
        const oi = try vm_int.exec_action_packed(
            &env.compiled,
            entry,
            env,
            pctx,
            n,
            &ai_l,
            @intCast(ai),
        );
        try testing.expectEqual(oi, oj);
        try testing.expectEqualSlices(u32, ai_l.items, aj.items);
        try testing.expectEqualSlices(packed_row.LeafId, ri.items, rj.items);
    }
}

const TestLeafCtx = struct {
    leaves: *packed_row.PackedLeafPool,
    gpa: std.mem.Allocator,

    fn intern_fn(
        raw: *anyopaque,
        pool: *ValuePool,
        vid: ValueId,
    ) packed_row.PackError!packed_row.LeafId {
        assert(vid != none and pool.empty_set != none);
        const self: *TestLeafCtx = @ptrCast(@alignCast(raw));
        return self.leaves.intern_master(self.gpa, pool, vid);
    }
};

fn pack_test_row(
    schema: *const packed_row.PackedSchema,
    interner: packed_row.LeafInterner,
    pool: *ValuePool,
    row: []const ValueId,
    out: []packed_row.LeafId,
) !void {
    assert(schema.active and row.len == schema.n_vars);
    for (row, 0..) |v, vi| {
        const start = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        try packed_row.pack_node(
            schema,
            interner,
            pool,
            schema.var_roots[vi],
            v,
            out[start..][0..cnt],
        );
    }
}

fn check_jit_vs_interp_packed(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
) !void {
    assert(tla_src.len > 0 and cfg_src.len > 0);
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root_mod = try parser.parse_module_diagnostic(gpa, &strings, &store, tla_src, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root_mod, &cfg);
    defer env.deinit();
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    try env.eval_init(&init_rows);
    const n = env.var_count();
    assert(n > 0 and init_rows.items.len >= n);
    var schema = try packed_row.PackedSchema.infer_from_inits_with_univs(
        gpa,
        &env.pool,
        init_rows.items,
        n,
        &env.compiled.var_subset_univ,
    );
    defer schema.deinit(gpa);
    try testing.expect(schema.active);
    var leaves: packed_row.PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var pcode = try PackedCode.build(gpa, &env.compiled, &schema, &env.pool, &env.def_cache);
    defer pcode.deinit(gpa);
    const cur_slots = try gpa.alloc(packed_row.LeafId, schema.total_slots);
    defer gpa.free(cur_slots);
    var lctx: TestLeafCtx = .{ .leaves = &leaves, .gpa = gpa };
    const interner: packed_row.LeafInterner = .{
        .ctx = &lctx,
        .leaves = &leaves,
        .intern_fn = TestLeafCtx.intern_fn,
    };
    try pack_test_row(&schema, interner, &env.pool, init_rows.items[0..n], cur_slots);
    var pctx: PackedExecCtx = .{
        .schema = &schema,
        .leaves = &leaves,
        .interner = interner,
        .cur_slots = cur_slots,
        .code = pcode.code,
        .spans = pcode.spans,
        .rec_entries = pcode.rec_entries,
        .bitset_descs = pcode.bitset_descs,
        .bitset_masks = pcode.bitset_masks,
        .pcode = &pcode,
    };
    try check_jit_vs_interp_packed_actions(gpa, &env, &pcode, &pctx);
}

test "jit_x64 differential: arithmetic, eq/ne, quantifiers, EXCEPT, choice_disj, bitsets, rec_def" {
    const tla =
        \\---- MODULE JitDiff ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES pc, x, big, arr, rec, bag
        \\vars == <<pc, x, big, arr, rec, bag>>
        \\RECURSIVE Sum(_)
        \\Sum(n) == IF n <= 0 THEN 0 ELSE n + Sum(n - 1)
        \\Init ==
        \\  /\ pc = [p \in 1..2 |-> "a"]
        \\  /\ x = 0
        \\  /\ big = 1023
        \\  /\ arr = [p \in 1..2 |-> [v |-> 0, tag |-> "lo"]]
        \\  /\ rec = [a |-> 1, b |-> <<10, 20>>]
        \\  /\ bag = {1}
        \\ActA(p) ==
        \\  /\ pc[p] = "a"
        \\  /\ \/ /\ x < 3
        \\        /\ x' = x + 1
        \\        /\ big' = big + 3
        \\        /\ pc' = [pc EXCEPT ![p] = "b"]
        \\        /\ arr' = [arr EXCEPT ![p].v = @ + 1, ![p].tag = "hi"]
        \\        /\ bag' = bag \cup {p}
        \\        /\ UNCHANGED rec
        \\     \/ /\ x >= 1
        \\        /\ x' = x - 1
        \\        /\ big' = big - 2
        \\        /\ pc' = [pc EXCEPT ![p] = "a"]
        \\        /\ UNCHANGED <<arr, rec, bag>>
        \\ActB(p) ==
        \\  /\ pc[p] = "b"
        \\  /\ \E q \in 1..2 : arr[q].v >= 0 /\ (q \in bag \/ rec.b[1] = 10)
        \\  /\ pc' = [pc EXCEPT ![p] = "a"]
        \\  /\ rec' = [rec EXCEPT !.a = Sum(x) + 1]
        \\  /\ bag' = bag \ {p}
        \\  /\ UNCHANGED <<x, big, arr>>
        \\Next == \E p \in 1..2 : ActA(p) \/ ActB(p)
        \\Inv ==
        \\  /\ x >= 0 /\ x <= 4
        \\  /\ big >= 1000
        \\  /\ \A p \in 1..2 : arr[p].v >= 0 /\ (pc[p] \in {"a", "b"})
        \\  /\ \A k \in bag : k \in 1..2
        \\  /\ Cardinality(bag) <= 2 /\ Len(rec.b) = 2 /\ Head(rec.b) = 10
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "jit_x64 differential: type-mismatch EvalFailed parity and err_node" {
    const tla =
        \\---- MODULE JitErrDiff ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 1
        \\Next == x' = x
        \\BadEq == x = "oops"
        \\BadLt == "oops" < x
        \\BadBool == x /\ TRUE
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT BadEq\nINVARIANT BadLt\nINVARIANT BadBool\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
}

test "jit_x64 differential: packed multi-choice backtrack, except c=1 under cp>0, bitset choice" {
    const tla =
        \\---- MODULE JitR3Packed ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES pc, arr, bag, x
        \\Init ==
        \\  /\ pc = [p \in 1..3 |-> "init"]
        \\  /\ arr = [p \in 1..3 |-> [val |-> 0, mode |-> "idle"]]
        \\  /\ bag = {1, 2}
        \\  /\ x = 0
        \\Step1 ==
        \\  \E p \in 1..3 :
        \\    /\ pc[p] = "init"
        \\    /\ \E v \in 1..2 :
        \\        /\ arr' = [arr EXCEPT ![p].val = @ + v, ![p].mode = "busy"]
        \\        /\ pc' = [pc EXCEPT ![p] = "done"]
        \\        /\ x' = x + v
        \\        /\ UNCHANGED bag
        \\Step2 ==
        \\  \E p \in bag :
        \\    /\ pc' = [pc EXCEPT ![p] = "init"]
        \\    /\ bag' = bag \ {p}
        \\    /\ UNCHANGED <<arr, x>>
        \\Next == Step1 \/ Step2
        \\TypeOK ==
        \\  /\ \A p \in 1..3 : pc[p] \in {"init", "done"}
        \\  /\ \A p \in 1..3 : arr[p].val \in 0..5
        \\  /\ x \in 0..10
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try check_jit_vs_interp_model(testing.allocator, tla, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla, cfg);
}

test "wave20 differential: jit_x64 vs interp on Exp2 flag-encoded ops and Exp3 guards" {
    const tla1 =
        \\---- MODULE Wave20ZeroMatJit ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES ps, ts, done
        \\P == {"p1", "p2"}
        \\Max(S) == CHOOSE x \in S : \A y \in S : x >= y
        \\Min(S) == CHOOSE x \in S : \A y \in S : x <= y
        \\Wrap(s) == [elems |-> s]
        \\StepP(p) ==
        \\  LET st == ps[p] IN
        \\  /\ st.k < 2
        \\  /\ ps' = [q \in P |-> IF q = p THEN [ps[q] EXCEPT !.k = @ + 1] ELSE ps[q]]
        \\  /\ ts' = [ts EXCEPT ![p] = [v |-> st.k + 1, ok |-> TRUE]]
        \\  /\ UNCHANGED done
        \\Init ==
        \\  /\ ps = [p \in P |-> [k |-> 0]]
        \\  /\ ts = [p \in P |-> [v |-> 0, ok |-> FALSE]]
        \\  /\ done = FALSE
        \\Next ==
        \\  \/ \E p \in P : StepP(p)
        \\  \/ /\ ~ENABLED StepP("p1")
        \\     /\ done' = TRUE
        \\     /\ UNCHANGED <<ps, ts>>
        \\Inv ==
        \\  /\ Wrap(<<ts["p1"].v, 2>>).elems = <<ts["p1"].v, 2>>
        \\  /\ Wrap(<<ts["p1"].v, 2>>) = Wrap(<<0, 2>>)
        \\  /\ ts["p1"] = [v |-> ts["p1"].v, ok |-> ts["p1"].ok]
        \\  /\ Max({x \in 1..3 : x <= ts["p1"].v + 2}) >= 2
        \\  /\ Min(DOMAIN <<ts["p1"].v, 20, 30>>) = 1
        \\  /\ Max(DOMAIN <<ts["p1"].v, 20, 30>>) = 3
        \\====
    ;
    const tla2 =
        \\---- MODULE Wave20EmptySetJit ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLES x, m
        \\F[k \in 1..3] == {i \in 1..3 : i = k /\ i <= x}
        \\Open == {i \in 1..3 : i > x}
        \\Init == x = 1 /\ m = (10 :> 1) @@ (20 :> 2)
        \\Next ==
        \\  \/ /\ x < 3
        \\     /\ Open /= {}
        \\     /\ F[x] /= {}
        \\     /\ {j \in DOMAIN m : j = 10} /= {}
        \\     /\ ({i \in 1..3 : i = x} \cup {i \in 1..3 : i > 10}) /= {}
        \\     /\ x' = x + 1
        \\     /\ m' = (m @@ ((10 + x) :> (x + 2))) @@ (20 :> (x + 5))
        \\  \/ /\ x = 3 /\ Open = {} /\ F[3] /= {}
        \\     /\ x' = x /\ m' = ((10 :> 9) @@ m)
        \\Inv ==
        \\  /\ (x < 3 => Open /= {})
        \\  /\ (x = 3 => Open = {})
        \\  /\ ({i \in 1..3 : i > 99} = {})
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_jit_vs_interp_model(testing.allocator, tla1, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla1, cfg);
    try check_jit_vs_interp_model(testing.allocator, tla2, cfg);
    try check_jit_vs_interp_packed(testing.allocator, tla2, cfg);
}
