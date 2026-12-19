//! Packed-row slot bytecode: `PackedCode` layout and nested build types.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const builtin = @import("builtin");
const NodeId = ast.NodeId;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const packed_row = @import("packed_row.zig");
const jit_backend = if (builtin.target.cpu.arch == .aarch64)
    @import("jit_a64.zig")
else
    @import("jit_x64.zig");
const ir_types = @import("general_ir_types.zig");
const mem_util = @import("mem_util.zig");
const invalid_u16 = ir_types.invalid_u16;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const BitsetLoopDesc = general_ir.BitsetLoopDesc;
const CompiledModel = general_ir.CompiledModel;
const ImpProjItem = general_ir.ImpProjItem;
const ImpProjMask = general_ir.ImpProjMask;
const PackedTypeCheck = general_ir.PackedTypeCheck;
const PackedTypeSlot = general_ir.PackedTypeSlot;
const ir_packed_dead = @import("general_ir_packed_dead.zig");
const ir_packed_domfold = @import("general_ir_packed_domfold.zig");
const ir_packed_entries = @import("general_ir_packed_entries.zig");
const ir_packed_fold = @import("general_ir_packed_fold.zig");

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
    clause_cheap_jit: []bool = &.{},
    clause_slot_masks: []packed_row.SlotMask = &.{},
    inv_slot_masks: []packed_row.SlotMask = &.{},
    con_slot_masks: []packed_row.SlotMask = &.{},
    imp_proj_masks: []ImpProjMask = &.{},
    imp_proj_items: []ImpProjItem = &.{},
    bitset_descs: []BitsetLoopDesc = &.{},
    bitset_masks: []packed_row.LeafId = &.{},
    type_checks: []PackedTypeCheck = &.{},
    type_slots: []PackedTypeSlot = &.{},
    type_sets: []ValueId = &.{},
    type_var_masks: [packed_row.max_range_caches]u64 = @splat(0),
    extra_consts: []ValueId = &.{},
    jit: jit_backend.NativeJit = .empty,
    jit_tried: bool = false,

    pub const empty: PackedCode = .{};
    pub const deinit = ir_packed_entries.deinit;

    pub const BuildOut = struct {
        gpa: std.mem.Allocator,
        def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
        code: std.ArrayList(Inst) = .empty,
        spans: std.ArrayList(NodeId) = .empty,
        descs: std.ArrayList(BitsetLoopDesc) = .empty,
        masks: std.ArrayList(packed_row.LeafId) = .empty,
        type_checks: std.ArrayList(PackedTypeCheck) = .empty,
        type_slots: std.ArrayList(PackedTypeSlot) = .empty,
        type_sets: std.ArrayList(ValueId) = .empty,
        type_var_masks: [packed_row.max_range_caches]u64 = @splat(0),
        extra_consts: std.ArrayList(ValueId) = .empty,
        allow_nxt_bitset: bool = false,

        pub fn emit(self: *BuildOut, inst: Inst, span: NodeId) error{OutOfMemory}!void {
            assert(self.code.items.len == self.spans.items.len);
            try self.code.append(self.gpa, inst);
            try self.spans.append(self.gpa, span);
        }

        pub fn deinit(self: *BuildOut) void {
            assert(self.code.items.len <= std.math.maxInt(u32));
            assert(self.type_sets.items.len <= packed_row.max_range_caches);
            mem_util.deinit_fields(self, self.gpa);
        }

        pub fn intern_extra_const(self: *BuildOut, val: ValueId) error{OutOfMemory}!?u16 {
            assert(val != none);
            assert(!ValuePool.is_scratch(val));
            assert(self.extra_consts.items.len <= std.math.maxInt(u16));
            for (self.extra_consts.items, 0..) |v, idx| {
                if (v == val) return @intCast(idx);
            }
            if (self.extra_consts.items.len >= std.math.maxInt(u16)) return null;
            const idx: u16 = @intCast(self.extra_consts.items.len);
            try self.extra_consts.append(self.gpa, val);
            return idx;
        }

        pub fn intern_type_set(
            self: *BuildOut,
            set_vid: ValueId,
            vi: u16,
        ) error{OutOfMemory}!?u16 {
            assert(set_vid != none);
            assert(!ValuePool.is_scratch(set_vid));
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

    pub const build = ir_packed_entries.build;
    pub const ensure_jit = ir_packed_entries.ensure_jit;

    pub const ImpProjHit = struct { idx: u16, proj: ImpProjMask };
    pub const find_imp_proj = ir_packed_entries.find_imp_proj;
    pub const build_action_entries = ir_packed_entries.build_action_entries;

    pub const UnitEntries = struct { entries: []u32, lens: []u32 };

    pub const SlotWalkCtx = struct {
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        out: *const BuildOut,
        rec_entries: []const u32,
        rec_lens: []const u32,
    };

    pub const SpecCtx = struct {
        model: *const CompiledModel,
        schema: *const packed_row.PackedSchema,
        pool: *ValuePool,
        entry: u32,
        body: []const Inst,
        spans: []const NodeId,
        tgt: []const bool,
        old_to_new: *[4097]u16,
        out: *BuildOut,
    };

    pub const build_unit_entries = ir_packed_entries.build_unit_entries;
    pub const build_pred_entries = ir_packed_entries.build_pred_entries;
    pub const is_cheap_jit_clause = ir_packed_entries.is_cheap_jit_clause;
    pub const build_clause_entries = ir_packed_entries.build_clause_entries;
    pub const add_field_depth2_slots = ir_packed_entries.add_field_depth2_slots;
    pub const add_var_field_slots = ir_packed_entries.add_var_field_slots;

    pub const SlotFrame = struct { s: u32, n: u32 };

    pub const add_var_slots = ir_packed_entries.add_var_slots;
    pub const step_slot_mask_inst = ir_packed_entries.step_slot_mask_inst;
    pub const compute_unit_slot_mask = ir_packed_entries.compute_unit_slot_mask;
    pub const attach_pred_slot_masks = ir_packed_entries.attach_pred_slot_masks;
    pub const build_pred_slot_masks = ir_packed_entries.build_pred_slot_masks;
    pub const mark_var_full_words = ir_packed_entries.mark_var_full_words;
    pub const mark_slot_mask_full_words = ir_packed_entries.mark_slot_mask_full_words;
    pub const mark_bitset_desc_words = ir_packed_entries.mark_bitset_desc_words;
    pub const mark_packed_type_words = ir_packed_fold.mark_packed_type_words;
    pub const push_imp_proj_call = ir_packed_fold.push_imp_proj_call;
    pub const step_imp_proj_inst = ir_packed_fold.step_imp_proj_inst;
    pub const compute_one_imp_proj = ir_packed_fold.compute_one_imp_proj;
    pub const build_imp_proj_masks = ir_packed_fold.build_imp_proj_masks;
    pub const specialize_unit = ir_packed_fold.specialize_unit;
    pub const mark_jump_targets = ir_packed_fold.mark_jump_targets;
    pub const remap_jump_targets = ir_packed_fold.remap_jump_targets;
    pub const try_fold_bitset_eq_const = ir_packed_fold.try_fold_bitset_eq_const;
    pub const try_fold_bitset = ir_packed_fold.try_fold_bitset;
    pub const try_fold_ctor_write = ir_packed_fold.try_fold_ctor_write;
    pub const try_fold_set_elem = ir_packed_fold.try_fold_set_elem;
    pub const try_fold_load_or_except = ir_packed_fold.try_fold_load_or_except;
    pub const try_fold_const_load = ir_packed_fold.try_fold_const_load;
    pub const try_fold_except = ir_packed_fold.try_fold_except;
    pub const try_fold_unchanged = ir_packed_fold.try_fold_unchanged;
    pub const try_emit_bitset_build = ir_packed_fold.try_emit_bitset_build;
    pub const next_except_var = ir_packed_fold.next_except_var;
    pub const is_false_exit = ir_packed_fold.is_false_exit;

    pub const FieldEqGuard = struct { fi: u16, ci: u16, is_in_set: bool, stop: bool };

    pub const match_field_eq_guard = ir_packed_fold.match_field_eq_guard;
    pub const refine_mask_field_eq = ir_packed_domfold.refine_mask_field_eq;
    pub const build_bitset_mask = ir_packed_domfold.build_bitset_mask;
    pub const fuse_bitset_build_loops = ir_packed_domfold.fuse_bitset_build_loops;
    pub const attach_bitset_masks = ir_packed_domfold.attach_bitset_masks;
    pub const try_fold_schema_dom = ir_packed_domfold.try_fold_schema_dom;
    pub const try_fold_packed_type_or_dom = ir_packed_domfold.try_fold_packed_type_or_dom;
    pub const emit_fold_match = ir_packed_domfold.emit_fold_match;
    pub const emit_dom_build_seq = ir_packed_domfold.emit_dom_build_seq;
    pub const try_emit_folded_dom_build = ir_packed_domfold.try_emit_folded_dom_build;
    pub const try_emit_folded_dom_pair = ir_packed_domfold.try_emit_folded_dom_pair;
    pub const try_emit_multi_fold = ir_packed_domfold.try_emit_multi_fold;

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

    pub const AbsVal = struct {
        tag: AbsTag = .unknown,
        aux: u16 = 0,
        slot: u16 = invalid_u16,
        vid: ValueId = none,
    };

    pub const DeadVerify = struct {
        stk: [64]AbsVal = @splat(AbsVal{}),
        sp: usize = 0,
        locs: [64]AbsVal = @splat(AbsVal{}),
        loops: [8]AbsVal = @splat(AbsVal{}),
        lp: usize = 0,
        bstack: [8]u8 = @splat(0),
        bp: usize = 0,
        req_slots: [4]u16 = @splat(0),
        n_req: usize = 0,
        exc_stack: [8]AbsVal = @splat(AbsVal{}),
        exc_slot: [8]u16 = @splat(invalid_u16),
        ep: usize = 0,
        mut_slots: [8]u16 = @splat(invalid_u16),
        n_mut: u8 = 0,
        all_mut: bool = false,

        pub fn is_mut(self: *const DeadVerify, s: u16) bool {
            assert(self.n_mut <= self.mut_slots.len);
            assert(s != invalid_u16);
            if (self.all_mut) return true;
            for (self.mut_slots[0..self.n_mut]) |ms| if (ms == s) return true;
            return false;
        }

        pub fn mark_mut(self: *DeadVerify, s: u16) void {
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

    pub const add_req_set_slot = ir_packed_domfold.add_req_set_slot;
    pub const const_set_dom_var = ir_packed_domfold.const_set_dom_var;
    pub const dead_check_set = ir_packed_domfold.dead_check_set;
    pub const dead_step_load = ir_packed_domfold.dead_step_load;
    pub const dead_classify_node = ir_packed_domfold.dead_classify_node;
    pub const dead_step_field = ir_packed_domfold.dead_step_field;
    pub const dead_step_idx1 = ir_packed_domfold.dead_step_idx1;
    pub const dead_resolve_except_child = ir_packed_domfold.dead_resolve_except_child;
    pub const dead_step_except = ir_packed_domfold.dead_step_except;
    pub const dead_step_build = ir_packed_dead.dead_step_build;
    pub const dead_step_logic_or_set = ir_packed_dead.dead_step_logic_or_set;
    pub const dead_step_inst = ir_packed_dead.dead_step_inst;

    /// Thunks force thunks at most this deep; `verify_thunk_slice` keeps one frame per level.
    pub const max_thunk_depth: u8 = 2;

    pub const dead_thunk_room = ir_packed_dead.dead_thunk_room;
    pub const dead_push_thunk_res = ir_packed_dead.dead_push_thunk_res;
    pub const dead_step_plain = ir_packed_dead.dead_step_plain;

    /// A thunk body being verified: its own abstract machine and its position.
    pub const ThunkFrame = struct { dv: DeadVerify, pc: usize, steps: u32 = 0 };

    pub const thunk_frame_result = ir_packed_dead.thunk_frame_result;
    pub const verify_thunk_slice = ir_packed_dead.verify_thunk_slice;
    pub const inst_jmp_target = ir_packed_dead.inst_jmp_target;
    pub const has_ext_jump_into = ir_packed_dead.has_ext_jump_into;
    pub const dead_verify_set_filter_loc = ir_packed_dead.dead_verify_set_filter_loc;
    pub const dead_verify_if = ir_packed_dead.dead_verify_if;
    pub const try_strip_dead_range = ir_packed_dead.try_strip_dead_range;
    pub const try_fold_const_var_dom_eq = ir_packed_dead.try_fold_const_var_dom_eq;
    pub const try_strip_or_multi_fold = ir_packed_dead.try_strip_or_multi_fold;
    pub const try_fold_packed_any = ir_packed_dead.try_fold_packed_any;
    pub const specialize_body = ir_packed_dead.specialize_body;
};
