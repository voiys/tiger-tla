//! Pure-Zig in-process native x86_64 machine-code JIT compiler over `general_ir` bytecode.
//! Round 2 architecture: basic-block stack headroom guards, peephole comparison+branch and
//! const-arith fusion, inline `except_var_*`, inline `choice_disj` + fast `.disj` backtrack,
//! inline `set_enum`/`interval`/`bitset` quantifiers, inline `field_access`/`fcn_apply`/`in_set`,
//! and direct Tier A / Tier B specialized helpers (zero `step_op_dyn`, zero `zig_probe_stack`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const packed_row = @import("packed_row.zig");
const general_ir = @import("general_ir.zig");
const x64 = @import("x64_asm.zig");
const rt = @import("jit_rt.zig");

const ValueId = value.ValueId;
const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const VmExec = general_ir.VmExec;
const LoopFrame = general_ir.LoopFrame;
const ChoicePoint = general_ir.ChoicePoint;
const JitCtx = rt.JitCtx;

pub const supported: bool = builtin.cpu.arch == .x86_64 and builtin.os.tag == .linux;
pub const exec_run = rt.exec_run;
const page_size: usize = rt.page_size;
const invalid_pc: u32 = rt.invalid_pc;
const invalid_u16: u16 = general_ir.invalid_u16;
const none: ValueId = value.none;

const small_int_base: u32 = rt.small_int_base;
const small_int_count: u32 = 2049;
const small_int_zero: u32 = small_int_base + 1024;
const domain_loop_flag: u8 = 0x80;

const tag_str_v: u8 = @intFromEnum(value.Tag.str_v);
const tag_model_v: u8 = @intFromEnum(value.Tag.model_v);
const tag_tuple: u8 = @intFromEnum(value.Tag.tuple);
const tag_record: u8 = @intFromEnum(value.Tag.record);
const tag_fcn: u8 = @intFromEnum(value.Tag.fcn);
const tag_set_enum: u8 = @intFromEnum(value.Tag.set_enum);
const tag_interval: u8 = @intFromEnum(value.Tag.interval);
const tag_any_set: u8 = @intFromEnum(value.Tag.any_set);

comptime {
    assert(tag_tuple + 1 == tag_record and tag_record + 1 == tag_fcn);
    for (std.meta.tags(value.Tag)) |t| {
        const u = @intFromEnum(t);
        const in_range = u >= tag_set_enum and u <= tag_any_set;
        assert(in_range == value.ValuePool.is_set_tag(t));
    }
}

const entry_off_tag: i32 = @intCast(@offsetOf(value.Entry, "tag"));
const entry_off_deep: i32 = @intCast(@offsetOf(value.Entry, "deep"));
const entry_off_n: i32 = @intCast(@offsetOf(value.Entry, "n"));
const entry_off_a: i32 = @intCast(@offsetOf(value.Entry, "a"));
const entry_off_b: i32 = @intCast(@offsetOf(value.Entry, "b"));
const entry_off_i: i32 = @intCast(@offsetOf(value.Entry, "i"));

const lf_size: i32 = @intCast(@sizeOf(LoopFrame));
const lf_off_intv: i32 = @intCast(@offsetOf(LoopFrame, "is_intv"));
const lf_off_bitset: i32 = @intCast(@offsetOf(LoopFrame, "is_bitset"));
const lf_off_pair: i32 = @intCast(@offsetOf(LoopFrame, "is_pair"));
const lf_off_seq: i32 = @intCast(@offsetOf(LoopFrame, "is_seq"));
const lf_off_seq_rev: i32 = @intCast(@offsetOf(LoopFrame, "is_seq_rev"));
const lf_off_fcn_dom: i32 = @intCast(@offsetOf(LoopFrame, "is_fcn_dom"));
const lf_off_rec_dom: i32 = @intCast(@offsetOf(LoopFrame, "is_rec_dom"));
const lf_off_forall: i32 = @intCast(@offsetOf(LoopFrame, "is_forall"));
const lf_off_slot: i32 = @intCast(@offsetOf(LoopFrame, "slot"));
const lf_off_arity: i32 = @intCast(@offsetOf(LoopFrame, "arity"));
const lf_off_cur_i: i32 = @intCast(@offsetOf(LoopFrame, "cur_i"));
const lf_off_hi_i: i32 = @intCast(@offsetOf(LoopFrame, "hi_i"));
const lf_off_set_c: i32 = @intCast(@offsetOf(LoopFrame, "set_c"));
const lf_off_idx: i32 = @intCast(@offsetOf(LoopFrame, "idx"));
const lf_off_len: i32 = @intCast(@offsetOf(LoopFrame, "len"));

const cp_size: i32 = @intCast(@sizeOf(ChoicePoint));
const cp_off_kind: i32 = @intCast(@offsetOf(ChoicePoint, "kind"));
const cp_off_alt: i32 = @intCast(@offsetOf(ChoicePoint, "alt_pc"));
const cp_off_trail: i32 = @intCast(@offsetOf(ChoicePoint, "trail_len"));
const cp_off_sp: i32 = @intCast(@offsetOf(ChoicePoint, "sp"));
const cp_off_lp: i32 = @intCast(@offsetOf(ChoicePoint, "lp"));
const cp_off_ep: i32 = @intCast(@offsetOf(ChoicePoint, "ep"));
const cp_off_bp: i32 = @intCast(@offsetOf(ChoicePoint, "bp"));
const cp_off_tp: i32 = @intCast(@offsetOf(ChoicePoint, "tp"));
const cp_off_slot: i32 = @intCast(@offsetOf(ChoicePoint, "slot_or_var"));
const cp_off_arity: i32 = @intCast(@offsetOf(ChoicePoint, "arity"));
const cp_off_set_c: i32 = @intCast(@offsetOf(ChoicePoint, "set_c"));
const cp_off_idx: i32 = @intCast(@offsetOf(ChoicePoint, "idx"));
const cp_off_len: i32 = @intCast(@offsetOf(ChoicePoint, "len"));
const cp_off_cur_i: i32 = @intCast(@offsetOf(ChoicePoint, "cur_i"));
const cp_off_hi_i: i32 = @intCast(@offsetOf(ChoicePoint, "hi_i"));

const vm_off_cps: i32 = @intCast(@offsetOf(VmExec, "cps"));
const vm_off_ev_buf: i32 = @intCast(@offsetOf(VmExec, "except_buf"));
const vm_off_ev_nodes: i32 = @intCast(@offsetOf(VmExec, "except_nodes"));
const vm_off_ev_slots: i32 = @intCast(@offsetOf(VmExec, "except_slots"));
const vm_off_ev_var: i32 = @intCast(@offsetOf(VmExec, "except_var"));
const vm_off_ev_packed: i32 = @intCast(@offsetOf(VmExec, "except_packed"));
const vm_off_ev_direct: i32 = @intCast(@offsetOf(VmExec, "except_direct"));
const vm_off_ev_ldepth: i32 = @intCast(@offsetOf(VmExec, "except_leaf_depth"));
const vm_off_call0: i32 = @intCast(@offsetOf(VmExec, "call0_vals"));
const vm_off_call0_primed: i32 = @intCast(@offsetOf(VmExec, "call0_primed_vals"));
const vm_off_call0_pmask: i32 = @intCast(@offsetOf(VmExec, "jit_call0_primed_mask"));
const vm_off_thunk_ret: i32 = @intCast(@offsetOf(VmExec, "thunk_ret"));
const bs_off_elems: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "elems_ptr"));
const bs_off_mask: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "mask_ptr"));
const bs_off_start: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "slot_start"));
const bs_off_cnt: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "slot_count"));
const bs_off_is_nxt: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "is_nxt"));
const rbs_off_hash: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "hash"));
const rbs_off_voff: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "vals_off"));
const rbs_off_bit: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "bit_idx"));
const rbs_off_shape: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "shape_id"));

const al_off_ptr: i32 = 0;
const al_off_len: i32 = 8;
const al_off_cap: i32 = @intCast(@offsetOf(std.ArrayList(u32), "capacity"));
const lrc_off_rows: i32 = @intCast(@offsetOf(packed_row.LeafRangeCache, "rows"));
const lrc_row_size: i32 = @intCast(@sizeOf(std.ArrayList(u8)));

comptime {
    if (supported) {
        assert(@offsetOf(std.ArrayList(u32), "items") == 0);
        assert(@sizeOf([]u32) == 16);
    }
}

const off_cur: i32 = @intCast(@offsetOf(JitCtx, "cur_ptr"));
const off_sp: i32 = @intCast(@offsetOf(JitCtx, "sp_ptr"));
const off_loc: i32 = @intCast(@offsetOf(JitCtx, "locals_ptr"));
const off_gleaf: i32 = @intCast(@offsetOf(JitCtx, "global_leaf_vals"));
const off_pent: i32 = @intCast(@offsetOf(JitCtx, "perm_entries"));
const off_pids: i32 = @intCast(@offsetOf(JitCtx, "perm_ids"));
const off_cent: i32 = @intCast(@offsetOf(JitCtx, "curr_entries"));
const off_cids: i32 = @intCast(@offsetOf(JitCtx, "curr_ids"));
const off_sent: i32 = @intCast(@offsetOf(JitCtx, "scratch_entries"));
const off_sids: i32 = @intCast(@offsetOf(JitCtx, "scratch_ids"));
const off_clen: i32 = @intCast(@offsetOf(JitCtx, "curr_len"));
const off_nxtp: i32 = @intCast(@offsetOf(JitCtx, "nxt_packed"));
const off_nxtb: i32 = @intCast(@offsetOf(JitCtx, "nxt_buf"));
const off_nxts: i32 = @intCast(@offsetOf(JitCtx, "nxt_slots_ptr"));
const off_nmask: i32 = @intCast(@offsetOf(JitCtx, "nxt_packed_mask"));
const off_nasg: i32 = @intCast(@offsetOf(JitCtx, "n_assigned"));
const off_cp: i32 = @intCast(@offsetOf(JitCtx, "cp"));
const off_lp: i32 = @intCast(@offsetOf(JitCtx, "lp"));
const off_otag: i32 = @intCast(@offsetOf(JitCtx, "outcome_tag"));
const off_oval: i32 = @intCast(@offsetOf(JitCtx, "outcome_val"));
const off_p2l_len: i32 = @intCast(@offsetOf(JitCtx, "p2l_len"));
const off_steps: i32 = @intCast(@offsetOf(JitCtx, "steps_rem"));
const off_p2l_ptr: i32 = @intCast(@offsetOf(JitCtx, "p2l_ptr"));
const off_sbase: i32 = @intCast(@offsetOf(JitCtx, "stack_base"));
const off_send: i32 = @intCast(@offsetOf(JitCtx, "stack_end"));
const off_trail: i32 = @intCast(@offsetOf(JitCtx, "trail_ptr"));
const off_loops: i32 = @intCast(@offsetOf(JitCtx, "loops_ptr"));
const off_all_loc: i32 = @intCast(@offsetOf(JitCtx, "all_locals_ptr"));
const off_lbase: i32 = @intCast(@offsetOf(JitCtx, "local_base"));
const off_bp: i32 = @intCast(@offsetOf(JitCtx, "bp"));
const off_vm: i32 = @intCast(@offsetOf(JitCtx, "vm_ptr"));
const off_st: i32 = @intCast(@offsetOf(JitCtx, "st_ptr"));
const off_cbase: i32 = @intCast(@offsetOf(JitCtx, "code_base"));
const off_p2o: i32 = @intCast(@offsetOf(JitCtx, "pc_to_off_ptr"));
const off_call0m: i32 = @intCast(@offsetOf(JitCtx, "call0_mask"));
const off_pdepth: i32 = @intCast(@offsetOf(JitCtx, "primed_depth"));
const off_ep: i32 = @intCast(@offsetOf(JitCtx, "ep"));
const off_tp: i32 = @intCast(@offsetOf(JitCtx, "tp"));
const off_ncopied: i32 = @intCast(@offsetOf(JitCtx, "nxt_copied"));
const off_stride: i32 = @intCast(@offsetOf(JitCtx, "stride"));
const off_nvars: i32 = @intCast(@offsetOf(JitCtx, "n_vars"));
const off_actid: i32 = @intCast(@offsetOf(JitCtx, "action_id"));
const off_orows: i32 = @intCast(@offsetOf(JitCtx, "out_rows_ptr"));
const off_acts: i32 = @intCast(@offsetOf(JitCtx, "acts_ptr"));
const off_vstarts: i32 = @intCast(@offsetOf(JitCtx, "var_starts_ptr"));
const off_vcnts: i32 = @intCast(@offsetOf(JitCtx, "var_counts_ptr"));
const off_tcache: i32 = @intCast(@offsetOf(JitCtx, "type_cache_ptr"));
const off_ev_leaf: i32 = @intCast(@offsetOf(JitCtx, "except_is_leaf"));
const off_ev_dst: i32 = @intCast(@offsetOf(JitCtx, "except_dst"));
const off_ev_touched: i32 = @intCast(@offsetOf(JitCtx, "except_touched"));
const off_tb_used: i32 = @intCast(@offsetOf(JitCtx, "tier_b_used"));
const off_st_inited: i32 = @intCast(@offsetOf(JitCtx, "st_inited"));
const off_epc: i32 = @intCast(@offsetOf(JitCtx, "entry_pc"));
const off_en_mode: i32 = @intCast(@offsetOf(JitCtx, "enabled_mode"));
const off_bs_descs: i32 = @intCast(@offsetOf(JitCtx, "bs_descs_ptr"));
const off_nxt_dirty: i32 = @intCast(@offsetOf(JitCtx, "nxt_dirty"));
const off_ev_dirty: i32 = @intCast(@offsetOf(JitCtx, "ev_dirty"));
const off_stutter_ok: i32 = @intCast(@offsetOf(JitCtx, "stutter_ok"));
const off_stutter_cnt: i32 = @intCast(@offsetOf(JitCtx, "stutter_count"));
const off_batch_active: i32 = @intCast(@offsetOf(JitCtx, "batch_active"));
const off_batch_elen: i32 = @intCast(@offsetOf(JitCtx, "batch_entries_len"));
const off_batch_sbase: i32 = @intCast(@offsetOf(JitCtx, "batch_stutter_base"));
const off_batch_mask: i32 = @intCast(@offsetOf(JitCtx, "batch_mask"));
const off_batch_eptr: i32 = @intCast(@offsetOf(JitCtx, "batch_entries_ptr"));
const off_batch_rbase: i32 = @intCast(@offsetOf(JitCtx, "batch_rows_base"));
const off_batch_abase: i32 = @intCast(@offsetOf(JitCtx, "batch_acts_base"));
const off_dense_bits: i32 = @intCast(@offsetOf(JitCtx, "dense_bits_ptr"));
const off_dense_table: i32 = @intCast(@offsetOf(JitCtx, "dense_table_ptr"));
const off_op_cache: i32 = @intCast(@offsetOf(JitCtx, "op_cache_ptr"));

pub const NativeJit = struct {
    buf: rt.CodeBuf = .{},

    pub const empty: NativeJit = .{};

    pub fn deinit(self: *NativeJit, gpa: std.mem.Allocator) void {
        assert(self.buf.code_ptr != null or self.buf.code_len == 0);
        assert(self.buf.code_len % page_size == 0);
        if (comptime supported) {
            if (self.buf.code_ptr) |ptr| {
                _ = std.os.linux.munmap(ptr, self.buf.code_len);
            }
        }
        if (self.buf.pc_to_off.len > 0) gpa.free(self.buf.pc_to_off);
        if (self.buf.bs_descs.len > 0) gpa.free(self.buf.bs_descs);
        self.* = .empty;
    }

    pub inline fn entry_addr(self: *const NativeJit, pc: u32) ?usize {
        assert(self.buf.code_ptr != null or self.buf.pc_to_off.len == 0);
        assert(self.buf.code_len % page_size == 0);
        return self.buf.entry_addr(pc);
    }

    pub fn build_model(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        pool: *const value.ValuePool,
    ) error{OutOfMemory}!NativeJit {
        assert(model.code.len == model.spans.len);
        assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
        assert(value.small_int_base == small_int_base);
        if (comptime !supported) return .empty;
        if (model.code.len == 0) return .empty;
        var units: std.ArrayList(UnitSpan) = .empty;
        defer units.deinit(gpa);
        try collect_model_units(gpa, model, &units);
        assert(units.items.len <= model.code.len);
        if (units.items.len == 0) return .empty;
        return .{ .buf = try compile_units(gpa, model, pool, null, null, model.code, units.items) };
    }

    pub fn build_packed(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        pool: *const value.ValuePool,
        pcode: *const PackedCode,
        schema: *const PackedSchema,
    ) error{OutOfMemory}!NativeJit {
        assert(schema.active and pcode.code.len == pcode.spans.len);
        assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
        assert(value.small_int_base == small_int_base);
        if (comptime !supported) return .empty;
        if (pcode.code.len == 0) return .empty;
        var units: std.ArrayList(UnitSpan) = .empty;
        defer units.deinit(gpa);
        try collect_packed_units(gpa, pcode, &units);
        assert(units.items.len <= pcode.code.len);
        if (units.items.len == 0) return .empty;
        return .{ .buf = try compile_units(
            gpa,
            model,
            pool,
            pcode,
            schema,
            pcode.code,
            units.items,
        ) };
    }

    pub fn build_live(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        atoms: []const general_ir.LiveAtomPlan,
        pool: *const value.ValuePool,
        schema: ?*const PackedSchema,
    ) error{OutOfMemory}!NativeJit {
        assert(model.code.len == model.spans.len);
        assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
        if (comptime !supported) return .empty;
        if (model.code.len == 0) return .empty;
        var units: std.ArrayList(UnitSpan) = .empty;
        defer units.deinit(gpa);
        const clen = model.code.len;
        for (atoms) |a| {
            try add_unit(gpa, &units, clen, a.entry, a.code_len);
        }
        for (model.rec_defs) |rd| try add_unit(gpa, &units, clen, rd.entry, rd.code_len);
        if (units.items.len == 0) return .empty;
        return .{ .buf = try compile_units(
            gpa,
            model,
            pool,
            null,
            schema,
            model.code,
            units.items,
        ) };
    }
};

const UnitSpan = struct { entry: u32, len: u32 };

fn add_unit(
    gpa: std.mem.Allocator,
    list: *std.ArrayList(UnitSpan),
    code_len: usize,
    entry: u32,
    len: u32,
) error{OutOfMemory}!void {
    assert(code_len <= std.math.maxInt(u32));
    if (entry == invalid_pc or len == 0) return;
    if (@as(usize, entry) + len > code_len) return;
    try list.append(gpa, .{ .entry = entry, .len = len });
    assert(list.items.len > 0);
}

fn collect_model_units(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    out: *std.ArrayList(UnitSpan),
) error{OutOfMemory}!void {
    assert(model.code.len > 0 and out.items.len == 0);
    const clen = model.code.len;
    for (model.invariants) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    for (model.constraints) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    for (model.action_constraints) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    for (model.implied_actions) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    if (model.view) |vp| try add_unit(gpa, out, clen, vp.entry, vp.code_len);
    for (model.actions) |a| {
        try add_unit(gpa, out, clen, a.fast_body_entry, a.fast_body_len);
        try add_unit(gpa, out, clen, a.guard_entry, a.guard_len);
    }
    for (model.inv_clauses) |cl| {
        try add_unit(gpa, out, clen, cl.entry, cl.code_len);
        try add_unit(gpa, out, clen, cl.single_entry, cl.single_len);
    }
    for (model.rec_defs) |rd| try add_unit(gpa, out, clen, rd.entry, rd.code_len);
}

fn collect_packed_units(
    gpa: std.mem.Allocator,
    pcode: *const PackedCode,
    out: *std.ArrayList(UnitSpan),
) error{OutOfMemory}!void {
    assert(pcode.code.len > 0 and out.items.len == 0);
    var entries: std.ArrayList(u32) = .empty;
    defer entries.deinit(gpa);
    const arrays = [_][]const u32{
        pcode.action_entries,
        pcode.rec_entries,
        pcode.inv_entries,
        pcode.con_entries,
        pcode.acon_entries,
        pcode.imp_entries,
        pcode.clause_entries,
        pcode.clause_single_entries,
    };
    for (arrays) |arr| {
        for (arr) |e| if (e != invalid_pc and e < pcode.code.len) try entries.append(gpa, e);
    }
    if (entries.items.len == 0) return;
    std.mem.sort(u32, entries.items, {}, std.sort.asc(u32));
    var prev: u32 = invalid_pc;
    for (entries.items, 0..) |cur, i| {
        if (cur == prev) continue;
        prev = cur;
        var next_e: u32 = @intCast(pcode.code.len);
        var j = i + 1;
        while (j < entries.items.len) : (j += 1) {
            if (entries.items[j] > cur) {
                next_e = entries.items[j];
                break;
            }
        }
        if (next_e > cur) try out.append(gpa, .{ .entry = cur, .len = next_e - cur });
    }
}

// ---------------------------------------------------------------- codegen compiler

const ColdKind = enum(u8) {
    leaf,
    eval_failed,
    err_ret,
    tier_a_load_var,
    tier_a_stack_misc,
    tier_a_eq_push,
    tier_a_arith,
    tier_a_neg,
    tier_a_field,
    tier_a_apply1,
    tier_a_mem,
    tier_a_intern_ev,
    tier_a_intern_ev_rec,
    tier_a_intern_assign,
    tier_a_intern_assign_rec,
    tier_b_except,
    tier_b_action,
    tier_b_loop,
    tier_b_call_ret,
    guard_fail,
    fused_cmp_slow,
    fused_eq_slow,
    fused_eq_const_slow,
    fused_cmp_const_slow,
    fused_add_const_slow,
};

const ColdStub = struct {
    kind: ColdKind,
    patch_pos: u32,
    abs_pc: u32,
    rel_pc: u32,
    resume_pos: u32 = 0,
    aux: u64 = 0,
    aux2: u32 = 0,
    aux3: u32 = 0,
    tos_in: u8 = 0,
    tos_out: u8 = 0,
};

const BranchFixup = struct {
    patch_pos: u32,
    target_rel: u32,
};

const JitCompiler = struct {
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    a: x64.Asm,
    pc_to_off: []u32,
    exit_epilogue_pos: u32 = 0,
    exit_action_done_pos: u32 = 0,
    exit_fallback_pos: u32 = 0,
    shared_err_exit_pos: u32 = 0,
    shared_copy_nxt_pos: u32 = 0,
    shared_ev_mat_pos: u32 = 0,
    shared_resolve_scratch_pos: u32 = 0,
    shared_next_bitset_pos: u32 = 0,
    shared_guard_fail_pos: u32 = 0,
    shared_dense_check_pos: u32 = 0,
    batch_tramp_pos: u32 = invalid_pc,
    batch_after_action_pos: u32 = 0,
    unit_base: u32 = 0,
    unit_len: u32 = 0,
    cur_ev: u16 = invalid_u16,
    cur_ev_child: u16 = invalid_u16,
    cur_ev_nodes: [4]u16 = .{invalid_u16} ** 4,
    tos_depth: u8 = 0,
    is_target: std.ArrayList(bool) = .empty,
    block_hw: std.ArrayList(u16) = .empty,
    unit_offs: std.ArrayList(u32) = .empty,
    fixups: std.ArrayList(BranchFixup) = .empty,
    colds: std.ArrayList(ColdStub) = .empty,

    fn deinit(self: *JitCompiler) void {
        assert(self.unit_offs.items.len <= self.unit_offs.capacity);
        assert(self.colds.items.len <= self.colds.capacity);
        self.a.deinit();
        self.is_target.deinit(self.gpa);
        self.block_hw.deinit(self.gpa);
        self.unit_offs.deinit(self.gpa);
        self.fixups.deinit(self.gpa);
        self.colds.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- shared stubs

    fn emit_shared_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() == 0);
        try self.a.push_r(.rbx);
        try self.a.push_r(.rbp);
        try self.a.push_r(.r12);
        try self.a.push_r(.r13);
        try self.a.push_r(.r14);
        try self.a.push_r(.r15);
        try self.a.alu_ri64(.sub, .rsp, 8);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.emit_load_pinned();
        try self.a.jmp_r(.rsi);

        self.exit_epilogue_pos = self.a.pos();
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.alu_ri64(.add, .rsp, 8);
        try self.a.pop_r(.r15);
        try self.a.pop_r(.r14);
        try self.a.pop_r(.r13);
        try self.a.pop_r(.r12);
        try self.a.pop_r(.rbp);
        try self.a.pop_r(.rbx);
        try self.a.ret();

        self.exit_action_done_pos = self.a.pos();
        try self.a.alu_mi32(.cmp, .rbx, off_batch_active, 0);
        const j_batch_done = try self.a.jcc_rel32(.ne);
        try self.a.mov_mi32(.rbx, off_otag, rt.out_action_done);
        const p1 = try self.a.jmp_rel32();
        self.a.patch_rel32(p1, self.exit_epilogue_pos);

        self.exit_fallback_pos = self.a.pos();
        try self.a.mov_mi32(.rbx, off_otag, rt.out_fallback);
        const p2 = try self.a.jmp_rel32();
        self.a.patch_rel32(p2, self.exit_epilogue_pos);

        // shared_err_exit(esi = abs_pc): records abs_pc and exits epilogue.
        self.shared_err_exit_pos = self.a.pos();
        try self.a.mov_mr32(.rbx, off_oval, .rsi);
        const p3 = try self.a.jmp_rel32();
        self.a.patch_rel32(p3, self.exit_epilogue_pos);

        // shared_copy_nxt: copies cur_slots[0..stride] into nxt_packed. Clobbers rax,rdi,rsi,rcx.
        self.shared_copy_nxt_pos = self.a.pos();
        try self.a.mov_rm64(.rdi, .rbx, off_nxtp);
        if (self.schema) |sc| {
            try self.emit_copy_dwords_fixed(.rdi, 0, .r12, 0, sc.total_slots);
        } else {
            try self.a.mov_rr64(.rsi, .r12);
            try self.a.mov_rm32(.rcx, .rbx, off_stride);
            try self.emit_copy_dwords_dyn();
        }
        try self.a.mov_mi32(.rbx, off_ncopied, 1);
        try self.a.ret();

        try self.emit_shared_ev_materialize();
        try self.emit_shared_resolve_scratch();
        try self.emit_shared_next_bitset();
        try self.emit_shared_guard_fail();
        if (self.schema) |sc| {
            if (sc.total_slots <= 64) try self.emit_shared_dense_check(sc);
        }
        try self.emit_batch_tramp(j_batch_done);
        assert(self.shared_guard_fail_pos > self.shared_next_bitset_pos);
    }

    /// Checks whether `nxt_packed` is already set in `dense_bits_ptr`.
    /// Entry: r10 = dense_bits_ptr (non-null). Preserves r8, r10, rbx, r12-r15.
    /// Returns eax = 1 if already visited (duplicate), 0 if new or OOB.
    fn emit_shared_dense_check(
        self: *JitCompiler,
        sc: *const PackedSchema,
    ) error{OutOfMemory}!void {
        assert(sc.active and sc.total_slots > 0 and sc.total_slots <= 64);
        assert(self.shared_copy_nxt_pos > 0);
        self.shared_dense_check_pos = self.a.pos();
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.rsi, .rbx, off_nxtp);
        try self.a.mov_rm64(.r9, .rbx, off_dense_table);
        try self.a.alu_rr32(.xor_op, .r11, .r11);
        try self.a.alu_rr32(.xor_op, .rdi, .rdi);
        var misses: [65]u32 = undefined;
        var n_miss: usize = 0;
        if (sc.total_slots <= 32) {
            for (0..sc.total_slots) |si| {
                try self.a.mov_rm32(.rax, .rsi, @as(i32, @intCast(si)) * 4);
                try self.a.alu_ri32(.cmp, .rax, 256);
                misses[n_miss] = try self.a.jcc_rel32(.ae);
                n_miss += 1;
                try self.a.mov_rm32_sib(.rdx, .r9, .rax, 2, @as(i32, @intCast(si)) * 1024);
                try self.a.alu_rr32(.or_op, .rdi, .rdx);
                try self.a.alu_rr32(.add, .r11, .rdx);
            }
        } else {
            try self.a.alu_rr32(.xor_op, .rcx, .rcx);
            const lp = self.a.pos();
            try self.a.mov_rm32_sib(.rax, .rsi, .rcx, 2, 0);
            try self.a.alu_ri32(.cmp, .rax, 256);
            misses[n_miss] = try self.a.jcc_rel32(.ae);
            n_miss += 1;
            try self.a.mov_rm32_sib(.rdx, .r9, .rax, 2, 0);
            try self.a.alu_rr32(.or_op, .rdi, .rdx);
            try self.a.alu_rr32(.add, .r11, .rdx);
            try self.a.alu_ri64(.add, .r9, 1024);
            try self.a.alu_ri32(.add, .rcx, 1);
            try self.a.alu_ri32(.cmp, .rcx, sc.total_slots);
            self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
        }
        try self.a.test_rr32(.rdi, .rdi);
        misses[n_miss] = try self.a.jcc_rel32(.s);
        n_miss += 1;
        try self.a.mov_rr32(.rax, .r11);
        try self.a.shift_ri32(.shr, .rax, 5);
        try self.a.mov_rm32_sib(.rax, .r10, .rax, 2, 0);
        try self.a.mov_rr32(.rcx, .r11);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.shr_cl32(.rax);
        try self.a.alu_ri32(.and_op, .rax, 1);
        try self.a.ret();
        const miss_pos = self.a.pos();
        for (misses[0..n_miss]) |jp| self.a.patch_rel32(jp, miss_pos);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        try self.a.ret();
    }

    /// Materializes lazy direct EXCEPT target into nxt_packed[var_start..] on first dirty write.
    /// Entry: r10 = vm_ptr. Preserves r10, rsi, rdx; returns r9 = ctx.except_dst.
    fn emit_shared_ev_materialize(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_copy_nxt_pos > 0 and self.code.len > 0);
        self.shared_ev_mat_pos = self.a.pos();
        try self.a.cmp_mi8(.r10, vm_off_ev_direct, 0);
        const j_buf = try self.a.jcc_rel32(.e);
        try self.a.mov_rr64(.r11, .rsi);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rr64(.rsi, .r11);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_var);
        try self.a.mov_rm64(.r8, .rbx, off_vstarts);
        try self.a.mov_rm16_zx_sib(.rax, .r8, .rax, 1, 0);
        try self.a.mov_rm64(.r9, .rbx, off_nxtp);
        try self.a.lea64_sib(.r9, .r9, .rax, 2, 0);
        try self.a.mov_mr64(.rbx, off_ev_dst, .r9);
        try self.a.mov_mi32(.rbx, off_ev_dirty, 1);
        try self.a.ret();
        self.a.patch_rel32(j_buf, self.a.pos());
        try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
        try self.a.mov_mi32(.rbx, off_ev_dirty, 1);
        try self.a.ret();
    }

    fn emit_batch_tramp(self: *JitCompiler, j_batch_done: u32) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.code.len > 0);
        self.batch_tramp_pos = self.a.pos();
        try self.a.push_r(.rbx);
        try self.a.push_r(.rbp);
        try self.a.push_r(.r12);
        try self.a.push_r(.r13);
        try self.a.push_r(.r14);
        try self.a.push_r(.r15);
        try self.a.alu_ri64(.sub, .rsp, 8);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.emit_load_pinned();
        const next_pos = self.a.pos();
        try self.emit_batch_next_action(next_pos);
        self.batch_after_action_pos = self.a.pos();
        self.a.patch_rel32(j_batch_done, self.batch_after_action_pos);
        try self.emit_batch_after_action(next_pos);
    }

    fn emit_batch_next_action(self: *JitCompiler, _: u32) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.code.len > 0);
        try self.a.mov_rm64(.rax, .rbx, off_batch_mask);
        try self.a.test_rr64(.rax, .rax);
        const j_done = try self.a.jcc_rel32(.e);
        try self.a.bsf64(.rcx, .rax);
        try self.a.lea64(.rdx, .rax, -1);
        try self.a.alu_rr64(.and_op, .rax, .rdx);
        try self.a.mov_mr64(.rbx, off_batch_mask, .rax);
        try self.a.mov_mr32(.rbx, off_actid, .rcx);
        try self.a.alu_rm32(.cmp, .rcx, .rbx, off_batch_elen);
        const j_unc1 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm64(.rdx, .rbx, off_batch_eptr);
        try self.a.mov_rm32_sib(.rax, .rdx, .rcx, 2, 0);
        try self.a.alu_ri32(.cmp, .rax, -1);
        const j_unc2 = try self.a.jcc_rel32(.e);
        try self.a.mov_mr32(.rbx, off_epc, .rax);
        try self.a.mov_rm64(.r8, .rbx, off_p2o);
        try self.a.mov_rm32_sib(.rdx, .r8, .rax, 2, 0);
        try self.a.alu_ri32(.cmp, .rdx, -1);
        const j_unc3 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm64(.r8, .rbx, off_orows);
        try self.a.mov_rm64(.rax, .r8, al_off_len);
        try self.a.mov_mr64(.rbx, off_batch_rbase, .rax);
        try self.a.mov_rm64(.r9, .rbx, off_acts);
        try self.a.mov_rm64(.rax, .r9, al_off_len);
        try self.a.mov_mr64(.rbx, off_batch_abase, .rax);
        try self.a.mov_rm32(.rax, .rbx, off_stutter_cnt);
        try self.a.mov_mr32(.rbx, off_batch_sbase, .rax);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.mov_rm64(.r15, .rbx, off_gleaf);
        try self.a.mov_rm64(.r13, .rbx, off_sbase);
        try self.a.mov_mi32(.rbx, off_otag, rt.out_none);
        try self.a.mov_ri32(.rax, @intCast(general_ir.max_vm_steps));
        try self.a.mov_mr64(.rbx, off_steps, .rax);
        try self.a.alu_rm64(.add, .rdx, .rbx, off_cbase);
        try self.a.jmp_r(.rdx);
        const unc_pos = self.a.pos();
        for ([_]u32{ j_unc1, j_unc2, j_unc3 }) |jp| self.a.patch_rel32(jp, unc_pos);
        try self.a.mov_mi32(.rbx, off_otag, rt.out_batch_uncompiled);
        self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
        self.a.patch_rel32(j_done, self.a.pos());
        try self.a.mov_mi32(.rbx, off_otag, rt.out_batch_all_done);
        self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
    }

    fn emit_batch_after_action(self: *JitCompiler, next_pos: u32) error{OutOfMemory}!void {
        assert(next_pos > 0 and self.exit_epilogue_pos > 0);
        try self.a.mov_rm32(.rax, .rbx, off_tb_used);
        try self.a.alu_rm32(.or_op, .rax, .rbx, off_ev_touched);
        const j_clean = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .rbx, off_nasg);
        try self.a.alu_rm32(.or_op, .rax, .rbx, off_ncopied);
        try self.a.alu_rm32(.or_op, .rax, .rbx, off_cp);
        try self.a.alu_rm32(.or_op, .rax, .rbx, off_lp);
        try self.a.alu_rm32(.or_op, .rax, .rbx, off_tp);
        try self.a.alu_rm32(.or_op, .rax, .rbx, off_st_inited);
        self.a.patch_rel32(try self.a.jcc_rel32(.e), next_pos);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        try self.a.mov_mr64(.rbx, off_nmask, .rax);
        try self.a.mov_mr32(.rbx, off_nasg, .rax);
        try self.a.mov_mr32(.rbx, off_cp, .rax);
        try self.a.mov_mr32(.rbx, off_lp, .rax);
        try self.a.mov_mr32(.rbx, off_tp, .rax);
        try self.a.mov_mr32(.rbx, off_ncopied, .rax);
        try self.a.mov_mr32(.rbx, off_nxt_dirty, .rax);
        try self.a.mov_mr32(.rbx, off_ev_dirty, .rax);
        try self.a.mov_mr32(.rbx, off_st_inited, .rax);
        self.a.patch_rel32(try self.a.jmp_rel32(), next_pos);
        self.a.patch_rel32(j_clean, self.a.pos());
        try self.a.mov_mi32(.rbx, off_otag, rt.out_batch_step);
        self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
    }

    /// Copies `cnt` u32 dwords from `[src + src_off]` to `[dst + dst_off]`.
    /// Clobbers `rcx` (and `rax, rsi, rdi` when `cnt > 64`) and `xmm0, xmm1`.
    fn emit_copy_dwords_fixed(
        self: *JitCompiler,
        dst: x64.Reg,
        dst_off: i32,
        src: x64.Reg,
        src_off: i32,
        cnt: u32,
    ) error{OutOfMemory}!void {
        assert(cnt <= packed_row.max_flat_slots);
        assert(dst != src or dst_off != src_off or cnt == 0);
        if (cnt == 0) return;
        if (cnt > 64) {
            if (dst != .rdi or dst_off != 0) try self.a.lea64(.rdi, dst, dst_off);
            if (src != .rsi or src_off != 0) try self.a.lea64(.rsi, src, src_off);
            try self.a.mov_ri32(.rcx, cnt);
            return self.emit_copy_dwords_dyn();
        }
        var off: i32 = 0;
        var rem: u32 = cnt;
        while (rem >= 8) : ({
            rem -= 8;
            off += 32;
        }) {
            try self.a.movdqu_xm(0, src, src_off + off);
            try self.a.movdqu_xm(1, src, src_off + off + 16);
            try self.a.movdqu_mx(dst, dst_off + off, 0);
            try self.a.movdqu_mx(dst, dst_off + off + 16, 1);
        }
        if (rem >= 4) {
            try self.a.movdqu_xm(0, src, src_off + off);
            try self.a.movdqu_mx(dst, dst_off + off, 0);
            rem -= 4;
            off += 16;
        }
        if (rem >= 2) {
            try self.a.mov_rm64(.rcx, src, src_off + off);
            try self.a.mov_mr64(dst, dst_off + off, .rcx);
            rem -= 2;
            off += 8;
        }
        if (rem == 1) {
            try self.a.mov_rm32(.rcx, src, src_off + off);
            try self.a.mov_mr32(dst, dst_off + off, .rcx);
        }
    }

    /// Copies `ecx` u32 dwords from `[rsi]` to `[rdi]`. Clobbers `rax, rcx, rsi, rdi, xmm0`.
    fn emit_copy_dwords_dyn(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        try self.a.alu_ri32(.cmp, .rcx, 4);
        const j_lt4 = try self.a.jcc_rel32(.b);
        const lp4 = self.a.pos();
        try self.a.movdqu_xm(0, .rsi, 0);
        try self.a.movdqu_mx(.rdi, 0, 0);
        try self.a.alu_ri64(.add, .rsi, 16);
        try self.a.alu_ri64(.add, .rdi, 16);
        try self.a.alu_ri32(.sub, .rcx, 4);
        try self.a.alu_ri32(.cmp, .rcx, 4);
        self.a.patch_rel32(try self.a.jcc_rel32(.ae), lp4);
        self.a.patch_rel32(j_lt4, self.a.pos());
        try self.a.alu_ri32(.cmp, .rcx, 2);
        const j_lt2 = try self.a.jcc_rel32(.b);
        try self.a.mov_rm64(.rax, .rsi, 0);
        try self.a.mov_mr64(.rdi, 0, .rax);
        try self.a.alu_ri64(.add, .rsi, 8);
        try self.a.alu_ri64(.add, .rdi, 8);
        try self.a.alu_ri32(.sub, .rcx, 2);
        self.a.patch_rel32(j_lt2, self.a.pos());
        try self.a.test_rr32(.rcx, .rcx);
        const j_done = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rax, .rsi, 0);
        try self.a.mov_mr32(.rdi, 0, .rax);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    /// shared_resolve_scratch(eax = scratch ValueId) -> r8 = &entry, r9 = ids_base.
    /// Clobbers rax, rdx, r8, r9, flags; preserves rcx, rsi, rdi, r10..r15, rbx, rbp.
    fn emit_shared_resolve_scratch(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_copy_nxt_pos > 0 and self.code.len > 0);
        assert(@sizeOf(value.Entry) == 24);
        self.shared_resolve_scratch_pos = self.a.pos();
        try self.a.alu_ri32(.and_op, .rax, 0x7FFF_FFFF);
        try self.a.alu_rm32(.sub, .rax, .rbx, off_clen);
        const j_curr = try self.a.jcc_rel32(.b);
        try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
        try self.a.mov_rm64(.r8, .rbx, off_sent);
        try self.a.lea64_sib(.r8, .r8, .rdx, 3, 0);
        try self.a.mov_rm64(.r9, .rbx, off_sids);
        try self.a.ret();

        self.a.patch_rel32(j_curr, self.a.pos());
        try self.a.alu_rm32(.add, .rax, .rbx, off_clen);
        try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
        try self.a.mov_rm64(.r8, .rbx, off_cent);
        try self.a.lea64_sib(.r8, .r8, .rdx, 3, 0);
        try self.a.mov_rm64(.r9, .rbx, off_cids);
        try self.a.ret();
    }

    /// shared_next_bitset(eax = desc_idx, ecx = start_bit) -> eax = next_bit or -1, edx = elem.
    /// Preserves rbx, rbp, r12, r13, r14, r15, r9.
    fn emit_shared_next_bitset(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_copy_nxt_pos > 0 and self.code.len > 0);
        assert(@sizeOf(rt.JitBitsetDesc) == 32);
        self.shared_next_bitset_pos = self.a.pos();
        try self.a.shift_ri32(.shl, .rax, 5);
        try self.a.alu_rm64(.add, .rax, .rbx, off_bs_descs);
        try self.a.mov_rr64(.r8, .rax);
        try self.a.mov_rm32(.rdi, .r8, bs_off_cnt);
        try self.a.mov_rm32(.r10, .r8, bs_off_start);
        try self.a.mov_rr64(.rax, .r12);
        try self.a.cmp_mi8(.r8, bs_off_is_nxt, 0);
        const j_cur = try self.a.jcc_rel32(.e);
        try self.a.mov_rm64(.rax, .rbx, off_nxts);
        self.a.patch_rel32(j_cur, self.a.pos());
        try self.a.lea64_sib(.r10, .rax, .r10, 2, 0);
        try self.a.mov_rm64(.rsi, .r8, bs_off_mask);

        try self.a.mov_rr32(.r11, .rcx);
        try self.a.shift_ri32(.shr, .r11, 5);
        try self.a.alu_rr32(.cmp, .r11, .rdi);
        const j_none1 = try self.a.jcc_rel32(.ae);

        try self.a.mov_rm32_sib(.rax, .r10, .r11, 2, 0);
        try self.a.test_rr64(.rsi, .rsi);
        const j_nm1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32_sib(.rdx, .rsi, .r11, 2, 0);
        try self.a.alu_rr32(.and_op, .rax, .rdx);
        self.a.patch_rel32(j_nm1, self.a.pos());
        try self.a.mov_rr32(.rdx, .rcx);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.shr_cl32(.rax);
        try self.a.test_rr32(.rax, .rax);
        const j_lp = try self.a.jcc_rel32(.e);
        try self.a.bsf32(.rax, .rax);
        try self.a.alu_rr32(.add, .rax, .rdx);
        const j_found1 = try self.a.jmp_rel32();

        const lp_pos = self.a.pos();
        self.a.patch_rel32(j_lp, lp_pos);
        try self.a.alu_ri32(.add, .r11, 1);
        try self.a.alu_rr32(.cmp, .r11, .rdi);
        const j_none2 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm32_sib(.rax, .r10, .r11, 2, 0);
        try self.a.test_rr64(.rsi, .rsi);
        const j_nm2 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32_sib(.rdx, .rsi, .r11, 2, 0);
        try self.a.alu_rr32(.and_op, .rax, .rdx);
        self.a.patch_rel32(j_nm2, self.a.pos());
        try self.a.test_rr32(.rax, .rax);
        self.a.patch_rel32(try self.a.jcc_rel32(.e), lp_pos);
        try self.a.bsf32(.rax, .rax);
        try self.a.shift_ri32(.shl, .r11, 5);
        try self.a.alu_rr32(.add, .rax, .r11);

        self.a.patch_rel32(j_found1, self.a.pos());
        try self.a.mov_rm64(.r8, .r8, bs_off_elems);
        try self.a.mov_rm32_sib(.rdx, .r8, .rax, 2, 0);
        try self.a.ret();

        const none_pos = self.a.pos();
        self.a.patch_rel32(j_none1, none_pos);
        self.a.patch_rel32(j_none2, none_pos);
        try self.a.mov_ri32(.rax, 0xFFFF_FFFF);
        try self.a.ret();
    }

    fn emit_ensure_nxt_copied(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_copy_nxt_pos > 0 and self.code.len > 0);
        try self.a.alu_mi32(.cmp, .rbx, off_ncopied, 0);
        const j_ok = try self.a.jcc_rel32(.ne);
        const c = try self.a.call_rel32();
        self.a.patch_rel32(c, self.shared_copy_nxt_pos);
        self.a.patch_rel32(j_ok, self.a.pos());
    }

    fn emit_bt_unwind_trail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        // On entry: r9 = &cps[cp-1], edx = n_assigned, r10d = c.trail_len.
        // Guaranteed: edx > r10d and stride != 0.
        try self.a.test_rr32(.r10, .r10);
        const j_part = try self.a.jcc_rel32(.ne);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        try self.a.mov_mr64(.rbx, off_nmask, .rax);
        try self.a.mov_mr32(.rbx, off_nasg, .rax);
        try self.a.mov_mr32(.rbx, off_ncopied, .rax);
        try self.a.mov_mr32(.rbx, off_nxt_dirty, .rax);
        const j_done = try self.a.jmp_rel32();

        self.a.patch_rel32(j_part, self.a.pos());
        try self.a.mov_rm64(.r11, .rbx, off_trail);
        const lp = self.a.pos();
        try self.a.alu_ri32(.sub, .rdx, 1);
        try self.a.mov_rm8_zx_sib(.rax, .r11, .rdx, 0, 0);
        try self.a.mov_rm64(.r8, .rbx, off_nmask);
        try self.a.btr_rr64(.r8, .rax);
        try self.a.mov_mr64(.rbx, off_nmask, .r8);
        try self.a.alu_mi32(.cmp, .rbx, off_nxt_dirty, 0);
        const j_skip = try self.a.jcc_rel32(.e);
        try self.a.mov_rm64(.r8, .rbx, off_vstarts);
        try self.a.mov_rm16_zx_sib(.r8, .r8, .rax, 1, 0);
        try self.a.mov_rm64(.rdi, .rbx, off_vcnts);
        try self.a.mov_rm16_zx_sib(.rcx, .rdi, .rax, 1, 0);
        try self.a.mov_rm64(.rdi, .rbx, off_nxtp);
        try self.a.lea64_sib(.rdi, .rdi, .r8, 2, 0);
        try self.a.lea64_sib(.rsi, .r12, .r8, 2, 0);
        try self.emit_copy_dwords_dyn();
        self.a.patch_rel32(j_skip, self.a.pos());
        try self.a.alu_rr32(.cmp, .rdx, .r10);
        const j_more = try self.a.jcc_rel32(.a);
        self.a.patch_rel32(j_more, lp);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    fn emit_bt_jump_alt(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        try self.a.mov_rm32(.rax, .r9, cp_off_alt);
        try self.a.mov_rm64(.r8, .rbx, off_p2o);
        try self.a.mov_rm32_sib(.rax, .r8, .rax, 2, 0);
        try self.a.alu_rm64(.add, .rax, .rbx, off_cbase);
        try self.a.jmp_r(.rax);
    }

    fn emit_bt_dispatch_kind(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.exit_fallback_pos > 0);
        // On entry: r9 = &cps[cp-1], r13/lp/trail already restored, steps_rem already checked.
        try self.a.mov_rm8_zx(.rcx, .r9, cp_off_kind);
        try self.a.test_rr32(.rcx, .rcx);
        const j_not_disj = try self.a.jcc_rel32(.ne);
        // .disj: pop cp, dedicated indirect branch for BTB separation.
        try self.a.alu_mi32(.sub, .rbx, off_cp, 1);
        try self.emit_bt_jump_alt();

        self.a.patch_rel32(j_not_disj, self.a.pos());
        try self.a.alu_ri32(.cmp, .rcx, 1);
        const j_intv = try self.a.jcc_rel32(.ne);
        // .iter_set: perm/curr/scratch set_c, arity == 0
        try self.a.mov_rr64(.rsi, .r9);
        try self.a.mov_rm32(.rax, .rsi, cp_off_set_c);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm32(.rax, .r8, entry_off_a);
        try self.a.mov_rm32(.rdx, .rsi, cp_off_idx);
        try self.a.alu_rr32(.add, .rax, .rdx);
        try self.a.mov_rm32_sib(.rax, .r9, .rax, 2, 0);
        try self.a.mov_rr64(.r9, .rsi);
        try self.a.mov_rm16_zx(.rdi, .r9, cp_off_slot);
        try self.a.mov_rm64(.r11, .rbx, off_all_loc);
        try self.a.mov_mr32_sib(.r11, .rdi, 2, 0, .rax);
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.r9, cp_off_idx, .rdx);
        try self.a.alu_rm32(.cmp, .rdx, .r9, cp_off_len);
        const j_keep1 = try self.a.jcc_rel32(.b);
        try self.a.alu_mi32(.sub, .rbx, off_cp, 1);
        self.a.patch_rel32(j_keep1, self.a.pos());
        try self.emit_bt_jump_alt();

        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.alu_ri32(.cmp, .rcx, 2);
        const j_bs = try self.a.jcc_rel32(.ne);
        // .iter_intv: cur_i in small_int range, arity == 0
        try self.a.mov_rm64(.rax, .r9, cp_off_cur_i);
        try self.a.lea32(.rdx, .rax, @intCast(small_int_zero));
        try self.a.mov_rm16_zx(.rdi, .r9, cp_off_slot);
        try self.a.mov_rm64(.r11, .rbx, off_all_loc);
        try self.a.mov_mr32_sib(.r11, .rdi, 2, 0, .rdx);
        try self.a.alu_rm64(.cmp, .rax, .r9, cp_off_hi_i);
        const j_pop2 = try self.a.jcc_rel32(.ge);
        try self.a.alu_ri64(.add, .rax, 1);
        try self.a.mov_mr64(.r9, cp_off_cur_i, .rax);
        const j_go3 = try self.a.jmp_rel32();
        self.a.patch_rel32(j_pop2, self.a.pos());
        try self.a.alu_mi32(.sub, .rbx, off_cp, 1);
        self.a.patch_rel32(j_go3, self.a.pos());
        try self.emit_bt_jump_alt();

        // .iter_bitset (kind == 3): yield elems[c.idx], advance via shared_next_bitset.
        self.a.patch_rel32(j_bs, self.a.pos());
        const j_go5 = try self.emit_bt_dispatch_bitset();
        self.a.patch_rel32(j_go5, self.a.pos());
        try self.emit_bt_jump_alt();
    }

    fn emit_bt_dispatch_bitset(self: *JitCompiler) error{OutOfMemory}!u32 {
        assert(self.shared_next_bitset_pos > 0 and self.a.pos() > 0);
        assert(self.code.len > 0);
        try self.a.mov_rm32(.rax, .r9, cp_off_set_c);
        try self.a.mov_rm32(.rcx, .r9, cp_off_idx);
        try self.a.mov_rr32(.rdx, .rax);
        try self.a.shift_ri32(.shl, .rdx, 5);
        try self.a.alu_rm64(.add, .rdx, .rbx, off_bs_descs);
        try self.a.mov_rm64(.r8, .rdx, bs_off_elems);
        try self.a.mov_rm32_sib(.rdx, .r8, .rcx, 2, 0);
        try self.a.mov_rm16_zx(.rdi, .r9, cp_off_slot);
        try self.a.mov_rm64(.r11, .rbx, off_all_loc);
        try self.a.mov_mr32_sib(.r11, .rdi, 2, 0, .rdx);
        try self.a.alu_ri32(.add, .rcx, 1);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_next_bitset_pos);
        try self.a.test_rr32(.rax, .rax);
        const j_bs_pop = try self.a.jcc_rel32(.s);
        try self.a.mov_mr32(.r9, cp_off_idx, .rax);
        const j_go5 = try self.a.jmp_rel32();
        self.a.patch_rel32(j_bs_pop, self.a.pos());
        try self.a.alu_mi32(.sub, .rbx, off_cp, 1);
        return j_go5;
    }

    fn emit_bt_validate_cp(self: *JitCompiler) error{OutOfMemory}![4]u32 {
        assert(self.a.pos() > 0 and self.code.len > 0);
        assert(small_int_count == 2049);
        try self.a.mov_rm8_zx(.rcx, .r9, cp_off_kind);
        try self.a.alu_ri32(.cmp, .rcx, 3);
        const js4 = try self.a.jcc_rel32(.a);
        try self.a.test_rr32(.rcx, .rcx);
        const j_ok_kind = try self.a.jcc_rel32(.e);
        try self.a.cmp_mi8(.r9, cp_off_arity, 0);
        const js5 = try self.a.jcc_rel32(.ne);
        try self.a.alu_ri32(.cmp, .rcx, 1);
        const j_ok2 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rcx, 2);
        const j_chk_bs = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm64(.rax, .r9, cp_off_cur_i);
        try self.a.lea64(.rdx, .rax, 1024);
        try self.a.alu_ri64(.cmp, .rdx, @intCast(small_int_count));
        const js7 = try self.a.jcc_rel32(.ae);
        const j_ok3 = try self.a.jmp_rel32();
        self.a.patch_rel32(j_chk_bs, self.a.pos());
        try self.a.mov_rm64(.rax, .rbx, off_bs_descs);
        try self.a.test_rr64(.rax, .rax);
        const js_bs = try self.a.jcc_rel32(.e);
        self.a.patch_rel32(j_ok_kind, self.a.pos());
        self.a.patch_rel32(j_ok2, self.a.pos());
        self.a.patch_rel32(j_ok3, self.a.pos());
        return .{ js4, js5, js7, js_bs };
    }

    fn emit_shared_guard_fail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_action_done_pos > 0 and self.exit_fallback_pos > 0);
        assert(self.code.len > 0);
        self.shared_guard_fail_pos = self.a.pos();
        try self.a.mov_rm32(.rax, .rbx, off_cp);
        try self.a.test_rr32(.rax, .rax);
        const j_done = try self.a.jcc_rel32(.e);
        self.a.patch_rel32(j_done, self.exit_action_done_pos);
        try self.a.mov_mr32(.rbx, off_oval, .rsi);

        try self.a.alu_mi32(.cmp, .rbx, off_bp, 0);
        const js1 = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.cmp, .rbx, off_ev_touched, 0);
        const js_ev = try self.a.jcc_rel32(.ne);
        try self.a.alu_ri32(.sub, .rax, 1);
        try self.a.imul_rri32(.r9, .rax, cp_size);
        try self.a.alu_rm64(.add, .r9, .rbx, off_vm);
        try self.a.alu_ri64(.add, .r9, vm_off_cps);
        try self.a.mov_rm16_zx(.rdx, .r9, cp_off_ep);
        try self.a.alu_rm32(.cmp, .rdx, .rbx, off_ep);
        const js2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rdx, .r9, cp_off_tp);
        try self.a.alu_rm32(.cmp, .rdx, .rbx, off_tp);
        const js3 = try self.a.jcc_rel32(.ne);
        const vjs = try self.emit_bt_validate_cp();

        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm32(.r10, .r9, cp_off_trail);
        try self.a.alu_rr32(.cmp, .rdx, .r10);
        const j_no_unw = try self.a.jcc_rel32(.be);
        try self.a.alu_mi32(.cmp, .rbx, off_stride, 0);
        const js8 = try self.a.jcc_rel32(.e);
        try self.emit_bt_unwind_trail();

        self.a.patch_rel32(j_no_unw, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r9, cp_off_sp);
        try self.a.mov_rm64(.r13, .rbx, off_sbase);
        try self.a.lea64_sib(.r13, .r13, .rdx, 2, 0);
        try self.a.mov_rm16_zx(.rdx, .r9, cp_off_lp);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
        try self.a.alu_mi64(.sub, .rbx, off_steps, 1);
        const j_step = try self.a.jcc_rel32(.le);
        self.a.patch_rel32(j_step, self.exit_fallback_pos);
        try self.emit_bt_dispatch_kind();

        const slow_pos = self.a.pos();
        for ([_]u32{ js1, js_ev, js2, js3, vjs[0], vjs[1], vjs[2], vjs[3], js8 }) |jp| {
            self.a.patch_rel32(jp, slow_pos);
        }
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_rm32(.rsi, .rbx, off_oval);
        try self.a.call_abs(@intFromPtr(&rt.jit_backtrack));
        try self.emit_load_pinned();
        try self.a.test_rr64(.rax, .rax);
        const j_ex = try self.a.jcc_rel32(.e);
        self.a.patch_rel32(j_ex, self.exit_epilogue_pos);
        try self.a.jmp_r(.rax);
    }

    fn emit_load_pinned(self: *JitCompiler) error{OutOfMemory}!void {
        assert(off_cur == 0 and off_sp == 8);
        try self.a.mov_rm64(.r12, .rbx, off_cur);
        try self.a.mov_rm64(.r13, .rbx, off_sp);
        try self.a.mov_rm64(.r14, .rbx, off_loc);
        try self.a.mov_rm64(.r15, .rbx, off_gleaf);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        assert(self.a.pos() > 0);
    }

    fn push_cold(self: *JitCompiler, stub: ColdStub) error{OutOfMemory}!void {
        assert(stub.abs_pc < self.code.len and stub.rel_pc < self.unit_len);
        assert(self.code.len > 0);
        try self.colds.append(self.gpa, stub);
    }

    fn push_cold_at(
        self: *JitCompiler,
        kind: ColdKind,
        patch_pos: u32,
        abs_pc: u32,
        rel_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel_pc < self.unit_len);
        assert(self.code.len > 0);
        try self.colds.append(self.gpa, .{
            .kind = kind,
            .patch_pos = patch_pos,
            .abs_pc = abs_pc,
            .rel_pc = rel_pc,
            .tos_in = self.tos_depth,
        });
    }

    // ---------------------------------------------------------------- 2-reg TOS cache (r10d, r11d)

    fn flush_tos(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        if (self.tos_depth == 1) {
            try self.a.mov_mr32(.r13, 0, .r10);
            try self.a.alu_ri64(.add, .r13, 4);
        } else if (self.tos_depth == 2) {
            try self.a.mov_mr32(.r13, 0, .r10);
            try self.a.mov_mr32(.r13, 4, .r11);
            try self.a.alu_ri64(.add, .r13, 8);
        }
        self.tos_depth = 0;
    }

    fn flush_to_max(self: *JitCompiler, max_d: u8) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and max_d <= 2);
        assert(self.code.len > 0);
        if (max_d == 0) return self.flush_tos();
        if (max_d == 1 and self.tos_depth == 2) {
            try self.a.mov_mr32(.r13, 0, .r10);
            try self.a.alu_ri64(.add, .r13, 4);
            try self.a.mov_rr32(.r10, .r11);
            self.tos_depth = 1;
        }
    }

    fn tos_push_reg(self: *JitCompiler, src: x64.Reg) error{OutOfMemory}!void {
        assert(src != .r10 and src != .r11 and self.tos_depth <= 2);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const dst: x64.Reg = if (self.tos_depth == 0) .r10 else .r11;
        try self.a.mov_rr32(dst, src);
        self.tos_depth += 1;
    }

    fn tos_push_imm(self: *JitCompiler, imm: u32) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const dst: x64.Reg = if (self.tos_depth == 0) .r10 else .r11;
        try self.a.mov_ri32(dst, imm);
        self.tos_depth += 1;
    }

    fn tos_load_1(self: *JitCompiler, dst: x64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and dst != .r10 and dst != .r11);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => try self.a.mov_rm32(dst, .r13, -4),
            1 => try self.a.mov_rr32(dst, .r10),
            2 => try self.a.mov_rr32(dst, .r11),
            else => unreachable,
        }
    }

    fn tos_load_at(self: *JitCompiler, dst: x64.Reg, from_top: u8) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and from_top <= 1);
        assert(dst != .r10 and dst != .r11);
        if (from_top == 0) return self.tos_load_1(dst);
        switch (self.tos_depth) {
            0 => try self.a.mov_rm32(dst, .r13, -8),
            1 => try self.a.mov_rm32(dst, .r13, -4),
            2 => try self.a.mov_rr32(dst, .r10),
            else => unreachable,
        }
    }

    fn tos_load_2(self: *JitCompiler, dst_a: x64.Reg, dst_b: x64.Reg) error{OutOfMemory}!void {
        assert(dst_a != dst_b and self.tos_depth <= 2);
        assert(dst_a != .r10 and dst_a != .r11 and dst_b != .r10 and dst_b != .r11);
        try self.tos_load_at(dst_a, 1);
        try self.tos_load_at(dst_b, 0);
    }

    fn tos_replace_1(self: *JitCompiler, src: x64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and src != .r10 and src != .r11);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => {
                try self.a.alu_ri64(.sub, .r13, 4);
                try self.a.mov_rr32(.r10, src);
                self.tos_depth = 1;
            },
            1 => try self.a.mov_rr32(.r10, src),
            2 => try self.a.mov_rr32(.r11, src),
            else => unreachable,
        }
    }

    fn tos_replace_1_imm(self: *JitCompiler, imm: u32) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => {
                try self.a.alu_ri64(.sub, .r13, 4);
                try self.a.mov_ri32(.r10, imm);
                self.tos_depth = 1;
            },
            1 => try self.a.mov_ri32(.r10, imm),
            2 => try self.a.mov_ri32(.r11, imm),
            else => unreachable,
        }
    }

    fn tos_replace_2_with_1(self: *JitCompiler, src: x64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and src != .r10 and src != .r11);
        assert(self.code.len > 0);
        if (self.tos_depth == 0) {
            try self.a.alu_ri64(.sub, .r13, 8);
        } else if (self.tos_depth == 1) {
            try self.a.alu_ri64(.sub, .r13, 4);
        }
        try self.a.mov_rr32(.r10, src);
        self.tos_depth = 1;
    }

    fn tos_replace_2_with_imm(self: *JitCompiler, imm: u32) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        if (self.tos_depth == 0) {
            try self.a.alu_ri64(.sub, .r13, 8);
        } else if (self.tos_depth == 1) {
            try self.a.alu_ri64(.sub, .r13, 4);
        }
        try self.a.mov_ri32(.r10, imm);
        self.tos_depth = 1;
    }

    fn tos_pop_1_commit(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        if (self.tos_depth == 0) {
            try self.a.alu_ri64(.sub, .r13, 4);
        } else {
            self.tos_depth -= 1;
        }
    }

    fn tos_pop_2_commit(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        if (self.tos_depth == 0) {
            try self.a.alu_ri64(.sub, .r13, 8);
        } else if (self.tos_depth == 1) {
            try self.a.alu_ri64(.sub, .r13, 4);
            self.tos_depth = 0;
        } else {
            self.tos_depth = 0;
        }
    }

    fn emit_jump_to_rel(self: *JitCompiler, rel_pc: u32, target_rel: u32) error{OutOfMemory}!void {
        assert(target_rel < self.unit_len and rel_pc < self.unit_len);
        assert(self.code.len > 0);
        if (target_rel <= rel_pc) {
            try self.a.alu_mi64(.sub, .rbx, off_steps, 1);
            const jf = try self.a.jcc_rel32(.le);
            self.a.patch_rel32(jf, self.exit_fallback_pos);
        }
        const p = try self.a.jmp_rel32();
        try self.fixups.append(self.gpa, .{ .patch_pos = p, .target_rel = target_rel });
    }

    fn emit_jcc_to_rel(
        self: *JitCompiler,
        cc: x64.Cc,
        rel_pc: u32,
        target_rel: u32,
    ) error{OutOfMemory}!void {
        assert(target_rel < self.unit_len and rel_pc < self.unit_len);
        assert(self.code.len > 0);
        if (target_rel <= rel_pc) {
            const inv: x64.Cc = @enumFromInt(@intFromEnum(cc) ^ 1);
            const skip = try self.a.jcc_rel32(inv);
            try self.a.alu_mi64(.sub, .rbx, off_steps, 1);
            const jf = try self.a.jcc_rel32(.le);
            self.a.patch_rel32(jf, self.exit_fallback_pos);
            const j = try self.a.jmp_rel32();
            try self.fixups.append(self.gpa, .{ .patch_pos = j, .target_rel = target_rel });
            self.a.patch_rel32(skip, self.a.pos());
            return;
        }
        const p = try self.a.jcc_rel32(cc);
        try self.fixups.append(self.gpa, .{ .patch_pos = p, .target_rel = target_rel });
    }

    fn emit_stack_push_eax(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        try self.a.mov_mr32(.r13, 0, .rax);
        try self.a.alu_ri64(.add, .r13, 4);
        assert(self.a.pos() > 0);
    }

    fn emit_leaf_resolve_eax(
        self: *JitCompiler,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(self.schema != null and abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.a.test_rr32(.rax, .rax);
        const j_cold = try self.a.jcc_rel32(.s);
        try self.a.mov_rm32_sib(.rax, .r15, .rax, 2, 0);
        const resume_pos = self.a.pos();
        try self.push_cold(.{
            .kind = .leaf,
            .patch_pos = j_cold,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = resume_pos,
            .tos_in = self.tos_depth,
        });
    }

    // ---------------------------------------------------------------- unit analysis

    fn mark_unit_targets(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.unit_len > 0 and self.unit_base + self.unit_len <= self.code.len);
        self.is_target.clearRetainingCapacity();
        try self.is_target.resize(self.gpa, self.unit_len);
        @memset(self.is_target.items, false);
        self.is_target.items[0] = true;
        var rel: u32 = 0;
        while (rel < self.unit_len) : (rel += 1) {
            const inst = self.code[self.unit_base + rel];
            switch (inst.op) {
                .jmp,
                .jmp_false,
                .jmp_true,
                .jmp_false_keep,
                .jmp_true_keep,
                .imp_check,
                .choice_disj,
                .iter_next,
                .sort_step,
                => if (inst.a < self.unit_len) {
                    self.is_target.items[inst.a] = true;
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
                .seq_iter_push,
                .sort_begin,
                => if (inst.b < self.unit_len) {
                    self.is_target.items[inst.b] = true;
                },
                .choose_init => if ((inst.flags & 0x40) == 0 and inst.b < self.unit_len) {
                    self.is_target.items[inst.b] = true;
                },
                .except_var_begin => if (inst.flags == 1 and inst.b < self.unit_len) {
                    self.is_target.items[inst.b] = true;
                },
                .quant_next, .choose_next, .select_idx_next => {
                    if (inst.a < self.unit_len) self.is_target.items[inst.a] = true;
                    if (inst.b < self.unit_len) self.is_target.items[inst.b] = true;
                },
                else => {},
            }
            switch (inst.op) {
                .choice_iter_init,
                .choice_iter_bitset,
                .choice_powerset_init,
                .assign_nxt_in,
                .call_def,
                .load_or_call_thunk,
                => if (rel + 1 < self.unit_len) {
                    self.is_target.items[rel + 1] = true;
                },
                else => {},
            }
        }
        assert(self.is_target.items[0]);
    }

    fn op_push_delta(op: Op) i32 {
        assert(@intFromEnum(op) < 255);
        return switch (op) {
            .load_const,
            .load_packed_const,
            .load_local,
            .load_cur_slot,
            .load_cur_var,
            .load_nxt_var,
            .eq_cur_nxt_var,
            .load_cur_var_field,
            .load_def_cache,
            .except_var_begin,
            .bit_test_slot,
            .eq_cur_bitset_const,
            .check_packed_type,
            .dup,
            .jmp_if_cached,
            .quant_init_bitset,
            .build_end,
            => 1,
            .pop,
            .store_local,
            .jmp_false,
            .jmp_true,
            .guard_check,
            .assign_nxt,
            .assign_nxt_in,
            .eq,
            .ne,
            .eqv,
            .lt,
            .le,
            .gt,
            .ge,
            .add,
            .sub,
            .mul,
            .div_floor,
            .mod_op,
            .pow_op,
            .dot_dot,
            .in_set,
            .not_in_set,
            .in_domain,
            .subseteq,
            .set_cup,
            .set_cap,
            .set_diff,
            .seq_cat,
            .fcn_single,
            .fcn_combine,
            .fcn_set,
            .load_cur_var_idx2,
            .load_cur_var_idx2_field,
            .eq_nxt_var_except1,
            .build_push_filter,
            .build_push_val,
            => -1,
            .build_push_kv, .check_in_set => -2,
            .eq_fcn_except1 => -3,
            else => 0,
        };
    }

    fn compute_block_high_waters(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.is_target.items.len == self.unit_len);
        self.block_hw.clearRetainingCapacity();
        try self.block_hw.resize(self.gpa, self.unit_len);
        @memset(self.block_hw.items, 0);
        var rel: u32 = 0;
        while (rel < self.unit_len) {
            const bstart = rel;
            var cur: i32 = 0;
            var hw: i32 = 0;
            while (rel < self.unit_len) : (rel += 1) {
                if (rel > bstart and self.is_target.items[rel]) break;
                const inst = self.code[self.unit_base + rel];
                if (inst.op == .call_def or inst.op == .load_or_call_thunk) {
                    cur += 1;
                } else if (inst.op == .eval_enabled) {
                    cur += 1 - @as(i32, inst.b);
                } else {
                    cur += op_push_delta(inst.op);
                }
                if (cur > hw) hw = cur;
                if (cur < 0) cur = 0;
                if (inst.op == .jmp or inst.op == .ret_val or inst.op == .ret_bool or
                    inst.op == .ret_def or inst.op == .case_fail or inst.op == .fallback_ast)
                {
                    rel += 1;
                    break;
                }
            }
            self.block_hw.items[bstart] = @intCast(@min(hw, @as(i32, general_ir.max_vm_stack)));
        }
        assert(self.block_hw.items.len == self.unit_len);
    }

    // ---------------------------------------------------------------- unit compilation

    fn compile_unit(self: *JitCompiler, unit: UnitSpan) error{OutOfMemory}!void {
        assert(unit.len > 0 and @as(usize, unit.entry) + unit.len <= self.code.len);
        self.unit_base = unit.entry;
        self.unit_len = unit.len;
        self.cur_ev = invalid_u16;
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = .{invalid_u16} ** 4;
        self.tos_depth = 0;
        self.unit_offs.clearRetainingCapacity();
        self.fixups.clearRetainingCapacity();
        self.colds.clearRetainingCapacity();
        try self.unit_offs.resize(self.gpa, unit.len);
        @memset(self.unit_offs.items, invalid_pc);
        try self.mark_unit_targets();
        try self.compute_block_high_waters();

        var rel: u32 = 0;
        while (rel < unit.len) {
            const abs_pc = unit.entry + rel;
            if (self.is_target.items[rel]) {
                assert(self.tos_depth == 0);
                self.cur_ev_child = invalid_u16;
                self.cur_ev_nodes = .{invalid_u16} ** 4;
            }
            const hw = self.block_hw.items[rel];
            if (hw > 0) try self.flush_tos();
            const pos = self.a.pos();
            self.unit_offs.items[rel] = pos;
            self.pc_to_off[abs_pc] = pos;
            if (hw > 0) {
                assert(self.tos_depth == 0);
                try self.a.lea64(.r10, .r13, @as(i32, hw) * 4);
                try self.a.alu_rm64(.cmp, .r10, .rbx, off_send);
                const jf = try self.a.jcc_rel32(.a);
                self.a.patch_rel32(jf, self.exit_fallback_pos);
            }
            const step: u32 = if (try self.try_emit_fused(abs_pc, rel)) |extra|
                1 + extra
            else blk: {
                try self.emit_inst(self.code[abs_pc], abs_pc, rel);
                break :blk 1;
            };
            rel += step;
            if (rel < unit.len and self.is_target.items[rel]) try self.flush_tos();
        }
        try self.flush_tos();
        try self.emit_cold_stubs();
        for (self.fixups.items) |fx| {
            assert(fx.target_rel < self.unit_offs.items.len);
            assert(self.unit_offs.items[fx.target_rel] != invalid_pc);
            self.a.patch_rel32(fx.patch_pos, self.unit_offs.items[fx.target_rel]);
        }
    }

    // ---------------------------------------------------------------- peephole fusion

    fn try_emit_fused(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!?u32 {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const op0 = self.code[abs_pc];
        if (rel + 1 >= self.unit_len or self.is_target.items[rel + 1]) return null;
        const op1 = self.code[abs_pc + 1];

        // P1: load_const(small_int) + add/sub
        if (op0.op == .load_const and (op1.op == .add or op1.op == .sub)) {
            const c = self.model.consts[op0.a];
            if (c >= small_int_base and c < small_int_base + small_int_count) {
                try self.emit_fused_add_const(c, op1.op == .add, abs_pc + 1, rel + 1);
                return 1;
            }
        }
        // P5, P8 & P9: packed schema peephole fusions
        if (self.schema != null) {
            if (try self.try_emit_fused_packed(op0, op1, abs_pc, rel)) return 1;
        }
        // P10: mk_tuple(2) + load_* + in_set/not_in_set -> zero-alloc jit_op_pair_in_set
        if (try self.try_emit_fused_pair_in_set(op0, op1, abs_pc, rel)) return 2;
        // P4 & P7: load_const(C) + eq/ne/lt/le/gt/ge + jmp_false/jmp_true/guard_check
        if (op0.op == .load_const and rel + 2 < self.unit_len and !self.is_target.items[rel + 2]) {
            const op2 = self.code[abs_pc + 2];
            if (is_branch_or_guard(op2, self.unit_len)) {
                const c = self.model.consts[op0.a];
                if ((op1.op == .eq or op1.op == .ne) and op1.flags == 0) {
                    if (try self.try_emit_fused_eq_const_br(
                        c,
                        op1.op == .eq,
                        op2,
                        abs_pc + 1,
                        rel + 1,
                    )) return 2;
                } else if ((op1.op == .lt or op1.op == .le or op1.op == .gt or op1.op == .ge) and
                    c >= small_int_base and c < small_int_base + small_int_count)
                {
                    try self.emit_fused_cmp_const_br(c, op1.op, op2, abs_pc + 1, rel + 1);
                    return 2;
                }
            }
        }
        // P6: not_op + jmp_false/jmp_true/guard_check
        if (op0.op == .not_op and is_branch_or_guard(op1, self.unit_len)) {
            try self.emit_fused_not_br(op1, abs_pc, rel);
            return 1;
        }
        // P2: lt/le/gt/ge + jmp_false/jmp_true/guard_check
        if ((op0.op == .lt or op0.op == .le or op0.op == .gt or op0.op == .ge) and
            is_branch_or_guard(op1, self.unit_len))
        {
            try self.emit_fused_cmp_br(op0.op, op1, abs_pc, rel);
            return 1;
        }
        // P3: eq/ne + jmp_false/jmp_true/guard_check
        if ((op0.op == .eq or op0.op == .ne) and op0.flags == 0 and
            is_branch_or_guard(op1, self.unit_len))
        {
            try self.emit_fused_eq_br(op0.op == .eq, op1, abs_pc, rel);
            return 1;
        }
        return null;
    }

    inline fn is_branch_or_guard(inst: Inst, unit_len: u32) bool {
        assert(unit_len > 0);
        assert(unit_len <= general_ir.max_vm_steps);
        return switch (inst.op) {
            .guard_check => true,
            .jmp_false, .jmp_true => inst.a < unit_len,
            else => false,
        };
    }

    fn emit_fused_add_const(
        self: *JitCompiler,
        c_vid: ValueId,
        is_add: bool,
        arith_abs: u32,
        arith_rel: u32,
    ) error{OutOfMemory}!void {
        assert(c_vid >= small_int_base and c_vid < small_int_base + small_int_count);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        const signed_c: i32 = @as(i32, @intCast(c_vid)) - @as(i32, @intCast(small_int_zero));
        const delta: i32 = if (is_add) signed_c else -signed_c;
        try self.tos_load_1(.rax);
        try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j1 = try self.a.jcc_rel32(.ae);
        try self.a.lea32(.rcx, .rax, delta);
        try self.a.lea32(.rdx, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j2 = try self.a.jcc_rel32(.ae);
        try self.tos_replace_1(.rcx);
        const res_pos = self.a.pos();
        const op_u32: u32 = @intFromEnum(if (is_add) Op.add else Op.sub);
        for ([_]u32{ j1, j2 }) |jp| {
            try self.push_cold(.{
                .kind = .fused_add_const_slow,
                .patch_pos = jp,
                .abs_pc = arith_abs,
                .rel_pc = arith_rel,
                .resume_pos = res_pos,
                .aux = c_vid,
                .aux2 = op_u32,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_fused_not_br(
        self: *JitCompiler,
        br: Inst,
        not_abs: u32,
        not_rel: u32,
    ) error{OutOfMemory}!void {
        assert(not_abs + 1 < self.code.len and not_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        try self.tos_load_1(.rax);
        try self.a.alu_ri32(.cmp, .rax, 1);
        const jf = try self.a.jcc_rel32(.a);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = jf,
            .abs_pc = not_abs,
            .rel_pc = not_rel,
        });
        try self.tos_pop_1_commit();
        try self.a.alu_ri32(.cmp, .rax, 1);
        if (br.op == .guard_check) {
            const j_ok = try self.a.jcc_rel32(.b);
            try self.a.alu_mi32(.cmp, .rbx, off_cp, 0);
            const j_done = try self.a.jcc_rel32(.e);
            self.a.patch_rel32(j_done, self.exit_action_done_pos);
            try self.push_cold_at(.guard_fail, try self.a.jmp_rel32(), not_abs + 1, not_rel + 1);
            self.a.patch_rel32(j_ok, self.a.pos());
            return;
        }
        const cc: x64.Cc = if (br.op == .jmp_false) .e else .b;
        try self.emit_jcc_to_rel(cc, not_rel + 1, br.a);
    }

    fn emit_fused_cmp_const_br(
        self: *JitCompiler,
        c_vid: ValueId,
        cmp_op: Op,
        br: Inst,
        cmp_abs: u32,
        cmp_rel: u32,
    ) error{OutOfMemory}!void {
        assert(cmp_abs + 1 < self.code.len and cmp_rel + 1 < self.unit_len);
        assert(c_vid >= small_int_base and c_vid < small_int_base + small_int_count);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.rax);
        try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j1 = try self.a.jcc_rel32(.ae);
        try self.tos_pop_1_commit();
        try self.a.alu_ri32(.cmp, .rax, @bitCast(c_vid));
        const true_cc: x64.Cc = switch (cmp_op) {
            .lt => .b,
            .le => .be,
            .gt => .a,
            .ge => .ae,
            else => unreachable,
        };
        const take_cc: x64.Cc = if (br.op == .jmp_true)
            true_cc
        else
            @enumFromInt(@intFromEnum(true_cc) ^ 1);
        const j_take = try self.a.jcc_rel32(take_cc);
        const fall_pos = self.a.pos();
        const j_end = try self.a.jmp_rel32();
        const take_pos = self.a.pos();
        self.a.patch_rel32(j_take, take_pos);
        try self.emit_branch_outcome(br, br.op == .jmp_true, cmp_abs + 1, cmp_rel + 1);
        self.a.patch_rel32(j_end, self.a.pos());
        const br_flag: u32 = @intFromBool(br.op == .jmp_true);
        const packed_aux: u64 = (@as(u64, c_vid) << 32) | @intFromEnum(cmp_op);
        try self.push_cold(.{
            .kind = .fused_cmp_const_slow,
            .patch_pos = j1,
            .abs_pc = cmp_abs,
            .rel_pc = cmp_rel,
            .resume_pos = fall_pos,
            .aux = packed_aux,
            .aux2 = take_pos,
            .aux3 = br_flag,
            .tos_in = tos_in,
        });
    }

    fn emit_branch_outcome(
        self: *JitCompiler,
        br: Inst,
        cond_true: bool,
        br_abs: u32,
        br_rel: u32,
    ) error{OutOfMemory}!void {
        assert(br_abs < self.code.len and br_rel < self.unit_len);
        assert(self.code.len > 0);
        const take_branch = switch (br.op) {
            .jmp_false, .guard_check => !cond_true,
            .jmp_true => cond_true,
            else => unreachable,
        };
        if (!take_branch) return;
        if (br.op == .guard_check) {
            try self.a.alu_mi32(.cmp, .rbx, off_cp, 0);
            const j_done = try self.a.jcc_rel32(.e);
            self.a.patch_rel32(j_done, self.exit_action_done_pos);
            const j_gf = try self.a.jmp_rel32();
            try self.push_cold(.{
                .kind = .guard_fail,
                .patch_pos = j_gf,
                .abs_pc = br_abs,
                .rel_pc = br_rel,
            });
            return;
        }
        try self.emit_jump_to_rel(br_rel, br.a);
    }

    fn emit_fused_cmp_br(
        self: *JitCompiler,
        cmp_op: Op,
        br: Inst,
        cmp_abs: u32,
        cmp_rel: u32,
    ) error{OutOfMemory}!void {
        assert(cmp_abs + 1 < self.code.len and cmp_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.rax, .rcx);
        try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j1 = try self.a.jcc_rel32(.ae);
        try self.a.lea32(.rsi, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rsi, @intCast(small_int_count));
        const j2 = try self.a.jcc_rel32(.ae);
        try self.tos_pop_2_commit();
        try self.a.alu_rr32(.cmp, .rax, .rcx);
        const true_cc: x64.Cc = switch (cmp_op) {
            .lt => .b,
            .le => .be,
            .gt => .a,
            .ge => .ae,
            else => unreachable,
        };
        const take_cc: x64.Cc = if (br.op == .jmp_true)
            true_cc
        else
            @enumFromInt(@intFromEnum(true_cc) ^ 1);
        const j_take = try self.a.jcc_rel32(take_cc);
        const fall_pos = self.a.pos();
        const j_end = try self.a.jmp_rel32();
        const take_pos = self.a.pos();
        self.a.patch_rel32(j_take, take_pos);
        try self.emit_branch_outcome(br, br.op == .jmp_true, cmp_abs + 1, cmp_rel + 1);
        self.a.patch_rel32(j_end, self.a.pos());
        const br_flag: u32 = @intFromBool(br.op == .jmp_true);
        for ([_]u32{ j1, j2 }) |jp| {
            try self.push_cold(.{
                .kind = .fused_cmp_slow,
                .patch_pos = jp,
                .abs_pc = cmp_abs,
                .rel_pc = cmp_rel,
                .resume_pos = fall_pos,
                .aux = @intFromEnum(cmp_op),
                .aux2 = take_pos,
                .aux3 = br_flag,
                .tos_in = tos_in,
            });
        }
    }

    fn is_safe_pair_set_load(self: *const JitCompiler, inst: Inst) bool {
        assert(self.code.len > 0);
        assert(self.unit_len > 0);
        return switch (inst.op) {
            .load_local, .load_const => true,
            .load_cur_var => blk: {
                if (inst.flags != 0) break :blk false;
                const sc = self.schema orelse break :blk true;
                break :blk inst.a < sc.n_vars and sc.nodes[sc.var_roots[inst.a]].kind == .leaf;
            },
            .load_nxt_var => blk: {
                if (inst.flags != 0) break :blk false;
                const sc = self.schema orelse break :blk false;
                break :blk inst.a < sc.n_vars and inst.a < 64 and
                    sc.nodes[sc.var_roots[inst.a]].kind == .leaf;
            },
            else => false,
        };
    }

    fn try_emit_fused_pair_in_set(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc + 1 < self.code.len and rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        if (op0.op != .mk_tuple or op0.a != 2) return false;
        if (rel + 2 >= self.unit_len or self.is_target.items[rel + 2]) return false;
        const op2 = self.code[abs_pc + 2];
        if (op2.op != .in_set and op2.op != .not_in_set) return false;
        if (!self.is_safe_pair_set_load(op1)) return false;
        try self.emit_fused_pair_in_set(op1, op2.op == .in_set, abs_pc, rel);
        return true;
    }

    fn emit_fused_pair_in_set(
        self: *JitCompiler,
        load_inst: Inst,
        want_in: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc + 2 < self.code.len and rel + 2 < self.unit_len);
        assert(self.is_safe_pair_set_load(load_inst));
        try self.flush_tos();
        try self.emit_inst(load_inst, abs_pc + 1, rel + 1);
        try self.flush_tos();
        try self.a.mov_rm32(.r8, .r13, -4);
        try self.a.mov_rm32(.rcx, .r13, -8);
        try self.a.mov_rm32(.rdx, .r13, -12);
        try self.a.alu_ri64(.sub, .r13, 12);
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, @intFromBool(want_in));
        try self.a.call_abs(@intFromPtr(&rt.jit_op_pair_in_set));
        try self.emit_check_u64_err(abs_pc + 2);
        try self.tos_push_reg(.rax);
    }

    fn emit_eq_const_str_or_untyped_mv(
        self: *JitCompiler,
        ce: value.Entry,
        slow_j: *[3]u32,
        j_eq2: *u32,
    ) error{OutOfMemory}!usize {
        assert(ce.tag == .str_v or (ce.tag == .model_v and ce.b == 0));
        assert(self.a.pos() > 0);
        if (ce.tag == .model_v) {
            try self.a.alu_ri32(.cmp, .rdx, tag_model_v);
            const j_not_mv = try self.a.jcc_rel32(.ne);
            try self.a.alu_mi32(.cmp, .r8, entry_off_b, 0);
            slow_j[0] = try self.a.jcc_rel32(.ne);
            try self.a.mov_rm32(.rdx, .r8, entry_off_a);
            try self.a.alu_ri32(.cmp, .rdx, @bitCast(ce.a));
            j_eq2.* = try self.a.jcc_rel32(.e);
            self.a.patch_rel32(j_not_mv, self.a.pos());
            return 1;
        }
        try self.a.alu_ri32(.cmp, .rdx, tag_str_v);
        const j_not_str = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.alu_ri32(.cmp, .rdx, @bitCast(ce.a));
        j_eq2.* = try self.a.jcc_rel32(.e);
        const j_ne = try self.a.jmp_rel32();
        self.a.patch_rel32(j_not_str, self.a.pos());
        try self.a.alu_ri32(.cmp, .rdx, tag_model_v);
        slow_j[0] = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.cmp, .r8, entry_off_b, 0);
        slow_j[1] = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(j_ne, self.a.pos());
        return 2;
    }

    fn emit_eq_const_tag_guard(
        self: *JitCompiler,
        c_vid: ValueId,
        ce: value.Entry,
        is_small: bool,
        slow_j: *[3]u32,
        j_eq2: *u32,
    ) error{OutOfMemory}!usize {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(!value.ValuePool.is_scratch(c_vid));
        if (c_vid <= 1) {
            try self.a.alu_ri32(.cmp, .rax, 1);
            slow_j[0] = try self.a.jcc_rel32(.a);
            return 1;
        }
        if (is_small) {
            try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
            try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
            slow_j[0] = try self.a.jcc_rel32(.ae);
            return 1;
        }
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        if ((ce.tag == .model_v and ce.b == 0) or ce.tag == .str_v) {
            return self.emit_eq_const_str_or_untyped_mv(ce, slow_j, j_eq2);
        }
        try self.a.alu_ri32(.cmp, .rdx, @intFromEnum(ce.tag));
        slow_j[0] = try self.a.jcc_rel32(.ne);
        if (ce.tag == .tuple and ce.n == 0) {
            try self.a.alu_mi32(.cmp, .r8, entry_off_n, 0);
            j_eq2.* = try self.a.jcc_rel32(.e);
            return 1;
        }
        if (ce.tag == .set_enum and ce.b == 0 and ce.n == 0) {
            try self.a.alu_mi32(.cmp, .r8, entry_off_b, 0);
            slow_j[1] = try self.a.jcc_rel32(.ne);
            try self.a.alu_mi32(.cmp, .r8, entry_off_n, 0);
            j_eq2.* = try self.a.jcc_rel32(.e);
            return 2;
        }
        var n_slow: usize = 1;
        if (ce.tag == .model_v) {
            try self.a.mov_rm32(.rdx, .r8, entry_off_b);
            try self.a.alu_ri32(.cmp, .rdx, @bitCast(ce.b));
            slow_j[1] = try self.a.jcc_rel32(.ne);
            n_slow = 2;
        }
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.alu_ri32(.cmp, .rdx, @bitCast(ce.a));
        j_eq2.* = try self.a.jcc_rel32(.e);
        return n_slow;
    }

    fn try_emit_fused_eq_const_br(
        self: *JitCompiler,
        c_vid: ValueId,
        is_eq: bool,
        br: Inst,
        eq_abs: u32,
        eq_rel: u32,
    ) error{OutOfMemory}!bool {
        assert(eq_abs + 1 < self.code.len and eq_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        if (value.ValuePool.is_scratch(c_vid)) return false;
        const ce = self.pool.get(c_vid);
        const is_small = c_vid >= small_int_base and c_vid < small_int_base + small_int_count;
        const is_empty_col = (ce.tag == .tuple and ce.n == 0) or
            (ce.tag == .set_enum and ce.b == 0 and ce.n == 0);
        if (!(c_vid <= 1 or is_small or ce.tag == .str_v or ce.tag == .model_v or is_empty_col)) {
            return false;
        }
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        const take_on_eq = (is_eq and br.op == .jmp_true) or (!is_eq and br.op != .jmp_true);
        try self.tos_load_1(.rax);
        try self.a.alu_ri32(.cmp, .rax, @bitCast(c_vid));
        const j_eq1 = try self.a.jcc_rel32(.e);
        var slow_j: [3]u32 = .{ 0, 0, 0 };
        var j_eq2: u32 = 0;
        const n_slow = try self.emit_eq_const_tag_guard(c_vid, ce, is_small, &slow_j, &j_eq2);
        if (tos_in == 0) try self.a.alu_ri64(.sub, .r13, 4);
        const ne_after = self.a.pos();
        if (!take_on_eq) try self.emit_branch_outcome(br, !is_eq, eq_abs + 1, eq_rel + 1);
        const j_done = try self.a.jmp_rel32();

        const eq_pos = self.a.pos();
        self.a.patch_rel32(j_eq1, eq_pos);
        if (j_eq2 != 0) self.a.patch_rel32(j_eq2, eq_pos);
        if (tos_in == 0) try self.a.alu_ri64(.sub, .r13, 4);
        const eq_after = self.a.pos();
        if (take_on_eq) try self.emit_branch_outcome(br, is_eq, eq_abs + 1, eq_rel + 1);
        self.a.patch_rel32(j_done, self.a.pos());
        self.tos_depth = 0;
        for (slow_j[0..n_slow]) |jp| {
            try self.push_cold(.{
                .kind = .fused_eq_const_slow,
                .patch_pos = jp,
                .abs_pc = eq_abs,
                .rel_pc = eq_rel,
                .resume_pos = eq_after,
                .aux = c_vid,
                .aux2 = ne_after,
                .tos_in = tos_in,
            });
        }
        return true;
    }

    fn sort_rec_fields_perm(
        raw: []const value.StrId,
        sorted: *[8]value.StrId,
        perm: *[8]u8,
    ) void {
        assert(raw.len >= 1 and raw.len <= 8);
        assert(sorted.len == 8);
        for (raw, 0..) |nm, k| {
            var j = k;
            while (j > 0 and sorted[j - 1] > nm) : (j -= 1) {
                sorted[j] = sorted[j - 1];
                perm[j] = perm[j - 1];
            }
            sorted[j] = nm;
            perm[j] = @intCast(k);
        }
    }

    fn emit_rec_bitset_probe(
        self: *JitCompiler,
        univ: *const packed_row.BitsetUniv,
        shape_id: u16,
        n: usize,
        perm: []const u8,
        j_slows: *[16]u32,
        n_slow: *usize,
    ) error{OutOfMemory}!void {
        assert(n >= 1 and n <= 8 and univ.rec_slots.len > 0);
        assert(n_slow.* <= 1);
        const init_h: u32 = (packed_row.BitsetUniv.rec_hash_seed ^ shape_id) *%
            packed_row.BitsetUniv.rec_hash_prime;
        try self.a.mov_ri32(.r8, init_h);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - perm[k]) * 4));
            try self.a.mov_rm32(.rax, .r13, stk_off);
            try self.a.test_rr32(.rax, .rax);
            j_slows[n_slow.*] = try self.a.jcc_rel32(.s);
            n_slow.* += 1;
            try self.a.alu_rr32(.xor_op, .r8, .rax);
            try self.a.imul_rri32(.r8, .r8, @bitCast(packed_row.BitsetUniv.rec_hash_prime));
        }
        try self.a.mov_ri64(.r9, @intFromPtr(univ.rec_slots.ptr));
        try self.a.mov_ri64(.r10, @intFromPtr(univ.rec_vals.ptr));
        try self.a.mov_rr32(.rdx, .r8);
        try self.a.alu_ri32(.and_op, .rdx, @bitCast(univ.rec_mask));
        const probe_lp = self.a.pos();
        try self.a.mov_rr32(.rax, .rdx);
        try self.a.shift_ri32(.shl, .rax, 4);
        try self.a.lea64_sib(.rdi, .r9, .rax, 0, 0);
        try self.a.mov_rm16_zx(.rcx, .rdi, rbs_off_bit);
        try self.a.alu_ri32(.cmp, .rcx, packed_row.BitsetUniv.bit_none);
        j_slows[n_slow.*] = try self.a.jcc_rel32(.e);
        n_slow.* += 1;
        var j_nexts: [10]u32 = undefined;
        var n_next: usize = 0;
        try self.a.alu_rm32(.cmp, .r8, .rdi, rbs_off_hash);
        j_nexts[n_next] = try self.a.jcc_rel32(.ne);
        n_next += 1;
        try self.a.mov_rm16_zx(.rax, .rdi, rbs_off_shape);
        try self.a.alu_ri32(.cmp, .rax, shape_id);
        j_nexts[n_next] = try self.a.jcc_rel32(.ne);
        n_next += 1;
        try self.a.mov_rm32(.rsi, .rdi, rbs_off_voff);
        try self.a.lea64_sib(.r11, .r10, .rsi, 2, 0);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - perm[k]) * 4));
            try self.a.mov_rm32(.rax, .r13, stk_off);
            try self.a.alu_rm32(.cmp, .rax, .r11, @as(i32, @intCast(k)) * 4);
            j_nexts[n_next] = try self.a.jcc_rel32(.ne);
            n_next += 1;
        }
        const j_hit = try self.a.jmp_rel32();
        const next_pos = self.a.pos();
        for (j_nexts[0..n_next]) |jp| self.a.patch_rel32(jp, next_pos);
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.alu_ri32(.and_op, .rdx, @bitCast(univ.rec_mask));
        self.a.patch_rel32(try self.a.jmp_rel32(), probe_lp);
        self.a.patch_rel32(j_hit, self.a.pos());
    }

    fn try_emit_fused_packed(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc + 1 < self.code.len and self.schema != null);
        assert(rel + 1 < self.unit_len);
        if (op0.op == .load_const) {
            return self.try_emit_fused_packed_const(
                self.model.consts[op0.a],
                op1,
                abs_pc + 1,
                rel + 1,
            );
        }
        if (op0.op == .mk_record and
            ((op1.op == .in_cur_bitset and (op1.flags & 2) == 0) or
                (op1.op == .assign_nxt_set_add and
                    (op1.flags == 4 or ((op1.flags & 1) == 0 and op1.flags < 4))) or
                (op1.op == .bitset_nxt_upd and (op1.flags == 0 or op1.flags == 2))))
        {
            return self.try_emit_fused_rec_bitset(op0, op1, abs_pc, rel);
        }
        if (op0.op == .load_cur_var and op1.op == .except_var_write and op1.flags == 0) {
            return self.try_emit_fused_ev_write_cur_var(op0, op1, abs_pc, rel);
        }
        return false;
    }

    fn emit_rec_bitset_del_add(
        self: *JitCompiler,
        sc: *const PackedSchema,
        n: usize,
        vi: u16,
    ) error{OutOfMemory}!void {
        assert(n >= 1 and n <= 8 and vi < sc.n_vars);
        assert(vi < 64);
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        // Save add_bit (rcx) in r9d; del_bit is in rdx. Both survive emit_ensure_nxt_copied.
        try self.a.mov_rr32(.r9, .rcx);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.r10, .rbx, off_nxtp);
        // Clear del_bit in nxt_packed.
        try self.a.mov_rr32(.r8, .rdx);
        try self.a.shift_ri32(.shr, .r8, 5);
        try self.a.mov_rr32(.rcx, .rdx);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.mov_ri32(.rsi, 1);
        try self.a.shl_cl32(.rsi);
        try self.a.not_r32(.rsi);
        try self.a.mov_rm32_sib(.rax, .r10, .r8, 2, start_b);
        try self.a.alu_rr32(.and_op, .rax, .rsi);
        try self.a.mov_mr32_sib(.r10, .r8, 2, start_b, .rax);
        // Set add_bit in nxt_packed (re-loads in case del_bit and add_bit share a word).
        try self.a.mov_rr32(.r8, .r9);
        try self.a.shift_ri32(.shr, .r8, 5);
        try self.a.mov_rr32(.rcx, .r9);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.mov_ri32(.rsi, 1);
        try self.a.shl_cl32(.rsi);
        try self.a.mov_rm32_sib(.rax, .r10, .r8, 2, start_b);
        try self.a.alu_rr32(.or_op, .rax, .rsi);
        try self.a.mov_mr32_sib(.r10, .r8, 2, start_b, .rax);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        try self.a.alu_ri64(.sub, .r13, @intCast((n + 1) * 4));
        try self.a.mov_ri64(.r10, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
    }

    fn emit_rec_bitset_apply(
        self: *JitCompiler,
        sc: *const PackedSchema,
        op1: Inst,
        n: usize,
        vi: u16,
    ) error{OutOfMemory}!void {
        assert(n >= 1 and n <= 8 and vi < sc.n_vars);
        assert(vi < 64);
        if (op1.op == .assign_nxt_set_add and op1.flags == 4) {
            return self.emit_rec_bitset_del_add(sc, n, vi);
        }
        try self.a.alu_ri64(.sub, .r13, @intCast(n * 4));
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        if (op1.op == .in_cur_bitset) {
            try self.a.mov_rr32(.rdx, .rcx);
            try self.a.shift_ri32(.shr, .rdx, 5);
            try self.a.mov_rm32_sib(.rax, .r12, .rdx, 2, start_b);
            try self.a.alu_ri32(.and_op, .rcx, 31);
            try self.a.shr_cl32(.rax);
            try self.a.alu_ri32(.and_op, .rax, 1);
            if ((op1.flags & 1) != 0) try self.a.alu_ri32(.xor_op, .rax, 1);
            try self.emit_stack_push_eax();
            return;
        }
        if (op1.op == .bitset_nxt_upd) {
            return self.emit_nxt_bitset_bit_op(start_b, (op1.flags & 2) != 0);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_rr32(.r8, .rcx);
        try self.a.shift_ri32(.shr, .r8, 5);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.mov_ri32(.rsi, 1);
        try self.a.shl_cl32(.rsi);
        try self.a.mov_rm32_sib(.rax, .r12, .r8, 2, start_b);
        try self.a.mov_rr32(.r9, .rax);
        if ((op1.flags & 2) != 0) {
            try self.a.not_r32(.rsi);
            try self.a.alu_rr32(.and_op, .r9, .rsi);
        } else {
            try self.a.alu_rr32(.or_op, .r9, .rsi);
        }
        try self.a.alu_rr32(.cmp, .rax, .r9);
        const j_same = try self.a.jcc_rel32(.e);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.r10, .rbx, off_nxtp);
        try self.a.mov_mr32_sib(.r10, .r8, 2, start_b, .r9);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        self.a.patch_rel32(j_same, self.a.pos());
        try self.a.mov_ri64(.r10, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
    }

    fn try_emit_fused_rec_bitset(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(op0.op == .mk_record and self.schema != null);
        assert(abs_pc + 1 < self.code.len);
        const sc = self.schema.?;
        const n: usize = op0.a;
        const vi = op1.a;
        if (n < 1 or n > 8 or vi >= sc.n_vars or vi >= 64) return false;
        const univ = sc.bitset_univ_of_var(vi) orelse return false;
        const is_del_add = op1.op == .assign_nxt_set_add and op1.flags == 4;
        if (univ.rec_slots.len == 0 or (is_del_add and univ.perm_to_bit.len == 0)) return false;
        var sorted: [8]value.StrId = undefined;
        var perm: [8]u8 = undefined;
        sort_rec_fields_perm(self.model.field_names[op0.b..][0..n], &sorted, &perm);
        const shape_id = univ.find_rec_shape(sorted[0..n]) orelse return false;
        try self.flush_tos();

        var j_slows: [16]u32 = undefined;
        var n_slow: usize = 0;
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        if (op1.op == .assign_nxt_set_add) {
            try self.a.mov_ri64(.r10, bit);
            try self.a.test_mr64(.rbx, off_nmask, .r10);
            j_slows[n_slow] = try self.a.jcc_rel32(.ne);
            n_slow += 1;
        }
        try self.emit_rec_bitset_probe(univ, shape_id, n, perm[0..n], &j_slows, &n_slow);
        if (is_del_add) {
            const del_off: i32 = -@as(i32, @intCast((n + 1) * 4));
            try self.a.mov_rm32(.rax, .r13, del_off);
            try self.a.alu_ri32(.cmp, .rax, @intCast(univ.perm_to_bit.len));
            j_slows[n_slow] = try self.a.jcc_rel32(.ae);
            n_slow += 1;
            try self.a.mov_ri64(.r11, @intFromPtr(univ.perm_to_bit.ptr));
            try self.a.mov_rm16_zx_sib(.rdx, .r11, .rax, 1, 0);
            try self.a.alu_ri32(.cmp, .rdx, packed_row.BitsetUniv.bit_none);
            j_slows[n_slow] = try self.a.jcc_rel32(.e);
            n_slow += 1;
        }
        try self.emit_rec_bitset_apply(sc, op1, n, vi);
        const j_done = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for (j_slows[0..n_slow]) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), op0, abs_pc);
        if (op1.op == .in_cur_bitset) {
            try self.emit_tier_a_load_var_inline(op1, abs_pc + 1);
        } else {
            try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc + 1);
        }
        self.a.patch_rel32(j_done, self.a.pos());
        _ = rel;
        return true;
    }

    fn try_emit_fused_packed_const(
        self: *JitCompiler,
        c_vid: ValueId,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and self.schema != null);
        assert(c_vid != none);
        if (op1.op == .except_var_step and op1.c >= 1 and op1.c < 4 and
            self.cur_ev_nodes[op1.c - 1] != invalid_u16)
        {
            return self.try_emit_fused_ev_const_step(c_vid, op1, abs_pc, rel);
        }
        if (op1.op == .assign_nxt and op1.flags == 0) {
            return self.try_emit_fused_assign_const_packed(c_vid, op1.a, abs_pc, rel);
        }
        if (op1.op == .except_var_write and op1.flags == 0 and op1.a >= 1 and op1.a <= 4 and
            self.cur_ev_nodes[op1.a - 1] != invalid_u16)
        {
            return self.try_emit_fused_ev_write_const(c_vid, op1, abs_pc, rel);
        }
        return false;
    }

    const ConstLeafFrame = struct { ni: u16, val: ValueId, base: u16 };

    fn push_const_children(
        sc: *const PackedSchema,
        pool: *const value.ValuePool,
        fr: ConstLeafFrame,
        stk: *[packed_row.max_shape_depth + 2]ConstLeafFrame,
        sp: *usize,
    ) bool {
        assert(fr.ni < sc.nodes.len and fr.val != none);
        assert(sp.* <= stk.len);
        const nd = sc.nodes[fr.ni];
        const e = pool.get(fr.val);
        var vals_opt: ?[]const ValueId = null;
        if (nd.kind == .fixed_record) {
            const kids = pool.record_kids(fr.val) orelse return false;
            if (e.n != nd.len) return false;
            const sf = sc.field_names[nd.key_start..][0..nd.len];
            if (!std.mem.eql(value.StrId, kids[0..nd.len], sf)) {
                return false;
            }
            vals_opt = kids[nd.len..][0..nd.len];
        } else if (nd.kind == .fixed_tuple) {
            const vals = pool.tuple_kids(fr.val) orelse return false;
            if (vals.len != nd.len) return false;
            vals_opt = vals;
        } else if (nd.kind == .fixed_fcn) {
            if (e.tag != .fcn or e.n != nd.len) return false;
            const keys = sc.dom_keys[nd.key_start..][0..nd.len];
            const vdom = pool.kids_slice(fr.val)[0..nd.len];
            for (0..nd.len) |k| {
                const ki: u16 = @intCast(k);
                if (keys[k] != vdom[k] and sc.lookup_key(fr.ni, pool, vdom[k]) != ki) return false;
            }
        } else return false;
        if (sp.* + nd.len > stk.len) return false;
        for (0..nd.len) |k| {
            const ki: u16 = @intCast(k);
            const step = sc.child_at(fr.ni, ki);
            const cv = if (vals_opt) |vs| vs[k] else pool.fcn_val_at(fr.val, ki);
            stk[sp.*] = .{ .ni = step.child_node, .val = cv, .base = fr.base + step.rel_slot };
            sp.* += 1;
        }
        return true;
    }

    fn extract_const_leaves(
        sc: *const PackedSchema,
        pool: *const value.ValuePool,
        root_node: u16,
        root_val: ValueId,
        out: *[16]ValueId,
    ) ?usize {
        assert(root_node < sc.nodes.len and root_val != none);
        assert(sc.active);
        const total = sc.nodes[root_node].slot_count;
        if (total == 0 or total > 16) return null;
        if (sc.nodes[root_node].kind == .leaf or sc.nodes[root_node].kind == .bitset_set) {
            return null;
        }
        var stk: [packed_row.max_shape_depth + 2]ConstLeafFrame = undefined;
        var sp: usize = 1;
        stk[0] = .{ .ni = root_node, .val = root_val, .base = 0 };
        while (sp > 0) {
            sp -= 1;
            const fr = stk[sp];
            const nd = sc.nodes[fr.ni];
            if (nd.kind == .leaf) {
                if (value.ValuePool.is_scratch(fr.val)) return null;
                out[fr.base] = fr.val;
                continue;
            }
            if (nd.kind == .bitset_set or value.ValuePool.is_scratch(fr.val)) return null;
            if (!push_const_children(sc, pool, fr, &stk, &sp)) return null;
        }
        return total;
    }

    fn nodes_structurally_equal(sc: *const PackedSchema, a0: u16, b0: u16) bool {
        assert(a0 < sc.nodes.len and b0 < sc.nodes.len);
        assert(sc.active);
        var stk: [32]struct { a: u16, b: u16 } = undefined;
        var sp: usize = 1;
        stk[0] = .{ .a = a0, .b = b0 };
        while (sp > 0) {
            sp -= 1;
            const pair = stk[sp];
            if (pair.a == pair.b) continue;
            const na = sc.nodes[pair.a];
            const nb = sc.nodes[pair.b];
            if (na.kind != nb.kind or na.len != nb.len or na.dom_kind != nb.dom_kind or
                na.slot_count != nb.slot_count) return false;
            switch (na.kind) {
                .leaf => continue,
                .bitset_set => if (na.key_start != nb.key_start) return false else continue,
                .fixed_record => {
                    const fa = sc.field_names[na.key_start..][0..na.len];
                    const fb = sc.field_names[nb.key_start..][0..nb.len];
                    if (!std.mem.eql(value.StrId, fa, fb)) return false;
                },
                .fixed_fcn => switch (na.dom_kind) {
                    .int_range => if (na.int_lo != nb.int_lo) return false,
                    .perm_keys => {
                        const ka = sc.dom_keys[na.key_start..][0..na.len];
                        const kb = sc.dom_keys[nb.key_start..][0..nb.len];
                        if (!std.mem.eql(ValueId, ka, kb)) return false;
                    },
                    else => return false,
                },
                .fixed_tuple => {},
            }
            if (na.uniform and nb.uniform) {
                if (sp >= stk.len) return false;
                stk[sp] = .{ .a = na.child_node, .b = nb.child_node };
                sp += 1;
            } else {
                for (0..na.len) |k| {
                    const sa = sc.child_at(pair.a, @intCast(k));
                    const sb = sc.child_at(pair.b, @intCast(k));
                    if (sa.rel_slot != sb.rel_slot or sp >= stk.len) return false;
                    stk[sp] = .{ .a = sa.child_node, .b = sb.child_node };
                    sp += 1;
                }
            }
        }
        return true;
    }

    fn try_emit_fused_ev_write_cur_var(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(op0.op == .load_cur_var and op1.op == .except_var_write);
        assert(abs_pc + 1 < self.code.len and self.schema != null);
        const sc = self.schema.?;
        const depth = op1.a;
        if (op0.a >= sc.n_vars or depth < 1 or depth > 4) return false;
        const tnode = self.cur_ev_nodes[depth - 1];
        if (tnode == invalid_u16) return false;
        const tnd = sc.nodes[tnode];
        if (tnd.kind == .leaf or tnd.slot_count == 0 or tnd.slot_count > 32) return false;
        if (!nodes_structurally_equal(sc, sc.var_roots[op0.a], tnode)) return false;
        try self.flush_tos();
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_nodes + @as(i32, depth - 1) * 2);
        try self.a.alu_ri32(.cmp, .rax, tnode);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.cmp, .rbx, off_ev_dirty, 0);
        const j_mat = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_ev_mat_pos);
        self.a.patch_rel32(j_mat, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r10, vm_off_ev_slots + @as(i32, depth - 1) * 2);
        try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        const src_off: i32 = @as(i32, sc.var_slot_start[op0.a]) * 4;
        try self.emit_copy_dwords_fixed(.r9, 0, .r12, src_off, tnd.slot_count);
        try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, off_ev_dirty, 1);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for ([_]u32{ j1, j2, j3 }) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.emit_tier_a_load_var_inline(op0, abs_pc);
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc + 1);
        self.a.patch_rel32(j_ok, self.a.pos());
        _ = rel;
        return true;
    }

    fn try_emit_fused_ev_write_const(
        self: *JitCompiler,
        c_vid: ValueId,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and self.schema != null);
        assert(c_vid != none and op1.a >= 1 and op1.a <= 4);
        const sc = self.schema.?;
        const depth = op1.a;
        const tnode = self.cur_ev_nodes[depth - 1];
        var lvids: [16]ValueId = undefined;
        const cnt = extract_const_leaves(sc, self.pool, tnode, c_vid, &lvids) orelse return false;
        try self.flush_tos();
        var misses: [4 + 16]u32 = undefined;
        var n_miss: usize = 0;
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        misses[n_miss] = try self.a.jcc_rel32(.e);
        n_miss += 1;
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        misses[n_miss] = try self.a.jcc_rel32(.ne);
        n_miss += 1;
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_nodes + @as(i32, depth - 1) * 2);
        try self.a.alu_ri32(.cmp, .rax, tnode);
        misses[n_miss] = try self.a.jcc_rel32(.ne);
        n_miss += 1;
        try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
        try self.a.mov_rm32(.rcx, .rbx, off_p2l_len);
        var max_v: u32 = 0;
        for (lvids[0..cnt]) |lv| max_v = @max(max_v, lv);
        try self.a.alu_ri32(.cmp, .rcx, @bitCast(max_v));
        misses[n_miss] = try self.a.jcc_rel32(.be);
        n_miss += 1;
        for (lvids[0..cnt]) |lv| {
            try self.a.alu_mi32(.cmp, .r8, @as(i32, @intCast(lv)) * 4, -1);
            misses[n_miss] = try self.a.jcc_rel32(.e);
            n_miss += 1;
        }
        try self.a.alu_mi32(.cmp, .rbx, off_ev_dirty, 0);
        const j_mat = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_ev_mat_pos);
        self.a.patch_rel32(j_mat, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r10, vm_off_ev_slots + @as(i32, depth - 1) * 2);
        try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
        for (lvids[0..cnt], 0..) |lv, k| {
            try self.a.mov_rm32(.rax, .r8, @as(i32, @intCast(lv)) * 4);
            try self.a.mov_mr32(.r9, @as(i32, @intCast(k)) * 4, .rax);
        }
        try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, off_ev_dirty, 1);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for (misses[0..n_miss]) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.a.mov_ri32(.rax, c_vid);
        try self.emit_stack_push_eax();
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        self.a.patch_rel32(j_ok, self.a.pos());
        _ = rel;
        return true;
    }

    fn try_emit_fused_assign_const_packed(
        self: *JitCompiler,
        c_vid: ValueId,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and self.schema != null);
        assert(c_vid != none);
        const sc = self.schema.?;
        if (vi >= sc.n_vars or vi >= 64) return false;
        var lvids: [16]ValueId = undefined;
        const cnt = extract_const_leaves(sc, self.pool, sc.var_roots[vi], c_vid, &lvids) orelse
            return false;
        try self.flush_tos();
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        var misses: [1 + 32]u32 = undefined;
        var n_miss: usize = 0;
        try self.a.mov_ri64(.r10, bit);
        try self.a.test_mr64(.rbx, off_nmask, .r10);
        misses[n_miss] = try self.a.jcc_rel32(.ne);
        n_miss += 1;
        try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
        try self.a.mov_rm32(.rcx, .rbx, off_p2l_len);
        var max_v: u32 = 0;
        for (lvids[0..cnt]) |lv| max_v = @max(max_v, lv);
        try self.a.alu_ri32(.cmp, .rcx, @bitCast(max_v));
        misses[n_miss] = try self.a.jcc_rel32(.be);
        n_miss += 1;
        // Verify all leaves are in p2l before mutating nxt_packed!
        for (lvids[0..cnt]) |lv| {
            try self.a.alu_mi32(.cmp, .r8, @as(i32, @intCast(lv)) * 4, -1);
            misses[n_miss] = try self.a.jcc_rel32(.e);
            n_miss += 1;
        }
        try self.emit_ensure_nxt_copied();
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        try self.a.mov_rm64(.r9, .rbx, off_nxtp);
        try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
        for (lvids[0..cnt], 0..) |lv, k| {
            try self.a.mov_rm32(.rax, .r8, @as(i32, @intCast(lv)) * 4);
            try self.a.mov_mr32(.r9, start_b + @as(i32, @intCast(k)) * 4, .rax);
        }
        try self.a.mov_ri64(.r10, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for (misses[0..n_miss]) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.a.mov_ri32(.rax, c_vid);
        try self.emit_stack_push_eax();
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        self.a.patch_rel32(j_ok, self.a.pos());
        _ = rel;
        return true;
    }

    fn try_emit_fused_ev_const_step(
        self: *JitCompiler,
        key_vid: ValueId,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and inst.c >= 1 and inst.c < 4);
        assert(self.schema != null and self.cur_ev_nodes[inst.c - 1] != invalid_u16);
        const sc = self.schema.?;
        const c = inst.c;
        const cni = self.cur_ev_nodes[c - 1];
        const cnd = sc.nodes[cni];
        if (cnd.kind == .leaf or cnd.kind == .bitset_set) return false;
        const di = sc.lookup_key(cni, self.pool, key_vid) orelse return false;
        const step = sc.child_at(cni, di);
        const gnd = sc.nodes[step.child_node];
        if (inst.flags == 1 and gnd.kind != .leaf) return false;
        try self.flush_tos();
        const prev_off: i32 = @as(i32, c - 1) * 2;
        const cur_off: i32 = @as(i32, c) * 2;
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_nodes + prev_off);
        try self.a.alu_ri32(.cmp, .rax, cni);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rdx, .r10, vm_off_ev_slots + prev_off);
        if (step.rel_slot != 0) try self.a.alu_ri32(.add, .rdx, step.rel_slot);
        self.cur_ev_nodes[c] = step.child_node;
        for (c + 1..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
        try self.a.mov_mi16(.r10, vm_off_ev_nodes + cur_off, step.child_node);
        try self.a.mov_mr16(.r10, vm_off_ev_slots + cur_off, .rdx);
        try self.a.mov_mi32(.rbx, off_ev_leaf, @intFromBool(gnd.kind == .leaf));
        if (inst.flags == 1) {
            try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
            try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, 0);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rax);
        }
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        self.a.patch_rel32(j1, slow_pos);
        self.a.patch_rel32(j2, slow_pos);
        self.a.patch_rel32(j3, slow_pos);
        try self.a.mov_ri32(.rax, key_vid);
        try self.emit_stack_push_eax();
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        self.a.patch_rel32(j_ok, self.a.pos());
        return true;
    }

    const EqCheckJumps = struct {
        j_eq1: u32,
        j_eq2: u32,
        j_ne1: u32,
        j_ne2: u32,
        slow: [6]u32,
    };

    fn emit_eq_core_checks(self: *JitCompiler) error{OutOfMemory}!EqCheckJumps {
        assert(entry_off_tag >= 0 and small_int_base == 9);
        assert(self.code.len > 0);
        try self.tos_load_2(.rax, .rcx);
        try self.a.alu_rr32(.cmp, .rax, .rcx);
        const j_eq1 = try self.a.jcc_rel32(.e);
        try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j_nsi = try self.a.jcc_rel32(.ae);
        try self.a.lea32(.rsi, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rsi, @intCast(small_int_count));
        const j_ne1 = try self.a.jcc_rel32(.b);

        self.a.patch_rel32(j_nsi, self.a.pos());
        try self.a.mov_rr32(.rdx, .rax);
        try self.a.alu_rr32(.or_op, .rdx, .rcx);
        const j_s1 = try self.a.jcc_rel32(.s);
        try self.a.alu_ri32(.cmp, .rdx, 1);
        const j_ne2 = try self.a.jcc_rel32(.be);
        try self.a.lea64_sib(.r8, .rax, .rax, 1, 0);
        try self.a.lea64_sib(.r9, .rcx, .rcx, 1, 0);
        try self.a.mov_rm8_zx_sib(.rdx, .rbp, .r8, 3, entry_off_tag);
        try self.a.mov_rm8_zx_sib(.rsi, .rbp, .r9, 3, entry_off_tag);
        try self.a.alu_rr32(.cmp, .rdx, .rsi);
        const j_diff = try self.a.jcc_rel32(.ne);
        try self.a.alu_ri32(.cmp, .rdx, tag_str_v);
        const j_str = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_model_v);
        const j_s3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32_sib(.rdi, .rbp, .r8, 3, entry_off_b);
        try self.a.mov_rm32_sib(.rsi, .rbp, .r9, 3, entry_off_b);
        try self.a.alu_rr32(.cmp, .rdi, .rsi);
        const j_s4 = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(j_str, self.a.pos());
        try self.a.mov_rm32_sib(.rdi, .rbp, .r8, 3, entry_off_a);
        try self.a.mov_rm32_sib(.rsi, .rbp, .r9, 3, entry_off_a);
        try self.a.alu_rr32(.cmp, .rdi, .rsi);
        const j_eq2 = try self.a.jcc_rel32(.e);
        const j_ne3 = try self.a.jmp_rel32();
        self.a.patch_rel32(j_diff, self.a.pos());
        try self.a.alu_ri32(.cmp, .rdx, tag_model_v);
        const j_chk_b = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32_sib(.rdi, .rbp, .r8, 3, entry_off_b);
        try self.a.test_rr32(.rdi, .rdi);
        const j_s2a = try self.a.jcc_rel32(.ne);
        const j_ne4 = try self.a.jmp_rel32();
        self.a.patch_rel32(j_chk_b, self.a.pos());
        try self.a.alu_ri32(.cmp, .rsi, tag_model_v);
        const j_s2b = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32_sib(.rdi, .rbp, .r9, 3, entry_off_b);
        try self.a.test_rr32(.rdi, .rdi);
        const j_s2c = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(j_ne3, self.a.pos());
        self.a.patch_rel32(j_ne4, self.a.pos());
        return .{
            .j_eq1 = j_eq1,
            .j_eq2 = j_eq2,
            .j_ne1 = j_ne1,
            .j_ne2 = j_ne2,
            .slow = .{ j_s1, j_s2a, j_s2b, j_s2c, j_s3, j_s4 },
        };
    }

    fn emit_fused_eq_br(
        self: *JitCompiler,
        is_eq: bool,
        br: Inst,
        eq_abs: u32,
        eq_rel: u32,
    ) error{OutOfMemory}!void {
        assert(eq_abs + 1 < self.code.len and eq_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        const take_on_eq = (is_eq and br.op == .jmp_true) or (!is_eq and br.op != .jmp_true);
        const j = try self.emit_eq_core_checks();

        const ne_pos = self.a.pos();
        self.a.patch_rel32(j.j_ne1, ne_pos);
        self.a.patch_rel32(j.j_ne2, ne_pos);
        if (tos_in < 2) try self.a.alu_ri64(.sub, .r13, @as(i32, 2 - tos_in) * 4);
        const ne_after = self.a.pos();
        if (!take_on_eq) try self.emit_branch_outcome(br, !is_eq, eq_abs + 1, eq_rel + 1);
        const j_done = try self.a.jmp_rel32();

        const eq_pos = self.a.pos();
        self.a.patch_rel32(j.j_eq1, eq_pos);
        self.a.patch_rel32(j.j_eq2, eq_pos);
        if (tos_in < 2) try self.a.alu_ri64(.sub, .r13, @as(i32, 2 - tos_in) * 4);
        const eq_after = self.a.pos();
        if (take_on_eq) try self.emit_branch_outcome(br, is_eq, eq_abs + 1, eq_rel + 1);

        self.a.patch_rel32(j_done, self.a.pos());
        self.tos_depth = 0;
        for (j.slow) |jp| {
            try self.push_cold(.{
                .kind = .fused_eq_slow,
                .patch_pos = jp,
                .abs_pc = eq_abs,
                .rel_pc = eq_rel,
                .resume_pos = eq_after,
                .aux2 = ne_after,
                .tos_in = tos_in,
            });
        }
    }

    // ---------------------------------------------------------------- instruction dispatch

    fn emit_inst(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .emit_action,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .choice_powerset_init,
            .fallback_ast,
            .ret_val,
            .ret_bool,
            => {
                self.cur_ev = invalid_u16;
                self.cur_ev_child = invalid_u16;
                self.cur_ev_nodes = .{invalid_u16} ** 4;
            },
            else => {},
        }
        switch (inst.op) {
            .load_const,
            .load_packed_const,
            .load_local,
            .store_local,
            .clear_locals,
            .pop,
            .dup,
            .jmp_if_cached,
            => return self.emit_stack_op(inst, abs_pc, rel),
            .load_cur_slot,
            .load_cur_var,
            .load_nxt_var,
            .bit_test_slot,
            .eq_cur_bitset_const,
            .in_cur_bitset,
            .load_schema_dom_idx1,
            .load_cur_var_idx1,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2,
            .load_cur_var_idx2_field,
            .load_cur_var_field,
            .check_packed_type,
            .check_packed_type_idx1,
            => return self.emit_var_load_op(inst, abs_pc, rel),
            .load_def_cache => return self.emit_tier_a_load_var_inline(inst, abs_pc),
            .check_cur_fcn => return self.emit_check_cur_fcn(inst, abs_pc),
            .add, .sub, .mul, .neg, .lt, .le, .gt, .ge => {
                return self.emit_arith_op(inst, abs_pc, rel);
            },
            .div_floor, .mod_op, .pow_op, .dot_dot => {
                return self.emit_tier_a_arith_direct(inst.op, abs_pc);
            },
            .eq, .ne, .eqv => return self.emit_eq_op(inst, abs_pc, rel),
            .not_op,
            .to_bool,
            .jmp,
            .jmp_false,
            .jmp_true,
            .jmp_false_keep,
            .jmp_true_keep,
            .imp_check,
            .guard_check,
            .ret_val,
            .ret_bool,
            .case_fail,
            .fallback_ast,
            => return self.emit_bool_ctrl_op(inst, abs_pc, rel),
            else => return self.emit_inst_rest(inst, abs_pc, rel),
        }
    }

    fn emit_check_cur_fcn(self: *JitCompiler, inst: Inst, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.op == .check_cur_fcn);
        assert(self.code.len > 0);
        if (self.schema) |sc| {
            if (inst.a < sc.n_vars) {
                const k = sc.nodes[sc.var_roots[inst.a]].kind;
                if (k == .fixed_fcn or k == .fixed_tuple or k == .fixed_record) return;
            }
        }
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }

    fn emit_inst_set_ops(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.code[abs_pc].op == inst.op);
        switch (inst.op) {
            .set_cup, .set_diff => if (inst.flags <= 1) {
                return self.emit_set_cup_diff_cached(inst, abs_pc);
            } else {
                return self.emit_tier_a_u32_stack(
                    @intFromPtr(&rt.jit_op_binary_stdlib),
                    @as(u32, @intFromEnum(inst.op)) | (@as(u32, inst.flags) << 8),
                    abs_pc,
                );
            },
            .set_cap, .seq_cat, .fcn_single, .fcn_combine, .fcn_set => {
                return self.emit_tier_a_u32_stack(
                    @intFromPtr(&rt.jit_op_binary_stdlib),
                    @as(u32, @intFromEnum(inst.op)) | (@as(u32, inst.flags) << 8),
                    abs_pc,
                );
            },
            .powerset, .big_union, .domain => {
                return self.emit_tier_a_u32_stack(
                    @intFromPtr(&rt.jit_op_unary_val),
                    @intFromEnum(inst.op),
                    abs_pc,
                );
            },
            else => unreachable,
        }
    }

    fn emit_inst_rest(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        assert(self.code[abs_pc].op == inst.op);
        const misc_fn = @intFromPtr(&rt.jit_op_stack_misc);
        assert(misc_fn != 0);
        switch (inst.op) {
            .eq_cur_nxt_var, .eq_nxt_var_except1, .eq_fcn_except1 => {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            },
            .field_access => return self.emit_field_access(inst, abs_pc, rel),
            .fcn_apply => return self.emit_fcn_apply(inst, abs_pc, rel),
            .in_set, .not_in_set => return self.emit_membership(inst, abs_pc, rel),
            .in_domain => return self.emit_tier_a_u32_stack(
                @intFromPtr(&rt.jit_op_in_domain),
                @intFromBool(inst.flags == 0),
                abs_pc,
            ),
            .set_cup,
            .set_diff,
            .set_cap,
            .seq_cat,
            .fcn_single,
            .fcn_combine,
            .fcn_set,
            .powerset,
            .big_union,
            .domain,
            => return self.emit_inst_set_ops(inst, abs_pc),
            .call_builtin => return self.emit_builtin_op(inst, abs_pc, rel),
            .check_in_set => return self.emit_check_in_set(inst, abs_pc, rel),
            .check_set => if (inst.flags == 3)
                return self.emit_tier_a_inst_stack(misc_fn, inst, abs_pc)
            else
                return self.emit_check_set(inst, abs_pc, rel),
            .mk_tuple => if (inst.a == 2)
                return self.emit_mk_tuple2(abs_pc)
            else
                return self.emit_tier_a_inst_stack(misc_fn, inst, abs_pc),
            .mk_record,
            .mk_rec_set,
            .mk_set,
            .cross,
            .subseteq,
            .set_enum_subseteq,
            .assert_true,
            => return self.emit_tier_a_inst_stack(misc_fn, inst, abs_pc),
            .build_begin, .build_push_filter, .build_push_val, .build_push_kv, .build_end => {
                return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_build), inst, abs_pc);
            },
            else => return self.emit_inst_tier_b(inst, abs_pc, rel),
        }
    }

    fn emit_inst_tier_b(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .except_var_begin,
            .except_var_slot,
            .except_var_step,
            .except_var_write,
            .except_var_end,
            => return self.emit_except_var_op(inst, abs_pc, rel),
            .except_step, .except_unwind => {
                return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
            },
            .unchanged_var,
            .unchanged_mask,
            .assign_nxt,
            .assign_nxt_set_add,
            .bitset_nxt_upd,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .emit_action,
            => return self.emit_action_op(inst, abs_pc, rel),
            .assign_nxt_in,
            .choice_powerset_init,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc),
            .quant_init,
            .quant_init_bitset,
            .iter_push_bitset,
            .quant_next,
            .iter_push,
            .iter_next,
            .choose_next,
            => return self.emit_loop_op(inst, abs_pc, rel),
            .choose_init => if ((inst.flags & 0x40) != 0)
                return self.emit_tier_a_inst_stack(
                    @intFromPtr(&rt.jit_op_stack_misc),
                    inst,
                    abs_pc,
                )
            else
                return self.emit_loop_op(inst, abs_pc, rel),
            .pair_quant_init,
            .pair_iter_push,
            => return self.emit_pair_loop_init(inst, abs_pc, rel),
            .seq_iter_push,
            .select_idx_next,
            .sort_begin,
            .sort_step,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc),
            .call_def => return self.emit_call_def(inst, abs_pc, rel),
            .eval_enabled => return self.emit_tier_a_eval_enabled(inst, abs_pc),
            .load_or_call_thunk => return self.emit_load_or_call_thunk(inst, abs_pc, rel),
            .ret_thunk => return self.emit_ret_thunk(),
            .ret_def => {
                return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
            },
            else => unreachable,
        }
    }

    // ---------------------------------------------------------------- Tier A / B callers

    fn emit_check_u64_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.shared_err_exit_pos > 0);
        assert(self.code.len > 0);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.mov_rr64(.rdx, .rax);
        try self.a.shift_ri64(.shr, .rdx, 32);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.push_cold(.{
            .kind = .err_ret,
            .patch_pos = j_err,
            .abs_pc = abs_pc,
            .rel_pc = abs_pc - self.unit_base,
        });
    }

    fn emit_mk_tuple2(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.shared_err_exit_pos > 0);
        try self.flush_tos();
        try self.a.mov_rm32(.rdx, .r13, -4);
        try self.a.mov_rm32(.rsi, .r13, -8);
        try self.a.alu_ri64(.sub, .r13, 8);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_mk_tuple2));
        try self.emit_check_u64_err(abs_pc);
        try self.tos_push_reg(.rax);
    }

    fn emit_tier_a_u32_stack(
        self: *JitCompiler,
        fn_addr: usize,
        arg_u32: u32,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(fn_addr != 0 and abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, arg_u32);
        try self.a.call_abs(fn_addr);
        try self.a.mov_rm64(.r13, .rbx, off_sp);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.test_rr32(.rax, .rax);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.push_cold(.{
            .kind = .err_ret,
            .patch_pos = j_err,
            .abs_pc = abs_pc,
            .rel_pc = abs_pc - self.unit_base,
        });
    }

    fn emit_tier_a_inst_stack(
        self: *JitCompiler,
        fn_addr: usize,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(fn_addr != 0 and abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri64(.rsi, @bitCast(inst));
        try self.a.call_abs(fn_addr);
        try self.a.mov_rm64(.r13, .rbx, off_sp);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.test_rr32(.rax, .rax);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.push_cold(.{
            .kind = .err_ret,
            .patch_pos = j_err,
            .abs_pc = abs_pc,
            .rel_pc = abs_pc - self.unit_base,
        });
    }

    fn emit_tier_a_eval_enabled(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri64(.rsi, @bitCast(inst));
        try self.a.mov_ri32(.rdx, abs_pc);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_eval_enabled));
        try self.a.mov_rm64(.r13, .rbx, off_sp);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.mov_rm64(.r15, .rbx, off_gleaf);
        try self.a.test_rr32(.rax, .rax);
        const j_err = try self.a.jcc_rel32(.ne);
        try self.push_cold(.{
            .kind = .err_ret,
            .patch_pos = j_err,
            .abs_pc = abs_pc,
            .rel_pc = abs_pc - self.unit_base,
        });
    }

    fn emit_tier_a_load_var_inline(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_load_var), inst, abs_pc);
    }

    fn emit_tier_a_arith_direct(self: *JitCompiler, op: Op, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, @intFromEnum(op));
        try self.a.mov_rm32(.rdx, .r13, -8);
        try self.a.mov_rm32(.rcx, .r13, -4);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
        try self.emit_check_u64_err(abs_pc);
        try self.a.mov_mr32(.r13, -8, .rax);
        try self.a.alu_ri64(.sub, .r13, 4);
    }

    fn emit_tier_b_direct(self: *JitCompiler, fn_addr: usize, abs_pc: u32) error{OutOfMemory}!void {
        assert(fn_addr != 0 and abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, abs_pc);
        try self.a.call_abs(fn_addr);
        try self.emit_load_pinned();
        try self.a.test_rr64(.rax, .rax);
        const j_ex = try self.a.jcc_rel32(.e);
        self.a.patch_rel32(j_ex, self.exit_epilogue_pos);
        try self.a.jmp_r(.rax);
    }

    // ---------------------------------------------------------------- stack & local ops

    fn emit_stack_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .load_const => try self.tos_push_imm(self.model.consts[inst.a]),
            .load_packed_const => {
                const pc = self.pcode orelse {
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                };
                try self.tos_push_imm(pc.extra_consts[inst.a]);
            },
            .load_local => {
                try self.flush_to_max(1);
                const dst: x64.Reg = if (self.tos_depth == 0) .r10 else .r11;
                try self.a.mov_rm32(dst, .r14, @as(i32, inst.a) * 4);
                self.tos_depth += 1;
            },
            .store_local => {
                const off = @as(i32, inst.a) * 4;
                if (self.tos_depth == 0) {
                    try self.a.alu_ri64(.sub, .r13, 4);
                    try self.a.mov_rm32(.rax, .r13, 0);
                    try self.a.mov_mr32(.r14, off, .rax);
                } else {
                    const src: x64.Reg = if (self.tos_depth == 2) .r11 else .r10;
                    try self.a.mov_mr32(.r14, off, src);
                    self.tos_depth -= 1;
                }
            },
            .clear_locals => {
                var k: u16 = 0;
                while (k < inst.b) : (k += 1) {
                    try self.a.mov_mi32(.r14, @as(i32, inst.a + k) * 4, none);
                }
            },
            .pop => try self.tos_pop_1_commit(),
            .dup => {
                try self.tos_load_1(.rax);
                try self.tos_push_reg(.rax);
            },
            .jmp_if_cached => {
                try self.flush_tos();
                if (inst.b >= self.unit_len) {
                    return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
                }
                try self.a.mov_rm32(.rax, .r14, @as(i32, inst.a) * 4);
                try self.a.alu_ri32(.cmp, .rax, -1);
                const j_miss = try self.a.jcc_rel32(.e);
                try self.emit_stack_push_eax();
                try self.emit_jump_to_rel(rel, inst.b);
                self.a.patch_rel32(j_miss, self.a.pos());
            },
            else => unreachable,
        }
    }

    // ---------------------------------------------------------------- var & packed slot loads

    fn emit_key_to_dom_perm(
        self: *JitCompiler,
        schema: *const PackedSchema,
        node_idx: u16,
        key_reg: x64.Reg,
        out_reg: x64.Reg,
        miss_kind: ColdKind,
        abs_pc: u32,
        rel: u32,
        resume_pos: u32,
    ) error{OutOfMemory}!bool {
        assert(key_reg != out_reg and self.code.len > 0);
        assert(abs_pc < self.code.len and node_idx < schema.nodes.len);
        const nd = schema.nodes[node_idx];
        if (nd.len == 0) return false;
        const keys = schema.dom_keys[nd.key_start..][0..nd.len];
        var j_miss: u32 = 0;
        if (nd.len <= 8) {
            try self.a.mov_ri32(out_reg, 0xFFFF_FFFF);
            for (keys, 0..) |kv, idx| {
                try self.a.alu_ri32(.cmp, key_reg, @bitCast(kv));
                try self.a.mov_ri32(.rdi, @intCast(idx));
                try self.a.cmovcc32(.e, out_reg, .rdi);
            }
            try self.a.test_rr32(out_reg, out_reg);
            j_miss = try self.a.jcc_rel32(.s);
        } else {
            try self.a.mov_ri64(.rdi, @intFromPtr(keys.ptr));
            try self.a.alu_rr32(.xor_op, out_reg, out_reg);
            const lp = self.a.pos();
            try self.a.alu_rm32_sib(.cmp, key_reg, .rdi, out_reg, 2, 0);
            const j_hit = try self.a.jcc_rel32(.e);
            try self.a.alu_ri32(.add, out_reg, 1);
            try self.a.alu_ri32(.cmp, out_reg, @intCast(nd.len));
            self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
            j_miss = try self.a.jmp_rel32();
            self.a.patch_rel32(j_hit, self.a.pos());
        }
        try self.push_cold(.{
            .kind = miss_kind,
            .patch_pos = j_miss,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = resume_pos,
            .aux = @bitCast(self.code[abs_pc]),
        });
        return true;
    }

    fn emit_key_to_dom_idx(
        self: *JitCompiler,
        schema: *const PackedSchema,
        node_idx: u16,
        key_reg: x64.Reg,
        out_reg: x64.Reg,
        miss_kind: ColdKind,
        abs_pc: u32,
        rel: u32,
        resume_pos: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < schema.nodes.len and key_reg != out_reg);
        assert(self.code.len > 0);
        const nd = schema.nodes[node_idx];
        switch (nd.dom_kind) {
            .int_range, .tuple_idx => {
                if (nd.int_lo < value.small_int_min) return false;
                if (nd.int_lo + @as(i64, nd.len) - 1 > value.small_int_max) return false;
                const lo_id: i32 = @intCast(@as(i64, small_int_zero) + nd.int_lo);
                try self.a.lea32(out_reg, key_reg, -lo_id);
                try self.a.alu_ri32(.cmp, out_reg, @intCast(nd.len));
                const j = try self.a.jcc_rel32(.ae);
                try self.push_cold(.{
                    .kind = miss_kind,
                    .patch_pos = j,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = resume_pos,
                    .aux = @bitCast(self.code[abs_pc]),
                });
                return true;
            },
            .perm_keys => return self.emit_key_to_dom_perm(
                schema,
                node_idx,
                key_reg,
                out_reg,
                miss_kind,
                abs_pc,
                rel,
                resume_pos,
            ),
            else => return false,
        }
    }

    fn emit_var_load_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .load_cur_slot => {
                if (self.schema == null) return self.emit_tier_a_load_var_inline(inst, abs_pc);
                try self.flush_to_max(1);
                try self.a.mov_rm32(.rax, .r12, @as(i32, inst.a) * 4);
                try self.emit_leaf_resolve_eax(abs_pc, rel);
                try self.tos_push_reg(.rax);
            },
            .load_cur_var => {
                if (self.schema) |sc| {
                    if (sc.nodes[sc.var_roots[inst.a]].kind != .leaf) {
                        return self.emit_tier_a_load_var_inline(inst, abs_pc);
                    }
                    try self.flush_to_max(1);
                    try self.a.mov_rm32(.rax, .r12, @as(i32, sc.var_slot_start[inst.a]) * 4);
                    try self.emit_leaf_resolve_eax(abs_pc, rel);
                    try self.tos_push_reg(.rax);
                    return;
                }
                try self.flush_to_max(1);
                const dst: x64.Reg = if (self.tos_depth == 0) .r10 else .r11;
                try self.a.mov_rm32(dst, .r12, @as(i32, inst.a) * 4);
                self.tos_depth += 1;
            },
            .bit_test_slot => {
                if (self.schema == null) return self.emit_tier_a_load_var_inline(inst, abs_pc);
                if (inst.b == invalid_u16) {
                    try self.tos_push_imm(@intFromBool(inst.flags != 0));
                    return;
                }
                try self.flush_to_max(1);
                try self.a.mov_rm32(.rax, .r12, @as(i32, inst.a) * 4);
                try self.a.shift_ri32(.shr, .rax, @intCast(inst.b));
                try self.a.alu_ri32(.and_op, .rax, 1);
                if (inst.flags != 0) try self.a.alu_ri32(.xor_op, .rax, 1);
                try self.tos_push_reg(.rax);
            },
            .eq_cur_bitset_const => try self.emit_eq_cur_bitset_const(inst, abs_pc),
            .load_nxt_var => try self.emit_load_nxt_var(inst, abs_pc, rel),
            .in_cur_bitset => try self.emit_in_cur_bitset(inst, abs_pc, rel),
            .load_schema_dom_idx1 => try self.emit_load_schema_dom_idx1(inst, abs_pc, rel),
            .load_cur_var_idx1 => try self.emit_load_idx1(inst, abs_pc, rel),
            .load_cur_var_idx1_field => try self.emit_load_idx1_field(inst, abs_pc, rel),
            .load_cur_var_idx2 => try self.emit_load_idx2(inst, abs_pc, rel),
            .load_cur_var_idx2_field => try self.emit_load_idx2_field(inst, abs_pc, rel),
            .load_cur_var_field => try self.emit_load_var_field(inst, abs_pc, rel),
            .check_packed_type => try self.emit_check_packed_type(inst, abs_pc, rel),
            .check_packed_type_idx1 => try self.emit_check_packed_type_idx1(inst, abs_pc, rel),
            else => unreachable,
        }
    }

    fn push_load_colds(
        self: *JitCompiler,
        patches: []const u32,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        res_pos: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        for (patches) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_load_var,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
            });
        }
    }

    fn emit_load_base_reg(
        self: *JitCompiler,
        vi: u16,
        is_nxt: bool,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!x64.Reg {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (!is_nxt) return .r12;
        assert(self.tos_depth == 0);
        try self.a.mov_rm64(.r10, .rbx, off_nxts);
        try self.a.test_rr64(.r10, .r10);
        const j_have = try self.a.jcc_rel32(.ne);
        if (self.schema != null) {
            const bit: u64 = @as(u64, 1) << @intCast(vi);
            try self.a.mov_ri64(.r11, bit);
            try self.a.test_mr64(.rbx, off_nmask, .r11);
            const j1 = try self.a.jcc_rel32(.e);
            try self.a.alu_mi32(.cmp, .rbx, off_ncopied, 0);
            const j2 = try self.a.jcc_rel32(.e);
            try self.a.mov_rm64(.r10, .rbx, off_nxtp);
            try self.push_load_colds(&.{ j1, j2 }, inst, abs_pc, rel, 0);
        } else {
            try self.a.mov_rm64(.r10, .rbx, off_nxtb);
        }
        self.a.patch_rel32(j_have, self.a.pos());
        return .r10;
    }

    fn emit_load_nxt_var(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        try self.flush_tos();
        if (self.schema) |sc| {
            if (inst.a >= sc.n_vars or inst.a >= 64 or
                sc.nodes[sc.var_roots[inst.a]].kind != .leaf)
            {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, true, inst, abs_pc, rel);
            try self.a.mov_rm32(.rax, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.emit_stack_push_eax();
            self.patch_last_cold_resume(saved_c, self.a.pos());
            return;
        }
        if (inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, true, inst, abs_pc, rel);
        try self.a.mov_rm32(.rax, base, @as(i32, inst.a) * 4);
        try self.a.alu_ri32(.cmp, .rax, -1);
        const j_none = try self.a.jcc_rel32(.e);
        try self.emit_stack_push_eax();
        try self.push_load_colds(&.{j_none}, inst, abs_pc, rel, self.a.pos());
        self.patch_last_cold_resume(saved_c, self.a.pos());
    }

    fn emit_eq_cur_bitset_const(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len);
        assert(self.code.len > 0);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pcode = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.b == invalid_u16) {
            try self.tos_push_imm(@intFromBool(inst.flags != 0));
            return;
        }
        const start: usize = sc.var_slot_start[inst.a];
        const cnt: usize = sc.var_slot_count[inst.a];
        if (cnt == 0 or cnt > 8) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        try self.flush_to_max(1);
        try self.a.mov_rm32(.rax, .r12, @as(i32, @intCast(start)) * 4);
        const w0 = pcode.bitset_masks[inst.b];
        if (w0 != 0) try self.a.alu_ri32(.xor_op, .rax, @bitCast(w0));
        for (1..cnt) |k| {
            try self.a.mov_rm32(.rdx, .r12, @as(i32, @intCast(start + k)) * 4);
            const wk = pcode.bitset_masks[inst.b + k];
            if (wk != 0) try self.a.alu_ri32(.xor_op, .rdx, @bitCast(wk));
            try self.a.alu_rr32(.or_op, .rax, .rdx);
        }
        try self.a.alu_ri32(.cmp, .rax, 0);
        try self.a.setcc(if (inst.flags != 0) .ne else .e, .rax);
        try self.a.movzx_r32_r8(.rax, .rax);
        try self.tos_push_reg(.rax);
    }

    fn emit_in_cur_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.a >= sc.n_vars or inst.a >= 64) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const univ = sc.bitset_univ_of_var(inst.a) orelse {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        };
        if (univ.perm_to_bit.len == 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const is_nxt = (inst.flags & 2) != 0;
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_1(.rax);
        try self.a.test_rr32(.rax, .rax);
        const j1 = try self.a.jcc_rel32(.s);
        try self.a.alu_ri32(.cmp, .rax, @intCast(univ.perm_to_bit.len));
        const j2 = try self.a.jcc_rel32(.ae);
        try self.a.mov_ri64(.r8, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.mov_rm16_zx_sib(.rcx, .r8, .rax, 1, 0);
        try self.a.alu_ri32(.cmp, .rcx, packed_row.BitsetUniv.bit_none);
        const j3 = try self.a.jcc_rel32(.e);
        try self.a.mov_rr32(.rdx, .rcx);
        try self.a.shift_ri32(.shr, .rdx, 5);
        const start_b: i32 = @as(i32, sc.var_slot_start[inst.a]) * 4;
        try self.a.mov_rm32_sib(.rax, base, .rdx, 2, start_b);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.shr_cl32(.rax);
        try self.a.alu_ri32(.and_op, .rax, 1);
        if ((inst.flags & 1) != 0) try self.a.alu_ri32(.xor_op, .rax, 1);
        try self.tos_replace_1(.rax);
        try self.push_load_colds(&.{ j1, j2, j3 }, inst, abs_pc, rel, self.a.pos());
        self.patch_last_cold_resume(saved_c, self.a.pos());
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_schema_dom_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.a >= sc.n_vars or inst.b >= pc.extra_consts.len) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.rax);
        if (!try self.emit_key_to_dom_idx(
            sc,
            sc.var_roots[inst.a],
            .rax,
            .rdx,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        try self.tos_replace_1_imm(pc.extra_consts[inst.b]);
        self.patch_last_cold_resume(saved_c, self.a.pos());
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn patch_last_cold_resume(self: *JitCompiler, start_idx: usize, resume_pos: u32) void {
        assert(start_idx <= self.colds.items.len and resume_pos > 0);
        assert(self.code.len > 0);
        for (self.colds.items[start_idx..]) |*cs| {
            if (cs.kind == .tier_a_load_var and cs.resume_pos == 0) cs.resume_pos = resume_pos;
        }
    }

    fn patch_last_cold_tos(
        self: *JitCompiler,
        start_idx: usize,
        tos_in: u8,
        tos_out: u8,
    ) void {
        assert(start_idx <= self.colds.items.len and tos_in <= 2 and tos_out <= 2);
        assert(self.code.len > 0);
        for (self.colds.items[start_idx..]) |*cs| {
            if (cs.kind == .tier_a_load_var) {
                cs.tos_in = tos_in;
                cs.tos_out = tos_out;
            }
        }
    }

    /// Resolves any `eax` ValueId (perm, shared_curr, or scratch) to `r8 = &entry`, `r9 = ids`.
    /// Clobbers rax (on scratch), rdx, r8, r9, flags; preserves rcx, rsi, rdi, r10..r15.
    fn emit_resolve_entry_r8_ids_r9(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.shared_resolve_scratch_pos > 0);
        assert(self.a.pos() > 0);
        try self.a.test_rr32(.rax, .rax);
        const j_perm = try self.a.jcc_rel32(.ns);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_resolve_scratch_pos);
        const j_done = try self.a.jmp_rel32();
        self.a.patch_rel32(j_perm, self.a.pos());
        try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
        try self.a.lea64_sib(.r8, .rbp, .rdx, 3, 0);
        try self.a.mov_rm64(.r9, .rbx, off_pids);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    fn emit_inline_rec_field_eax(
        self: *JitCompiler,
        fname: u32,
        misses: *[4]u32,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_record);
        misses[0] = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .r8, entry_off_n);
        try self.a.test_rr32(.rcx, .rcx);
        misses[1] = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        try self.a.alu_ri32(.cmp, .rcx, 8);
        const j_bs = try self.a.jcc_rel32(.a);
        try self.a.alu_rr32(.xor_op, .rsi, .rsi);
        const lp = self.a.pos();
        try self.a.cmp_mi32_sib(.r9, .rsi, 2, 0, @bitCast(fname));
        const j_hit1 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.alu_rr32(.cmp, .rsi, .rcx);
        self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
        misses[2] = try self.a.jmp_rel32();
        self.a.patch_rel32(j_bs, self.a.pos());
        try self.a.alu_rr32(.xor_op, .rdx, .rdx);
        try self.a.mov_rr32(.rdi, .rcx);
        const blp = self.a.pos();
        try self.a.alu_rr32(.cmp, .rdx, .rdi);
        misses[3] = try self.a.jcc_rel32(.ae);
        try self.a.lea32_sib(.rsi, .rdx, .rdi, 0, 0);
        try self.a.shift_ri32(.shr, .rsi, 1);
        try self.a.cmp_mi32_sib(.r9, .rsi, 2, 0, @bitCast(fname));
        const j_hit2 = try self.a.jcc_rel32(.e);
        const j_hi = try self.a.jcc_rel32(.a);
        try self.a.lea32(.rdx, .rsi, 1);
        self.a.patch_rel32(try self.a.jmp_rel32(), blp);
        self.a.patch_rel32(j_hi, self.a.pos());
        try self.a.mov_rr32(.rdi, .rsi);
        self.a.patch_rel32(try self.a.jmp_rel32(), blp);
        const hit_pos = self.a.pos();
        self.a.patch_rel32(j_hit1, hit_pos);
        self.a.patch_rel32(j_hit2, hit_pos);
        try self.a.alu_rr32(.add, .rsi, .rcx);
        try self.a.mov_rm32_sib(.rax, .r9, .rsi, 2, 0);
    }

    fn emit_inline_apply1_eax_ecx(
        self: *JitCompiler,
        misses: *[5]u32,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        // Input: eax = f, ecx = arg. Output: eax = result.
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_tuple);
        const j_not_tup = try self.a.jcc_rel32(.ne);
        try self.a.lea32(.rsi, .rcx, -@as(i32, small_int_zero + 1));
        try self.a.alu_rm32(.cmp, .rsi, .r8, entry_off_n);
        misses[0] = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.alu_rr32(.add, .rdx, .rsi);
        try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, 0);
        const j_done_tup = try self.a.jmp_rel32();

        self.a.patch_rel32(j_not_tup, self.a.pos());
        try self.a.alu_ri32(.cmp, .rdx, tag_fcn);
        misses[1] = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rdi, .r8, entry_off_n);
        try self.a.alu_ri32(.cmp, .rdi, 16);
        misses[2] = try self.a.jcc_rel32(.a);
        try self.a.test_rr32(.rdi, .rdi);
        misses[3] = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        try self.a.alu_rr32(.xor_op, .rsi, .rsi);
        const lp = self.a.pos();
        try self.a.alu_rm32_sib(.cmp, .rcx, .r9, .rsi, 2, 0);
        const j_hit = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.alu_rr32(.cmp, .rsi, .rdi);
        self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
        misses[4] = try self.a.jmp_rel32();
        self.a.patch_rel32(j_hit, self.a.pos());
        try self.a.alu_rr32(.add, .rsi, .rdi);
        try self.a.mov_rm32_sib(.rax, .r9, .rsi, 2, 0);
        self.a.patch_rel32(j_done_tup, self.a.pos());
    }

    fn emit_load_var_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.b < self.model.field_names.len);
        const fname = self.model.field_names[inst.b];
        const is_nxt = inst.flags != 0;
        if (is_nxt) try self.flush_tos() else try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        if (self.schema) |sc| {
            if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            const root = sc.var_roots[inst.a];
            const nd = sc.nodes[root];
            const saved_c = self.colds.items.len;
            if (nd.kind == .fixed_record) {
                const d = sc.lookup_field(root, fname) orelse {
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                };
                const step = sc.child_at(root, d);
                if (sc.nodes[step.child_node].kind != .leaf) {
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                }
                const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
                const off: i32 = (@as(i32, sc.var_slot_start[inst.a]) +
                    @as(i32, step.rel_slot)) * 4;
                try self.a.mov_rm32(.rax, base, off);
                try self.emit_leaf_resolve_eax(abs_pc, rel);
                try self.tos_push_reg(.rax);
                self.patch_last_cold_resume(saved_c, self.a.pos());
                self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
                return;
            }
            if (nd.kind != .leaf) return self.emit_tier_a_load_var_inline(inst, abs_pc);
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.mov_rm32(.rax, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            var misses: [4]u32 = undefined;
            try self.emit_inline_rec_field_eax(fname, &misses);
            try self.tos_push_reg(.rax);
            try self.push_load_colds(&misses, inst, abs_pc, rel, self.a.pos());
            self.patch_last_cold_resume(saved_c, self.a.pos());
            self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
            return;
        }
        if (is_nxt and inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.mov_rm32(.rax, base, @as(i32, inst.a) * 4);
        var j_none: ?u32 = null;
        if (is_nxt) {
            try self.a.alu_ri32(.cmp, .rax, -1);
            j_none = try self.a.jcc_rel32(.e);
        }
        var misses: [4]u32 = undefined;
        try self.emit_inline_rec_field_eax(fname, &misses);
        try self.tos_push_reg(.rax);
        const res_pos = self.a.pos();
        if (j_none) |jn| try self.push_load_colds(&.{jn}, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
        self.patch_last_cold_resume(saved_c, res_pos);
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx1_unpacked(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.schema == null);
        const is_nxt = inst.flags != 0;
        if (is_nxt and inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.mov_rm32(.rax, base, @as(i32, inst.a) * 4);
        var j_none: ?u32 = null;
        if (is_nxt) {
            try self.a.alu_ri32(.cmp, .rax, -1);
            j_none = try self.a.jcc_rel32(.e);
        }
        try self.tos_load_1(.rcx);
        var misses: [5]u32 = undefined;
        try self.emit_inline_apply1_eax_ecx(&misses);
        try self.tos_replace_1(.rax);
        const res_pos = self.a.pos();
        if (j_none) |jn| try self.push_load_colds(&.{jn}, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
        self.patch_last_cold_resume(saved_c, res_pos);
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_check_packed_type_slot(
        self: *JitCompiler,
        set_idx: u16,
        neg: bool,
        push_new: bool,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        // Input: eax = leaf_id from cur_slots.
        try self.a.test_rr32(.rax, .rax);
        const j1 = try self.a.jcc_rel32(.s);
        try self.a.mov_rm64(.r8, .rbx, off_tcache);
        try self.a.test_rr64(.r8, .r8);
        const j2 = try self.a.jcc_rel32(.e);
        const row_off: i32 = lrc_off_rows + @as(i32, set_idx) * lrc_row_size;
        try self.a.alu_rm64(.cmp, .rax, .r8, row_off + al_off_len);
        const j3 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm64(.r9, .r8, row_off + al_off_ptr);
        try self.a.mov_rm8_zx_sib(.rdx, .r9, .rax, 0, 0);
        try self.a.alu_ri32(.sub, .rdx, 1);
        try self.a.alu_ri32(.cmp, .rdx, 1);
        const j4 = try self.a.jcc_rel32(.a);
        if (neg) try self.a.alu_ri32(.xor_op, .rdx, 1);
        const tos_in = self.tos_depth;
        if (push_new) {
            try self.tos_push_reg(.rdx);
        } else {
            try self.tos_replace_1(.rdx);
        }
        const res_pos = self.a.pos();
        for ([_]u32{ j1, j2, j3, j4 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_load_var,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_check_packed_type(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        assert(inst.a < pc.type_checks.len);
        const tc = pc.type_checks[inst.a];
        if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const ts = pc.type_slots[tc.slot_start];
        try self.flush_to_max(1);
        const slot: i32 = (@as(i32, sc.var_slot_start[tc.var_idx]) + @as(i32, ts.rel_slot)) * 4;
        try self.a.mov_rm32(.rax, .r12, slot);
        try self.emit_check_packed_type_slot(ts.set_idx, inst.flags != 0, true, inst, abs_pc, rel);
    }

    fn emit_check_packed_type_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        assert(inst.a < pc.type_checks.len);
        const tc = pc.type_checks[inst.a];
        if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const root = sc.var_roots[tc.var_idx];
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.rax);
        if (!try self.emit_key_to_dom_idx(
            sc,
            root,
            .rax,
            .rdx,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (tc.child_stride != 1) try self.a.imul_rri32(.rdx, .rdx, @intCast(tc.child_stride));
        const ts = pc.type_slots[tc.slot_start];
        const off: i32 = (@as(i32, sc.var_slot_start[tc.var_idx]) + @as(i32, ts.rel_slot)) * 4;
        try self.a.mov_rm32_sib(.rax, .r12, .rdx, 2, off);
        try self.emit_check_packed_type_slot(ts.set_idx, inst.flags != 0, false, inst, abs_pc, rel);
        self.patch_last_cold_resume(saved_c, self.a.pos());
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse return self.emit_load_idx1_unpacked(inst, abs_pc, rel);
        const is_nxt = inst.flags != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        const start: i32 = @as(i32, sc.var_slot_start[inst.a]) * 4;
        if (nd.kind == .leaf) {
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.mov_rm32(.rax, base, start);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.tos_load_1(.rcx);
            var misses: [5]u32 = undefined;
            try self.emit_inline_apply1_eax_ecx(&misses);
            try self.tos_replace_1(.rax);
            const res_pos = self.a.pos();
            try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
            self.patch_last_cold_resume(saved_c, res_pos);
            self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
            return;
        }
        if (!nd.uniform or sc.nodes[nd.child_node].kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_1(.rax);
        if (!try self.emit_key_to_dom_idx(
            sc,
            root,
            .rax,
            .rdx,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        try self.a.mov_rm32_sib(.rax, base, .rdx, 2, start);
        try self.emit_leaf_resolve_eax(abs_pc, rel);
        try self.tos_replace_1(.rax);
        self.patch_last_cold_resume(saved_c, self.a.pos());
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx1_field_unpacked(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.schema == null);
        if (inst.flags != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        try self.a.mov_rm32(.rax, .r12, @as(i32, inst.a) * 4);
        try self.tos_load_1(.rcx);
        var m1: [5]u32 = undefined;
        try self.emit_inline_apply1_eax_ecx(&m1);
        var m2: [4]u32 = undefined;
        try self.emit_inline_rec_field_eax(self.model.field_names[inst.b], &m2);
        try self.tos_replace_1(.rax);
        const res_pos = self.a.pos();
        try self.push_load_colds(&m1, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx1_field_packed_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < sc.n_vars);
        const is_nxt = inst.flags != 0;
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const start: i32 = @as(i32, sc.var_slot_start[inst.a]) * 4;
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.mov_rm32(.rax, base, start);
        try self.emit_leaf_resolve_eax(abs_pc, rel);
        try self.tos_load_1(.rcx);
        var m1: [5]u32 = undefined;
        try self.emit_inline_apply1_eax_ecx(&m1);
        var m2: [4]u32 = undefined;
        try self.emit_inline_rec_field_eax(self.model.field_names[inst.b], &m2);
        try self.tos_replace_1(.rax);
        const res_pos = self.a.pos();
        try self.push_load_colds(&m1, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
        self.patch_last_cold_resume(saved_c, res_pos);
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx1_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse return self.emit_load_idx1_field_unpacked(inst, abs_pc, rel);
        const is_nxt = inst.flags != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        if (nd.kind == .leaf) return self.emit_load_idx1_field_packed_leaf(sc, inst, abs_pc, rel);
        if (!nd.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const cnd = sc.nodes[nd.child_node];
        var rel_slot: u16 = 0;
        if (cnd.kind == .fixed_record) {
            const d2 = sc.lookup_field(nd.child_node, self.model.field_names[inst.b]) orelse {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            };
            const s2 = sc.child_at(nd.child_node, d2);
            if (sc.nodes[s2.child_node].kind != .leaf) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            rel_slot = s2.rel_slot;
        } else if (cnd.kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_1(.rax);
        if (!try self.emit_key_to_dom_idx(
            sc,
            root,
            .rax,
            .rdx,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (cnd.slot_count != 1) try self.a.imul_rri32(.rdx, .rdx, @intCast(cnd.slot_count));
        const off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, rel_slot)) * 4;
        try self.a.mov_rm32_sib(.rax, base, .rdx, 2, off);
        try self.emit_leaf_resolve_eax(abs_pc, rel);
        var m2: [4]u32 = undefined;
        if (cnd.kind == .leaf) {
            try self.emit_inline_rec_field_eax(self.model.field_names[inst.b], &m2);
        }
        try self.tos_replace_1(.rax);
        const res_pos = self.a.pos();
        if (cnd.kind == .leaf) try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
        self.patch_last_cold_resume(saved_c, res_pos);
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_idx2_apply_tail(
        self: *JitCompiler,
        inst: Inst,
        with_field: bool,
        need_k1: bool,
        abs_pc: u32,
        rel: u32,
        saved_c: usize,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        if (need_k1) {
            try self.tos_load_at(.rcx, 1);
            var m1: [5]u32 = undefined;
            try self.emit_inline_apply1_eax_ecx(&m1);
            try self.push_load_colds(&m1, inst, abs_pc, rel, 0);
        }
        try self.tos_load_at(.rcx, 0);
        var m2: [5]u32 = undefined;
        try self.emit_inline_apply1_eax_ecx(&m2);
        try self.push_load_colds(&m2, inst, abs_pc, rel, 0);
        if (with_field) {
            var mf: [4]u32 = undefined;
            try self.emit_inline_rec_field_eax(self.model.field_names[inst.b], &mf);
            try self.push_load_colds(&mf, inst, abs_pc, rel, 0);
        }
        try self.tos_replace_2_with_1(.rax);
        self.patch_last_cold_resume(saved_c, self.a.pos());
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx2_unpacked(
        self: *JitCompiler,
        inst: Inst,
        with_field: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.schema == null);
        if ((inst.flags & ~@as(u8, 1)) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const is_nxt = (inst.flags & 1) != 0;
        if (is_nxt and inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.mov_rm32(.rax, base, @as(i32, inst.a) * 4);
        if (is_nxt) {
            try self.a.alu_ri32(.cmp, .rax, -1);
            try self.push_load_colds(&.{try self.a.jcc_rel32(.e)}, inst, abs_pc, rel, 0);
        }
        try self.emit_idx2_apply_tail(inst, with_field, true, abs_pc, rel, saved_c);
    }

    fn emit_load_idx2_mid_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        with_field: bool,
        is_nxt: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < sc.n_vars);
        if (is_nxt) try self.flush_tos();
        const root = sc.var_roots[inst.a];
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_at(.rax, 1);
        if (!try self.emit_key_to_dom_idx(
            sc,
            root,
            .rax,
            .rdx,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const start: i32 = @as(i32, sc.var_slot_start[inst.a]) * 4;
        try self.a.mov_rm32_sib(.rax, base, .rdx, 2, start);
        try self.emit_leaf_resolve_eax(abs_pc, rel);
        try self.emit_idx2_apply_tail(inst, with_field, false, abs_pc, rel, saved_c);
    }

    fn emit_load_idx2_packed_2d(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        is_nxt: bool,
        rel_slot: u16,
        tail_rec_field: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < sc.n_vars);
        const root = sc.var_roots[inst.a];
        const nd1 = sc.nodes[root];
        const nd2 = sc.nodes[nd1.child_node];
        const cnd = sc.nodes[nd2.child_node];
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_2(.rax, .rcx);
        const ok1 = try self.emit_key_to_dom_idx(
            sc,
            root,
            .rax,
            .rdx,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        );
        const ok2 = ok1 and try self.emit_key_to_dom_idx(
            sc,
            nd1.child_node,
            .rcx,
            .rsi,
            .tier_a_load_var,
            abs_pc,
            rel,
            0,
        );
        if (!ok2) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (nd2.slot_count != 1) try self.a.imul_rri32(.rdx, .rdx, @intCast(nd2.slot_count));
        if (cnd.slot_count != 1) try self.a.imul_rri32(.rsi, .rsi, @intCast(cnd.slot_count));
        try self.a.alu_rr32(.add, .rdx, .rsi);
        const off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, rel_slot)) * 4;
        try self.a.mov_rm32_sib(.rax, base, .rdx, 2, off);
        try self.emit_leaf_resolve_eax(abs_pc, rel);
        if (tail_rec_field) {
            var mf: [4]u32 = undefined;
            try self.emit_inline_rec_field_eax(self.model.field_names[inst.b], &mf);
            try self.push_load_colds(&mf, inst, abs_pc, rel, 0);
        }
        try self.tos_replace_2_with_1(.rax);
        self.patch_last_cold_resume(saved_c, self.a.pos());
        self.patch_last_cold_tos(saved_c, tos_in, self.tos_depth);
    }

    fn emit_load_idx2(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_load_idx2_unpacked(inst, false, abs_pc, rel);
        if ((inst.flags & 2) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const is_nxt = (inst.flags & 1) != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd1 = sc.nodes[root];
        if (nd1.kind == .leaf) {
            if (is_nxt) try self.flush_tos();
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.mov_rm32(.rax, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            return self.emit_idx2_apply_tail(inst, false, true, abs_pc, rel, saved_c);
        }
        if (!nd1.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const nd2 = sc.nodes[nd1.child_node];
        if (nd2.kind == .leaf) {
            return self.emit_load_idx2_mid_leaf(sc, inst, false, is_nxt, abs_pc, rel);
        }
        if (!nd2.uniform or sc.nodes[nd2.child_node].kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        return self.emit_load_idx2_packed_2d(sc, inst, is_nxt, 0, false, abs_pc, rel);
    }

    fn emit_load_idx2_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_load_idx2_unpacked(inst, true, abs_pc, rel);
        const is_nxt = inst.flags != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd1 = sc.nodes[root];
        if (nd1.kind == .leaf) {
            if (is_nxt) try self.flush_tos();
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.mov_rm32(.rax, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            return self.emit_idx2_apply_tail(inst, true, true, abs_pc, rel, saved_c);
        }
        if (!nd1.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const nd2 = sc.nodes[nd1.child_node];
        if (nd2.kind == .leaf) {
            return self.emit_load_idx2_mid_leaf(sc, inst, true, is_nxt, abs_pc, rel);
        }
        if (!nd2.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const cnd = sc.nodes[nd2.child_node];
        var rel_slot: u16 = 0;
        if (cnd.kind == .fixed_record) {
            const d3 = sc.lookup_field(nd2.child_node, self.model.field_names[inst.b]) orelse {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            };
            const s3 = sc.child_at(nd2.child_node, d3);
            if (sc.nodes[s3.child_node].kind != .leaf) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            rel_slot = s3.rel_slot;
        } else if (cnd.kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        return self.emit_load_idx2_packed_2d(
            sc,
            inst,
            is_nxt,
            rel_slot,
            cnd.kind == .leaf,
            abs_pc,
            rel,
        );
    }

    // ---------------------------------------------------------------- arith & eq

    fn emit_arith_neg(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.rax);
        try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j_cold = try self.a.jcc_rel32(.ae);
        try self.a.mov_ri32(.rcx, small_int_zero * 2);
        try self.a.alu_rr32(.sub, .rcx, .rax);
        try self.tos_replace_1(.rcx);
        try self.push_cold(.{
            .kind = .tier_a_neg,
            .patch_pos = j_cold,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = self.a.pos(),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }

    fn emit_arith_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.op == .neg) return self.emit_arith_neg(abs_pc, rel);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.rax, .rcx);
        try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j1 = try self.a.jcc_rel32(.ae);
        try self.a.lea32(.rsi, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rsi, @intCast(small_int_count));
        const j2 = try self.a.jcc_rel32(.ae);
        var j3: ?u32 = null;
        switch (inst.op) {
            .lt, .le, .gt, .ge => {
                try self.a.alu_rr32(.cmp, .rax, .rcx);
                const cc: x64.Cc = switch (inst.op) {
                    .lt => .b,
                    .le => .be,
                    .gt => .a,
                    .ge => .ae,
                    else => unreachable,
                };
                try self.a.setcc(cc, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
            },
            .add, .sub, .mul => {
                if (inst.op == .add) {
                    try self.a.lea32_sib(.rax, .rax, .rcx, 0, -@as(i32, small_int_zero));
                } else if (inst.op == .sub) {
                    try self.a.alu_rr32(.sub, .rax, .rcx);
                    try self.a.alu_ri32(.add, .rax, @intCast(small_int_zero));
                } else {
                    try self.a.alu_ri32(.sub, .rax, @intCast(small_int_zero));
                    try self.a.alu_ri32(.sub, .rcx, @intCast(small_int_zero));
                    try self.a.imul_rr32(.rax, .rcx);
                    try self.a.alu_ri32(.add, .rax, @intCast(small_int_zero));
                }
                try self.a.lea32(.rdx, .rax, -@as(i32, small_int_base));
                try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
                j3 = try self.a.jcc_rel32(.ae);
            },
            else => unreachable,
        }
        try self.tos_replace_2_with_1(.rax);
        const res_pos = self.a.pos();
        const op_u: u64 = @intFromEnum(inst.op);
        const patches = [_]?u32{ j1, j2, j3 };
        for (patches) |mp| if (mp) |p| {
            try self.push_cold(.{
                .kind = .tier_a_arith,
                .patch_pos = p,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = op_u,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        };
    }

    fn emit_eq_op(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.op == .eqv) {
            try self.tos_load_2(.rax, .rcx);
            try self.a.alu_ri32(.cmp, .rax, 1);
            try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
            try self.a.alu_ri32(.cmp, .rcx, 1);
            try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
            try self.a.alu_rr32(.xor_op, .rax, .rcx);
            try self.a.alu_ri32(.xor_op, .rax, 1);
            try self.tos_replace_2_with_1(.rax);
            return;
        }
        if (inst.flags != 0) {
            return self.emit_tier_a_inst_stack(
                @intFromPtr(&rt.jit_op_stack_misc),
                inst,
                abs_pc,
            );
        }
        const tos_in = self.tos_depth;
        const eq_val: u32 = @intFromBool(inst.op == .eq);
        const j = try self.emit_eq_core_checks();
        self.a.patch_rel32(j.j_ne1, self.a.pos());
        self.a.patch_rel32(j.j_ne2, self.a.pos());
        try self.a.mov_ri32(.rax, 1 - eq_val);
        const j_done = try self.a.jmp_rel32();
        self.a.patch_rel32(j.j_eq1, self.a.pos());
        self.a.patch_rel32(j.j_eq2, self.a.pos());
        try self.a.mov_ri32(.rax, eq_val);
        self.a.patch_rel32(j_done, self.a.pos());
        try self.tos_replace_2_with_1(.rax);
        const res_pos = self.a.pos();
        for (j.slow) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_eq_push,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @intFromBool(inst.op == .ne),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    // ---------------------------------------------------------------- bool & control flow

    fn emit_bool_ctrl_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .not_op => {
                try self.tos_load_1(.rax);
                try self.a.alu_ri32(.cmp, .rax, 1);
                try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
                try self.a.alu_ri32(.xor_op, .rax, 1);
                try self.tos_replace_1(.rax);
            },
            .to_bool => {
                try self.tos_load_1(.rax);
                try self.a.alu_ri32(.cmp, .rax, 1);
                try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
            },
            .jmp => {
                try self.flush_tos();
                try self.emit_jump_to_rel(rel, inst.a);
            },
            .jmp_false, .jmp_true => try self.emit_jmp_cond(inst, abs_pc, rel),
            .jmp_false_keep, .jmp_true_keep => try self.emit_jmp_keep(inst, abs_pc, rel),
            .imp_check => try self.emit_imp_check(inst, abs_pc, rel),
            .guard_check => try self.emit_guard_check(abs_pc, rel),
            .ret_val => {
                try self.tos_load_1(.rax);
                try self.a.mov_mi32(.rbx, off_otag, rt.out_val);
                try self.a.mov_mr32(.rbx, off_oval, .rax);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
                self.tos_depth = 0;
            },
            .ret_bool => {
                try self.tos_load_1(.rax);
                try self.a.alu_ri32(.cmp, .rax, 1);
                try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
                try self.a.mov_mi32(.rbx, off_otag, rt.out_bool);
                try self.a.mov_mr32(.rbx, off_oval, .rax);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_epilogue_pos);
                self.tos_depth = 0;
            },
            .case_fail => {
                try self.push_cold_at(.eval_failed, try self.a.jmp_rel32(), abs_pc, rel);
                self.tos_depth = 0;
            },
            .fallback_ast => {
                self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_fallback_pos);
                self.tos_depth = 0;
            },
            else => unreachable,
        }
    }

    fn emit_jmp_cond(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(inst.op == .jmp_false or inst.op == .jmp_true);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const had_reg = self.tos_depth == 1;
        const reg: x64.Reg = if (had_reg) .r10 else blk: {
            try self.a.mov_rm32(.rax, .r13, -4);
            break :blk .rax;
        };
        try self.a.alu_ri32(.cmp, reg, 1);
        const jf = try self.a.jcc_rel32(.a);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = jf,
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        if (!had_reg) {
            try self.a.alu_ri64(.sub, .r13, 4);
            try self.a.alu_ri32(.cmp, .rax, 1);
        } else {
            self.tos_depth = 0;
        }
        const cc: x64.Cc = if (inst.op == .jmp_false) .b else .e;
        try self.emit_jcc_to_rel(cc, rel, inst.a);
    }

    fn emit_jmp_keep(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(inst.op == .jmp_false_keep or inst.op == .jmp_true_keep);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.alu_ri32(.cmp, .rax, 1);
        const jf = try self.a.jcc_rel32(.a);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = jf,
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        const cc: x64.Cc = if (inst.op == .jmp_false_keep) .b else .e;
        try self.emit_jcc_to_rel(cc, rel, inst.a);
        try self.a.alu_ri64(.sub, .r13, 4);
    }

    fn emit_imp_check(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(inst.op == .imp_check and abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.flush_tos();
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.alu_ri32(.cmp, .rax, 1);
        const jf = try self.a.jcc_rel32(.a);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = jf,
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        const j_true = try self.a.jcc_rel32(.e);
        try self.a.mov_mi32(.r13, -4, 1);
        try self.emit_jump_to_rel(rel, inst.a);
        self.a.patch_rel32(j_true, self.a.pos());
        try self.a.alu_ri64(.sub, .r13, 4);
    }

    fn emit_guard_check(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const had_reg = self.tos_depth == 1;
        const reg: x64.Reg = if (had_reg) .r10 else blk: {
            try self.a.mov_rm32(.rax, .r13, -4);
            break :blk .rax;
        };
        try self.a.alu_ri32(.cmp, reg, 1);
        const jf = try self.a.jcc_rel32(.a);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = jf,
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        if (!had_reg) {
            try self.a.alu_ri64(.sub, .r13, 4);
            try self.a.alu_ri32(.cmp, .rax, 1);
        } else {
            self.tos_depth = 0;
        }
        const j_ok = try self.a.jcc_rel32(.e);
        try self.a.alu_mi32(.cmp, .rbx, off_cp, 0);
        const j_done = try self.a.jcc_rel32(.e);
        self.a.patch_rel32(j_done, self.exit_action_done_pos);
        const j_gf = try self.a.jmp_rel32();
        try self.push_cold(.{
            .kind = .guard_fail,
            .patch_pos = j_gf,
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        self.a.patch_rel32(j_ok, self.a.pos());
    }

    // ---------------------------------------------------------------- field, apply, mem, builtin

    fn emit_field_access(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < self.model.field_names.len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        const fname = self.model.field_names[inst.a];
        try self.tos_load_1(.rax);
        var misses: [4]u32 = undefined;
        try self.emit_inline_rec_field_eax(fname, &misses);
        try self.tos_replace_1(.rax);
        const res_pos = self.a.pos();
        for (misses) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_field,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = inst.a,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_fcn_apply(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (inst.a == 1) {
            const tos_in = self.tos_depth;
            try self.tos_load_2(.rax, .rcx);
            var misses: [5]u32 = undefined;
            try self.emit_inline_apply1_eax_ecx(&misses);
            try self.tos_replace_2_with_1(.rax);
            const res_pos = self.a.pos();
            for (misses) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_apply1,
                    .patch_pos = jp,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = res_pos,
                    .tos_in = tos_in,
                    .tos_out = self.tos_depth,
                });
            }
            return;
        }
        try self.flush_tos();
        if (inst.a == 2) {
            try self.a.mov_rr64(.rdi, .rbx);
            try self.a.mov_rm32(.rsi, .r13, -12);
            try self.a.mov_rm32(.rdx, .r13, -8);
            try self.a.mov_rm32(.rcx, .r13, -4);
            try self.a.call_abs(@intFromPtr(&rt.jit_op_fcn_apply2));
            try self.emit_check_u64_err(abs_pc);
            try self.a.mov_mr32(.r13, -12, .rax);
            try self.a.alu_ri64(.sub, .r13, 8);
            return;
        }
        return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
    }

    const MemDefMiss = struct {
        j_nd: u32,
        j_bool: u32,
        j_int: u32,
        j_other: u32,
    };

    fn emit_membership_def_miss(self: *JitCompiler) error{OutOfMemory}!MemDefMiss {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(small_int_base > 1 and small_int_count > 0);
        try self.a.mov_rm8_zx(.rsi, .r8, entry_off_deep);
        try self.a.test_rr32(.rsi, .rsi);
        const j_nd = try self.a.jcc_rel32(.e);
        // Bool fast-miss: sound iff x <= 1 and every set element <= 1 (or_all in rdx <= 1).
        try self.a.alu_ri32(.cmp, .rcx, 1);
        const j_not_bool = try self.a.jcc_rel32(.a);
        try self.a.alu_ri32(.cmp, .rdx, 1);
        const j_bool = try self.a.jcc_rel32(.be);
        const j_bool_bad = try self.a.jmp_rel32();
        self.a.patch_rel32(j_not_bool, self.a.pos());
        // Small-int fast-miss: sound iff x and every set element are small ints.
        try self.a.lea32(.rsi, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rsi, @intCast(small_int_count));
        const j_not_int = try self.a.jcc_rel32(.ae);
        try self.a.alu_rr32(.xor_op, .rsi, .rsi);
        const chk_lp = self.a.pos();
        try self.a.mov_rm32_sib(.rax, .r9, .rsi, 2, 0);
        try self.a.lea32(.rax, .rax, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rax, @intCast(small_int_count));
        const j_elem_bad = try self.a.jcc_rel32(.ae);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.alu_rr32(.cmp, .rsi, .rdi);
        self.a.patch_rel32(try self.a.jcc_rel32(.b), chk_lp);
        const j_int = try self.a.jmp_rel32();
        const other_pos = self.a.pos();
        self.a.patch_rel32(j_bool_bad, other_pos);
        self.a.patch_rel32(j_not_int, other_pos);
        self.a.patch_rel32(j_elem_bad, other_pos);
        const j_other = try self.a.jmp_rel32();
        return .{ .j_nd = j_nd, .j_bool = j_bool, .j_int = j_int, .j_other = j_other };
    }

    fn emit_membership_intv(
        self: *JitCompiler,
        want_in: u32,
        j_intv: u32,
        j_hit: u32,
        j_miss_fast: []const u32,
    ) error{OutOfMemory}!u32 {
        assert(want_in <= 1 and j_intv > 0);
        assert(self.code.len > 0);
        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.lea32(.rdx, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j7 = try self.a.jcc_rel32(.ae);
        try self.a.alu_ri32(.sub, .rcx, @intCast(small_int_zero));
        try self.a.movsx_r64_r32(.rcx, .rcx);
        try self.a.alu_rm64(.cmp, .rcx, .r8, entry_off_i);
        const j_lo_fail = try self.a.jcc_rel32(.l);
        try self.a.mov_rm32(.rsi, .r8, entry_off_a);
        try self.a.mov_rm32(.rdx, .r8, entry_off_b);
        try self.a.shift_ri64(.shl, .rdx, 32);
        try self.a.alu_rr64(.or_op, .rsi, .rdx);
        try self.a.alu_rr64(.cmp, .rcx, .rsi);
        const j_hi_ok = try self.a.jcc_rel32(.le);
        const miss_pos = self.a.pos();
        self.a.patch_rel32(j_lo_fail, miss_pos);
        for (j_miss_fast) |jm| self.a.patch_rel32(jm, miss_pos);
        try self.a.mov_ri32(.rax, 1 - want_in);
        const j_done = try self.a.jmp_rel32();

        self.a.patch_rel32(j_hit, self.a.pos());
        self.a.patch_rel32(j_hi_ok, self.a.pos());
        try self.a.mov_ri32(.rax, want_in);
        self.a.patch_rel32(j_done, self.a.pos());
        try self.tos_replace_2_with_1(.rax);
        return j7;
    }

    fn emit_membership(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        const want_in: u32 = @intFromBool(inst.op == .in_set);
        try self.tos_load_2(.rcx, .rax);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_interval);
        const j_intv = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_set_enum);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rdx, .r8, entry_off_b);
        try self.a.test_rr32(.rdx, .rdx);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rdi, .r8, entry_off_n);
        try self.a.alu_ri32(.cmp, .rdi, 32);
        const j4 = try self.a.jcc_rel32(.a);
        try self.a.test_rr32(.rdi, .rdi);
        const j_empty = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        try self.a.alu_rr32(.xor_op, .rsi, .rsi);
        try self.a.alu_rr32(.xor_op, .rdx, .rdx);
        const lp = self.a.pos();
        try self.a.mov_rm32_sib(.rax, .r9, .rsi, 2, 0);
        try self.a.alu_rr32(.cmp, .rcx, .rax);
        const j_hit = try self.a.jcc_rel32(.e);
        try self.a.alu_rr32(.or_op, .rdx, .rax);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.alu_rr32(.cmp, .rsi, .rdi);
        self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
        const dm = try self.emit_membership_def_miss();
        const j7 = try self.emit_membership_intv(
            want_in,
            j_intv,
            j_hit,
            &.{ j_empty, dm.j_bool, dm.j_int },
        );
        const res_pos = self.a.pos();
        for ([_]u32{ j2, j3, j4, dm.j_nd, dm.j_other, j7 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_mem,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = want_in,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_check_in_set_intv(
        self: *JitCompiler,
        j_intv: u32,
        j_hit: u32,
    ) error{OutOfMemory}!u32 {
        assert(j_intv > 0 and self.exit_fallback_pos > 0);
        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.lea32(.rdx, .rcx, -@as(i32, small_int_base));
        try self.a.alu_ri32(.cmp, .rdx, @intCast(small_int_count));
        const j7 = try self.a.jcc_rel32(.ae);
        try self.a.alu_ri32(.sub, .rcx, @intCast(small_int_zero));
        try self.a.movsx_r64_r32(.rcx, .rcx);
        try self.a.alu_rm64_sib(.cmp, .rcx, .rbp, .r8, 3, entry_off_i);
        const j_lo_fail = try self.a.jcc_rel32(.l);
        try self.a.mov_rm32_sib(.rsi, .rbp, .r8, 3, entry_off_a);
        try self.a.mov_rm32_sib(.rdx, .rbp, .r8, 3, entry_off_b);
        try self.a.shift_ri64(.shl, .rdx, 32);
        try self.a.alu_rr64(.or_op, .rsi, .rdx);
        try self.a.alu_rr64(.cmp, .rcx, .rsi);
        const j_hi_ok = try self.a.jcc_rel32(.le);
        self.a.patch_rel32(j_lo_fail, self.a.pos());
        self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_fallback_pos);
        self.a.patch_rel32(j_hit, self.a.pos());
        self.a.patch_rel32(j_hi_ok, self.a.pos());
        try self.tos_pop_2_commit();
        return j7;
    }

    fn emit_check_in_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.rcx, .rax);
        try self.a.test_rr32(.rax, .rax);
        const j1 = try self.a.jcc_rel32(.s);
        try self.a.lea64_sib(.r8, .rax, .rax, 1, 0);
        try self.a.mov_rm8_zx_sib(.rdx, .rbp, .r8, 3, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_interval);
        const j_intv = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_set_enum);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32_sib(.rdx, .rbp, .r8, 3, entry_off_b);
        try self.a.test_rr32(.rdx, .rdx);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32_sib(.rdi, .rbp, .r8, 3, entry_off_n);
        try self.a.alu_ri32(.cmp, .rdi, 16);
        const j4 = try self.a.jcc_rel32(.a);
        try self.a.test_rr32(.rdi, .rdi);
        const j5 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32_sib(.rdx, .rbp, .r8, 3, entry_off_a);
        try self.a.mov_rm64(.r9, .rbx, off_pids);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        try self.a.alu_rr32(.xor_op, .rsi, .rsi);
        const lp = self.a.pos();
        try self.a.alu_rm32_sib(.cmp, .rcx, .r9, .rsi, 2, 0);
        const j_hit = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.alu_rr32(.cmp, .rsi, .rdi);
        self.a.patch_rel32(try self.a.jcc_rel32(.b), lp);
        const j6 = try self.a.jmp_rel32();
        const j7 = try self.emit_check_in_set_intv(j_intv, j_hit);
        const res_pos = self.a.pos();
        const ibits: u64 = @bitCast(inst);
        for ([_]u32{ j1, j2, j3, j4, j5, j6, j7 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_stack_misc,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = ibits,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_check_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.flags <= 2);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.rax);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        if (inst.flags != 2) {
            const base_t: i32 = if (inst.flags == 0) tag_set_enum else tag_tuple;
            const span_t: i32 = if (inst.flags == 0)
                tag_any_set - tag_set_enum
            else
                tag_fcn - tag_tuple;
            try self.a.alu_ri32(.sub, .rdx, base_t);
            try self.a.alu_ri32(.cmp, .rdx, span_t);
            try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
            return;
        }
        try self.a.alu_ri32(.cmp, .rdx, tag_interval);
        const j_intv = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_set_enum);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .r8, entry_off_n);
        try self.a.test_rr32(.rcx, .rcx);
        try self.a.setcc(.ne, .rax);
        try self.a.movzx_r32_r8(.rax, .rax);
        const j_done = try self.a.jmp_rel32();

        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.mov_rm32(.rsi, .r8, entry_off_a);
        try self.a.mov_rm32(.rdx, .r8, entry_off_b);
        try self.a.shift_ri64(.shl, .rdx, 32);
        try self.a.alu_rr64(.or_op, .rsi, .rdx);
        try self.a.alu_rm64(.cmp, .rsi, .r8, entry_off_i);
        try self.a.setcc(.ge, .rax);
        try self.a.movzx_r32_r8(.rax, .rax);
        self.a.patch_rel32(j_done, self.a.pos());
        try self.tos_replace_1(.rax);
        const res_pos = self.a.pos();
        try self.push_cold(.{
            .kind = .tier_a_stack_misc,
            .patch_pos = j2,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = res_pos,
            .aux = @bitCast(inst),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }

    fn emit_builtin_body(
        self: *JitCompiler,
        fn_id: stdlib.Fn,
        extra_j: *[3]u32,
    ) error{OutOfMemory}!usize {
        assert(fn_id == .len or fn_id == .head or fn_id == .cardinality);
        assert(self.a.pos() > 0);
        switch (fn_id) {
            .len => {
                try self.a.mov_rm32(.rcx, .r8, entry_off_n);
                try self.a.alu_ri32(.cmp, .rcx, 1024);
                extra_j[0] = try self.a.jcc_rel32(.a);
                try self.a.alu_ri32(.add, .rcx, @intCast(small_int_zero));
                try self.tos_replace_1(.rcx);
                return 1;
            },
            .head => {
                try self.a.mov_rm32(.rcx, .r8, entry_off_n);
                try self.a.test_rr32(.rcx, .rcx);
                extra_j[0] = try self.a.jcc_rel32(.e);
                try self.a.mov_rm32(.rdx, .r8, entry_off_a);
                try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, 0);
                try self.tos_replace_1(.rax);
                return 1;
            },
            .cardinality => {
                try self.a.mov_rm8_zx(.rdx, .r8, entry_off_deep);
                try self.a.test_rr32(.rdx, .rdx);
                extra_j[0] = try self.a.jcc_rel32(.e);
                try self.a.mov_rm32(.rcx, .r8, entry_off_b);
                try self.a.test_rr32(.rcx, .rcx);
                extra_j[1] = try self.a.jcc_rel32(.ne);
                try self.a.mov_rm32(.rcx, .r8, entry_off_n);
                try self.a.alu_ri32(.cmp, .rcx, 1024);
                extra_j[2] = try self.a.jcc_rel32(.a);
                try self.a.alu_ri32(.add, .rcx, @intCast(small_int_zero));
                try self.tos_replace_1(.rcx);
                return 3;
            },
            else => unreachable,
        }
    }

    fn emit_builtin_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const fn_id: stdlib.Fn = @enumFromInt(inst.a);
        if (inst.b != 1 or (fn_id != .len and fn_id != .head and fn_id != .cardinality)) {
            return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
        }
        const tos_in = self.tos_depth;
        const want_tag: u8 = if (fn_id == .cardinality) tag_set_enum else tag_tuple;
        try self.tos_load_1(.rax);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, want_tag);
        const j2 = try self.a.jcc_rel32(.ne);
        var extra_j: [3]u32 = .{ 0, 0, 0 };
        const n_extra = try self.emit_builtin_body(fn_id, &extra_j);
        const res_pos = self.a.pos();
        const ibits: u64 = @bitCast(inst);
        try self.push_cold(.{
            .kind = .tier_a_stack_misc,
            .patch_pos = j2,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = res_pos,
            .aux = ibits,
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
        for (extra_j[0..n_extra]) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_stack_misc,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = ibits,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    // ---------------------------------------------------------------- inline except_var_*

    fn emit_except_var_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        };
        if (inst.op != .except_var_write or inst.flags != 0) try self.flush_tos();
        switch (inst.op) {
            .except_var_begin => if (inst.flags != 0)
                try self.emit_ev_begin_dom(sc, inst, abs_pc, rel)
            else
                try self.emit_ev_begin(sc, inst.a, abs_pc, rel),
            .except_var_slot => try self.emit_ev_slot(inst, abs_pc, rel),
            .except_var_step => try self.emit_ev_step(sc, inst, abs_pc, rel),
            .except_var_write => if (inst.flags != 0)
                try self.emit_ev_write_compound(sc, inst, abs_pc, rel)
            else
                try self.emit_ev_write(inst, abs_pc, rel),
            .except_var_end => try self.emit_ev_end(inst.a, abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_ev_begin_dom(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.flags != 0 and self.tos_depth == 0);
        const vi = inst.a;
        const ok = inst.flags == 1 and vi < sc.n_vars and vi < 64 and blk: {
            const nd = sc.nodes[sc.var_roots[vi]];
            break :blk nd.kind == .fixed_fcn and nd.dom_kind == .perm_keys and
                nd.len > 0 and nd.len <= 8;
        };
        if (!ok) {
            self.cur_ev = invalid_u16;
            self.cur_ev_child = invalid_u16;
            self.cur_ev_nodes = .{invalid_u16} ** 4;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const nd = sc.nodes[sc.var_roots[vi]];
        const keys = sc.dom_keys[nd.key_start..][0..nd.len];
        var j_slow: [12]u32 = undefined;
        var n_slow: usize = 0;
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.test_rr32(.rax, .rax);
        j_slow[n_slow] = try self.a.jcc_rel32(.s);
        n_slow += 1;
        try self.a.lea64_sib(.rdx, .rax, .rax, 1, 0);
        try self.a.lea64_sib(.r8, .rbp, .rdx, 3, 0);
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_set_enum);
        j_slow[n_slow] = try self.a.jcc_rel32(.ne);
        n_slow += 1;
        try self.a.alu_mi32(.cmp, .r8, entry_off_b, 0);
        j_slow[n_slow] = try self.a.jcc_rel32(.ne);
        n_slow += 1;
        try self.a.alu_mi32(.cmp, .r8, entry_off_n, nd.len);
        j_slow[n_slow] = try self.a.jcc_rel32(.ne);
        n_slow += 1;
        try self.a.mov_rm64(.r9, .rbx, off_pids);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        for (keys, 0..) |kv, k| {
            try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, @as(i32, @intCast(k)) * 4);
            try self.a.alu_ri32(.cmp, .rax, @bitCast(kv));
            j_slow[n_slow] = try self.a.jcc_rel32(.ne);
            n_slow += 1;
        }
        try self.emit_ev_begin(sc, vi, abs_pc, rel);
        for (j_slow[0..n_slow]) |jp| {
            try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
        }
    }

    fn emit_ev_begin(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = .{invalid_u16} ** 4;
        if (vi >= sc.n_vars) {
            self.cur_ev = invalid_u16;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
            self.cur_ev = invalid_u16;
            try self.a.mov_rm64(.r10, .rbx, off_vm);
            try self.a.mov_mi16(.r10, vm_off_ev_var, vi);
            try self.a.mov_mi16(.r10, vm_off_ev_ldepth, 0);
            try self.a.mov_mi8(.r10, vm_off_ev_direct, 0);
            try self.a.mov_mi8(.r10, vm_off_ev_packed, 0);
            try self.a.mov_mi32(.rbx, off_ev_touched, 1);
            try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
            try self.a.mov_rm32(.rax, .r12, @as(i32, sc.var_slot_start[vi]) * 4);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.emit_stack_push_eax();
            return;
        }
        self.cur_ev = vi;
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        const cnt: u32 = sc.var_slot_count[vi];
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.mov_mi16(.r10, vm_off_ev_var, vi);
        try self.a.mov_mi16(.r10, vm_off_ev_ldepth, 0);
        try self.a.mov_mi8(.r10, vm_off_ev_packed, 1);
        try self.a.mov_mi32(.rbx, off_ev_touched, 1);
        try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, off_ev_dirty, 0);

        try self.a.mov_ri64(.rax, bit);
        try self.a.test_mr64(.rbx, off_nmask, .rax);
        const j_buf = try self.a.jcc_rel32(.ne);

        // Lazy direct EXCEPT: read from cur_slots[start..], materialize nxt_packed on first write.
        try self.a.mov_mi8(.r10, vm_off_ev_direct, 1);
        try self.a.lea64(.r9, .r12, start_b);
        try self.a.mov_mr64(.rbx, off_ev_dst, .r9);
        const j_done = try self.a.jmp_rel32();

        // Buffered into vm.except_buf[0..cnt] (already assigned).
        self.a.patch_rel32(j_buf, self.a.pos());
        try self.a.mov_mi8(.r10, vm_off_ev_direct, 0);
        try self.a.lea64(.rdi, .r10, vm_off_ev_buf);
        try self.a.mov_mr64(.rbx, off_ev_dst, .rdi);
        try self.emit_copy_dwords_fixed(.rdi, 0, .r12, start_b, cnt);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    fn emit_ev_slot(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        self.cur_ev_child = invalid_u16;
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_mi16(.r10, vm_off_ev_ldepth, 0);
        try self.a.mov_mi16(.r10, vm_off_ev_nodes + @as(i32, inst.c) * 2, invalid_u16);
        try self.a.mov_mi16(.r10, vm_off_ev_slots + @as(i32, inst.c) * 2, inst.b);
        try self.a.mov_mi32(.rbx, off_ev_leaf, 1);
        if (inst.flags == 1) {
            try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
            try self.a.mov_rm32(.rax, .r9, @as(i32, inst.b) * 4);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rax);
        }
        try self.push_cold_at(.tier_b_except, j1, abs_pc, rel);
    }

    fn emit_ev_step(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (inst.c >= 1 and inst.c < 4) return self.emit_ev_step_nested(sc, inst, abs_pc, rel);
        self.cur_ev_child = invalid_u16;
        if (inst.c != 0 or self.cur_ev == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const root = sc.var_roots[self.cur_ev];
        const nd = sc.nodes[root];
        if (nd.kind == .leaf or !nd.uniform) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const cnd = sc.nodes[nd.child_node];
        if (inst.flags == 1 and cnd.kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j_nd = try self.a.jcc_rel32(.e);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_var);
        try self.a.alu_ri32(.cmp, .rax, self.cur_ev);
        const j_ev_mm = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .r13, -4);
        if (!try self.emit_key_to_dom_idx(
            sc,
            root,
            .rax,
            .rdx,
            .tier_b_except,
            abs_pc,
            rel,
            0,
        )) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        self.cur_ev_child = nd.child_node;
        self.cur_ev_nodes = .{ nd.child_node, invalid_u16, invalid_u16, invalid_u16 };
        try self.a.alu_ri64(.sub, .r13, 4);
        if (cnd.slot_count != 1) try self.a.imul_rri32(.rdx, .rdx, @intCast(cnd.slot_count));
        try self.a.mov_mi16(.r10, vm_off_ev_ldepth, 0);
        try self.a.mov_mi16(.r10, vm_off_ev_nodes, nd.child_node);
        try self.a.mov_mr16(.r10, vm_off_ev_slots, .rdx);
        try self.a.mov_mi32(.rbx, off_ev_leaf, @intFromBool(cnd.kind == .leaf));
        if (inst.flags == 1) {
            try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
            try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, 0);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rax);
        }
        try self.push_cold_at(.tier_b_except, j_nd, abs_pc, rel);
        try self.push_cold_at(.tier_b_except, j_ev_mm, abs_pc, rel);
    }

    fn emit_ev_step_nested(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.c >= 1 and inst.c < 4);
        assert(self.code.len > 0);
        const c = inst.c;
        const cni = self.cur_ev_nodes[c - 1];
        if (cni == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const cnd = sc.nodes[cni];
        if (cnd.kind == .leaf or !cnd.uniform) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const gnd = sc.nodes[cnd.child_node];
        if (inst.flags == 1 and gnd.kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const prev_off: i32 = @as(i32, c - 1) * 2;
        const cur_off: i32 = @as(i32, c) * 2;
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_nodes + prev_off);
        try self.a.alu_ri32(.cmp, .rax, cni);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .r13, -4);
        if (!try self.emit_key_to_dom_idx(sc, cni, .rax, .rdx, .tier_b_except, abs_pc, rel, 0)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.a.alu_ri64(.sub, .r13, 4);
        if (gnd.slot_count != 1) try self.a.imul_rri32(.rdx, .rdx, @intCast(gnd.slot_count));
        try self.a.mov_rm16_zx(.rcx, .r10, vm_off_ev_slots + prev_off);
        try self.a.alu_rr32(.add, .rdx, .rcx);
        self.cur_ev_nodes[c] = cnd.child_node;
        for (c + 1..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
        try self.a.mov_mi16(.r10, vm_off_ev_nodes + cur_off, cnd.child_node);
        try self.a.mov_mr16(.r10, vm_off_ev_slots + cur_off, .rdx);
        try self.a.mov_mi32(.rbx, off_ev_leaf, @intFromBool(gnd.kind == .leaf));
        if (inst.flags == 1) {
            try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
            try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, 0);
            try self.emit_leaf_resolve_eax(abs_pc, rel);
            try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rax);
        }
        for ([_]u32{ j1, j2, j3 }) |jp| try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
    }

    fn resolve_compound_leaf_slots(
        self: *const JitCompiler,
        sc: *const PackedSchema,
        target_node: u16,
        is_rec: bool,
        fnames_off: u16,
        n: usize,
        out_slots: *[16]u16,
    ) bool {
        assert(target_node < sc.nodes.len and n >= 1 and n <= 16);
        const nd = sc.nodes[target_node];
        if (nd.len != n) return false;
        if (is_rec) {
            if (nd.kind != .fixed_record) return false;
            const fnames = self.model.field_names[fnames_off..][0..n];
            var seen: u16 = 0;
            for (fnames, 0..) |fnm, k| {
                const d = sc.lookup_field(target_node, fnm) orelse return false;
                const b = @as(u16, 1) << @intCast(d);
                if ((seen & b) != 0) return false;
                seen |= b;
                const ch = sc.child_at(target_node, d);
                if (sc.nodes[ch.child_node].kind != .leaf) return false;
                out_slots[k] = ch.rel_slot;
            }
            return true;
        }
        if (nd.kind != .fixed_tuple) return false;
        for (0..n) |k| {
            const ch = sc.child_at(target_node, @intCast(k));
            if (sc.nodes[ch.child_node].kind != .leaf) return false;
            out_slots[k] = ch.rel_slot;
        }
        return true;
    }

    fn emit_ev_write_compound(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and (inst.flags == 1 or inst.flags == 2));
        const depth = inst.a;
        const n: usize = inst.c;
        if (depth < 1 or depth > 4 or n < 1 or n > 16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const tnode = self.cur_ev_nodes[depth - 1];
        if (tnode == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        var rel_slots: [16]u16 = undefined;
        if (!self.resolve_compound_leaf_slots(sc, tnode, inst.flags == 1, inst.b, n, &rel_slots)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_ldepth);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm16_zx(.rax, .r10, vm_off_ev_nodes + @as(i32, depth - 1) * 2);
        try self.a.alu_ri32(.cmp, .rax, tnode);
        const j3 = try self.a.jcc_rel32(.ne);
        for ([_]u32{ j1, j2, j3 }) |jp| try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);

        try self.a.alu_mi32(.cmp, .rbx, off_ev_dirty, 0);
        const j_mat = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_ev_mat_pos);
        self.a.patch_rel32(j_mat, self.a.pos());
        try self.a.mov_rm16_zx(.rdx, .r10, vm_off_ev_slots + @as(i32, depth - 1) * 2);
        try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
        try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - k) * 4));
            try self.a.mov_rm32(.rax, .r13, stk_off);
            try self.a.test_rr32(.rax, .rax);
            const jc1 = try self.a.jcc_rel32(.s);
            try self.a.alu_rm32(.cmp, .rax, .rbx, off_p2l_len);
            const jc2 = try self.a.jcc_rel32(.ae);
            try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
            try self.a.mov_rm32_sib(.rsi, .r8, .rax, 2, 0);
            try self.a.alu_ri32(.cmp, .rsi, -1);
            const jc3 = try self.a.jcc_rel32(.e);
            const st_pos = self.a.pos();
            try self.a.mov_mr32(.r9, @as(i32, rel_slots[k]) * 4, .rsi);
            for ([_]u32{ jc1, jc2, jc3 }) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_intern_ev_rec,
                    .patch_pos = jp,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = st_pos,
                    .aux = @as(u64, @as(u32, @bitCast(stk_off))),
                    .aux2 = depth - 1,
                });
            }
        }
        try self.a.alu_ri64(.sub, .r13, @intCast(n * 4));
        try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, off_ev_dirty, 1);
    }

    fn emit_ev_write(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a >= 1 and inst.a <= 16);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.a.alu_mi32(.cmp, .rbx, off_ev_leaf, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.tos_load_1(.rax);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.s);
        try self.a.alu_rm32(.cmp, .rax, .rbx, off_p2l_len);
        const j3 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
        try self.a.mov_rm32_sib(.rsi, .r8, .rax, 2, 0);
        try self.a.alu_ri32(.cmp, .rsi, -1);
        const j4 = try self.a.jcc_rel32(.e);
        const store_pos = self.a.pos();
        try self.tos_pop_1_commit();
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.mov_rm16_zx(.rdx, .r10, vm_off_ev_slots + @as(i32, inst.a - 1) * 2);
        try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
        try self.a.alu_rm32_sib(.cmp, .rsi, .r9, .rdx, 2, 0);
        const j_same = try self.a.jcc_rel32(.e);
        try self.a.alu_mi32(.cmp, .rbx, off_ev_dirty, 0);
        const j_mat = try self.a.jcc_rel32(.ne);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_ev_mat_pos);
        self.a.patch_rel32(j_mat, self.a.pos());
        try self.a.mov_mr32_sib(.r9, .rdx, 2, 0, .rsi);
        self.a.patch_rel32(j_same, self.a.pos());
        try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
        try self.push_cold(.{
            .kind = .tier_b_except,
            .patch_pos = j1,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .tos_in = tos_in,
        });
        for ([_]u32{ j2, j3, j4 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_intern_ev,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = store_pos,
                .tos_in = tos_in,
            });
        }
    }

    fn emit_ev_end(self: *JitCompiler, vi: u16, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        self.cur_ev = invalid_u16;
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = .{invalid_u16} ** 4;
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        };
        if (vi >= 64 or vi >= sc.n_vars) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
            try self.a.mov_rm64(.r10, .rbx, off_vm);
            try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
            const j_pk = try self.a.jcc_rel32(.ne);
            try self.push_cold_at(.tier_b_except, j_pk, abs_pc, rel);
            try self.a.mov_mi32(.rbx, off_ev_touched, 0);
            try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
            return self.emit_assign_nxt_leaf(sc, vi, .tier_b_except, abs_pc, rel);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        const cnt: u32 = sc.var_slot_count[vi];
        try self.a.mov_rm64(.r10, .rbx, off_vm);
        try self.a.cmp_mi8(.r10, vm_off_ev_packed, 0);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.cmp_mi8(.r10, vm_off_ev_direct, 0);
        const j_dir = try self.a.jcc_rel32(.ne);

        // Buffered path: must not be already assigned (else slow equality check!)
        try self.a.mov_ri64(.rax, bit);
        try self.a.test_mr64(.rbx, off_nmask, .rax);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.cmp, .rbx, off_ev_dirty, 0);
        const j_clean_buf = try self.a.jcc_rel32(.e);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.rdi, .rbx, off_nxtp);
        if (start_b != 0) try self.a.alu_ri64(.add, .rdi, start_b);
        try self.a.lea64(.rsi, .r10, vm_off_ev_buf);
        try self.emit_copy_dwords_fixed(.rdi, 0, .rsi, 0, cnt);

        const dir_pos = self.a.pos();
        self.a.patch_rel32(j_dir, dir_pos);
        self.a.patch_rel32(j_clean_buf, dir_pos);
        try self.a.alu_mi32(.cmp, .rbx, off_ev_dirty, 0);
        const j_no_dirty = try self.a.jcc_rel32(.e);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        self.a.patch_rel32(j_no_dirty, self.a.pos());
        try self.a.mov_mi8(.r10, vm_off_ev_packed, 0);
        try self.a.mov_mi8(.r10, vm_off_ev_direct, 0);
        try self.a.mov_mi32(.rbx, off_ev_leaf, 0);
        try self.a.mov_mi32(.rbx, off_ev_touched, 0);
        try self.a.mov_ri64(.rax, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .rax);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        try self.push_cold_at(.tier_b_except, j1, abs_pc, rel);
        try self.push_cold_at(.tier_b_except, j2, abs_pc, rel);
    }

    // ---------------------------------------------------------------- action writes & choices

    fn emit_action_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.op != .assign_nxt or inst.flags != 0) try self.flush_tos();
        switch (inst.op) {
            .unchanged_var => try self.emit_unchanged_var(inst.a, abs_pc, rel),
            .unchanged_mask => try self.emit_unchanged_mask(inst, abs_pc, rel),
            .assign_nxt => if (inst.flags != 0)
                try self.emit_assign_nxt_rec(inst, abs_pc, rel)
            else
                try self.emit_assign_nxt(inst.a, abs_pc, rel),
            .assign_nxt_set_add => try self.emit_assign_set_add(inst, abs_pc, rel),
            .bitset_nxt_upd => try self.emit_bitset_nxt_upd(inst, abs_pc),
            .choice_disj => try self.emit_choice_disj(inst.a, abs_pc),
            .choice_iter_init => try self.emit_choice_iter_init(inst, abs_pc, rel),
            .choice_iter_bitset => try self.emit_choice_iter_bitset(inst, abs_pc, rel),
            .emit_action => try self.emit_emit_action(abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_fill_cp_header(
        self: *JitCompiler,
        kind: u8,
        alt_pc: u32,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        // Input: rcx = &vm.cps[cp]. Clobbers rdx.
        try self.a.mov_mi8(.rcx, cp_off_kind, kind);
        try self.a.mov_mi32(.rcx, cp_off_alt, alt_pc);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_mr32(.rcx, cp_off_trail, .rdx);
        try self.a.mov_rr64(.rdx, .r13);
        try self.a.alu_rm64(.sub, .rdx, .rbx, off_sbase);
        try self.a.shift_ri32(.shr, .rdx, 2);
        try self.a.mov_mr16(.rcx, cp_off_sp, .rdx);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.mov_mr16(.rcx, cp_off_lp, .rdx);
        try self.a.mov_rm32(.rdx, .rbx, off_bp);
        try self.a.mov_mr16(.rcx, cp_off_bp, .rdx);
        try self.a.mov_rm32(.rdx, .rbx, off_ep);
        try self.a.mov_mr16(.rcx, cp_off_ep, .rdx);
        try self.a.mov_rm32(.rdx, .rbx, off_tp);
        try self.a.mov_mr16(.rcx, cp_off_tp, .rdx);
    }

    fn emit_choice_disj(self: *JitCompiler, target_rel: u16, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and target_rel < self.unit_len);
        assert(self.code.len > 0);
        try self.a.mov_rm32(.rax, .rbx, off_cp);
        try self.a.alu_ri32(.cmp, .rax, 64);
        const j_full = try self.a.jcc_rel32(.ae);
        self.a.patch_rel32(j_full, self.exit_fallback_pos);
        try self.a.imul_rri32(.rcx, .rax, cp_size);
        try self.a.alu_rm64(.add, .rcx, .rbx, off_vm);
        try self.a.alu_ri64(.add, .rcx, vm_off_cps);
        try self.emit_fill_cp_header(0, self.unit_base + target_rel);
        try self.a.alu_ri32(.add, .rax, 1);
        try self.a.mov_mr32(.rbx, off_cp, .rax);
    }

    fn emit_choice_iter_intv(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        j_intv: u32,
    ) error{OutOfMemory}![3]u32 {
        assert(abs_pc < self.code.len and j_intv > 0);
        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.mov_rm64(.rax, .r8, entry_off_i);
        try self.a.mov_rm32(.r9, .r8, entry_off_a);
        try self.a.mov_rm32(.rdx, .r8, entry_off_b);
        try self.a.shift_ri64(.shl, .rdx, 32);
        try self.a.alu_rr64(.or_op, .r9, .rdx);
        try self.a.alu_rr64(.cmp, .r9, .rax);
        const j_empty2 = try self.a.jcc_rel32(.l);
        try self.a.lea64(.rdx, .rax, 1024);
        try self.a.alu_ri64(.cmp, .rdx, @intCast(small_int_count));
        const j_slow = try self.a.jcc_rel32(.ae);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.lea32(.rdi, .rax, @intCast(small_int_zero));
        try self.a.mov_rm64(.r11, .rbx, off_all_loc);
        try self.a.mov_mr32(.r11, @as(i32, inst.a) * 4, .rdi);
        try self.a.alu_rr64(.cmp, .rax, .r9);
        const j_single = try self.a.jcc_rel32(.ge);
        try self.a.mov_rm32(.rsi, .rbx, off_cp);
        try self.a.alu_ri32(.cmp, .rsi, 64);
        const j_full = try self.a.jcc_rel32(.ae);
        self.a.patch_rel32(j_full, self.exit_fallback_pos);
        try self.a.imul_rri32(.rcx, .rsi, cp_size);
        try self.a.alu_rm64(.add, .rcx, .rbx, off_vm);
        try self.a.alu_ri64(.add, .rcx, vm_off_cps);
        try self.emit_fill_cp_header(2, abs_pc + 1);
        try self.a.mov_mi16(.rcx, cp_off_slot, inst.a);
        try self.a.mov_mi8(.rcx, cp_off_arity, 0);
        try self.a.alu_ri64(.add, .rax, 1);
        try self.a.mov_mr64(.rcx, cp_off_cur_i, .rax);
        try self.a.mov_mr64(.rcx, cp_off_hi_i, .r9);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.mov_mr32(.rbx, off_cp, .rsi);
        self.a.patch_rel32(j_single, self.a.pos());
        const j_done2 = try self.a.jmp_rel32();
        return .{ j_empty2, j_slow, j_done2 };
    }

    fn emit_choice_iter_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (inst.flags != 0 or rel + 1 >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.mov_rr32(.r10, .rax);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_interval);
        const j_intv = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_set_enum);
        const j2 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .r8, entry_off_b);
        try self.a.test_rr32(.rcx, .rcx);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .r8, entry_off_n);
        try self.a.test_rr32(.rcx, .rcx);
        const j_empty1 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.mov_rm32_sib(.rdi, .r9, .rdx, 2, 0);
        try self.a.mov_rm64(.r11, .rbx, off_all_loc);
        try self.a.mov_mr32(.r11, @as(i32, inst.a) * 4, .rdi);
        try self.a.mov_rr32(.r9, .rcx);
        try self.a.alu_ri32(.cmp, .r9, 1);
        const j_single1 = try self.a.jcc_rel32(.be);
        try self.a.mov_rm32(.rsi, .rbx, off_cp);
        try self.a.alu_ri32(.cmp, .rsi, 64);
        const j_full = try self.a.jcc_rel32(.ae);
        self.a.patch_rel32(j_full, self.exit_fallback_pos);
        try self.a.imul_rri32(.rcx, .rsi, cp_size);
        try self.a.alu_rm64(.add, .rcx, .rbx, off_vm);
        try self.a.alu_ri64(.add, .rcx, vm_off_cps);
        try self.emit_fill_cp_header(1, abs_pc + 1);
        try self.a.mov_mi16(.rcx, cp_off_slot, inst.a);
        try self.a.mov_mi8(.rcx, cp_off_arity, 0);
        try self.a.mov_mr32(.rcx, cp_off_set_c, .r10);
        try self.a.mov_mi32(.rcx, cp_off_idx, 1);
        try self.a.mov_mr32(.rcx, cp_off_len, .r9);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.mov_mr32(.rbx, off_cp, .rsi);
        self.a.patch_rel32(j_single1, self.a.pos());
        const j_done1 = try self.a.jmp_rel32();

        const iv = try self.emit_choice_iter_intv(inst, abs_pc, j_intv);
        const empty_pos = self.a.pos();
        self.a.patch_rel32(j_empty1, empty_pos);
        self.a.patch_rel32(iv[0], empty_pos);
        try self.a.alu_ri64(.sub, .r13, 4);
        const j_gf = try self.a.jmp_rel32();
        try self.push_cold_at(.guard_fail, j_gf, abs_pc, rel);

        self.a.patch_rel32(j_done1, self.a.pos());
        self.a.patch_rel32(iv[2], self.a.pos());
        for ([_]u32{ j2, j3, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
        }
    }

    const BitsetBounds = struct { lo: u32, hi: u32, single_mask: u32 };

    fn bitset_mask_bounds(
        pc: *const PackedCode,
        sc: *const PackedSchema,
        desc_idx: u16,
    ) BitsetBounds {
        assert(desc_idx < pc.bitset_descs.len and sc.active);
        const desc = pc.bitset_descs[desc_idx];
        const cnt: u32 = sc.var_slot_count[desc.vi];
        if (desc.mask_off == invalid_u16) {
            return .{ .lo = 0, .hi = cnt, .single_mask = 0xFFFF_FFFF };
        }
        const masks = pc.bitset_masks[desc.mask_off..][0..cnt];
        var lo: u32 = cnt;
        var hi: u32 = 0;
        for (masks, 0..) |m, wi| {
            if (m != 0) {
                if (lo == cnt) lo = @intCast(wi);
                hi = @intCast(wi + 1);
            }
        }
        if (lo >= hi) return .{ .lo = 0, .hi = 0, .single_mask = 0 };
        return .{ .lo = lo, .hi = hi, .single_mask = if (lo + 1 == hi) masks[lo] else 0 };
    }

    fn emit_choice_iter_bitset_push_cp(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc + 1 < self.code.len and self.exit_fallback_pos > 0);
        try self.a.mov_rm32(.rsi, .rbx, off_cp);
        try self.a.alu_ri32(.cmp, .rsi, 64);
        const j_full = try self.a.jcc_rel32(.ae);
        self.a.patch_rel32(j_full, self.exit_fallback_pos);
        try self.a.imul_rri32(.rcx, .rsi, cp_size);
        try self.a.alu_rm64(.add, .rcx, .rbx, off_vm);
        try self.a.alu_ri64(.add, .rcx, vm_off_cps);
        try self.emit_fill_cp_header(3, abs_pc + 1);
        try self.a.mov_mi16(.rcx, cp_off_slot, inst.a);
        try self.a.mov_mi8(.rcx, cp_off_arity, 0);
        try self.a.mov_mi32(.rcx, cp_off_set_c, inst.b);
        try self.a.mov_mr32(.rcx, cp_off_idx, .r9);
        try self.a.alu_ri32(.add, .rsi, 1);
        try self.a.mov_mr32(.rbx, off_cp, .rsi);
    }

    fn emit_choice_iter_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const pc = self.pcode orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (inst.flags != 0 or rel + 1 >= self.unit_len or inst.b >= pc.bitset_descs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const desc = pc.bitset_descs[inst.b];
        const univ = sc.bitset_univ_of_var(desc.vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const bnd = bitset_mask_bounds(pc, sc, inst.b);
        if (bnd.lo >= bnd.hi) {
            try self.push_cold_at(.guard_fail, try self.a.jmp_rel32(), abs_pc, rel);
            return;
        }
        if (bnd.lo + 1 == bnd.hi and @as(usize, bnd.lo) * 32 < univ.elems.len) {
            const slot_i: i32 = @as(i32, sc.var_slot_start[desc.vi]) + @as(i32, @intCast(bnd.lo));
            try self.a.mov_rm32(.rax, .r12, slot_i * 4);
            if (bnd.single_mask != 0xFFFF_FFFF) {
                try self.a.alu_ri32(.and_op, .rax, @bitCast(bnd.single_mask));
            }
            try self.a.test_rr32(.rax, .rax);
            try self.push_cold_at(.guard_fail, try self.a.jcc_rel32(.e), abs_pc, rel);
            try self.a.bsf32(.rcx, .rax);
            const eptr = @intFromPtr(univ.elems.ptr) + @as(usize, bnd.lo) * 32 * @sizeOf(ValueId);
            try self.a.mov_ri64(.r8, eptr);
            try self.a.mov_rm32_sib(.rdx, .r8, .rcx, 2, 0);
            try self.a.mov_rm64(.r11, .rbx, off_all_loc);
            try self.a.mov_mr32(.r11, @as(i32, inst.a) * 4, .rdx);
            try self.a.lea32(.rdx, .rax, -1);
            try self.a.alu_rr32(.and_op, .rax, .rdx);
            const j_single = try self.a.jcc_rel32(.e);
            try self.a.bsf32(.r9, .rax);
            if (bnd.lo > 0) try self.a.alu_ri32(.add, .r9, @intCast(bnd.lo * 32));
            try self.emit_choice_iter_bitset_push_cp(inst, abs_pc);
            self.a.patch_rel32(j_single, self.a.pos());
            return;
        }
        try self.a.mov_ri32(.rax, inst.b);
        if (bnd.lo == 0) {
            try self.a.alu_rr32(.xor_op, .rcx, .rcx);
        } else {
            try self.a.mov_ri32(.rcx, bnd.lo * 32);
        }
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_next_bitset_pos);
        try self.a.test_rr32(.rax, .rax);
        try self.push_cold_at(.guard_fail, try self.a.jcc_rel32(.s), abs_pc, rel);
        try self.a.mov_rm64(.r11, .rbx, off_all_loc);
        try self.a.mov_mr32(.r11, @as(i32, inst.a) * 4, .rdx);
        try self.a.lea32(.rcx, .rax, 1);
        try self.a.mov_ri32(.rax, inst.b);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_next_bitset_pos);
        try self.a.test_rr32(.rax, .rax);
        const j_single = try self.a.jcc_rel32(.s);
        try self.a.mov_rr32(.r9, .rax);
        try self.emit_choice_iter_bitset_push_cp(inst, abs_pc);
        self.a.patch_rel32(j_single, self.a.pos());
    }

    fn emit_emit_action(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        try self.a.mov_rm64(.r8, .rbx, off_orows);
        try self.a.test_rr64(.r8, .r8);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rax, .rbx, off_nasg);
        try self.a.alu_rm32(.cmp, .rax, .rbx, off_nvars);
        const j2 = try self.a.jcc_rel32(.ne);
        // Zero-copy stuttering fast-path: if no slot differed from cur_slots and stutter_ok != 0.
        try self.a.alu_mi32(.cmp, .rbx, off_nxt_dirty, 0);
        const j_dirty1 = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.cmp, .rbx, off_stutter_ok, 0);
        const j_dirty2 = try self.a.jcc_rel32(.e);
        try self.a.alu_mi32(.add, .rbx, off_stutter_cnt, 1);
        const j_stutter = try self.a.jmp_rel32();

        const dirty_pos = self.a.pos();
        self.a.patch_rel32(j_dirty1, dirty_pos);
        self.a.patch_rel32(j_dirty2, dirty_pos);
        var j_dup: u32 = 0;
        if (sc.total_slots <= 64) {
            try self.a.mov_rm64(.r10, .rbx, off_dense_bits);
            try self.a.test_rr64(.r10, .r10);
            const j_nd = try self.a.jcc_rel32(.e);
            self.a.patch_rel32(try self.a.call_rel32(), self.shared_dense_check_pos);
            try self.a.test_rr32(.rax, .rax);
            const j_new = try self.a.jcc_rel32(.e);
            try self.a.alu_mi32(.add, .rbx, off_stutter_cnt, 1);
            j_dup = try self.a.jmp_rel32();
            const em_pos = self.a.pos();
            self.a.patch_rel32(j_nd, em_pos);
            self.a.patch_rel32(j_new, em_pos);
        }
        try self.a.mov_rm64(.rdx, .r8, al_off_len);
        try self.a.mov_rm32(.rcx, .rbx, off_stride);
        try self.a.lea64_sib(.r11, .rdx, .rcx, 0, 0);
        try self.a.alu_rm64(.cmp, .r11, .r8, al_off_cap);
        const j3 = try self.a.jcc_rel32(.a);
        try self.a.mov_rm64(.r9, .rbx, off_acts);
        try self.a.mov_rm64(.r10, .r9, al_off_len);
        try self.a.alu_rm64(.cmp, .r10, .r9, al_off_cap);
        const j4 = try self.a.jcc_rel32(.ae);

        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.rdi, .r8, al_off_ptr);
        try self.a.lea64_sib(.rdi, .rdi, .rdx, 2, 0);
        try self.a.mov_rm64(.rsi, .rbx, off_nxtp);
        try self.emit_copy_dwords_fixed(.rdi, 0, .rsi, 0, sc.total_slots);
        try self.a.mov_mr64(.r8, al_off_len, .r11);

        try self.a.mov_rm64(.rdi, .r9, al_off_ptr);
        try self.a.mov_rm32(.rax, .rbx, off_actid);
        try self.a.mov_mr32_sib(.rdi, .r10, 2, 0, .rax);
        try self.a.alu_ri64(.add, .r10, 1);
        try self.a.mov_mr64(.r9, al_off_len, .r10);
        self.a.patch_rel32(j_stutter, self.a.pos());
        if (j_dup != 0) self.a.patch_rel32(j_dup, self.a.pos());
        try self.emit_emit_action_finish(abs_pc);
        self.a.patch_rel32(j1, self.a.pos());
        try self.emit_emit_action_enabled(abs_pc, rel);
        for ([_]u32{ j2, j3, j4 }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
        }
    }

    fn emit_emit_action_finish(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_action_done_pos > 0);
        assert(self.shared_guard_fail_pos > 0);
        try self.a.mov_rm32(.rax, .rbx, off_cp);
        try self.a.mov_rm32(.r10, .rbx, off_nvars);
        try self.a.mov_rm64(.r8, .rbx, off_vm);
        const drop_lp = self.a.pos();
        try self.a.test_rr32(.rax, .rax);
        const j_done = try self.a.jcc_rel32(.e);
        try self.a.lea32(.rcx, .rax, -1);
        try self.a.imul_rri32(.rdx, .rcx, cp_size);
        try self.a.alu_rr64(.add, .rdx, .r8);
        try self.a.alu_rm32(.cmp, .r10, .rdx, vm_off_cps + cp_off_trail);
        const j_bt = try self.a.jcc_rel32(.ne);
        try self.a.mov_rr32(.rax, .rcx);
        const j_again = try self.a.jmp_rel32();
        self.a.patch_rel32(j_again, drop_lp);
        self.a.patch_rel32(j_done, self.a.pos());
        try self.a.mov_mr32(.rbx, off_cp, .rax);
        self.a.patch_rel32(try self.a.jmp_rel32(), self.exit_action_done_pos);
        self.a.patch_rel32(j_bt, self.a.pos());
        try self.a.mov_mr32(.rbx, off_cp, .rax);
        try self.a.mov_ri32(.rsi, abs_pc);
        self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_guard_fail_pos);
    }

    fn emit_emit_action_enabled(
        self: *JitCompiler,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.exit_epilogue_pos > 0 and self.shared_guard_fail_pos > 0);
        try self.a.mov_rm32(.rax, .rbx, off_en_mode);
        try self.a.test_rr32(.rax, .rax);
        const j_tb1 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rax, 2);
        const j_plain = try self.a.jcc_rel32(.e);
        // enabled_mode == 1: enabled_vars covers all n_vars slots!
        try self.a.mov_rm32(.rax, .rbx, off_nasg);
        try self.a.alu_rm32(.cmp, .rax, .rbx, off_nvars);
        const j_tb2 = try self.a.jcc_rel32(.ne);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm32(.rcx, .rbx, off_stride);
        try self.a.test_rr32(.rcx, .rcx);
        const j_stut0 = try self.a.jcc_rel32(.e);
        try self.a.mov_rr64(.rdi, .r12);
        try self.a.mov_rm64(.rsi, .rbx, off_nxtp);
        try self.a.repe_cmpsd();
        const j_changed = try self.a.jcc_rel32(.ne);
        // Stuttering step: backtrack (or finish false if cp == 0).
        self.a.patch_rel32(j_stut0, self.a.pos());
        try self.a.alu_mi32(.cmp, .rbx, off_cp, 0);
        const j_done = try self.a.jcc_rel32(.e);
        self.a.patch_rel32(j_done, self.exit_action_done_pos);
        try self.a.mov_ri32(.rsi, abs_pc);
        const j_gf = try self.a.jmp_rel32();
        self.a.patch_rel32(j_gf, self.shared_guard_fail_pos);

        // Changed (or enabled_plain): return bool_v = true immediately!
        const hit_pos = self.a.pos();
        self.a.patch_rel32(j_plain, hit_pos);
        self.a.patch_rel32(j_changed, hit_pos);
        try self.a.mov_mi32(.rbx, off_otag, rt.out_bool);
        try self.a.mov_mi32(.rbx, off_oval, 1);
        const j_ep = try self.a.jmp_rel32();
        self.a.patch_rel32(j_ep, self.exit_epilogue_pos);

        try self.push_cold_at(.tier_b_action, j_tb1, abs_pc, rel);
        try self.push_cold_at(.tier_b_action, j_tb2, abs_pc, rel);
    }

    fn emit_unchanged_var(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (self.schema == null or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.rax, bit);
        try self.a.test_mr64(.rbx, off_nmask, .rax);
        const j_dup = try self.a.jcc_rel32(.ne);
        try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .rax);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
    }

    fn emit_unchanged_mask(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (self.schema == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const mask: u64 = @as(u64, inst.a) | (@as(u64, inst.b) << 16);
        try self.a.mov_ri64(.rax, mask);
        try self.a.test_mr64(.rbx, off_nmask, .rax);
        const j1 = try self.a.jcc_rel32(.ne);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .rax);
        try self.a.alu_mi32(.cmp, .rbx, off_cp, 0);
        const j_cp = try self.a.jcc_rel32(.ne);
        try self.a.alu_mi32(.add, .rbx, off_nasg, @intCast(@popCount(mask)));
        const j_done = try self.a.jmp_rel32();
        self.a.patch_rel32(j_cp, self.a.pos());
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        var rem = mask;
        var off: i32 = 0;
        while (rem != 0) : (off += 1) {
            const vi: u8 = @intCast(@ctz(rem));
            rem &= rem - 1;
            try self.a.mov_mi8_sib(.r8, .rdx, 0, off, vi);
        }
        try self.a.alu_ri32(.add, .rdx, off);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        self.a.patch_rel32(j_done, self.a.pos());
        try self.push_cold_at(.tier_b_action, j1, abs_pc, rel);
    }

    fn emit_nxt_bitset_bit_op(
        self: *JitCompiler,
        start_b: i32,
        is_del: bool,
    ) error{OutOfMemory}!void {
        assert(start_b >= 0 and self.code.len > 0);
        try self.a.mov_rr32(.r8, .rcx);
        try self.a.shift_ri32(.shr, .r8, 5);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.mov_ri32(.rsi, 1);
        try self.a.shl_cl32(.rsi);
        try self.a.mov_rm64(.r10, .rbx, off_nxtp);
        try self.a.mov_rm32_sib(.rax, .r10, .r8, 2, start_b);
        if (is_del) {
            try self.a.not_r32(.rsi);
            try self.a.alu_rr32(.and_op, .rax, .rsi);
        } else {
            try self.a.alu_rr32(.or_op, .rax, .rsi);
        }
        try self.a.mov_mr32_sib(.r10, .r8, 2, start_b, .rax);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
    }

    fn emit_set_cup_diff_cached(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and (inst.op == .set_cup or inst.op == .set_diff));
        assert(inst.flags <= 1);
        try self.flush_tos();
        const cop: u8 = if (inst.flags == 1)
            (if (inst.op == .set_cup)
                packed_row.WorkerOpCache.op_cup_elem
            else
                packed_row.WorkerOpCache.op_diff_elem)
        else
            (if (inst.op == .set_cup)
                packed_row.WorkerOpCache.op_cup
            else
                packed_row.WorkerOpCache.op_diff);
        const op_term: u32 = @as(u32, cop) *% packed_row.WorkerOpCache.hash_mul_op;
        try self.a.mov_rm64(.r9, .rbx, off_op_cache);
        try self.a.test_rr64(.r9, .r9);
        const j1 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rax, .r13, -8);
        try self.a.mov_rm32(.rcx, .r13, -4);
        try self.a.mov_rr32(.rdx, .rax);
        try self.a.alu_rr32(.or_op, .rdx, .rcx);
        try self.a.test_rr32(.rdx, .rdx);
        const j2 = try self.a.jcc_rel32(.s);
        try self.a.imul_rri32(.r8, .rax, @bitCast(packed_row.WorkerOpCache.hash_mul_a));
        try self.a.imul_rri32(.rdx, .rcx, @bitCast(packed_row.WorkerOpCache.hash_mul_b));
        try self.a.alu_rr32(.xor_op, .r8, .rdx);
        try self.a.alu_ri32(.xor_op, .r8, @bitCast(op_term));
        try self.a.mov_rr32(.rdx, .r8);
        try self.a.shift_ri32(.shr, .rdx, 16);
        try self.a.alu_rr32(.xor_op, .r8, .rdx);
        try self.a.alu_ri32(.and_op, .r8, @intCast(packed_row.WorkerOpCache.mask));
        try self.a.shift_ri32(.shl, .r8, 4);
        try self.a.lea64_sib(.r9, .r9, .r8, 0, 0);
        try self.a.cmp_mi8(.r9, 12, cop);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.alu_rm32(.cmp, .rax, .r9, 0);
        const j4 = try self.a.jcc_rel32(.ne);
        try self.a.alu_rm32(.cmp, .rcx, .r9, 4);
        const j5 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .r9, 8);
        try self.a.mov_mr32(.r13, -8, .rax);
        try self.a.alu_ri64(.sub, .r13, 4);
        const j_ok = try self.a.jmp_rel32();
        const miss_pos = self.a.pos();
        for ([_]u32{ j1, j2, j3, j4, j5 }) |jp| self.a.patch_rel32(jp, miss_pos);
        try self.emit_tier_a_u32_stack(
            @intFromPtr(&rt.jit_op_binary_stdlib),
            @as(u32, @intFromEnum(inst.op)) | (@as(u32, inst.flags) << 8),
            abs_pc,
        );
        self.a.patch_rel32(j_ok, self.a.pos());
    }

    fn emit_bitset_nxt_upd(self: *JitCompiler, inst: Inst, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.code.len > 0);
        if (inst.flags == 3) return;
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const vi = inst.a;
        if (vi >= sc.n_vars or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        if (inst.flags == 1) {
            const bit: u64 = @as(u64, 1) << @intCast(vi);
            try self.a.mov_ri64(.r10, bit);
            try self.a.test_mr64(.rbx, off_nmask, .r10);
            const j_dup = try self.a.jcc_rel32(.ne);
            self.a.patch_rel32(j_dup, self.exit_fallback_pos);
            try self.emit_ensure_nxt_copied();
            try self.a.mov_ri64(.r10, bit);
            try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
            try self.a.mov_rm32(.rdx, .rbx, off_nasg);
            try self.a.mov_rm64(.r8, .rbx, off_trail);
            try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
            try self.a.alu_ri32(.add, .rdx, 1);
            try self.a.mov_mr32(.rbx, off_nasg, .rdx);
            return;
        }
        const univ = sc.bitset_univ_of_var(vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (univ.perm_to_bit.len == 0) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const is_filter = inst.flags >= 4;
        const is_del = (inst.flags & 2) != 0;
        var j_slow: [4]u32 = undefined;
        var n_slow: usize = 0;
        var j_false: u32 = 0;
        if (is_filter) {
            try self.a.mov_rm32(.rax, .r13, -4);
            try self.a.alu_ri32(.cmp, .rax, 1);
            j_slow[n_slow] = try self.a.jcc_rel32(.a);
            n_slow += 1;
            try self.a.test_rr32(.rax, .rax);
            j_false = try self.a.jcc_rel32(.e);
            try self.a.mov_rm32(.rax, .r14, @as(i32, inst.b) * 4);
        } else {
            try self.a.mov_rm32(.rax, .r13, -4);
        }
        try self.a.alu_ri32(.cmp, .rax, @intCast(univ.perm_to_bit.len));
        j_slow[n_slow] = try self.a.jcc_rel32(.ae);
        n_slow += 1;
        try self.a.mov_ri64(.r11, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.mov_rm16_zx_sib(.rcx, .r11, .rax, 1, 0);
        try self.a.alu_ri32(.cmp, .rcx, packed_row.BitsetUniv.bit_none);
        j_slow[n_slow] = try self.a.jcc_rel32(.e);
        n_slow += 1;
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.emit_nxt_bitset_bit_op(start_b, is_del);
        if (j_false != 0) self.a.patch_rel32(j_false, self.a.pos());
        try self.a.alu_ri64(.sub, .r13, 4);
        const j_ok = try self.a.jmp_rel32();
        const slow_pos = self.a.pos();
        for (j_slow[0..n_slow]) |jp| self.a.patch_rel32(jp, slow_pos);
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        self.a.patch_rel32(j_ok, self.a.pos());
    }

    fn emit_assign_set_add(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (inst.flags >= 4 or inst.a >= sc.n_vars or inst.a >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const is_const = (inst.flags & 1) != 0;
        const is_del = (inst.flags & 2) != 0;
        if (!is_const) return self.emit_assign_set_add_dyn(sc, inst.a, is_del, abs_pc, rel);
        if (inst.b == packed_row.BitsetUniv.bit_none) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(inst.a);
        try self.a.mov_ri64(.r10, bit);
        try self.a.test_mr64(.rbx, off_nmask, .r10);
        const j_dup = try self.a.jcc_rel32(.ne);
        const slot_off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, inst.b >> 5)) * 4;
        const bmask: u32 = @as(u32, 1) << @intCast(inst.b & 31);
        try self.a.mov_rm32(.rax, .r12, slot_off);
        try self.a.mov_rr32(.r8, .rax);
        if (is_del) {
            try self.a.alu_ri32(.and_op, .r8, @bitCast(~bmask));
        } else {
            try self.a.alu_ri32(.or_op, .r8, @bitCast(bmask));
        }
        try self.a.alu_rr32(.cmp, .rax, .r8);
        const j_same = try self.a.jcc_rel32(.e);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.r9, .rbx, off_nxtp);
        try self.a.mov_mr32(.r9, slot_off, .r8);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        self.a.patch_rel32(j_same, self.a.pos());
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(inst.a));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        try self.push_cold_at(.tier_b_action, j_dup, abs_pc, rel);
    }

    fn emit_assign_set_add_dyn(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        is_del: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and vi < sc.n_vars);
        const univ = sc.bitset_univ_of_var(vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (univ.perm_to_bit.len == 0) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.r10, bit);
        try self.a.test_mr64(.rbx, off_nmask, .r10);
        const j1 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.s);
        try self.a.alu_ri32(.cmp, .rax, @intCast(univ.perm_to_bit.len));
        const j3 = try self.a.jcc_rel32(.ae);
        try self.a.mov_ri64(.r8, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.mov_rm16_zx_sib(.rcx, .r8, .rax, 1, 0);
        try self.a.alu_ri32(.cmp, .rcx, packed_row.BitsetUniv.bit_none);
        const j4 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_rr32(.r8, .rcx);
        try self.a.shift_ri32(.shr, .r8, 5);
        try self.a.alu_ri32(.and_op, .rcx, 31);
        try self.a.mov_ri32(.rsi, 1);
        try self.a.shl_cl32(.rsi);
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.a.mov_rm32_sib(.rax, .r12, .r8, 2, start_b);
        try self.a.mov_rr32(.r9, .rax);
        if (is_del) {
            try self.a.not_r32(.rsi);
            try self.a.alu_rr32(.and_op, .r9, .rsi);
        } else {
            try self.a.alu_rr32(.or_op, .r9, .rsi);
        }
        try self.a.alu_rr32(.cmp, .rax, .r9);
        const j_same = try self.a.jcc_rel32(.e);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.r10, .rbx, off_nxtp);
        try self.a.mov_mr32_sib(.r10, .r8, 2, start_b, .r9);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        self.a.patch_rel32(j_same, self.a.pos());
        try self.a.mov_ri64(.r10, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        for ([_]u32{ j1, j2, j3, j4 }) |jp| try self.push_cold_at(.tier_b_action, jp, abs_pc, rel);
    }

    fn emit_assign_nxt_rec(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.flags >= 1 and inst.flags <= 16);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const vi = inst.a;
        const n: usize = inst.flags;
        if (vi >= sc.n_vars or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        var rel_slots: [16]u16 = undefined;
        if (!self.resolve_compound_leaf_slots(sc, sc.var_roots[vi], true, inst.b, n, &rel_slots)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.a.mov_ri64(.r10, bit);
        try self.a.test_mr64(.rbx, off_nmask, .r10);
        try self.push_cold_at(.tier_b_action, try self.a.jcc_rel32(.ne), abs_pc, rel);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        try self.a.mov_rm64(.r9, .rbx, off_nxtp);
        if (start_b != 0) try self.a.alu_ri64(.add, .r9, start_b);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - k) * 4));
            try self.a.mov_rm32(.rax, .r13, stk_off);
            try self.a.test_rr32(.rax, .rax);
            const jc1 = try self.a.jcc_rel32(.s);
            try self.a.alu_rm32(.cmp, .rax, .rbx, off_p2l_len);
            const jc2 = try self.a.jcc_rel32(.ae);
            try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
            try self.a.mov_rm32_sib(.rsi, .r8, .rax, 2, 0);
            try self.a.alu_ri32(.cmp, .rsi, -1);
            const jc3 = try self.a.jcc_rel32(.e);
            const st_pos = self.a.pos();
            try self.a.mov_mr32(.r9, @as(i32, rel_slots[k]) * 4, .rsi);
            for ([_]u32{ jc1, jc2, jc3 }) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_intern_assign_rec,
                    .patch_pos = jp,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = st_pos,
                    .aux = @as(u64, @as(u32, @bitCast(stk_off))),
                    .aux2 = vi,
                    .aux3 = @intCast(start_b),
                });
            }
        }
        try self.a.alu_ri64(.sub, .r13, @intCast(n * 4));
        try self.a.mov_ri64(.r10, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .r10);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
    }

    fn emit_assign_nxt_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        dup_cold: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and vi < sc.n_vars);
        assert(sc.nodes[sc.var_roots[vi]].kind == .leaf);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.rcx, bit);
        try self.a.test_mr64(.rbx, off_nmask, .rcx);
        const j1 = try self.a.jcc_rel32(.ne);
        try self.tos_load_1(.rax);
        try self.a.test_rr32(.rax, .rax);
        const j2 = try self.a.jcc_rel32(.s);
        try self.a.alu_rm32(.cmp, .rax, .rbx, off_p2l_len);
        const j3 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm64(.r8, .rbx, off_p2l_ptr);
        try self.a.mov_rm32_sib(.rsi, .r8, .rax, 2, 0);
        try self.a.alu_ri32(.cmp, .rsi, -1);
        const j4 = try self.a.jcc_rel32(.e);
        const store_pos = self.a.pos();
        try self.tos_pop_1_commit();
        const slot_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.a.alu_rm32(.cmp, .rsi, .r12, slot_b);
        const j_same = try self.a.jcc_rel32(.e);
        try self.a.mov_rr32(.r8, .rsi);
        try self.emit_ensure_nxt_copied();
        try self.a.mov_rm64(.r9, .rbx, off_nxtp);
        try self.a.mov_mr32(.r9, slot_b, .r8);
        try self.a.mov_mi32(.rbx, off_nxt_dirty, 1);
        self.a.patch_rel32(j_same, self.a.pos());
        try self.a.mov_ri64(.rcx, bit);
        try self.a.alu_mr64(.or_op, .rbx, off_nmask, .rcx);
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r8, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r8, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        try self.push_cold(.{
            .kind = dup_cold,
            .patch_pos = j1,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .tos_in = tos_in,
        });
        for ([_]u32{ j2, j3, j4 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_intern_assign,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = store_pos,
                .aux = vi,
                .tos_in = tos_in,
            });
        }
    }

    fn emit_assign_nxt(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (self.schema) |sc| {
            if (vi >= sc.n_vars or sc.nodes[sc.var_roots[vi]].kind != .leaf) {
                return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
            }
            return self.emit_assign_nxt_leaf(sc, vi, .tier_b_action, abs_pc, rel);
        }
        if (vi >= general_ir.max_mask_vars) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.a.mov_rm64(.r8, .rbx, off_nxtb);
        try self.a.alu_mi32(.cmp, .r8, @as(i32, vi) * 4, -1);
        const j_dup = try self.a.jcc_rel32(.ne);
        if (tos_in == 0) {
            try self.a.alu_ri64(.sub, .r13, 4);
            try self.a.mov_rm32(.rax, .r13, 0);
            try self.a.mov_mr32(.r8, @as(i32, vi) * 4, .rax);
        } else {
            try self.a.mov_mr32(.r8, @as(i32, vi) * 4, .r10);
            self.tos_depth = 0;
        }
        try self.a.mov_rm32(.rdx, .rbx, off_nasg);
        try self.a.mov_rm64(.r9, .rbx, off_trail);
        try self.a.mov_mi8_sib(.r9, .rdx, 0, 0, @intCast(vi));
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_nasg, .rdx);
        try self.push_cold(.{
            .kind = .tier_b_action,
            .patch_pos = j_dup,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .tos_in = tos_in,
        });
    }

    // ---------------------------------------------------------------- loops, quantifiers, calls

    fn emit_call_def_memo_probe(
        self: *JitCompiler,
        def_id: u16,
        primed: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and def_id < self.model.rec_defs.len);
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, def_id);
        const helper = if (primed)
            @intFromPtr(&rt.jit_try_call_memo_primed)
        else
            @intFromPtr(&rt.jit_try_call_memo);
        try self.a.call_abs(helper);
        try self.a.mov_rm64(.r13, .rbx, off_sp);
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.alu_ri32(.cmp, .rax, 1);
        const j_miss = try self.a.jcc_rel32(.e);
        const j_err = try self.a.jcc_rel32(.a);
        try self.push_cold_at(.tier_b_call_ret, j_miss, abs_pc, rel);
        try self.push_cold_at(.err_ret, j_err, abs_pc, rel);
    }

    fn emit_call_def_primed(
        self: *JitCompiler,
        def: general_ir.CompiledDef,
        def_id: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(def_id < self.model.rec_defs.len);
        if (def.arity == 0 and def_id < 64) {
            try self.a.alu_mi32(.cmp, .rbx, off_pdepth, 0);
            const j1 = try self.a.jcc_rel32(.ne);
            try self.a.mov_rm64(.r8, .rbx, off_vm);
            const bit: u64 = @as(u64, 1) << @intCast(def_id);
            try self.a.mov_ri64(.rax, bit);
            try self.a.test_mr64(.r8, vm_off_call0_pmask, .rax);
            const j2 = try self.a.jcc_rel32(.e);
            try self.a.mov_rm32(.rax, .r8, vm_off_call0_primed + @as(i32, def_id) * 4);
            try self.emit_stack_push_eax();
            try self.push_cold_at(.tier_b_call_ret, j1, abs_pc, rel);
            if (!def.is_pure) {
                try self.push_cold_at(.tier_b_call_ret, j2, abs_pc, rel);
                return;
            }
            const j_done = try self.a.jmp_rel32();
            self.a.patch_rel32(j2, self.a.pos());
            try self.emit_call_def_memo_probe(def_id, true, abs_pc, rel);
            self.a.patch_rel32(j_done, self.a.pos());
            return;
        }
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }

    fn emit_call_def(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        try self.flush_tos();
        if (inst.a >= self.model.rec_defs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
        }
        const def = self.model.rec_defs[inst.a];
        if (inst.flags != 0) {
            return self.emit_call_def_primed(def, inst.a, abs_pc, rel);
        }
        if (def.arity == 0 and inst.a < 64) {
            try self.a.alu_mi32(.cmp, .rbx, off_pdepth, 0);
            const j1 = try self.a.jcc_rel32(.ne);
            const bit: u64 = @as(u64, 1) << @intCast(inst.a);
            try self.a.mov_ri64(.rax, bit);
            try self.a.test_mr64(.rbx, off_call0m, .rax);
            const j2 = try self.a.jcc_rel32(.e);
            try self.a.mov_rm64(.r8, .rbx, off_vm);
            try self.a.mov_rm32(.rax, .r8, vm_off_call0 + @as(i32, inst.a) * 4);
            try self.emit_stack_push_eax();
            try self.push_cold_at(.tier_b_call_ret, j1, abs_pc, rel);
            if (!def.is_pure) {
                try self.push_cold_at(.tier_b_call_ret, j2, abs_pc, rel);
                return;
            }
            const j_done = try self.a.jmp_rel32();
            self.a.patch_rel32(j2, self.a.pos());
            try self.emit_call_def_memo_probe(inst.a, false, abs_pc, rel);
            self.a.patch_rel32(j_done, self.a.pos());
            return;
        }
        if (def.is_pure) return self.emit_call_def_memo_probe(inst.a, false, abs_pc, rel);
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }

    fn emit_load_or_call_thunk(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.exit_fallback_pos > 0);
        try self.flush_tos();
        if (inst.b >= self.unit_len or rel + 1 >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
        }
        try self.a.mov_rm32(.rax, .r14, @as(i32, inst.a) * 4);
        try self.a.alu_ri32(.cmp, .rax, -1);
        const j_miss = try self.a.jcc_rel32(.e);
        try self.emit_stack_push_eax();
        const j_done = try self.a.jmp_rel32();

        self.a.patch_rel32(j_miss, self.a.pos());
        try self.a.mov_rm32(.rcx, .rbx, off_tp);
        try self.a.alu_ri32(.cmp, .rcx, @intCast(general_ir.max_vm_thunks));
        self.a.patch_rel32(try self.a.jcc_rel32(.ae), self.exit_fallback_pos);
        try self.a.mov_rm64(.r8, .rbx, off_vm);
        try self.a.lea64_sib(.r8, .r8, .rcx, 2, vm_off_thunk_ret);
        try self.a.mov_mi32(.r8, 0, @bitCast(abs_pc + 1));
        try self.a.alu_ri32(.add, .rcx, 1);
        try self.a.mov_mr32(.rbx, off_tp, .rcx);
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_rel32(j_done, self.a.pos());
    }

    fn emit_ret_thunk(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        try self.flush_tos();
        try self.a.mov_rm32(.rcx, .rbx, off_tp);
        try self.a.alu_ri32(.sub, .rcx, 1);
        try self.a.mov_mr32(.rbx, off_tp, .rcx);
        try self.a.mov_rm64(.r8, .rbx, off_vm);
        try self.a.mov_rm32_sib(.rax, .r8, .rcx, 2, vm_off_thunk_ret);
        try self.a.mov_rm64(.r9, .rbx, off_p2o);
        try self.a.mov_rm32_sib(.rax, .r9, .rax, 2, 0);
        try self.a.alu_rm64(.add, .rax, .rbx, off_cbase);
        try self.a.jmp_r(.rax);
    }

    const LoopMode = enum(u8) { quant, iter, choose };

    fn emit_pair_loop_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.op == .pair_quant_init or inst.op == .pair_iter_push);
        if (inst.b >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        const is_quant = inst.op == .pair_quant_init;
        const is_fa: u32 = if (is_quant) (inst.flags & 1) else 0;
        const slot_flags: u32 = @as(u32, inst.a) | (is_fa << 16);
        try self.flush_tos();
        try self.a.mov_rm32(.rsi, .r13, -4);
        try self.a.mov_rm32(.rdx, .r13, -8);
        try self.a.alu_ri64(.sub, .r13, 8);
        try self.a.mov_mr64(.rbx, off_sp, .r13);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rcx, slot_flags);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_pair_loop));
        try self.a.mov_rm64(.rbp, .rbx, off_pent);
        try self.a.test_rr32(.rax, .rax);
        const j_started = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rax, 1);
        try self.push_cold_at(.err_ret, try self.a.jcc_rel32(.ne), abs_pc, rel);
        if (is_quant) {
            try self.a.mov_mi32(.r13, 0, is_fa);
            try self.a.alu_ri64(.add, .r13, 4);
        }
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_rel32(j_started, self.a.pos());
    }

    fn emit_loop_op(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        try self.flush_tos();
        switch (inst.op) {
            .quant_init => try self.emit_quant_init(inst, abs_pc, rel, .quant),
            .iter_push => try self.emit_quant_init(inst, abs_pc, rel, .iter),
            .choose_init => try self.emit_quant_init(inst, abs_pc, rel, .choose),
            .quant_init_bitset => try self.emit_quant_init_bitset(inst, abs_pc, rel, true),
            .iter_push_bitset => try self.emit_quant_init_bitset(inst, abs_pc, rel, false),
            .quant_next => try self.emit_quant_next(inst, abs_pc, rel),
            .choose_next => try self.emit_choose_next(inst, abs_pc, rel),
            .iter_next => try self.emit_iter_next(inst, abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_zero_lf_flags(
        self: *JitCompiler,
        is_intv: u8,
        is_bs: u8,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(is_intv <= 1 and is_bs <= 1 and is_fa <= 1);
        assert(self.code.len > 0);
        try self.a.mov_mi8(.rsi, lf_off_intv, is_intv);
        try self.a.mov_mi8(.rsi, lf_off_bitset, is_bs);
        try self.a.mov_mi8(.rsi, lf_off_pair, 0);
        try self.a.mov_mi8(.rsi, lf_off_seq, 0);
        try self.a.mov_mi8(.rsi, lf_off_seq_rev, 0);
        try self.a.mov_mi8(.rsi, lf_off_fcn_dom, 0);
        try self.a.mov_mi8(.rsi, lf_off_rec_dom, 0);
        try self.a.mov_mi8(.rsi, lf_off_forall, is_fa);
        try self.a.mov_mi8(.rsi, lf_off_arity, 0);
    }

    fn emit_quant_init_intv(
        self: *JitCompiler,
        inst: Inst,
        is_fa: u8,
        j_intv: u32,
    ) error{OutOfMemory}![3]u32 {
        assert(is_fa <= 1 and j_intv > 0);
        assert(self.code.len > 0);
        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.mov_rm64(.rax, .r8, entry_off_i);
        try self.a.mov_rm32(.rcx, .r8, entry_off_a);
        try self.a.mov_rm32(.rdx, .r8, entry_off_b);
        try self.a.shift_ri64(.shl, .rdx, 32);
        try self.a.alu_rr64(.or_op, .rcx, .rdx);
        try self.a.alu_rr64(.cmp, .rcx, .rax);
        const j_empty2 = try self.a.jcc_rel32(.l);
        try self.a.lea64(.rdx, .rax, 1024);
        try self.a.alu_ri64(.cmp, .rdx, @intCast(small_int_count));
        const j5 = try self.a.jcc_rel32(.ae);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.lea32(.rdi, .rax, @intCast(small_int_zero));
        try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rdi);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.emit_zero_lf_flags(1, 0, is_fa);
        try self.a.mov_rm32(.rdi, .rbx, off_lbase);
        try self.a.alu_ri32(.add, .rdi, @intCast(inst.a));
        try self.a.mov_mr16(.rsi, lf_off_slot, .rdi);
        try self.a.mov_mr64(.rsi, lf_off_cur_i, .rax);
        try self.a.mov_mr64(.rsi, lf_off_hi_i, .rcx);
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
        const j_done2 = try self.a.jmp_rel32();
        return .{ j_empty2, j5, j_done2 };
    }

    fn emit_loop_empty_exit(
        self: *JitCompiler,
        mode: LoopMode,
        is_fa: u8,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(is_fa <= 1);
        switch (mode) {
            .quant => {
                try self.a.mov_mi32(.r13, -4, is_fa);
                try self.emit_jump_to_rel(rel, inst.b);
            },
            .iter => {
                try self.a.alu_ri64(.sub, .r13, 4);
                try self.emit_jump_to_rel(rel, inst.b);
            },
            .choose => try self.push_cold_at(.eval_failed, try self.a.jmp_rel32(), abs_pc, rel),
        }
    }

    fn emit_push_set_loop_frame(
        self: *JitCompiler,
        slot_a: u16,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(is_fa <= 1 and self.code.len > 0);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.emit_zero_lf_flags(0, 0, is_fa);
        try self.a.mov_rm32(.rdi, .rbx, off_lbase);
        try self.a.alu_ri32(.add, .rdi, @intCast(slot_a));
        try self.a.mov_mr16(.rsi, lf_off_slot, .rdi);
        try self.a.mov_mr32(.rsi, lf_off_set_c, .r10);
        try self.a.mov_mi32(.rsi, lf_off_idx, 0);
        try self.a.mov_mr32(.rsi, lf_off_len, .rcx);
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
    }

    fn emit_domain_loop_tuple(
        self: *JitCompiler,
        inst: Inst,
        is_fa: u8,
        j_tup: u32,
    ) error{OutOfMemory}![2]u32 {
        assert(is_fa <= 1 and j_tup > 0);
        self.a.patch_rel32(j_tup, self.a.pos());
        try self.a.mov_rm32(.rcx, .r8, entry_off_n);
        try self.a.test_rr32(.rcx, .rcx);
        const j_empty2 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_mi32(.r14, @as(i32, inst.a) * 4, small_int_zero + 1);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.emit_zero_lf_flags(1, 0, is_fa);
        try self.a.mov_rm32(.rdi, .rbx, off_lbase);
        try self.a.alu_ri32(.add, .rdi, @intCast(inst.a));
        try self.a.mov_mr16(.rsi, lf_off_slot, .rdi);
        try self.a.mov_ri64(.rax, 1);
        try self.a.mov_mr64(.rsi, lf_off_cur_i, .rax);
        try self.a.mov_mr64(.rsi, lf_off_hi_i, .rcx);
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
        return .{ j_empty2, try self.a.jmp_rel32() };
    }

    fn emit_domain_loop_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(is_fa <= 1);
        try self.a.alu_mi32(.cmp, .rbx, off_lp, @intCast(general_ir.max_vm_loops));
        const j1 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.mov_rr32(.r10, .rax);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_tuple);
        const j_tup = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_fcn);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm8_zx(.rcx, .r8, entry_off_deep);
        try self.a.test_rr32(.rcx, .rcx);
        const j4 = try self.a.jcc_rel32(.e);
        try self.a.mov_rm32(.rcx, .r8, entry_off_n);
        try self.a.test_rr32(.rcx, .rcx);
        const j_empty1 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.mov_rm32_sib(.rsi, .r9, .rdx, 2, 0);
        try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rsi);
        try self.emit_push_set_loop_frame(inst.a, is_fa);
        try self.a.mov_mi8(.rsi, lf_off_fcn_dom, 1);
        const j_done1 = try self.a.jmp_rel32();

        const tup_j = try self.emit_domain_loop_tuple(inst, is_fa, j_tup);
        self.a.patch_rel32(j_empty1, self.a.pos());
        self.a.patch_rel32(tup_j[0], self.a.pos());
        try self.emit_loop_empty_exit(mode, is_fa, inst, abs_pc, rel);
        self.a.patch_rel32(j_done1, self.a.pos());
        self.a.patch_rel32(tup_j[1], self.a.pos());
        for ([_]u32{ j1, j3, j4 }) |jp| try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
    }

    fn emit_quant_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const is_dom = (inst.flags & domain_loop_flag) != 0;
        const is_fa: u8 = if (mode == .quant) (inst.flags & 1) else 0;
        const arity: u8 = if (mode == .quant)
            ((inst.flags & ~domain_loop_flag) >> 1)
        else
            (inst.flags & ~domain_loop_flag);
        if (arity != 0 or (mode != .choose and inst.b >= self.unit_len)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        if (is_dom) return self.emit_domain_loop_init(inst, abs_pc, rel, mode, is_fa);
        try self.a.alu_mi32(.cmp, .rbx, off_lp, @intCast(general_ir.max_vm_loops));
        const j1 = try self.a.jcc_rel32(.ae);
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.mov_rr32(.r10, .rax);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm8_zx(.rdx, .r8, entry_off_tag);
        try self.a.alu_ri32(.cmp, .rdx, tag_interval);
        const j_intv = try self.a.jcc_rel32(.e);
        try self.a.alu_ri32(.cmp, .rdx, tag_set_enum);
        const j3 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .r8, entry_off_b);
        try self.a.test_rr32(.rcx, .rcx);
        const j4 = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .r8, entry_off_n);
        try self.a.test_rr32(.rcx, .rcx);
        const j_empty1 = try self.a.jcc_rel32(.e);
        try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.mov_rm32_sib(.rsi, .r9, .rdx, 2, 0);
        try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rsi);
        try self.emit_push_set_loop_frame(inst.a, is_fa);
        const j_done1 = try self.a.jmp_rel32();

        const iv = try self.emit_quant_init_intv(inst, is_fa, j_intv);
        self.a.patch_rel32(j_empty1, self.a.pos());
        self.a.patch_rel32(iv[0], self.a.pos());
        try self.emit_loop_empty_exit(mode, is_fa, inst, abs_pc, rel);
        self.a.patch_rel32(j_done1, self.a.pos());
        self.a.patch_rel32(iv[2], self.a.pos());
        for ([_]u32{ j1, j3, j4, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
        }
    }

    fn emit_quant_init_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        is_quant: bool,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        };
        const pc = self.pcode orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        };
        const is_fa: u8 = if (is_quant) (inst.flags & 1) else 0;
        const arity: u8 = if (is_quant) (inst.flags >> 1) else inst.flags;
        if (arity != 0 or inst.b >= self.unit_len or inst.c >= pc.bitset_descs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        const desc = pc.bitset_descs[inst.c];
        if (sc.bitset_univ_of_var(desc.vi) == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.alu_mi32(.cmp, .rbx, off_lp, @intCast(general_ir.max_vm_loops));
        try self.push_cold_at(.tier_b_loop, try self.a.jcc_rel32(.ae), abs_pc, rel);
        const bnd = bitset_mask_bounds(pc, sc, inst.c);
        if (bnd.lo >= bnd.hi) {
            if (is_quant) {
                try self.a.mov_ri32(.rax, is_fa);
                try self.emit_stack_push_eax();
            }
            try self.emit_jump_to_rel(rel, inst.b);
            return;
        }
        try self.a.mov_ri32(.rax, inst.c);
        if (bnd.lo == 0) {
            try self.a.alu_rr32(.xor_op, .rcx, .rcx);
        } else {
            try self.a.mov_ri32(.rcx, bnd.lo * 32);
        }
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_next_bitset_pos);
        try self.a.test_rr32(.rax, .rax);
        const j_ne = try self.a.jcc_rel32(.ns);
        if (is_quant) {
            try self.a.mov_ri32(.rax, is_fa);
            try self.emit_stack_push_eax();
        }
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_rel32(j_ne, self.a.pos());
        try self.a.mov_mr32(.r14, @as(i32, inst.a) * 4, .rdx);
        try self.a.mov_rr32(.r9, .rax);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.emit_zero_lf_flags(0, 1, is_fa);
        try self.a.mov_rm32(.rdi, .rbx, off_lbase);
        try self.a.alu_ri32(.add, .rdi, @intCast(inst.a));
        try self.a.mov_mr16(.rsi, lf_off_slot, .rdi);
        try self.a.mov_mi32(.rsi, lf_off_set_c, inst.c);
        try self.a.mov_mr32(.rsi, lf_off_idx, .r9);
        try self.a.alu_ri32(.add, .rdx, 1);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
    }

    fn emit_advance_tail(
        self: *JitCompiler,
        abs_pc: u32,
        rel: u32,
        loop_target: u32,
        mode: LoopMode,
        j_intv: u32,
        j_bs: u32,
        j_done1: u32,
    ) error{OutOfMemory}!void {
        assert(loop_target < self.unit_len and abs_pc < self.code.len);
        assert(self.code.len > 0);
        const pop_on_more = mode == .quant or mode == .choose;
        self.a.patch_rel32(j_intv, self.a.pos());
        try self.a.mov_rm64(.rcx, .rsi, lf_off_cur_i);
        try self.a.alu_rm64(.cmp, .rcx, .rsi, lf_off_hi_i);
        const j_done2 = try self.a.jcc_rel32(.ge);
        try self.a.alu_ri64(.add, .rcx, 1);
        try self.a.lea64(.r8, .rcx, 1024);
        try self.a.alu_ri64(.cmp, .r8, @intCast(small_int_count));
        try self.push_cold_at(.tier_b_loop, try self.a.jcc_rel32(.ae), abs_pc, rel);
        if (pop_on_more) try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_mr64(.rsi, lf_off_cur_i, .rcx);
        try self.a.alu_ri32(.add, .rcx, @intCast(small_int_zero));
        try self.a.mov_rm16_zx(.rdi, .rsi, lf_off_slot);
        try self.a.mov_rm64(.r8, .rbx, off_all_loc);
        try self.a.mov_mr32_sib(.r8, .rdi, 2, 0, .rcx);
        try self.emit_jump_to_rel(rel, loop_target);

        self.a.patch_rel32(j_bs, self.a.pos());
        try self.a.mov_rr64(.r9, .rsi);
        try self.a.mov_rm32(.rax, .r9, lf_off_set_c);
        try self.a.mov_rm32(.rcx, .r9, lf_off_idx);
        try self.a.alu_ri32(.add, .rcx, 1);
        self.a.patch_rel32(try self.a.call_rel32(), self.shared_next_bitset_pos);
        try self.a.test_rr32(.rax, .rax);
        const j_bs_done = try self.a.jcc_rel32(.s);
        try self.a.mov_mr32(.r9, lf_off_idx, .rax);
        try self.a.mov_rm16_zx(.rdi, .r9, lf_off_slot);
        try self.a.mov_rm64(.r8, .rbx, off_all_loc);
        try self.a.mov_mr32_sib(.r8, .rdi, 2, 0, .rdx);
        if (pop_on_more) try self.a.alu_ri64(.sub, .r13, 4);
        try self.emit_jump_to_rel(rel, loop_target);

        self.a.patch_rel32(j_bs_done, self.a.pos());
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.alu_ri32(.sub, .rdx, 1);
        try self.a.mov_rr64(.rsi, .r9);
        self.a.patch_rel32(j_done1, self.a.pos());
        self.a.patch_rel32(j_done2, self.a.pos());
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
        if (mode == .quant) {
            try self.a.mov_rm8_zx(.rax, .rsi, lf_off_forall);
            try self.a.mov_mr32(.r13, -4, .rax);
        } else if (mode == .choose) {
            try self.push_cold_at(.eval_failed, try self.a.jmp_rel32(), abs_pc, rel);
        }
    }

    fn emit_advance_loop_inline(
        self: *JitCompiler,
        abs_pc: u32,
        rel: u32,
        loop_target: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(loop_target < self.unit_len and abs_pc < self.code.len);
        assert(self.code.len > 0);
        try self.a.cmp_mi8(.rsi, lf_off_arity, 0);
        const j_ar = try self.a.jcc_rel32(.ne);
        try self.a.cmp_mi8(.rsi, lf_off_bitset, 0);
        const j_bs = try self.a.jcc_rel32(.ne);
        try self.a.cmp_mi8(.rsi, lf_off_intv, 0);
        const j_intv = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm8_zx(.rcx, .rsi, lf_off_seq);
        try self.a.mov_rm8_zx(.rdi, .rsi, lf_off_rec_dom);
        try self.a.alu_rr32(.or_op, .rcx, .rdi);
        const j_oth = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm32(.rcx, .rsi, lf_off_idx);
        try self.a.alu_ri32(.add, .rcx, 1);
        try self.a.alu_rm32(.cmp, .rcx, .rsi, lf_off_len);
        const j_done1 = try self.a.jcc_rel32(.ae);
        if (mode == .quant or mode == .choose) try self.a.alu_ri64(.sub, .r13, 4);
        try self.a.mov_mr32(.rsi, lf_off_idx, .rcx);
        try self.a.mov_rm32(.rax, .rsi, lf_off_set_c);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm32(.rax, .r8, entry_off_a);
        try self.a.alu_rr32(.add, .rax, .rcx);
        try self.a.mov_rm32_sib(.rax, .r9, .rax, 2, 0);
        try self.a.cmp_mi8(.rsi, lf_off_pair, 0);
        const j_np = try self.a.jcc_rel32(.e);
        try self.emit_resolve_entry_r8_ids_r9();
        try self.a.mov_rm32(.rdx, .r8, entry_off_a);
        try self.a.mov_rm32_sib(.rax, .r9, .rdx, 2, 4);
        self.a.patch_rel32(j_np, self.a.pos());
        try self.a.mov_rm16_zx(.rdi, .rsi, lf_off_slot);
        try self.a.mov_rm64(.r8, .rbx, off_all_loc);
        try self.a.mov_mr32_sib(.r8, .rdi, 2, 0, .rax);
        try self.emit_jump_to_rel(rel, loop_target);
        try self.emit_advance_tail(abs_pc, rel, loop_target, mode, j_intv, j_bs, j_done1);
        for ([_]u32{ j_ar, j_oth }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, abs_pc, rel);
        }
    }

    fn emit_quant_next(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (inst.a >= self.unit_len or inst.b >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.alu_ri32(.cmp, .rax, 1);
        try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.alu_ri32(.sub, .rdx, 1);
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.a.mov_rm8_zx(.rcx, .rsi, lf_off_forall);
        try self.a.alu_rr32(.cmp, .rax, .rcx);
        const j_cont = try self.a.jcc_rel32(.e);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
        try self.emit_jump_to_rel(rel, inst.a);
        self.a.patch_rel32(j_cont, self.a.pos());
        try self.emit_advance_loop_inline(abs_pc, rel, inst.b, .quant);
    }

    fn emit_choose_next(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (inst.a >= self.unit_len or inst.b >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.mov_rm32(.rax, .r13, -4);
        try self.a.alu_ri32(.cmp, .rax, 1);
        try self.push_cold_at(.eval_failed, try self.a.jcc_rel32(.a), abs_pc, rel);
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.alu_ri32(.sub, .rdx, 1);
        try self.a.test_rr32(.rax, .rax);
        const j_false = try self.a.jcc_rel32(.e);
        try self.a.mov_mr32(.rbx, off_lp, .rdx);
        try self.a.mov_rm32(.rcx, .r14, @as(i32, inst.c) * 4);
        try self.a.mov_mr32(.r13, -4, .rcx);
        try self.emit_jump_to_rel(rel, inst.a);
        self.a.patch_rel32(j_false, self.a.pos());
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.emit_advance_loop_inline(abs_pc, rel, inst.b, .choose);
    }

    fn emit_iter_next(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        if (inst.a >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.mov_rm32(.rdx, .rbx, off_lp);
        try self.a.alu_ri32(.sub, .rdx, 1);
        try self.a.imul_rri32(.rsi, .rdx, lf_size);
        try self.a.alu_rm64(.add, .rsi, .rbx, off_loops);
        try self.emit_advance_loop_inline(abs_pc, rel, inst.a, .iter);
    }

    // ---------------------------------------------------------------- cold stubs

    fn emit_cold_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.shared_err_exit_pos > 0);
        assert(self.code.len > 0);
        var ci: usize = 0;
        while (ci < self.colds.items.len) : (ci += 1) {
            const cs = self.colds.items[ci];
            self.a.patch_rel32(cs.patch_pos, self.a.pos());
            try self.emit_one_cold(cs);
        }
    }

    fn emit_cold_flush_in(self: *JitCompiler, n: u8) error{OutOfMemory}!void {
        assert(n <= 2 and self.code.len > 0);
        if (n == 1) {
            try self.a.mov_mr32(.r13, 0, .r10);
            try self.a.alu_ri64(.add, .r13, 4);
        } else if (n == 2) {
            try self.a.mov_mr32(.r13, 0, .r10);
            try self.a.mov_mr32(.r13, 4, .r11);
            try self.a.alu_ri64(.add, .r13, 8);
        }
    }

    fn emit_cold_reload_out(self: *JitCompiler, n: u8) error{OutOfMemory}!void {
        assert(n <= 2 and self.code.len > 0);
        if (n == 1) {
            try self.a.alu_ri64(.sub, .r13, 4);
            try self.a.mov_rm32(.r10, .r13, 0);
        } else if (n == 2) {
            try self.a.alu_ri64(.sub, .r13, 8);
            try self.a.mov_rm32(.r10, .r13, 0);
            try self.a.mov_rm32(.r11, .r13, 4);
        }
    }

    fn emit_one_cold(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.tos_depth == 0);
        assert(self.code.len > 0);
        switch (cs.kind) {
            .leaf => {
                if (cs.tos_in >= 1) try self.a.mov_mr32(.r13, 0, .r10);
                if (cs.tos_in == 2) try self.a.mov_mr32(.r13, 4, .r11);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rr32(.rsi, .rax);
                try self.a.call_abs(@intFromPtr(&rt.jit_val_of_leaf));
                if (cs.tos_in >= 1) try self.a.mov_rm32(.r10, .r13, 0);
                if (cs.tos_in == 2) try self.a.mov_rm32(.r11, .r13, 4);
                const j = try self.a.jmp_rel32();
                self.a.patch_rel32(j, cs.resume_pos);
            },
            .eval_failed => {
                try self.a.mov_mi32(.rbx, off_otag, rt.out_eval_failed);
                try self.a.mov_ri32(.rsi, cs.abs_pc);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_err_exit_pos);
            },
            .err_ret => {
                try self.a.mov_ri32(.rsi, cs.abs_pc);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_err_exit_pos);
            },
            .guard_fail => {
                try self.a.mov_ri32(.rsi, cs.abs_pc);
                self.a.patch_rel32(try self.a.jmp_rel32(), self.shared_guard_fail_pos);
            },
            .tier_a_load_var, .tier_a_stack_misc => {
                const fn_p = if (cs.kind == .tier_a_load_var)
                    @intFromPtr(&rt.jit_op_load_var)
                else
                    @intFromPtr(&rt.jit_op_stack_misc);
                try self.emit_cold_flush_in(cs.tos_in);
                try self.emit_tier_a_inst_stack(fn_p, @bitCast(cs.aux), cs.abs_pc);
                try self.emit_cold_reload_out(cs.tos_out);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .tier_b_except, .tier_b_action, .tier_b_loop, .tier_b_call_ret => {
                const fn_p = switch (cs.kind) {
                    .tier_b_except => @intFromPtr(&rt.jit_op_except),
                    .tier_b_action => @intFromPtr(&rt.jit_op_action),
                    .tier_b_loop => @intFromPtr(&rt.jit_op_loop),
                    .tier_b_call_ret => @intFromPtr(&rt.jit_op_call_ret),
                    else => unreachable,
                };
                try self.emit_cold_flush_in(cs.tos_in);
                try self.emit_tier_b_direct(fn_p, cs.abs_pc);
            },
            else => try self.emit_one_cold_tier_a(cs),
        }
    }

    fn emit_one_cold_tier_a(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.tos_depth == 0);
        assert(self.code.len > 0);
        switch (cs.kind) {
            .tier_a_eq_push => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rm32(.rsi, .r13, -8);
                try self.a.mov_rm32(.rdx, .r13, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_eq_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                if (cs.aux != 0) try self.a.alu_ri32(.xor_op, .rax, 1);
                try self.a.mov_mr32(.r13, -8, .rax);
                try self.a.alu_ri64(.sub, .r13, 4);
                try self.emit_cold_reload_out(cs.tos_out);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .tier_a_arith => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.emit_tier_a_arith_direct(@enumFromInt(cs.aux), cs.abs_pc);
                try self.emit_cold_reload_out(cs.tos_out);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .tier_a_neg => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rm32(.rsi, .r13, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_neg_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.mov_mr32(.r13, -4, .rax);
                try self.emit_cold_reload_out(cs.tos_out);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .tier_a_field, .tier_a_apply1, .tier_a_mem => try self.emit_one_cold_tier_a_val(cs),
            .tier_a_intern_ev, .tier_a_intern_ev_rec => try self.emit_one_cold_intern(cs),
            .tier_a_intern_assign, .tier_a_intern_assign_rec => try self.emit_one_cold_intern(cs),
            else => try self.emit_one_cold_fused(cs),
        }
    }

    fn emit_one_cold_tier_a_val(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.tos_depth == 0);
        assert(self.code.len > 0);
        try self.emit_cold_flush_in(cs.tos_in);
        switch (cs.kind) {
            .tier_a_field => {
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rm32(.rsi, .r13, -4);
                try self.a.mov_ri32(.rdx, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_field_access));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.mov_mr32(.r13, -4, .rax);
            },
            .tier_a_apply1 => {
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rm32(.rsi, .r13, -8);
                try self.a.mov_rm32(.rdx, .r13, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_fcn_apply1));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.mov_mr32(.r13, -8, .rax);
                try self.a.alu_ri64(.sub, .r13, 4);
            },
            .tier_a_mem => {
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, @intCast(cs.aux));
                try self.a.mov_rm32(.rdx, .r13, -8);
                try self.a.mov_rm32(.rcx, .r13, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_membership));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.mov_mr32(.r13, -8, .rax);
                try self.a.alu_ri64(.sub, .r13, 4);
            },
            else => unreachable,
        }
        try self.emit_cold_reload_out(cs.tos_out);
        self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
    }

    fn emit_one_cold_intern(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and cs.resume_pos > 0);
        assert(self.code.len > 0);
        try self.a.mov_rr64(.rdi, .rbx);
        const is_rec = cs.kind == .tier_a_intern_ev_rec or cs.kind == .tier_a_intern_assign_rec;
        if (!is_rec and cs.tos_in == 1) {
            try self.a.mov_rr32(.rsi, .r10);
        } else {
            const stk_off: i32 = if (is_rec) @bitCast(@as(u32, @truncate(cs.aux))) else -4;
            try self.a.mov_rm32(.rsi, .r13, stk_off);
        }
        if (cs.kind == .tier_a_intern_ev or cs.kind == .tier_a_intern_ev_rec) {
            try self.a.mov_rm64(.r10, .rbx, off_vm);
            try self.a.mov_rm16_zx(.rdx, .r10, vm_off_ev_var);
        } else {
            const vi: u32 = if (cs.kind == .tier_a_intern_assign_rec) cs.aux2 else @intCast(cs.aux);
            try self.a.mov_ri32(.rdx, vi);
        }
        try self.a.call_abs(@intFromPtr(&rt.jit_intern_leaf));
        try self.emit_check_u64_err(cs.abs_pc);
        try self.a.mov_rm64(.r15, .rbx, off_gleaf);
        try self.a.mov_rr32(.rsi, .rax);
        if (cs.kind == .tier_a_intern_ev_rec) {
            try self.a.mov_rm64(.r10, .rbx, off_vm);
            const es_off: i32 = vm_off_ev_slots + @as(i32, @intCast(cs.aux2)) * 2;
            try self.a.mov_rm16_zx(.rdx, .r10, es_off);
            try self.a.mov_rm64(.r9, .rbx, off_ev_dst);
            try self.a.lea64_sib(.r9, .r9, .rdx, 2, 0);
        } else if (cs.kind == .tier_a_intern_assign_rec) {
            try self.a.mov_rm64(.r9, .rbx, off_nxtp);
            if (cs.aux3 != 0) try self.a.alu_ri64(.add, .r9, @intCast(cs.aux3));
        }
        const j = try self.a.jmp_rel32();
        self.a.patch_rel32(j, cs.resume_pos);
    }

    fn emit_one_cold_fused(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.tos_depth == 0);
        assert(self.code.len > 0);
        switch (cs.kind) {
            .fused_add_const_slow => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, cs.aux2);
                try self.a.mov_rm32(.rdx, .r13, -4);
                try self.a.mov_ri32(.rcx, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.mov_mr32(.r13, -4, .rax);
                try self.emit_cold_reload_out(cs.tos_out);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .fused_cmp_slow => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, @intCast(cs.aux));
                try self.a.mov_rm32(.rdx, .r13, -8);
                try self.a.mov_rm32(.rcx, .r13, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.alu_ri64(.sub, .r13, 8);
                try self.a.alu_ri32(.cmp, .rax, @intCast(cs.aux3));
                self.a.patch_rel32(try self.a.jcc_rel32(.e), cs.aux2);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .fused_cmp_const_slow => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, @truncate(cs.aux));
                try self.a.mov_rm32(.rdx, .r13, -4);
                try self.a.mov_ri32(.rcx, @truncate(cs.aux >> 32));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.alu_ri64(.sub, .r13, 4);
                try self.a.alu_ri32(.cmp, .rax, @intCast(cs.aux3));
                self.a.patch_rel32(try self.a.jcc_rel32(.e), cs.aux2);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.resume_pos);
            },
            .fused_eq_slow => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rm32(.rsi, .r13, -8);
                try self.a.mov_rm32(.rdx, .r13, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_eq_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.alu_ri64(.sub, .r13, 8);
                try self.a.test_rr32(.rax, .rax);
                self.a.patch_rel32(try self.a.jcc_rel32(.ne), cs.resume_pos);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.aux2);
            },
            .fused_eq_const_slow => {
                try self.emit_cold_flush_in(cs.tos_in);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_rm32(.rsi, .r13, -4);
                try self.a.mov_ri32(.rdx, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_eq_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.alu_ri64(.sub, .r13, 4);
                try self.a.test_rr32(.rax, .rax);
                self.a.patch_rel32(try self.a.jcc_rel32(.ne), cs.resume_pos);
                self.a.patch_rel32(try self.a.jmp_rel32(), cs.aux2);
            },
            else => unreachable,
        }
    }
};

fn compile_units(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    units: []const UnitSpan,
) error{OutOfMemory}!rt.CodeBuf {
    assert(code.len > 0 and units.len > 0);
    if (comptime !supported) return .{};
    const pc_to_off = try gpa.alloc(u32, code.len);
    errdefer gpa.free(pc_to_off);
    @memset(pc_to_off, invalid_pc);

    var comp: JitCompiler = .{
        .gpa = gpa,
        .model = model,
        .pool = pool,
        .pcode = pcode,
        .schema = schema,
        .code = code,
        .a = x64.Asm.init(gpa),
        .pc_to_off = pc_to_off,
    };
    defer comp.deinit();

    try comp.emit_shared_stubs();
    for (units) |u| try comp.compile_unit(u);
    const bytes = comp.a.buf.items;
    assert(bytes.len > 0);

    const bs_descs = try build_jit_bitset_descs(gpa, pcode, schema);
    errdefer if (bs_descs.len > 0) gpa.free(bs_descs);

    const map_len = std.mem.alignForward(usize, bytes.len, page_size);
    const raw = std.os.linux.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (std.os.linux.errno(raw) != .SUCCESS) {
        if (bs_descs.len > 0) gpa.free(bs_descs);
        gpa.free(pc_to_off);
        return .{};
    }
    const ptr: [*]align(page_size) u8 = @ptrFromInt(raw);
    @memcpy(ptr[0..bytes.len], bytes);
    const mp = std.os.linux.mprotect(ptr, map_len, .{ .READ = true, .EXEC = true });
    if (std.os.linux.errno(mp) != .SUCCESS) {
        _ = std.os.linux.munmap(ptr, map_len);
        if (bs_descs.len > 0) gpa.free(bs_descs);
        gpa.free(pc_to_off);
        return .{};
    }
    return .{
        .code_ptr = ptr,
        .code_len = map_len,
        .pc_to_off = pc_to_off,
        .bs_descs = bs_descs,
        .code_src_ptr = @intFromPtr(code.ptr),
        .batch_tramp_off = comp.batch_tramp_pos,
    };
}

fn build_jit_bitset_descs(
    gpa: std.mem.Allocator,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
) error{OutOfMemory}![]rt.JitBitsetDesc {
    assert(pcode == null or schema != null);
    const pc = pcode orelse return &.{};
    const sc = schema orelse return &.{};
    assert(sc.active);
    if (pc.bitset_descs.len == 0) return &.{};
    const out = try gpa.alloc(rt.JitBitsetDesc, pc.bitset_descs.len);
    for (pc.bitset_descs, 0..) |d, i| {
        const univ = sc.bitset_univ_of_var(d.vi);
        var cnt: u32 = sc.var_slot_count[d.vi];
        if (d.mask_off != invalid_u16) {
            const masks = pc.bitset_masks[d.mask_off..][0..cnt];
            while (cnt > 0 and masks[cnt - 1] == 0) cnt -= 1;
        }
        out[i] = .{
            .elems_ptr = if (univ) |u| @intFromPtr(u.elems.ptr) else 0,
            .mask_ptr = if (d.mask_off != invalid_u16)
                @intFromPtr(&pc.bitset_masks[d.mask_off])
            else
                0,
            .slot_start = sc.var_slot_start[d.vi],
            .slot_count = cnt,
            .is_nxt = @intFromBool(d.is_nxt),
        };
    }
    return out;
}
