//! ISA-agnostic core shared by `jit_a64.zig` and `jit_x64.zig`.
//! Holds the `JitCtx`/`VmExec`/`LoopFrame`/`ChoicePoint` layout constants, unit discovery, jump
//! target + stack-headroom analysis, packed bitset descriptor building, the generic `NativeJit`
//! wrapper and instruction dispatch that both backends instantiate over their own `JitCompiler`.
//! The load family lives in `jit_lower_load`, TOS/cold plumbing and fusion dispatch in
//! `jit_lower_tos`, cold stubs and Tier-B dispatch in `jit_lower_cold`.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");
const general_ir = @import("general_ir.zig");
const rt = @import("jit_rt.zig");
const ll = @import("jit_lower_load.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const VmExec = general_ir.VmExec;
const LoopFrame = general_ir.LoopFrame;
const ChoicePoint = general_ir.ChoicePoint;
const JitCtx = rt.JitCtx;
const invalid_pc: u32 = rt.invalid_pc;
const invalid_u16: u16 = general_ir.invalid_u16;

pub const small_int_base: u32 = rt.small_int_base;
pub const small_int_count: u32 = 2049;
pub const small_int_zero: u32 = small_int_base + 1024;
pub const domain_loop_flag: u8 = 0x80;
pub const tag_str_v: u8 = @backingInt(value.Tag.str_v);
pub const tag_model_v: u8 = @backingInt(value.Tag.model_v);
pub const tag_tuple: u8 = @backingInt(value.Tag.tuple);
pub const tag_record: u8 = @backingInt(value.Tag.record);
pub const tag_fcn: u8 = @backingInt(value.Tag.fcn);
pub const tag_set_enum: u8 = @backingInt(value.Tag.set_enum);
pub const tag_interval: u8 = @backingInt(value.Tag.interval);
pub const tag_any_set: u8 = @backingInt(value.Tag.any_set);
pub const entry_off_tag: i32 = @intCast(@offsetOf(value.Entry, "tag"));
pub const entry_off_deep: i32 = @intCast(@offsetOf(value.Entry, "deep"));
pub const entry_off_n: i32 = @intCast(@offsetOf(value.Entry, "n"));
pub const entry_off_a: i32 = @intCast(@offsetOf(value.Entry, "a"));
pub const entry_off_b: i32 = @intCast(@offsetOf(value.Entry, "b"));
pub const entry_off_i: i32 = @intCast(@offsetOf(value.Entry, "i"));
pub const lf_size: i32 = @intCast(@sizeOf(LoopFrame));
pub const lf_off_intv: i32 = @intCast(@offsetOf(LoopFrame, "is_intv"));
pub const lf_off_bitset: i32 = @intCast(@offsetOf(LoopFrame, "is_bitset"));
pub const lf_off_pair: i32 = @intCast(@offsetOf(LoopFrame, "is_pair"));
pub const lf_off_seq: i32 = @intCast(@offsetOf(LoopFrame, "is_seq"));
pub const lf_off_seq_rev: i32 = @intCast(@offsetOf(LoopFrame, "is_seq_rev"));
pub const lf_off_fcn_dom: i32 = @intCast(@offsetOf(LoopFrame, "is_fcn_dom"));
pub const lf_off_rec_dom: i32 = @intCast(@offsetOf(LoopFrame, "is_rec_dom"));
pub const lf_off_forall: i32 = @intCast(@offsetOf(LoopFrame, "is_forall"));
pub const lf_off_slot: i32 = @intCast(@offsetOf(LoopFrame, "slot"));
pub const lf_off_arity: i32 = @intCast(@offsetOf(LoopFrame, "arity"));
pub const lf_off_cur_i: i32 = @intCast(@offsetOf(LoopFrame, "cur_i"));
pub const lf_off_hi_i: i32 = @intCast(@offsetOf(LoopFrame, "hi_i"));
pub const lf_off_set_c: i32 = @intCast(@offsetOf(LoopFrame, "set_c"));
pub const lf_off_idx: i32 = @intCast(@offsetOf(LoopFrame, "idx"));
pub const lf_off_len: i32 = @intCast(@offsetOf(LoopFrame, "len"));
pub const cp_size: i32 = @intCast(@sizeOf(ChoicePoint));
pub const cp_off_kind: i32 = @intCast(@offsetOf(ChoicePoint, "kind"));
pub const cp_off_alt: i32 = @intCast(@offsetOf(ChoicePoint, "alt_pc"));
pub const cp_off_trail: i32 = @intCast(@offsetOf(ChoicePoint, "trail_len"));
pub const cp_off_sp: i32 = @intCast(@offsetOf(ChoicePoint, "sp"));
pub const cp_off_lp: i32 = @intCast(@offsetOf(ChoicePoint, "lp"));
pub const cp_off_ep: i32 = @intCast(@offsetOf(ChoicePoint, "ep"));
pub const cp_off_bp: i32 = @intCast(@offsetOf(ChoicePoint, "bp"));
pub const cp_off_tp: i32 = @intCast(@offsetOf(ChoicePoint, "tp"));
pub const cp_off_slot: i32 = @intCast(@offsetOf(ChoicePoint, "slot_or_var"));
pub const cp_off_arity: i32 = @intCast(@offsetOf(ChoicePoint, "arity"));
pub const cp_off_set_c: i32 = @intCast(@offsetOf(ChoicePoint, "set_c"));
pub const cp_off_idx: i32 = @intCast(@offsetOf(ChoicePoint, "idx"));
pub const cp_off_len: i32 = @intCast(@offsetOf(ChoicePoint, "len"));
pub const cp_off_cur_i: i32 = @intCast(@offsetOf(ChoicePoint, "cur_i"));
pub const cp_off_hi_i: i32 = @intCast(@offsetOf(ChoicePoint, "hi_i"));
pub const vm_off_cps = @offsetOf(VmExec, "cps");
pub const vm_off_ev_buf = @offsetOf(VmExec, "except_buf");
pub const vm_off_ev_nodes = @offsetOf(VmExec, "except_nodes");
pub const vm_off_ev_slots = @offsetOf(VmExec, "except_slots");
pub const vm_off_ev_var = @offsetOf(VmExec, "except_var");
pub const vm_off_ev_packed = @offsetOf(VmExec, "except_packed");
pub const vm_off_ev_direct = @offsetOf(VmExec, "except_direct");
pub const vm_off_ev_ldepth = @offsetOf(VmExec, "except_leaf_depth");
pub const vm_ev_meta_base: u32 = (@min(
    @min(vm_off_ev_nodes, vm_off_ev_slots),
    @min(@min(vm_off_ev_var, vm_off_ev_ldepth), @min(vm_off_ev_packed, vm_off_ev_direct)),
)) & ~@as(u32, 7);
pub const ev_rel_nodes: i32 = @intCast(vm_off_ev_nodes - vm_ev_meta_base);
pub const ev_rel_slots: i32 = @intCast(vm_off_ev_slots - vm_ev_meta_base);
pub const ev_rel_var: i32 = @intCast(vm_off_ev_var - vm_ev_meta_base);
pub const ev_rel_packed: i32 = @intCast(vm_off_ev_packed - vm_ev_meta_base);
pub const ev_rel_direct: i32 = @intCast(vm_off_ev_direct - vm_ev_meta_base);
pub const ev_rel_ldepth: i32 = @intCast(vm_off_ev_ldepth - vm_ev_meta_base);
pub const vm_off_call0 = @offsetOf(VmExec, "call0_vals");
pub const vm_off_call0_primed = @offsetOf(VmExec, "call0_primed_vals");
pub const vm_off_call0_pmask = @offsetOf(VmExec, "jit_call0_primed_mask");
pub const vm_off_thunk_ret = @offsetOf(VmExec, "thunk_ret");
pub const bs_off_elems: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "elems_ptr"));
pub const bs_off_mask: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "mask_ptr"));
pub const bs_off_start: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "slot_start"));
pub const bs_off_cnt: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "slot_count"));
pub const bs_off_is_nxt: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "is_nxt"));
pub const rbs_off_hash: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "hash"));
pub const rbs_off_voff: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "vals_off"));
pub const rbs_off_bit: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "bit_idx"));
pub const rbs_off_shape: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "shape_id"));
pub const al_off_ptr: i32 = 0;
pub const al_off_len: i32 = 8;
pub const al_off_cap: i32 = @intCast(@offsetOf(std.ArrayList(u32), "capacity"));
pub const lrc_off_rows: i32 = @intCast(@offsetOf(packed_row.LeafRangeCache, "rows"));
pub const lrc_row_size: i32 = @intCast(@sizeOf(std.ArrayList(u8)));
pub const off_cur: i32 = @intCast(@offsetOf(JitCtx, "cur_ptr"));
pub const off_sp: i32 = @intCast(@offsetOf(JitCtx, "sp_ptr"));
pub const off_loc: i32 = @intCast(@offsetOf(JitCtx, "locals_ptr"));
pub const off_gleaf: i32 = @intCast(@offsetOf(JitCtx, "global_leaf_vals"));
pub const off_pent: i32 = @intCast(@offsetOf(JitCtx, "perm_entries"));
pub const off_pids: i32 = @intCast(@offsetOf(JitCtx, "perm_ids"));
pub const off_cent: i32 = @intCast(@offsetOf(JitCtx, "curr_entries"));
pub const off_cids: i32 = @intCast(@offsetOf(JitCtx, "curr_ids"));
pub const off_sent: i32 = @intCast(@offsetOf(JitCtx, "scratch_entries"));
pub const off_sids: i32 = @intCast(@offsetOf(JitCtx, "scratch_ids"));
pub const off_clen: i32 = @intCast(@offsetOf(JitCtx, "curr_len"));
pub const off_nxtp: i32 = @intCast(@offsetOf(JitCtx, "nxt_packed"));
pub const off_nxtb: i32 = @intCast(@offsetOf(JitCtx, "nxt_buf"));
pub const off_nxts: i32 = @intCast(@offsetOf(JitCtx, "nxt_slots_ptr"));
pub const off_nmask: i32 = @intCast(@offsetOf(JitCtx, "nxt_packed_mask"));
pub const off_nasg: i32 = @intCast(@offsetOf(JitCtx, "n_assigned"));
pub const off_cp: i32 = @intCast(@offsetOf(JitCtx, "cp"));
pub const off_lp: i32 = @intCast(@offsetOf(JitCtx, "lp"));
pub const off_bp: i32 = @intCast(@offsetOf(JitCtx, "bp"));
pub const off_ep: i32 = @intCast(@offsetOf(JitCtx, "ep"));
pub const off_tp: i32 = @intCast(@offsetOf(JitCtx, "tp"));
pub const off_otag: i32 = @intCast(@offsetOf(JitCtx, "outcome_tag"));
pub const off_oval: i32 = @intCast(@offsetOf(JitCtx, "outcome_val"));
pub const off_lbase: i32 = @intCast(@offsetOf(JitCtx, "local_base"));
pub const off_pdepth: i32 = @intCast(@offsetOf(JitCtx, "primed_depth"));
pub const off_ev_leaf: i32 = @intCast(@offsetOf(JitCtx, "except_is_leaf"));
pub const off_ev_touched: i32 = @intCast(@offsetOf(JitCtx, "except_touched"));
pub const off_steps: i32 = @intCast(@offsetOf(JitCtx, "steps_rem"));
pub const off_ncopied: i32 = @intCast(@offsetOf(JitCtx, "nxt_copied"));
pub const off_stride: i32 = @intCast(@offsetOf(JitCtx, "stride"));
pub const off_nvars: i32 = @intCast(@offsetOf(JitCtx, "n_vars"));
pub const off_actid: i32 = @intCast(@offsetOf(JitCtx, "action_id"));
pub const off_p2l_len: i32 = @intCast(@offsetOf(JitCtx, "p2l_len"));
pub const off_en_mode: i32 = @intCast(@offsetOf(JitCtx, "enabled_mode"));
pub const off_p2l_ptr: i32 = @intCast(@offsetOf(JitCtx, "p2l_ptr"));
pub const off_orows: i32 = @intCast(@offsetOf(JitCtx, "out_rows_ptr"));
pub const off_acts: i32 = @intCast(@offsetOf(JitCtx, "acts_ptr"));
pub const off_vstarts: i32 = @intCast(@offsetOf(JitCtx, "var_starts_ptr"));
pub const off_vcnts: i32 = @intCast(@offsetOf(JitCtx, "var_counts_ptr"));
pub const off_tcache: i32 = @intCast(@offsetOf(JitCtx, "type_cache_ptr"));
pub const off_sbase: i32 = @intCast(@offsetOf(JitCtx, "stack_base"));
pub const off_send: i32 = @intCast(@offsetOf(JitCtx, "stack_end"));
pub const off_trail: i32 = @intCast(@offsetOf(JitCtx, "trail_ptr"));
pub const off_loops: i32 = @intCast(@offsetOf(JitCtx, "loops_ptr"));
pub const off_all_loc: i32 = @intCast(@offsetOf(JitCtx, "all_locals_ptr"));
pub const off_vm: i32 = @intCast(@offsetOf(JitCtx, "vm_ptr"));
pub const off_cbase: i32 = @intCast(@offsetOf(JitCtx, "code_base"));
pub const off_p2o: i32 = @intCast(@offsetOf(JitCtx, "pc_to_off_ptr"));
pub const off_bs_descs: i32 = @intCast(@offsetOf(JitCtx, "bs_descs_ptr"));
pub const off_ev_dst: i32 = @intCast(@offsetOf(JitCtx, "except_dst"));
pub const off_call0m: i32 = @intCast(@offsetOf(JitCtx, "call0_mask"));
pub const off_st: i32 = @intCast(@offsetOf(JitCtx, "st_ptr"));
pub const off_tb_used: i32 = @intCast(@offsetOf(JitCtx, "tier_b_used"));
pub const off_st_inited: i32 = @intCast(@offsetOf(JitCtx, "st_inited"));
pub const off_epc: i32 = @intCast(@offsetOf(JitCtx, "entry_pc"));
pub const off_nxt_dirty: i32 = @intCast(@offsetOf(JitCtx, "nxt_dirty"));
pub const off_ev_dirty: i32 = @intCast(@offsetOf(JitCtx, "ev_dirty"));
pub const off_stutter_ok: i32 = @intCast(@offsetOf(JitCtx, "stutter_ok"));
pub const off_stutter_cnt: i32 = @intCast(@offsetOf(JitCtx, "stutter_count"));
pub const off_batch_active: i32 = @intCast(@offsetOf(JitCtx, "batch_active"));
pub const off_batch_elen: i32 = @intCast(@offsetOf(JitCtx, "batch_entries_len"));
pub const off_batch_sbase: i32 = @intCast(@offsetOf(JitCtx, "batch_stutter_base"));
pub const off_batch_mask: i32 = @intCast(@offsetOf(JitCtx, "batch_mask"));
pub const off_batch_eptr: i32 = @intCast(@offsetOf(JitCtx, "batch_entries_ptr"));
pub const off_batch_rbase: i32 = @intCast(@offsetOf(JitCtx, "batch_rows_base"));
pub const off_batch_abase: i32 = @intCast(@offsetOf(JitCtx, "batch_acts_base"));
pub const off_dense_bits: i32 = @intCast(@offsetOf(JitCtx, "dense_bits_ptr"));
pub const off_dense_table: i32 = @intCast(@offsetOf(JitCtx, "dense_table_ptr"));
pub const off_op_cache: i32 = @intCast(@offsetOf(JitCtx, "op_cache_ptr"));

/// Layout invariants every JIT backend relies on; referenced only when the target is supported.
pub const layout_ok: bool = blk: {
    assert(@sizeOf(value.Entry) == 24);
    assert(@sizeOf(value.ValueId) == 4);
    assert(@offsetOf(std.ArrayList(u32), "items") == 0);
    assert(@sizeOf([]u32) == 16);
    assert(@sizeOf(rt.JitBitsetDesc) == 32);
    assert(@sizeOf(packed_row.RecBitSlot) == 16);
    assert(tag_tuple + 1 == tag_record and tag_record + 1 == tag_fcn);
    for (std.meta.tags(value.Tag)) |t| {
        const u = @backingInt(t);
        const in_range = u >= tag_set_enum and u <= tag_any_set;
        assert(in_range == value.ValuePool.is_set_tag(t));
    }
    assert(ev_rel_nodes >= 0 and ev_rel_nodes + 32 <= 4000 and (ev_rel_nodes & 1) == 0);
    assert(ev_rel_slots >= 0 and ev_rel_slots + 32 <= 4000 and (ev_rel_slots & 1) == 0);
    assert(ev_rel_var >= 0 and ev_rel_var <= 4000 and (ev_rel_var & 1) == 0);
    assert(ev_rel_ldepth >= 0 and ev_rel_ldepth <= 4000 and (ev_rel_ldepth & 1) == 0);
    assert(ev_rel_packed >= 0 and ev_rel_packed <= 4000);
    assert(ev_rel_direct >= 0 and ev_rel_direct <= 4000);
    break :blk true;
};

pub const UnitSpan = struct { entry: u32, len: u32 };

pub fn add_unit(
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

pub fn collect_model_units(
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

pub fn collect_packed_units(
    gpa: std.mem.Allocator,
    pcode: *const PackedCode,
    out: *std.ArrayList(UnitSpan),
) error{OutOfMemory}!void {
    assert(pcode.code.len > 0 and out.items.len == 0);
    var entries: std.ArrayList(u32) = .empty;
    defer entries.deinit(gpa);
    const arrays = [_][]const u32{
        pcode.inv_entries,           pcode.con_entries,    pcode.acon_entries,
        pcode.imp_entries,           pcode.action_entries, pcode.clause_entries,
        pcode.clause_single_entries, pcode.rec_entries,
    };
    for (arrays) |arr| {
        for (arr) |e| {
            if (e != invalid_pc and e < pcode.code.len) try entries.append(gpa, e);
        }
    }
    if (entries.items.len == 0) return;
    std.mem.sort(u32, entries.items, {}, std.sort.asc(u32));
    var w: usize = 0;
    for (entries.items) |e| {
        if (w == 0 or entries.items[w - 1] != e) {
            entries.items[w] = e;
            w += 1;
        }
    }
    const uniq = entries.items[0..w];
    for (uniq, 0..) |e, i| {
        const end: u32 = if (i + 1 < uniq.len) uniq[i + 1] else @intCast(pcode.code.len);
        if (end > e) try out.append(gpa, .{ .entry = e, .len = end - e });
    }
}
pub fn sort_rec_fields_perm(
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

pub const BitsetBounds = struct { lo: u32, hi: u32, single_mask: u32 };

pub fn bitset_mask_bounds(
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

pub fn build_jit_bitset_descs(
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
pub fn mark_branch_targets(
    gpa: std.mem.Allocator,
    code: []const Inst,
    u: UnitSpan,
    is_target: *std.ArrayList(bool),
) error{OutOfMemory}!void {
    assert(u.len > 0 and @as(usize, u.entry) + u.len <= code.len);
    try is_target.resize(gpa, u.len);
    @memset(is_target.items, false);
    is_target.items[0] = true;
    var rel: u32 = 0;
    while (rel < u.len) : (rel += 1) {
        const inst = code[u.entry + rel];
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
            => if (inst.a < u.len) {
                is_target.items[inst.a] = true;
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
            => if (inst.b < u.len) {
                is_target.items[inst.b] = true;
            },
            .choose_init => if ((inst.flags & 0x40) == 0 and inst.b < u.len) {
                is_target.items[inst.b] = true;
            },
            .except_var_begin => if (inst.flags == 1 and inst.b < u.len) {
                is_target.items[inst.b] = true;
            },
            .quant_next, .choose_next, .select_idx_next => {
                if (inst.a < u.len) is_target.items[inst.a] = true;
                if (inst.b < u.len) is_target.items[inst.b] = true;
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
            => if (rel + 1 < u.len) {
                is_target.items[rel + 1] = true;
            },
            else => {},
        }
    }
    assert(is_target.items[0]);
}
pub fn op_push_delta(op: Op) i32 {
    assert(@backingInt(op) < 255);
    assert(@sizeOf(Op) == 1);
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
pub fn compute_block_high_waters(
    gpa: std.mem.Allocator,
    code: []const Inst,
    u: UnitSpan,
    is_target: []const bool,
    block_hw: *std.ArrayList(u16),
) error{OutOfMemory}!void {
    assert(is_target.len == u.len);
    block_hw.clearRetainingCapacity();
    try block_hw.resize(gpa, u.len);
    @memset(block_hw.items, 0);
    var rel: u32 = 0;
    while (rel < u.len) {
        const bstart = rel;
        var cur: i32 = 0;
        var hw: i32 = 0;
        while (rel < u.len) : (rel += 1) {
            if (rel > bstart and is_target[rel]) break;
            const inst = code[u.entry + rel];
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
        block_hw.items[bstart] = @intCast(@min(hw, @as(i32, general_ir.max_vm_stack)));
    }
    assert(block_hw.items.len == u.len);
}

pub fn build_model_buf(
    comptime supported: bool,
    comptime compile_units: anytype,
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
) error{OutOfMemory}!rt.CodeBuf {
    assert(model.code.len == model.spans.len);
    assert(value.small_int_base == small_int_base);
    if (comptime !supported) return .{};
    if (model.code.len == 0) return .{};
    var units: std.ArrayList(UnitSpan) = .empty;
    defer units.deinit(gpa);
    try collect_model_units(gpa, model, &units);
    assert(units.items.len <= model.code.len);
    if (units.items.len == 0) return .{};
    return compile_units(gpa, model, pool, null, null, model.code, units.items);
}

pub fn build_packed_buf(
    comptime supported: bool,
    comptime compile_units: anytype,
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: *const PackedCode,
    schema: *const PackedSchema,
) error{OutOfMemory}!rt.CodeBuf {
    assert(schema.active and pcode.code.len == pcode.spans.len);
    assert(value.small_int_base == small_int_base);
    if (comptime !supported) return .{};
    if (pcode.code.len == 0) return .{};
    var units: std.ArrayList(UnitSpan) = .empty;
    defer units.deinit(gpa);
    try collect_packed_units(gpa, pcode, &units);
    assert(units.items.len <= pcode.code.len);
    if (units.items.len == 0) return .{};
    return compile_units(gpa, model, pool, pcode, schema, pcode.code, units.items);
}

pub fn build_live_buf(
    comptime supported: bool,
    comptime compile_units: anytype,
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    atoms: []const general_ir.LiveAtomPlan,
    pool: *const value.ValuePool,
    schema: ?*const PackedSchema,
) error{OutOfMemory}!rt.CodeBuf {
    assert(model.code.len == model.spans.len);
    assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
    if (comptime !supported) return .{};
    if (model.code.len == 0) return .{};
    var units: std.ArrayList(UnitSpan) = .empty;
    defer units.deinit(gpa);
    const clen = model.code.len;
    for (atoms) |a| try add_unit(gpa, &units, clen, a.entry, a.code_len);
    for (model.rec_defs) |rd| try add_unit(gpa, &units, clen, rd.entry, rd.code_len);
    if (units.items.len == 0) return .{};
    return compile_units(gpa, model, pool, null, schema, model.code, units.items);
}

pub fn free_buf(
    comptime supported: bool,
    comptime free_exec_mem: anytype,
    buf: *rt.CodeBuf,
    gpa: std.mem.Allocator,
) void {
    assert(buf.code_ptr != null or buf.code_len == 0);
    assert(buf.code_len % rt.page_size == 0);
    if (comptime supported) {
        if (buf.code_ptr) |ptr| free_exec_mem(ptr, buf.code_len);
    }
    if (buf.pc_to_off.len > 0) gpa.free(buf.pc_to_off);
    if (buf.bs_descs.len > 0) gpa.free(buf.bs_descs);
}

/// Generic `NativeJit`: `compile_units` and `free_exec_mem` are the per-arch hooks.
pub fn NativeJit(
    comptime supported: bool,
    comptime compile_units: anytype,
    comptime free_exec_mem: anytype,
) type {
    return struct {
        const Self = @This();

        buf: rt.CodeBuf = .{},

        pub const empty: Self = .{};

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            assert(self.buf.code_ptr != null or self.buf.code_len == 0);
            assert(self.buf.code_len % rt.page_size == 0);
            free_buf(supported, free_exec_mem, &self.buf, gpa);
            self.* = .empty;
        }

        pub inline fn entry_addr(self: *const Self, pc: u32) ?usize {
            assert(self.buf.code_ptr != null or self.buf.pc_to_off.len == 0);
            assert(self.buf.code_len % rt.page_size == 0);
            return self.buf.entry_addr(pc);
        }

        pub fn build_model(
            gpa: std.mem.Allocator,
            model: *const CompiledModel,
            pool: *const value.ValuePool,
        ) error{OutOfMemory}!Self {
            assert(model.code.len == model.spans.len);
            assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
            return .{ .buf = try build_model_buf(supported, compile_units, gpa, model, pool) };
        }

        pub fn build_packed(
            gpa: std.mem.Allocator,
            model: *const CompiledModel,
            pool: *const value.ValuePool,
            pcode: *const PackedCode,
            schema: *const PackedSchema,
        ) error{OutOfMemory}!Self {
            assert(schema.active and pcode.code.len == pcode.spans.len);
            assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
            const cu = compile_units;
            return .{ .buf = try build_packed_buf(supported, cu, gpa, model, pool, pcode, schema) };
        }

        pub fn build_live(
            gpa: std.mem.Allocator,
            model: *const CompiledModel,
            atoms: []const general_ir.LiveAtomPlan,
            pool: *const value.ValuePool,
            schema: ?*const PackedSchema,
        ) error{OutOfMemory}!Self {
            assert(model.code.len == model.spans.len);
            assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
            const cu = compile_units;
            return .{ .buf = try build_live_buf(supported, cu, gpa, model, atoms, pool, schema) };
        }
    };
}

// ---------------------------------------------------------------- instruction dispatch
// Duck-typed over the backend `JitCompiler` (`self: anytype`): every `self.emit_*` hook resolves
// at `comptime` on the concrete compiler type, so there is no runtime indirection.

pub fn is_safe_pair_set_load(self: anytype, inst: Inst) bool {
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

pub fn resolve_compound_leaf_slots(
    self: anytype,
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

pub fn emit_check_cur_fcn(self: anytype, inst: Inst, abs_pc: u32) error{OutOfMemory}!void {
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

pub fn emit_inst(self: anytype, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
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
            self.cur_ev_nodes = @splat(invalid_u16);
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
        .load_cur_var_idx1,
        .load_cur_var_idx1_field,
        .load_cur_var_idx2,
        .load_cur_var_idx2_field,
        .load_cur_var_field,
        .load_schema_dom_idx1,
        .check_packed_type,
        .check_packed_type_idx1,
        => return ll.emit_var_load_op(self, inst, abs_pc, rel),
        .load_def_cache => return self.emit_tier_a_load_var_inline(inst, abs_pc),
        .check_cur_fcn => return emit_check_cur_fcn(self, inst, abs_pc),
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

// ---------------------------------------------------------------- AArch64 exec memory

// macOS Apple Silicon W^X / icache APIs (always available via libSystem on darwin).
const darwin_jit = if (builtin.target.os.tag == .macos) struct {
    extern "c" fn pthread_jit_write_protect_np(enabled: c_int) void;
    extern "c" fn sys_icache_invalidate(start: *anyopaque, len: usize) void;
} else struct {};

pub fn alloc_exec_mem(bytes: []const u8) ?struct { ptr: [*]align(rt.page_size) u8, len: usize } {
    assert(bytes.len > 0);
    assert(rt.page_size >= 4096);
    const map_len = std.mem.alignForward(usize, bytes.len, std.heap.pageSize());
    if (comptime builtin.target.os.tag == .macos and builtin.target.cpu.arch == .aarch64) {
        const raw = std.c.mmap(
            null,
            map_len,
            .{ .READ = true, .WRITE = true, .EXEC = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .JIT = true },
            -1,
            0,
        );
        if (raw == std.c.MAP_FAILED) return null;
        const ptr: [*]align(rt.page_size) u8 = @ptrCast(@alignCast(raw));
        {
            darwin_jit.pthread_jit_write_protect_np(0);
            defer darwin_jit.pthread_jit_write_protect_np(1);
            @memcpy(ptr[0..bytes.len], bytes);
        }
        darwin_jit.sys_icache_invalidate(@ptrCast(ptr), bytes.len);
        return .{ .ptr = ptr, .len = map_len };
    } else if (comptime builtin.target.os.tag == .linux and builtin.target.cpu.arch == .aarch64) {
        const raw = std.os.linux.mmap(
            null,
            map_len,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        if (std.os.linux.errno(raw) != .SUCCESS) return null;
        const ptr: [*]align(rt.page_size) u8 = @ptrFromInt(raw);
        @memcpy(ptr[0..bytes.len], bytes);
        const mp = std.os.linux.mprotect(ptr, map_len, .{ .READ = true, .EXEC = true });
        if (std.os.linux.errno(mp) != .SUCCESS) {
            _ = std.os.linux.munmap(ptr, map_len);
            return null;
        }
        flush_icache_linux_a64(@intFromPtr(ptr), @intFromPtr(ptr) + bytes.len);
        return .{ .ptr = ptr, .len = map_len };
    }
    return null;
}

pub fn free_a64_exec_mem(ptr: [*]align(rt.page_size) u8, len: usize) void {
    assert(len > 0 and len % rt.page_size == 0);
    assert(@intFromPtr(ptr) % rt.page_size == 0);
    if (comptime builtin.target.os.tag == .macos) {
        _ = std.c.munmap(@ptrCast(ptr), len);
    } else if (comptime builtin.target.os.tag == .linux) {
        _ = std.os.linux.munmap(ptr, len);
    }
}

fn flush_icache_linux_a64(start: usize, end: usize) void {
    assert(start < end);
    assert(builtin.target.cpu.arch == .aarch64);
    if (comptime builtin.target.cpu.arch == .aarch64) {
        const ctr = asm volatile ("mrs %[c], ctr_el0"
            : [c] "=r" (-> u64),
        );
        const dline: usize = @as(usize, 4) << @intCast((ctr >> 16) & 0xF);
        const iline: usize = @as(usize, 4) << @intCast(ctr & 0xF);
        var addr = start & ~(dline - 1);
        while (addr < end) : (addr += dline) {
            asm volatile ("dc cvau, %[a]"
                :
                : [a] "r" (addr),
                : .{ .memory = true });
        }
        asm volatile ("dsb ish" ::: .{ .memory = true });
        addr = start & ~(iline - 1);
        while (addr < end) : (addr += iline) {
            asm volatile ("ic ivau, %[a]"
                :
                : [a] "r" (addr),
                : .{ .memory = true });
        }
        asm volatile ("dsb ish\nisb" ::: .{ .memory = true });
    }
}
