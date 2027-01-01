//! Cross-ISA lowering of record/tuple/set constructors, folded compound equality (`eq`/`ne` with
//! `flags != 0`), constructor-consumer peepholes (`mk_record + field_access`, `mk_record/mk_tuple
//! + eq/ne`, `mk_tuple + assign_nxt`), and the cross-ISA `set_cup`/`set_diff` `WorkerOpCache` hit
//! path (T1672 + T1690).
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lcl = @import("jit_lower_call.zig");
const le = @import("jit_lower_ev.zig");
const lpk = @import("jit_lower_fused_packed.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const rt_ctor = @import("jit_rt_ctor.zig");
const value = @import("value.zig");

const Inst = general_ir.Inst;
const ColdKind = arch.ColdKind;
const ColdStub = arch.ColdStub;
const Miss = arch.Miss;
const Err = error{OutOfMemory};
const ctor_slot_size: i32 = @intCast(@sizeOf(rt.CtorCacheSlot));
const ctor_off_args: i32 = @intCast(@offsetOf(rt.CtorCacheSlot, "args"));
const ctor_off_res: i32 = @intCast(@offsetOf(rt.CtorCacheSlot, "result"));
const ctor_off_site: i32 = @intCast(@offsetOf(rt.CtorCacheSlot, "site_id"));
const ctor_off_epoch: i32 = @intCast(@offsetOf(rt.CtorCacheSlot, "epoch"));

/// Adds or reuses a compile-time pre-sorted `JitRecDesc` for a `1..8`-field record literal.
pub fn add_rec_desc(self: anytype, fnames_off: u16, n: usize) Err!u32 {
    assert(n >= 1);
    assert(n <= 8);
    assert(@as(usize, fnames_off) + n <= self.model.field_names.len);
    var desc: rt.JitRecDesc = .{ .n = @intCast(n) };
    jc.sort_rec_fields_perm(self.model.field_names[fnames_off..][0..n], &desc.fnames, &desc.perm);
    for (self.rec_descs.items, 0..) |existing, i| {
        if (existing.n == desc.n and
            std.mem.eql(value.StrId, existing.fnames[0..n], desc.fnames[0..n]) and
            std.mem.eql(u8, existing.perm[0..n], desc.perm[0..n]))
        {
            return @intCast(i);
        }
    }
    const idx: u32 = @intCast(self.rec_descs.items.len);
    try self.rec_descs.append(self.gpa, desc);
    return idx;
}

fn emit_direct_ctor_call(
    self: anytype,
    fn_addr: usize,
    arg1: u32,
    site_id: u32,
    abs_pc: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const ar = C.R.arg;
    assert(fn_addr != 0);
    assert(abs_pc < self.code.len);
    try self.flush_tos();
    try m.st64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try m.mov64(&self.a, ar[0], C.R.ctx);
    try m.movi32(&self.a, ar[1], arg1);
    try m.movi32(&self.a, ar[2], site_id);
    try m.call_abs(&self.a, fn_addr);
    try self.emit_check_u32_err(abs_pc);
}

fn emit_cached_ctor(
    self: anytype,
    kind: ColdKind,
    arg1: u32,
    n: usize,
    slot_idx: u32,
    slot_tag: u32,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(n >= 1);
    assert(n <= 4);
    assert(slot_idx < rt.max_ctor_cache_sites);
    try self.flush_tos();
    const slot_off: u32 = slot_idx * @as(u32, @intCast(ctor_slot_size));
    var misses: [7]Miss = undefined;
    var nm: usize = 0;
    misses[nm] = try m.jz_mem8(a, w.ctx, jc.ctx_off("ctor_armed"));
    nm += 1;
    try m.ld64(a, w.entry, w.ctx, jc.ctx_off("ctor_cache_ptr"));
    if (slot_off != 0) try m.lea64(a, w.entry, w.entry, slot_off);
    try m.ld32(a, w.w0, w.entry, ctor_off_site);
    try m.cmpi32(a, w.w0, slot_tag);
    misses[nm] = try m.jcc(a, .ne);
    nm += 1;
    try m.ld64(a, w.w1, w.entry, ctor_off_epoch);
    const j_perm = try m.jz64(a, w.w1);
    try m.cmp_mem64(a, w.w1, w.ctx, jc.ctx_off("scratch_epoch"));
    misses[nm] = try m.jcc(a, .ne);
    nm += 1;
    m.bind(a, j_perm);
    for (0..n) |k| {
        try m.ld32(a, w.w0, w.sp, -@as(i32, @intCast((n - k) * 4)));
        try m.cmp_mem32(a, w.w0, w.entry, ctor_off_args + @as(i32, @intCast(k * 4)));
        misses[nm] = try m.jcc(a, .ne);
        nm += 1;
    }
    try m.ld32(a, w.w0, w.entry, ctor_off_res);
    try m.st32(a, w.w0, w.sp, -@as(i32, @intCast(n * 4)));
    if (n > 1) try m.subi64(a, w.sp, @intCast((n - 1) * 4));
    const res_pos = a.pos();
    for (misses[0..nm]) |jp| {
        try self.cold(kind, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = arg1,
            .aux2 = slot_tag,
        });
    }
}

/// Lowers `mk_record`, `mk_tuple`, and `mk_set` with empty-literal folding, monomorphic inline
/// caching (arity 1..4), and pre-sorted Tier-A helpers instead of `jit_op_stack_misc`.
pub fn emit_ctor_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    const n: usize = inst.a;
    const misc = @intFromPtr(&rt.jit_op_stack_misc);
    if (n == 0) {
        if (inst.op == .mk_tuple) return self.tos_push_imm(value.empty_tuple_id);
        if (inst.op == .mk_set) return self.tos_push_imm(value.empty_set_id);
        return self.emit_tier_a_inst_stack(misc, inst, abs_pc);
    }
    if (n > 8) return self.emit_tier_a_inst_stack(misc, inst, abs_pc);
    const arg1: u32 = if (inst.op == .mk_record)
        try add_rec_desc(self, inst.b, n)
    else
        @intCast(n);
    const kind: ColdKind = switch (inst.op) {
        .mk_record => .tier_a_mk_record,
        .mk_tuple => .tier_a_mk_tuple,
        .mk_set => .tier_a_mk_set,
        else => unreachable,
    };
    const slot_base: u32 = if (self.schema != null) 0 else 64;
    if (n <= 4 and self.next_ctor_site < 64) {
        const slot_idx = slot_base + self.next_ctor_site;
        self.next_ctor_site += 1;
        const slot_tag = (self.ctor_buf_tag << 8) | slot_idx;
        return emit_cached_ctor(self, kind, arg1, n, slot_idx, slot_tag, abs_pc, rel);
    }
    const fn_addr: usize = switch (inst.op) {
        .mk_record => @intFromPtr(&rt_ctor.jit_op_mk_record),
        .mk_tuple => @intFromPtr(&rt_ctor.jit_op_mk_tuple),
        .mk_set => @intFromPtr(&rt_ctor.jit_op_mk_set),
        else => unreachable,
    };
    return emit_direct_ctor_call(self, fn_addr, arg1, std.math.maxInt(u32), abs_pc);
}

pub fn emit_cold_ctor(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const ar = C.R.arg;
    assert(cs.resume_pos > 0);
    assert(self.tos_depth == 0);
    const fn_addr: usize = switch (cs.kind) {
        .tier_a_mk_record => @intFromPtr(&rt_ctor.jit_op_mk_record),
        .tier_a_mk_tuple => @intFromPtr(&rt_ctor.jit_op_mk_tuple),
        .tier_a_mk_set => @intFromPtr(&rt_ctor.jit_op_mk_set),
        else => unreachable,
    };
    try m.st64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try m.mov64(&self.a, ar[0], C.R.ctx);
    try m.movi32(&self.a, ar[1], @intCast(cs.aux));
    try m.movi32(&self.a, ar[2], cs.aux2);
    try m.call_abs(&self.a, fn_addr);
    try self.emit_check_u32_err(cs.abs_pc);
    try m.jmp_to(&self.a, cs.resume_pos);
}

/// Native lowering of folded record/tuple literal equality (`eq`/`ne` with `flags != 0`, `1..8`).
/// Resolves `other`, checks tag/len/field names and scalar field values inline; complex unequal
/// field values or non-matching tags fall back to `.tier_a_stack_misc` (`exec_eq_record`/`tuple`).
pub fn emit_eq_compound(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .eq or inst.op == .ne);
    assert(inst.flags != 0);
    assert(abs_pc < self.code.len);
    const n: usize = inst.a;
    const tag_kind = inst.flags & 3;
    if (n < 1 or n > 8 or (tag_kind != 1 and tag_kind != 2)) {
        return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
    }
    const is_rec = tag_kind == 1;
    const lit_first = (inst.flags & 4) != 0;
    var sorted: [8]value.StrId = undefined;
    var perm: [8]u8 = undefined;
    if (is_rec) jc.sort_rec_fields_perm(self.model.field_names[inst.b..][0..n], &sorted, &perm);

    try self.flush_tos();
    const other_off: i32 = if (lit_first) -4 else -@as(i32, @intCast((n + 1) * 4));
    try m.ld32(a, w.w0, w.sp, other_off);
    try self.emit_resolve_entry();
    var colds: [10]Miss = undefined;
    var nc: usize = 0;
    var nes: [26]Miss = undefined;
    var n_ne: usize = 0;
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, if (is_rec) jc.tag_record else jc.tag_tuple);
    colds[nc] = try m.jcc(a, .ne);
    nc += 1;
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w2, @intCast(n));
    nes[n_ne] = try m.jcc(a, .ne);
    n_ne += 1;
    try m.ld32(a, w.w4, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.entry, w.ids, w.w4, 2);
    if (is_rec) {
        for (0..n) |k| {
            try m.ld32(a, w.w0, w.entry, @as(i32, @intCast(k * 4)));
            try m.cmpi32(a, w.w0, sorted[k]);
            nes[n_ne] = try m.jcc(a, .ne);
            n_ne += 1;
        }
    }
    try emit_eq_compound_fields(self, is_rec, lit_first, n, perm[0..n], &nes, &n_ne, &colds, &nc);
    const eq_val: u32 = @intFromBool(inst.op == .eq);
    const dst_off: i32 = -@as(i32, @intCast((n + 1) * 4));
    try m.st32_imm(a, w.sp, dst_off, eq_val, w.w0);
    const j_done = try m.jmp(a);
    for (nes[0..n_ne]) |jp| m.bind(a, jp);
    try m.st32_imm(a, w.sp, dst_off, 1 - eq_val, w.w0);
    m.bind(a, j_done);
    try m.subi64(a, w.sp, @intCast(n * 4));
    const res_pos = a.pos();
    for (colds[0..nc]) |jp| {
        try self.cold(.tier_a_stack_misc, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @bitCast(inst),
        });
    }
}

fn emit_eq_compound_fields(
    self: anytype,
    is_rec: bool,
    lit_first: bool,
    n: usize,
    perm: []const u8,
    nes: *[26]Miss,
    n_ne: *usize,
    colds: *[10]Miss,
    nc: *usize,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(n >= 1);
    assert(n <= 8);
    const val_base: usize = if (is_rec) n else 0;
    for (0..n) |k| {
        const lk: usize = if (is_rec) perm[k] else k;
        const lv_off: i32 = -@as(i32, @intCast((n + @intFromBool(lit_first) - lk) * 4));
        try m.ld32(a, w.w0, w.entry, @as(i32, @intCast((val_base + k) * 4)));
        try m.ld32(a, w.w1, w.sp, lv_off);
        try m.cmp32(a, w.w0, w.w1);
        const j_eq = try m.jcc(a, .eq);
        try m.lea32(a, w.w2, w.w0, -@as(i32, jc.small_int_base));
        try m.cmpi32(a, w.w2, jc.small_int_count);
        const j_nsi = try m.jcc(a, .hs);
        try m.lea32(a, w.w3, w.w1, -@as(i32, jc.small_int_base));
        try m.cmpi32(a, w.w3, jc.small_int_count);
        nes[n_ne.*] = try m.jcc(a, .lo);
        n_ne.* += 1;
        m.bind(a, j_nsi);
        try m.or3_32(a, w.w2, w.w0, w.w1);
        try m.cmpi32(a, w.w2, 1);
        nes[n_ne.*] = try m.jcc(a, .ls);
        n_ne.* += 1;
        colds[nc.*] = try m.jmp(a);
        nc.* += 1;
        m.bind(a, j_eq);
    }
}

fn try_emit_fused_mk_tuple_assign(
    self: anytype,
    op0: Inst,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(op0.op == .mk_tuple);
    assert(op1.op == .assign_nxt);
    const sc = self.schema orelse return false;
    const n: usize = op0.a;
    const vi = op1.a;
    if (op1.flags != 0 or n < 1 or n > 16 or vi >= sc.n_vars or vi >= 64) return false;
    var rel_slots: [16]u16 = undefined;
    if (!jc.resolve_compound_leaf_slots(self, sc, sc.var_roots[vi], false, 0, n, &rel_slots)) {
        return false;
    }
    try self.flush_tos();
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
    const j_dup = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    try self.emit_ensure_nxt_copied();
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
    try m.lea64(a, w.entry, try self.pin_reg(.nxtp, w.entry), start_b);
    try le.emit_intern_rec_leaves(
        self,
        rel_slots[0..n],
        .tier_a_intern_assign_rec,
        abs_pc + 1,
        rel + 1,
        vi,
        start_b,
    );
    try m.subi64(a, w.sp, @intCast(n * 4));
    try lpk.emit_mark_var_assigned(self, vi);
    const j_done = try m.jmp(a);
    m.bind(a, j_dup);
    try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), op0, abs_pc);
    try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc + 1);
    m.bind(a, j_done);
    return true;
}

/// Peephole constructor-consumer fusions:
/// - `mk_record + field_access` -> select field directly off the stack (zero allocation);
/// - `mk_record/mk_tuple + eq/ne (flags=0)` -> native `emit_eq_compound`;
/// - `mk_tuple + assign_nxt (flags=0)` -> pack leaves directly into `fixed_tuple` schema var.
pub fn try_emit_fused_ctor(
    self: anytype,
    op0: Inst,
    op1: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc + 1 < self.code.len);
    assert(rel + 1 < self.unit_len);
    if (op0.op == .mk_record and op1.op == .field_access and op0.a >= 1 and op0.a <= 16) {
        const n: usize = op0.a;
        const target = self.model.field_names[op1.a];
        const fnames = self.model.field_names[op0.b..][0..n];
        var found: ?usize = null;
        for (fnames, 0..) |fnm, k| {
            if (fnm == target) {
                if (found != null) return false;
                found = k;
            }
        }
        if (found) |k| {
            try self.flush_tos();
            try m.ld32(&self.a, w.w0, w.sp, -@as(i32, @intCast((n - k) * 4)));
            try m.st32(&self.a, w.w0, w.sp, -@as(i32, @intCast(n * 4)));
            if (n > 1) try m.subi64(&self.a, w.sp, @intCast((n - 1) * 4));
            return true;
        }
    }
    if ((op0.op == .mk_record or op0.op == .mk_tuple) and
        (op1.op == .eq or op1.op == .ne) and op1.flags == 0 and op0.a >= 1 and op0.a <= 8)
    {
        const folded: Inst = .{
            .op = op1.op,
            .flags = if (op0.op == .mk_record) 1 else 2,
            .a = op0.a,
            .b = op0.b,
        };
        try emit_eq_compound(self, folded, abs_pc + 1, rel + 1);
        return true;
    }
    if (op0.op == .mk_tuple and op1.op == .assign_nxt) {
        return try_emit_fused_mk_tuple_assign(self, op0, op1, abs_pc, rel);
    }
    return false;
}

/// Cross-ISA inline `WorkerOpCache` probe for permanent `set_cup` / `set_diff` (`flags <= 1`).
pub fn emit_set_cup_diff_cached(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.op == .set_cup or inst.op == .set_diff);
    assert(inst.flags <= 1);
    try self.flush_tos();
    const Cache = packed_row.WorkerOpCache;
    const cop: u8 = if (inst.flags == 1)
        (if (inst.op == .set_cup) Cache.op_cup_elem else Cache.op_diff_elem)
    else
        (if (inst.op == .set_cup) Cache.op_cup else Cache.op_diff);
    const op_term: u32 = @as(u32, cop) *% Cache.hash_mul_op;
    try m.ld64(a, w.ids, w.ctx, jc.off_op_cache);
    const j1 = try m.jz64(a, w.ids);
    try m.ld32(a, w.w0, w.sp, -8);
    try m.ld32(a, w.w1, w.sp, -4);
    try m.or3_32(a, w.w2, w.w0, w.w1);
    const j2 = try m.jneg32(a, w.w2);
    try m.mov32(a, w.w3, w.w0);
    try m.movi32(a, w.w4, Cache.hash_mul_a);
    try m.mul32(a, w.w3, w.w4);
    try m.mov32(a, w.w2, w.w1);
    try m.movi32(a, w.w4, Cache.hash_mul_b);
    try m.mul32(a, w.w2, w.w4);
    try m.xor32(a, w.w3, w.w2);
    try m.xori32(a, w.w3, op_term);
    try m.shri3_32(a, w.w2, w.w3, 16);
    try m.xor32(a, w.w3, w.w2);
    try m.andi32(a, w.w3, @intCast(Cache.mask));
    try m.shli32(a, w.w3, 4);
    try m.add64(a, w.ids, w.w3);
    try m.ld8(a, w.w2, w.ids, 12);
    try m.cmpi32(a, w.w2, cop);
    const j3 = try m.jcc(a, .ne);
    try m.cmp_mem32(a, w.w0, w.ids, 0);
    const j4 = try m.jcc(a, .ne);
    try m.cmp_mem32(a, w.w1, w.ids, 4);
    const j5 = try m.jcc(a, .ne);
    try m.ld32(a, w.w0, w.ids, 8);
    try m.replace2(a, w.w0);
    const j_ok = try m.jmp(a);
    const arg = @as(u32, @backingInt(inst.op)) | (@as(u32, inst.flags) << 8);
    const miss = @import("jit_rt_ops.zig").jit_op_binary_stdlib_miss;
    for ([_]Miss{ j3, j4, j5 }) |jp| m.bind(a, jp);
    try lcl.emit_tier_a_u32_stack(self, @intFromPtr(&miss), arg | (@as(u32, cop) << 16), abs_pc);
    const j_filled = try m.jmp(a);
    for ([_]Miss{ j1, j2 }) |jp| m.bind(a, jp);
    try lcl.emit_tier_a_u32_stack(self, @intFromPtr(&rt.jit_op_binary_stdlib), arg, abs_pc);
    m.bind(a, j_filled);
    m.bind(a, j_ok);
}
