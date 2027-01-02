//! Cross-ISA lowering of Tier A/B runtime calls, record/function access, inline builtins and
//! definition calls (memo probes, cached arity-0 values, thunks). Free functions over
//! `self: anytype` (a backend `JitCompiler`); every call flushes the TOS cache first because ABI
//! calls clobber all caller-saved registers (x64 `call_abs` additionally clobbers `r11`).
//! Backends expose these as methods with `pub const emit_tier_b_direct = lcl.emit_tier_b_direct;`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const rt = @import("jit_rt.zig");
const stdlib = @import("stdlib.zig");

const Inst = general_ir.Inst;
const Op = general_ir.Op;
const Miss = arch.Miss;
const Vm = general_ir.VmExec;
const Rec0Mru = @TypeOf(@as(Vm, undefined).rec0_mru[0][0]);
const Err = error{OutOfMemory};

const vm_off_rec_memo_gen: i32 = @intCast(@offsetOf(Vm, "rec_memo_gen"));
const vm_off_rec0_mru: u32 = @intCast(@offsetOf(Vm, "rec0_mru"));
const mru_off_gen: i32 = @intCast(@offsetOf(Rec0Mru, "gen"));
const mru_off_cnt: i32 = @intCast(@offsetOf(Rec0Mru, "slot_count"));
const mru_off_is_perm: i32 = @intCast(@offsetOf(Rec0Mru, "is_perm"));
const mru_off_slots: i32 = @intCast(@offsetOf(Rec0Mru, "slots"));
const mru_off_result: i32 = @intCast(@offsetOf(Rec0Mru, "result"));
const mru_off_local_epoch: i32 = @intCast(@offsetOf(Rec0Mru, "local_epoch"));
const mru_off_local_pool: i32 = @intCast(@offsetOf(Rec0Mru, "local_pool"));
const mru_off_local_result: i32 = @intCast(@offsetOf(Rec0Mru, "local_result"));

// ---------------------------------------------------------------- Tier A / B runtime calls

pub const StackCall = enum { u32_arg, inst_arg, eval_enabled };

/// Flush, store `sp`, call `fn_addr(ctx, arg[, pc])`, reload the cached context registers and
/// branch to the error exit on a nonzero return (`emit_check_u32_err`).
pub fn emit_tier_a_stack_call(
    self: anytype,
    comptime kind: StackCall,
    fn_addr: usize,
    arg: u64,
    abs_pc: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const ar = C.R.arg;
    assert(fn_addr != 0);
    assert(abs_pc < self.code.len);
    assert(kind != .u32_arg or arg <= std.math.maxInt(u32));
    try self.flush_tos();
    try C.mac.st64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try C.mac.mov64(&self.a, ar[0], C.R.ctx);
    if (kind == .u32_arg) {
        try C.mac.movi32(&self.a, ar[1], @intCast(arg));
    } else {
        try C.mac.movi64(&self.a, ar[1], arg);
    }
    if (kind == .eval_enabled) try C.mac.movi32(&self.a, ar[2], abs_pc);
    try C.mac.call_abs(&self.a, fn_addr);
    try self.emit_check_u32_err(abs_pc);
    if (kind == .eval_enabled) try C.mac.ld64(&self.a, C.R.gleaf, C.R.ctx, jc.off_gleaf);
    assert(self.tos_depth == 0);
}

pub fn emit_tier_a_inst_stack(self: anytype, fn_addr: usize, inst: Inst, abs_pc: u32) Err!void {
    assert(fn_addr != 0);
    assert(abs_pc < self.code.len);
    assert(self.exit_epilogue_pos > 0);
    try emit_tier_a_stack_call(self, .inst_arg, fn_addr, @bitCast(inst), abs_pc);
}

pub fn emit_tier_a_u32_stack(self: anytype, fn_addr: usize, arg: u32, abs_pc: u32) Err!void {
    assert(fn_addr != 0);
    assert(abs_pc < self.code.len);
    assert(self.exit_epilogue_pos > 0);
    try emit_tier_a_stack_call(self, .u32_arg, fn_addr, arg, abs_pc);
}

pub fn emit_tier_a_load_var_inline(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(self.exit_epilogue_pos > 0);
    try emit_tier_a_inst_stack(self, @intFromPtr(&rt.jit_op_load_var), inst, abs_pc);
}

pub fn emit_tier_a_eval_enabled(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(inst.op == .eval_enabled);
    assert(self.exit_epilogue_pos > 0);
    const fn_addr = @intFromPtr(&rt.jit_op_eval_enabled);
    try emit_tier_a_stack_call(self, .eval_enabled, fn_addr, @bitCast(inst), abs_pc);
}

pub fn emit_tier_a_arith_direct(self: anytype, op: Op, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const ar = C.R.arg;
    assert(abs_pc < self.code.len);
    assert(self.exit_epilogue_pos > 0);
    assert(self.tos_depth <= 2);
    try self.flush_tos();
    try C.mac.mov64(&self.a, ar[0], C.R.ctx);
    try C.mac.movi32(&self.a, ar[1], @backingInt(op));
    try C.mac.ld32(&self.a, ar[2], C.R.sp, -8);
    try C.mac.ld32(&self.a, ar[3], C.R.sp, -4);
    try C.mac.call_abs(&self.a, @intFromPtr(&rt.jit_op_arith_slow));
    try self.emit_check_u64_err(abs_pc);
    try C.mac.replace2(&self.a, C.R.ret);
    assert(self.tos_depth == 0);
}

/// Tier-B helper call: the returned continuation address is jumped to (zero exits).
pub fn emit_tier_b_direct(self: anytype, fn_addr: usize, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(fn_addr != 0);
    assert(abs_pc < self.code.len);
    assert(self.exit_epilogue_pos > 0);
    try self.flush_tos();
    try C.mac.st64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try C.mac.mov64(&self.a, C.R.arg[0], C.R.ctx);
    try C.mac.movi32(&self.a, C.R.arg[1], abs_pc);
    try C.mac.call_abs(&self.a, fn_addr);
    try self.emit_load_pinned();
    try C.mac.jz64_to(&self.a, C.R.ret, self.exit_epilogue_pos);
    try C.mac.jmp_reg(&self.a, C.R.ret);
    assert(self.tos_depth == 0);
}

// ---------------------------------------------------------------- field, apply, builtins

pub fn emit_field_access(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(inst.a < self.model.field_names.len);
    assert(self.unit_base + rel == abs_pc);
    const tos_in = self.tos_depth;
    try self.tos_load_1(C.R.w0);
    var misses: [4]Miss = undefined;
    try self.emit_inline_rec_field_w0(self.model.field_names[inst.a], &misses);
    try self.tos_replace_1(C.R.w0);
    const res_pos = self.a.pos();
    for (misses) |jp| {
        try self.cold(.tier_a_field, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = inst.a,
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

pub fn emit_fcn_apply(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const ar = C.R.arg;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    if (inst.a == 1) {
        const tos_in = self.tos_depth;
        try self.tos_load_2(C.R.w0, C.R.w1);
        var misses: [5]Miss = undefined;
        try self.emit_inline_apply1_w0_w1(&misses);
        try self.tos_replace_2_with_1(C.R.w0);
        const res_pos = self.a.pos();
        for (misses) |jp| {
            try self.cold(.tier_a_apply1, jp, abs_pc, rel, .{
                .resume_pos = res_pos,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
        return;
    }
    try self.flush_tos();
    if (inst.a != 2) {
        return emit_tier_a_inst_stack(self, @intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
    }
    try C.mac.mov64(&self.a, ar[0], C.R.ctx);
    try C.mac.ld32(&self.a, ar[1], C.R.sp, -12);
    try C.mac.ld32(&self.a, ar[2], C.R.sp, -8);
    try C.mac.ld32(&self.a, ar[3], C.R.sp, -4);
    try C.mac.call_abs(&self.a, @intFromPtr(&rt.jit_op_fcn_apply2));
    try self.emit_check_u64_err(abs_pc);
    try C.mac.st32(&self.a, C.R.ret, C.R.sp, -12);
    try C.mac.subi64(&self.a, C.R.sp, 8);
}

/// Inline `Len` / `Head` / `Cardinality` on a resolved entry; any other shape takes the cold path.
pub fn emit_builtin_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const fn_id: stdlib.Fn = @fromBackingInt(@intCast(inst.a));
    if (inst.b != 1 or (fn_id != .len and fn_id != .head and fn_id != .cardinality)) {
        const helper = @import("jit_rt_ops.zig").jit_op_builtin;
        return self.emit_tier_a_inst_stack(@intFromPtr(&helper), inst, abs_pc);
    }
    const tos_in = self.tos_depth;
    const want_tag: u8 = if (fn_id == .cardinality) jc.tag_set_enum else jc.tag_tuple;
    try self.tos_load_1(w.w0);
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, want_tag);
    const m0 = try m.jcc(a, .ne);
    var extra: [3]?Miss = .{ null, null, null };
    switch (fn_id) {
        .len => {
            try m.ld32(a, w.w0, w.entry, jc.entry_off_n);
            try m.cmpi32(a, w.w0, 1024);
            extra[0] = try m.jcc(a, .hi);
            try m.addi32(a, w.w0, jc.small_int_zero);
        },
        .head => {
            try m.ld32(a, w.w1, w.entry, jc.entry_off_n);
            extra[0] = try m.jz32(a, w.w1);
            try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
            try m.ld32_idx(a, w.w0, w.ids, w.w2, 0);
        },
        .cardinality => {
            try m.ld8(a, w.w2, w.entry, jc.entry_off_deep);
            extra[0] = try m.jz32(a, w.w2);
            try m.ld32(a, w.w2, w.entry, jc.entry_off_b);
            extra[1] = try m.jnz32(a, w.w2);
            try m.ld32(a, w.w0, w.entry, jc.entry_off_n);
            try m.cmpi32(a, w.w0, 1024);
            extra[2] = try m.jcc(a, .hi);
            try m.addi32(a, w.w0, jc.small_int_zero);
        },
        else => unreachable,
    }
    try self.tos_replace_1(w.w0);
    const res_pos = self.a.pos();
    for ([_]?Miss{ m0, extra[0], extra[1], extra[2] }) |mj| {
        const jp = mj orelse continue;
        try self.cold(.tier_a_stack_misc, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @bitCast(inst),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

// ---------------------------------------------------------------- definition calls

fn emit_rec0_mru_way(
    self: anytype,
    def_id: u16,
    way: u1,
    base_reg: anytype,
    st: u32,
    cnt: u32,
    hits: *[4]Miss,
    n_hit: *usize,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(def_id < 64);
    assert(cnt >= 1);
    assert(cnt <= 4);
    var nexts: [10]Miss = undefined;
    var n_next: usize = 0;
    const mru_off: u32 = vm_off_rec0_mru + (@as(u32, def_id) * 2 + way) * @sizeOf(Rec0Mru);
    try m.lea64(a, w.ids, w.entry, mru_off);
    try m.cmp_mem64(a, w.tos[1], w.ids, mru_off_gen);
    nexts[n_next] = try m.jcc(a, .ne);
    n_next += 1;
    try m.ld8(a, w.w0, w.ids, mru_off_cnt);
    try m.cmpi32(a, w.w0, cnt);
    nexts[n_next] = try m.jcc(a, .ne);
    n_next += 1;
    for (0..cnt) |k| {
        try m.ld32(a, w.w0, base_reg, @as(i32, @intCast(st + k)) * 4);
        try m.cmp_mem32(a, w.w0, w.ids, mru_off_slots + @as(i32, @intCast(k)) * 4);
        nexts[n_next] = try m.jcc(a, .ne);
        n_next += 1;
    }
    const j_not_perm = try m.jz_mem8(a, w.ids, mru_off_is_perm);
    try m.ld32(a, w.w0, w.ids, mru_off_result);
    hits[n_hit.*] = try m.jmp(a);
    n_hit.* += 1;
    m.bind(a, j_not_perm);
    try m.ld64(a, w.w1, w.ctx, jc.ctx_off("scratch_epoch"));
    try m.cmp_mem64(a, w.w1, w.ids, mru_off_local_epoch);
    nexts[n_next] = try m.jcc(a, .ne);
    n_next += 1;
    try m.ld64(a, w.w1, w.ctx, jc.ctx_off("pool_ptr"));
    try m.cmp_mem64(a, w.w1, w.ids, mru_off_local_pool);
    nexts[n_next] = try m.jcc(a, .ne);
    n_next += 1;
    try m.ld32(a, w.w0, w.ids, mru_off_local_result);
    nexts[n_next] = try m.jnone32(a, w.w0);
    n_next += 1;
    hits[n_hit.*] = try m.jmp(a);
    n_hit.* += 1;
    for (nexts[0..n_next]) |jp| m.bind(a, jp);
}

/// Inline 2-way `vm.rec0_mru[def_id]` probe for arity-0 single-var packed pure defs.
/// Returns the jump-over-helper patch on hit (or null when ineligible).
fn try_emit_inline_rec0_mru(self: anytype, def_id: u16, primed: bool) Err!?Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.tos_depth == 0);
    assert(def_id < self.model.rec_defs.len);
    const sc = self.schema orelse return null;
    const def = self.model.rec_defs[def_id];
    if (def.arity != 0 or def_id >= 64 or @popCount(def.read_cur_mask) != 1) return null;
    const vi: usize = @intCast(@ctz(def.read_cur_mask));
    if (vi >= sc.n_vars) return null;
    const st: u32 = sc.var_slot_start[vi];
    const cnt: u32 = sc.var_slot_count[vi];
    if (cnt == 0 or cnt > 4) return null;
    var misses: [6]Miss = undefined;
    var n_miss: usize = 0;
    try m.ld32(a, w.w1, w.ctx, jc.ctx_off("rec0_mru_lim"));
    var has_nonraw = false;
    for (0..cnt) |k| {
        if (!sc.slot_is_raw[st + k]) has_nonraw = true;
    }
    if (!has_nonraw) {
        misses[n_miss] = try m.jz32(a, w.w1);
        n_miss += 1;
    }
    const base_reg = if (primed) blk: {
        try m.ld64(a, w.tos[0], w.ctx, jc.off_nxts);
        misses[n_miss] = try m.jz64(a, w.tos[0]);
        n_miss += 1;
        break :blk w.tos[0];
    } else w.cur;
    for (0..cnt) |k| {
        const si = st + k;
        if (!sc.slot_is_raw[si]) {
            try m.ld32(a, w.w0, base_reg, @as(i32, @intCast(si)) * 4);
            try m.cmp32(a, w.w0, w.w1);
            misses[n_miss] = try m.jcc(a, .hs);
            n_miss += 1;
        }
    }
    try m.ld64(a, w.entry, w.ctx, jc.off_vm);
    try m.ld64(a, w.tos[1], w.entry, vm_off_rec_memo_gen);
    var hits: [4]Miss = undefined;
    var n_hit: usize = 0;
    const w0_idx: u1 = if (primed) 1 else 0;
    try emit_rec0_mru_way(self, def_id, w0_idx, base_reg, st, cnt, &hits, &n_hit);
    try emit_rec0_mru_way(self, def_id, w0_idx ^ 1, base_reg, st, cnt, &hits, &n_hit);
    const j_all_miss = try m.jmp(a);
    for (hits[0..n_hit]) |h| m.bind(a, h);
    try self.emit_stack_push_w0();
    const bit: u64 = @as(u64, 1) << @intCast(def_id);
    if (primed) {
        const j_nc = try m.jnz_mem32(a, w.ctx, jc.off_stride);
        try m.st32(a, w.w0, w.entry, jc.vm_off_call0_primed + @as(i32, def_id) * 4);
        try m.movi64(a, w.w1, bit);
        try m.or_mem64(a, w.entry, jc.vm_off_call0_pmask, w.w1, w.w2);
        m.bind(a, j_nc);
    } else {
        try m.st32(a, w.w0, w.entry, jc.vm_off_call0 + @as(i32, def_id) * 4);
        try m.movi64(a, w.w1, bit);
        try m.or_mem64(a, w.ctx, jc.off_call0m, w.w1, w.w2);
    }
    const j_done = try m.jmp(a);
    for (misses[0..n_miss]) |jp| m.bind(a, jp);
    m.bind(a, j_all_miss);
    return j_done;
}

/// Calls the memo helper (`primed` selects the primed table); a miss re-runs through Tier B.
pub fn emit_call_def_memo_probe(
    self: anytype,
    def_id: u16,
    primed: bool,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(def_id < self.model.rec_defs.len);
    assert(self.tos_depth == 0);
    if (def_id < 64) {
        const bit: u64 = @as(u64, 1) << @intCast(def_id);
        const j_dis = try C.mac.jtest_mem64(
            &self.a,
            .ne,
            C.R.ctx,
            jc.ctx_off("rec_memo_disabled_mask"),
            bit,
            C.R.w0,
            C.R.w1,
        );
        try self.push_cold_at(.tier_b_call_ret, j_dis, abs_pc, rel);
    }
    const j_mru_hit = try try_emit_inline_rec0_mru(self, def_id, primed);
    try C.mac.st64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try C.mac.mov64(&self.a, C.R.arg[0], C.R.ctx);
    try C.mac.movi32(&self.a, C.R.arg[1], def_id);
    const helper = if (primed)
        @intFromPtr(&rt.jit_try_call_memo_primed)
    else
        @intFromPtr(&rt.jit_try_call_memo);
    try C.mac.call_abs(&self.a, helper);
    try C.mac.ld64(&self.a, C.R.sp, C.R.ctx, jc.off_sp);
    try self.emit_reload_perm();
    try C.mac.cmpi32(&self.a, C.R.ret, 1);
    try self.push_cold_at(.tier_b_call_ret, try C.mac.jcc(&self.a, .eq), abs_pc, rel);
    try self.push_cold_at(.err_ret, try C.mac.jcc(&self.a, .hi), abs_pc, rel);
    if (j_mru_hit) |jh| C.mac.bind(&self.a, jh);
}

/// Arity-0 definition value cache (`call0_vals`, or the primed table when `primed`): hit pushes
/// the cached value, a pure definition falls back to the memo probe, otherwise Tier B.
fn emit_call0_cached(
    self: anytype,
    def: general_ir.CompiledDef,
    def_id: u16,
    primed: bool,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(def.arity == 0);
    assert(def_id < 64);
    assert(self.tos_depth == 0);
    assert(abs_pc < self.code.len);
    const bit: u64 = @as(u64, 1) << @intCast(def_id);
    const j1 = try m.jnz_mem32(&self.a, w.ctx, jc.off_pdepth);
    if (primed) try m.ld64(&self.a, w.entry, w.ctx, jc.off_vm);
    const j2 = if (primed)
        try m.jtest_mem64(&self.a, .eq, w.entry, jc.vm_off_call0_pmask, bit, w.w0, w.w1)
    else
        try m.jtest_mem64(&self.a, .eq, w.ctx, jc.off_call0m, bit, w.w0, w.w1);
    if (!primed) try m.ld64(&self.a, w.entry, w.ctx, jc.off_vm);
    const val_off: i32 = if (primed) jc.vm_off_call0_primed else jc.vm_off_call0;
    try m.ld32(&self.a, w.w0, w.entry, val_off + @as(i32, def_id) * 4);
    try self.emit_stack_push_w0();
    try self.push_cold_at(.tier_b_call_ret, j1, abs_pc, rel);
    if (!def.is_pure) return self.push_cold_at(.tier_b_call_ret, j2, abs_pc, rel);
    const j_done = try m.jmp(&self.a);
    m.bind(&self.a, j2);
    try emit_call_def_memo_probe(self, def_id, primed, abs_pc, rel);
    m.bind(&self.a, j_done);
}

pub fn emit_call_def_primed(
    self: anytype,
    def: general_ir.CompiledDef,
    def_id: u16,
    abs_pc: u32,
    rel: u32,
) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(def_id < self.model.rec_defs.len);
    if (def.arity == 0 and def_id < 64) {
        return emit_call0_cached(self, def, def_id, true, abs_pc, rel);
    }
    return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
}

pub fn emit_call_def(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    try self.flush_tos();
    if (inst.a >= self.model.rec_defs.len) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }
    const def = self.model.rec_defs[inst.a];
    if (inst.flags != 0) return emit_call_def_primed(self, def, inst.a, abs_pc, rel);
    if (def.arity == 0 and inst.a < 64) {
        return emit_call0_cached(self, def, inst.a, false, abs_pc, rel);
    }
    if (def.is_pure) return emit_call_def_memo_probe(self, inst.a, false, abs_pc, rel);
    return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
}

/// `load_or_call_thunk`: a cached local value is pushed; otherwise a return slot is pushed on
/// the thunk stack and control jumps to the thunk body.
pub fn emit_load_or_call_thunk(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    assert(self.exit_fallback_pos > 0);
    try self.flush_tos();
    if (inst.b >= self.unit_len or rel + 1 >= self.unit_len) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }
    try m.ld32(&self.a, w.w0, w.loc, @as(i32, inst.a) * 4);
    const j_miss = try m.jnone32(&self.a, w.w0);
    try self.emit_stack_push_w0();
    const j_done = try m.jmp(&self.a);
    m.bind(&self.a, j_miss);
    try m.ld32(&self.a, w.w1, w.ctx, jc.off_tp);
    try m.cmpi32(&self.a, w.w1, @intCast(general_ir.max_vm_thunks));
    try m.jcc_to(&self.a, .hs, self.exit_fallback_pos);
    try m.ld64(&self.a, w.entry, w.ctx, jc.off_vm);
    try m.lea64(&self.a, w.entry, w.entry, jc.vm_off_thunk_ret);
    try m.movi32(&self.a, w.w2, abs_pc + 1);
    try m.st32_idx(&self.a, w.w2, w.entry, w.w1);
    try m.addi32(&self.a, w.w1, 1);
    try m.st32(&self.a, w.w1, w.ctx, jc.off_tp);
    try self.emit_jump_to_rel(rel, inst.b);
    m.bind(&self.a, j_done);
}

/// Pops the thunk return slot and jumps to the permanent-offset code address it names.
pub fn emit_ret_thunk(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(self.code.len > 0);
    assert(self.a.pos() > 0);
    try self.flush_tos();
    assert(self.tos_depth == 0);
    try m.ld32(&self.a, w.w1, w.ctx, jc.off_tp);
    try m.subi32(&self.a, w.w1, 1);
    try m.st32(&self.a, w.w1, w.ctx, jc.off_tp);
    try m.ld64(&self.a, w.entry, w.ctx, jc.off_vm);
    try m.lea64(&self.a, w.entry, w.entry, jc.vm_off_thunk_ret);
    try m.ld32_idx(&self.a, w.w0, w.entry, w.w1, 0);
    try m.ld64(&self.a, w.ids, w.ctx, jc.off_p2o);
    try m.ld32_idx(&self.a, w.w0, w.ids, w.w0, 0);
    try m.add64(&self.a, w.w0, try self.pin_reg(.cbase, w.w2));
    try m.jmp_reg(&self.a, w.w0);
}

test "StackCall kinds are distinct and u32 arguments fit in a register-sized immediate" {
    try std.testing.expect(@backingInt(StackCall.u32_arg) != @backingInt(StackCall.inst_arg));
    try std.testing.expect(@backingInt(StackCall.eval_enabled) == 2);
    const inst: Inst = .{ .op = .eval_enabled, .a = 3 };
    const bits: u64 = @bitCast(inst);
    try std.testing.expectEqual(inst, @as(Inst, @bitCast(bits)));
}
