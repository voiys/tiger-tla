//! Core tape-op lowering shared by `gpu_jit_a64` and `gpu_jit_x64`: stack, logic, int_in_*,
//! arithmetic, bitset, read, mask tests, and control ops. Comptime-dispatched via `C.mac`.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower_read = @import("gpu_jit_lower_read.zig");
const lower_seq = @import("gpu_jit_lower_seq.zig");
const lower_write = @import("gpu_jit_lower_write.zig");

const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const max_stack = common.max_stack;

pub fn emit_op(C: type, self: *C, t: anytype, pc: u32, op: GpuOp, h: u32) Error!void {
    assert(h <= max_stack);
    assert(pc < t.ops.len);
    const at = self.a.pos();
    switch (op) {
        .push, .drop, .dup, .load_local, .store_local, .at, .save_at => {
            try emit_stack_op(C, self, t, pc, op, h);
        },
        .eq, .bool_not, .int_cmp, .int_in_range, .int_in_bit_mask, .int_in_slice => {
            try emit_logic_op(C, self, t, pc, op, h);
        },
        .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
            try emit_arith_op(C, self, t, pc, op, h);
        },
        .set_union, .set_inter, .set_diff, .set_subseteq, .set_card => {
            try emit_set_op(C, self, t, op, h);
        },
        .set_bit_test, .set_add_int, .set_rem_int => |dom| {
            try emit_set_elem_op(C, self, t, pc, op, dom, h);
        },
        .read_bit, .read_next_bit, .read_field => try emit_read_dispatch(C, self, t, pc, op, h),
        .pop_count => |m| try lower_read.emit_pop_count(C, self, t, m, h),
        .test_mask_any, .test_mask_all, .test_mask_none => {
            try lower_read.emit_mask_test(C, self, t, op, h);
        },
        .jump, .jump_if_false, .jump_if_true, .guard_bail_if_false, .bail => {
            try lower_read.emit_ctrl_op(C, self, t, pc, op, h);
        },
        .loop_int, .loop_idx, .loop_set_bit => {
            if (comptime C.mac.caps.has_loops) {
                try self.emit_loop_begin(t, pc, h);
            } else {
                return error.Unsupported;
            }
        },
        .seq_len,
        .seq_head,
        .seq_index,
        .seq_tail,
        .seq_append,
        .seq_copy,
        .fcn_index,
        .except_update,
        .lut_lookup,
        .patch_bit_set_dyn,
        => try lower_seq.emit_helper_op(C, self, t, op, h),
        .assign_field,
        .patch_field,
        .or_bit,
        .clear_bit,
        .patch_bit_set,
        .patch_bit_clear,
        .unchanged,
        .copy_unchanged,
        .mark_assigned,
        .write_zero_mask,
        .emit_state,
        .emit_state_mult,
        .host_eval_scalar,
        .host_write_place,
        => try lower_write.emit_write_op(C, self, t, pc, op, h),
        else => return error.Unsupported,
    }
    assert(self.a.pos() >= at);
}

fn emit_read_dispatch(C: type, self: *C, t: anytype, pc: u32, op: GpuOp, h: u32) Error!void {
    assert(h <= max_stack);
    assert(t.ops.len > 0);
    switch (op) {
        .read_bit => try lower_read.emit_read_op(C, self, t, pc, op, h),
        .read_next_bit => |bit| {
            if (t.is_action and t.static_oa.elide_oa) {
                try emit_read_next_bit_static(C, self, t, bit, h);
            } else {
                try lower_read.emit_read_op(C, self, t, pc, op, h);
            }
        },
        .read_field => |rf| {
            if (t.is_action and rf.source == .next and t.static_oa.elide_oa) {
                try emit_read_next_field_static(C, self, t, rf.field, h);
            } else {
                try lower_read.emit_read_op(C, self, t, pc, op, h);
            }
        },
        else => unreachable,
    }
}

fn emit_read_next_bit_static(C: type, self: *C, t: anytype, bit: u16, h: u32) Error!void {
    const M = C.mac;
    assert(t.is_action);
    assert(t.static_oa.elide_oa);
    if (bit >= self.prog.total_bits) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    const ln: usize = bit >> 6;
    const sh: u6 = @truncate(bit);
    const dst = try arch.alloc_slot(self, t, h);
    if (comptime M.caps.is_a64) {
        if (t.os_in_regs) {
            try self.a.ubfx64(dst, M.R.os_regs[ln], sh, 1);
            return;
        }
        try M.ld64(&self.a, dst, M.R.ctx, arch.off_os + @as(i32, @intCast(ln * 8)));
        try self.a.ubfx64(dst, dst, sh, 1);
    } else {
        try M.ld64(&self.a, dst, M.R.ctx, arch.off_os + @as(i32, @intCast(ln * 8)));
        try M.shr_i64(&self.a, dst, dst, sh);
        try self.a.alu_ri32(.and_op, dst, 1);
    }
}

fn emit_read_next_field_static(C: type, self: *C, t: anytype, f: ir.Field, h: u32) Error!void {
    const M = C.mac;
    assert(t.is_action);
    assert(t.static_oa.elide_oa);
    if (@as(u32, f.offset) + f.width > self.prog.total_bits or f.width > 64) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    const dst = try arch.alloc_slot(self, t, h);
    if (f.width == 0) {
        try M.set_bool(&self.a, dst, false);
    } else if (comptime M.caps.is_a64) {
        if (t.os_in_regs) {
            const ln: usize = f.offset >> 6;
            const sh: u6 = @truncate(f.offset);
            if (@as(u32, sh) + f.width <= 64) {
                if (sh == 0 and f.width == 64) {
                    try self.a.mov_rr64(dst, M.R.os_regs[ln]);
                } else {
                    try self.a.ubfx64(dst, M.R.os_regs[ln], sh, @intCast(f.width));
                }
            } else {
                try self.a.extr64(dst, M.R.os_regs[ln + 1], M.R.os_regs[ln], sh);
                if (f.width < 64) try self.a.ubfx64(dst, dst, 0, @intCast(f.width));
            }
        } else {
            try M.lea64(&self.a, M.R.pacc, M.R.ctx, arch.off_os);
            try M.gf(&self.a, M.R.pacc, f.offset, f.width, dst, M.R.t1);
        }
    } else {
        try M.lea64(&self.a, M.R.pacc, M.R.ctx, arch.off_os);
        try M.gf(&self.a, M.R.pacc, f.offset, f.width, dst, M.R.t1);
    }
    try lower_read.finish_read_reg(self, t, f, dst, false);
}

fn emit_stack_op(C: type, self: *C, t: anytype, pc: u32, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    assert(pc < t.ops.len);
    switch (op) {
        .push => |v| try self.store_imm_slot(t, h, v),
        .drop => common.discard_above(t, h - 1),
        .dup => {
            const src = try arch.peek_slot(self, t, h - 1, M.R.acc);
            const dst = try arch.alloc_slot(self, t, h);
            try M.mov64(&self.a, dst, src);
        },
        .load_local => |slot| {
            if (!t.facts.skip_lm(pc)) {
                try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_lm);
                if (comptime M.caps.is_a64) {
                    try self.a.ubfx64(M.R.acc, M.R.acc, slot, 1);
                    try self.emit_bail_zero(t, false, M.R.acc);
                } else {
                    try M.movi64(&self.a, M.R.t1, @as(u64, 1) << slot);
                    try self.a.test_rr64(M.R.acc, M.R.t1);
                    try self.emit_bail_cond(t, .eq);
                }
            }
            const dst = try arch.alloc_slot(self, t, h);
            try M.ld64(&self.a, dst, M.R.ctx, arch.off_locals + @as(i32, slot) * 8);
        },
        .store_local => |slot| {
            const reg = try arch.peek_slot(self, t, h - 1, M.R.acc);
            common.discard_above(t, h - 1);
            try self.emit_store_local_reg(t, pc, slot, reg);
        },
        .at => {
            if (!t.facts.skip_at(pc)) {
                try M.ld32(&self.a, M.R.acc, M.R.ctx, arch.off_ath);
                try self.emit_bail_zero(t, false, M.R.acc);
            }
            const dst = try arch.alloc_slot(self, t, h);
            try M.ld64(&self.a, dst, M.R.ctx, arch.off_atv);
        },
        .save_at => {
            const reg = try arch.peek_slot(self, t, h - 1, M.R.acc);
            common.discard_above(t, h - 1);
            try M.st64(&self.a, M.R.ctx, arch.off_atv, reg);
            try M.movi32(&self.a, M.R.t1, 1);
            try M.st32(&self.a, M.R.ctx, arch.off_ath, M.R.t1);
        },
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}

/// Converts a dense slice of `3..64` i32 constants spanning `< 64` values into an `IntMask`.
pub fn try_slice_as_bitmask(vals: []const u64, r: ir.Range) ?ir.IntMask {
    assert(r.start <= vals.len);
    assert(r.len <= vals.len - r.start);
    if (r.len < 3 or r.len > 64) return null;
    const sl = vals[r.start..][0..r.len];
    var min_v = std.math.cast(i32, @as(i64, @bitCast(sl[0]))) orelse return null;
    var max_v = min_v;
    for (sl[1..]) |code| {
        const iv = std.math.cast(i32, @as(i64, @bitCast(code))) orelse return null;
        if (iv < min_v) min_v = iv;
        if (iv > max_v) max_v = iv;
    }
    if (@as(i64, max_v) - @as(i64, min_v) >= 64) return null;
    var mask: u64 = 0;
    for (sl) |code| {
        const iv: i32 = @intCast(@as(i64, @bitCast(code)));
        mask |= @as(u64, 1) << @intCast(@as(i64, iv) - @as(i64, min_v));
    }
    return .{ .base = min_v, .mask = mask };
}

/// If `m.mask` is a single contiguous run of 1-bits, returns the equivalent `i32` `IntRange`.
pub fn contiguous_mask_range(m: ir.IntMask) ?ir.IntRange {
    assert(m.mask != 0);
    const lo_bit: u6 = @intCast(@ctz(m.mask));
    const shifted = m.mask >> lo_bit;
    if ((shifted & (shifted +% 1)) != 0) return null;
    const cnt: u32 = @popCount(m.mask);
    assert(cnt >= 1);
    const lo64: i64 = @as(i64, m.base) + lo_bit;
    if (lo64 > std.math.maxInt(i32)) return .{ .lo = 1, .hi = 0 };
    const hi64: i64 = @min(lo64 + @as(i64, cnt) - 1, @as(i64, std.math.maxInt(i32)));
    return .{ .lo = @intCast(lo64), .hi = @intCast(hi64) };
}

fn emit_logic_op(C: type, self: *C, t: anytype, pc: u32, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(pc < t.ops.len);
    switch (op) {
        .eq => {
            const b = try arch.prepare_binop_slots(self, t, h);
            try M.cmp64(&self.a, b.dst, b.rhs);
            try M.setcc32(&self.a, b.dst, .eq);
        },
        .bool_not => {
            const dst = try arch.load_inplace_slot(self, t, h - 1);
            if (!t.facts.top0_is_bool(pc)) {
                try M.as_bool_jcc(&self.a, dst);
                try self.emit_bail_cond(t, .hi);
            }
            if (comptime M.caps.is_a64) {
                try M.eor_imm1(&self.a, dst);
            } else {
                try self.a.alu_ri64(.xor_op, dst, 1);
            }
        },
        .int_cmp => |cmp| {
            const b = try prepare_checked_int_binop(C, self, t, pc, h);
            try M.cmp32(&self.a, b.dst, b.rhs);
            try M.setcc32(&self.a, b.dst, arch.cmp_cond(cmp));
        },
        .int_in_range => |r| try emit_int_in_range(C, self, t, pc, r, h),
        .int_in_bit_mask => |m| try emit_int_in_bit_mask(C, self, t, pc, m, h),
        .int_in_slice => |r| try emit_int_in_slice(C, self, t, pc, r, h),
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}

fn load_checked_int_inplace(C: type, self: *C, t: anytype, pc: u32, h: u32) Error!C.mac.Reg {
    const M = C.mac;
    assert(h >= 1);
    assert(pc < t.ops.len);
    const dst = try arch.load_inplace_slot(self, t, h - 1);
    if (!t.facts.top0_is_int32(pc)) {
        try M.as_int_jcc(&self.a, dst, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    return dst;
}

fn prepare_checked_int_binop(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    h: u32,
) Error!arch.BinopRegs(C.mac.Reg) {
    const M = C.mac;
    assert(h >= 2);
    assert(pc < t.ops.len);
    const b = try arch.prepare_binop_slots(self, t, h);
    if (!t.facts.top1_is_int32(pc)) {
        try M.as_int_jcc(&self.a, b.dst, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    if (!t.facts.top0_is_int32(pc)) {
        try M.as_int_jcc(&self.a, b.rhs, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    return b;
}

fn emit_int_in_range(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    r: ir.IntRange,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(h <= max_stack);
    const at = self.a.pos();
    const dst = try load_checked_int_inplace(C, self, t, pc, h);
    if (r.lo > r.hi) {
        try M.set_bool(&self.a, dst, false);
    } else {
        const span: u64 = @intCast(@as(i64, r.hi) - @as(i64, r.lo));
        try M.add_i64_imm(&self.a, dst, dst, -@as(i64, r.lo));
        try M.cmp_u64_imm(&self.a, dst, span);
        try M.setcc32(&self.a, dst, .ls);
    }
    assert(self.a.pos() > at);
}

fn emit_int_in_bit_mask(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    m: ir.IntMask,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(pc < t.ops.len);
    if (m.mask == 0) {
        const dst = try load_checked_int_inplace(C, self, t, pc, h);
        try M.set_bool(&self.a, dst, false);
        return;
    }
    if (contiguous_mask_range(m)) |rng| {
        return emit_int_in_range(C, self, t, pc, rng, h);
    }
    const dst = try load_checked_int_inplace(C, self, t, pc, h);
    const hi_bit: u64 = 63 - @as(u64, @clz(m.mask));
    try M.add_i64_imm(&self.a, dst, dst, -@as(i64, m.base));
    try M.cmp_u64_imm(&self.a, dst, hi_bit);
    const j_oob = try M.jcc_fwd(&self.a, .hi);
    if (comptime M.caps.is_a64) {
        try M.movi64(&self.a, M.R.t1, m.mask);
        try M.shr_r64(&self.a, dst, M.R.t1, dst);
        try self.a.ubfx64(dst, dst, 0, 1);
    } else {
        try M.mov64(&self.a, M.R.t1, dst);
        try M.movi64(&self.a, dst, m.mask);
        try self.a.shr_cl64(dst);
        try self.a.alu_ri32(.and_op, dst, 1);
    }
    const j_end = try M.jump_fwd(&self.a, null);
    M.patch_cond(&self.a, j_oob, self.a.pos());
    try M.set_bool(&self.a, dst, false);
    M.patch_fwd(&self.a, j_end, self.a.pos());
    assert(self.a.pos() > 0);
}

fn emit_int_in_slice(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    r: ir.Range,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(pc < t.ops.len);
    const vals = self.prog.values;
    if (r.start > vals.len or r.len > vals.len - r.start) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    if (try_slice_as_bitmask(vals, r)) |bm| {
        return emit_int_in_bit_mask(C, self, t, pc, bm, h);
    }
    if (r.len <= 8) {
        const dst = try load_checked_int_inplace(C, self, t, pc, h);
        var hits: [8]u32 = undefined;
        var nh: usize = 0;
        for (vals[r.start..][0..r.len]) |code| {
            const s: i64 = @bitCast(code);
            const iv = std.math.cast(i32, s) orelse {
                t.cache_slot = .{ -1, -1 };
                return self.emit_bail_jmp(t);
            };
            try M.cmp_i32_imm(&self.a, dst, iv);
            hits[nh] = try M.jcc_fwd(&self.a, .eq);
            nh += 1;
        }
        try M.set_bool(&self.a, dst, false);
        const j_end = try M.jump_fwd(&self.a, null);
        const hit_pos = self.a.pos();
        for (hits[0..nh]) |p| M.patch_cond(&self.a, p, hit_pos);
        try M.set_bool(&self.a, dst, true);
        M.patch_fwd(&self.a, j_end, self.a.pos());
        return;
    }
    try self.load_slot(t, M.R.arg[3], h - 1);
    try self.flush_cache(t, h - 1);
    try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
    try M.movi32(&self.a, M.R.arg[1], r.start);
    try M.movi32(&self.a, M.R.arg[2], r.len);
    try M.lea64(&self.a, M.R.arg[4], M.R.sp, C.slot_disp(h - 1));
    try M.call_abs(&self.a, @intFromPtr(&jrt.jit_int_in_slice));
    try self.emit_bail_nonzero(t, false, M.R.acc);
    assert(self.a.pos() > 0);
}

fn emit_arith_op(C: type, self: *C, t: anytype, pc: u32, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(pc < t.ops.len);
    switch (op) {
        .int_add, .int_sub, .int_mul => {
            const b = try prepare_checked_int_binop(C, self, t, pc, h);
            if (comptime M.caps.is_a64) {
                try emit_arith_a64(self, t, op, b.dst, b.rhs);
            } else {
                switch (op) {
                    .int_add => try M.add64(&self.a, b.dst, b.dst, b.rhs),
                    .int_sub => try M.sub64(&self.a, b.dst, b.dst, b.rhs),
                    .int_mul => try self.a.imul_rr64(b.dst, b.rhs),
                    else => unreachable,
                }
                try M.as_int_jcc(&self.a, b.dst, M.R.t2);
                try self.emit_bail_cond(t, .ne);
            }
        },
        .int_neg => {
            const dst = try load_checked_int_inplace(C, self, t, pc, h);
            if (comptime M.caps.is_a64) {
                try self.a.negs32(dst, dst);
                try self.emit_bail_jcc(t, .vs);
                try self.a.sxtw(dst, dst);
            } else {
                try self.a.neg_r64(dst);
                try M.as_int_jcc(&self.a, dst, M.R.t2);
                try self.emit_bail_cond(t, .ne);
            }
        },
        .int_div_floor, .int_mod => {
            if (comptime M.caps.inline_divmod) {
                try self.emit_divmod_inline(t, pc, op == .int_div_floor, h);
            } else {
                try self.load_slot(t, M.R.arg[0], h - 2);
                try self.load_slot(t, M.R.arg[1], h - 1);
                try self.flush_cache(t, h - 2);
                try M.lea64(&self.a, M.R.arg[2], M.R.sp, C.slot_disp(h - 2));
                const fp = if (op == .int_div_floor)
                    @intFromPtr(&jrt.jit_int_div_floor)
                else
                    @intFromPtr(&jrt.jit_int_mod);
                try M.call_abs(&self.a, fp);
                try self.emit_bail_nonzero(t, false, M.R.acc);
            }
        },
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}

fn emit_arith_a64(self: anytype, t: anytype, op: GpuOp, dst: anytype, rhs: anytype) Error!void {
    assert(t.ops.len > 0);
    assert(dst != rhs);
    switch (op) {
        .int_add => {
            try self.a.adds_rr32(dst, dst, rhs);
            try self.emit_bail_jcc(t, .vs);
            try self.a.sxtw(dst, dst);
        },
        .int_sub => {
            try self.a.subs_rr32(dst, dst, rhs);
            try self.emit_bail_jcc(t, .vs);
            try self.a.sxtw(dst, dst);
        },
        .int_mul => {
            try self.a.smull(dst, dst, rhs);
            try self.a.sxtw(.x2, dst);
            try self.a.cmp_rr64(dst, .x2);
            try self.emit_bail_jcc(t, .ne);
        },
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}

fn emit_set_op(C: type, self: *C, t: anytype, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(h >= 1);
    switch (op) {
        .set_union => {
            const b = try arch.prepare_binop_slots(self, t, h);
            try M.or64(&self.a, b.dst, b.dst, b.rhs);
        },
        .set_inter => {
            const b = try arch.prepare_binop_slots(self, t, h);
            try M.and64(&self.a, b.dst, b.dst, b.rhs);
        },
        .set_diff => {
            const b = try arch.prepare_binop_slots(self, t, h);
            try M.bic64(&self.a, b.dst, b.dst, b.rhs);
        },
        .set_subseteq => {
            const b = try arch.prepare_binop_slots(self, t, h);
            if (comptime M.caps.is_a64) {
                try M.bic64(&self.a, b.dst, b.dst, b.rhs);
                try M.test64(&self.a, b.dst);
            } else {
                try self.a.not_r64(b.rhs);
                try self.a.test_rr64(b.dst, b.rhs);
            }
            try M.setcc32(&self.a, b.dst, .eq);
        },
        .set_card => {
            const dst = try arch.load_inplace_slot(self, t, h - 1);
            try self.emit_popcnt_reg(dst);
        },
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}

fn emit_set_elem_op(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    op: GpuOp,
    dom: ir.IntRange,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(pc < t.ops.len);
    if (comptime M.caps.set_rem_oob_nop) {
        if (dom.lo > dom.hi or @as(i64, dom.hi) - @as(i64, dom.lo) >= 64) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        const span: u32 = @intCast(@as(i64, dom.hi) - @as(i64, dom.lo));
        assert(span <= 63);
        try self.load_slot(t, M.R.acc, h - 1);
        if (!t.facts.top0_is_int32(pc)) {
            try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
            try self.emit_bail_cond(t, .ne);
        }
        try M.add_i64_imm(&self.a, M.R.acc, M.R.acc, -@as(i64, dom.lo));
        try M.cmp_u64_imm(&self.a, M.R.acc, span);
        if (op == .set_add_int) {
            try self.emit_bail_cond(t, .hi);
            try M.movi64(&self.a, M.R.t2, 1);
            try M.shl_r64(&self.a, M.R.t2, M.R.t2, M.R.acc);
            common.discard_above(t, h - 1);
            const dst = try arch.load_inplace_slot(self, t, h - 2);
            try M.or64(&self.a, dst, dst, M.R.t2);
            return;
        }
        common.discard_above(t, h - 1);
        const dst = try arch.load_inplace_slot(self, t, h - 2);
        const j_oob = try M.jcc_fwd(&self.a, .hi);
        if (op == .set_bit_test) {
            try M.shr_r64(&self.a, dst, dst, M.R.acc);
            try self.a.ubfx64(dst, dst, 0, 1);
            const j_end = try M.jump_fwd(&self.a, null);
            M.patch_cond(&self.a, j_oob, self.a.pos());
            try M.set_bool(&self.a, dst, false);
            M.patch_fwd(&self.a, j_end, self.a.pos());
            return;
        }
        try M.movi64(&self.a, M.R.t2, 1);
        try M.shl_r64(&self.a, M.R.t2, M.R.t2, M.R.acc);
        try M.bic64(&self.a, dst, dst, M.R.t2);
        M.patch_cond(&self.a, j_oob, self.a.pos());
        return;
    }
    try emit_set_elem_x64(C, self, t, pc, op, dom, h);
}

fn emit_set_elem_x64(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    op: GpuOp,
    dom: ir.IntRange,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(!M.caps.set_rem_oob_nop);
    try self.load_slot(t, M.R.acc, h - 1);
    if (!t.facts.top0_is_int32(pc)) {
        try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    if (op == .set_bit_test) {
        try M.movi64(&self.a, M.R.t2, @bitCast(@as(i64, dom.lo)));
        try M.sub64(&self.a, M.R.acc, M.R.acc, M.R.t2);
        try M.cmp_u64_imm(&self.a, M.R.acc, 64);
        const j_oob = try M.jcc_fwd(&self.a, .hs);
        try M.mov64(&self.a, M.R.t1, M.R.acc);
        try self.load_slot(t, M.R.acc, h - 2);
        try self.a.shr_cl64(M.R.acc);
        try self.a.alu_ri32(.and_op, M.R.acc, 1);
        const j_end = try M.jump_fwd(&self.a, null);
        M.patch_cond(&self.a, j_oob, self.a.pos());
        try M.set_bool(&self.a, M.R.acc, false);
        M.patch_fwd(&self.a, j_end, self.a.pos());
        try self.store_slot(t, h - 2, M.R.acc);
        return;
    }
    try M.cmp_i32_imm(&self.a, M.R.acc, dom.lo);
    try self.emit_bail_cond(t, .lt);
    try M.cmp_i32_imm(&self.a, M.R.acc, dom.hi);
    try self.emit_bail_cond(t, .gt);
    try M.movi64(&self.a, M.R.t2, @bitCast(@as(i64, dom.lo)));
    try M.sub64(&self.a, M.R.acc, M.R.acc, M.R.t2);
    try M.cmp_u64_imm(&self.a, M.R.acc, 64);
    try self.emit_bail_cond(t, .hs);
    try M.mov64(&self.a, M.R.t1, M.R.acc);
    try M.movi32(&self.a, M.R.t2, 1);
    try self.a.shl_cl64(M.R.t2);
    try self.load_slot(t, M.R.acc, h - 2);
    if (op == .set_add_int) {
        try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t2);
    } else {
        try M.bic64(&self.a, M.R.acc, M.R.acc, M.R.t2);
    }
    try self.store_slot(t, h - 2, M.R.acc);
    assert(self.a.pos() > 0);
}
