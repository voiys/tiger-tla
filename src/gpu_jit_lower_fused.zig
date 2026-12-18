//! Peephole fusion and branch-condition lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Everything is comptime-dispatched through `C.mac`.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");
const lower_seq = @import("gpu_jit_lower_seq.zig");

const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const max_stack = common.max_stack;

pub fn can_fuse(comptime C: type, t: anytype, next_i: usize) bool {
    assert(t.ops.len > 0 and t.in_h.len == t.ops.len + 1);
    if (next_i >= t.ops.len or t.is_target[next_i]) return false;
    if (comptime C.mac.caps.has_loops) {
        if (t.bail_at[next_i]) return false;
    }
    if (t.is_action and next_i == t.first_write_pc) return false;
    return t.in_h[next_i] >= 0;
}

pub fn try_emit_fused(comptime C: type, self: *C, t: anytype, i: usize, h: u32) Error!usize {
    const M = C.mac;
    assert(i < t.ops.len and h <= max_stack);
    if (!can_fuse(C, t, i + 1)) return 0;
    const op0 = t.ops[i];
    const op1 = t.ops[i + 1];
    const pc1: u32 = @intCast(i + 1);
    switch (op0) {
        .read_field => |rf| {
            if (try lower_tape.try_fuse_read_field_eq(C, self, t, i, h, rf)) return 4;
        },
        .push => |v| return try_fuse_push(C, self, t, i, h, v, op1),
        .read_bit => |bit| if (common.is_branch_op(op1)) {
            try emit_fused_read_bit_br(C, self, t, pc1, bit, op1, h);
            return 2;
        },
        .bool_not => if (common.is_branch_op(op1)) {
            try self.load_slot(t, M.R.acc, h - 1);
            try M.as_bool_jcc(&self.a, M.R.acc);
            try self.emit_bail_cond(t, .hi);
            common.discard_above(t, h - 1);
            if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 1);
            try M.test32(&self.a, M.R.acc);
            try emit_branch_cc(C, self, t, pc1, op1, .eq);
            return 2;
        },
        .eq => if (common.is_branch_op(op1)) {
            try self.load_slot(t, M.R.acc, h - 2);
            try self.load_slot(t, M.R.t1, h - 1);
            common.discard_above(t, h - 2);
            if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
            try M.cmp64(&self.a, M.R.acc, M.R.t1);
            try emit_branch_cc(C, self, t, pc1, op1, .eq);
            return 2;
        },
        .int_cmp => |cmp| if (common.is_branch_op(op1)) {
            try self.load_slot(t, M.R.acc, h - 2);
            try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
            try self.emit_bail_cond(t, .ne);
            try self.load_slot(t, M.R.t1, h - 1);
            try M.as_int_jcc(&self.a, M.R.t1, M.R.t2);
            try self.emit_bail_cond(t, .ne);
            common.discard_above(t, h - 2);
            if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
            try M.cmp32(&self.a, M.R.acc, M.R.t1);
            try emit_branch_cc(C, self, t, pc1, op1, arch.cmp_cond(cmp));
            return 2;
        },
        .test_mask_any, .test_mask_none => if (common.is_branch_op(op1)) {
            try emit_fused_mask_br(C, self, t, pc1, op0, op1, h);
            return 2;
        },
        else => {},
    }
    return 0;
}

fn try_fuse_push(
    comptime C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    v: u64,
    op1: GpuOp,
) Error!usize {
    const M = C.mac;
    assert(i + 1 < t.ops.len and h <= max_stack);
    switch (op1) {
        .seq_index => |r| {
            const fused = try lower_seq.try_emit_const_seq_index(C, self, t, r, v, h);
            return if (fused) 2 else 0;
        },
        .store_local => |slot| {
            try M.movi64(&self.a, M.R.acc, v);
            try self.emit_store_local_reg(t, @intCast(i + 1), slot, M.R.acc);
            return 2;
        },
        .int_add, .int_sub => return try_fuse_push_addsub(C, self, t, h, v, op1 == .int_add),
        .eq => return emit_fuse_push_cmp(C, self, t, i, h, v, null),
        .int_cmp => |cmp| return emit_fuse_push_cmp(C, self, t, i, h, v, cmp),
        else => return 0,
    }
}

fn try_fuse_push_addsub(
    comptime C: type,
    self: *C,
    t: anytype,
    h: u32,
    v: u64,
    is_add: bool,
) Error!usize {
    const M = C.mac;
    assert(h >= 1 and h <= max_stack);
    const sv: i64 = @bitCast(v);
    const iv = std.math.cast(i32, sv) orelse return 0;
    try self.load_slot(t, M.R.acc, h - 1);
    try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
    try self.emit_bail_cond(t, .ne);
    if (comptime M.caps.is_a64) {
        try M.movi32(&self.a, M.R.t1, @bitCast(iv));
        if (is_add) {
            try self.a.adds_rr32(M.R.acc, M.R.acc, M.R.t1);
        } else {
            try self.a.subs_rr32(M.R.acc, M.R.acc, M.R.t1);
        }
        try self.emit_bail_jcc(t, .vs);
        try self.a.sxtw(M.R.acc, M.R.acc);
    } else {
        if (is_add) try M.addi64(&self.a, M.R.acc, M.R.acc, iv) else {
            try M.subi64(&self.a, M.R.acc, M.R.acc, iv);
        }
        try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    try self.store_slot(t, h - 1, M.R.acc);
    assert(self.a.pos() > 0);
    return 2;
}

fn emit_fuse_push_cmp(
    comptime C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    v: u64,
    int_cmp: ?ir.IntCmp,
) Error!usize {
    const M = C.mac;
    assert(i + 1 < t.ops.len and h >= 1);
    const cond: arch.Cond = if (int_cmp) |c| arch.cmp_cond(c) else .eq;
    const iv_opt: ?i32 = if (int_cmp != null)
        std.math.cast(i32, @as(i64, @bitCast(v)))
    else
        null;
    if (int_cmp != null and iv_opt == null) return 0;
    try self.load_slot(t, M.R.acc, h - 1);
    if (int_cmp != null) {
        try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    const fused_br = can_fuse(C, t, i + 2) and common.is_branch_op(t.ops[i + 2]);
    if (fused_br) {
        const br = t.ops[i + 2];
        common.discard_above(t, h - 1);
        if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
        if (iv_opt) |iv| try M.cmp_i32_imm(&self.a, M.R.acc, iv) else {
            try M.cmp_u64_imm(&self.a, M.R.acc, v);
        }
        try emit_branch_cc(C, self, t, @intCast(i + 2), br, cond);
        assert(self.a.pos() > 0);
        return 3;
    }
    if (iv_opt) |iv| try M.cmp_i32_imm(&self.a, M.R.acc, iv) else {
        try M.cmp_u64_imm(&self.a, M.R.acc, v);
    }
    try M.setcc32(&self.a, M.R.acc, cond);
    try self.store_slot(t, h - 1, M.R.acc);
    assert(self.a.pos() > 0);
    return 2;
}

fn emit_fused_read_bit_br(
    comptime C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    bit: u16,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br));
    if (bit >= self.prog.total_bits) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    if (br != .guard_bail_if_false) try self.flush_cache(t, h);
    const ln: i32 = @intCast((bit >> 6) * 8);
    const sh: u6 = @truncate(bit);
    try M.ld64(&self.a, M.R.acc, M.R.cur, ln);
    if (comptime M.caps.is_a64) {
        try self.a.ubfx64(M.R.acc, M.R.acc, sh, 1);
        try M.test32(&self.a, M.R.acc);
    } else {
        try M.shr_i64(&self.a, M.R.acc, M.R.acc, sh);
        try self.a.test_ri32(M.R.acc, 1);
    }
    try emit_branch_cc(C, self, t, br_pc, br, .ne);
    assert(self.a.pos() > 0);
}

fn emit_fused_mask_br(
    comptime C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    op: GpuOp,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br));
    const m: WordVal = switch (op) {
        .test_mask_any, .test_mask_none => |w| w,
        else => unreachable,
    };
    if (br != .guard_bail_if_false) try self.flush_cache(t, h);
    try M.set_bool(&self.a, M.R.acc, false);
    for (0..self.lanes) |ln| {
        if (m[ln] == 0) continue;
        try M.ld64(&self.a, M.R.t2, M.R.cur, @intCast(ln * 8));
        try M.and_imm64(&self.a, M.R.t2, M.R.t2, m[ln]);
        try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t2);
    }
    try M.test64(&self.a, M.R.acc);
    const cond: arch.Cond = if (op == .test_mask_any) .ne else .eq;
    try emit_branch_cc(C, self, t, br_pc, br, cond);
    assert(self.a.pos() > 0);
}

pub fn emit_branch_cc(
    comptime C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    br: GpuOp,
    cond_true: arch.Cond,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br) and br_pc < t.ops.len);
    switch (br) {
        .jump_if_true => |tgt| {
            const far = if (comptime M.caps.use_far_patches) t.use_far else false;
            const p = try M.patch_jcc(&self.a, far, cond_true);
            try t.jmp_patches.append(self.gpa, C.make_jmp_patch(p, tgt));
        },
        .jump_if_false => |tgt| {
            const far = if (comptime M.caps.use_far_patches) t.use_far else false;
            const p = try M.patch_jcc(&self.a, far, cond_true.invert());
            try t.jmp_patches.append(self.gpa, C.make_jmp_patch(p, tgt));
        },
        .guard_bail_if_false => {
            if (comptime M.caps.has_loops) {
                if (!t.can_emit(br_pc)) {
                    try self.emit_bail_cond(t, cond_true.invert());
                    return;
                }
                const k = t.ctx[br_pc];
                if (k >= 0) {
                    const loop = t.loops.items[@intCast(k)];
                    assert(loop.mode == .emit);
                    assert(t.cache_slot[0] < 0 or t.cache_slot[0] >= loop.h0);
                    assert(t.cache_slot[1] < 0 or t.cache_slot[1] >= loop.h0);
                    const p = try M.patch_jcc(&self.a, t.use_far, cond_true.invert());
                    try t.jmp_patches.append(self.gpa, C.make_jmp_patch(p, loop.end - 1));
                    return;
                }
            }
            const j_ok = try M.jcc_fwd(&self.a, cond_true);
            try M.set_bool(&self.a, M.R.acc, false);
            try self.emit_done_jmp(t);
            M.patch_cond(&self.a, j_ok, self.a.pos());
        },
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}
