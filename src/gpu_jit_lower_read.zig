//! Read, mask-test, and control-flow tape-op lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Everything is comptime-dispatched through `C.mac`; zero runtime overhead.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const lower_fused = @import("gpu_jit_lower_fused.zig");

const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const max_stack = common.max_stack;

pub fn emit_read_op(C: type, self: *C, t: anytype, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(h < max_stack);
    assert(self.prog.total_bits > 0);
    const at = self.a.pos();
    switch (op) {
        .read_bit => |bit| {
            if (bit >= self.prog.total_bits) {
                t.cache_slot = .{ -1, -1 };
                return self.emit_bail_jmp(t);
            }
            const ln: i32 = @intCast((bit >> 6) * 8);
            const sh: u6 = @truncate(bit);
            try M.ld64(&self.a, M.R.acc, M.R.cur, ln);
            if (comptime M.caps.is_a64) {
                try self.a.ubfx64(M.R.acc, M.R.acc, sh, 1);
            } else {
                try M.shr_i64(&self.a, M.R.acc, M.R.acc, sh);
                try self.a.alu_ri32(.and_op, M.R.acc, 1);
            }
            try self.store_slot(t, h, M.R.acc);
        },
        .read_next_bit => |bit| {
            if (bit >= self.prog.total_bits) {
                t.cache_slot = .{ -1, -1 };
                return self.emit_bail_jmp(t);
            }
            const ln: i32 = @intCast((bit >> 6) * 8);
            const sh: u6 = @truncate(bit);
            if (t.is_action) {
                try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_oa + ln);
                if (comptime M.caps.is_a64) {
                    try self.a.ubfx64(M.R.acc, M.R.acc, sh, 1);
                    try self.emit_bail_zero(t, false, M.R.acc);
                } else {
                    try M.shr_i64(&self.a, M.R.acc, M.R.acc, sh);
                    try self.a.test_ri32(M.R.acc, 1);
                    try self.emit_bail_cond(t, .eq);
                }
                try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_os + ln);
            } else {
                try self.emit_bail_zero(t, true, M.R.nx);
                try M.ld64(&self.a, M.R.acc, M.R.nx, ln);
            }
            if (comptime M.caps.is_a64) {
                try self.a.ubfx64(M.R.acc, M.R.acc, sh, 1);
            } else {
                try M.shr_i64(&self.a, M.R.acc, M.R.acc, sh);
                try self.a.alu_ri32(.and_op, M.R.acc, 1);
            }
            try self.store_slot(t, h, M.R.acc);
        },
        .read_field => |r| try emit_read_field(self, t, r, h),
        else => unreachable,
    }
    assert(self.a.pos() > at);
}

pub fn emit_read_field(
    self: anytype,
    t: anytype,
    r: ir.FieldRead,
    h: u32,
) Error!void {
    const C = @TypeOf(self.*);
    const M = C.mac;
    const f = r.field;
    assert(h < max_stack);
    assert(self.lanes >= 1);
    const at = self.a.pos();
    if (@as(u32, f.offset) + f.width > self.prog.total_bits or f.width > 64) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    if (f.width == 0) {
        try emit_zero_field_check(C, self, t, r);
        try M.set_bool(&self.a, M.R.acc, false);
    } else {
        const base_reg: M.Reg = if (r.source == .current) M.R.cur else blk: {
            if (t.is_action) {
                try emit_check_oa_field(C, self, t, f.offset, f.width);
                try M.lea64(&self.a, M.R.pacc, M.R.ctx, arch.off_os);
                break :blk M.R.pacc;
            }
            try self.emit_bail_zero(t, true, M.R.nx);
            break :blk M.R.nx;
        };
        try M.gf(&self.a, base_reg, f.offset, f.width, M.R.acc, M.R.t1);
    }
    const mask_w = ir.mask64(f.width);
    if (f.max_code < mask_w) {
        try M.cmp_u64_imm(&self.a, M.R.acc, f.max_code);
        try self.emit_bail_cond(t, .hi);
    }
    if (f.int_base) |base| {
        const max_raw = @min(f.max_code, mask_w);
        if (max_raw > std.math.maxInt(u32)) {
            try M.cmp_u64_imm(&self.a, M.R.acc, std.math.maxInt(u32));
            try self.emit_bail_cond(t, .hi);
        }
        if (base != 0) try M.add_i64_imm(&self.a, M.R.acc, M.R.acc, @as(i64, base));
        const hi_bound: i64 = @as(i64, base) +
            @as(i64, @intCast(@min(max_raw, std.math.maxInt(u32))));
        if (hi_bound > std.math.maxInt(i32)) {
            try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
            try self.emit_bail_cond(t, .ne);
        }
    }
    try self.store_slot(t, h, M.R.acc);
    assert(self.a.pos() > at);
}

fn emit_zero_field_check(C: type, self: *C, t: anytype, r: ir.FieldRead) Error!void {
    const M = C.mac;
    assert(r.field.width == 0);
    assert(self.lanes >= 1);
    if (comptime !M.caps.is_a64) return;
    if (r.source != .next) return;
    if (t.is_action) {
        if (r.field.assignment) |slot| {
            try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_lg);
            try self.a.ubfx64(M.R.acc, M.R.acc, slot, 1);
            try self.emit_bail_zero(t, false, M.R.acc);
        }
    } else {
        try self.emit_bail_zero(t, true, M.R.nx);
    }
}

fn emit_check_oa_field(C: type, self: *C, t: anytype, off: u16, wd: u8) Error!void {
    const M = C.mac;
    assert(wd > 0);
    assert(wd <= 64);
    const at = self.a.pos();
    const ln: i32 = @intCast((off >> 6) * 8);
    const sh: u6 = @truncate(off);
    const m = ir.mask64(wd);
    const lo_m = m << sh;
    try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_oa + ln);
    try M.movi64(&self.a, M.R.t1, lo_m);
    try M.and64(&self.a, M.R.acc, M.R.acc, M.R.t1);
    try M.cmp64(&self.a, M.R.acc, M.R.t1);
    try self.emit_bail_cond(t, .ne);
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        const hi_m = m >> rem;
        try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_oa + ln + 8);
        try M.movi64(&self.a, M.R.t1, hi_m);
        try M.and64(&self.a, M.R.acc, M.R.acc, M.R.t1);
        try M.cmp64(&self.a, M.R.acc, M.R.t1);
        try self.emit_bail_cond(t, .ne);
    }
    assert(self.a.pos() > at);
}

pub fn emit_pop_count(C: type, self: *C, t: anytype, m: WordVal, h: u32) Error!void {
    const M = C.mac;
    const is_w32 = self.prog.word_kind == .w32;
    assert(h < max_stack);
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    assert(!is_w32 or self.lanes == 1);
    const at = self.a.pos();
    var active: u32 = 0;
    for (0..self.lanes) |ln| {
        const lm = if (is_w32) m[ln] & std.math.maxInt(u32) else m[ln];
        if (lm != 0) active += 1;
    }
    if (active == 0) {
        try self.store_imm_slot(t, h, 0);
        assert(self.a.pos() > at);
        return;
    }
    var seen: u32 = 0;
    for (0..self.lanes) |ln| {
        const lm = if (is_w32) m[ln] & std.math.maxInt(u32) else m[ln];
        if (lm == 0) continue;
        try M.ld64(&self.a, M.R.acc, M.R.cur, @intCast(ln * 8));
        try M.and_imm64(&self.a, M.R.acc, M.R.acc, lm);
        try self.emit_popcnt_acc();
        if (active == 1) {
            seen += 1;
            continue;
        }
        if (seen == 0) {
            try M.mov64(&self.a, M.R.pacc, M.R.acc);
        } else {
            try M.add64(&self.a, M.R.pacc, M.R.pacc, M.R.acc);
        }
        seen += 1;
    }
    assert(seen == active);
    try self.store_slot(t, h, if (active == 1) M.R.acc else M.R.pacc);
    assert(self.a.pos() > at);
}

pub fn emit_mask_test(C: type, self: *C, t: anytype, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(h < max_stack);
    assert(self.lanes >= 1);
    const at = self.a.pos();
    const m: WordVal = switch (op) {
        .test_mask_any, .test_mask_all, .test_mask_none => |w| w,
        else => unreachable,
    };
    if (op == .test_mask_any or op == .test_mask_none) {
        try M.set_bool(&self.a, M.R.acc, false);
        for (0..self.lanes) |ln| {
            if (m[ln] == 0) continue;
            try M.ld64(&self.a, M.R.t2, M.R.cur, @intCast(ln * 8));
            try M.and_imm64(&self.a, M.R.t2, M.R.t2, m[ln]);
            try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t2);
        }
        try M.test64(&self.a, M.R.acc);
        try M.setcc32(&self.a, M.R.acc, if (op == .test_mask_any) .ne else .eq);
        try self.store_slot(t, h, M.R.acc);
        assert(self.a.pos() > at);
        return;
    }
    var fails: [8]u32 = undefined;
    var nf: usize = 0;
    for (0..self.lanes) |ln| {
        if (m[ln] == 0) continue;
        try M.ld64(&self.a, M.R.t1, M.R.cur, @intCast(ln * 8));
        try M.movi64(&self.a, M.R.t2, m[ln]);
        try M.and64(&self.a, M.R.t1, M.R.t1, M.R.t2);
        try M.cmp64(&self.a, M.R.t1, M.R.t2);
        fails[nf] = try M.jcc_fwd(&self.a, .ne);
        nf += 1;
    }
    try M.set_bool(&self.a, M.R.acc, true);
    const j_end = try M.jump_fwd(&self.a, null);
    const fail_pos = self.a.pos();
    for (fails[0..nf]) |p| M.patch_cond(&self.a, p, fail_pos);
    try M.set_bool(&self.a, M.R.acc, false);
    M.patch_fwd(&self.a, j_end, self.a.pos());
    try self.store_slot(t, h, M.R.acc);
    assert(self.a.pos() > at);
}

pub fn emit_ctrl_op(
    C: type,
    self: *C,
    t: anytype,
    pc: u32,
    op: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    assert(pc < t.ops.len);
    const at = self.a.pos();
    switch (op) {
        .jump => |tgt| {
            try self.flush_cache(t, h);
            const p = try M.jump_fwd(&self.a, null);
            try t.jmp_patches.append(self.gpa, C.make_jmp_patch(M.bail_patch_from_fwd(p), tgt));
        },
        .jump_if_false, .jump_if_true => |tgt| {
            try self.load_slot(t, M.R.acc, h - 1);
            try self.flush_cache(t, h - 1);
            try M.as_bool_jcc(&self.a, M.R.acc);
            try self.emit_bail_cond(t, .hi);
            const far = if (comptime M.caps.use_far_patches) t.use_far else false;
            const p = if (op == .jump_if_false)
                try M.patch_cb(&self.a, far, .z, false, M.R.acc)
            else
                try M.patch_cb(&self.a, far, .nz, false, M.R.acc);
            try t.jmp_patches.append(self.gpa, C.make_jmp_patch(p, tgt));
        },
        .guard_bail_if_false => {
            try self.load_slot(t, M.R.acc, h - 1);
            common.discard_above(t, h - 1);
            try M.as_bool_jcc(&self.a, M.R.acc);
            try self.emit_bail_cond(t, .hi);
            try M.test32(&self.a, M.R.acc);
            try lower_fused.emit_branch_cc(C, self, t, pc, op, .ne);
        },
        .bail => {
            t.cache_slot = .{ -1, -1 };
            try self.emit_bail_jmp(t);
        },
        else => unreachable,
    }
    assert(self.a.pos() > at);
}
