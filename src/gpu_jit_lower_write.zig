//! Field-update, out-state write, candidate-emit, and host-call lowering shared by
//! `gpu_jit_a64` and `gpu_jit_x64`. Everything is comptime-dispatched through `C.mac`.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");

const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;

fn BailSink(C: type, T: type) type {
    return struct {
        self: *C,
        t: T,

        pub fn bail_jcc(s: @This(), c: arch.Cond) Error!void {
            assert(s.t.ops.len > 0);
            const at = s.self.a.pos();
            try s.self.emit_bail_cond(s.t, c);
            assert(s.self.a.pos() > at);
        }
    };
}

/// Emits the field update `f := uv` into the out-state; unencodable updates jump to `bails`.
pub fn emit_update_val(
    C: type,
    self: *C,
    f: ir.Field,
    uv: ir.UpdateValue,
    bails: *std.ArrayList(u32),
) Error!void {
    const kb = gpu_ir.kind_bits(self.prog.word_kind);
    assert(kb >= 32);
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    if (uv == .keep) return;
    const at = self.a.pos();
    if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) {
        try bails.append(self.gpa, try C.mac.jump_fwd(&self.a, null));
        return;
    }
    switch (uv) {
        .keep => {},
        .constant => |cval| {
            if (cval > ir.mask64(f.width)) {
                try bails.append(self.gpa, try C.mac.jump_fwd(&self.a, null));
                return;
            }
            try C.mac.movi64(&self.a, C.mac.R.acc, cval);
            try C.mac.setf_os(&self.a, f.offset, f.width, C.mac.R.acc);
        },
        .copy => |src| try emit_update_copy_delta(C, self, f, src, 0, true, bails),
        .delta => |d| try emit_update_copy_delta(C, self, f, d.source, d.step, false, bails),
    }
    assert(self.a.pos() > at);
}

fn emit_update_copy_delta(
    C: type,
    self: *C,
    f: ir.Field,
    src: ir.Field,
    step: i8,
    is_copy: bool,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    const kb = gpu_ir.kind_bits(self.prog.word_kind);
    assert(f.width <= 64);
    assert(kb >= 32);
    assert(self.lanes >= 1);
    const at = self.a.pos();
    if (src.width > 64 or src.offset > kb or src.width > kb - src.offset) {
        try bails.append(self.gpa, try M.jump_fwd(&self.a, null));
        return;
    }
    const limit = @min(f.max_code, ir.mask64(f.width));
    if (is_copy) {
        const same = if (src.int_base) |a|
            (if (f.int_base) |b| a == b else false)
        else
            f.int_base == null;
        if (same) {
            try M.gf(&self.a, M.R.cur, src.offset, src.width, M.R.acc, M.R.t1);
            if (limit < std.math.maxInt(u64)) {
                try M.cmp_u64_imm(&self.a, M.R.acc, limit);
                try bails.append(self.gpa, try M.jump_fwd(&self.a, .hi));
            }
            try M.setf_os(&self.a, f.offset, f.width, M.R.acc);
            return;
        }
    }
    const sb = src.int_base orelse {
        try bails.append(self.gpa, try M.jump_fwd(&self.a, null));
        return;
    };
    const fb = f.int_base orelse {
        try bails.append(self.gpa, try M.jump_fwd(&self.a, null));
        return;
    };
    if (f.max_code > std.math.maxInt(i64) or src.width >= 63) {
        try bails.append(self.gpa, try M.jump_fwd(&self.a, null));
        return;
    }
    try M.gf(&self.a, M.R.cur, src.offset, src.width, M.R.acc, M.R.t1);
    if (is_copy and src.max_code < ir.mask64(src.width)) {
        try M.cmp_u64_imm(&self.a, M.R.acc, src.max_code);
        try bails.append(self.gpa, try M.jump_fwd(&self.a, .hi));
    }
    const bias: i64 = @as(i64, sb) + @as(i64, step) - @as(i64, fb);
    if (bias != 0) try M.add_i64_imm(&self.a, M.R.acc, M.R.acc, bias);
    try M.cmp_u64_imm(&self.a, M.R.acc, limit);
    try bails.append(self.gpa, try M.jump_fwd(&self.a, .hi));
    try M.setf_os(&self.a, f.offset, f.width, M.R.acc);
    assert(self.a.pos() > at);
}

pub fn emit_write_op(C: type, self: *C, t: anytype, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    assert(h <= common.max_stack);
    const at = self.a.pos();
    switch (op) {
        .assign_field => |f| try emit_write_field(C, self, t, f, h, false),
        .patch_field => |f| try emit_write_field(C, self, t, f, h, true),
        .or_bit => |b| try emit_const_bit(C, self, t, b, 1, false),
        .clear_bit => |b| try emit_const_bit(C, self, t, b, 0, false),
        .patch_bit_set => |b| try emit_const_bit(C, self, t, b, 1, true),
        .patch_bit_clear => |b| try emit_const_bit(C, self, t, b, 0, true),
        .unchanged => |m| try emit_mask_lanes(C, self, t, m, true),
        .copy_unchanged => |cu| {
            try emit_mask_lanes(C, self, t, cu.mask, true);
            try M.or_mem64_imm(&self.a, M.R.ctx, arch.off_lg, M.R.acc, cu.logical);
        },
        .mark_assigned => |a| {
            try M.or_mem64_imm(&self.a, M.R.ctx, arch.off_lg, M.R.acc, @as(u64, 1) << a);
        },
        .write_zero_mask => |m| try emit_mask_lanes(C, self, t, m, false),
        .emit_state => try emit_emit_state(C, self, t, null, h),
        .emit_state_mult => try emit_emit_state(C, self, t, h - 1, h - 1),
        .host_eval_scalar => |rid| try emit_host_call(C, self, t, rid, h, h),
        .host_write_place => |rid| try emit_host_call(C, self, t, rid, null, h),
        else => unreachable,
    }
    assert(self.a.pos() > at or op == .unchanged or op == .write_zero_mask);
}

fn emit_write_field(
    C: type,
    self: *C,
    t: anytype,
    f: ir.Field,
    h: u32,
    patch: bool,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    if (@as(u32, f.offset) + f.width > self.prog.total_bits or f.width > 64) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    try self.load_slot(t, M.R.acc, h - 1);
    common.discard_above(t, h - 1);
    const limit = @min(f.max_code, ir.mask64(f.width));
    if (f.int_base) |base| {
        try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
        try self.emit_bail_cond(t, .ne);
        if (base != 0) try M.add_i64_imm(&self.a, M.R.acc, M.R.acc, -@as(i64, base));
        if (limit >= 0x8000_0000_0000_0000) {
            try M.test64(&self.a, M.R.acc);
            try self.emit_bail_cond(t, .lt);
        }
    }
    if (limit < std.math.maxInt(u64)) {
        try M.cmp_u64_imm(&self.a, M.R.acc, limit);
        try self.emit_bail_cond(t, .hi);
    }
    if (f.width > 0) try emit_write_field_lanes(C, self, t, f, patch);
    if (f.assignment) |a| {
        try M.or_mem64_imm(&self.a, M.R.ctx, arch.off_lg, M.R.t2, @as(u64, 1) << a);
    }
    assert(self.a.pos() > 0);
}

fn emit_write_field_lanes(
    C: type,
    self: *C,
    t: anytype,
    f: ir.Field,
    patch: bool,
) Error!void {
    const M = C.mac;
    assert(f.width > 0);
    assert(f.width <= 64);
    const at = self.a.pos();
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    const lo_m = m << sh;
    if ((lo_m & ~self.prog.state_mask[ln]) != 0) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    const sink = BailSink(C, @TypeOf(t)){ .self = self, .t = t };
    if (comptime M.caps.is_a64) {
        try M.shl_i64(&self.a, M.R.wval, M.R.acc, sh);
    } else {
        try M.mov64(&self.a, M.R.wval, M.R.acc);
        try M.shl_i64(&self.a, M.R.wval, M.R.wval, sh);
    }
    try M.write_lane(&self.a, self.lanes, ln, lo_m, M.R.wval, patch, sink);
    if (@as(u32, sh) + f.width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        const hi_m = m >> rem;
        if ((hi_m & ~self.prog.state_mask[ln + 1]) != 0) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        if (comptime M.caps.is_a64) {
            try M.shr_i64(&self.a, M.R.wval, M.R.acc, rem);
        } else {
            try M.mov64(&self.a, M.R.wval, M.R.acc);
            try M.shr_i64(&self.a, M.R.wval, M.R.wval, rem);
        }
        try M.write_lane(&self.a, self.lanes, ln + 1, hi_m, M.R.wval, patch, sink);
    }
    assert(self.a.pos() > at);
}

fn emit_const_bit(
    C: type,
    self: *C,
    t: anytype,
    bit: u16,
    val: u1,
    patch: bool,
) Error!void {
    const M = C.mac;
    assert(t.is_action);
    assert(self.lanes >= 1);
    const at = self.a.pos();
    if (bit >= self.prog.total_bits) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    const ln: usize = bit >> 6;
    const sh: u6 = @truncate(bit);
    const m: u64 = @as(u64, 1) << sh;
    if ((m & ~self.prog.state_mask[ln]) != 0) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    try M.movi64(&self.a, M.R.wval, if (val == 1) m else 0);
    const sink = BailSink(C, @TypeOf(t)){ .self = self, .t = t };
    try M.write_lane(&self.a, self.lanes, ln, m, M.R.wval, patch, sink);
    assert(ln < self.lanes);
    assert(self.a.pos() > at);
}

fn emit_mask_lanes(
    C: type,
    self: *C,
    t: anytype,
    mask: WordVal,
    comptime from_cur: bool,
) Error!void {
    const M = C.mac;
    assert(t.is_action);
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    const sink = BailSink(C, @TypeOf(t)){ .self = self, .t = t };
    for (0..self.lanes) |ln| {
        if (mask[ln] == 0) continue;
        if ((mask[ln] & ~self.prog.state_mask[ln]) != 0) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        if (from_cur) {
            try M.ld64(&self.a, M.R.wval, M.R.cur, @intCast(ln * 8));
        } else {
            try M.set_bool(&self.a, M.R.wval, false);
        }
        try M.write_lane(&self.a, self.lanes, ln, mask[ln], M.R.wval, false, sink);
    }
    assert(t.cache_slot[0] <= @as(i32, common.max_stack));
}

fn emit_emit_state(
    C: type,
    self: *C,
    t: anytype,
    mult_slot: ?u32,
    live_h: u32,
) Error!void {
    const M = C.mac;
    assert(t.is_action);
    assert(self.lanes >= 1);
    const at = self.a.pos();
    if (mult_slot) |ms| try self.load_slot(t, M.R.mult_tmp, ms);
    try self.flush_cache(t, live_h);
    var j_zero: ?u32 = null;
    if (mult_slot != null) j_zero = try M.jz_far(&self.a, true, M.R.mult_tmp);
    for (0..self.lanes) |ln| {
        try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_oa + @as(i32, @intCast(ln * 8)));
        try M.cmp_u64_imm(&self.a, M.R.acc, self.prog.state_mask[ln]);
        try self.emit_bail_cond(t, .ne);
    }
    if (self.prog.required_assignments != 0) {
        try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_lg);
        try M.movi64(&self.a, M.R.t1, self.prog.required_assignments);
        try M.and64(&self.a, M.R.acc, M.R.acc, M.R.t1);
        try M.cmp64(&self.a, M.R.acc, M.R.t1);
        try self.emit_bail_cond(t, .ne);
    }
    if (mult_slot != null) {
        if (M.R.mult_tmp != M.R.arg[3]) try M.mov64(&self.a, M.R.arg[3], M.R.mult_tmp);
    } else {
        try M.movi32(&self.a, M.R.arg[3], 1);
    }
    try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
    try M.movi32(&self.a, M.R.arg[1], t.aid);
    try M.movi64(&self.a, M.R.arg[2], t.im);
    try M.call_abs(&self.a, common.cand_fn_addr(self.prog, self.lanes, t.skip_cons));
    const j_ok = if (comptime M.caps.is_a64)
        try self.a.cbz_placeholder(false, M.R.acc)
    else blk: {
        try M.test32(&self.a, M.R.acc);
        break :blk try M.jcc_fwd(&self.a, .eq);
    };
    try self.emit_done_jmp(t);
    M.patch_cond(&self.a, j_ok, self.a.pos());
    try M.inc_mem32(&self.a, M.R.ctx, arch.off_emit_cnt, M.R.acc);
    if (j_zero) |jz| M.patch_fwd(&self.a, jz, self.a.pos());
    assert(self.a.pos() > at);
}

fn emit_host_call(
    C: type,
    self: *C,
    t: anytype,
    rid: u16,
    out_slot: ?u32,
    live_h: u32,
) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    assert(live_h <= common.max_stack);
    const at = self.a.pos();
    if (rid >= self.prog.host_regions.len) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    try self.flush_cache(t, live_h);
    const sh_reg: M.Reg = if (comptime M.caps.is_a64) .x9 else .r10;
    const fn_reg: M.Reg = if (comptime M.caps.is_a64) .x10 else .r11;
    try M.ld64(&self.a, sh_reg, M.R.ctx, arch.off_sh);
    try M.ld64(&self.a, fn_reg, sh_reg, arch.off_sh_host_eval);
    try self.emit_bail_zero(t, true, fn_reg);
    try M.ld64(&self.a, M.R.arg[0], sh_reg, arch.off_sh_host_ctx);
    try M.ld32(&self.a, M.R.arg[1], M.R.ctx, arch.off_wid);
    try M.movi32(&self.a, M.R.arg[2], rid);
    try M.mov64(&self.a, M.R.arg[3], M.R.cur);
    const disp_opt: ?i32 = if (out_slot) |s| C.slot_disp(s) else null;
    try M.set_host_out(&self.a, disp_opt);
    try M.call_reg(&self.a, fn_reg);
    try self.emit_bail_nonzero(t, false, M.R.acc);
    assert(self.a.pos() > at);
}
