//! Sequence, function, and runtime-helper lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Everything is comptime-dispatched through `C.mac` and `C.mac.R`; zero runtime overhead.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");

const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const max_stack = common.max_stack;

/// Constant 1-based `seq[idx_v]`: bounds-checks the length field, then reads element `idx_v`
/// directly. False (nothing emitted) when the index or element offset is out of range.
pub fn try_emit_const_seq_index(
    comptime C: type,
    self: *C,
    t: anytype,
    r: ir.SequenceRead,
    idx_v: u64,
    h: u32,
) Error!bool {
    assert(h < max_stack);
    if (r.layout >= self.prog.sequences.len) return false;
    const seq = self.prog.sequences[r.layout];
    const sv: i64 = @bitCast(idx_v);
    const iv = std.math.cast(i32, sv) orelse return false;
    if (iv < 1 or @as(u64, @intCast(iv)) > seq.capacity) return false;
    const idx0: u32 = @intCast(iv - 1);
    const stride: u32 = if (seq.stride == 0) seq.first.width else seq.stride;
    const off: u32 = @as(u32, seq.first.offset) + idx0 * stride;
    if (off > std.math.maxInt(u16)) return false;
    var ef = seq.first;
    ef.offset = @intCast(off);
    try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
    try self.load_slot(t, C.mac.R.acc, h);
    try C.mac.cmp_u64_imm(&self.a, C.mac.R.acc, seq.capacity);
    try self.emit_bail_cond(t, .hi);
    try C.mac.cmp_u64_imm(&self.a, C.mac.R.acc, @intCast(iv));
    try self.emit_bail_cond(t, .lo);
    try self.emit_read_field(t, .{ .field = ef, .source = r.source }, h);
    assert(self.a.pos() > 0);
    return true;
}

pub fn emit_src_ptr(
    comptime C: type,
    self: *C,
    t: anytype,
    src: ir.StateSource,
    dst: C.mac.Reg,
) Error!u32 {
    const M = C.mac;
    assert(t.ops.len > 0);
    if (src == .current) {
        try M.mov64(&self.a, dst, M.R.cur);
        return 0;
    }
    if (t.is_action) {
        try M.lea64(&self.a, dst, M.R.ctx, arch.off_os);
        return 1;
    }
    try self.emit_bail_zero(t, true, M.R.nx);
    try M.mov64(&self.a, dst, M.R.nx);
    assert(self.a.pos() > 0);
    return 0;
}

pub fn emit_helper_op(comptime C: type, self: *C, t: anytype, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    switch (op) {
        .seq_len, .seq_head, .seq_index, .fcn_index, .seq_tail, .seq_copy, .seq_append => {
            try emit_seq_fcn_helper(C, self, t, op, h);
        },
        .except_update => |lay| {
            try self.load_slot(t, M.R.arg[2], h - 2);
            try self.load_slot(t, M.R.arg[3], h - 1);
            try self.flush_cache(t, h - 2);
            try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
            try M.movi32(&self.a, M.R.arg[1], lay);
            try M.call_abs(&self.a, @intFromPtr(&jrt.jit_except_update));
        },
        .lut_lookup => |r| {
            if (comptime M.caps.is_a64) {
                if (r.start > self.prog.values.len or r.len > self.prog.values.len - r.start) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
            }
            try self.load_slot(t, M.R.arg[3], h - 1);
            try self.flush_cache(t, h - 1);
            try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
            try M.movi32(&self.a, M.R.arg[1], r.start);
            try M.movi32(&self.a, M.R.arg[2], r.len);
            try M.lea64(&self.a, M.R.arg[4], M.R.sp, C.slot_disp(h - 1));
            try M.call_abs(&self.a, @intFromPtr(&jrt.jit_lut_lookup));
        },
        .patch_bit_set_dyn => {
            try self.load_slot(t, M.R.arg[1], h - 1);
            try self.flush_cache(t, h - 1);
            try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
            try M.call_abs(&self.a, @intFromPtr(&jrt.jit_patch_bit_set_dyn));
        },
        else => unreachable,
    }
    try self.emit_bail_nonzero(t, false, M.R.acc);
    assert(self.a.pos() > 0);
}

fn emit_seq_len_head(
    comptime C: type,
    self: *C,
    t: anytype,
    r: ir.SequenceRead,
    h: u32,
    is_head: bool,
) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0 and h < max_stack);
    const at = self.a.pos();
    if (r.layout >= self.prog.sequences.len) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    const seq = self.prog.sequences[r.layout];
    try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
    try self.load_slot(t, M.R.acc, h);
    if (is_head) try self.emit_bail_zero(t, true, M.R.acc);
    try M.cmp_u64_imm(&self.a, M.R.acc, seq.capacity);
    try self.emit_bail_cond(t, .hi);
    if (is_head) try self.emit_read_field(t, .{ .field = seq.first, .source = r.source }, h);
    try M.set_bool(&self.a, M.R.acc, false);
    assert(self.a.pos() > at);
}

fn emit_seq_fcn_helper(comptime C: type, self: *C, t: anytype, op: GpuOp, h: u32) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    switch (op) {
        .seq_len => |r| try emit_seq_len_head(C, self, t, r, h, false),
        .seq_head => |r| try emit_seq_len_head(C, self, t, r, h, true),
        .seq_index, .fcn_index => {
            const src = if (op == .seq_index) op.seq_index.source else op.fcn_index.source;
            const lay = if (op == .seq_index) op.seq_index.layout else op.fcn_index.layout;
            try self.load_slot(t, M.R.arg[4], h - 1);
            try self.flush_cache(t, h - 1);
            const check_oa = try emit_src_ptr(C, self, t, src, M.R.arg[1]);
            try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
            try M.movi32(&self.a, M.R.arg[2], lay);
            try M.movi32(&self.a, M.R.arg[3], check_oa);
            try M.lea64(&self.a, M.R.arg[5], M.R.sp, C.slot_disp(h - 1));
            const fp = if (op == .seq_index)
                @intFromPtr(&jrt.jit_seq_index)
            else
                @intFromPtr(&jrt.jit_fcn_index);
            try M.call_abs(&self.a, fp);
        },
        .seq_tail, .seq_copy => |sw| {
            try self.flush_cache(t, h);
            const check_oa = try emit_src_ptr(C, self, t, sw.from.source, M.R.arg[1]);
            try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
            try M.movi32(&self.a, M.R.arg[2], sw.from.layout);
            try M.movi32(&self.a, M.R.arg[3], sw.to);
            try M.movi32(&self.a, M.R.arg[4], check_oa);
            try M.movi32(&self.a, M.R.arg[5], @intFromBool(sw.patch));
            const fp = if (op == .seq_tail)
                @intFromPtr(&jrt.jit_seq_tail)
            else
                @intFromPtr(&jrt.jit_seq_copy);
            try M.call_abs(&self.a, fp);
        },
        .seq_append => |sw| {
            try self.load_slot(t, M.R.arg[4], h - 1);
            try self.flush_cache(t, h - 1);
            const check_oa = try emit_src_ptr(C, self, t, sw.from.source, M.R.arg[1]);
            try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
            try M.movi32(&self.a, M.R.arg[2], sw.from.layout);
            try M.movi32(&self.a, M.R.arg[3], sw.to);
            const flags: u32 = check_oa | (@as(u32, @intFromBool(sw.patch)) << 1);
            try M.movi32(&self.a, M.R.arg[5], flags);
            try M.call_abs(&self.a, @intFromPtr(&jrt.jit_seq_append));
        },
        else => unreachable,
    }
    assert(self.a.pos() > 0);
}
