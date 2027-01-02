//! Cross-ISA inline lowering of batched set/function/tuple builders (`build_begin`,
//! `build_push_val`, `build_push_filter`, `build_push_kv`) over `VmExec.build_buf` and
//! `VmExec.build_keys`. Falls back to `rt.jit_op_build` only on frame exhaustion, buffer growth,
//! or non-scalar filter booleans while keeping the original stack and TOS cache intact.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lt = @import("jit_lower_tos.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const Inst = general_ir.Inst;
const Miss = arch.Miss;
const Vm = general_ir.VmExec;
const Frame = @TypeOf(@as(Vm, undefined).builds[0]);
const Buffer = std.ArrayList(value.ValueId);
const Err = error{OutOfMemory};

const buf_items: i32 = @intCast(@offsetOf(Vm, "build_buf") + @offsetOf(Buffer, "items"));
const buf_len: i32 = buf_items + @sizeOf(usize);
const buf_cap: i32 = @intCast(@offsetOf(Vm, "build_buf") + @offsetOf(Buffer, "capacity"));
const keys_items: i32 = @intCast(@offsetOf(Vm, "build_keys") + @offsetOf(Buffer, "items"));
const keys_len: i32 = keys_items + @sizeOf(usize);
const keys_cap: i32 = @intCast(@offsetOf(Vm, "build_keys") + @offsetOf(Buffer, "capacity"));
const builds_off: u32 = @intCast(@offsetOf(Vm, "builds"));

pub fn emit_build_op(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    assert(abs_pc < self.code.len);
    assert(self.exit_epilogue_pos > 0);
    switch (inst.op) {
        .build_begin => return emit_build_begin(self, inst, abs_pc),
        .build_push_val => return emit_build_push_val(self, inst, abs_pc),
        .build_push_filter => return emit_build_push_filter(self, inst, abs_pc),
        .build_push_kv => return emit_build_push_kv(self, inst, abs_pc),
        .build_end => return self.emit_tier_a_inst_stack(
            @intFromPtr(&rt.jit_op_build),
            inst,
            abs_pc,
        ),
        else => unreachable,
    }
}

fn emit_build_begin(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .build_begin);
    assert(abs_pc < self.code.len);
    try self.flush_tos();
    try m.ld64(a, w.w0, w.ctx, jc.off_vm);
    try m.ld32(a, w.w2, w.ctx, jc.off_bp);
    try m.cmpi32(a, w.w2, general_ir.max_vm_loops);
    const full = try m.jcc(a, .hs);
    try m.ld64(a, w.w1, w.w0, buf_len);
    try m.mul_idx64(a, w.w3, w.w2, @sizeOf(Frame));
    try m.add64(a, w.w3, w.w0);
    try m.lea64(a, w.w3, w.w3, builds_off);
    try m.st64(a, w.w1, w.w3, @intCast(@offsetOf(Frame, "buf_base")));
    try m.ld64(a, w.w4, w.w0, keys_len);
    try m.st64(a, w.w4, w.w3, @intCast(@offsetOf(Frame, "keys_base")));
    try m.st8_imm(a, w.w3, @intCast(@offsetOf(Frame, "kind")), inst.flags, w.w4);
    try m.addi32(a, w.w2, 1);
    try m.st32(a, w.w2, w.ctx, jc.off_bp);
    try m.st32_imm(a, w.ctx, jc.off_tb_used, 1, w.w4);
    const done = try m.jmp(a);
    m.bind(a, full);
    try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_build), inst, abs_pc);
    m.bind(a, done);
}

fn emit_build_slow(self: anytype, inst: Inst, abs_pc: u32, tos_in: u8, tos_out: u8) Err!void {
    assert(tos_in <= 2);
    assert(tos_out <= 2);
    assert(abs_pc < self.code.len);
    try lt.emit_flush_tos_exact(self, tos_in);
    self.tos_depth = 0;
    try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_build), inst, abs_pc);
    try lt.emit_reload_tos_exact(self, tos_out);
}

/// Checks `vm.build_buf` capacity (`w0 = vm`, `w1 = len`, `w2 = items`) and branches on full.
fn emit_buf_reserve(self: anytype) Err!Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.tos_depth <= 2);
    assert(self.code.len > 0);
    try m.ld64(a, w.w0, w.ctx, jc.off_vm);
    try m.ld64(a, w.w1, w.w0, buf_len);
    try m.ld64(a, w.w2, w.w0, buf_cap);
    try m.cmp64(a, w.w1, w.w2);
    const full = try m.jcc(a, .hs);
    try m.ld64(a, w.w2, w.w0, buf_items);
    return full;
}

/// Stores `val_reg` at `w2[w1]` and bumps `vm.build_buf.items.len`.
fn emit_buf_commit(self: anytype, val_reg: anytype) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(val_reg != w.w0);
    assert(val_reg != w.w1);
    try m.st32_idx(a, val_reg, w.w2, w.w1);
    try m.addi64(a, w.w1, 1);
    try m.st64(a, w.w1, w.w0, buf_len);
}

fn emit_build_finish(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    tos_in: u8,
    tos_out: u8,
    slows: []const Miss,
) Err!void {
    const C = @TypeOf(self.*);
    assert(tos_in <= 2);
    assert(tos_out <= 2);
    assert(slows.len >= 1);
    const done = try C.mac.jmp(&self.a);
    for (slows) |jp| C.mac.bind(&self.a, jp);
    try emit_build_slow(self, inst, abs_pc, tos_in, tos_out);
    C.mac.bind(&self.a, done);
    self.tos_depth = tos_out;
}

fn emit_build_push_val(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    assert(inst.op == .build_push_val);
    assert(self.tos_depth <= 2);
    const tos_in = self.tos_depth;
    const full = try emit_buf_reserve(self);
    if (tos_in == 0) {
        try m.ld32_pre(&self.a, w.w3, w.sp, 4);
        try emit_buf_commit(self, w.w3);
    } else {
        try emit_buf_commit(self, w.tos[tos_in - 1]);
    }
    try emit_build_finish(self, inst, abs_pc, tos_in, if (tos_in > 0) tos_in - 1 else 0, &.{full});
}

fn emit_build_push_filter(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .build_push_filter);
    assert(self.tos_depth <= 2);
    const tos_in = self.tos_depth;
    const bv = if (tos_in > 0) w.tos[tos_in - 1] else w.w3;
    if (tos_in == 0) try m.ld32(a, w.w3, w.sp, -4);
    try m.cmpi32(a, bv, 1);
    const non_bool = try m.jcc(a, .hi);
    const is_false = try m.jz32(a, bv);
    const full = try emit_buf_reserve(self);
    try m.ld32(a, w.w4, w.loc, @as(i32, inst.a) * 4);
    try emit_buf_commit(self, w.w4);
    m.bind(a, is_false);
    if (tos_in == 0) try m.subi64(a, w.sp, 4);
    const tos_out: u8 = if (tos_in > 0) tos_in - 1 else 0;
    try emit_build_finish(self, inst, abs_pc, tos_in, tos_out, &.{ non_bool, full });
}

fn emit_build_push_kv(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .build_push_kv);
    assert(self.tos_depth <= 2);
    const tos_in = self.tos_depth;
    const full_v = try emit_buf_reserve(self);
    try m.ld64(a, w.w3, w.w0, keys_len);
    try m.ld64(a, w.w4, w.w0, keys_cap);
    try m.cmp64(a, w.w3, w.w4);
    const full_k = try m.jcc(a, .hs);
    if (tos_in == 0) {
        try m.ld32(a, w.w4, w.sp, -4);
        try emit_buf_commit(self, w.w4);
    } else {
        try emit_buf_commit(self, w.tos[tos_in - 1]);
    }
    try m.ld64(a, w.w2, w.w0, keys_items);
    if (tos_in == 2) {
        try m.st32_idx(a, w.tos[0], w.w2, w.w3);
    } else {
        try m.ld32(a, w.w4, w.sp, if (tos_in == 1) -4 else -8);
        try m.st32_idx(a, w.w4, w.w2, w.w3);
    }
    try m.addi64(a, w.w3, 1);
    try m.st64(a, w.w3, w.w0, keys_len);
    if (tos_in < 2) try m.subi64(a, w.sp, if (tos_in == 0) 8 else 4);
    try emit_build_finish(self, inst, abs_pc, tos_in, 0, &.{ full_v, full_k });
}
