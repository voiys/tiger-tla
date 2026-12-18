//! Field-update lowering shared by the native GPU JIT backends: `f := uv` into the out-state.
//! `C` is a backend `Compiler`; see `gpu_jit_lower_tape` for the hooks it provides.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const common = @import("gpu_jit_common.zig");

const Error = common.Error;

/// Emits the field update `f := uv` into the out-state; unencodable updates jump to `bails`.
pub fn emit_update_val(
    comptime C: type,
    self: *C,
    f: ir.Field,
    uv: ir.UpdateValue,
    bails: *std.ArrayList(u32),
) Error!void {
    const kb = gpu_ir.kind_bits(self.prog.word_kind);
    assert(kb >= 32);
    assert(self.lanes >= 1 and self.lanes <= 8);
    if (uv == .keep) return;
    if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    }
    switch (uv) {
        .keep => {},
        .constant => |cval| {
            if (cval > ir.mask64(f.width)) {
                try bails.append(self.gpa, try self.isa_jump_fwd(null));
                return;
            }
            try self.a.mov_ri64(C.isa_acc, cval);
            try self.emit_setf_os(f.offset, f.width, C.isa_acc);
        },
        .copy => |src| try emit_update_copy_delta(C, self, f, src, 0, true, bails),
        .delta => |d| try emit_update_copy_delta(C, self, f, d.source, d.step, false, bails),
    }
}

fn emit_update_copy_delta(
    comptime C: type,
    self: *C,
    f: ir.Field,
    src: ir.Field,
    step: i8,
    is_copy: bool,
    bails: *std.ArrayList(u32),
) Error!void {
    const kb = gpu_ir.kind_bits(self.prog.word_kind);
    assert(f.width <= 64);
    assert(kb >= 32 and self.lanes >= 1);
    if (src.width > 64 or src.offset > kb or src.width > kb - src.offset) {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    }
    const limit = @min(f.max_code, ir.mask64(f.width));
    if (is_copy) {
        const same = if (src.int_base) |a|
            (if (f.int_base) |b| a == b else false)
        else
            f.int_base == null;
        if (same) {
            try self.emit_gf(C.isa_cur, src.offset, src.width, C.isa_acc, C.isa_tmp);
            if (limit < std.math.maxInt(u64)) {
                try self.emit_cmp_u64_imm(C.isa_acc, limit);
                try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
            }
            try self.emit_setf_os(f.offset, f.width, C.isa_acc);
            return;
        }
    }
    const sb = src.int_base orelse {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    };
    const fb = f.int_base orelse {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    };
    if (f.max_code > std.math.maxInt(i64) or src.width >= 63) {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    }
    try self.emit_gf(C.isa_cur, src.offset, src.width, C.isa_acc, C.isa_tmp);
    if (is_copy and src.max_code < ir.mask64(src.width)) {
        try self.emit_cmp_u64_imm(C.isa_acc, src.max_code);
        try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
    }
    const bias: i64 = @as(i64, sb) + @as(i64, step) - @as(i64, fb);
    if (bias != 0) try self.isa_acc_add_i64(bias);
    try self.emit_cmp_u64_imm(C.isa_acc, limit);
    try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
    try self.emit_setf_os(f.offset, f.width, C.isa_acc);
}
