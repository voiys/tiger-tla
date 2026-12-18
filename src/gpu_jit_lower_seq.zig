//! Sequence-read lowering shared by the native GPU JIT backends.
//! `C` is a backend `Compiler`; see `gpu_jit_lower_tape` for the hooks it provides.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const common = @import("gpu_jit_common.zig");

const Error = common.Error;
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
    try self.load_slot(t, C.isa_acc, h);
    try self.emit_cmp_u64_imm(C.isa_acc, seq.capacity);
    try self.emit_bail_jcc(t, C.isa_cc_hi);
    try self.emit_cmp_u64_imm(C.isa_acc, @intCast(iv));
    try self.emit_bail_jcc(t, C.isa_cc_lo);
    try self.emit_read_field(t, .{ .field = ef, .source = r.source }, h);
    assert(self.a.pos() > 0);
    return true;
}
