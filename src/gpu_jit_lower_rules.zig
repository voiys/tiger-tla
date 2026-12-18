//! Fast-predicate lowering shared by the native GPU JIT backends.
//! `C` is a backend `Compiler`; see `gpu_jit_lower_tape` for the hooks it provides.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const common = @import("gpu_jit_common.zig");

const Error = common.Error;

/// Leaves 1 in `C.isa_acc` when no `pattern_masks`/`pattern_values` entry of `r` rejects the state
/// at `base`, else 0.
pub fn emit_fast_reject_pats(
    comptime C: type,
    self: *C,
    base: @TypeOf(C.isa_cur),
    r: ir.Range,
) Error!void {
    const pm = self.prog.pattern_masks;
    const pv = self.prog.pattern_values;
    if (r.start > pm.len or r.len > pm.len - r.start or
        r.start > pv.len or r.len > pv.len - r.start) return error.Unsupported;
    assert(base == C.isa_state_arg or base == C.isa_cur);
    var rej: std.ArrayList(u32) = .empty;
    defer rej.deinit(self.gpa);
    for (pm[r.start..][0..r.len], pv[r.start..][0..r.len]) |m, v| {
        var next: std.ArrayList(u32) = .empty;
        defer next.deinit(self.gpa);
        try self.emit_mtest_fail(base, m, v, &next);
        try rej.append(self.gpa, try self.isa_jump_fwd(null));
        const np = self.a.pos();
        for (next.items) |p| self.isa_patch_fwd(p, np);
    }
    try self.isa_set_acc_bool(true);
    if (rej.items.len > 0) {
        const j_end = try self.isa_jump_fwd(null);
        const rp = self.a.pos();
        for (rej.items) |p| self.isa_patch_fwd(p, rp);
        try self.isa_set_acc_bool(false);
        self.isa_patch_fwd(j_end, self.a.pos());
    }
    assert(self.a.pos() > 0);
}
