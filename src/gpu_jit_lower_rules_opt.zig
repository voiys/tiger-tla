//! Per-rule `skip_cons` bit-rule emitter shared by `gpu_jit_a64` and `gpu_jit_x64`.
//!
//! Invoked by `gpu_jit_lower_rules.zig` whenever a spec with `CONSTRAINT` has at least one
//! `GpuBitRule` statically proven to preserve the constraint (`kleene.rule_can_skip_cons`).
//! Rules proven constraint-preserving call `jit_emit_cand_fast_L`; others call `jit_emit_cand_L`.

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const kleene = @import("gpu_lower_rules_kleene.zig");
const lower_bitrules = @import("gpu_jit_lower_bitrules.zig");

const Error = common.Error;
const GpuBitRule = gpu_ir.GpuBitRule;

pub fn emit_call_cand_opt(
    C: type,
    self: *C,
    action_id: u32,
    inv_mask: u64,
    skip_cons: bool,
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
    try M.movi32(&self.a, M.R.arg[1], action_id);
    try M.movi64(&self.a, M.R.arg[2], inv_mask);
    try M.movi32(&self.a, M.R.arg[3], 1);
    try M.call_abs(&self.a, common.cand_fn_addr(self.prog, self.lanes, skip_cons));
    assert(self.a.pos() > 0);
}

fn rule_possible(lanes: u8, r: GpuBitRule) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if ((r.guard_val[ln] & ~r.guard_mask[ln]) != 0) return false;
    }
    return true;
}

fn guards_identical(lanes: u8, a: GpuBitRule, b: GpuBitRule) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    return common.mask_words_eql(lanes, a.guard_mask, b.guard_mask) and
        common.mask_words_eql(lanes, a.guard_val, b.guard_val);
}

fn has_any_guard_bit(lanes: u8, r: GpuBitRule) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| if (r.guard_mask[ln] != 0) return true;
    return false;
}

fn emit_rule_groups_cons(
    C: type,
    self: *C,
    pin_cur: bool,
    err_exits: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    const rules = self.prog.bit_rules;
    assert(rules.len > 0);
    assert(self.lanes >= 1);
    var lo: usize = 0;
    while (lo < rules.len) {
        if (!rule_possible(self.lanes, rules[lo])) {
            lo += 1;
            continue;
        }
        var hi = lo + 1;
        while (hi < rules.len and guards_identical(self.lanes, rules[lo], rules[hi])) : (hi += 1) {}
        var miss_jumps: std.ArrayList(u32) = .empty;
        defer miss_jumps.deinit(self.gpa);
        if (has_any_guard_bit(self.lanes, rules[lo])) {
            try lower_bitrules.emit_guard_fail(
                C,
                self,
                pin_cur,
                rules[lo].guard_mask,
                rules[lo].guard_val,
                &miss_jumps,
            );
        }
        for (rules[lo..hi]) |rule| {
            const can_skip = kleene.rule_can_skip_cons(
                self.gpa,
                self.prog,
                rule,
                gpu_ir.word_zero,
                self.cons_mask,
            );
            try lower_bitrules.emit_write_base_os_opt(
                C,
                self,
                pin_cur,
                rule.write_keep,
                rule.write_set,
            );
            try emit_call_cand_opt(C, self, rule.action_id, rule.check_inv_mask, can_skip);
            try err_exits.append(self.gpa, try M.jnz_far(&self.a, false, M.R.acc));
        }
        const after_grp = self.a.pos();
        for (miss_jumps.items) |jp| M.patch_fwd(&self.a, jp, after_grp);
        lo = hi;
    }
}

pub fn compile_bit_rules_cons(self: anytype) Error!?u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(self.lanes >= 1);
    if (self.prog.bit_rules.len == 0) return null;
    const pin_cur = M.caps.is_a64 and self.lanes <= 4;
    const entry = self.a.pos();
    try self.emit_ctx_prologue_cur(true, pin_cur);
    var err_exits: std.ArrayList(u32) = .empty;
    defer err_exits.deinit(self.gpa);
    try emit_rule_groups_cons(C, self, pin_cur, &err_exits);
    try M.set_bool(&self.a, M.R.acc, false);
    const epilogue = self.a.pos();
    for (err_exits.items) |jp| M.patch_fwd(&self.a, jp, epilogue);
    try self.emit_ctx_epilogue_cur(true, pin_cur);
    assert(self.a.pos() > entry);
    return entry;
}
