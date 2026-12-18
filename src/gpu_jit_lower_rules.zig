//! Fast-predicate, compact-guard, bit-rule, and delta-rule lowering shared by
//! `gpu_jit_a64` and `gpu_jit_x64`. Comptime-dispatched via `C.mac`.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const aot = @import("aot.zig");
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const lower_write = @import("gpu_jit_lower_write.zig");

const Error = common.Error;
const WordVal = gpu_ir.WordVal;

/// Leaves 1 in `C.mac.R.acc` when no `pattern_masks`/`pattern_values` entry of `r` rejects the
/// state at `base`, else 0.
pub fn emit_fast_reject_pats(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    r: ir.Range,
) Error!void {
    const M = C.mac;
    const pm = self.prog.pattern_masks;
    const pv = self.prog.pattern_values;
    if (r.start > pm.len or r.len > pm.len - r.start or
        r.start > pv.len or r.len > pv.len - r.start) return error.Unsupported;
    assert(base == M.R.state_arg or base == M.R.cur);
    var rej: std.ArrayList(u32) = .empty;
    defer rej.deinit(self.gpa);
    for (pm[r.start..][0..r.len], pv[r.start..][0..r.len]) |m, v| {
        var next: std.ArrayList(u32) = .empty;
        defer next.deinit(self.gpa);
        try M.mtest_fail(&self.a, self.gpa, self.lanes, base, m, v, &next);
        try rej.append(self.gpa, try M.jump_fwd(&self.a, null));
        const np = self.a.pos();
        for (next.items) |p| M.patch_fwd(&self.a, p, np);
    }
    try M.set_bool(&self.a, M.R.acc, true);
    if (rej.items.len > 0) {
        const j_end = try M.jump_fwd(&self.a, null);
        const rp = self.a.pos();
        for (rej.items) |p| M.patch_fwd(&self.a, p, rp);
        try M.set_bool(&self.a, M.R.acc, false);
        M.patch_fwd(&self.a, j_end, self.a.pos());
    }
    assert(self.a.pos() > 0);
}

fn emit_pred_test(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    pt: gpu_ir.GpuPredTest,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(base != M.R.acc and base != M.R.t2 and base != M.R.rel_rhs);
    switch (pt) {
        .mask => |m| {
            var fails: std.ArrayList(u32) = .empty;
            defer fails.deinit(self.gpa);
            try M.mtest_fail(&self.a, self.gpa, self.lanes, base, m.mask, m.value, &fails);
            try M.set_bool(&self.a, M.R.acc, !m.negate);
            if (fails.items.len > 0) {
                const j_end = try M.jump_fwd(&self.a, null);
                const fpos = self.a.pos();
                for (fails.items) |fp| M.patch_fwd(&self.a, fp, fpos);
                try M.set_bool(&self.a, M.R.acc, m.negate);
                M.patch_fwd(&self.a, j_end, self.a.pos());
            }
        },
        .limit => |lim| {
            try M.gf(&self.a, base, lim.field.offset, lim.field.width, M.R.acc, M.R.t2);
            try M.cmp_u64_imm(&self.a, M.R.acc, lim.cutoff);
            try M.setcc32(&self.a, M.R.acc, if (lim.lower) .lo else .hs);
        },
        .relation => |rel| try emit_pred_relation(C, self, base, rel),
        .membership => |mem| {
            const j_oob = try M.mem_bit_test(
                &self.a,
                base,
                mem.field.offset,
                mem.field.width,
                mem.codes,
            );
            try bails.append(self.gpa, j_oob);
            if (mem.negate) {
                if (comptime M.caps.is_a64) {
                    try M.movi32(&self.a, M.R.t2, 1);
                    try M.xor32(&self.a, M.R.acc, M.R.acc, M.R.t2);
                } else {
                    try self.a.alu_ri32(.xor_op, M.R.acc, 1);
                }
            }
        },
    }
    assert(self.a.pos() > 0);
}

fn emit_pred_relation(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    rel: ir.FieldRelation,
) Error!void {
    const M = C.mac;
    assert(rel.lhs.width <= 64 and rel.rhs.width <= 64);
    try M.gf(&self.a, base, rel.lhs.offset, rel.lhs.width, M.R.acc, M.R.t2);
    if (rel.lhs.int_base) |ba| {
        const bb = rel.rhs.int_base orelse return error.Unsupported;
        if (ba != 0) try M.add_i64_imm(&self.a, M.R.acc, M.R.acc, @as(i64, ba));
        try M.gf(&self.a, base, rel.rhs.offset, rel.rhs.width, M.R.rel_rhs, M.R.t2);
        if (bb != 0) try M.add_i64_imm(&self.a, M.R.rel_rhs, M.R.rel_rhs, @as(i64, bb));
        try M.cmp64(&self.a, M.R.acc, M.R.rel_rhs);
        try M.setcc32(&self.a, M.R.acc, arch.cmp_cond(rel.cmp));
    } else {
        if (rel.rhs.int_base != null) return error.Unsupported;
        try M.gf(&self.a, base, rel.rhs.offset, rel.rhs.width, M.R.rel_rhs, M.R.t2);
        try M.cmp64(&self.a, M.R.acc, M.R.rel_rhs);
        try M.setcc32(&self.a, M.R.acc, arch.ucmp_cond(rel.cmp));
    }
    assert(self.a.pos() > 0);
}

fn emit_fast_pred_inline(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    fp: gpu_ir.GpuFastPred,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(base == M.R.state_arg or base == M.R.cur);
    switch (fp) {
        .constant => |c| try M.set_bool(&self.a, M.R.acc, c),
        .test_ => |pt| try emit_pred_test(C, self, base, pt, bails),
        .program => |r| try emit_fast_pred_prog(C, self, base, r, bails),
        .reject_patterns => |r| try emit_fast_reject_pats(C, self, base, r),
        .reject_table => |tbl| try emit_fast_reject_tbl(C, self, base, tbl, bails),
    }
    assert(self.a.pos() > 0);
}

fn emit_fast_pred_prog(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    r: ir.Range,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    if (r.start > self.prog.pred_ops.len or r.len > self.prog.pred_ops.len - r.start) {
        return error.Unsupported;
    }
    assert(base == M.R.state_arg or base == M.R.cur);
    try M.set_bool(&self.a, M.R.pacc, false);
    for (self.prog.pred_ops[r.start..][0..r.len]) |op| switch (op) {
        .test_ => |pt| {
            try emit_pred_test(C, self, base, pt, bails);
            try M.shl_i64(&self.a, M.R.pacc, M.R.pacc, 1);
            try M.or64(&self.a, M.R.pacc, M.R.pacc, M.R.acc);
        },
        .constant => |c| {
            try M.shl_i64(&self.a, M.R.pacc, M.R.pacc, 1);
            if (c) try M.or_imm64(&self.a, M.R.pacc, M.R.pacc, 1);
        },
        .not => {
            if (comptime M.caps.is_a64) {
                try self.a.movz(true, M.R.t2, 1, 0);
                try M.xor64(&self.a, M.R.pacc, M.R.pacc, M.R.t2);
            } else {
                try self.a.alu_ri64(.xor_op, M.R.pacc, 1);
            }
        },
        .and_ => {
            if (comptime M.caps.is_a64) {
                try self.a.movn(true, M.R.t2, 1, 0);
                try M.or64(&self.a, M.R.t2, M.R.pacc, M.R.t2);
                try M.shr_i64(&self.a, M.R.pacc, M.R.pacc, 1);
                try M.and64(&self.a, M.R.pacc, M.R.pacc, M.R.t2);
            } else {
                try M.mov64(&self.a, M.R.acc, M.R.pacc);
                try self.a.alu_ri64(.or_op, M.R.acc, -2);
                try M.shr_i64(&self.a, M.R.pacc, M.R.pacc, 1);
                try M.and64(&self.a, M.R.pacc, M.R.pacc, M.R.acc);
            }
        },
        .or_, .implies => {
            const tmp = if (comptime M.caps.is_a64) M.R.t2 else M.R.acc;
            if (comptime M.caps.is_a64) {
                try self.a.ubfx64(tmp, M.R.pacc, 0, 1);
            } else {
                try M.mov64(&self.a, tmp, M.R.pacc);
                try self.a.alu_ri32(.and_op, tmp, 1);
            }
            try M.shr_i64(&self.a, M.R.pacc, M.R.pacc, 1);
            if (op == .implies) {
                if (comptime M.caps.is_a64) {
                    try self.a.movz(true, M.R.t3, 1, 0);
                    try M.xor64(&self.a, M.R.pacc, M.R.pacc, M.R.t3);
                } else {
                    try self.a.alu_ri64(.xor_op, M.R.pacc, 1);
                }
            }
            try M.or64(&self.a, M.R.pacc, M.R.pacc, tmp);
        },
    };
    try M.test64(&self.a, M.R.pacc);
    try M.setcc32(&self.a, M.R.acc, .ne);
    assert(self.a.pos() > 0);
}

fn emit_fast_reject_tbl(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    tbl: gpu_ir.GpuRejectTable,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    const rb = self.prog.reject_bits;
    if (tbl.rejects.start > rb.len or tbl.rejects.len > rb.len - tbl.rejects.start) {
        return error.Unsupported;
    }
    assert(base == M.R.state_arg or base == M.R.cur);
    if (comptime M.caps.is_a64) {
        if (tbl.rejects.len == 0) {
            try bails.append(self.gpa, try M.jump_fwd(&self.a, null));
            return;
        }
        try M.gf(&self.a, base, tbl.offset, tbl.width, M.R.acc, M.R.t2);
        try M.shr_i64(&self.a, M.R.t2, M.R.acc, 6);
        try M.cmp_u64_imm(&self.a, M.R.t2, tbl.rejects.len);
        try bails.append(self.gpa, try M.jcc_far(&self.a, .hs));
        const ptr = @intFromPtr(rb[tbl.rejects.start..].ptr);
        try M.movi64(&self.a, M.R.tbl_ptr, ptr);
        try M.ld64_idx_lsl3(&self.a, M.R.tbl_ptr, M.R.tbl_ptr, M.R.t2);
        try M.shr_r64(&self.a, M.R.acc, M.R.tbl_ptr, M.R.acc);
        try self.a.ubfx64(M.R.acc, M.R.acc, 0, 1);
        try M.movi32(&self.a, M.R.t2, 1);
        try M.xor32(&self.a, M.R.acc, M.R.acc, M.R.t2);
    } else {
        assert(tbl.rejects.len <= std.math.maxInt(i32));
        try M.gf(&self.a, base, tbl.offset, tbl.width, M.R.acc, M.R.t2);
        try M.mov64(&self.a, M.R.t1, M.R.acc);
        try M.shr_i64(&self.a, M.R.acc, M.R.acc, 6);
        try M.cmp_u64_imm(&self.a, M.R.acc, tbl.rejects.len);
        try bails.append(self.gpa, try M.jcc_far(&self.a, .hs));
        const ptr = @intFromPtr(rb[tbl.rejects.start..].ptr);
        try M.movi64(&self.a, M.R.tbl_ptr, ptr);
        try M.ld64_idx_lsl3(&self.a, M.R.acc, M.R.tbl_ptr, M.R.acc);
        try self.a.shr_cl64(M.R.acc);
        try self.a.alu_ri32(.and_op, M.R.acc, 1);
        try self.a.alu_ri32(.xor_op, M.R.acc, 1);
    }
    assert(self.a.pos() > 0);
}

/// Zero-frame leaf `PredFn(ctx, s, nx, out_ok) -> c_int` for `GpuFastPred`.
pub fn compile_fast_pred(self: anytype, fp: gpu_ir.GpuFastPred) Error!u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    const start = self.a.pos();
    var bails: std.ArrayList(u32) = .empty;
    defer bails.deinit(self.gpa);
    try M.mov64(&self.a, M.R.out_ok_leaf, M.R.out_ok_arg);
    try emit_fast_pred_inline(C, self, M.R.state_arg, fp, &bails);
    try M.st32(&self.a, M.R.out_ok_leaf, 0, M.R.acc);
    try M.set_bool(&self.a, M.R.acc, false);
    try M.ret(&self.a);
    if (bails.items.len > 0) {
        const bpos = self.a.pos();
        for (bails.items) |p| M.patch_fwd(&self.a, p, bpos);
        try M.set_bool(&self.a, M.R.acc, true);
        try M.ret(&self.a);
    }
    assert(self.a.pos() > start);
    return start;
}

fn emit_compact_guards_fail(
    comptime C: type,
    self: *C,
    base: C.mac.Reg,
    start: u32,
    len: u16,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    if (len == 0) return;
    const all = self.prog.compact_guards;
    if (@as(usize, start) + len > all.len) return error.Unsupported;
    assert(base == M.R.cur);
    for (all[start..][0..len]) |cg| switch (cg.kind) {
        .membership => {
            const j_oob = try M.mem_bit_test(&self.a, base, cg.off_a, cg.width_a, cg.imm);
            try fails.append(self.gpa, j_oob);
            try fails.append(self.gpa, try M.test_bit_skip(&self.a, M.R.acc));
        },
        .limit_lt => {
            try M.gf(&self.a, base, cg.off_a, cg.width_a, M.R.acc, M.R.t1);
            try M.cmp_u64_imm(&self.a, M.R.acc, cg.imm);
            try fails.append(self.gpa, try M.jcc_far(&self.a, .hs));
        },
        .limit_ge => {
            try M.gf(&self.a, base, cg.off_a, cg.width_a, M.R.acc, M.R.t1);
            try M.cmp_u64_imm(&self.a, M.R.acc, cg.imm);
            try fails.append(self.gpa, try M.jcc_far(&self.a, .lo));
        },
        .rel_eq, .rel_ne, .rel_lt, .rel_le => {
            try M.gf(&self.a, base, cg.off_a, cg.width_a, M.R.acc, M.R.t1);
            try M.gf(&self.a, base, cg.off_b, cg.width_b, M.R.rel_rhs, M.R.t1);
            try M.cmp64(&self.a, M.R.acc, M.R.rel_rhs);
            const fail_cond: arch.Cond = switch (cg.kind) {
                .rel_eq => .ne,
                .rel_ne => .eq,
                .rel_lt => .hs,
                .rel_le => .hi,
                else => unreachable,
            };
            try fails.append(self.gpa, try M.jcc_far(&self.a, fail_cond));
        },
    };
    assert(self.a.pos() > 0);
}

pub fn emit_action_pre_guards(
    comptime C: type,
    self: *C,
    t: anytype,
    act: gpu_ir.GpuAction,
    hoisted_mask: bool,
) Error!void {
    const M = C.mac;
    assert(t.is_action);
    const need_mask = act.has_guard_mask and !hoisted_mask;
    if (!need_mask and act.compact_len == 0 and act.slow_guard == null) return;
    var skips: std.ArrayList(u32) = .empty;
    defer skips.deinit(self.gpa);
    var slow_bails: std.ArrayList(u32) = .empty;
    defer slow_bails.deinit(self.gpa);
    if (need_mask) {
        try M.mtest_fail(
            &self.a,
            self.gpa,
            self.lanes,
            M.R.cur,
            act.guard_mask,
            act.guard_val,
            &skips,
        );
    }
    try emit_compact_guards_fail(C, self, M.R.cur, act.compact_start, act.compact_len, &skips);
    if (act.slow_guard) |sg| {
        if (sg >= self.prog.rule_guards.len) return error.Unsupported;
        try emit_fast_pred_inline(C, self, M.R.cur, self.prog.rule_guards[sg], &slow_bails);
        try skips.append(self.gpa, try M.jz_far(&self.a, false, M.R.acc));
    }
    for (slow_bails.items) |p| {
        try t.bail_patches.append(self.gpa, M.bail_patch_from_fwd(p));
    }
    if (skips.items.len > 0) {
        const j_ok = try M.jump_fwd(&self.a, null);
        const spos = self.a.pos();
        for (skips.items) |p| M.patch_fwd(&self.a, p, spos);
        try M.set_bool(&self.a, M.R.acc, false);
        try self.emit_done_jmp(t);
        M.patch_fwd(&self.a, j_ok, self.a.pos());
    }
    assert(self.a.pos() > 0);
}

fn emit_write_base_os(comptime C: type, self: *C, keep: WordVal, set: WordVal) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    for (0..self.lanes) |ln| {
        const d: i32 = @intCast(ln * 8);
        const kp = keep[ln];
        const st = set[ln];
        if (kp == 0) {
            try M.movi64(&self.a, M.R.acc, st);
        } else {
            try M.ld64(&self.a, M.R.acc, M.R.cur, d);
            try M.and_imm64(&self.a, M.R.acc, M.R.acc, kp);
            try M.or_imm64(&self.a, M.R.acc, M.R.acc, st);
        }
        try M.st64(&self.a, M.R.ctx, arch.off_os + d, M.R.acc);
    }
    assert(self.a.pos() > 0);
}

fn emit_call_cand_rule(comptime C: type, self: *C, action_id: u32, inv_mask: u64) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
    try M.movi32(&self.a, M.R.arg[1], action_id);
    try M.movi64(&self.a, M.R.arg[2], inv_mask);
    try M.movi32(&self.a, M.R.arg[3], 1);
    try M.call_abs(&self.a, common.cand_fn_addr(self.prog, self.lanes, false));
    assert(self.a.pos() > 0);
}

pub fn compile_bit_rules(self: anytype) Error!?u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    if (self.prog.bit_rules.len == 0) return null;
    const start = self.a.pos();
    try self.emit_ctx_prologue(true);
    if (self.lanes == 1) try M.ld64(&self.a, M.R.val, M.R.cur, 0);
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(self.gpa);
    for (self.prog.bit_rules) |br| {
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        if (self.lanes == 1) {
            try emit_bit_rule_l1(C, self, br, &skips);
        } else {
            try M.mtest_fail(
                &self.a,
                self.gpa,
                self.lanes,
                M.R.cur,
                br.guard_mask,
                br.guard_val,
                &skips,
            );
            try emit_write_base_os(C, self, br.write_keep, br.write_set);
        }
        try emit_call_cand_rule(C, self, br.action_id, br.check_inv_mask);
        try fails.append(self.gpa, try M.jnz_far(&self.a, false, M.R.acc));
        const next_pos = self.a.pos();
        for (skips.items) |p| M.patch_fwd(&self.a, p, next_pos);
    }
    try M.set_bool(&self.a, M.R.acc, false);
    const done_pos = self.a.pos();
    for (fails.items) |p| M.patch_fwd(&self.a, p, done_pos);
    try self.emit_ctx_epilogue(true);
    assert(self.a.pos() > start);
    return start;
}

fn emit_bit_rule_l1(
    comptime C: type,
    self: *C,
    br: gpu_ir.GpuBitRule,
    skips: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(self.lanes == 1);
    const gm = br.guard_mask[0];
    const gv = br.guard_val[0];
    if (gm != 0) {
        try M.mov64(&self.a, M.R.acc, M.R.val);
        try M.and_imm64(&self.a, M.R.acc, M.R.acc, gm);
        if (gv == 0) {
            try skips.append(self.gpa, try M.jnz_far(&self.a, true, M.R.acc));
        } else {
            try M.cmp_u64_imm(&self.a, M.R.acc, gv);
            try skips.append(self.gpa, try M.jcc_far(&self.a, .ne));
        }
    } else if (gv != 0) {
        try skips.append(self.gpa, try M.jump_fwd(&self.a, null));
    }
    const kp = br.write_keep[0];
    const st = br.write_set[0];
    if (kp == 0) {
        try M.movi64(&self.a, M.R.acc, st);
    } else {
        try M.mov64(&self.a, M.R.acc, M.R.val);
        try M.and_imm64(&self.a, M.R.acc, M.R.acc, kp);
        try M.or_imm64(&self.a, M.R.acc, M.R.acc, st);
    }
    try M.st64(&self.a, M.R.ctx, arch.off_os, M.R.acc);
    assert(self.a.pos() > 0);
}

pub fn compile_delta_rule(self: anytype, dr: gpu_ir.GpuDeltaRule) Error!u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    const prog = self.prog;
    if (dr.slow_start > prog.rule_guards.len or
        dr.slow_len > prog.rule_guards.len - dr.slow_start) return error.Unsupported;
    if (dr.update_start > prog.rule_updates.len or
        dr.update_len > prog.rule_updates.len - dr.update_start) return error.Unsupported;
    assert(self.lanes >= 1 and self.lanes <= 8);
    const start = self.a.pos();
    try self.emit_ctx_prologue(false);
    var skips: std.ArrayList(u32) = .empty;
    defer skips.deinit(self.gpa);
    var bails: std.ArrayList(u32) = .empty;
    defer bails.deinit(self.gpa);
    try emit_compact_guards_fail(C, self, M.R.cur, dr.compact_start, dr.compact_len, &skips);
    for (prog.rule_guards[dr.slow_start..][0..dr.slow_len]) |fp| {
        try emit_fast_pred_inline(C, self, M.R.cur, fp, &bails);
        try skips.append(self.gpa, try M.jz_far(&self.a, false, M.R.acc));
    }
    try emit_write_base_os(C, self, dr.rule.write_keep, dr.rule.write_set);
    for (prog.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
        try emit_rule_update(C, self, u, &bails);
    }
    try emit_call_cand_rule(C, self, dr.rule.action_id, dr.rule.check_inv_mask);
    const j_ret = try M.jump_fwd(&self.a, null);
    const skip_pos = self.a.pos();
    for (skips.items) |p| M.patch_fwd(&self.a, p, skip_pos);
    try M.set_bool(&self.a, M.R.acc, false);
    const j_ret2 = try M.jump_fwd(&self.a, null);
    const bail_pos = self.a.pos();
    for (bails.items) |p| M.patch_fwd(&self.a, p, bail_pos);
    try M.movi32(&self.a, M.R.acc, aot.status_bail);
    const end_pos = self.a.pos();
    M.patch_fwd(&self.a, j_ret, end_pos);
    M.patch_fwd(&self.a, j_ret2, end_pos);
    try self.emit_ctx_epilogue(false);
    assert(self.a.pos() > start);
    return start;
}

fn emit_rule_update(
    comptime C: type,
    self: *C,
    u: gpu_ir.GpuRuleUpdate,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    switch (u) {
        .field => |fu| {
            if (fu.condition) |cond| {
                try emit_fast_pred_inline(C, self, M.R.cur, cond, bails);
                const j_no = try M.jz_far(&self.a, false, M.R.acc);
                try lower_write.emit_update_val(C, self, fu.field, fu.yes, bails);
                const j_end = try M.jump_fwd(&self.a, null);
                M.patch_fwd(&self.a, j_no, self.a.pos());
                try lower_write.emit_update_val(C, self, fu.field, fu.no, bails);
                M.patch_fwd(&self.a, j_end, self.a.pos());
            } else {
                try lower_write.emit_update_val(C, self, fu.field, fu.yes, bails);
            }
        },
        .conditional => |cw| try emit_cond_write(C, self, cw, bails),
        .sequence => return error.Unsupported,
    }
    assert(self.a.pos() > 0);
}

fn emit_cond_write(
    comptime C: type,
    self: *C,
    cw: gpu_ir.GpuCondWrite,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    try emit_fast_pred_inline(C, self, M.R.cur, cw.condition, bails);
    const j_no = try M.jz_far(&self.a, false, M.R.acc);
    try emit_masked_os_write(C, self, cw.mask, cw.yes_keep, cw.yes_set);
    const j_end = try M.jump_fwd(&self.a, null);
    M.patch_fwd(&self.a, j_no, self.a.pos());
    try emit_masked_os_write(C, self, cw.mask, cw.no_keep, cw.no_set);
    M.patch_fwd(&self.a, j_end, self.a.pos());
    assert(self.a.pos() > 0);
}

fn emit_masked_os_write(
    comptime C: type,
    self: *C,
    mask: WordVal,
    keep: WordVal,
    set: WordVal,
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1 and self.lanes <= 8);
    for (0..self.lanes) |ln| {
        if (mask[ln] == 0) continue;
        const d: i32 = @intCast(ln * 8);
        try M.ld64(&self.a, M.R.pacc, M.R.ctx, arch.off_os + d);
        try M.bic_imm64(&self.a, M.R.pacc, M.R.pacc, mask[ln]);
        try M.ld64(&self.a, M.R.acc, M.R.cur, d);
        try M.and_imm64(&self.a, M.R.acc, M.R.acc, keep[ln]);
        try M.or_imm64(&self.a, M.R.acc, M.R.acc, set[ln]);
        try M.or64(&self.a, M.R.pacc, M.R.pacc, M.R.acc);
        try M.st64(&self.a, M.R.ctx, arch.off_os + d, M.R.pacc);
    }
    assert(self.a.pos() > 0);
}
