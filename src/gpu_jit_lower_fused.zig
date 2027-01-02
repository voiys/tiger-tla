//! Peephole fusion and branch-condition lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Everything is comptime-dispatched through `C.mac`.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const lower_ops = @import("gpu_jit_lower_ops.zig");
const lower_seq = @import("gpu_jit_lower_seq.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");

pub const BranchMatch = struct {
    br: gpu_ir.GpuOp,
    br_pc: u32,
    invert: bool,
    extra_ops: usize,
};

const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const max_stack = common.max_stack;

pub fn can_fuse(C: type, t: anytype, next_i: usize) bool {
    assert(t.ops.len > 0);
    assert(t.in_h.len == t.ops.len + 1);
    if (next_i >= t.ops.len or t.is_target[next_i]) return false;
    if (comptime C.mac.caps.has_loops) {
        if (t.bail_at[next_i]) return false;
    }
    if (t.is_action and next_i == t.first_write_pc) return false;
    return t.in_h[next_i] >= 0;
}

/// Matches a fusable `<branch>` or `bool_not; <branch>` starting at `next_i`.
pub fn match_branch_after(C: type, t: anytype, next_i: usize) ?BranchMatch {
    assert(t.ops.len > 0);
    assert(next_i <= t.ops.len);
    if (!can_fuse(C, t, next_i)) return null;
    const op1 = t.ops[next_i];
    if (common.is_branch_op(op1)) {
        return .{ .br = op1, .br_pc = @intCast(next_i), .invert = false, .extra_ops = 1 };
    }
    if (op1 == .bool_not and can_fuse(C, t, next_i + 1) and
        common.is_branch_op(t.ops[next_i + 1]))
    {
        return .{
            .br = t.ops[next_i + 1],
            .br_pc = @intCast(next_i + 1),
            .invert = true,
            .extra_ops = 2,
        };
    }
    return null;
}

fn eff_cond(c: arch.Cond, invert: bool) arch.Cond {
    assert(@backingInt(c) <= @backingInt(arch.Cond.le));
    assert(c.invert().invert() == c);
    return if (invert) c.invert() else c;
}

pub fn try_emit_fused(C: type, self: *C, t: anytype, i: usize, h: u32) Error!usize {
    const M = C.mac;
    assert(i < t.ops.len);
    assert(h <= max_stack);
    if (!can_fuse(C, t, i + 1)) return 0;
    const op0 = t.ops[i];
    const op1 = t.ops[i + 1];
    switch (op0) {
        .read_field => |rf| {
            const adv = try lower_tape.try_fuse_read_field_eq(C, self, t, i, h, rf);
            if (adv > 0) return adv;
        },
        .push => |v| return try_fuse_push(C, self, t, i, h, v, op1),
        .read_bit => |bit| {
            if (op1 == .jump_if_false and h >= 1) {
                const run_adv = try try_emit_bit_gather_run(C, self, t, i, h);
                if (run_adv > 0) return run_adv;
            }
            if (match_branch_after(C, t, i + 1)) |bm| {
                try emit_fused_read_bit_br(C, self, t, bit, bm, h);
                return 1 + bm.extra_ops;
            }
        },
        .bool_not => if (common.is_branch_op(op1)) {
            const reg = try arch.peek_slot(self, t, h - 1, M.R.acc);
            if (!t.facts.top0_is_bool(i)) {
                try M.as_bool_jcc(&self.a, reg);
                try self.emit_bail_cond(t, .hi);
            }
            common.discard_above(t, h - 1);
            if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 1);
            try M.test32(&self.a, reg);
            try emit_branch_cc(C, self, t, @intCast(i + 1), op1, .eq);
            return 2;
        },
        .eq => if (match_branch_after(C, t, i + 1)) |bm| {
            try emit_fused_eq_br(C, self, t, bm, h);
            return 1 + bm.extra_ops;
        },
        .int_cmp => |cmp| if (match_branch_after(C, t, i + 1)) |bm| {
            try emit_fused_int_cmp_br(C, self, t, i, cmp, bm, h);
            return 1 + bm.extra_ops;
        },
        .int_in_slice => |r| if (match_branch_after(C, t, i + 1)) |bm| {
            if (try try_emit_int_slice_br(C, self, t, i, r, bm, h)) return 1 + bm.extra_ops;
        },
        .int_in_range => |r| if (match_branch_after(C, t, i + 1)) |bm| {
            try emit_fused_int_range_br(C, self, t, i, r, bm, h);
            return 1 + bm.extra_ops;
        },
        .int_in_bit_mask => |m| if (match_branch_after(C, t, i + 1)) |bm| {
            try emit_fused_int_bit_mask_br(C, self, t, i, m, bm, h);
            return 1 + bm.extra_ops;
        },
        .set_subseteq => if (match_branch_after(C, t, i + 1)) |bm| {
            try emit_fused_subseteq_br(C, self, t, bm, h);
            return 1 + bm.extra_ops;
        },
        .test_mask_any, .test_mask_none => if (match_branch_after(C, t, i + 1)) |bm| {
            try emit_fused_mask_br(C, self, t, op0, bm, h);
            return 1 + bm.extra_ops;
        },
        else => {},
    }
    return 0;
}

fn try_fuse_push(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    v: u64,
    op1: GpuOp,
) Error!usize {
    const M = C.mac;
    assert(i + 1 < t.ops.len);
    assert(h <= max_stack);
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
        .int_div_floor, .int_mod => {
            assert(!t.is_target[i + 1]);
            assert(h >= 1);
            if (v == 0 or v > 1 << 30 or !std.math.isPowerOfTwo(v)) return 0;
            const dst = try arch.load_inplace_slot(self, t, h - 1);
            if (!t.facts.top0_is_int32(i)) {
                try M.as_int_jcc(&self.a, dst, M.R.t2);
                try self.emit_bail_cond(t, .ne);
            }
            if (op1 == .int_mod) {
                try M.and_imm64(&self.a, dst, dst, v - 1);
            } else if (v != 1) {
                const shift: u6 = @intCast(@ctz(v));
                if (comptime M.caps.is_a64) {
                    try M.asr64(&self.a, dst, shift);
                } else {
                    try self.a.shift_ri64(.sar, dst, shift);
                }
            }
            return 2;
        },
        .int_add, .int_sub => return try_fuse_push_addsub(C, self, t, i, h, v, op1 == .int_add),
        .eq => return emit_fuse_push_cmp(C, self, t, i, h, v, null),
        .int_cmp => |cmp| return emit_fuse_push_cmp(C, self, t, i, h, v, cmp),
        else => return 0,
    }
}

fn try_fuse_push_addsub(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    v: u64,
    is_add: bool,
) Error!usize {
    const M = C.mac;
    assert(h >= 1);
    assert(h <= max_stack);
    const sv: i64 = @bitCast(v);
    const iv = std.math.cast(i32, sv) orelse return 0;
    const dst = try arch.load_inplace_slot(self, t, h - 1);
    if (!t.facts.top0_is_int32(i)) {
        try M.as_int_jcc(&self.a, dst, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    if (comptime M.caps.is_a64) {
        try M.movi32(&self.a, M.R.t1, @bitCast(iv));
        if (is_add) {
            try self.a.adds_rr32(dst, dst, M.R.t1);
        } else {
            try self.a.subs_rr32(dst, dst, M.R.t1);
        }
        try self.emit_bail_jcc(t, .vs);
        try self.a.sxtw(dst, dst);
    } else {
        if (is_add) try M.addi64(&self.a, dst, dst, iv) else {
            try M.subi64(&self.a, dst, dst, iv);
        }
        try M.as_int_jcc(&self.a, dst, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    assert(self.a.pos() > 0);
    return 2;
}

fn emit_fuse_push_cmp(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    v: u64,
    int_cmp: ?ir.IntCmp,
) Error!usize {
    const M = C.mac;
    assert(i + 1 < t.ops.len);
    assert(h >= 1);
    const cond: arch.Cond = if (int_cmp) |c| arch.cmp_cond(c) else .eq;
    const iv_opt: ?i32 = if (int_cmp != null)
        std.math.cast(i32, @as(i64, @bitCast(v)))
    else
        null;
    if (int_cmp != null and iv_opt == null) return 0;
    if (match_branch_after(C, t, i + 2)) |bm| {
        const reg = try arch.peek_slot(self, t, h - 1, M.R.acc);
        if (int_cmp != null and !t.facts.top0_is_int32(i)) {
            try M.as_int_jcc(&self.a, reg, M.R.t2);
            try self.emit_bail_cond(t, .ne);
        }
        common.discard_above(t, h - 1);
        if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
        if (iv_opt) |iv| try M.cmp_i32_imm(&self.a, reg, iv) else {
            try M.cmp_u64_imm(&self.a, reg, v);
        }
        try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(cond, bm.invert));
        assert(self.a.pos() > 0);
        return 2 + bm.extra_ops;
    }
    const dst = try arch.load_inplace_slot(self, t, h - 1);
    if (int_cmp != null and !t.facts.top0_is_int32(i)) {
        try M.as_int_jcc(&self.a, dst, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    if (iv_opt) |iv| try M.cmp_i32_imm(&self.a, dst, iv) else {
        try M.cmp_u64_imm(&self.a, dst, v);
    }
    try M.setcc32(&self.a, dst, cond);
    assert(self.a.pos() > 0);
    return 2;
}

fn emit_fused_read_bit_br(
    C: type,
    self: *C,
    t: anytype,
    bit: u16,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(bm.br));
    if (bit >= self.prog.total_bits) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h);
    const ln: i32 = @intCast((bit >> 6) * 8);
    const sh: u6 = @truncate(bit);
    try M.ld64(&self.a, M.R.acc, M.R.cur, ln);
    if (comptime M.caps.is_a64) {
        const ok = try M.try_tst_imm64(&self.a, M.R.acc, @as(u64, 1) << sh);
        assert(ok);
    } else {
        try M.shr_i64(&self.a, M.R.acc, M.R.acc, sh);
        try self.a.test_ri32(M.R.acc, 1);
    }
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.ne, bm.invert));
    assert(self.a.pos() > 0);
}

fn emit_fused_mask_br(
    C: type,
    self: *C,
    t: anytype,
    op: GpuOp,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(bm.br));
    const m: WordVal = switch (op) {
        .test_mask_any, .test_mask_none => |w| w,
        else => unreachable,
    };
    if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h);
    const base_cond: arch.Cond = if (op == .test_mask_any) .ne else .eq;
    const cond = eff_cond(base_cond, bm.invert);
    if (common.single_active_lane(self.lanes, m)) |ln| {
        try M.ld64(&self.a, M.R.acc, M.R.cur, @intCast(ln * 8));
        if (comptime M.caps.is_a64) {
            if (try M.try_tst_imm64(&self.a, M.R.acc, m[ln])) {
                try emit_branch_cc(C, self, t, bm.br_pc, bm.br, cond);
                return;
            }
        }
        try M.and_imm64(&self.a, M.R.acc, M.R.acc, m[ln]);
        try M.test64(&self.a, M.R.acc);
        try emit_branch_cc(C, self, t, bm.br_pc, bm.br, cond);
        return;
    }
    var first = true;
    for (0..self.lanes) |ln| {
        if (m[ln] == 0) continue;
        if (first) {
            try M.ld64(&self.a, M.R.acc, M.R.cur, @intCast(ln * 8));
            try M.and_imm64(&self.a, M.R.acc, M.R.acc, m[ln]);
            first = false;
        } else {
            try M.ld64(&self.a, M.R.t2, M.R.cur, @intCast(ln * 8));
            try M.and_imm64(&self.a, M.R.t2, M.R.t2, m[ln]);
            try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t2);
        }
    }
    if (first) {
        const res_true = (op == .test_mask_none) != bm.invert;
        try emit_uncond_outcome(C, self, t, bm.br_pc, bm.br, res_true);
        return;
    }
    try M.test64(&self.a, M.R.acc);
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, cond);
    assert(self.a.pos() > 0);
}

pub fn emit_branch_cc(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    br: GpuOp,
    cond_true: arch.Cond,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br));
    assert(br_pc < t.ops.len);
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

const GatherItem = struct {
    lane: u8,
    src_sh: u6,
    delta: i8,
};

const GatherBlock = struct {
    item: GatherItem,
    end_pc: usize,
};

fn gather_step_ok(C: type, t: anytype, pc: usize) bool {
    assert(pc <= t.ops.len);
    if (pc >= t.ops.len or t.in_h[pc] < 0) return false;
    if (t.is_action and pc == t.first_write_pc) return false;
    if (comptime C.mac.caps.has_loops) {
        if (t.bail_at[pc] or t.ops[pc] == .loop_end) return false;
    }
    return true;
}

fn gather_skip_jumps(C: type, t: anytype, start: usize, limit: usize) ?usize {
    assert(limit <= t.ops.len);
    var p = start;
    for (0..6) |_| {
        if (p == limit) return p;
        if (p > limit or !gather_step_ok(C, t, p) or t.pred_cnt[p] != 1) return null;
        if (t.ops[p] != .jump) return p;
        const nxt = t.ops[p].jump;
        if (nxt <= p or nxt > limit) return null;
        p = nxt;
    }
    return null;
}

fn match_bit_gather_block(C: type, self: *C, t: anytype, p0: usize) ?GatherBlock {
    assert(t.pred_cnt.len == t.ops.len + 1);
    if (!gather_step_ok(C, t, p0) or t.ops[p0] != .read_bit) return null;
    const bit = t.ops[p0].read_bit;
    if (bit >= self.prog.total_bits) return null;
    const p1 = p0 + 1;
    if (!gather_step_ok(C, t, p1) or t.pred_cnt[p1] != 1 or t.ops[p1] != .jump_if_false) {
        return null;
    }
    const tgt: usize = t.ops[p1].jump_if_false;
    if (tgt <= p1 + 1 or tgt > t.ops.len) return null;
    const p_push = gather_skip_jumps(C, t, p1 + 1, tgt) orelse return null;
    if (p_push >= tgt or t.ops[p_push] != .push) return null;
    const mask = t.ops[p_push].push;
    if (mask == 0 or (mask & (mask - 1)) != 0) return null;
    const p_union = p_push + 1;
    if (p_union >= tgt or !gather_step_ok(C, t, p_union) or t.pred_cnt[p_union] != 1 or
        t.ops[p_union] != .set_union) return null;
    const p_end = gather_skip_jumps(C, t, p_union + 1, tgt) orelse return null;
    if (p_end != tgt) return null;
    const src_sh: u6 = @truncate(bit);
    const dst_sh: u6 = @intCast(@ctz(mask));
    return .{
        .item = .{
            .lane = @intCast(bit >> 6),
            .src_sh = src_sh,
            .delta = @as(i8, @intCast(dst_sh)) - @as(i8, @intCast(src_sh)),
        },
        .end_pc = tgt,
    };
}

/// Fuses one or more `read_bit k; jif L; push (1<<d); set_union; L` blocks into branchless
/// lane-grouped mask+shift+OR updates on TOS slot `h - 1`.
fn try_emit_bit_gather_run(C: type, self: *C, t: anytype, i: usize, h: u32) Error!usize {
    const M = C.mac;
    assert(h >= 1);
    if (t.pred_cnt.len != t.ops.len + 1) return 0;
    const first = match_bit_gather_block(C, self, t, i) orelse return 0;
    var items: [64]GatherItem = undefined;
    var count: usize = 1;
    items[0] = first.item;
    var end_pc = first.end_pc;
    while (count < items.len and end_pc < t.ops.len) {
        if (t.pred_cnt[end_pc] != 2) break;
        const blk = match_bit_gather_block(C, self, t, end_pc) orelse break;
        items[count] = blk.item;
        count += 1;
        end_pc = blk.end_pc;
    }
    const dst = try arch.load_inplace_slot(self, t, h - 1);
    var used: [64]bool = @splat(false);
    for (0..self.lanes) |ln| {
        var lane_loaded = false;
        for (0..count) |a| {
            if (used[a] or items[a].lane != ln) continue;
            if (!lane_loaded) {
                try M.ld64(&self.a, M.R.t3, M.R.cur, @intCast(ln * 8));
                lane_loaded = true;
            }
            const delta = items[a].delta;
            var src_mask: u64 = 0;
            for (a..count) |b| {
                if (!used[b] and items[b].lane == ln and items[b].delta == delta) {
                    used[b] = true;
                    src_mask |= @as(u64, 1) << items[b].src_sh;
                }
            }
            try M.mov64(&self.a, M.R.t2, M.R.t3);
            try M.and_imm64(&self.a, M.R.t2, M.R.t2, src_mask);
            if (delta > 0) {
                try M.shl_i64(&self.a, M.R.t2, M.R.t2, @intCast(delta));
            } else if (delta < 0) {
                try M.shr_i64(&self.a, M.R.t2, M.R.t2, @intCast(-delta));
            }
            try M.or64(&self.a, dst, dst, M.R.t2);
        }
    }
    assert(end_pc > i);
    return end_pc - i;
}

fn try_emit_int_slice_br(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    r: ir.Range,
    bm: BranchMatch,
    h: u32,
) Error!bool {
    const M = C.mac;
    assert(h >= 1);
    assert(common.is_branch_op(bm.br));
    const vals = self.prog.values;
    if (lower_ops.try_slice_as_bitmask(vals, r)) |m| {
        try emit_fused_int_bit_mask_br(C, self, t, i, m, bm, h);
        return true;
    }
    if (r.len > 8 or r.start > vals.len or r.len > vals.len - r.start) return false;
    var ivs: [8]i32 = undefined;
    for (vals[r.start..][0..r.len], 0..) |code, k| {
        ivs[k] = std.math.cast(i32, @as(i64, @bitCast(code))) orelse return false;
    }
    const reg = try arch.peek_slot(self, t, h - 1, M.R.acc);
    if (!t.facts.top0_is_int32(i)) {
        try M.as_int_jcc(&self.a, reg, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    common.discard_above(t, h - 1);
    if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
    if (r.len == 0) {
        try emit_uncond_outcome(C, self, t, bm.br_pc, bm.br, bm.invert);
        return true;
    }
    const act_on_hit = (bm.br == .jump_if_true) != bm.invert;
    if (act_on_hit and bm.br != .guard_bail_if_false) {
        for (ivs[0..r.len]) |iv| {
            try M.cmp_i32_imm(&self.a, reg, iv);
            try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.eq, bm.invert));
        }
        return true;
    }
    var hits: [8]u32 = undefined;
    for (ivs[0..r.len], 0..) |iv, k| {
        try M.cmp_i32_imm(&self.a, reg, iv);
        hits[k] = try M.jcc_fwd(&self.a, .eq);
    }
    if (act_on_hit) {
        const j_miss = try M.jump_fwd(&self.a, null);
        const hit_pos = self.a.pos();
        for (hits[0..r.len]) |p| M.patch_cond(&self.a, p, hit_pos);
        try emit_uncond_outcome(C, self, t, bm.br_pc, bm.br, false);
        M.patch_fwd(&self.a, j_miss, self.a.pos());
        return true;
    }
    try emit_uncond_outcome(C, self, t, bm.br_pc, bm.br, bm.invert);
    const hit_pos = self.a.pos();
    for (hits[0..r.len]) |p| M.patch_cond(&self.a, p, hit_pos);
    return true;
}

fn emit_uncond_outcome(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    br: GpuOp,
    res_true: bool,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br));
    assert(br_pc < t.ops.len);
    switch (br) {
        .jump_if_true => |tgt| if (res_true) {
            const p = try M.jump_fwd(&self.a, null);
            try t.jmp_patches.append(
                self.gpa,
                C.make_jmp_patch(M.bail_patch_from_fwd(p), tgt),
            );
        },
        .jump_if_false => |tgt| if (!res_true) {
            const p = try M.jump_fwd(&self.a, null);
            try t.jmp_patches.append(
                self.gpa,
                C.make_jmp_patch(M.bail_patch_from_fwd(p), tgt),
            );
        },
        .guard_bail_if_false => if (!res_true) {
            if (comptime M.caps.has_loops) {
                if (!t.can_emit(br_pc)) return self.emit_bail_jmp(t);
                const k = t.ctx[br_pc];
                if (k >= 0) {
                    const loop = t.loops.items[@intCast(k)];
                    const p = try M.jump_fwd(&self.a, null);
                    try t.jmp_patches.append(
                        self.gpa,
                        C.make_jmp_patch(M.bail_patch_from_fwd(p), loop.end - 1),
                    );
                    return;
                }
            }
            try M.set_bool(&self.a, M.R.acc, false);
            try self.emit_done_jmp(t);
        },
        else => unreachable,
    }
}

fn prepare_unary_int_br(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    bm: BranchMatch,
    h: u32,
) Error!C.mac.Reg {
    const M = C.mac;
    assert(h >= 1);
    assert(common.is_branch_op(bm.br));
    const reg = try arch.peek_slot(self, t, h - 1, M.R.acc);
    if (!t.facts.top0_is_int32(i)) {
        try M.as_int_jcc(&self.a, reg, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    common.discard_above(t, h - 1);
    if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
    return reg;
}

fn prepare_bin_br(
    C: type,
    self: *C,
    t: anytype,
    bm: BranchMatch,
    h: u32,
    int_pc: ?usize,
) Error!struct { lhs: C.mac.Reg, rhs: C.mac.Reg } {
    const M = C.mac;
    assert(h >= 2);
    assert(common.is_branch_op(bm.br));
    const lhs = try arch.peek_slot(self, t, h - 2, M.R.acc);
    const rhs = try arch.peek_slot(self, t, h - 1, M.R.t1);
    if (int_pc) |pc| {
        if (!t.facts.top1_is_int32(pc)) {
            try M.as_int_jcc(&self.a, lhs, M.R.t2);
            try self.emit_bail_cond(t, .ne);
        }
        if (!t.facts.top0_is_int32(pc)) {
            try M.as_int_jcc(&self.a, rhs, M.R.t2);
            try self.emit_bail_cond(t, .ne);
        }
    }
    common.discard_above(t, h - 2);
    if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h - 2);
    return .{ .lhs = lhs, .rhs = rhs };
}

fn emit_fused_int_range_br(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    r: ir.IntRange,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(common.is_branch_op(bm.br));
    const reg = try prepare_unary_int_br(C, self, t, i, bm, h);
    if (r.lo > r.hi) {
        try emit_uncond_outcome(C, self, t, bm.br_pc, bm.br, bm.invert);
        return;
    }
    const span: u64 = @intCast(@as(i64, r.hi) - @as(i64, r.lo));
    if (r.lo != 0) try M.add_i64_imm(&self.a, reg, reg, -@as(i64, r.lo));
    try M.cmp_u64_imm(&self.a, reg, span);
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.ls, bm.invert));
}

fn emit_fused_int_bit_mask_br(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    m: ir.IntMask,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(common.is_branch_op(bm.br));
    if (m.mask != 0) {
        if (lower_ops.contiguous_mask_range(m)) |rng| {
            return emit_fused_int_range_br(C, self, t, i, rng, bm, h);
        }
    }
    const reg = try prepare_unary_int_br(C, self, t, i, bm, h);
    if (m.mask == 0) {
        try emit_uncond_outcome(C, self, t, bm.br_pc, bm.br, bm.invert);
        return;
    }
    const d_reg = if (reg != M.R.acc) reg else M.R.t2;
    if (d_reg != reg) try M.mov64(&self.a, d_reg, reg);
    if (m.base != 0) try M.add_i64_imm(&self.a, d_reg, d_reg, -@as(i64, m.base));
    const hi_bit: u64 = 63 - @clz(m.mask);
    try M.cmp_u64_imm(&self.a, d_reg, hi_bit);
    const act_on_hit = (bm.br == .jump_if_true) != bm.invert;
    var j_oob: u32 = 0;
    if (act_on_hit) {
        j_oob = try M.jcc_fwd(&self.a, .hi);
    } else {
        try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.ls, bm.invert));
    }
    try M.movi64(&self.a, M.R.acc, m.mask);
    try M.shr_r64(&self.a, M.R.acc, M.R.acc, d_reg);
    if (comptime M.caps.is_a64) {
        const ok = try M.try_tst_imm64(&self.a, M.R.acc, 1);
        assert(ok);
    } else {
        try self.a.test_ri32(M.R.acc, 1);
    }
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.ne, bm.invert));
    if (act_on_hit) M.patch_cond(&self.a, j_oob, self.a.pos());
}

fn emit_fused_subseteq_br(
    C: type,
    self: *C,
    t: anytype,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(common.is_branch_op(bm.br));
    const p = try prepare_bin_br(C, self, t, bm, h, null);
    if (comptime M.caps.is_a64) {
        try M.bic64(&self.a, M.R.acc, p.lhs, p.rhs);
        try M.test64(&self.a, M.R.acc);
    } else {
        try self.a.not_r64(p.rhs);
        try self.a.test_rr64(p.lhs, p.rhs);
    }
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.eq, bm.invert));
}

fn emit_fused_eq_br(
    C: type,
    self: *C,
    t: anytype,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(common.is_branch_op(bm.br));
    const p = try prepare_bin_br(C, self, t, bm, h, null);
    try M.cmp64(&self.a, p.lhs, p.rhs);
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(.eq, bm.invert));
}

fn emit_fused_int_cmp_br(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    cmp: ir.IntCmp,
    bm: BranchMatch,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(common.is_branch_op(bm.br));
    const p = try prepare_bin_br(C, self, t, bm, h, i);
    try M.cmp32(&self.a, p.lhs, p.rhs);
    try emit_branch_cc(C, self, t, bm.br_pc, bm.br, eff_cond(arch.cmp_cond(cmp), bm.invert));
}
