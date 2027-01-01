//! Peephole fusion and branch-condition lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Everything is comptime-dispatched through `C.mac`.

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const lower_seq = @import("gpu_jit_lower_seq.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");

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

pub fn try_emit_fused(C: type, self: *C, t: anytype, i: usize, h: u32) Error!usize {
    const M = C.mac;
    assert(i < t.ops.len);
    assert(h <= max_stack);
    if (!can_fuse(C, t, i + 1)) return 0;
    const op0 = t.ops[i];
    const op1 = t.ops[i + 1];
    const pc1: u32 = @intCast(i + 1);
    switch (op0) {
        .read_field => |rf| {
            if (try lower_tape.try_fuse_read_field_eq(C, self, t, i, h, rf)) return 4;
        },
        .push => |v| return try_fuse_push(C, self, t, i, h, v, op1),
        .read_bit => |bit| if (common.is_branch_op(op1)) {
            if (op1 == .jump_if_false and h >= 1) {
                const run_adv = try try_emit_bit_gather_run(C, self, t, i, h);
                if (run_adv > 0) return run_adv;
            }
            try emit_fused_read_bit_br(C, self, t, pc1, bit, op1, h);
            return 2;
        },
        .bool_not => if (common.is_branch_op(op1)) {
            try self.load_slot(t, M.R.acc, h - 1);
            try M.as_bool_jcc(&self.a, M.R.acc);
            try self.emit_bail_cond(t, .hi);
            common.discard_above(t, h - 1);
            if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 1);
            try M.test32(&self.a, M.R.acc);
            try emit_branch_cc(C, self, t, pc1, op1, .eq);
            return 2;
        },
        .eq => if (common.is_branch_op(op1)) {
            try self.load_slot(t, M.R.acc, h - 2);
            try self.load_slot(t, M.R.t1, h - 1);
            common.discard_above(t, h - 2);
            if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
            try M.cmp64(&self.a, M.R.acc, M.R.t1);
            try emit_branch_cc(C, self, t, pc1, op1, .eq);
            return 2;
        },
        .int_cmp => |cmp| if (common.is_branch_op(op1)) {
            try emit_fused_int_cmp_br(C, self, t, pc1, cmp, op1, h);
            return 2;
        },
        .int_in_slice => |r| if (common.is_branch_op(op1)) {
            if (try try_emit_int_slice_br(C, self, t, pc1, r, op1, h)) return 2;
        },
        .int_in_range => |r| if (common.is_branch_op(op1)) {
            try emit_fused_int_range_br(C, self, t, pc1, r, op1, h);
            return 2;
        },
        .set_subseteq => if (common.is_branch_op(op1)) {
            try emit_fused_subseteq_br(C, self, t, pc1, op1, h);
            return 2;
        },
        .test_mask_any, .test_mask_none => if (common.is_branch_op(op1)) {
            try emit_fused_mask_br(C, self, t, pc1, op0, op1, h);
            return 2;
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
            try self.load_slot(t, M.R.acc, h - 1);
            try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
            try self.emit_bail_cond(t, .ne);
            if (op1 == .int_mod) {
                try M.and_imm64(&self.a, M.R.acc, M.R.acc, v - 1);
            } else if (v != 1) {
                const shift: u6 = @intCast(@ctz(v));
                if (comptime M.caps.is_a64) {
                    try M.asr64(&self.a, M.R.acc, shift);
                } else {
                    try self.a.shift_ri64(.sar, M.R.acc, shift);
                }
            }
            try self.store_slot(t, h - 1, M.R.acc);
            return 2;
        },
        .int_add, .int_sub => return try_fuse_push_addsub(C, self, t, h, v, op1 == .int_add),
        .eq => return emit_fuse_push_cmp(C, self, t, i, h, v, null),
        .int_cmp => |cmp| return emit_fuse_push_cmp(C, self, t, i, h, v, cmp),
        else => return 0,
    }
}

fn try_fuse_push_addsub(
    C: type,
    self: *C,
    t: anytype,
    h: u32,
    v: u64,
    is_add: bool,
) Error!usize {
    const M = C.mac;
    assert(h >= 1);
    assert(h <= max_stack);
    const sv: i64 = @bitCast(v);
    const iv = std.math.cast(i32, sv) orelse return 0;
    try self.load_slot(t, M.R.acc, h - 1);
    try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
    try self.emit_bail_cond(t, .ne);
    if (comptime M.caps.is_a64) {
        try M.movi32(&self.a, M.R.t1, @bitCast(iv));
        if (is_add) {
            try self.a.adds_rr32(M.R.acc, M.R.acc, M.R.t1);
        } else {
            try self.a.subs_rr32(M.R.acc, M.R.acc, M.R.t1);
        }
        try self.emit_bail_jcc(t, .vs);
        try self.a.sxtw(M.R.acc, M.R.acc);
    } else {
        if (is_add) try M.addi64(&self.a, M.R.acc, M.R.acc, iv) else {
            try M.subi64(&self.a, M.R.acc, M.R.acc, iv);
        }
        try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    try self.store_slot(t, h - 1, M.R.acc);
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
    try self.load_slot(t, M.R.acc, h - 1);
    if (int_cmp != null) {
        try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
        try self.emit_bail_cond(t, .ne);
    }
    const fused_br = can_fuse(C, t, i + 2) and common.is_branch_op(t.ops[i + 2]);
    if (fused_br) {
        const br = t.ops[i + 2];
        common.discard_above(t, h - 1);
        if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
        if (iv_opt) |iv| try M.cmp_i32_imm(&self.a, M.R.acc, iv) else {
            try M.cmp_u64_imm(&self.a, M.R.acc, v);
        }
        try emit_branch_cc(C, self, t, @intCast(i + 2), br, cond);
        assert(self.a.pos() > 0);
        return 3;
    }
    if (iv_opt) |iv| try M.cmp_i32_imm(&self.a, M.R.acc, iv) else {
        try M.cmp_u64_imm(&self.a, M.R.acc, v);
    }
    try M.setcc32(&self.a, M.R.acc, cond);
    try self.store_slot(t, h - 1, M.R.acc);
    assert(self.a.pos() > 0);
    return 2;
}

fn emit_fused_read_bit_br(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    bit: u16,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br));
    if (bit >= self.prog.total_bits) {
        t.cache_slot = .{ -1, -1 };
        return self.emit_bail_jmp(t);
    }
    if (br != .guard_bail_if_false) try self.flush_cache(t, h);
    const ln: i32 = @intCast((bit >> 6) * 8);
    const sh: u6 = @truncate(bit);
    try M.ld64(&self.a, M.R.acc, M.R.cur, ln);
    if (comptime M.caps.is_a64) {
        try self.a.ubfx64(M.R.acc, M.R.acc, sh, 1);
        try M.test32(&self.a, M.R.acc);
    } else {
        try M.shr_i64(&self.a, M.R.acc, M.R.acc, sh);
        try self.a.test_ri32(M.R.acc, 1);
    }
    try emit_branch_cc(C, self, t, br_pc, br, .ne);
    assert(self.a.pos() > 0);
}

fn emit_fused_mask_br(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    op: GpuOp,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(common.is_branch_op(br));
    const m: WordVal = switch (op) {
        .test_mask_any, .test_mask_none => |w| w,
        else => unreachable,
    };
    if (br != .guard_bail_if_false) try self.flush_cache(t, h);
    try M.set_bool(&self.a, M.R.acc, false);
    for (0..self.lanes) |ln| {
        if (m[ln] == 0) continue;
        try M.ld64(&self.a, M.R.t2, M.R.cur, @intCast(ln * 8));
        try M.and_imm64(&self.a, M.R.t2, M.R.t2, m[ln]);
        try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t2);
    }
    try M.test64(&self.a, M.R.acc);
    const cond: arch.Cond = if (op == .test_mask_any) .ne else .eq;
    try emit_branch_cc(C, self, t, br_pc, br, cond);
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
    try self.load_slot(t, M.R.acc, h - 1);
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
            try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t2);
        }
    }
    try self.store_slot(t, h - 1, M.R.acc);
    assert(end_pc > i);
    return end_pc - i;
}

fn try_emit_int_slice_br(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    r: ir.Range,
    br: GpuOp,
    h: u32,
) Error!bool {
    const M = C.mac;
    assert(h >= 1);
    const vals = self.prog.values;
    if (r.len > 8 or r.start > vals.len or r.len > vals.len - r.start) return false;
    var ivs: [8]i32 = undefined;
    for (vals[r.start..][0..r.len], 0..) |code, k| {
        ivs[k] = std.math.cast(i32, @as(i64, @bitCast(code))) orelse return false;
    }
    try self.load_slot(t, M.R.acc, h - 1);
    try M.as_int_jcc(&self.a, M.R.acc, M.R.t2);
    try self.emit_bail_cond(t, .ne);
    common.discard_above(t, h - 1);
    if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
    if (br == .jump_if_true) {
        for (ivs[0..r.len]) |iv| {
            try M.cmp_i32_imm(&self.a, M.R.acc, iv);
            try emit_branch_cc(C, self, t, br_pc, br, .eq);
        }
        return true;
    }
    var hits: [8]u32 = undefined;
    for (ivs[0..r.len], 0..) |iv, k| {
        try M.cmp_i32_imm(&self.a, M.R.acc, iv);
        hits[k] = try M.jcc_fwd(&self.a, .eq);
    }
    try emit_uncond_false_branch(C, self, t, br_pc, br);
    const hit_pos = self.a.pos();
    for (hits[0..r.len]) |p| M.patch_cond(&self.a, p, hit_pos);
    return true;
}

fn emit_uncond_false_branch(C: type, self: *C, t: anytype, br_pc: u32, br: GpuOp) Error!void {
    const M = C.mac;
    assert(br == .jump_if_false or br == .guard_bail_if_false);
    if (br == .jump_if_false) {
        const p = try M.jump_fwd(&self.a, null);
        try t.jmp_patches.append(
            self.gpa,
            C.make_jmp_patch(M.bail_patch_from_fwd(p), br.jump_if_false),
        );
        return;
    }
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
}

fn load_int_checked(C: type, self: *C, t: anytype, dst: C.mac.Reg, slot: u32) Error!void {
    const M = C.mac;
    assert(slot < max_stack);
    assert(t.ops.len > 0);
    try self.load_slot(t, dst, slot);
    try M.as_int_jcc(&self.a, dst, M.R.t2);
    try self.emit_bail_cond(t, .ne);
}

fn emit_fused_int_range_br(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    r: ir.IntRange,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 1);
    assert(common.is_branch_op(br));
    try load_int_checked(C, self, t, M.R.acc, h - 1);
    common.discard_above(t, h - 1);
    if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
    if (r.lo > r.hi) {
        if (br != .jump_if_true) try emit_uncond_false_branch(C, self, t, br_pc, br);
        return;
    }
    const span: u64 = @intCast(@as(i64, r.hi) - @as(i64, r.lo));
    try M.add_i64_imm(&self.a, M.R.acc, M.R.acc, -@as(i64, r.lo));
    try M.cmp_u64_imm(&self.a, M.R.acc, span);
    try emit_branch_cc(C, self, t, br_pc, br, .ls);
}

fn emit_fused_subseteq_br(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(common.is_branch_op(br));
    try self.load_slot(t, M.R.acc, h - 2);
    try self.load_slot(t, M.R.t1, h - 1);
    common.discard_above(t, h - 2);
    if (br != .guard_bail_if_false) try self.flush_cache(t, h - 2);
    if (comptime M.caps.is_a64) {
        try M.bic64(&self.a, M.R.acc, M.R.acc, M.R.t1);
        try M.test64(&self.a, M.R.acc);
    } else {
        try self.a.not_r64(M.R.t1);
        try self.a.test_rr64(M.R.acc, M.R.t1);
    }
    try emit_branch_cc(C, self, t, br_pc, br, .eq);
}

fn emit_fused_int_cmp_br(
    C: type,
    self: *C,
    t: anytype,
    br_pc: u32,
    cmp: ir.IntCmp,
    br: GpuOp,
    h: u32,
) Error!void {
    const M = C.mac;
    assert(h >= 2);
    assert(common.is_branch_op(br));
    try load_int_checked(C, self, t, M.R.acc, h - 2);
    try load_int_checked(C, self, t, M.R.t1, h - 1);
    common.discard_above(t, h - 2);
    if (br != .guard_bail_if_false) try self.flush_cache(t, h - 2);
    try M.cmp32(&self.a, M.R.acc, M.R.t1);
    try emit_branch_cc(C, self, t, br_pc, br, arch.cmp_cond(cmp));
}
