//! Symmetry canonicalizer lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Preserves exact register assignments (`sym_fixed_regs` on a64, `SymRegs.for_active` on x64).
//!
//! Optimizations:
//! - Hoists deduplicated non-full domain/length bail checks once to the prologue so every
//!   permutation body is 100% bail-free and early-reject preserves exact bail parity.
//! - Builds each permutation destination-lane-major from MSB (`active - 1`) down to `0` with
//!   lazy lane init and immediate `cand[ln] > best[ln]` early-reject.
//! - Replaces small `map_enum` (`width <= 4, domain_len <= 16`) memory loads with in-register
//!   immediate LUTs, breaks serial AArch64 `bfi` chains across free accumulators, and groups
//!   same-delta `map_subset` bit moves.

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const ir = @import("bitpack_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const plan = @import("gpu_jit_lower_sym_plan.zig");

const Error = common.Error;
const SeqInstr = plan.SeqInstr;
const EnumInstr = plan.EnumInstr;
const SubsetInstr = plan.SubsetInstr;

fn sym_load_state_x64(
    M: type,
    a: *M.Asm,
    regs: anytype,
    dst: M.Reg,
    ln: usize,
) Error!void {
    assert(ln < regs.active);
    assert(dst != .rdi);
    assert(dst != .rsi);
    assert(dst != .rdx);
    const at = a.pos();
    if (regs.state_in_regs) {
        try a.mov_rr64(dst, regs.state[ln]);
    } else {
        try a.mov_rm64(dst, .rdi, @intCast(ln * 8));
    }
    assert(a.pos() > at);
}

fn sym_mask_low_x64(M: type, a: *M.Asm, dst: M.Reg, width: u8) Error!void {
    assert(width >= 1);
    assert(width <= 63);
    assert(dst != .rcx);
    const at = a.pos();
    if (width <= 31) {
        try a.alu_ri32(.and_op, dst, @intCast(ir.mask64(width)));
    } else if (width == 32) {
        try a.mov_rr32(dst, dst);
    } else {
        try a.mov_ri64(.rcx, ir.mask64(width));
        try a.alu_rr64(.and_op, dst, .rcx);
    }
    assert(a.pos() > at);
}

fn sym_extract(
    M: type,
    a: *M.Asm,
    regs: anytype,
    dst: M.Reg,
    off: u16,
    width: u8,
) Error!void {
    assert(width >= 1);
    assert(width <= 64);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        assert(@as(u32, off) + width <= 256);
        if (@as(u32, sh) + width <= 64) {
            if (width == 64) try a.mov_rr64(dst, regs.state[ln]) else {
                try a.ubfx64(dst, regs.state[ln], sh, @intCast(width));
            }
        } else {
            try a.extr64(dst, regs.state[ln + 1], regs.state[ln], sh);
            if (width < 64) try a.ubfx64(dst, dst, 0, @intCast(width));
        }
    } else {
        assert(dst != .rcx);
        assert(@as(u32, off) + width <= regs.active * 64);
        try sym_load_state_x64(M, a, regs, dst, ln);
        if (@as(u32, sh) + width <= 64) {
            if (sh > 0) try a.shift_ri64(.shr, dst, sh);
            if (@as(u32, sh) + width < 64) try sym_mask_low_x64(M, a, dst, width);
        } else {
            const lo_bits: u6 = @intCast(64 - @as(u32, sh));
            try a.shift_ri64(.shr, dst, sh);
            try sym_load_state_x64(M, a, regs, .rcx, ln + 1);
            try a.shift_ri64(.shl, .rcx, lo_bits);
            try a.alu_rr64(.or_op, dst, .rcx);
            if (width < 64) try sym_mask_low_x64(M, a, dst, width);
        }
    }
    assert(a.pos() > at);
}

fn sym_insert_lane(
    M: type,
    a: *M.Asm,
    dst_reg: M.Reg,
    ln: usize,
    off: u16,
    width: u8,
    val: M.Reg,
    lut_cache: *?u64,
) Error!void {
    assert(width >= 1);
    assert(width <= 64);
    assert(ln < 4);
    const lo_ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const cross = @as(u32, sh) + width > 64;
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        assert(val != .x16);
        if (lo_ln == ln) {
            if (!cross) {
                if (width == 64) {
                    try a.mov_rr64(dst_reg, val);
                } else {
                    try a.bfi64(dst_reg, val, sh, @intCast(width));
                }
            } else {
                const lo_w: u7 = @intCast(64 - @as(u32, sh));
                try a.bfi64(dst_reg, val, sh, lo_w);
            }
        } else {
            assert(cross);
            assert(lo_ln + 1 == ln);
            const lo_w: u6 = @intCast(64 - @as(u32, sh));
            const hi_w: u7 = @intCast(@as(u32, width) - lo_w);
            lut_cache.* = null;
            try a.lsr_ri64(.x16, val, lo_w);
            try a.bfi64(dst_reg, .x16, 0, hi_w);
        }
    } else {
        assert(val != .rcx);
        if (lo_ln == ln) {
            if (width == 64 and sh == 0) {
                try a.mov_rr64(dst_reg, val);
            } else if (sh == 0) {
                try a.alu_rr64(.or_op, dst_reg, val);
            } else {
                try a.mov_rr64(.rcx, val);
                try a.shift_ri64(.shl, .rcx, sh);
                try a.alu_rr64(.or_op, dst_reg, .rcx);
            }
        } else {
            assert(cross);
            assert(lo_ln + 1 == ln);
            const lo_bits: u6 = @intCast(64 - @as(u32, sh));
            try a.mov_rr64(.rcx, val);
            try a.shift_ri64(.shr, .rcx, lo_bits);
            try a.alu_rr64(.or_op, dst_reg, .rcx);
        }
    }
    assert(a.pos() > at);
}

fn sym_map_enum_imm(
    M: type,
    a: *M.Asm,
    sym: *const jrt.JitSym,
    me: EnumInstr,
    lut_cache: *?u64,
) Error!void {
    assert(me.width >= 1);
    assert(me.width <= 4);
    assert(me.domain_len <= 16);
    const at = a.pos();
    if (me.width == 1) {
        const v0: u16 = sym.maps[me.table_start];
        const v1: u16 = if (me.domain_len > 1) sym.maps[me.table_start + 1] else v0;
        if (comptime M.caps.is_a64) {
            if (v0 == 1 and v1 == 0) {
                lut_cache.* = null;
                try a.movz(true, .x16, 1, 0);
                try a.eor_rr64(.x15, .x15, .x16);
            } else {
                try a.movz(true, .x15, v0, 0);
            }
        } else if (v0 == 1 and v1 == 0) {
            try a.alu_ri32(.xor_op, .rax, 1);
        } else {
            try M.movi32(a, .rax, v0);
        }
        assert(a.pos() > at);
        return;
    }
    const stride_sh: u6 = if (me.width == 2) 1 else 2;
    const lut = plan.pack_enum_lut(sym, me, if (me.width == 2) 2 else 4);
    if (comptime M.caps.is_a64) {
        if (lut_cache.* == null or lut_cache.*.? != lut) {
            if (me.width == 2) {
                try a.movz(true, .x16, @intCast(lut), 0);
            } else {
                try a.mov_ri64(.x16, lut);
            }
            lut_cache.* = lut;
        }
        try a.lsl_ri64(.x15, .x15, stride_sh);
        try a.lsr_rr64(.x15, .x16, .x15);
    } else {
        try a.mov_rr64(.rcx, .rax);
        try a.shift_ri64(.shl, .rcx, stride_sh);
        try M.movi64(a, .rax, lut);
        try a.shr_cl64(.rax);
        try a.alu_ri32(.and_op, .rax, @intCast(ir.mask64(me.width)));
    }
    assert(a.pos() > at);
}

fn sym_map_enum(
    M: type,
    a: *M.Asm,
    sym: *const jrt.JitSym,
    me: EnumInstr,
    lut_cache: *?u64,
) Error!void {
    assert(me.domain_len >= 1);
    assert(me.width >= 1);
    if (me.width <= 4 and me.domain_len <= 16) return sym_map_enum_imm(M, a, sym, me, lut_cache);
    const byte_off: u64 = @as(u64, me.table_start) * 2;
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        if (byte_off == 0) {
            try a.ldrh_reg_lsl1(.x15, M.R.maps_arg, .x15);
        } else if (byte_off <= 4095) {
            lut_cache.* = null;
            try a.add_ri64(.x16, M.R.maps_arg, @intCast(byte_off));
            try a.ldrh_reg_lsl1(.x15, .x16, .x15);
        } else {
            lut_cache.* = null;
            try a.mov_ri64(.x16, byte_off);
            try a.add_rr64(.x16, M.R.maps_arg, .x16);
            try a.ldrh_reg_lsl1(.x15, .x16, .x15);
        }
    } else if (std.math.cast(i32, byte_off)) |disp| {
        try a.mov_rm16_zx_sib(.rax, M.R.maps_arg, .rax, 1, disp);
    } else {
        try a.mov_ri64(.rcx, byte_off);
        try a.alu_rr64(.add, .rcx, M.R.maps_arg);
        try a.mov_rm16_zx_sib(.rax, .rcx, .rax, 1, 0);
    }
    assert(a.pos() > at);
}

fn LaneAccs(M: type) type {
    return struct {
        regs: [3]M.Reg,
        count: u8,
        next: u8 = 0,

        fn init(regs: anytype, active: usize, ln: usize, leaf_writes: u32) @This() {
            assert(ln < active);
            assert(active <= 4);
            var out: @This() = .{
                .regs = .{ regs.cand[ln], regs.cand[ln], regs.cand[ln] },
                .count = 1,
            };
            if (comptime !M.caps.is_a64) return out;
            if (leaf_writes < 4) return out;
            if (active <= 3) {
                out.regs[1] = .x14;
                out.regs[2] = .x10;
                out.count = 3;
            } else if (ln >= 2) {
                out.regs[1] = regs.cand[0];
                out.regs[2] = regs.cand[1];
                out.count = 3;
            } else if (ln == 1) {
                out.regs[1] = regs.cand[0];
                out.count = 2;
            }
            return out;
        }

        fn emit_zero_extras(self: *const @This(), a: *M.Asm) Error!void {
            assert(self.count >= 1);
            assert(self.count <= 3);
            if (comptime !M.caps.is_a64) return;
            for (1..self.count) |k| try a.movz(true, self.regs[k], 0, 0);
        }

        fn emit_merge_extras(self: *const @This(), a: *M.Asm) Error!void {
            assert(self.count >= 1);
            assert(self.count <= 3);
            if (comptime !M.caps.is_a64) return;
            for (1..self.count) |k| try a.orr_rr64(self.regs[0], self.regs[0], self.regs[k]);
        }

        fn pick(self: *@This()) M.Reg {
            assert(self.count >= 1);
            assert(self.next < self.count);
            const r = self.regs[self.next];
            self.next = if (self.next + 1 < self.count) self.next + 1 else 0;
            return r;
        }
    };
}

fn sym_map_subset_a64(
    M: type,
    a: *M.Asm,
    regs: anytype,
    sym: *const jrt.JitSym,
    ms: SubsetInstr,
    shift: u16,
    ln: usize,
    accs: *LaneAccs(M),
) Error!void {
    assert(ms.len <= 32);
    assert(ln < 4);
    var handled: [32]bool = @splat(false);
    for (0..ms.len) |b| {
        if (handled[b]) continue;
        const db0: u16 = sym.maps[ms.map_start + b] + shift;
        if ((db0 >> 6) != ln) {
            handled[b] = true;
            continue;
        }
        const sb0: u16 = ms.src_off + shift + @as(u16, @intCast(b));
        const src_ln: usize = sb0 >> 6;
        const sb0_bit: u6 = @truncate(sb0);
        const db0_bit: u6 = @truncate(db0);
        const delta: i8 = @as(i8, db0_bit) - @as(i8, sb0_bit);
        var src_mask: u64 = @as(u64, 1) << sb0_bit;
        var grp: [32]u8 = undefined;
        grp[0] = @intCast(b);
        var cnt: usize = 1;
        for (b + 1..ms.len) |b2| {
            if (handled[b2]) continue;
            const db2: u16 = sym.maps[ms.map_start + b2] + shift;
            if ((db2 >> 6) != ln) continue;
            const sb2: u16 = ms.src_off + shift + @as(u16, @intCast(b2));
            if ((sb2 >> 6) != src_ln) continue;
            const d2: i8 = @as(i8, @as(u6, @truncate(db2))) - @as(i8, @as(u6, @truncate(sb2)));
            if (d2 != delta) continue;
            src_mask |= @as(u64, 1) << @truncate(sb2);
            grp[cnt] = @intCast(b2);
            cnt += 1;
        }
        const use_group = cnt >= 3 or (cnt == 2 and delta == 0 and src_mask <= 0xFFFF);
        if (use_group) {
            for (grp[0..cnt]) |bi| handled[bi] = true;
            try a.mov_ri64(.x15, src_mask);
            try a.and_rr64(.x15, regs.state[src_ln], .x15);
            if (delta > 0) try a.lsl_ri64(.x15, .x15, @intCast(delta));
            if (delta < 0) try a.lsr_ri64(.x15, .x15, @intCast(-delta));
            const dst = accs.pick();
            try a.orr_rr64(dst, dst, .x15);
        } else {
            handled[b] = true;
            try a.ubfx64(.x15, regs.state[src_ln], sb0_bit, 1);
            try a.bfi64(accs.pick(), .x15, db0_bit, 1);
        }
    }
}

fn sym_map_subset_lane(
    M: type,
    a: *M.Asm,
    regs: anytype,
    sym: *const jrt.JitSym,
    ms: SubsetInstr,
    shift: u16,
    ln: usize,
    accs: *LaneAccs(M),
) Error!void {
    assert(ms.len <= 32);
    assert(shift < 256);
    if (comptime M.caps.is_a64) {
        return sym_map_subset_a64(M, a, regs, sym, ms, shift, ln, accs);
    }
    var any = false;
    for (0..ms.len) |b| {
        if (((sym.maps[ms.map_start + b] + shift) >> 6) == ln) {
            any = true;
            break;
        }
    }
    if (!any) return;
    try sym_extract(M, a, regs, .rax, ms.src_off + shift, ms.len);
    for (0..ms.len) |b| {
        const db: u16 = sym.maps[ms.map_start + b] + shift;
        if ((db >> 6) != ln) continue;
        const dst_bit: u6 = @truncate(db);
        try a.mov_rr64(.rcx, .rax);
        if (dst_bit >= b) {
            const mask: u32 = @as(u32, 1) << @intCast(b);
            try a.alu_ri32(.and_op, .rcx, @bitCast(mask));
            if (dst_bit > b) try a.shift_ri64(.shl, .rcx, @intCast(dst_bit - b));
        } else {
            try a.shift_ri64(.shr, .rcx, @intCast(b - dst_bit));
            const mask: u32 = @as(u32, 1) << @intCast(dst_bit);
            try a.alu_ri32(.and_op, .rcx, @bitCast(mask));
        }
        try a.alu_rr64(.or_op, regs.cand[ln], .rcx);
    }
}

fn sym_init_cand_lane(
    M: type,
    a: *M.Asm,
    regs: anytype,
    ln: usize,
    m: u64,
) Error!void {
    assert(ln < 4);
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        if (m == 0) {
            try a.movz(true, regs.cand[ln], 0, 0);
        } else if (m == std.math.maxInt(u64)) {
            try a.mov_rr64(regs.cand[ln], regs.state[ln]);
        } else {
            try a.mov_ri64(.x16, m);
            try a.and_rr64(regs.cand[ln], regs.state[ln], .x16);
        }
    } else if (m == 0) {
        try a.alu_rr32(.xor_op, regs.cand[ln], regs.cand[ln]);
    } else if (m == std.math.maxInt(u64)) {
        try sym_load_state_x64(M, a, regs, regs.cand[ln], ln);
    } else {
        try sym_load_state_x64(M, a, regs, regs.cand[ln], ln);
        const sm: i64 = @bitCast(m);
        if (std.math.cast(i32, sm)) |imm| {
            try a.alu_ri64(.and_op, regs.cand[ln], imm);
        } else {
            try a.mov_ri64(.rax, m);
            try a.alu_rr64(.and_op, regs.cand[ln], .rax);
        }
    }
    assert(a.pos() > at);
}

fn emit_sym_leaf_lane(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    instr: jrt.SymInstr,
    shift: u16,
    ln: usize,
    accs: *LaneAccs(C.mac),
    lut_cache: *?u64,
) Error!void {
    const M = C.mac;
    assert(shift < 256);
    assert(ln < 4);
    switch (instr) {
        .copy_field => |cf| {
            const dst_off = cf.dst_off + shift;
            if ((plan.range_lane_mask(dst_off, cf.width) & (@as(u4, 1) << @intCast(ln))) == 0) {
                return;
            }
            try sym_extract(M, &self.a, regs, M.R.sym_val, cf.src_off + shift, cf.width);
            const dst = if (cf.width == 64) regs.cand[ln] else accs.pick();
            try sym_insert_lane(M, &self.a, dst, ln, dst_off, cf.width, M.R.sym_val, lut_cache);
        },
        .map_enum => |me| {
            const dst_off = me.dst_off + shift;
            if ((plan.range_lane_mask(dst_off, me.width) & (@as(u4, 1) << @intCast(ln))) == 0) {
                return;
            }
            try sym_extract(M, &self.a, regs, M.R.sym_val, me.src_off + shift, me.width);
            try sym_map_enum(M, &self.a, sym, me, lut_cache);
            const dst = if (me.width == 64) regs.cand[ln] else accs.pick();
            try sym_insert_lane(M, &self.a, dst, ln, dst_off, me.width, M.R.sym_val, lut_cache);
        },
        .map_subset => |ms| {
            try sym_map_subset_lane(M, &self.a, regs, sym, ms, shift, ln, accs);
        },
        .map_wide_subset, .map_seq => unreachable,
    }
}

fn emit_seq_idx_exit(M: type, a: *M.Asm, idx: usize) Error!u32 {
    assert(idx < 16);
    const at = a.pos();
    const p = if (idx == 0) blk: {
        if (comptime M.caps.is_a64) {
            break :blk try a.cbz_placeholder(true, M.R.sym_len);
        }
        try M.test64(a, M.R.sym_len);
        break :blk try M.jcc_fwd(a, .eq);
    } else blk: {
        try M.cmp_u64_imm(a, M.R.sym_len, idx);
        break :blk try M.jcc_fwd(a, .ls);
    };
    assert(a.pos() > at);
    return p;
}

fn emit_sym_seq_lane(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    sq: SeqInstr,
    ln: usize,
    accs: *LaneAccs(C.mac),
    lut_cache: *?u64,
) Error!void {
    const M = C.mac;
    assert(sq.capacity <= 16);
    assert(ln < 4);
    const bit: u4 = @as(u4, 1) << @intCast(ln);
    if ((plan.seq_dst_lanes(sym, sq) & bit) == 0) return;
    try sym_extract(M, &self.a, regs, M.R.sym_len, sq.src_len_off, sq.len_width);
    if ((plan.range_lane_mask(sq.dst_len_off, sq.len_width) & bit) != 0) {
        const dst = if (sq.len_width == 64) regs.cand[ln] else accs.pick();
        try sym_insert_lane(
            M,
            &self.a,
            dst,
            ln,
            sq.dst_len_off,
            sq.len_width,
            M.R.sym_len,
            lut_cache,
        );
    }
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    var exits: [16]u32 = undefined;
    var n_exits: usize = 0;
    lut_cache.* = null;
    for (0..sq.capacity) |idx| {
        const sh: u16 = @intCast(idx * @as(usize, sq.stride));
        var hit = false;
        for (body) |bi| if ((plan.leaf_dst_lanes(sym, bi, sh) & bit) != 0) {
            hit = true;
            break;
        };
        if (!hit) continue;
        exits[n_exits] = try emit_seq_idx_exit(M, &self.a, idx);
        n_exits += 1;
        for (body) |bi| try emit_sym_leaf_lane(C, self, regs, sym, bi, sh, ln, accs, lut_cache);
    }
    const done = self.a.pos();
    for (exits[0..n_exits]) |ex| M.patch_cond(&self.a, ex, done);
    lut_cache.* = null;
}

fn emit_sym_domain_checks(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(sym.perm_count >= 1);
    assert(sym.perm_count <= jrt.max_sym_perms);
    var enum_chks: std.ArrayList(plan.EnumCheck) = .empty;
    defer enum_chks.deinit(self.gpa);
    var len_chks: std.ArrayList(plan.SeqLenCheck) = .empty;
    defer len_chks.deinit(self.gpa);
    var body_chks: std.ArrayList(plan.SeqBodyCheck) = .empty;
    defer body_chks.deinit(self.gpa);
    for (0..sym.perm_count) |p| {
        const r = sym.perm_ranges[p];
        for (sym.instrs[r.start..][0..r.len]) |instr| switch (instr) {
            .map_enum => |me| try plan.add_enum_check(self.gpa, &enum_chks, me),
            .map_seq => |sq| try plan.add_seq_checks(self.gpa, sym, sq, &len_chks, &body_chks),
            else => {},
        };
    }
    for (enum_chks.items) |chk| {
        try sym_extract(M, &self.a, regs, M.R.sym_val, chk.src_off, chk.width);
        try M.cmp_u64_imm(&self.a, M.R.sym_val, chk.domain_len);
        try bails.append(self.gpa, try M.jcc_fwd(&self.a, .hs));
    }
    for (len_chks.items) |chk| {
        try sym_extract(M, &self.a, regs, M.R.sym_len, chk.src_len_off, chk.len_width);
        try M.cmp_u64_imm(&self.a, M.R.sym_len, chk.capacity);
        try bails.append(self.gpa, try M.jcc_fwd(&self.a, .hi));
    }
    for (body_chks.items) |chk| {
        try sym_extract(M, &self.a, regs, M.R.sym_len, chk.src_len_off, chk.len_width);
        var exits: [16]u32 = undefined;
        var n_exits: usize = 0;
        for (0..chk.capacity) |idx| {
            exits[n_exits] = try emit_seq_idx_exit(M, &self.a, idx);
            n_exits += 1;
            const off: u16 = chk.src_off + @as(u16, @intCast(idx * @as(usize, chk.stride)));
            try sym_extract(M, &self.a, regs, M.R.sym_val, off, chk.width);
            try M.cmp_u64_imm(&self.a, M.R.sym_val, chk.domain_len);
            try bails.append(self.gpa, try M.jcc_fwd(&self.a, .hs));
        }
        const done = self.a.pos();
        for (exits[0..n_exits]) |ex| M.patch_cond(&self.a, ex, done);
    }
}

fn sym_or_inv_lane(M: type, a: *M.Asm, regs: anytype, ln: usize, m: u64) Error!void {
    assert(ln < 4);
    if (m == 0) return;
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        try a.mov_ri64(.x16, m);
        try a.and_rr64(.x15, regs.state[ln], .x16);
        try a.orr_rr64(regs.cand[ln], regs.cand[ln], .x15);
    } else {
        try sym_load_state_x64(M, a, regs, .rax, ln);
        const sm: i64 = @bitCast(m);
        if (std.math.cast(i32, sm)) |imm| {
            try a.alu_ri64(.and_op, .rax, imm);
        } else {
            try a.mov_ri64(.rcx, m);
            try a.alu_rr64(.and_op, .rax, .rcx);
        }
        try a.alu_rr64(.or_op, regs.cand[ln], .rax);
    }
    assert(a.pos() > at);
}

/// Branchless higher-lane guard + single `b.hi` reject: forces `lhs = rhs` whenever any higher
/// lane already won (`cand[hi] < best[hi]`), eliminating mispredicting `b.lo` branches.
fn emit_lane_reject(
    M: type,
    a: *M.Asm,
    regs: anytype,
    active: usize,
    ln: usize,
    split: u6,
) Error!u32 {
    assert(ln < active);
    assert(active <= 4);
    const s0: M.Reg = if (comptime M.caps.is_a64) .x15 else .rax;
    const s1: M.Reg = if (comptime M.caps.is_a64) .x16 else .rcx;
    var lhs: M.Reg = regs.cand[ln];
    var rhs: M.Reg = regs.best[ln];
    if (split > 0) {
        if (comptime M.caps.is_a64) {
            try a.lsr_ri64(s0, regs.cand[ln], split);
            try a.lsr_ri64(s1, regs.best[ln], split);
        } else {
            try a.mov_rr64(s0, regs.cand[ln]);
            try a.shift_ri64(.shr, s0, split);
            try a.mov_rr64(s1, regs.best[ln]);
            try a.shift_ri64(.shr, s1, split);
        }
        lhs = s0;
        rhs = s1;
    } else if (ln + 1 < active) {
        try M.mov64(a, s0, regs.cand[ln]);
        lhs = s0;
    }
    var hi: usize = active;
    while (hi > ln + 1) {
        hi -= 1;
        try M.cmp64(a, regs.cand[hi], regs.best[hi]);
        try M.cmov64(a, lhs, rhs, lhs, .lo);
    }
    try M.cmp64(a, lhs, rhs);
    return M.jcc_fwd(a, .hi);
}

/// Branchless final min-update: since every higher lane already rejected strict `>`, `cand < best`
/// iff at least one lane `0..active-1` has `cand[i] < best[i]`.
fn emit_final_min_update(M: type, a: *M.Asm, regs: anytype, active: usize) Error!void {
    assert(active >= 2);
    assert(active <= 4);
    const s0: M.Reg = if (comptime M.caps.is_a64) .x15 else .rax;
    const s1: M.Reg = if (comptime M.caps.is_a64) .x16 else .rcx;
    if (comptime M.caps.is_a64) {
        try a.movz(true, s0, 0, 0);
        try a.movz(true, s1, 1, 0);
    } else {
        try a.alu_rr32(.xor_op, s0, s0);
        try M.movi32(a, s1, 1);
    }
    for (0..active) |i| {
        try M.cmp64(a, regs.cand[i], regs.best[i]);
        try M.cmov64(a, s0, s1, s0, .lo);
    }
    try M.cmp_u64_imm(a, s0, 0);
    for (0..active) |i| {
        try M.cmov64(a, regs.best[i], regs.cand[i], regs.best[i], .ne);
    }
}

fn emit_sym_perm_lane_phase(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    slice: []const jrt.SymInstr,
    active: usize,
    ln: usize,
    split: u8,
    high_phase: bool,
) Error!void {
    const M = C.mac;
    assert(ln < active);
    assert(split < 64);
    var writes: u32 = 0;
    for (slice) |instr| {
        if (instr == .map_seq) {
            if (!high_phase and
                (plan.seq_dst_lanes(sym, instr.map_seq) & (@as(u4, 1) << @intCast(ln))) != 0)
            {
                writes += 4;
            }
        } else {
            const b = plan.leaf_lane_bounds(sym, instr, 0, ln);
            if (b.hi > 0 and (b.lo >= split) == high_phase) writes += 1;
        }
    }
    var accs = LaneAccs(M).init(regs, active, ln, writes);
    try accs.emit_zero_extras(&self.a);
    var lut_cache: ?u64 = null;
    for (slice) |instr| {
        if (instr == .map_seq) {
            if (!high_phase) {
                try emit_sym_seq_lane(C, self, regs, sym, instr.map_seq, ln, &accs, &lut_cache);
            }
        } else {
            const b = plan.leaf_lane_bounds(sym, instr, 0, ln);
            if (b.hi > 0 and (b.lo >= split) == high_phase) {
                try emit_sym_leaf_lane(C, self, regs, sym, instr, 0, ln, &accs, &lut_cache);
            }
        }
    }
    try accs.emit_merge_extras(&self.a);
}

fn emit_sym_perm_lane(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    p: usize,
    active: usize,
    ln: usize,
    rejects: *[8]u32,
    n_rejects: *usize,
) Error!void {
    const M = C.mac;
    assert(ln < active);
    assert(p < sym.perm_count);
    const r = sym.perm_ranges[p];
    const slice = sym.instrs[r.start..][0..r.len];
    const split = plan.compute_lane_seq_split(sym, slice, ln);
    if (split > 0) {
        const lo_mask: u64 = (@as(u64, 1) << @intCast(split)) - 1;
        const inv = sym.perm_inv[p][ln];
        try sym_init_cand_lane(M, &self.a, regs, ln, inv & ~lo_mask);
        try emit_sym_perm_lane_phase(C, self, regs, sym, slice, active, ln, split, true);
        rejects[n_rejects.*] = try emit_lane_reject(M, &self.a, regs, active, ln, @intCast(split));
        n_rejects.* += 1;
        try sym_or_inv_lane(M, &self.a, regs, ln, inv & lo_mask);
        try emit_sym_perm_lane_phase(C, self, regs, sym, slice, active, ln, split, false);
        return;
    }
    try sym_init_cand_lane(M, &self.a, regs, ln, sym.perm_inv[p][ln]);
    var accs = LaneAccs(M).init(regs, active, ln, plan.count_lane_writes(sym, slice, ln));
    try accs.emit_zero_extras(&self.a);
    var lut_cache: ?u64 = null;
    for (slice) |instr| {
        if (instr == .map_seq) {
            try emit_sym_seq_lane(C, self, regs, sym, instr.map_seq, ln, &accs, &lut_cache);
        } else {
            try emit_sym_leaf_lane(C, self, regs, sym, instr, 0, ln, &accs, &lut_cache);
        }
    }
    try accs.emit_merge_extras(&self.a);
}

fn emit_sym_perm(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    p: usize,
    active: usize,
) Error!void {
    const M = C.mac;
    assert(active >= 1);
    assert(active <= 4);
    assert(p < sym.perm_count);
    var rejects: [8]u32 = undefined;
    var n_rejects: usize = 0;
    if (active == 1) {
        try emit_sym_perm_lane(C, self, regs, sym, p, 1, 0, &rejects, &n_rejects);
        try M.cmp64(&self.a, regs.cand[0], regs.best[0]);
        try M.cmov64(&self.a, regs.best[0], regs.cand[0], regs.best[0], .lo);
        const end_pos = self.a.pos();
        for (rejects[0..n_rejects]) |rp| M.patch_cond(&self.a, rp, end_pos);
        return;
    }
    var ln: usize = active;
    while (ln > 0) {
        ln -= 1;
        try emit_sym_perm_lane(C, self, regs, sym, p, active, ln, &rejects, &n_rejects);
        if (ln > 0) {
            rejects[n_rejects] = try emit_lane_reject(M, &self.a, regs, active, ln, 0);
            n_rejects += 1;
        }
    }
    try emit_final_min_update(M, &self.a, regs, active);
    const next_pos = self.a.pos();
    for (rejects[0..n_rejects]) |rp| M.patch_cond(&self.a, rp, next_pos);
}

/// Emits a native `SymCanonFn(state, out, maps) -> u32` for `L <= 4`; null declines to interp.
pub fn compile_sym_canon(self: anytype, sym: *const jrt.JitSym) Error!?u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    if (self.lanes > 4) return null;
    const active: usize = @min(
        @as(usize, self.lanes),
        @max(@as(usize, 1), (self.prog.total_bits + 63) / 64),
    );
    if (!common.sym_plan_jittable(sym, active)) return null;

    const regs = C.sym_regs_for(active);
    const start = self.a.pos();
    try self.emit_sym_prologue(regs, active);
    var bails: std.ArrayList(u32) = .empty;
    defer bails.deinit(self.gpa);
    if (!(self.prog.symmetry != null and self.prog.trusted_domains)) {
        try emit_sym_domain_checks(C, self, regs, sym, &bails);
    }
    for (0..sym.perm_count) |p| {
        try emit_sym_perm(C, self, regs, sym, p, active);
    }
    try self.emit_sym_epilogue_ok(regs, active);
    if (bails.items.len > 0) {
        const bpos = self.a.pos();
        for (bails.items) |bp| M.patch_cond(&self.a, bp, bpos);
        try self.emit_sym_epilogue_bail(regs);
    }
    assert(self.a.pos() > start);
    return start;
}
