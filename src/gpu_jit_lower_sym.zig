//! Symmetry canonicalizer lowering shared by `gpu_jit_a64` and `gpu_jit_x64`.
//! Preserves exact register assignments (`sym_fixed_regs` on a64, `SymRegs.for_active` on x64).

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const ir = @import("bitpack_ir.zig");
const jrt = @import("gpu_jit_rt.zig");

const Error = common.Error;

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

fn sym_insert(
    M: type,
    a: *M.Asm,
    regs: anytype,
    off: u16,
    width: u8,
    val: M.Reg,
) Error!void {
    assert(width >= 1);
    assert(width <= 64);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        assert(val != .x16);
        assert(@as(u32, off) + width <= 256);
        if (@as(u32, sh) + width <= 64) {
            if (width == 64) try a.mov_rr64(regs.cand[ln], val) else {
                try a.bfi64(regs.cand[ln], val, sh, @intCast(width));
            }
        } else {
            const lo_w: u7 = @intCast(64 - @as(u32, sh));
            const hi_w: u7 = @intCast(@as(u32, width) - lo_w);
            try a.bfi64(regs.cand[ln], val, sh, lo_w);
            try a.lsr_ri64(.x16, val, @intCast(lo_w));
            try a.bfi64(regs.cand[ln + 1], .x16, 0, hi_w);
        }
    } else {
        assert(val != .rcx);
        assert(@as(u32, off) + width <= regs.active * 64);
        if (@as(u32, sh) + width <= 64) {
            if (width == 64) {
                try a.mov_rr64(regs.cand[ln], val);
            } else if (sh == 0) {
                try a.alu_rr64(.or_op, regs.cand[ln], val);
            } else {
                try a.mov_rr64(.rcx, val);
                try a.shift_ri64(.shl, .rcx, sh);
                try a.alu_rr64(.or_op, regs.cand[ln], .rcx);
            }
        } else {
            const lo_bits: u6 = @intCast(64 - @as(u32, sh));
            try a.mov_rr64(.rcx, val);
            try a.shift_ri64(.shl, .rcx, sh);
            try a.alu_rr64(.or_op, regs.cand[ln], .rcx);
            try a.mov_rr64(.rcx, val);
            try a.shift_ri64(.shr, .rcx, lo_bits);
            try a.alu_rr64(.or_op, regs.cand[ln + 1], .rcx);
        }
    }
    assert(a.pos() > at);
}

fn sym_map_enum(M: type, a: *M.Asm, byte_off: u64, idx: M.Reg) Error!void {
    assert(idx == M.R.sym_val);
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        if (byte_off == 0) {
            try a.ldrh_reg_lsl1(.x15, M.R.maps_arg, .x15);
        } else if (byte_off <= 4095) {
            try a.add_ri64(.x16, M.R.maps_arg, @intCast(byte_off));
            try a.ldrh_reg_lsl1(.x15, .x16, .x15);
        } else {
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

fn sym_map_subset(
    M: type,
    a: *M.Asm,
    regs: anytype,
    sym: *const jrt.JitSym,
    ms: anytype,
    shift: u16,
) Error!void {
    assert(ms.len <= 32);
    assert(shift < 256);
    const at = a.pos();
    if (comptime M.caps.is_a64) {
        for (0..ms.len) |b| {
            const sb: u16 = ms.src_off + shift + @as(u16, @intCast(b));
            const db: u16 = sym.maps[ms.map_start + b] + shift;
            try a.ubfx64(.x15, regs.state[sb >> 6], @truncate(sb), 1);
            try a.bfi64(regs.cand[db >> 6], .x15, @truncate(db), 1);
        }
    } else {
        try sym_extract(M, a, regs, .rax, ms.src_off + shift, ms.len);
        for (0..ms.len) |b| {
            const db: u16 = sym.maps[ms.map_start + b] + shift;
            const dst_ln: usize = db >> 6;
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
            try a.alu_rr64(.or_op, regs.cand[dst_ln], .rcx);
        }
    }
    assert(a.pos() > at or ms.len == 0);
}

fn sym_init_cand(
    M: type,
    a: *M.Asm,
    regs: anytype,
    active: usize,
    inv: *const [8]u64,
) Error!void {
    assert(active >= 1);
    assert(active <= 4);
    const at = a.pos();
    for (0..active) |i| {
        const m = inv[i];
        if (comptime M.caps.is_a64) {
            if (m == 0) {
                try a.movz(true, regs.cand[i], 0, 0);
            } else if (m == std.math.maxInt(u64)) {
                try a.mov_rr64(regs.cand[i], regs.state[i]);
            } else {
                try a.mov_ri64(.x16, m);
                try a.and_rr64(regs.cand[i], regs.state[i], .x16);
            }
        } else if (m == 0) {
            try a.alu_rr32(.xor_op, regs.cand[i], regs.cand[i]);
        } else if (m == std.math.maxInt(u64)) {
            try sym_load_state_x64(M, a, regs, regs.cand[i], i);
        } else {
            try sym_load_state_x64(M, a, regs, regs.cand[i], i);
            const sm: i64 = @bitCast(m);
            if (std.math.cast(i32, sm)) |imm| {
                try a.alu_ri64(.and_op, regs.cand[i], imm);
            } else {
                try a.mov_ri64(.rax, m);
                try a.alu_rr64(.and_op, regs.cand[i], .rax);
            }
        }
    }
    assert(a.pos() > at);
}

fn emit_sym_leaf(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    instr: jrt.SymInstr,
    shift: u16,
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(shift < 256);
    const at = self.a.pos();
    switch (instr) {
        .copy_field => |cf| {
            try sym_extract(M, &self.a, regs, M.R.sym_val, cf.src_off + shift, cf.width);
            try sym_insert(M, &self.a, regs, cf.dst_off + shift, cf.width, M.R.sym_val);
        },
        .map_enum => |me| {
            try sym_extract(M, &self.a, regs, M.R.sym_val, me.src_off + shift, me.width);
            const full = me.width < 16 and
                @as(u32, me.domain_len) == (@as(u32, 1) << @intCast(me.width));
            if (!full) {
                try M.cmp_u64_imm(&self.a, M.R.sym_val, me.domain_len);
                try bails.append(self.gpa, try M.jcc_fwd(&self.a, .hs));
            }
            const byte_off: u64 = @as(u64, me.table_start) * 2;
            try sym_map_enum(M, &self.a, byte_off, M.R.sym_val);
            try sym_insert(M, &self.a, regs, me.dst_off + shift, me.width, M.R.sym_val);
        },
        .map_subset => |ms| try sym_map_subset(M, &self.a, regs, sym, ms, shift),
        .map_wide_subset, .map_seq => unreachable,
    }
    assert(self.a.pos() > at);
}

fn emit_sym_seq(
    C: type,
    self: *C,
    regs: anytype,
    sym: *const jrt.JitSym,
    sq: @FieldType(jrt.SymInstr, "map_seq"),
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(sq.capacity <= 16);
    if (sq.len_width == 0) return;
    try sym_extract(M, &self.a, regs, M.R.sym_len, sq.src_len_off, sq.len_width);
    const full_len = sq.len_width < 16 and
        (@as(u32, sq.capacity) + 1) == (@as(u32, 1) << @intCast(sq.len_width));
    if (!full_len) {
        try M.cmp_u64_imm(&self.a, M.R.sym_len, sq.capacity);
        try bails.append(self.gpa, try M.jcc_fwd(&self.a, .hi));
    }
    try sym_insert(M, &self.a, regs, sq.dst_len_off, sq.len_width, M.R.sym_len);
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    var exits: [16]u32 = undefined;
    var n_exits: usize = 0;
    for (0..sq.capacity) |idx| {
        if (idx == 0) {
            if (comptime M.caps.is_a64) {
                exits[n_exits] = try self.a.cbz_placeholder(true, M.R.sym_len);
            } else {
                try M.test64(&self.a, M.R.sym_len);
                exits[n_exits] = try M.jcc_fwd(&self.a, .eq);
            }
        } else {
            try M.cmp_u64_imm(&self.a, M.R.sym_len, idx);
            exits[n_exits] = try M.jcc_fwd(&self.a, .ls);
        }
        n_exits += 1;
        const sh: u16 = @intCast(idx * @as(usize, sq.stride));
        for (body) |bi| try emit_sym_leaf(C, self, regs, sym, bi, sh, bails);
    }
    const done = self.a.pos();
    for (exits[0..n_exits]) |ex| M.patch_cond(&self.a, ex, done);
    assert(n_exits == sq.capacity);
}

fn emit_sym_min_update(C: type, self: *C, regs: anytype, active: usize) Error!void {
    const M = C.mac;
    assert(active >= 1);
    assert(active <= 4);
    const at = self.a.pos();
    if (active == 1) {
        try M.cmp64(&self.a, regs.cand[0], regs.best[0]);
        try M.cmov64(&self.a, regs.best[0], regs.cand[0], regs.best[0], .lo);
        assert(self.a.pos() > at);
        return;
    }
    var takes: [4]u32 = undefined;
    var n_takes: usize = 0;
    var skips: [4]u32 = undefined;
    var n_skips: usize = 0;
    var ln: usize = active;
    while (ln > 1) {
        ln -= 1;
        try M.cmp64(&self.a, regs.cand[ln], regs.best[ln]);
        takes[n_takes] = try M.jcc_fwd(&self.a, .lo);
        n_takes += 1;
        skips[n_skips] = try M.jcc_fwd(&self.a, .hi);
        n_skips += 1;
    }
    try M.cmp64(&self.a, regs.cand[0], regs.best[0]);
    skips[n_skips] = try M.jcc_fwd(&self.a, .hs);
    n_skips += 1;
    const take_pos = self.a.pos();
    for (takes[0..n_takes]) |tp| M.patch_cond(&self.a, tp, take_pos);
    for (0..active) |i| try M.mov64(&self.a, regs.best[i], regs.cand[i]);
    const done_pos = self.a.pos();
    for (skips[0..n_skips]) |sp| M.patch_cond(&self.a, sp, done_pos);
    assert(n_skips == active);
    assert(self.a.pos() > at);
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
    for (0..sym.perm_count) |p| {
        try sym_init_cand(M, &self.a, regs, active, &sym.perm_inv[p]);
        const r = sym.perm_ranges[p];
        for (sym.instrs[r.start..][0..r.len]) |instr| {
            if (instr == .map_seq) {
                try emit_sym_seq(C, self, regs, sym, instr.map_seq, &bails);
            } else {
                try emit_sym_leaf(C, self, regs, sym, instr, 0, &bails);
            }
        }
        try emit_sym_min_update(C, self, regs, active);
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
