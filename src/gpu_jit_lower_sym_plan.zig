//! Analysis and prologue-check planning helpers for `gpu_jit_lower_sym.zig`.

const std = @import("std");
const assert = std.debug.assert;
const jrt = @import("gpu_jit_rt.zig");

pub const SeqInstr = @FieldType(jrt.SymInstr, "map_seq");
pub const EnumInstr = @FieldType(jrt.SymInstr, "map_enum");
pub const SubsetInstr = @FieldType(jrt.SymInstr, "map_subset");

pub const EnumCheck = struct { src_off: u16, width: u8, domain_len: u16 };
pub const SeqLenCheck = struct { src_len_off: u16, len_width: u8, capacity: u16 };
pub const SeqBodyCheck = struct {
    src_len_off: u16,
    len_width: u8,
    capacity: u16,
    stride: u16,
    src_off: u16,
    width: u8,
    domain_len: u16,
};
pub const LaneBounds = struct { lo: u8, hi: u8 };

pub fn enum_is_full(width: u8, domain_len: u16) bool {
    assert(width >= 1);
    assert(domain_len >= 1);
    return width < 16 and @as(u32, domain_len) == (@as(u32, 1) << @intCast(width));
}

pub fn seq_len_is_full(len_width: u8, capacity: u16) bool {
    assert(len_width <= 64);
    assert(capacity <= 16);
    return len_width < 16 and (@as(u32, capacity) + 1) == (@as(u32, 1) << @intCast(len_width));
}

pub fn range_lane_mask(off: u16, width: u8) u4 {
    assert(width >= 1);
    assert(@as(u32, off) + width <= 256);
    const lo_ln: u2 = @intCast(off >> 6);
    const hi_ln: u2 = @intCast((@as(u32, off) + width - 1) >> 6);
    var m: u4 = @as(u4, 1) << lo_ln;
    if (hi_ln != lo_ln) m |= @as(u4, 1) << hi_ln;
    return m;
}

pub fn leaf_dst_lanes(sym: *const jrt.JitSym, instr: jrt.SymInstr, shift: u16) u4 {
    assert(shift < 256);
    assert(sym.perm_count >= 1);
    return switch (instr) {
        .copy_field => |cf| range_lane_mask(cf.dst_off + shift, cf.width),
        .map_enum => |me| range_lane_mask(me.dst_off + shift, me.width),
        .map_subset => |ms| blk: {
            var m: u4 = 0;
            for (0..ms.len) |b| {
                const db: u16 = sym.maps[ms.map_start + b] + shift;
                m |= @as(u4, 1) << @intCast(db >> 6);
            }
            break :blk m;
        },
        .map_wide_subset, .map_seq => unreachable,
    };
}

pub fn seq_dst_lanes(sym: *const jrt.JitSym, sq: SeqInstr) u4 {
    assert(sq.capacity <= 16);
    assert(sq.body_start + sq.body_len <= sym.seq_body.len);
    if (sq.len_width == 0) return 0;
    var m: u4 = range_lane_mask(sq.dst_len_off, sq.len_width);
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    for (0..sq.capacity) |idx| {
        const sh: u16 = @intCast(idx * @as(usize, sq.stride));
        for (body) |bi| m |= leaf_dst_lanes(sym, bi, sh);
    }
    return m;
}

pub fn pack_enum_lut(sym: *const jrt.JitSym, me: EnumInstr, stride_bits: u8) u64 {
    assert(stride_bits == 2 or stride_bits == 4);
    assert(me.domain_len <= 16);
    var lut: u64 = 0;
    const elem_mask: u64 = (@as(u64, 1) << @intCast(me.width)) - 1;
    for (0..me.domain_len) |i| {
        const mapped: u64 = sym.maps[me.table_start + i];
        assert((mapped & ~elem_mask) == 0);
        lut |= mapped << @intCast(i * stride_bits);
    }
    return lut;
}

pub fn count_lane_writes(sym: *const jrt.JitSym, instrs: []const jrt.SymInstr, ln: usize) u32 {
    assert(ln < 4);
    assert(sym.perm_count >= 1);
    const bit: u4 = @as(u4, 1) << @intCast(ln);
    var n: u32 = 0;
    for (instrs) |instr| switch (instr) {
        .copy_field => |cf| if ((range_lane_mask(cf.dst_off, cf.width) & bit) != 0) {
            n += 1;
        },
        .map_enum => |me| if ((range_lane_mask(me.dst_off, me.width) & bit) != 0) {
            n += 1;
        },
        .map_subset => |ms| for (0..ms.len) |b| {
            if ((sym.maps[ms.map_start + b] >> 6) == ln) n += 1;
        },
        .map_seq => |sq| if ((seq_dst_lanes(sym, sq) & bit) != 0) {
            n += 4;
        },
        .map_wide_subset => unreachable,
    };
    return n;
}

pub fn range_lane_bounds(off: u16, width: u8, ln: usize) LaneBounds {
    assert(width >= 1);
    assert(ln < 4);
    const lane_lo: u32 = @as(u32, @intCast(ln)) * 64;
    const lane_hi: u32 = lane_lo + 64;
    const start: u32 = @max(@as(u32, off), lane_lo);
    const end: u32 = @min(@as(u32, off) + width, lane_hi);
    if (start >= end) return .{ .lo = 64, .hi = 0 };
    return .{ .lo = @intCast(start - lane_lo), .hi = @intCast(end - lane_lo) };
}

pub fn leaf_lane_bounds(
    sym: *const jrt.JitSym,
    instr: jrt.SymInstr,
    shift: u16,
    ln: usize,
) LaneBounds {
    assert(shift < 256);
    assert(ln < 4);
    return switch (instr) {
        .copy_field => |cf| range_lane_bounds(cf.dst_off + shift, cf.width, ln),
        .map_enum => |me| range_lane_bounds(me.dst_off + shift, me.width, ln),
        .map_subset => |ms| blk: {
            var lo: u8 = 64;
            var hi: u8 = 0;
            for (0..ms.len) |b| {
                const db: u16 = sym.maps[ms.map_start + b] + shift;
                if ((db >> 6) != ln) continue;
                const bit: u8 = @intCast(db & 63);
                lo = @min(lo, bit);
                hi = @max(hi, bit + 1);
            }
            break :blk .{ .lo = lo, .hi = hi };
        },
        .map_wide_subset, .map_seq => unreachable,
    };
}

pub fn seq_lane_max_end(sym: *const jrt.JitSym, sq: SeqInstr, ln: usize) u8 {
    assert(sq.capacity <= 16);
    assert(ln < 4);
    if (sq.len_width == 0) return 0;
    var hi: u8 = range_lane_bounds(sq.dst_len_off, sq.len_width, ln).hi;
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    for (0..sq.capacity) |idx| {
        const sh: u16 = @intCast(idx * @as(usize, sq.stride));
        for (body) |bi| hi = @max(hi, leaf_lane_bounds(sym, bi, sh, ln).hi);
    }
    return hi;
}

/// Returns a bit split `1..63` inside `ln` above every `.map_seq` write when at least one
/// non-seq leaf writes exclusively in `[split..64)`, enabling mid-lane reject before sequences.
pub fn compute_lane_seq_split(sym: *const jrt.JitSym, slice: []const jrt.SymInstr, ln: usize) u8 {
    assert(ln < 4);
    assert(sym.perm_count >= 1);
    var split: u8 = 0;
    for (slice) |instr| {
        if (instr == .map_seq) split = @max(split, seq_lane_max_end(sym, instr.map_seq, ln));
    }
    if (split == 0 or split >= 64) return 0;
    var changed = true;
    while (changed) {
        changed = false;
        for (slice) |instr| {
            if (instr == .map_seq) continue;
            const b = leaf_lane_bounds(sym, instr, 0, ln);
            if (b.hi > 0 and b.lo < split and b.hi > split) {
                split = b.hi;
                changed = true;
            }
        }
    }
    if (split >= 64) return 0;
    for (slice) |instr| {
        if (instr == .map_seq) continue;
        const b = leaf_lane_bounds(sym, instr, 0, ln);
        if (b.hi > 0 and b.lo >= split) return split;
    }
    return 0;
}

pub fn add_enum_check(
    gpa: std.mem.Allocator,
    checks: *std.ArrayList(EnumCheck),
    me: EnumInstr,
) std.mem.Allocator.Error!void {
    assert(me.width >= 1);
    assert(me.domain_len >= 1);
    if (enum_is_full(me.width, me.domain_len)) return;
    for (checks.items) |*c| {
        if (c.src_off == me.src_off and c.width == me.width) {
            c.domain_len = @min(c.domain_len, me.domain_len);
            return;
        }
    }
    try checks.append(gpa, .{
        .src_off = me.src_off,
        .width = me.width,
        .domain_len = me.domain_len,
    });
}

pub fn add_seq_checks(
    gpa: std.mem.Allocator,
    sym: *const jrt.JitSym,
    sq: SeqInstr,
    len_chks: *std.ArrayList(SeqLenCheck),
    body_chks: *std.ArrayList(SeqBodyCheck),
) std.mem.Allocator.Error!void {
    assert(sq.capacity <= 16);
    if (sq.len_width == 0) return;
    if (!seq_len_is_full(sq.len_width, sq.capacity)) {
        var found = false;
        for (len_chks.items) |*c| {
            if (c.src_len_off == sq.src_len_off and c.len_width == sq.len_width) {
                c.capacity = @min(c.capacity, sq.capacity);
                found = true;
                break;
            }
        }
        if (!found) {
            try len_chks.append(gpa, .{
                .src_len_off = sq.src_len_off,
                .len_width = sq.len_width,
                .capacity = sq.capacity,
            });
        }
    }
    for (sym.seq_body[sq.body_start..][0..sq.body_len]) |bi| {
        if (bi != .map_enum) continue;
        const me = bi.map_enum;
        if (enum_is_full(me.width, me.domain_len)) continue;
        var found = false;
        for (body_chks.items) |*c| {
            if (c.src_len_off == sq.src_len_off and c.stride == sq.stride and
                c.src_off == me.src_off and c.width == me.width)
            {
                c.domain_len = @min(c.domain_len, me.domain_len);
                c.capacity = @min(c.capacity, sq.capacity);
                found = true;
                break;
            }
        }
        if (!found) {
            try body_chks.append(gpa, .{
                .src_len_off = sq.src_len_off,
                .len_width = sq.len_width,
                .capacity = sq.capacity,
                .stride = sq.stride,
                .src_off = me.src_off,
                .width = me.width,
                .domain_len = me.domain_len,
            });
        }
    }
}
