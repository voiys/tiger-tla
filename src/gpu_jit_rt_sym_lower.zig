//! Lowers `GpuSymmetrySpec` permutations into packed `SymInstr` plans for `JitSym`.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const rt_fields = @import("gpu_jit_rt_fields.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const SymInstr = rt_types.SymInstr;
const set_mask_bits = rt_fields.set_mask_bits;

fn is_identity_map(map: []const u16) bool {
    assert(map.len <= 65536);
    for (map, 0..) |v, i| {
        if (v != i) return false;
    }
    assert(map.len == 0 or map[0] == 0);
    return true;
}

fn is_full_width_enum(width: u8, domain_len: u16) bool {
    assert(width > 0);
    assert(width <= 64);
    assert(domain_len > 0);
    return width < 16 and @as(u32, domain_len) == (@as(u32, 1) << @intCast(width));
}

pub fn lower_gpu_sym_perm(
    gpa: Allocator,
    sym: gpu_ir.GpuSymmetrySpec,
    p: u32,
    perm_inv: *[8]u64,
    instrs: *std.ArrayList(SymInstr),
    seq_body: *std.ArrayList(SymInstr),
    maps: *std.ArrayList(u16),
) error{ OutOfMemory, Unsupported }!void {
    assert(p < sym.perm_count);
    assert(sym.ops.len > 0);
    for (sym.ops) |op| switch (op) {
        .enum_field => |ef| {
            if (ef.field.width == 0 or ef.field.width > 64) return error.Unsupported;
            const base = ef.table_start + p * ef.domain_len;
            const tbl = sym.maps[base..][0..ef.domain_len];
            if (is_full_width_enum(ef.field.width, ef.domain_len) and is_identity_map(tbl)) {
                set_mask_bits(perm_inv, ef.field.offset, ef.field.width);
                continue;
            }
            const mstart: u32 = @intCast(maps.items.len);
            try maps.appendSlice(gpa, tbl);
            try instrs.append(gpa, .{ .map_enum = .{
                .src_off = ef.field.offset,
                .dst_off = ef.field.offset,
                .width = ef.field.width,
                .table_start = mstart,
                .domain_len = ef.domain_len,
            } });
        },
        .subset_field => |sf| {
            if (sf.len == 0 or sf.len > 64) return error.Unsupported;
            const base = sf.map_start + p * sf.len;
            const tbl = sym.maps[base..][0..sf.len];
            if (is_identity_map(tbl)) {
                set_mask_bits(perm_inv, sf.field.offset, sf.len);
                continue;
            }
            const mstart: u32 = @intCast(maps.items.len);
            for (tbl) |db| try maps.append(gpa, sf.field.offset + db);
            try instrs.append(gpa, .{ .map_subset = .{
                .src_off = sf.field.offset,
                .len = sf.len,
                .map_start = mstart,
            } });
        },
        .fcn_permute => |fp| try lower_gpu_sym_fcn(gpa, sym, fp, p, perm_inv, instrs, maps),
        .seq_remap => |sr| try lower_gpu_sym_seq(gpa, sym, sr, p, instrs, seq_body, maps),
    };
}

fn lower_gpu_sym_fcn(
    gpa: Allocator,
    sym: gpu_ir.GpuSymmetrySpec,
    fp: @FieldType(ir.SymOp, "fcn_permute"),
    p: u32,
    perm_inv: *[8]u64,
    instrs: *std.ArrayList(SymInstr),
    maps: *std.ArrayList(u16),
) error{ OutOfMemory, Unsupported }!void {
    assert(p < sym.perm_count);
    if (fp.first.width == 0 or fp.first.width > 64 or fp.count == 0) return error.Unsupported;
    const stride: u32 = fp.first.width;
    const kbase = fp.key_map_start + p * fp.count;
    const ebase = fp.elem_map_start + p * fp.elem_len;
    const etbl = if (fp.elem_len > 0) sym.maps[ebase..][0..fp.elem_len] else &[_]u16{};
    const elem_id = fp.elem_kind == .identity or
        (fp.elem_kind == .subset_val and is_identity_map(etbl)) or
        (fp.elem_kind == .enum_val and
            is_full_width_enum(fp.first.width, fp.elem_len) and is_identity_map(etbl));
    const enum_start: u32 = if (fp.elem_kind == .enum_val) blk: {
        const s: u32 = @intCast(maps.items.len);
        try maps.appendSlice(gpa, etbl);
        break :blk s;
    } else 0;
    for (0..fp.count) |k| {
        const dk = sym.maps[kbase + k];
        if (dk >= fp.count) return error.Unsupported;
        const soff: u16 = @intCast(@as(u32, fp.first.offset) + @as(u32, @intCast(k)) * stride);
        const doff: u16 = @intCast(@as(u32, fp.first.offset) + @as(u32, dk) * stride);
        if (soff == doff and elem_id) {
            set_mask_bits(perm_inv, soff, fp.first.width);
            continue;
        }
        switch (fp.elem_kind) {
            .identity => try instrs.append(gpa, .{ .copy_field = .{
                .src_off = soff,
                .dst_off = doff,
                .width = fp.first.width,
            } }),
            .enum_val => try instrs.append(gpa, .{ .map_enum = .{
                .src_off = soff,
                .dst_off = doff,
                .width = fp.first.width,
                .table_start = enum_start,
                .domain_len = fp.elem_len,
            } }),
            .subset_val => {
                if (fp.elem_len == 0 or fp.elem_len > 64) return error.Unsupported;
                const mstart: u32 = @intCast(maps.items.len);
                for (etbl) |db| try maps.append(gpa, doff + db);
                try instrs.append(gpa, .{ .map_subset = .{
                    .src_off = soff,
                    .len = @intCast(fp.elem_len),
                    .map_start = mstart,
                } });
            },
        }
    }
    assert(fp.count > 0);
}

fn lower_gpu_sym_seq(
    gpa: Allocator,
    sym: gpu_ir.GpuSymmetrySpec,
    sr: @FieldType(ir.SymOp, "seq_remap"),
    p: u32,
    instrs: *std.ArrayList(SymInstr),
    seq_body: *std.ArrayList(SymInstr),
    maps: *std.ArrayList(u16),
) error{ OutOfMemory, Unsupported }!void {
    assert(p < sym.perm_count);
    const seq = sr.seq;
    if (seq.first.width == 0 or seq.first.width > 64) return error.Unsupported;
    const stride: u16 = if (seq.stride == 0) seq.first.width else @intCast(seq.stride);
    const ebase = sr.elem_map_start + p * sr.elem_len;
    const bstart: u32 = @intCast(seq_body.items.len);
    switch (sr.elem_kind) {
        .identity => try seq_body.append(gpa, .{ .copy_field = .{
            .src_off = seq.first.offset,
            .dst_off = seq.first.offset,
            .width = seq.first.width,
        } }),
        .enum_val => {
            const mstart: u32 = @intCast(maps.items.len);
            try maps.appendSlice(gpa, sym.maps[ebase..][0..sr.elem_len]);
            try seq_body.append(gpa, .{ .map_enum = .{
                .src_off = seq.first.offset,
                .dst_off = seq.first.offset,
                .width = seq.first.width,
                .table_start = mstart,
                .domain_len = sr.elem_len,
            } });
        },
        .subset_val => {
            if (sr.elem_len == 0 or sr.elem_len > 64) return error.Unsupported;
            const mstart: u32 = @intCast(maps.items.len);
            for (sym.maps[ebase..][0..sr.elem_len]) |db| {
                try maps.append(gpa, seq.first.offset + db);
            }
            try seq_body.append(gpa, .{ .map_subset = .{
                .src_off = seq.first.offset,
                .len = @intCast(sr.elem_len),
                .map_start = mstart,
            } });
        },
    }
    try instrs.append(gpa, .{ .map_seq = .{
        .src_len_off = seq.len.offset,
        .dst_len_off = seq.len.offset,
        .len_width = seq.len.width,
        .capacity = seq.capacity,
        .stride = stride,
        .body_start = bstart,
        .body_len = 1,
    } });
    assert(seq_body.items.len == bstart + 1);
}
