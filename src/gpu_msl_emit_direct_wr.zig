//! Direct-action write, mask, and function-index emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const GpuOp = gpu_ir.GpuOp;

const Emitter = @import("gpu_msl_emitter.zig").Emitter;

pub fn emit_direct_op_write(self: *Emitter, op: GpuOp, sp: u8, fast: bool) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .assign_field, .patch_field => |f| try self.emit_direct_field_write(
            f,
            sp,
            op == .patch_field,
            fast,
        ),
        .or_bit, .patch_bit_set => |b| {
            if (fast) {
                try self.fmt("    st = set_bit(st, {d}u);", .{b});
                if (op == .or_bit) try self.fmt(" asgn = set_bit(asgn, {d}u);", .{b});
                try self.str("\n");
            } else {
                try self.fmt(
                    "    if (!vm_write_range(st, asgn, {d}u, 1u, 1ULL, {s})) TTLA_VM_BAIL();\n",
                    .{ b, if (op == .patch_bit_set) "true" else "false" },
                );
            }
        },
        .clear_bit, .patch_bit_clear => |b| {
            if (fast) {
                try self.fmt("    st = clear_bit(st, {d}u);", .{b});
                if (op == .clear_bit) try self.fmt(" asgn = set_bit(asgn, {d}u);", .{b});
                try self.str("\n");
            } else {
                try self.fmt(
                    "    if (!vm_write_range(st, asgn, {d}u, 1u, 0ULL, {s})) TTLA_VM_BAIL();\n",
                    .{ b, if (op == .patch_bit_clear) "true" else "false" },
                );
            }
        },
        .patch_bit_set_dyn => try self.fmt(
            "    if (s{d} >= K_TOTAL_BITS ||\n" ++
                "        !vm_write_range(st, asgn, (u32)s{d}, 1u, 1ULL, true))\n" ++
                "        TTLA_VM_BAIL();\n",
            .{ sp - 1, sp - 1 },
        ),
        .unchanged, .copy_unchanged, .write_zero_mask => try self.emit_direct_mask_write(
            op,
            fast,
        ),
        .mark_assigned => |l| try self.fmt("    logical |= (1ULL << {d}u);\n", .{l}),
        else => try self.emit_direct_op_extra(op, sp),
    }
}

pub fn emit_direct_mask_write(self: *Emitter, op: GpuOp, fast: bool) Allocator.Error!void {
    assert(op == .unchanged or op == .copy_unchanged or op == .write_zero_mask);
    assert(self.buf.items.len <= self.buf.capacity);
    const m = switch (op) {
        .unchanged => |mask| mask,
        .copy_unchanged => |c| c.mask,
        .write_zero_mask => |mask| mask,
        else => unreachable,
    };
    if (fast) {
        if (op == .write_zero_mask) {
            try self.str("    st = word_and(st, word_not(");
            try self.emit_word_lit(m);
            try self.str(")); asgn = word_or(asgn, ");
            try self.emit_word_lit(m);
            try self.str(");\n");
        } else {
            try self.str("    st = word_or(word_and(st, word_not(");
            try self.emit_word_lit(m);
            try self.str(")), word_and(cur, ");
            try self.emit_word_lit(m);
            try self.str("));\n    asgn = word_or(asgn, ");
            try self.emit_word_lit(m);
            try self.str(");\n");
        }
    } else {
        const val_expr = if (op == .write_zero_mask) "word_zero()" else "cur";
        try self.fmt("    if (!vm_write_mask(st, asgn, {s}, ", .{val_expr});
        try self.emit_word_lit(m);
        try self.str(")) TTLA_VM_BAIL();\n");
    }
    if (op == .copy_unchanged) {
        try self.fmt("    logical |= 0x{x}ULL;\n", .{op.copy_unchanged.logical});
    }
}

pub fn emit_direct_op_extra(self: *Emitter, op: GpuOp, sp: u8) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .lut_lookup => |r| try self.fmt(
            "    if (s{d} >= {d}ULL) TTLA_VM_BAIL(); s{d} = K_VALUES[{d}u + (u32)s{d}];\n",
            .{ sp - 1, r.len, sp - 1, r.start, sp - 1 },
        ),
        .pop_count => |m| {
            try self.fmt("    s{d} = (u64)word_popcount(cur, ", .{sp});
            try self.emit_word_lit(m);
            try self.str(");\n");
        },
        .pop_rule => |r| {
            try self.str("    { u32 n = word_popcount(cur, ");
            try self.emit_word_lit(r.nbr_mask);
            try self.fmt(
                "); if (n >= 64u) TTLA_VM_BAIL();\n" ++
                    "      u64 lut = test_bit(cur, {d}u) ? 0x{x}ULL : 0x{x}ULL;\n" ++
                    "      s{d} = (lut >> n) & 1ULL; }}\n",
                .{ r.self_bit, r.alive_lut, r.dead_lut, sp },
            );
        },
        .test_mask_any => |m| {
            try self.fmt("    s{d} = !word_eql(word_and(cur, ", .{sp});
            try self.emit_word_lit(m);
            try self.str("), word_zero()) ? 1ULL : 0ULL;\n");
        },
        .test_mask_all => |m| {
            try self.fmt("    s{d} = word_eql(word_and(cur, ", .{sp});
            try self.emit_word_lit(m);
            try self.str("), ");
            try self.emit_word_lit(m);
            try self.str(") ? 1ULL : 0ULL;\n");
        },
        .test_mask_none => |m| {
            try self.fmt("    s{d} = word_eql(word_and(cur, ", .{sp});
            try self.emit_word_lit(m);
            try self.str("), word_zero()) ? 1ULL : 0ULL;\n");
        },
        .bool_pop_grid => |r| try self.fmt(
            "    for (u32 ci = {d}u; ci < {d}u; ++ci) {{\n" ++
                "        PopCellSpec c = K_POP_CELLS[ci];\n" ++
                "        if (c.self_bit >= K_TOTAL_BITS) TTLA_VM_BAIL();\n" ++
                "        u32 n = word_popcount(cur, c.nbr_mask);\n" ++
                "        if (n >= 64u) TTLA_VM_BAIL();\n" ++
                "        u64 lut = test_bit(cur, c.self_bit) ? c.alive_lut : c.dead_lut;\n" ++
                "        if (!vm_write_range(st, asgn, c.out_bit, 1u,\n" ++
                "            (lut >> n) & 1ULL, false)) TTLA_VM_BAIL();\n    }}\n",
            .{ r.start, r.start + r.len },
        ),
        else => unreachable,
    }
}

pub fn emit_direct_fcn_key_lookup(
    self: *Emitter,
    fc: anytype,
    key_reg: u8,
) Allocator.Error!void {
    assert(key_reg < 64);
    assert(self.buf.items.len <= self.buf.capacity);
    try self.fmt("    {{ u32 idx = {d}u;\n", .{fc.count});
    if (fc.keys) |kr| {
        try self.fmt(
            "      for (u32 i = 0u; i < {d}u; ++i)\n" ++
                "          if (K_VALUES[{d}u + i] == s{d}) {{ idx = i; break; }}\n",
            .{ fc.count, kr.start, key_reg },
        );
    } else {
        try self.fmt(
            "      i32 ki = 0; if (!vm_as_i32(s{d}, ki)) TTLA_VM_BAIL();\n" ++
                "      i64 d = (i64)ki - (i64)({d});\n" ++
                "      if (d >= 0LL && d < (i64){d}u) idx = (u32)d;\n",
            .{ key_reg, fc.key_base, fc.count },
        );
    }
    try self.fmt("      if (idx >= {d}u) TTLA_VM_BAIL();\n", .{fc.count});
}

pub fn emit_direct_fcn_index(self: *Emitter, r: ir.FunctionRead, sp: u8) Allocator.Error!void {
    assert(r.layout < self.prog.functions.len);
    assert(sp >= 1);
    if (self.in_value_mode and r.source == .next and !self.val_has_nxt) {
        try self.str("    TTLA_VM_BAIL();\n");
        return;
    }
    const fc = self.prog.functions[r.layout];
    const sw = if (r.source == .next)
        (if (self.in_value_mode) "nxt" else "st")
    else
        "cur";
    const stride = if (fc.stride == 0) fc.first.width else fc.stride;
    try self.emit_direct_fcn_key_lookup(fc, sp - 1);
    try self.fmt(
        "      u32 off = {d}u + idx * {d}u;\n" ++
            "      if ({d}u > 64u || off > K_TOTAL_BITS ||\n" ++
            "          {d}u > K_TOTAL_BITS - off) TTLA_VM_BAIL();\n",
        .{ fc.first.offset, stride, fc.first.width, fc.first.width },
    );
    if (r.source == .next and !self.in_value_mode) {
        if (fc.first.width > 0) {
            try self.fmt(
                "      if (get_field(asgn, off, {d}u) != 0x{x}ULL) TTLA_VM_BAIL();\n",
                .{ fc.first.width, ir.mask64(fc.first.width) },
            );
        } else if (fc.first.assignment) |slot| {
            try self.fmt(
                "      if ((logical & (1ULL << {d}u)) == 0ULL) TTLA_VM_BAIL();\n",
                .{slot},
            );
        }
    }
    try self.fmt(
        "      u64 raw = get_field({s}, off, {d}u);\n" ++
            "      if (!vm_decode_field(raw, 0x{x}ULL, {s}, {d}, s{d})) TTLA_VM_BAIL(); }}\n",
        .{
            sw,
            fc.first.width,
            fc.first.max_code,
            if (fc.first.int_base != null) "true" else "false",
            fc.first.int_base orelse 0,
            sp - 1,
        },
    );
}

pub fn emit_direct_except_upd(self: *Emitter, layout: u32, sp: u8) Allocator.Error!void {
    assert(layout < self.prog.functions.len);
    assert(sp >= 2);
    const fc = self.prog.functions[layout];
    const stride = if (fc.stride == 0) fc.first.width else fc.stride;
    try self.emit_direct_fcn_key_lookup(fc, sp - 2);
    try self.fmt(
        "      u64 enc = 0ULL;\n" ++
            "      if (!vm_encode_field(s{d}, {d}u, 0x{x}ULL,\n" ++
            "          {s}, {d}, enc)) TTLA_VM_BAIL();\n" ++
            "      u32 off = {d}u + idx * {d}u;\n" ++
            "      if (!vm_write_range(st, asgn, off, {d}u, enc, true))\n" ++
            "          TTLA_VM_BAIL(); }}\n",
        .{
            sp - 1,
            fc.first.width,
            fc.first.max_code,
            if (fc.first.int_base != null) "true" else "false",
            fc.first.int_base orelse 0,
            fc.first.offset,
            stride,
            fc.first.width,
        },
    );
    if (fc.first.assignment) |slot| try self.fmt("    logical |= (1ULL << {d}u);\n", .{slot});
}
