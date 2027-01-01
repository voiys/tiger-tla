//! Direct-action op emission (reads, arithmetic, sequences) for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const GpuOp = gpu_ir.GpuOp;

const plan_pat = @import("gpu_msl_plan_pat.zig");
const types = @import("gpu_msl_types.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const seq_write_flags = plan_pat.seq_write_flags;
const cmp_str = types.cmp_str;

pub fn emit_direct_op_lo(
    self: *Emitter,
    op: GpuOp,
    sp: u8,
    in_loop: bool,
    fast: bool,
) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .push => |v| try self.fmt("    s{d} = 0x{x}ULL;\n", .{ sp, v }),
        .drop => {},
        .dup => try self.fmt("    s{d} = s{d};\n", .{ sp, sp - 1 }),
        .load_local => |l| try self.fmt(
            "    if (!(loc_mask & (1u << {d}u))) TTLA_VM_BAIL(); s{d} = loc{d};\n",
            .{ l, sp, l },
        ),
        .store_local => |l| try self.fmt(
            "    loc{d} = s{d}; loc_mask |= (1u << {d}u);\n",
            .{ l, sp - 1, l },
        ),
        .read_bit => |b| {
            if (b >= self.prog.total_bits) {
                try self.str("    TTLA_VM_BAIL();\n");
            } else {
                try self.fmt("    s{d} = test_bit(cur, {d}u) ? 1ULL : 0ULL;\n", .{ sp, b });
            }
        },
        .read_next_bit => |b| {
            if (b >= self.prog.total_bits or (self.in_value_mode and !self.val_has_nxt)) {
                try self.str("    TTLA_VM_BAIL();\n");
            } else if (self.in_value_mode) {
                try self.fmt("    s{d} = test_bit(nxt, {d}u) ? 1ULL : 0ULL;\n", .{ sp, b });
            } else if (fast) {
                try self.fmt("    s{d} = test_bit(st, {d}u) ? 1ULL : 0ULL;\n", .{ sp, b });
            } else {
                try self.fmt(
                    "    if (!test_bit(asgn, {d}u)) TTLA_VM_BAIL();\n" ++
                        "    s{d} = test_bit(st, {d}u) ? 1ULL : 0ULL;\n",
                    .{ b, sp, b },
                );
            }
        },
        .read_field => |r| try self.emit_direct_read_field(r, sp, fast),
        .eq => try self.fmt(
            "    s{d} = (s{d} == s{d}) ? 1ULL : 0ULL;\n",
            .{ sp - 2, sp - 2, sp - 1 },
        ),
        .bool_not => try self.fmt(
            "    if (s{d} > 1ULL) TTLA_VM_BAIL(); s{d} = (s{d} == 0ULL) ? 1ULL : 0ULL;\n",
            .{ sp - 1, sp - 1, sp - 1 },
        ),
        else => try self.emit_direct_op_arith(op, sp, in_loop, fast),
    }
}

pub fn emit_direct_read_field(
    self: *Emitter,
    r: ir.FieldRead,
    sp: u8,
    fast: bool,
) Allocator.Error!void {
    assert(sp < 64);
    assert(self.buf.items.len <= self.buf.capacity);
    const f = r.field;
    if (f.width > 64 or f.offset > self.prog.total_bits or
        f.width > self.prog.total_bits - f.offset or
        (self.in_value_mode and r.source == .next and !self.val_has_nxt))
    {
        try self.str("    TTLA_VM_BAIL();\n");
        return;
    }
    if (r.source == .next and !fast and !self.in_value_mode) {
        if (f.width > 0) {
            try self.fmt(
                "    if (get_field(asgn, {d}u, {d}u) != 0x{x}ULL) TTLA_VM_BAIL();\n",
                .{ f.offset, f.width, ir.mask64(f.width) },
            );
        } else if (f.assignment) |slot| {
            try self.fmt(
                "    if ((logical & (1ULL << {d}u)) == 0ULL) TTLA_VM_BAIL();\n",
                .{slot},
            );
        }
    }
    const sw = if (r.source == .next)
        (if (self.in_value_mode) "nxt" else "st")
    else
        "cur";
    if (f.int_base == null and f.max_code == ir.mask64(f.width)) {
        try self.fmt("    s{d} = get_field({s}, {d}u, {d}u);\n", .{
            sp, sw, f.offset, f.width,
        });
    } else {
        try self.fmt(
            "    if (!vm_decode_field(get_field({s}, {d}u, {d}u), 0x{x}ULL,\n" ++
                "        {s}, {d}, s{d})) TTLA_VM_BAIL();\n",
            .{
                sw,
                f.offset,
                f.width,
                f.max_code,
                if (f.int_base != null) "true" else "false",
                f.int_base orelse 0,
                sp,
            },
        );
    }
}

pub fn emit_direct_op_arith(
    self: *Emitter,
    op: GpuOp,
    sp: u8,
    in_loop: bool,
    fast: bool,
) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .int_cmp => |c| try self.fmt(
            "    {{ i32 r = 0, l = 0;\n" ++
                "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                "      s{d} = (l {s} r) ? 1ULL : 0ULL; }}\n",
            .{ sp - 1, sp - 2, sp - 2, cmp_str(c) },
        ),
        .int_add => try self.emit_direct_int_bin(sp, "", "(i64)l + (i64)r"),
        .int_sub => try self.emit_direct_int_bin(sp, "", "(i64)l - (i64)r"),
        .int_mul => try self.emit_direct_int_bin(sp, "", "(i64)l * (i64)r"),
        .int_div_floor => try self.emit_direct_int_bin(
            sp,
            "r == 0 || ",
            "vm_div_floor((i64)l, (i64)r)",
        ),
        .int_mod => try self.emit_direct_int_bin(
            sp,
            "r <= 0 || ",
            "vm_mod_euclid((i64)l, (i64)r)",
        ),
        .int_neg => try self.fmt(
            "    {{ i32 v = 0;\n" ++
                "      if (!vm_as_i32(s{d}, v) ||\n" ++
                "          !vm_fit_i32(-(i64)v, s{d})) TTLA_VM_BAIL(); }}\n",
            .{ sp - 1, sp - 1 },
        ),
        else => try self.emit_direct_op_mid(op, sp, in_loop, fast),
    }
}

/// Checked `i32` binary op on the top two direct-stack slots; `bad` is an extra operand
/// guard (e.g. divisor checks) and `expr` the `i64` result expression over `l` and `r`.
pub fn emit_direct_int_bin(
    self: *Emitter,
    sp: u8,
    comptime bad: []const u8,
    comptime expr: []const u8,
) Allocator.Error!void {
    assert(sp >= 2);
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    try self.fmt(
        "    {{ i32 r = 0, l = 0;\n" ++
            "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
            "      if (" ++ bad ++ "!vm_fit_i32(" ++ expr ++ ", s{d}))\n" ++
            "          TTLA_VM_BAIL(); }}\n",
        .{ sp - 1, sp - 2, sp - 2 },
    );
}

fn emit_direct_int_in_slice(
    self: *Emitter,
    r: ir.Range,
    sp: u8,
) Allocator.Error!void {
    assert(sp >= 1);
    assert(r.start + r.len <= self.prog.values.len);
    const vals = self.prog.values[r.start..][0..r.len];
    if (vals.len == 0) {
        try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL(); s{d} = 0ULL; }}\n",
            .{ sp - 1, sp - 1 },
        );
        return;
    }
    var min_v: i64 = @as(i32, @truncate(@as(i64, @bitCast(vals[0]))));
    var max_v: i64 = min_v;
    for (vals[1..]) |raw| {
        const iv: i64 = @as(i32, @truncate(@as(i64, @bitCast(raw))));
        if (iv < min_v) min_v = iv;
        if (iv > max_v) max_v = iv;
    }
    if (max_v - min_v < 64) {
        var mask: u64 = 0;
        for (vals) |raw| {
            const iv: i64 = @as(i32, @truncate(@as(i64, @bitCast(raw))));
            mask |= @as(u64, 1) << @intCast(iv - min_v);
        }
        try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                "      i64 d = (i64)v - ({d}LL);\n" ++
                "      bool hit = d >= 0LL && d < 64LL && ((0x{x}ULL >> (u32)d) & 1ULL);\n" ++
                "      s{d} = hit ? 1ULL : 0ULL; }}\n",
            .{ sp - 1, min_v, mask, sp - 1 },
        );
        return;
    }
    if (vals.len <= 8) {
        try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n      s{d} = (",
            .{ sp - 1, sp - 1 },
        );
        for (vals, 0..) |raw, idx| {
            const iv: i32 = @truncate(@as(i64, @bitCast(raw)));
            if (idx > 0) try self.str(" || ");
            try self.fmt("v == {d}", .{iv});
        }
        try self.str(") ? 1ULL : 0ULL; }\n");
        return;
    }
    try self.fmt(
        "    {{ i32 v = 0; u64 hit = 0ULL; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
            "      for (u32 i = 0u; i < {d}u; ++i)\n" ++
            "          if (v == (i32)(i64)K_VALUES[{d}u + i]) {{ hit = 1ULL; break; }}\n" ++
            "      s{d} = hit; }}\n",
        .{ sp - 1, r.len, r.start, sp - 1 },
    );
}

pub fn emit_direct_op_mid(
    self: *Emitter,
    op: GpuOp,
    sp: u8,
    in_loop: bool,
    fast: bool,
) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .int_in_range => |r| try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                "      s{d} = (v >= {d} && v <= {d}) ? 1ULL : 0ULL; }}\n",
            .{ sp - 1, sp - 1, r.lo, r.hi },
        ),
        .int_in_bit_mask => |m| try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                "      i64 d = (i64)v - (i64)({d});\n" ++
                "      bool hit = d >= 0LL && d < 64LL && ((0x{x}ULL >> (u32)d) & 1ULL);\n" ++
                "      s{d} = hit ? 1ULL : 0ULL; }}\n",
            .{ sp - 1, m.base, m.mask, sp - 1 },
        ),
        .int_in_slice => |r| try emit_direct_int_in_slice(self, r, sp),
        .set_union => try self.fmt("    s{d} |= s{d};\n", .{ sp - 2, sp - 1 }),
        .set_inter => try self.fmt("    s{d} &= s{d};\n", .{ sp - 2, sp - 1 }),
        .set_diff => try self.fmt("    s{d} &= ~s{d};\n", .{ sp - 2, sp - 1 }),
        .set_subseteq => try self.fmt(
            "    s{d} = ((s{d} & ~s{d}) == 0ULL) ? 1ULL : 0ULL;\n",
            .{ sp - 2, sp - 2, sp - 1 },
        ),
        .set_card => try self.fmt("    s{d} = (u64)popcnt64(s{d});\n", .{ sp - 1, sp - 1 }),
        .set_bit_test => |r| try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                "      i64 d = (i64)v - (i64)({d});\n" ++
                "      bool hit = v <= {d} && d >= 0LL && d < 64LL &&\n" ++
                "          ((s{d} >> (u32)d) & 1ULL) != 0ULL;\n" ++
                "      s{d} = hit ? 1ULL : 0ULL; }}\n",
            .{ sp - 1, r.lo, r.hi, sp - 2, sp - 2 },
        ),
        .set_add_int => |r| try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                "      i64 d = (i64)v - (i64)({d});\n" ++
                "      if (v > {d} || d < 0LL || d >= 64LL) TTLA_VM_BAIL();\n" ++
                "      s{d} |= (1ULL << (u32)d); }}\n",
            .{ sp - 1, r.lo, r.hi, sp - 2 },
        ),
        .set_rem_int => |r| try self.fmt(
            "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                "      i64 d = (i64)v - (i64)({d});\n" ++
                "      u64 b = (v <= {d} && d >= 0LL && d < 64LL)\n" ++
                "          ? (1ULL << (u32)d) : 0ULL;\n" ++
                "      s{d} &= ~b; }}\n",
            .{ sp - 1, r.lo, r.hi, sp - 2 },
        ),
        else => try self.emit_direct_op_seq(op, sp, in_loop, fast),
    }
}

pub fn emit_direct_op_seq(
    self: *Emitter,
    op: GpuOp,
    sp: u8,
    in_loop: bool,
    fast: bool,
) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    const nxt_s: []const u8 = if (!self.in_value_mode)
        "st, asgn, true, true"
    else if (self.val_has_nxt)
        "nxt, word_zero(), true, false"
    else
        "word_zero(), word_zero(), false, false";
    switch (op) {
        .seq_len => |r| try self.fmt(
            "    if (!vm_seq_read(0u, {d}u, {d}u, 0, cur, {s}, s{d}))\n" ++
                "        TTLA_VM_BAIL();\n",
            .{ @as(u8, @intFromBool(r.source == .next)), r.layout, nxt_s, sp },
        ),
        .seq_head => |r| try self.fmt(
            "    if (!vm_seq_read(1u, {d}u, {d}u, 0, cur, {s}, s{d}))\n" ++
                "        TTLA_VM_BAIL();\n",
            .{ @as(u8, @intFromBool(r.source == .next)), r.layout, nxt_s, sp },
        ),
        .seq_index => |r| try self.fmt(
            "    {{ i32 idx = 0; if (!vm_as_i32(s{d}, idx)) TTLA_VM_BAIL();\n" ++
                "      if (!vm_seq_read(2u, {d}u, {d}u, idx, cur, {s}, s{d})) TTLA_VM_BAIL(); }}\n",
            .{ sp - 1, @as(u8, @intFromBool(r.source == .next)), r.layout, nxt_s, sp - 1 },
        ),
        .seq_tail => |w| try self.fmt(
            "    if (!vm_seq_write(0u, {d}u, {d}u, {d}u, 0ULL, cur, st, asgn, logical))\n" ++
                "        TTLA_VM_BAIL();\n",
            .{ seq_write_flags(w), w.from.layout, w.to },
        ),
        .seq_append => |w| try self.fmt(
            "    if (!vm_seq_write(1u, {d}u, {d}u, {d}u, s{d}, cur, st, asgn, logical))\n" ++
                "        TTLA_VM_BAIL();\n",
            .{ seq_write_flags(w), w.from.layout, w.to, sp - 1 },
        ),
        .seq_copy => |w| try self.fmt(
            "    if (!vm_seq_write(2u, {d}u, {d}u, {d}u, 0ULL, cur, st, asgn, logical))\n" ++
                "        TTLA_VM_BAIL();\n",
            .{ seq_write_flags(w), w.from.layout, w.to },
        ),
        else => try self.emit_direct_op_hi(op, sp, in_loop, fast),
    }
}

pub fn emit_direct_op_hi(
    self: *Emitter,
    op: GpuOp,
    sp: u8,
    in_loop: bool,
    fast: bool,
) Allocator.Error!void {
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    const bail_stmt = if (in_loop) "continue;" else "return;";
    switch (op) {
        .fcn_index => |r| try self.emit_direct_fcn_index(r, sp),
        .except_update => |l| try self.emit_direct_except_upd(l, sp),
        .at => try self.fmt("    if (!has_at) TTLA_VM_BAIL(); s{d} = at_val;\n", .{sp}),
        .save_at => try self.fmt("    at_val = s{d}; has_at = true;\n", .{sp - 1}),
        .guard_bail_if_false => try self.fmt(
            "    if (s{d} > 1ULL) TTLA_VM_BAIL(); if (s{d} == 0ULL) {s}\n",
            .{ sp - 1, sp - 1, bail_stmt },
        ),
        .emit_state => {
            try self.str(
                "    if (!word_eql(asgn, K_STATE_MASK) ||\n" ++
                    "        (logical & K_REQUIRED_ASSIGNMENTS) != K_REQUIRED_ASSIGNMENTS)\n" ++
                    "        TTLA_VM_BAIL();\n" ++
                    "    emit_candidate(cur, st, inv_mask, 1u, params, frontier_out,\n" ++
                    "        out_count, violation_flag, violation_out,\n" ++
                    "        visited_primary, visited_slots, tg_stage, tg_count,\n" ++
                    "        local_gen, local_emitted);\n",
            );
            if (!in_loop) try self.str("    return;\n");
        },
        .emit_state_mult => {
            try self.fmt(
                "    if (s{d} > 0x00FFFFFFULL) TTLA_VM_BAIL();\n" ++
                    "    if (s{d} > 0ULL) {{\n" ++
                    "        if (!word_eql(asgn, K_STATE_MASK) ||\n" ++
                    "            (logical & K_REQUIRED_ASSIGNMENTS) != K_REQUIRED_ASSIGNMENTS)\n" ++
                    "            TTLA_VM_BAIL();\n" ++
                    "        emit_candidate(cur, st, inv_mask, (u32)s{d}, params,\n" ++
                    "            frontier_out, out_count, violation_flag, violation_out,\n" ++
                    "            visited_primary, visited_slots, tg_stage, tg_count,\n" ++
                    "            local_gen, local_emitted);\n" ++
                    "    }}\n",
                .{ sp - 1, sp - 1, sp - 1 },
            );
            if (!in_loop) try self.str("    return;\n");
        },
        .bail => try self.str("    TTLA_VM_BAIL();\n"),
        else => try self.emit_direct_op_write(op, sp, fast),
    }
}

pub fn emit_direct_field_write(
    self: *Emitter,
    f: ir.Field,
    sp: u8,
    is_patch: bool,
    fast: bool,
) Allocator.Error!void {
    assert(sp >= 1);
    assert(sp <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    try self.fmt(
        "    {{ u64 enc = 0ULL;\n" ++
            "      if (!vm_encode_field(s{d}, {d}u, 0x{x}ULL,\n" ++
            "          {s}, {d}, enc)) TTLA_VM_BAIL();\n",
        .{
            sp - 1,
            f.width,
            f.max_code,
            if (f.int_base != null) "true" else "false",
            f.int_base orelse 0,
        },
    );
    if (fast) {
        try self.fmt("      st = set_field(st, {d}u, {d}u, enc);\n", .{ f.offset, f.width });
        if (!is_patch) {
            try self.fmt("      asgn = set_field(asgn, {d}u, {d}u, 0x{x}ULL);\n", .{
                f.offset, f.width, ir.mask64(f.width),
            });
        }
        try self.str("    }\n");
    } else {
        try self.fmt(
            "      if (!vm_write_range(st, asgn, {d}u, {d}u, enc, {s}))\n" ++
                "          TTLA_VM_BAIL(); }}\n",
            .{ f.offset, f.width, if (is_patch) "true" else "false" },
        );
    }
    if (f.assignment) |slot| try self.fmt("    logical |= (1ULL << {d}u);\n", .{slot});
}
