//! Model-constant and bytecode-table emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const WordVal = gpu_ir.WordVal;
const GpuOp = gpu_ir.GpuOp;

const src_core = @import("gpu_msl_src_core.zig");
const types = @import("gpu_msl_types.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const k_op_enum = src_core.k_op_enum;
const OpRec = types.OpRec;

pub fn emit_model_constants(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    const cq = self.const_qual();
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
    assert(cq.len > 0);
    const sq = if (self.target == .msl) "constant" else "static constexpr";
    try self.fmt(
        "{s} u32 K_TOTAL_BITS = {d}u;\n" ++
            "{s} u64 K_REQUIRED_ASSIGNMENTS = 0x{x:0>16}ULL;\n" ++
            "{s} u32 K_NUM_INVARIANTS = {d}u;\n" ++
            "{s} bool K_TRUSTED_DOMAINS = {s};\n",
        .{
            sq,
            p.total_bits,
            sq,
            p.required_assignments,
            sq,
            p.invariants.len,
            sq,
            if (p.trusted_domains) "true" else "false",
        },
    );
    try self.fmt("{s} StateWord K_STATE_MASK = ", .{cq});
    try self.emit_word_lit(p.state_mask);
    try self.str(";\n\n");
    if (self.usage.needs_k_values) try self.emit_u64_table("K_VALUES", p.values);
    try self.emit_u64_table("K_REJECT_BITS", p.reject_bits);
    if (self.usage.needs_k_patterns) {
        try self.emit_word_table("K_PATTERN_MASKS", p.pattern_masks);
        try self.emit_word_table("K_PATTERN_VALUES", p.pattern_values);
    }
    if (self.usage.needs_k_seqs) try self.emit_seq_table();
    if (self.usage.needs_k_fcns) try self.emit_fcn_table();
    try self.emit_bit_rule_tables();
    try self.emit_pop_grid_table();
    if (self.usage.needs_k_ops and p.ops.len > 0) try self.emit_bytecode_table();
}

pub fn emit_u64_table(self: *Emitter, name: []const u8, items: []const u64) Allocator.Error!void {
    assert(name.len > 0);
    if (items.len == 0) return;
    const cq = self.const_qual();
    assert(cq.len > 0);
    try self.fmt("{s} u64 {s}[{d}] = {{\n", .{ cq, name, items.len });
    for (items, 0..) |v, i| {
        if (i % 4 == 0) try self.str("    ");
        try self.fmt("0x{x:0>16}ULL", .{v});
        if (i + 1 < items.len) try self.str(", ");
        if (i % 4 == 3 or i + 1 == items.len) try self.str("\n");
    }
    try self.str("};\n\n");
}

pub fn emit_word_table(
    self: *Emitter,
    name: []const u8,
    items: []const WordVal,
) Allocator.Error!void {
    assert(name.len > 0);
    if (items.len == 0) return;
    const cq = self.const_qual();
    assert(cq.len > 0);
    try self.fmt("{s} StateWord {s}[{d}] = {{\n", .{ cq, name, items.len });
    for (items, 0..) |v, i| {
        try self.str("    ");
        try self.emit_word_lit(v);
        try self.str(if (i + 1 < items.len) ",\n" else "\n");
    }
    try self.str("};\n\n");
}

pub fn emit_seq_table(self: *Emitter) Allocator.Error!void {
    const seqs = self.prog.sequences;
    if (seqs.len == 0) return;
    const cq = self.const_qual();
    assert(cq.len > 0);
    assert(seqs.len <= std.math.maxInt(u32));
    try self.str(
        "struct SeqSpec { u16 len_off; u8 len_w; u8 elem_w; u16 first_off; u16 cap;\n" ++
            "    u16 stride; u16 len_max; u8 has_base; u8 _p0; u16 _p1;\n" ++
            "    i32 int_base; u32 _p2; u64 max_code; u64 assign_mask; };\n",
    );
    try self.fmt("{s} SeqSpec K_SEQUENCES[{d}] = {{\n", .{ cq, seqs.len });
    for (seqs, 0..) |s, i| {
        const stride = if (s.stride == 0) s.first.width else s.stride;
        const lmax: u16 = @intCast(@min(s.len.max_code, @as(u64, s.capacity)));
        var amask: u64 = 0;
        if (s.len.assignment) |slot| amask |= @as(u64, 1) << slot;
        if (s.first.assignment) |slot| amask |= @as(u64, 1) << slot;
        try self.fmt(
            "    {{{d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, " ++
                "0u, 0u, {d}, 0u, 0x{x}ULL, 0x{x}ULL}}",
            .{
                s.len.offset,
                s.len.width,
                s.first.width,
                s.first.offset,
                s.capacity,
                stride,
                lmax,
                @as(u8, @intFromBool(s.first.int_base != null)),
                s.first.int_base orelse 0,
                s.first.max_code,
                amask,
            },
        );
        try self.str(if (i + 1 < seqs.len) ",\n" else "\n");
    }
    try self.str("};\n\n");
}

pub fn emit_fcn_table(self: *Emitter) Allocator.Error!void {
    const fcns = self.prog.functions;
    if (fcns.len == 0) return;
    const cq = self.const_qual();
    assert(cq.len > 0);
    assert(fcns.len <= std.math.maxInt(u32));
    try self.str(
        "struct FcnSpec { u16 first_off; u8 elem_w; u8 has_keys; u16 stride;\n" ++
            "    u8 has_base; u8 has_assign; u8 assign_slot; u8 _p; u32 count;\n" ++
            "    u32 keys_start; i32 key_base; i32 elem_base; u64 max_code; };\n",
    );
    try self.fmt("{s} FcnSpec K_FUNCTIONS[{d}] = {{\n", .{ cq, fcns.len });
    for (fcns, 0..) |f, i| {
        const stride = if (f.stride == 0) f.first.width else f.stride;
        try self.fmt(
            "    {{{d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, 0u, " ++
                "{d}u, {d}u, {d}, {d}, 0x{x}ULL}}",
            .{
                f.first.offset,
                f.first.width,
                @as(u8, @intFromBool(f.keys != null)),
                stride,
                @as(u8, @intFromBool(f.first.int_base != null)),
                @as(u8, @intFromBool(f.first.assignment != null)),
                f.first.assignment orelse 0,
                f.count,
                if (f.keys) |kr| kr.start else 0,
                f.key_base,
                f.first.int_base orelse 0,
                f.first.max_code,
            },
        );
        try self.str(if (i + 1 < fcns.len) ",\n" else "\n");
    }
    try self.str("};\n\n");
}

pub fn emit_bit_rule_tables(self: *Emitter) Allocator.Error!void {
    const rules = self.prog.bit_rules;
    if (rules.len == 0) return;
    const cq = self.const_qual();
    assert(cq.len > 0);
    assert(rules.len <= std.math.maxInt(u32));
    try self.str(
        "struct BitRuleSpec { StateWord gmask; StateWord gval; StateWord wkeep;\n" ++
            "    StateWord wset; u64 inv_mask; u32 action_id; u32 _pad; };\n",
    );
    try self.fmt("{s} BitRuleSpec K_BIT_RULES[{d}] = {{\n", .{ cq, rules.len });
    for (rules, 0..) |r, i| {
        try self.str("    {");
        try self.emit_word_lit(r.guard_mask);
        try self.str(", ");
        try self.emit_word_lit(r.guard_val);
        try self.str(", ");
        try self.emit_word_lit(r.write_keep);
        try self.str(", ");
        try self.emit_word_lit(r.write_set);
        try self.fmt(", 0x{x:0>16}ULL, {d}u, 0u}}", .{ r.check_inv_mask, r.action_id });
        try self.str(if (i + 1 < rules.len) ",\n" else "\n");
    }
    try self.str("};\n\n");
}

pub fn emit_pop_grid_table(self: *Emitter) Allocator.Error!void {
    const cells = self.prog.pop_grid_cells;
    if (cells.len == 0) return;
    const cq = self.const_qual();
    assert(cq.len > 0);
    assert(cells.len <= std.math.maxInt(u32));
    try self.str(
        "struct PopCellSpec { u16 out_bit; u16 self_bit; StateWord nbr_mask;\n" ++
            "    u64 alive_lut; u64 dead_lut; };\n",
    );
    try self.fmt("{s} PopCellSpec K_POP_CELLS[{d}] = {{\n", .{ cq, cells.len });
    for (cells, 0..) |c, i| {
        try self.fmt("    {{{d}u, {d}u, ", .{ c.output_bit, c.rule.self_bit });
        try self.emit_word_lit(c.rule.nbr_mask);
        try self.fmt(
            ", 0x{x:0>16}ULL, 0x{x:0>16}ULL}}",
            .{ c.rule.alive_lut, c.rule.dead_lut },
        );
        try self.str(if (i + 1 < cells.len) ",\n" else "\n");
    }
    try self.str("};\n\n");
}

pub fn emit_bytecode_table(self: *Emitter) Allocator.Error!void {
    const ops = self.prog.ops;
    const cq = self.const_qual();
    assert(ops.len > 0);
    assert(cq.len > 0);
    try self.str(k_op_enum);
    try self.fmt("{s} GpuOpRec K_OPS[{d}] = {{\n", .{ cq, ops.len });
    for (ops, 0..) |op, i| {
        try self.emit_one_op_rec(op);
        try self.str(if (i + 1 < ops.len) ",\n" else "\n");
    }
    try self.str("};\n\n");
}

pub fn emit_op_rec(self: *Emitter, r: OpRec) Allocator.Error!void {
    assert(r.tag.len > 0);
    assert(self.prog.ops.len > 0);
    try self.fmt(
        "    {{{s}, {d}u, {d}u, {d}u, {d}u, {d}, 0x{x}ULL, 0x{x}ULL, ",
        .{ r.tag, r.flags, r.u16_a, r.u32_a, r.u32_b, r.i32_a, r.imm0, r.imm1 },
    );
    try self.emit_word_lit(r.mask);
    try self.str("}");
}

pub fn emit_zop(self: *Emitter, tag: []const u8) Allocator.Error!void {
    assert(tag.len > 0);
    assert(self.buf.items.len > 0);
    try self.emit_op_rec(.{ .tag = tag });
}

pub fn emit_rop(self: *Emitter, tag: []const u8, r: ir.Range) Allocator.Error!void {
    assert(tag.len > 0);
    assert(self.buf.items.len > 0);
    try self.emit_op_rec(.{ .tag = tag, .u32_a = r.start, .u32_b = r.len });
}

/// Row for an op that reads sequence/function layout `layout` from the current or next state.
pub fn emit_layout_op(
    self: *Emitter,
    tag: []const u8,
    next: bool,
    layout: u32,
) Allocator.Error!void {
    assert(tag.len > 0);
    assert(self.buf.items.len > 0);
    try self.emit_op_rec(.{ .tag = tag, .flags = @intFromBool(next), .u32_a = layout });
}

pub fn emit_field_op(
    self: *Emitter,
    tag_name: []const u8,
    flags: u8,
    f: ir.Field,
) Allocator.Error!void {
    assert(tag_name.len > 0);
    assert(f.width <= 64);
    try self.emit_op_rec(.{
        .tag = tag_name,
        .flags = flags |
            (@as(u8, @intFromBool(f.int_base != null)) << 1) |
            (@as(u8, @intFromBool(f.assignment != null)) << 2),
        .u16_a = f.offset,
        .u32_a = f.width,
        .u32_b = f.assignment orelse 0,
        .i32_a = f.int_base orelse 0,
        .imm0 = f.max_code,
    });
}

pub fn emit_loop_op(
    self: *Emitter,
    tag: []const u8,
    l: ir.Loop,
    u32_b: u32,
    i32_a: i32,
    imm0: u64,
) Allocator.Error!void {
    assert(tag.len > 0);
    assert(self.buf.items.len > 0);
    try self.emit_op_rec(.{
        .tag = tag,
        .flags = @backingInt(l.mode),
        .u16_a = l.slot,
        .u32_a = l.end,
        .u32_b = u32_b,
        .i32_a = i32_a,
        .imm0 = imm0,
    });
}

pub fn emit_range_op(self: *Emitter, tag: []const u8, r: ir.IntRange) Allocator.Error!void {
    assert(tag.len > 0);
    assert(r.lo <= r.hi);
    const hi_u: u64 = @bitCast(@as(i64, r.hi));
    try self.emit_op_rec(.{ .tag = tag, .i32_a = r.lo, .imm0 = hi_u });
}

pub fn emit_one_op_rec(self: *Emitter, op: GpuOp) Allocator.Error!void {
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .push => |v| try self.emit_op_rec(.{ .tag = "OP_PUSH", .imm0 = v }),
        .drop => try self.emit_zop("OP_DROP"),
        .dup => try self.emit_zop("OP_DUP"),
        .load_local => |l| try self.emit_op_rec(.{ .tag = "OP_LOAD_LOC", .flags = l }),
        .store_local => |l| try self.emit_op_rec(.{ .tag = "OP_STORE_LOC", .flags = l }),
        .read_bit => |b| try self.emit_op_rec(.{ .tag = "OP_READ_BIT", .u16_a = b }),
        .read_next_bit => |b| try self.emit_op_rec(.{ .tag = "OP_RNEXT_BIT", .u16_a = b }),
        .read_field => |r| try self.emit_field_op(
            "OP_READ_FIELD",
            @intFromBool(r.source == .next),
            r.field,
        ),
        .pop_count => |m| try self.emit_op_rec(.{ .tag = "OP_POP_COUNT", .mask = m }),
        .pop_rule => |r| try self.emit_op_rec(.{
            .tag = "OP_POP_RULE",
            .u16_a = r.self_bit,
            .imm0 = r.alive_lut,
            .imm1 = r.dead_lut,
            .mask = r.nbr_mask,
        }),
        .bool_pop_grid => |r| try self.emit_rop("OP_POP_GRID", r),
        .eq => try self.emit_zop("OP_EQ"),
        .bool_not => try self.emit_zop("OP_NOT"),
        .int_cmp => |c| try self.emit_op_rec(.{ .tag = "OP_INT_CMP", .flags = @backingInt(c) }),
        .int_add => try self.emit_zop("OP_INT_ADD"),
        .int_sub => try self.emit_zop("OP_INT_SUB"),
        .int_mul => try self.emit_zop("OP_INT_MUL"),
        .int_div_floor => try self.emit_zop("OP_INT_DIV"),
        .int_mod => try self.emit_zop("OP_INT_MOD"),
        .int_neg => try self.emit_zop("OP_INT_NEG"),
        .int_in_range => |r| try self.emit_range_op("OP_INT_RANGE", r),
        .int_in_bit_mask => |m| try self.emit_op_rec(.{
            .tag = "OP_INT_MASK",
            .i32_a = m.base,
            .imm0 = m.mask,
        }),
        .int_in_slice => |r| try self.emit_rop("OP_INT_SLICE", r),
        else => try self.emit_one_op_rec_mid(op),
    }
}

pub fn emit_one_op_rec_mid(self: *Emitter, op: GpuOp) Allocator.Error!void {
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .set_union => try self.emit_zop("OP_SET_UNION"),
        .set_inter => try self.emit_zop("OP_SET_INTER"),
        .set_diff => try self.emit_zop("OP_SET_DIFF"),
        .set_card => try self.emit_zop("OP_SET_CARD"),
        .set_subseteq => try self.emit_zop("OP_SET_SUBEQ"),
        .set_bit_test => |r| try self.emit_range_op("OP_SET_TEST", r),
        .set_add_int => |r| try self.emit_range_op("OP_SET_ADD", r),
        .set_rem_int => |r| try self.emit_range_op("OP_SET_REM", r),
        .seq_len => |r| try self.emit_layout_op("OP_SEQ_LEN", r.source == .next, r.layout),
        .seq_head => |r| try self.emit_layout_op("OP_SEQ_HEAD", r.source == .next, r.layout),
        .seq_index => |r| try self.emit_layout_op("OP_SEQ_INDEX", r.source == .next, r.layout),
        .seq_tail => |w| try self.emit_seq_write_op("OP_SEQ_TAIL", w),
        .seq_append => |w| try self.emit_seq_write_op("OP_SEQ_APPEND", w),
        .seq_copy => |w| try self.emit_seq_write_op("OP_SEQ_COPY", w),
        .fcn_index => |r| try self.emit_layout_op("OP_FCN_INDEX", r.source == .next, r.layout),
        .except_update => |l| try self.emit_op_rec(.{ .tag = "OP_EXCEPT_UPD", .u32_a = l }),
        .at => try self.emit_zop("OP_AT"),
        .save_at => try self.emit_zop("OP_SAVE_AT"),
        else => try self.emit_one_op_rec_hi(op),
    }
}

pub fn emit_seq_write_op(
    self: *Emitter,
    tag: []const u8,
    w: ir.SequenceWrite,
) Allocator.Error!void {
    assert(tag.len > 0);
    assert(w.to <= std.math.maxInt(u32));
    const fl: u8 = @as(u8, @intFromBool(w.from.source == .next)) |
        (@as(u8, @intFromBool(w.patch)) << 1);
    try self.emit_op_rec(.{ .tag = tag, .flags = fl, .u32_a = w.from.layout, .u32_b = w.to });
}

pub fn emit_one_op_rec_hi(self: *Emitter, op: GpuOp) Allocator.Error!void {
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    assert(self.buf.items.len <= self.buf.capacity);
    switch (op) {
        .jump => |t| try self.emit_op_rec(.{ .tag = "OP_JUMP", .u32_a = t }),
        .jump_if_false => |t| try self.emit_op_rec(.{ .tag = "OP_JFALSE", .u32_a = t }),
        .jump_if_true => |t| try self.emit_op_rec(.{ .tag = "OP_JTRUE", .u32_a = t }),
        .loop_int => |l| try self.emit_loop_op("OP_LOOP_INT", l, 0, 0, 0),
        .loop_idx => |l| try self.emit_loop_op(
            "OP_LOOP_IDX",
            l.loop,
            l.values.start,
            0,
            l.values.len,
        ),
        .loop_set_bit => |l| try self.emit_loop_op("OP_LOOP_SET", l.loop, 0, l.base, 0),
        .loop_end => try self.emit_zop("OP_LOOP_END"),
        .guard_bail_if_false => try self.emit_zop("OP_GUARD_BAIL"),
        .assign_field => |f| try self.emit_field_op("OP_ASSIGN_F", 0, f),
        .patch_field => |f| try self.emit_field_op("OP_PATCH_F", 1, f),
        .or_bit => |b| try self.emit_op_rec(.{ .tag = "OP_OR_BIT", .u16_a = b }),
        .clear_bit => |b| try self.emit_op_rec(.{ .tag = "OP_CLR_BIT", .u16_a = b }),
        .patch_bit_set => |b| try self.emit_op_rec(.{ .tag = "OP_PBIT_SET", .u16_a = b }),
        .patch_bit_clear => |b| try self.emit_op_rec(.{ .tag = "OP_PBIT_CLR", .u16_a = b }),
        .patch_bit_set_dyn => try self.emit_zop("OP_PBIT_DYN"),
        .unchanged => |m| try self.emit_op_rec(.{ .tag = "OP_UNCHANGED", .mask = m }),
        .copy_unchanged => |c| try self.emit_op_rec(.{
            .tag = "OP_COPY_UNCH",
            .imm0 = c.logical,
            .mask = c.mask,
        }),
        .mark_assigned => |l| try self.emit_op_rec(.{ .tag = "OP_MARK_ASN", .flags = l }),
        .lut_lookup => |r| try self.emit_rop("OP_LUT", r),
        .test_mask_any => |m| try self.emit_op_rec(.{ .tag = "OP_MASK_ANY", .mask = m }),
        .test_mask_all => |m| try self.emit_op_rec(.{ .tag = "OP_MASK_ALL", .mask = m }),
        .test_mask_none => |m| try self.emit_op_rec(.{ .tag = "OP_MASK_NONE", .mask = m }),
        .write_zero_mask => |m| try self.emit_op_rec(.{ .tag = "OP_WZERO", .mask = m }),
        .emit_state => try self.emit_zop("OP_EMIT"),
        .emit_state_mult => try self.emit_zop("OP_EMIT_MULT"),
        .host_eval_scalar, .host_write_place => try self.emit_zop("OP_BAIL"),
        .bail => try self.emit_zop("OP_BAIL"),
        else => unreachable,
    }
}
