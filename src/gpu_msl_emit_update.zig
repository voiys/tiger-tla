//! Delta-rule update and sequence-update emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;

const plan_pat = @import("gpu_msl_plan_pat.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const encode_const_field = plan_pat.encode_const_field;

pub fn emit_rule_update_stmt(
    self: *Emitter,
    upd: gpu_ir.GpuRuleUpdate,
    uidx: u32,
) Allocator.Error!void {
    assert(uidx < self.prog.rule_updates.len);
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    switch (upd) {
        .field => |fu| {
            if (fu.condition != null) {
                try self.fmt("    if (upd_cond_{d}(cur)) {{\n", .{uidx});
                try self.emit_update_val_assign(fu.field, fu.yes);
                try self.str("    } else {\n");
                try self.emit_update_val_assign(fu.field, fu.no);
                try self.str("    }\n");
            } else {
                try self.emit_update_val_assign(fu.field, fu.yes);
            }
        },
        .conditional => |cw| {
            try self.fmt("    if (upd_cond_{d}(cur)) {{\n", .{uidx});
            try self.str("        nxt = word_or(word_and(nxt, word_not(");
            try self.emit_word_lit(cw.mask);
            try self.str(")), word_or(word_and(cur, ");
            try self.emit_word_lit(cw.yes_keep);
            try self.str("), ");
            try self.emit_word_lit(cw.yes_set);
            try self.str("));\n    } else {\n");
            try self.str("        nxt = word_or(word_and(nxt, word_not(");
            try self.emit_word_lit(cw.mask);
            try self.str(")), word_or(word_and(cur, ");
            try self.emit_word_lit(cw.no_keep);
            try self.str("), ");
            try self.emit_word_lit(cw.no_set);
            try self.str("));\n    }\n");
        },
        .sequence => |su| try self.emit_seq_update_stmt(su),
    }
}

pub fn emit_update_val_assign(
    self: *Emitter,
    field: ir.Field,
    uv: ir.UpdateValue,
) Allocator.Error!void {
    assert(field.width <= 64);
    assert(self.buf.items.len <= self.buf.capacity);
    switch (uv) {
        .keep => {},
        .constant => |c| try self.fmt(
            "        nxt = set_field(nxt, {d}u, {d}u, {d}ULL);\n",
            .{ field.offset, field.width, c },
        ),
        .copy => |src| {
            if (src.int_base == field.int_base) {
                try self.fmt(
                    "        {{ u64 v = get_field(cur, {d}u, {d}u);\n" ++
                        "          if (v > {d}ULL) return -1;\n" ++
                        "          nxt = set_field(nxt, {d}u, {d}u, v); }}\n",
                    .{ src.offset, src.width, field.max_code, field.offset, field.width },
                );
            } else {
                try self.fmt(
                    "        {{ i64 v = (i64)get_field(cur, {d}u, {d}u) +\n" ++
                        "            ({d}LL) - ({d}LL);\n" ++
                        "          if (v < 0LL || (u64)v > {d}ULL) return -1;\n" ++
                        "          nxt = set_field(nxt, {d}u, {d}u, (u64)v); }}\n",
                    .{
                        src.offset,
                        src.width,
                        src.int_base orelse 0,
                        field.int_base orelse 0,
                        field.max_code,
                        field.offset,
                        field.width,
                    },
                );
            }
        },
        .delta => |d| try self.fmt(
            "        {{ i64 v = (i64)get_field(cur, {d}u, {d}u) +\n" ++
                "            ({d}LL) + ({d}LL) - ({d}LL);\n" ++
                "          if (v < 0LL || (u64)v > {d}ULL) return -1;\n" ++
                "          nxt = set_field(nxt, {d}u, {d}u, (u64)v); }}\n",
            .{
                d.source.offset,
                d.source.width,
                d.source.int_base orelse 0,
                d.step,
                field.int_base orelse 0,
                field.max_code,
                field.offset,
                field.width,
            },
        ),
    }
}

pub fn emit_seq_update_stmt(self: *Emitter, su: ir.SequenceUpdate) Allocator.Error!void {
    assert(su.write.from.layout < self.prog.sequences.len);
    assert(su.write.to < self.prog.sequences.len);
    const src = self.prog.sequences[su.write.from.layout];
    const dst = self.prog.sequences[su.write.to];
    const src_lmax: u32 = @intCast(@min(src.len.max_code, @as(u64, src.capacity)));
    const dst_lmax: u32 = @intCast(@min(dst.len.max_code, @as(u64, dst.capacity)));
    const src_str = if (src.stride == 0) src.first.width else src.stride;
    const dst_str = if (dst.stride == 0) dst.first.width else dst.stride;
    const sw_init = if (su.write.from.source == .next) "nxt" else "cur";
    try self.fmt(
        "    {{ StateWord sw = {s};\n" ++
            "      u64 l64 = get_field(sw, {d}u, {d}u);\n" ++
            "      if (l64 > {d}ULL) return -1; u32 len = (u32)l64;\n",
        .{ sw_init, src.len.offset, src.len.width, src_lmax },
    );
    const tot_w: u32 = @as(u32, dst.len.width) + @as(u32, dst.capacity) * dst.first.width;
    const dense = src_str == src.first.width and dst_str == dst.first.width and
        src.first.width == dst.first.width and src.first.int_base == dst.first.int_base and
        src.first.max_code <= dst.first.max_code and
        (self.prog.trusted_domains or src.first.max_code == ir.mask64(src.first.width)) and
        tot_w <= 64 and dst.first.offset == @as(u32, dst.len.offset) + dst.len.width;
    if (dense) {
        try self.emit_seq_update_dense(su, src, dst, dst_lmax, tot_w);
    } else {
        try self.emit_seq_update_slow(su, src, dst, dst_lmax, src_str, dst_str);
    }
}

pub fn emit_seq_update_dense(
    self: *Emitter,
    su: ir.SequenceUpdate,
    src: ir.Sequence,
    dst: ir.Sequence,
    dst_lmax: u32,
    tot_w: u32,
) Allocator.Error!void {
    assert(tot_w <= 64);
    assert(src.first.width == dst.first.width);
    assert(dst.first.offset == @as(u32, dst.len.offset) + dst.len.width);
    const ew: u32 = dst.first.width;
    const doff = dst.len.offset;
    const dlw = dst.len.width;
    switch (su.operation) {
        .tail => try self.fmt(
            "      if (len == 0u) return -1; u32 nlen = len - 1u;\n" ++
                "      if (nlen > {d}u) return -1; u32 kb = nlen * {d}u;\n" ++
                "      u64 pl = (kb > 0u) ? get_field(sw, {d}u, kb) : 0ULL;\n" ++
                "      nxt = set_field(nxt, {d}u, {d}u, (u64)nlen | (pl << {d}u)); }}\n",
            .{ dst_lmax, ew, @as(u32, src.first.offset) + ew, doff, tot_w, dlw },
        ),
        .append_constant => |c| {
            const raw = encode_const_field(dst.first, c) orelse {
                try self.str("      return -1; }\n");
                return;
            };
            try self.fmt(
                "      if (len >= {d}u) return -1; u32 kb = len * {d}u;\n" ++
                    "      u64 pl = (kb > 0u) ? get_field(sw, {d}u, kb) : 0ULL;\n" ++
                    "      if ({d}u > 0u) pl |= (0x{x}ULL << kb);\n" ++
                    "      nxt = set_field(nxt, {d}u, {d}u,\n" ++
                    "          (u64)(len + 1u) | (pl << {d}u)); }}\n",
                .{ dst_lmax, ew, src.first.offset, ew, raw, doff, tot_w, dlw },
            );
        },
        .append_head => |hs_id| {
            const hs = self.prog.sequences[hs_id];
            const hlmax: u32 = @intCast(@min(hs.len.max_code, @as(u64, hs.capacity)));
            const ho = hs.first.offset;
            const hw = hs.first.width;
            try self.fmt(
                "      u64 hl = get_field(cur, {d}u, {d}u);\n" ++
                    "      if (len >= {d}u || hl == 0ULL || hl > {d}ULL) return -1;\n" ++
                    "      u64 hraw = get_field(cur, {d}u, {d}u);\n",
                .{ hs.len.offset, hs.len.width, dst_lmax, hlmax, ho, hw },
            );
            try self.emit_reencode_elem("hraw", hs.first, dst.first, "hv");
            try self.fmt(
                "      u32 kb = len * {d}u;\n" ++
                    "      u64 pl = (kb > 0u) ? get_field(sw, {d}u, kb) : 0ULL;\n" ++
                    "      if ({d}u > 0u) pl |= (hv << kb);\n" ++
                    "      nxt = set_field(nxt, {d}u, {d}u,\n" ++
                    "          (u64)(len + 1u) | (pl << {d}u)); }}\n",
                .{ ew, src.first.offset, ew, doff, tot_w, dlw },
            );
        },
    }
}

pub fn emit_reencode_elem(
    self: *Emitter,
    raw_expr: []const u8,
    sf: ir.Field,
    df: ir.Field,
    out_var: []const u8,
) Allocator.Error!void {
    assert(raw_expr.len > 0);
    assert(out_var.len > 0);
    assert(sf.width <= 64);
    assert(df.width <= 64);
    if (sf.int_base == df.int_base) {
        const lim = @min(sf.max_code, @min(df.max_code, ir.mask64(df.width)));
        try self.fmt(
            "      if ({s} > 0x{x}ULL) return -1; u64 {s} = {s};\n",
            .{ raw_expr, lim, out_var, raw_expr },
        );
        return;
    }
    try self.fmt(
        "      u64 dec_v = 0ULL; u64 {s} = 0ULL;\n" ++
            "      if (!vm_decode_field({s}, 0x{x}ULL, {s}, {d}, dec_v)) return -1;\n" ++
            "      if (!vm_encode_field(dec_v, {d}u, 0x{x}ULL, {s}, {d}, {s})) return -1;\n",
        .{
            out_var,
            raw_expr,
            sf.max_code,
            if (sf.int_base != null) "true" else "false",
            sf.int_base orelse 0,
            df.width,
            df.max_code,
            if (df.int_base != null) "true" else "false",
            df.int_base orelse 0,
            out_var,
        },
    );
}

pub fn emit_seq_update_slow_hdr(
    self: *Emitter,
    su: ir.SequenceUpdate,
    dst: ir.Sequence,
    dst_lmax: u32,
) Allocator.Error!bool {
    assert(dst_lmax <= dst.capacity);
    assert(dst.first.width <= 64);
    switch (su.operation) {
        .tail => try self.fmt(
            "      if (len == 0u) return -1; u32 nlen = len - 1u;\n" ++
                "      if (nlen > {d}u) return -1; u32 kept = nlen; u64 app_e = 0ULL;\n",
            .{dst_lmax},
        ),
        .append_constant => |c| {
            const raw = encode_const_field(dst.first, c) orelse {
                try self.str("      return -1; }\n");
                return false;
            };
            try self.fmt(
                "      if (len >= {d}u) return -1;\n" ++
                    "      u32 nlen = len + 1u; u32 kept = len; u64 app_e = 0x{x}ULL;\n",
                .{ dst_lmax, raw },
            );
        },
        .append_head => |hs_id| {
            const hs = self.prog.sequences[hs_id];
            const hlmax: u32 = @intCast(@min(hs.len.max_code, @as(u64, hs.capacity)));
            try self.fmt(
                "      u64 hl = get_field(cur, {d}u, {d}u);\n" ++
                    "      if (len >= {d}u || hl == 0ULL || hl > {d}ULL) return -1;\n" ++
                    "      u64 hraw = get_field(cur, {d}u, {d}u);\n",
                .{
                    hs.len.offset,
                    hs.len.width,
                    dst_lmax,
                    hlmax,
                    hs.first.offset,
                    hs.first.width,
                },
            );
            try self.emit_reencode_elem("hraw", hs.first, dst.first, "app_e");
            try self.str("      u32 nlen = len + 1u; u32 kept = len;\n");
        },
    }
    return true;
}

pub fn emit_seq_update_slow(
    self: *Emitter,
    su: ir.SequenceUpdate,
    src: ir.Sequence,
    dst: ir.Sequence,
    dst_lmax: u32,
    src_str: u32,
    dst_str: u32,
) Allocator.Error!void {
    assert(src_str <= 512);
    assert(dst_str <= 512);
    assert(dst_lmax <= dst.capacity);
    if (!try self.emit_seq_update_slow_hdr(su, dst, dst_lmax)) return;
    const is_tail = su.operation == .tail;
    try self.fmt(
        "      nxt = set_field(nxt, {d}u, {d}u, (u64)nlen);\n" ++
            "      for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
            "          u32 doff = {d}u + i * {d}u; u64 ev = 0ULL;\n" ++
            "          if (i < kept) {{\n" ++
            "              u32 soff = {d}u + (i + {d}u) * {d}u;\n" ++
            "              u64 eraw = get_field(sw, soff, {d}u);\n",
        .{
            dst.len.offset,
            dst.len.width,
            dst.capacity,
            dst.first.offset,
            dst_str,
            src.first.offset,
            @as(u32, @intFromBool(is_tail)),
            src_str,
            src.first.width,
        },
    );
    try self.emit_reencode_elem("eraw", src.first, dst.first, "enc_e");
    try self.fmt(
        "              ev = enc_e;\n" ++
            "          }} else if ({s} && i == len) {{ ev = app_e; }}\n" ++
            "          nxt = set_field(nxt, doff, {d}u, ev);\n      }} }}\n",
        .{ if (is_tail) "false" else "true", dst.first.width },
    );
}
