//! Delta-rule guard emission (compact guards, SWAR checks, reject patterns) for the
//! MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;

const plan_pat = @import("gpu_msl_plan_pat.zig");
const types = @import("gpu_msl_types.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const dedup_live_patterns = plan_pat.dedup_live_patterns;
const try_bipartite_factor = plan_pat.try_bipartite_factor;
const try_swar_lane_disj = plan_pat.try_swar_lane_disj;
const MaskPat = types.MaskPat;
const SwarDisj = types.SwarDisj;
const max_pat_opt = types.max_pat_opt;

pub fn emit_delta_helpers(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
    assert(self.buf.items.len > 0);
    for (p.rule_guards, 0..) |rg, idx| {
        var nbuf: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&nbuf, "rule_guard_{d}", .{idx}) catch unreachable;
        try self.emit_fast_pred_fn(name, rg);
    }
    for (p.rule_updates, 0..) |upd, idx| {
        switch (upd) {
            .field => |fu| if (fu.condition) |c| {
                var nbuf: [48]u8 = undefined;
                const name = std.fmt.bufPrint(&nbuf, "upd_cond_{d}", .{idx}) catch unreachable;
                try self.emit_fast_pred_fn(name, c);
            },
            .conditional => |cw| {
                var nbuf: [48]u8 = undefined;
                const name = std.fmt.bufPrint(&nbuf, "upd_cond_{d}", .{idx}) catch unreachable;
                try self.emit_fast_pred_fn(name, cw.condition);
            },
            .sequence => {},
        }
    }
    for (p.delta_rules, 0..) |dr, idx| {
        try self.emit_one_delta_fn(dr, idx);
    }
}

pub fn emit_compact_guard_cond(
    self: *Emitter,
    cg: ir.CompactGuard,
    svar: []const u8,
) Allocator.Error!void {
    assert(cg.width_a > 0);
    assert(cg.width_a <= 64);
    assert(svar.len > 0);
    if (cg.kind == .membership and cg.width_a <= 6) {
        try self.fmt(
            "((0x{x:0>16}ULL >> (u32)get_field({s}, {d}u, {d}u)) & 1ULL) != 0ULL",
            .{ cg.imm, svar, cg.off_a, cg.width_a },
        );
        return;
    }
    try self.fmt("get_field({s}, {d}u, {d}u)", .{ svar, cg.off_a, cg.width_a });
    switch (cg.kind) {
        .membership => try self.fmt(
            " < 64ULL && ((0x{x:0>16}ULL >> (u32)get_field({s}, {d}u, {d}u)) & 1ULL) != 0ULL",
            .{ cg.imm, svar, cg.off_a, cg.width_a },
        ),
        .limit_lt => try self.fmt(" < {d}ULL", .{cg.imm}),
        .limit_ge => try self.fmt(" >= {d}ULL", .{cg.imm}),
        .rel_eq => try self.fmt(
            " == get_field({s}, {d}u, {d}u)",
            .{ svar, cg.off_b, cg.width_b },
        ),
        .rel_ne => try self.fmt(
            " != get_field({s}, {d}u, {d}u)",
            .{ svar, cg.off_b, cg.width_b },
        ),
        .rel_lt => try self.fmt(
            " < get_field({s}, {d}u, {d}u)",
            .{ svar, cg.off_b, cg.width_b },
        ),
        .rel_le => try self.fmt(
            " <= get_field({s}, {d}u, {d}u)",
            .{ svar, cg.off_b, cg.width_b },
        ),
    }
}

pub fn emit_lane_expr(self: *Emitter, svar: []const u8, lane: u8) Allocator.Error!void {
    assert(svar.len > 0);
    assert(lane < gpu_ir.kind_lanes(self.prog.word_kind));
    if (self.prog.word_kind == .w32) {
        try self.fmt("(u64){s}", .{svar});
    } else if (self.prog.word_kind == .w64) {
        try self.str(svar);
    } else {
        try self.fmt("{s}.w[{d}u]", .{ svar, lane });
    }
}

pub fn emit_swar_2bit_all(
    self: *Emitter,
    svar: []const u8,
    lane: u8,
    imm4: u4,
    lo_mask: u64,
    indent: []const u8,
    fail_stmt: []const u8,
) Allocator.Error!void {
    assert(lo_mask != 0);
    assert(indent.len > 0);
    assert(fail_stmt.len > 0);
    const full: u64 = lo_mask * 3;
    const hi_m: u64 = lo_mask << 1;
    try self.fmt("{s}{{ u64 lw = ", .{indent});
    try self.emit_lane_expr(svar, lane);
    try self.str("; ");
    switch (imm4) {
        0x0 => try self.fmt("{s} }}\n", .{fail_stmt}),
        0xF => try self.str("(void)lw; }\n"),
        0x1, 0x2, 0x4, 0x8 => {
            const v: u64 = @ctz(imm4);
            try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n", .{
                full, lo_mask * v, fail_stmt,
            });
        },
        0x3 => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
            hi_m, fail_stmt,
        }),
        0xC => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n", .{
            hi_m, hi_m, fail_stmt,
        }),
        0x5 => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
            lo_mask, fail_stmt,
        }),
        0xA => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n", .{
            lo_mask, lo_mask, fail_stmt,
        }),
        0x6 => try self.fmt(
            "if (((lw ^ (lw >> 1u)) & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n",
            .{ lo_mask, lo_mask, fail_stmt },
        ),
        0x9 => try self.fmt("if (((lw ^ (lw >> 1u)) & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
            lo_mask, fail_stmt,
        }),
        0x7, 0xB, 0xD, 0xE => {
            const bad: u64 = @ctz(~imm4);
            const xorm: u64 = lo_mask * (3 ^ bad);
            if (xorm != 0) {
                try self.fmt("u64 t = lw ^ 0x{x:0>16}ULL; ", .{xorm});
            } else {
                try self.str("u64 t = lw; ");
            }
            try self.fmt("if (((t & (t >> 1u)) & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
                lo_mask, fail_stmt,
            });
        },
    }
}

pub fn emit_compact_guards_opt(
    self: *Emitter,
    guards: []const ir.CompactGuard,
    svar: []const u8,
    indent: []const u8,
    fail_stmt: []const u8,
) Allocator.Error!void {
    assert(svar.len > 0);
    assert(fail_stmt.len > 0);
    assert(indent.len > 0);
    var i: usize = 0;
    while (i < guards.len) {
        const g = guards[i];
        if (g.kind == .membership and g.width_a == 2 and (g.off_a & 63) <= 62) {
            const lane: u8 = @intCast(g.off_a >> 6);
            const imm4: u4 = @truncate(g.imm);
            var lo_m: u64 = @as(u64, 1) << @intCast(g.off_a & 63);
            var used: u64 = @as(u64, 3) << @intCast(g.off_a & 63);
            var j: usize = i + 1;
            while (j < guards.len) : (j += 1) {
                const g2 = guards[j];
                if (g2.kind != .membership or g2.width_a != 2 or g2.imm != g.imm) break;
                if ((g2.off_a >> 6) != lane or (g2.off_a & 63) > 62) break;
                const bit2: u64 = @as(u64, 3) << @intCast(g2.off_a & 63);
                if ((used & bit2) != 0) break;
                used |= bit2;
                lo_m |= @as(u64, 1) << @intCast(g2.off_a & 63);
            }
            if (j - i >= 2) {
                try self.emit_swar_2bit_all(svar, lane, imm4, lo_m, indent, fail_stmt);
                i = j;
                continue;
            }
        }
        try self.fmt("{s}if (!(", .{indent});
        try self.emit_compact_guard_cond(g, svar);
        try self.fmt(")) {s}\n", .{fail_stmt});
        i += 1;
    }
}

pub fn emit_swar_disj_check(
    self: *Emitter,
    svar: []const u8,
    swar: SwarDisj,
    out_var: []const u8,
) Allocator.Error!void {
    assert(swar.width >= 1);
    assert(swar.width <= 8);
    assert(swar.active_lanes != 0);
    assert(out_var.len > 0);
    try self.fmt("    bool {s} = false;\n", .{out_var});
    const lanes = gpu_ir.kind_lanes(self.prog.word_kind);
    for (0..lanes) |li| {
        const lane: u8 = @intCast(li);
        if ((swar.active_lanes & (@as(u8, 1) << @intCast(lane))) == 0) continue;
        try self.fmt("    {{ u64 t = ", .{});
        try self.emit_lane_expr(svar, lane);
        if (swar.lane_xor[li] != 0) try self.fmt(" ^ 0x{x:0>16}ULL", .{swar.lane_xor[li]});
        try self.str("; u64 u = t;");
        var k: u8 = 1;
        while (k < swar.width) : (k += 1) {
            try self.fmt(" u &= (t >> {d}u);", .{k});
        }
        try self.fmt(
            " if ((u & 0x{x:0>16}ULL) != 0ULL) {s} = true; }}\n",
            .{ swar.lane_lo[li], out_var },
        );
    }
}

pub fn emit_pat_group_any(
    self: *Emitter,
    svar: []const u8,
    pats: []const MaskPat,
    out_var: []const u8,
) Allocator.Error!void {
    assert(pats.len > 0);
    assert(out_var.len > 0);
    assert(svar.len > 0);
    if (try_swar_lane_disj(self.prog.word_kind, pats)) |swar| {
        try self.emit_swar_disj_check(svar, swar, out_var);
        return;
    }
    try self.fmt("    bool {s} = false;\n", .{out_var});
    for (pats) |p| {
        try self.fmt("    if (word_eql(word_and({s}, ", .{svar});
        try self.emit_word_lit(p.m);
        try self.str("), ");
        try self.emit_word_lit(p.v);
        try self.fmt(")) {s} = true;\n", .{out_var});
    }
}

pub fn emit_reject_patterns_body(self: *Emitter, r: ir.Range) Allocator.Error!void {
    assert(r.start + r.len <= self.prog.pattern_masks.len);
    assert(self.prog.pattern_masks.len == self.prog.pattern_values.len);
    var pats: [max_pat_opt]MaskPat = undefined;
    const n_opt = dedup_live_patterns(self.prog, r, &pats);
    if (n_opt) |n| {
        if (n == 0) {
            try self.str("    (void)s; return true;\n");
            return;
        }
        var a_buf: [max_pat_opt]MaskPat = undefined;
        var b_buf: [max_pat_opt]MaskPat = undefined;
        if (try_bipartite_factor(self.prog.word_kind, pats[0..n], &a_buf, &b_buf)) |ab| {
            try self.emit_pat_group_any("s", a_buf[0..ab[0]], "ha");
            try self.str("    if (!ha) return true;\n");
            try self.emit_pat_group_any("s", b_buf[0..ab[1]], "hb");
            try self.str("    return !hb;\n");
            return;
        }
        if (try_swar_lane_disj(self.prog.word_kind, pats[0..n])) |swar| {
            try self.emit_swar_disj_check("s", swar, "hit");
            try self.str("    return !hit;\n");
            return;
        }
    }
    try self.fmt(
        "    for (u32 i = {d}u; i < {d}u; ++i) {{\n" ++
            "        if (word_eql(word_and(s, K_PATTERN_MASKS[i]),\n" ++
            "                K_PATTERN_VALUES[i])) return false;\n" ++
            "    }}\n    return true;\n",
        .{ r.start, r.start + r.len },
    );
}

pub fn emit_one_delta_fn(self: *Emitter, dr: gpu_ir.GpuDeltaRule, idx: usize) Allocator.Error!void {
    const fq = self.fn_qual();
    const tr = self.thr_ref();
    assert(fq.len > 0);
    assert(idx < self.prog.delta_rules.len);
    try self.fmt("{s} int eval_delta_{d}(StateWord cur, {s}StateWord& nxt) {{\n", .{
        fq, idx, tr,
    });
    if (!gpu_ir.word_eql(self.prog.word_kind, dr.rule.guard_mask, gpu_ir.word_zero) or
        !gpu_ir.word_eql(self.prog.word_kind, dr.rule.guard_val, gpu_ir.word_zero))
    {
        try self.str("    if (!word_eql(word_and(cur, ");
        try self.emit_word_lit(dr.rule.guard_mask);
        try self.str("), ");
        try self.emit_word_lit(dr.rule.guard_val);
        try self.str(")) return 0;\n");
    }
    try self.emit_compact_guards_opt(
        self.prog.compact_guards[dr.compact_start..][0..dr.compact_len],
        "cur",
        "    ",
        "return 0;",
    );
    for (0..dr.slow_len) |si| {
        try self.fmt("    if (!rule_guard_{d}(cur)) return 0;\n", .{dr.slow_start + si});
    }
    try self.str("    nxt = word_or(word_and(cur, ");
    try self.emit_word_lit(dr.rule.write_keep);
    try self.str("), ");
    try self.emit_word_lit(dr.rule.write_set);
    try self.str(");\n");
    for (0..dr.update_len) |ui| {
        const uidx: u32 = dr.update_start + @as(u32, @intCast(ui));
        try self.emit_rule_update_stmt(self.prog.rule_updates[uidx], uidx);
    }
    try self.str("    return 1;\n}\n\n");
}
