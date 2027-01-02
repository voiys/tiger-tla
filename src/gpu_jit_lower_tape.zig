//! Tape-level lowering shared by `gpu_jit_a64` and `gpu_jit_x64`: `expand_all`, leading-guard
//! value dispatch (linear, jump table, binary search), fused `read_field; push; eq; branch`,
//! `compile_pred`, `compile_action`, `emit_tape_body`, and static tape analysis.
//! Everything is comptime-dispatched through `C.mac`; zero runtime overhead.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower_bitrules = @import("gpu_jit_lower_bitrules.zig");
const lower_fused = @import("gpu_jit_lower_fused.zig");
const lower_ops = @import("gpu_jit_lower_ops.zig");
const lower_rules = @import("gpu_jit_lower_rules.zig");
const static_facts = @import("gpu_jit_static_facts.zig");
const static_oa = @import("gpu_jit_static_oa.zig");
const tape_opt = @import("gpu_jit_tape_opt.zig");

const Error = common.Error;
const WordVal = gpu_ir.WordVal;
const ValCase = common.ValCase;
const LeadingGuard = common.LeadingGuard;
const FieldEqGuard = common.FieldEqGuard;
const BitTest = common.BitTest;
const max_stack = common.max_stack;
const max_jtab_span = common.max_jtab_span;
const cases_has_val = common.cases_has_val;
const val_case_less = common.val_case_less;
const single_active_lane = common.single_active_lane;
const collect_mask_cases = common.collect_mask_cases;

/// Dispatches on `C.mac.R.val`: linear compares, dense jump table, or sparse binary search.
pub fn emit_val_dispatch(
    C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 1);
    assert(act_offs.len > 0);
    if (cases.len < C.mac.caps.linear_below) {
        return emit_val_linear(C, self, act_offs, cases, fails);
    }
    var min_v = cases[0].val;
    var max_v = cases[0].val;
    for (cases[1..]) |cs| {
        if (cs.val < min_v) min_v = cs.val;
        if (cs.val > max_v) max_v = cs.val;
    }
    const diff = max_v - min_v;
    if (diff < max_jtab_span and diff + 1 <= cases.len * 2) {
        return emit_val_jtab(C, self, act_offs, cases, min_v, diff + 1, fails);
    }
    return emit_val_bsearch(C, self, act_offs, cases, fails);
}

fn emit_val_linear(
    C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(cases.len >= 1);
    assert(cases.len <= M.caps.linear_cap);
    var done_jmps: [M.caps.linear_cap]u32 = undefined;
    var nd: usize = 0;
    for (cases, 0..) |cs, ci| {
        try M.cmp_u64_imm(&self.a, M.R.val, cs.val);
        const j_next = try M.jump_fwd(&self.a, .ne);
        for (cs.lo..cs.hi) |ai| try emit_expand_call(C, self, act_offs[ai], fails);
        if (ci + 1 < cases.len) {
            assert(nd < done_jmps.len);
            done_jmps[nd] = try M.jump_fwd(&self.a, null);
            nd += 1;
        }
        M.patch_fwd(&self.a, j_next, self.a.pos());
    }
    const done_pos = self.a.pos();
    for (done_jmps[0..nd]) |p| M.patch_fwd(&self.a, p, done_pos);
    assert(done_pos > 0);
}

pub fn emit_jtab_cases(
    C: type,
    self: *C,
    cases: []const ValCase,
    min_v: u64,
    span: u64,
    body_ctx: anytype,
) Error!void {
    const M = C.mac;
    assert(cases.len >= 4);
    assert(span >= cases.len);
    assert(span <= max_jtab_span);
    assert(span <= std.math.maxInt(usize));
    const j_oob = try M.jtab_open(&self.a, min_v, span);
    const tbl_pos = self.a.pos();
    const span_u: usize = @intCast(span);
    try self.a.buf.appendNTimes(self.a.gpa, 0, span_u * 4);
    var done_jmps: std.ArrayList(u32) = .empty;
    defer done_jmps.deinit(self.gpa);
    var filled: [max_jtab_span]bool = @splat(false);
    for (cases, 0..) |cs, ci| {
        const idx: usize = @intCast(cs.val - min_v);
        assert(idx < span_u);
        assert(!filled[idx]);
        filled[idx] = true;
        const off: u32 = self.a.pos() - tbl_pos;
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, off));
        @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &bytes);
        try body_ctx.emit_case(self, cs);
        if (ci + 1 < cases.len) try done_jmps.append(self.gpa, try M.jump_fwd(&self.a, null));
    }
    const done_pos = self.a.pos();
    assert(done_pos >= tbl_pos);
    assert(done_pos - tbl_pos <= std.math.maxInt(i32));
    M.patch_fwd(&self.a, j_oob, done_pos);
    for (done_jmps.items) |p| M.patch_fwd(&self.a, p, done_pos);
    const done_bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, done_pos - tbl_pos));
    for (0..span_u) |idx| {
        if (!filled[idx]) @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &done_bytes);
    }
}

fn emit_val_jtab(
    C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    min_v: u64,
    span: u64,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 4);
    assert(act_offs.len > 0);
    const Ctx = struct {
        act_offs: []const u32,
        fails: *std.ArrayList(u32),
        pub fn emit_case(c: @This(), comp: *C, cs: ValCase) Error!void {
            assert(cs.lo < cs.hi);
            assert(cs.hi <= c.act_offs.len);
            for (cs.lo..cs.hi) |ai| try emit_expand_call(C, comp, c.act_offs[ai], c.fails);
        }
    };
    return emit_jtab_cases(
        C,
        self,
        cases,
        min_v,
        span,
        Ctx{ .act_offs = act_offs, .fails = fails },
    );
}

fn emit_val_bsearch(
    C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(cases.len >= 4);
    const sorted = try self.gpa.dupe(ValCase, cases);
    defer self.gpa.free(sorted);
    std.mem.sort(ValCase, sorted, {}, val_case_less);
    const Node = struct { lo: usize, hi: usize, patch: ?u32 };
    var stack: [64]Node = undefined;
    var sp: usize = 1;
    stack[0] = .{ .lo = 0, .hi = sorted.len, .patch = null };
    var done_jmps: std.ArrayList(u32) = .empty;
    defer done_jmps.deinit(self.gpa);
    while (sp > 0) {
        sp -= 1;
        const nd = stack[sp];
        if (nd.patch) |p| M.patch_fwd(&self.a, p, self.a.pos());
        if (nd.hi - nd.lo <= 3) {
            try emit_val_linear(C, self, act_offs, sorted[nd.lo..nd.hi], fails);
            if (sp > 0) try done_jmps.append(self.gpa, try M.jump_fwd(&self.a, null));
            continue;
        }
        const mid = nd.lo + (nd.hi - nd.lo) / 2;
        try M.cmp_u64_imm(&self.a, M.R.val, sorted[mid].val);
        const j_right = try M.jump_fwd(&self.a, .hs);
        assert(sp + 2 <= stack.len);
        stack[sp] = .{ .lo = mid, .hi = nd.hi, .patch = j_right };
        sp += 1;
        stack[sp] = .{ .lo = nd.lo, .hi = mid, .patch = null };
        sp += 1;
    }
    const done_pos = self.a.pos();
    for (done_jmps.items) |p| M.patch_fwd(&self.a, p, done_pos);
    assert(done_pos > 0);
}

/// Fuses `read_field; push; eq; [bool_not;] <branch>` into one compare-and-branch.
pub fn try_fuse_read_field_eq(
    C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    rf: ir.FieldRead,
) Error!usize {
    const M = C.mac;
    assert(i < t.ops.len);
    const f = rf.field;
    if (rf.source != .current or f.int_base != null or f.width == 0 or f.width > 64) {
        return 0;
    }
    if (@as(u32, f.offset) + f.width > self.prog.total_bits) return 0;
    if (!lower_fused.can_fuse(C, t, i + 1) or !lower_fused.can_fuse(C, t, i + 2)) return 0;
    if (t.ops[i + 1] != .push or t.ops[i + 2] != .eq) return 0;
    const bm = lower_fused.match_branch_after(C, t, i + 3) orelse return 0;
    try M.gf(&self.a, M.R.cur, f.offset, f.width, M.R.acc, M.R.t1);
    if (!t.facts.skip_range(i) and f.max_code < ir.mask64(f.width)) {
        try M.cmp_u64_imm(&self.a, M.R.acc, f.max_code);
        try self.emit_bail_cond(t, .hi);
    }
    if (bm.br != .guard_bail_if_false) try self.flush_cache(t, h);
    try M.cmp_u64_imm(&self.a, M.R.acc, t.ops[i + 1].push);
    const cond: arch.Cond = if (bm.invert) .ne else .eq;
    try lower_fused.emit_branch_cc(C, self, t, bm.br_pc, bm.br, cond);
    assert(self.a.pos() > 0);
    return 3 + bm.extra_ops;
}

pub fn emit_expand_call(
    C: type,
    self: *C,
    off: u32,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(off < self.a.pos());
    try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
    if (comptime M.caps.is_a64) {
        try self.a.bl_to(off);
    } else {
        const cpos = try self.a.call_rel32();
        self.a.patch_rel32(cpos, off);
    }
    try fails.append(self.gpa, try M.jnz_far(&self.a, false, M.R.acc));
    assert(fails.items.len > 0);
}

pub fn compile_expand_all(
    self: anytype,
    bit_off: ?u32,
    delta_offs: []const u32,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
) Error!u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(bit_off != null or delta_offs.len > 0 or act_offs.len > 0);
    assert(act_offs.len == act_guards.len);
    const pin_cur = M.caps.is_a64 and self.lanes <= 4;
    const start = self.a.pos();
    try self.emit_ctx_prologue_cur(true, pin_cur);
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(self.gpa);
    var bails: std.ArrayList(u32) = .empty;
    defer bails.deinit(self.gpa);

    if (bit_off) |off| try emit_expand_call(C, self, off, &fails);
    try emit_expand_deltas(C, self, pin_cur, delta_offs, &fails);
    try emit_expand_actions(C, self, pin_cur, act_offs, act_guards, &fails, &bails);
    try M.set_bool(&self.a, M.R.acc, false);
    if (bails.items.len > 0) {
        const j_ok = try M.jump_fwd(&self.a, null);
        const bpos = self.a.pos();
        for (bails.items) |p| M.patch_fwd(&self.a, p, bpos);
        try M.movi32(&self.a, M.R.acc, aot.status_bail);
        M.patch_fwd(&self.a, j_ok, self.a.pos());
    }
    const done_pos = self.a.pos();
    for (fails.items) |p| M.patch_fwd(&self.a, p, done_pos);
    try self.emit_ctx_epilogue_cur(true, pin_cur);
    assert(self.a.pos() > start);
    return start;
}

fn emit_expand_deltas(
    C: type,
    self: *C,
    pin_cur: bool,
    delta_offs: []const u32,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    const deltas = self.prog.delta_rules;
    assert(deltas.len == delta_offs.len);
    var i: usize = 0;
    while (i < deltas.len) {
        const gm = deltas[i].rule.guard_mask;
        const gv = deltas[i].rule.guard_val;
        var grp_end = i + 1;
        while (grp_end < deltas.len) : (grp_end += 1) {
            if (!common.mask_words_eql(self.lanes, deltas[grp_end].rule.guard_mask, gm) or
                !common.mask_words_eql(self.lanes, deltas[grp_end].rule.guard_val, gv)) break;
        }
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        try lower_bitrules.emit_guard_fail(C, self, pin_cur, gm, gv, &skips);
        for (i..grp_end) |k| {
            const dr = deltas[k];
            if (dr.update_len == 0 and dr.slow_len == 0 and dr.compact_len <= 2) {
                try lower_bitrules.emit_inline_delta_rule(C, self, dr, pin_cur, fails);
            } else {
                try emit_expand_call(C, self, delta_offs[k], fails);
            }
        }
        const np = self.a.pos();
        for (skips.items) |p| M.patch_fwd(&self.a, p, np);
        i = grp_end;
    }
    assert(i == deltas.len);
}

pub fn emit_expand_actions(
    C: type,
    self: *C,
    pin_cur: bool,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!void {
    assert(act_offs.len == act_guards.len);
    var i: usize = 0;
    while (i < act_offs.len) {
        switch (act_guards[i]) {
            .none => {
                try emit_expand_call(C, self, act_offs[i], fails);
                i += 1;
            },
            .guard_mask => |gm| {
                i = try emit_guard_mask_run(
                    C,
                    self,
                    pin_cur,
                    act_offs,
                    act_guards,
                    i,
                    gm.mask,
                    fails,
                );
            },
            .bit_test => |bt| {
                try emit_bit_test_action(C, self, pin_cur, act_offs[i], bt, fails, bails);
                i += 1;
            },
            .field_eq => |fe| {
                i = try emit_field_eq_run(
                    C,
                    self,
                    pin_cur,
                    act_offs,
                    act_guards,
                    i,
                    fe,
                    fails,
                    bails,
                );
            },
        }
    }
    assert(i == act_offs.len);
}

fn emit_bit_test_action(
    C: type,
    self: *C,
    pin_cur: bool,
    act_off: u32,
    bt: BitTest,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(act_off < self.a.pos());
    assert(self.lanes >= 1);
    assert((bt.bit >> 6) < self.lanes);
    const j_skip = if (comptime M.caps.is_a64)
        (if (pin_cur)
            try M.bit_test_skip_pinned(&self.a, self.lanes, bt)
        else
            try M.bit_test_skip(&self.a, self.lanes, bt))
    else
        try M.bit_test_skip(&self.a, self.lanes, bt);
    var j_skip2: ?u32 = null;
    if (bt.then_fe) |fe| {
        try lower_bitrules.emit_gf_cur(C, self, pin_cur, fe.off, fe.width, M.R.acc);
        if (fe.max_code < ir.mask64(fe.width)) {
            try M.cmp_u64_imm(&self.a, M.R.acc, fe.max_code);
            try bails.append(self.gpa, try M.jump_fwd(&self.a, .hi));
        }
        try M.cmp_u64_imm(&self.a, M.R.acc, fe.imm);
        j_skip2 = try M.jump_fwd(&self.a, .ne);
    }
    try emit_expand_call(C, self, act_off, fails);
    const end_bt = self.a.pos();
    M.patch_fwd(&self.a, j_skip, end_bt);
    if (j_skip2) |j2| M.patch_fwd(&self.a, j2, end_bt);
}

fn emit_field_eq_run(
    C: type,
    self: *C,
    pin_cur: bool,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    start_i: usize,
    first: FieldEqGuard,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!usize {
    const M = C.mac;
    assert(start_i < act_offs.len);
    assert(first.width > 0);
    var cases: std.ArrayList(ValCase) = .empty;
    defer cases.deinit(self.gpa);
    var i = start_i;
    while (i < act_offs.len and act_guards[i] == .field_eq) {
        const g = act_guards[i].field_eq;
        if (g.off != first.off or g.width != first.width or g.max_code != first.max_code) break;
        if (cases_has_val(cases.items, g.imm)) break;
        const lo = i;
        while (i < act_offs.len and act_guards[i] == .field_eq) {
            const g2 = act_guards[i].field_eq;
            if (g2.off != first.off or g2.width != first.width or
                g2.max_code != first.max_code or g2.imm != g.imm) break;
            i += 1;
        }
        try cases.append(self.gpa, .{ .val = g.imm, .lo = lo, .hi = i });
    }
    try lower_bitrules.emit_gf_cur(C, self, pin_cur, first.off, first.width, M.R.val);
    if (first.max_code < ir.mask64(first.width)) {
        try M.cmp_u64_imm(&self.a, M.R.val, first.max_code);
        try bails.append(self.gpa, try M.jump_fwd(&self.a, .hi));
    }
    try emit_val_dispatch(C, self, act_offs, cases.items, fails);
    assert(i > start_i);
    return i;
}

fn emit_guard_mask_run(
    C: type,
    self: *C,
    pin_cur: bool,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    start_i: usize,
    mask: WordVal,
    fails: *std.ArrayList(u32),
) Error!usize {
    const M = C.mac;
    assert(start_i < act_offs.len);
    assert(self.lanes >= 1);
    if (single_active_lane(self.lanes, mask)) |ln| {
        const m = mask[ln];
        const tz: u6 = @intCast(@ctz(m));
        const wd: u8 = @intCast(@popCount(m));
        const contig = (m >> tz) == ir.mask64(wd);
        var cases: std.ArrayList(ValCase) = .empty;
        defer cases.deinit(self.gpa);
        const end_i = try collect_mask_cases(
            self.gpa,
            self.lanes,
            act_guards,
            start_i,
            mask,
            ln,
            contig,
            &cases,
        );
        if (cases.items.len >= 2) {
            if (contig) {
                const bit_off: u16 = @intCast(ln * 64 + tz);
                try lower_bitrules.emit_gf_cur(C, self, pin_cur, bit_off, wd, M.R.val);
            } else if (comptime M.caps.is_a64) {
                if (pin_cur) {
                    try M.and_imm64(&self.a, M.R.val, M.R.cur_regs[ln], m);
                } else {
                    try M.load_val_masked(&self.a, self.lanes, ln, m);
                }
            } else {
                try M.load_val_masked(&self.a, self.lanes, ln, m);
            }
            try emit_val_dispatch(C, self, act_offs, cases.items, fails);
            assert(end_i > start_i);
            return end_i;
        }
    }
    // Group consecutive actions sharing the exact same `(guard_mask, guard_val)`.
    const gm = act_guards[start_i].guard_mask;
    var same_end = start_i + 1;
    while (same_end < act_offs.len and act_guards[same_end] == .guard_mask) : (same_end += 1) {
        const g2 = act_guards[same_end].guard_mask;
        if (!common.mask_words_eql(self.lanes, g2.mask, gm.mask) or
            !common.mask_words_eql(self.lanes, g2.val, gm.val)) break;
    }
    var skips: std.ArrayList(u32) = .empty;
    defer skips.deinit(self.gpa);
    try lower_bitrules.emit_guard_fail(C, self, pin_cur, gm.mask, gm.val, &skips);
    for (start_i..same_end) |k| try emit_expand_call(C, self, act_offs[k], fails);
    const np = self.a.pos();
    for (skips.items) |p| M.patch_fwd(&self.a, p, np);
    return same_end;
}

pub fn emit_zero_action_ctx(C: type, self: *C, t: anytype) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    if (comptime M.caps.is_a64) {
        if (t.os_in_regs) {
            for (0..self.lanes) |ln| try self.a.movz(true, M.R.os_regs[ln], 0, 0);
            if (t.static_oa.action_uses_locals) try M.st64(&self.a, M.R.ctx, arch.off_lm, M.R.zr);
            if (t.static_oa.action_uses_at) try M.st32(&self.a, M.R.ctx, arch.off_ath, M.R.zr);
            return;
        }
        try M.set_bool(&self.a, M.R.acc, false);
        if (self.lanes == 1) {
            if (t.static_oa.elide_oa) {
                try M.st64(&self.a, M.R.ctx, arch.off_os, M.R.zr);
            } else {
                try M.clear_out_pair(&self.a, M.R.ctx, arch.off_os, arch.off_oa);
            }
        } else {
            var ln: usize = 0;
            while (ln < self.lanes) : (ln += 2) {
                const d: i32 = @intCast(ln * 8);
                try self.a.stp_off(.x0, .x0, M.R.ctx, arch.off_os + d);
                if (!t.static_oa.elide_oa) try self.a.stp_off(.x0, .x0, M.R.ctx, arch.off_oa + d);
            }
        }
        comptime {
            assert(arch.off_lm + 8 == arch.off_lg);
            assert(arch.off_ath + 4 == arch.off_emit_cnt);
            assert((arch.off_ath & 7) == 0);
        }
        if (t.static_oa.elide_oa) {
            if (t.static_oa.action_uses_locals) try M.st64(&self.a, M.R.ctx, arch.off_lm, M.R.zr);
            if (t.static_oa.action_uses_at) try M.st32(&self.a, M.R.ctx, arch.off_ath, M.R.zr);
        } else {
            try self.a.stp_off(.x0, .x0, M.R.ctx, arch.off_lm);
            try M.st64(&self.a, M.R.ctx, arch.off_ath, M.R.zr);
        }
    } else {
        try M.set_bool(&self.a, M.R.acc, false);
        for (0..self.lanes) |ln| {
            const d: i32 = @intCast(ln * 8);
            if (t.static_oa.elide_oa) {
                try M.st64(&self.a, M.R.ctx, arch.off_os + d, M.R.acc);
            } else {
                try M.clear_out_pair(&self.a, M.R.ctx, arch.off_os + d, arch.off_oa + d);
            }
        }
        if (t.static_oa.elide_oa) {
            if (t.static_oa.action_uses_locals) try M.st64(&self.a, M.R.ctx, arch.off_lm, M.R.acc);
            if (t.static_oa.action_uses_at) try M.st32(&self.a, M.R.ctx, arch.off_ath, M.R.acc);
        } else {
            try M.st64(&self.a, M.R.ctx, arch.off_lm, M.R.acc);
            try M.st64(&self.a, M.R.ctx, arch.off_lg, M.R.acc);
            try M.st32(&self.a, M.R.ctx, arch.off_ath, M.R.acc);
            try M.st32(&self.a, M.R.ctx, arch.off_emit_cnt, M.R.acc);
        }
    }
    assert(self.a.pos() > 0);
}

pub fn emit_action_tail_check(C: type, self: *C, t: anytype) Error!void {
    const M = C.mac;
    assert(t.is_action);
    if (t.static_oa.elide_tail) {
        try M.set_bool(&self.a, M.R.acc, false);
        try self.emit_done_jmp(t);
        assert(t.done_patches.items.len > 0);
        return;
    }
    const j_emitted = try M.cmp_mem_zero(&self.a, M.R.ctx, arch.off_emit_cnt);
    try M.ld64(&self.a, M.R.acc, M.R.ctx, arch.off_lg);
    for (0..self.lanes) |ln| {
        const d = arch.off_oa + @as(i32, @intCast(ln * 8));
        if (comptime M.caps.is_a64) {
            try M.ld64(&self.a, M.R.t1, M.R.ctx, d);
            try M.or64(&self.a, M.R.acc, M.R.acc, M.R.t1);
        } else {
            try self.a.alu_rm64(.or_op, M.R.acc, M.R.ctx, d);
        }
    }
    try self.emit_bail_nonzero(t, true, M.R.acc);
    M.patch_cond(&self.a, j_emitted, self.a.pos());
    try M.set_bool(&self.a, M.R.acc, false);
    try self.emit_done_jmp(t);
    assert(t.done_patches.items.len > 0);
}

fn is_fallthrough_jump(C: type, t: anytype, pc: usize, tgt: u32) bool {
    assert(pc < t.ops.len);
    if (tgt <= pc or tgt > t.ops.len) return false;
    for (pc + 1..tgt) |j| {
        if (t.in_h[j] >= 0) return false;
        if (t.is_action and j == t.first_write_pc) return false;
        if (comptime C.mac.caps.has_loops) {
            if (t.ops[j] == .loop_end) return false;
        }
    }
    return true;
}

pub fn emit_tape_body(C: type, self: *C, t: anytype) Error!void {
    assert(t.ops.len > 0);
    assert(t.entry <= t.ops.len);
    var i: usize = t.entry;
    while (i < t.ops.len) {
        const ih = t.in_h[i];
        if (ih >= 0 and t.is_target[i]) try self.flush_cache(t, @intCast(ih));
        t.pc_pos[i] = self.a.pos();
        if (t.is_action and i == t.first_write_pc) try emit_zero_action_ctx(C, self, t);
        if (comptime C.mac.caps.has_loops) {
            if (t.ops[i] == .loop_end) {
                try self.emit_loop_end(t, @intCast(i));
                t.cache_slot = .{ -1, -1 };
                i += 1;
                continue;
            }
        }
        if (ih < 0) {
            t.cache_slot = .{ -1, -1 };
            i += 1;
            continue;
        }
        if (comptime C.mac.caps.has_loops) {
            if (t.bail_at[i]) {
                t.cache_slot = .{ -1, -1 };
                try self.emit_bail_jmp(t);
                i += 1;
                continue;
            }
        }
        if (t.ops[i] == .jump and is_fallthrough_jump(C, t, i, t.ops[i].jump)) {
            i = t.ops[i].jump;
            continue;
        }
        const h: u32 = @intCast(ih);
        const adv = try lower_fused.try_emit_fused(C, self, t, i, h);
        if (adv > 0) {
            i += adv;
            continue;
        }
        try lower_ops.emit_op(C, self, t, @intCast(i), t.ops[i], h);
        i += 1;
    }
    assert(self.a.pos() > 0);
}

fn reset_tape_emit(self: anytype, t: anytype, saved_pos: u32) void {
    assert(saved_pos <= self.a.pos());
    assert(t.ops.len > 0);
    self.a.buf.shrinkRetainingCapacity(saved_pos);
    t.bail_patches.clearRetainingCapacity();
    t.done_patches.clearRetainingCapacity();
    t.jmp_patches.clearRetainingCapacity();
    t.cache_slot = .{ -1, -1 };
}

fn emit_pred_once(C: type, self: *C, t: anytype, fsz: anytype) Error!bool {
    const M = C.mac;
    const ops_len = t.ops.len;
    assert(ops_len > 0);
    try self.emit_prologue(t, fsz);
    try emit_tape_body(C, self, t);
    if (t.in_h[ops_len] >= 0 and t.is_target[ops_len]) {
        try self.flush_cache(t, @intCast(t.in_h[ops_len]));
    }
    t.pc_pos[ops_len] = self.a.pos();
    if (t.in_h[ops_len] == 1) {
        const reg = try arch.peek_slot(self, t, 0, M.R.acc);
        if (!t.facts.top0_is_bool(ops_len)) {
            try M.as_bool_jcc(&self.a, reg);
            try self.emit_bail_cond(t, .hi);
        }
        try M.st32(&self.a, M.R.out_ok, 0, reg);
        try M.set_bool(&self.a, M.R.acc, false);
        try self.emit_done_jmp(t);
    }
    return self.emit_epilogue(t, fsz, 1);
}

fn populate_static_facts(
    C: type,
    self: *C,
    t: anytype,
    entry: u32,
    lg: LeadingGuard,
) Error!void {
    const M = C.mac;
    assert(t.ops.len > 0);
    assert(entry <= t.ops.len);
    const bail_opt: ?[]const bool = if (comptime M.caps.has_loops) t.bail_at else null;
    const loop_slice: []const common.LoopInfo = if (comptime M.caps.has_loops)
        t.loops.items
    else
        &.{};
    t.facts = try static_facts.analyze_static_facts(
        self.gpa,
        self.prog,
        t.ops,
        t.in_h,
        bail_opt,
        loop_slice,
        entry,
        lg,
    );
}

pub fn compile_pred(self: anytype, range: ir.Range) Error!u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(range.len > 0);
    const raw_ops = common.slice_ops(self.prog, range) orelse return error.Unsupported;
    const opt_ops = try tape_opt.optimize_tape(self.gpa, self.prog, raw_ops, 0, false);
    defer self.gpa.free(opt_ops);
    var t = try self.init_tape(opt_ops, false, 0, 0, gpu_ir.all_invariants);
    defer self.deinit_tape(&t);
    try self.analyze_tape(&t);
    if (t.in_h[opt_ops.len] >= 0 and t.in_h[opt_ops.len] != 1) return error.Unsupported;
    const preds = try tape_opt.compute_live_preds(M.caps.has_loops, self.gpa, opt_ops, t.in_h, 0);
    defer self.gpa.free(preds);
    t.pred_cnt = preds;
    try populate_static_facts(C, self, &t, 0, .none);
    const start = self.a.pos();
    const fsz = self.tape_frame_size(&t);
    for (0..2) |attempt| {
        if (attempt == 1) {
            if (comptime !M.caps.use_far_patches) return error.Unsupported;
            if (t.use_far) return error.Unsupported;
            reset_tape_emit(self, &t, start);
            t.use_far = true;
        }
        if (try emit_pred_once(C, self, &t, fsz)) {
            assert(self.a.pos() > start);
            return start;
        }
    }
    return error.Unsupported;
}

fn emit_action_once(
    C: type,
    self: *C,
    t: anytype,
    act: gpu_ir.GpuAction,
    hoisted_mask: bool,
    fsz: anytype,
) Error!bool {
    const M = C.mac;
    const ops_len = t.ops.len;
    assert(ops_len > 0);
    try self.emit_prologue(t, fsz);
    try lower_rules.emit_action_pre_guards(C, self, t, act, hoisted_mask);
    try emit_tape_body(C, self, t);
    if (comptime M.caps.has_loops) {
        if (t.in_h[ops_len] >= 0 and t.is_target[ops_len]) {
            try self.flush_cache(t, @intCast(t.in_h[ops_len]));
        }
    }
    t.pc_pos[ops_len] = self.a.pos();
    if (comptime M.caps.zero_action_on_empty_tail) {
        if (t.first_write_pc == ops_len) try emit_zero_action_ctx(C, self, t);
        try emit_action_tail_check(C, self, t);
    } else if (t.in_h[ops_len] == 0) {
        if (t.first_write_pc == ops_len) {
            try M.set_bool(&self.a, M.R.acc, false);
            try self.emit_done_jmp(t);
        } else {
            try emit_action_tail_check(C, self, t);
        }
    }
    return self.emit_epilogue(t, fsz, aot.status_bail);
}

pub fn compile_action(
    self: anytype,
    act: gpu_ir.GpuAction,
    lg: LeadingGuard,
) Error!u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    if (act.ops.len == 0) return error.Unsupported;
    const raw_ops = common.slice_ops(self.prog, act.ops) orelse return error.Unsupported;
    const skip_ops: u32 = switch (lg) {
        .field_eq => 4,
        .bit_test => |bt| bt.skip_ops,
        else => 0,
    };
    const entry = act.entry + skip_ops;
    if (entry > raw_ops.len) return error.Unsupported;
    const opt_ops = try tape_opt.optimize_tape(self.gpa, self.prog, raw_ops, entry, true);
    defer self.gpa.free(opt_ops);
    var t = try self.init_tape(opt_ops, true, entry, act.action_id, act.inv_mask);
    defer self.deinit_tape(&t);
    t.skip_cons = jrt.action_can_skip_cons(self.prog, act, self.cons_mask);
    try self.analyze_tape(&t);
    if (comptime M.caps.has_loops) {
        if (t.in_h[opt_ops.len] > 0) return error.Unsupported;
    }
    const preds = try tape_opt.compute_live_preds(
        M.caps.has_loops,
        self.gpa,
        opt_ops,
        t.in_h,
        entry,
    );
    defer self.gpa.free(preds);
    t.pred_cnt = preds;
    const has_loops = if (comptime M.caps.has_loops) t.loops.items.len > 0 else false;
    const bail_opt: ?[]const bool = if (comptime M.caps.has_loops) t.bail_at else null;
    try populate_static_facts(C, self, &t, entry, lg);
    t.static_oa = try static_oa.analyze_static_oa(
        self.gpa,
        self.prog,
        self.lanes,
        opt_ops,
        t.in_h,
        bail_opt,
        entry,
        has_loops,
    );
    t.os_in_regs = M.caps.is_a64 and t.static_oa.elide_oa and
        self.lanes <= 4 and t.first_write_pc < opt_ops.len;
    const start = self.a.pos();
    const fsz = self.tape_frame_size(&t);
    for (0..2) |attempt| {
        if (attempt == 1) {
            if (comptime !M.caps.use_far_patches) return error.Unsupported;
            if (t.use_far) return error.Unsupported;
            reset_tape_emit(self, &t, start);
            t.use_far = true;
        }
        if (try emit_action_once(C, self, &t, act, lg == .guard_mask, fsz)) {
            assert(self.a.pos() > start);
            return start;
        }
    }
    return error.Unsupported;
}

pub fn tapes_decline_reason(
    comptime prefix: []const u8,
    comptime allow_loops: bool,
    prog: *const gpu_ir.GpuProgram,
) ?[]const u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    for (prog.invariants) |inv| {
        if (inv.fast == null and
            (inv.ops.len == 0 or range_unsupported(allow_loops, prog, inv.ops)))
        {
            return prefix ++ "unsupported invariant tape op";
        }
    }
    if (prog.constraints_fast == null) {
        if (prog.constraints) |r| {
            if (range_unsupported(allow_loops, prog, r)) {
                return prefix ++ "unsupported constraint tape op";
            }
        }
    }
    if (!prog.trusted_domains) {
        if (prog.state_domain) |r| {
            if (range_unsupported(allow_loops, prog, r)) return prefix ++ "unsupported domain op";
        }
    }
    for (prog.implied_actions) |r| {
        if (range_unsupported(allow_loops, prog, r)) return prefix ++ "unsupported implied op";
    }
    for (prog.implied_inits) |r| {
        if (range_unsupported(allow_loops, prog, r)) {
            return prefix ++ "unsupported implied init op";
        }
    }
    for (prog.actions) |act| {
        if (act.ops.len == 0 or range_unsupported(allow_loops, prog, act.ops)) {
            return prefix ++ "unsupported action tape op";
        }
    }
    return null;
}

fn range_unsupported(comptime allow_loops: bool, prog: *const gpu_ir.GpuProgram, r: ir.Range) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (r.len == 0) return false;
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return true;
    for (prog.ops[r.start..][0..r.len]) |op| {
        switch (op) {
            .pop_rule, .bool_pop_grid => return true,
            .loop_int, .loop_idx, .loop_set_bit, .loop_end => if (!allow_loops) return true,
            else => {},
        }
    }
    return false;
}

/// Linear (no-loop) stack-height analysis used by `gpu_jit_x64`.
pub fn analyze_tape_linear(_: anytype, t: anytype) Error!void {
    assert(t.ops.len > 0);
    assert(t.entry <= t.ops.len);
    @memset(t.in_h, -1);
    t.in_h[t.entry] = 0;
    for (t.ops[t.entry..], t.entry..) |op, i| {
        const h = t.in_h[i];
        if (h < 0) continue;
        if (h > t.max_h) t.max_h = h;
        const e = common.stack_effect(op);
        if (h < e.pop) return error.Unsupported;
        const nh = h - @as(i32, e.pop) + @as(i32, e.push);
        if (nh > max_stack) return error.Unsupported;
        if (nh > t.max_h) t.max_h = nh;
        switch (op) {
            .jump => |tgt| {
                if (tgt <= i or tgt > t.ops.len) return error.Unsupported;
                try common.merge_h(t, tgt, nh);
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (tgt <= i or tgt > t.ops.len) return error.Unsupported;
                try common.merge_h(t, tgt, nh);
                try common.merge_h(t, @intCast(i + 1), nh);
            },
            .bail => {},
            .loop_int,
            .loop_idx,
            .loop_set_bit,
            .loop_end,
            .pop_rule,
            .bool_pop_grid,
            => return error.Unsupported,
            else => try common.merge_h(t, @intCast(i + 1), nh),
        }
    }
    assert(t.max_h <= max_stack);
}

test {
    _ = tape_opt;
    _ = static_oa;
    _ = static_facts;
    _ = lower_bitrules;
}
