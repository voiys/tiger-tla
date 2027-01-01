//! Optimized `bit_rules` compilation (common-mask dispatch, shared-guard grouping, and
//! register-cached `cur[0..L-1]`) plus inline tiny `delta_rule` emission (T1646).

const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");

const Error = common.Error;
const ValCase = common.ValCase;
const WordVal = gpu_ir.WordVal;

fn rule_sat(lanes: u8, gm: WordVal, gv: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if ((gv[ln] & ~gm[ln]) != 0) return false;
    }
    return true;
}

fn mask_any(lanes: u8, m: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if (m[ln] != 0) return true;
    }
    return false;
}

fn mask_and(lanes: u8, a: WordVal, b: WordVal) WordVal {
    assert(lanes >= 1);
    assert(lanes <= 8);
    var out = gpu_ir.word_zero;
    for (0..lanes) |ln| out[ln] = a[ln] & b[ln];
    return out;
}

fn mask_sub(lanes: u8, a: WordVal, b: WordVal) WordVal {
    assert(lanes >= 1);
    assert(lanes <= 8);
    var out = gpu_ir.word_zero;
    for (0..lanes) |ln| out[ln] = a[ln] & ~b[ln];
    return out;
}

fn rule_guard_eql(lanes: u8, a_m: WordVal, a_v: WordVal, b_m: WordVal, b_v: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    return common.mask_words_eql(lanes, a_m, b_m) and common.mask_words_eql(lanes, a_v, b_v);
}

pub fn emit_guard_fail(
    C: type,
    self: *C,
    pin_cur: bool,
    mask: WordVal,
    val: WordVal,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    if (comptime M.caps.is_a64) {
        if (pin_cur) {
            try M.mtest_fail_pinned(&self.a, self.gpa, self.lanes, mask, val, fails);
            return;
        }
    }
    try M.mtest_fail(&self.a, self.gpa, self.lanes, M.R.cur, mask, val, fails);
}

pub fn emit_write_base_os_opt(
    C: type,
    self: *C,
    pin_cur: bool,
    keep: WordVal,
    set: WordVal,
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    for (0..self.lanes) |ln| {
        const d: i32 = @intCast(ln * 8);
        const kp = keep[ln];
        const st = set[ln];
        if (kp == 0) {
            try M.movi64(&self.a, M.R.acc, st);
        } else if (comptime M.caps.is_a64) {
            const kp_eff = M.effective_keep_mask(kp, self.prog.state_mask[ln]);
            const src_r = if (pin_cur) M.R.cur_regs[ln] else blk: {
                try M.ld64(&self.a, M.R.acc, M.R.cur, d);
                break :blk M.R.acc;
            };
            if (kp_eff == std.math.maxInt(u64) and st == 0) {
                try M.st64(&self.a, M.R.ctx, arch.off_os + d, src_r);
                continue;
            }
            if (kp_eff == std.math.maxInt(u64)) {
                try M.or_imm64(&self.a, M.R.acc, src_r, st);
            } else {
                try M.and_imm64(&self.a, M.R.acc, src_r, kp_eff);
                if (st != 0) try M.or_imm64(&self.a, M.R.acc, M.R.acc, st);
            }
        } else {
            try M.ld64(&self.a, M.R.acc, M.R.cur, d);
            try M.and_imm64(&self.a, M.R.acc, M.R.acc, kp);
            try M.or_imm64(&self.a, M.R.acc, M.R.acc, st);
        }
        try M.st64(&self.a, M.R.ctx, arch.off_os + d, M.R.acc);
    }
    assert(self.a.pos() > 0);
}

pub fn emit_gf_cur(
    C: type,
    self: *C,
    pin_cur: bool,
    off: u16,
    width: u8,
    dst: C.mac.Reg,
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(width <= 64);
    if (comptime M.caps.is_a64) {
        if (pin_cur) {
            try M.gf_pinned(&self.a, off, width, dst);
            return;
        }
    }
    try M.gf(&self.a, M.R.cur, off, width, dst, M.R.t1);
}

pub fn emit_call_cand_rule(C: type, self: *C, action_id: u32, inv_mask: u64) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    try M.mov64(&self.a, M.R.arg[0], M.R.ctx);
    try M.movi32(&self.a, M.R.arg[1], action_id);
    try M.movi64(&self.a, M.R.arg[2], inv_mask);
    try M.movi32(&self.a, M.R.arg[3], 1);
    try M.call_abs(&self.a, common.cand_fn_addr(self.prog, self.lanes, false));
    assert(self.a.pos() > 0);
}

fn emit_cand_call_check(
    C: type,
    self: *C,
    action_id: u32,
    inv_mask: u64,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    try emit_call_cand_rule(C, self, action_id, inv_mask);
    try fails.append(self.gpa, try M.jnz_far(&self.a, false, M.R.acc));
}

/// Emits a list of bit-rule indices with `strip_m` already verified, grouping consecutive
/// rules that share the exact same remaining `(guard_mask, guard_val)`.
fn emit_stripped_rules(
    C: type,
    self: *C,
    pin_cur: bool,
    indices: []const usize,
    strip_m: WordVal,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    const rules = self.prog.bit_rules;
    assert(indices.len > 0);
    var pos: usize = 0;
    while (pos < indices.len) {
        const r0 = rules[indices[pos]];
        const m0 = mask_sub(self.lanes, r0.guard_mask, strip_m);
        const v0 = mask_sub(self.lanes, r0.guard_val, strip_m);
        var grp_end = pos + 1;
        while (grp_end < indices.len) : (grp_end += 1) {
            const rk = rules[indices[grp_end]];
            const mk = mask_sub(self.lanes, rk.guard_mask, strip_m);
            const vk = mask_sub(self.lanes, rk.guard_val, strip_m);
            if (!rule_guard_eql(self.lanes, m0, v0, mk, vk)) break;
        }
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        if (mask_any(self.lanes, m0)) {
            try emit_guard_fail(C, self, pin_cur, m0, v0, &skips);
        }
        for (indices[pos..grp_end]) |idx| {
            const r = rules[idx];
            try emit_write_base_os_opt(C, self, pin_cur, r.write_keep, r.write_set);
            try emit_cand_call_check(C, self, r.action_id, r.check_inv_mask, fails);
        }
        const np = self.a.pos();
        for (skips.items) |p| M.patch_fwd(&self.a, p, np);
        pos = grp_end;
    }
}

fn extract_dispatch_key(
    C: type,
    self: *C,
    pin_cur: bool,
    ln: usize,
    m: u64,
    tz: u6,
    wd: u8,
    contig: bool,
) Error!void {
    const M = C.mac;
    assert(ln < self.lanes);
    assert(m != 0);
    if (comptime M.caps.is_a64) {
        if (pin_cur) {
            if (contig) {
                if (tz == 0 and wd == 64) {
                    try M.mov64(&self.a, M.R.val, M.R.cur_regs[ln]);
                } else {
                    try self.a.ubfx64(M.R.val, M.R.cur_regs[ln], tz, @intCast(wd));
                }
            } else {
                try M.and_imm64(&self.a, M.R.val, M.R.cur_regs[ln], m);
            }
            return;
        }
    }
    if (contig) {
        try M.gf(&self.a, M.R.cur, @intCast(ln * 64 + tz), wd, M.R.val, M.R.t1);
    } else {
        try M.load_val_masked(&self.a, self.lanes, ln, m);
    }
}

fn build_rule_buckets(
    gpa: std.mem.Allocator,
    rules: []const gpu_ir.GpuBitRule,
    run_lo: usize,
    run_hi: usize,
    ln: usize,
    m: u64,
    tz: u6,
    contig: bool,
    order: *std.ArrayList(usize),
    buckets: *std.ArrayList(ValCase),
) Error!void {
    assert(run_hi > run_lo + 1);
    assert(m != 0);
    const visited = try gpa.alloc(bool, run_hi - run_lo);
    defer gpa.free(visited);
    @memset(visited, false);
    for (run_lo..run_hi) |a| {
        if (visited[a - run_lo]) continue;
        const ka = if (contig) (rules[a].guard_val[ln] & m) >> tz else (rules[a].guard_val[ln] & m);
        const lo = order.items.len;
        for (a..run_hi) |b| {
            if (visited[b - run_lo]) continue;
            const kb = if (contig)
                (rules[b].guard_val[ln] & m) >> tz
            else
                (rules[b].guard_val[ln] & m);
            if (kb == ka) {
                visited[b - run_lo] = true;
                try order.append(gpa, b);
            }
        }
        try buckets.append(gpa, .{ .val = ka, .lo = lo, .hi = order.items.len });
    }
    assert(buckets.items.len >= 2);
}

fn BitRuleJtabCtx(C: type) type {
    return struct {
        pin_cur: bool,
        order: []const usize,
        common_m: WordVal,
        fails: *std.ArrayList(u32),

        pub fn emit_case(c: @This(), comp: *C, cs: ValCase) Error!void {
            assert(cs.lo < cs.hi);
            assert(cs.hi <= c.order.len);
            try emit_stripped_rules(
                C,
                comp,
                c.pin_cur,
                c.order[cs.lo..cs.hi],
                c.common_m,
                c.fails,
            );
        }
    };
}

fn emit_bit_rule_dispatch(
    C: type,
    self: *C,
    pin_cur: bool,
    run_lo: usize,
    run_hi: usize,
    common_m: WordVal,
    ln: usize,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(run_hi > run_lo + 1);
    assert(ln < self.lanes);
    const m = common_m[ln];
    const tz: u6 = @intCast(@ctz(m));
    const wd: u8 = @intCast(@popCount(m));
    const contig = (m >> tz) == ir.mask64(wd);

    var order: std.ArrayList(usize) = .empty;
    defer order.deinit(self.gpa);
    var buckets: std.ArrayList(ValCase) = .empty;
    defer buckets.deinit(self.gpa);
    try build_rule_buckets(
        self.gpa,
        self.prog.bit_rules,
        run_lo,
        run_hi,
        ln,
        m,
        tz,
        contig,
        &order,
        &buckets,
    );
    try extract_dispatch_key(C, self, pin_cur, ln, m, tz, wd, contig);

    std.mem.sort(ValCase, buckets.items, {}, common.val_case_less);
    const min_v = buckets.items[0].val;
    const max_v = buckets.items[buckets.items.len - 1].val;
    const diff = max_v - min_v;
    const use_jtab = buckets.items.len >= M.caps.linear_below and
        diff < common.max_jtab_span and diff + 1 <= buckets.items.len * 2;
    if (use_jtab) {
        try lower_tape.emit_jtab_cases(C, self, buckets.items, min_v, diff + 1, BitRuleJtabCtx(C){
            .pin_cur = pin_cur,
            .order = order.items,
            .common_m = common_m,
            .fails = fails,
        });
    } else {
        try emit_buckets_linear(C, self, pin_cur, order.items, buckets.items, common_m, fails);
    }
}

fn emit_buckets_linear(
    C: type,
    self: *C,
    pin_cur: bool,
    order: []const usize,
    buckets: []const ValCase,
    common_m: WordVal,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(buckets.len >= 2);
    assert(order.len >= buckets.len);
    var done_jmps: std.ArrayList(u32) = .empty;
    defer done_jmps.deinit(self.gpa);
    for (buckets, 0..) |bk, bi| {
        try M.cmp_u64_imm(&self.a, M.R.val, bk.val);
        const j_next = try M.jump_fwd(&self.a, .ne);
        try emit_stripped_rules(C, self, pin_cur, order[bk.lo..bk.hi], common_m, fails);
        if (bi + 1 < buckets.len) try done_jmps.append(self.gpa, try M.jump_fwd(&self.a, null));
        M.patch_fwd(&self.a, j_next, self.a.pos());
    }
    const done_pos = self.a.pos();
    for (done_jmps.items) |p| M.patch_fwd(&self.a, p, done_pos);
}

fn emit_bit_rule_run(
    C: type,
    self: *C,
    pin_cur: bool,
    lo: usize,
    hi: usize,
    cm: WordVal,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    const rules = self.prog.bit_rules;
    assert(hi > lo);
    assert(hi <= rules.len);
    if (hi - lo == 1) {
        const idx = [_]usize{lo};
        return emit_stripped_rules(C, self, pin_cur, &idx, gpu_ir.word_zero, fails);
    }
    const v0 = mask_and(self.lanes, rules[lo].guard_val, cm);
    var all_same = true;
    for (lo + 1..hi) |k| {
        const vk = mask_and(self.lanes, rules[k].guard_val, cm);
        if (!common.mask_words_eql(self.lanes, vk, v0)) {
            all_same = false;
            break;
        }
    }
    if (all_same) {
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        try emit_guard_fail(C, self, pin_cur, cm, v0, &skips);
        const idxs = try self.gpa.alloc(usize, hi - lo);
        defer self.gpa.free(idxs);
        for (lo..hi, 0..) |k, j| idxs[j] = k;
        try emit_stripped_rules(C, self, pin_cur, idxs, cm, fails);
        const np = self.a.pos();
        for (skips.items) |p| M.patch_fwd(&self.a, p, np);
        return;
    }
    if (common.single_active_lane(self.lanes, cm)) |ln| {
        return emit_bit_rule_dispatch(C, self, pin_cur, lo, hi, cm, ln, fails);
    }
    const idxs = try self.gpa.alloc(usize, hi - lo);
    defer self.gpa.free(idxs);
    for (lo..hi, 0..) |k, j| idxs[j] = k;
    return emit_stripped_rules(C, self, pin_cur, idxs, gpu_ir.word_zero, fails);
}

pub fn compile_bit_rules_opt(self: anytype) Error!?u32 {
    const C = @TypeOf(self.*);
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    const rules = self.prog.bit_rules;
    if (rules.len == 0) return null;
    const pin_cur = M.caps.is_a64 and self.lanes <= 4;
    const start = self.a.pos();
    try self.emit_ctx_prologue_cur(true, pin_cur);
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(self.gpa);

    var i: usize = 0;
    while (i < rules.len) {
        if (!rule_sat(self.lanes, rules[i].guard_mask, rules[i].guard_val)) {
            i += 1;
            continue;
        }
        var cm = rules[i].guard_mask;
        var end = i + 1;
        if (mask_any(self.lanes, cm)) {
            while (end < rules.len) : (end += 1) {
                const r = rules[end];
                if (!rule_sat(self.lanes, r.guard_mask, r.guard_val)) break;
                const next_cm = mask_and(self.lanes, cm, r.guard_mask);
                if (!mask_any(self.lanes, next_cm)) break;
                cm = next_cm;
            }
        }
        try emit_bit_rule_run(C, self, pin_cur, i, end, cm, &fails);
        i = end;
    }

    try M.set_bool(&self.a, M.R.acc, false);
    const done_pos = self.a.pos();
    for (fails.items) |p| M.patch_fwd(&self.a, p, done_pos);
    try self.emit_ctx_epilogue_cur(true, pin_cur);
    assert(self.a.pos() > start);
    return start;
}

/// Emits a tiny pure-guard + static-write `GpuDeltaRule` (`update_len == 0, slow_len == 0`)
/// directly inline inside `compile_expand_all` without frame/call overhead.
pub fn emit_inline_delta_rule(
    C: type,
    self: *C,
    dr: gpu_ir.GpuDeltaRule,
    pin_cur: bool,
    fails: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(dr.update_len == 0);
    assert(dr.slow_len == 0);
    const all = self.prog.compact_guards;
    if (@as(usize, dr.compact_start) + dr.compact_len > all.len) return error.Unsupported;
    var skips: std.ArrayList(u32) = .empty;
    defer skips.deinit(self.gpa);
    for (all[dr.compact_start..][0..dr.compact_len]) |cg| {
        try emit_compact_guard_one(C, self, pin_cur, cg, &skips);
    }
    try emit_write_base_os_opt(C, self, pin_cur, dr.rule.write_keep, dr.rule.write_set);
    try emit_cand_call_check(C, self, dr.rule.action_id, dr.rule.check_inv_mask, fails);
    const np = self.a.pos();
    for (skips.items) |p| M.patch_fwd(&self.a, p, np);
}

pub fn emit_compact_guard_one(
    C: type,
    self: *C,
    pin_cur: bool,
    cg: ir.CompactGuard,
    skips: *std.ArrayList(u32),
) Error!void {
    const M = C.mac;
    assert(self.lanes >= 1);
    assert(self.lanes <= 8);
    switch (cg.kind) {
        .membership => {
            if (comptime M.caps.is_a64) {
                if (pin_cur) {
                    try M.gf_pinned(&self.a, cg.off_a, cg.width_a, .x2);
                    try self.a.cmp_ri64(.x2, 64);
                    try skips.append(self.gpa, try M.jcc_far(&self.a, .hs));
                    try M.movi64(&self.a, .x0, cg.imm);
                    try self.a.lsr_rr64(.x0, .x0, .x2);
                    try self.a.ubfx64(.x0, .x0, 0, 1);
                    try skips.append(self.gpa, try M.test_bit_skip(&self.a, .x0));
                    return;
                }
            }
            const j_oob = try M.mem_bit_test(&self.a, M.R.cur, cg.off_a, cg.width_a, cg.imm);
            try skips.append(self.gpa, j_oob);
            try skips.append(self.gpa, try M.test_bit_skip(&self.a, M.R.acc));
        },
        .limit_lt, .limit_ge => {
            try emit_gf_cur(C, self, pin_cur, cg.off_a, cg.width_a, M.R.acc);
            try M.cmp_u64_imm(&self.a, M.R.acc, cg.imm);
            const fail_cc: arch.Cond = if (cg.kind == .limit_lt) .hs else .lo;
            try skips.append(self.gpa, try M.jcc_far(&self.a, fail_cc));
        },
        .rel_eq, .rel_ne, .rel_lt, .rel_le => {
            try emit_gf_cur(C, self, pin_cur, cg.off_a, cg.width_a, M.R.acc);
            try emit_gf_cur(C, self, pin_cur, cg.off_b, cg.width_b, M.R.rel_rhs);
            try M.cmp64(&self.a, M.R.acc, M.R.rel_rhs);
            const fail_cc: arch.Cond = switch (cg.kind) {
                .rel_eq => .ne,
                .rel_ne => .eq,
                .rel_lt => .hs,
                .rel_le => .hi,
                else => unreachable,
            };
            try skips.append(self.gpa, try M.jcc_far(&self.a, fail_cc));
        },
    }
}

test "gpu_jit_lower_bitrules: common-mask jtab, shared-prefix, unsat, inline delta parity" {
    const jit_a64 = @import("gpu_jit_a64.zig");
    if (comptime !jit_a64.supported) return error.SkipZigTest;
    const testing = std.testing;
    const ops_t = @import("gpu_jit_tests_ops.zig");
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;

    // 2-lane state: lane0 bits 0..7 (tag 0..2, flags 3..7), lane1 bits 0..3.
    const sm: WordVal = .{ 0xff, 0x0f, 0, 0, 0, 0, 0, 0 };
    const init_s = [_]WordVal{.{ 0, 0, 0, 0, 0, 0, 0, 0 }};
    // 4 distinct values on common mask 0x07 (triggers O(1) jtab), two rules sharing val=0,
    // plus an unsatisfiable rule that must be skipped cleanly.
    const brs = [_]gpu_ir.GpuBitRule{
        .{
            .guard_mask = .{ 0x0f, 0, 0, 0, 0, 0, 0, 0 },
            .guard_val = .{ 0x00, 0, 0, 0, 0, 0, 0, 0 },
            .write_keep = .{ 0xf8, 0x0f, 0, 0, 0, 0, 0, 0 },
            .write_set = .{ 0x01, 0, 0, 0, 0, 0, 0, 0 },
            .check_inv_mask = 0,
            .action_id = 0,
        },
        .{
            .guard_mask = .{ 0x0f, 0, 0, 0, 0, 0, 0, 0 },
            .guard_val = .{ 0x00, 0, 0, 0, 0, 0, 0, 0 },
            .write_keep = .{ 0xf0, 0x0f, 0, 0, 0, 0, 0, 0 },
            .write_set = .{ 0x0a, 0x01, 0, 0, 0, 0, 0, 0 },
            .check_inv_mask = 0,
            .action_id = 1,
        },
        .{
            .guard_mask = .{ 0x07, 0, 0, 0, 0, 0, 0, 0 },
            .guard_val = .{ 0x01, 0, 0, 0, 0, 0, 0, 0 },
            .write_keep = .{ 0xf8, 0x0f, 0, 0, 0, 0, 0, 0 },
            .write_set = .{ 0x02, 0x02, 0, 0, 0, 0, 0, 0 },
            .check_inv_mask = 0,
            .action_id = 2,
        },
        .{
            .guard_mask = .{ 0x07, 0, 0, 0, 0, 0, 0, 0 },
            .guard_val = .{ 0x02, 0, 0, 0, 0, 0, 0, 0 },
            .write_keep = .{ 0xf8, 0x0f, 0, 0, 0, 0, 0, 0 },
            .write_set = .{ 0x03, 0x04, 0, 0, 0, 0, 0, 0 },
            .check_inv_mask = 0,
            .action_id = 3,
        },
        .{
            .guard_mask = .{ 0x07, 0, 0, 0, 0, 0, 0, 0 },
            .guard_val = .{ 0x03, 0, 0, 0, 0, 0, 0, 0 },
            .write_keep = .{ 0xf8, 0x0f, 0, 0, 0, 0, 0, 0 },
            .write_set = .{ 0x00, 0x08, 0, 0, 0, 0, 0, 0 },
            .check_inv_mask = 0,
            .action_id = 4,
        },
        .{
            .guard_mask = .{ 0x01, 0, 0, 0, 0, 0, 0, 0 },
            .guard_val = .{ 0x02, 0, 0, 0, 0, 0, 0, 0 },
            .write_keep = sm,
            .write_set = .{ 0x80, 0, 0, 0, 0, 0, 0, 0 },
            .check_inv_mask = 0,
            .action_id = 5,
        },
    };
    const cgs = [_]ir.CompactGuard{
        .{ .kind = .limit_ge, .off_a = 0, .width_a = 3, .imm = 2 },
        .{ .kind = .membership, .off_a = 64, .width_a = 4, .imm = 0b0110 },
    };
    const drs = [_]gpu_ir.GpuDeltaRule{
        .{
            .rule = .{
                .guard_mask = .{ 0x08, 0, 0, 0, 0, 0, 0, 0 },
                .guard_val = .{ 0x00, 0, 0, 0, 0, 0, 0, 0 },
                .write_keep = .{ 0xef, 0x0f, 0, 0, 0, 0, 0, 0 },
                .write_set = .{ 0x10, 0, 0, 0, 0, 0, 0, 0 },
                .check_inv_mask = 0,
                .action_id = 6,
            },
            .compact_start = 0,
            .compact_len = 2,
        },
    };
    var prog = ops_t.test_base_prog(.w128, 68, sm);
    prog.init_states = &init_s;
    prog.bit_rules = &brs;
    prog.compact_guards = &cgs;
    prog.delta_rules = &drs;

    const jit_r = try ops_t.test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_r = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(@as(c_int, 0), jit_r.status);
    try testing.expectEqual(sim_r.distinct, jit_r.distinct);
    try testing.expectEqual(sim_r.generated, jit_r.generated);
    try testing.expectEqual(sim_r.depth, jit_r.depth);
}
