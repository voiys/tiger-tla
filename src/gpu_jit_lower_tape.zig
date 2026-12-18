//! Tape-level lowering skeletons shared by the native GPU JIT backends (`gpu_jit_a64`,
//! `gpu_jit_x64`): leading-guard value dispatch (linear, jump table, binary search), action
//! expansion, and the fused `read_field; push; eq; branch` compare.
//!
//! `C` is a backend `Compiler` providing the assembler `a` (with `pos`, `buf`, `gpa`), `gpa`,
//! `prog`, `lanes`, and:
//!   regs    `isa_acc`, `isa_tmp` (scratch), `isa_cur` (current-state base), `isa_val_reg`
//!           (dispatch value);
//!   conds   `isa_cc_ne`, `isa_cc_hi`, `isa_cc_lo`, `isa_cc_hs`;
//!   caps    `isa_linear_cap` / `isa_linear_below` (linear value-dispatch limits);
//!   hooks   `isa_jump_fwd`, `isa_patch_fwd`, `isa_jtab_open`, `isa_branch_eq`,
//!           `isa_bit_test_skip`, `isa_load_val_masked`;
//! plus the `pub` instruction emitters (`emit_gf`, `emit_cmp_u64_imm`, `emit_bail_jcc`,
//! `emit_mtest_fail`, `emit_expand_call`, `flush_cache`, `can_fuse`) each backend already has.
//! Everything is `comptime`-resolved, so each backend emits exactly the machine code of its
//! former hand-written copy.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const common = @import("gpu_jit_common.zig");

const Error = common.Error;
const WordVal = gpu_ir.WordVal;
const ValCase = common.ValCase;
const LeadingGuard = common.LeadingGuard;
const FieldEqGuard = common.FieldEqGuard;
const BitTest = common.BitTest;
const max_jtab_span = common.max_jtab_span;
const cases_has_val = common.cases_has_val;
const val_case_less = common.val_case_less;
const single_active_lane = common.single_active_lane;
const collect_mask_cases = common.collect_mask_cases;
const is_branch_op = common.is_branch_op;

/// Dispatches on the value in `C.isa_val_reg`: linear compares, a jump table for dense cases, or a
/// binary search for sparse ones.
pub fn emit_val_dispatch(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 1);
    assert(act_offs.len > 0);
    if (cases.len < C.isa_linear_below) return emit_val_linear(C, self, act_offs, cases, fails);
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
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 1 and cases.len <= C.isa_linear_cap);
    var done_jmps: [C.isa_linear_cap]u32 = undefined;
    var nd: usize = 0;
    for (cases, 0..) |cs, ci| {
        try self.emit_cmp_u64_imm(C.isa_val_reg, cs.val);
        const j_next = try self.isa_jump_fwd(C.isa_cc_ne);
        for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
        if (ci + 1 < cases.len) {
            assert(nd < done_jmps.len);
            done_jmps[nd] = try self.isa_jump_fwd(null);
            nd += 1;
        }
        self.isa_patch_fwd(j_next, self.a.pos());
    }
    const done_pos = self.a.pos();
    for (done_jmps[0..nd]) |p| self.isa_patch_fwd(p, done_pos);
    assert(done_pos > 0);
}

/// Read-only PC-relative jump table: `jtab_open` emits the bounds check and indirect jump, the
/// 32-bit entries (offsets from the table start) follow, then one body per case.
fn emit_val_jtab(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    min_v: u64,
    span: u64,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 4 and span >= cases.len and span <= max_jtab_span);
    assert(span <= std.math.maxInt(usize));
    const j_oob = try self.isa_jtab_open(min_v, span);
    const tbl_pos = self.a.pos();
    const span_u: usize = @intCast(span);
    try self.a.buf.appendNTimes(self.a.gpa, 0, span_u * 4);
    var done_jmps: std.ArrayList(u32) = .empty;
    defer done_jmps.deinit(self.gpa);
    var filled: [max_jtab_span]bool = @splat(false);
    for (cases, 0..) |cs, ci| {
        const idx: usize = @intCast(cs.val - min_v);
        assert(idx < span_u and !filled[idx]);
        filled[idx] = true;
        const off: u32 = self.a.pos() - tbl_pos;
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, off));
        @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &bytes);
        for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
        if (ci + 1 < cases.len) try done_jmps.append(self.gpa, try self.isa_jump_fwd(null));
    }
    const done_pos = self.a.pos();
    assert(done_pos >= tbl_pos and done_pos - tbl_pos <= std.math.maxInt(i32));
    self.isa_patch_fwd(j_oob, done_pos);
    for (done_jmps.items) |p| self.isa_patch_fwd(p, done_pos);
    const done_bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, done_pos - tbl_pos));
    for (0..span_u) |idx| {
        if (!filled[idx]) @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &done_bytes);
    }
}

fn emit_val_bsearch(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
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
        if (nd.patch) |p| self.isa_patch_fwd(p, self.a.pos());
        if (nd.hi - nd.lo <= 3) {
            try emit_val_linear(C, self, act_offs, sorted[nd.lo..nd.hi], fails);
            if (sp > 0) try done_jmps.append(self.gpa, try self.isa_jump_fwd(null));
            continue;
        }
        const mid = nd.lo + (nd.hi - nd.lo) / 2;
        try self.emit_cmp_u64_imm(C.isa_val_reg, sorted[mid].val);
        const j_right = try self.isa_jump_fwd(C.isa_cc_hs);
        assert(sp + 2 <= stack.len);
        stack[sp] = .{ .lo = mid, .hi = nd.hi, .patch = j_right };
        sp += 1;
        stack[sp] = .{ .lo = nd.lo, .hi = mid, .patch = null };
        sp += 1;
    }
    const done_pos = self.a.pos();
    for (done_jmps.items) |p| self.isa_patch_fwd(p, done_pos);
    assert(done_pos > 0);
}

/// Fuses `read_field; push; eq; <branch>` into one compare-and-branch; false if not fusable.
pub fn try_fuse_read_field_eq(
    comptime C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    rf: ir.FieldRead,
) Error!bool {
    assert(i < t.ops.len);
    const f = rf.field;
    if (rf.source != .current or f.int_base != null or f.width == 0 or f.width > 64) {
        return false;
    }
    if (@as(u32, f.offset) + f.width > self.prog.total_bits) return false;
    if (!C.can_fuse(t, i + 1) or !C.can_fuse(t, i + 2) or !C.can_fuse(t, i + 3)) return false;
    if (t.ops[i + 1] != .push or t.ops[i + 2] != .eq or !is_branch_op(t.ops[i + 3])) {
        return false;
    }
    try self.emit_gf(C.isa_cur, f.offset, f.width, C.isa_acc, C.isa_tmp);
    if (f.max_code < ir.mask64(f.width)) {
        try self.emit_cmp_u64_imm(C.isa_acc, f.max_code);
        try self.emit_bail_jcc(t, C.isa_cc_hi);
    }
    const br = t.ops[i + 3];
    if (br != .guard_bail_if_false) try self.flush_cache(t, h);
    try self.emit_cmp_u64_imm(C.isa_acc, t.ops[i + 1].push);
    try self.isa_branch_eq(t, i + 3, br);
    assert(self.a.pos() > 0);
    return true;
}

/// Dispatches the compiled actions: unguarded ones are called directly, guarded ones are
/// grouped into runs that share one extraction and one dispatch.
pub fn emit_expand_actions(
    comptime C: type,
    self: *C,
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
                try self.emit_expand_call(act_offs[i], fails);
                i += 1;
            },
            .guard_mask => |gm| {
                i = try emit_guard_mask_run(C, self, act_offs, act_guards, i, gm.mask, fails);
            },
            .bit_test => |bt| {
                try emit_bit_test_action(C, self, act_offs[i], bt, fails, bails);
                i += 1;
            },
            .field_eq => |fe| {
                i = try emit_field_eq_run(C, self, act_offs, act_guards, i, fe, fails, bails);
            },
        }
    }
    assert(i == act_offs.len);
}

fn emit_bit_test_action(
    comptime C: type,
    self: *C,
    act_off: u32,
    bt: BitTest,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!void {
    assert(act_off < self.a.pos());
    assert(self.lanes >= 1 and (bt.bit >> 6) < self.lanes);
    const j_skip = try self.isa_bit_test_skip(bt);
    var j_skip2: ?u32 = null;
    if (bt.then_fe) |fe| {
        try self.emit_gf(C.isa_cur, fe.off, fe.width, C.isa_acc, C.isa_tmp);
        if (fe.max_code < ir.mask64(fe.width)) {
            try self.emit_cmp_u64_imm(C.isa_acc, fe.max_code);
            try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
        }
        try self.emit_cmp_u64_imm(C.isa_acc, fe.imm);
        j_skip2 = try self.isa_jump_fwd(C.isa_cc_ne);
    }
    try self.emit_expand_call(act_off, fails);
    const end_bt = self.a.pos();
    self.isa_patch_fwd(j_skip, end_bt);
    if (j_skip2) |j2| self.isa_patch_fwd(j2, end_bt);
}

/// Emits a consecutive run of actions guarded by the same `(off, width, max_code)` field:
/// extracts once into `C.isa_val_reg`, then dispatches by jump table, binary search, or
/// compare chain.
fn emit_field_eq_run(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    start_i: usize,
    first: FieldEqGuard,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!usize {
    assert(start_i < act_offs.len and first.width > 0);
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
    try self.emit_gf(C.isa_cur, first.off, first.width, C.isa_val_reg, C.isa_tmp);
    if (first.max_code < ir.mask64(first.width)) {
        try self.emit_cmp_u64_imm(C.isa_val_reg, first.max_code);
        try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
    }
    try emit_val_dispatch(C, self, act_offs, cases.items, fails);
    assert(i > start_i);
    return i;
}

/// Dispatches consecutive `.guard_mask` actions sharing a single-lane mask once via
/// `C.isa_val_reg` (contiguous masks shift into a compact index for O(1) jump-table dispatch).
fn emit_guard_mask_run(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    start_i: usize,
    mask: WordVal,
    fails: *std.ArrayList(u32),
) Error!usize {
    assert(start_i < act_offs.len and self.lanes >= 1);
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
                const off: u16 = @intCast(ln * 64 + tz);
                try self.emit_gf(C.isa_cur, off, wd, C.isa_val_reg, C.isa_tmp);
            } else {
                try self.isa_load_val_masked(ln, m);
            }
            try emit_val_dispatch(C, self, act_offs, cases.items, fails);
            assert(end_i > start_i);
            return end_i;
        }
    }
    const gm = act_guards[start_i].guard_mask;
    var skips: std.ArrayList(u32) = .empty;
    defer skips.deinit(self.gpa);
    try self.emit_mtest_fail(C.isa_cur, gm.mask, gm.val, &skips);
    try self.emit_expand_call(act_offs[start_i], fails);
    const np = self.a.pos();
    for (skips.items) |p| self.isa_patch_fwd(p, np);
    return start_i + 1;
}
