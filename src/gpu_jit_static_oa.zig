//! Forward static-assignment dataflow over loop-free GPU-IR action tapes (T1646).
//! Computes per-PC definitely-assigned (`must_oa`) and possibly-assigned (`may_oa`) bit masks
//! across active lanes, enabling sound `ctx.oa` elision, conflict-check elimination, and
//! register-cached `os` when every reachable path is proven disjoint and total.

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");

const Allocator = std.mem.Allocator;
const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;

pub const StaticOa = struct {
    must_oa: []WordVal = &.{},
    may_oa: []WordVal = &.{},
    must_lg: []u64 = &.{},
    may_lg: []u64 = &.{},
    must_emitted: []bool = &.{},
    elide_oa: bool = false,
    elide_tail: bool = false,
    action_uses_locals: bool = false,
    action_uses_at: bool = false,

    pub fn deinit(self: *StaticOa, gpa: Allocator) void {
        assert(self.must_oa.len == self.may_oa.len);
        assert(self.must_lg.len == self.may_lg.len);
        inline for (.{ "must_oa", "may_oa", "must_lg", "may_lg", "must_emitted" }) |fld| {
            const s = @field(self, fld);
            if (s.len > 0) gpa.free(s);
        }
        self.* = .{};
    }

    pub fn has_facts(self: *const StaticOa, pc: usize) bool {
        assert(self.must_oa.len == self.may_oa.len);
        return pc < self.must_oa.len;
    }
};

fn field_word_mask(lanes: u8, f: ir.Field) WordVal {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(f.width <= 64);
    var out = gpu_ir.word_zero;
    if (f.width == 0) return out;
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    if (ln < lanes) out[ln] = m << sh;
    if (@as(u32, sh) + f.width > 64 and ln + 1 < lanes) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        out[ln + 1] = m >> rem;
    }
    return out;
}

fn bit_word_mask(bit: u16) WordVal {
    assert(bit < 512);
    var out = gpu_ir.word_zero;
    out[bit >> 6] = @as(u64, 1) << @as(u6, @truncate(bit));
    return out;
}

pub fn mask_within(lanes: u8, m: WordVal, sm: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if ((m[ln] & ~sm[ln]) != 0) return false;
    }
    return true;
}

pub fn masks_disjoint(lanes: u8, a: WordVal, b: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if ((a[ln] & b[ln]) != 0) return false;
    }
    return true;
}

pub fn masks_or(lanes: u8, a: WordVal, b: WordVal) WordVal {
    assert(lanes >= 1);
    assert(lanes <= 8);
    var out = gpu_ir.word_zero;
    for (0..lanes) |ln| out[ln] = a[ln] | b[ln];
    return out;
}

fn mask_eql(lanes: u8, a: WordVal, b: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if (a[ln] != b[ln]) return false;
    }
    return true;
}

fn mask_is_zero(lanes: u8, a: WordVal) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if (a[ln] != 0) return false;
    }
    return true;
}

const OaFlow = struct {
    m_oa: WordVal,
    y_oa: WordVal,
    m_lg: u64,
    y_lg: u64,
    m_em: bool,
    falls: bool = true,
};

fn join_oa_flow(lanes: u8, st: *StaticOa, seen: []bool, dst: usize, f: OaFlow) void {
    assert(dst < seen.len);
    assert(st.must_oa.len == seen.len);
    if (!seen[dst]) {
        seen[dst] = true;
        st.must_oa[dst] = f.m_oa;
        st.may_oa[dst] = f.y_oa;
        st.must_lg[dst] = f.m_lg;
        st.may_lg[dst] = f.y_lg;
        st.must_emitted[dst] = f.m_em;
        return;
    }
    for (0..lanes) |ln| {
        st.must_oa[dst][ln] &= f.m_oa[ln];
        st.may_oa[dst][ln] |= f.y_oa[ln];
    }
    st.must_lg[dst] &= f.m_lg;
    st.may_lg[dst] |= f.y_lg;
    st.must_emitted[dst] = st.must_emitted[dst] and f.m_em;
}

fn apply_write_mask(
    lanes: u8,
    sm: WordVal,
    m: WordVal,
    patch: bool,
    f: *OaFlow,
    can_elide: *bool,
) void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    if (!mask_within(lanes, m, sm)) {
        f.falls = false;
        return;
    }
    if (patch) {
        if (!mask_within(lanes, m, f.m_oa)) can_elide.* = false;
    } else if (!masks_disjoint(lanes, f.y_oa, m)) {
        can_elide.* = false;
    }
    f.m_oa = masks_or(lanes, f.m_oa, m);
    f.y_oa = masks_or(lanes, f.y_oa, m);
}

fn step_oa_write(
    prog: *const gpu_ir.GpuProgram,
    lanes: u8,
    op: GpuOp,
    f: *OaFlow,
    can_elide: *bool,
) void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    const sm = prog.state_mask;
    switch (op) {
        .assign_field, .patch_field => |fld| {
            if (fld.width > 64 or @as(u32, fld.offset) + fld.width > prog.total_bits) {
                f.falls = false;
                return;
            }
            apply_write_mask(
                lanes,
                sm,
                field_word_mask(lanes, fld),
                op == .patch_field,
                f,
                can_elide,
            );
            if (f.falls) {
                if (fld.assignment) |a| {
                    f.m_lg |= @as(u64, 1) << a;
                    f.y_lg |= @as(u64, 1) << a;
                }
            }
        },
        .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| {
            if (b >= prog.total_bits) {
                f.falls = false;
                return;
            }
            const patch = op == .patch_bit_set or op == .patch_bit_clear;
            apply_write_mask(lanes, sm, bit_word_mask(b), patch, f, can_elide);
        },
        .unchanged, .write_zero_mask => |m| apply_write_mask(lanes, sm, m, false, f, can_elide),
        .copy_unchanged => |cu| {
            apply_write_mask(lanes, sm, cu.mask, false, f, can_elide);
            if (f.falls) {
                f.m_lg |= cu.logical;
                f.y_lg |= cu.logical;
            }
        },
        .mark_assigned => |a| {
            f.m_lg |= @as(u64, 1) << a;
            f.y_lg |= @as(u64, 1) << a;
        },
        else => unreachable,
    }
}

fn step_oa_read(
    prog: *const gpu_ir.GpuProgram,
    lanes: u8,
    op: GpuOp,
    f: *const OaFlow,
    can_elide: *bool,
) void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    switch (op) {
        .read_next_bit => |b| if (b < prog.total_bits and
            !mask_within(lanes, bit_word_mask(b), f.m_oa))
        {
            can_elide.* = false;
        },
        .read_field => |rf| if (rf.source == .next) {
            const fld = rf.field;
            if (fld.width > 0 and fld.width <= 64 and
                @as(u32, fld.offset) + fld.width <= prog.total_bits)
            {
                if (!mask_within(lanes, field_word_mask(lanes, fld), f.m_oa)) can_elide.* = false;
            } else if (fld.width == 0) {
                if (fld.assignment) |a| {
                    if ((f.m_lg & (@as(u64, 1) << a)) == 0) can_elide.* = false;
                }
            }
        },
        else => unreachable,
    }
}

fn step_oa_op(
    prog: *const gpu_ir.GpuProgram,
    lanes: u8,
    op: GpuOp,
    f: *OaFlow,
    st: *StaticOa,
    can_elide: *bool,
) void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    switch (op) {
        .load_local, .store_local => st.action_uses_locals = true,
        .at, .save_at => st.action_uses_at = true,
        .assign_field,
        .patch_field,
        .or_bit,
        .clear_bit,
        .patch_bit_set,
        .patch_bit_clear,
        .unchanged,
        .write_zero_mask,
        .copy_unchanged,
        .mark_assigned,
        => step_oa_write(prog, lanes, op, f, can_elide),
        .read_next_bit, .read_field => step_oa_read(prog, lanes, op, f, can_elide),
        .emit_state, .emit_state_mult => {
            if (!mask_eql(lanes, f.m_oa, prog.state_mask)) can_elide.* = false;
            if ((f.m_lg & prog.required_assignments) != prog.required_assignments) {
                can_elide.* = false;
            }
            if (op == .emit_state) f.m_em = true;
        },
        .seq_tail,
        .seq_append,
        .seq_copy,
        .except_update,
        .patch_bit_set_dyn,
        .host_write_place,
        .host_eval_scalar,
        => {
            can_elide.* = false;
            f.m_oa = gpu_ir.word_zero;
            f.y_oa = prog.state_mask;
            f.m_lg = 0;
            f.y_lg = std.math.maxInt(u64);
        },
        .seq_len, .seq_head, .seq_index => |r| if (r.source == .next) {
            can_elide.* = false;
        },
        .fcn_index => |r| if (r.source == .next) {
            can_elide.* = false;
        },
        .bail => f.falls = false,
        else => {},
    }
}

/// Forward dataflow over a loop-free action tape giving `must_oa`/`may_oa` per PC and
/// whole-tape `elide_oa`/`elide_tail` flags.
pub fn analyze_static_oa(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    lanes: u8,
    ops: []const GpuOp,
    in_h: []const i32,
    bail_at: ?[]const bool,
    entry: u32,
    has_loops: bool,
) Error!StaticOa {
    assert(ops.len > 0);
    assert(in_h.len == ops.len + 1);
    if (has_loops or entry > ops.len) return .{};
    const n = ops.len;
    var st: StaticOa = .{
        .must_oa = try gpa.alloc(WordVal, n + 1),
        .may_oa = try gpa.alloc(WordVal, n + 1),
        .must_lg = try gpa.alloc(u64, n + 1),
        .may_lg = try gpa.alloc(u64, n + 1),
        .must_emitted = try gpa.alloc(bool, n + 1),
    };
    errdefer st.deinit(gpa);
    @memset(st.must_oa, gpu_ir.word_zero);
    @memset(st.may_oa, prog.state_mask);
    @memset(st.must_lg, 0);
    @memset(st.may_lg, std.math.maxInt(u64));
    @memset(st.must_emitted, false);

    const seen = try gpa.alloc(bool, n + 1);
    defer gpa.free(seen);
    @memset(seen, false);
    seen[entry] = true;
    st.may_oa[entry] = gpu_ir.word_zero;
    st.may_lg[entry] = 0;

    var can_elide = true;
    for (entry..n) |pc| {
        if (in_h[pc] < 0 or !seen[pc]) continue;
        if (bail_at) |ba| if (ba[pc]) continue;
        var f: OaFlow = .{
            .m_oa = st.must_oa[pc],
            .y_oa = st.may_oa[pc],
            .m_lg = st.must_lg[pc],
            .y_lg = st.may_lg[pc],
            .m_em = st.must_emitted[pc],
        };
        const op = ops[pc];
        step_oa_op(prog, lanes, op, &f, &st, &can_elide);
        if (!f.falls) continue;
        switch (op) {
            .jump => |tgt| if (tgt > pc and tgt <= n) join_oa_flow(lanes, &st, seen, tgt, f),
            .jump_if_false, .jump_if_true => |tgt| {
                if (tgt > pc and tgt <= n) join_oa_flow(lanes, &st, seen, tgt, f);
                join_oa_flow(lanes, &st, seen, pc + 1, f);
            },
            else => join_oa_flow(lanes, &st, seen, pc + 1, f),
        }
    }
    const end_dead = in_h[n] < 0 or !seen[n];
    const end_clean = end_dead or st.must_emitted[n] or
        (mask_is_zero(lanes, st.may_oa[n]) and st.may_lg[n] == 0);
    st.elide_tail = end_clean;
    if (!end_clean) can_elide = false;
    st.elide_oa = can_elide;
    return st;
}

test "gpu_jit_static_oa: proves disjoint writes and rejects double-assign, patch, mult" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};
    const f_lo: ir.Field = .{ .offset = 0, .width = 4, .max_code = 15 };
    const f_hi: ir.Field = .{ .offset = 4, .width = 4, .max_code = 15 };

    // 1. Clean branching action writing disjoint full state_mask -> elide_oa == true.
    const ok_ops = [_]GpuOp{
        .{ .read_bit = 0 },
        .{ .jump_if_false = 5 },
        .{ .push = 1 },
        .{ .assign_field = f_lo },
        .{ .jump = 6 },
        .{ .unchanged = .{ 0x0f, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .unchanged = .{ 0xf0, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .push = 2 },
        .{ .patch_field = f_hi },
        .{ .read_next_bit = 0 },
        .drop,
        .emit_state,
    };
    const in_h_ok = [_]i32{ 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0 };
    const prog_ok = common.test_prog(
        "Ok",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &ok_ops,
    );
    var st_ok = try analyze_static_oa(gpa, &prog_ok, 1, &ok_ops, &in_h_ok, null, 0, false);
    defer st_ok.deinit(gpa);
    try testing.expect(st_ok.elide_oa);
    try testing.expect(st_ok.elide_tail);

    // 2. Double assignment of f_lo MUST disable elide_oa (dynamic conflict check must run).
    const dup_ops = [_]GpuOp{
        .{ .push = 1 },
        .{ .assign_field = f_lo },
        .{ .push = 2 },
        .{ .assign_field = f_lo },
        .{ .unchanged = .{ 0xf0, 0, 0, 0, 0, 0, 0, 0 } },
        .emit_state,
    };
    const in_h_dup = [_]i32{ 0, 1, 0, 1, 0, 0, 0 };
    var st_dup = try analyze_static_oa(gpa, &prog_ok, 1, &dup_ops, &in_h_dup, null, 0, false);
    defer st_dup.deinit(gpa);
    try testing.expect(!st_dup.elide_oa);

    // 3. Patch of unassigned field MUST disable elide_oa (dynamic bail must run).
    const patch_ops = [_]GpuOp{
        .{ .push = 1 },
        .{ .patch_field = f_lo },
        .{ .unchanged = .{ 0xf0, 0, 0, 0, 0, 0, 0, 0 } },
        .emit_state,
    };
    const in_h_p = [_]i32{ 0, 1, 0, 0, 0 };
    var st_p = try analyze_static_oa(gpa, &prog_ok, 1, &patch_ops, &in_h_p, null, 0, false);
    defer st_p.deinit(gpa);
    try testing.expect(!st_p.elide_oa);

    // 4. emit_state_mult does NOT prove must_emitted (mult==0 can skip emit_count++).
    const mult_ops = [_]GpuOp{
        .{ .unchanged = .{ 0xff, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .push = 0 },
        .emit_state_mult,
    };
    const in_h_m = [_]i32{ 0, 0, 1, 0 };
    var st_m = try analyze_static_oa(gpa, &prog_ok, 1, &mult_ops, &in_h_m, null, 0, false);
    defer st_m.deinit(gpa);
    try testing.expect(!st_m.elide_oa);
    try testing.expect(!st_m.elide_tail);
}

fn test_run_act_w128(
    gpa: Allocator,
    ops: []const GpuOp,
    check_sim: bool,
) !@import("gpu_jit_tests_ops.zig").JitRunStats {
    const testing = std.testing;
    const ops_t = @import("gpu_jit_tests_ops.zig");
    const gpu_sim = @import("gpu_sim.zig");
    assert(ops.len > 0);
    const sm: WordVal = .{ 0xff, 0x0f, 0, 0, 0, 0, 0, 0 };
    const init_s = [_]WordVal{.{ 0x01, 0x02, 0, 0, 0, 0, 0, 0 }};
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = @intCast(ops.len) },
        .action_id = 0,
    }};
    var prog = ops_t.test_base_prog(.w128, 68, sm);
    prog.ops = ops;
    prog.init_states = &init_s;
    prog.actions = &acts;
    const jit_r = try ops_t.test_run_jit_bfs(gpa, &prog, false, null, null);
    if (check_sim) {
        const sim_r = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
        try testing.expectEqual(@as(c_int, 0), jit_r.status);
        try testing.expectEqual(sim_r.distinct, jit_r.distinct);
        try testing.expectEqual(sim_r.generated, jit_r.generated);
    }
    return jit_r;
}

test "gpu_jit_static_oa: native parity on os_in_regs, double-assign equal/diff, uninit patch" {
    const jit_a64 = @import("gpu_jit_a64.zig");
    if (comptime !jit_a64.supported) return error.SkipZigTest;
    const testing = std.testing;
    const aot = @import("aot.zig");
    const gpa = testing.allocator;

    const f_lo: ir.Field = .{ .offset = 0, .width = 4, .max_code = 15 };
    const f_hi: ir.Field = .{ .offset = 4, .width = 4, .max_code = 15 };
    const f_l1: ir.Field = .{ .offset = 64, .width = 4, .max_code = 15 };
    const rest: WordVal = .{ 0xf0, 0x0f, 0, 0, 0, 0, 0, 0 };

    // A: os_in_regs + unchanged + patch_field + patch_bit_set + read_next_bit + read_field(.next).
    const clean_ops = [_]GpuOp{
        .{ .unchanged = rest },
        .{ .read_field = .{ .source = .current, .field = f_lo } },
        .{ .push = 1 },
        .int_add,
        .{ .push = 3 },
        .int_mod,
        .{ .assign_field = f_lo },
        .{ .patch_bit_set = 64 },
        .{ .read_next_bit = 64 },
        .{ .jump_if_false = 14 },
        .{ .read_field = .{ .source = .next, .field = f_l1 } },
        .{ .patch_field = f_hi },
        .emit_state,
        .{ .jump = 14 },
    };
    _ = try test_run_act_w128(gpa, &clean_ops, true);

    // B: Double-assign with EQUAL values must succeed (not bail).
    const eq_ops = [_]GpuOp{
        .{ .push = 5 },
        .{ .assign_field = f_lo },
        .{ .push = 5 },
        .{ .assign_field = f_lo },
        .{ .unchanged = rest },
        .emit_state,
    };
    _ = try test_run_act_w128(gpa, &eq_ops, true);

    // C: Double-assign with DIFFERENT values must bail cleanly.
    const diff_ops = [_]GpuOp{
        .{ .push = 5 },
        .{ .assign_field = f_lo },
        .{ .push = 6 },
        .{ .assign_field = f_lo },
        .{ .unchanged = rest },
        .emit_state,
    };
    try testing.expectEqual(aot.status_bail, (try test_run_act_w128(gpa, &diff_ops, false)).status);

    // D: Patch of unassigned field must bail cleanly.
    const uninit_ops = [_]GpuOp{
        .{ .push = 5 },
        .{ .patch_field = f_lo },
        .{ .unchanged = rest },
        .emit_state,
    };
    try testing.expectEqual(
        aot.status_bail,
        (try test_run_act_w128(gpa, &uninit_ops, false)).status,
    );
}
