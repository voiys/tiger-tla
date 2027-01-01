//! Split-conjunct invariant execution plan with branchless guard tables, inline body checks,
//! inner `guard => (A /\ B)` distribution, and bit-diff dirty tracking.
//!
//! Splits pure error-free bytecode invariants (via iterative CFG cut-point analysis) and `.program`
//! RPN invariants (at top-level `.and_`) into up to 64 independent conjuncts, compiles only
//! non-inline split conjuncts into native `PredFn`s, folds frequent leading guards into branchless
//! `GuardField` lookup tables, evaluates trivial single-field bodies inline, and maps changed state
//! bits via `bit_to_conj[512]`. Invariants that may error are NEVER split and stay `always_check`.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const kleene = @import("gpu_lower_rules_kleene.zig");
const opt = @import("gpu_jit_inv_plan_opt.zig");
const rt_fields = @import("gpu_jit_rt_fields.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const Allocator = std.mem.Allocator;
const GpuOp = gpu_ir.GpuOp;
const GpuProgram = gpu_ir.GpuProgram;
const JitProg = rt_types.JitProg;
const PredFn = rt_types.PredFn;
const WordVal = gpu_ir.WordVal;
const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const InlineGuard = opt.InlineGuard;
pub const GuardField = opt.GuardField;
const max_conj = opt.max_conj;
const max_tape_ops = opt.max_tape_ops;
const max_guard_fields = opt.max_guard_fields;

pub const InvPlan = struct {
    conj_count: u8 = 0,
    orig_count: u8 = 0,
    n_gf: u8 = 0,
    all_conj_mask: u64 = 0,
    always_check_mask: u64 = 0,
    inline_body_mask: u64 = 0,
    wide_body_mask: u64 = 0,
    extra_guard_mask: u64 = 0,
    inline_extra_guard_mask: u64 = 0,
    pure_conj_mask: u64 = 0,
    orig_lut: [16]u64 = @splat(0),
    gfs: [max_guard_fields]GuardField = @splat(.{}),
    bodies: [max_conj]InlineGuard = @splat(.{}),
    guards: [max_conj]InlineGuard = @splat(.{}),
    conj_fns: [max_conj]PredFn = undefined,
    conj_to_orig: [max_conj]i32 = @splat(0),
    orig_to_conj: [max_conj]u64 = @splat(0),
    bit_to_conj: [512]u64 = @splat(0),
    compiled: ?JitProg = null,

    pub fn deinit(self: *InvPlan, Jit: type, gpa: Allocator) void {
        assert(self.conj_count <= max_conj);
        assert(self.orig_count <= max_conj);
        if (self.compiled) |*jp| {
            if (comptime @hasDecl(Jit, "deinit_prog")) {
                Jit.deinit_prog(jp, gpa);
            } else {
                jp.deinit(gpa);
            }
        }
        self.* = undefined;
    }

    pub inline fn orig_mask_to_conj(self: *const InvPlan, orig_im: u64) u64 {
        comptime assert(max_conj == 64);
        assert(self.conj_count <= max_conj);
        if (orig_im == gpu_ir.all_invariants) return self.all_conj_mask;
        if (self.orig_count <= 4) return self.orig_lut[@intCast(orig_im & 15)];
        var out: u64 = 0;
        var m = orig_im;
        while (m != 0) {
            const b: usize = @ctz(m);
            m &= m - 1;
            if (b < self.orig_count) out |= self.orig_to_conj[b];
        }
        return out;
    }

    inline fn gf_entry(gf: *const GuardField, comptime L: usize, st: [*]const u64) u64 {
        comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
        assert(gf.width <= opt.gf_max_width);
        const v: usize = if (comptime L == 1)
            @intCast((st[0] >> gf.shift_u6) & gf.wmask)
        else
            @intCast(opt.read_bits_lanes(L, st, gf.off, gf.width));
        return gf.active[v];
    }

    pub inline fn active_mask(self: *const InvPlan, comptime L: usize, st: [*]const u64) u64 {
        comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
        assert(self.n_gf <= max_guard_fields);
        return switch (self.n_gf) {
            0 => self.all_conj_mask,
            1 => self.all_conj_mask & gf_entry(&self.gfs[0], L, st),
            2 => self.all_conj_mask &
                gf_entry(&self.gfs[0], L, st) &
                gf_entry(&self.gfs[1], L, st),
            3 => self.all_conj_mask &
                gf_entry(&self.gfs[0], L, st) &
                gf_entry(&self.gfs[1], L, st) &
                gf_entry(&self.gfs[2], L, st),
            else => self.all_conj_mask &
                gf_entry(&self.gfs[0], L, st) &
                gf_entry(&self.gfs[1], L, st) &
                gf_entry(&self.gfs[2], L, st) &
                gf_entry(&self.gfs[3], L, st),
        };
    }

    pub inline fn dirty_mask(
        self: *const InvPlan,
        comptime L: usize,
        cur: [*]const u64,
        st: [*]const u64,
    ) u64 {
        comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
        assert(self.conj_count <= max_conj);
        var dirty = self.always_check_mask;
        inline for (0..L) |ln| {
            var d = st[ln] ^ cur[ln];
            while (d != 0) {
                const bit: usize = ln * 64 + @as(usize, @ctz(d));
                d &= d - 1;
                dirty |= self.bit_to_conj[bit];
            }
        }
        return dirty;
    }

    /// Builds a split-conjunct plan for `main_jp`, or returns `null` if no splitting/guarding
    /// applies or on unsupported targets (WASM/freestanding).
    pub fn build(
        Jit: type,
        gpa: Allocator,
        main_jp: *const JitProg,
    ) error{OutOfMemory}!?InvPlan {
        if (comptime is_wasm_or_freestanding or !Jit.supported) {
            return null;
        }
        const prog = main_jp.prog;
        assert(prog.vars.len > 0);
        assert(prog.total_bits <= 512);
        if (prog.invariants.len == 0 or prog.invariants.len > max_conj) return null;
        if (main_jp.inv_fns.len != prog.invariants.len) return null;

        var bld: PlanBuilder = .{ .gpa = gpa, .prog = prog, .main_jp = main_jp };
        defer bld.deinit();
        return try bld.finish(Jit);
    }
};

// ========================================================================= Builder

const ConjSpec = struct {
    orig_idx: u8,
    read_mask: ?WordVal,
    always_check: bool,
    pure_compiled: bool,
    guard: InlineGuard = .{},
    guard2: InlineGuard = .{},
    body: InlineGuard = .{},
    /// `null` means reuse `main_jp.inv_fns[orig_idx]` (or `body.kind != 0`); else `split_invs[i]`.
    compiled_slot: ?u8 = null,
};

const PlanBuilder = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    main_jp: *const JitProg,
    specs: [max_conj]ConjSpec = undefined,
    spec_len: usize = 0,
    split_ops: std.ArrayList(GpuOp) = .empty,
    split_invs: std.ArrayList(gpu_ir.GpuInvariant) = .empty,
    improved: bool = false,

    fn deinit(self: *PlanBuilder) void {
        assert(self.spec_len <= max_conj);
        assert(self.split_invs.items.len <= max_conj);
        self.split_ops.deinit(self.gpa);
        self.split_invs.deinit(self.gpa);
    }

    fn finish(self: *PlanBuilder, Jit: type) error{OutOfMemory}!?InvPlan {
        assert(self.prog.invariants.len <= max_conj);
        assert(self.spec_len == 0);
        for (self.prog.invariants, 0..) |inv, orig_i| {
            const rem_orig = self.prog.invariants.len - 1 - orig_i;
            const budget = max_conj - self.spec_len - rem_orig;
            if (!try self.add_invariant(@intCast(orig_i), inv, budget)) return null;
        }
        if (!self.improved or self.spec_len == 0) return null;
        return try self.materialize(Jit);
    }

    fn add_invariant(
        self: *PlanBuilder,
        orig_i: u8,
        inv: gpu_ir.GpuInvariant,
        budget: usize,
    ) error{OutOfMemory}!bool {
        assert(budget >= 1);
        assert(self.spec_len + budget <= max_conj);
        if (inv.fast) |fp| {
            if (fp == .program and try self.try_split_rpn(orig_i, fp.program, budget)) {
                return true;
            }
            return self.add_unsplit(orig_i, inv);
        }
        if (inv.ops.len > 0 and inv.ops.start <= self.prog.ops.len and
            inv.ops.len <= self.prog.ops.len - inv.ops.start)
        {
            const ops = self.prog.ops[inv.ops.start..][0..inv.ops.len];
            const may_err = kleene.tape_may_error_bounds(
                self.gpa,
                ops,
                self.prog.functions,
                self.prog.values,
                self.prog.total_bits,
                self.prog.trusted_domains,
            );
            if (!may_err) {
                if (try self.try_split_tape(orig_i, ops, budget)) return true;
                return self.add_pure_unsplit(orig_i, ops, inv);
            }
        }
        return self.add_unsplit(orig_i, inv);
    }

    fn add_unsplit(self: *PlanBuilder, orig_i: u8, inv: gpu_ir.GpuInvariant) bool {
        assert(self.spec_len < max_conj);
        assert(orig_i < self.prog.invariants.len);
        const rm: ?WordVal = if (inv.has_read_mask and !inv.may_error) inv.read_mask else null;
        var g: InlineGuard = .{};
        var b: InlineGuard = .{};
        if (inv.fast) |fp| {
            if (fp == .program and !inv.may_error) {
                const rg = fp.program;
                if (rg.len > 0 and rg.start <= self.prog.pred_ops.len and
                    rg.len <= self.prog.pred_ops.len - rg.start)
                {
                    const ri = opt.extract_rpn_inline(
                        self.prog,
                        self.prog.pred_ops[rg.start..][0..rg.len],
                    );
                    g = ri.guard;
                    b = ri.body;
                }
            }
        }
        if (g.kind != 0 or b.kind != 0) self.improved = true;
        self.specs[self.spec_len] = .{
            .orig_idx = orig_i,
            .read_mask = rm,
            .always_check = rm == null,
            .pure_compiled = false,
            .guard = g,
            .body = b,
        };
        self.spec_len += 1;
        return true;
    }

    fn add_pure_unsplit(
        self: *PlanBuilder,
        orig_i: u8,
        ops: []const GpuOp,
        inv: gpu_ir.GpuInvariant,
    ) bool {
        assert(self.spec_len < max_conj);
        assert(ops.len > 0);
        const rm = tape_read_mask(self.prog, ops) orelse
            (if (inv.has_read_mask) inv.read_mask else null);
        const gm = opt.parse_guard_at(self.prog, ops, 0);
        const body_sl = opt.extract_body_slice(ops, gm.next_pc, gm.guard.kind != 0);
        const body = if (body_sl) |bs| opt.match_inline_body(self.prog, bs) else InlineGuard{};
        const g2 = if (gm.guard.kind != 0 and body.kind == 0)
            opt.parse_guard_at(self.prog, ops, gm.next_pc).guard
        else
            InlineGuard{};
        if (gm.guard.kind != 0 or body.kind != 0) self.improved = true;
        self.specs[self.spec_len] = .{
            .orig_idx = orig_i,
            .read_mask = rm,
            .always_check = rm == null,
            .pure_compiled = false,
            .guard = gm.guard,
            .guard2 = g2,
            .body = body,
        };
        self.spec_len += 1;
        return true;
    }

    fn try_split_rpn(
        self: *PlanBuilder,
        orig_i: u8,
        rg: ir.Range,
        budget: usize,
    ) error{OutOfMemory}!bool {
        assert(budget >= 1);
        if (rg.len == 0 or rg.start > self.prog.pred_ops.len or
            rg.len > self.prog.pred_ops.len - rg.start) return false;
        const slice = self.prog.pred_ops[rg.start..][0..rg.len];
        var parts: [max_conj]kleene.RpnSlice = undefined;
        const n = kleene.split_rpn_conjuncts(slice, &parts);
        if (n < 2 or n > budget) return false;
        const wk = self.prog.word_kind;
        var masks: [max_conj]WordVal = undefined;
        for (parts[0..n], 0..) |p, pi| {
            var rm = gpu_ir.word_zero;
            for (slice[p.lo..p.hi]) |po| {
                if (po != .test_) continue;
                if (kleene.pred_test_may_error(
                    po.test_,
                    self.prog.trusted_domains,
                    self.prog.total_bits,
                )) return false;
                const tm = kleene.pred_test_read_mask(po.test_) orelse return false;
                rm = gpu_ir.word_or(wk, rm, tm);
            }
            masks[pi] = rm;
        }
        for (parts[0..n], 0..) |p, pi| {
            const ri = opt.extract_rpn_inline(self.prog, slice[p.lo..p.hi]);
            var slot: ?u8 = null;
            if (ri.body.kind == 0) {
                const sub_rg: ir.Range = .{
                    .start = rg.start + @as(u32, @intCast(p.lo)),
                    .len = @intCast(p.hi - p.lo),
                };
                slot = @intCast(self.split_invs.items.len);
                try self.split_invs.append(self.gpa, .{
                    .name = self.prog.invariants[orig_i].name,
                    .ops = .{},
                    .fast = .{ .program = sub_rg },
                    .read_mask = masks[pi],
                    .has_read_mask = true,
                    .may_error = false,
                });
            }
            self.specs[self.spec_len] = .{
                .orig_idx = orig_i,
                .read_mask = masks[pi],
                .always_check = false,
                .pure_compiled = slot != null,
                .guard = ri.guard,
                .body = ri.body,
                .compiled_slot = slot,
            };
            self.spec_len += 1;
        }
        self.improved = true;
        return true;
    }

    fn append_compiled_tape(
        self: *PlanBuilder,
        orig_i: u8,
        tp: []const GpuOp,
        rm: ?WordVal,
    ) error{OutOfMemory}!u8 {
        assert(tp.len > 0);
        assert(self.split_invs.items.len < max_conj);
        const start: u32 = @intCast(self.split_ops.items.len);
        try self.split_ops.appendSlice(self.gpa, tp);
        const slot: u8 = @intCast(self.split_invs.items.len);
        try self.split_invs.append(self.gpa, .{
            .name = self.prog.invariants[orig_i].name,
            .ops = .{ .start = start, .len = @intCast(tp.len) },
            .fast = null,
            .read_mask = rm orelse gpu_ir.word_zero,
            .has_read_mask = rm != null,
            .may_error = false,
        });
        return slot;
    }

    fn try_append_guarded_subsplit(
        self: *PlanBuilder,
        orig_i: u8,
        tp: []const GpuOp,
        gm: opt.GuardMatch,
        rem_budget: usize,
    ) error{OutOfMemory}!bool {
        assert(gm.guard.kind != 0);
        if (rem_budget < 2) return false;
        const rel = (try opt.relocate_guarded_body(self.gpa, tp, gm.next_pc)) orelse return false;
        defer self.gpa.free(rel);
        var subs: std.ArrayList([]GpuOp) = .empty;
        defer {
            for (subs.items) |s| self.gpa.free(s);
            subs.deinit(self.gpa);
        }
        try split_tape_worklist(self.gpa, rel, rem_budget, &subs);
        if (subs.items.len < 2 or subs.items.len > rem_budget) return false;
        const g1_rm = gm.guard.read_mask();
        const wk = self.prog.word_kind;
        for (subs.items) |sub_tp| {
            const sub_rm: ?WordVal = if (tape_read_mask(self.prog, sub_tp)) |sm|
                gpu_ir.word_or(wk, g1_rm, sm)
            else
                null;
            const g2m = opt.parse_guard_at(self.prog, sub_tp, 0);
            const sub_body = if (g2m.guard.kind == 0) blk: {
                const bs = opt.extract_body_slice(sub_tp, 0, false);
                break :blk if (bs) |s| opt.match_inline_body(self.prog, s) else InlineGuard{};
            } else InlineGuard{};
            const slot: ?u8 = if (sub_body.kind == 0)
                try self.append_compiled_tape(orig_i, sub_tp, sub_rm)
            else
                null;
            self.specs[self.spec_len] = .{
                .orig_idx = orig_i,
                .read_mask = sub_rm,
                .always_check = sub_rm == null,
                .pure_compiled = slot != null,
                .guard = gm.guard,
                .guard2 = g2m.guard,
                .body = sub_body,
                .compiled_slot = slot,
            };
            self.spec_len += 1;
        }
        return true;
    }

    fn try_split_tape(
        self: *PlanBuilder,
        orig_i: u8,
        orig_ops: []const GpuOp,
        budget: usize,
    ) error{OutOfMemory}!bool {
        assert(budget >= 1);
        assert(orig_ops.len > 0);
        if (budget < 2 or orig_ops.len > max_tape_ops) return false;
        var out_tapes: std.ArrayList([]GpuOp) = .empty;
        defer {
            for (out_tapes.items) |tp| self.gpa.free(tp);
            out_tapes.deinit(self.gpa);
        }
        try split_tape_worklist(self.gpa, orig_ops, budget, &out_tapes);
        if (out_tapes.items.len < 2 or out_tapes.items.len > budget) return false;
        const limit_end = self.spec_len + budget;
        for (out_tapes.items, 0..) |tp, ti| {
            const rem_others = out_tapes.items.len - 1 - ti;
            const sub_budget = limit_end - self.spec_len - rem_others;
            const gm = opt.parse_guard_at(self.prog, tp, 0);
            if (gm.guard.kind != 0 and
                try self.try_append_guarded_subsplit(orig_i, tp, gm, sub_budget))
            {
                continue;
            }
            const rm = tape_read_mask(self.prog, tp);
            const bs = opt.extract_body_slice(tp, gm.next_pc, gm.guard.kind != 0);
            const body = if (bs) |s| opt.match_inline_body(self.prog, s) else InlineGuard{};
            const g2 = if (gm.guard.kind != 0 and body.kind == 0)
                opt.parse_guard_at(self.prog, tp, gm.next_pc).guard
            else
                InlineGuard{};
            const slot: ?u8 = if (body.kind == 0)
                try self.append_compiled_tape(orig_i, tp, rm)
            else
                null;
            self.specs[self.spec_len] = .{
                .orig_idx = orig_i,
                .read_mask = rm,
                .always_check = rm == null,
                .pure_compiled = slot != null,
                .guard = gm.guard,
                .guard2 = g2,
                .body = body,
                .compiled_slot = slot,
            };
            self.spec_len += 1;
        }
        self.improved = true;
        return true;
    }

    fn fill_orig_lut(plan: *InvPlan) void {
        assert(plan.orig_count <= max_conj);
        assert(plan.conj_count <= max_conj);
        for (0..16) |mi| {
            var lut: u64 = 0;
            for (0..4) |bi| {
                if (((mi >> @intCast(bi)) & 1) != 0 and bi < plan.orig_count) {
                    lut |= plan.orig_to_conj[bi];
                }
            }
            plan.orig_lut[mi] = lut;
        }
    }

    fn materialize(self: *PlanBuilder, Jit: type) error{OutOfMemory}!?InvPlan {
        assert(self.spec_len > 0);
        assert(self.spec_len <= max_conj);
        var compiled_jp: ?JitProg = null;
        if (self.split_invs.items.len > 0) {
            compiled_jp = (try compile_split_invs(
                Jit,
                self.gpa,
                self.prog,
                self.split_ops.items,
                self.split_invs.items,
            )) orelse return null;
        }
        var plan: InvPlan = .{
            .conj_count = @intCast(self.spec_len),
            .orig_count = @intCast(self.prog.invariants.len),
            .all_conj_mask = ir.mask64(@intCast(self.spec_len)),
            .compiled = compiled_jp,
        };
        var g1s: [max_conj]InlineGuard = @splat(.{});
        var g2s: [max_conj]InlineGuard = @splat(.{});
        const total_bits = @min(@as(usize, self.prog.total_bits), 512);
        for (self.specs[0..self.spec_len], 0..) |sp, ci| {
            const cbit: u64 = @as(u64, 1) << @intCast(ci);
            plan.conj_fns[ci] = if (sp.compiled_slot) |slot|
                plan.compiled.?.inv_fns[slot]
            else
                self.main_jp.inv_fns[sp.orig_idx];
            if (sp.pure_compiled) plan.pure_conj_mask |= cbit;
            if (sp.body.kind != 0) {
                const cb = sp.body.canonicalize();
                plan.bodies[ci] = cb;
                plan.inline_body_mask |= cbit;
                if (cb.kind != 1) plan.wide_body_mask |= cbit;
            }
            g1s[ci] = sp.guard;
            g2s[ci] = sp.guard2;
            plan.conj_to_orig[ci] = sp.orig_idx;
            plan.orig_to_conj[sp.orig_idx] |= cbit;
            if (sp.always_check or sp.read_mask == null) {
                plan.always_check_mask |= cbit;
            } else {
                const rm = sp.read_mask.?;
                for (0..total_bits) |b| {
                    if (((rm[b >> 6] >> @as(u6, @truncate(b))) & 1) != 0) {
                        plan.bit_to_conj[b] |= cbit;
                    }
                }
            }
        }
        fill_orig_lut(&plan);
        opt.build_guard_fields(
            g1s[0..self.spec_len],
            g2s[0..self.spec_len],
            plan.inline_body_mask,
            plan.all_conj_mask,
            &plan.gfs,
            &plan.n_gf,
            &plan.guards,
            &plan.extra_guard_mask,
            &plan.inline_extra_guard_mask,
        );
        return plan;
    }
};

fn compile_split_invs(
    Jit: type,
    gpa: Allocator,
    prog: *const GpuProgram,
    ops: []const GpuOp,
    invs: []const gpu_ir.GpuInvariant,
) error{OutOfMemory}!?JitProg {
    assert(invs.len > 0);
    assert(invs.len <= max_conj);
    const dummy_rules = [_]gpu_ir.GpuBitRule{.{
        .guard_mask = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        .guard_val = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        .write_keep = prog.state_mask,
        .write_set = gpu_ir.word_zero,
        .check_inv_mask = 0,
        .action_id = 0,
    }};
    var sub = prog.*;
    sub.ops = ops;
    sub.invariants = invs;
    sub.actions = &.{};
    sub.bit_rules = &dummy_rules;
    sub.delta_rules = &.{};
    sub.init_states = &.{};
    sub.constraints = null;
    sub.constraints_fast = null;
    sub.state_domain = null;
    sub.implied_actions = &.{};
    sub.symmetry = null;
    sub.except_invs = &.{};
    sub.view = null;
    sub.host_regions = &.{};
    var jp = Jit.compile_with_sym(gpa, &sub, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return null,
    };
    jp.prog = prog;
    assert(jp.inv_fns.len == invs.len);
    return jp;
}

// ========================================================================= CFG Cut-Point Splitter

fn compute_stack_heights(ops: []const GpuOp, in_h: []i32) bool {
    assert(in_h.len == ops.len + 1);
    assert(ops.len <= max_tape_ops + 4);
    @memset(in_h, -1);
    in_h[0] = 0;
    for (ops, 0..) |op, pc| {
        const h = in_h[pc];
        if (h < 0) return false;
        switch (op) {
            .jump => |tgt| {
                if (tgt <= pc or tgt > ops.len) return false;
                if (!merge_h(in_h, tgt, h)) return false;
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (h < 1 or tgt <= pc or tgt > ops.len) return false;
                if (!merge_h(in_h, tgt, h - 1)) return false;
                if (!merge_h(in_h, pc + 1, h - 1)) return false;
            },
            .loop_int,
            .loop_idx,
            .loop_set_bit,
            .loop_end,
            .load_local,
            .store_local,
            .at,
            .save_at,
            .bail,
            .guard_bail_if_false,
            .host_eval_scalar,
            => return false,
            else => {
                const eff = common.stack_effect(op);
                if (h < eff.pop) return false;
                const hn = h - eff.pop + eff.push;
                if (hn > common.max_stack) return false;
                if (!merge_h(in_h, pc + 1, hn)) return false;
            },
        }
    }
    return in_h[ops.len] == 1;
}

fn merge_h(in_h: []i32, tgt: usize, h: i32) bool {
    assert(tgt < in_h.len);
    assert(h >= 0);
    if (in_h[tgt] < 0) {
        in_h[tgt] = h;
        return true;
    }
    return in_h[tgt] == h;
}

fn jump_tgt(op: GpuOp) ?u32 {
    assert(@backingInt(op) < 128);
    if (op == .jump) assert(op.jump <= max_tape_ops + 8);
    return switch (op) {
        .jump, .jump_if_false, .jump_if_true => |t| t,
        else => null,
    };
}

fn rewrite_jump(op: GpuOp, new_tgt: u32) GpuOp {
    assert(new_tgt <= max_tape_ops + 4);
    assert(jump_tgt(op) != null);
    return switch (op) {
        .jump => .{ .jump = new_tgt },
        .jump_if_false => .{ .jump_if_false = new_tgt },
        .jump_if_true => .{ .jump_if_true = new_tgt },
        else => unreachable,
    };
}

fn can_unwrap_nested_conj(
    sub: []const GpuOp,
    c0: usize,
    c1: usize,
    fail_pc: usize,
) bool {
    assert(c0 < c1);
    assert(c1 <= sub.len);
    if (c1 - c0 < 5) return false;
    if (sub[c1 - 1] != .jump_if_false or sub[c1 - 1].jump_if_false != fail_pc) return false;
    if (sub[c1 - 2] != .push or sub[c1 - 2].push != 0) return false;
    if (sub[c1 - 3] != .jump or sub[c1 - 3].jump != c1 - 1) return false;
    if (sub[c1 - 4] != .push or sub[c1 - 4].push != 1) return false;
    for (sub[c0 .. c1 - 4]) |op| {
        if (jump_tgt(op)) |t| {
            if (t == c1 - 1 or t == c1 - 3) return false;
        }
    }
    return true;
}

fn slice_and_relocate(
    gpa: Allocator,
    sub: []const GpuOp,
    c0: usize,
    c1: usize,
    fail_pc: usize,
) error{OutOfMemory}![]GpuOp {
    assert(c0 < c1);
    assert(c1 <= sub.len);
    if (can_unwrap_nested_conj(sub, c0, c1, fail_pc)) {
        const inner_len = c1 - 1 - c0;
        const inner_pass: u32 = @intCast(inner_len - 3);
        const inner_fail: u32 = @intCast(inner_len - 1);
        const out = try gpa.alloc(GpuOp, inner_len);
        for (sub[c0 .. c1 - 1], 0..) |op, k| {
            if (jump_tgt(op)) |t| {
                const nt: u32 = if (t == fail_pc or t == c1 - 2)
                    inner_fail
                else if (t == c1 or t == c1 - 4)
                    inner_pass
                else if (t == c1 - 1)
                    @intCast(inner_len)
                else
                    @intCast(t - c0);
                out[k] = rewrite_jump(op, nt);
            } else {
                out[k] = op;
            }
        }
        return out;
    }
    const seg_len = c1 - c0;
    const out = try gpa.alloc(GpuOp, seg_len + 3);
    for (sub[c0..c1], 0..) |op, k| {
        if (jump_tgt(op)) |t| {
            const nt: u32 = if (t == fail_pc)
                @intCast(seg_len + 2)
            else if (t == c1)
                @intCast(seg_len)
            else
                @intCast(t - c0);
            out[k] = rewrite_jump(op, nt);
        } else {
            out[k] = op;
        }
    }
    out[seg_len] = .{ .push = 1 };
    out[seg_len + 1] = .{ .jump = @intCast(seg_len + 3) };
    out[seg_len + 2] = .{ .push = 0 };
    return out;
}

fn split_one_level(
    gpa: Allocator,
    sub: []const GpuOp,
    max_parts: usize,
    parts_out: *std.ArrayList([]GpuOp),
) error{OutOfMemory}!bool {
    assert(max_parts >= 2);
    assert(sub.len <= max_tape_ops + 4);
    if (!opt.is_conj_tail(sub)) return false;
    var in_h_buf: [max_tape_ops + 5]i32 = undefined;
    const in_h = in_h_buf[0 .. sub.len + 1];
    if (!compute_stack_heights(sub, in_h)) return false;
    const pass_pc = sub.len - 3;
    const fail_pc = sub.len - 1;
    if (in_h[pass_pc] != 0 or in_h[fail_pc] != 0) return false;

    var cuts: [max_conj + 1]usize = undefined;
    var n_cuts: usize = 1;
    cuts[0] = 0;
    var max_tgt: usize = 0;
    for (sub[0..pass_pc], 0..) |op, pc| {
        if (pc > 0 and in_h[pc] == 0 and max_tgt <= pc) {
            if (n_cuts >= max_conj) break;
            cuts[n_cuts] = pc;
            n_cuts += 1;
        }
        if (jump_tgt(op)) |t| {
            if (t != fail_pc and t > max_tgt) max_tgt = t;
        }
    }
    cuts[n_cuts] = pass_pc;
    n_cuts += 1;
    const segs = n_cuts - 1;
    if (segs < 2 or segs > max_parts) return false;
    for (0..segs) |k| {
        const piece = try slice_and_relocate(gpa, sub, cuts[k], cuts[k + 1], fail_pc);
        try parts_out.append(gpa, piece);
    }
    return true;
}

/// Iteratively splits `orig_ops` into up to `budget` standalone left-to-right conjunct tapes.
pub fn split_tape_worklist(
    gpa: Allocator,
    orig_ops: []const GpuOp,
    budget: usize,
    out: *std.ArrayList([]GpuOp),
) error{OutOfMemory}!void {
    assert(budget >= 1);
    assert(budget <= max_conj);
    var work: [max_conj][]GpuOp = undefined;
    var wsp: usize = 1;
    work[0] = try gpa.dupe(GpuOp, orig_ops);
    errdefer {
        for (work[0..wsp]) |w| gpa.free(w);
    }
    while (wsp > 0) {
        wsp -= 1;
        const cur = work[wsp];
        const rem_slots = budget - out.items.len - wsp;
        var pieces: std.ArrayList([]GpuOp) = .empty;
        errdefer {
            for (pieces.items) |p| gpa.free(p);
            pieces.deinit(gpa);
        }
        const did_split = rem_slots >= 2 and
            try split_one_level(gpa, cur, rem_slots, &pieces);
        if (did_split) {
            gpa.free(cur);
            var k = pieces.items.len;
            while (k > 0) {
                k -= 1;
                work[wsp] = pieces.items[k];
                wsp += 1;
            }
            pieces.deinit(gpa);
        } else {
            pieces.deinit(gpa);
            try out.append(gpa, cur);
        }
    }
    assert(out.items.len >= 1);
}

// ========================================================================= Read Mask

pub fn tape_read_mask(prog: *const GpuProgram, ops: []const GpuOp) ?WordVal {
    assert(prog.total_bits <= 512);
    assert(ops.len > 0);
    var mask = gpu_ir.word_zero;
    for (ops) |op| switch (op) {
        .read_bit => |b| {
            if (b >= 512) return null;
            rt_fields.set_mask_bits(&mask, b, 1);
        },
        .read_field => |fr| if (!kleene.add_field_bits(&mask, fr.field)) return null,
        .fcn_index => |fr| {
            if (fr.layout >= prog.functions.len) return null;
            const fc = prog.functions[fr.layout];
            const stride: u32 = if (fc.stride == 0) fc.first.width else fc.stride;
            for (0..fc.count) |i| {
                const off = std.math.cast(
                    u16,
                    @as(u64, fc.first.offset) + @as(u64, @intCast(i)) * stride,
                ) orelse return null;
                var ef = fc.first;
                ef.offset = off;
                if (!kleene.add_field_bits(&mask, ef)) return null;
            }
        },
        .pop_count, .test_mask_any, .test_mask_all, .test_mask_none => |m| {
            for (0..8) |i| mask[i] |= m[i];
        },
        .seq_len,
        .seq_head,
        .seq_index,
        .pop_rule,
        .bool_pop_grid,
        .read_next_bit,
        .except_update,
        .host_eval_scalar,
        .host_write_place,
        => return null,
        else => {},
    };
    return mask;
}

// ========================================================================= Tests

test "gpu_jit_inv_plan: nested CFG cut-point split, inline guards, and inline bodies" {
    _ = opt;
    const t = std.testing;
    const gpa = t.allocator;
    const f_pc0: ir.Field = .{ .offset = 0, .width = 4, .max_code = 8 };
    const f_num0: ir.Field = .{ .offset = 4, .width = 2, .max_code = 3, .int_base = 0 };
    const f_pc1: ir.Field = .{ .offset = 8, .width = 4, .max_code = 8 };
    const test_ops = [_]GpuOp{
        .{ .read_field = .{ .field = f_pc0, .source = .current } },
        .{ .push = 6 },
        .eq,
        .{ .jump_if_false = 8 },
        .{ .read_field = .{ .field = f_num0, .source = .current } },
        .{ .push = 0 },
        .eq,
        .{ .jump = 9 },
        .{ .push = 1 },
        .{ .jump_if_false = 23 },
        .{ .read_field = .{ .field = f_pc1, .source = .current } },
        .{ .push = 7 },
        .eq,
        .{ .jump_if_false = 19 },
        .{ .read_field = .{ .field = f_num0, .source = .current } },
        .{ .push = 0 },
        .eq,
        .bool_not,
        .{ .jump = 20 },
        .{ .push = 1 },
        .{ .jump_if_false = 23 },
        .{ .push = 1 },
        .{ .jump = 24 },
        .{ .push = 0 },
    };

    var out: std.ArrayList([]GpuOp) = .empty;
    defer {
        for (out.items) |tp| gpa.free(tp);
        out.deinit(gpa);
    }
    try split_tape_worklist(gpa, &test_ops, 64, &out);
    try t.expectEqual(@as(usize, 2), out.items.len);

    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 16 }};
    const dummy_prog = common.test_prog(
        "PlanTest",
        .w64,
        16,
        .{ 0xffff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &.{},
    );

    const g0 = opt.parse_guard_at(&dummy_prog, out.items[0], 0);
    try t.expectEqual(@as(u8, 2), g0.guard.kind);
    try t.expectEqual(@as(u16, 0), g0.guard.off);
    try t.expectEqual(@as(u64, 6), g0.guard.imm);
    const b0_sl = opt.extract_body_slice(out.items[0], g0.next_pc, true) orelse
        return error.TestUnexpectedResult;
    const b0 = opt.match_inline_body(&dummy_prog, b0_sl);
    try t.expectEqual(@as(u8, 2), b0.kind);
    try t.expectEqual(@as(u16, 4), b0.off);
    try t.expectEqual(@as(u64, 0), b0.imm);

    const g1 = opt.parse_guard_at(&dummy_prog, out.items[1], 0);
    try t.expectEqual(@as(u8, 2), g1.guard.kind);
    const b1_sl = opt.extract_body_slice(out.items[1], g1.next_pc, true) orelse
        return error.TestUnexpectedResult;
    const b1 = opt.match_inline_body(&dummy_prog, b1_sl);
    try t.expectEqual(@as(u8, 3), b1.kind);
}
