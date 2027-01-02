//! Live domain observer for native flying-start promotion (`general_bfs` -> `aot_handoff`).
//!
//! Replaces the native Stage C throwaway prerun: observes real BFS states as `general_bfs`
//! discovers them, promotes every retained `ValueId` into the permanent arena so nothing
//! dangles across `Frontier.advance()` swaps, and hands off at an exact BFS level boundary.
//! Zero `ast.zig` import, zero `aot`/`general_bfs` import, zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const dom_infer = @import("gpu_dom_infer.zig");
const eval = @import("eval.zig");
const lower = @import("gpu_lower.zig");
const obs_mod = @import("gpu_dom_infer_obs.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ObsShape = obs_mod.ObsShape;

pub const upgrade_at_steps_default: u64 = 100_000;
pub const upgrade_min_states: u32 = 128;
pub const auto_min_front_len: u32 = 64;
pub const partial_fcn_stable_levels: u32 = 2;
pub const max_obs_visited_rows: usize = 1 << 20;

/// Exact BFS level-boundary snapshot passed from `general_bfs` to `aot_handoff`.
pub const HandoffState = struct {
    obs: []const *ObsShape,
    seq_lens: []const u16,
    visited_rows: []const ValueId,
    front_first: u32,
    front_end: u32,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    outdeg: []const u32,
    outdeg_count: u32,
    outdeg_sum: u64,
};

pub const PromoteAction = enum { promoted, fallback, declined };

pub const PromoteFn = *const fn (
    ctx: ?*anyopaque,
    obs: *LiveObs,
    hs: HandoffState,
) error{OutOfMemory}!PromoteAction;

pub const ReadyFn = *const fn (
    ctx: ?*anyopaque,
    obs: *LiveObs,
    total_states: u32,
    front_len: u32,
) bool;

pub const LiveObsOpts = struct {
    record_rows: bool = true,
    upgrade_at_steps: u64 = upgrade_at_steps_default,
    max_rows: usize = max_obs_visited_rows,
    promote_ctx: ?*anyopaque = null,
    promote_fn: ?PromoteFn = null,
    ready_fn: ?ReadyFn = null,
};

pub const LiveObs = struct {
    gpa: Allocator,
    nvars: u32,
    plan: lower.StaticDomPlan,
    shape_arena: *std.heap.ArenaAllocator,
    obs: []*ObsShape,
    seq_lens: []u16,
    /// Promoted permanent `ValueId`s in exact BFS insertion order (`row i` at `i * nvars`).
    obs_visited_rows: std.ArrayList(ValueId) = .empty,
    record_rows: bool,
    /// Maintained directly by `general_bfs` (never tied to `vm.interp_steps` folding).
    steps: u64 = 0,
    prev_front_len: u32 = 0,
    upgrade_at_steps: u64,
    max_rows: usize = max_obs_visited_rows,
    obs_grew_this_level: bool = false,
    stable_levels: u32 = 0,
    disabled: bool = false,
    attempted: bool = false,
    promote_ctx: ?*anyopaque,
    promote_fn: ?PromoteFn,
    ready_fn: ?ReadyFn = null,
    promoted_result: ?types.CheckResult = null,
    promoted_declined: ?[]const u8 = null,
    /// Pre-promotion disable or handoff `.fallback` reason (never triggers a general restart).
    fallback_reason: ?[]const u8 = null,

    pub fn init(
        gpa: Allocator,
        env: *const eval.ModelEnv,
        plan: lower.StaticDomPlan,
        opts: LiveObsOpts,
    ) error{OutOfMemory}!LiveObs {
        const nvars = env.var_count();
        assert(nvars > 0);
        assert(nvars <= 64);
        assert(plan.vars.len == nvars);
        var plan_mut = plan;
        errdefer plan_mut.deinit(gpa);
        const shape_arena = try gpa.create(std.heap.ArenaAllocator);
        errdefer gpa.destroy(shape_arena);
        shape_arena.* = std.heap.ArenaAllocator.init(gpa);
        errdefer shape_arena.deinit();
        const sa = shape_arena.allocator();
        const obs = try sa.alloc(*ObsShape, nvars);
        for (obs) |*slot| slot.* = try obs_mod.new_obs(sa);
        const seq_lens = try sa.alloc(u16, nvars);
        @memset(seq_lens, 0);
        return .{
            .gpa = gpa,
            .nvars = nvars,
            .plan = plan_mut,
            .shape_arena = shape_arena,
            .obs = obs,
            .seq_lens = seq_lens,
            .record_rows = opts.record_rows,
            .upgrade_at_steps = opts.upgrade_at_steps,
            .max_rows = opts.max_rows,
            .promote_ctx = opts.promote_ctx,
            .promote_fn = opts.promote_fn,
            .ready_fn = opts.ready_fn,
        };
    }

    pub fn deinit(self: *LiveObs) void {
        assert(self.nvars > 0);
        assert(self.nvars <= 64);
        if (self.promoted_result) |*r| {
            r.deinit(self.gpa);
            self.promoted_result = null;
        }
        self.obs_visited_rows.deinit(self.gpa);
        self.shape_arena.deinit();
        self.gpa.destroy(self.shape_arena);
        self.plan.deinit(self.gpa);
        self.* = undefined;
    }

    pub fn row_count(self: *const LiveObs) usize {
        assert(self.nvars > 0);
        assert(self.obs_visited_rows.items.len % self.nvars == 0);
        return self.obs_visited_rows.items.len / self.nvars;
    }

    pub fn set_fallback_reason(self: *LiveObs, reason: []const u8) void {
        assert(self.nvars > 0);
        assert(reason.len > 0);
        if (self.fallback_reason == null) self.fallback_reason = reason;
    }

    pub fn disable_with_reason(self: *LiveObs, reason: []const u8) void {
        assert(self.nvars > 0);
        assert(reason.len > 0);
        self.set_fallback_reason(reason);
        self.disable();
    }

    /// Returns the real decline reason for telemetry (`perf.jit_decline`), or `null` when
    /// promotion succeeded. Never triggers a general-tier restart on its own.
    pub fn decline_reason(self: *const LiveObs) ?[]const u8 {
        assert(self.nvars > 0);
        assert(self.nvars <= 64);
        if (self.promoted_result != null) return null;
        if (self.promoted_declined) |why| return why;
        if (self.fallback_reason) |why| return why;
        if (!self.attempted) return "model finished before live-obs promotion threshold";
        return "live observation handoff declined";
    }

    pub fn disable(self: *LiveObs) void {
        assert(self.nvars > 0);
        if (self.fallback_reason == null) {
            self.fallback_reason = "live observation disabled during general search";
        }
        self.disabled = true;
        self.obs_visited_rows.clearAndFree(self.gpa);
        _ = self.shape_arena.reset(.free_all);
        self.obs = &.{};
        self.seq_lens = &.{};
    }

    pub fn ready_to_promote(self: *const LiveObs, total_states: u32) bool {
        assert(self.nvars > 0);
        if (self.disabled or self.attempted or !self.record_rows) return false;
        if (self.promote_fn == null) return false;
        return self.steps >= self.upgrade_at_steps and total_states >= upgrade_min_states;
    }

    /// Evaluates level-boundary promotion eligibility. Under `--tier auto`, disables observation
    /// on small or non-growing frontiers so `general_bfs` immediately unlocks JIT and batching.
    pub fn should_promote_level(self: *LiveObs, total_states: u32, front_len: u32) bool {
        assert(self.nvars > 0);
        assert(front_len <= total_states);
        const prev = self.prev_front_len;
        self.prev_front_len = front_len;
        if (self.obs_grew_this_level) {
            self.stable_levels = 0;
            self.obs_grew_this_level = false;
        } else {
            self.stable_levels +|= 1;
        }
        if (self.ready_fn) |rf| {
            if (!rf(self.promote_ctx, self, total_states, front_len)) return false;
        }
        if (self.plan.auto_mode and obs_mod.has_partial_fcn(self.obs)) {
            self.disable_with_reason(
                "observed partial/dynamic-domain function needs partial-function DomKind",
            );
            return false;
        }
        if (!self.ready_to_promote(total_states)) return false;
        if (obs_mod.has_partial_fcn(self.obs) and
            self.stable_levels < partial_fcn_stable_levels)
        {
            return false;
        }
        if (!self.plan.auto_mode) return true;
        const growing = front_len >= auto_min_front_len and
            (front_len > prev or front_len >= 256);
        if (!growing) {
            self.disable_with_reason(
                "live observation: frontier too small or not growing in auto mode",
            );
            return false;
        }
        return true;
    }

    pub fn record_init_work(
        self: *LiveObs,
        vm_delta: u64,
        fb_delta: u64,
        gen_delta: u64,
        init_distinct: u64,
    ) void {
        assert(self.nvars > 0);
        assert(init_distinct <= gen_delta or gen_delta == 0);
        if (self.disabled) return;
        self.prev_front_len = @intCast(@min(init_distinct, std.math.maxInt(u32)));
        if (!self.plan.auto_mode) self.record_work(vm_delta, fb_delta, gen_delta);
    }

    pub fn record_work(self: *LiveObs, vm_delta: u64, fb_delta: u64, gen_delta: u64) void {
        assert(self.nvars > 0);
        if (self.disabled) return;
        const inc = vm_delta +| (fb_delta *| 64) +| gen_delta +| 1;
        self.steps +|= inc;
    }

    pub fn obs_input(self: *const LiveObs) dom_infer.ObsInput {
        assert(!self.disabled);
        assert(self.obs.len == self.nvars);
        assert(self.seq_lens.len == self.nvars);
        return .{ .obs = self.obs, .seq_lens = self.seq_lens };
    }

    /// When `record_rows` is true, promotes every `ValueId` in `raw_row` into `env.pool`'s
    /// permanent arena and appends it to `obs_visited_rows`. When `record_rows` is false,
    /// avoids promoting whole raw rows and lets `promote_obs_ids` promote only retained shape IDs.
    pub fn observe_and_store(
        self: *LiveObs,
        env: *eval.ModelEnv,
        raw_row: []const ValueId,
        expected_id: u32,
    ) error{OutOfMemory}!bool {
        assert(raw_row.len == self.nvars);
        if (self.disabled) return false;
        if (self.record_rows) {
            if (self.row_count() >= self.max_rows) {
                self.disable_with_reason("live observation: visited rows exceeded cap");
                return false;
            }
            assert(self.row_count() == expected_id);
        }
        var promoted: [64]ValueId = undefined;
        const obs_row: []const ValueId = if (self.record_rows) blk: {
            for (raw_row, 0..) |vid, vi| {
                const p = env.pool.promote(vid) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => {
                        self.disable_with_reason("live observation: value promotion failed");
                        return false;
                    },
                };
                assert(!value.ValuePool.is_scratch(p));
                promoted[vi] = p;
            }
            break :blk promoted[0..self.nvars];
        } else raw_row;
        var diag: obs_mod.ObsDiag = .{};
        const ok = self.observe_promoted(env, obs_row, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                const msg = diag.reason orelse "live observation: unsupported value shape";
                self.disable_with_reason(msg);
                return false;
            },
        };
        if (!ok) {
            const msg = diag.reason orelse
                "live observation: observed state exceeds 511-bit limit";
            self.disable_with_reason(msg);
            return false;
        }
        if (self.record_rows) {
            try self.obs_visited_rows.appendSlice(self.gpa, obs_row);
            assert(self.row_count() == expected_id + 1);
        }
        return true;
    }

    fn observe_promoted(
        self: *LiveObs,
        env: *eval.ModelEnv,
        row: []const ValueId,
        diag: *obs_mod.ObsDiag,
    ) lower.Err!bool {
        assert(row.len == self.nvars);
        const sa = self.shape_arena.allocator();
        var extra_bits: u32 = 0;
        for (0..self.nvars) |vi| {
            const bit = @as(u64, 1) << @intCast(vi);
            if ((self.plan.need_obs_mask & bit) != 0) {
                const grew = try obs_mod.observe_val_diag(
                    sa,
                    &env.pool,
                    self.gpa,
                    self.obs[vi],
                    row[vi],
                    diag,
                );
                if (grew) self.obs_grew_this_level = true;
                obs_mod.promote_obs_ids(
                    &env.pool,
                    self.gpa,
                    self.obs[vi],
                ) catch |err| switch (err) {
                    error.Bail => {
                        obs_mod.ObsDiag.set(
                            diag,
                            "live observation: shape node promotion cap exceeded",
                        );
                        return error.Bail;
                    },
                    error.OutOfMemory, error.EvalFailed => |e| return lower.map_eval_err(e),
                };
                const lb = obs_mod.obs_min_bits(self.obs[vi]) orelse {
                    obs_mod.ObsDiag.set(diag, "live observation: sequence has non-scalar element");
                    return false;
                };
                extra_bits +|= lb;
            } else if ((self.plan.need_seq_mask & bit) != 0) {
                const v = self.plan.vars[vi];
                const grew = try obs_mod.observe_seq_len_diag(
                    &env.pool,
                    self.plan.pool,
                    v.dom,
                    row[vi],
                    &self.seq_lens[vi],
                    diag,
                );
                if (grew) self.obs_grew_this_level = true;
                if (self.seq_lens[vi] > 0) {
                    const full = self.plan.pool.min_dom_bits(v.dom, self.seq_lens[vi]);
                    const base = self.plan.pool.min_dom_bits(v.dom, 0);
                    extra_bits +|= full -| base;
                }
            }
        }
        if (self.plan.known_bits +| extra_bits >= 512) {
            obs_mod.ObsDiag.set(
                diag,
                "live observation: observed state width exceeds 511-bit limit",
            );
            return false;
        }
        return true;
    }
};

const gpu_ir = @import("gpu_ir.zig");

fn init_obs_for_test(gpa: Allocator, env: *eval.ModelEnv) !LiveObs {
    var diag: gpu_ir.LowerDiag = .{};
    const out = try lower.try_lower_extended_mode(gpa, env, .{}, &diag, .{
        .allow_prerun = false,
        .want_plan = true,
    });
    const plan = switch (out) {
        .needs_obs => |p| p.?,
        .ok => return error.TestUnexpectedResult,
    };
    return LiveObs.init(gpa, env, plan, .{});
}

fn lower_with_rows_for_test(
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const []const ValueId,
) !gpu_ir.GpuProgram {
    var lo = try init_obs_for_test(gpa, env);
    defer lo.deinit();
    for (rows, 0..) |row, i| {
        try std.testing.expect(try lo.observe_and_store(env, row, @intCast(i)));
    }
    var diag: gpu_ir.LowerDiag = .{};
    return (try lower.try_lower_extended_mode(gpa, env, .{}, &diag, .{
        .allow_prerun = false,
        .obs_in = lo.obs_input(),
    })).ok;
}

fn var_idx(env: *const eval.ModelEnv, name: []const u8) usize {
    return env.var_index.get(env.strings.lookup(name).?).?;
}

test "live_dom_obs: non-scalar seq elem aborts observation on row 0" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE RecSeqLiveAbort ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\Init == q = <<[a |-> 0, b |-> 1]>>
        \\Next == q' = Append(q, [a |-> Len(q), b |-> 1])
        \\====
    ;
    var env: gpu_ir.LoadedEnv = undefined;
    try env.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n");
    defer env.deinit(gpa);
    var lo = try init_obs_for_test(gpa, &env.env);
    defer lo.deinit();
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(env.env.gpa);
    try env.env.eval_init(&init_rows);
    try testing.expect(!try lo.observe_and_store(&env.env, init_rows.items, 0));
    try testing.expect(lo.disabled);
    try testing.expect(lo.decline_reason() != null);
    try testing.expect(std.mem.indexOf(u8, lo.decline_reason().?, "non-scalar") != null);
    try testing.expectEqual(@as(usize, 0), lo.obs_visited_rows.items.len);
}

test "live_dom_obs: mixed Int/sentinel, long seq clamp <=64, and tuple seq preserve" {
    const testing = std.testing;
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;

    // Mixed `Int \cup {NULL}` (untyped model value) promotes with headroom and `!trusted_domains`.
    const mix_tla =
        \\---- MODULE MixedIntSentinel ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLES x, y, c
        \\Init == x = NULL /\ y = 0 /\ c = 0
        \\Next ==
        \\  \/ (c < 200 /\ x' = c /\ y' = NULL /\ c' = c + 1)
        \\  \/ (c < 200 /\ x' = NULL /\ y' = c /\ c' = c + 1)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_m: gpu_ir.LoadedEnv = undefined;
    const mix_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try env_m.load_buffers(gpa, io, mix_tla, mix_cfg);
    defer env_m.deinit(gpa);
    const null_v = try env_m.env.pool.mk_model(env_m.env.strings.lookup("NULL").?);
    const v0 = try env_m.env.pool.mk_int(0);
    const v1 = try env_m.env.pool.mk_int(1);
    const v2 = try env_m.env.pool.mk_int(2);
    var rm: [3][3]ValueId = undefined;
    for (0..3) |ri| {
        const xs = [_]ValueId{ null_v, v1, v2 };
        const ys = [_]ValueId{ v0, null_v, v2 };
        const cs = [_]ValueId{ v0, v1, v2 };
        rm[ri][var_idx(&env_m.env, "x")] = xs[ri];
        rm[ri][var_idx(&env_m.env, "y")] = ys[ri];
        rm[ri][var_idx(&env_m.env, "c")] = cs[ri];
    }
    const rows_m = [_][]const ValueId{ &rm[0], &rm[1], &rm[2] };
    var pm = try lower_with_rows_for_test(gpa, &env_m.env, &rows_m);
    defer pm.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), pm.vars.len);
    try testing.expect(!pm.trusted_domains);

    // Observed seq of length 60 (`60 + seq_headroom = 66`) clamps capacity <= 64.
    const long_seq_tla =
        \\---- MODULE LongSeqClamp ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<>> /\ c = 0
        \\Next ==
        \\  \/ (Len(q) < 60 /\ q' = Append(q, 0) /\ UNCHANGED c)
        \\  \/ (Len(q) = 60 /\ c < 200 /\ UNCHANGED q /\ c' = c + 1)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_s: gpu_ir.LoadedEnv = undefined;
    try env_s.load_buffers(gpa, io, long_seq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_s.deinit(gpa);
    const z = try env_s.env.pool.mk_int(0);
    const zeros: [60]ValueId = @splat(z);
    const q60 = try env_s.env.pool.promote(try env_s.env.pool.mk_tuple(&zeros));
    const empty_q = try env_s.env.pool.promote(try env_s.env.pool.mk_tuple(&.{}));
    var rs: [2][2]ValueId = undefined;
    rs[0][var_idx(&env_s.env, "q")] = empty_q;
    rs[0][var_idx(&env_s.env, "c")] = z;
    rs[1][var_idx(&env_s.env, "q")] = q60;
    rs[1][var_idx(&env_s.env, "c")] = z;
    const rows_s = [_][]const ValueId{ &rs[0], &rs[1] };
    var ps = try lower_with_rows_for_test(gpa, &env_s.env, &rows_s);
    defer ps.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), ps.sequences.len);
    try testing.expect(ps.sequences[0].capacity <= 64 and ps.sequences[0].capacity >= 60);

    // Sequence of tuples preserves `<<1, 2>>` when observing `<<3, 4>>`.
    const tup_seq_tla =
        \\---- MODULE TupleSeqPreserve ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<<<1, 2>>>> /\ c = 0
        \\Next ==
        \\  \/ (c < 200 /\ c' = c + 1 /\ q' = IF c = 0 THEN <<<<3, 4>>>> ELSE q)
        \\  \/ (c = 200 /\ UNCHANGED <<q, c>>)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_t: gpu_ir.LoadedEnv = undefined;
    try env_t.load_buffers(gpa, io, tup_seq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_t.deinit(gpa);
    const t_i0 = try env_t.env.pool.mk_int(0);
    const t_i1 = try env_t.env.pool.mk_int(1);
    const t_i2 = try env_t.env.pool.mk_int(2);
    const t_i3 = try env_t.env.pool.mk_int(3);
    const t_i4 = try env_t.env.pool.mk_int(4);
    const p1 = try env_t.env.pool.mk_tuple(&.{ t_i1, t_i2 });
    const p2 = try env_t.env.pool.mk_tuple(&.{ t_i3, t_i4 });
    const q1 = try env_t.env.pool.promote(try env_t.env.pool.mk_tuple(&.{p1}));
    const q2 = try env_t.env.pool.promote(try env_t.env.pool.mk_tuple(&.{p2}));
    var rt: [2][2]ValueId = undefined;
    rt[0][var_idx(&env_t.env, "q")] = q1;
    rt[0][var_idx(&env_t.env, "c")] = t_i0;
    rt[1][var_idx(&env_t.env, "q")] = q2;
    rt[1][var_idx(&env_t.env, "c")] = t_i1;
    const rows_t = [_][]const ValueId{ &rt[0], &rt[1] };
    var pt = try lower_with_rows_for_test(gpa, &env_t.env, &rows_t);
    defer pt.deinit(gpa);
    const res_t = try gpu_sim.run_sim(gpa, &pt, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_t.violation);
    try testing.expectEqual(@as(u64, 201), res_t.distinct);
}

test "live_dom_obs: promoted rows and obs shapes survive Frontier.advance arenas[1] swaps" {
    const testing = std.testing;
    const Frontier = @import("general_bfs_frontier.zig").Frontier;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE FrontierSurvive ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<>> /\ c = 0
        \\Next == c < 5 /\ q' = Append(q, c) /\ c' = c + 1
        \\TypeOK == c \in 0..5
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var lo = try init_obs_for_test(gpa, &loaded.env);
    defer lo.deinit();
    var front: Frontier = .{};
    defer front.deinit(&loaded.env, gpa);

    const p = &loaded.env.pool;
    var expected_lens: [4]u32 = .{ 0, 1, 2, 3 };
    const iq = var_idx(&loaded.env, "q");
    const ic = var_idx(&loaded.env, "c");
    for (0..4) |lvl| {
        var elems: [3]ValueId = undefined;
        for (0..lvl) |k| elems[k] = try p.mk_int(@intCast(k));
        const tup = try p.mk_tuple_in(.scratch, elems[0..lvl]);
        const c_val = try p.mk_int(@intCast(lvl));
        var raw_row: [2]ValueId = undefined;
        raw_row[iq] = tup;
        raw_row[ic] = c_val;
        try front.store_row(&loaded.env, loaded.env.gpa, gpa, &raw_row);
        try testing.expect(try lo.observe_and_store(&loaded.env, &raw_row, @intCast(lvl)));
        try front.advance(&loaded.env, gpa, @intCast(lvl + 1));
    }
    try testing.expectEqual(@as(usize, 4), lo.row_count());
    for (0..4) |lvl| {
        const stored_q = lo.obs_visited_rows.items[lvl * 2 + iq];
        const stored_c = lo.obs_visited_rows.items[lvl * 2 + ic];
        try testing.expect(!value.ValuePool.is_scratch(stored_q));
        try testing.expect(!value.ValuePool.is_scratch(stored_c));
        try testing.expectEqual(expected_lens[lvl], p.get(stored_q).n);
        try testing.expectEqual(@as(i64, @intCast(lvl)), p.int_of(stored_c));
    }
    _ = &expected_lens;
}
