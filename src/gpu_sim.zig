//! Deterministic Pure-Zig GPU Kernel Execution Simulator + Host Dispatch Driver Contract.
//!
//! Executes the exact same wave-by-wave frontier ping-pong BFS, lock-free open-addressing
//! visited table probing, bit-packed transition evaluation, invariant checking, and deadlock
//! detection as the MSL 3.1 / CUDA kernels emitted by `gpu_msl.zig`.

const std = @import("std");
const assert = std.debug.assert;
const eval_mod = @import("gpu_sim_eval.zig");
const expand_mod = @import("gpu_sim_expand.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const types = @import("types.zig");
const vm_mod = @import("gpu_sim_vm.zig");

const Allocator = std.mem.Allocator;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;

const EvalErr = ir.Bail;
const Transition = vm_mod.Transition;
const instruction_limit = vm_mod.instruction_limit;
const eval_predicate = eval_mod.eval_predicate;
const eval_action_predicate = eval_mod.eval_action_predicate;
const check_invariants = eval_mod.check_invariants;
const expand_state = expand_mod.expand_state;

pub const check_init_invariants = eval_mod.check_init_invariants;
pub const check_constraints = eval_mod.check_constraints;
pub const canonicalize_key = eval_mod.canonicalize_key;

pub const GpuViolationKind = enum(u8) {
    none = 0,
    invariant = 1,
    deadlock = 2,
    table_full = 3,
    frontier_overflow = 4,
    runtime_bail = 5,
    implied_action = 6,
    state_limit = 7,
};

/// Visited-set preference: `.auto` uses the dense bitmap whenever
/// `gpu_ir.dense_visited_eligible`, `.hash` forces the open-addressing table (A/B testing).
pub const VisitedPref = enum(u8) { auto, hash };

pub const GpuRunConfig = struct {
    initial_table_pow2: u6 = 12,
    max_table_pow2: u6 = 25,
    max_probe: u32 = 4096,
    check_deadlock: bool = true,
    max_states: u64 = 0,
    visited_mode: VisitedPref = .auto,
};

pub const GpuRunResult = struct {
    status: types.CheckStatus = .ok,
    violation: GpuViolationKind = .none,
    generated: u64 = 0,
    distinct: u64 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    depth: u32 = 0,
    waves: u32 = 0,
    peak_frontier: u32 = 0,
    table_resizes: u32 = 0,
    max_probe_seen: u32 = 0,
    violation_state: ?WordVal = null,
    violation_parent: ?WordVal = null,
    violation_inv_idx: ?u32 = null,
    violated_name: ?[]const u8 = null,
    compile_ms: u32 = 0,
    exec_ms: u32 = 0,
    cache_status: u8 = 0,
    peak_table_bytes: u64 = 0,
    used_metal: bool = false,
    used_hip: bool = false,
    dense_visited: bool = false,

    pub fn to_check_result(self: GpuRunResult, gpa: Allocator) Allocator.Error!types.CheckResult {
        assert(self.distinct <= self.generated or self.generated == 0);
        assert(self.init_distinct <= self.init_generated or self.init_generated == 0);
        const vname = if (self.violated_name) |n| try gpa.dupe(u8, n) else null;
        errdefer if (vname) |n| gpa.free(n);
        const msg: ?[]u8 = switch (self.status) {
            .ok => null,
            .invariant => try std.fmt.allocPrint(
                gpa,
                "Invariant {s} is violated.",
                .{self.violated_name orelse "Invariant"},
            ),
            .deadlock => try gpa.dupe(u8, "Deadlock reached."),
            .action_property => try gpa.dupe(u8, "Action property is violated."),
            else => try gpa.dupe(
                u8,
                if (self.violation == .state_limit)
                    "GPU model checking stopped after reaching max_states limit."
                else
                    "GPU model checking encountered a runtime error.",
            ),
        };
        const subtier: types.SubTier = if (self.used_hip)
            (if (self.dense_visited) .gpu_hip_dense else .gpu_hip_hash)
        else if (self.used_metal)
            (if (self.dense_visited) .gpu_metal_dense else .gpu_metal_hash)
        else
            .gpu_sim;
        return .{
            .status = self.status,
            .generated = self.generated,
            .distinct = self.distinct,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .violated_name = vname,
            .message = msg,
            .used_bitpack = true,
            .perf = .{
                .subtier = subtier,
                .table_grows = self.table_resizes,
                .peak_table_bytes = self.peak_table_bytes,
                .metal_compile_ms = self.compile_ms,
                .metal_exec_ms = self.exec_ms,
                .metal_cache_status = self.cache_status,
            },
        };
    }
};

// =========================================================================
// Exact GPU Open-Addressing Visited Table Simulator
// =========================================================================

pub const InsertResult = enum {
    fresh,
    duplicate,
    table_full,
};

pub const GpuVisitedTable = struct {
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    pow2: u6,
    max_pow2: u6,
    max_probe: u32,
    count: u64 = 0,
    resizes: u32 = 0,
    max_probe_seen: u32 = 0,
    slots_u32: []u32 = &.{},
    slots_u64: []u64 = &.{},
    tags_u64: []u64 = &.{},
    slots_wide: []WordVal = &.{},
    /// Dense 1-bit-per-state bitmap (`gpu_ir.VisitedMode.dense_bitmap`); empty in hash mode.
    dense_words: []u32 = &.{},
    dense_total_bits: u32 = 0,

    /// Dense bitmap over `2^total_bits` exact keys: never grows, never probes, never aliases.
    pub fn init_dense(
        gpa: Allocator,
        layout: gpu_ir.HashLayout,
        total_bits: u32,
    ) Allocator.Error!GpuVisitedTable {
        assert(total_bits >= 1);
        assert(total_bits <= gpu_ir.dense_visited_max_bits);
        assert(layout.strategy == .exact_u32);
        const pow: u6 = @intCast(@max(total_bits, 4));
        const words = try gpa.alloc(u32, gpu_ir.dense_visited_words(total_bits));
        @memset(words, 0);
        return .{
            .kind = layout.word_kind,
            .strategy = layout.strategy,
            .pow2 = pow,
            .max_pow2 = pow,
            .max_probe = 1,
            .dense_words = words,
            .dense_total_bits = total_bits,
        };
    }

    /// Mirrors the emitted `atomic_fetch_or_explicit(&bitmap[key >> 5], 1 << (key & 31))`.
    fn insert_dense(self: *GpuVisitedTable, key: WordVal) InsertResult {
        assert(self.dense_words.len == gpu_ir.dense_visited_words(self.dense_total_bits));
        assert(self.strategy == .exact_u32);
        const k: u32 = @truncate(key[0]);
        if ((key[0] >> @intCast(self.dense_total_bits)) != 0) return .table_full;
        const idx: usize = k >> 5;
        assert(idx < self.dense_words.len);
        const bit: u32 = @as(u32, 1) << @intCast(k & 31);
        if ((self.dense_words[idx] & bit) != 0) return .duplicate;
        self.dense_words[idx] |= bit;
        self.count += 1;
        self.max_probe_seen = 1;
        return .fresh;
    }

    pub fn init(
        gpa: Allocator,
        layout: gpu_ir.HashLayout,
        initial_pow2: u6,
        max_pow2: u6,
        max_probe: u32,
    ) Allocator.Error!GpuVisitedTable {
        assert(initial_pow2 >= 4);
        assert(initial_pow2 <= max_pow2);
        assert(max_pow2 <= 26);
        assert(max_probe > 0);
        var tbl: GpuVisitedTable = .{
            .kind = layout.word_kind,
            .strategy = layout.strategy,
            .pow2 = initial_pow2,
            .max_pow2 = max_pow2,
            .max_probe = max_probe,
        };
        try tbl.alloc_storage(gpa, initial_pow2);
        return tbl;
    }

    pub fn deinit(self: *GpuVisitedTable, gpa: Allocator) void {
        assert(self.pow2 >= 4);
        assert(self.pow2 <= self.max_pow2);
        assert(self.count <= (@as(u64, 1) << self.pow2));
        if (self.slots_u32.len > 0) gpa.free(self.slots_u32);
        if (self.slots_u64.len > 0) gpa.free(self.slots_u64);
        if (self.tags_u64.len > 0) gpa.free(self.tags_u64);
        if (self.slots_wide.len > 0) gpa.free(self.slots_wide);
        if (self.dense_words.len > 0) gpa.free(self.dense_words);
        self.* = undefined;
    }

    fn alloc_storage(self: *GpuVisitedTable, gpa: Allocator, pow2: u6) Allocator.Error!void {
        assert(pow2 >= 4);
        assert(pow2 <= 26);
        const cap: usize = @as(usize, 1) << pow2;
        assert(cap >= 16);
        switch (self.strategy) {
            .exact_u32 => {
                self.slots_u32 = try gpa.alloc(u32, cap);
                @memset(self.slots_u32, std.math.maxInt(u32));
            },
            .exact_u64 => {
                self.slots_u64 = try gpa.alloc(u64, cap);
                @memset(self.slots_u64, std.math.maxInt(u64));
            },
            .fp64_verify_slot => {
                self.tags_u64 = try gpa.alloc(u64, cap);
                errdefer gpa.free(self.tags_u64);
                self.slots_wide = try gpa.alloc(WordVal, cap);
                @memset(self.tags_u64, 0);
            },
        }
    }

    pub fn needs_grow(self: *const GpuVisitedTable) bool {
        const cap: u64 = @as(u64, 1) << self.pow2;
        assert(cap >= 16);
        assert(self.count <= cap);
        if (self.dense_words.len > 0) return false;
        return self.pow2 < self.max_pow2 and self.count * 10 >= cap * 6;
    }

    pub fn grow(self: *GpuVisitedTable, gpa: Allocator) Allocator.Error!void {
        assert(self.pow2 < self.max_pow2);
        assert(self.count <= (@as(u64, 1) << self.pow2));
        var next = try GpuVisitedTable.init(
            gpa,
            gpu_ir.HashLayout.for_word_kind(self.kind),
            self.pow2 + 1,
            self.max_pow2,
            self.max_probe,
        );
        errdefer next.deinit(gpa);
        switch (self.strategy) {
            .exact_u32 => for (self.slots_u32) |v| {
                if (v == std.math.maxInt(u32)) continue;
                var w = gpu_ir.word_zero;
                w[0] = v;
                assert(next.insert(w) == .fresh);
            },
            .exact_u64 => for (self.slots_u64) |v| {
                if (v == std.math.maxInt(u64)) continue;
                var w = gpu_ir.word_zero;
                w[0] = v;
                assert(next.insert(w) == .fresh);
            },
            .fp64_verify_slot => for (self.tags_u64, self.slots_wide) |tag, w| {
                if (tag == 0) continue;
                assert(next.insert(w) == .fresh);
            },
        }
        next.resizes = self.resizes + 1;
        next.max_probe_seen = @max(self.max_probe_seen, next.max_probe_seen);
        self.deinit(gpa);
        self.* = next;
    }

    pub fn fp62_tag(mix: u64) u64 {
        const fp = mix & ~@as(u64, 3);
        const nonzero = if (fp == 0) @as(u64, 4) else fp;
        assert((nonzero & 3) == 0);
        assert(nonzero != 0);
        return nonzero;
    }

    pub fn insert(self: *GpuVisitedTable, key: WordVal) InsertResult {
        if (self.dense_words.len > 0) return self.insert_dense(key);
        const mask: usize = (@as(usize, 1) << self.pow2) - 1;
        const mix = gpu_ir.word_mix64(self.kind, key);
        const h32: u32 = @truncate(mix ^ (mix >> 32));
        var slot: usize = @as(usize, h32) & mask;
        assert(slot <= mask);
        assert(self.max_probe > 0);
        var probes: u32 = 0;
        while (probes < self.max_probe) : (probes += 1) {
            switch (self.strategy) {
                .exact_u32 => {
                    const k32: u32 = @truncate(key[0]);
                    const cur = self.slots_u32[slot];
                    if (cur == k32) return .duplicate;
                    if (cur == std.math.maxInt(u32)) {
                        self.slots_u32[slot] = k32;
                        self.count += 1;
                        self.max_probe_seen = @max(self.max_probe_seen, probes + 1);
                        return .fresh;
                    }
                },
                .exact_u64 => {
                    const cur = self.slots_u64[slot];
                    if (cur == key[0]) return .duplicate;
                    if (cur == std.math.maxInt(u64)) {
                        self.slots_u64[slot] = key[0];
                        self.count += 1;
                        self.max_probe_seen = @max(self.max_probe_seen, probes + 1);
                        return .fresh;
                    }
                },
                .fp64_verify_slot => {
                    const fp = fp62_tag(mix);
                    const ready = fp | 2;
                    const cur = self.tags_u64[slot];
                    if (cur == ready and gpu_ir.word_eql(self.kind, self.slots_wide[slot], key)) {
                        return .duplicate;
                    }
                    if (cur == 0) {
                        self.slots_wide[slot] = key;
                        self.tags_u64[slot] = ready;
                        self.count += 1;
                        self.max_probe_seen = @max(self.max_probe_seen, probes + 1);
                        return .fresh;
                    }
                },
            }
            slot = (slot + 1) & mask;
        }
        return .table_full;
    }
};

// =========================================================================
// Wave-by-Wave Frontier Ping-Pong BFS Simulator
// =========================================================================

const SimContext = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    visited: *GpuVisitedTable,
    frontier_out: *std.ArrayList(WordVal),
    result: *GpuRunResult,
    parent: ?WordVal = null,
    emitted_for_cur: u32 = 0,
    oom: bool = false,
    stop: bool = false,

    fn record_violation(
        self: *SimContext,
        kind: GpuViolationKind,
        status: types.CheckStatus,
        state: WordVal,
        inv_idx: ?u32,
    ) void {
        assert(status != .ok);
        assert(kind != .none);
        if (self.stop) return;
        self.stop = true;
        self.result.status = status;
        self.result.violation = kind;
        self.result.violation_state = state;
        self.result.violation_parent = self.parent;
        self.result.violation_inv_idx = inv_idx;
        if (inv_idx) |idx| {
            if (idx < self.prog.invariants.len) {
                self.result.violated_name = self.prog.invariants[idx].name;
            }
        }
    }

    fn handle_candidate(self: *SimContext, t: Transition, is_init: bool) EvalErr!void {
        if (self.stop) return;
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        assert(is_init or self.parent != null);
        assert(t.mult >= 1);
        self.result.generated += t.mult;
        if (!is_init) self.emitted_for_cur += @intCast(@min(t.mult, instruction_limit));

        if (self.prog.state_domain) |dom| {
            if (!try eval_predicate(self.prog, t.state, dom)) return error.Bail;
        }
        const allowed = try check_constraints(self.prog, t.state);
        if (!is_init) {
            for (self.prog.implied_actions) |range| {
                if (!try eval_action_predicate(self.prog, self.parent.?, t.state, range)) {
                    self.record_violation(.implied_action, .action_property, t.state, null);
                    return;
                }
            }
        }
        if (!allowed) {
            if (try check_invariants(self.prog, t, is_init)) |inv_idx| {
                self.record_violation(.invariant, .invariant, t.state, inv_idx);
            }
            return;
        }
        if (is_init) {
            for (self.prog.implied_inits) |range| {
                if (!try eval_predicate(self.prog, t.state, range)) {
                    self.record_violation(.implied_action, .action_property, t.state, null);
                    return;
                }
            }
        }
        const key = try canonicalize_key(self.prog, t.state);
        if (self.visited.needs_grow()) {
            self.visited.grow(self.gpa) catch {
                self.oom = true;
                return error.Bail;
            };
        }
        var ins = self.visited.insert(key);
        while (ins == .table_full and self.visited.pow2 < self.visited.max_pow2) {
            self.visited.grow(self.gpa) catch {
                self.oom = true;
                return error.Bail;
            };
            ins = self.visited.insert(key);
        }
        if (ins == .table_full) {
            self.record_violation(.table_full, .runtime_error, t.state, null);
            return;
        }
        if (ins == .duplicate) return;
        self.result.distinct += 1;
        if (try check_invariants(self.prog, t, is_init)) |inv_idx| {
            self.record_violation(.invariant, .invariant, t.state, inv_idx);
            return;
        }
        self.frontier_out.append(self.gpa, t.state) catch {
            self.oom = true;
            return error.Bail;
        };
    }

    fn emit_next(self: *SimContext, t: Transition) EvalErr!void {
        assert(self.parent != null);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        try self.handle_candidate(t, false);
    }
};

fn mark_state_limit(ctx: *SimContext, result: *GpuRunResult) void {
    assert(result.distinct > 0);
    assert(!ctx.stop or result.status != .ok);
    if (result.status == .ok) {
        result.violation = .state_limit;
        result.status = .runtime_error;
    }
    ctx.stop = true;
}

fn run_sim_init(
    prog: *const GpuProgram,
    ctx: *SimContext,
    result: *GpuRunResult,
    max_states: u64,
) Allocator.Error!void {
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    assert(!ctx.stop);
    for (prog.init_states) |s| {
        ctx.handle_candidate(.{ .state = s, .action_id = gpu_ir.no_action }, true) catch {
            if (ctx.oom) return error.OutOfMemory;
            ctx.record_violation(.runtime_bail, .runtime_error, s, null);
            break;
        };
        if (ctx.stop) break;
        if (max_states > 0 and result.distinct >= max_states) {
            mark_state_limit(ctx, result);
            break;
        }
    }
}

/// Executes `prog` through the deterministic GPU wave-by-wave BFS simulator.
pub fn run_sim(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
) Allocator.Error!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4);
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);

    var result: GpuRunResult = .{};
    const mode = gpu_ir.select_visited_mode(prog, cfg.visited_mode == .hash);
    var visited = if (mode == .dense_bitmap)
        try GpuVisitedTable.init_dense(gpa, prog.hash_layout, prog.total_bits)
    else
        try GpuVisitedTable.init(
            gpa,
            prog.hash_layout,
            cfg.initial_table_pow2,
            cfg.max_table_pow2,
            cfg.max_probe,
        );
    defer visited.deinit(gpa);

    var frontier_a: std.ArrayList(WordVal) = .empty;
    defer frontier_a.deinit(gpa);
    var frontier_b: std.ArrayList(WordVal) = .empty;
    defer frontier_b.deinit(gpa);

    var cur_in = &frontier_a;
    var cur_out = &frontier_b;
    const check_deadlock = cfg.check_deadlock and prog.check_deadlock;

    var ctx: SimContext = .{
        .gpa = gpa,
        .prog = prog,
        .visited = &visited,
        .frontier_out = cur_in,
        .result = &result,
    };
    try run_sim_init(prog, &ctx, &result, cfg.max_states);
    result.init_generated = result.generated;
    result.init_distinct = result.distinct;
    if (ctx.stop) {
        result.depth = 1;
        return finish_result(&result, &visited);
    }
    if (cur_in.items.len == 0 and result.generated > 0) result.depth = 1;

    while (cur_in.items.len > 0 and !ctx.stop) {
        try run_sim_wave(prog, &ctx, cur_in, cur_out, &result, check_deadlock, cfg.max_states);
        const tmp = cur_in;
        cur_in = cur_out;
        cur_out = tmp;
        if (!ctx.stop and cfg.max_states > 0 and result.distinct >= cfg.max_states) {
            mark_state_limit(&ctx, &result);
            break;
        }
    }
    return finish_result(&result, &visited);
}

fn run_sim_wave(
    prog: *const GpuProgram,
    ctx: *SimContext,
    cur_in: *const std.ArrayList(WordVal),
    cur_out: *std.ArrayList(WordVal),
    result: *GpuRunResult,
    check_deadlock: bool,
    max_states: u64,
) Allocator.Error!void {
    assert(cur_in.items.len > 0);
    assert(!ctx.stop);
    result.depth += 1;
    result.waves += 1;
    result.peak_frontier = @max(result.peak_frontier, @as(u32, @intCast(cur_in.items.len)));
    cur_out.clearRetainingCapacity();
    ctx.frontier_out = cur_out;
    for (cur_in.items) |cur_state| {
        ctx.parent = cur_state;
        ctx.emitted_for_cur = 0;
        expand_state(prog, cur_state, ctx, SimContext.emit_next) catch {
            if (ctx.oom) return error.OutOfMemory;
            ctx.record_violation(.runtime_bail, .runtime_error, cur_state, null);
            break;
        };
        if (ctx.stop) break;
        if (check_deadlock and ctx.emitted_for_cur == 0) {
            ctx.record_violation(.deadlock, .deadlock, cur_state, null);
            break;
        }
        if (max_states > 0 and result.distinct >= max_states) {
            mark_state_limit(ctx, result);
            break;
        }
    }
}

fn finish_result(result: *GpuRunResult, visited: *const GpuVisitedTable) GpuRunResult {
    assert(visited.count == result.distinct);
    assert(result.distinct <= result.generated or result.generated == 0);
    result.table_resizes = visited.resizes;
    result.max_probe_seen = visited.max_probe_seen;
    return result.*;
}

test "gpu_sim: PaxosCommit and MCLamportMutex full state-space parity" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    // Full PaxosCommit (RM={r1,r2}, Acceptor={a1,a2,a3}, Ballot={0,1}) -> 1,321,761 distinct!
    // Full MCLamportMutex (N=3, maxClock=6) -> 724,274 distinct!
    // Run full parity check when compiled in ReleaseSafe/ReleaseFast; check bounded depth in Debug.
    const is_debug = @import("builtin").mode == .debug;
    const targets = [_]struct { path: []const u8, expected_distinct: u64 }{
        .{
            .path = "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla",
            .expected_distinct = 1_321_761,
        },
        .{
            .path = "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
            .expected_distinct = 724_274,
        },
    };
    for (targets) |tgt| {
        std.Io.Dir.cwd().access(io, tgt.path, .{}) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_file(gpa, io, tgt.path, null, &.{});
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const sim = try run_sim(gpa, &prog, .{
            .initial_table_pow2 = if (is_debug) 12 else 21,
            .max_states = if (is_debug) 4096 else 0,
        });
        if (!is_debug) {
            try testing.expectEqual(types.CheckStatus.ok, sim.status);
            try testing.expectEqual(tgt.expected_distinct, sim.distinct);
        } else {
            try testing.expectEqual(types.CheckStatus.runtime_error, sim.status);
            try testing.expectEqual(GpuViolationKind.state_limit, sim.violation);
            try testing.expect(sim.distinct >= 4096);
        }
    }
}

test "gpu_sim: dense bitmap visited table is exact, never grows, rejects out-of-range keys" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const layout = gpu_ir.HashLayout.for_word_kind(.w32);
    var tbl = try GpuVisitedTable.init_dense(gpa, layout, 12);
    defer tbl.deinit(gpa);
    try testing.expectEqual(@as(usize, 128), tbl.dense_words.len);
    for (0..4096) |k| {
        var w = gpu_ir.word_zero;
        w[0] = (k * 2654435761) & 4095;
        const first = tbl.insert(w);
        try testing.expect(first == .fresh or first == .duplicate);
        try testing.expectEqual(InsertResult.duplicate, tbl.insert(w));
        try testing.expect(!tbl.needs_grow());
    }
    // 2654435761 is odd, so k -> k * c mod 4096 is a bijection: every key exactly once.
    try testing.expectEqual(@as(u64, 4096), tbl.count);
    for (tbl.dense_words) |word| try testing.expectEqual(std.math.maxInt(u32), word);
    var oob = gpu_ir.word_zero;
    oob[0] = 4096;
    try testing.expectEqual(InsertResult.table_full, tbl.insert(oob));
    try testing.expectEqual(@as(u32, 0), tbl.resizes);
    var tiny = try GpuVisitedTable.init_dense(gpa, layout, 1);
    defer tiny.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), tiny.dense_words.len);
    try testing.expectEqual(InsertResult.fresh, tiny.insert(gpu_ir.word_zero));
    oob[0] = 2;
    try testing.expectEqual(InsertResult.table_full, tiny.insert(oob));
}

test "gpu_sim: visited table strategies across w32, w64, w128, w256 with dynamic grow" {
    const testing = std.testing;
    const gpa = testing.allocator;
    inline for (.{ WordKind.w32, WordKind.w64, WordKind.w128, WordKind.w256 }) |kind| {
        var tbl = try GpuVisitedTable.init(gpa, gpu_ir.HashLayout.for_word_kind(kind), 4, 10, 256);
        defer tbl.deinit(gpa);
        for (0..64) |i| {
            var w = gpu_ir.word_zero;
            w[0] = @intCast(i * 17 + 3);
            if (gpu_ir.kind_lanes(kind) >= 2) w[1] = @intCast(i * 31 + 7);
            if (gpu_ir.kind_lanes(kind) >= 4) w[3] = @intCast(i * 53 + 11);
            if (tbl.needs_grow()) try tbl.grow(gpa);
            try testing.expectEqual(InsertResult.fresh, tbl.insert(w));
            try testing.expectEqual(InsertResult.duplicate, tbl.insert(w));
        }
        try testing.expectEqual(@as(u64, 64), tbl.count);
        try testing.expect(tbl.resizes > 0);
    }
}

test "gpu_sim: max_states truncation returns runtime_error with state_limit never ok" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla_src =
        \\---- MODULE BoundedViolation ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..5
        \\Init == x = 0
        \\Next == x < 5 /\ x' = x + 1
        \\Inv == x < 4
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const res = try run_sim(gpa, &prog, .{ .max_states = 2 });
    try testing.expectEqual(types.CheckStatus.runtime_error, res.status);
    try testing.expectEqual(GpuViolationKind.state_limit, res.violation);
    try testing.expect(res.status != .ok);
    var chk = try res.to_check_result(gpa);
    defer chk.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, chk.status);

    const init_tla =
        \\---- MODULE BoundedInit ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..5
        \\Init == x \in 0..5
        \\Next == x' = x
        \\Inv == x < 4
        \\====
    ;
    var loaded_init: gpu_ir.LoadedEnv = undefined;
    try loaded_init.load_buffers(gpa, io, init_tla, cfg_src);
    defer loaded_init.deinit(gpa);
    var prog_init = try gpu_ir.lower_env(gpa, &loaded_init.env, .{}, &diag);
    defer prog_init.deinit(gpa);
    const init_res = try run_sim(gpa, &prog_init, .{ .max_states = 2 });
    try testing.expectEqual(types.CheckStatus.runtime_error, init_res.status);
    try testing.expectEqual(GpuViolationKind.state_limit, init_res.violation);
    try testing.expect(init_res.status != .ok);
}

test "gpu_sim: catches stricter range and subset invariants after wider type invariants" {
    const gpu_lower = @import("gpu_lower.zig");
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const int_tla =
        \\---- MODULE WideBeforeTightIntSim ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Wide == x \in 0..2
        \\Tight == x \in 0..0
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT Wide\nINVARIANT Tight\n";
    var loaded_int: gpu_ir.LoadedEnv = undefined;
    try loaded_int.load_buffers(gpa, io, int_tla, cfg_src);
    defer loaded_int.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog_int = try gpu_lower.try_lower_extended(gpa, &loaded_int.env, .{}, &diag);
    defer prog_int.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_int.invariants.len);
    try testing.expectEqualStrings("Tight", prog_int.invariants[0].name);
    const res_int = try run_sim(gpa, &prog_int, .{});
    try testing.expectEqual(types.CheckStatus.invariant, res_int.status);
    try testing.expectEqual(GpuViolationKind.invariant, res_int.violation);
    try testing.expectEqualStrings("Tight", res_int.violated_name.?);
    try testing.expectEqual(@as(u64, 1), res_int.violation_state.?[0]);

    const sub_tla =
        \\---- MODULE WideBeforeTightSubsetSim ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s = {1}
        \\Next == s' = {1, 2}
        \\Wide == s \subseteq {1, 2}
        \\Tight == s \subseteq {1}
        \\====
    ;
    var loaded_sub: gpu_ir.LoadedEnv = undefined;
    try loaded_sub.load_buffers(gpa, io, sub_tla, cfg_src);
    defer loaded_sub.deinit(gpa);
    var prog_sub = try gpu_lower.try_lower_extended(gpa, &loaded_sub.env, .{}, &diag);
    defer prog_sub.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_sub.invariants.len);
    try testing.expectEqualStrings("Tight", prog_sub.invariants[0].name);
    const res_sub = try run_sim(gpa, &prog_sub, .{});
    try testing.expectEqual(types.CheckStatus.invariant, res_sub.status);
    try testing.expectEqual(GpuViolationKind.invariant, res_sub.violation);
    try testing.expectEqualStrings("Tight", res_sub.violated_name.?);
    try testing.expectEqual(@as(u64, 0b11), res_sub.violation_state.?[0]);
}
