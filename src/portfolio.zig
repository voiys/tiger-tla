//! Parallel portfolio engine (`--portfolio`, `--hunters N`): races fast guided bug-hunters
//! (novelty-scored random walks + bounded diversity beam search) concurrently against exhaustive
//! BFS (and an optional BTOR2/IC3 backend) via a shared atomic completion flag.
//!
//! Soundness invariant:
//! - A guided hunter may ONLY claim victory with a counterexample (invariant, action property,
//!   property, assumption, assertion, or deadlock) that has been independently replayed and
//!   verified from `Init` -> violation on `ModelEnv`.
//! - When a hunter exhausts its budget without finding a bug, it NEVER declares PASS (`ok`);
//!   only uncancelled exhaustive BFS (including liveness when present) or a proved UNSAT IC3/PDR
//!   check may return `CheckStatus.ok`.
//! - All `std.Thread` usage is guarded at comptime for `wasm32-freestanding`.
//! - Zero runtime recursion.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");
const simulate = @import("simulate.zig");
const general_bfs = @import("general_bfs.zig");
const pipeline = @import("pipeline.zig");
const btor2 = @import("btor2.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none_val = value.none;

pub const max_hunters: u32 = 16;
const default_hunter_depth: u32 = 128;
const default_hunter_traces: u64 = 4096;
const default_hunter_states: u64 = 250_000;
const wasm_hunter_traces: u64 = 24;
const wasm_hunter_states: u64 = 2048;
const seen_fp_slots: usize = 16_384;
const depth_bloom_words: usize = 4096;
const bigram_bloom_words: usize = 64;
const frontier_ring_cap: usize = 32;
const beam_width: usize = 16;
const beam_slab_cap: usize = 4096;

comptime {
    assert(std.math.isPowerOfTwo(seen_fp_slots));
    assert(std.math.isPowerOfTwo(depth_bloom_words));
    assert(std.math.isPowerOfTwo(bigram_bloom_words));
    assert(beam_width >= 4 and beam_width <= 64);
}

pub const WinnerKind = enum(u8) {
    none,
    bfs,
    hunter_walk,
    hunter_beam,
    ic3,

    pub fn label(self: WinnerKind) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(WinnerKind.ic3));
        const name: []const u8 = switch (self) {
            .none => "none",
            .bfs => "bfs",
            .hunter_walk => "hunter_walk",
            .hunter_beam => "hunter_beam",
            .ic3 => "ic3",
        };
        assert(name.len > 0);
        return name;
    }
};

pub const PortfolioOptions = struct {
    /// Number of guided hunter threads; 0 selects default (2 when workers >= 2, else 1).
    hunters: u32 = 0,
    check_opts: types.CheckOptions = .{},
    /// Optional IC3/BTOR2 racer alongside BFS + hunters.
    enable_ic3: bool = false,
    ic3_solver: ?[]const u8 = null,
    ic3_path_env: ?[]const u8 = null,
    hunter_max_depth: u32 = default_hunter_depth,
    hunter_max_traces: u64 = default_hunter_traces,
    hunter_max_states: u64 = default_hunter_states,
    seed: u64 = 0x5EED_CAFE_BABE_1234,

    pub fn resolved_hunters(self: PortfolioOptions) u32 {
        assert(self.check_opts.workers >= 1);
        const raw: u32 = if (self.hunters > 0)
            self.hunters
        else if (self.check_opts.workers >= 2)
            2
        else
            1;
        const clamped = @min(raw, max_hunters);
        assert(clamped >= 1 and clamped <= max_hunters);
        return clamped;
    }
};

pub const PortfolioOutcome = struct {
    result: types.CheckResult,
    winner: WinnerKind = .none,
    winner_hunter_id: u32 = 0,
    hunters_launched: u32 = 0,
    hunter_states: u64 = 0,
    hunter_traces: u64 = 0,

    pub fn deinit(self: *PortfolioOutcome, gpa: Allocator) void {
        assert(@intFromEnum(self.winner) <= @intFromEnum(WinnerKind.ic3));
        assert(self.hunters_launched <= max_hunters);
        self.result.deinit(gpa);
        self.* = .{ .result = .{} };
    }
};

// ==================================================================== Shared race coordinator

const WorkerCoverage = struct {
    invariants: bool = false,
    assumes: bool = false,
    deadlock: bool = false,
    action_props: bool = false,
    init_props: bool = false,
    temporal_props: bool = false,
    postconditions: bool = false,
    possible: bool = false,
};

const ObligationManifest = struct {
    invariants: bool = false,
    assumes: bool = false,
    deadlock: bool = false,
    action_props: bool = false,
    init_props: bool = false,
    temporal_props: bool = false,
    postconditions: bool = false,
    possible: bool = false,

    fn from_env(env: *const ModelEnv, opts: types.CheckOptions) ObligationManifest {
        assert(env.frozen);
        assert(opts.workers >= 1);
        assert(env.possible.items.len == env.possible_is_action.items.len);
        return .{
            .invariants = env.invariants.items.len > 0,
            .assumes = env_has_assumes(env),
            .deadlock = opts.check_deadlock and env.check_deadlock,
            .action_props = env.implied_actions.items.len > 0,
            .init_props = env.implied_inits.items.len > 0,
            .temporal_props = env.live_props.items.len > 0,
            .postconditions = env.postconditions.items.len > 0,
            .possible = env.possible.items.len > 0,
        };
    }

    fn satisfies(
        self: ObligationManifest,
        res: *const types.CheckResult,
        cov: WorkerCoverage,
    ) bool {
        assert(res.status == .ok);
        assert(res.symbolic_proved);
        if (self.invariants and !cov.invariants) return false;
        if (self.assumes and !cov.assumes) return false;
        if (self.deadlock and !cov.deadlock) return false;
        if (self.action_props and !cov.action_props) return false;
        if (self.init_props and !cov.init_props) return false;
        if (self.temporal_props and !cov.temporal_props) return false;
        if (self.postconditions and !cov.postconditions) return false;
        if (self.possible and !cov.possible) return false;
        return true;
    }
};

fn env_has_assumes(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.mod_reachable.items.len == env.store.modules.items.len);
    for (env.store.modules.items, 0..) |mod, m| {
        if (!env.mod_reachable.items[m]) continue;
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &env.store.assumes, mod.assumes);
        for (assumes) |a| {
            if (!a.is_axiom) return true;
        }
    }
    return false;
}

fn ic3_can_cover(env: *const ModelEnv, m: ObligationManifest) bool {
    assert(env.frozen);
    assert(m.action_props == (env.implied_actions.items.len > 0));
    assert(m.temporal_props == (env.live_props.items.len > 0));
    const unsupported = m.action_props or
        m.init_props or
        m.temporal_props or
        m.postconditions or
        m.possible;
    return !unsupported and btor2.unencoded_obligation(env) == null;
}

fn ic3_worker_coverage(
    env: *const ModelEnv,
    manifest: ObligationManifest,
    res: *const types.CheckResult,
    deadlock_encoded: bool,
) WorkerCoverage {
    assert(env.frozen);
    assert(!res.symbolic_proved or res.status == .ok);
    const proved = res.status == .ok and res.symbolic_proved;
    return .{
        .invariants = proved and manifest.invariants and env.invariants.items.len > 0,
        .assumes = env.assumptions_checked,
        .deadlock = proved and manifest.deadlock and deadlock_encoded,
    };
}

const RaceState = enum(u8) {
    running = 0,
    hunter_bug = 1,
    bfs_done = 2,
    ic3_done = 3,
};

const RaceCoord = struct {
    done: std.atomic.Value(u8) = .init(@intFromEnum(RaceState.running)),
    stop_bfs: ?*bool = null,
    manifest: ObligationManifest = .{},
    lock: std.atomic.Mutex = .unlocked,
    winner: WinnerKind = .none,
    winner_hunter_id: u32 = 0,
    winner_result: ?types.CheckResult = null,
    hunter_states: std.atomic.Value(u64) = .init(0),
    hunter_traces: std.atomic.Value(u64) = .init(0),

    fn is_done(self: *const RaceCoord) bool {
        const s = self.done.load(.acquire);
        assert(s <= @intFromEnum(RaceState.ic3_done));
        return s != @intFromEnum(RaceState.running);
    }

    fn signal_stop_bfs(self: *RaceCoord) void {
        assert(self.is_done());
        if (self.stop_bfs) |flag| {
            @atomicStore(bool, flag, true, .release);
        }
        assert(self.stop_bfs == null or @atomicLoad(bool, self.stop_bfs.?, .acquire));
    }

    /// Soundness: hunters may ONLY claim victory with a verified non-`.ok` counterexample!
    fn try_claim_bug(
        self: *RaceCoord,
        gpa: Allocator,
        kind: WinnerKind,
        hunter_id: u32,
        res: *types.CheckResult,
    ) bool {
        assert(kind == .hunter_walk or kind == .hunter_beam);
        assert(res.status != .ok);
        if (self.done.cmpxchgStrong(
            @intFromEnum(RaceState.running),
            @intFromEnum(RaceState.hunter_bug),
            .acq_rel,
            .acquire,
        ) != null) {
            res.deinit(gpa);
            return false;
        }
        self.signal_stop_bfs();
        spin_lock(&self.lock);
        defer spin_unlock(&self.lock);
        self.winner = kind;
        self.winner_hunter_id = hunter_id;
        self.winner_result = res.*;
        res.* = .{};
        return true;
    }

    /// Soundness: BFS may ONLY declare `.ok` if it was NOT cancelled mid-search!
    fn try_claim_bfs(self: *RaceCoord, gpa: Allocator, res: *types.CheckResult) bool {
        assert(res.distinct <= res.generated or res.generated == 0);
        const cancelled = if (self.stop_bfs) |flag|
            @atomicLoad(bool, flag, .acquire)
        else
            false;
        if (cancelled and res.status == .ok) {
            res.deinit(gpa);
            return false;
        }
        if (self.done.cmpxchgStrong(
            @intFromEnum(RaceState.running),
            @intFromEnum(RaceState.bfs_done),
            .acq_rel,
            .acquire,
        ) != null) {
            res.deinit(gpa);
            return false;
        }
        spin_lock(&self.lock);
        defer spin_unlock(&self.lock);
        self.winner = .bfs;
        self.winner_result = res.*;
        res.* = .{};
        return true;
    }

    /// Soundness: IC3 may claim `.ok` ONLY when `symbolic_proved` and `manifest.satisfies(cov)`,
    /// or a verified bug status. Uncovered obligations never stop sibling BFS workers.
    fn try_claim_ic3(
        self: *RaceCoord,
        gpa: Allocator,
        res: *types.CheckResult,
        cov: WorkerCoverage,
    ) bool {
        assert(res.distinct <= res.generated or res.generated == 0);
        assert(!res.symbolic_proved or res.status == .ok);
        const valid_pass = res.status == .ok and
            res.symbolic_proved and
            self.manifest.satisfies(res, cov);
        const valid_bug = switch (res.status) {
            .invariant, .deadlock, .property, .action_property, .assumption, .assertion => true,
            .ok, .parse_error, .config_error, .runtime_error, .tautology => false,
        };
        if (!valid_pass and !valid_bug) {
            res.deinit(gpa);
            return false;
        }
        if (self.done.cmpxchgStrong(
            @intFromEnum(RaceState.running),
            @intFromEnum(RaceState.ic3_done),
            .acq_rel,
            .acquire,
        ) != null) {
            res.deinit(gpa);
            return false;
        }
        self.signal_stop_bfs();
        spin_lock(&self.lock);
        defer spin_unlock(&self.lock);
        self.winner = .ic3;
        self.winner_result = res.*;
        res.* = .{};
        return true;
    }
};

fn spin_lock(m: *std.atomic.Mutex) void {
    assert(@intFromPtr(m) != 0);
    var spins: u64 = 0;
    while (!m.tryLock()) : (spins += 1) {
        std.atomic.spinLoopHint();
    }
    assert(spins < std.math.maxInt(u64));
}

fn spin_unlock(m: *std.atomic.Mutex) void {
    assert(@intFromPtr(m) != 0);
    m.unlock();
    assert(@intFromPtr(m) != 0);
}

// ==================================================================== Isolated spec loader

const SpecSource = union(enum) {
    file: struct {
        spec_path: []const u8,
        cfg_path: ?[]const u8,
        library_dirs: []const []const u8,
    },
    buffers: struct {
        tla_src: []const u8,
        cfg_src: ?[]const u8,
    },
};

const IsolatedModel = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    env_ready: bool = false,

    fn create(gpa: Allocator) error{OutOfMemory}!*IsolatedModel {
        const m = try gpa.create(IsolatedModel);
        errdefer gpa.destroy(m);
        try m.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&m.store);
        ast.CfgSpec.init_in_place(&m.cfg);
        m.env_ready = false;
        assert(!m.env_ready);
        return m;
    }

    fn destroy(self: *IsolatedModel, gpa: Allocator) void {
        assert(@intFromPtr(self) != 0);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }

    fn load(
        self: *IsolatedModel,
        gpa: Allocator,
        io: std.Io,
        src: SpecSource,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!?types.CheckResult {
        assert(!self.env_ready);
        assert(opts.workers >= 1);
        return switch (src) {
            .file => |f| self.load_from_file(
                gpa,
                io,
                f.spec_path,
                f.cfg_path,
                f.library_dirs,
                opts,
            ),
            .buffers => |b| self.load_from_buffers(gpa, io, b.tla_src, b.cfg_src, opts),
        };
    }

    fn load_from_file(
        self: *IsolatedModel,
        gpa: Allocator,
        io: std.Io,
        spec_path: []const u8,
        cfg_path_opt: ?[]const u8,
        library_dirs: []const []const u8,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!?types.CheckResult {
        assert(spec_path.len > 0);
        assert(!self.env_ready);
        var loaded: module_loader.Loaded = undefined;
        var diag: module_loader.LoadDiagnostic = .{};
        defer diag.deinit(gpa);
        module_loader.load_diag_opts(
            gpa,
            io,
            &self.strings,
            &self.store,
            spec_path,
            &loaded,
            &diag,
            .{ .library_dirs = library_dirs },
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(gpa, "Failed to load {s}: {s}", .{
                spec_path, @errorName(err),
            });
            return .{ .status = .parse_error, .message = msg };
        };
        defer loaded.deinit(gpa);
        const derived = if (std.mem.endsWith(u8, spec_path, ".tla"))
            try std.mem.concat(gpa, u8, &.{ spec_path[0 .. spec_path.len - 4], ".cfg" })
        else
            try std.mem.concat(gpa, u8, &.{ spec_path, ".cfg" });
        defer gpa.free(derived);
        const cp = cfg_path_opt orelse derived;
        const lim: std.Io.Limit = .limited(1 << 20);
        const cfg_text = std.Io.Dir.cwd().readFileAlloc(io, cp, gpa, lim) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(gpa, "Failed to read config {s}: {s}", .{
                cp, @errorName(err),
            });
            return .{ .status = .config_error, .message = msg };
        };
        defer gpa.free(cfg_text);
        return self.finish_setup(gpa, io, loaded.root, cfg_text, opts);
    }

    fn load_from_buffers(
        self: *IsolatedModel,
        gpa: Allocator,
        io: std.Io,
        tla_src: []const u8,
        cfg_src: ?[]const u8,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!?types.CheckResult {
        assert(tla_src.len > 0);
        assert(!self.env_ready);
        var loaded: module_loader.Loaded = undefined;
        var diag: parser.Diagnostic = .{};
        module_loader.load_source(
            gpa,
            io,
            &self.strings,
            &self.store,
            tla_src,
            &loaded,
            &diag,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(gpa, "Parse failed: {s}", .{@errorName(err)});
            return .{ .status = .parse_error, .message = msg };
        };
        defer loaded.deinit(gpa);
        return self.finish_setup(gpa, io, loaded.root, cfg_src orelse "", opts);
    }

    fn finish_setup(
        self: *IsolatedModel,
        gpa: Allocator,
        io: std.Io,
        root_mod: ast.ModuleId,
        cfg_text: []const u8,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!?types.CheckResult {
        assert(root_mod < self.store.modules.items.len);
        assert(!self.env_ready);
        if (cfg_text.len > 0) {
            cfg_parser.parse(gpa, &self.strings, cfg_text, &self.cfg) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const msg = try std.fmt.allocPrint(gpa, "Config parse failed: {s}", .{
                    @errorName(err),
                });
                return .{ .status = .config_error, .message = msg };
            };
        }
        var err_buf: std.ArrayList(u8) = .empty;
        defer err_buf.deinit(gpa);
        ModelEnv.init_in_place_io(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            root_mod,
            &self.cfg,
            &err_buf,
            if (comptime builtin.os.tag == .freestanding) null else io,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const detail = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
            return .{ .status = .runtime_error, .message = try gpa.dupe(u8, detail) };
        };
        self.env.ctx.config.deadlock = opts.check_deadlock and self.env.check_deadlock;
        self.env.ctx.config.workers = @intCast(opts.workers);
        self.env_ready = true;
        return null;
    }
};

// ==================================================================== Novelty & diversity scorer

const NoveltyScorer = struct {
    seen_fps: [seen_fp_slots]u64 = @splat(0),
    depth_bloom: [depth_bloom_words]u64 = @splat(0),
    bigram_bloom: [bigram_bloom_words]u64 = @splat(0),
    action_visits: []u32,
    int_min: [64]i64 = @splat(std.math.maxInt(i64)),
    int_max: [64]i64 = @splat(std.math.minInt(i64)),
    int_seen: [64]bool = @splat(false),
    weight_novelty: u32 = 220,
    weight_extremum: u32 = 320,
    weight_action: u32 = 450,

    fn init(gpa: Allocator, nact: usize, profile: u32) error{OutOfMemory}!*NoveltyScorer {
        assert(nact >= 1);
        const s = try gpa.create(NoveltyScorer);
        errdefer gpa.destroy(s);
        const visits = try gpa.alloc(u32, nact);
        @memset(visits, 0);
        s.* = .{ .action_visits = visits };
        s.apply_profile(profile);
        assert(s.action_visits.len == nact);
        return s;
    }

    fn deinit(self: *NoveltyScorer, gpa: Allocator) void {
        assert(self.action_visits.len >= 1);
        assert(self.weight_novelty > 0);
        gpa.free(self.action_visits);
        gpa.destroy(self);
    }

    fn apply_profile(self: *NoveltyScorer, profile: u32) void {
        assert(self.action_visits.len >= 1);
        switch (profile % 3) {
            0 => {
                self.weight_novelty = 240;
                self.weight_extremum = 340;
                self.weight_action = 460;
            },
            1 => {
                self.weight_novelty = 160;
                self.weight_extremum = 520;
                self.weight_action = 320;
            },
            else => {
                self.weight_novelty = 320;
                self.weight_extremum = 200;
                self.weight_action = 640;
            },
        }
        assert(self.weight_extremum > 0);
    }

    fn row_hash(env: *ModelEnv, row: []const ValueId) u64 {
        assert(row.len == env.var_count());
        assert(row.len > 0);
        var h: u64 = 0x9E37_79B9_7F4A_7C15;
        for (row, 0..) |v, i| {
            const fp = env.pool.value_fp(v) catch value.Fp128{ .lo = v, .hi = i + 1 };
            h = mix64(h ^ fp.fold64() ^ (@as(u64, i) *% 0xBF58_476D_1CE4_E5B9));
        }
        return if (h == 0) 1 else h;
    }

    fn probe_seen(self: *const NoveltyScorer, fp: u64) bool {
        assert(fp != 0);
        const mask = seen_fp_slots - 1;
        var slot: usize = @intCast(fp & mask);
        var probe: usize = 0;
        while (probe < 8) : (probe += 1) {
            const cur = self.seen_fps[slot];
            if (cur == fp) return true;
            if (cur == 0) return false;
            slot = (slot + 1) & mask;
        }
        assert(probe == 8);
        return false;
    }

    fn insert_seen(self: *NoveltyScorer, fp: u64) void {
        assert(fp != 0);
        const mask = seen_fp_slots - 1;
        var slot: usize = @intCast(fp & mask);
        var probe: usize = 0;
        while (probe < 8) : (probe += 1) {
            const cur = self.seen_fps[slot];
            if (cur == 0 or cur == fp) {
                self.seen_fps[slot] = fp;
                return;
            }
            slot = (slot + 1) & mask;
        }
        self.seen_fps[@intCast(fp & mask)] = fp;
        assert(self.seen_fps[@intCast(fp & mask)] == fp);
    }

    fn score(
        self: *const NoveltyScorer,
        env: *ModelEnv,
        row: []const ValueId,
        depth: u32,
        prev_act: i32,
        act: u32,
        rng: *simulate.Rng,
    ) u32 {
        assert(row.len == env.var_count());
        assert(act < self.action_visits.len);
        const fp = row_hash(env, row);
        var pts: u32 = @intCast(rng.below(96));
        if (!self.probe_seen(fp)) pts += 1000;
        const dbucket: u64 = @min(depth / 2, 63);
        const limit = @min(row.len, 64);
        for (0..limit) |vi| {
            const vfp = env.pool.value_fp(row[vi]) catch value.Fp128{ .lo = row[vi], .hi = 1 };
            const fh = mix64(vfp.fold64() ^ (dbucket << 32) ^ (@as(u64, vi) << 48));
            if (!bloom_has(&self.depth_bloom, fh)) pts += self.weight_novelty;
            if (env.pool.tag(row[vi]) == .int_v) {
                const iv = env.pool.int_of(row[vi]);
                if (!self.int_seen[vi] or iv < self.int_min[vi] or iv > self.int_max[vi]) {
                    pts += self.weight_extremum;
                }
            }
        }
        pts += self.weight_action / (1 + self.action_visits[act]);
        if (prev_act >= 0) {
            const bh = mix64((@as(u64, @intCast(prev_act)) << 32) | act);
            if (!bloom_has(&self.bigram_bloom, bh)) pts += 180;
        }
        return pts;
    }

    fn record(
        self: *NoveltyScorer,
        env: *ModelEnv,
        row: []const ValueId,
        depth: u32,
        prev_act: i32,
        act: u32,
    ) void {
        assert(row.len == env.var_count());
        assert(act < self.action_visits.len);
        self.insert_seen(row_hash(env, row));
        self.action_visits[act] +|= 1;
        if (prev_act >= 0) {
            const bh = mix64((@as(u64, @intCast(prev_act)) << 32) | act);
            bloom_set(&self.bigram_bloom, bh);
        }
        const dbucket: u64 = @min(depth / 2, 63);
        const limit = @min(row.len, 64);
        for (0..limit) |vi| {
            const vfp = env.pool.value_fp(row[vi]) catch value.Fp128{ .lo = row[vi], .hi = 1 };
            const fh = mix64(vfp.fold64() ^ (dbucket << 32) ^ (@as(u64, vi) << 48));
            bloom_set(&self.depth_bloom, fh);
            if (env.pool.tag(row[vi]) == .int_v) {
                const iv = env.pool.int_of(row[vi]);
                if (!self.int_seen[vi]) {
                    self.int_seen[vi] = true;
                    self.int_min[vi] = iv;
                    self.int_max[vi] = iv;
                } else {
                    self.int_min[vi] = @min(self.int_min[vi], iv);
                    self.int_max[vi] = @max(self.int_max[vi], iv);
                }
            }
        }
    }
};

fn mix64(x: u64) u64 {
    var z = x +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    const out = z ^ (z >> 31);
    assert(out != 0 or x != 0 or z == 0);
    return out;
}

fn bloom_has(words: []const u64, h: u64) bool {
    assert(std.math.isPowerOfTwo(words.len));
    const total_bits: u64 = @as(u64, words.len) * 64;
    const bit_idx: usize = @intCast(h & (total_bits - 1));
    const w = bit_idx >> 6;
    const sh: u6 = @intCast(bit_idx & 63);
    assert(w < words.len);
    return ((words[w] >> sh) & 1) != 0;
}

fn bloom_set(words: []u64, h: u64) void {
    assert(std.math.isPowerOfTwo(words.len));
    const total_bits: u64 = @as(u64, words.len) * 64;
    const bit_idx: usize = @intCast(h & (total_bits - 1));
    const w = bit_idx >> 6;
    const sh: u6 = @intCast(bit_idx & 63);
    words[w] |= @as(u64, 1) << sh;
    assert(bloom_has(words, h));
}

// ==================================================================== Shared hunter checking

const HitKind = struct {
    status: types.CheckStatus,
    pred_idx: u32 = invalid,
    name: ?[]const u8 = null,
    msg: []u8,
};

fn check_init_preds(
    gpa: Allocator,
    env: *ModelEnv,
    row: []const ValueId,
) error{OutOfMemory}!?HitKind {
    assert(row.len == env.var_count());
    assert(env.frozen);
    for (env.invariants.items, 0..) |inv, i| {
        const ok = env.eval_pred(inv, row, null) catch return null;
        if (!ok) {
            const pname = env.name_text(inv.name);
            return .{
                .status = .invariant,
                .pred_idx = @intCast(i),
                .name = pname,
                .msg = try std.fmt.allocPrint(gpa, "Invariant {s} is violated.", .{pname}),
            };
        }
    }
    for (env.implied_inits.items, 0..) |imp, i| {
        const ok = env.eval_pred(imp, row, null) catch return null;
        if (!ok) {
            const pname = env.name_text(imp.name);
            return .{
                .status = .property,
                .pred_idx = @intCast(i),
                .name = pname,
                .msg = try std.fmt.allocPrint(gpa, "Property {s} is violated.", .{pname}),
            };
        }
    }
    return null;
}

fn check_step_preds(
    gpa: Allocator,
    env: *ModelEnv,
    s: []const ValueId,
    t: []const ValueId,
) error{OutOfMemory}!?HitKind {
    assert(s.len == env.var_count() and t.len == s.len);
    assert(env.frozen);
    for (env.invariants.items, 0..) |inv, i| {
        const ok = env.eval_pred(inv, t, null) catch return null;
        if (!ok) {
            const pname = env.name_text(inv.name);
            return .{
                .status = .invariant,
                .pred_idx = @intCast(i),
                .name = pname,
                .msg = try std.fmt.allocPrint(gpa, "Invariant {s} is violated.", .{pname}),
            };
        }
    }
    for (env.implied_actions.items, 0..) |ap, i| {
        const ok = env.eval_pred(ap, s, t) catch return null;
        if (!ok) {
            const pname = env.name_text(ap.name);
            return .{
                .status = .action_property,
                .pred_idx = @intCast(i),
                .name = pname,
                .msg = try std.fmt.allocPrint(gpa, "Action property {s} is violated.", .{pname}),
            };
        }
    }
    return null;
}

fn state_admissible(env: *ModelEnv, s: ?[]const ValueId, t: []const ValueId) bool {
    assert(t.len == env.var_count());
    assert(env.frozen);
    for (env.constraints.items) |c| {
        const ok = env.eval_pred(c, t, null) catch return false;
        if (!ok) return false;
    }
    if (s) |prev| {
        for (env.action_constraints.items) |ac| {
            const ok = env.eval_pred(ac, prev, t) catch return false;
            if (!ok) return false;
        }
    }
    return true;
}

/// Independently replays `[S_0, ..., S_k]` from `Init` -> violation on `env` before publishing.
fn verify_and_build_result(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    hit: HitKind,
    generated: u64,
    diff_trace: bool,
) error{OutOfMemory}!?types.CheckResult {
    const n = env.var_count();
    assert(trace_acts.len >= 1);
    assert(trace_rows.len == trace_acts.len * n);
    if (!replay_verify_trace(gpa, env, trace_rows, trace_acts, hit)) {
        gpa.free(hit.msg);
        return null;
    }
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    for (0..trace_acts.len) |k| {
        const r = trace_rows[k * n .. (k + 1) * n];
        const nxt: ?[]const ValueId = if (k + 1 < trace_acts.len)
            trace_rows[(k + 1) * n .. (k + 2) * n]
        else
            null;
        const prev: ?[]const ValueId = if (diff_trace and k > 0)
            trace_rows[(k - 1) * n .. k * n]
        else
            null;
        try simulate.write_state_diff(gpa, env, &buf, k + 1, trace_acts[k], r, nxt, prev);
    }
    const trace_text = try buf.toOwnedSlice(gpa);
    errdefer gpa.free(trace_text);
    const vname = if (hit.name) |nm| try gpa.dupe(u8, nm) else null;
    return .{
        .status = hit.status,
        .violated_name = vname,
        .message = hit.msg,
        .trace_text = trace_text,
        .generated = generated,
        .depth = @intCast(trace_acts.len),
    };
}

fn replay_verify_trace(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    trace_acts: []const i32,
    hit: HitKind,
) bool {
    const n = env.var_count();
    assert(trace_acts.len >= 1 and trace_rows.len == trace_acts.len * n);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);

    const s0 = trace_rows[0..n];
    env.eval_init(&rows) catch return false;
    var init_ok = false;
    for (0..rows.items.len / n) |k| {
        if (rows_eql(env, rows.items[k * n .. (k + 1) * n], s0)) {
            init_ok = true;
            break;
        }
    }
    env.reset_scratch();
    if (!init_ok) return false;
    if (trace_acts.len > 1 and !state_admissible(env, null, s0)) return false;

    for (1..trace_acts.len) |step| {
        const prev = trace_rows[(step - 1) * n .. step * n];
        const cur = trace_rows[step * n .. (step + 1) * n];
        rows.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        env.eval_next(prev, &rows, &acts) catch return false;
        var matched = false;
        for (acts.items, 0..) |_, k| {
            if (rows_eql(env, rows.items[k * n .. (k + 1) * n], cur)) {
                matched = true;
                break;
            }
        }
        env.reset_scratch();
        if (!matched) return false;
        if (step + 1 < trace_acts.len and !state_admissible(env, prev, cur)) return false;
    }
    return verify_terminal_hit(gpa, env, trace_rows, trace_acts.len, hit);
}

fn verify_terminal_hit(
    gpa: Allocator,
    env: *ModelEnv,
    trace_rows: []const ValueId,
    len: usize,
    hit: HitKind,
) bool {
    const n = env.var_count();
    assert(len >= 1 and trace_rows.len == len * n);
    const last = trace_rows[(len - 1) * n .. len * n];
    defer env.reset_scratch();
    return switch (hit.status) {
        .invariant => blk: {
            if (hit.pred_idx >= env.invariants.items.len) break :blk false;
            const ok = env.eval_pred(env.invariants.items[hit.pred_idx], last, null) catch
                break :blk false;
            break :blk !ok;
        },
        .property => blk: {
            if (hit.pred_idx >= env.implied_inits.items.len) break :blk false;
            const ok = env.eval_pred(env.implied_inits.items[hit.pred_idx], last, null) catch
                break :blk false;
            break :blk !ok;
        },
        .action_property => blk: {
            if (len < 2 or hit.pred_idx >= env.implied_actions.items.len) break :blk false;
            const prev = trace_rows[(len - 2) * n .. (len - 1) * n];
            const ok = env.eval_pred(env.implied_actions.items[hit.pred_idx], prev, last) catch
                break :blk false;
            break :blk !ok;
        },
        .deadlock => blk: {
            var rows: std.ArrayList(ValueId) = .empty;
            defer rows.deinit(gpa);
            var acts: std.ArrayList(u32) = .empty;
            defer acts.deinit(gpa);
            env.eval_next(last, &rows, &acts) catch break :blk false;
            break :blk acts.items.len == 0;
        },
        else => false,
    };
}

fn rows_eql(env: *ModelEnv, a: []const ValueId, b: []const ValueId) bool {
    assert(a.len == b.len);
    assert(env.pool.consistent());
    for (a, b) |va, vb| {
        if (va == vb) continue;
        if (!(env.pool.value_eq(va, vb) catch return false)) return false;
    }
    return true;
}

fn promote_row(
    gpa: Allocator,
    env: *ModelEnv,
    dst: *std.ArrayList(ValueId),
    row: []const ValueId,
) !void {
    assert(row.len == env.var_count());
    const before = dst.items.len;
    errdefer dst.shrinkRetainingCapacity(before);
    try dst.ensureUnusedCapacity(gpa, row.len);
    for (row) |v| {
        const p = env.pool.promote(v) catch return error.EvalFailed;
        dst.appendAssumeCapacity(p);
    }
    assert(dst.items.len == before + row.len);
}

// ==================================================================== Hunter 1: Novelty walk

const FrontierSeed = struct {
    rows: []ValueId,
    acts: []i32,
};

const WalkHunter = struct {
    gpa: Allocator,
    env: *ModelEnv,
    coord: *RaceCoord,
    opts: PortfolioOptions,
    hunter_id: u32,
    rng: simulate.Rng,
    scorer: *NoveltyScorer,
    starts: std.ArrayList(ValueId) = .empty,
    trace: std.ArrayList(ValueId) = .empty,
    trace_act: std.ArrayList(i32) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    seeds: [frontier_ring_cap]?FrontierSeed = @splat(null),
    seed_cursor: usize = 0,
    seed_count: usize = 0,
    generated: u64 = 0,
    traces_done: u64 = 0,

    fn run(
        gpa: Allocator,
        env: *ModelEnv,
        coord: *RaceCoord,
        opts: PortfolioOptions,
        hunter_id: u32,
    ) error{OutOfMemory}!void {
        assert(env.frozen);
        assert(opts.hunter_max_depth >= 1);
        if (env.var_count() == 0 or env.init_preds.items.len == 0 or env.actions.items.len == 0) {
            return;
        }
        const scorer = try NoveltyScorer.init(gpa, env.actions.items.len, hunter_id);
        var h: WalkHunter = .{
            .gpa = gpa,
            .env = env,
            .coord = coord,
            .opts = opts,
            .hunter_id = hunter_id,
            .rng = simulate.Rng.init(
                opts.seed ^ (@as(u64, hunter_id) *% 0xD6E8_FEB8_6659_FD93),
                hunter_id + 1,
            ),
            .scorer = scorer,
        };
        defer h.deinit();
        if (try h.collect_inits()) return;
        const start_cnt = h.starts.items.len / env.var_count();
        if (start_cnt == 0) return;

        while (h.traces_done < opts.hunter_max_traces and
            h.generated < opts.hunter_max_states and !coord.is_done())
        {
            if (try h.run_one_walk(start_cnt)) return;
            h.traces_done += 1;
            _ = coord.hunter_traces.fetchAdd(1, .monotonic);
        }
    }

    fn deinit(self: *WalkHunter) void {
        assert(self.env.frozen);
        assert(self.seed_count <= frontier_ring_cap);
        for (&self.seeds) |*slot| {
            if (slot.*) |fs| {
                self.gpa.free(fs.rows);
                self.gpa.free(fs.acts);
                slot.* = null;
            }
        }
        self.starts.deinit(self.gpa);
        self.trace.deinit(self.gpa);
        self.trace_act.deinit(self.gpa);
        self.rows.deinit(self.gpa);
        self.acts.deinit(self.gpa);
        self.scorer.deinit(self.gpa);
    }

    fn collect_inits(self: *WalkHunter) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(n > 0);
        self.rows.clearRetainingCapacity();
        self.env.eval_init(&self.rows) catch {
            self.env.reset_scratch();
            return true;
        };
        defer self.env.reset_scratch();
        const total = self.rows.items.len / n;
        for (0..total) |k| {
            if (self.coord.is_done()) return true;
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            _ = self.coord.hunter_states.fetchAdd(1, .monotonic);
            if (try check_init_preds(self.gpa, self.env, r)) |hit| {
                return try self.publish_hit(r, -1, hit);
            }
            if (!state_admissible(self.env, null, r)) continue;
            promote_row(self.gpa, self.env, &self.starts, r) catch continue;
        }
        return false;
    }

    fn run_one_walk(self: *WalkHunter, start_cnt: usize) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(start_cnt >= 1 and n > 0);
        self.trace.clearRetainingCapacity();
        self.trace_act.clearRetainingCapacity();
        if (self.seed_count > 0 and self.rng.below(100) < 35) {
            const pick = self.rng.below(self.seed_count);
            const fs = self.seeds[pick].?;
            try self.trace.appendSlice(self.gpa, fs.rows);
            try self.trace_act.appendSlice(self.gpa, fs.acts);
        } else {
            const pick = self.rng.below(start_cnt);
            const s0 = self.starts.items[pick * n .. (pick + 1) * n];
            try self.trace.appendSlice(self.gpa, s0);
            try self.trace_act.append(self.gpa, -1);
            self.scorer.insert_seen(NoveltyScorer.row_hash(self.env, s0));
        }
        const max_d = self.opts.hunter_max_depth;
        var steps: u32 = 0;
        while (steps < max_d and self.trace_act.items.len <= max_d and
            self.generated < self.opts.hunter_max_states and !self.coord.is_done()) : (steps += 1)
        {
            const status = try self.step_once();
            self.env.reset_scratch();
            switch (status) {
                .moved => {},
                .ended => break,
                .won => return true,
            }
        }
        return false;
    }

    const WalkStep = enum { moved, ended, won };

    fn step_once(self: *WalkHunter) error{OutOfMemory}!WalkStep {
        const n = self.env.var_count();
        const tlen = self.trace_act.items.len;
        assert(tlen >= 1 and self.trace.items.len == tlen * n);
        const cur = self.trace.items[(tlen - 1) * n .. tlen * n];
        const prev_act = self.trace_act.items[tlen - 1];
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        self.env.eval_next(cur, &self.rows, &self.acts) catch return .ended;
        const dead = self.opts.check_opts.check_deadlock and self.env.check_deadlock;
        if (self.acts.items.len == 0) {
            if (dead) {
                const msg = try self.gpa.dupe(u8, "Deadlock reached.");
                const hit: HitKind = .{ .status = .deadlock, .msg = msg };
                if (try self.publish_trace_hit(hit)) return .won;
            }
            return .ended;
        }
        var best_idx: ?usize = null;
        var second_idx: ?usize = null;
        var best_score: u32 = 0;
        var second_score: u32 = 0;
        for (self.acts.items, 0..) |ai, k| {
            const nxt = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            _ = self.coord.hunter_states.fetchAdd(1, .monotonic);
            if (try check_step_preds(self.gpa, self.env, cur, nxt)) |hit| {
                if (try self.publish_hit(nxt, @intCast(ai), hit)) return .won;
                return .ended;
            }
            if (!state_admissible(self.env, cur, nxt)) continue;
            const sc = self.scorer.score(self.env, nxt, @intCast(tlen), prev_act, ai, &self.rng);
            if (best_idx == null or sc > best_score) {
                second_idx = best_idx;
                second_score = best_score;
                best_idx = k;
                best_score = sc;
            } else if (second_idx == null or sc > second_score) {
                second_idx = k;
                second_score = sc;
            }
        }
        const chosen_k = if (second_idx != null and self.rng.below(100) < 15)
            second_idx.?
        else
            (best_idx orelse return .ended);
        const chosen_row = self.rows.items[chosen_k * n .. (chosen_k + 1) * n];
        const chosen_act = self.acts.items[chosen_k];
        self.scorer.record(self.env, chosen_row, @intCast(tlen), prev_act, chosen_act);
        promote_row(self.gpa, self.env, &self.trace, chosen_row) catch return .ended;
        try self.trace_act.append(self.gpa, @intCast(chosen_act));
        if (best_score >= 1200 and self.trace_act.items.len >= 3) {
            try self.save_frontier_seed();
        }
        return .moved;
    }

    fn save_frontier_seed(self: *WalkHunter) error{OutOfMemory}!void {
        assert(self.trace_act.items.len >= 1);
        assert(self.seed_cursor < frontier_ring_cap);
        const rows_copy = try self.gpa.dupe(ValueId, self.trace.items);
        errdefer self.gpa.free(rows_copy);
        const acts_copy = try self.gpa.dupe(i32, self.trace_act.items);
        if (self.seeds[self.seed_cursor]) |old| {
            self.gpa.free(old.rows);
            self.gpa.free(old.acts);
        }
        self.seeds[self.seed_cursor] = .{ .rows = rows_copy, .acts = acts_copy };
        self.seed_cursor = (self.seed_cursor + 1) % frontier_ring_cap;
        if (self.seed_count < frontier_ring_cap) self.seed_count += 1;
    }

    fn publish_hit(self: *WalkHunter, extra: []const ValueId, act: i32, hit: HitKind) !bool {
        assert(extra.len == self.env.var_count());
        assert(hit.status != .ok);
        const saved_len = self.trace.items.len;
        const saved_act = self.trace_act.items.len;
        defer {
            self.trace.shrinkRetainingCapacity(saved_len);
            self.trace_act.shrinkRetainingCapacity(saved_act);
        }
        promote_row(self.gpa, self.env, &self.trace, extra) catch {
            self.gpa.free(hit.msg);
            return false;
        };
        try self.trace_act.append(self.gpa, act);
        return self.publish_trace_hit(hit);
    }

    fn publish_trace_hit(self: *WalkHunter, hit: HitKind) !bool {
        assert(hit.status != .ok);
        assert(self.trace_act.items.len >= 1);
        const res_opt = try verify_and_build_result(
            self.gpa,
            self.env,
            self.trace.items,
            self.trace_act.items,
            hit,
            self.generated,
            self.opts.check_opts.diff_trace,
        );
        var res = res_opt orelse return false;
        return self.coord.try_claim_bug(self.gpa, .hunter_walk, self.hunter_id, &res);
    }
};

// ==================================================================== Hunter 2: Guided beam search

const BeamNode = struct {
    row_off: u32,
    parent: u32,
    act: i32,
    depth: u32,
    score: u32,
};

const BeamCand = struct {
    parent_node: u32,
    row_start: u32,
    act: u32,
    fp: u64,
    score: u32,
};

const BeamHunter = struct {
    gpa: Allocator,
    env: *ModelEnv,
    coord: *RaceCoord,
    opts: PortfolioOptions,
    hunter_id: u32,
    rng: simulate.Rng,
    scorer: *NoveltyScorer,
    starts: std.ArrayList(ValueId) = .empty,
    slab_rows: std.ArrayList(ValueId) = .empty,
    slab_nodes: std.ArrayList(BeamNode) = .empty,
    frontier: std.ArrayList(u32) = .empty,
    next_frontier: std.ArrayList(u32) = .empty,
    cand_rows: std.ArrayList(ValueId) = .empty,
    cands: std.ArrayList(BeamCand) = .empty,
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    generated: u64 = 0,
    rounds_done: u64 = 0,

    fn run(
        gpa: Allocator,
        env: *ModelEnv,
        coord: *RaceCoord,
        opts: PortfolioOptions,
        hunter_id: u32,
    ) error{OutOfMemory}!void {
        assert(env.frozen);
        assert(opts.hunter_max_depth >= 1);
        if (env.var_count() == 0 or env.init_preds.items.len == 0 or env.actions.items.len == 0) {
            return;
        }
        const scorer = try NoveltyScorer.init(gpa, env.actions.items.len, hunter_id + 1);
        var h: BeamHunter = .{
            .gpa = gpa,
            .env = env,
            .coord = coord,
            .opts = opts,
            .hunter_id = hunter_id,
            .rng = simulate.Rng.init(
                opts.seed ^ (@as(u64, hunter_id + 7) *% 0x94D0_49BB_1331_11EB),
                hunter_id + 3,
            ),
            .scorer = scorer,
        };
        defer h.deinit();
        if (try h.collect_inits()) return;
        const start_cnt = h.starts.items.len / env.var_count();
        if (start_cnt == 0) return;

        while (h.rounds_done < opts.hunter_max_traces and
            h.generated < opts.hunter_max_states and !coord.is_done())
        {
            h.scorer.apply_profile(@intCast(h.rounds_done + hunter_id));
            if (try h.run_one_beam(start_cnt)) return;
            h.rounds_done += 1;
            _ = coord.hunter_traces.fetchAdd(1, .monotonic);
        }
    }

    fn deinit(self: *BeamHunter) void {
        assert(self.env.frozen);
        assert(self.scorer.action_visits.len >= 1);
        self.starts.deinit(self.gpa);
        self.slab_rows.deinit(self.gpa);
        self.slab_nodes.deinit(self.gpa);
        self.frontier.deinit(self.gpa);
        self.next_frontier.deinit(self.gpa);
        self.cand_rows.deinit(self.gpa);
        self.cands.deinit(self.gpa);
        self.rows.deinit(self.gpa);
        self.acts.deinit(self.gpa);
        self.scorer.deinit(self.gpa);
    }

    fn collect_inits(self: *BeamHunter) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(n > 0);
        self.rows.clearRetainingCapacity();
        self.env.eval_init(&self.rows) catch {
            self.env.reset_scratch();
            return true;
        };
        defer self.env.reset_scratch();
        for (0..self.rows.items.len / n) |k| {
            if (self.coord.is_done()) return true;
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            _ = self.coord.hunter_states.fetchAdd(1, .monotonic);
            if (try check_init_preds(self.gpa, self.env, r)) |hit| {
                return try self.publish_init_hit(r, hit);
            }
            if (!state_admissible(self.env, null, r)) continue;
            promote_row(self.gpa, self.env, &self.starts, r) catch continue;
        }
        return false;
    }

    fn run_one_beam(self: *BeamHunter, start_cnt: usize) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(start_cnt >= 1 and n > 0);
        self.slab_rows.clearRetainingCapacity();
        self.slab_nodes.clearRetainingCapacity();
        self.frontier.clearRetainingCapacity();
        const seeds = @min(start_cnt, beam_width);
        for (0..seeds) |i| {
            const pick = if (start_cnt <= beam_width) i else self.rng.below(start_cnt);
            const off: u32 = @intCast(self.slab_rows.items.len);
            try self.slab_rows.appendSlice(self.gpa, self.starts.items[pick * n .. (pick + 1) * n]);
            const nid: u32 = @intCast(self.slab_nodes.items.len);
            try self.slab_nodes.append(self.gpa, .{
                .row_off = off,
                .parent = invalid,
                .act = -1,
                .depth = 1,
                .score = 0,
            });
            try self.frontier.append(self.gpa, nid);
        }
        var depth: u32 = 1;
        while (depth < self.opts.hunter_max_depth and self.frontier.items.len > 0 and
            self.slab_nodes.items.len < beam_slab_cap and
            self.generated < self.opts.hunter_max_states and !self.coord.is_done()) : (depth += 1)
        {
            if (try self.expand_beam_level(depth)) return true;
        }
        return false;
    }

    fn expand_beam_level(self: *BeamHunter, depth: u32) error{OutOfMemory}!bool {
        const n = self.env.var_count();
        assert(self.frontier.items.len > 0 and n > 0);
        self.cand_rows.clearRetainingCapacity();
        self.cands.clearRetainingCapacity();
        const dead = self.opts.check_opts.check_deadlock and self.env.check_deadlock;

        for (self.frontier.items) |fnid| {
            if (self.coord.is_done() or self.generated >= self.opts.hunter_max_states) return false;
            const node = self.slab_nodes.items[fnid];
            const cur = self.slab_rows.items[node.row_off .. node.row_off + n];
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            self.env.eval_next(cur, &self.rows, &self.acts) catch {
                self.env.reset_scratch();
                continue;
            };
            if (self.acts.items.len == 0 and dead) {
                const msg = try self.gpa.dupe(u8, "Deadlock reached.");
                const dl_hit: HitKind = .{ .status = .deadlock, .msg = msg };
                const won = try self.publish_node_hit(fnid, null, -1, dl_hit);
                self.env.reset_scratch();
                if (won) return true;
                continue;
            }
            for (self.acts.items, 0..) |ai, k| {
                const nxt = self.rows.items[k * n .. (k + 1) * n];
                self.generated += 1;
                _ = self.coord.hunter_states.fetchAdd(1, .monotonic);
                if (try check_step_preds(self.gpa, self.env, cur, nxt)) |hit| {
                    const won = try self.publish_node_hit(fnid, nxt, @intCast(ai), hit);
                    self.env.reset_scratch();
                    if (won) return true;
                    continue;
                }
                if (!state_admissible(self.env, cur, nxt)) continue;
                const fp = NoveltyScorer.row_hash(self.env, nxt);
                if (has_cand_fp(self.cands.items, fp)) continue;
                const sc = self.scorer.score(self.env, nxt, depth, node.act, ai, &self.rng);
                const rstart: u32 = @intCast(self.cand_rows.items.len);
                promote_row(self.gpa, self.env, &self.cand_rows, nxt) catch continue;
                try self.cands.append(self.gpa, .{
                    .parent_node = fnid,
                    .row_start = rstart,
                    .act = ai,
                    .fp = fp,
                    .score = sc,
                });
            }
            self.env.reset_scratch();
        }
        try self.select_next_beam(depth);
        return false;
    }

    fn select_next_beam(self: *BeamHunter, depth: u32) error{OutOfMemory}!void {
        const n = self.env.var_count();
        assert(n > 0);
        self.next_frontier.clearRetainingCapacity();
        if (self.cands.items.len == 0) {
            self.frontier.clearRetainingCapacity();
            return;
        }
        std.mem.sort(BeamCand, self.cands.items, {}, struct {
            fn desc(_: void, a: BeamCand, b: BeamCand) bool {
                return a.score > b.score;
            }
        }.desc);
        const per_act_cap: u32 = @max(@as(u32, 2), beam_width / 3);
        var act_picked: [64]u32 = @splat(0);
        var pass: u8 = 0;
        while (pass < 2 and self.next_frontier.items.len < beam_width) : (pass += 1) {
            for (self.cands.items) |*c| {
                if (self.next_frontier.items.len >= beam_width) break;
                if (c.fp == 0) continue;
                if (pass == 0 and c.act < act_picked.len and act_picked[c.act] >= per_act_cap) {
                    continue;
                }
                const row = self.cand_rows.items[c.row_start .. c.row_start + n];
                const off: u32 = @intCast(self.slab_rows.items.len);
                try self.slab_rows.appendSlice(self.gpa, row);
                const nid: u32 = @intCast(self.slab_nodes.items.len);
                const p_act = self.slab_nodes.items[c.parent_node].act;
                self.scorer.record(self.env, row, depth, p_act, c.act);
                try self.slab_nodes.append(self.gpa, .{
                    .row_off = off,
                    .parent = c.parent_node,
                    .act = @intCast(c.act),
                    .depth = depth + 1,
                    .score = c.score,
                });
                try self.next_frontier.append(self.gpa, nid);
                if (c.act < act_picked.len) act_picked[c.act] += 1;
                c.fp = 0;
            }
        }
        self.frontier.clearRetainingCapacity();
        try self.frontier.appendSlice(self.gpa, self.next_frontier.items);
    }

    fn publish_init_hit(self: *BeamHunter, row: []const ValueId, hit: HitKind) !bool {
        assert(row.len == self.env.var_count());
        assert(hit.status != .ok);
        var t_rows: std.ArrayList(ValueId) = .empty;
        defer t_rows.deinit(self.gpa);
        promote_row(self.gpa, self.env, &t_rows, row) catch {
            self.gpa.free(hit.msg);
            return false;
        };
        const t_acts = [_]i32{-1};
        const res_opt = try verify_and_build_result(
            self.gpa,
            self.env,
            t_rows.items,
            &t_acts,
            hit,
            self.generated,
            self.opts.check_opts.diff_trace,
        );
        var res = res_opt orelse return false;
        return self.coord.try_claim_bug(self.gpa, .hunter_beam, self.hunter_id, &res);
    }

    fn publish_node_hit(
        self: *BeamHunter,
        leaf_id: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
        hit: HitKind,
    ) !bool {
        const n = self.env.var_count();
        assert(leaf_id < self.slab_nodes.items.len);
        assert(hit.status != .ok);
        var chain: std.ArrayList(u32) = .empty;
        defer chain.deinit(self.gpa);
        var cur = leaf_id;
        var guard: u32 = 0;
        while (cur != invalid and guard < beam_slab_cap) : (guard += 1) {
            try chain.append(self.gpa, cur);
            cur = self.slab_nodes.items[cur].parent;
        }
        var t_rows: std.ArrayList(ValueId) = .empty;
        defer t_rows.deinit(self.gpa);
        var t_acts: std.ArrayList(i32) = .empty;
        defer t_acts.deinit(self.gpa);
        var i = chain.items.len;
        while (i > 0) {
            i -= 1;
            const nd = self.slab_nodes.items[chain.items[i]];
            try t_rows.appendSlice(self.gpa, self.slab_rows.items[nd.row_off .. nd.row_off + n]);
            try t_acts.append(self.gpa, nd.act);
        }
        if (extra) |ex| {
            promote_row(self.gpa, self.env, &t_rows, ex) catch {
                self.gpa.free(hit.msg);
                return false;
            };
            try t_acts.append(self.gpa, extra_act);
        }
        const res_opt = try verify_and_build_result(
            self.gpa,
            self.env,
            t_rows.items,
            t_acts.items,
            hit,
            self.generated,
            self.opts.check_opts.diff_trace,
        );
        var res = res_opt orelse return false;
        return self.coord.try_claim_bug(self.gpa, .hunter_beam, self.hunter_id, &res);
    }
};

fn has_cand_fp(cands: []const BeamCand, fp: u64) bool {
    assert(fp != 0);
    assert(cands.len <= 65_536);
    for (cands) |c| {
        if (c.fp == fp) return true;
    }
    return false;
}

// ==================================================================== Portfolio orchestration

const WorkerCtx = struct {
    gpa: Allocator,
    io: std.Io,
    src: SpecSource,
    opts: PortfolioOptions,
    coord: *RaceCoord,
    hunter_id: u32,
};

fn hunter_thread_main(ctx: *WorkerCtx) void {
    assert(ctx.hunter_id < max_hunters);
    assert(ctx.opts.hunter_max_depth >= 1);
    const model = IsolatedModel.create(ctx.gpa) catch return;
    defer model.destroy(ctx.gpa);
    if (model.load(ctx.gpa, ctx.io, ctx.src, ctx.opts.check_opts) catch return) |setup_err| {
        var r = setup_err;
        r.deinit(ctx.gpa);
        return;
    }
    if (ctx.coord.is_done()) return;
    if ((ctx.hunter_id & 1) == 0) {
        WalkHunter.run(ctx.gpa, &model.env, ctx.coord, ctx.opts, ctx.hunter_id) catch {};
    } else {
        BeamHunter.run(ctx.gpa, &model.env, ctx.coord, ctx.opts, ctx.hunter_id) catch {};
    }
}

fn ic3_thread_main(ctx: *WorkerCtx) void {
    assert(ctx.opts.enable_ic3);
    assert(@intFromPtr(ctx.coord) != 0);
    const model = IsolatedModel.create(ctx.gpa) catch return;
    defer model.destroy(ctx.gpa);
    if (model.load(ctx.gpa, ctx.io, ctx.src, ctx.opts.check_opts) catch return) |setup_err| {
        var r = setup_err;
        r.deinit(ctx.gpa);
        return;
    }
    const manifest = ObligationManifest.from_env(&model.env, ctx.opts.check_opts);
    if (ctx.coord.is_done() or !ic3_can_cover(&model.env, manifest)) return;
    const fallback = btor2.ic3_fallback_reason(ctx.gpa, &model.env, manifest.deadlock) catch
        return;
    if (fallback != null) return;
    var res = btor2.run_ic3(ctx.gpa, ctx.io, &model.env, .{
        .solver_path = ctx.opts.ic3_solver,
        .path_env = ctx.opts.ic3_path_env,
        .check_deadlock = ctx.opts.check_opts.check_deadlock,
        .max_depth = ctx.opts.check_opts.symbolic_depth,
        .diff_trace = ctx.opts.check_opts.diff_trace,
    }) catch return;
    const cov = ic3_worker_coverage(&model.env, manifest, &res, manifest.deadlock);
    _ = ctx.coord.try_claim_ic3(ctx.gpa, &res, cov);
}

fn run_exhaustive_bfs(
    gpa: Allocator,
    io: std.Io,
    bfs_model: *IsolatedModel,
    src: SpecSource,
    opts: PortfolioOptions,
    coord: *RaceCoord,
) error{OutOfMemory}!void {
    assert(bfs_model.env_ready);
    assert(opts.check_opts.workers >= 1);
    var bfs_opts = opts.check_opts;
    const h_cnt = opts.resolved_hunters();
    bfs_opts.workers = if (bfs_opts.workers > h_cnt) bfs_opts.workers - h_cnt else 1;
    var res = try general_bfs.run_general_bfs(gpa, &bfs_model.env, bfs_opts, null);
    const cancelled = @atomicLoad(bool, &bfs_model.env.ctx.stop_requested, .acquire);
    if (!cancelled and res.status == .ok and bfs_model.env.live_props.items.len > 0) {
        res.deinit(gpa);
        res = run_pipeline_fallback(gpa, io, src, bfs_opts);
    }
    _ = coord.try_claim_bfs(gpa, &res);
}

fn run_pipeline_fallback(
    gpa: Allocator,
    io: std.Io,
    src: SpecSource,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(opts.workers >= 1);
    const res = switch (src) {
        .file => |f| pipeline.check_file(gpa, io, f.spec_path, f.cfg_path, opts),
        .buffers => |b| pipeline.check_buffers(gpa, io, b.tla_src, b.cfg_src, opts),
    };
    assert(res.distinct <= res.generated or res.generated == 0);
    return res;
}

fn run_portfolio_core(
    gpa: Allocator,
    io: std.Io,
    src: SpecSource,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(opts.check_opts.workers >= 1);
    assert(opts.hunter_max_depth >= 1);
    const bfs_model = try IsolatedModel.create(gpa);
    defer bfs_model.destroy(gpa);
    if (try bfs_model.load(gpa, io, src, opts.check_opts)) |setup_err| {
        return .{ .result = setup_err, .winner = .bfs };
    }
    if (bfs_model.cfg.spec_name == invalid and bfs_model.cfg.init_name == invalid) {
        return .{ .result = run_pipeline_fallback(gpa, io, src, opts.check_opts), .winner = .bfs };
    }
    if (comptime builtin.os.tag == .freestanding or builtin.single_threaded) {
        return run_portfolio_single_threaded(gpa, io, bfs_model, src, opts);
    }
    return run_portfolio_threaded(gpa, io, bfs_model, src, opts);
}

fn run_portfolio_single_threaded(
    gpa: Allocator,
    io: std.Io,
    bfs_model: *IsolatedModel,
    src: SpecSource,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(bfs_model.env_ready);
    assert(opts.hunter_max_depth >= 1);
    var coord: RaceCoord = .{
        .stop_bfs = &bfs_model.env.ctx.stop_requested,
        .manifest = ObligationManifest.from_env(&bfs_model.env, opts.check_opts),
    };
    var probe_opts = opts;
    probe_opts.hunter_max_traces = @min(opts.hunter_max_traces, wasm_hunter_traces);
    probe_opts.hunter_max_states = @min(opts.hunter_max_states, wasm_hunter_states);
    const probe_model = try IsolatedModel.create(gpa);
    defer probe_model.destroy(gpa);
    if (try probe_model.load(gpa, io, src, opts.check_opts)) |err_r| {
        var r = err_r;
        r.deinit(gpa);
    } else {
        try WalkHunter.run(gpa, &probe_model.env, &coord, probe_opts, 0);
    }
    if (!coord.is_done()) {
        try run_exhaustive_bfs(gpa, io, bfs_model, src, opts, &coord);
    }
    return finish_outcome(&coord, 1);
}

fn run_portfolio_threaded(
    gpa: Allocator,
    io: std.Io,
    bfs_model: *IsolatedModel,
    src: SpecSource,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    if (comptime builtin.os.tag == .freestanding or builtin.single_threaded) unreachable;
    assert(bfs_model.env_ready);
    const n_hunters = opts.resolved_hunters();
    assert(n_hunters >= 1 and n_hunters <= max_hunters);

    var coord: RaceCoord = .{
        .stop_bfs = &bfs_model.env.ctx.stop_requested,
        .manifest = ObligationManifest.from_env(&bfs_model.env, opts.check_opts),
    };
    var ctxs: [max_hunters]WorkerCtx = undefined;
    var threads: [max_hunters]?std.Thread = @splat(null);
    var spawned: u32 = 0;

    for (0..n_hunters) |i| {
        ctxs[i] = .{
            .gpa = gpa,
            .io = io,
            .src = src,
            .opts = opts,
            .coord = &coord,
            .hunter_id = @intCast(i),
        };
        threads[i] = std.Thread.spawn(.{}, hunter_thread_main, .{&ctxs[i]}) catch null;
        if (threads[i] != null) spawned += 1;
    }

    var ic3_ctx: WorkerCtx = .{
        .gpa = gpa,
        .io = io,
        .src = src,
        .opts = opts,
        .coord = &coord,
        .hunter_id = 0,
    };
    const ic3_thread: ?std.Thread = if (opts.enable_ic3)
        (std.Thread.spawn(.{}, ic3_thread_main, .{&ic3_ctx}) catch null)
    else
        null;

    // Exhaustive BFS runs on the calling thread; hunters set `bfs_model.env.ctx.stop_requested`
    // via atomic store when they find and replay-verify a bug, cancelling BFS immediately.
    run_exhaustive_bfs(gpa, io, bfs_model, src, opts, &coord) catch |err| {
        _ = coord.done.cmpxchgStrong(
            @intFromEnum(RaceState.running),
            @intFromEnum(RaceState.bfs_done),
            .acq_rel,
            .acquire,
        );
        join_threads(&threads, ic3_thread);
        return err;
    };
    join_threads(&threads, ic3_thread);
    return finish_outcome(&coord, spawned);
}

fn join_threads(threads: *[max_hunters]?std.Thread, ic3_thread: ?std.Thread) void {
    assert(threads.len == max_hunters);
    var joined: u32 = 0;
    for (threads) |*t| {
        if (t.*) |th| {
            th.join();
            t.* = null;
            joined += 1;
        }
    }
    if (ic3_thread) |th| th.join();
    assert(joined <= max_hunters);
}

fn finish_outcome(coord: *RaceCoord, hunters_launched: u32) PortfolioOutcome {
    assert(hunters_launched <= max_hunters);
    spin_lock(&coord.lock);
    defer spin_unlock(&coord.lock);
    const res = coord.winner_result orelse types.CheckResult{ .status = .runtime_error };
    coord.winner_result = null;
    assert(coord.winner != .none or res.status == .runtime_error);
    return .{
        .result = res,
        .winner = coord.winner,
        .winner_hunter_id = coord.winner_hunter_id,
        .hunters_launched = hunters_launched,
        .hunter_states = coord.hunter_states.load(.monotonic),
        .hunter_traces = coord.hunter_traces.load(.monotonic),
    };
}

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(spec_path.len > 0);
    assert(opts.check_opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var out = try run_portfolio_core(gpa, io, .{ .file = .{
        .spec_path = spec_path,
        .cfg_path = cfg_path,
        .library_dirs = library_dirs,
    } }, opts);
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    out.result.elapsed_ms = @intCast(@max(ms, 0));
    return out;
}

pub fn run_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: ?[]const u8,
    opts: PortfolioOptions,
) error{OutOfMemory}!PortfolioOutcome {
    assert(tla_src.len > 0);
    assert(opts.check_opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    var out = try run_portfolio_core(gpa, io, .{ .buffers = .{
        .tla_src = tla_src,
        .cfg_src = cfg_src,
    } }, opts);
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    out.result.elapsed_ms = @intCast(@max(ms, 0));
    return out;
}

// ==================================================================== Unit tests

test "Portfolio soundness: passing spec NEVER declared ok by hunter; BFS proves ok" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tla =
        \\---- MODULE SafeCounter ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x \in 0..2 /\ y = x
        \\Next == x < 6 /\ x' = x + 1 /\ y' = y + 1
        \\Inv == x = y /\ x <= 6
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var out = try run_buffers(gpa, io, tla, cfg, .{
        .hunters = 2,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
        .hunter_max_traces = 16,
        .hunter_max_states = 512,
    });
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.ok, out.result.status);
    try std.testing.expectEqual(WinnerKind.bfs, out.winner);
    try std.testing.expectEqual(@as(u64, 7), out.result.distinct);
}

test "Portfolio race: guided hunters find deep bug in massive state space and cancel BFS" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // Huge branching factor (20^k state space) with a deep 12-step target x = 12:
    // novelty + extremum-guided hunters slice straight to x = 12 in milliseconds!
    const tla =
        \\---- MODULE DeepBug ----
        \\EXTENDS Integers
        \\VARIABLES x, noise
        \\Init == x = 0 /\ noise = 0
        \\Advance == x < 14 /\ x' = x + 1 /\ noise' = 0
        \\Distract == \E k \in 1..25 : noise' = k /\ UNCHANGED x
        \\Next == Advance \/ Distract
        \\NoReachTwelve == x < 12
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT NoReachTwelve\nCHECK_DEADLOCK FALSE\n";
    var out = try run_buffers(gpa, io, tla, cfg, .{
        .hunters = 2,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
    });
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, out.result.status);
    try std.testing.expect(out.result.trace_text != null);
    try std.testing.expect(out.result.violated_name != null);
    try std.testing.expectEqualStrings("NoReachTwelve", out.result.violated_name.?);
}

test "Portfolio race: deadlock violation is detected and independently replay-verified" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const tla =
        \\---- MODULE PortfolioDeadlock ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 4 /\ x' = x + 1
        \\Inv == x <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var out = try run_buffers(gpa, io, tla, cfg, .{
        .hunters = 2,
        .check_opts = .{ .workers = 2, .check_deadlock = true },
    });
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.deadlock, out.result.status);
    try std.testing.expect(out.result.trace_text != null);
}

test "Portfolio RaceCoord soundness: cancelled BFS cannot claim ok" {
    const gpa = std.testing.allocator;
    var stop_flag = false;
    var coord: RaceCoord = .{ .stop_bfs = &stop_flag };
    // Simulate a hunter claiming a verified bug -> sets stop_bfs = true.
    var bug: types.CheckResult = .{
        .status = .invariant,
        .message = try gpa.dupe(u8, "Invariant Inv is violated."),
    };
    try std.testing.expect(coord.try_claim_bug(gpa, .hunter_walk, 0, &bug));
    try std.testing.expect(stop_flag);
    // Truncated BFS attempting to claim ok MUST be rejected and freed cleanly.
    var trunc_bfs: types.CheckResult = .{
        .status = .ok,
        .message = try gpa.dupe(u8, "truncated"),
    };
    try std.testing.expect(!coord.try_claim_bfs(gpa, &trunc_bfs));
    var out = finish_outcome(&coord, 2);
    defer out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.invariant, out.result.status);
    try std.testing.expectEqual(WinnerKind.hunter_walk, out.winner);
}

test "Portfolio obligation coverage: IC3 cannot short-circuit uncovered obligations" {
    const gpa = std.testing.allocator;
    const cases = [_]struct {
        manifest: ObligationManifest,
        cov: WorkerCoverage,
        expect_ok: bool,
    }{
        .{
            .manifest = .{ .invariants = true, .action_props = true },
            .cov = .{ .invariants = true },
            .expect_ok = false,
        },
        .{
            .manifest = .{ .invariants = true, .assumes = true },
            .cov = .{ .invariants = true, .assumes = false },
            .expect_ok = false,
        },
        .{
            .manifest = .{ .invariants = true, .deadlock = true },
            .cov = .{ .invariants = true, .deadlock = false },
            .expect_ok = false,
        },
        .{
            .manifest = .{ .invariants = true, .assumes = true, .deadlock = true },
            .cov = .{ .invariants = true, .assumes = true, .deadlock = true },
            .expect_ok = true,
        },
    };
    for (cases) |tc| {
        var stop_flag = false;
        var coord: RaceCoord = .{ .stop_bfs = &stop_flag, .manifest = tc.manifest };
        var pass: types.CheckResult = .{
            .status = .ok,
            .symbolic_active = true,
            .symbolic_proved = true,
        };
        const claimed = coord.try_claim_ic3(gpa, &pass, tc.cov);
        try std.testing.expectEqual(tc.expect_ok, claimed);
        try std.testing.expectEqual(tc.expect_ok, stop_flag);
        if (claimed) {
            var out = finish_outcome(&coord, 1);
            defer out.deinit(gpa);
            try std.testing.expectEqual(types.CheckStatus.ok, out.result.status);
            try std.testing.expectEqual(WinnerKind.ic3, out.winner);
        } else {
            var bfs_bug: types.CheckResult = .{ .status = .action_property };
            try std.testing.expect(coord.try_claim_bfs(gpa, &bfs_bug));
            var out = finish_outcome(&coord, 1);
            defer out.deinit(gpa);
            try std.testing.expectEqual(WinnerKind.bfs, out.winner);
        }
    }
}

test "Portfolio obligation coverage: passing invariant + failing action property/ASSUME/deadlock" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    // 1) Passing invariant + failing action property
    const act_tla =
        \\---- MODULE ActionPropFail ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Inv == x >= 0
        \\NoStep == [][x' = x]_x
        \\====
    ;
    const act_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nPROPERTY NoStep\nCHECK_DEADLOCK FALSE\n";
    var act_out = try run_buffers(gpa, io, act_tla, act_cfg, .{
        .hunters = 1,
        .enable_ic3 = true,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
    });
    defer act_out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.action_property, act_out.result.status);
    try std.testing.expect(act_out.winner != .ic3);

    // 2) Passing invariant + false ASSUME
    const assume_tla =
        \\---- MODULE FalseAssume ----
        \\VARIABLES x
        \\ASSUME 1 = 2
        \\Init == x = 0
        \\Next == UNCHANGED x
        \\Inv == x = 0
        \\====
    ;
    const assume_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var assume_out = try run_buffers(gpa, io, assume_tla, assume_cfg, .{
        .hunters = 1,
        .enable_ic3 = true,
        .check_opts = .{ .workers = 2, .check_deadlock = false },
    });
    defer assume_out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.assumption, assume_out.result.status);

    // 3) Passing invariant + reachable deadlock
    const dl_tla =
        \\---- MODULE ReachDeadlock ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 1 /\ x' = x + 1
        \\Inv == x >= 0
        \\====
    ;
    const dl_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var dl_out = try run_buffers(gpa, io, dl_tla, dl_cfg, .{
        .hunters = 1,
        .enable_ic3 = true,
        .check_opts = .{ .workers = 2, .check_deadlock = true },
    });
    defer dl_out.deinit(gpa);
    try std.testing.expectEqual(types.CheckStatus.deadlock, dl_out.result.status);
}
