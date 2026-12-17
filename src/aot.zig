//! `--aot`: Bucket 2A ahead-of-time compiled CPU model checking.
//!
//! Tier 1 lowers a spec through `gpu_ir.lower_env` (read-only use of the GPU lowering), emits
//! one freestanding C99 module (`aot_c_emit.zig`), compiles it once with the host C compiler
//! (`cc -O3 -march=native -shared -fPIC`) into a content-addressed cache entry keyed by BLAKE3,
//! and runs a multi-threaded BFS whose transition relation, invariants, and visited-set insert
//! are that native code. Every run starts from an empty visited set and frontier: the cache
//! holds machine code only, never states, counts, verdicts, or traces.
//!
//! Anything the AOT tier cannot reproduce exactly (unsupported constructs or options, liveness,
//! a bail of the compiled code, or any violation, whose TLC-exact trace the default engine
//! renders) declines with a reason, and the caller runs the default engine from scratch.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const types = @import("types.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const emit = @import("aot_c_emit.zig");
const eval = @import("eval.zig");
const host_rt = @import("gpu_host_rt.zig");
const gpu_jit_rt = @import("gpu_jit_rt.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const SpinBarrier = @import("spin_barrier.zig").SpinBarrier;

const Allocator = std.mem.Allocator;
const Blake3 = std.crypto.hash.Blake3;

/// Hosts where the engine can load native modules (`std.DynLib`) and spawn the C compiler.
pub const supported: bool = builtin.target.cpu.arch != .wasm32 and
    (builtin.target.cpu.arch == .x86_64 or builtin.target.cpu.arch == .aarch64) and
    (builtin.target.os.tag == .linux or builtin.target.os.tag == .macos);

pub const lib_suffix: []const u8 = if (builtin.target.os.tag == .macos) ".dylib" else ".so";

const workers_max: u32 = 256;
const compile_timeout_s: i64 = 600;
const compiler_output_max: usize = 1024 * 1024;

pub const Config = struct {
    /// Directory of compiled modules (created on demand).
    cache_dir: []const u8,
    /// False (`--no-aot-cache`) always recompiles (and refreshes the entry).
    read_cache: bool = true,
    /// `PATH`, used to locate the C compiler.
    path_env: ?[]const u8 = null,
    /// `CC`, preferred over the PATH search when set.
    cc_env: ?[]const u8 = null,
    /// `TMPDIR`, forwarded to the C compiler when set.
    tmpdir_env: ?[]const u8 = null,
    ttla_version: []const u8 = "",
    /// Optional observer of what the cache did (tests, diagnostics).
    report: ?*Report = null,
};

pub const Report = struct {
    compiled: bool = false,
    cache_hit: bool = false,
};

pub const Outcome = union(enum) {
    checked: types.CheckResult,
    declined: []const u8,
};

pub const Error = error{OutOfMemory};

/// `$XDG_CACHE_HOME/ttla/aot`, else `$HOME/.cache/ttla/aot`, else null.
pub fn default_cache_dir(gpa: Allocator, xdg: ?[]const u8, home: ?[]const u8) Error!?[]u8 {
    assert(xdg == null or xdg.?.len < std.math.maxInt(u32));
    assert(home == null or home.?.len < std.math.maxInt(u32));
    if (xdg) |x| {
        if (x.len > 0) return try std.fmt.allocPrint(gpa, "{s}/ttla/aot", .{x});
    }
    if (home) |h| {
        if (h.len > 0) return try std.fmt.allocPrint(gpa, "{s}/.cache/ttla/aot", .{h});
    }
    return null;
}

/// Checks `spec_path` with the AOT tier, or declines (the caller then runs the default engine).
pub fn check_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    config_path: []const u8,
    opts: types.CheckOptions,
    cfg: Config,
) Error!Outcome {
    assert(spec_path.len > 0);
    assert(config_path.len > 0);
    if (comptime !supported) return .{ .declined = "AOT is not supported on this target" };
    if (options_decline(opts)) |why| return .{ .declined = why };
    var loaded: gpu_ir.LoadedEnv = undefined;
    loaded.load_file(gpa, io, spec_path, config_path, opts.library_dirs) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{ .declined = "the AOT front end could not load the spec" };
    };
    defer loaded.deinit(gpa);
    if (env_decline(&loaded.env)) |why| return .{ .declined = why };
    return check_env(gpa, io, &loaded.env, opts, cfg);
}

fn lower_for_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *gpu_ir.LowerDiag,
    ext_sym: *?gpu_jit_rt.JitSym,
) gpu_ir.LowerError!gpu_ir.GpuProgram {
    assert(env.frozen);
    assert(ext_sym.* == null);
    if (gpu_ir.lower_env(gpa, env, opts, diag)) |prog| {
        return prog;
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => {
            if (env.symmetry == null or env.view != null) return error.GpuUnsupported;
            diag.* = .{};
            return gpu_lower.try_lower_extended_with_sym(gpa, env, opts, diag, ext_sym);
        },
    }
}

/// Default-mode sub-10ms native JIT auto-tier over `gpu_ir.GpuProgram` (x86_64 & aarch64).
/// Returns `.declined` with a static reason on decline, violation, or bail so the caller falls
/// back cleanly to `bitpack` / `general_bfs` while preserving loud diagnostics for `--perf-report`.
pub fn try_run_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
) Error!Outcome {
    const jit_supported = comptime (gpu_jit_x64.supported or gpu_jit_a64.supported);
    if (comptime !jit_supported) {
        return .{ .declined = "native GPU-IR JIT is not supported on this target" };
    }
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (jit_pre_decline(env, opts)) |why| return .{ .declined = why };
    var diag: gpu_ir.LowerDiag = .{};
    var ext_sym: ?gpu_jit_rt.JitSym = null;
    defer if (ext_sym) |*s| s.deinit(gpa);
    const prev_echo = env.ctx.echo;
    env.ctx.echo = false;
    defer env.ctx.echo = prev_echo;
    var prog = lower_for_jit(gpa, env, opts, &diag, &ext_sym) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => return .{ .declined = if (diag.reason.len > 0)
            diag.reason
        else
            "the spec does not lower to the bit-packed transition IR" },
    };
    defer prog.deinit(gpa);
    if (prog.has_liveness) return .{ .declined = "temporal properties need the default engine" };
    if (!prog.exact_generated) {
        return .{ .declined = "bit-packed lowering has non-exact generated state count" };
    }
    if (jit_budget_decline(env, &prog)) |why| return .{ .declined = why };
    const Jit = if (gpu_jit_a64.supported) gpu_jit_a64 else gpu_jit_x64;
    if (Jit.program_decline_reason(&prog)) |why| return .{ .declined = why };
    const sym_ref: ?*const gpu_jit_rt.JitSym = if (ext_sym) |*s| s else null;
    var jp = Jit.compile_with_sym(gpa, &prog, sym_ref) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return .{
            .declined = if (comptime gpu_jit_a64.supported)
                "aarch64 JIT: unsupported IR op or codegen limit"
            else
                "x86_64 JIT: unsupported IR op or codegen limit",
        },
    };
    defer if (comptime gpu_jit_a64.supported)
        gpu_jit_a64.deinit_prog(&jp, gpa)
    else
        jp.deinit(gpa);
    if (ext_sym) |s| {
        assert(jp.sym == null);
        jp.sym = s;
        ext_sym = null;
    }
    const lib = jp.make_library();
    return try run_program_inner(gpa, env, &lib, &prog, opts, &jp);
}

fn jit_budget_decline(env: *const eval.ModelEnv, prog: *const gpu_ir.GpuProgram) ?[]const u8 {
    assert(env.frozen);
    assert(prog.vars.len > 0);
    if (prog.host_regions.len > 0) {
        if (env.actions.items.len >= gpu_lower.max_host_root_actions or
            prog.host_regions.len > gpu_lower.max_host_regions or
            prog.actions.len > 256 or prog.ops.len > 32_768)
        {
            return "JIT lowering budget exceeded (high-action host-runtime spec)";
        }
    }
    if (prog.actions.len > gpu_lower.max_total_branches or
        prog.ops.len > gpu_lower.max_total_ops)
    {
        return "JIT lowering budget exceeded (IR graph size)";
    }
    return null;
}

fn jit_pre_decline(env: *const eval.ModelEnv, opts: types.CheckOptions) ?[]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (opts.record_graph) return "state-graph recording needs the default engine";
    if (opts.force_zero_fp or opts.fp_spill_threshold > 0 or opts.exact_keys) {
        return "exact-key, spill, or zero-fp mode needs the default engine";
    }
    if (env.any_shadowed_ops != 0) return "shadowed standard-library operators need default engine";
    if (options_decline(opts)) |why| return why;
    return env_decline_inner(env, true);
}

fn check_env(
    gpa: Allocator,
    io: std.Io,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    cfg: Config,
) Error!Outcome {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var diag: gpu_ir.LowerDiag = .{};
    env.ctx.echo = false;
    var prog = gpu_ir.lower_env(gpa, env, opts, &diag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => return .{ .declined = if (diag.reason.len > 0)
            diag.reason
        else
            "the spec does not lower to the bit-packed transition IR" },
    };
    defer prog.deinit(gpa);
    if (prog.has_liveness) return .{ .declined = "temporal properties need the default engine" };
    if (!prog.exact_generated) note_generated_semantics(&prog);
    if (try assumptions_decline(env, opts)) |why| return .{ .declined = why };
    var decline: emit.Decline = .{};
    const source = emit.emit(gpa, &prog, &decline) catch |err| switch (err) {
        error.Unsupported => return .{ .declined = decline.reason },
        error.OutOfMemory, error.WriteFailed => return error.OutOfMemory,
    };
    defer gpa.free(source);
    var lib: Library = undefined;
    if (try Library.acquire(&lib, gpa, io, cfg, source, gpu_ir.kind_lanes(prog.word_kind))) |why| {
        return .{ .declined = why };
    }
    defer lib.close();
    return run_program(gpa, env, &lib, &prog, opts);
}

/// Options whose semantics the AOT tier does not reproduce.
fn options_decline(opts: types.CheckOptions) ?[]const u8 {
    assert(opts.workers >= 1);
    assert(opts.dump_traces.len <= 64);
    if (opts.simulate) return "-simulate is not compiled ahead of time";
    if (opts.dump_path != null or opts.dump_traces.len > 0 or opts.capture_graph_max > 0) {
        return "state-graph and trace dumps need the default engine";
    }
    if (opts.load_trace_path != null) return "-loadTrace needs the default engine";
    if (opts.por or opts.symbolic or opts.auto_symmetry or opts.prove) {
        return "--por/--symbolic/--auto-symmetry/--prove need the default engine";
    }
    if (opts.dfid_depth > 0 or opts.store_dir != null or opts.recover_dir != null or
        opts.checkpoint_dir != null or opts.checkpoint_mins > 0 or opts.checkpoint_levels > 0)
    {
        return "-dfid/-store/-checkpoint/-recover need the default engine";
    }
    if (opts.tier_mode != .auto) return "--tier forces a default-engine tier";
    if (opts.continue_on_error or opts.apply_view or opts.use_cache or opts.max_set_size > 0) {
        return "-continue/-view/--cache/-maxSetSize need the default engine";
    }
    return null;
}

fn env_decline(env: *const eval.ModelEnv) ?[]const u8 {
    assert(env.frozen);
    assert(env.cfg.invariants.items.len < std.math.maxInt(u32));
    return env_decline_inner(env, false);
}

fn env_decline_inner(env: *const eval.ModelEnv, allow_sym: bool) ?[]const u8 {
    assert(env.frozen);
    assert(env.cfg.invariants.items.len < std.math.maxInt(u32));
    const invalid = @import("intern.zig").invalid_id;
    if (env.cfg.spec_name == invalid and env.cfg.init_name == invalid) {
        return "constant-only models need the default engine";
    }
    if (env.var_count() == 0) return "a spec without variables needs the default engine";
    if (env.live_props.items.len != 0) {
        return "temporal properties need the default engine";
    }
    if (env.action_constraints.items.len != 0 or env.postconditions.items.len != 0 or
        env.cfg.postconditions.items.len != 0)
    {
        return "ACTION_CONSTRAINT/POSTCONDITION need the default engine";
    }
    if (env.view != null) {
        return if (env.symmetry != null)
            "SYMMETRY + VIEW need the default engine"
        else
            "VIEW needs the default engine";
    }
    if (env.symmetry != null and !allow_sym) return "SYMMETRY/VIEW need the default engine";
    if (env.possible.items.len != 0 or env.rl_reward != null) {
        return "POSSIBLE/RL_REWARD need the default engine";
    }
    return null;
}

/// ASSUME statements are checked exactly as the default engine does (a failure declines, and
/// the default engine then reports it with TLC's message and exit code).
fn assumptions_decline(env: *eval.ModelEnv, opts: types.CheckOptions) Error!?[]const u8 {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    env.ctx.echo = opts.echo_prints;
    defer env.ctx.echo = false;
    env.ctx.config.deadlock = opts.check_deadlock and env.check_deadlock;
    env.ctx.config.workers = opts.workers;
    env.ctx.config.fingerprint = @intCast(opts.fp_index);
    const got = env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return "an ASSUME failed to evaluate";
    };
    if (got != null) return "an ASSUME is false";
    return null;
}

/// The composite (non-bitpack) lowering folds an `\\E` guard whose witnesses lead to the same
/// successor into one transition, where TLC generates one successor per witness. Distinct
/// states, depth, and verdicts are unaffected; only the "states generated" statistic can be
/// lower. Said on stderr every time so the difference is never silent.
fn note_generated_semantics(prog: *const gpu_ir.GpuProgram) void {
    assert(!prog.lowered_from_bitpack);
    assert(prog.vars.len > 0);
    if (builtin.is_test) return;
    std.debug.print("ttla --aot: composite lowering; \"states generated\" may count a successor " ++
        "reached through several \\E witnesses once (TLC: once per witness). Distinct states, " ++
        "depth, and verdict are exact.\n", .{});
}

// ====================================================================== native module

const AbiFn = *const fn () callconv(.c) u32;
const LayoutFn = *const fn (out: *[8]u64) callconv(.c) void;
const WorkFn = *const fn (sh: *Shared, w: *Worker) callconv(.c) c_int;
const SeedFn = *const fn (sh: *Shared, w: *Worker, states: [*]const u64, n: u64) callconv(.c) c_int;
const RehashFn = *const fn (sh: *Shared, old: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int;

pub const HostEvalFn = *const fn (
    host_ctx: ?*anyopaque,
    worker_id: u32,
    region_id: u32,
    cur: [*]const u64,
    os: ?[*]u64,
    oa: ?[*]u64,
    out_val: ?*u64,
) callconv(.c) c_int;

/// The C ABI shared with `aot_c_emit.c_prelude` (verified at load via `ttla_aot_layout`).
pub const Shared = extern struct {
    tab: [*]u64,
    tab_mask: u64,
    grow_at: u64,
    reserved: *u64,
    stop: *u32,
    front: [*]const u64,
    front_len: u64,
    cursor: *u64,
    chunk: u64,
    host_ctx: ?*anyopaque = null,
    host_eval: ?HostEvalFn = null,
    jit_ctx: ?*anyopaque = null,
    single_worker: u64 = 0,
};

pub const Worker = extern struct {
    sh: *Shared,
    out: [*]u64,
    out_len: u64,
    out_cap: u64,
    generated: u64,
    distinct: u64,
    expanded: u64,
    deg_sum: u64,
    budget: u64,
    left_lo: u64,
    left_hi: u64,
    status: u32,
    viol_kind: u32,
    viol_inv: i32,
    check_deadlock: u32,
    deg_max: u32,
    worker_id: u32,
    viol_state: [8]u64,
    deg_hist: [emit.deg_cap]u64,
    pad_end: u64,
};

comptime {
    if (@sizeOf(usize) == 8) assert(@sizeOf(Worker) % 64 == 0);
}

pub const Library = struct {
    dl: ?std.DynLib = null,
    abi: ?AbiFn = null,
    work: WorkFn,
    seed: SeedFn,
    rehash: RehashFn,
    lanes: u32,

    fn close(self: *Library) void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (self.abi) |a| assert(a() == emit.abi_version);
        if (self.dl) |*d| d.close();
        self.* = undefined;
    }

    /// Cache lookup (unless `read_cache` is off), compile on miss, then load and validate.
    /// Returns a decline reason instead of failing on any compiler or loader problem.
    fn acquire(
        self: *Library,
        gpa: Allocator,
        io: std.Io,
        cfg: Config,
        source: []const u8,
        lanes: u32,
    ) Error!?[]const u8 {
        assert(source.len > 0);
        assert(lanes >= 1 and lanes <= 8);
        var cc = (try find_compiler(gpa, io, cfg)) orelse
            return "no C compiler found (cc, clang, gcc, zig cc)";
        defer cc.deinit(gpa);
        const key = cache_key(cfg, &cc, source);
        const hex = std.fmt.bytesToHex(key, .lower);
        const so_path = try std.fmt.allocPrint(gpa, "{s}/{s}{s}", .{
            cfg.cache_dir,
            &hex,
            lib_suffix,
        });
        defer gpa.free(so_path);
        if (cfg.read_cache) {
            if (try self.load(so_path, lanes)) {
                if (cfg.report) |r| r.cache_hit = true;
                return null;
            }
        }
        if (try compile_module(gpa, io, cfg, &cc, source, so_path)) |why| return why;
        if (cfg.report) |r| r.compiled = true;
        if (!try self.load(so_path, lanes)) return "the compiled module failed ABI validation";
        return null;
    }

    fn load(self: *Library, path: []const u8, lanes: u32) Error!bool {
        assert(path.len > 0);
        assert(lanes >= 1);
        var dl = std.DynLib.open(path) catch return false;
        const abi = dl.lookup(AbiFn, "ttla_aot_abi");
        const layout = dl.lookup(LayoutFn, "ttla_aot_layout");
        const work = dl.lookup(WorkFn, "ttla_aot_work");
        const seed = dl.lookup(SeedFn, "ttla_aot_seed");
        const rehash = dl.lookup(RehashFn, "ttla_aot_rehash");
        if (abi == null or layout == null or work == null or seed == null or rehash == null) {
            dl.close();
            return false;
        }
        if (abi.?() != emit.abi_version or !layout_matches(layout.?, lanes)) {
            dl.close();
            return false;
        }
        self.* = .{
            .dl = dl,
            .abi = abi.?,
            .work = work.?,
            .seed = seed.?,
            .rehash = rehash.?,
            .lanes = lanes,
        };
        return true;
    }
};

fn layout_matches(layout: LayoutFn, lanes: u32) bool {
    var got: [8]u64 = @splat(0);
    layout(&got);
    assert(lanes >= 1);
    const want = [8]u64{
        @sizeOf(Shared),
        @sizeOf(Worker),
        @offsetOf(Worker, "status"),
        @offsetOf(Worker, "viol_state"),
        @offsetOf(Worker, "deg_hist"),
        lanes,
        emit.max_fresh,
        emit.deg_cap,
    };
    assert(want[1] > want[0]);
    return std.mem.eql(u64, &got, &want);
}

const Compiler = struct {
    /// Resolved executable path.
    path: []u8,
    /// `zig` driver (invoked as `zig cc`).
    is_zig: bool,
    /// Identity folded into the cache key: path, size, and mtime of the executable.
    size: u64,
    mtime_ns: i96,

    fn deinit(self: *Compiler, gpa: Allocator) void {
        assert(self.path.len > 0);
        assert(self.size > 0);
        gpa.free(self.path);
        self.* = undefined;
    }
};

fn find_compiler(gpa: Allocator, io: std.Io, cfg: Config) Error!?Compiler {
    assert(cfg.cache_dir.len > 0);
    assert(cfg.ttla_version.len < 256);
    if (cfg.cc_env) |cc| {
        if (cc.len > 0 and std.mem.indexOfScalar(u8, cc, ' ') == null) {
            const is_zig = std.mem.eql(u8, std.fs.path.basename(cc), "zig");
            if (try locate(gpa, io, cfg.path_env, cc, is_zig)) |c| return c;
        }
    }
    const names = [_][]const u8{ "cc", "clang", "gcc" };
    for (names) |name| {
        if (try locate(gpa, io, cfg.path_env, name, false)) |c| return c;
    }
    return locate(gpa, io, cfg.path_env, "zig", true);
}

fn locate(
    gpa: Allocator,
    io: std.Io,
    path_env: ?[]const u8,
    name: []const u8,
    is_zig: bool,
) Error!?Compiler {
    assert(name.len > 0);
    assert(path_env == null or path_env.?.len < std.math.maxInt(u32));
    const cwd = std.Io.Dir.cwd();
    if (std.mem.indexOfScalar(u8, name, '/') != null) {
        const st = cwd.statFile(io, name, .{}) catch return null;
        if (st.kind != .file or st.size == 0) return null;
        const owned = try gpa.dupe(u8, name);
        const mtime = st.mtime.nanoseconds;
        return .{ .path = owned, .is_zig = is_zig, .size = st.size, .mtime_ns = mtime };
    }
    const path = path_env orelse return null;
    var it = std.mem.splitScalar(u8, path, ':');
    while (it.next()) |dir| {
        if (dir.len == 0) continue;
        const full = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name });
        const st = cwd.statFile(io, full, .{}) catch {
            gpa.free(full);
            continue;
        };
        if (st.kind != .file or st.size == 0) {
            gpa.free(full);
            continue;
        }
        return .{
            .path = full,
            .is_zig = is_zig,
            .size = st.size,
            .mtime_ns = st.mtime.nanoseconds,
        };
    }
    return null;
}

const cflags_common = [_][]const u8{
    "-O3",
    "-std=gnu99",
    "-shared",
    "-fPIC",
    "-nostdlib",
    "-ffreestanding",
    "-fno-builtin",
    "-fno-stack-protector",
    "-fvisibility=hidden",
    "-fno-asynchronous-unwind-tables",
    "-w",
};
const cflag_cpu: []const u8 =
    if (builtin.target.cpu.arch == .x86_64) "-march=native" else "-mcpu=native";
const cflags_link: []const []const u8 = if (builtin.target.os.tag == .macos)
    &.{ "-Wl,-undefined,error", "-lSystem" }
else if (builtin.target.cpu.arch == .aarch64)
    &.{ "-mno-outline-atomics", "-Wl,--no-undefined" }
else
    &.{"-Wl,--no-undefined"};

/// BLAKE3 over (ABI, ttla version, target, compiler identity, flags, emitted C source).
fn cache_key(cfg: Config, cc: *const Compiler, source: []const u8) [32]u8 {
    assert(source.len > 0);
    assert(cc.path.len > 0);
    var h = Blake3.init(.{});
    var abi: [4]u8 = undefined;
    std.mem.writeInt(u32, &abi, emit.abi_version, .little);
    h.update("ttla-aot\x00");
    h.update(&abi);
    h.update(cfg.ttla_version);
    const tgt_tag = "\x00" ++ @tagName(builtin.target.cpu.arch) ++ "-" ++
        @tagName(builtin.target.os.tag) ++ "\x00";
    h.update(tgt_tag);
    h.update(builtin.target.cpu.model.name);
    h.update(cc.path);
    var ident: [8 + 16]u8 = undefined;
    std.mem.writeInt(u64, ident[0..8], cc.size, .little);
    std.mem.writeInt(i128, ident[8..24], cc.mtime_ns, .little);
    h.update(&ident);
    for (cflags_common) |f| h.update(f);
    h.update(cflag_cpu);
    for (cflags_link) |f| h.update(f);
    h.update(source);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn process_id() u64 {
    assert(supported);
    if (comptime builtin.target.os.tag == .linux) {
        const raw = std.os.linux.getpid();
        assert(raw > 0);
        return @intCast(raw);
    }
    const raw = std.c.getpid();
    assert(raw > 0);
    return @intCast(raw);
}

var compile_seq: std.atomic.Value(u64) = .init(0);

/// Writes the source, runs the compiler into `<so>.tmp.<pid>.<seq>`, then renames atomically.
fn compile_module(
    gpa: Allocator,
    io: std.Io,
    cfg: Config,
    cc: *const Compiler,
    source: []const u8,
    so_path: []const u8,
) Error!?[]const u8 {
    assert(source.len > 0);
    assert(so_path.len > 0);
    const cwd = std.Io.Dir.cwd();
    cwd.createDirPath(io, cfg.cache_dir) catch return "cannot create the AOT cache directory";
    const pid = process_id();
    const seq = compile_seq.fetchAdd(1, .monotonic);
    const c_path = try std.fmt.allocPrint(gpa, "{s}.{d}.{d}.c", .{ so_path, pid, seq });
    defer gpa.free(c_path);
    const tmp_path = try std.fmt.allocPrint(gpa, "{s}.tmp.{d}.{d}", .{ so_path, pid, seq });
    defer gpa.free(tmp_path);
    cwd.writeFile(io, .{ .sub_path = c_path, .data = source }) catch
        return "cannot write the generated C source";
    defer cwd.deleteFile(io, c_path) catch {};
    const ok = try run_compiler(gpa, cfg, cc, c_path, tmp_path);
    if (!ok) {
        cwd.deleteFile(io, tmp_path) catch {};
        return "the C compiler rejected the generated module";
    }
    std.Io.Dir.rename(cwd, tmp_path, cwd, so_path, io) catch {
        cwd.deleteFile(io, tmp_path) catch {};
        return "cannot move the compiled module into the AOT cache";
    };
    return null;
}

/// Runs the compiler with a minimal environment (`PATH`, optional `TMPDIR`, and zig cache dirs).
fn run_compiler(
    gpa: Allocator,
    cfg: Config,
    cc: *const Compiler,
    c_path: []const u8,
    out_path: []const u8,
) Error!bool {
    assert(c_path.len > 0);
    assert(out_path.len > 0);
    var env_map = std.process.Environ.Map.init(gpa);
    defer env_map.deinit();
    try env_map.put("PATH", cfg.path_env orelse "/usr/local/bin:/usr/bin:/bin");
    if (cfg.tmpdir_env) |td| {
        if (td.len > 0) try env_map.put("TMPDIR", td);
    }
    const zig_cache: ?[]u8 = if (cc.is_zig)
        try std.fmt.allocPrint(gpa, "{s}/.zig-cache", .{cfg.cache_dir})
    else
        null;
    defer if (zig_cache) |zc| gpa.free(zc);
    if (zig_cache) |zc| {
        try env_map.put("ZIG_GLOBAL_CACHE_DIR", zc);
        try env_map.put("ZIG_LOCAL_CACHE_DIR", zc);
    }
    var argv_buf: [cflags_common.len + 10][]const u8 = undefined;
    var n: usize = 0;
    argv_buf[n] = cc.path;
    n += 1;
    if (cc.is_zig) {
        argv_buf[n] = "cc";
        n += 1;
    }
    for (cflags_common) |f| {
        argv_buf[n] = f;
        n += 1;
    }
    argv_buf[n] = cflag_cpu;
    n += 1;
    for (cflags_link) |f| {
        argv_buf[n] = f;
        n += 1;
    }
    for ([_][]const u8{ "-o", out_path, c_path }) |f| {
        argv_buf[n] = f;
        n += 1;
    }
    var proc_io = std.Io.Threaded.init(gpa, .{ .async_limit = .nothing });
    defer proc_io.deinit();
    const run = std.process.run(gpa, proc_io.io(), .{
        .argv = argv_buf[0..n],
        .environ_map = &env_map,
        .stdout_limit = .limited(compiler_output_max),
        .stderr_limit = .limited(compiler_output_max),
        .timeout = .{ .duration = .{ .raw = .fromSeconds(compile_timeout_s), .clock = .awake } },
    }) catch return false;
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);
    const code: u8 = switch (run.term) {
        .exited => |c| c,
        else => return false,
    };
    if (code != 0 and run.stderr.len > 0) {
        const shown = run.stderr[0..@min(run.stderr.len, 2048)];
        std.debug.print("ttla --aot: compiler: {s}\n", .{shown});
    }
    return code == 0;
}

// ====================================================================== engine

const Stats = struct {
    generated: u64 = 0,
    distinct: u64 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    depth: u32 = 0,
    outdegree: types.OutdegreeStats = .{},
};

const RunEnd = union(enum) {
    ok,
    declined: []const u8,
};

fn run_program(
    gpa: Allocator,
    env: *eval.ModelEnv,
    lib: *const Library,
    prog: *const gpu_ir.GpuProgram,
    opts: types.CheckOptions,
) Error!Outcome {
    assert(prog.vars.len > 0);
    assert(lib.lanes >= 1);
    return run_program_inner(gpa, env, lib, prog, opts, null);
}

fn run_program_inner(
    gpa: Allocator,
    env: *eval.ModelEnv,
    lib: *const Library,
    prog: *const gpu_ir.GpuProgram,
    opts: types.CheckOptions,
    jp: ?*const gpu_jit_rt.JitProg,
) Error!Outcome {
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    assert(lib.lanes == gpu_ir.kind_lanes(prog.word_kind));
    const workers = @min(@max(opts.workers, 1), workers_max);
    const deadlock = opts.check_deadlock and prog.check_deadlock;
    var hrt: ?host_rt.HostRuntime = if (prog.host_regions.len > 0)
        try host_rt.HostRuntime.init(gpa, env, prog, workers)
    else
        null;
    defer if (hrt) |*h| h.deinit();
    var eng: Engine = undefined;
    try eng.init(gpa, lib, workers, deadlock, prog.init_states.len);
    defer eng.deinit();
    if (jp) |j| eng.shared.jit_ctx = @constCast(j);
    if (hrt) |*h| {
        eng.shared.host_ctx = h;
        eng.shared.host_eval = host_rt.HostRuntime.eval_c;
    }
    var stats: Stats = .{};
    switch (try eng.run(prog.init_states, &stats)) {
        .ok => {},
        .declined => |why| return .{ .declined = why },
    }
    const subtier: types.SubTier = if (jp != null)
        (if (prog.host_regions.len > 0) .jit_host_rt else .jit_pure)
    else
        .aot_c;
    return .{ .checked = .{
        .status = .ok,
        .generated = stats.generated,
        .distinct = stats.distinct,
        .depth = stats.depth,
        .init_generated = stats.init_generated,
        .init_distinct = stats.init_distinct,
        .outdegree = stats.outdegree,
        .used_bitpack = true,
        .perf = .{
            .subtier = subtier,
            .table_grows = eng.grows,
            .peak_table_bytes = @as(u64, eng.tab.len) * @sizeOf(u64),
        },
    } };
}

const Job = enum { work, rehash };

const grow_quad_max_bytes: u64 = 16 * 1024 * 1024;
const rehash_chunk_bytes: u64 = 2 * 1024 * 1024;
const rehash_dontneed_min_bytes: u64 = 8 * 1024 * 1024;
const out_double_max_bytes: u64 = 4 * 1024 * 1024;
const dense_load_min_bytes: u64 = 128 * 1024 * 1024;

const Engine = struct {
    gpa: Allocator,
    lib: *const Library,
    lanes: usize,
    shared: Shared,
    tab: []u64,
    reserved: u64 align(64) = 0,
    stop: u32 align(64) = 0,
    cursor: u64 align(64) = 0,
    ws: []align(64) Worker,
    outs: [][]u64,
    /// Frontier buffer reused across levels (swapped zero-copy with `outs[0]` in 1-worker mode).
    front_buf: []u64 = &.{},
    pool: Pool,
    job: Job = .work,
    old_tab: []u64 = &.{},
    rehash_cursor: std.atomic.Value(u64) = .init(0),
    rehash_failed: std.atomic.Value(u32) = .init(0),
    grows: u32 = 0,

    fn init(
        self: *Engine,
        gpa: Allocator,
        lib: *const Library,
        workers: u32,
        deadlock: bool,
        n_init: usize,
    ) Error!void {
        assert(workers >= 1 and workers <= workers_max);
        assert(lib.lanes >= 1);
        const n_slots = table_slots(workers, n_init);
        self.* = .{
            .gpa = gpa,
            .lib = lib,
            .lanes = lib.lanes,
            .shared = undefined,
            .tab = try table_alloc(n_slots * lib.lanes),
            .ws = &.{},
            .outs = &.{},
            .pool = undefined,
        };
        errdefer table_free(self.tab);
        self.shared = .{
            .tab = self.tab.ptr,
            .tab_mask = n_slots - 1,
            .grow_at = grow_limit(n_slots, lib.lanes),
            .reserved = &self.reserved,
            .stop = &self.stop,
            .front = self.tab.ptr,
            .front_len = 0,
            .cursor = &self.cursor,
            .chunk = 1,
        };
        self.ws = try gpa.alignedAlloc(Worker, .@"64", workers);
        errdefer gpa.free(self.ws);
        self.outs = try gpa.alloc([]u64, workers);
        errdefer gpa.free(self.outs);
        for (self.ws, self.outs, 0..) |*w, *o, wid| {
            o.* = &.{};
            w.* = std.mem.zeroes(Worker);
            w.sh = &self.shared;
            w.out = self.tab.ptr;
            w.check_deadlock = @intFromBool(deadlock);
            w.worker_id = @intCast(wid);
        }
        try self.pool.init(self, workers);
    }

    fn deinit(self: *Engine) void {
        assert(self.ws.len == self.outs.len);
        assert(self.tab.len > 0);
        self.pool.deinit();
        for (self.outs) |o| if (o.len > 0) self.gpa.free(o);
        if (self.front_buf.len > 0) self.gpa.free(self.front_buf);
        self.gpa.free(self.outs);
        self.gpa.free(self.ws);
        table_free(self.tab);
        self.* = undefined;
    }

    fn slots(self: *const Engine) u64 {
        assert(self.tab.len % self.lanes == 0);
        assert(std.math.isPowerOfTwo(self.tab.len / self.lanes));
        return self.tab.len / self.lanes;
    }

    fn run(self: *Engine, inits: []const gpu_ir.WordVal, stats: *Stats) Error!RunEnd {
        assert(self.ws.len >= 1);
        assert(stats.distinct == 0);
        switch (try self.seed(inits)) {
            .ok => {},
            .declined => |why| return .{ .declined = why },
        }
        stats.init_generated = self.ws[0].generated;
        stats.init_distinct = self.ws[0].distinct;
        var front = try self.gather();
        if (front.len == 0 and stats.init_generated > 0) stats.depth = 1;
        while (front.len > 0) {
            stats.depth += 1;
            switch (try self.run_level(front)) {
                .ok => {},
                .declined => |why| return .{ .declined = why },
            }
            front = try self.gather();
        }
        self.finish_stats(stats);
        return .ok;
    }

    fn seed(self: *Engine, inits: []const gpu_ir.WordVal) Error!RunEnd {
        const lanes = self.lanes;
        assert(inits.len <= gpu_ir.max_init_states);
        const flat = try self.gpa.alloc(u64, @max(inits.len, 1) * lanes);
        defer self.gpa.free(flat);
        for (inits, 0..) |s, i| @memcpy(flat[i * lanes ..][0..lanes], s[0..lanes]);
        if (inits.len > 0) try self.reserve_out(0, inits.len);
        const w = &self.ws[0];
        w.budget = std.math.maxInt(u64);
        const r = self.lib.seed(&self.shared, w, flat.ptr, inits.len);
        w.budget = 0;
        assert(w.distinct <= w.generated);
        return status_end(r, w);
    }

    fn reserve_out(self: *Engine, id: usize, states: u64) Error!void {
        const o = &self.outs[id];
        const w = &self.ws[id];
        assert(w.out_len * self.lanes <= o.len);
        if (o.len >= states * self.lanes) return;
        const cap = next_out_cap(w.out_cap, states, self.lanes);
        const want: usize = @intCast(cap * self.lanes);
        if (o.len == 0) {
            o.* = try self.gpa.alloc(u64, want);
        } else {
            o.* = try self.gpa.realloc(o.*, want);
        }
        w.out = o.ptr;
        w.out_cap = cap;
        assert(w.out_cap >= states);
    }

    /// Moves every worker's fresh states into the next frontier. In 1-worker mode this swaps
    /// `outs[0]` and `front_buf` zero-copy with no extra frontier allocation.
    fn gather(self: *Engine) Error![]const u64 {
        assert(self.ws.len >= 1);
        self.shared.front = self.tab.ptr;
        self.shared.front_len = 0;
        if (self.ws.len == 1) return self.gather_single();
        var total: u64 = 0;
        for (self.ws) |w| total += w.out_len;
        assert(total <= std.math.maxInt(usize) / self.lanes);
        const need: usize = @intCast(total * self.lanes);
        if (self.front_buf.len < need) {
            const prev_len = self.front_buf.len;
            if (prev_len > 0) self.gpa.free(self.front_buf);
            self.front_buf = &.{};
            const cap = @max(need, prev_len + prev_len / 2);
            self.front_buf = try self.gpa.alloc(u64, cap);
        }
        const front = self.front_buf[0..need];
        var at: usize = 0;
        for (self.ws, self.outs) |*w, o| {
            const n: usize = @intCast(w.out_len * self.lanes);
            @memcpy(front[at..][0..n], o[0..n]);
            at += n;
            w.out_len = 0;
        }
        assert(at == front.len);
        return front;
    }

    fn gather_single(self: *Engine) []const u64 {
        assert(self.ws.len == 1);
        const w = &self.ws[0];
        assert(w.out_len <= std.math.maxInt(usize) / self.lanes);
        const need: usize = @intCast(w.out_len * self.lanes);
        assert(need <= self.outs[0].len);
        const old_front = self.front_buf;
        self.front_buf = self.outs[0];
        self.outs[0] = old_front;
        w.out = if (old_front.len > 0) old_front.ptr else self.tab.ptr;
        w.out_cap = old_front.len / self.lanes;
        w.out_len = 0;
        return self.front_buf[0..need];
    }

    fn total_distinct(self: *const Engine) u64 {
        var total: u64 = 0;
        for (self.ws) |w| total += w.distinct;
        assert(total <= self.slots());
        assert(self.ws.len >= 1);
        return total;
    }

    fn active_workers(self: *const Engine, n_rest: u64) usize {
        assert(self.ws.len >= 1);
        assert(n_rest > 0);
        if (self.ws.len == 1 or n_rest < @max(@as(u64, 256), self.ws.len * 64)) return 1;
        return self.ws.len;
    }

    /// Runs rounds over `front` until every state is expanded exactly once. A round ends early
    /// to grow the visited set or an output buffer; unexpanded states carry to the next round.
    fn run_level(self: *Engine, front: []const u64) Error!RunEnd {
        assert(front.len % self.lanes == 0);
        assert(front.len > 0);
        var owned: ?[]u64 = null;
        defer if (owned) |o| self.gpa.free(o);
        var rest: []const u64 = front;
        var rounds: u32 = 0;
        while (rest.len > 0) : (rounds += 1) {
            assert(rounds < 1 << 20);
            const n_rest: u64 = rest.len / self.lanes;
            const active = self.active_workers(n_rest);
            try self.prepare_round(rest, active);
            if (active == 1) {
                self.shared.single_worker = 1;
                self.job = .work;
                self.run_job(0);
            } else {
                self.shared.single_worker = 0;
                try self.pool.run(.work);
            }
            if (self.round_failure()) |why| return .{ .declined = why };
            if (active == 1) {
                const w0 = &self.ws[0];
                if (w0.status == emit.status_done) {
                    rest = &.{};
                } else {
                    assert(w0.left_hi == @min(self.cursor, n_rest));
                    assert(w0.left_lo <= w0.left_hi);
                    rest = rest[@intCast(w0.left_lo * self.lanes)..];
                }
            } else {
                const left = try self.leftovers(rest);
                if (owned) |o| self.gpa.free(o);
                owned = if (left.len > 0) left else null;
                rest = left;
            }
        }
        return .ok;
    }

    fn prepare_round(self: *Engine, rest: []const u64, active: usize) Error!void {
        const n: u64 = rest.len / self.lanes;
        assert(n > 0);
        assert(active >= 1 and active <= self.ws.len);
        const block: u64 = emit.reserve_block;
        while (self.total_distinct() + @as(u64, active) * 2 * block >
            grow_limit(self.slots(), self.lanes))
        {
            try self.grow();
        }
        for (self.ws[0..active], 0..) |*w, id| {
            if (w.out_cap - w.out_len < 2 * emit.max_fresh) {
                try self.reserve_out(id, w.out_len + 2 * emit.max_fresh);
            }
            w.budget = 0;
            w.status = emit.status_done;
        }
        for (self.ws[active..]) |*w| {
            w.budget = 0;
            w.status = emit.status_done;
        }
        self.reserved = self.total_distinct();
        self.stop = 0;
        self.cursor = 0;
        self.shared.front = rest.ptr;
        self.shared.front_len = n;
        self.shared.chunk = std.math.clamp(n / (@as(u64, active) * 8), 16, 512);
        assert(self.shared.grow_at == grow_limit(self.slots(), self.lanes));
    }

    fn round_failure(self: *const Engine) ?[]const u8 {
        assert(self.ws.len >= 1);
        for (self.ws) |*w| {
            const r: c_int = @intCast(w.status);
            if (r == emit.status_violation or r == emit.status_bail) return status_reason(r, w);
        }
        assert(self.stop <= 2);
        return null;
    }

    /// The states of this round no worker expanded: each early-stopped worker's chunk rest plus
    /// the unclaimed tail.
    fn leftovers(self: *Engine, rest: []const u64) Error![]u64 {
        const lanes = self.lanes;
        const n: u64 = rest.len / lanes;
        assert(rest.len % lanes == 0);
        var count: u64 = n - @min(self.cursor, n);
        for (self.ws) |w| {
            if (w.status != emit.status_done) count += w.left_hi - w.left_lo;
        }
        if (count == 0) return &.{};
        const out = try self.gpa.alloc(u64, count * lanes);
        var at: usize = 0;
        for (self.ws) |w| {
            if (w.status == emit.status_done) continue;
            const len = (w.left_hi - w.left_lo) * lanes;
            @memcpy(out[at..][0..len], rest[w.left_lo * lanes ..][0..len]);
            at += len;
        }
        const tail_lo = @min(self.cursor, n) * lanes;
        @memcpy(out[at..][0 .. rest.len - tail_lo], rest[tail_lo..]);
        at += rest.len - tail_lo;
        assert(at == out.len);
        return out;
    }

    /// Grows the visited set (4x below 16 MiB, 2x at/above 16 MiB) and stream-rehashes entries,
    /// releasing finished 2 MiB chunks of `old_tab` on Linux when `old_tab >= 8 MiB`.
    fn grow(self: *Engine) Error!void {
        const old = self.tab;
        const old_bytes: u64 = @as(u64, old.len) * @sizeOf(u64);
        const factor = grow_factor(old_bytes);
        const new_slots = self.slots() * factor;
        assert(new_slots <= 1 << 40);
        const parallel = self.ws.len > 1 and old.len / self.lanes >= 32768;
        if (parallel) try self.pool.ensure_spawned();
        const fresh = try table_alloc(new_slots * self.lanes);
        self.tab = fresh;
        self.shared.tab = fresh.ptr;
        self.shared.tab_mask = new_slots - 1;
        self.shared.grow_at = grow_limit(new_slots, self.lanes);
        self.old_tab = old;
        self.rehash_cursor.store(0, .monotonic);
        self.rehash_failed.store(0, .monotonic);
        if (parallel) {
            self.shared.single_worker = 0;
            try self.pool.run(.rehash);
        } else {
            self.shared.single_worker = 1;
            self.job = .rehash;
            self.run_job(0);
        }
        self.old_tab = &.{};
        table_free(old);
        self.grows += 1;
        assert(self.rehash_failed.load(.monotonic) == 0);
    }

    fn run_job(self: *Engine, id: u32) void {
        assert(id < self.ws.len);
        assert(self.ws.len >= 1);
        switch (self.job) {
            .work => _ = self.lib.work(&self.shared, &self.ws[id]),
            .rehash => self.run_rehash(id),
        }
    }

    fn run_rehash(self: *Engine, id: u32) void {
        const slots_old: u64 = self.old_tab.len / self.lanes;
        const old_bytes: u64 = @as(u64, self.old_tab.len) * @sizeOf(u64);
        assert(slots_old > 0 and std.math.isPowerOfTwo(slots_old));
        assert(id < self.ws.len);
        if (old_bytes < rehash_dontneed_min_bytes) {
            const n_w: u64 = if (self.shared.single_worker != 0) 1 else self.ws.len;
            const lo = slots_old * id / n_w;
            const hi = slots_old * (id + 1) / n_w;
            if (self.lib.rehash(&self.shared, self.old_tab.ptr, lo, hi) != 0) {
                self.rehash_failed.store(1, .monotonic);
            }
            return;
        }
        const slot_bytes: u64 = @as(u64, self.lanes) * @sizeOf(u64);
        const chunk_slots: u64 = rehash_chunk_bytes / slot_bytes;
        const n_chunks: u64 = old_bytes / rehash_chunk_bytes;
        assert(chunk_slots * n_chunks == slots_old);
        while (true) {
            const c = if (self.shared.single_worker != 0) blk: {
                const v = self.rehash_cursor.load(.monotonic);
                self.rehash_cursor.store(v + 1, .monotonic);
                break :blk v;
            } else self.rehash_cursor.fetchAdd(1, .monotonic);
            if (c >= n_chunks) break;
            const lo = c * chunk_slots;
            const hi = lo + chunk_slots;
            if (self.lib.rehash(&self.shared, self.old_tab.ptr, lo, hi) != 0) {
                self.rehash_failed.store(1, .monotonic);
                return;
            }
            release_old_chunk(self.old_tab, c);
        }
    }

    fn finish_stats(self: *const Engine, stats: *Stats) void {
        var hist: [emit.deg_cap]u64 = @splat(0);
        var expanded: u64 = 0;
        var deg_sum: u64 = 0;
        for (self.ws) |*w| {
            stats.generated += w.generated;
            stats.distinct += w.distinct;
            expanded += w.expanded;
            deg_sum += w.deg_sum;
            for (&hist, w.deg_hist) |*a, b| a.* += b;
        }
        assert(stats.distinct <= stats.generated);
        assert(expanded <= stats.distinct);
        stats.outdegree = outdegree_stats(&hist, expanded, deg_sum);
    }
};

fn status_end(r: c_int, w: *const Worker) RunEnd {
    assert(w.generated >= w.distinct);
    if (r == emit.status_done) return .ok;
    assert(r == emit.status_violation or r == emit.status_bail);
    return .{ .declined = status_reason(r, w) };
}

fn status_reason(r: c_int, w: *const Worker) []const u8 {
    assert(r == emit.status_violation or r == emit.status_bail);
    assert(w.viol_kind <= 255);
    if (r == emit.status_bail) {
        return "the compiled module bailed (a runtime value left the bit-packed domain)";
    }
    return switch (w.viol_kind) {
        emit.viol_invariant => "AOT found an invariant violation; " ++
            "the default engine renders the TLC trace",
        emit.viol_deadlock => "AOT found a deadlock; the default engine renders the TLC trace",
        else => "AOT found an action-property violation; the default engine renders the TLC trace",
    };
}

/// `general_bfs.Checker.outdegree`: histogram over the fresh-successor count of every
/// expanded state.
fn outdegree_stats(
    hist: *const [emit.deg_cap]u64,
    expanded: u64,
    deg_sum: u64,
) types.OutdegreeStats {
    assert(deg_sum <= expanded * emit.max_fresh);
    if (expanded == 0) return .{};
    const rank = (expanded * 95 + 99) / 100;
    var min: ?u32 = null;
    var max: u32 = 0;
    var p95: ?u32 = null;
    var scanned: u64 = 0;
    for (hist, 0..) |freq, degree| {
        if (freq == 0) continue;
        if (min == null) min = @intCast(degree);
        max = @intCast(degree);
        scanned += freq;
        if (p95 == null and scanned >= rank) p95 = @intCast(degree);
    }
    assert(scanned == expanded);
    return .{
        .min = min.?,
        .avg = @intCast((deg_sum * 2 + expanded) / (2 * expanded)),
        .p95 = p95.?,
        .max = max,
    };
}

/// Zero-filled anonymous mapping: an all-zero slot is empty (see the C claim-word encoding),
/// so a fresh table needs no initialization pass and pages fault in on first touch.
fn table_alloc(len: u64) Error![]u64 {
    assert(len > 0);
    assert(len <= std.math.maxInt(usize) / 8);
    const mem = std.posix.mmap(
        null,
        len * 8,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    ) catch return error.OutOfMemory;
    if (comptime builtin.os.tag == .linux) {
        if (len * 8 >= 2 * 1024 * 1024) {
            _ = std.os.linux.madvise(mem.ptr, len * 8, std.os.linux.MADV.HUGEPAGE);
        }
    }
    const words: [*]u64 = @ptrCast(@alignCast(mem.ptr));
    return words[0..len];
}

fn table_free(tab: []u64) void {
    assert(tab.len > 0);
    const bytes: []align(std.heap.page_size_min) u8 = @alignCast(std.mem.sliceAsBytes(tab));
    assert(bytes.len == tab.len * 8);
    std.posix.munmap(bytes);
}

fn grow_limit(n_slots: u64, lanes: usize) u64 {
    assert(n_slots >= 8 and lanes >= 1 and lanes <= 8);
    assert(std.math.isPowerOfTwo(n_slots));
    const bytes = n_slots * lanes * @sizeOf(u64);
    return if (bytes >= dense_load_min_bytes) (n_slots >> 3) * 5 else n_slots >> 1;
}

fn grow_factor(table_bytes: u64) u64 {
    assert(table_bytes > 0);
    assert(table_bytes % @sizeOf(u64) == 0);
    return if (table_bytes < grow_quad_max_bytes) 4 else 2;
}

fn next_out_cap(cur_cap: u64, min_states: u64, lanes: usize) u64 {
    assert(lanes >= 1 and lanes <= 8);
    assert(min_states > 0);
    if (cur_cap == 0) return min_states;
    const cur_bytes = cur_cap * lanes * @sizeOf(u64);
    const grown = if (cur_bytes < out_double_max_bytes)
        cur_cap * 2
    else
        cur_cap + cur_cap / 2;
    return @max(min_states, grown);
}

fn release_old_chunk(old_tab: []u64, chunk_idx: u64) void {
    const old_bytes: u64 = @as(u64, old_tab.len) * @sizeOf(u64);
    assert(old_bytes >= rehash_dontneed_min_bytes);
    assert((chunk_idx + 1) * rehash_chunk_bytes <= old_bytes);
    if (comptime builtin.os.tag == .linux) {
        const base: [*]u8 = @ptrCast(old_tab.ptr);
        const ptr: [*]align(std.heap.page_size_min) u8 = @alignCast(
            base + @as(usize, @intCast(chunk_idx * rehash_chunk_bytes)),
        );
        _ = std.os.linux.madvise(ptr, rehash_chunk_bytes, std.os.linux.MADV.DONTNEED);
    }
}

fn table_slots(workers: u32, n_init: usize) u64 {
    assert(workers >= 1);
    assert(n_init <= gpu_ir.max_init_states);
    const per_worker: u64 = @as(u64, workers) * 5 * emit.reserve_block;
    const need = @max(@as(u64, 1) << 16, per_worker, @as(u64, n_init) * 4);
    const slots = std.math.ceilPowerOfTwo(u64, need) catch unreachable;
    assert(slots >= need);
    return slots;
}

// ====================================================================== worker pool

const worker_stack_size: usize = 8 * 1024 * 1024;

/// `workers - 1` persistent threads plus the calling thread; one job per `run`.
const Pool = struct {
    eng: *Engine,
    threads: []std.Thread,
    start: SpinBarrier,
    done: SpinBarrier,
    spawned: bool = false,
    quit: bool = false,

    fn init(self: *Pool, eng: *Engine, workers: u32) Error!void {
        assert(workers >= 1);
        assert(workers <= workers_max);
        self.* = .{
            .eng = eng,
            .threads = try eng.gpa.alloc(std.Thread, workers - 1),
            .start = .init(workers, null),
            .done = .init(workers, null),
        };
    }

    fn ensure_spawned(self: *Pool) Error!void {
        assert(!self.quit);
        assert(self.threads.len + 1 == self.start.total);
        if (self.spawned or self.threads.len == 0) return;
        var count: usize = 0;
        errdefer {
            self.quit = true;
            if (count > 0) {
                const missing: u32 = @intCast(self.threads.len - count);
                _ = self.start.arrived.fetchAdd(missing, .acq_rel);
                self.start.wait();
            }
            for (self.threads[0..count]) |t| t.join();
        }
        while (count < self.threads.len) : (count += 1) {
            const id: u32 = @intCast(count + 1);
            const cfg: std.Thread.SpawnConfig = .{ .stack_size = worker_stack_size };
            self.threads[count] = std.Thread.spawn(cfg, thread_main, .{ self, id }) catch
                return error.OutOfMemory;
        }
        self.spawned = true;
    }

    fn deinit(self: *Pool) void {
        assert(!self.quit);
        assert(self.threads.len + 1 == self.start.total);
        self.quit = true;
        if (self.spawned and self.threads.len > 0) {
            self.start.wait();
            for (self.threads) |t| t.join();
        }
        self.eng.gpa.free(self.threads);
    }

    fn run(self: *Pool, job: Job) Error!void {
        assert(!self.quit);
        assert(self.start.total == self.done.total);
        try self.ensure_spawned();
        self.eng.job = job;
        if (self.threads.len > 0) self.start.wait();
        self.eng.run_job(0);
        if (self.threads.len > 0) self.done.wait();
    }

    fn thread_main(self: *Pool, id: u32) void {
        assert(id > 0);
        assert(id < self.start.total);
        while (true) {
            self.start.wait();
            if (self.quit) return;
            self.eng.run_job(id);
            self.done.wait();
        }
    }
};

// ====================================================================== tests

const testing = std.testing;

test "aot outdegree statistics follow the general-tier histogram rule" {
    var hist: [emit.deg_cap]u64 = @splat(0);
    hist[0] = 10;
    hist[1] = 80;
    hist[3] = 9;
    hist[7] = 1;
    const s = outdegree_stats(&hist, 100, 80 + 27 + 7);
    try testing.expectEqual(@as(u32, 0), s.min);
    try testing.expectEqual(@as(u32, 7), s.max);
    try testing.expectEqual(@as(u32, 3), s.p95);
    try testing.expectEqual(@as(u32, 1), s.avg);
    const empty = outdegree_stats(&hist, 0, 0);
    try testing.expectEqual(@as(u32, 0), empty.max);
}

test "aot table sizing, 62.5% load factor, byte-capped growth, and lazy out cap" {
    const s1 = table_slots(1, 0);
    const s4 = table_slots(4, 1000);
    try testing.expect(std.math.isPowerOfTwo(s1) and s1 >= 1 << 16);
    try testing.expect(s4 >= 4 * 5 * emit.reserve_block);
    try testing.expect(table_slots(1, 1 << 20) >= 4 << 20);
    try testing.expectEqual(@as(u64, 32768), grow_limit(1 << 16, 1));
    try testing.expectEqual(@as(u64, 10485760), grow_limit(1 << 24, 1));
    try testing.expectEqual(@as(u64, 10485760), grow_limit(1 << 24, 2));
    try testing.expectEqual(@as(u64, 4), grow_factor(8 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), grow_factor(16 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 2), grow_factor(256 * 1024 * 1024));
    try testing.expectEqual(@as(u64, 8192), next_out_cap(0, 8192, 4));
    try testing.expectEqual(@as(u64, 16384), next_out_cap(8192, 9000, 4));
    try testing.expectEqual(@as(u64, 196608), next_out_cap(131072, 132000, 4));
}

test "aot 1-worker gather swaps pointers zero-copy without allocating a third buffer" {
    const Dummy = struct {
        fn work(sh: *Shared, w: *Worker) callconv(.c) c_int {
            assert(sh.tab_mask > 0);
            assert(w.worker_id < workers_max);
            return emit.status_done;
        }
        fn seed(sh: *Shared, w: *Worker, _: [*]const u64, _: u64) callconv(.c) c_int {
            assert(sh.tab_mask > 0);
            assert(w.worker_id == 0);
            return emit.status_done;
        }
        fn rehash(sh: *Shared, _: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int {
            assert(sh.tab_mask > 0);
            assert(lo <= hi);
            return 0;
        }
    };
    const lib: Library = .{
        .work = Dummy.work,
        .seed = Dummy.seed,
        .rehash = Dummy.rehash,
        .lanes = 2,
    };
    var eng: Engine = undefined;
    try eng.init(testing.allocator, &lib, 1, false, 2);
    defer eng.deinit();
    try eng.reserve_out(0, 4);
    const out0_ptr = eng.outs[0].ptr;
    eng.outs[0][0] = 11;
    eng.outs[0][1] = 22;
    eng.outs[0][2] = 33;
    eng.outs[0][3] = 44;
    eng.ws[0].out_len = 2;
    const f1 = try eng.gather();
    try testing.expectEqual(out0_ptr, f1.ptr);
    try testing.expectEqual(@as(usize, 4), f1.len);
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_len);
    try testing.expectEqual(@as(u64, 0), eng.ws[0].out_cap);
    try eng.reserve_out(0, 4);
    const out1_ptr = eng.outs[0].ptr;
    try testing.expect(out1_ptr != out0_ptr);
    eng.outs[0][0] = 55;
    eng.outs[0][1] = 66;
    eng.ws[0].out_len = 1;
    const f2 = try eng.gather();
    try testing.expectEqual(out1_ptr, f2.ptr);
    try testing.expectEqual(out0_ptr, eng.outs[0].ptr);
    try testing.expectEqual(@as(u64, 4), eng.ws[0].out_cap);
}

test "aot lazy worker out reservation and streaming 8 MiB chunked rehash" {
    const Mock = struct {
        var rehash_slots: std.atomic.Value(u64) = .init(0);
        fn work(sh: *Shared, w: *Worker) callconv(.c) c_int {
            assert(sh.tab_mask > 0);
            assert(w.worker_id < workers_max);
            return emit.status_done;
        }
        fn seed(sh: *Shared, w: *Worker, _: [*]const u64, _: u64) callconv(.c) c_int {
            assert(sh.tab_mask > 0);
            assert(w.worker_id == 0);
            return emit.status_done;
        }
        fn rehash(sh: *Shared, _: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int {
            assert(sh.tab_mask > 0);
            assert(lo <= hi);
            _ = rehash_slots.fetchAdd(hi - lo, .monotonic);
            return 0;
        }
    };
    const lib: Library = .{
        .work = Mock.work,
        .seed = Mock.seed,
        .rehash = Mock.rehash,
        .lanes = 4,
    };
    var eng: Engine = undefined;
    try eng.init(testing.allocator, &lib, 4, false, 1);
    defer eng.deinit();
    const tiny_front = [_]u64{ 1, 0, 0, 0 };
    const active = eng.active_workers(1);
    try testing.expectEqual(@as(usize, 1), active);
    try eng.prepare_round(&tiny_front, active);
    try testing.expect(eng.outs[0].len > 0);
    for (eng.outs[1..]) |o| try testing.expectEqual(@as(usize, 0), o.len);
    // Grow from 4 MiB -> 16 MiB (4x), then 16 MiB -> 32 MiB (2x) via streaming 2 MiB chunks.
    Mock.rehash_slots.store(0, .monotonic);
    const s0 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s0, Mock.rehash_slots.load(.monotonic));
    try testing.expectEqual(s0 * 4, eng.slots());
    try testing.expectEqual(grow_limit(eng.slots(), eng.lanes), eng.shared.grow_at);
    Mock.rehash_slots.store(0, .monotonic);
    const s1 = eng.slots();
    try eng.grow();
    try testing.expectEqual(s1, Mock.rehash_slots.load(.monotonic));
    try testing.expectEqual(s1 * 2, eng.slots());
}

test "aot default cache dir prefers XDG_CACHE_HOME over HOME" {
    const gpa = testing.allocator;
    const a = (try default_cache_dir(gpa, "/x", "/h")).?;
    defer gpa.free(a);
    try testing.expectEqualStrings("/x/ttla/aot", a);
    const b = (try default_cache_dir(gpa, null, "/h")).?;
    defer gpa.free(b);
    try testing.expectEqualStrings("/h/.cache/ttla/aot", b);
    try testing.expect((try default_cache_dir(gpa, "", "")) == null);
}

test "aot declines options it does not reproduce" {
    try testing.expect(options_decline(.{}) == null);
    try testing.expect(options_decline(.{ .simulate = true }) != null);
    try testing.expect(options_decline(.{ .tier_mode = .force_general }) != null);
    try testing.expect(options_decline(.{ .por = true }) != null);
}

const pipeline = @import("pipeline.zig");
const test_path_env = "/usr/local/bin:/usr/bin:/bin";

fn test_config(dir: []const u8, report: *Report) Config {
    assert(test_path_env.len > 0);
    assert(dir.len > 0);
    report.* = .{};
    return .{
        .cache_dir = dir,
        .path_env = test_path_env,
        .ttla_version = "test",
        .report = report,
    };
}

fn skip_without_compiler(io: std.Io) !void {
    assert(builtin.is_test);
    assert(test_path_env.len > 0);
    var cc = (try find_compiler(testing.allocator, io, .{
        .cache_dir = "x",
        .path_env = test_path_env,
    })) orelse return error.SkipZigTest;
    cc.deinit(testing.allocator);
}

fn expect_aot_parity(io: std.Io, dir: []const u8, spec: []const u8, cfg_path: []const u8) !void {
    assert(dir.len > 0);
    assert(spec.len > 0 and cfg_path.len > 0);
    const gpa = testing.allocator;
    var report: Report = undefined;
    const cfg = test_config(dir, &report);
    const out = try check_file(gpa, io, spec, cfg_path, .{ .workers = 2 }, cfg);
    if (out == .declined) {
        std.debug.print("unexpected AOT decline on {s}: {s}\n", .{ spec, out.declined });
        return error.TestUnexpectedResult;
    }
    var got = out.checked;
    defer got.deinit(gpa);
    var ref = pipeline.check_file(gpa, io, spec, cfg_path, .{ .workers = 2 });
    defer ref.deinit(gpa);
    try testing.expectEqual(ref.status, got.status);
    try testing.expectEqual(ref.distinct, got.distinct);
    try testing.expectEqual(ref.generated, got.generated);
    try testing.expectEqual(ref.depth, got.depth);
    try testing.expectEqual(ref.init_distinct, got.init_distinct);
    try testing.expectEqual(ref.init_generated, got.init_generated);
    try testing.expectEqual(ref.outdegree.avg, got.outdegree.avg);
}

fn tmp_join(gpa: Allocator, tmp: *const testing.TmpDir, name: []const u8) ![]u8 {
    assert(tmp.sub_path.len > 0);
    assert(name.len > 0);
    return std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, name });
}

test "aot: Tier 1 parity with the default engine on Commit, Philosophers, Queue, GameOfLife" {
    const io = testing.io;
    try skip_without_compiler(io);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp_join(testing.allocator, &tmp, "aot");
    defer testing.allocator.free(dir);
    const specs = [_][]const u8{ "Commit", "Philosophers", "Queue", "GameOfLife" };
    var ran: u32 = 0;
    inline for (specs) |name| {
        const base = "examples/fast-suite/" ++ name ++ "/" ++ name;
        if (std.Io.Dir.cwd().access(io, base ++ ".tla", .{})) |_| {
            try expect_aot_parity(io, dir, base ++ ".tla", base ++ ".cfg");
            ran += 1;
        } else |_| {}
    }
    if (ran == 0) return error.SkipZigTest;
}

test "aot: MCLamportMutex full state-space parity (724,274 distinct)" {
    if (builtin.mode == .debug) return error.SkipZigTest;
    const io = testing.io;
    try skip_without_compiler(io);
    const base = "examples/tlaplus-examples/lamport_mutex/MCLamportMutex";
    std.Io.Dir.cwd().access(io, base ++ ".tla", .{}) catch return error.SkipZigTest;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp_join(testing.allocator, &tmp, "aot");
    defer testing.allocator.free(dir);
    try expect_aot_parity(io, dir, base ++ ".tla", base ++ ".cfg");
}

const counter_tla =
    \\---- MODULE Counter ----
    \\EXTENDS Naturals
    \\CONSTANT N
    \\VARIABLE x
    \\TypeOK == x \in 0..N
    \\Init == x = 0
    \\Next == x' = (x + 1) % (N + 1)
    \\====
;

test "aot: cold compile, warm cache hit, recompile on cfg edit, and --no-aot-cache" {
    const gpa = testing.allocator;
    const io = testing.io;
    try skip_without_compiler(io);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Counter.tla", .data = counter_tla });
    const cfg3 = "CONSTANT N = 3\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "Counter.cfg", .data = cfg3 });
    const spec = try tmp_join(gpa, &tmp, "Counter.tla");
    defer gpa.free(spec);
    const cfg = try tmp_join(gpa, &tmp, "Counter.cfg");
    defer gpa.free(cfg);
    const dir = try tmp_join(gpa, &tmp, "aot");
    defer gpa.free(dir);
    var rep: Report = undefined;
    var c = test_config(dir, &rep);
    var r1 = (try check_file(gpa, io, spec, cfg, .{}, c)).checked;
    defer r1.deinit(gpa);
    try testing.expect(rep.compiled and !rep.cache_hit);
    try testing.expectEqual(@as(u64, 4), r1.distinct);
    c = test_config(dir, &rep);
    var r2 = (try check_file(gpa, io, spec, cfg, .{}, c)).checked;
    defer r2.deinit(gpa);
    try testing.expect(rep.cache_hit and !rep.compiled);
    try testing.expectEqual(r1.distinct, r2.distinct);
    try testing.expectEqual(r1.generated, r2.generated);
    const cfg5 = "CONSTANT N = 5\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "Counter.cfg", .data = cfg5 });
    c = test_config(dir, &rep);
    var r3 = (try check_file(gpa, io, spec, cfg, .{}, c)).checked;
    defer r3.deinit(gpa);
    try testing.expect(rep.compiled and !rep.cache_hit);
    try testing.expectEqual(@as(u64, 6), r3.distinct);
    c = test_config(dir, &rep);
    c.read_cache = false;
    var r4 = (try check_file(gpa, io, spec, cfg, .{}, c)).checked;
    defer r4.deinit(gpa);
    try testing.expect(rep.compiled and !rep.cache_hit);
    try testing.expectEqual(r3.generated, r4.generated);
}

fn expect_decline(io: std.Io, tla: []const u8, cfg_text: []const u8, needle: []const u8) !void {
    assert(needle.len > 0);
    assert(tla.len > 0 and cfg_text.len > 0);
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "S.tla", .data = tla });
    try tmp.dir.writeFile(io, .{ .sub_path = "S.cfg", .data = cfg_text });
    const spec = try tmp_join(gpa, &tmp, "S.tla");
    defer gpa.free(spec);
    const cfg = try tmp_join(gpa, &tmp, "S.cfg");
    defer gpa.free(cfg);
    const dir = try tmp_join(gpa, &tmp, "aot");
    defer gpa.free(dir);
    var rep: Report = undefined;
    const out = try check_file(gpa, io, spec, cfg, .{ .workers = 2 }, test_config(dir, &rep));
    try testing.expect(out == .declined);
    if (std.mem.indexOf(u8, out.declined, needle) == null) {
        std.debug.print("decline reason '{s}' lacks '{s}'\n", .{ out.declined, needle });
        return error.TestUnexpectedResult;
    }
}

pub const test_diehard_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLES small, big
    \\TypeOK == small \in 0..3 /\ big \in 0..5
    \\Init == small = 0 /\ big = 0
    \\FillSmall == small' = 3 /\ big' = big
    \\FillBig == big' = 5 /\ small' = small
    \\EmptySmall == small' = 0 /\ big' = big
    \\EmptyBig == big' = 0 /\ small' = small
    \\SmallToBig == IF big + small <= 5 THEN /\ big' = big + small /\ small' = 0
    \\              ELSE /\ big' = 5 /\ small' = small - (5 - big)
    \\BigToSmall == IF small + big <= 3 THEN /\ small' = small + big /\ big' = 0
    \\              ELSE /\ small' = 3 /\ big' = big - (3 - small)
    \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
    \\NotSolved == big /= 4
    \\====
;
pub const test_diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";

pub const test_deadlock_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..3
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\====
;
pub const test_deadlock_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

pub const test_live_tla =
    \\---- MODULE S ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..2
    \\Init == x = 0
    \\Next == x' = (x + 1) % 3
    \\Spec == Init /\ [][Next]_x
    \\Never == <>(x = 7)
    \\====
;
pub const test_live_cfg = "SPECIFICATION Spec\nINVARIANT TypeOK\nPROPERTY Never\n";

test "aot: violations, liveness, and unlowerable specs decline to the default engine" {
    const io = testing.io;
    try skip_without_compiler(io);
    try expect_decline(io, test_diehard_tla, test_diehard_cfg, "invariant violation");
    try expect_decline(io, test_deadlock_tla, test_deadlock_cfg, "deadlock");
    try expect_decline(io, test_live_tla, test_live_cfg, "temporal");
    const store = "examples/fast-suite/Store/Store";
    std.Io.Dir.cwd().access(io, store ++ ".tla", .{}) catch return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp_join(testing.allocator, &tmp, "aot");
    defer testing.allocator.free(dir);
    var rep: Report = undefined;
    const cfg = test_config(dir, &rep);
    const out = try check_file(testing.allocator, io, store ++ ".tla", store ++ ".cfg", .{}, cfg);
    try testing.expect(out == .declined);
    try testing.expect(!rep.compiled);
}

test "aot and bitpack: 65+ invariants with EXCEPT still catch violation at index 65" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tla: std.Io.Writer.Allocating = .init(gpa);
    defer tla.deinit();
    var cfg_buf: std.Io.Writer.Allocating = .init(gpa);
    defer cfg_buf.deinit();
    const tw = &tla.writer;
    const cw = &cfg_buf.writer;
    try tw.writeAll(
        \\---- MODULE ManyInvExcept ----
        \\EXTENDS Naturals
        \\VARIABLES x, f
        \\TypeOK == x \in 1..2 /\ f \in [1..2 -> 0..2]
        \\Init == x = 1 /\ f = [i \in 1..2 |-> 0]
        \\Next == x' = x /\ f' = [f EXCEPT ![x] = (@ + 1) % 3]
        \\Inv0 == \A i \in 1..2 : f[i] <= 2
        \\
    );
    try cw.writeAll("INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\nINVARIANTS TypeOK Inv0");
    for (1..64) |i| {
        try tw.print("InvOk{d} == f[1] <= {d}\n", .{ i, i + 2 });
        try cw.print(" InvOk{d}", .{i});
    }
    try tw.writeAll("InvBad65 == f[1] < 2\n====\n");
    try cw.writeAll(" InvBad65\n");
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "ManyInvExcept.tla", .data = tla.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = "ManyInvExcept.cfg", .data = cfg_buf.written() });
    const spec = try tmp_join(gpa, &tmp, "ManyInvExcept.tla");
    defer gpa.free(spec);
    const cfg_path = try tmp_join(gpa, &tmp, "ManyInvExcept.cfg");
    defer gpa.free(cfg_path);
    // Default bitpack tier must catch InvBad65.
    var bp = pipeline.check_file(gpa, io, spec, cfg_path, .{ .workers = 1 });
    defer bp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, bp.status);
    try testing.expectEqualStrings("InvBad65", bp.violated_name.?);
    // AOT tier must detect the invariant violation and decline to default engine.
    skip_without_compiler(io) catch return;
    const dir = try tmp_join(gpa, &tmp, "aot");
    defer gpa.free(dir);
    var rep: Report = undefined;
    const out = try check_file(gpa, io, spec, cfg_path, .{ .workers = 1 }, test_config(dir, &rep));
    try testing.expect(out == .declined);
    try testing.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
}

fn expect_jit_parity_buf(io: std.Io, tla: []const u8, cfg_text: []const u8, workers: u32) !void {
    assert(tla.len > 0 and cfg_text.len > 0);
    assert(workers >= 1 and workers <= 8);
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "J.tla", .data = tla });
    try tmp.dir.writeFile(io, .{ .sub_path = "J.cfg", .data = cfg_text });
    const spec = try tmp_join(gpa, &tmp, "J.tla");
    defer gpa.free(spec);
    const cfg = try tmp_join(gpa, &tmp, "J.cfg");
    defer gpa.free(cfg);
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_file(gpa, io, spec, cfg, &.{});
    defer loaded.deinit(gpa);
    const out = try try_run_jit(gpa, &loaded.env, .{ .workers = workers });
    if (out == .declined) {
        std.debug.print("unexpected JIT decline: {s}\n", .{out.declined});
        return error.TestUnexpectedResult;
    }
    var got = out.checked;
    defer got.deinit(gpa);
    var ref = pipeline.check_file(
        gpa,
        io,
        spec,
        cfg,
        .{ .workers = 1, .tier_mode = .force_general },
    );
    defer ref.deinit(gpa);
    try testing.expectEqual(ref.status, got.status);
    try testing.expectEqual(ref.distinct, got.distinct);
    try testing.expectEqual(ref.generated, got.generated);
    try testing.expectEqual(ref.depth, got.depth);
    try testing.expectEqual(ref.init_distinct, got.init_distinct);
    try testing.expectEqual(ref.init_generated, got.init_generated);
}

test "jit: small-group symmetry parity |S|=2,3,4, non-symmetric inv, and SYMMETRY+VIEW bail" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    const gpa = testing.allocator;
    const sym_tla =
        \\---- MODULE J ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next ==
        \\  \/ \E n \in N : ldr' = n /\ seen' = seen \cup {n}
        \\                  /\ f' = [f EXCEPT ![n] = (@ + 1) % 2]
        \\                  /\ q' = IF Len(q) < 2 THEN Append(q, n) ELSE Tail(q)
        \\  \/ (Len(q) > 0 /\ ldr' = Head(q) /\ seen' = seen /\ f' = f /\ q' = Tail(q))
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    const cfgs = [_][]const u8{
        "CONSTANTS N = {n1, n2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
        "CONSTANTS N = {n1, n2, n3}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
        "CONSTANTS N = {n1, n2, n3, n4}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
    };
    for (cfgs) |c| {
        try expect_jit_parity_buf(io, sym_tla, c, 1);
        try expect_jit_parity_buf(io, sym_tla, c, 4);
    }

    // Non-symmetric invariant violated on a non-canonical initial state must be caught.
    const nonsym_tla =
        \\---- MODULE NonSymInv ----
        \\EXTENDS TLC
        \\CONSTANTS N, bad
        \\VARIABLE x
        \\Sym == Permutations(N)
        \\Init == x = bad
        \\Next == \E n \in N : x' = n
        \\TypeOK == x \in N
        \\NotBad == x /= bad
        \\====
    ;
    var loaded_ns: gpu_ir.LoadedEnv = undefined;
    try loaded_ns.load_buffers(
        gpa,
        io,
        nonsym_tla,
        "CONSTANTS N = {n1, n2, n3}\nbad = n3\nINIT Init\nNEXT Next\n" ++
            "INVARIANTS TypeOK NotBad\nSYMMETRY Sym\n",
    );
    defer loaded_ns.deinit(gpa);
    const out_ns = try try_run_jit(gpa, &loaded_ns.env, .{ .workers = 1 });
    try testing.expect(out_ns == .declined);
    try testing.expect(std.mem.indexOf(u8, out_ns.declined, "invariant violation") != null);

    // SYMMETRY + VIEW must decline cleanly.
    const sv_tla =
        \\---- MODULE J ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\V == ldr
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next == \E n \in N : ldr' = n /\ seen' = seen \cup {n}
        \\        /\ f' = [f EXCEPT ![n] = (@ + 1) % 2] /\ q' = q
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    var loaded_sv: gpu_ir.LoadedEnv = undefined;
    try loaded_sv.load_buffers(
        gpa,
        io,
        sv_tla,
        "CONSTANTS N = {n1, n2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\nVIEW V\n",
    );
    defer loaded_sv.deinit(gpa);
    const out_sv = try try_run_jit(gpa, &loaded_sv.env, .{ .workers = 1 });
    try testing.expect(out_sv == .declined);
    try testing.expect(std.mem.indexOf(u8, out_sv.declined, "VIEW") != null);
}

test "jit: ReadersWriters sequence and exact witness count parity vs general BFS" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    const rw_tla =
        \\---- MODULE J ----
        \\EXTENDS FiniteSets, Naturals, Sequences
        \\VARIABLES readers, writers, waiting
        \\Actors == 1..2
        \\ToSet(s) == { s[i] : i \in DOMAIN s }
        \\read(s) == s[1] = "read"
        \\write(s) == s[1] = "write"
        \\WaitingToRead == { p[2] : p \in ToSet(SelectSeq(waiting, read)) }
        \\WaitingToWrite == { p[2] : p \in ToSet(SelectSeq(waiting, write)) }
        \\TryRead(a) == a \notin WaitingToRead /\ waiting' = Append(waiting, <<"read", a>>)
        \\              /\ UNCHANGED <<readers, writers>>
        \\TryWrite(a) == a \notin WaitingToWrite /\ waiting' = Append(waiting, <<"write", a>>)
        \\               /\ UNCHANGED <<readers, writers>>
        \\ReadOrWrite ==
        \\  /\ waiting /= <<>> /\ writers = {}
        \\  /\ LET pair == Head(waiting)
        \\         actor == pair[2]
        \\     IN CASE pair[1] = "read" ->
        \\               (readers' = readers \cup {actor} /\ waiting' = Tail(waiting)
        \\                /\ UNCHANGED writers)
        \\          [] pair[1] = "write" ->
        \\               (readers = {} /\ writers' = writers \cup {actor}
        \\                /\ waiting' = Tail(waiting) /\ UNCHANGED readers)
        \\Stop == \E a \in readers \cup writers :
        \\  IF a \in readers THEN readers' = readers \ {a} /\ UNCHANGED <<writers, waiting>>
        \\  ELSE writers' = writers \ {a} /\ UNCHANGED <<readers, waiting>>
        \\Init == readers = {} /\ writers = {} /\ waiting = <<>>
        \\Next == (\E a \in Actors : TryRead(a)) \/ (\E a \in Actors : TryWrite(a))
        \\        \/ ReadOrWrite \/ Stop
        \\TypeOK == readers \subseteq Actors /\ writers \subseteq Actors
        \\          /\ waiting \in Seq({"read", "write"} \times Actors)
        \\Safety == ~(readers /= {} /\ writers /= {}) /\ Cardinality(writers) <= 1
        \\====
    ;
    try expect_jit_parity_buf(
        io,
        rw_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n",
        1,
    );
    try expect_jit_parity_buf(
        io,
        rw_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n",
        4,
    );

    // Implied disjunction witness parity + dynamic SubSeq/cat + sentinel-safe rec.field + f[a,b].
    const ext_tla =
        \\---- MODULE J ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N, NoRec
        \\VARIABLES ldr, link, log, lease, c
        \\Recs == [n: N, k: 1..2]
        \\Sym == Permutations(N)
        \\Init == ldr \in N /\ link = [a, b \in N |-> TRUE]
        \\        /\ log = [n \in N |-> [i \in 1..2 |-> n]]
        \\        /\ lease = NoRec /\ c = 1
        \\Next ==
        \\  \/ /\ lease /= NoRec => (lease.k <= c \/ (link[ldr, lease.n] /\ lease.k <= 2))
        \\     /\ lease' = [n |-> ldr, k |-> c]
        \\     /\ c' = IF c < 2 THEN c + 1 ELSE 1
        \\     /\ log' = [log EXCEPT ![ldr] = SubSeq(@, 1, c - 1) \o SubSeq(@, c, Len(@))]
        \\     /\ UNCHANGED <<ldr, link>>
        \\  \/ /\ \E n \in N : ldr' = n /\ UNCHANGED <<link, log, lease, c>>
        \\TypeOK == ldr \in N /\ link \in [N \X N -> BOOLEAN]
        \\          /\ log \in [N -> UNION {{<<>>}, [1..1 -> N], [1..2 -> N]}]
        \\          /\ lease \in Recs \cup {NoRec} /\ c \in 1..2
        \\====
    ;
    const ext_cfg =
        "CONSTANTS N = {n1, n2}\nNoRec = NoRec\nINIT Init\nNEXT Next\n" ++
        "INVARIANT TypeOK\nSYMMETRY Sym\n";
    try expect_jit_parity_buf(io, ext_tla, ext_cfg, 1);
    try expect_jit_parity_buf(io, ext_tla, ext_cfg, 4);
}

test "jit: high-action host-runtime budget declines while high-action pure promotes" {
    if (comptime !(gpu_jit_a64.supported or gpu_jit_x64.supported)) return error.SkipZigTest;
    const io = testing.io;
    const gpa = testing.allocator;
    var pure_buf: std.Io.Writer.Allocating = .init(gpa);
    defer pure_buf.deinit();
    var host_buf: std.Io.Writer.Allocating = .init(gpa);
    defer host_buf.deinit();
    const header =
        \\---- MODULE J ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\RECURSIVE RecAdd(_)
        \\RecAdd(n) == IF n = 0 THEN 0 ELSE RecAdd(n - 1) + 1
        \\TypeOK == x \in 0..27 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\
    ;
    try pure_buf.writer.writeAll(header);
    try host_buf.writer.writeAll(header);
    for (0..28) |i| {
        try pure_buf.writer.print(
            "  \\/ (x = {d} /\\ x' = {d} /\\ UNCHANGED y)\n",
            .{ i, (i + 1) % 28 },
        );
        if (i == 0) {
            try host_buf.writer.writeAll(
                "  \\/ (x = 0 /\\ x' = 1 /\\ y' = RecAdd(y))\n",
            );
        } else {
            try host_buf.writer.print(
                "  \\/ (x = {d} /\\ x' = {d} /\\ UNCHANGED y)\n",
                .{ i, (i + 1) % 28 },
            );
        }
    }
    try pure_buf.writer.writeAll("====\n");
    try host_buf.writer.writeAll("====\n");
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    try expect_jit_parity_buf(io, pure_buf.written(), cfg, 1);
    var loaded_h: gpu_ir.LoadedEnv = undefined;
    try loaded_h.load_buffers(gpa, io, host_buf.written(), cfg);
    defer loaded_h.deinit(gpa);
    const out_h = try try_run_jit(gpa, &loaded_h.env, .{ .workers = 1 });
    try testing.expect(out_h == .declined);
    try testing.expect(std.mem.indexOf(u8, out_h.declined, "budget") != null);
}
