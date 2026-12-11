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
const emit = @import("aot_c_emit.zig");
const eval = @import("eval.zig");
const host_rt = @import("gpu_host_rt.zig");
const gpu_jit_rt = @import("gpu_jit_rt.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");

const Allocator = std.mem.Allocator;
const Blake3 = std.crypto.hash.Blake3;

/// Hosts where the engine can load native modules (`std.DynLib`) and spawn the C compiler.
pub const supported: bool = builtin.cpu.arch != .wasm32 and
    (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64) and
    (builtin.os.tag == .linux or builtin.os.tag == .macos);

pub const lib_suffix: []const u8 = if (builtin.os.tag == .macos) ".dylib" else ".so";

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

/// Default-mode sub-10ms native x86_64 JIT auto-tier over `gpu_ir.GpuProgram`.
/// Returns `null` on decline, violation, or bail so the caller falls back cleanly to `general_bfs`.
pub fn try_run_jit(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
) Error!?types.CheckResult {
    if (comptime !gpu_jit_x64.supported) return null;
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (opts.record_graph or opts.force_zero_fp or opts.fp_spill_threshold > 0 or
        opts.exact_keys or env.any_shadowed_ops != 0) return null;
    if (options_decline(opts) != null or env_decline(env) != null) return null;
    var diag: gpu_ir.LowerDiag = .{};
    const prev_echo = env.ctx.echo;
    env.ctx.echo = false;
    defer env.ctx.echo = prev_echo;
    var prog = gpu_ir.lower_env(gpa, env, opts, &diag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.GpuUnsupported => return null,
    };
    defer prog.deinit(gpa);
    if (prog.has_liveness or !prog.exact_generated) return null;
    var jp = gpu_jit_x64.compile(gpa, &prog) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return null,
    };
    defer jp.deinit(gpa);
    const lib = jp.make_library();
    return switch (try run_program_inner(gpa, env, &lib, &prog, opts, &jp)) {
        .checked => |r| r,
        .declined => null,
    };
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
    if (env.symmetry != null or env.view != null) return "SYMMETRY/VIEW need the default engine";
    if (env.possible.items.len != 0 or env.rl_reward != null or env.alias != null) {
        return "POSSIBLE/RL_REWARD/ALIAS need the default engine";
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
const cflag_cpu: []const u8 = if (builtin.cpu.arch == .x86_64) "-march=native" else "-mcpu=native";
const cflags_link: []const []const u8 = if (builtin.os.tag == .macos)
    &.{ "-Wl,-undefined,error", "-lSystem" }
else if (builtin.cpu.arch == .aarch64)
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
    h.update("\x00" ++ @tagName(builtin.cpu.arch) ++ "-" ++ @tagName(builtin.os.tag) ++ "\x00");
    h.update(builtin.cpu.model.name);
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
    if (comptime builtin.os.tag == .linux) {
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
    return .{ .checked = .{
        .status = .ok,
        .generated = stats.generated,
        .distinct = stats.distinct,
        .depth = stats.depth,
        .init_generated = stats.init_generated,
        .init_distinct = stats.init_distinct,
        .outdegree = stats.outdegree,
        .used_bitpack = true,
    } };
}

const Job = enum { work, rehash };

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
    /// Ping-pong frontier storage reused across levels.
    bufs: [2][]u64 = .{ &.{}, &.{} },
    which: u1 = 0,
    pool: Pool,
    job: Job = .work,
    old_tab: []const u64 = &.{},
    rehash_failed: std.atomic.Value(u32) = .init(0),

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
            .grow_at = n_slots / 2,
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
        for (self.bufs) |b| if (b.len > 0) self.gpa.free(b);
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
        try self.reserve_out(0, inits.len + emit.max_fresh);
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
        const want = @max(states, w.out_cap * 2) * self.lanes;
        if (o.len == 0) {
            o.* = try self.gpa.alloc(u64, want);
        } else {
            o.* = try self.gpa.realloc(o.*, want);
        }
        w.out = o.ptr;
        w.out_cap = want / self.lanes;
        assert(w.out_cap >= states);
    }

    /// Concatenates every worker's fresh states into the next frontier (the other ping-pong
    /// buffer, so the current frontier stays valid until this returns).
    fn gather(self: *Engine) Error![]const u64 {
        var total: u64 = 0;
        for (self.ws) |w| total += w.out_len;
        assert(total <= std.math.maxInt(usize) / self.lanes);
        self.which +%= 1;
        const buf = &self.bufs[self.which];
        const need = total * self.lanes;
        if (buf.len < need) {
            const prev_len = buf.len;
            if (prev_len > 0) self.gpa.free(buf.*);
            buf.* = &.{};
            buf.* = try self.gpa.alloc(u64, @max(need, prev_len * 2));
        }
        const front = buf.*[0..need];
        var at: usize = 0;
        for (self.ws, self.outs) |*w, o| {
            const n = w.out_len * self.lanes;
            @memcpy(front[at..][0..n], o[0..n]);
            at += n;
            w.out_len = 0;
        }
        assert(at == front.len);
        return front;
    }

    fn total_distinct(self: *const Engine) u64 {
        var total: u64 = 0;
        for (self.ws) |w| total += w.distinct;
        assert(total <= self.slots());
        assert(self.ws.len >= 1);
        return total;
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
            try self.prepare_round(rest);
            const n_rest = rest.len / self.lanes;
            if (self.ws.len == 1 or n_rest < @max(@as(u64, 256), self.ws.len * 64)) {
                self.shared.single_worker = 1;
                self.job = .work;
                self.run_job(0);
            } else {
                self.shared.single_worker = 0;
                try self.pool.run(.work);
            }
            if (self.round_failure()) |why| return .{ .declined = why };
            const left = try self.leftovers(rest);
            if (owned) |o| self.gpa.free(o);
            owned = if (left.len > 0) left else null;
            rest = left;
        }
        return .ok;
    }

    fn prepare_round(self: *Engine, rest: []const u64) Error!void {
        const n: u64 = rest.len / self.lanes;
        assert(n > 0);
        const workers: u64 = self.ws.len;
        const block: u64 = emit.reserve_block;
        while (self.total_distinct() + workers * 2 * block > self.slots() / 2) try self.grow();
        for (self.ws, 0..) |*w, id| {
            if (w.out_cap - w.out_len < 2 * emit.max_fresh) {
                try self.reserve_out(id, w.out_len + @max(4 * emit.max_fresh, n / workers + 1));
            }
            w.budget = 0;
            w.status = 0;
        }
        self.reserved = self.total_distinct();
        self.stop = 0;
        self.cursor = 0;
        self.shared.front = rest.ptr;
        self.shared.front_len = n;
        self.shared.chunk = std.math.clamp(n / (workers * 8), 16, 512);
        assert(self.shared.grow_at == self.slots() / 2);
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

    /// Doubles the visited set and reinserts every entry in parallel.
    fn grow(self: *Engine) Error!void {
        const old = self.tab;
        const factor: u64 = if (self.slots() < 1 << 22) 4 else 2;
        const new_slots = self.slots() * factor;
        assert(new_slots <= 1 << 40);
        const fresh = try table_alloc(new_slots * self.lanes);
        self.tab = fresh;
        self.shared.tab = fresh.ptr;
        self.shared.tab_mask = new_slots - 1;
        self.shared.grow_at = new_slots / 2;
        self.old_tab = old;
        self.rehash_failed.store(0, .monotonic);
        if (self.ws.len == 1 or old.len / self.lanes < 32768) {
            self.shared.single_worker = 1;
            self.job = .rehash;
            self.run_job(0);
        } else {
            self.shared.single_worker = 0;
            try self.pool.run(.rehash);
        }
        self.old_tab = &.{};
        table_free(old);
        assert(self.rehash_failed.load(.monotonic) == 0);
    }

    fn run_job(self: *Engine, id: u32) void {
        assert(id < self.ws.len);
        assert(self.ws.len >= 1);
        switch (self.job) {
            .work => _ = self.lib.work(&self.shared, &self.ws[id]),
            .rehash => {
                const slots_old = self.old_tab.len / self.lanes;
                const n_w: usize = if (self.shared.single_worker != 0) 1 else self.ws.len;
                const lo = slots_old * id / n_w;
                const hi = slots_old * (id + 1) / n_w;
                if (self.lib.rehash(&self.shared, self.old_tab.ptr, lo, hi) != 0) {
                    self.rehash_failed.store(1, .monotonic);
                }
            },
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
    const words: [*]u64 = @ptrCast(@alignCast(mem.ptr));
    return words[0..len];
}

fn table_free(tab: []u64) void {
    assert(tab.len > 0);
    const bytes: []align(std.heap.page_size_min) u8 = @alignCast(std.mem.sliceAsBytes(tab));
    assert(bytes.len == tab.len * 8);
    std.posix.munmap(bytes);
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

const barrier_spin_limit: u32 = 256;
const worker_stack_size: usize = 8 * 1024 * 1024;

const SpinBarrier = struct {
    total: u32,
    arrived: std.atomic.Value(u32) = .init(0),
    generation: std.atomic.Value(u32) = .init(0),
    waiters: std.atomic.Value(u32) = .init(0),

    fn wait(self: *SpinBarrier) void {
        assert(self.total > 0);
        assert(self.total <= workers_max);
        const gen = self.generation.load(.acquire);
        const prev = self.arrived.fetchAdd(1, .acq_rel);
        assert(prev < self.total);
        if (prev + 1 == self.total) {
            self.arrived.store(0, .monotonic);
            self.generation.store(gen +% 1, .seq_cst);
            if (self.waiters.load(.seq_cst) != 0) {
                var io_t: std.Io.Threaded = .init_single_threaded;
                io_t.io().futexWake(u32, &self.generation.raw, std.math.maxInt(u32));
            }
            return;
        }
        var spins: u32 = 0;
        while (self.generation.load(.acquire) == gen) {
            if (spins < barrier_spin_limit) {
                std.atomic.spinLoopHint();
                spins += 1;
                continue;
            }
            self.park(gen);
        }
    }

    fn park(self: *SpinBarrier, gen: u32) void {
        assert(self.total > 1);
        assert(self.total <= workers_max);
        _ = self.waiters.fetchAdd(1, .seq_cst);
        defer _ = self.waiters.fetchSub(1, .acq_rel);
        if (self.generation.load(.seq_cst) == gen) {
            var io_t: std.Io.Threaded = .init_single_threaded;
            io_t.io().futexWaitUncancelable(u32, &self.generation.raw, gen);
        }
    }
};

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
            .start = .{ .total = workers },
            .done = .{ .total = workers },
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

test "aot table sizing keeps every round below half load" {
    const s1 = table_slots(1, 0);
    const s4 = table_slots(4, 1000);
    try testing.expect(std.math.isPowerOfTwo(s1) and s1 >= 1 << 16);
    try testing.expect(s4 >= 4 * 5 * emit.reserve_block);
    try testing.expect(table_slots(1, 1 << 20) >= 4 << 20);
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
    if (builtin.mode == .Debug) return error.SkipZigTest;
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
