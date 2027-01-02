//! Backend execution helpers for CPU-to-GPU level-boundary handoff (Metal & HIP):
//! mode selection, disk-cache probing, background kernel compilation, exact `aot.Engine`
//! state extraction, and `HandoffSeed` wave execution.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_hip = @import("gpu_hip.zig");
const habi = @import("gpu_hip_abi.zig");
const hcache = @import("gpu_hip_cache.zig");
const hrun = @import("gpu_hip_run.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const mabi = @import("gpu_metal_abi.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mcache = @import("gpu_metal_cache.zig");
const mrun = @import("gpu_metal_run.zig");
const mseed = @import("gpu_metal_seed.zig");
const mwave = @import("gpu_metal_wave.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const HandoffSeed = mseed.HandoffSeed;
const MetalBuffers = mbufs.MetalBuffers;
const MetalCtx = mabi.MetalCtx;
const MetalError = mabi.MetalError;
const VisitedMode = gpu_ir.VisitedMode;
const WideCommitBufs = mbufs.WideCommitBufs;
const WordVal = gpu_ir.WordVal;

const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const Backend = enum { metal, hip };

pub const ModePick = struct {
    mode: VisitedMode,
    hw_max_pow: u6,
    gcn_arch: [64]u8 = @splat(0),
    gcn_arch_len: usize = 0,
};

pub fn pick_gpu_mode(prog: *const GpuProgram, cfg: GpuRunConfig, backend: Backend) ModePick {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    const vis_env = if (backend == .metal)
        (mcache.EnvBridge.get("TTLA_GPU_VISITED") orelse "")
    else
        (hcache.EnvBridge.get("TTLA_GPU_VISITED") orelse "");
    const force_hash = cfg.visited_mode == .hash or std.mem.eql(u8, vis_env, "hash");
    const allow_quotient = !force_hash and !std.mem.eql(u8, vis_env, "wide");
    if (backend == .metal) {
        const hw = mabi.hw_profile();
        const max_4b: u6 = @intCast(
            @min(hw.max_table_pow2_4b, @as(u32, mbufs.max_metal_table_pow2)),
        );
        const max_w: u6 = @intCast(
            @min(hw.max_table_pow2_wide, @as(u32, mbufs.max_metal_table_pow2)),
        );
        const mode = gpu_ir.select_visited_mode_msl(prog, force_hash, allow_quotient, max_4b);
        const hw_max = if (mbufs.is_single_pass_mode(prog, mode)) max_4b else max_w;
        return .{ .mode = mode, .hw_max_pow = hw_max };
    }
    const hw = habi.hw_profile();
    const max_4b: u6 = @intCast(@min(hw.max_table_pow2_4b, @as(u32, gpu_hip.max_hip_table_pow2)));
    const mode = gpu_ir.select_visited_mode_msl(prog, force_hash, allow_quotient, max_4b);
    const hw_max = hrun.max_pow_for_mode(prog, mode, hw);
    var out: ModePick = .{ .mode = mode, .hw_max_pow = hw_max };
    const arch = habi.gcn_arch_slice(&hw);
    const n = @min(arch.len, out.gcn_arch.len);
    @memcpy(out.gcn_arch[0..n], arch[0..n]);
    out.gcn_arch_len = n;
    return out;
}

/// Emits GPU kernel source with a canonical `init_states.len` count so `compact_inits`
/// flying-start programs produce the exact same header & BLAKE3 archive key as direct `--gpu`.
pub fn emit_gpu_kernel_src(
    gpa: Allocator,
    prog: *const GpuProgram,
    target: gpu_msl.Target,
    mode: VisitedMode,
) Allocator.Error![]u8 {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    var mprog = prog.*;
    var stub: [64]WordVal = @splat(gpu_ir.word_zero);
    const n_init = prog.init_seed_view().count;
    if (mprog.init_states.len == 0 and n_init > 0 and n_init <= stub.len) {
        mprog.init_states = stub[0..n_init];
    }
    return gpu_msl.emit_kernel_mode(gpa, &mprog, target, mode);
}

pub fn is_disk_cache_warm(
    io: std.Io,
    backend: Backend,
    src: []const u8,
    gcn_arch: []const u8,
) bool {
    assert(src.len > 0);
    assert(gcn_arch.len <= 64);
    if (backend == .metal and (builtin.is_test or
        mcache.env_flag_set(mcache.EnvBridge.get("MTL_SHADER_VALIDATION"))))
    {
        return false;
    }
    var path_buf: [4096]u8 = undefined;
    var dev_buf: [256]u8 = @splat(0);
    const path_opt: ?[:0]const u8 = if (backend == .metal) blk: {
        const env: mcache.CacheEnv = .{
            .xdg_cache_home = mcache.EnvBridge.get("XDG_CACHE_HOME"),
            .home = mcache.EnvBridge.get("HOME"),
            .no_cache = mcache.EnvBridge.get("TTLA_NO_GPU_CACHE"),
        };
        const dev = mabi.device_name(&dev_buf) orelse "unknown-metal-device";
        const key = mcache.cache_key_hex(src, dev);
        break :blk mcache.resolve_archive_path(&path_buf, env, &key) catch |err| switch (err) {
            error.NameTooLong => null,
        };
    } else blk: {
        const env: hcache.CacheEnv = .{
            .xdg_cache_home = hcache.EnvBridge.get("XDG_CACHE_HOME"),
            .home = hcache.EnvBridge.get("HOME"),
            .no_cache = hcache.EnvBridge.get("TTLA_NO_GPU_CACHE"),
        };
        const dev = habi.device_name(&dev_buf) orelse "unknown-hip-device";
        const key = hcache.cache_key_hex(src, dev, gcn_arch);
        break :blk hcache.resolve_cache_path(&path_buf, env, &key) catch |err| switch (err) {
            error.NameTooLong => null,
        };
    };
    const path = path_opt orelse return false;
    if (std.Io.Dir.cwd().access(io, path, .{})) |_| return true else |_| return false;
}

pub const BgState = enum(u8) { idle = 0, running = 1, ready = 2, failed = 3 };

/// Background GPU compiler/archive-loader that runs concurrently with CPU flying-start levels.
/// `deinit` always joins the thread and destroys any unconsumed `MetalCtx` (zero leaks).
pub const BgGpuCompile = struct {
    gpa: Allocator,
    backend: Backend,
    src: []u8 = &.{},
    pick: ModePick,
    prof_on: bool = false,
    state: std.atomic.Value(u8) = .init(@backingInt(BgState.idle)),
    metal_ctx: ?*MetalCtx = null,
    compile_ms: u32 = 0,
    thread: ?std.Thread = null,

    pub fn load_state(self: *const BgGpuCompile) BgState {
        const raw = self.state.load(.acquire);
        assert(raw <= @backingInt(BgState.failed));
        assert(self.pick.hw_max_pow >= 8);
        return @fromBackingInt(@intCast(raw));
    }

    pub fn spawn(self: *BgGpuCompile) void {
        assert(self.load_state() == .idle);
        assert(self.src.len > 0);
        if (comptime is_wasm_or_freestanding) {
            self.state.store(@backingInt(BgState.failed), .release);
            return;
        }
        self.state.store(@backingInt(BgState.running), .release);
        self.thread = std.Thread.spawn(.{}, bg_compile_worker, .{self}) catch {
            self.state.store(@backingInt(BgState.failed), .release);
            return;
        };
    }

    pub fn wait_ready(self: *BgGpuCompile) BgState {
        assert(self.pick.hw_max_pow >= 8);
        assert(@backingInt(self.load_state()) <= @backingInt(BgState.failed));
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        return self.load_state();
    }

    pub fn take_metal_ctx(self: *BgGpuCompile) ?*MetalCtx {
        assert(self.load_state() == .ready);
        assert(self.backend == .metal);
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        const ctx = self.metal_ctx;
        self.metal_ctx = null;
        return ctx;
    }

    pub fn deinit(self: *BgGpuCompile) void {
        assert(self.pick.hw_max_pow >= 8);
        assert(@backingInt(self.load_state()) <= @backingInt(BgState.failed));
        if (self.thread) |t| {
            t.join();
            self.thread = null;
        }
        if (self.metal_ctx) |ctx| {
            mabi.MetalBridge.ttla_metal_destroy(ctx);
            self.metal_ctx = null;
        }
        if (self.src.len > 0) {
            self.gpa.free(self.src);
            self.src = &.{};
        }
    }
};

fn compile_metal_ctx(gpa: Allocator, src: []const u8) MetalError!*MetalCtx {
    assert(src.len > 0);
    assert(mabi.is_supported_platform);
    // Apple Metal shader validation disables binary-archive hits to instrument shader IR
    // and crashes inside MTLToolsBinaryArchive when an archive is attached; unit tests
    // also stay hermetic without writing to the user's cache directory.
    const no_archive = builtin.is_test or
        mcache.env_flag_set(mcache.EnvBridge.get("MTL_SHADER_VALIDATION"));
    const sel: mcache.ArchiveSel = if (no_archive) .none else .from_env;
    return mcache.create_metal_ctx(gpa, src, sel, null);
}

fn bg_compile_worker(bg: *BgGpuCompile) void {
    assert(bg.src.len > 0);
    assert(bg.load_state() == .running);
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .awake);
    if (bg.backend == .metal) {
        if (comptime !mabi.is_supported_platform) {
            bg.state.store(@backingInt(BgState.failed), .release);
            return;
        }
        const ctx = compile_metal_ctx(bg.gpa, bg.src) catch {
            bg.state.store(@backingInt(BgState.failed), .release);
            return;
        };
        const t1 = std.Io.Timestamp.now(io, .awake);
        bg.compile_ms = @intCast(@max(t0.durationTo(t1).toMilliseconds(), 0));
        bg.metal_ctx = ctx;
        bg.state.store(@backingInt(BgState.ready), .release);
        return;
    }
    if (comptime !habi.is_supported_platform) {
        bg.state.store(@backingInt(BgState.failed), .release);
        return;
    }
    var ctx = hcache.create_hip_ctx(
        bg.gpa,
        bg.src,
        bg.pick.gcn_arch[0..bg.pick.gcn_arch_len],
        .from_env,
        bg.prof_on,
        null,
    ) catch {
        bg.state.store(@backingInt(BgState.failed), .release);
        return;
    };
    habi.ctx_destroy(&ctx);
    const t1 = std.Io.Timestamp.now(io, .awake);
    bg.compile_ms = @intCast(@max(t0.durationTo(t1).toMilliseconds(), 0));
    bg.state.store(@backingInt(BgState.ready), .release);
}

fn handoff_initial_pow2(
    prog: *const GpuProgram,
    mode: VisitedMode,
    cfg: GpuRunConfig,
    max_pow: u6,
    visited_len: usize,
) u6 {
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    assert(max_pow >= 8);
    const is_wide = !mbufs.is_single_pass_mode(prog, mode);
    const init_cfg: u6 = if (is_wide and cfg.initial_table_pow2 > 20)
        20
    else
        cfg.initial_table_pow2;
    var tpow: u6 = @min(max_pow, @max(init_cfg, 8));
    if (mode == .quotient_u32) {
        tpow = @max(tpow, gpu_ir.quotient_min_pow2(prog.total_bits));
    }
    const need: u64 = @as(u64, visited_len) * 2 + 16;
    while (tpow < max_pow and (@as(u64, 1) << tpow) < need) tpow += 1;
    return tpow;
}

fn ns_to_ms(ns: u64) f64 {
    assert(ns < std.math.maxInt(u64));
    assert(ns / 1_000_000 <= ns);
    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
}

fn emit_handoff_metal_profile(
    ctx: *const MetalCtx,
    mode: VisitedMode,
    res: *const GpuRunResult,
) void {
    assert(res.used_metal);
    assert(res.peak_table_bytes > 0 or res.status != .ok);
    var prof: mabi.MetalProfileC = .{};
    mabi.MetalBridge.ttla_metal_get_profile(ctx, &prof);
    const peak_mb = res.peak_table_bytes / (1024 * 1024);
    std.debug.print(
        "ttla-gpu-profile: {{\"handoff\":true,\"mode\":\"{s}\",\"status\":\"{s}\"," ++
            "\"compile_ms\":{d:.2},\"bfs_gpu_ms\":{d:.2},\"commit_gpu_ms\":{d:.2}," ++
            "\"rehash_gpu_ms\":{d:.2},\"waves\":{d},\"grows\":{d}," ++
            "\"peak_tab_mb\":{d},\"exec_ms\":{d}}}\n",
        .{
            @tagName(mode),
            @tagName(res.status),
            ns_to_ms(prof.compile_ns),
            ns_to_ms(prof.bfs_gpu_ns),
            ns_to_ms(prof.commit_gpu_ns),
            ns_to_ms(prof.rehash_gpu_ns),
            res.waves,
            res.table_resizes,
            peak_mb,
            res.exec_ms,
        },
    );
}

/// Runs Metal BFS starting from an exact level-boundary `HandoffSeed` using either a
/// pre-compiled `*MetalCtx` (from background compile) or compiling on demand.
pub fn run_metal_handoff(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    hs: *const HandoffSeed,
    precompiled_ctx: ?*MetalCtx,
    pre_mode: ?VisitedMode,
    pre_hw_max: ?u6,
    pre_compile_ms: u32,
) MetalError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    if (comptime !mabi.is_supported_platform) return error.MetalUnavailable;
    if (!mabi.is_available() or !mrun.gpu_prog_supported(prog)) return error.MetalUnavailable;
    const pick = if (pre_mode != null and pre_hw_max != null)
        ModePick{ .mode = pre_mode.?, .hw_max_pow = pre_hw_max.? }
    else
        pick_gpu_mode(prog, cfg, .metal);
    const io = std.Io.Threaded.global_single_threaded.io();
    const t_c0 = std.Io.Timestamp.now(io, .awake);
    const owned_ctx: ?*MetalCtx = if (precompiled_ctx == null) blk: {
        const src = try emit_gpu_kernel_src(gpa, prog, .msl, pick.mode);
        defer gpa.free(src);
        break :blk try compile_metal_ctx(gpa, src);
    } else null;
    defer if (owned_ctx) |c| mabi.MetalBridge.ttla_metal_destroy(c);
    const ctx = precompiled_ctx orelse owned_ctx.?;
    const t_exec = std.Io.Timestamp.now(io, .awake);
    const compile_ms: u32 = if (precompiled_ctx != null)
        pre_compile_ms
    else
        @intCast(@max(t_c0.durationTo(t_exec).toMilliseconds(), 0));
    var hprog = prog.*;
    hprog.init_states = hs.frontier_words;
    const prev_hs = mseed.set_handoff_seed(hs);
    defer _ = mseed.set_handoff_seed(prev_hs);
    var res = try run_metal_handoff_attempts(ctx, &hprog, cfg, pick.mode, pick.hw_max_pow, hs);
    const t_done = std.Io.Timestamp.now(io, .awake);
    const exec_ms: u32 = @intCast(@max(t_exec.durationTo(t_done).toMilliseconds(), 0));
    res.used_metal = true;
    mrun.finalize_gpu_result(
        &res,
        compile_ms,
        exec_ms,
        mabi.MetalBridge.ttla_metal_cache_status(ctx),
        pick.mode,
        mcache.env_flag_set(mcache.EnvBridge.get("TTLA_METAL_VERBOSE")),
        "ttla-metal",
    );
    if (mcache.env_flag_set(mcache.EnvBridge.get("TTLA_GPU_PROFILE"))) {
        emit_handoff_metal_profile(ctx, pick.mode, &res);
    }
    return res;
}

fn should_retry_handoff(
    res: *const GpuRunResult,
    bufs: *const MetalBuffers,
    wide_ptr: ?*WideCommitBufs,
    mode: VisitedMode,
    max_pow: u6,
    tpow: *u6,
    fcap: *u32,
    ccap: *u32,
) bool {
    assert(max_pow >= 8);
    assert(fcap.* >= 1024);
    if (res.violation == .table_full and mode != .dense_bitmap and bufs.table_pow2 < max_pow) {
        tpow.* = @min(max_pow, bufs.table_pow2 + 2);
        return true;
    }
    const can_grow_f = bufs.frontier_cap < mbufs.max_metal_frontier_cap;
    const can_grow_w = wide_ptr != null and wide_ptr.?.cap < mbufs.max_metal_frontier_cap;
    if (res.violation == .frontier_overflow and (can_grow_f or can_grow_w)) {
        fcap.* = @min(mbufs.max_metal_frontier_cap, bufs.frontier_cap * 4);
        ccap.* = @min(mbufs.max_metal_frontier_cap, if (wide_ptr) |w| w.cap * 4 else ccap.* * 4);
        return true;
    }
    return false;
}

fn run_metal_handoff_attempts(
    ctx: *MetalCtx,
    hprog: *const GpuProgram,
    cfg: GpuRunConfig,
    mode: VisitedMode,
    hw_max_pow: u6,
    hs: *const HandoffSeed,
) MetalError!GpuRunResult {
    assert(hprog.init_states.len == hs.frontier_words.len);
    assert(mode != .dense_bitmap or gpu_ir.dense_visited_eligible(hprog));
    const max_pow: u6 = @min(cfg.max_table_pow2, hw_max_pow);
    const is_wide = !mbufs.is_single_pass_mode(hprog, mode);
    var tpow = handoff_initial_pow2(hprog, mode, cfg, max_pow, hs.visited_words.len);
    const f_need: u32 = @intCast(
        @min(@as(usize, mbufs.max_metal_frontier_cap), hs.frontier_words.len * 2),
    );
    var fcap: u32 = @min(
        mbufs.max_metal_frontier_cap,
        @max(f_need, mbufs.initial_metal_frontier_cap),
    );
    var ccap: u32 = @min(mbufs.max_metal_frontier_cap, @max(fcap, mbufs.initial_metal_commit_cap));
    for (0..8) |_| {
        var bufs = try MetalBuffers.init(ctx, hprog, mode, tpow, fcap);
        defer bufs.deinit();
        var wide_opt: ?WideCommitBufs = if (is_wide)
            try WideCommitBufs.init(ctx, hprog, ccap)
        else
            null;
        defer if (wide_opt) |*w| w.deinit();
        const wide_ptr: ?*WideCommitBufs = if (wide_opt != null) &wide_opt.? else null;
        const res = try mwave.run_metal_waves(ctx, hprog, &bufs, wide_ptr, cfg, max_pow);
        if (should_retry_handoff(&res, &bufs, wide_ptr, mode, max_pow, &tpow, &fcap, &ccap)) {
            continue;
        }
        return res;
    }
    return error.MetalDispatchFailed;
}

/// Runs HIP BFS starting from an exact level-boundary `HandoffSeed`.
pub fn run_hip_handoff(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    hs: *const HandoffSeed,
) habi.HipError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    var hprog = prog.*;
    hprog.init_states = hs.frontier_words;
    var hcfg = cfg;
    const need: u64 = @as(u64, hs.visited_words.len) * 2 + 16;
    while (hcfg.initial_table_pow2 < hcfg.max_table_pow2 and
        (@as(u64, 1) << hcfg.initial_table_pow2) < need)
    {
        hcfg.initial_table_pow2 += 1;
    }
    const prev_hs = mseed.set_handoff_seed(hs);
    defer _ = mseed.set_handoff_seed(prev_hs);
    return gpu_hip.run_hip(gpa, &hprog, hcfg, null);
}

pub fn engine_total_distinct(eng: *const aot.Engine) u64 {
    assert(eng.ws.len >= 1);
    assert(eng.tab.len > 0);
    var total: u64 = 0;
    for (eng.ws) |w| total += w.distinct;
    return total;
}

pub fn engine_total_generated(eng: *const aot.Engine) u64 {
    assert(eng.ws.len >= 1);
    assert(eng.tab.len > 0);
    var total: u64 = 0;
    for (eng.ws) |w| total += w.generated;
    return total;
}

fn extract_visited_1lane_compact(
    eng: *const aot.Engine,
    prog: *const GpuProgram,
    out: []WordVal,
) usize {
    assert(eng.lanes == 1);
    assert(eng.tab_mode != .u64_lanes);
    var n: usize = 0;
    if (eng.tab_mode == .dense_bitmap) {
        const limit: u64 = @as(u64, 1) << @intCast(prog.total_bits);
        for (eng.tab, 0..) |word_in, widx| {
            var w = word_in;
            const base: u64 = @as(u64, widx) << 6;
            while (w != 0) : (w &= w - 1) {
                const key = base | @as(u64, @ctz(w));
                assert(key < limit);
                out[n] = gpu_ir.word_zero;
                out[n][0] = key;
                n += 1;
            }
        }
        return n;
    }
    const n_slots: usize = @intCast(eng.slots());
    const tab32: [*]const u32 = @ptrCast(eng.tab.ptr);
    if (eng.tab_mode == .exact_u32) {
        for (0..n_slots) |s| {
            const e = tab32[s];
            if ((e & 0x8000_0000) == 0) continue;
            out[n] = gpu_ir.word_zero;
            out[n][0] = e & 0x7FFF_FFFF;
            n += 1;
        }
        return n;
    }
    assert(eng.tab_mode == .quotient_u32);
    const mask: usize = n_slots - 1;
    const pow2: u6 = @truncate(eng.shared.tab_pow2);
    for (0..n_slots) |s| {
        const e = tab32[s];
        if (e == 0) continue;
        const d: usize = (e & gpu_ir.quot_cpu_disp_mask) - 1;
        const tri: usize = (d * (d + 1)) >> 1;
        const h: u64 = (s -% tri) & mask;
        const y: u64 = (@as(u64, e >> gpu_ir.quot_cpu_d_bits) << pow2) | h;
        out[n] = gpu_ir.word_zero;
        out[n][0] = gpu_ir.quotient_unmix(prog.total_bits, y);
        n += 1;
    }
    for (eng.ovf_tab) |oe| {
        if ((oe & rt_types.topk) == 0) continue;
        out[n] = gpu_ir.word_zero;
        out[n][0] = oe & ~rt_types.topk;
        n += 1;
    }
    return n;
}

/// Extracts every visited state word from an exact-mode `aot.Engine` (`.dense_bitmap`,
/// `.exact_u32`, `.quotient_u32`, or `.u64_lanes`), asserting exact count parity.
pub fn extract_engine_visited(
    gpa: Allocator,
    eng: *const aot.Engine,
    prog: *const GpuProgram,
) error{OutOfMemory}![]WordVal {
    assert(eng.tab_mode != .fp128);
    assert(eng.tab_mode != .fp_quot64);
    const expected: usize = @intCast(engine_total_distinct(eng));
    assert(expected > 0);
    const out = try gpa.alloc(WordVal, expected);
    errdefer gpa.free(out);
    if (eng.tab_mode != .u64_lanes) {
        const n = extract_visited_1lane_compact(eng, prog, out);
        assert(n == expected);
        return out;
    }
    var n: usize = 0;
    const lanes = eng.lanes;
    const n_slots: usize = @intCast(eng.slots());
    const last_mask = if (lanes == 1) ~rt_types.topk else eng.shared.tab_last_mask;
    for (0..n_slots) |s| {
        const base = s * lanes;
        const ctrl = eng.tab[base + lanes - 1];
        if ((ctrl & rt_types.topk) == 0) continue;
        var wv = gpu_ir.word_zero;
        for (0..lanes - 1) |i| wv[i] = eng.tab[base + i];
        wv[lanes - 1] = ctrl & last_mask;
        assert(n < out.len);
        out[n] = wv;
        n += 1;
    }
    assert(n == expected);
    return out;
}

/// Extracts every current-level frontier state word from `eng.bags.curr_segs`.
pub fn extract_engine_frontier(
    gpa: Allocator,
    eng: *const aot.Engine,
) error{OutOfMemory}![]WordVal {
    assert(!eng.bags.compact_u32);
    const total: usize = @intCast(eng.bags.curr_bag.len);
    assert(total > 0);
    const out = try gpa.alloc(WordVal, total);
    var idx: usize = 0;
    const lanes = eng.lanes;
    for (eng.bags.curr_segs.items) |seg| {
        for (0..seg.len) |i| {
            var wv = gpu_ir.word_zero;
            const base = i * lanes;
            for (0..lanes) |l| wv[l] = seg.data[base + l];
            out[idx] = wv;
            idx += 1;
        }
    }
    assert(idx == total);
    return out;
}
