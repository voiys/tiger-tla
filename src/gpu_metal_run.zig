//! Metal run entry points: platform gating, kernel compile, and retry with grown buffers.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const VisitedMode = gpu_ir.VisitedMode;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const mabi = @import("gpu_metal_abi.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mcache = @import("gpu_metal_cache.zig");
const mwave = @import("gpu_metal_wave.zig");

const ArchiveSel = mcache.ArchiveSel;
const EnvBridge = mcache.EnvBridge;
const MetalBridge = mabi.MetalBridge;
const MetalBuffers = mbufs.MetalBuffers;
const MetalCtx = mabi.MetalCtx;
const MetalError = mabi.MetalError;
const WideCommitBufs = mbufs.WideCommitBufs;
const create_metal_ctx = mcache.create_metal_ctx;
const env_flag_set = mcache.env_flag_set;
const initial_metal_commit_cap = mbufs.initial_metal_commit_cap;
const initial_metal_frontier_cap = mbufs.initial_metal_frontier_cap;
const is_available = mabi.is_available;
const is_supported_platform = mabi.is_supported_platform;
const max_metal_frontier_cap = mbufs.max_metal_frontier_cap;
const max_metal_table_pow2 = mbufs.max_metal_table_pow2;
const run_metal_waves = mwave.run_metal_waves;

/// Runs `prog` on the Apple Silicon Metal GPU (macOS only).
/// Returns `error.MetalUnavailable` cleanly on non-macOS hosts so callers fall back to CPU JIT.
/// `TTLA_GPU_VISITED=hash` forces the hash-table visited set (A/B testing the dense bitmap).
pub fn run_metal(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    err_out: ?*[]u8,
) MetalError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4);
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    return run_metal_archive(gpa, prog, cfg, .from_env, err_out);
}

pub fn gpu_prog_supported(prog: *const GpuProgram) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    return prog.symmetry == null and
        (prog.view == null or prog.view.? != .parts) and
        prog.state_domain == null and
        prog.implied_inits.len == 0;
}

pub fn finalize_gpu_result(
    res: *GpuRunResult,
    compile_ms: u32,
    exec_ms: u32,
    cstat: c_int,
    mode: VisitedMode,
    verbose: bool,
    tag: []const u8,
) void {
    assert(tag.len > 0);
    res.compile_ms = compile_ms;
    res.exec_ms = exec_ms;
    res.cache_status = if (cstat >= 0 and cstat <= 255) @intCast(cstat) else 0;
    res.dense_visited = mode == .dense_bitmap;
    if (res.status == .runtime_error) {
        std.debug.print("{s}: GPU run ended in runtime error ({s})\n", .{
            tag,
            @tagName(res.violation),
        });
    } else if (verbose) {
        std.debug.print(
            "{s}: mode={s} compile={d}ms exec={d}ms waves={d} peak_tab={d}MB grows={d}\n",
            .{
                tag,
                @tagName(mode),
                res.compile_ms,
                res.exec_ms,
                res.waves,
                res.peak_table_bytes / (1024 * 1024),
                res.table_resizes,
            },
        );
    }
}

/// `run_metal` with an explicit MTLBinaryArchive location (tests pass `.none` or a temp path).
pub fn run_metal_archive(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    archive: ArchiveSel,
    err_out: ?*[]u8,
) MetalError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4);
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    if (comptime !is_supported_platform) return error.MetalUnavailable;
    if (!is_available()) return error.MetalUnavailable;
    if (!gpu_prog_supported(prog)) return error.MetalUnavailable;

    const vis_env = EnvBridge.get("TTLA_GPU_VISITED") orelse "";
    const force_hash = cfg.visited_mode == .hash or std.mem.eql(u8, vis_env, "hash");
    const hw = mabi.hw_profile();
    const hw_max_4b: u6 = @intCast(@min(hw.max_table_pow2_4b, @as(u32, max_metal_table_pow2)));
    const hw_max_wide: u6 = @intCast(@min(hw.max_table_pow2_wide, @as(u32, max_metal_table_pow2)));
    const allow_quotient = !force_hash and !std.mem.eql(u8, vis_env, "wide");
    const mode = gpu_ir.select_visited_mode_msl(prog, force_hash, allow_quotient, hw_max_4b);
    const hw_max_pow = if (mbufs.is_single_pass_mode(prog, mode)) hw_max_4b else hw_max_wide;
    const io = std.Io.Threaded.global_single_threaded.io();
    const t_compile = std.Io.Timestamp.now(io, .awake);
    const msl_src = try gpu_msl.emit_kernel_mode(gpa, prog, .msl, mode);
    defer gpa.free(msl_src);
    const ctx = try create_metal_ctx(gpa, msl_src, archive, err_out);
    defer MetalBridge.ttla_metal_destroy(ctx);
    const t_exec = std.Io.Timestamp.now(io, .awake);
    var res = try run_metal_attempts(ctx, prog, cfg, mode, hw_max_pow);
    const t_done = std.Io.Timestamp.now(io, .awake);
    const compile_ms: u32 = @intCast(@max(t_compile.durationTo(t_exec).toMilliseconds(), 0));
    const exec_ms: u32 = @intCast(@max(t_exec.durationTo(t_done).toMilliseconds(), 0));
    res.used_metal = true;
    finalize_gpu_result(
        &res,
        compile_ms,
        exec_ms,
        MetalBridge.ttla_metal_cache_status(ctx),
        mode,
        env_flag_set(EnvBridge.get("TTLA_METAL_VERBOSE")),
        "ttla-metal",
    );
    if (env_flag_set(EnvBridge.get("TTLA_GPU_PROFILE"))) {
        emit_gpu_profile(ctx, mode, &res, hw);
    }
    return res;
}

fn emit_gpu_profile(
    ctx: *const MetalCtx,
    mode: VisitedMode,
    res: *const GpuRunResult,
    hw: mabi.HwProfileC,
) void {
    assert(res.used_metal);
    var prof: mabi.MetalProfileC = .{};
    MetalBridge.ttla_metal_get_profile(ctx, &prof);
    var dev_buf: [128]u8 = @splat(0);
    const dev = mabi.device_name(&dev_buf) orelse "unknown";
    const ns_to_ms = struct {
        fn f(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        }
    }.f;
    std.debug.print(
        "ttla-gpu-profile: {{\"device\":\"{s}\",\"apple_family\":{d}," ++
            "\"working_set_mb\":{d},\"mode\":\"{s}\",\"status\":\"{s}\"," ++
            "\"compile_ms\":{d:.2},\"bfs_gpu_ms\":{d:.2},\"commit_gpu_ms\":{d:.2}," ++
            "\"rehash_gpu_ms\":{d:.2},\"fill_gpu_ms\":{d:.2},\"trace_gpu_ms\":{d:.2}," ++
            "\"bfs_calls\":{d},\"commit_calls\":{d},\"rehash_calls\":{d}," ++
            "\"waves\":{d},\"grows\":{d},\"peak_tab_mb\":{d},\"exec_ms\":{d}}}\n",
        .{
            dev,
            hw.apple_family,
            hw.recommended_working_set / (1024 * 1024),
            @tagName(mode),
            @tagName(res.status),
            ns_to_ms(prof.compile_ns),
            ns_to_ms(prof.bfs_gpu_ns),
            ns_to_ms(prof.commit_gpu_ns),
            ns_to_ms(prof.rehash_gpu_ns),
            ns_to_ms(prof.fill_gpu_ns),
            ns_to_ms(prof.trace_gpu_ns),
            prof.bfs_calls,
            prof.commit_calls,
            prof.rehash_calls,
            res.waves,
            res.table_resizes,
            res.peak_table_bytes / (1024 * 1024),
            res.exec_ms,
        },
    );
}

fn run_metal_attempts(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    mode: VisitedMode,
    hw_max_pow: u6,
) MetalError!GpuRunResult {
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    assert(mode != .dense_bitmap or gpu_ir.dense_visited_eligible(prog));
    const max_pow: u6 = @min(cfg.max_table_pow2, hw_max_pow);
    const is_wide = !mbufs.is_single_pass_mode(prog, mode);
    const init_pow_cfg: u6 = if (is_wide and cfg.initial_table_pow2 > 20)
        20
    else
        cfg.initial_table_pow2;
    var tpow: u6 = @min(max_pow, @max(init_pow_cfg, 8));
    if (mode == .quotient_u32) {
        const min_q = gpu_ir.quotient_min_pow2(prog.total_bits);
        assert(min_q <= max_pow);
        tpow = @max(tpow, min_q);
    }
    const init_need: u32 = @intCast(
        @min(@as(usize, max_metal_frontier_cap), prog.init_states.len * 2),
    );
    var fcap: u32 = @min(max_metal_frontier_cap, @max(init_need, initial_metal_frontier_cap));
    var ccap: u32 = @min(max_metal_frontier_cap, @max(fcap, initial_metal_commit_cap));
    var attempt: u8 = 0;
    while (attempt < 8) : (attempt += 1) {
        var bufs = try MetalBuffers.init(ctx, prog, mode, tpow, fcap);
        defer bufs.deinit();
        var wide_opt: ?WideCommitBufs = if (is_wide)
            try WideCommitBufs.init(ctx, prog, ccap)
        else
            null;
        defer if (wide_opt) |*w| w.deinit();
        const wide_ptr: ?*WideCommitBufs = if (wide_opt != null) &wide_opt.? else null;
        const res = try run_metal_waves(ctx, prog, &bufs, wide_ptr, cfg, max_pow);
        if (res.violation == .table_full and
            (mode == .hash or mode == .quotient_u32) and bufs.table_pow2 < max_pow)
        {
            tpow = @min(max_pow, bufs.table_pow2 + 2);
            continue;
        }
        if (res.violation == .frontier_overflow and
            (bufs.frontier_cap < max_metal_frontier_cap or
                (wide_ptr != null and wide_ptr.?.cap < max_metal_frontier_cap)))
        {
            fcap = @min(max_metal_frontier_cap, bufs.frontier_cap * 4);
            ccap = @min(max_metal_frontier_cap, if (wide_ptr) |w| w.cap * 4 else ccap * 4);
            continue;
        }
        return res;
    }
    return error.MetalDispatchFailed;
}
