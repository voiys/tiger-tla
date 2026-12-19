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
    if (prog.symmetry != null or
        (prog.view != null and prog.view.? == .parts) or
        prog.state_domain != null or
        prog.implied_inits.len > 0)
    {
        return error.MetalUnavailable;
    }

    const force_hash = cfg.visited_mode == .hash or
        std.mem.eql(u8, EnvBridge.get("TTLA_GPU_VISITED") orelse "", "hash");
    const mode = gpu_ir.select_visited_mode(prog, force_hash);
    const io = std.Io.Threaded.global_single_threaded.io();
    const t_compile = std.Io.Timestamp.now(io, .awake);
    const msl_src = try gpu_msl.emit_kernel_mode(gpa, prog, .msl, mode);
    defer gpa.free(msl_src);
    const ctx = try create_metal_ctx(gpa, msl_src, archive, err_out);
    defer MetalBridge.ttla_metal_destroy(ctx);
    const t_exec = std.Io.Timestamp.now(io, .awake);
    var res = try run_metal_attempts(ctx, prog, cfg, mode);
    const t_done = std.Io.Timestamp.now(io, .awake);
    res.compile_ms = @intCast(@max(t_compile.durationTo(t_exec).toMilliseconds(), 0));
    res.exec_ms = @intCast(@max(t_exec.durationTo(t_done).toMilliseconds(), 0));
    const cstat = MetalBridge.ttla_metal_cache_status(ctx);
    res.cache_status = if (cstat >= 0 and cstat <= 255) @intCast(cstat) else 0;
    res.used_metal = true;
    res.dense_visited = mode == .dense_bitmap;
    if (res.status == .runtime_error) {
        std.debug.print("ttla-metal: GPU run ended in runtime error ({s})\n", .{
            @tagName(res.violation),
        });
    } else if (env_flag_set(EnvBridge.get("TTLA_METAL_VERBOSE"))) {
        std.debug.print(
            "ttla-metal: mode={s} compile={d}ms exec={d}ms waves={d} peak_tab={d}MB grows={d}\n",
            .{
                @tagName(mode),
                res.compile_ms,
                res.exec_ms,
                res.waves,
                res.peak_table_bytes / (1024 * 1024),
                res.table_resizes,
            },
        );
    }
    return res;
}

fn run_metal_attempts(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    mode: VisitedMode,
) MetalError!GpuRunResult {
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    assert(mode == .hash or gpu_ir.dense_visited_eligible(prog));
    const max_pow: u6 = @min(cfg.max_table_pow2, max_metal_table_pow2);
    var tpow: u6 = @min(max_pow, @max(cfg.initial_table_pow2, 8));
    const init_need: u32 = @intCast(
        @min(@as(usize, max_metal_frontier_cap), prog.init_states.len * 2),
    );
    var fcap: u32 = @min(max_metal_frontier_cap, @max(init_need, initial_metal_frontier_cap));
    var ccap: u32 = @min(max_metal_frontier_cap, @max(fcap, initial_metal_commit_cap));
    const is_wide = prog.hash_layout.strategy != .exact_u32;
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
        if (res.violation == .table_full and mode == .hash and bufs.table_pow2 < max_pow) {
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
