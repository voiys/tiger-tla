//! AMD ROCm/HIP BFS run entry points, single-pass wave ping-pong loop, and violation decode.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const mrun = @import("gpu_metal_run.zig");
const mwords = @import("gpu_metal_words.zig");
const habi = @import("gpu_hip_abi.zig");
const hbufs = @import("gpu_hip_bufs.zig");
const hcache = @import("gpu_hip_cache.zig");

const Allocator = std.mem.Allocator;
const CacheSel = hcache.CacheSel;
const EnvBridge = hcache.EnvBridge;
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const HipBuf = habi.HipBuf;
const HipBuffers = hbufs.HipBuffers;
const HipCtx = habi.HipCtx;
const HipError = habi.HipError;
const VisitedMode = gpu_ir.VisitedMode;
const WaveArgs = habi.WaveArgs;
const create_hip_ctx = hcache.create_hip_ctx;
const env_flag_set = hcache.env_flag_set;
const initial_hip_frontier_cap = hbufs.initial_hip_frontier_cap;
const load_word_at = mwords.load_word_at;
const max_hip_frontier_cap = hbufs.max_hip_frontier_cap;
const max_hip_table_pow2 = hbufs.max_hip_table_pow2;
const seed_init_into_hip = hbufs.seed_init_into_hip;
const table_load_num = hbufs.table_load_num;
const word_bytes = mwords.word_bytes;

pub fn max_pow_for_mode(prog: *const GpuProgram, mode: VisitedMode, hw: habi.HwProfileC) u6 {
    assert(@backingInt(mode) <= @backingInt(VisitedMode.quotient_u32));
    assert(hw.max_table_pow2_4b >= 27);
    const raw: u32 = if (mode == .dense_bitmap or mode == .quotient_u32 or
        prog.hash_layout.strategy == .exact_u32)
        hw.max_table_pow2_4b
    else if (prog.hash_layout.strategy == .exact_u64)
        hw.max_table_pow2_8b
    else
        hw.max_table_pow2_wide;
    return @intCast(@min(raw, @as(u32, max_hip_table_pow2)));
}

pub fn run_hip(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    err_out: ?*[]u8,
) HipError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4);
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    return run_hip_cached(gpa, prog, cfg, .from_env, err_out);
}

pub fn run_hip_cached(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    cache: CacheSel,
    err_out: ?*[]u8,
) HipError!GpuRunResult {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(cfg.initial_table_pow2 >= 4);
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    if (comptime !habi.is_supported_platform) return error.HipUnavailable;
    if (!habi.is_available() or !mrun.gpu_prog_supported(prog)) return error.HipUnavailable;

    const vis_env = EnvBridge.get("TTLA_GPU_VISITED") orelse "";
    const force_hash = cfg.visited_mode == .hash or std.mem.eql(u8, vis_env, "hash");
    const allow_quotient = !force_hash and !std.mem.eql(u8, vis_env, "wide");
    const hw = habi.hw_profile();
    const hw_max_4b: u6 = @intCast(@min(hw.max_table_pow2_4b, @as(u32, max_hip_table_pow2)));
    const mode = gpu_ir.select_visited_mode_msl(prog, force_hash, allow_quotient, hw_max_4b);
    const hw_max_pow = max_pow_for_mode(prog, mode, hw);
    const prof_on = env_flag_set(EnvBridge.get("TTLA_GPU_PROFILE"));

    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .awake);
    const src = try gpu_msl.emit_kernel_mode(gpa, prog, .cuda, mode);
    defer gpa.free(src);
    var ctx = try create_hip_ctx(gpa, src, habi.gcn_arch_slice(&hw), cache, prof_on, err_out);
    defer habi.ctx_destroy(&ctx);
    const t1 = std.Io.Timestamp.now(io, .awake);
    var res = try run_hip_attempts(gpa, &ctx, prog, cfg, mode, hw_max_pow);
    const t2 = std.Io.Timestamp.now(io, .awake);
    res.used_hip = true;
    mrun.finalize_gpu_result(
        &res,
        @intCast(@max(t0.durationTo(t1).toMilliseconds(), 0)),
        @intCast(@max(t1.durationTo(t2).toMilliseconds(), 0)),
        @backingInt(ctx.cache_status),
        mode,
        env_flag_set(EnvBridge.get("TTLA_HIP_VERBOSE")),
        "ttla-hip",
    );
    if (prof_on) emit_gpu_profile(&ctx, mode, &res, hw);
    return res;
}

fn emit_gpu_profile(
    ctx: *const HipCtx,
    mode: VisitedMode,
    res: *const GpuRunResult,
    hw: habi.HwProfileC,
) void {
    assert(res.used_hip);
    assert(hw.compute_units >= 1);
    const prof = ctx.prof;
    var dev_buf: [128]u8 = @splat(0);
    const dev = habi.device_name(&dev_buf) orelse "unknown";
    const to_ms = struct {
        fn f(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        }
    }.f;
    std.debug.print(
        "ttla-gpu-profile: {{\"backend\":\"hip\",\"device\":\"{s}\",\"arch\":\"{s}\"," ++
            "\"compute_units\":{d},\"integrated\":{d},\"vram_mb\":{d},\"mode\":\"{s}\"," ++
            "\"status\":\"{s}\",\"compile_ms\":{d:.2},\"bfs_gpu_ms\":{d:.2}," ++
            "\"seed_gpu_ms\":{d:.2},\"rehash_gpu_ms\":{d:.2},\"fill_gpu_ms\":{d:.2}," ++
            "\"bfs_calls\":{d},\"rehash_calls\":{d},\"waves\":{d},\"grows\":{d}," ++
            "\"peak_tab_mb\":{d},\"exec_ms\":{d}}}\n",
        .{
            dev,
            habi.gcn_arch_slice(&hw),
            hw.compute_units,
            hw.is_integrated,
            hw.total_global_mem / (1024 * 1024),
            @tagName(mode),
            @tagName(res.status),
            to_ms(prof.compile_ns),
            to_ms(prof.bfs_gpu_ns),
            to_ms(prof.seed_gpu_ns),
            to_ms(prof.rehash_gpu_ns),
            to_ms(prof.fill_gpu_ns),
            prof.bfs_calls,
            prof.rehash_calls,
            res.waves,
            res.table_resizes,
            res.peak_table_bytes / (1024 * 1024),
            res.exec_ms,
        },
    );
}

fn run_hip_attempts(
    gpa: Allocator,
    ctx: *HipCtx,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    mode: VisitedMode,
    hw_max_pow: u6,
) HipError!GpuRunResult {
    assert(cfg.initial_table_pow2 <= cfg.max_table_pow2);
    assert(mode != .dense_bitmap or gpu_ir.dense_visited_eligible(prog));
    const max_pow: u6 = @min(cfg.max_table_pow2, hw_max_pow);
    var tpow: u6 = @min(max_pow, @max(cfg.initial_table_pow2, 8));
    if (mode == .quotient_u32) tpow = @max(tpow, gpu_ir.quotient_min_pow2(prog.total_bits));
    const init_need: u32 = @intCast(
        @min(@as(usize, max_hip_frontier_cap), prog.init_states.len * 2),
    );
    var fcap: u32 = @min(max_hip_frontier_cap, @max(init_need, initial_hip_frontier_cap));
    var attempt: u8 = 0;
    while (attempt < 8) : (attempt += 1) {
        var bufs = try HipBuffers.init_stride(ctx, prog, mode, tpow, fcap, 1);
        defer bufs.deinit();
        const res = try run_hip_waves(gpa, ctx, prog, &bufs, cfg, max_pow);
        if (res.violation == .table_full and mode != .dense_bitmap and bufs.table_pow2 < max_pow) {
            tpow = @min(max_pow, bufs.table_pow2 + 2);
            continue;
        }
        if (res.violation == .frontier_overflow and bufs.frontier_cap < max_hip_frontier_cap) {
            fcap = @min(max_hip_frontier_cap, bufs.frontier_cap * 4);
            continue;
        }
        return res;
    }
    return error.HipDispatchFailed;
}

fn decode_violation(
    prog: *const GpuProgram,
    bufs: *const HipBuffers,
    vf: u32,
    res: *GpuRunResult,
) HipError!void {
    assert(vf != 0);
    assert(prog.vars.len > 0);
    const wb = word_bytes(prog.word_kind);
    var raw: [2 * 64 + 8]u8 = @splat(0);
    try habi.buf_download(bufs.viol_out, 0, raw[0 .. 2 * wb + 8]);
    const kind: gpu_sim.GpuViolationKind = switch (vf) {
        1 => .invariant,
        2 => .deadlock,
        3 => .table_full,
        4 => .frontier_overflow,
        5 => .runtime_bail,
        6 => .implied_action,
        else => .runtime_bail,
    };
    res.violation = kind;
    res.status = switch (kind) {
        .invariant => .invariant,
        .deadlock => .deadlock,
        .implied_action => .action_property,
        else => .runtime_error,
    };
    res.violation_state = load_word_at(prog.word_kind, &raw, 0);
    res.violation_parent = load_word_at(prog.word_kind, &raw, 1);
    const inv_idx = std.mem.readInt(u32, raw[2 * wb ..][0..4], .little);
    if (inv_idx < prog.invariants.len) {
        res.violation_inv_idx = inv_idx;
        res.violated_name = prog.invariants[inv_idx].name;
    }
}

fn ensure_wave_capacity(
    ctx: *HipCtx,
    prog: *const GpuProgram,
    bufs: *HipBuffers,
    cur_in: *HipBuf,
    cur_out: *HipBuf,
    res: *GpuRunResult,
    flen: u32,
    max_pow: u6,
) HipError!void {
    assert(flen > 0);
    assert(bufs.table_pow2 <= max_pow);
    if (bufs.mode != .dense_bitmap) {
        const lnum = table_load_num(bufs.mode, bufs.table_pow2);
        const projected = res.distinct + @as(u64, flen) * 2;
        if (try bufs.grow_for_load(ctx, prog, res.distinct, projected, lnum, max_pow)) {
            res.table_resizes += 1;
        }
    }
    if (@as(u64, flen) * 4 > bufs.frontier_cap and bufs.frontier_cap < max_hip_frontier_cap) {
        var new_cap = bufs.frontier_cap;
        while (@as(u64, flen) * 4 > new_cap and new_cap < max_hip_frontier_cap) {
            new_cap = @min(max_hip_frontier_cap, new_cap * 2);
        }
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, flen, new_cap);
    }
}

fn run_hip_waves(
    gpa: Allocator,
    ctx: *HipCtx,
    prog: *const GpuProgram,
    bufs: *HipBuffers,
    cfg: GpuRunConfig,
    max_pow: u6,
) HipError!GpuRunResult {
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_pow);
    var res: GpuRunResult = .{};
    var flen = try seed_init_into_hip(gpa, ctx, prog, bufs, cfg, &res);
    if (res.status != .ok or flen == 0) {
        res.peak_table_bytes = bufs.visited_bytes(prog);
        return res;
    }
    res.peak_frontier = flen;
    var cur_in = bufs.frontier_a;
    var cur_out = bufs.frontier_b;
    const chk_dl: u32 = if (cfg.check_deadlock and prog.check_deadlock) 1 else 0;

    while (flen > 0) {
        try ensure_wave_capacity(ctx, prog, bufs, &cur_in, &cur_out, &res, flen, max_pow);
        var args: WaveArgs = .{
            .params = .{
                .frontier_in_len = flen,
                .frontier_out_cap = bufs.frontier_cap,
                .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
                .check_deadlock = chk_dl,
                .max_probe = cfg.max_probe,
            },
            .frontier_in = cur_in,
            .frontier_out = cur_out,
            .out_count = bufs.out_count,
            .generated_count = bufs.gen_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
        };
        try habi.dispatch_wave(ctx, &args);
        res.waves += 1;
        res.depth += 1;
        res.generated += args.generated_count_val;
        res.distinct += @min(args.out_count_val, bufs.frontier_cap);
        if (args.violation_flag_val != 0) {
            try decode_violation(prog, bufs, args.violation_flag_val, &res);
            res.peak_table_bytes = bufs.visited_bytes(prog);
            return res;
        }
        flen = args.out_count_val;
        if (flen > 0) {
            if (flen > res.peak_frontier) res.peak_frontier = flen;
            const tmp = cur_in;
            cur_in = cur_out;
            cur_out = tmp;
        }
    }
    res.peak_table_bytes = bufs.visited_bytes(prog);
    return res;
}
