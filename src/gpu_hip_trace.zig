//! 0%-overhead rerun witness trace reconstruction for AMD ROCm/HIP violations.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const mtrace = @import("gpu_metal_trace.zig");
const mwords = @import("gpu_metal_words.zig");
const habi = @import("gpu_hip_abi.zig");
const hbufs = @import("gpu_hip_bufs.zig");
const hcache = @import("gpu_hip_cache.zig");
const hrun = @import("gpu_hip_run.zig");

const Allocator = std.mem.Allocator;
const HipError = habi.HipError;
const WordVal = gpu_ir.WordVal;

const viol_table_full: u32 = @backingInt(gpu_sim.GpuViolationKind.table_full);
const viol_frontier_overflow: u32 = @backingInt(gpu_sim.GpuViolationKind.frontier_overflow);

pub fn reconstruct_witness_words(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    cfg: gpu_sim.GpuRunConfig,
    gpu_res: *const gpu_sim.GpuRunResult,
) HipError!?[]WordVal {
    const avail = (comptime habi.is_supported_platform) and habi.is_available();
    return mtrace.reconstruct_with(HipError, run_parent_rerun, gpa, prog, cfg, gpu_res, avail);
}

fn run_parent_rerun(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    cfg: gpu_sim.GpuRunConfig,
    goal: mtrace.TraceGoal,
) HipError!?[]WordVal {
    assert(goal.target_wave >= 1);
    const hw = habi.hw_profile();
    const hw_4b: u6 = @intCast(@min(hw.max_table_pow2_4b, @as(u32, hbufs.max_hip_table_pow2)));
    const mode = gpu_ir.select_visited_mode_msl(prog, false, true, hw_4b);
    const max_pow: u6 = @min(cfg.max_table_pow2, hrun.max_pow_for_mode(prog, mode, hw));
    const src = try gpu_msl.emit_kernel_trace_mode(gpa, prog, .cuda, mode);
    defer gpa.free(src);
    var ctx = hcache.create_hip_ctx(
        gpa,
        src,
        habi.gcn_arch_slice(&hw),
        .none,
        false,
        null,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer habi.ctx_destroy(&ctx);

    var tpow: u6 = @min(max_pow, @max(cfg.initial_table_pow2, 12));
    if (mode == .quotient_u32) tpow = @max(tpow, gpu_ir.quotient_min_pow2(prog.total_bits));
    const init_cap: u32 = @intCast(@max(prog.init_states.len * 2, 4096));
    const max_fc = hbufs.max_hip_frontier_cap;
    var fcap: u32 = @min(max_fc, @max(init_cap, hbufs.initial_hip_frontier_cap));
    var attempt: u8 = 0;
    while (attempt < 4) : (attempt += 1) {
        switch (try try_trace_attempt(gpa, &ctx, prog, cfg, mode, tpow, max_pow, fcap, goal)) {
            .found => |path| return path,
            .retry_table => if (tpow < max_pow) {
                tpow = @min(max_pow, tpow + 2);
            } else return null,
            .retry_frontier => if (fcap < hbufs.max_hip_frontier_cap) {
                fcap = @min(hbufs.max_hip_frontier_cap, fcap * 4);
            } else return null,
            .give_up => return null,
        }
    }
    return null;
}

fn download_trace_wave(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    bufs: *const hbufs.HipBuffers,
    out_n: u32,
    upload_next: bool,
) HipError![]mtrace.WavePair {
    assert(out_n > 0);
    assert(out_n <= bufs.frontier_cap);
    const wb = mwords.word_bytes(prog.word_kind);
    const raw_pairs = try gpa.alloc(u8, @as(usize, out_n) * 2 * wb);
    defer gpa.free(raw_pairs);
    try habi.buf_download(bufs.frontier_b, 0, raw_pairs);
    const pairs = try gpa.alloc(mtrace.WavePair, out_n);
    errdefer gpa.free(pairs);
    const next_in = try gpa.alloc(u8, @as(usize, out_n) * wb);
    defer gpa.free(next_in);
    for (0..out_n) |i| {
        const st = mwords.load_word_at(prog.word_kind, raw_pairs.ptr, i * 2);
        const par = mwords.load_word_at(prog.word_kind, raw_pairs.ptr, i * 2 + 1);
        pairs[i] = .{ .state = st, .parent = par };
        mwords.store_word_at(prog.word_kind, next_in.ptr, i, st);
    }
    if (upload_next) try habi.buf_upload(bufs.frontier_a, 0, next_in);
    return pairs;
}

fn try_trace_attempt(
    gpa: Allocator,
    ctx: *habi.HipCtx,
    prog: *const gpu_ir.GpuProgram,
    cfg: gpu_sim.GpuRunConfig,
    mode: gpu_ir.VisitedMode,
    tpow: u6,
    max_pow: u6,
    fcap: u32,
    goal: mtrace.TraceGoal,
) HipError!mtrace.TraceAttemptRes {
    assert(goal.target_wave >= 1);
    assert(tpow <= max_pow);
    var bufs = try hbufs.HipBuffers.init_stride(ctx, prog, mode, tpow, fcap, 2);
    defer bufs.deinit();
    var seed_res: gpu_sim.GpuRunResult = .{};
    var flen = try hbufs.seed_init_into_hip(gpa, ctx, prog, &bufs, cfg, &seed_res);
    if (seed_res.status != .ok or flen == 0) return .give_up;
    const wave_pairs = try gpa.alloc([]mtrace.WavePair, goal.target_wave);
    @memset(wave_pairs, &.{});
    defer {
        for (wave_pairs) |sl| if (sl.len > 0) gpa.free(sl);
        gpa.free(wave_pairs);
    }
    var distinct = seed_res.distinct;
    var pair_bytes: usize = 0;
    for (0..goal.target_wave) |wi| {
        if (bufs.mode != .dense_bitmap) {
            const lnum = hbufs.table_load_num(bufs.mode, bufs.table_pow2);
            _ = try bufs.grow_for_load(ctx, prog, distinct, distinct + flen * 2, lnum, max_pow);
        }
        var args: habi.WaveArgs = .{
            .params = .{
                .frontier_in_len = flen,
                .frontier_out_cap = bufs.frontier_cap,
                .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
                .check_deadlock = 0,
                .max_probe = cfg.max_probe,
            },
            .frontier_in = bufs.frontier_a,
            .frontier_out = bufs.frontier_b,
            .out_count = bufs.out_count,
            .generated_count = bufs.gen_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
        };
        try habi.dispatch_wave(ctx, &args);
        if (args.violation_flag_val == viol_table_full) return .retry_table;
        if (args.violation_flag_val == viol_frontier_overflow) return .retry_frontier;
        const out_n = @min(args.out_count_val, bufs.frontier_cap);
        if (out_n == 0) return .give_up;
        pair_bytes += @as(usize, out_n) * @sizeOf(mtrace.WavePair);
        if (pair_bytes > mtrace.max_trace_pair_bytes) return .give_up;
        wave_pairs[wi] = try download_trace_wave(
            gpa,
            prog,
            &bufs,
            out_n,
            wi + 1 < goal.target_wave,
        );
        distinct += out_n;
        flen = out_n;
    }
    const path = (try mtrace.walk_backward(gpa, prog.word_kind, wave_pairs, goal)) orelse
        return .give_up;
    return .{ .found = path };
}
