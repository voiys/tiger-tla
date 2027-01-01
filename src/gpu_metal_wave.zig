//! Metal BFS wave dispatch: indirect batches, wide-state commit rounds, and violation decode.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_sim = @import("gpu_sim.zig");
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const mabi = @import("gpu_metal_abi.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mseed = @import("gpu_metal_seed.zig");
const mwords = @import("gpu_metal_words.zig");

const BfsIndirectStateC = mabi.BfsIndirectStateC;
const CommitArgsC = mabi.CommitArgsC;
const CommitIndirectStateC = mabi.CommitIndirectStateC;
const MetalBridge = mabi.MetalBridge;
const MetalBuf = mabi.MetalBuf;
const MetalBuffers = mbufs.MetalBuffers;
const MetalCtx = mabi.MetalCtx;
const MetalError = mabi.MetalError;
const WaveArgsC = mabi.WaveArgsC;
const WideBatchArgsC = mabi.WideBatchArgsC;
const WideBatchStateC = mabi.WideBatchStateC;
const WideCommitBufs = mbufs.WideCommitBufs;
const bfs_batch_waves = mbufs.bfs_batch_waves;
const buf_as = mbufs.buf_as;
const commit_batch_rounds = mbufs.commit_batch_rounds;
const load_word_at = mwords.load_word_at;
const max_metal_frontier_cap = mbufs.max_metal_frontier_cap;
const max_metal_table_pow2 = mbufs.max_metal_table_pow2;
const maybe_grow_buffers = mbufs.maybe_grow_buffers;
const seed_init_into_metal = mseed.seed_init_into_metal;
const table_load_num = mbufs.table_load_num;
const wide_batch_waves = mbufs.wide_batch_waves;
const word_bytes = mwords.word_bytes;

fn build_wave_args(
    bufs: *const MetalBuffers,
    cur_in: *MetalBuf,
    out_buf: *MetalBuf,
    out_cap: u32,
    out_count: *MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
) WaveArgsC {
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_metal_table_pow2);
    assert(flen > 0);
    assert(flen <= bufs.frontier_cap);
    return .{
        .params = .{
            .frontier_in_len = flen,
            .frontier_out_cap = out_cap,
            .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
            .check_deadlock = chk_dl,
            .max_probe = cfg.max_probe,
        },
        .frontier_in = cur_in,
        .frontier_out = out_buf,
        .out_count = out_count,
        .generated_count = bufs.gen_count,
        .violation_flag = bufs.viol_flag,
        .violation_out = bufs.viol_out,
        .visited_primary = bufs.vis_primary,
        .visited_slots = bufs.vis_slots,
    };
}

fn run_commit_rounds_from(
    ctx: *MetalCtx,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    frontier_out: *MetalBuf,
    init_active: u32,
    init_use_active: u32,
    init_in: *MetalBuf,
    init_out: *MetalBuf,
    start_round: u32,
    cfg: GpuRunConfig,
) MetalError!void {
    assert(init_active > 0);
    assert(init_active <= wide.cap);
    assert(bufs.mode == .hash);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const ind = buf_as(*const CommitIndirectStateC, wide.indirect);
    const tmask: u32 = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1;
    var active_len: u32 = init_active;
    var use_active: u32 = init_use_active;
    var act_in = init_in;
    var act_out = init_out;
    var round: u32 = start_round;
    while (active_len > 0 and round < cfg.max_probe) {
        const batch = @min(commit_batch_rounds, cfg.max_probe - round);
        const cargs: CommitArgsC = .{
            .params = .{
                .active_len = active_len,
                .frontier_out_cap = bufs.frontier_cap,
                .table_mask = tmask,
                .max_probe = cfg.max_probe,
                .use_active = use_active,
            },
            .cand = wide.cand,
            .cand_slot = wide.cand_slot,
            .active_in = act_in,
            .active_out = act_out,
            .residual_count = wide.residual_count,
            .frontier_out = frontier_out,
            .out_count = bufs.out_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
        };
        if (MetalBridge.ttla_metal_commit_batch(ctx, &cargs, wide.indirect, batch) != 0) {
            return error.MetalDispatchFailed;
        }
        if (vflag.* != 0) break;
        round += ind.rounds_done;
        active_len = ind.active_len;
        if (active_len > 0) {
            assert(ind.rounds_done == batch);
            if ((batch & 1) != 0) {
                const tmp = act_in;
                act_in = act_out;
                act_out = tmp;
            }
            use_active = 1;
        }
    }
    if (active_len > 0 and vflag.* == 0) {
        vflag.* = @backingInt(gpu_sim.GpuViolationKind.table_full);
    }
}

fn run_commit_rounds(
    ctx: *MetalCtx,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    frontier_out: *MetalBuf,
    cand_len: u32,
    cfg: GpuRunConfig,
) MetalError!void {
    assert(cand_len > 0);
    assert(cand_len <= wide.cap);
    return run_commit_rounds_from(
        ctx,
        bufs,
        wide,
        frontier_out,
        cand_len,
        0,
        wide.active_a,
        wide.active_b,
        0,
        cfg,
    );
}

/// Commits `cand_len` staged candidates, appending unique states to `cur_out` at `out_base`.
/// Returns the new output length (may exceed capacity only alongside a recorded violation).
fn commit_wide_candidates(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    in_len: u32,
    out_base: u32,
    cand_len: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(cand_len <= wide.cap);
    assert(prog.hash_layout.strategy != .exact_u32);
    assert(in_len <= bufs.frontier_cap);
    assert(out_base <= bufs.frontier_cap);
    if (cand_len == 0) return out_base;
    const occupied = res.distinct + out_base;
    const grew = if (bufs.table_pow2 >= 23)
        try bufs.grow_for_load(ctx, prog, occupied, occupied, 7, max_pow)
    else
        try bufs.grow_for_load(ctx, prog, occupied, occupied + cand_len, 6, max_pow);
    if (grew) res.table_resizes += 1;
    const need: u64 = @as(u64, out_base) + cand_len;
    if (need > bufs.frontier_cap and bufs.frontier_cap < max_metal_frontier_cap) {
        var new_cap = bufs.frontier_cap;
        while (new_cap < need and new_cap < max_metal_frontier_cap) {
            new_cap = @min(max_metal_frontier_cap, new_cap * 2);
        }
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, in_len, out_base, new_cap);
    }
    const out_cnt = buf_as(*u32, bufs.out_count);
    out_cnt.* = out_base;
    try run_commit_rounds(ctx, bufs, wide, cur_out.*, cand_len, cfg);
    return out_cnt.*;
}

const viol_frontier_overflow: u32 = @backingInt(gpu_sim.GpuViolationKind.frontier_overflow);

/// Wide-state wave: expands `cur_in` in chunks so the candidate staging buffer never
/// overflows. An overflowing chunk is retried at half size; this is exact because the wide
/// `bfs_step` only probes the visited table and its `generated` count is discarded.
fn dispatch_wide_wave(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    w: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0);
    assert(flen <= bufs.frontier_cap);
    assert(w.chunk >= 1);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const wb = word_bytes(prog.word_kind);
    var out_total: u32 = 0;
    var start: u32 = 0;
    while (start < flen) {
        const len = @min(w.chunk, flen - start);
        buf_as(*u64, bufs.gen_count).* = 0;
        buf_as(*u32, w.cand_count).* = 0;
        var args = build_wave_args(bufs, cur_in.*, w.cand, w.cap, w.cand_count, len, chk_dl, cfg);
        args.frontier_in_offset = @as(u64, start) * wb;
        if (MetalBridge.ttla_metal_dispatch_wave(ctx, &args) != 0) return error.MetalDispatchFailed;
        const clen = buf_as(*u32, w.cand_count).*;
        if (vflag.* == viol_frontier_overflow and clen > w.cap) {
            if (w.cap < max_metal_frontier_cap) {
                vflag.* = 0;
                var next_cap = w.cap;
                while (next_cap < clen and next_cap < max_metal_frontier_cap) {
                    next_cap = @min(max_metal_frontier_cap, next_cap * 2);
                }
                try w.grow(ctx, prog, next_cap);
                continue;
            }
            if (len > 1) {
                vflag.* = 0;
                w.chunk = len / 2;
                continue;
            }
        }
        res.generated += buf_as(*u64, bufs.gen_count).*;
        if (vflag.* != 0) return out_total;
        out_total = try commit_wide_candidates(
            ctx,
            prog,
            bufs,
            w,
            cur_in,
            cur_out,
            flen,
            out_total,
            clen,
            cfg,
            max_pow,
            res,
        );
        if (vflag.* != 0) return out_total;
        start += len;
        if (clen <= w.cap / 4 and w.chunk <= max_metal_frontier_cap / 2) w.chunk *= 2;
    }
    return out_total;
}

fn dispatch_bfs_batch(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0);
    assert(flen <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_pow);
    const ind = buf_as(*BfsIndirectStateC, bufs.bfs_indirect);
    const cap_u64: u64 = @as(u64, 1) << bufs.table_pow2;
    const load_num = table_load_num(bufs.mode, bufs.table_pow2);
    const tgrow: u64 = if ((bufs.mode == .hash or bufs.mode == .quotient_u32) and
        bufs.table_pow2 < max_pow)
        (cap_u64 * load_num + 9) / 10
    else
        std.math.maxInt(u64);
    ind.grow_thresh = if (bufs.frontier_cap < max_metal_frontier_cap)
        bufs.frontier_cap / 6
    else
        std.math.maxInt(u32);
    ind.table_grow_lo = @truncate(tgrow);
    ind.table_grow_hi = @truncate(tgrow >> 32);
    ind.distinct_lo = @truncate(res.distinct);
    ind.distinct_hi = @truncate(res.distinct >> 32);
    const gen_cnt = buf_as(*u64, bufs.gen_count);
    gen_cnt.* = 0;
    const args = build_wave_args(
        bufs,
        cur_in.*,
        cur_out.*,
        bufs.frontier_cap,
        bufs.out_count,
        flen,
        chk_dl,
        cfg,
    );
    if (MetalBridge.ttla_metal_bfs_batch(ctx, &args, bufs.bfs_indirect, bfs_batch_waves) != 0) {
        return error.MetalDispatchFailed;
    }
    res.waves += ind.waves_done;
    res.depth += ind.waves_done;
    res.peak_frontier = @max(res.peak_frontier, ind.peak_frontier);
    res.distinct = (@as(u64, ind.distinct_hi) << 32) | ind.distinct_lo;
    res.generated += gen_cnt.*;
    const vflag = buf_as(*const u32, bufs.viol_flag).*;
    if (vflag != 0) {
        decode_metal_violation(prog, vflag, buf_as([*]const u8, bufs.viol_out), res);
        return 0;
    }
    if ((ind.waves_done & 1) != 0) {
        const tmp = cur_in.*;
        cur_in.* = cur_out.*;
        cur_out.* = tmp;
    }
    return ind.frontier_in_len;
}

fn handle_wide_cand_ovf(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    wlen: u32,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(wlen > 0);
    assert(wlen <= bufs.frontier_cap);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const clen = buf_as(*const u32, wide.cand_count).*;
    if (wide.cap < max_metal_frontier_cap) {
        vflag.* = 0;
        var next_cap = wide.cap;
        while (next_cap < clen and next_cap < max_metal_frontier_cap) {
            next_cap = @min(max_metal_frontier_cap, next_cap * 2);
        }
        try wide.grow(ctx, prog, next_cap);
        return wlen;
    }
    if (wlen > 1) {
        vflag.* = 0;
        wide.chunk = wlen / 2;
        return wlen;
    }
    res.waves += 1;
    res.depth += 1;
    res.peak_frontier = @max(res.peak_frontier, wlen);
    res.generated += buf_as(*const u64, bufs.gen_count).*;
    decode_metal_violation(prog, vflag.*, buf_as([*]const u8, bufs.viol_out), res);
    return 0;
}

fn handle_wide_bail(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    st: *const WideBatchStateC,
    crounds: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(st.bail_reason >= 1);
    assert(st.bail_reason <= 5);
    const vflag = buf_as(*const u32, bufs.viol_flag);
    const wlen = st.frontier_in_len;
    if (st.bail_reason == 5) {
        assert(vflag.* != 0);
        decode_metal_violation(prog, vflag.*, buf_as([*]const u8, bufs.viol_out), res);
        return 0;
    }
    if (st.bail_reason == 1) return handle_wide_cand_ovf(ctx, prog, bufs, wide, wlen, res);
    res.waves += 1;
    res.depth += 1;
    res.peak_frontier = @max(res.peak_frontier, wlen);
    res.generated += buf_as(*const u64, bufs.gen_count).*;
    const next_len = if (st.bail_reason == 4) blk: {
        const act_in = if ((crounds & 1) != 0) wide.active_b else wide.active_a;
        const act_out = if ((crounds & 1) != 0) wide.active_a else wide.active_b;
        try run_commit_rounds_from(
            ctx,
            bufs,
            wide,
            cur_out.*,
            st.residual_len,
            1,
            act_in,
            act_out,
            st.residual_rounds,
            cfg,
        );
        break :blk buf_as(*const u32, bufs.out_count).*;
    } else try commit_wide_candidates(
        ctx,
        prog,
        bufs,
        wide,
        cur_in,
        cur_out,
        wlen,
        0,
        buf_as(*const u32, wide.cand_count).*,
        cfg,
        max_pow,
        res,
    );
    res.distinct += @min(next_len, bufs.frontier_cap);
    if (vflag.* != 0) {
        decode_metal_violation(prog, vflag.*, buf_as([*]const u8, bufs.viol_out), res);
        return 0;
    }
    const tmp = cur_in.*;
    cur_in.* = cur_out.*;
    cur_out.* = tmp;
    return next_len;
}

fn init_wide_batch_state(
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    distinct: u64,
    max_pow: u6,
) *WideBatchStateC {
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_pow);
    const st = buf_as(*WideBatchStateC, wide.wide_batch);
    const cap_u64: u64 = @as(u64, 1) << bufs.table_pow2;
    const use_cand = bufs.table_pow2 < 23;
    const load_num: u64 = if (use_cand) 6 else 7;
    const tgrow: u64 = if (bufs.table_pow2 < max_pow)
        (cap_u64 * load_num + 9) / 10
    else
        std.math.maxInt(u64);
    const f_th = if (bufs.frontier_cap < max_metal_frontier_cap)
        bufs.frontier_cap / 6
    else
        std.math.maxInt(u32);
    const c_th = if (wide.cap < max_metal_frontier_cap)
        wide.cap / 8
    else
        std.math.maxInt(u32);
    st.cand_cap = wide.cap;
    st.frontier_out_cap = bufs.frontier_cap;
    st.frontier_grow_cap = if (bufs.frontier_cap < max_metal_frontier_cap)
        bufs.frontier_cap
    else
        std.math.maxInt(u32);
    st.grow_thresh = @min(f_th, c_th);
    st.table_grow_use_cand = @intFromBool(use_cand);
    st.table_grow_lo = @truncate(tgrow);
    st.table_grow_hi = @truncate(tgrow >> 32);
    st.distinct_lo = @truncate(distinct);
    st.distinct_hi = @truncate(distinct >> 32);
    st.gen_latched_lo = 0;
    st.gen_latched_hi = 0;
    st.bail_reason = 0;
    st.residual_len = 0;
    st.residual_rounds = 0;
    buf_as(*u64, bufs.gen_count).* = 0;
    buf_as(*u32, wide.cand_count).* = 0;
    buf_as(*u32, bufs.out_count).* = 0;
    buf_as(*u32, wide.residual_count).* = 0;
    return st;
}

fn build_wide_batch_args(
    bufs: *const MetalBuffers,
    wide: *const WideCommitBufs,
    cur_in: *MetalBuf,
    cur_out: *MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
) WideBatchArgsC {
    assert(flen > 0);
    assert(flen <= bufs.frontier_cap);
    const tmask: u32 = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1;
    return .{
        .bfs_params = .{
            .frontier_in_len = flen,
            .frontier_out_cap = wide.cap,
            .table_mask = tmask,
            .check_deadlock = chk_dl,
            .max_probe = cfg.max_probe,
        },
        .commit_params = .{
            .active_len = 0,
            .frontier_out_cap = bufs.frontier_cap,
            .table_mask = tmask,
            .max_probe = cfg.max_probe,
            .use_active = 0,
        },
        .frontier_in = cur_in,
        .frontier_out = cur_out,
        .cand = wide.cand,
        .cand_slot = wide.cand_slot,
        .active_a = wide.active_a,
        .active_b = wide.active_b,
        .cand_count = wide.cand_count,
        .residual_count = wide.residual_count,
        .out_count = bufs.out_count,
        .generated_count = bufs.gen_count,
        .violation_flag = bufs.viol_flag,
        .violation_out = bufs.viol_out,
        .visited_primary = bufs.vis_primary,
        .visited_slots = bufs.vis_slots,
        .commit_indirect = wide.indirect,
        .wide_batch = wide.wide_batch,
    };
}

fn dispatch_wide_batch(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0);
    assert(flen <= bufs.frontier_cap);
    const st = init_wide_batch_state(bufs, wide, res.distinct, max_pow);
    const wargs = build_wide_batch_args(bufs, wide, cur_in.*, cur_out.*, flen, chk_dl, cfg);
    const crounds = @min(commit_batch_rounds, cfg.max_probe);
    if (MetalBridge.ttla_metal_wide_batch(ctx, &wargs, wide_batch_waves, crounds) != 0) {
        return error.MetalDispatchFailed;
    }
    res.waves += st.waves_done;
    res.depth += st.waves_done;
    res.peak_frontier = @max(res.peak_frontier, st.peak_frontier);
    res.distinct = (@as(u64, st.distinct_hi) << 32) | st.distinct_lo;
    res.generated += (@as(u64, st.gen_latched_hi) << 32) | st.gen_latched_lo;
    if ((st.waves_done & 1) != 0) {
        const tmp = cur_in.*;
        cur_in.* = cur_out.*;
        cur_out.* = tmp;
    }
    if (st.bail_reason != 0) {
        return handle_wide_bail(
            ctx,
            prog,
            bufs,
            wide,
            cur_in,
            cur_out,
            st,
            crounds,
            cfg,
            max_pow,
            res,
        );
    }
    assert(buf_as(*const u32, bufs.viol_flag).* == 0);
    return st.frontier_in_len;
}

fn step_wide_wave(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: *WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    chk_dl: u32,
    cfg: GpuRunConfig,
    max_pow: u6,
    res: *GpuRunResult,
) MetalError!u32 {
    assert(flen > 0);
    assert(flen <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_pow);
    res.depth += 1;
    res.waves += 1;
    res.peak_frontier = @max(res.peak_frontier, flen);
    buf_as(*u64, bufs.gen_count).* = 0;
    const next_len = try dispatch_wide_wave(
        ctx,
        prog,
        bufs,
        wide,
        cur_in,
        cur_out,
        flen,
        chk_dl,
        cfg,
        max_pow,
        res,
    );
    res.distinct += @min(next_len, bufs.frontier_cap);
    const vflag = buf_as(*const u32, bufs.viol_flag).*;
    if (vflag != 0) {
        decode_metal_violation(prog, vflag, buf_as([*]const u8, bufs.viol_out), res);
        return 0;
    }
    const tmp = cur_in.*;
    cur_in.* = cur_out.*;
    cur_out.* = tmp;
    return next_len;
}

pub fn run_metal_waves(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: ?*WideCommitBufs,
    cfg: GpuRunConfig,
    max_pow: u6,
) MetalError!GpuRunResult {
    assert(prog.init_states.len <= bufs.frontier_cap);
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_pow);
    var res: GpuRunResult = .{};
    var flen = seed_init_into_metal(prog, bufs, &res);
    if (res.status != .ok) {
        res.depth = 1;
        return res;
    }
    if (flen == 0 and res.generated > 0) res.depth = 1;

    buf_as(*u32, bufs.viol_flag).* = 0;
    var cur_in = bufs.frontier_a;
    var cur_out = bufs.frontier_b;
    const chk_dl: u32 = @intFromBool(cfg.check_deadlock and prog.check_deadlock);

    while (flen > 0) {
        try maybe_grow_buffers(
            ctx,
            prog,
            bufs,
            wide,
            &cur_in,
            &cur_out,
            flen,
            res.distinct,
            max_pow,
            &res.table_resizes,
        );
        flen = if (wide) |w| blk: {
            const step_fn = if (w.chunk < flen) &step_wide_wave else &dispatch_wide_batch;
            break :blk try step_fn(
                ctx,
                prog,
                bufs,
                w,
                &cur_in,
                &cur_out,
                flen,
                chk_dl,
                cfg,
                max_pow,
                &res,
            );
        } else try dispatch_bfs_batch(
            ctx,
            prog,
            bufs,
            &cur_in,
            &cur_out,
            flen,
            chk_dl,
            cfg,
            max_pow,
            &res,
        );
    }
    res.peak_table_bytes = bufs.visited_bytes(prog);
    return res;
}

fn decode_metal_violation(
    prog: *const GpuProgram,
    flag: u32,
    vout: [*]const u8,
    res: *GpuRunResult,
) void {
    assert(flag != 0);
    const kind = prog.word_kind;
    const wb = word_bytes(kind);
    assert(wb >= 4);
    assert(wb <= 64);
    res.violation_state = load_word_at(kind, vout, 0);
    res.violation_parent = load_word_at(kind, vout, 1);
    var inv_idx: u32 = 0;
    @memcpy(std.mem.asBytes(&inv_idx), vout[2 * wb ..][0..4]);
    switch (flag) {
        1 => {
            res.status = .invariant;
            res.violation = .invariant;
            res.violation_inv_idx = inv_idx;
            if (inv_idx < prog.invariants.len) res.violated_name = prog.invariants[inv_idx].name;
        },
        2 => {
            res.status = .deadlock;
            res.violation = .deadlock;
        },
        6 => {
            res.status = .action_property;
            res.violation = .implied_action;
        },
        else => {
            res.status = .runtime_error;
            res.violation = switch (flag) {
                3 => .table_full,
                4 => .frontier_overflow,
                else => .runtime_bail,
            };
        },
    }
}
