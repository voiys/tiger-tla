//! 0%-Overhead Rerun-on-Failure GPU Trace Reconstruction (`#26` Section 2).
//!
//! Passing Metal runs allocate zero parent memory and execute zero extra instructions.
//! Only after a violation (`invariant`, `deadlock`, or `action_property`) is detected at
//! depth `d`, this module runs a bounded parent-recording Metal rerun for waves `1..d-1`
//! (recording `(state, parent)` pairs), walks backward in `O(d)` from the violating
//! target to an initial state, decodes packed words via `gpu_host_rt.decode_state_word`,
//! identifies exact actions via `eval.ModelEnv.eval_next_one`, and renders a TLC-identical
//! trace supporting action names, locations, `ALIAS`, and `--diff-trace`.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const gpu_host_rt = @import("gpu_host_rt.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const mabi = @import("gpu_metal_abi.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mcache = @import("gpu_metal_cache.zig");
const mseed = @import("gpu_metal_seed.zig");
const mwords = @import("gpu_metal_words.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuRunConfig = gpu_sim.GpuRunConfig;
const GpuRunResult = gpu_sim.GpuRunResult;
const MetalBridge = mabi.MetalBridge;
const MetalBuf = mabi.MetalBuf;
const MetalBuffers = mbufs.MetalBuffers;
const MetalCtx = mabi.MetalCtx;
const MetalError = mabi.MetalError;
const VisitedMode = gpu_ir.VisitedMode;
const WaveArgsC = mabi.WaveArgsC;
const WideCommitBufs = mbufs.WideCommitBufs;
const WordVal = gpu_ir.WordVal;
const buf_as = mbufs.buf_as;
const load_word_at = mwords.load_word_at;
const store_word_at = mwords.store_word_at;
const word_bytes = mwords.word_bytes;

/// Maximum host RAM reserved for wave `(state, parent)` pairs during a trace rerun.
pub const max_trace_pair_bytes: usize = 256 * 1024 * 1024;
const viol_frontier_overflow: u32 = @backingInt(gpu_sim.GpuViolationKind.frontier_overflow);

pub const WavePair = struct {
    state: WordVal,
    parent: WordVal,
};

const TraceWaveBufs = struct {
    frontier_in: *MetalBuf,
    pair_out: *MetalBuf,
    cap: u32,

    fn init(ctx: *MetalCtx, prog: *const GpuProgram, cap: u32) MetalError!TraceWaveBufs {
        assert(cap >= 1024);
        assert(cap <= mbufs.max_metal_frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const fin = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(fin);
        const pout = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 2 * wb);
        errdefer MetalBridge.ttla_metal_buf_free(pout);
        return .{ .frontier_in = fin, .pair_out = pout, .cap = cap };
    }

    fn deinit(self: *TraceWaveBufs) void {
        assert(self.cap >= 1024);
        MetalBridge.ttla_metal_buf_free(self.pair_out);
        MetalBridge.ttla_metal_buf_free(self.frontier_in);
    }

    fn grow(
        self: *TraceWaveBufs,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        in_len: u32,
        out_len: u32,
        new_cap: u32,
    ) MetalError!void {
        assert(new_cap > self.cap);
        assert(new_cap <= mbufs.max_metal_frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const nfin = try MetalBuffers.alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(nfin);
        const npout = try MetalBuffers.alloc_one(ctx, @as(usize, new_cap) * 2 * wb);
        errdefer MetalBridge.ttla_metal_buf_free(npout);
        if (in_len > 0) {
            const n = @as(usize, in_len) * wb;
            @memcpy(buf_as([*]u8, nfin)[0..n], buf_as([*]const u8, self.frontier_in)[0..n]);
        }
        if (out_len > 0) {
            const n = @as(usize, out_len) * 2 * wb;
            @memcpy(buf_as([*]u8, npout)[0..n], buf_as([*]const u8, self.pair_out)[0..n]);
        }
        MetalBridge.ttla_metal_buf_free(self.frontier_in);
        MetalBridge.ttla_metal_buf_free(self.pair_out);
        self.frontier_in = nfin;
        self.pair_out = npout;
        self.cap = new_cap;
    }
};

pub const TracePlan = union(enum) {
    shallow: []WordVal,
    goal: TraceGoal,
    none,
};

pub fn prepare_trace_plan(
    gpa: Allocator,
    gpu_res: *const GpuRunResult,
) Allocator.Error!TracePlan {
    assert(gpu_res.status == .invariant or gpu_res.status == .deadlock or
        gpu_res.status == .action_property);
    const vstate = gpu_res.violation_state orelse return .none;
    if (gpu_res.depth <= 1) {
        if (gpu_res.violation == .deadlock or gpu_res.violation_parent == null) {
            const out = try gpa.alloc(WordVal, 1);
            out[0] = vstate;
            return .{ .shallow = out };
        }
        const out = try gpa.alloc(WordVal, 2);
        out[0] = gpu_res.violation_parent.?;
        out[1] = vstate;
        return .{ .shallow = out };
    }
    const target = if (gpu_res.violation == .deadlock)
        vstate
    else
        gpu_res.violation_parent orelse return .none;
    return .{ .goal = .{
        .target_wave = gpu_res.depth - 1,
        .target_state = target,
        .is_deadlock = gpu_res.violation == .deadlock,
        .vstate = vstate,
    } };
}

pub fn reconstruct_with(
    Err: type,
    comptime rerun_fn: fn (Allocator, *const GpuProgram, GpuRunConfig, TraceGoal) Err!?[]WordVal,
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    gpu_res: *const GpuRunResult,
    avail: bool,
) Err!?[]WordVal {
    const goal = switch (try prepare_trace_plan(gpa, gpu_res)) {
        .shallow => |p| return p,
        .none => return null,
        .goal => |g| g,
    };
    if (!avail) return null;
    return rerun_fn(gpa, prog, cfg, goal);
}

/// Reconstructs a shortest witness path of packed `WordVal`s for a Metal violation.
/// Returns `null` when rerun is unavailable or exceeds the trace pair memory budget.
pub fn reconstruct_witness_words(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    gpu_res: *const GpuRunResult,
) MetalError!?[]WordVal {
    const avail = (comptime mabi.is_supported_platform) and mabi.is_available();
    return reconstruct_with(MetalError, run_parent_rerun, gpa, prog, cfg, gpu_res, avail);
}

fn run_parent_rerun(
    gpa: Allocator,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    goal: TraceGoal,
) MetalError!?[]WordVal {
    assert(goal.target_wave >= 1);
    const hw = mabi.hw_profile();
    const max_p: u32 = mbufs.max_metal_table_pow2;
    const hw_max_4b: u6 = @intCast(@min(hw.max_table_pow2_4b, max_p));
    const hw_max_wide: u6 = @intCast(@min(hw.max_table_pow2_wide, max_p));
    const mode = gpu_ir.select_visited_mode_msl(prog, false, true, hw_max_4b);
    const max_pow: u6 = @min(
        cfg.max_table_pow2,
        if (mbufs.is_single_pass_mode(prog, mode)) hw_max_4b else hw_max_wide,
    );
    const msl_src = try gpu_msl.emit_kernel_trace_mode(gpa, prog, .msl, mode);
    defer gpa.free(msl_src);
    const ctx = mcache.create_metal_ctx(gpa, msl_src, .none, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer MetalBridge.ttla_metal_destroy(ctx);

    var tpow: u6 = @min(max_pow, @max(cfg.initial_table_pow2, 12));
    if (mode == .quotient_u32) tpow = @max(tpow, gpu_ir.quotient_min_pow2(prog.total_bits));
    const init_cap: u32 = @intCast(@max(prog.init_states.len * 2, 4096));
    var fcap: u32 = @min(
        mbufs.max_metal_frontier_cap,
        @max(init_cap, mbufs.initial_metal_frontier_cap),
    );
    var attempt: u8 = 0;
    while (attempt < 4) : (attempt += 1) {
        const res = try try_trace_attempt(gpa, ctx, prog, cfg, mode, tpow, max_pow, fcap, goal);
        switch (res) {
            .found => |path| return path,
            .retry_table => if (tpow < max_pow) {
                tpow = @min(max_pow, tpow + 2);
                continue;
            } else return null,
            .retry_frontier => if (fcap < mbufs.max_metal_frontier_cap) {
                fcap = @min(mbufs.max_metal_frontier_cap, fcap * 4);
                continue;
            } else return null,
            .give_up => return null,
        }
    }
    return null;
}

pub const TraceGoal = struct {
    target_wave: u32,
    target_state: WordVal,
    is_deadlock: bool,
    vstate: WordVal,
};

pub const TraceAttemptRes = union(enum) {
    found: []WordVal,
    retry_table,
    retry_frontier,
    give_up,
};

fn try_trace_attempt(
    gpa: Allocator,
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    cfg: GpuRunConfig,
    mode: VisitedMode,
    tpow: u6,
    max_pow: u6,
    fcap: u32,
    goal: TraceGoal,
) MetalError!TraceAttemptRes {
    assert(goal.target_wave >= 1);
    var bufs = try MetalBuffers.init(ctx, prog, mode, tpow, fcap);
    defer bufs.deinit();
    var tw = try TraceWaveBufs.init(ctx, prog, fcap);
    defer tw.deinit();
    const is_wide = !mbufs.is_single_pass_mode(prog, mode);
    var wide_opt: ?WideCommitBufs = if (is_wide)
        try WideCommitBufs.init_stride(ctx, prog, fcap, 2)
    else
        null;
    defer if (wide_opt) |*w| w.deinit();

    var seed_res: GpuRunResult = .{};
    var flen = mseed.seed_init_into_metal(prog, &bufs, &seed_res);
    if (seed_res.status != .ok or flen == 0) return .give_up;
    const wb = word_bytes(prog.word_kind);
    @memcpy(
        buf_as([*]u8, tw.frontier_in)[0 .. @as(usize, flen) * wb],
        buf_as([*]const u8, bufs.frontier_a)[0 .. @as(usize, flen) * wb],
    );

    const wave_pairs = try gpa.alloc([]WavePair, goal.target_wave);
    @memset(wave_pairs, &.{});
    defer {
        for (wave_pairs) |sl| if (sl.len > 0) gpa.free(sl);
        gpa.free(wave_pairs);
    }

    var distinct = seed_res.distinct;
    var pair_bytes_used: usize = 0;
    const vflag = buf_as(*u32, bufs.viol_flag);
    for (0..goal.target_wave) |wi| {
        if (bufs.mode != .dense_bitmap) {
            const lnum = mbufs.table_load_num(bufs.mode, bufs.table_pow2);
            const est = distinct + @as(u64, flen) * 2;
            _ = try bufs.grow_for_load(ctx, prog, distinct, est, lnum, max_pow);
        }
        if (flen >= tw.cap / 16 and tw.cap < mbufs.max_metal_frontier_cap) {
            try tw.grow(ctx, prog, flen, 0, @min(mbufs.max_metal_frontier_cap, tw.cap * 4));
        }
        vflag.* = 0;
        const next_len = if (wide_opt) |*w|
            try dispatch_trace_wide(ctx, prog, &bufs, &tw, w, flen, distinct, max_pow, cfg)
        else
            try dispatch_trace_single(ctx, prog, &bufs, &tw, flen, cfg);
        if (vflag.* == @backingInt(gpu_sim.GpuViolationKind.table_full)) return .retry_table;
        if (vflag.* == viol_frontier_overflow or next_len > tw.cap) return .retry_frontier;
        if (vflag.* != 0 or next_len == 0) return .give_up;
        const p = try copy_wave_pairs(gpa, prog.word_kind, &tw, next_len, &pair_bytes_used);
        wave_pairs[wi] = p orelse return .give_up;
        distinct += next_len;
        flen = next_len;
    }
    const path = (try walk_backward(gpa, prog.word_kind, wave_pairs, goal)) orelse return .give_up;
    return .{ .found = path };
}

fn copy_wave_pairs(
    gpa: Allocator,
    kind: gpu_ir.WordKind,
    tw: *const TraceWaveBufs,
    next_len: u32,
    pair_bytes_used: *usize,
) Allocator.Error!?[]WavePair {
    assert(next_len > 0);
    assert(next_len <= tw.cap);
    const need_bytes = @as(usize, next_len) * @sizeOf(WavePair);
    if (pair_bytes_used.* + need_bytes > max_trace_pair_bytes) return null;
    pair_bytes_used.* += need_bytes;
    const pairs = try gpa.alloc(WavePair, next_len);
    const pout = buf_as([*]const u8, tw.pair_out);
    const fin = buf_as([*]u8, tw.frontier_in);
    for (0..next_len) |i| {
        const st = load_word_at(kind, pout, i * 2);
        const par = load_word_at(kind, pout, i * 2 + 1);
        pairs[i] = .{ .state = st, .parent = par };
        store_word_at(kind, fin, i, st);
    }
    return pairs;
}

fn dispatch_trace_single(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    tw: *TraceWaveBufs,
    flen: u32,
    cfg: GpuRunConfig,
) MetalError!u32 {
    assert(flen > 0);
    assert(flen <= tw.cap);
    _ = prog;
    buf_as(*u32, bufs.out_count).* = 0;
    buf_as(*u64, bufs.gen_count).* = 0;
    const args: WaveArgsC = .{
        .params = .{
            .frontier_in_len = flen,
            .frontier_out_cap = tw.cap,
            .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
            .check_deadlock = 0,
            .max_probe = cfg.max_probe,
        },
        .frontier_in = tw.frontier_in,
        .frontier_out = tw.pair_out,
        .out_count = bufs.out_count,
        .generated_count = bufs.gen_count,
        .violation_flag = bufs.viol_flag,
        .violation_out = bufs.viol_out,
        .visited_primary = bufs.vis_primary,
        .visited_slots = bufs.vis_slots,
    };
    if (MetalBridge.ttla_metal_dispatch_wave(ctx, &args) != 0) return error.MetalDispatchFailed;
    return buf_as(*const u32, bufs.out_count).*;
}

fn dispatch_trace_wide(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    tw: *TraceWaveBufs,
    w: *WideCommitBufs,
    flen: u32,
    distinct: u64,
    max_pow: u6,
    cfg: GpuRunConfig,
) MetalError!u32 {
    assert(flen > 0);
    assert(flen <= tw.cap);
    const vflag = buf_as(*u32, bufs.viol_flag);
    const wb = word_bytes(prog.word_kind);
    var out_total: u32 = 0;
    var start: u32 = 0;
    while (start < flen) {
        const len = @min(w.chunk, flen - start);
        buf_as(*u64, bufs.gen_count).* = 0;
        buf_as(*u32, w.cand_count).* = 0;
        var args: WaveArgsC = .{
            .params = .{
                .frontier_in_len = len,
                .frontier_out_cap = w.cap,
                .table_mask = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1,
                .check_deadlock = 0,
                .max_probe = cfg.max_probe,
            },
            .frontier_in = tw.frontier_in,
            .frontier_out = w.cand,
            .out_count = w.cand_count,
            .generated_count = bufs.gen_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
            .frontier_in_offset = @as(u64, start) * wb,
        };
        if (MetalBridge.ttla_metal_dispatch_wave(ctx, &args) != 0) return error.MetalDispatchFailed;
        const clen = buf_as(*const u32, w.cand_count).*;
        if (vflag.* == viol_frontier_overflow and clen > w.cap) {
            if (w.cap < mbufs.max_metal_frontier_cap) {
                vflag.* = 0;
                try w.grow(ctx, prog, @min(mbufs.max_metal_frontier_cap, @max(w.cap * 2, clen)));
                continue;
            }
            if (len > 1) {
                vflag.* = 0;
                w.chunk = len / 2;
                continue;
            }
        }
        if (vflag.* != 0) return out_total;
        if (clen > 0) {
            const occ = distinct + out_total;
            _ = try bufs.grow_for_load(ctx, prog, occ, occ + clen, 6, max_pow);
            if (@as(u64, out_total) + clen > tw.cap and tw.cap < mbufs.max_metal_frontier_cap) {
                const ncap = @min(mbufs.max_metal_frontier_cap, @max(tw.cap * 2, out_total + clen));
                try tw.grow(ctx, prog, flen, out_total, ncap);
            }
            buf_as(*u32, bufs.out_count).* = out_total;
            try run_trace_commit_rounds(ctx, bufs, tw, w, clen, cfg);
            out_total = buf_as(*const u32, bufs.out_count).*;
            if (vflag.* != 0) return out_total;
        }
        start += len;
    }
    return out_total;
}

fn run_trace_commit_rounds(
    ctx: *MetalCtx,
    bufs: *MetalBuffers,
    tw: *TraceWaveBufs,
    w: *WideCommitBufs,
    cand_len: u32,
    cfg: GpuRunConfig,
) MetalError!void {
    const vflag = buf_as(*u32, bufs.viol_flag);
    const ind = buf_as(*const mabi.CommitIndirectStateC, w.indirect);
    const tmask: u32 = (@as(u32, 1) << @intCast(bufs.table_pow2)) - 1;
    var active_len: u32 = cand_len;
    var use_active: u32 = 0;
    var act_in = w.active_a;
    var act_out = w.active_b;
    var round: u32 = 0;
    while (active_len > 0 and round < cfg.max_probe) {
        const batch = @min(mbufs.commit_batch_rounds, cfg.max_probe - round);
        const cargs: mabi.CommitArgsC = .{
            .params = .{
                .active_len = active_len,
                .frontier_out_cap = tw.cap,
                .table_mask = tmask,
                .max_probe = cfg.max_probe,
                .use_active = use_active,
            },
            .cand = w.cand,
            .cand_slot = w.cand_slot,
            .active_in = act_in,
            .active_out = act_out,
            .residual_count = w.residual_count,
            .frontier_out = tw.pair_out,
            .out_count = bufs.out_count,
            .violation_flag = bufs.viol_flag,
            .violation_out = bufs.viol_out,
            .visited_primary = bufs.vis_primary,
            .visited_slots = bufs.vis_slots,
        };
        if (MetalBridge.ttla_metal_commit_batch(ctx, &cargs, w.indirect, batch) != 0) {
            return error.MetalDispatchFailed;
        }
        if (vflag.* != 0) break;
        round += ind.rounds_done;
        active_len = ind.active_len;
        if (active_len > 0) {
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

pub fn walk_backward(
    gpa: Allocator,
    kind: gpu_ir.WordKind,
    wave_pairs: []const []WavePair,
    goal: TraceGoal,
) Allocator.Error!?[]WordVal {
    const target_wave = wave_pairs.len;
    assert(target_wave >= 1);
    const total_len: usize = target_wave + (if (goal.is_deadlock) @as(usize, 1) else 2);
    const path = try gpa.alloc(WordVal, total_len);
    errdefer gpa.free(path);
    var cur = goal.target_state;
    var w: usize = target_wave;
    while (w > 0) {
        w -= 1;
        var found: ?WordVal = null;
        for (wave_pairs[w]) |pair| {
            if (gpu_ir.word_eql(kind, pair.state, cur)) {
                found = pair.parent;
                break;
            }
        }
        const parent = found orelse {
            gpa.free(path);
            return null;
        };
        path[w + 1] = cur;
        cur = parent;
    }
    path[0] = cur;
    if (!goal.is_deadlock) path[target_wave + 1] = goal.vstate;
    return path;
}

/// Decodes `witness_words` through `prog.host_doms`, recovers exact action names via
/// `env.eval_next_one`, and renders TLC-identical trace output (`State 1..N`, action names,
/// `ALIAS`, `--diff-trace`) without running a CPU BFS. Returns `null` if decoding declines.
pub fn format_gpu_trace_result(
    gpa: Allocator,
    env: *eval.ModelEnv,
    prog: *const GpuProgram,
    opts: types.CheckOptions,
    gpu_res: GpuRunResult,
    witness_words: []const WordVal,
) Allocator.Error!?types.CheckResult {
    assert(witness_words.len >= 1);
    assert(env.frozen);
    const n: usize = env.var_count();
    if (n == 0 or n != prog.vars.len or prog.host_doms.len == 0) return null;

    const rows = try gpa.alloc(value.ValueId, witness_words.len * n);
    defer gpa.free(rows);
    for (witness_words, 0..) |w, i| {
        if (!try gpu_host_rt.decode_state_word(gpa, &env.pool, prog, w, rows[i * n ..][0..n])) {
            return null;
        }
    }

    const acts = try gpa.alloc(i32, witness_words.len);
    defer gpa.free(acts);
    acts[0] = -1;
    for (1..witness_words.len) |i| {
        const cur = rows[(i - 1) * n ..][0..n];
        const target = rows[i * n ..][0..n];
        acts[i] = (try match_step_action(env, cur, target)) orelse return null;
    }

    const trace_str = try render_tlc_trace(gpa, env, rows, acts, n, opts.diff_trace);
    errdefer gpa.free(trace_str);
    var res = try gpu_res.to_check_result(gpa);
    res.depth = @intCast(witness_words.len);
    if (gpu_res.status == .invariant and witness_words.len > 1 and res.distinct < res.generated) {
        res.distinct += 1;
    }
    res.trace_text = trace_str;
    return res;
}

fn match_step_action(
    env: *eval.ModelEnv,
    cur: []const value.ValueId,
    target: []const value.ValueId,
) Allocator.Error!?i32 {
    const n = cur.len;
    assert(n == env.var_count());
    assert(target.len == n);
    var succ_rows: std.ArrayList(value.ValueId) = .empty;
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_rows.deinit(env.gpa);
    defer succ_acts.deinit(env.gpa);
    for (0..env.actions.items.len) |ai| {
        succ_rows.clearRetainingCapacity();
        succ_acts.clearRetainingCapacity();
        env.eval_next_one(@intCast(ai), cur, &succ_rows, &succ_acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                env.reset_scratch();
                continue;
            },
        };
        const cnt = @divExact(succ_rows.items.len, n);
        for (0..cnt) |ri| {
            const cand = succ_rows.items[ri * n ..][0..n];
            if (try rows_equal(&env.pool, cand, target)) {
                env.reset_scratch();
                return @intCast(ai);
            }
        }
        env.reset_scratch();
    }
    return null;
}

fn rows_equal(
    pool: *value.ValuePool,
    a: []const value.ValueId,
    b: []const value.ValueId,
) Allocator.Error!bool {
    assert(a.len == b.len);
    for (a, b) |av, bv| {
        if (av == bv) continue;
        const eq = pool.value_eq(av, bv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!eq) return false;
    }
    return true;
}

fn render_tlc_trace(
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const value.ValueId,
    acts: []const i32,
    n: usize,
    diff_trace: bool,
) Allocator.Error![]const u8 {
    assert(rows.len == acts.len * n);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (acts, 0..) |act, i| {
        if (i > 0) try out.append(gpa, '\n');
        try out.print(gpa, "State {d}: ", .{i + 1});
        if (act < 0) {
            try out.appendSlice(gpa, "<Initial predicate>\n");
        } else {
            const a = env.actions.items[@intCast(act)];
            try out.print(gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
            try append_loc_text(gpa, env, a.node, &out);
            try out.appendSlice(gpa, ">\n");
        }
        const cur = rows[i * n ..][0..n];
        const nxt: ?[]const value.ValueId = if (i + 1 < acts.len)
            rows[(i + 1) * n ..][0..n]
        else
            null;
        const prev: ?[]const value.ValueId = if (diff_trace and i > 0)
            rows[(i - 1) * n ..][0..n]
        else
            null;
        if (env.alias) |al| {
            if (try append_alias_text(gpa, env, al, cur, nxt, &out)) continue;
        }
        if (prev) |pr| {
            try append_diff_vars(gpa, env, cur, pr, &out);
        } else {
            for (env.vars.items, 0..) |v, k| {
                try append_var_line(gpa, env, v, cur[k], n > 1, &out);
            }
        }
    }
    return out.toOwnedSlice(gpa);
}

fn append_loc_text(
    gpa: Allocator,
    env: *eval.ModelEnv,
    node: u32,
    out: *std.ArrayList(u8),
) Allocator.Error!void {
    if (node >= env.store.locs.items.len) return;
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(env.gpa);
    env.loc_text(node, &tmp) catch return error.OutOfMemory;
    try out.appendSlice(gpa, tmp.items);
}

fn append_val_text(
    gpa: Allocator,
    env: *eval.ModelEnv,
    id: value.ValueId,
    out: *std.ArrayList(u8),
) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(env.gpa);
    env.pool.format_value(id, &tmp) catch return error.OutOfMemory;
    try out.appendSlice(gpa, tmp.items);
}

fn append_var_line(
    gpa: Allocator,
    env: *eval.ModelEnv,
    v: @import("intern.zig").StrId,
    val: value.ValueId,
    conj: bool,
    out: *std.ArrayList(u8),
) Allocator.Error!void {
    if (conj) try out.appendSlice(gpa, "/\\ ");
    try out.print(gpa, "{s} = ", .{env.name_text(v)});
    try append_val_text(gpa, env, val, out);
    try out.append(gpa, '\n');
}

fn append_diff_vars(
    gpa: Allocator,
    env: *eval.ModelEnv,
    cur: []const value.ValueId,
    prev: []const value.ValueId,
    out: *std.ArrayList(u8),
) Allocator.Error!void {
    var changed: usize = 0;
    for (cur, prev) |cv, pv| {
        if (cv != pv and !(env.pool.value_eq(cv, pv) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false)) changed += 1;
    }
    if (changed == 0) {
        try out.appendSlice(gpa, "(unchanged)\n");
        return;
    }
    for (env.vars.items, 0..) |v, k| {
        if (cur[k] == prev[k] or (env.pool.value_eq(cur[k], prev[k]) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false)) continue;
        try append_var_line(gpa, env, v, cur[k], changed > 1, out);
    }
}

fn append_alias_text(
    gpa: Allocator,
    env: *eval.ModelEnv,
    al: eval.Pred,
    cur: []const value.ValueId,
    nxt: ?[]const value.ValueId,
    out: *std.ArrayList(u8),
) Allocator.Error!bool {
    const rec = env.eval_value(al, cur, nxt orelse cur) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    const p = &env.pool;
    if (p.tag(rec) != .record) return false;
    const flen = p.fcn_len(rec);
    for (0..flen) |k| {
        if (flen > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(p.kid(rec, @intCast(k)))});
        try append_val_text(gpa, env, p.fcn_val_at(rec, @intCast(k)), out);
        try out.append(gpa, '\n');
    }
    return true;
}

fn expect_trace_rerun(
    tla: []const u8,
    cfg_src: []const u8,
    want_kind: ?gpu_ir.WordKind,
    want_status: types.CheckStatus,
    want_len: usize,
    init_pow2: u6,
    max_pow2: u6,
    want_substrs: []const []const u8,
    check_diff: bool,
) !void {
    assert(want_len >= 1);
    assert(want_substrs.len >= 1);
    const testing = std.testing;
    const gpa = testing.allocator;
    const mrun = @import("gpu_metal_run.zig");
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, tla, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    if (want_kind) |wk| try testing.expectEqual(wk, prog.word_kind);
    const cfg: GpuRunConfig = .{ .initial_table_pow2 = init_pow2, .max_table_pow2 = max_pow2 };
    const gpu_res = try mrun.run_metal_archive(gpa, &prog, cfg, .none, null);
    try testing.expectEqual(want_status, gpu_res.status);
    const words = (try reconstruct_witness_words(gpa, &prog, cfg, &gpu_res)).?;
    defer gpa.free(words);
    try testing.expectEqual(want_len, words.len);
    var res = (try format_gpu_trace_result(gpa, &loaded.env, &prog, .{}, gpu_res, words)).?;
    defer res.deinit(gpa);
    const tr = res.trace_text.?;
    for (want_substrs) |sub| try testing.expect(std.mem.indexOf(u8, tr, sub) != null);
    if (check_diff) {
        var diff_res = (try format_gpu_trace_result(
            gpa,
            &loaded.env,
            &prog,
            .{ .diff_trace = true },
            gpu_res,
            words,
        )).?;
        defer diff_res.deinit(gpa);
        try testing.expect(std.mem.indexOf(u8, diff_res.trace_text.?, want_substrs[1]) != null);
    }
}

test "gpu_metal_trace: 0%-overhead rerun covers DieHard, Deadlock, quotient, and wide" {
    if (comptime !mabi.is_supported_platform) return error.SkipZigTest;
    if (!mabi.is_available()) return error.SkipZigTest;
    const diehard_tla =
        \\---- MODULE DieHardTrace ----
        \\EXTENDS Naturals
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillBig == big' = 5 /\ small' = small
        \\EmptySmall == small' = 0 /\ big' = big
        \\BigToSmall ==
        \\    IF small + big <= 3
        \\    THEN /\ small' = small + big /\ big' = 0
        \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
        \\Next == FillBig \/ EmptySmall \/ BigToSmall
        \\NotSolved == big /= 4
        \\====
    ;
    try expect_trace_rerun(
        diehard_tla,
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n",
        null,
        .invariant,
        7,
        8,
        20,
        &.{ "State 1: <Initial predicate>", "State 7:", "big = 4", "FillBig" },
        true,
    );

    const dead_tla =
        \\---- MODULE DeadTrace ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Step == x < 3 /\ x' = x + 1
        \\Next == Step
        \\====
    ;
    try expect_trace_rerun(
        dead_tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
        null,
        .deadlock,
        4,
        8,
        20,
        &.{ "State 1: <Initial predicate>", "State 4: <Step", "x = 3" },
        false,
    );

    const quot_tla =
        \\---- MODULE QuotViol ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\TypeOK == a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023 /\ d \in 0..1023
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\Inc == a < 5 /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>
        \\Next == Inc
        \\Inv == a < 4
        \\MyAlias == [sum |-> a + b]
        \\====
    ;
    const quot_cfg =
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nALIAS MyAlias\nCHECK_DEADLOCK FALSE\n";
    try expect_trace_rerun(
        quot_tla,
        quot_cfg,
        .w64,
        .invariant,
        5,
        16,
        24,
        &.{ "State 5: <Inc", "sum = 4" },
        false,
    );

    const wide_tla =
        \\---- MODULE WideViol ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d, e, f, g
        \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023 /\ d \in 0..1023
        \\          /\ e \in 0..1023 /\ f \in 0..1023 /\ g \in 0..1023
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0 /\ f = 0 /\ g = 0
        \\Step == a < 4 /\ a' = a + 1 /\ b' = b + 2 /\ UNCHANGED <<c, d, e, f, g>>
        \\Next == Step
        \\Inv == a < 3
        \\====
    ;
    try expect_trace_rerun(
        wide_tla,
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n",
        .w128,
        .invariant,
        4,
        8,
        20,
        &.{ "State 4: <Step", "b = 6" },
        false,
    );
}
