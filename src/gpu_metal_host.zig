//! Pure-Zig Metal Compute Host Bridge (replaces `src/metal_host.m`).
//!
//! Uses `gpu_metal_objc.zig` (`dlopen`) so Metal/Foundation/ObjC are loaded lazily only
//! when `--gpu` runs on macOS. Implements shared buffer management, direct/indirect BFS
//! wave dispatches, batched wide commit rounds, blit fill, and parallel GPU rehash.

const std = @import("std");
const assert = std.debug.assert;
const mabi = @import("gpu_metal_abi.zig");
const objc = @import("gpu_metal_objc.zig");
const pipe = @import("gpu_metal_host_pipe.zig");

const Id = objc.Id;
const MTLSize = objc.MTLSize;
const NSRange = objc.NSRange;
const Runtime = objc.Runtime;
const MetalCtxImpl = pipe.MetalCtxImpl;
const MetalBufImpl = pipe.MetalBufImpl;

fn as_ctx(raw: *mabi.MetalCtx) *MetalCtxImpl {
    const c: *MetalCtxImpl = @ptrCast(@alignCast(raw));
    assert(c.max_threads_per_tg > 0);
    assert(c.max_threads_per_tg <= 256);
    return c;
}

fn as_ctx_const(raw: *const mabi.MetalCtx) *const MetalCtxImpl {
    const c: *const MetalCtxImpl = @ptrCast(@alignCast(raw));
    assert(c.max_threads_per_tg > 0);
    assert(c.max_threads_per_tg <= 256);
    return c;
}

fn as_buf(raw: *mabi.MetalBuf) *MetalBufImpl {
    const b: *MetalBufImpl = @ptrCast(@alignCast(raw));
    assert(b.length > 0);
    return b;
}

fn cmd_gpu_ns(rt: *const Runtime, cmd: Id) u64 {
    const gs = rt.msg(f64, cmd, rt.sel.gpu_start_time, .{});
    const ge = rt.msg(f64, cmd, rt.sel.gpu_end_time, .{});
    if (ge > gs and gs > 0.0) return @intFromFloat((ge - gs) * 1.0e9);
    return 0;
}

fn log_cmd_error(rt: *const Runtime, op: []const u8, cmd: Id) void {
    assert(op.len > 0);
    const status = rt.msg(usize, cmd, rt.sel.status, .{});
    var buf: [256]u8 = @splat(0);
    rt.copy_err_msg(&buf, buf.len, rt.msg(?Id, cmd, rt.sel.@"error", .{}), "unknown Metal error");
    const len = std.mem.indexOfScalar(u8, &buf, 0) orelse buf.len;
    assert(len <= buf.len);
    std.debug.print("ttla-metal: {s} failed (status={d}): {s}\n", .{ op, status, buf[0..len] });
}

fn clamp_tg(ctx: *const MetalCtxImpl, requested: u32) u32 {
    assert(ctx.max_threads_per_tg > 0);
    assert(ctx.max_threads_per_tg <= 256);
    var tg: u32 = if (requested != 0) requested else ctx.max_threads_per_tg;
    if (tg > ctx.max_threads_per_tg) tg = ctx.max_threads_per_tg;
    if (tg > 256) tg = 256;
    return if (tg != 0) tg else 1;
}

fn commit_and_wait(rt: *const Runtime, op: []const u8, cmd: Id) bool {
    assert(op.len > 0);
    rt.msg(void, cmd, rt.sel.commit, .{});
    rt.msg(void, cmd, rt.sel.wait_until_completed, .{});
    const st = rt.msg(usize, cmd, rt.sel.status, .{});
    if (st != objc.cmd_status_completed) {
        log_cmd_error(rt, op, cmd);
        return false;
    }
    assert(st == objc.cmd_status_completed);
    return true;
}

fn set_buf(rt: *const Runtime, enc: Id, buf: *mabi.MetalBuf, off: usize, idx: usize) void {
    assert(idx < 31);
    const b = as_buf(buf);
    assert(off <= b.length);
    rt.msg(void, enc, rt.sel.set_buffer_offset_idx, .{ b.buffer, off, idx });
}

fn set_bytes(rt: *const Runtime, enc: Id, ptr: *const anyopaque, len: usize, idx: usize) void {
    assert(len > 0);
    assert(idx < 31);
    rt.msg(void, enc, rt.sel.set_bytes_at_idx, .{ ptr, len, idx });
}

fn barrier(rt: *const Runtime, enc: Id) void {
    rt.msg(void, enc, rt.sel.memory_barrier, .{objc.barrier_scope_buffers});
}

fn dispatch_ind(rt: *const Runtime, enc: Id, pso: Id, ind_buf: Id, tg_sz: MTLSize) void {
    assert(tg_sz.width > 0);
    assert(tg_sz.width <= 256);
    rt.msg(void, enc, rt.sel.set_compute_pso, .{pso});
    rt.msg(void, enc, rt.sel.dispatch_indirect, .{ ind_buf, @as(usize, 0), tg_sz });
}

fn dispatch_one(rt: *const Runtime, enc: Id, pso: Id) void {
    const one: MTLSize = .{ .width = 1, .height = 1, .depth = 1 };
    rt.msg(void, enc, rt.sel.set_compute_pso, .{pso});
    rt.msg(void, enc, rt.sel.dispatch_threads, .{ one, one });
}

pub fn ttla_metal_is_available() c_int {
    return if (pipe.check_available()) 1 else 0;
}

pub fn ttla_metal_device_name(buf: [*]u8, cap: usize) c_int {
    if (cap == 0) return pipe.err_invalid;
    const rt = objc.runtime() orelse {
        buf[0] = 0;
        return pipe.err_no_device;
    };
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const dev = pipe.get_default_device(rt) orelse {
        buf[0] = 0;
        return pipe.err_no_device;
    };
    const ns = rt.msg(?Id, dev, rt.sel.name, .{});
    const name: []const u8 = if (ns) |s| rt.nsstring_utf8(s) orelse "unknown" else "unknown";
    const n = @min(name.len, cap - 1);
    @memcpy(buf[0..n], name[0..n]);
    buf[n] = 0;
    assert(buf[n] == 0);
    assert(n < cap);
    return pipe.ok;
}

fn detect_apple_family(rt: *const Runtime, dev: Id) u32 {
    const fams = [_]struct { f: isize, id: u32 }{
        .{ .f = objc.gpu_family_apple10, .id = 10 },
        .{ .f = objc.gpu_family_apple9, .id = 9 },
        .{ .f = objc.gpu_family_apple8, .id = 8 },
        .{ .f = objc.gpu_family_apple7, .id = 7 },
    };
    for (fams) |e| {
        if (rt.msg(u8, dev, rt.sel.supports_family, .{e.f}) != 0) return e.id;
    }
    return 0;
}

pub fn ttla_metal_hw_profile(out: *mabi.HwProfileC) c_int {
    out.* = .{};
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const dev = pipe.get_default_device(rt) orelse return pipe.err_no_device;
    const ws = rt.msg(u64, dev, rt.sel.recommended_working_set, .{});
    const mbl: u64 = rt.msg(usize, dev, rt.sel.max_buffer_length, .{});
    out.apple_family = detect_apple_family(rt, dev);
    out.has_unified_memory = @intFromBool(rt.msg(u8, dev, rt.sel.has_unified_memory, .{}) != 0);
    out.recommended_working_set = ws;
    out.max_buffer_length = mbl;
    var p4: u32 = 27;
    if (ws >= (@as(u64, 24) << 30) and mbl >= (@as(u64, 1) << 30)) p4 = 28;
    if (ws >= (@as(u64, 96) << 30) and mbl >= (@as(u64, 2) << 30)) p4 = 29;
    var pw: u32 = 27;
    if (ws >= (@as(u64, 96) << 30) and mbl >= (@as(u64, 4) << 30)) pw = 28;
    out.max_table_pow2_4b = p4;
    out.max_table_pow2_wide = pw;
    assert(out.max_table_pow2_4b >= 27);
    assert(out.max_table_pow2_4b <= 29);
    return pipe.ok;
}

pub fn ttla_metal_get_profile(ctx: *const mabi.MetalCtx, out: *mabi.MetalProfileC) void {
    const c = as_ctx_const(ctx);
    assert(c.max_threads_per_tg > 0);
    out.* = c.profile;
    assert(out.compile_ns == c.profile.compile_ns);
}

pub fn ttla_metal_reset_profile(ctx: *mabi.MetalCtx) void {
    const c = as_ctx(ctx);
    assert(c.max_threads_per_tg > 0);
    const compile_ns = c.profile.compile_ns;
    c.profile = .{ .compile_ns = compile_ns };
    assert(c.profile.bfs_calls == 0);
}

pub const ttla_metal_create = pipe.create_ctx;
pub const ttla_metal_destroy = pipe.destroy_ctx;

pub fn ttla_metal_cache_status(ctx: *const mabi.MetalCtx) c_int {
    const c = as_ctx_const(ctx);
    assert(c.cache_status >= 0);
    assert(c.cache_status <= 4);
    return c.cache_status;
}

pub fn ttla_metal_alloc_shared(
    ctx_raw: *mabi.MetalCtx,
    byte_len: usize,
    out_buf: *?*mabi.MetalBuf,
) c_int {
    out_buf.* = null;
    if (byte_len == 0) return pipe.err_invalid;
    const ctx = as_ctx(ctx_raw);
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const mb = rt.msg(
        ?Id,
        ctx.device,
        rt.sel.new_buffer_with_len,
        .{ byte_len, objc.res_storage_shared },
    ) orelse return pipe.err_alloc;
    const contents = rt.msg(?*anyopaque, mb, rt.sel.contents, .{}) orelse {
        rt.release(mb);
        return pipe.err_alloc;
    };
    const b = ctx.gpa.create(MetalBufImpl) catch {
        rt.release(mb);
        return pipe.err_alloc;
    };
    var rs_kept: ?Id = null;
    if (ctx.residency_set) |rs| {
        if (byte_len >= (@as(usize, 1) << 20)) {
            rt.msg(void, rs, rt.sel.add_allocation, .{mb});
            rt.msg(void, rs, rt.sel.commit, .{});
            rs_kept = rt.retain(rs);
        }
    }
    b.* = .{
        .gpa = ctx.gpa,
        .buffer = mb,
        .residency_set = rs_kept,
        .contents = contents,
        .length = byte_len,
    };
    out_buf.* = @ptrCast(b);
    assert(out_buf.* != null);
    assert(b.length == byte_len);
    return pipe.ok;
}

pub fn ttla_metal_buf_contents(buf: *mabi.MetalBuf) ?*anyopaque {
    const b = as_buf(buf);
    assert(b.length > 0);
    return b.contents;
}

pub fn ttla_metal_buf_free(buf: *mabi.MetalBuf) void {
    const b = as_buf(buf);
    assert(b.length > 0);
    const gpa = b.gpa;
    const rt = objc.runtime() orelse {
        gpa.destroy(b);
        return;
    };
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    if (b.residency_set) |rs| {
        rt.msg(void, rs, rt.sel.remove_allocation, .{b.buffer});
        rt.msg(void, rs, rt.sel.commit, .{});
        rt.release(rs);
    }
    rt.release(b.buffer);
    gpa.destroy(b);
}

fn bind_bfs_tail(
    rt: *const Runtime,
    enc: Id,
    out_count: *mabi.MetalBuf,
    gen_count: *mabi.MetalBuf,
    viol_flag: *mabi.MetalBuf,
    viol_out: *mabi.MetalBuf,
    vis_primary: *mabi.MetalBuf,
    vis_slots: *mabi.MetalBuf,
) void {
    set_buf(rt, enc, out_count, 0, 3);
    set_buf(rt, enc, gen_count, 0, 4);
    set_buf(rt, enc, viol_flag, 0, 5);
    set_buf(rt, enc, viol_out, 0, 6);
    set_buf(rt, enc, vis_primary, 0, 7);
    set_buf(rt, enc, vis_slots, 0, 8);
}

pub fn ttla_metal_dispatch_wave(ctx_raw: *mabi.MetalCtx, args: *const mabi.WaveArgsC) c_int {
    const ctx = as_ctx(ctx_raw);
    const pso = ctx.pipeline orelse ctx.bfs_indirect_pipeline orelse return pipe.err_invalid;
    const use_ind = ctx.pipeline == null;
    if (args.params.frontier_in_len == 0) return pipe.ok;
    if (args.frontier_in_offset >= as_buf(args.frontier_in).length) return pipe.err_invalid;
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const cmd = rt.msg(?Id, ctx.queue, rt.sel.command_buffer, .{}) orelse return pipe.err_dispatch;
    const enc = rt.msg(?Id, cmd, rt.sel.compute_encoder, .{}) orelse return pipe.err_dispatch;
    rt.msg(void, enc, rt.sel.set_compute_pso, .{pso});
    set_bytes(rt, enc, &args.params, @sizeOf(@TypeOf(args.params)), 0);
    set_buf(rt, enc, args.frontier_in, @intCast(args.frontier_in_offset), 1);
    set_buf(rt, enc, args.frontier_out, 0, 2);
    bind_bfs_tail(
        rt,
        enc,
        args.out_count,
        args.generated_count,
        args.violation_flag,
        args.violation_out,
        args.visited_primary,
        args.visited_slots,
    );
    var mini_ind: mabi.BfsIndirectStateC = undefined;
    if (use_ind) {
        mini_ind = std.mem.zeroes(mabi.BfsIndirectStateC);
        mini_ind.frontier_in_len = args.params.frontier_in_len;
        set_bytes(rt, enc, &mini_ind, @sizeOf(mabi.BfsIndirectStateC), 9);
    }
    const tg = clamp_tg(ctx, args.threadgroup_size);
    const n: u64 = args.params.frontier_in_len;
    const grid: usize = @intCast(((n + tg - 1) / tg) * tg);
    const gsz: MTLSize = .{ .width = grid, .height = 1, .depth = 1 };
    const tsz: MTLSize = .{ .width = tg, .height = 1, .depth = 1 };
    rt.msg(void, enc, rt.sel.dispatch_threads, .{ gsz, tsz });
    rt.msg(void, enc, rt.sel.end_encoding, .{});
    if (!commit_and_wait(rt, "dispatch_wave", cmd)) return pipe.err_dispatch;
    ctx.profile.bfs_gpu_ns += cmd_gpu_ns(rt, cmd);
    ctx.profile.bfs_calls += 1;
    assert(ctx.profile.bfs_calls > 0);
    return pipe.ok;
}

fn encode_commit_rounds(
    rt: *const Runtime,
    ctx: *const MetalCtxImpl,
    enc: Id,
    cind_buf: Id,
    act_a: *mabi.MetalBuf,
    act_b: *mabi.MetalBuf,
    rounds: u32,
    tg_sz: MTLSize,
    final_barrier: bool,
) void {
    assert(rounds > 0);
    assert(tg_sz.width > 0);
    for (0..rounds) |r| {
        const in_b = if ((r & 1) != 0) act_b else act_a;
        const out_b = if ((r & 1) != 0) act_a else act_b;
        set_buf(rt, enc, in_b, 0, 3);
        set_buf(rt, enc, out_b, 0, 4);
        dispatch_ind(rt, enc, ctx.claim_indirect_pipeline.?, cind_buf, tg_sz);
        barrier(rt, enc);
        dispatch_ind(rt, enc, ctx.finalize_indirect_pipeline.?, cind_buf, tg_sz);
        barrier(rt, enc);
        dispatch_one(rt, enc, ctx.step_indirect_pipeline.?);
        if (final_barrier or r + 1 < rounds) barrier(rt, enc);
    }
}

pub fn ttla_metal_commit_batch(
    ctx_raw: *mabi.MetalCtx,
    args: *const mabi.CommitArgsC,
    indirect_buf: *mabi.MetalBuf,
    max_rounds: u32,
) c_int {
    const ctx = as_ctx(ctx_raw);
    if (ctx.claim_indirect_pipeline == null or ctx.finalize_indirect_pipeline == null or
        ctx.step_indirect_pipeline == null) return pipe.err_invalid;
    const ind_b = as_buf(indirect_buf);
    if (ind_b.length < @sizeOf(mabi.CommitIndirectStateC) or
        as_buf(args.residual_count).length < 4) return pipe.err_invalid;
    if (args.params.active_len == 0 or max_rounds == 0) return pipe.ok;
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const tg = clamp_tg(ctx, args.threadgroup_size);
    const n = args.params.active_len;
    const ind: *mabi.CommitIndirectStateC = @ptrCast(@alignCast(ind_b.contents));
    ind.* = .{
        .tg_x = (n - 1) / tg + 1,
        .tg_y = 1,
        .tg_z = 1,
        .active_len = n,
        .use_active = args.params.use_active,
        .rounds_done = 0,
        .tg_size = tg,
    };
    @as(*u32, @ptrCast(@alignCast(as_buf(args.residual_count).contents))).* = 0;
    const cmd = rt.msg(?Id, ctx.queue, rt.sel.command_buffer, .{}) orelse return pipe.err_dispatch;
    const enc = rt.msg(?Id, cmd, rt.sel.compute_encoder, .{}) orelse return pipe.err_dispatch;
    set_bytes(rt, enc, &args.params, @sizeOf(@TypeOf(args.params)), 0);
    set_buf(rt, enc, args.cand, 0, 1);
    set_buf(rt, enc, args.cand_slot, 0, 2);
    set_buf(rt, enc, args.residual_count, 0, 5);
    set_buf(rt, enc, args.frontier_out, 0, 6);
    set_buf(rt, enc, args.out_count, 0, 7);
    set_buf(rt, enc, args.violation_flag, 0, 8);
    set_buf(rt, enc, args.violation_out, 0, 9);
    set_buf(rt, enc, args.visited_primary, 0, 10);
    set_buf(rt, enc, args.visited_slots, 0, 11);
    set_buf(rt, enc, indirect_buf, 0, 12);
    const tg_sz: MTLSize = .{ .width = tg, .height = 1, .depth = 1 };
    encode_commit_rounds(
        rt,
        ctx,
        enc,
        ind_b.buffer,
        args.active_in,
        args.active_out,
        max_rounds,
        tg_sz,
        false,
    );
    rt.msg(void, enc, rt.sel.end_encoding, .{});
    if (!commit_and_wait(rt, "commit_batch", cmd)) return pipe.err_dispatch;
    ctx.profile.commit_gpu_ns += cmd_gpu_ns(rt, cmd);
    ctx.profile.commit_calls += 1;
    assert(ctx.profile.commit_calls > 0);
    return pipe.ok;
}

fn init_indirect_head(st: anytype, n: u32, tg: u32) void {
    assert(n > 0);
    assert(tg > 0);
    st.tg_x = (n - 1) / tg + 1;
    st.tg_y = 1;
    st.tg_z = 1;
    st.frontier_in_len = n;
    st.waves_done = 0;
    st.peak_frontier = 0;
    st.tg_size = tg;
}

pub fn ttla_metal_bfs_batch(
    ctx_raw: *mabi.MetalCtx,
    args: *const mabi.WaveArgsC,
    indirect_buf: *mabi.MetalBuf,
    max_waves: u32,
) c_int {
    const ctx = as_ctx(ctx_raw);
    const step_pso = ctx.bfs_indirect_pipeline orelse return pipe.err_invalid;
    const adv_pso = ctx.bfs_advance_pipeline orelse return pipe.err_invalid;
    const ind_b = as_buf(indirect_buf);
    if (args.frontier_in_offset != 0 or ind_b.length < @sizeOf(mabi.BfsIndirectStateC) or
        as_buf(args.out_count).length < 4) return pipe.err_invalid;
    if (args.params.frontier_in_len == 0 or max_waves == 0) return pipe.ok;
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const tg = clamp_tg(ctx, args.threadgroup_size);
    const ind: *mabi.BfsIndirectStateC = @ptrCast(@alignCast(ind_b.contents));
    init_indirect_head(ind, args.params.frontier_in_len, tg);
    @as(*u32, @ptrCast(@alignCast(as_buf(args.out_count).contents))).* = 0;
    const cmd = rt.msg(?Id, ctx.queue, rt.sel.command_buffer, .{}) orelse return pipe.err_dispatch;
    const enc = rt.msg(?Id, cmd, rt.sel.compute_encoder, .{}) orelse return pipe.err_dispatch;
    const tg_sz: MTLSize = .{ .width = tg, .height = 1, .depth = 1 };
    set_bytes(rt, enc, &args.params, @sizeOf(@TypeOf(args.params)), 0);
    bind_bfs_tail(
        rt,
        enc,
        args.out_count,
        args.generated_count,
        args.violation_flag,
        args.violation_out,
        args.visited_primary,
        args.visited_slots,
    );
    set_buf(rt, enc, indirect_buf, 0, 9);
    for (0..max_waves) |w| {
        const in_b = if ((w & 1) != 0) args.frontier_out else args.frontier_in;
        const out_b = if ((w & 1) != 0) args.frontier_in else args.frontier_out;
        set_buf(rt, enc, in_b, 0, 1);
        set_buf(rt, enc, out_b, 0, 2);
        dispatch_ind(rt, enc, step_pso, ind_b.buffer, tg_sz);
        barrier(rt, enc);
        dispatch_one(rt, enc, adv_pso);
        if (w + 1 < max_waves) barrier(rt, enc);
    }
    rt.msg(void, enc, rt.sel.end_encoding, .{});
    if (!commit_and_wait(rt, "bfs_batch", cmd)) return pipe.err_dispatch;
    ctx.profile.bfs_gpu_ns += cmd_gpu_ns(rt, cmd);
    ctx.profile.bfs_calls += 1;
    assert(ctx.profile.bfs_calls > 0);
    return pipe.ok;
}

fn encode_wide_wave(
    rt: *const Runtime,
    ctx: *const MetalCtxImpl,
    enc: Id,
    args: *const mabi.WideBatchArgsC,
    wave_idx: usize,
    max_waves: u32,
    commit_rounds: u32,
    tg_sz: MTLSize,
) void {
    assert(commit_rounds > 0);
    assert(wave_idx < max_waves);
    const in_b = if ((wave_idx & 1) != 0) args.frontier_out else args.frontier_in;
    const out_b = if ((wave_idx & 1) != 0) args.frontier_in else args.frontier_out;
    const wb_buf = as_buf(args.wide_batch).buffer;
    const cind_buf = as_buf(args.commit_indirect).buffer;
    set_bytes(rt, enc, &args.bfs_params, @sizeOf(@TypeOf(args.bfs_params)), 0);
    set_buf(rt, enc, in_b, 0, 1);
    set_buf(rt, enc, args.cand, 0, 2);
    bind_bfs_tail(
        rt,
        enc,
        args.cand_count,
        args.generated_count,
        args.violation_flag,
        args.violation_out,
        args.visited_primary,
        args.visited_slots,
    );
    set_buf(rt, enc, args.wide_batch, 0, 9);
    dispatch_ind(rt, enc, ctx.bfs_indirect_pipeline.?, wb_buf, tg_sz);
    barrier(rt, enc);
    dispatch_one(rt, enc, ctx.wide_gate_pipeline.?);
    barrier(rt, enc);
    set_bytes(rt, enc, &args.commit_params, @sizeOf(@TypeOf(args.commit_params)), 0);
    set_buf(rt, enc, args.cand, 0, 1);
    set_buf(rt, enc, args.cand_slot, 0, 2);
    set_buf(rt, enc, args.residual_count, 0, 5);
    set_buf(rt, enc, out_b, 0, 6);
    set_buf(rt, enc, args.out_count, 0, 7);
    set_buf(rt, enc, args.violation_flag, 0, 8);
    set_buf(rt, enc, args.violation_out, 0, 9);
    set_buf(rt, enc, args.visited_primary, 0, 10);
    set_buf(rt, enc, args.visited_slots, 0, 11);
    encode_commit_rounds(
        rt,
        ctx,
        enc,
        cind_buf,
        args.active_a,
        args.active_b,
        commit_rounds,
        tg_sz,
        true,
    );
    dispatch_one(rt, enc, ctx.wide_advance_pipeline.?);
    if (wave_idx + 1 < max_waves) barrier(rt, enc);
}

pub fn ttla_metal_wide_batch(
    ctx_raw: *mabi.MetalCtx,
    args: *const mabi.WideBatchArgsC,
    max_waves: u32,
    commit_rounds: u32,
) c_int {
    const ctx = as_ctx(ctx_raw);
    if (ctx.bfs_indirect_pipeline == null or ctx.wide_gate_pipeline == null or
        ctx.wide_advance_pipeline == null or ctx.claim_indirect_pipeline == null or
        ctx.finalize_indirect_pipeline == null or ctx.step_indirect_pipeline == null)
    {
        return pipe.err_invalid;
    }
    const wb_b = as_buf(args.wide_batch);
    const cind_b = as_buf(args.commit_indirect);
    if (wb_b.length < @sizeOf(mabi.WideBatchStateC) or
        cind_b.length < @sizeOf(mabi.CommitIndirectStateC)) return pipe.err_invalid;
    if (args.bfs_params.frontier_in_len == 0 or max_waves == 0 or commit_rounds == 0) {
        return pipe.ok;
    }
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const tg = clamp_tg(ctx, args.threadgroup_size);
    const st: *mabi.WideBatchStateC = @ptrCast(@alignCast(wb_b.contents));
    init_indirect_head(st, args.bfs_params.frontier_in_len, tg);
    const cind: *mabi.CommitIndirectStateC = @ptrCast(@alignCast(cind_b.contents));
    cind.* = .{
        .tg_x = 0,
        .tg_y = 1,
        .tg_z = 1,
        .active_len = 0,
        .use_active = 0,
        .rounds_done = 0,
        .tg_size = tg,
    };
    const cmd = rt.msg(?Id, ctx.queue, rt.sel.command_buffer, .{}) orelse return pipe.err_dispatch;
    const enc = rt.msg(?Id, cmd, rt.sel.compute_encoder, .{}) orelse return pipe.err_dispatch;
    set_buf(rt, enc, args.commit_indirect, 0, 12);
    set_buf(rt, enc, args.wide_batch, 0, 13);
    set_buf(rt, enc, args.cand_count, 0, 14);
    set_buf(rt, enc, args.generated_count, 0, 15);
    set_buf(rt, enc, args.residual_count, 0, 16);
    set_buf(rt, enc, args.out_count, 0, 17);
    set_buf(rt, enc, args.violation_flag, 0, 18);
    const tg_sz: MTLSize = .{ .width = tg, .height = 1, .depth = 1 };
    for (0..max_waves) |w| {
        encode_wide_wave(rt, ctx, enc, args, w, max_waves, commit_rounds, tg_sz);
    }
    rt.msg(void, enc, rt.sel.end_encoding, .{});
    if (!commit_and_wait(rt, "wide_batch", cmd)) return pipe.err_dispatch;
    ctx.profile.bfs_gpu_ns += cmd_gpu_ns(rt, cmd);
    ctx.profile.bfs_calls += 1;
    assert(ctx.profile.bfs_calls > 0);
    return pipe.ok;
}

pub fn ttla_metal_fill(ctx_raw: *mabi.MetalCtx, buf: *mabi.MetalBuf, byte: u32) c_int {
    const ctx = as_ctx(ctx_raw);
    const b = as_buf(buf);
    if (b.length == 0 or byte > 0xFF) return pipe.err_invalid;
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const cmd = rt.msg(?Id, ctx.queue, rt.sel.command_buffer, .{}) orelse return pipe.err_dispatch;
    const blit = rt.msg(?Id, cmd, rt.sel.blit_encoder, .{}) orelse return pipe.err_dispatch;
    const range: NSRange = .{ .location = 0, .length = b.length };
    rt.msg(void, blit, rt.sel.fill_buffer, .{ b.buffer, range, @as(u8, @intCast(byte)) });
    rt.msg(void, blit, rt.sel.end_encoding, .{});
    if (!commit_and_wait(rt, "fill", cmd)) return pipe.err_dispatch;
    ctx.profile.fill_gpu_ns += cmd_gpu_ns(rt, cmd);
    ctx.profile.fill_calls += 1;
    assert(ctx.profile.fill_calls > 0);
    return pipe.ok;
}

pub fn ttla_metal_rehash(ctx_raw: *mabi.MetalCtx, args: *const mabi.RehashArgsC) c_int {
    const ctx = as_ctx(ctx_raw);
    const pso = ctx.rehash_pipeline orelse return pipe.err_invalid;
    if (as_buf(args.counters).length < 8 or args.empty_byte > 0xFF) return pipe.err_invalid;
    const rt = objc.runtime() orelse return pipe.err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    @as(*u64, @ptrCast(@alignCast(as_buf(args.counters).contents))).* = 0;
    const cmd = rt.msg(?Id, ctx.queue, rt.sel.command_buffer, .{}) orelse return pipe.err_dispatch;
    if (args.empty_byte != 0) {
        const blit = rt.msg(?Id, cmd, rt.sel.blit_encoder, .{}) orelse return pipe.err_dispatch;
        const np = as_buf(args.new_primary);
        const range: NSRange = .{ .location = 0, .length = np.length };
        const byte: u8 = @intCast(args.empty_byte);
        rt.msg(void, blit, rt.sel.fill_buffer, .{ np.buffer, range, byte });
        rt.msg(void, blit, rt.sel.end_encoding, .{});
    }
    if (args.params.old_cap > 0) {
        const enc = rt.msg(?Id, cmd, rt.sel.compute_encoder, .{}) orelse return pipe.err_dispatch;
        rt.msg(void, enc, rt.sel.set_compute_pso, .{pso});
        set_bytes(rt, enc, &args.params, @sizeOf(@TypeOf(args.params)), 0);
        set_buf(rt, enc, args.old_primary, 0, 1);
        set_buf(rt, enc, args.old_slots, 0, 2);
        set_buf(rt, enc, args.new_primary, 0, 3);
        set_buf(rt, enc, args.new_slots, 0, 4);
        set_buf(rt, enc, args.counters, 0, 5);
        const tg = clamp_tg(ctx, 0);
        const gsz: MTLSize = .{ .width = args.params.old_cap, .height = 1, .depth = 1 };
        const tsz: MTLSize = .{ .width = tg, .height = 1, .depth = 1 };
        rt.msg(void, enc, rt.sel.dispatch_threads, .{ gsz, tsz });
        rt.msg(void, enc, rt.sel.end_encoding, .{});
    }
    if (!commit_and_wait(rt, "rehash", cmd)) return pipe.err_dispatch;
    ctx.profile.rehash_gpu_ns += cmd_gpu_ns(rt, cmd);
    ctx.profile.rehash_calls += 1;
    assert(ctx.profile.rehash_calls > 0);
    return pipe.ok;
}
