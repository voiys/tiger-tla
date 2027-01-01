//! Shared-memory Metal buffer sets (`MetalBuffers`, `WideCommitBufs`) and growth policy.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const GpuProgram = gpu_ir.GpuProgram;
const VisitedMode = gpu_ir.VisitedMode;
const mabi = @import("gpu_metal_abi.zig");
const mwords = @import("gpu_metal_words.zig");

const BfsIndirectStateC = mabi.BfsIndirectStateC;
const CommitIndirectStateC = mabi.CommitIndirectStateC;
const WideBatchStateC = mabi.WideBatchStateC;
const MetalBridge = mabi.MetalBridge;
const MetalBuf = mabi.MetalBuf;
const MetalCtx = mabi.MetalCtx;
const MetalError = mabi.MetalError;
const RehashArgsC = mabi.RehashArgsC;
const word_bytes = mwords.word_bytes;

pub const max_metal_table_pow2: u6 = 29;
pub const max_metal_frontier_cap: u32 = 1 << 25;
pub const initial_metal_frontier_cap: u32 = 1 << 16;
pub const initial_metal_commit_cap: u32 = 1 << 16;
pub const commit_batch_rounds: u32 = 6;
pub const bfs_batch_waves: u32 = 16;
pub const wide_batch_waves: u32 = 8;

/// True iff `mode` uses a single-pass 32-bit atomic visited buffer (no 2-pass wide commit).
pub fn is_single_pass_mode(prog: *const GpuProgram, mode: VisitedMode) bool {
    assert(@backingInt(mode) <= @backingInt(VisitedMode.quotient_u32));
    assert(prog.hash_layout.word_kind == prog.word_kind);
    return mode == .dense_bitmap or mode == .quotient_u32 or
        prog.hash_layout.strategy == .exact_u32;
}

pub const MetalBuffers = struct {
    frontier_a: *MetalBuf,
    frontier_b: *MetalBuf,
    out_count: *MetalBuf,
    gen_count: *MetalBuf,
    viol_flag: *MetalBuf,
    viol_out: *MetalBuf,
    vis_primary: *MetalBuf,
    vis_slots: *MetalBuf,
    rehash_ctr: *MetalBuf,
    bfs_indirect: *MetalBuf,
    frontier_cap: u32,
    table_pow2: u6,
    mode: VisitedMode,

    pub fn alloc_one(ctx: *MetalCtx, bytes: usize) MetalError!*MetalBuf {
        assert(bytes > 0);
        var buf: ?*MetalBuf = null;
        if (MetalBridge.ttla_metal_alloc_shared(ctx, bytes, &buf) != 0 or buf == null) {
            return error.OutOfMemory;
        }
        assert(MetalBridge.ttla_metal_buf_contents(buf.?) != null);
        return buf.?;
    }

    /// Byte size of the visited "primary" buffer: dense bitmap words or 4B hash/quotient entries.
    pub fn primary_bytes(prog: *const GpuProgram, mode: VisitedMode, table_pow2: u6) usize {
        assert(table_pow2 >= 8);
        assert(table_pow2 <= max_metal_table_pow2);
        assert(mode != .dense_bitmap or gpu_ir.dense_visited_eligible(prog));
        if (mode == .dense_bitmap) return gpu_ir.dense_visited_words(prog.total_bits) * 4;
        return (@as(usize, 1) << table_pow2) * 4;
    }

    /// Empty-slot fill byte: dense bitmap 0, exact_u32 sentinel 0xFF, quotient/wide tags 0.
    pub fn empty_byte(prog: *const GpuProgram, mode: VisitedMode) u32 {
        assert(@backingInt(mode) <= @backingInt(VisitedMode.quotient_u32));
        assert(prog.hash_layout.word_kind == prog.word_kind);
        if (mode == .hash and prog.hash_layout.strategy == .exact_u32) return 0xFF;
        return 0x00;
    }

    pub fn visited_bytes(self: *const MetalBuffers, prog: *const GpuProgram) u64 {
        assert(self.table_pow2 >= 8);
        assert(self.table_pow2 <= max_metal_table_pow2);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << self.table_pow2;
        const single = is_single_pass_mode(prog, self.mode);
        const slots_bytes: usize = if (single) wb else tcap * wb;
        const pbytes = primary_bytes(prog, self.mode, self.table_pow2);
        assert(pbytes > 0);
        assert(slots_bytes > 0);
        return @intCast(pbytes + slots_bytes);
    }

    pub fn init(
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        mode: VisitedMode,
        table_pow2: u6,
        frontier_cap: u32,
    ) MetalError!MetalBuffers {
        assert(table_pow2 >= 8);
        assert(table_pow2 <= max_metal_table_pow2);
        assert(frontier_cap >= 1024);
        assert(frontier_cap <= max_metal_frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const tcap: usize = @as(usize, 1) << table_pow2;
        const single = is_single_pass_mode(prog, mode);
        const slots_bytes: usize = if (single) wb else tcap * wb;
        const fa = try alloc_one(ctx, @as(usize, frontier_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(fa);
        const fb = try alloc_one(ctx, @as(usize, frontier_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(fb);
        const oc = try alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(oc);
        const gc = try alloc_one(ctx, 8);
        errdefer MetalBridge.ttla_metal_buf_free(gc);
        const vf = try alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(vf);
        const vo = try alloc_one(ctx, 2 * wb + 8);
        errdefer MetalBridge.ttla_metal_buf_free(vo);
        const pbytes = primary_bytes(prog, mode, table_pow2);
        const vp = try alloc_one(ctx, pbytes);
        errdefer MetalBridge.ttla_metal_buf_free(vp);
        const vs = try alloc_one(ctx, slots_bytes);
        errdefer MetalBridge.ttla_metal_buf_free(vs);
        const rc = try alloc_one(ctx, 8);
        errdefer MetalBridge.ttla_metal_buf_free(rc);
        const bi = try alloc_one(ctx, @sizeOf(BfsIndirectStateC));
        errdefer MetalBridge.ttla_metal_buf_free(bi);
        const fill_byte = empty_byte(prog, mode);
        if (fill_byte != 0) {
            if (pbytes <= 64 * 1024) {
                @memset(buf_as([*]u8, vp)[0..pbytes], @intCast(fill_byte));
            } else if (MetalBridge.ttla_metal_fill(ctx, vp, fill_byte) != 0) {
                return error.MetalDispatchFailed;
            }
        }
        return .{
            .frontier_a = fa,
            .frontier_b = fb,
            .out_count = oc,
            .gen_count = gc,
            .viol_flag = vf,
            .viol_out = vo,
            .vis_primary = vp,
            .vis_slots = vs,
            .rehash_ctr = rc,
            .bfs_indirect = bi,
            .frontier_cap = frontier_cap,
            .table_pow2 = table_pow2,
            .mode = mode,
        };
    }

    pub fn deinit(self: *MetalBuffers) void {
        assert(self.frontier_cap >= 1024);
        assert(self.table_pow2 >= 8);
        MetalBridge.ttla_metal_buf_free(self.bfs_indirect);
        MetalBridge.ttla_metal_buf_free(self.rehash_ctr);
        MetalBridge.ttla_metal_buf_free(self.vis_slots);
        MetalBridge.ttla_metal_buf_free(self.vis_primary);
        MetalBridge.ttla_metal_buf_free(self.viol_out);
        MetalBridge.ttla_metal_buf_free(self.viol_flag);
        MetalBridge.ttla_metal_buf_free(self.gen_count);
        MetalBridge.ttla_metal_buf_free(self.out_count);
        MetalBridge.ttla_metal_buf_free(self.frontier_b);
        MetalBridge.ttla_metal_buf_free(self.frontier_a);
    }

    /// Grows the hash table to `2^new_pow2` with the parallel `rehash_table` GPU kernel and
    /// verifies that exactly `expected_keys` keys moved with zero probe exhaustion.
    pub fn grow_table(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        new_pow2: u6,
        expected_keys: u64,
    ) MetalError!void {
        assert(new_pow2 > self.table_pow2);
        assert(new_pow2 <= max_metal_table_pow2);
        assert(self.mode == .hash or self.mode == .quotient_u32);
        const wb = word_bytes(prog.word_kind);
        const single_primary = is_single_pass_mode(prog, self.mode);
        const old_cap: usize = @as(usize, 1) << self.table_pow2;
        const new_cap: usize = @as(usize, 1) << new_pow2;
        assert(expected_keys <= old_cap);
        const new_vp = try alloc_one(ctx, new_cap * 4);
        errdefer MetalBridge.ttla_metal_buf_free(new_vp);
        const new_vs = if (single_primary) self.vis_slots else try alloc_one(ctx, new_cap * wb);
        errdefer if (!single_primary) MetalBridge.ttla_metal_buf_free(new_vs);
        const args: RehashArgsC = .{
            .params = .{
                .old_cap = @intCast(old_cap),
                .new_mask = @intCast(new_cap - 1),
                .max_probe = @intCast(new_cap),
            },
            .old_primary = self.vis_primary,
            .old_slots = self.vis_slots,
            .new_primary = new_vp,
            .new_slots = new_vs,
            .counters = self.rehash_ctr,
            .empty_byte = empty_byte(prog, self.mode),
        };
        if (MetalBridge.ttla_metal_rehash(ctx, &args) != 0) return error.MetalDispatchFailed;
        const ctr = buf_as(*const [2]u32, self.rehash_ctr);
        if (ctr[1] != 0 or ctr[0] != expected_keys) {
            std.debug.print(
                "ttla-metal: GPU rehash 2^{d}->2^{d} moved {d}/{d} keys ({d} failed)\n",
                .{ self.table_pow2, new_pow2, ctr[0], expected_keys, ctr[1] },
            );
            return error.MetalDispatchFailed;
        }
        MetalBridge.ttla_metal_buf_free(self.vis_primary);
        self.vis_primary = new_vp;
        if (!single_primary) {
            MetalBridge.ttla_metal_buf_free(self.vis_slots);
            self.vis_slots = new_vs;
        }
        self.table_pow2 = new_pow2;
    }

    pub fn next_table_pow2(cur: u6, max_pow: u6, projected: u64, load_num: u64) u6 {
        assert(load_num >= 1);
        assert(load_num < 10);
        assert(cur <= max_pow);
        var target = cur;
        while (projected * 10 >= (@as(u64, 1) << target) * load_num and target < max_pow) {
            target += 1;
        }
        return target;
    }

    /// Grows once, straight to the smallest power of two keeping `keys / cap < num / 10`.
    pub fn grow_for_load(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        occupied: u64,
        projected: u64,
        load_num: u64,
        max_pow: u6,
    ) MetalError!bool {
        assert(occupied <= projected);
        if (self.mode == .dense_bitmap) return false;
        const target = next_table_pow2(self.table_pow2, max_pow, projected, load_num);
        if (target == self.table_pow2) return false;
        try self.grow_table(ctx, prog, target, occupied);
        return true;
    }

    pub fn grow_frontiers(
        self: *MetalBuffers,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        cur_in: **MetalBuf,
        cur_out: **MetalBuf,
        in_len: u32,
        out_len: u32,
        new_cap: u32,
    ) MetalError!void {
        assert(new_cap > self.frontier_cap);
        assert(new_cap <= max_metal_frontier_cap);
        assert(in_len <= self.frontier_cap);
        assert(out_len <= self.frontier_cap);
        const wb = word_bytes(prog.word_kind);
        const new_fa = try alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(new_fa);
        const new_fb = try alloc_one(ctx, @as(usize, new_cap) * wb);
        errdefer MetalBridge.ttla_metal_buf_free(new_fb);

        const pairs = [_]struct { src: *MetalBuf, dst: *MetalBuf, len: u32 }{
            .{ .src = cur_in.*, .dst = new_fa, .len = in_len },
            .{ .src = cur_out.*, .dst = new_fb, .len = out_len },
        };
        for (pairs) |pc| {
            if (pc.len == 0) continue;
            const n = @as(usize, pc.len) * wb;
            const src: [*]const u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(pc.src).?);
            const dst: [*]u8 = @ptrCast(MetalBridge.ttla_metal_buf_contents(pc.dst).?);
            @memcpy(dst[0..n], src[0..n]);
        }
        MetalBridge.ttla_metal_buf_free(self.frontier_a);
        MetalBridge.ttla_metal_buf_free(self.frontier_b);
        self.frontier_a = new_fa;
        self.frontier_b = new_fb;
        self.frontier_cap = new_cap;
        cur_in.* = new_fa;
        cur_out.* = new_fb;
    }
};

pub const WideCommitBufs = struct {
    cand: *MetalBuf,
    cand_slot: *MetalBuf,
    active_a: *MetalBuf,
    active_b: *MetalBuf,
    cand_count: *MetalBuf,
    residual_count: *MetalBuf,
    indirect: *MetalBuf,
    wide_batch: *MetalBuf,
    cap: u32,
    pair_stride: u32 = 1,
    /// Frontier states expanded per `bfs_step` dispatch; halved whenever the candidate
    /// staging buffer overflows (wide `bfs_step` never mutates the visited table).
    chunk: u32 = max_metal_frontier_cap,

    const WideArrays = struct {
        cand: *MetalBuf,
        cand_slot: *MetalBuf,
        active_a: *MetalBuf,
        active_b: *MetalBuf,
    };

    fn alloc_arrays(
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        cap: u32,
        stride: u32,
    ) MetalError!WideArrays {
        assert(cap >= 1024);
        assert(stride == 1 or stride == 2);
        const wb = word_bytes(prog.word_kind);
        const cand = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * stride * wb);
        errdefer MetalBridge.ttla_metal_buf_free(cand);
        const cslot = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(cslot);
        const act_a = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(act_a);
        const act_b = try MetalBuffers.alloc_one(ctx, @as(usize, cap) * 4);
        errdefer MetalBridge.ttla_metal_buf_free(act_b);
        return .{ .cand = cand, .cand_slot = cslot, .active_a = act_a, .active_b = act_b };
    }

    pub fn init(ctx: *MetalCtx, prog: *const GpuProgram, cap: u32) MetalError!WideCommitBufs {
        return init_stride(ctx, prog, cap, 1);
    }

    pub fn init_stride(
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        cap: u32,
        stride: u32,
    ) MetalError!WideCommitBufs {
        assert(cap >= 1024);
        assert(cap <= max_metal_frontier_cap);
        assert(prog.hash_layout.strategy != .exact_u32);
        const arr = try alloc_arrays(ctx, prog, cap, stride);
        errdefer {
            MetalBridge.ttla_metal_buf_free(arr.active_b);
            MetalBridge.ttla_metal_buf_free(arr.active_a);
            MetalBridge.ttla_metal_buf_free(arr.cand_slot);
            MetalBridge.ttla_metal_buf_free(arr.cand);
        }
        const ccnt = try MetalBuffers.alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(ccnt);
        const rcnt = try MetalBuffers.alloc_one(ctx, 4);
        errdefer MetalBridge.ttla_metal_buf_free(rcnt);
        const ind = try MetalBuffers.alloc_one(ctx, @sizeOf(CommitIndirectStateC));
        errdefer MetalBridge.ttla_metal_buf_free(ind);
        const wb = try MetalBuffers.alloc_one(ctx, @sizeOf(WideBatchStateC));
        errdefer MetalBridge.ttla_metal_buf_free(wb);
        return .{
            .cand = arr.cand,
            .cand_slot = arr.cand_slot,
            .active_a = arr.active_a,
            .active_b = arr.active_b,
            .cand_count = ccnt,
            .residual_count = rcnt,
            .indirect = ind,
            .wide_batch = wb,
            .cap = cap,
            .pair_stride = stride,
        };
    }

    pub fn deinit(self: *WideCommitBufs) void {
        assert(self.cap >= 1024);
        assert(self.cap <= max_metal_frontier_cap);
        assert(MetalBridge.ttla_metal_buf_contents(self.cand) != null);
        MetalBridge.ttla_metal_buf_free(self.wide_batch);
        MetalBridge.ttla_metal_buf_free(self.indirect);
        MetalBridge.ttla_metal_buf_free(self.residual_count);
        MetalBridge.ttla_metal_buf_free(self.cand_count);
        MetalBridge.ttla_metal_buf_free(self.active_b);
        MetalBridge.ttla_metal_buf_free(self.active_a);
        MetalBridge.ttla_metal_buf_free(self.cand_slot);
        MetalBridge.ttla_metal_buf_free(self.cand);
    }

    pub fn grow(
        self: *WideCommitBufs,
        ctx: *MetalCtx,
        prog: *const GpuProgram,
        new_cap: u32,
    ) MetalError!void {
        assert(new_cap > self.cap);
        assert(new_cap <= max_metal_frontier_cap);
        assert(prog.hash_layout.strategy != .exact_u32);
        const arr = try alloc_arrays(ctx, prog, new_cap, self.pair_stride);
        MetalBridge.ttla_metal_buf_free(self.active_b);
        MetalBridge.ttla_metal_buf_free(self.active_a);
        MetalBridge.ttla_metal_buf_free(self.cand_slot);
        MetalBridge.ttla_metal_buf_free(self.cand);
        self.cand = arr.cand;
        self.cand_slot = arr.cand_slot;
        self.active_a = arr.active_a;
        self.active_b = arr.active_b;
        self.cap = new_cap;
    }
};

pub fn table_load_num(mode: VisitedMode, table_pow2: u6) u64 {
    assert(table_pow2 >= 8);
    assert(table_pow2 <= max_metal_table_pow2);
    if (mode == .quotient_u32) return 6;
    const num: u64 = if (table_pow2 >= 23) 7 else 5;
    assert(num == 5 or num == 7);
    return num;
}

pub fn maybe_grow_buffers(
    ctx: *MetalCtx,
    prog: *const GpuProgram,
    bufs: *MetalBuffers,
    wide: ?*WideCommitBufs,
    cur_in: **MetalBuf,
    cur_out: **MetalBuf,
    flen: u32,
    distinct: u64,
    max_pow: u6,
    table_resizes: *u32,
) MetalError!void {
    assert(bufs.table_pow2 >= 8);
    assert(bufs.table_pow2 <= max_pow);
    assert(flen <= bufs.frontier_cap);
    const load_num = table_load_num(bufs.mode, bufs.table_pow2);
    const cap_u64: u64 = @as(u64, 1) << bufs.table_pow2;
    const lookahead = bufs.mode == .quotient_u32 or
        (bufs.table_pow2 < 26 and @as(u64, flen) * 8 >= cap_u64);
    const projected: u64 = if (lookahead) distinct + @as(u64, flen) * 2 else distinct;
    if (try bufs.grow_for_load(ctx, prog, distinct, projected, load_num, max_pow)) {
        table_resizes.* += 1;
    }
    if (flen >= bufs.frontier_cap / 6 and bufs.frontier_cap < max_metal_frontier_cap) {
        var next_cap = bufs.frontier_cap;
        while (flen >= next_cap / 6 and next_cap < max_metal_frontier_cap) {
            const mul: u32 = if (next_cap >= 4 * 1024 * 1024) 2 else 4;
            next_cap = @min(max_metal_frontier_cap, next_cap * mul);
        }
        try bufs.grow_frontiers(ctx, prog, cur_in, cur_out, flen, 0, next_cap);
    }
    if (wide) |w| {
        if (flen >= w.cap / 8 and w.cap < max_metal_frontier_cap) {
            var next_cap = w.cap;
            while (flen >= next_cap / 8 and next_cap < max_metal_frontier_cap) {
                next_cap = @min(max_metal_frontier_cap, next_cap * 4);
            }
            try w.grow(ctx, prog, next_cap);
        }
    }
}

pub fn buf_as(T: type, b: *MetalBuf) T {
    const raw = MetalBridge.ttla_metal_buf_contents(b);
    assert(raw != null);
    assert(@typeInfo(T) == .pointer);
    return @ptrCast(@alignCast(raw.?));
}
