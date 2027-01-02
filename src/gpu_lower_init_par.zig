//! Parallel filtered `Init` backtracking synthesis for `gpu_lower_init.zig`.
//! Splits the top prefix levels serially (preserving exact TLC error/bail precedence),
//! fans subtrees across a `WorkerPool` into exclusive buffers, and concatenates in exact
//! lexicographic order. Zero mutexes, zero recursion, zero `ast.zig`/`eval.zig` imports.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const lower_types = @import("gpu_lower_types.zig");
const sim_eval = @import("gpu_sim_eval.zig");
const worker_pool = @import("worker_pool.zig");

const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const Err = lower_types.Err;
const WorkerPool = worker_pool.WorkerPool;

pub const max_init_fields: usize = 512;
pub const max_init_conjuncts: usize = 256;
pub const max_bt_nodes: u64 = 16 * 1024 * 1024;
const par_min_product: u64 = 4096;
const par_max_prefixes: u64 = 4096;
const par_max_split_depth: usize = 8;
const node_flush_batch: u64 = 4096;
const out_flush_batch: u64 = 1024;

pub const ChoiceField = struct {
    off: u16,
    width: u16,
    base: u64 = 0,
    count: u32,
    codes: []const u64 = &.{},

    pub fn code_at(self: ChoiceField, i: u32) u64 {
        assert(i < self.count);
        assert(self.codes.len == 0 or self.codes.len == self.count);
        return if (self.codes.len == 0) self.base + i else self.codes[i];
    }
};

pub const Filter = struct {
    ops: ir.Range,
    fast: ?gpu_ir.GpuFastPred = null,
    rm: WordVal,
    me: bool,
};

pub const Sched = struct {
    pre: []const Filter,
    flat: []const Filter,
    ranges: []ir.Range,
};

pub fn eval_filters(prog: *const gpu_ir.GpuProgram, list: []const Filter, w: WordVal) ?bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(list.len <= max_init_conjuncts);
    return eval_cached(prog, list, 0, w, &.{});
}

// One table per enumeration, divided among workers. Filter zero is the empty sentinel,
// so all 64 projected bits and all max_init_conjuncts filter identities remain distinct.
const Entry = struct {
    bits: u64 = 0,
    filter: u16 = 0,
    pass: bool = false,
};
const slot_count = 1 << 16;
const total_cache_budget = slot_count * 2;
const min_product = 1 << 16;

fn alloc_cache(p: BtParams, workers: u32) []Entry {
    assert(workers > 0);
    assert(p.fields.len == p.ord.len);
    if (p.prog.total_bits > 64 or p.sc.flat.len == 0) return &.{};
    var product: u64 = 1;
    for (p.fields) |field| product *|= field.count;
    if (product / workers < min_product) return &.{};
    const per_worker = total_cache_budget / workers;
    if (per_worker == 0) return &.{};
    const count = @min(slot_count, std.math.floorPowerOfTwo(usize, per_worker));
    const entries = p.gpa.alloc(Entry, count) catch return &.{};
    @memset(entries, .{});
    return entries;
}

fn eval_cached(
    prog: *const gpu_ir.GpuProgram,
    list: []const Filter,
    start: usize,
    word: WordVal,
    cache: []Entry,
) ?bool {
    assert(start + list.len <= max_init_conjuncts);
    assert(cache.len == 0 or prog.total_bits <= 64);
    for (list, start..) |*f, i| {
        const bits = word[0] & f.rm[0];
        const id: u16 = @intCast(i + 1);
        const slot = if (cache.len == 0) null else blk: {
            const hash = (bits ^ (@as(u64, id) << 32)) *% 0x9e3779b97f4a7c15;
            const index: usize = @intCast(hash >> 48);
            const entry = &cache[index & (cache.len - 1)];
            if (entry.filter == id and entry.bits == bits) {
                if (!entry.pass) return false;
                continue;
            }
            break :blk entry;
        };
        const res = if (f.fast) |fp|
            sim_eval.eval_fast_pred(prog, fp, word)
        else
            sim_eval.eval_predicate(prog, word, f.ops);
        const pass = res catch |err| switch (err) {
            error.Bail => return null,
        };
        if (slot) |entry| entry.* = .{ .bits = bits, .filter = id, .pass = pass };
        if (!pass) return false;
    }
    return true;
}

const BtParams = struct {
    cache: []Entry = &.{},
    gpa: Allocator,
    wk: WordKind,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    max_nodes: u64,
    max_out: usize,
    out_stride: u8 = 8,
};

const ParJob = struct {
    p: BtParams,
    workers: u32,
    split_depth: usize,
    prefixes: []const WordVal,
    task_outs: []std.ArrayList(u64),
    next_task: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    total_nodes: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),
    total_out: std.atomic.Value(u64) align(std.atomic.cache_line) = .init(0),
    aborted: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    oom: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
};

inline fn atomic_add_u64(v: *std.atomic.Value(u64), delta: u64) u64 {
    if (comptime worker_pool.is_single_thread_target) {
        const prev = v.raw;
        v.raw +%= delta;
        return prev;
    }
    return v.fetchAdd(delta, .monotonic);
}

fn flush_job_counters(
    job: *ParJob,
    local_nodes: *u64,
    local_out: *u64,
    max_nodes: u64,
    max_out: usize,
) bool {
    if (local_nodes.* > 0) {
        const cur = atomic_add_u64(&job.total_nodes, local_nodes.*) + local_nodes.*;
        local_nodes.* = 0;
        if (cur > max_nodes) {
            job.aborted.store(true, .release);
            return false;
        }
    }
    if (local_out.* > 0) {
        const cur = atomic_add_u64(&job.total_out, local_out.*) + local_out.*;
        local_out.* = 0;
        if (cur > max_out) {
            job.aborted.store(true, .release);
            return false;
        }
    }
    return true;
}

fn bt_subtree(
    p: BtParams,
    start_depth: usize,
    end_depth: usize,
    start_word: WordVal,
    out: *std.ArrayList(u64),
    job: ?*ParJob,
    nodes_used: *u64,
) error{OutOfMemory}!bool {
    assert(start_depth <= end_depth);
    assert(end_depth <= p.fields.len);
    const stride: usize = p.out_stride;
    assert(stride >= 1);
    assert(stride <= 8);
    const max_words: usize = p.max_out * stride;
    var idxs: [max_init_fields]u32 = @splat(0);
    var depth: usize = start_depth;
    var word = start_word;
    var local_nodes: u64 = 0;
    var local_out: u64 = 0;
    defer if (job) |j| {
        if (local_nodes > 0) _ = atomic_add_u64(&j.total_nodes, local_nodes);
        if (local_out > 0) _ = atomic_add_u64(&j.total_out, local_out);
    };
    while (true) {
        if (depth == end_depth) {
            if (out.items.len >= max_words) return false;
            try out.appendSlice(p.gpa, word[0..stride]);
            local_out += 1;
            if (job) |j| if (local_out >= out_flush_batch) {
                if (!flush_job_counters(j, &local_nodes, &local_out, p.max_nodes, p.max_out)) {
                    return false;
                }
            };
            if (depth == start_depth) break;
            depth -= 1;
            continue;
        }
        const f = p.fields[p.ord[depth]];
        if (idxs[depth] >= f.count) {
            idxs[depth] = 0;
            if (depth == start_depth) break;
            depth -= 1;
            continue;
        }
        local_nodes += 1;
        nodes_used.* += 1;
        if (nodes_used.* > p.max_nodes) return false;
        if (job) |j| if (local_nodes >= node_flush_batch) {
            if (j.aborted.load(.acquire)) return false;
            if (!flush_job_counters(j, &local_nodes, &local_out, p.max_nodes, p.max_out)) {
                return false;
            }
        };
        word = gpu_ir.word_set_field(p.wk, word, f.off, f.width, f.code_at(idxs[depth]));
        idxs[depth] += 1;
        const rg = p.sc.ranges[depth];
        const filters = p.sc.flat[rg.start..][0..rg.len];
        const ok = eval_cached(p.prog, filters, rg.start, word, p.cache) orelse return false;
        if (!ok) continue;
        depth += 1;
    }
    if (job) |j| return flush_job_counters(j, &local_nodes, &local_out, p.max_nodes, p.max_out);
    return true;
}

fn finish_slice(
    OutT: type,
    scratch: Allocator,
    src: []const u64,
    stride: usize,
) Allocator.Error!?[]const OutT {
    assert(stride >= 1);
    assert(stride <= 8);
    assert(src.len % stride == 0);
    if (src.len == 0) return null;
    if (comptime OutT == u64) return try scratch.dupe(u64, src);
    comptime assert(OutT == WordVal);
    assert(stride == 8);
    const dst = try scratch.alloc(WordVal, src.len / 8);
    @memcpy(std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(src));
    return dst;
}

fn finish_task_outs(
    OutT: type,
    scratch: Allocator,
    outs: []const std.ArrayList(u64),
    max_out: usize,
    stride: usize,
) Allocator.Error!?[]const OutT {
    assert(stride >= 1);
    assert(stride <= 8);
    var total_rows: usize = 0;
    for (outs) |o| {
        assert(o.items.len % stride == 0);
        const rows = o.items.len / stride;
        if (total_rows > max_out -| rows) return null;
        total_rows += rows;
    }
    if (total_rows == 0 or total_rows > max_out) return null;
    if (comptime OutT == u64) {
        const dst = try scratch.alloc(u64, total_rows * stride);
        var pos: usize = 0;
        for (outs) |o| {
            @memcpy(dst[pos..][0..o.items.len], o.items);
            pos += o.items.len;
        }
        assert(pos == dst.len);
        return dst;
    }
    comptime assert(OutT == WordVal);
    assert(stride == 8);
    const dst = try scratch.alloc(WordVal, total_rows);
    const dst_bytes = std.mem.sliceAsBytes(dst);
    var bpos: usize = 0;
    for (outs) |o| {
        const src_b = std.mem.sliceAsBytes(o.items);
        @memcpy(dst_bytes[bpos..][0..src_b.len], src_b);
        bpos += src_b.len;
    }
    assert(bpos == dst_bytes.len);
    return dst;
}

pub fn bt_enum_serial(
    gpa: Allocator,
    scratch: Allocator,
    wk: WordKind,
    fixed_word: WordVal,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    max_nodes: u64,
) Err!?[]const WordVal {
    return bt_enum_serial_lim(
        gpa,
        scratch,
        wk,
        fixed_word,
        fields,
        prog,
        ord,
        sc,
        max_nodes,
        gpu_ir.max_init_states,
    );
}

fn run_serial_bt(
    OutT: type,
    p: BtParams,
    scratch: Allocator,
    fixed_word: WordVal,
) Err!?[]const OutT {
    assert(p.out_stride >= 1);
    assert(p.out_stride <= 8);
    var local = p;
    local.cache = alloc_cache(p, 1);
    defer p.gpa.free(local.cache);
    var buf: std.ArrayList(u64) = .empty;
    defer buf.deinit(p.gpa);
    var nodes: u64 = 0;
    if (!try bt_subtree(local, 0, p.fields.len, fixed_word, &buf, null, &nodes)) return null;
    return finish_slice(OutT, scratch, buf.items, p.out_stride);
}

fn bt_enum_serial_lim(
    gpa: Allocator,
    scratch: Allocator,
    wk: WordKind,
    fixed_word: WordVal,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    max_nodes: u64,
    max_out: usize,
) Err!?[]const WordVal {
    assert(fields.len == ord.len);
    assert(fields.len == sc.ranges.len);
    return run_serial_bt(WordVal, .{
        .gpa = gpa,
        .wk = wk,
        .fields = fields,
        .prog = prog,
        .ord = ord,
        .sc = sc,
        .max_nodes = max_nodes,
        .max_out = max_out,
        .out_stride = 8,
    }, scratch, fixed_word);
}

fn choose_split_depth(fields: []const ChoiceField, ord: []const usize, workers: u32) usize {
    assert(fields.len == ord.len);
    assert(workers > 1);
    var prod: u64 = 1;
    for (ord) |fi| {
        prod = prod *| fields[fi].count;
        if (prod >= par_min_product) break;
    }
    if (prod < par_min_product or fields.len < 2) return 0;
    const min_prefix: u64 = @max(@as(u64, workers) * 16, 256);
    const max_sd = @min(fields.len - 1, par_max_split_depth);
    var sd: usize = 0;
    var pprod: u64 = 1;
    while (sd < max_sd) {
        const cand = pprod *| fields[ord[sd]].count;
        if (cand > par_max_prefixes) break;
        pprod = cand;
        sd += 1;
        if (pprod >= min_prefix) break;
    }
    return sd;
}

fn par_worker_cb(ptr: *anyopaque, _: u32) void {
    const job: *ParJob = @ptrCast(@alignCast(ptr));
    var local = job.p;
    local.cache = alloc_cache(job.p, job.workers);
    defer local.gpa.free(local.cache);
    const n_chunks: u32 = @intCast(job.task_outs.len);
    const n_pfx = job.prefixes.len;
    assert(n_chunks > 0);
    assert(n_chunks <= n_pfx);
    while (!job.aborted.load(.acquire)) {
        const ci = job.next_task.fetchAdd(1, .monotonic);
        if (ci >= n_chunks) return;
        const lo: usize = (@as(usize, ci) * n_pfx) / n_chunks;
        const hi: usize = (@as(usize, ci + 1) * n_pfx) / n_chunks;
        var nodes: u64 = 0;
        for (lo..hi) |pi| {
            if (job.aborted.load(.acquire)) return;
            const ok = bt_subtree(
                local,
                job.split_depth,
                job.p.fields.len,
                job.prefixes[pi],
                &job.task_outs[ci],
                job,
                &nodes,
            ) catch {
                job.oom.store(true, .release);
                job.aborted.store(true, .release);
                return;
            };
            if (!ok) {
                job.aborted.store(true, .release);
                return;
            }
        }
    }
}

pub fn bt_enum_parallel(
    gpa: Allocator,
    scratch: Allocator,
    wk: WordKind,
    fixed_word: WordVal,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    workers: u32,
    max_nodes: u64,
) Err!?[]const WordVal {
    return bt_enum_parallel_lim(
        WordVal,
        gpa,
        scratch,
        wk,
        fixed_word,
        fields,
        prog,
        ord,
        sc,
        workers,
        max_nodes,
        gpu_ir.max_init_states,
        8,
    );
}

pub fn bt_enum_parallel_packed(
    gpa: Allocator,
    scratch: Allocator,
    wk: WordKind,
    fixed_word: WordVal,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    workers: u32,
    max_nodes: u64,
    stride: u8,
) Err!?[]const u64 {
    assert(stride >= 1);
    assert(stride <= 8);
    return bt_enum_parallel_lim(
        u64,
        gpa,
        scratch,
        wk,
        fixed_word,
        fields,
        prog,
        ord,
        sc,
        workers,
        max_nodes,
        gpu_ir.max_init_states,
        stride,
    );
}

fn dispatch_prefixes(
    OutT: type,
    p: BtParams,
    scratch: Allocator,
    sd: usize,
    prefixes: []const WordVal,
    prefix_nodes: u64,
    workers: u32,
) Err!?[]const OutT {
    assert(prefixes.len > 1);
    assert(p.out_stride >= 1);
    const wcount: u32 = @min(workers, @as(u32, @intCast(prefixes.len)));
    const n_chunks: usize = @min(prefixes.len, @max(@as(usize, wcount) * 4, 8));
    const outs = try p.gpa.alloc(std.ArrayList(u64), n_chunks);
    @memset(outs, .empty);
    defer {
        for (outs) |*o| o.deinit(p.gpa);
        p.gpa.free(outs);
    }
    var job: ParJob = .{
        .p = p,
        .workers = wcount,
        .split_depth = sd,
        .prefixes = prefixes,
        .task_outs = outs,
        .total_nodes = .init(prefix_nodes),
    };
    var pool = try WorkerPool.init(p.gpa, wcount, null, worker_pool.default_stack_size);
    defer pool.deinit();
    try pool.ensure_threads();
    pool.dispatch(@ptrCast(&job), par_worker_cb);
    if (job.oom.load(.acquire)) return error.OutOfMemory;
    if (job.aborted.load(.acquire)) return null;
    return finish_task_outs(OutT, scratch, outs, p.max_out, p.out_stride);
}

fn bt_enum_parallel_lim(
    OutT: type,
    gpa: Allocator,
    scratch: Allocator,
    wk: WordKind,
    fixed_word: WordVal,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    workers: u32,
    max_nodes: u64,
    max_out: usize,
    stride: u8,
) Err!?[]const OutT {
    assert(fields.len == ord.len);
    assert(fields.len == sc.ranges.len);
    const p: BtParams = .{
        .gpa = gpa,
        .wk = wk,
        .fields = fields,
        .prog = prog,
        .ord = ord,
        .sc = sc,
        .max_nodes = max_nodes,
        .max_out = max_out,
        .out_stride = stride,
    };
    if (comptime worker_pool.is_single_thread_target) {
        return run_serial_bt(OutT, p, scratch, fixed_word);
    }
    if (workers <= 1 or fields.len < 2) return run_serial_bt(OutT, p, scratch, fixed_word);
    const sd = choose_split_depth(fields, ord, workers);
    if (sd == 0) return run_serial_bt(OutT, p, scratch, fixed_word);
    var pfx_p = p;
    pfx_p.out_stride = 8;
    var pfx_words: std.ArrayList(u64) = .empty;
    defer pfx_words.deinit(gpa);
    var prefix_nodes: u64 = 0;
    if (!try bt_subtree(pfx_p, 0, sd, fixed_word, &pfx_words, null, &prefix_nodes)) return null;
    assert(pfx_words.items.len % 8 == 0);
    const n_pfx = pfx_words.items.len / 8;
    if (n_pfx == 0) return null;
    const pfx_ptr: [*]const WordVal = @ptrCast(pfx_words.items.ptr);
    const prefixes = pfx_ptr[0..n_pfx];
    if (prefixes.len == 1) {
        var one: std.ArrayList(u64) = .empty;
        defer one.deinit(gpa);
        if (!try bt_subtree(p, sd, fields.len, prefixes[0], &one, null, &prefix_nodes)) {
            return null;
        }
        return finish_slice(OutT, scratch, one.items, p.out_stride);
    }
    return dispatch_prefixes(OutT, p, scratch, sd, prefixes, prefix_nodes, workers);
}

fn make_test_prog(ops: []const gpu_ir.GpuOp) gpu_ir.GpuProgram {
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 16 }};
    return @import("gpu_jit_common.zig").test_prog(
        "test",
        .w64,
        16,
        gpu_ir.word_set_field(.w64, gpu_ir.word_zero, 0, 16, 0xFFFF),
        &dummy_vars,
        ops,
    );
}

const test_fields = [_]ChoiceField{
    .{ .off = 0, .width = 3, .count = 8 },
    .{ .off = 3, .width = 3, .count = 8 },
    .{ .off = 6, .width = 3, .count = 8 },
    .{ .off = 9, .width = 3, .count = 8 },
};
const test_ord = [_]usize{ 0, 1, 2, 3 };

fn test_sched(flat: []const Filter, rgs: []ir.Range) Sched {
    return .{ .pre = &.{}, .flat = flat, .ranges = rgs };
}

const test_lt_ops = [_]gpu_ir.GpuOp{
    .{ .read_field = .{ .field = .{ .offset = 0, .width = 3 }, .source = .current } },
    .{ .read_field = .{ .field = .{ .offset = 9, .width = 3 }, .source = .current } },
    .{ .int_cmp = .lt },
};
const test_lt_flat = [_]Filter{.{
    .ops = .{ .start = 0, .len = 3 },
    .rm = gpu_ir.word_set_field(.w64, gpu_ir.word_zero, 0, 12, 0xE07),
    .me = false,
}};

fn test_lt_ranges() [4]ir.Range {
    return .{
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 1 },
    };
}

test "gpu_lower_init_par: 1w serial vs 4w parallel exact order parity" {
    const gpa = std.testing.allocator;
    const prog = make_test_prog(&test_lt_ops);
    var rgs = test_lt_ranges();
    const sc = test_sched(&test_lt_flat, &rgs);
    const w0 = gpu_ir.word_zero;
    const ser = (try bt_enum_serial(
        gpa,
        gpa,
        .w64,
        w0,
        &test_fields,
        &prog,
        &test_ord,
        sc,
        max_bt_nodes,
    )).?;
    defer gpa.free(ser);
    const par = (try bt_enum_parallel(
        gpa,
        gpa,
        .w64,
        w0,
        &test_fields,
        &prog,
        &test_ord,
        sc,
        4,
        max_bt_nodes,
    )).?;
    defer gpa.free(par);
    try std.testing.expectEqual(@as(usize, 28 * 64), ser.len);
    try std.testing.expectEqualSlices(WordVal, ser, par);
}

test "gpu_lower_init_par: bail, max_nodes, and max_out overflow return null" {
    const gpa = std.testing.allocator;
    const bail_ops = [_]gpu_ir.GpuOp{.bail};
    const bail_prog = make_test_prog(&bail_ops);
    const bail_flat = [_]Filter{.{
        .ops = .{ .start = 0, .len = 1 },
        .rm = gpu_ir.word_zero,
        .me = true,
    }};
    var rgs = [_]ir.Range{
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 1 },
    };
    const bsc = test_sched(&bail_flat, &rgs);
    const bres = try bt_enum_parallel(
        gpa,
        gpa,
        .w64,
        gpu_ir.word_zero,
        &test_fields,
        &bail_prog,
        &test_ord,
        bsc,
        4,
        max_bt_nodes,
    );
    try std.testing.expect(bres == null);
    const ok_prog = make_test_prog(&.{});
    var empty_rgs: [4]ir.Range = @splat(.{ .start = 0, .len = 0 });
    const osc = test_sched(&.{}, &empty_rgs);
    const nres = try bt_enum_parallel(
        gpa,
        gpa,
        .w64,
        gpu_ir.word_zero,
        &test_fields,
        &ok_prog,
        &test_ord,
        osc,
        4,
        100,
    );
    try std.testing.expect(nres == null);
    const ores = try bt_enum_parallel_lim(
        WordVal,
        gpa,
        gpa,
        .w64,
        gpu_ir.word_zero,
        &test_fields,
        &ok_prog,
        &test_ord,
        osc,
        4,
        max_bt_nodes,
        50,
        8,
    );
    try std.testing.expect(ores == null);
}

test "gpu_lower_init_par: compact packed stride 1/2/4/8 matches serial WordVal parity" {
    const gpa = std.testing.allocator;
    const prog = make_test_prog(&test_lt_ops);
    var rgs = test_lt_ranges();
    const sc = test_sched(&test_lt_flat, &rgs);
    const ref = (try bt_enum_serial(
        gpa,
        gpa,
        .w64,
        gpu_ir.word_zero,
        &test_fields,
        &prog,
        &test_ord,
        sc,
        max_bt_nodes,
    )).?;
    defer gpa.free(ref);
    for ([_]u8{ 1, 2, 4, 8 }) |stride| {
        for ([_]u32{ 1, 4 }) |workers| {
            const pk = (try bt_enum_parallel_packed(
                gpa,
                gpa,
                .w64,
                gpu_ir.word_zero,
                &test_fields,
                &prog,
                &test_ord,
                sc,
                workers,
                max_bt_nodes,
                stride,
            )).?;
            defer gpa.free(pk);
            try std.testing.expectEqual(ref.len * stride, pk.len);
            for (ref, 0..) |w, ri| {
                try std.testing.expectEqualSlices(u64, w[0..stride], pk[ri * stride ..][0..stride]);
            }
        }
    }
}

test "Init cache preserves every ordered seed across multiple filters" {
    const gpa = std.testing.allocator;
    const prog = make_test_prog(&.{ .{ .read_bit = 0 }, .{ .read_bit = 9 }, .bool_not });
    var fields = test_fields;
    fields[3] = .{ .off = 9, .width = 7, .count = 128 };
    const flat = [_]Filter{
        .{
            .ops = .{ .start = 0, .len = 1 },
            .rm = gpu_ir.word_set_bit(.w64, gpu_ir.word_zero, 0),
            .me = false,
        },
        .{
            .ops = .{ .start = 1, .len = 2 },
            .rm = gpu_ir.word_set_bit(.w64, gpu_ir.word_zero, 9),
            .me = false,
        },
    };
    var ranges: [4]ir.Range = @splat(.{ .start = 0, .len = 0 });
    ranges[3].len = flat.len;
    var p: BtParams = .{
        .gpa = gpa,
        .wk = .w64,
        .fields = &fields,
        .prog = &prog,
        .ord = &test_ord,
        .sc = test_sched(&flat, &ranges),
        .max_nodes = max_bt_nodes,
        .max_out = gpu_ir.max_init_states,
    };
    var reference: std.ArrayList(u64) = .empty;
    defer reference.deinit(gpa);
    var actual: std.ArrayList(u64) = .empty;
    defer actual.deinit(gpa);
    var nodes: u64 = 0;
    try std.testing.expect(try bt_subtree(p, 0, 4, gpu_ir.word_zero, &reference, null, &nodes));
    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    p.gpa = failing.allocator();
    try std.testing.expectEqual(0, alloc_cache(p, 1).len);
    p.gpa = gpa;
    p.cache = alloc_cache(p, 1);
    defer gpa.free(p.cache);
    try std.testing.expectEqual(slot_count, p.cache.len);
    nodes = 0;
    try std.testing.expect(try bt_subtree(p, 0, 4, gpu_ir.word_zero, &actual, null, &nodes));
    try std.testing.expectEqual(16384 * 8, reference.items.len);
    try std.testing.expectEqualSlices(u64, reference.items, actual.items);
}

test "Init cache collisions compare both filter identity and projected bits" {
    const prog = make_test_prog(&.{ .{ .read_bit = 0 }, .bool_not });
    const mask = gpu_ir.word_set_bit(.w64, gpu_ir.word_zero, 0);
    const flat = [_]Filter{
        .{ .ops = .{ .start = 0, .len = 1 }, .rm = mask, .me = false },
        .{ .ops = .{ .start = 0, .len = 2 }, .rm = mask, .me = false },
    };
    var slot: [1]Entry = @splat(.{});
    try std.testing.expect(!eval_cached(&prog, &flat, 0, gpu_ir.word_zero, &slot).?);
    try std.testing.expect(!eval_cached(&prog, &flat, 0, mask, &slot).?);
    try std.testing.expectEqual(2, slot[0].filter);
    try std.testing.expect(eval_cached(&prog, flat[0..1], 0, mask, &slot).?);
}

test "Init cache never records Bail or skips a preceding error" {
    const prog = make_test_prog(&.{ .{ .push = 0 }, .bail });
    const reject = Filter{ .ops = .{ .start = 0, .len = 1 }, .rm = gpu_ir.word_zero, .me = false };
    const fail = Filter{ .ops = .{ .start = 1, .len = 1 }, .rm = gpu_ir.word_zero, .me = true };
    var slot: [1]Entry = @splat(.{});
    const zero = gpu_ir.word_zero;
    try std.testing.expect(!eval_cached(&prog, &.{reject}, 1, zero, &slot).?);
    for (0..2) |_| {
        try std.testing.expect(eval_cached(&prog, &.{ fail, reject }, 0, zero, &slot) == null);
        try std.testing.expectEqual(2, slot[0].filter);
    }
    slot[0] = .{};
    for (0..2) |_| {
        try std.testing.expect(!eval_cached(&prog, &.{ reject, fail }, 0, zero, &slot).?);
    }
}
