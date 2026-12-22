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
const node_flush_batch: u64 = 1024;
const out_flush_batch: u64 = 64;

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
    for (list) |f| {
        const res = if (f.fast) |fp|
            sim_eval.eval_fast_pred(prog, fp, w)
        else
            sim_eval.eval_predicate(prog, w, f.ops);
        if (!(res catch |err| switch (err) {
            error.Bail => return null,
        })) return false;
    }
    return true;
}

const BtParams = struct {
    gpa: Allocator,
    wk: WordKind,
    fields: []const ChoiceField,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
    max_nodes: u64,
    max_out: usize,
};

const ParJob = struct {
    p: BtParams,
    split_depth: usize,
    prefixes: []const WordVal,
    task_outs: []std.ArrayList(WordVal),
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
    out: *std.ArrayList(WordVal),
    job: ?*ParJob,
    nodes_used: *u64,
) error{OutOfMemory}!bool {
    assert(start_depth <= end_depth);
    assert(end_depth <= p.fields.len);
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
            if (out.items.len >= p.max_out) return false;
            try out.append(p.gpa, word);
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
        const ok = eval_filters(p.prog, p.sc.flat[rg.start..][0..rg.len], word) orelse return false;
        if (!ok) continue;
        depth += 1;
    }
    if (job) |j| return flush_job_counters(j, &local_nodes, &local_out, p.max_nodes, p.max_out);
    return true;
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

fn run_serial_bt(p: BtParams, scratch: Allocator, fixed_word: WordVal) Err!?[]const WordVal {
    var buf: std.ArrayList(WordVal) = .empty;
    defer buf.deinit(p.gpa);
    var nodes: u64 = 0;
    if (!try bt_subtree(p, 0, p.fields.len, fixed_word, &buf, null, &nodes)) return null;
    return if (buf.items.len == 0) null else try scratch.dupe(WordVal, buf.items);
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
    return run_serial_bt(.{
        .gpa = gpa,
        .wk = wk,
        .fields = fields,
        .prog = prog,
        .ord = ord,
        .sc = sc,
        .max_nodes = max_nodes,
        .max_out = max_out,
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
    const n_tasks: u32 = @intCast(job.prefixes.len);
    while (!job.aborted.load(.acquire)) {
        const ti = job.next_task.fetchAdd(1, .monotonic);
        if (ti >= n_tasks) return;
        var nodes: u64 = 0;
        const ok = bt_subtree(
            job.p,
            job.split_depth,
            job.p.fields.len,
            job.prefixes[ti],
            &job.task_outs[ti],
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
    );
}

fn dispatch_prefixes(
    p: BtParams,
    scratch: Allocator,
    sd: usize,
    prefixes: []const WordVal,
    prefix_nodes: u64,
    workers: u32,
) Err!?[]const WordVal {
    assert(prefixes.len > 1);
    const outs = try p.gpa.alloc(std.ArrayList(WordVal), prefixes.len);
    @memset(outs, .empty);
    defer {
        for (outs) |*o| o.deinit(p.gpa);
        p.gpa.free(outs);
    }
    const wcount: u32 = @min(workers, @as(u32, @intCast(prefixes.len)));
    var job: ParJob = .{
        .p = p,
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
    var total: usize = 0;
    for (outs) |o| {
        if (total > p.max_out -| o.items.len) return null;
        total += o.items.len;
    }
    if (total == 0 or total > p.max_out) return null;
    const dst = try scratch.alloc(WordVal, total);
    var pos: usize = 0;
    for (outs) |o| {
        @memcpy(dst[pos..][0..o.items.len], o.items);
        pos += o.items.len;
    }
    assert(pos == total);
    return dst;
}

fn bt_enum_parallel_lim(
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
) Err!?[]const WordVal {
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
    };
    if (comptime worker_pool.is_single_thread_target) return run_serial_bt(p, scratch, fixed_word);
    if (workers <= 1 or fields.len < 2) return run_serial_bt(p, scratch, fixed_word);
    const sd = choose_split_depth(fields, ord, workers);
    if (sd == 0) return run_serial_bt(p, scratch, fixed_word);
    var prefixes: std.ArrayList(WordVal) = .empty;
    defer prefixes.deinit(gpa);
    var prefix_nodes: u64 = 0;
    if (!try bt_subtree(p, 0, sd, fixed_word, &prefixes, null, &prefix_nodes)) return null;
    if (prefixes.items.len == 0) return null;
    if (prefixes.items.len == 1) {
        var one: std.ArrayList(WordVal) = .empty;
        defer one.deinit(gpa);
        if (!try bt_subtree(p, sd, fields.len, prefixes.items[0], &one, null, &prefix_nodes)) {
            return null;
        }
        return if (one.items.len == 0) null else try scratch.dupe(WordVal, one.items);
    }
    return dispatch_prefixes(p, scratch, sd, prefixes.items, prefix_nodes, workers);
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

test "gpu_lower_init_par: 1w serial vs 4w parallel exact order parity" {
    const gpa = std.testing.allocator;
    const ops = [_]gpu_ir.GpuOp{
        .{ .read_field = .{ .field = .{ .offset = 0, .width = 3 }, .source = .current } },
        .{ .read_field = .{ .field = .{ .offset = 9, .width = 3 }, .source = .current } },
        .{ .int_cmp = .lt },
    };
    const prog = make_test_prog(&ops);
    const flat = [_]Filter{.{
        .ops = .{ .start = 0, .len = 3 },
        .rm = gpu_ir.word_set_field(.w64, gpu_ir.word_zero, 0, 12, 0xE07),
        .me = false,
    }};
    var rgs = [_]ir.Range{
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 0 },
        .{ .start = 0, .len = 1 },
    };
    const sc = test_sched(&flat, &rgs);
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
    );
    try std.testing.expect(ores == null);
}
