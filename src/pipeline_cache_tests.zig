//! End-to-end pipeline tests for Stage 1/2 cache isolation, hashing, and invalidation.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const build_options = @import("build_options");
const cache = @import("cache.zig");
const pipeline = @import("pipeline.zig");
const core_tests = @import("pipeline_core_tests.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");

const cache_build_version = build_options.version;
const check_buffers = pipeline.check_buffers;
const fairness_spec_head = core_tests.fairness_spec_head;
const fairness_cfg = core_tests.fairness_cfg;

pub fn cache_dir_has_stage2(io: std.Io, dir: std.Io.Dir) !bool {
    return (try count_cache_entries_with_prefix(io, dir, "cache_dir", "s2_")) > 0;
}

pub fn init_tmp_cache_dir(
    gpa: std.mem.Allocator,
    io: std.Io,
    tio: *test_support.TmpIo,
    sub: []const u8,
) ![]u8 {
    assert(sub.len > 0);
    assert(!std.fs.path.isAbsolute(sub));
    try tio.tmp.dir.createDirPath(io, sub);
    const path = try tio.join(gpa, sub);
    assert(path.len > sub.len);
    return path;
}

fn count_cache_entries_with_prefix(
    io: std.Io,
    dir: std.Io.Dir,
    sub: []const u8,
    prefix: []const u8,
) !u32 {
    assert(sub.len > 0);
    assert(prefix.len > 0);
    var cdir = try dir.openDir(io, sub, .{ .iterate = true });
    defer cdir.close(io);
    var it = cdir.iterate();
    var count: u32 = 0;
    while (try it.next(io)) |e| {
        if (std.mem.startsWith(u8, e.name, prefix)) count += 1;
    }
    return count;
}

test "pipeline: -continue does not contaminate Stage 2 verified markers" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const cache_path = try init_tmp_cache_dir(gpa, io, &tio, "cache_dir");
    defer gpa.free(cache_path);

    const tla =
        \\---- MODULE ToggleContinue ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Wide == x \in 0..2
        \\Tight == x \in 0..0
        \\====
    ;
    const cfg_tight = "INIT Init\nNEXT Next\nINVARIANT Tight\n";
    const cfg_wide = "INIT Init\nNEXT Next\nINVARIANT Wide\n";
    const cfg_both = "INIT Init\nNEXT Next\nINVARIANT Wide\nINVARIANT Tight\n";

    // 1. Cold -continue run with violated Tight must NOT write Stage 2 or vf_ marker for Tight.
    var r1 = check_buffers(gpa, io, tla, cfg_tight, .{
        .use_cache = true,
        .cache_dir = cache_path,
        .continue_on_error = true,
    });
    defer r1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(
        @as(u32, 0),
        try count_cache_entries_with_prefix(io, tio.tmp.dir, "cache_dir", "s2_"),
    );
    try testing.expectEqual(
        @as(u32, 0),
        try count_cache_entries_with_prefix(io, tio.tmp.dir, "cache_dir", "vf_"),
    );
    const mods = [_]cache.ModuleSlice{.{ .name = "ToggleContinue", .bytes = tla }};
    const keys_tight = try cache.compute_keys(gpa, &.{
        .build_version = cache_build_version,
        .modules = &mods,
        .cfg_bytes = cfg_tight,
    });
    const digs_tight = try cache.compute_invariant_digests(gpa, &.{
        .build_version = cache_build_version,
        .modules = &mods,
        .cfg_bytes = cfg_tight,
    });
    defer cache.free_invariant_digests(gpa, digs_tight);
    try testing.expectEqual(@as(usize, 1), digs_tight.len);
    try testing.expect(
        !(try cache.has_verified(gpa, io, cache_path, keys_tight.stage2, digs_tight[0].digest)),
    );

    // 2. Normal run with Wide writes the Stage 2 snapshot via the general tier.
    var r2 = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = cache_path,
    });
    defer r2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 2), r2.distinct);
    try testing.expect(try cache_dir_has_stage2(io, tio.tmp.dir));

    // 3. Normal run with Wide + Tight must detect Tight violation (not skip via Run 1).
    var r3 = check_buffers(gpa, io, tla, cfg_both, .{
        .use_cache = true,
        .cache_dir = cache_path,
    });
    defer r3.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r3.status);
    try testing.expectEqualStrings("Tight", r3.violated_name.?);
}

test "pipeline: --cache bypasses loadTrace, recover, checkpoint, and dumps" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    try tio.tmp.dir.createDirPath(io, "c_main");
    try tio.tmp.dir.createDirPath(io, "c_tf");
    try tio.tmp.dir.createDirPath(io, "c_ft");
    try tio.tmp.dir.createDirPath(io, "c_inv");
    try tio.tmp.dir.createDirPath(io, "ckpt");
    try tio.write_file("trace.json", "{\"state\":[{\"x\":0}]}");

    const c_main = try tio.join(gpa, "c_main");
    defer gpa.free(c_main);
    const c_tf = try tio.join(gpa, "c_tf");
    defer gpa.free(c_tf);
    const c_ft = try tio.join(gpa, "c_ft");
    defer gpa.free(c_ft);
    const c_inv = try tio.join(gpa, "c_inv");
    defer gpa.free(c_inv);
    const ckpt_dir = try tio.join(gpa, "ckpt");
    defer gpa.free(ckpt_dir);
    const trace_path = try tio.join(gpa, "trace.json");
    defer gpa.free(trace_path);
    const missing_trace = try tio.join(gpa, "nope.json");
    defer gpa.free(missing_trace);
    const missing_rec = try tio.join(gpa, "nope_ckpt");
    defer gpa.free(missing_rec);
    const dump_txt = try tio.join(gpa, "states.dump");
    defer gpa.free(dump_txt);
    const dump_dot = try tio.join(gpa, "states.dot");
    defer gpa.free(dump_dot);
    const trace_out = try tio.join(gpa, "ce.json");
    defer gpa.free(trace_out);

    const tla =
        \\---- MODULE CacheBypass ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 2)
        \\Wide == x \in 0..2
        \\SafeOnPrefix == x <= 1
        \\====
    ;
    const cfg_wide = "INIT Init\nNEXT Next\nINVARIANT Wide\nCHECK_DEADLOCK FALSE\n";
    const cfg_one = "INIT Init\nNEXT Next\nINVARIANT SafeOnPrefix\nCHECK_DEADLOCK FALSE\n";

    // Warm normal pass, then nonexistent -loadTrace must still return .config_error.
    var warm = check_buffers(gpa, io, tla, cfg_wide, .{ .use_cache = true, .cache_dir = c_main });
    defer warm.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, warm.status);
    try testing.expectEqual(@as(u64, 3), warm.distinct);

    var bad_lt = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .load_trace_format = .json,
        .load_trace_path = missing_trace,
    });
    defer bad_lt.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, bad_lt.status);

    // Trace-constrained vs full search in both orders (never collide via Stage 1 or Stage 2).
    var tf_trace = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_tf,
        .load_trace_format = .json,
        .load_trace_path = trace_path,
    });
    defer tf_trace.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, tf_trace.status);
    try testing.expectEqual(@as(u64, 1), tf_trace.distinct);

    var tf_full = check_buffers(gpa, io, tla, cfg_one, .{ .use_cache = true, .cache_dir = c_tf });
    defer tf_full.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, tf_full.status);

    var ft_full = check_buffers(gpa, io, tla, cfg_one, .{ .use_cache = true, .cache_dir = c_ft });
    defer ft_full.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, ft_full.status);

    var ft_trace = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_ft,
        .load_trace_format = .json,
        .load_trace_path = trace_path,
    });
    defer ft_trace.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ft_trace.status);
    try testing.expectEqual(@as(u64, 1), ft_trace.distinct);

    // Warm cache must NOT bypass recovery, checkpointing, or state/dot/trace dumps.
    var rec_fail = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .recover_dir = missing_rec,
    });
    defer rec_fail.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rec_fail.status);

    var ckpt_ok = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
    });
    defer ckpt_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ckpt_ok.status);
    const ckpt_bytes = try tio.tmp.dir.readFileAlloc(
        io,
        "ckpt/checkpoint.tgrd",
        gpa,
        .limited(1024 * 1024),
    );
    defer gpa.free(ckpt_bytes);
    try testing.expect(ckpt_bytes.len > 0);

    var dtxt_ok = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .dump_path = dump_txt,
    });
    defer dtxt_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, dtxt_ok.status);
    const dtxt = try tio.tmp.dir.readFileAlloc(io, "states.dump", gpa, .limited(65536));
    defer gpa.free(dtxt);
    try testing.expect(std.mem.indexOf(u8, dtxt, "State 1:") != null);

    var ddot_ok = check_buffers(gpa, io, tla, cfg_wide, .{
        .use_cache = true,
        .cache_dir = c_main,
        .dump_path = dump_dot,
        .dump_dot = true,
    });
    defer ddot_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ddot_ok.status);
    const ddot = try tio.tmp.dir.readFileAlloc(io, "states.dot", gpa, .limited(65536));
    defer gpa.free(ddot);
    try testing.expect(std.mem.indexOf(u8, ddot, "digraph StateGraph") != null);

    var inv_warm = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_inv,
    });
    defer inv_warm.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, inv_warm.status);

    const dump_specs = [_]types.DumpTraceSpec{.{ .format = .json, .path = trace_out }};
    var inv_dump = check_buffers(gpa, io, tla, cfg_one, .{
        .use_cache = true,
        .cache_dir = c_inv,
        .dump_traces = &dump_specs,
    });
    defer inv_dump.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, inv_dump.status);
    const ce_bytes = try tio.tmp.dir.readFileAlloc(io, "ce.json", gpa, .limited(65536));
    defer gpa.free(ce_bytes);
    try testing.expect(std.mem.indexOf(u8, ce_bytes, "counterexample") != null);
}

test "pipeline: check_buffers hashes actual source and cfg bytes across cache runs" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const cache_path = try init_tmp_cache_dir(gpa, io, &tio, "cache_dir");
    defer gpa.free(cache_path);
    const opts: types.CheckOptions = .{ .use_cache = true, .cache_dir = cache_path };

    const tla_a =
        \\---- MODULE BufCache ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 1 /\ x' = x + 1
        \\Wide == x \in 0..1
        \\Tight == x = 0
        \\====
    ;
    const tla_b =
        \\---- MODULE BufCache ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Wide == x \in 0..1
        \\Tight == x = 0
        \\====
    ;
    const cfg_wide = "INIT Init\nNEXT Next\nINVARIANT Wide\nCHECK_DEADLOCK FALSE\n";
    const cfg_tight = "INIT Init\nNEXT Next\nINVARIANT Tight\nCHECK_DEADLOCK FALSE\n";

    var r_wide = check_buffers(gpa, io, tla_a, cfg_wide, opts);
    defer r_wide.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_wide.status);

    var r_tight = check_buffers(gpa, io, tla_a, cfg_tight, opts);
    defer r_tight.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r_tight.status);

    var r_next = check_buffers(gpa, io, tla_b, cfg_wide, opts);
    defer r_next.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r_next.status);
}

test "pipeline: cache distinguishes workers, seed, fp_index, aril, and preserves liveness" {
    if (comptime cache.is_wasm) return;
    const gpa = testing.allocator;
    const io = testing.io;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    for ([_][]const u8{ "cw", "cs", "ca", "cl" }) |sub| try tio.tmp.dir.createDirPath(io, sub);
    const cw = try tio.join(gpa, "cw");
    defer gpa.free(cw);
    const cs = try tio.join(gpa, "cs");
    defer gpa.free(cs);
    const ca = try tio.join(gpa, "ca");
    defer gpa.free(ca);
    const cl = try tio.join(gpa, "cl");
    defer gpa.free(cl);

    // 1. workers = 1 vs 2 observable via TLCGet("config").worker.
    const w_tla =
        \\---- MODULE CfgWorkers ----
        \\EXTENDS TLC
        \\VARIABLE x
        \\Init == x = TLCGet("config").worker
        \\Next == UNCHANGED x
        \\Inv == x = 1
        \\====
    ;
    const w_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var w1 = check_buffers(gpa, io, w_tla, w_cfg, .{
        .use_cache = true,
        .cache_dir = cw,
        .workers = 1,
    });
    defer w1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, w1.status);
    var w2 = check_buffers(gpa, io, w_tla, w_cfg, .{
        .use_cache = true,
        .cache_dir = cw,
        .workers = 2,
    });
    defer w2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, w2.status);

    // 2. seed and fp_index observable via TLCGet("config").seed / fingerprint.
    const sf_tla =
        \\---- MODULE CfgSeedFp ----
        \\EXTENDS TLC
        \\VARIABLES x, y
        \\Init == x = TLCGet("config").seed /\ y = TLCGet("config").fingerprint
        \\Next == UNCHANGED <<x, y>>
        \\Inv == x = "11" /\ y = "0"
        \\====
    ;
    const sf_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var sf1 = check_buffers(gpa, io, sf_tla, sf_cfg, .{
        .use_cache = true,
        .cache_dir = cs,
        .sim_seed_set = true,
        .sim_seed = 11,
        .fp_index = 0,
    });
    defer sf1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, sf1.status);

    var sf_seed = check_buffers(gpa, io, sf_tla, sf_cfg, .{
        .use_cache = true,
        .cache_dir = cs,
        .sim_seed_set = true,
        .sim_seed = 22,
        .fp_index = 0,
    });
    defer sf_seed.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, sf_seed.status);

    var sf_fp = check_buffers(gpa, io, sf_tla, sf_cfg, .{
        .use_cache = true,
        .cache_dir = cs,
        .sim_seed_set = true,
        .sim_seed = 11,
        .fp_index = 1,
    });
    defer sf_fp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, sf_fp.status);

    // 3. sim_aril produces distinct Stage 1 cache entries (no collision).
    const aril_tla =
        \\---- MODULE CfgAril ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = RandomElement(1..1000)
        \\Next == UNCHANGED x
        \\Inv == x >= 1
        \\====
    ;
    const aril_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var ar1 = check_buffers(gpa, io, aril_tla, aril_cfg, .{
        .use_cache = true,
        .cache_dir = ca,
        .sim_seed_set = true,
        .sim_seed = 7,
        .sim_aril = 1,
    });
    defer ar1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ar1.status);
    try testing.expectEqual(
        @as(u32, 1),
        try count_cache_entries_with_prefix(io, tio.tmp.dir, "ca", "s1_"),
    );
    var ar2 = check_buffers(gpa, io, aril_tla, aril_cfg, .{
        .use_cache = true,
        .cache_dir = ca,
        .sim_seed_set = true,
        .sim_seed = 7,
        .sim_aril = 2,
    });
    defer ar2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, ar2.status);
    try testing.expectEqual(
        @as(u32, 2),
        try count_cache_entries_with_prefix(io, tio.tmp.dir, "ca", "s1_"),
    );

    // 4. Cached liveness counterexample preserves loop_to and structured metadata.
    const live_tla = fairness_spec_head ++
        "Spec == Init /\\ [][Next]_vars /\\ WF_vars(Toggle) /\\ WF_vars(Win)\n====\n";
    const live_opts: types.CheckOptions = .{ .use_cache = true, .cache_dir = cl };
    var lc1 = check_buffers(gpa, io, live_tla, fairness_cfg, live_opts);
    defer lc1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.property, lc1.status);
    try testing.expect(lc1.loop_to != null and lc1.loop_to.? >= 0);

    var lc2 = check_buffers(gpa, io, live_tla, fairness_cfg, live_opts);
    defer lc2.deinit(gpa);
    try testing.expectEqual(lc1.status, lc2.status);
    try testing.expectEqual(lc1.loop_to, lc2.loop_to);
    try testing.expectEqual(lc1.outdegree, lc2.outdegree);
    try testing.expectEqual(lc1.used_bitpack, lc2.used_bitpack);
    try testing.expectEqualStrings(lc1.violated_name.?, lc2.violated_name.?);
    try testing.expectEqualStrings(lc1.trace_text.?, lc2.trace_text.?);
}
