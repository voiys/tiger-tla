//! Checkpoint identity, spill recovery, FastFpSet128 zero key, and signature tests.
const std = @import("std");
const assert = std.debug.assert;
const testing = std.testing;
const types = @import("types.zig");
const value = @import("value.zig");
const cfg_parser = @import("cfg_parser.zig");
const disk_store = @import("disk_store.zig");
const test_support = @import("test_support.zig");
const general_bfs = @import("general_bfs.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const th = @import("general_bfs_test_helpers.zig");
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const Checker = general_bfs.Checker;

test "issue #3/#4: forced fp=0 spill and parallel checkpoint/recover with spilled FpSet128" {
    if (comptime disk_store.is_wasm) return;
    var tio = test_support.TmpIo.init(testing.allocator);
    defer tio.deinit();
    const root_dir = try tio.dir_path(testing.allocator);
    defer testing.allocator.free(root_dir);
    const io = tio.io();

    // 1. Single-state fp==0 spill does not lose or confuse Fp128.zero.
    {
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
        try th.parse_test_model(&m, th.parallel_wide_spec, cfg);
        m.env.ctx.io = io;
        const sdir = try std.fmt.allocPrint(testing.allocator, "{s}/zero_fp", .{root_dir});
        defer testing.allocator.free(sdir);
        var ck = try th.init_checker(&m, .{
            .workers = 1,
            .store_dir = sdir,
            .fp_spill_threshold = 1,
            .force_zero_fp = true,
        });
        defer ck.deinit();
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, res.status);
        try testing.expectEqual(@as(u64, 1), res.distinct);
        try testing.expect(ck.disk_fp != null);
        try testing.expect(try ck.disk_fp.?.contains(testing.allocator, .zero));
    }

    // 2. Parallel -store + forced spill + checkpoint at depth 3, then recover with w=1 and w=4.
    {
        const deep_spec =
            \\---- MODULE DeepSpillCkpt ----
            \\EXTENDS Naturals
            \\VARIABLES a, b, c
            \\Init == a \in 0..2 /\ b \in 0..2 /\ c \in 0..2
            \\Next ==
            \\  \/ (a < 5 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
            \\  \/ (b < 5 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
            \\  \/ (c < 5 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
            \\InvDeep == a + b + c < 10
            \\====
        ;
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvDeep\nCHECK_DEADLOCK FALSE\n";
        try th.parse_test_model(&m, deep_spec, cfg);
        m.env.ctx.io = io;
        var ref = try m.check(.{ .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, ref.status);
        try testing.expect(ref.depth >= 4);

        const ckpt_dir = try std.fmt.allocPrint(testing.allocator, "{s}/ckpt_spill", .{root_dir});
        defer testing.allocator.free(ckpt_dir);
        {
            var ck = try th.init_checker(&m, .{
                .workers = 4,
                .store_dir = ckpt_dir,
                .checkpoint_dir = ckpt_dir,
                .checkpoint_levels = 1,
                .dfid_depth = 3,
                .fp_spill_threshold = 16,
            });
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var part = try ck.result(try ck.run());
            defer part.deinit(testing.allocator);
            try testing.expectEqual(types.CheckStatus.ok, part.status);
            try testing.expect(ck.disk_fp != null and ck.disk_fp.?.spill_count > 0);
        }

        for ([_]u32{ 1, 4 }) |w| {
            const wdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/rec_w{d}",
                .{ root_dir, w },
            );
            defer testing.allocator.free(wdir);
            var res = try th.run_checker(&m, .{
                .workers = w,
                .store_dir = wdir,
                .recover_dir = ckpt_dir,
                .fp_spill_threshold = 16,
            }, 4);
            defer res.deinit(testing.allocator);
            try th.expect_results_exact(&ref, &res);
        }
    }
}

const ckpt_id_lib = "---- MODULE CkptLib ----\nEXTENDS Naturals\nBound == 4\n====\n";
const ckpt_id_main =
    \\---- MODULE CkptMain ----
    \\EXTENDS Naturals, CkptLib
    \\CONSTANT K
    \\VARIABLE x
    \\Init == x = 0
    \\Next == x < Bound + K /\ x' = x + 1
    \\Inv == x >= 0
    \\====
    \\
;
const ckpt_id_cfg = "CONSTANT K = 1\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

/// Writes `CkptMain.tla`, `CkptLib.tla` and `CkptMain.cfg` into `dir` and loads them from disk
/// exactly like the CLI (module loader + config parser), so EXTENDS resolution is real.
fn load_ckpt_id_model(
    m: *th.Model,
    io: std.Io,
    dir: []const u8,
    files: [3][]const u8,
) !void {
    assert(!m.started);
    assert(dir.len > 0);
    const gpa = testing.allocator;
    var cwd = std.Io.Dir.cwd();
    try @import("mem_util.zig").ensure_dir_path(io, dir);
    const names = [3][]const u8{ "CkptMain.tla", "CkptLib.tla", "CkptMain.cfg" };
    for (names, files) |name, text| {
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(path);
        try cwd.writeFile(io, .{ .sub_path = path, .data = text });
    }
    const main_path = try std.fs.path.join(gpa, &.{ dir, names[0] });
    defer gpa.free(main_path);
    var loaded: @import("module_loader.zig").Loaded = .{};
    defer loaded.deinit(gpa);
    var diag: @import("module_loader.zig").LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    try @import("module_loader.zig").load_diag_opts(
        gpa,
        io,
        &m.strings,
        &m.store,
        main_path,
        &loaded,
        &diag,
        .{},
    );
    try cfg_parser.parse(gpa, &m.strings, files[2], &m.cfg);
    try m.start(loaded.root);
    m.env.ctx.io = io;
}

fn run_ckpt_id_checker(m: *th.Model, opts: types.CheckOptions) !types.CheckResult {
    assert(m.started);
    assert(opts.workers >= 1);
    var ck = try Checker.init(testing.allocator, &m.env, opts, false, false, null);
    defer ck.deinit();
    return ck.result(try ck.run());
}

test "checkpoint identity: edited invariant, constant, or imported operator rejects recovery" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const root = try tio.dir_path(gpa);
    defer gpa.free(root);
    const io = tio.io();
    const base_files = [3][]const u8{ ckpt_id_main, ckpt_id_lib, ckpt_id_cfg };
    const ckpt_dir = try std.fs.path.join(gpa, &.{ root, "ckpt" });
    defer gpa.free(ckpt_dir);
    var full_distinct: u64 = 0;
    {
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const dir = try std.fs.path.join(gpa, &.{ root, "base" });
        defer gpa.free(dir);
        try load_ckpt_id_model(&m, io, dir, base_files);
        var full = try m.check(.{});
        defer full.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, full.status);
        full_distinct = full.distinct;
        var part = try run_ckpt_id_checker(&m, .{
            .workers = 1,
            .checkpoint_dir = ckpt_dir,
            .checkpoint_levels = 1,
            .dfid_depth = 3,
        });
        defer part.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, part.status);
        try testing.expect(part.distinct < full.distinct);
    }
    // (b) The identical model (freshly loaded) resumes with a different worker count.
    for ([_]u32{ 1, 4 }) |w| {
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const dir = try std.fmt.allocPrint(gpa, "{s}/same_w{d}", .{ root, w });
        defer gpa.free(dir);
        try load_ckpt_id_model(&m, io, dir, base_files);
        var res = try run_ckpt_id_checker(&m, .{ .workers = w, .recover_dir = ckpt_dir });
        defer res.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, res.status);
        try testing.expectEqual(full_distinct, res.distinct);
    }
    try expect_ckpt_id_variants_rejected(io, root, ckpt_dir);
}

/// (a) Each edit changes only text the old 4-field signature ignored (same variables and
/// predicate counts), so a stale checkpoint used to be accepted.
fn expect_ckpt_id_variants_rejected(io: std.Io, root: []const u8, ckpt_dir: []const u8) !void {
    assert(root.len > 0);
    assert(ckpt_dir.len > 0);
    const gpa = testing.allocator;
    const inv_main = try std.mem.replaceOwned(u8, gpa, ckpt_id_main, "x >= 0", "x > 0");
    defer gpa.free(inv_main);
    const lib_edit = try std.mem.replaceOwned(u8, gpa, ckpt_id_lib, "Bound == 4", "Bound == 9");
    defer gpa.free(lib_edit);
    const cfg_edit = try std.mem.replaceOwned(u8, gpa, ckpt_id_cfg, "K = 1", "K = 2");
    defer gpa.free(cfg_edit);
    const variants = [_][3][]const u8{
        .{ inv_main, ckpt_id_lib, ckpt_id_cfg },
        .{ ckpt_id_main, lib_edit, ckpt_id_cfg },
        .{ ckpt_id_main, ckpt_id_lib, cfg_edit },
    };
    for (variants, 0..) |files, vi| {
        var m: th.Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const dir = try std.fmt.allocPrint(gpa, "{s}/variant{d}", .{ root, vi });
        defer gpa.free(dir);
        try load_ckpt_id_model(&m, io, dir, files);
        var res = try run_ckpt_id_checker(&m, .{ .workers = 2, .recover_dir = ckpt_dir });
        defer res.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, res.status);
        try testing.expect(std.mem.indexOf(u8, res.message.?, "SignatureMismatch") != null);
    }
    // Sanity: the edited invariant really is violated in state 1 on a fresh run.
    var m: th.Model = undefined;
    _ = try m.init();
    defer m.deinit();
    const dir = try std.fmt.allocPrint(gpa, "{s}/variant_fresh", .{root});
    defer gpa.free(dir);
    try load_ckpt_id_model(&m, io, dir, .{ inv_main, ckpt_id_lib, ckpt_id_cfg });
    var fresh = try m.check(.{});
    defer fresh.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, fresh.status);
    try testing.expectEqual(@as(u32, 1), fresh.depth);
}

test "FastFpSet128 tracks (0, 0) via has_zero without aliasing (1, 0) across growth" {
    var set = try FastFpSet128.init(testing.allocator, 16);
    defer set.deinit(testing.allocator);

    const zero = value.Fp128.zero;
    const one: value.Fp128 = .{ .lo = 1, .hi = 0 };
    try testing.expect(!set.contains(zero));
    try testing.expect(!set.contains(one));
    try testing.expectEqual(@as(u32, 0), set.count());

    try testing.expect(try set.insert(testing.allocator, zero));
    try testing.expect(set.contains(zero));
    try testing.expect(!set.contains(one));
    try testing.expectEqual(@as(u32, 1), set.count());

    try testing.expect(try set.insert(testing.allocator, one));
    try testing.expect(set.contains(zero));
    try testing.expect(set.contains(one));
    try testing.expectEqual(@as(u32, 2), set.count());

    try testing.expect(!(try set.insert(testing.allocator, zero)));
    try testing.expect(!(try set.insert(testing.allocator, one)));
    try testing.expect(try set.put(testing.allocator, zero));
    try testing.expect(try set.put(testing.allocator, one));
    try testing.expectEqual(@as(u32, 2), set.count());

    var i: u64 = 2;
    while (i < 96) : (i += 1) {
        const k: value.Fp128 = .{ .lo = i, .hi = i * 17 };
        try testing.expect(try set.insert(testing.allocator, k));
    }
    try testing.expectEqual(@as(u32, 96), set.count());
    try testing.expect(set.contains(zero));
    try testing.expect(set.contains(one));
    try testing.expect(!(try set.insert(testing.allocator, zero)));
    try testing.expect(!(try set.insert(testing.allocator, one)));

    try set.ensureTotalCapacity(testing.allocator, 256);
    try testing.expect(set.contains(zero));
    try testing.expect(set.contains(one));
    try testing.expectEqual(@as(u32, 96), set.count());

    set.clear();
    try testing.expectEqual(@as(u32, 0), set.count());
    try testing.expect(!set.contains(zero));
    try testing.expect(!set.contains(one));
    try testing.expect(try set.insert(testing.allocator, zero));
    try testing.expect(try set.insert(testing.allocator, one));
    try testing.expectEqual(@as(u32, 2), set.count());
}

test "checkpoint rejects liveness/graph runs with config_error" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const ckpt_dir = try tio.join(gpa, "ckpt");
    defer gpa.free(ckpt_dir);
    const io = tio.io();

    const live_spec =
        \\---- MODULE LiveCkpt ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Prop == <>(x = 2)
        \\====
    ;
    var lm: th.Model = undefined;
    try th.open_model(&lm, live_spec, "INIT Init\nNEXT Next\nPROPERTY Prop\n");
    defer lm.deinit();
    lm.env.ctx.io = io;

    var rec_res = try lm.check(.{ .recover_dir = ckpt_dir });
    defer rec_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, rec_res.status);
    try testing.expect(rec_res.message != null);

    var save_res = try lm.check(.{ .checkpoint_dir = ckpt_dir, .checkpoint_levels = 1 });
    defer save_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, save_res.status);
    try testing.expect(save_res.message != null);

    // Passing only checkpoint_dir (-metadir without checkpoint_mins/levels) stays allowed.
    var metadir_res = try lm.check(.{ .checkpoint_dir = ckpt_dir, .check_deadlock = false });
    defer metadir_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, metadir_res.status);

    var sm: th.Model = undefined;
    _ = try sm.init();
    defer sm.deinit();
    const safe_spec =
        \\---- MODULE GraphCkpt ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1
        \\====
    ;
    try th.parse_test_model(&sm, safe_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    sm.env.ctx.io = io;

    var grec = try sm.check(.{ .record_graph = true, .recover_dir = ckpt_dir });
    defer grec.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, grec.status);
}

test "checkpoint signature enforces continue_on_error, options, and valid header counts" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    var tio = test_support.TmpIo.init(gpa);
    defer tio.deinit();
    const ckpt_dir = try tio.join(gpa, "ckpt");
    defer gpa.free(ckpt_dir);
    const io = tio.io();

    const spec =
        \\---- MODULE CkptContinue ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Inv == x <= 2
        \\====
    ;
    var m: th.Model = undefined;
    try th.open_model(&m, spec, test_support.cfg_init_next_inv);
    defer m.deinit();
    m.env.ctx.io = io;

    // A deadlock exists on x = 2 when not running with -continue.
    var no_cont = try m.check(.{});
    defer no_cont.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, no_cont.status);

    // Save completed checkpoint with -continue (which disables deadlock checking).
    var cont_save = try run_ckpt_id_checker(&m, .{
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
        .continue_on_error = true,
    });
    defer cont_save.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, cont_save.status);

    // Recovering that checkpoint without -continue must reject the incompatible signature.
    var bad_cont = try run_ckpt_id_checker(&m, .{ .recover_dir = ckpt_dir });
    defer bad_cont.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_cont.status);
    try testing.expect(std.mem.indexOf(u8, bad_cont.message.?, "SignatureMismatch") != null);

    // Mismatched fp_index or simulation seed/aril must also be rejected.
    var bad_fp = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
        .fp_index = 1,
    });
    defer bad_fp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_fp.status);
    try testing.expect(std.mem.indexOf(u8, bad_fp.message.?, "SignatureMismatch") != null);

    var bad_seed = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
        .sim_seed_set = true,
        .sim_seed = 42,
        .sim_aril = 7,
    });
    defer bad_seed.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_seed.status);
    try testing.expect(std.mem.indexOf(u8, bad_seed.message.?, "SignatureMismatch") != null);

    // Matching options succeed, whereas corrupt header counts (head > total) fail cleanly.
    var good = try run_ckpt_id_checker(&m, .{ .recover_dir = ckpt_dir, .continue_on_error = true });
    defer good.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, good.status);

    const payload = try disk_store.read_verified_file(
        gpa,
        io,
        ckpt_dir,
        "checkpoint.tgrd",
        .checkpoint,
    );
    defer gpa.free(payload);
    const total = std.mem.readInt(u32, payload[49..53], .little);
    std.mem.writeInt(u32, payload[45..49], total + 1, .little);
    try disk_store.write_atomic_file(gpa, io, ckpt_dir, "checkpoint.tgrd", .checkpoint, payload);

    var bad_hdr = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
    });
    defer bad_hdr.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_hdr.status);
    try testing.expect(std.mem.indexOf(u8, bad_hdr.message.?, "CorruptData") != null);
}
