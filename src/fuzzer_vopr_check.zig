//! VOPR++ oracles: tier, parallel, auto-symmetry, store and TLC agreement.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const pipeline = tiger_tla.pipeline;
const Allocator = std.mem.Allocator;
const Writer = std.Io.Writer;
const CheckStatus = types.CheckStatus;
const fuzzer_check = @import("fuzzer_check.zig");
const fuzzer_plan = @import("fuzzer_plan.zig");
const fuzzer_vopr_gen = @import("fuzzer_vopr_gen.zig");

const Tlc = fuzzer_check.Tlc;
const delete_case_dir_seed = fuzzer_check.delete_case_dir_seed;
const run_tlc_raw = fuzzer_check.run_tlc_raw;
const Buffers = fuzzer_plan.Buffers;
const Config = fuzzer_plan.Config;
const VoprPlusCase = fuzzer_vopr_gen.VoprPlusCase;
const VoprPlusStats = fuzzer_vopr_gen.VoprPlusStats;
const generate_vopr_plus = fuzzer_vopr_gen.generate_vopr_plus;

fn vp_same_result(a: *const types.CheckResult, b: *const types.CheckResult) bool {
    assert(a.distinct <= a.generated or a.generated == 0);
    assert(b.distinct <= b.generated or b.generated == 0);
    return a.status == b.status and a.generated == b.generated and
        a.distinct == b.distinct and a.depth == b.depth;
}

fn vp_check_tiers(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
    used_bp: *bool,
) ?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    assert(ref.status == .ok or ref.status == .invariant or
        ref.status == .deadlock or ref.status == .property);
    var cmp = pipeline.check_buffers_outcome(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .compare_tiers,
    });
    defer cmp.result.deinit(gpa);
    if (cmp.tier_mismatch) return "VOPR++: Tier 1 and Tier 2 disagree (.compare_tiers)";
    if (!vp_same_result(&cmp.result, ref)) return "VOPR++: .compare_tiers disagrees with general";
    var auto_res = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer auto_res.deinit(gpa);
    if (!vp_same_result(&auto_res, ref)) return "VOPR++: .auto disagrees with general";
    used_bp.* = cmp.result.used_bitpack or auto_res.used_bitpack;
    return null;
}

fn vp_check_parallel(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
    used_bp: bool,
) ?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    assert(ref.distinct <= ref.generated or ref.generated == 0);
    var w4 = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 4,
        .tier_mode = .force_general,
    });
    defer w4.deinit(gpa);
    if (w4.status != ref.status) return "VOPR++: -workers 4 general verdict disagrees with w=1";
    if ((ref.status == .ok or ref.status == .property) and !vp_same_result(&w4, ref)) {
        return "VOPR++: -workers 4 general counts/depth disagree with w=1";
    }
    if (used_bp) {
        var bp4 = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
            .workers = 4,
            .tier_mode = .auto,
        });
        defer bp4.deinit(gpa);
        if (bp4.status != ref.status) return "VOPR++: -workers 4 bitpack verdict disagrees";
        if ((ref.status == .ok or ref.status == .property) and !vp_same_result(&bp4, ref)) {
            return "VOPR++: -workers 4 bitpack counts/depth disagree";
        }
    }
    return null;
}

fn vp_check_auto_sym(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
    sym_on: *bool,
) ?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    assert(ref.distinct <= ref.generated or ref.generated == 0);
    var asym = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .auto,
        .auto_symmetry = true,
    });
    defer asym.deinit(gpa);
    if (asym.status != ref.status) return "VOPR++: --auto-symmetry verdict disagrees with general";
    if (asym.auto_sym_active) {
        sym_on.* = true;
        if (ref.status == .ok and asym.distinct > ref.distinct) {
            return "VOPR++: --auto-symmetry visited more states than unreduced";
        }
    } else if (!vp_same_result(&asym, ref)) {
        return "VOPR++: --auto-symmetry fallback disagrees with general";
    }
    return null;
}

fn vp_check_disk(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    work_dir: []const u8,
    ref: *const types.CheckResult,
) !?[]const u8 {
    assert(case.tla.len > 0);
    assert(work_dir.len > 0);
    assert(ref.distinct <= ref.generated or ref.generated == 0);
    var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sdir = try std.fmt.bufPrint(&pbuf, "{s}/vp-disk-{d}", .{ work_dir, case.seed });
    const cwd = std.Io.Dir.cwd();
    defer cwd.deleteTree(io, sdir) catch {};
    var disk = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
        .store_dir = sdir,
        .fp_spill_threshold = 16,
    });
    defer disk.deinit(gpa);
    if (!vp_same_result(&disk, ref)) return "VOPR++: -store disagrees with RAM general";
    return null;
}

fn vp_check_tlc(
    gpa: Allocator,
    io: std.Io,
    tlc: *const Tlc,
    case: *const VoprPlusCase,
    ref: *const types.CheckResult,
) !?[]const u8 {
    assert(std.fs.path.isAbsolute(tlc.path));
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    const t = try run_tlc_raw(gpa, io, tlc, case.seed, case.tla, case.cfg);
    var why: ?[]const u8 = null;
    if (t.exit_code != ref.exit_code()) {
        why = "VOPR++: exit code differs from Java TLC";
    } else if (t.initial_violation) {
        if (ref.status != .invariant or ref.depth != 1) {
            why = "VOPR++: Java TLC failed an initial state";
        }
    } else if (t.generated == null or t.distinct == null or t.depth == null) {
        why = "VOPR++: Java TLC printed no state counts or depth";
    } else if (t.depth.? != ref.depth) {
        why = "VOPR++: search depth differs from Java TLC";
    } else if (ref.status == .ok or ref.status == .property) {
        if (t.distinct.? != ref.distinct) {
            why = "VOPR++: distinct states differ from Java TLC";
        } else if (t.generated.? != ref.generated) {
            why = "VOPR++: generated states differ from Java TLC";
        }
    }
    if (why == null) try delete_case_dir_seed(io, tlc, case.seed);
    return why;
}

pub fn check_vopr_plus_case(
    gpa: Allocator,
    io: std.Io,
    case: *const VoprPlusCase,
    work_dir: []const u8,
    tlc_opt: ?*const Tlc,
    stats: *VoprPlusStats,
) !?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    assert(work_dir.len > 0);
    var ref = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer ref.deinit(gpa);
    switch (ref.status) {
        .ok, .invariant, .deadlock, .property => {},
        else => return "VOPR++: engine failed on valid generated spec",
    }
    var used_bp = false;
    if (vp_check_tiers(gpa, io, case, &ref, &used_bp)) |w| return w;
    if (vp_check_parallel(gpa, io, case, &ref, used_bp)) |w| return w;
    var sym_on = false;
    if (vp_check_auto_sym(gpa, io, case, &ref, &sym_on)) |w| return w;
    if (try vp_check_disk(gpa, io, case, work_dir, &ref)) |w| return w;
    if (tlc_opt) |tlc| {
        if (try vp_check_tlc(gpa, io, tlc, case, &ref)) |w| return w;
    }
    stats.record(case, &ref, used_bp, sym_on, tlc_opt != null);
    return null;
}

fn tlc_sampled_for(total: u32, tlc_max: u32, has_tlc: bool, index: u32, done: u32) bool {
    assert(index < total);
    assert(done <= tlc_max);
    if (!has_tlc or done >= tlc_max) return false;
    var stride = @max(total / @max(tlc_max, 1), 1);
    if (stride > 1 and stride % 2 == 0) stride += 1;
    return index % stride == 0;
}

fn print_vopr_plus_summary(w: *Writer, config: *const Config, s: *const VoprPlusStats) !void {
    assert(s.cases == config.vopr_plus_iters);
    assert(s.disk_checks == s.cases);
    assert(s.w4_checks == s.cases);
    try w.print(
        "vopr-plus: {d} cases from seed {d}: 0 mismatches, 0 leaks " ++
            "(distinct total {d}, bitpack {d}, auto-sym active {d}, disk {d}, w=4 {d}, tlc {d})\n",
        .{
            s.cases,           config.seed,   s.total_distinct, s.bitpack_hits,
            s.auto_sym_active, s.disk_checks, s.w4_checks,      s.tlc_checks,
        },
    );
    try w.print(
        "  families: rec-except {d}, seq-subset {d}, bags {d}, sym {d}, auto-sym {d}, live {d}\n",
        .{
            s.families[0], s.families[1], s.families[2],
            s.families[3], s.families[4], s.families[5],
        },
    );
    try w.print(
        "  features: SYMMETRY {d}, VIEW {d}, ACTION_CONSTRAINT {d}, WF/SF liveness {d}\n",
        .{ s.with_symmetry, s.with_view, s.with_action_constraint, s.with_liveness },
    );
    try w.print(
        "  verdicts: ok {d}, invariant {d}, deadlock {d}, property {d}\n",
        .{
            s.statuses[@backingInt(CheckStatus.ok)],
            s.statuses[@backingInt(CheckStatus.invariant)],
            s.statuses[@backingInt(CheckStatus.deadlock)],
            s.statuses[@backingInt(CheckStatus.property)],
        },
    );
}

pub fn fuzz_vopr_plus(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.vopr_plus_iters > 0);
    assert(config.vopr_plus_iters < 1 << 31);
    var stats: VoprPlusStats = .{};
    const tlc: Tlc = .{ .path = config.tlc_path orelse "/", .work_dir = config.work_dir };
    var index: u32 = 0;
    while (index < config.vopr_plus_iters) : (index += 1) {
        const case = try generate_vopr_plus(bufs, config.seed +% index);
        const sampled = tlc_sampled_for(
            config.vopr_plus_iters,
            config.tlc_max,
            config.tlc_path != null,
            index,
            stats.tlc_checks,
        );
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const tlc_opt: ?*const Tlc = if (sampled) &tlc else null;
        const why_opt = check_vopr_plus_case(
            debug.allocator(),
            io,
            &case,
            config.work_dir,
            tlc_opt,
            &stats,
        ) catch |err| {
            _ = debug.deinit();
            try out.print("vopr-plus: seed {d}: oracle error: {s}\n", .{
                case.seed, @errorName(err),
            });
            return err;
        };
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "VOPR++ leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nVOPR++ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
        if (config.dump) try out.print("{s}{s}\n", .{ case.tla, case.cfg });
    }
    try print_vopr_plus_summary(out, config, &stats);
    return true;
}
