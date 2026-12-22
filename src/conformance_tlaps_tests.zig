//! TLAPS-Bench-style integration conformance tests covering:
//!   1. Multi-level INSTANCE ... WITH ... + shadowed LET / LOCAL definitions.
//!   2. Refinement mappings (PROPERTY RefSpec with state-function substitutions + stuttering).
//!   3. PlusCal end-to-end (multi-process, procedure/call/return, either/or, with, fairness).
//!   4. Fairness & liveness (SF_/WF_, <>[]A / []<>A, fairness over INSTANCE-substituted vars).

const std = @import("std");
const assert = std.debug.assert;
const api = @import("api.zig");
const pcal = @import("pcal/mod.zig");

const testing = std.testing;
const Allocator = std.mem.Allocator;

fn read_src(gpa: Allocator, path: []const u8) ![]u8 {
    assert(path.len > 0);
    return std.Io.Dir.cwd().readFileAlloc(testing.io, path, gpa, .limited(1 << 20));
}

fn check_ws_case(
    gpa: Allocator,
    root_name: []const u8,
    root_path: []const u8,
    dep_names: []const []const u8,
    dep_paths: []const []const u8,
    cfg_path: []const u8,
    exp_status: api.CheckStatus,
    exp_distinct: u64,
    exp_depth: u32,
) !void {
    assert(root_name.len > 0);
    assert(dep_names.len == dep_paths.len);
    const root_bytes = try read_src(gpa, root_path);
    defer gpa.free(root_bytes);
    const cfg_bytes = try read_src(gpa, cfg_path);
    defer gpa.free(cfg_bytes);
    var deps: std.ArrayList(api.Source) = .empty;
    defer {
        for (deps.items) |d| gpa.free(d.bytes);
        deps.deinit(gpa);
    }
    for (dep_names, dep_paths) |dn, dp| {
        try deps.append(gpa, .{ .name = dn, .bytes = try read_src(gpa, dp) });
    }
    var res = try api.check(gpa, .{
        .root = .{ .name = root_name, .bytes = root_bytes },
        .modules = deps.items,
        .config = cfg_bytes,
    }, .{ .workers = 1, .check_deadlock = false });
    defer res.deinit();
    try testing.expectEqual(exp_status, res.status);
    if (exp_distinct > 0) try testing.expectEqual(exp_distinct, res.distinct);
    if (exp_depth > 0) try testing.expectEqual(exp_depth, res.depth);
}

fn check_pcal_file(
    gpa: Allocator,
    name: []const u8,
    spec_path: []const u8,
    cfg_path: []const u8,
    exp_status: api.CheckStatus,
) !void {
    assert(name.len > 0);
    assert(spec_path.len > 0);
    const src = try read_src(gpa, spec_path);
    defer gpa.free(src);
    const cfg = try read_src(gpa, cfg_path);
    defer gpa.free(cfg);
    var tr = try pcal.translate(gpa, src, .{});
    defer tr.deinit(gpa);
    try testing.expect(tr.output.len > 0);
    var res = try api.check(gpa, .{
        .root = .{ .name = name, .bytes = tr.output },
        .config = cfg,
    }, .{ .workers = 1, .check_deadlock = false });
    defer res.deinit();
    try testing.expectEqual(exp_status, res.status);
}

test "conformance: multi-level INSTANCE WITH and shadowed LET/LOCAL" {
    const gpa = testing.allocator;
    const base = "tools/conformance/specs/";
    const dep_names = [_][]const u8{ "InnerLeaf", "MidLayer" };
    const dep_paths = [_][]const u8{ base ++ "InnerLeaf.tla", base ++ "MidLayer.tla" };
    try check_ws_case(
        gpa,
        "MultiLevelInst",
        base ++ "MultiLevelInst.tla",
        &dep_names,
        &dep_paths,
        base ++ "MultiLevelInstOk.cfg",
        .ok,
        4,
        4,
    );
    try check_ws_case(
        gpa,
        "MultiLevelInst",
        base ++ "MultiLevelInst.tla",
        &dep_names,
        &dep_paths,
        base ++ "MultiLevelInstBad.cfg",
        .invariant,
        1,
        1,
    );
}

test "conformance: refinement mapping with state function and stuttering" {
    const gpa = testing.allocator;
    const base = "tools/conformance/specs/";
    const dep_names = [_][]const u8{"AbsCounter"};
    const dep_paths = [_][]const u8{base ++ "AbsCounter.tla"};
    try check_ws_case(
        gpa,
        "RefMapCounter",
        base ++ "RefMapCounter.tla",
        &dep_names,
        &dep_paths,
        base ++ "RefMapOk.cfg",
        .ok,
        7,
        7,
    );
    try check_ws_case(
        gpa,
        "RefMapCounter",
        base ++ "RefMapCounter.tla",
        &dep_names,
        &dep_paths,
        base ++ "RefMapBad.cfg",
        .action_property,
        2,
        2,
    );
}

test "conformance: fairness SF/WF, <>[]A, []<>A, and INSTANCE-substituted fairness" {
    const gpa = testing.allocator;
    const base = "tools/conformance/specs/";
    try check_ws_case(
        gpa,
        "FairnessContrast",
        base ++ "FairnessContrast.tla",
        &.{},
        &.{},
        base ++ "FairnessSfOk.cfg",
        .ok,
        3,
        3,
    );
    try check_ws_case(
        gpa,
        "FairnessContrast",
        base ++ "FairnessContrast.tla",
        &.{},
        &.{},
        base ++ "FairnessWfBug.cfg",
        .property,
        3,
        3,
    );
    try check_ws_case(
        gpa,
        "Oscillator",
        base ++ "Oscillator.tla",
        &.{},
        &.{},
        base ++ "OscillatorOk.cfg",
        .ok,
        2,
        2,
    );
    try check_ws_case(
        gpa,
        "Oscillator",
        base ++ "Oscillator.tla",
        &.{},
        &.{},
        base ++ "OscillatorBug.cfg",
        .property,
        2,
        2,
    );
    const dep_names = [_][]const u8{"FairInstWorker"};
    const dep_paths = [_][]const u8{base ++ "FairInstWorker.tla"};
    try check_ws_case(
        gpa,
        "FairInst",
        base ++ "FairInst.tla",
        &dep_names,
        &dep_paths,
        base ++ "FairInstOk.cfg",
        .ok,
        3,
        3,
    );
    try check_ws_case(
        gpa,
        "FairInst",
        base ++ "FairInst.tla",
        &dep_names,
        &dep_paths,
        base ++ "FairInstBug.cfg",
        .property,
        3,
        3,
    );
}

test "conformance: PlusCal multi-process procedure either/with fairness end-to-end" {
    const gpa = testing.allocator;
    const base = "tools/conformance/specs/";
    try check_pcal_file(
        gpa,
        "PcalProcFair",
        base ++ "PcalProcFair.tla",
        base ++ "PcalProcFairOk.cfg",
        .ok,
    );
    try check_pcal_file(
        gpa,
        "PcalProcFair",
        base ++ "PcalProcFair.tla",
        base ++ "PcalProcFairBug.cfg",
        .property,
    );
}
