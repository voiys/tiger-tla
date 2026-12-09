//! The TLA+ sources of the CommunityModules (MIT, github.com/tlaplus/CommunityModules) and of
//! the TLAPS library modules, embedded at compile time. The module loader falls back to them
//! when a module is neither on disk next to the spec nor a builtin standard module.
//!
//! Modules with Java overrides in TLC (IOUtils, SVG, Graphs, ...) still load their source here:
//! `community.zig` lists the operators the evaluator replaces with native code, and every other
//! definition of the module is parsed and evaluated as written.
const std = @import("std");
const assert = std.debug.assert;

/// Every embedded module, by name (the file is `bundled/<name>.tla`).
pub const names = [_][]const u8{
    "Apalache",                     "BagsExt",                 "BagsTheorems",
    "BagsTheorems_proofs",          "Bitwise",                 "CBOR",
    "Combinatorics",                "CSV",                     "DifferentialEquations",
    "DyadicRationals",              "FiniteSetsExt",           "FiniteSetsExtTheorems",
    "FiniteSetsExtTheorems_proofs", "FiniteSetTheorems",       "FiniteSetTheorems_proofs",
    "Folds",                        "FoldsTheorems",           "FoldsTheorems_proofs",
    "Functions",                    "FunctionTheorems",        "FunctionTheorems_proofs",
    "Graphs",                       "GraphTheorems",           "GraphTheorems_proofs",
    "GraphViz",                     "HTML",                    "IOUtils",
    "Json",                         "NaturalsInduction",       "NaturalsInduction_proofs",
    "Option",                       "Quorum",                  "QuorumTheorems",
    "QuorumTheorems_proofs",        "RealTime",                "Relation",
    "SequencesExt",                 "SequencesExtTheorems",    "SequencesExtTheorems_proofs",
    "SequenceTheorems",             "SequenceTheorems_proofs", "ShiViz",
    "Statistics",                   "SVG",                     "TLAPS",
    "Toolbox",                      "UndirectedGraphs",        "Variants",
    "VectorClocks",                 "WellFoundedInduction",    "WellFoundedInduction_proofs",
    "_Possible",
};

const sources = blk: {
    var out: [names.len][]const u8 = undefined;
    for (names, 0..) |name, k| out[k] = @embedFile("bundled/" ++ name ++ ".tla");
    break :blk out;
};

comptime {
    @setEvalBranchQuota(names.len * names.len * 64);
    assert(names.len == 52);
    assert(sources.len == names.len);
    for (names, 0..) |a, i| {
        for (names[i + 1 ..]) |b| assert(!std.mem.eql(u8, a, b));
    }
}

/// The embedded source of module `name`, or null when it is not bundled.
pub fn get(name: []const u8) ?[]const u8 {
    comptime assert(names.len == sources.len);
    assert(name.len <= std.math.maxInt(u32));
    for (names, sources) |n, s| {
        if (std.mem.eql(u8, n, name)) {
            assert(s.len > 0);
            return s;
        }
    }
    return null;
}

test "bundled: lookup by name" {
    const svg = get("SVG") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOf(u8, svg, "MODULE SVG") != null);
    try std.testing.expect(get("Naturals") == null);
    try std.testing.expect(get("svg") == null);
    try std.testing.expect(get("") == null);
}

test "bundled: every module parses and names itself" {
    const ast = @import("ast.zig");
    const intern = @import("intern.zig");
    const parser = @import("parser.zig");
    const gpa = std.testing.allocator;
    var failed: u32 = 0;
    for (names, sources) |name, source| {
        var pool: intern.StringPool = undefined;
        try pool.init_in_place(gpa);
        defer pool.deinit(gpa);
        var store: ast.AstStore = undefined;
        ast.AstStore.init_in_place(&store);
        defer store.deinit(gpa);
        var diagnostic: parser.Diagnostic = .{};
        const parse = parser.parse_module_diagnostic;
        const id = parse(gpa, &pool, &store, source, &diagnostic) catch |err| {
            std.debug.print("bundled {s}: {s} at {d}:{d}\n", .{
                name, @errorName(err), diagnostic.line, diagnostic.column,
            });
            failed += 1;
            continue;
        };
        try std.testing.expectEqualStrings(name, pool.get(store.modules.items[id].name));
    }
    try std.testing.expectEqual(@as(u32, 0), failed);
}
