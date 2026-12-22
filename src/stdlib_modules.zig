//! Which module names the standard-module builtins replace, their export lists and symbol masks.

const std = @import("std");
const assert = std.debug.assert;
const community = @import("community.zig");
const op_registry = @import("op_registry.zig");
const stdlib_table = @import("stdlib_table.zig");

const Fn = stdlib_table.Fn;
const table = stdlib_table.table;

/// Standard modules whose source is replaced entirely by the builtins above.
pub const std_modules = [_][]const u8{
    "Naturals", "Integers", "Reals",  "Sequences",     "FiniteSets",
    "TLC",      "Bags",     "TLCExt", "Randomization", "Json",
};

const naturals_exports = [_][]const u8{
    "Nat",   "+", "-",     "*",  "^", "<", ">", "<=", "=<", "\\leq", ">=",
    "\\geq", "%", "\\div", "..",
};

const integers_exports = naturals_exports ++ [_][]const u8{ "Int", "-." };

const reals_exports = integers_exports ++ [_][]const u8{ "Real", "/", "Infinity" };

/// The operators each standard module makes visible to a module that EXTENDS it (the non-LOCAL
/// definitions of its source in tla2tools.jar, with the modules it EXTENDS).
const std_export_table = [_]struct { module: []const u8, names: []const []const u8 }{
    .{ .module = "Naturals", .names = &naturals_exports },
    .{ .module = "Integers", .names = &integers_exports },
    .{ .module = "Reals", .names = &reals_exports },
    .{ .module = "Sequences", .names = &.{
        "Seq", "Len", "\\o", "\\circ", "Append", "Head", "Tail", "SubSeq", "SelectSeq",
    } },
    .{ .module = "FiniteSets", .names = &.{ "IsFiniteSet", "Cardinality" } },
    .{ .module = "TLC", .names = &.{
        "Print",        "PrintT",  "Assert",        "JavaTime", "TLCGet",   "TLCSet",  ":>", "@@",
        "Permutations", "SortSeq", "RandomElement", "Any",      "ToString", "TLCEval",
    } },
    .{ .module = "Bags", .names = &.{
        "IsABag",   "BagToSet",       "SetToBag", "BagIn",    "EmptyBag",     "(+)",
        "\\oplus",  "(-)",            "\\ominus", "BagUnion", "\\sqsubseteq", "SubBag",
        "BagOfAll", "BagCardinality", "CopiesIn",
    } },
    .{ .module = "TLCExt", .names = &.{
        "AssertEq",       "AssertError", "TLCGetOrDefault", "TLCGetAndSet",      "Trace",
        "CounterExample", "ToTrace",     "TLCModelValue",   "TLCDefer",          "TLCNoOp",
        "PickSuccessor",  "TLCCache",    "TLCFP",           "TLCEvalDefinition",
    } },
    .{ .module = "Randomization", .names = &.{
        "RandomSubset", "RandomSetOfSubsets", "TestRandomSetOfSubsets",
    } },
    .{ .module = "Json", .names = &.{
        "ToJson",          "ToJsonArray",     "ToJsonObject",      "JsonSerialize",
        "JsonDeserialize", "ndJsonSerialize", "ndJsonDeserialize",
    } },
};

comptime {
    assert(std_export_table.len == std_modules.len);
    for (std_export_table, std_modules) |x, m| assert(std.mem.eql(u8, x.module, m));
}

/// Whether the standard module `module` exports an operator named `name` (SANY rejects a module
/// that EXTENDS it and defines the same name).
pub fn std_module_exports(module: []const u8, name: []const u8) bool {
    assert(module.len > 0);
    assert(name.len > 0);
    for (std_export_table) |x| {
        if (!std.mem.eql(u8, x.module, module)) continue;
        for (x.names) |n| {
            if (std.mem.eql(u8, n, name)) return true;
        }
        return false;
    }
    return false;
}

/// Symbols SANY puts in the context for each standard module (used for TLC's variable order).
pub fn std_symbol_count(name: []const u8) ?u32 {
    assert(name.len <= std.math.maxInt(u32));
    const names = [_][]const u8{
        "Naturals", "Integers", "Reals",  "Sequences",     "FiniteSets",
        "TLC",      "Bags",     "TLCExt", "Randomization", "Json",
    };
    const counts = [_]u32{ 12, 2, 3, 8, 2, 14, 12, 14, 4, 7 };
    comptime assert(names.len == counts.len);
    for (names, counts) |n, c| {
        if (std.mem.eql(u8, n, name)) return c;
    }
    return null;
}

pub fn is_std_module(name: []const u8) bool {
    comptime assert(std_modules.len == 10);
    assert(name.len <= std.math.maxInt(u32));
    for (std_modules) |m| {
        if (std.mem.eql(u8, m, name)) return true;
    }
    return false;
}

pub const std_mask_naturals: u32 = op_registry.std_mask_naturals;

pub const std_mask_integers: u32 = op_registry.std_mask_integers;

pub const std_mask_reals: u32 = op_registry.std_mask_reals;

pub const std_mask_sequences: u32 = op_registry.std_mask_sequences;

pub const std_mask_finitesets: u32 = op_registry.std_mask_finitesets;

pub const std_mask_tlc: u32 = op_registry.std_mask_tlc;

pub const std_mask_bags: u32 = op_registry.std_mask_bags;

pub const std_mask_tlcext: u32 = op_registry.std_mask_tlcext;

pub const std_mask_randomization: u32 = op_registry.std_mask_randomization;

pub const std_mask_json: u32 = op_registry.std_mask_json;

pub const std_mask_community_only: u32 = op_registry.std_mask_community_only;

/// Bitmask of standard modules made visible by `EXTENDS name` (Integers extends Naturals;
/// Reals extends Integers; TLC/Sequences keep Naturals LOCAL).
pub fn std_module_mask(name: []const u8) u32 {
    comptime assert(std_modules.len == 10);
    assert(name.len <= std.math.maxInt(u32));
    const base = op_registry.std_mask_of_module(name);
    if (base == std_mask_community_only) return 0;
    if (base == std_mask_integers) return std_mask_integers | std_mask_naturals;
    if (base == std_mask_reals) return std_mask_reals | std_mask_integers | std_mask_naturals;
    return base;
}

/// Required standard-module bit for builtin table index `bi` (0 = language built-in,
/// `std_mask_community_only` = must be imported via community module symbol table).
pub fn builtin_std_mask(bi: u32) u32 {
    assert(bi < table.len);
    const id = table[bi].info.id;
    assert(@backingInt(id) < std.enums.values(Fn).len);
    return op_registry.std_mask_of_fn(id);
}

/// Modules whose bundled (or on-disk) source has definitions that `community.zig` replaces.
pub fn is_community_module(name: []const u8) bool {
    assert(name.len <= std.math.maxInt(u32));
    assert(community.overrides.len > 0);
    return community.is_module(name);
}
