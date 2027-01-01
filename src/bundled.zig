//! The TLA+ sources of the CommunityModules (MIT, github.com/tlaplus/CommunityModules) and of
//! the TLAPS library modules, embedded at compile time. The module loader falls back to them
//! when a module is neither on disk next to the spec nor a builtin standard module.
//!
//! Modules with Java overrides in TLC (IOUtils, SVG, Graphs, ...) still load their source here:
//! `community.zig` lists the operators the evaluator replaces with native code, and every other
//! definition of the module is parsed and evaluated as written.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

const is_wasm = builtin.target.cpu.arch == .wasm32;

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

/// Returns true for TLAPS-only proof/theorem library modules never executed by model checking.
fn is_wasm_excluded(name: []const u8) bool {
    assert(name.len > 0);
    assert(name.len <= 64);
    return std.mem.endsWith(u8, name, "_proofs") or
        std.mem.endsWith(u8, name, "Theorems") or
        std.mem.endsWith(u8, name, "Induction");
}

fn is_end_bar(line: []const u8) bool {
    assert(line.len <= 1024 * 1024);
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (trimmed.len < 4) return false;
    for (trimmed) |c| {
        if (c != '=') return false;
    }
    assert(trimmed.len >= 4);
    return true;
}

/// Finalizes `out[line_start..out_len.*]` by trimming trailing whitespace and dropping empty lines.
/// Returns true when the module-terminating `====` bar was emitted and stripping should stop.
fn flush_line(
    out: []u8,
    line_start: *usize,
    out_len: *usize,
    can_end: bool,
) bool {
    assert(line_start.* <= out_len.*);
    assert(out_len.* <= out.len);
    var end = out_len.*;
    while (end > line_start.*) {
        const c = out[end - 1];
        if (c != ' ' and c != '\t' and c != '\r') break;
        end -= 1;
    }
    if (end == line_start.*) {
        out_len.* = line_start.*;
        return false;
    }
    if (can_end and is_end_bar(out[line_start.*..end])) {
        const bar = "====\n";
        assert(line_start.* + bar.len <= out.len);
        @memcpy(out[line_start.*..][0..bar.len], bar);
        out_len.* = line_start.* + bar.len;
        line_start.* = out_len.*;
        return true;
    }
    assert(end < out.len);
    out[end] = '\n';
    out_len.* = end + 1;
    line_start.* = out_len.*;
    return false;
}

/// Strips TLA+ comments (`\*`, nested `(* ... *)`), blank lines, trailing spaces, and post-`====`
/// trailers while preserving exact column alignment of all remaining tokens.
fn strip_tla_into(src: []const u8, out: []u8) usize {
    assert(out.len >= src.len + 5);
    assert(src.len <= 1024 * 1024);
    var i: usize = 0;
    var out_len: usize = 0;
    var line_start: usize = 0;
    var depth: u32 = 0;
    var in_str = false;
    while (i < src.len) {
        const b = src[i];
        if (in_str) {
            if (b == '\\' and i + 1 < src.len and src[i + 1] != '\n' and src[i + 1] != '\r') {
                out[out_len] = b;
                out[out_len + 1] = src[i + 1];
                out_len += 2;
                i += 2;
                continue;
            }
            if (b == '\n') {
                in_str = false;
                _ = flush_line(out, &line_start, &out_len, false);
                i += 1;
                continue;
            }
            if (b == '"') in_str = false;
            if (b != '\r') {
                out[out_len] = b;
                out_len += 1;
            }
            i += 1;
            continue;
        }
        if (depth > 0) {
            i = step_block_comment(src, i, out, &line_start, &out_len, &depth);
            continue;
        }
        if (b == '\\' and i + 1 < src.len and src[i + 1] == '*') {
            while (i < src.len and src[i] != '\n') : (i += 1) {}
            continue;
        }
        if (b == '(' and i + 1 < src.len and src[i + 1] == '*') {
            depth = 1;
            out[out_len] = ' ';
            out[out_len + 1] = ' ';
            out_len += 2;
            i += 2;
            continue;
        }
        if (b == '\n') {
            if (flush_line(out, &line_start, &out_len, true)) return out_len;
            i += 1;
            continue;
        }
        if (b == '"') in_str = true;
        if (b != '\r') {
            out[out_len] = b;
            out_len += 1;
        }
        i += 1;
    }
    _ = flush_line(out, &line_start, &out_len, true);
    return out_len;
}

fn step_block_comment(
    src: []const u8,
    i: usize,
    out: []u8,
    line_start: *usize,
    out_len: *usize,
    depth: *u32,
) usize {
    assert(i < src.len);
    assert(depth.* > 0);
    const b = src[i];
    if (b == '(' and i + 1 < src.len and src[i + 1] == '*') {
        depth.* += 1;
        out[out_len.*] = ' ';
        out[out_len.* + 1] = ' ';
        out_len.* += 2;
        return i + 2;
    }
    if (b == '*' and i + 1 < src.len and src[i + 1] == ')') {
        depth.* -= 1;
        out[out_len.*] = ' ';
        out[out_len.* + 1] = ' ';
        out_len.* += 2;
        return i + 2;
    }
    if (b == '\n') {
        _ = flush_line(out, line_start, out_len, false);
        return i + 1;
    }
    if (b == '\t') {
        out[out_len.*] = '\t';
        out_len.* += 1;
    } else if (b != '\r' and (b & 0xC0) != 0x80) {
        out[out_len.*] = ' ';
        out_len.* += 1;
        if (b >= 0xF0) {
            out[out_len.*] = ' ';
            out_len.* += 1;
        }
    }
    return i + 1;
}

fn comptime_strip_tla(comptime src: []const u8) []const u8 {
    comptime {
        assert(src.len > 0);
        assert(src.len <= 1024 * 1024);
        @setEvalBranchQuota(src.len * 32 + 4096);
        var buf: [src.len + 5]u8 = undefined;
        const len = strip_tla_into(src, &buf);
        const final = buf[0..len].*;
        return &final;
    }
}

const sources = blk: {
    var out: [names.len]?[]const u8 = undefined;
    for (names, 0..) |name, k| {
        if (is_wasm and is_wasm_excluded(name)) {
            out[k] = null;
        } else {
            const raw = @embedFile("bundled/" ++ name ++ ".tla");
            out[k] = if (is_wasm) comptime_strip_tla(raw) else raw;
        }
    }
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
    for (names, sources) |n, s_opt| {
        if (std.mem.eql(u8, n, name)) {
            const s = s_opt orelse return null;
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

test "bundled: every module parses, names itself, and strips equivalently" {
    const ast = @import("ast.zig");
    const intern = @import("intern.zig");
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const gpa = std.testing.allocator;
    var raw_total: usize = 0;
    var kept_stripped_total: usize = 0;
    for (names, sources) |name, source_opt| {
        const raw = source_opt orelse continue;
        raw_total += raw.len;
        const buf = try gpa.alloc(u8, raw.len + 5);
        defer gpa.free(buf);
        const stripped = buf[0..strip_tla_into(raw, buf)];
        if (!is_wasm_excluded(name)) kept_stripped_total += stripped.len;
        try std.testing.expect(stripped.len <= raw.len);

        const raw_toks = try lexer.lex(gpa, raw, .module);
        defer gpa.free(raw_toks);
        const str_toks = try lexer.lex(gpa, stripped, .module);
        defer gpa.free(str_toks);
        try std.testing.expectEqual(raw_toks.len, str_toks.len);
        for (raw_toks, str_toks) |rt, st| {
            try std.testing.expectEqual(rt.kind, st.kind);
            try std.testing.expectEqualStrings(rt.text, st.text);
            if (rt.kind != .eof) try std.testing.expectEqual(rt.col, st.col);
        }

        var pools: [2]intern.StringPool = undefined;
        var stores: [2]ast.AstStore = undefined;
        try pools[0].init_in_place(gpa);
        defer pools[0].deinit(gpa);
        ast.AstStore.init_in_place(&stores[0]);
        defer stores[0].deinit(gpa);
        try pools[1].init_in_place(gpa);
        defer pools[1].deinit(gpa);
        ast.AstStore.init_in_place(&stores[1]);
        defer stores[1].deinit(gpa);

        const srcs = [2][]const u8{ raw, stripped };
        var ids: [2]u32 = undefined;
        for (0..2) |i| {
            var diag: parser.Diagnostic = .{};
            ids[i] = try parser.parse_module_diagnostic(gpa, &pools[i], &stores[i], srcs[i], &diag);
        }
        const rm = stores[0].modules.items[ids[0]];
        const sm = stores[1].modules.items[ids[1]];
        try std.testing.expectEqualStrings(name, pools[0].get(rm.name));
        try std.testing.expectEqualStrings(name, pools[1].get(sm.name));
        try std.testing.expectEqual(rm.extends.len, sm.extends.len);
        try std.testing.expectEqual(rm.defs.len, sm.defs.len);
        try std.testing.expectEqual(rm.insts.len, sm.insts.len);
        try std.testing.expectEqual(rm.assumes.len, sm.assumes.len);
        try std.testing.expectEqual(stores[0].nodes.items.len, stores[1].nodes.items.len);
    }
    try std.testing.expect(kept_stripped_total < 60_000);
    try std.testing.expect(raw_total - kept_stripped_total > 620_000);
}
