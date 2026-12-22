//! In-memory PlusCal translation. The caller owns the returned buffers.
const emit = @import("emit.zig");
const expand = @import("expand.zig");
const gen = @import("gen.zig");
const lx = @import("lexer.zig");
const parser = @import("parser.zig");
const std = @import("std");
const trans = @import("trans.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

pub const BasePos = emit.BasePos;
pub const SrcLoc = emit.SrcLoc;
pub const SrcMapEntry = emit.SrcMapEntry;
pub const map_pcal_loc = emit.map_pcal_loc;
pub const elaborate = @import("elaborate.zig");
pub const TranslateOptions = gen.Options;
pub const TranslateError = lx.Error;
pub const TranslateResult = struct {
    output: []u8,
    changed: bool,
    /// An optional TLC configuration. The caller owns it alongside output.
    cfg: ?[]u8 = null,

    pub fn deinit(r: *TranslateResult, gpa: Allocator) void {
        assert(r.output.len <= lx.source_max);
        if (r.cfg) |cfg| {
            assert(cfg.len > 0);
            gpa.free(cfg);
        }
        gpa.free(r.output);
        r.* = undefined;
    }
};

pub const TranslateMapResult = struct {
    output: []u8,
    changed: bool,
    cfg: ?[]u8 = null,
    src_map: []SrcMapEntry = &.{},
    base_line: u32 = 1,
    base_col: u32 = 1,

    pub fn deinit(r: *TranslateMapResult, gpa: Allocator) void {
        assert(r.output.len <= lx.source_max);
        if (r.cfg) |cfg| {
            assert(cfg.len > 0);
            gpa.free(cfg);
        }
        if (r.src_map.len > 0) gpa.free(r.src_map);
        gpa.free(r.output);
        r.* = undefined;
    }
};

/// 1-indexed `(line, col)` of `comment.content` inside `source`.
pub const comment_base_pos = emit.comment_base_pos;

/// Maps a 1-indexed line in the translated output back to its originating PlusCal `SrcLoc`.
pub fn map_gen_line(src_map: []const SrcMapEntry, gen_line: u32) ?SrcLoc {
    assert(gen_line <= lx.source_max);
    assert(src_map.len <= lx.source_max);
    for (src_map) |entry| {
        if (gen_line >= entry.gen_line_start and gen_line <= entry.gen_line_end) {
            return entry.pcal_loc;
        }
    }
    return null;
}

const Markers = struct {
    replace_from: usize,
    replace_to: usize,
    begin_line_start: usize = 0,
    begin_line_end: usize = 0,
    update_chksum: bool = false,
    insert: bool,
};
const begin = "\\* BEGIN TRANSLATION";
const end = "\\* END TRANSLATION";

/// The source is unchanged if it has no PlusCal algorithm comment.
pub fn translate(gpa: Allocator, source: []const u8, opts: TranslateOptions) !TranslateResult {
    const mapped = try translate_with_map_impl(gpa, source, opts, false);
    if (mapped.src_map.len > 0) gpa.free(mapped.src_map);
    return .{ .output = mapped.output, .changed = mapped.changed, .cfg = mapped.cfg };
}

/// Translates a PlusCal algorithm and returns a line-level provenance map back to PlusCal.
pub fn translate_with_map(
    gpa: Allocator,
    source: []const u8,
    opts: TranslateOptions,
) !TranslateMapResult {
    return translate_with_map_impl(gpa, source, opts, true);
}

fn translate_with_map_impl(
    gpa: Allocator,
    source: []const u8,
    opts: TranslateOptions,
    want_map: bool,
) !TranslateMapResult {
    const comment = try lx.find(source) orelse return .{
        .output = try gpa.dupe(u8, source),
        .changed = false,
    };
    assert(comment.end <= source.len);
    assert(comment.start < comment.end);
    const base = comment_base_pos(source, comment);
    const span = try markers(source, comment.end);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prefix = try unique_prefix(a, source[0..span.replace_from], source[span.replace_to..]);
    var algorithm = try parser.parse(a, try lx.tokenize(a, comment.content));
    try expand.expand(&algorithm);
    const graph = try trans.lower(&algorithm);
    var local_map: std.ArrayList(SrcMapEntry) = .empty;
    const map_ptr: ?*std.ArrayList(SrcMapEntry) = if (want_map) &local_map else null;
    const generated = try gen.generate_with_map(&graph, prefix, opts, base, map_ptr);
    const pcal_crc = line_crc32(comment.content);
    const tla_crc = line_crc32(generated.tla);
    const output = try rewrite(gpa, source, span, generated.tla, pcal_crc, tla_crc);
    errdefer gpa.free(output);
    const cfg = if (generated.cfg) |c| try gpa.dupe(u8, c) else null;
    errdefer if (cfg) |c| gpa.free(c);
    var src_map: []SrcMapEntry = &.{};
    if (want_map and local_map.items.len > 0) {
        const line_off = gen_start_line(source, span) - 1;
        src_map = try gpa.alloc(SrcMapEntry, local_map.items.len);
        for (local_map.items, 0..) |entry, i| {
            var shifted = entry;
            shifted.gen_line_start += line_off;
            shifted.gen_line_end += line_off;
            src_map[i] = shifted;
        }
    }
    return .{
        .output = output,
        .changed = !std.mem.eql(u8, source, output),
        .cfg = cfg,
        .src_map = src_map,
        .base_line = base.line,
        .base_col = base.col,
    };
}

fn gen_start_line(src: []const u8, span: Markers) u32 {
    assert(span.replace_from <= src.len);
    assert(src.len <= lx.source_max);
    const base_line: u32 = @intCast(1 + std.mem.count(u8, src[0..span.replace_from], "\n"));
    return if (span.insert) base_line + 2 else base_line;
}

fn unique_prefix(a: Allocator, pre: []const u8, post: []const u8) TranslateError![]const u8 {
    assert(pre.len > 0);
    assert(pre.len + post.len <= lx.source_max);
    for (0..lx.source_max) |i| {
        const candidate = try std.fmt.allocPrint(a, "pcalInternal{d}_", .{i});
        if (std.mem.indexOf(u8, pre, candidate) == null and
            std.mem.indexOf(u8, post, candidate) == null) return candidate;
    }
    return error.TranslationLimit;
}

fn marker(line: []const u8, keyword: []const u8) bool {
    assert(line.len <= lx.source_max);
    assert(keyword.len > 0);
    const trimmed = std.mem.trimStart(u8, line, " \t");
    if (!std.mem.startsWith(u8, trimmed, "\\*")) return false;
    const text = std.mem.trimStart(u8, trimmed[2..], "* \t");
    if (!std.mem.startsWith(u8, text, keyword)) return false;
    return text.len == keyword.len or std.ascii.isWhitespace(text[keyword.len]);
}

fn markers(src: []const u8, comment_end: usize) TranslateError!Markers {
    assert(comment_end <= src.len);
    assert(comment_end >= 4);
    var first: ?usize = null;
    var b_start: usize = 0;
    var b_end: usize = 0;
    var has_chk = false;
    var start = comment_end;
    var depth: usize = 0;
    while (start < src.len) {
        const stop = std.mem.indexOfScalarPos(u8, src, start, '\n') orelse src.len;
        const line = src[start..stop];
        if (depth == 0 and marker(line, "BEGIN TRANSLATION")) {
            if (first != null or stop == src.len) return error.InvalidTranslationMarkers;
            first = stop + 1;
            b_start = start;
            b_end = if (stop > start and src[stop - 1] == '\r') stop - 1 else stop;
            has_chk = std.mem.indexOf(u8, line, "chksum(") != null;
        } else if (depth == 0 and marker(line, "END TRANSLATION")) {
            const from = first orelse return error.InvalidTranslationMarkers;
            return .{
                .replace_from = from,
                .replace_to = start,
                .begin_line_start = b_start,
                .begin_line_end = b_end,
                .update_chksum = has_chk,
                .insert = false,
            };
        }
        depth = try lx.line_depth(line, depth);
        start = stop + 1;
    }
    if (first != null) return error.InvalidTranslationMarkers;
    return .{ .replace_from = comment_end, .replace_to = comment_end, .insert = true };
}

fn line_crc32(text: []const u8) u32 {
    assert(text.len <= lx.source_max);
    var h = std.hash.Crc32.init();
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = if (raw.len > 0 and raw[raw.len - 1] == '\r') raw[0 .. raw.len - 1] else raw;
        h.update(line);
    }
    const out = h.final();
    assert(out <= std.math.maxInt(u32));
    return out;
}

fn format_begin_line(buf: *[96]u8, pcal_crc: u32, tla_crc: u32) []const u8 {
    assert(buf.len >= 96);
    const s = std.fmt.bufPrint(
        buf,
        "{s} (chksum(pcal) = \"{x}\" /\\ chksum(tla) = \"{x}\")",
        .{ begin, pcal_crc, tla_crc },
    ) catch unreachable;
    assert(s.len > begin.len);
    return s;
}

fn rewrite(
    gpa: Allocator,
    src: []const u8,
    span: Markers,
    tla: []const u8,
    pcal_crc: u32,
    tla_crc: u32,
) TranslateError![]u8 {
    assert(span.replace_from <= span.replace_to);
    assert(span.replace_to <= src.len);
    assert(tla.len != 0);
    assert(tla[tla.len - 1] == '\n');
    const crlf = if (std.mem.indexOfScalar(u8, src, '\n')) |first| first > 0 and
        src[first - 1] == '\r' else false;
    const line_end = if (crlf) "\r\n" else "\n";
    var chk_buf: [96]u8 = undefined;
    const begin_line = format_begin_line(&chk_buf, pcal_crc, tla_crc);
    const added_cr = if (crlf) std.mem.count(u8, tla, "\n") else 0;
    const tags_len = if (span.insert)
        begin_line.len + end.len + line_end.len * 3
    else if (span.update_chksum)
        begin_line.len
    else
        0;
    const outside_len = src.len - (span.replace_to - span.replace_from);
    if (outside_len + tla.len + added_cr + tags_len > lx.source_max) {
        return error.TranslationLimit;
    }
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    if (span.update_chksum) {
        try out.appendSlice(gpa, src[0..span.begin_line_start]);
        try out.appendSlice(gpa, begin_line);
        try out.appendSlice(gpa, src[span.begin_line_end..span.replace_from]);
    } else {
        try out.appendSlice(gpa, src[0..span.replace_from]);
    }
    if (span.insert) {
        try out.appendSlice(gpa, line_end);
        try out.appendSlice(gpa, begin_line);
        try out.appendSlice(gpa, line_end);
    }
    if (crlf) {
        var lines = std.mem.splitScalar(u8, tla[0 .. tla.len - 1], '\n');
        while (lines.next()) |line| {
            try out.appendSlice(gpa, line);
            try out.appendSlice(gpa, line_end);
        }
    } else {
        try out.appendSlice(gpa, tla);
    }
    if (span.insert) {
        try out.appendSlice(gpa, end);
        if (span.replace_to == src.len or
            (src[span.replace_to] != '\r' and src[span.replace_to] != '\n'))
        {
            try out.appendSlice(gpa, line_end);
        }
    }
    try out.appendSlice(gpa, src[span.replace_to..]);
    return out.toOwnedSlice(gpa);
}

const testing = std.testing;

fn contains(output: []const u8, fragment: []const u8) !void {
    assert(output.len > 0);
    assert(fragment.len > 0);
    try testing.expect(std.mem.indexOf(u8, output, fragment) != null);
}

test "C-syntax insertion is idempotent and preserves suffix" {
    const source = "---- MODULE M ----\nEXTENDS Naturals\n" ++
        "(* --algorithm M { variables x = 0; { R: x := x + 1; } } *)\n\n" ++
        "Inv == x <= 1\n====\n";
    var first = try translate(testing.allocator, source, .{});
    defer first.deinit(testing.allocator);
    try testing.expect(first.changed);
    try contains(first.output, "R == (pc = \"R\")");
    try testing.expect(std.mem.endsWith(u8, first.output, "\n\nInv == x <= 1\n====\n"));
    var second = try translate(testing.allocator, first.output, .{});
    defer second.deinit(testing.allocator);
    try testing.expect(!second.changed);
}

test "replace markers in P-syntax with CRLF and no config" {
    const source = "---- MODULE M ----\r\nEXTENDS Naturals\r\n" ++
        "(* --fair algorithm M\r\nvariable x = 0;\r\nbegin\r\n" ++
        "A: if x = 0 then x := 1; elsif x = 1 then skip; end if;\r\n" ++
        "end algorithm; *)\r\n\\** BEGIN TRANSLATION\r\nstale\r\n" ++
        "\\** END TRANSLATION\r\n====\r\n";
    var result = try translate(testing.allocator, source, .{ .no_fair = true, .nocfg = true });
    defer result.deinit(testing.allocator);
    try contains(result.output, "\\** BEGIN TRANSLATION\r\nVARIABLES");
    try contains(result.output, "\\** END TRANSLATION\r\n====\r\n");
    try testing.expect(std.mem.indexOf(u8, result.output, "stale") == null);
    try testing.expect(std.mem.indexOf(u8, result.output, "WF_vars") == null);
    try testing.expect(result.cfg == null);
}

test "multithreaded syntax, simultaneous assignment, macros and procedure targets" {
    const source = "---- MODULE M ----\nEXTENDS Naturals, Sequences, TLC\n" ++
        "(* --algorithm M { variables f = [i \\in 1..2 |-> <<0,0>>]; " ++
        "define { Cells == {1, 2} } " ++
        "macro swap(a, b) { a := b || b := a; } " ++
        "procedure P(n = 0) variables v = 0; { save: v := n; return; } " ++
        "fair process (worker \\in Cells) variables local \\in {0, 1}; { " ++
        "a:- swap(f[self][1], f[self][2]); " ++
        "b:+ with (v \\in Cells, t = v + 1) { either { assert t > 0; } " ++
        "or { await local = 0; } } c: call P(local); d: goto Done; } } *)\n====\n";
    var result = try translate(testing.allocator, source, .{});
    defer result.deinit(testing.allocator);
    try contains(result.output, "ProcSet == (Cells)");
    try contains(result.output, "WF_vars((pc[self] # \"a\") /\\ worker(self))");
    try contains(result.output, "SF_vars(b(self))");
    try contains(result.output, "f' = [f EXCEPT ![self][1]");
    try contains(result.output, "Head(stack[self]).pc");
}

test "recursive macro invocation reports a bounded error without leaking" {
    const source = "(* --algorithm M { macro a() { b(); } macro b() { a(); } { a(); } } *)";
    try testing.expectError(error.MacroCycle, translate(testing.allocator, source, .{}));
}

test "unchanged file, unpaired markers and undefined jumps" {
    const plain = "---- MODULE M ----\n====\n";
    var result = try translate(testing.allocator, plain, .{});
    defer result.deinit(testing.allocator);
    try testing.expectEqualStrings(plain, result.output);
    try testing.expect(!result.changed);
    const source = "(* --algorithm M begin goto X; end algorithm; *)";
    try testing.expectError(error.UnknownLabel, translate(testing.allocator, source, .{}));
    const bad = source ++ "\n\\* BEGIN TRANSLATION\n";
    try testing.expectError(
        error.InvalidTranslationMarkers,
        translate(testing.allocator, bad, .{}),
    );
}

test "labels are scoped by process and jumps can leave a with block" {
    const source = "(* --algorithm M { variable x = 0; " ++
        "process (P = 1) { Run: with (v = 1) { x := v; goto Run; } } " ++
        "process (Q = 2) { Run: goto Run; } } *)";
    var result = try translate(testing.allocator, source, .{});
    defer result.deinit(testing.allocator);
    try contains(result.output, "Run_ == (pc[1] = \"Run_\")");
    try contains(result.output, "Run == (pc[2] = \"Run\")");
    try contains(result.output, "![1] = \"Run_\"");
    try contains(result.output, "![2] = \"Run\"");
}

test "nested marker examples inside TLA+ comments are preserved" {
    const suffix = "\n(*\n\\* BEGIN TRANSLATION\npreserve\n\\* END TRANSLATION\n*)\n====\n";
    const source = "(* --algorithm M { { A: skip; } } *)" ++ suffix;
    var result = try translate(testing.allocator, source, .{});
    defer result.deinit(testing.allocator);
    try testing.expect(std.mem.endsWith(u8, result.output, suffix));
    try contains(result.output, "\\* END TRANSLATION\n(*\n\\* BEGIN TRANSLATION\npreserve");
}

test "hundreds of nested statement groups are translated iteratively" {
    const open_b: [512]u8 = @splat('{');
    const close_b: [512]u8 = @splat('}');
    const source = "(* --algorithm M { {" ++ open_b ++ "A: skip;" ++ close_b ++ "} } *)";
    var result = try translate(testing.allocator, source, .{});
    defer result.deinit(testing.allocator);
    try contains(result.output, "A == (pc = \"A\")");
}

test "unfair process with strong label emits SF without spurious WF" {
    const source = "(* --algorithm M { process (P = 1) { A:+ skip; B:- skip; } } *)";
    var result = try translate(testing.allocator, source, .{});
    defer result.deinit(testing.allocator);
    try contains(result.output, "SF_vars(A)");
    try testing.expect(std.mem.indexOf(u8, result.output, "WF_vars") == null);
}

test "wave25: define INSTANCE multiple substitutions and CRC32 chksum markers" {
    const c_src =
        "---- MODULE PcalInstC ----\n" ++
        "(* --algorithm M {\n" ++
        "    define { I == INSTANCE Foo WITH A <- {}, B <- {} }\n" ++
        "    { L: skip; }\n" ++
        "} *)\n====\n";
    var r1 = try translate(testing.allocator, c_src, .{});
    defer r1.deinit(testing.allocator);
    try contains(r1.output, "I == INSTANCE Foo WITH A <- {}, B <- {}");
    try contains(r1.output, "\\* BEGIN TRANSLATION (chksum(pcal) = \"");
    try contains(r1.output, "/\\ chksum(tla) = \"");

    // Re-translating an already translated file updates chksum idempotently.
    var r2 = try translate(testing.allocator, r1.output, .{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqualStrings(r1.output, r2.output);

    const p_src =
        "---- MODULE PcalInstP ----\n" ++
        "(* --algorithm M\n" ++
        "define\n    I == INSTANCE Foo WITH A <- {}, B <- {}\nend define;\n" ++
        "begin\n    L: skip;\nend algorithm; *)\n====\n";
    var r3 = try translate(testing.allocator, p_src, .{});
    defer r3.deinit(testing.allocator);
    try contains(r3.output, "I == INSTANCE Foo WITH A <- {}, B <- {}");
}

test "translate_with_map preserves exact output and maps action lines to PlusCal" {
    const source =
        "---- MODULE PcalMap ----\n" ++
        "EXTENDS Naturals\n" ++
        "(* --algorithm M {\n" ++
        "  variable x = 0;\n" ++
        "  {\n" ++
        "    Step: x := x + 1;\n" ++
        "    Finish: skip;\n" ++
        "  }\n" ++
        "} *)\n" ++
        "====\n";
    var plain = try translate(testing.allocator, source, .{});
    defer plain.deinit(testing.allocator);
    var mapped = try translate_with_map(testing.allocator, source, .{});
    defer mapped.deinit(testing.allocator);
    try testing.expectEqualStrings(plain.output, mapped.output);
    try testing.expectEqual(plain.changed, mapped.changed);
    try testing.expectEqual(@as(u32, 3), mapped.base_line);
    try testing.expectEqual(@as(u32, 4), mapped.base_col);
    try testing.expect(mapped.src_map.len >= 6);

    var lines = std.mem.splitScalar(u8, mapped.output, '\n');
    var line_no: u32 = 1;
    var step_line: u32 = 0;
    var finish_line: u32 = 0;
    while (lines.next()) |line| : (line_no += 1) {
        if (std.mem.startsWith(u8, line, "Step == ")) step_line = line_no;
        if (std.mem.startsWith(u8, line, "Finish == ")) finish_line = line_no;
    }
    try testing.expect(step_line > 0 and finish_line > 0);
    const step_loc = map_gen_line(mapped.src_map, step_line) orelse
        return error.TestUnexpectedResult;
    const finish_loc = map_gen_line(mapped.src_map, finish_line) orelse
        return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 6), step_loc.line_start);
    try testing.expectEqual(@as(u32, 7), finish_loc.line_start);
    try testing.expect(map_gen_line(mapped.src_map, 1) == null);
}
