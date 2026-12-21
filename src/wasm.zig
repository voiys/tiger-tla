//! Single-threaded buffer ABI for wasm32-freestanding. Results are caller-owned byte slices.
const builtin = @import("builtin");
const internal = @import("tiger_tla_internal");
const std = @import("std");
const types = internal.types;
const pipeline = internal.pipeline;
const pcal = internal.pcal;
const lsp = internal.lsp;
const assert = std.debug.assert;

pub const std_options_debug_io: std.Io = .failing;

const allocator = if (builtin.target.cpu.arch == .wasm32)
    std.heap.wasm_allocator
else if (builtin.is_test)
    std.testing.allocator
else
    std.heap.page_allocator;
const buffer_max = 16 * 1024 * 1024;
const flag_tier_mask: u32 = 3;
const flag_no_deadlock: u32 = 4;
const flag_symbolic: u32 = 8;
const flag_auto_symmetry: u32 = 16;
const flag_graph: u32 = 32;
const wasm_graph_max_states: u32 = 5000;
var result_len: usize = 0;
var lsp_server: ?lsp.Server = null;

export fn wasm_alloc(len: usize) ?[*]u8 {
    if (len == 0 or len > buffer_max) return null;
    const bytes = allocator.alloc(u8, len) catch |err| switch (err) {
        error.OutOfMemory => return null,
    };
    assert(bytes.len == len);
    assert(bytes.len <= buffer_max);
    return bytes.ptr;
}

/// Free an input or result with its original length. Null and empty buffers require no free.
export fn wasm_free(ptr: ?[*]u8, len: usize) void {
    const bytes = ptr orelse return;
    if (len == 0) return;
    if (len > std.math.maxInt(isize)) @trap();
    allocator.free(bytes[0..len]);
}

/// Length of the last returned result, excluding any terminator. Zero indicates allocation error.
export fn wasm_result_len() usize {
    assert(result_len <= std.math.maxInt(isize));
    return result_len;
}

fn publish(bytes: []u8) [*]u8 {
    if (bytes.len == 0 or bytes.len > std.math.maxInt(isize)) @trap();
    result_len = bytes.len;
    return bytes.ptr;
}

const JsonGraph = struct {
    state_count: u32,
    init_indices: []const u32,
    offsets: []const u32,
    edges: []const u32,
    edge_acts: []const i32,
    parent: []const i64,
    level: []const u32,
    in_act: []const i32,
};

fn build_signed_parents(raw: []const u32) ![]i64 {
    assert(raw.len < std.math.maxInt(u32));
    const out = try allocator.alloc(i64, raw.len);
    for (raw, 0..) |p, i| {
        out[i] = if (p == std.math.maxInt(u32)) -1 else @intCast(p);
    }
    assert(out.len == raw.len);
    return out;
}

fn json(r: types.CheckResult) ?[*]u8 {
    if ((r.generated != 0 and r.distinct > r.generated) or
        (r.init_generated != 0 and r.init_distinct > r.init_generated)) @trap();
    var parents_buf: ?[]i64 = null;
    defer if (parents_buf) |buf| allocator.free(buf);
    var json_graph: ?JsonGraph = null;
    var vars_opt: ?[]const []const u8 = null;
    var acts_opt: ?[]const []const u8 = null;
    var states_opt: ?[]const []const u8 = null;
    var levels_opt: ?[]const u32 = null;
    if (r.graph_export) |ge| {
        vars_opt = ge.vars;
        levels_opt = ge.level_counts;
        if (ge.graph.state_count > 0) {
            const p = build_signed_parents(ge.graph.parent) catch |err| switch (err) {
                error.OutOfMemory => return null,
            };
            parents_buf = p;
            acts_opt = ge.actions;
            states_opt = ge.states_text;
            json_graph = .{
                .state_count = ge.graph.state_count,
                .init_indices = ge.graph.init_indices,
                .offsets = ge.graph.offsets,
                .edges = ge.graph.edges,
                .edge_acts = ge.graph.edge_acts,
                .parent = p,
                .level = ge.graph.level,
                .in_act = ge.graph.in_act,
            };
        }
    }
    const text = std.json.Stringify.valueAlloc(allocator, .{
        .status = @tagName(r.status),
        .exit_code = r.exit_code(),
        .generated = r.generated,
        .distinct = r.distinct,
        .depth = r.depth,
        .violated_name = r.violated_name,
        .trace_text = r.trace_text,
        .message = r.message,
        .symbolic_active = r.symbolic_active,
        .symbolic_proved = r.symbolic_proved,
        .symbolic_k = r.symbolic_k,
        .auto_sym_active = r.auto_sym_active,
        .auto_sym_blocks = r.auto_sym_blocks,
        .auto_sym_elems = r.auto_sym_elems,
        .auto_sym_fallback = r.auto_sym_fallback_reason,
        .vars = vars_opt,
        .actions = acts_opt,
        .states_text = states_opt,
        .graph = json_graph,
        .level_counts = levels_opt,
    }, .{ .emit_null_optional_fields = false }) catch |err| switch (err) {
        error.OutOfMemory => return null,
    };
    return publish(text);
}

fn invalid(comptime what: []const u8) ?[*]u8 {
    comptime assert(what.len > 0);
    assert(result_len == 0);
    return json(.{ .status = .runtime_error, .message = what });
}

/// Flags bitmask: bits 0..1 tier (0=auto, 1=general, 2=bitpack, 3=compare), bit 2 no-deadlock,
/// bit 3 symbolic, bit 4 auto-symmetry, bit 5 capture state graph. Other bits are reserved.
export fn wasm_check(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    flags: u32,
) ?[*]u8 {
    result_len = 0;
    const tla = tla_ptr orelse return invalid("TLA+ buffer pointer is null");
    if (tla_len == 0 or tla_len > buffer_max) return invalid("Invalid TLA+ buffer length");
    if (cfg_len > buffer_max) return invalid("Invalid configuration buffer length");
    if (cfg_len != 0 and cfg_ptr == null) return invalid("Configuration buffer pointer is null");
    const known_flags =
        flag_tier_mask | flag_no_deadlock | flag_symbolic | flag_auto_symmetry | flag_graph;
    if (flags & ~known_flags != 0) {
        return invalid("Unknown checker flags");
    }
    const cfg = if (cfg_len == 0) null else cfg_ptr.?[0..cfg_len];
    const mode: types.TierMode = @fromBackingInt(@intCast(flags & flag_tier_mask));
    if ((mode == .force_bitpack or mode == .compare_tiers) and !pipeline.supports_bitpack) {
        return invalid("Bitpack tier is unsupported in this build; use auto or general");
    }
    assert(tla_len > 0);
    assert(tla_len <= buffer_max);
    assert(cfg_len == 0 or cfg.?.len == cfg_len);
    const opts: types.CheckOptions = .{
        .workers = 1,
        .check_deadlock = flags & flag_no_deadlock == 0,
        .tier_mode = mode,
        .symbolic = flags & flag_symbolic != 0,
        .auto_symmetry = flags & flag_auto_symmetry != 0,
        .capture_graph_max = if (flags & flag_graph != 0) wasm_graph_max_states else 0,
    };
    var result = pipeline.check_buffers(allocator, .failing, tla[0..tla_len], cfg, opts);
    defer result.deinit(allocator);
    return json(result);
}

/// Returns translated TLA+ bytes, or a JSON object describing a translation failure.
export fn wasm_pcal_translate(src_ptr: ?[*]const u8, src_len: usize) ?[*]u8 {
    result_len = 0;
    const src = src_ptr orelse return invalid("PlusCal buffer pointer is null");
    if (src_len == 0 or src_len > buffer_max) return invalid("Invalid PlusCal buffer length");
    assert(src_len <= buffer_max);
    assert(result_len == 0);
    const result = pcal.translate(allocator, src[0..src_len], .{ .nocfg = true }) catch |err| {
        return json(.{ .status = .parse_error, .message = @errorName(err) });
    };
    assert(result.cfg == null);
    return publish(result.output);
}

/// Handles one JSON-RPC 2.0 / LSP 3.17 message and returns a JSON array of outgoing messages.
export fn wasm_lsp_handle(req_ptr: ?[*]const u8, req_len: usize) ?[*]u8 {
    result_len = 0;
    const req = req_ptr orelse return null;
    if (req_len == 0 or req_len > buffer_max) return null;
    assert(req_len <= buffer_max);
    assert(result_len == 0);
    if (lsp_server == null) lsp_server = lsp.Server.init(allocator);
    const out = lsp_server.?.handle_batch_json(req[0..req_len]) catch |err| switch (err) {
        error.OutOfMemory => return null,
    };
    return publish(out);
}

/// Resets and frees the in-memory WASM LSP server workspace.
export fn wasm_lsp_reset() void {
    assert(result_len <= std.math.maxInt(isize));
    if (lsp_server) |*srv| {
        srv.deinit();
        lsp_server = null;
    }
    assert(lsp_server == null);
}

const testing = std.testing;
const module = "---- MODULE M ----\nEXTENDS Naturals\nVARIABLE x\n" ++
    "Init == x = 0\nNext == IF x < 3 THEN x' = x + 1 ELSE UNCHANGED x\n" ++
    "Small == x < 2\n====\n";
const cfg_ok = "INIT Init\nNEXT Next\n";
const cfg_bad = cfg_ok ++ "INVARIANT Small\n";

fn decode(ptr: ?[*]u8, len: usize) !std.json.Parsed(std.json.Value) {
    const bytes = ptr orelse return error.MissingResult;
    assert(len >= 2);
    assert(bytes[0] == '{');
    assert(bytes[len - 1] == '}');
    defer wasm_free(bytes, len);
    return std.json.parseFromSlice(
        std.json.Value,
        testing.allocator,
        bytes[0..len],
        .{ .allocate = .alloc_always },
    );
}

test "wasm ABI checks an in-memory spec and reports its state counts" {
    const input = wasm_alloc(module.len) orelse return error.OutOfMemory;
    defer wasm_free(input, module.len);
    @memcpy(input[0..module.len], module);
    const ptr = wasm_check(input, module.len, cfg_ok, cfg_ok.len, 1);
    var result = try decode(ptr, wasm_result_len());
    defer result.deinit();
    try testing.expectEqualStrings("ok", result.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 4), result.value.object.get("distinct").?.integer);
}

test "wasm ABI returns a JSON invariant violation with its trace" {
    const ptr = wasm_check(module, module.len, cfg_bad, cfg_bad.len, 1);
    var result = try decode(ptr, wasm_result_len());
    defer result.deinit();
    try testing.expectEqual(@as(i64, 12), result.value.object.get("exit_code").?.integer);
    try testing.expectEqualStrings("Small", result.value.object.get("violated_name").?.string);
    try testing.expect(result.value.object.get("trace_text").?.string.len > 0);
}

test "wasm ABI returns diagnostics for invalid input and syntax errors" {
    const ptr = wasm_check(module, module.len, null, 2, 0);
    var missing = try decode(ptr, wasm_result_len());
    defer missing.deinit();
    try testing.expectEqualStrings("runtime_error", missing.value.object.get("status").?.string);
    const bad = wasm_check("bad", 3, cfg_ok, cfg_ok.len, 1);
    var syntax = try decode(bad, wasm_result_len());
    defer syntax.deinit();
    try testing.expectEqual(@as(i64, 150), syntax.value.object.get("exit_code").?.integer);
}

test "wasm ABI translates PlusCal and returns caller-owned source bytes" {
    const pcal_src = "---- MODULE M ----\nEXTENDS Naturals\n" ++
        "(* --algorithm M { variable x = 0; { A: x := x + 1; } } *)\n====\n";
    const ptr = wasm_pcal_translate(pcal_src, pcal_src.len) orelse return error.MissingResult;
    const len = wasm_result_len();
    defer wasm_free(ptr, len);
    const cfg = "SPECIFICATION Spec\n";
    const checked = wasm_check(ptr, len, cfg, cfg.len, 1);
    var result = try decode(checked, wasm_result_len());
    defer result.deinit();
    try testing.expectEqualStrings("ok", result.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 2), result.value.object.get("distinct").?.integer);
}

fn check_translation(source: []const u8, cfg: []const u8) !std.json.Parsed(std.json.Value) {
    assert(source.len != 0);
    assert(cfg.len != 0);
    var result = try pcal.translate(testing.allocator, source, .{ .nocfg = true });
    defer result.deinit(testing.allocator);
    const checked = wasm_check(result.output.ptr, result.output.len, cfg.ptr, cfg.len, 1);
    return decode(checked, wasm_result_len());
}

test "translated procedure restores locals through recursive tail call and return" {
    const source = "---- MODULE M ----\nEXTENDS Naturals, Sequences\n" ++
        "(* --algorithm M { variables total = 0; " ++
        "procedure P(n = 0) variable original = 7; { " ++
        "Entry: if (n > 0) { total := total + n; call P(n - 1); return; } " ++
        "else { original := 42; return; } } " ++
        "{ Begin: call P(2); Finish: skip; } } *)\n" ++
        "Correct == pc = \"Done\" => total = 3 /\\ original = 7 /\\ stack = <<>>\n====\n";
    var parsed = try check_translation(source, "SPECIFICATION Spec\nINVARIANT Correct\n");
    defer parsed.deinit();
    try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 6), parsed.value.object.get("distinct").?.integer);
}

test "translated with and simultaneous nested writes preserve old values" {
    const source = "---- MODULE M ----\nEXTENDS Naturals\n" ++
        "(* --algorithm M { variables f = <<<<1, 2>>>>, v = 0; " ++
        "{ Pick: with (n \\in 2..3, m = n+1) { " ++
        "f[1][1] := f[1][2] || f[1][2] := f[1][1] || v := m; } " ++
        "Check: await v >= 3; } } *)\n" ++
        "Correct == pc = \"Done\" => f = <<<<2, 1>>>> /\\ v \\in 3..4\n====\n";
    var parsed = try check_translation(source, "SPECIFICATION Spec\nINVARIANT Correct\n");
    defer parsed.deinit();
    try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 5), parsed.value.object.get("distinct").?.integer);
}

test "translated print and assert are executable TLC operators" {
    const source = "---- MODULE M ----\nEXTENDS TLC\n" ++
        "(* --algorithm M begin A: print \"ready\"; assert FALSE; end algorithm; *)\n====\n";
    var parsed = try check_translation(source, "SPECIFICATION Spec\n");
    defer parsed.deinit();
    try testing.expectEqualStrings("assertion", parsed.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 1), parsed.value.object.get("distinct").?.integer);
}

test "repeated wasm_check and wasm_pcal_translate calls do not leak" {
    const source = "---- MODULE M ----\n" ++
        "(* --algorithm M { variable x = 0; { A: x := 1; } } *)\n====\n";
    const cfg = "SPECIFICATION Spec\n";
    var i: usize = 0;
    while (i < 5) : (i += 1) {
        const ptr = wasm_pcal_translate(source.ptr, source.len) orelse return error.Failed;
        const len = wasm_result_len();
        defer wasm_free(ptr, len);
        const checked = wasm_check(ptr, len, cfg.ptr, cfg.len, 1);
        var parsed = try decode(checked, wasm_result_len());
        defer parsed.deinit();
        try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
        try testing.expectEqual(@as(i64, 2), parsed.value.object.get("distinct").?.integer);
    }
}

test "wasm_check with flag_symbolic proves huge 1..10^9 domain without leaks" {
    const source =
        \\---- MODULE WasmBank ----
        \\EXTENDS Integers
        \\VARIABLES a, b
        \\Init == a \in 1..1000000000 /\ b = 1000000000 - a
        \\Transfer(amt) == amt <= a /\ a' = a - amt /\ b' = b + amt
        \\Next == (\E amt \in 1..1000000000 : Transfer(amt)) \/ UNCHANGED <<a, b>>
        \\Inv == a >= 0 /\ b >= 0 /\ a + b = 1000000000
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    const checked = wasm_check(source.ptr, source.len, cfg.ptr, cfg.len, 1 | flag_symbolic);
    var parsed = try decode(checked, wasm_result_len());
    defer parsed.deinit();
    try testing.expectEqualStrings("ok", parsed.value.object.get("status").?.string);
    try testing.expect(parsed.value.object.get("symbolic_active").?.bool);
    try testing.expect(parsed.value.object.get("symbolic_proved").?.bool);
    try testing.expectEqual(@as(i64, 0), parsed.value.object.get("symbolic_k").?.integer);
}

test "wasm_check with flag_auto_symmetry collapses symmetric states without leaks" {
    const source =
        \\---- MODULE WasmSym ----
        \\CONSTANT P
        \\VARIABLE s
        \\Init == s = [p \in P |-> 0]
        \\Next == \E p \in P : s' = [s EXCEPT ![p] = 1]
        \\Inv == \A p \in P : s[p] \in {0, 1}
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2, p3, p4}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    const plain = wasm_check(source.ptr, source.len, cfg.ptr, cfg.len, 0);
    var p_res = try decode(plain, wasm_result_len());
    defer p_res.deinit();
    try testing.expectEqualStrings("ok", p_res.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 16), p_res.value.object.get("distinct").?.integer);
    try testing.expect(!p_res.value.object.get("auto_sym_active").?.bool);

    const sym = wasm_check(source.ptr, source.len, cfg.ptr, cfg.len, flag_auto_symmetry);
    var s_res = try decode(sym, wasm_result_len());
    defer s_res.deinit();
    try testing.expectEqualStrings("ok", s_res.value.object.get("status").?.string);
    try testing.expectEqual(@as(i64, 5), s_res.value.object.get("distinct").?.integer);
    try testing.expect(s_res.value.object.get("auto_sym_active").?.bool);
    try testing.expectEqual(@as(i64, 1), s_res.value.object.get("auto_sym_blocks").?.integer);
    try testing.expectEqual(@as(i64, 4), s_res.value.object.get("auto_sym_elems").?.integer);

    const bad = wasm_check(source.ptr, source.len, cfg.ptr, cfg.len, 64);
    var b_res = try decode(bad, wasm_result_len());
    defer b_res.deinit();
    try testing.expectEqualStrings("runtime_error", b_res.value.object.get("status").?.string);
}

test "wasm_check with flag_graph exports CsrGraph, states_text and level_counts" {
    const ok_ptr = wasm_check(module, module.len, cfg_ok, cfg_ok.len, flag_graph);
    var ok_res = try decode(ok_ptr, wasm_result_len());
    defer ok_res.deinit();
    try testing.expectEqualStrings("ok", ok_res.value.object.get("status").?.string);
    const g = ok_res.value.object.get("graph").?.object;
    try testing.expectEqual(@as(i64, 4), g.get("state_count").?.integer);
    try testing.expectEqual(@as(usize, 5), g.get("offsets").?.array.items.len);
    try testing.expectEqual(@as(i64, -1), g.get("parent").?.array.items[0].integer);
    const st_arr = ok_res.value.object.get("states_text").?.array.items;
    const lv_arr = ok_res.value.object.get("level_counts").?.array.items;
    try testing.expectEqual(@as(usize, 4), st_arr.len);
    try testing.expectEqual(@as(usize, 4), lv_arr.len);
    try testing.expectEqualStrings("x", ok_res.value.object.get("vars").?.array.items[0].string);

    const viol_ptr = wasm_check(module, module.len, cfg_bad, cfg_bad.len, flag_graph);
    var viol_res = try decode(viol_ptr, wasm_result_len());
    defer viol_res.deinit();
    try testing.expectEqualStrings("invariant", viol_res.value.object.get("status").?.string);
    const vg = viol_res.value.object.get("graph").?.object;
    try testing.expect(vg.get("state_count").?.integer >= 3);
    try testing.expect(viol_res.value.object.get("trace_text").?.string.len > 0);
}

test "pipeline capture_graph_max omits huge CSR but keeps level_counts" {
    const opts: types.CheckOptions = .{
        .workers = 1,
        .capture_graph_max = 2,
    };
    var res = pipeline.check_buffers(testing.allocator, .failing, module, cfg_ok, opts);
    defer res.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, res.status);
    const ge = res.graph_export.?;
    try testing.expectEqual(@as(u32, 0), ge.graph.state_count);
    try testing.expectEqual(@as(usize, 0), ge.states_text.len);
    try testing.expectEqual(@as(usize, 4), ge.level_counts.len);
    try testing.expectEqual(@as(usize, 1), ge.vars.len);
}
