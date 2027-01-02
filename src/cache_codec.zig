//! Envelope framing, Stage 1/Stage 2 payload codecs, and Stage 2 invariant re-check.

const std = @import("std");
const assert = std.debug.assert;
const Blake3 = std.crypto.hash.Blake3;
const cache_types = @import("cache_types.zig");
const disk_store = @import("disk_store.zig");
const disk_store_codec = @import("disk_store_codec.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const Error = cache_types.Error;
const Digest = cache_types.Digest;
const cache_magic = cache_types.cache_magic;
const cache_format_version = cache_types.cache_format_version;
const envelope_header_len = cache_types.envelope_header_len;
const envelope_footer_len = cache_types.envelope_footer_len;
const envelope_overhead = cache_types.envelope_overhead;
const max_cache_file_bytes = cache_types.max_cache_file_bytes;
const max_text_field_len = cache_types.max_text_field_len;
const max_var_count = cache_types.max_var_count;
const max_state_count = cache_types.max_state_count;
const EntryKind = cache_types.EntryKind;
const Stage1Entry = cache_types.Stage1Entry;
const Stage2Meta = cache_types.Stage2Meta;
const Stage2Entry = cache_types.Stage2Entry;
const EnvelopeResult = cache_types.EnvelopeResult;

// ==================================================================== Envelope & Payload Codecs

/// Wraps `payload` with the verified 64-byte header and 32-byte BLAKE3 footer.
pub fn encode_envelope(
    gpa: Allocator,
    kind: EntryKind,
    key: Digest,
    generation: u64,
    payload: []const u8,
) Error![]u8 {
    assert(payload.len <= max_cache_file_bytes - envelope_overhead);
    const total = envelope_overhead + payload.len;
    const out = try gpa.alloc(u8, total);
    @memcpy(out[0..8], &cache_magic);
    std.mem.writeInt(u32, out[8..12], cache_format_version, .little);
    std.mem.writeInt(u32, out[12..16], @backingInt(kind), .little);
    std.mem.writeInt(u64, out[16..24], generation, .little);
    std.mem.writeInt(u64, out[24..32], payload.len, .little);
    @memcpy(out[32..64], &key);
    @memcpy(out[64 .. 64 + payload.len], payload);
    var digest: Digest = undefined;
    Blake3.hash(out[0 .. 64 + payload.len], &digest, .{});
    @memcpy(out[64 + payload.len .. total], &digest);
    assert(out.len == total);
    return out;
}

/// Verifies magic, version, entry kind, key binding, length, and BLAKE3 footer.
/// Never fails with an error or trusts corrupt bytes; returns clean `.miss`.
pub fn decode_envelope(
    raw: []const u8,
    expected_kind: EntryKind,
    expected_key: Digest,
) EnvelopeResult {
    assert(expected_key.len == 32);
    assert(envelope_overhead == 96);
    if (raw.len < envelope_overhead) return .{ .miss = .corrupt_truncated };
    if (!std.mem.eql(u8, raw[0..8], &cache_magic)) return .{ .miss = .corrupt_magic };
    const ver = std.mem.readInt(u32, raw[8..12], .little);
    if (ver != cache_format_version) return .{ .miss = .corrupt_version };
    const kind_raw = std.mem.readInt(u32, raw[12..16], .little);
    if (kind_raw != @backingInt(expected_kind)) return .{ .miss = .corrupt_kind };
    const gen = std.mem.readInt(u64, raw[16..24], .little);
    const plen = std.mem.readInt(u64, raw[24..32], .little);
    if (plen > raw.len - envelope_overhead or raw.len != envelope_overhead + plen) {
        return .{ .miss = .corrupt_truncated };
    }
    const body_end = envelope_header_len + @as(usize, @intCast(plen));
    var expected_mac: Digest = undefined;
    Blake3.hash(raw[0..body_end], &expected_mac, .{});
    if (!std.mem.eql(u8, &expected_mac, raw[body_end .. body_end + envelope_footer_len])) {
        return .{ .miss = .corrupt_checksum };
    }
    if (!std.mem.eql(u8, raw[32..64], &expected_key)) {
        return .{ .miss = .corrupt_key_mismatch };
    }
    return .{ .ok = .{ .generation = gen, .payload = raw[envelope_header_len..body_end] } };
}

fn put_opt_str(gpa: Allocator, out: *std.ArrayList(u8), s_opt: ?[]const u8) Error!void {
    assert(out.items.len <= max_cache_file_bytes);
    if (s_opt) |s| {
        assert(s.len <= max_text_field_len);
        try disk_store.put_u8(gpa, out, 1);
        try disk_store.put_bytes(gpa, out, s);
    } else {
        try disk_store.put_u8(gpa, out, 0);
    }
    assert(out.items.len >= 1);
}

/// Maps a `Cursor` read result to `null` for corrupt input and forwards `OutOfMemory`.
fn soft(result: anytype) Error!?@typeInfo(@TypeOf(result)).error_union.payload {
    assert(@typeInfo(@TypeOf(result)) == .error_union);
    const payload = result catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.CorruptChunk,
        error.BadMagic,
        error.TruncatedStream,
        error.CorruptData,
        error.SignatureMismatch,
        error.Unsupported,
        error.IoError,
        => return null,
    };
    assert(@typeInfo(@TypeOf(payload)) != .error_union);
    return payload;
}

fn decode_opt_str(gpa: Allocator, cur: *disk_store.Cursor, out: *?[]const u8) Error!bool {
    assert(cur.pos <= cur.data.len);
    assert(out.* == null);
    const tag = cur.read_u8() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    if (tag == 0) return true;
    if (tag != 1) return false;
    const sl = cur.read_bytes() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    if (sl.len > max_text_field_len) return false;
    out.* = try gpa.dupe(u8, sl);
    return true;
}

pub fn encode_stage1_payload(gpa: Allocator, e: *const Stage1Entry) Error![]u8 {
    assert(e.distinct <= e.generated or e.generated == 0);
    assert(e.init_distinct <= e.init_generated or e.init_generated == 0);
    assert(e.loop_to == null or e.loop_to.? >= -1);
    assert(e.outdegree.min <= e.outdegree.max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try encode_stage1_meta(gpa, &out, e);
    try out.appendSlice(gpa, &e.invariants_hash);
    try put_opt_str(gpa, &out, e.violated_name);
    try put_opt_str(gpa, &out, e.message);
    try put_opt_str(gpa, &out, e.trace_summary);
    return out.toOwnedSlice(gpa);
}

fn encode_stage1_meta(gpa: Allocator, out: *std.ArrayList(u8), e: *const Stage1Entry) Error!void {
    assert(e.loop_to == null or e.loop_to.? >= -1);
    assert(e.outdegree.min <= e.outdegree.max);
    try disk_store.put_u8(gpa, out, @backingInt(e.status));
    const flags: u8 = @as(u8, @intFromBool(e.eval_nested)) |
        (@as(u8, @intFromBool(e.initial_violation)) << 1) |
        (@as(u8, @intFromBool(e.safety_temporal)) << 2) |
        (@as(u8, @intFromBool(e.used_bitpack)) << 3) |
        (@as(u8, @intFromBool(e.por_active)) << 4) |
        (@as(u8, @intFromBool(e.symbolic_active)) << 5) |
        (@as(u8, @intFromBool(e.symbolic_proved)) << 6) |
        (@as(u8, @intFromBool(e.auto_sym_active)) << 7);
    try disk_store.put_u8(gpa, out, flags);
    try disk_store.put_u32(gpa, out, e.eval_code);
    for ([_]u64{ e.generated, e.distinct, e.queue }) |v| try disk_store.put_u64(gpa, out, v);
    try disk_store.put_u32(gpa, out, e.depth);
    for ([_]u64{ e.init_generated, e.init_distinct }) |v| try disk_store.put_u64(gpa, out, v);
    if (e.loop_to) |lt| {
        try disk_store.put_u8(gpa, out, 1);
        try disk_store.put_i64(gpa, out, lt);
    } else {
        try disk_store.put_u8(gpa, out, 0);
    }
    const od = e.outdegree;
    for ([_]u32{ od.min, od.avg, od.p95, od.max }) |v| try disk_store.put_u32(gpa, out, v);
    try disk_store.put_u32(gpa, out, e.por_components);
    try disk_store.put_u32(gpa, out, e.por_invisible);
    try disk_store.put_u64(gpa, out, e.por_ample_commits);
    try disk_store.put_u32(gpa, out, e.symbolic_k);
    try disk_store.put_u32(gpa, out, e.auto_sym_blocks);
    try disk_store.put_u32(gpa, out, e.auto_sym_elems);
    try disk_store.put_u8(gpa, out, @backingInt(e.fault.phase));
    try disk_store.put_u8(gpa, out, @backingInt(e.fault.origin));
    try disk_store.put_u8(gpa, out, @backingInt(e.fault.recovery));
    const op: u32 = if (e.fault.operator) |id| @backingInt(id) else std.math.maxInt(u32);
    try disk_store.put_u32(gpa, out, op);
}

fn decode_outdegree(cur: *disk_store.Cursor) Error!?types.OutdegreeStats {
    assert(cur.pos <= cur.data.len);
    const od: types.OutdegreeStats = .{
        .min = (try soft(cur.read_u32())) orelse return null,
        .avg = (try soft(cur.read_u32())) orelse return null,
        .p95 = (try soft(cur.read_u32())) orelse return null,
        .max = (try soft(cur.read_u32())) orelse return null,
    };
    if (od.min > od.max or od.avg > od.max or od.p95 > od.max) return null;
    assert(od.min <= od.max);
    return od;
}

fn decode_fault(cur: *disk_store.Cursor) Error!?types.EvalFault {
    assert(cur.pos > 0);
    assert(cur.pos <= cur.data.len);
    const phase = (try soft(cur.read_u8())) orelse return null;
    const origin = (try soft(cur.read_u8())) orelse return null;
    const recovery = (try soft(cur.read_u8())) orelse return null;
    const op = (try soft(cur.read_u32())) orelse return null;
    const fault: types.EvalFault = .{
        .operator = if (op == std.math.maxInt(u32)) null else blk: {
            break :blk std.enums.fromInt(types.ModuleOp, op) orelse return null;
        },
        .phase = std.enums.fromInt(types.EvalPhase, phase) orelse return null,
        .origin = std.enums.fromInt(types.FaultOrigin, origin) orelse return null,
        .recovery = std.enums.fromInt(types.Recovery, recovery) orelse return null,
    };
    if (fault.phase == .none and fault.recovery != .none) return null;
    return fault;
}

fn decode_stage1_meta(cur: *disk_store.Cursor) Error!?Stage1Entry {
    assert(cur.pos == 0);
    assert(cur.data.len <= max_cache_file_bytes);
    const st_raw = (try soft(cur.read_u8())) orelse return null;
    const status = std.enums.fromInt(types.CheckStatus, st_raw) orelse return null;
    const flags = (try soft(cur.read_u8())) orelse return null;
    const eval_code_u32 = (try soft(cur.read_u32())) orelse return null;
    if (eval_code_u32 > std.math.maxInt(u16)) return null;
    if (eval_code_u32 != 0 and status != .runtime_error) return null;
    const eval_nested = (flags & 1) != 0;
    if (eval_nested and eval_code_u32 == 0) return null;
    const generated = (try soft(cur.read_u64())) orelse return null;
    const distinct = (try soft(cur.read_u64())) orelse return null;
    const queue = (try soft(cur.read_u64())) orelse return null;
    if (generated > 0 and distinct > generated) return null;
    const depth = (try soft(cur.read_u32())) orelse return null;
    const init_generated = (try soft(cur.read_u64())) orelse return null;
    const init_distinct = (try soft(cur.read_u64())) orelse return null;
    if (init_generated > 0 and init_distinct > init_generated) return null;
    const has_loop = (try soft(cur.read_u8())) orelse return null;
    if (has_loop > 1) return null;
    const loop_to: ?i64 = if (has_loop == 1) blk: {
        const lt = (try soft(cur.read_i64())) orelse return null;
        if (lt < -1) return null;
        break :blk lt;
    } else null;
    const outdegree = (try decode_outdegree(cur)) orelse return null;
    const por_comp = (try soft(cur.read_u32())) orelse return null;
    const por_inv = (try soft(cur.read_u32())) orelse return null;
    const por_commits = (try soft(cur.read_u64())) orelse return null;
    const sym_k = (try soft(cur.read_u32())) orelse return null;
    const sym_blocks = (try soft(cur.read_u32())) orelse return null;
    const sym_elems = (try soft(cur.read_u32())) orelse return null;
    const fault = (try decode_fault(cur)) orelse return null;
    if (@max(por_comp, por_inv) > std.math.maxInt(u16)) return null;
    if (@max(sym_blocks, sym_elems) > std.math.maxInt(u16)) return null;
    return .{
        .status = status,
        .generated = generated,
        .distinct = distinct,
        .queue = queue,
        .depth = depth,
        .init_generated = init_generated,
        .init_distinct = init_distinct,
        .loop_to = loop_to,
        .outdegree = outdegree,
        .used_bitpack = (flags & 8) != 0,
        .eval_code = @intCast(eval_code_u32),
        .fault = fault,
        .eval_nested = eval_nested,
        .initial_violation = (flags & 2) != 0,
        .safety_temporal = (flags & 4) != 0,
        .por_active = (flags & 16) != 0,
        .por_components = @intCast(por_comp),
        .por_invisible = @intCast(por_inv),
        .por_ample_commits = por_commits,
        .symbolic_active = (flags & 32) != 0,
        .symbolic_proved = (flags & 64) != 0,
        .symbolic_k = sym_k,
        .auto_sym_active = (flags & 128) != 0,
        .auto_sym_blocks = @intCast(sym_blocks),
        .auto_sym_elems = @intCast(sym_elems),
    };
}

pub fn decode_stage1_payload(gpa: Allocator, payload: []const u8) Error!?Stage1Entry {
    assert(payload.len <= max_cache_file_bytes);
    var cur: disk_store.Cursor = .{ .data = payload };
    var entry = (try decode_stage1_meta(&cur)) orelse return null;
    assert(cur.pos <= cur.data.len);
    const inv_slice = (try soft(cur.take(32))) orelse return null;
    @memcpy(&entry.invariants_hash, inv_slice);
    errdefer entry.deinit(gpa);
    if (!try decode_opt_str(gpa, &cur, &entry.violated_name) or
        !try decode_opt_str(gpa, &cur, &entry.message) or
        !try decode_opt_str(gpa, &cur, &entry.trace_summary) or
        cur.pos != cur.data.len)
    {
        entry.deinit(gpa);
        return null;
    }
    assert(entry.invariants_hash.len == 32);
    return entry;
}

pub fn encode_stage2_payload(gpa: Allocator, e: *const Stage2Entry) Error![]u8 {
    assert(e.var_names.len == e.var_count);
    assert(e.state_depths.len == 0 or e.state_depths.len == e.state_count);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try disk_store.put_u64(gpa, &out, e.meta.generated);
    try disk_store.put_u64(gpa, &out, e.meta.distinct);
    try disk_store.put_u32(gpa, &out, e.meta.depth);
    try disk_store.put_u64(gpa, &out, e.meta.init_generated);
    try disk_store.put_u64(gpa, &out, e.meta.init_distinct);
    const od = e.meta.outdegree;
    for ([_]u32{ od.min, od.avg, od.p95, od.max }) |x| try disk_store.put_u32(gpa, &out, x);
    try disk_store.put_u8(gpa, &out, e.packed_kind);
    try out.appendSlice(gpa, &e.layout_digest);
    try disk_store.put_u32(gpa, &out, e.var_count);
    try disk_store.put_u32(gpa, &out, e.state_count);
    for (e.var_names) |vn| try disk_store.put_bytes(gpa, &out, vn);
    try disk_store.put_u8(gpa, &out, @intFromBool(e.state_depths.len > 0));
    for (e.state_depths) |d| try disk_store.put_u32(gpa, &out, d);
    try disk_store.put_u64(gpa, &out, e.encoded_rows.len);
    try out.appendSlice(gpa, e.encoded_rows);
    return out.toOwnedSlice(gpa);
}

pub fn decode_stage2_payload(gpa: Allocator, payload: []const u8) Error!?Stage2Entry {
    assert(payload.len <= max_cache_file_bytes);
    var cur: disk_store.Cursor = .{ .data = payload };
    const meta: Stage2Meta = .{
        .generated = (try soft(cur.read_u64())) orelse return null,
        .distinct = (try soft(cur.read_u64())) orelse return null,
        .depth = (try soft(cur.read_u32())) orelse return null,
        .init_generated = (try soft(cur.read_u64())) orelse return null,
        .init_distinct = (try soft(cur.read_u64())) orelse return null,
        .outdegree = .{
            .min = (try soft(cur.read_u32())) orelse return null,
            .avg = (try soft(cur.read_u32())) orelse return null,
            .p95 = (try soft(cur.read_u32())) orelse return null,
            .max = (try soft(cur.read_u32())) orelse return null,
        },
    };
    const packed_kind = (try soft(cur.read_u8())) orelse return null;
    if (cur.data.len - cur.pos < 32) return null;
    var layout_digest: Digest = undefined;
    @memcpy(&layout_digest, cur.data[cur.pos..][0..32]);
    cur.pos += 32;
    const var_count = (try soft(cur.read_u32())) orelse return null;
    const state_count = (try soft(cur.read_u32())) orelse return null;
    if (var_count > max_var_count or state_count > max_state_count) return null;
    const names = try gpa.alloc([]const u8, var_count);
    var filled: usize = 0;
    errdefer {
        for (names[0..filled]) |s| gpa.free(s);
        gpa.free(names);
    }
    var i: usize = 0;
    while (i < var_count) : (i += 1) {
        const sl = (try soft(cur.read_bytes())) orelse {
            for (names[0..filled]) |s| gpa.free(s);
            gpa.free(names);
            return null;
        };
        if (sl.len == 0 or sl.len > 4096) {
            for (names[0..filled]) |s| gpa.free(s);
            gpa.free(names);
            return null;
        }
        names[i] = try gpa.dupe(u8, sl);
        filled = i + 1;
    }
    var entry = (try decode_stage2_tail(gpa, &cur, meta, var_count, state_count, names)) orelse
        return null;
    entry.packed_kind = packed_kind;
    entry.layout_digest = layout_digest;
    return entry;
}

fn decode_stage2_tail(
    gpa: Allocator,
    cur: *disk_store.Cursor,
    meta: Stage2Meta,
    var_count: u32,
    state_count: u32,
    names: [][]const u8,
) Error!?Stage2Entry {
    assert(names.len == var_count);
    assert(cur.pos <= cur.data.len);
    const has_depths = (try soft(cur.read_u8())) orelse {
        free_var_names(gpa, names);
        return null;
    };
    if (has_depths > 1) {
        free_var_names(gpa, names);
        return null;
    }
    const depths = if (has_depths == 1)
        try gpa.alloc(u32, state_count)
    else
        try gpa.alloc(u32, 0);
    errdefer if (depths.len > 0) gpa.free(depths);
    for (depths) |*d| {
        d.* = (try soft(cur.read_u32())) orelse {
            if (depths.len > 0) gpa.free(depths);
            free_var_names(gpa, names);
            return null;
        };
    }
    const rlen = (try soft(cur.read_u64())) orelse {
        if (depths.len > 0) gpa.free(depths);
        free_var_names(gpa, names);
        return null;
    };
    if (rlen > cur.data.len - cur.pos or cur.pos + @as(usize, @intCast(rlen)) != cur.data.len) {
        if (depths.len > 0) gpa.free(depths);
        free_var_names(gpa, names);
        return null;
    }
    const rows_bytes = try gpa.dupe(u8, cur.data[cur.pos..]);
    return .{
        .meta = meta,
        .var_count = var_count,
        .state_count = state_count,
        .var_names = names,
        .state_depths = depths,
        .encoded_rows = rows_bytes,
    };
}

fn free_var_names(gpa: Allocator, names: [][]const u8) void {
    assert(names.len <= max_var_count);
    for (names) |s| gpa.free(s);
    if (names.len > 0) gpa.free(names);
    assert(names.len <= max_var_count);
}

// ==================================================================== Stage 2 Invariant Re-Check

/// Evaluates all `env.invariants` directly over cached Stage 2 state rows
/// WITHOUT re-running BFS. Streams one row at a time into scratch memory.
/// Returns `null` if variable layout mismatches or cached row bytes are corrupt
/// (caller should treat as clean miss and fall back to BFS).
pub fn recheck_invariants_from_stage2(
    gpa: Allocator,
    env: *ModelEnv,
    entry: *const Stage2Entry,
) Error!?types.CheckResult {
    assert(env.frozen);
    assert(entry.var_names.len == entry.var_count);
    return recheck_invariants_from_stage2_masked(gpa, env, entry, &.{});
}

fn has_unskipped_invariants(n_invs: usize, skip_invs: []const bool) bool {
    assert(skip_invs.len == 0 or skip_invs.len == n_invs);
    assert(n_invs <= std.math.maxInt(u32));
    if (n_invs == 0) return false;
    if (skip_invs.len == 0) return true;
    for (skip_invs) |skip| {
        if (!skip) return true;
    }
    return false;
}

/// Evaluates non-skipped `env.invariants` over cached Stage 2 state rows using
/// allocation-free decoding and compiled IR evaluation (falling back to AST on demand).
pub fn recheck_invariants_from_stage2_masked(
    gpa: Allocator,
    env: *ModelEnv,
    entry: *const Stage2Entry,
    skip_invs: []const bool,
) Error!?types.CheckResult {
    assert(env.frozen);
    assert(entry.var_names.len == entry.var_count);
    if (entry.packed_kind != 0 or !vars_match(env, entry)) return null;
    if (!has_unskipped_invariants(env.invariants.items.len, skip_invs)) {
        return .{
            .status = .ok,
            .generated = entry.meta.generated,
            .distinct = entry.meta.distinct,
            .depth = entry.meta.depth,
            .init_generated = entry.meta.init_generated,
            .init_distinct = entry.meta.init_distinct,
        };
    }
    const row_buf = try gpa.alloc(ValueId, entry.var_count);
    defer gpa.free(row_buf);
    var scratch: disk_store_codec.CodecScratch = .{};
    defer scratch.deinit(gpa);
    var vm: general_ir.VmExec = .{};
    defer vm.deinit(gpa);
    var cur: disk_store.Cursor = .{ .data = entry.encoded_rows };
    defer if (env.drivers.items.len == 0) env.reset_scratch();

    var s: u32 = 0;
    while (s < entry.state_count) : (s += 1) {
        disk_store_codec.decode_row_scratch(
            gpa,
            &env.pool,
            &cur,
            entry.var_count,
            row_buf,
            &scratch,
            null,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return null;
        };
        if (try check_row_invariants(gpa, env, &vm, entry, s, row_buf, skip_invs)) |viol| {
            return viol;
        }
        if (env.pool.scratch_count() >= 4096) env.reset_scratch();
    }
    if (cur.pos != cur.data.len) return null;
    return .{
        .status = .ok,
        .generated = entry.meta.generated,
        .distinct = entry.meta.distinct,
        .depth = entry.meta.depth,
        .init_generated = entry.meta.init_generated,
        .init_distinct = entry.meta.init_distinct,
    };
}

pub fn vars_match(env: *const ModelEnv, entry: *const Stage2Entry) bool {
    assert(env.frozen);
    assert(entry.var_names.len == entry.var_count);
    if (env.var_count() != entry.var_count) return false;
    for (env.vars.items, 0..) |sid, idx| {
        if (!std.mem.eql(u8, env.name_text(sid), entry.var_names[idx])) return false;
    }
    return true;
}

fn eval_stage2_inv(
    env: *ModelEnv,
    vm: *general_ir.VmExec,
    idx: usize,
    inv: eval.Pred,
    row_buf: []const ValueId,
) value.Error!bool {
    assert(env.frozen);
    assert(row_buf.len == env.var_count());
    if (idx < env.compiled.invariants.len) {
        const c = env.compiled.invariants[idx];
        if (c.entry != general_ir.invalid_pc and c.source_node == inv.node) {
            const can_memo = c.masks_closed and c.is_pure_total and c.read_cur_mask != 0;
            const vr = if (can_memo)
                try vm.eval_bool_memo(&env.compiled, c.entry, env, row_buf, c.read_cur_mask)
            else
                try vm.eval_bool(&env.compiled, c.entry, env, row_buf, null);
            switch (vr) {
                .ok => |b| return b,
                .fallback, .eval_failed => env.pool.err_msg.clearRetainingCapacity(),
            }
        }
    }
    return env.eval_pred(inv, row_buf, null);
}

fn check_row_invariants(
    gpa: Allocator,
    env: *ModelEnv,
    vm: *general_ir.VmExec,
    entry: *const Stage2Entry,
    state_idx: u32,
    row_buf: []const ValueId,
    skip_invs: []const bool,
) Error!?types.CheckResult {
    assert(row_buf.len == env.var_count());
    assert(state_idx < entry.state_count);
    const depth = if (entry.state_depths.len == entry.state_count)
        entry.state_depths[state_idx]
    else
        entry.meta.depth;
    for (env.invariants.items, 0..) |inv, idx| {
        if (idx < skip_invs.len and skip_invs[idx]) continue;
        const holds = eval_stage2_inv(env, vm, idx, inv, row_buf) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return .{
                .status = .runtime_error,
                .eval_code = types.eval_code_invariant,
                .violated_name = try gpa.dupe(u8, env.name_text(inv.name)),
                .message = try gpa.dupe(u8, env.error_text()),
                .generated = entry.meta.generated,
                .distinct = entry.meta.distinct,
                .depth = depth,
                .init_generated = entry.meta.init_generated,
                .init_distinct = entry.meta.init_distinct,
            };
        };
        if (!holds) {
            return try build_stage2_violation(gpa, env, entry, inv.name, depth, row_buf);
        }
    }
    return null;
}

fn build_stage2_violation(
    gpa: Allocator,
    env: *ModelEnv,
    entry: *const Stage2Entry,
    inv_sid: StrId,
    depth: u32,
    row_buf: []const ValueId,
) Error!types.CheckResult {
    assert(inv_sid != invalid);
    assert(row_buf.len == env.var_count());
    const name = env.name_text(inv_sid);
    var trace: std.ArrayList(u8) = .empty;
    errdefer trace.deinit(gpa);
    try trace.print(gpa, "State {d}: <Cached reachable state>\n", .{@max(depth, 1)});
    for (env.vars.items, 0..) |v, k| {
        try trace.print(gpa, "/\\ {s} = ", .{env.name_text(v)});
        env.pool.format_value(row_buf[k], &trace) catch return error.OutOfMemory;
        try trace.append(gpa, '\n');
    }
    return .{
        .status = .invariant,
        .violated_name = try gpa.dupe(u8, name),
        .message = try std.fmt.allocPrint(
            gpa,
            "Invariant {s} is violated (verified from Stage 2 state-space cache).",
            .{name},
        ),
        .trace_text = try trace.toOwnedSlice(gpa),
        .generated = entry.meta.generated,
        .distinct = entry.meta.distinct,
        .depth = depth,
        .init_generated = entry.meta.init_generated,
        .init_distinct = entry.meta.init_distinct,
        .initial_violation = depth <= 1,
    };
}

test "cache preserves primary diagnostics independently of TLC recovery" {
    const gpa = std.testing.allocator;
    for ([_]types.CheckResult{
        .{
            .status = .runtime_error,
            .eval_code = types.eval_code_invariant,
            .fault = .{ .phase = .succ_inv, .recovery = .module },
            .message = "Evaluating invariant I failed.",
        },
        .{
            .status = .runtime_error,
            .eval_code = types.eval_code_spec,
            .fault = .{ .phase = .next_eval, .recovery = .graph },
            .message = "Evaluating Next failed.",
        },
    }) |primary| {
        var entry = try Stage1Entry.from_check_result(gpa, &primary, @splat(0));
        defer entry.deinit(gpa);
        const payload = try encode_stage1_payload(gpa, &entry);
        defer gpa.free(payload);
        var decoded = (try decode_stage1_payload(gpa, payload)).?;
        defer decoded.deinit(gpa);
        var result = try decoded.to_check_result(gpa);
        defer result.deinit(gpa);
        try std.testing.expectEqual(primary.eval_code, result.eval_code);
        try std.testing.expectEqualDeep(primary.fault, result.fault);
        try std.testing.expectEqualStrings(primary.message.?, result.message.?);
        try std.testing.expectEqual(@as(u8, 255), result.exit_code());
    }
}
