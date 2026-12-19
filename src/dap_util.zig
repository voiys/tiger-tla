//! Pure value-formatting, hit-condition and path helpers for the DAP session (`dap.zig`).
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const jsonrpc = @import("jsonrpc.zig");
const lsp_text = @import("lsp_text.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const max_dap_bytes: usize = jsonrpc.max_message_bytes;
const dap_types = @import("dap_types.zig");
const HitOp = dap_types.HitOp;
const max_var_handles = dap_types.max_var_handles;
const max_expand_elems = dap_types.max_expand_elems;

/// Formats `v` into `out`; an unformattable value renders as `?`, OOM propagates.
pub fn format_or_q(
    gpa: Allocator,
    pool: *value.ValuePool,
    v: ValueId,
    out: *std.ArrayList(u8),
) !void {
    assert(v != value.none);
    const start = out.items.len;
    pool.format_value(v, out) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.EvalFailed => try out.appendSlice(gpa, "?"),
    };
    assert(out.items.len > start);
}

pub fn append_dap_variable_json(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    name: []const u8,
    val_str: []const u8,
    type_name: []const u8,
    var_ref: u32,
) !void {
    assert(name.len > 0);
    assert(var_ref <= max_var_handles);
    try out.appendSlice(gpa, "{\"name\":");
    try lsp_text.append_json_string(gpa, out, name);
    try out.appendSlice(gpa, ",\"value\":");
    try lsp_text.append_json_string(gpa, out, val_str);
    try out.appendSlice(gpa, ",\"type\":");
    try lsp_text.append_json_string(gpa, out, type_name);
    try out.print(gpa, ",\"variablesReference\":{d}}}", .{var_ref});
}

pub fn value_type_name(p: *const value.ValuePool, vid: ValueId) []const u8 {
    assert(vid != value.none);
    const tname: []const u8 = switch (p.tag(vid)) {
        .bool_v => "Bool",
        .int_v => "Int",
        .str_v => "String",
        .model_v => "ModelValue",
        .tuple => "Sequence",
        .record => "Record",
        .fcn, .lazy_fcn => "Function",
        .undef => "Undef",
        else => "Set",
    };
    assert(tname.len > 0);
    return tname;
}

pub fn is_expandable_value(p: *const value.ValuePool, vid: ValueId) bool {
    assert(vid != value.none);
    const t = p.tag(vid);
    const exp = switch (t) {
        .record, .fcn, .tuple => p.fcn_len(vid) > 0,
        .set_enum => p.kids_slice(vid).len > 0,
        .interval => blk: {
            const e = p.get(vid);
            const hi = p.interval_hi(vid);
            break :blk hi >= e.i and (hi - e.i) < max_expand_elems;
        },
        else => p.is_set(vid) and p.enumerable(vid),
    };
    assert(t != .int_v or !exp);
    return exp;
}

pub fn page_limit(total: u32, start: usize, count: usize) usize {
    const cap = @min(@as(usize, total), @as(usize, max_expand_elems));
    if (start >= cap) return start;
    const lim = if (count == 0) cap else @min(cap, start + count);
    assert(lim >= start);
    assert(lim <= max_expand_elems);
    return lim;
}

pub fn rows_equal(
    p: *value.ValuePool,
    a: []const ValueId,
    b: []const ValueId,
) error{OutOfMemory}!bool {
    assert(a.len == b.len);
    assert(a.len <= 4096);
    for (a, b) |av, bv| {
        if (av == bv) continue;
        if (!(p.value_eq(av, bv) catch |e|
            if (e == error.OutOfMemory) return error.OutOfMemory else false)) return false;
    }
    return true;
}

pub fn hash_row(p: *value.ValuePool, row: []const ValueId) u64 {
    assert(row.len <= 4096);
    var h: u64 = 0xcbf29ce484222325;
    for (row) |v| {
        const fp = p.value_fp(v) catch value.Fp128.zero;
        h = value.ValuePool.mix_add(h, fp.fold64());
    }
    const out = value.ValuePool.mix_finish(h);
    assert(row.len == 0 or out != 0 or h == 0);
    return out;
}

const ParsedHit = struct { op: HitOp = .none, target: u32 = 0 };

pub fn parse_hit_condition(raw_opt: ?[]const u8) ParsedHit {
    const raw = raw_opt orelse return .{};
    const s = std.mem.trim(u8, raw, " \t");
    if (s.len == 0) return .{};
    assert(s.len <= max_dap_bytes);
    if (std.mem.startsWith(u8, s, ">=")) {
        const n = std.fmt.parseUnsigned(u32, std.mem.trim(u8, s[2..], " "), 10) catch return .{};
        return if (n > 0) .{ .op = .ge, .target = n } else .{};
    }
    if (std.mem.startsWith(u8, s, "==")) {
        const n = std.fmt.parseUnsigned(u32, std.mem.trim(u8, s[2..], " "), 10) catch return .{};
        return if (n > 0) .{ .op = .eq, .target = n } else .{};
    }
    if (s[0] == '>') {
        const n = std.fmt.parseUnsigned(u32, std.mem.trim(u8, s[1..], " "), 10) catch return .{};
        return .{ .op = .gt, .target = n };
    }
    if (s[0] == '%') {
        const n = std.fmt.parseUnsigned(u32, std.mem.trim(u8, s[1..], " "), 10) catch return .{};
        return if (n > 0) .{ .op = .mod, .target = n } else .{};
    }
    const n = std.fmt.parseUnsigned(u32, s, 10) catch return .{};
    assert(n == 0 or n >= 1);
    return if (n > 0) .{ .op = .eq, .target = n } else .{};
}

pub fn parse_line_number_from_loc(loc: []const u8) ?u32 {
    assert(loc.len <= max_dap_bytes);
    const idx = std.mem.indexOf(u8, loc, "line ") orelse return null;
    const after = loc[idx + 5 ..];
    var end: usize = 0;
    while (end < after.len and std.ascii.isDigit(after[end])) : (end += 1) {}
    if (end == 0) return null;
    const ln = std.fmt.parseUnsigned(u32, after[0..end], 10) catch return null;
    assert(ln == 0 or ln >= 1);
    return if (ln > 0) ln else null;
}

pub fn paths_match(a: []const u8, b: []const u8) bool {
    assert(a.len > 0);
    assert(b.len > 0);
    if (std.mem.eql(u8, a, b)) return true;
    return std.mem.eql(u8, std.fs.path.basename(a), std.fs.path.basename(b));
}

pub fn resolve_cfg_path_owned(gpa: Allocator, spec_path: []const u8, cfg_opt: ?[]const u8) ![]u8 {
    assert(spec_path.len > 0);
    if (cfg_opt) |cp| return try gpa.dupe(u8, cp);
    if (std.mem.endsWith(u8, spec_path, ".tla")) {
        const stem = spec_path[0 .. spec_path.len - 4];
        const out = try std.mem.concat(gpa, u8, &.{ stem, ".cfg" });
        assert(out.len == spec_path.len);
        return out;
    }
    return try std.mem.concat(gpa, u8, &.{ spec_path, ".cfg" });
}
