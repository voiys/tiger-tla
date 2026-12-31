//! Shared spec-loading, error-shaping and clamp helpers for the MCP tool runners.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const ast = eng.ast;
const cfg_parser = eng.cfg_parser;
const error_codes = eng.error_codes;
const eval = eng.eval;
const intern = eng.intern;
const jsonrpc = eng.lsp.jsonrpc;
const module_loader = eng.module_loader;
const parser = eng.parser;
const unicode_norm = eng.unicode_norm;

pub const allow_os_io = builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding;
pub const max_file_bytes: usize = 16 * 1024 * 1024;
const get_str = jsonrpc.get_str;
const get_bool = jsonrpc.get_bool;

pub const ToolOutcome = struct {
    payload: []u8,
    is_error: bool = false,
};

pub const LoadedSpec = struct {
    tla_src: []u8,
    cfg_src: ?[]u8 = null,
    spec_path: ?[]const u8 = null,
    cfg_path: ?[]const u8 = null,
    has_sibling_cfg: bool = false,
    inferred_cfg: bool = false,
    unicode_changed: bool = false,
    use_file_pipeline: bool = false,

    pub fn deinit(self: *LoadedSpec, gpa: std.mem.Allocator) void {
        assert(self.tla_src.len <= max_file_bytes + 65536);
        if (self.cfg_src) |c| assert(c.len <= max_file_bytes);
        gpa.free(self.tla_src);
        if (self.cfg_src) |c| gpa.free(c);
        self.* = undefined;
    }
};

pub fn read_disk_file(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(max_file_bytes == 16 * 1024 * 1024);
    if (comptime !allow_os_io) return error.FileSystemUnsupported;
    return eng.mem_util.read_file_capped(gpa, io, path, max_file_bytes);
}

pub fn make_tool_error(
    gpa: std.mem.Allocator,
    code: []const u8,
    comptime fmt: []const u8,
    args: anytype,
) !ToolOutcome {
    assert(code.len == 5);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(msg);
    try w.writeAll("{\"ok\":false,\"error_code\":");
    try error_codes.write_json_string(w, code);
    try w.writeAll(",\"message\":");
    try error_codes.write_json_string(w, msg);
    if (error_codes.lookup_code(code)) |info| {
        try w.writeAll(",\"hints\":[");
        for (info.hints, 0..) |h, i| {
            if (i > 0) try w.writeByte(',');
            try error_codes.write_json_string(w, h);
        }
        try w.writeByte(']');
    }
    try w.writeByte('}');
    const out = try aw.toOwnedSlice();
    assert(out.len > 2);
    return .{ .payload = out, .is_error = true };
}

pub fn load_spec_inputs(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: ?std.json.Value,
    want_cfg: bool,
) !union(enum) { ok: LoadedSpec, err: ToolOutcome } {
    assert(max_file_bytes == 16 * 1024 * 1024);
    const file_arg = get_str(args, "file") orelse
        get_str(args, "fileName") orelse
        get_str(args, "path");
    const inline_src = get_str(args, "tla") orelse get_str(args, "source");
    const do_unicode = get_bool(args, "unicode") orelse false;
    const do_fix = get_bool(args, "auto_fix") orelse false;
    if (file_arg == null and inline_src == null) {
        return .{ .err = try make_tool_error(
            gpa,
            "E5020",
            "Provide either `file` (path to .tla) or inline `source`/`tla`.",
            .{},
        ) };
    }
    const raw_tla: []u8 = if (inline_src) |s|
        try gpa.dupe(u8, s)
    else
        read_disk_file(gpa, io, file_arg.?) catch |e| {
            return .{ .err = try make_tool_error(
                gpa,
                "E1009",
                "Cannot read TLA+ file `{s}`: {s}",
                .{ file_arg.?, @errorName(e) },
            ) };
        };
    var owned_tla = raw_tla;
    errdefer gpa.free(owned_tla);
    var unicode_changed = false;
    if (do_unicode or do_fix) {
        var fx = try unicode_norm.analyze_and_fix(gpa, owned_tla, .{
            .unicode_only = !do_fix,
            .auto_fix = true,
        });
        defer fx.deinit(gpa);
        if (fx.changed) {
            unicode_changed = true;
            const dup = try gpa.dupe(u8, fx.output);
            gpa.free(owned_tla);
            owned_tla = dup;
        }
    }
    assert(owned_tla.len <= max_file_bytes + 65536);
    var loaded: LoadedSpec = .{
        .tla_src = owned_tla,
        .spec_path = if (inline_src == null) file_arg else null,
        .unicode_changed = unicode_changed,
    };
    errdefer loaded.deinit(gpa);
    if (want_cfg) {
        if (try resolve_cfg_input(gpa, io, args, &loaded)) |err_out| {
            loaded.deinit(gpa);
            return .{ .err = err_out };
        }
    }
    loaded.use_file_pipeline = allow_os_io and loaded.spec_path != null and
        !loaded.unicode_changed and !loaded.inferred_cfg and
        (loaded.cfg_path != null or loaded.has_sibling_cfg or loaded.cfg_src == null);
    return .{ .ok = loaded };
}

pub fn read_optional_cfg_file(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !union(enum) { found: []u8, missing, err: ToolOutcome } {
    assert(path.len > 0);
    assert(max_file_bytes == 16 * 1024 * 1024);
    if (read_disk_file(gpa, io, path)) |bytes| {
        return .{ .found = bytes };
    } else |err| switch (err) {
        error.FileNotFound => return .missing,
        error.OutOfMemory => return error.OutOfMemory,
        else => return .{ .err = try make_tool_error(
            gpa,
            "E2001",
            "Cannot read configuration file `{s}`: {s}",
            .{ path, @errorName(err) },
        ) },
    }
}

fn resolve_cfg_input(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: ?std.json.Value,
    loaded: *LoadedSpec,
) !?ToolOutcome {
    assert(loaded.tla_src.len <= max_file_bytes + 65536);
    assert(max_file_bytes == 16 * 1024 * 1024);
    const cfg_arg = get_str(args, "cfg") orelse
        get_str(args, "config") orelse
        get_str(args, "cfg_file");
    if (cfg_arg) |raw| {
        if (allow_os_io and std.mem.indexOfScalar(u8, raw, '\n') == null and
            std.ascii.endsWithIgnoreCase(raw, ".cfg"))
        {
            switch (try read_optional_cfg_file(gpa, io, raw)) {
                .found => |bytes| {
                    loaded.cfg_src = bytes;
                    loaded.cfg_path = raw;
                    return null;
                },
                .err => |err_out| return err_out,
                .missing => if (get_str(args, "cfg") == null and get_str(args, "config") == null) {
                    return try make_tool_error(
                        gpa,
                        "E2001",
                        "Cannot read configuration file `{s}`: FileNotFound",
                        .{raw},
                    );
                },
            }
        }
        loaded.cfg_src = try gpa.dupe(u8, raw);
        return null;
    }
    if (allow_os_io) {
        if (loaded.spec_path) |sp| {
            const sib = try sibling_cfg_path(gpa, sp);
            defer gpa.free(sib);
            switch (try read_optional_cfg_file(gpa, io, sib)) {
                .found => |bytes| {
                    loaded.cfg_src = bytes;
                    loaded.cfg_path = null;
                    loaded.has_sibling_cfg = true;
                    return null;
                },
                .err => |err_out| return err_out,
                .missing => {},
            }
        }
    }
    var inf = try unicode_norm.infer_cfg(gpa, loaded.tla_src);
    defer inf.deinit(gpa);
    assert(inf.cfg_text.len > 0);
    loaded.cfg_src = try gpa.dupe(u8, inf.cfg_text);
    loaded.inferred_cfg = true;
    return null;
}

fn sibling_cfg_path(gpa: std.mem.Allocator, spec_path: []const u8) ![]u8 {
    assert(spec_path.len > 0);
    const stem = if (std.ascii.endsWithIgnoreCase(spec_path, ".tla"))
        spec_path[0 .. spec_path.len - 4]
    else
        spec_path;
    const out = try std.mem.concat(gpa, u8, &.{ stem, ".cfg" });
    assert(out.len == stem.len + 4);
    return out;
}

pub const InlineEnvErr = union(enum) {
    parse: struct { name: []const u8, line: u32, col: u32 },
    cfg: []const u8,
    setup: []const u8,
};

pub const InlineEnv = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,

    pub fn deinit(self: *InlineEnv, gpa: std.mem.Allocator) void {
        self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }

    pub fn init(
        self: *InlineEnv,
        gpa: std.mem.Allocator,
        io: std.Io,
        spec: *const LoadedSpec,
        cfg_src: []const u8,
        eb: *std.ArrayList(u8),
        oe: *InlineEnvErr,
    ) error{ OutOfMemory, InitFailed }!void {
        assert(spec.tla_src.len > 0);
        assert(eb.items.len == 0);
        const s, const st, const c = .{ &self.strings, &self.store, &self.cfg };
        try s.init_in_place(gpa);
        errdefer s.deinit(gpa);
        ast.AstStore.init_in_place(st);
        errdefer st.deinit(gpa);
        ast.CfgSpec.init_in_place(c);
        errdefer c.deinit(gpa);
        var diag: parser.Diagnostic = .{};
        var ld: module_loader.Loaded = undefined;
        module_loader.load_source(gpa, io, s, st, spec.tla_src, &ld, &diag) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            oe.* = .{ .parse = .{ .name = @errorName(e), .line = diag.line, .col = diag.column } };
            return error.InitFailed;
        };
        const root = ld.root;
        ld.deinit(gpa);
        cfg_parser.parse(gpa, s, cfg_src, c) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            oe.* = .{ .cfg = @errorName(e) };
            return error.InitFailed;
        };
        eval.ModelEnv.init_in_place_seeded(&self.env, gpa, s, st, root, c, eb, io, null) catch |e| {
            if (e == error.OutOfMemory) return error.OutOfMemory;
            oe.* = .{ .setup = if (eb.items.len > 0) eb.items else @errorName(e) };
            return error.InitFailed;
        };
    }
};

pub const InlineEnvFail = struct {
    kind: enum { missing_cfg, parse, cfg, setup },
    msg: []u8,
};

pub fn init_inline_spec(
    self: *InlineEnv,
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    tool_name: []const u8,
    fail: *InlineEnvFail,
) error{ OutOfMemory, InitFailed }!void {
    assert(spec.tla_src.len > 0);
    assert(tool_name.len > 0);
    const cfg_src = spec.cfg_src orelse {
        fail.* = .{
            .kind = .missing_cfg,
            .msg = try std.fmt.allocPrint(
                gpa,
                "Missing configuration (.cfg) for {s}.",
                .{tool_name},
            ),
        };
        return error.InitFailed;
    };
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    var ie_err: InlineEnvErr = undefined;
    self.init(gpa, io, spec, cfg_src, &err_buf, &ie_err) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InitFailed => {
            fail.* = .{
                .kind = switch (ie_err) {
                    .parse => .parse,
                    .cfg => .cfg,
                    .setup => .setup,
                },
                .msg = try format_inline_env_err(gpa, ie_err),
            };
            return error.InitFailed;
        },
    };
}

pub fn format_inline_env_err(gpa: std.mem.Allocator, ie_err: InlineEnvErr) ![]u8 {
    assert(@backingInt(ie_err) <= 2);
    const out = switch (ie_err) {
        .parse => |p| try std.fmt.allocPrint(gpa, "Parse failed: {s}", .{p.name}),
        .cfg => |name| try std.fmt.allocPrint(gpa, "Config error: {s}", .{name}),
        .setup => |msg| try gpa.dupe(u8, msg),
    };
    assert(out.len > 0);
    return out;
}

pub fn enrich_json_object(
    gpa: std.mem.Allocator,
    base_json: []const u8,
    info_opt: ?*const error_codes.ErrorInfo,
) !ToolOutcome {
    assert(base_json.len >= 2);
    const trimmed = std.mem.trimEnd(u8, base_json, " \t\r\n");
    const info = info_opt orelse {
        return .{ .payload = try gpa.dupe(u8, trimmed), .is_error = false };
    };
    assert(trimmed[trimmed.len - 1] == '}');
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(trimmed[0 .. trimmed.len - 1]);
    try w.writeAll(",\"error_code\":");
    try error_codes.write_json_string(w, info.code);
    try w.writeAll(",\"hints\":[");
    for (info.hints, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, h);
    }
    try w.writeAll("]}");
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

// ---- JSON helpers ----

pub fn clamp_u32(val: ?i64, default_val: u32, min_val: u32, max_val: u32) u32 {
    assert(min_val <= max_val);
    assert(default_val >= min_val);
    assert(default_val <= max_val);
    const raw = val orelse return default_val;
    if (raw < min_val) return min_val;
    if (raw > max_val) return max_val;
    return @intCast(raw);
}

pub fn clamp_u64(val: ?i64, default_val: u64, min_val: u64, max_val: u64) u64 {
    assert(min_val <= max_val);
    assert(default_val >= min_val);
    assert(default_val <= max_val);
    const raw = val orelse return default_val;
    if (raw < 0) return min_val;
    const u: u64 = @intCast(raw);
    return @min(@max(u, min_val), max_val);
}
