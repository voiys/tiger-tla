//! Headless stdio MCP (Model Context Protocol) server for tiger-tla (`ttla mcp`).
//! Speaks JSON-RPC 2.0 over stdin/stdout with automatic newline-delimited and Content-Length
//! framing detection, mirrors `vscode-tlaplus` tool names (`sany_parse`, `sany_symbol`,
//! `tlc_smoke`, `tlc_explore`, `tlc_check`) plus `ttla_conform`, `ttla_explain`, and exposes
//! the built-in `ttla://skill` resource.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const ast = eng.ast;
const cfg_parser = eng.cfg_parser;
const conform = eng.conform;
const error_codes = eng.error_codes;
const eval = eng.eval;
const intern = eng.intern;
const lsp_an = eng.lsp_analyze;
const lsp_cat = eng.lsp_catalog;
const jsonrpc = eng.lsp.jsonrpc;
const lsp_text = eng.lsp_text;
const module_loader = eng.module_loader;
const parser = eng.parser;
const pipeline = eng.pipeline;
const skill = @import("skill.zig");
const symbolic = eng.symbolic;
const trace_mod = eng.trace;
const types = eng.types;
const unicode_norm = eng.unicode_norm;

pub const server_version = build_options.version;
const default_protocol_version = "2025-03-26";
const allow_os_io = builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;
const max_rpc_bytes: usize = jsonrpc.max_message_bytes;
const strip_content_length = jsonrpc.strip_content_length;
const append_json_id = jsonrpc.append_json_id;
const get_obj_field = jsonrpc.get_field;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const get_bool = jsonrpc.get_bool;
const get_arr_field = jsonrpc.get_arr;
const max_file_bytes: usize = 16 * 1024 * 1024;
const max_explore_states: u32 = 2000;
const max_explore_depth: u32 = 64;
const max_smoke_depth: u32 = 1000;
const max_workers: u32 = 64;

pub const Framing = enum(u8) {
    ndjson,
    content_length,
};

const ToolOutcome = struct {
    payload: []u8,
    is_error: bool = false,
};

// ---- MCP Server Core ----

pub const Server = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    initialized: bool = false,
    shutdown_requested: bool = false,
    exit_requested: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: std.Io) Server {
        assert(max_rpc_bytes >= max_file_bytes);
        assert(server_version.len > 0);
        return .{ .gpa = gpa, .io = io };
    }

    /// Handles one JSON-RPC 2.0 message and appends 0 or 1 serialized response JSON string.
    pub fn handle_json(
        self: *Server,
        raw_input: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(raw_input.len <= max_rpc_bytes);
        assert(out_msgs.items.len <= 1024);
        const body = strip_content_length(raw_input);
        var parsed = std.json.parseFromSlice(std.json.Value, self.gpa, body, .{}) catch {
            try self.push_error(null, -32700, "Parse error", out_msgs);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            try self.push_error(null, -32600, "Invalid Request", out_msgs);
            return;
        }
        const obj = parsed.value.object;
        const id = obj.get("id");
        const method_val = obj.get("method") orelse {
            if (id != null) try self.push_error(id, -32600, "Missing method", out_msgs);
            return;
        };
        if (method_val != .string or method_val.string.len == 0) {
            try self.push_error(id, -32600, "Invalid method", out_msgs);
            return;
        }
        try self.dispatch(id, method_val.string, obj.get("params"), out_msgs);
    }

    fn dispatch(
        self: *Server,
        id: ?std.json.Value,
        method: []const u8,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(method.len > 0);
        assert(out_msgs.items.len <= 1024);
        if (std.mem.eql(u8, method, "initialize")) {
            self.initialized = true;
            try self.on_initialize(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "notifications/initialized") or
            std.mem.eql(u8, method, "initialized") or
            std.mem.eql(u8, method, "notifications/cancelled") or
            std.mem.eql(u8, method, "$/cancelRequest"))
        {
            if (id != null) try self.push_result(id, "{}", out_msgs);
        } else if (std.mem.eql(u8, method, "ping")) {
            try self.push_result(id, "{}", out_msgs);
        } else if (std.mem.eql(u8, method, "shutdown")) {
            self.shutdown_requested = true;
            try self.push_result(id, "{}", out_msgs);
        } else if (std.mem.eql(u8, method, "exit")) {
            self.exit_requested = true;
        } else if (std.mem.eql(u8, method, "tools/list")) {
            try self.push_result(id, tools_list_json, out_msgs);
        } else if (std.mem.eql(u8, method, "tools/call")) {
            try self.on_tools_call(id, params, out_msgs);
        } else if (std.mem.eql(u8, method, "resources/list")) {
            try self.on_resources_list(id, out_msgs);
        } else if (std.mem.eql(u8, method, "resources/read")) {
            try self.on_resources_read(id, params, out_msgs);
        } else if (id != null) {
            try self.push_error(id, -32601, "Method not found", out_msgs);
        }
    }

    fn on_initialize(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(self.initialized);
        assert(out_msgs.items.len <= 1024);
        const req_ver = get_str(params, "protocolVersion") orelse default_protocol_version;
        const ver: []const u8 = if (std.mem.eql(u8, req_ver, "2024-11-05") or
            std.mem.eql(u8, req_ver, "2025-03-26") or
            std.mem.eql(u8, req_ver, "2025-06-18"))
            req_ver
        else
            default_protocol_version;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"protocolVersion\":");
        try lsp_text.append_json_string(self.gpa, &buf, ver);
        try buf.appendSlice(
            self.gpa,
            ",\"capabilities\":{\"tools\":{\"listChanged\":false}," ++
                "\"resources\":{\"subscribe\":false,\"listChanged\":false}}," ++
                "\"serverInfo\":{\"name\":\"tiger-tla\",\"version\":\"" ++ server_version ++
                "\"},\"instructions\":\"Headless tiger-tla (ttla) MCP server for TLA+ parsing," ++
                " symbol inspection, model checking, trace conformance, and error explanations." ++
                " Read resource ttla://skill for the cold-start TLA+ agent skill.\"}",
        );
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_resources_list(
        self: *Server,
        id: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(skill.guides.len == 8);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try buf.appendSlice(
            self.gpa,
            "{\"resources\":[{\"uri\":\"ttla://skill\"," ++
                "\"name\":\"tiger-tla Agent Skill (SKILL.md)\"," ++
                "\"description\":\"Cold-start TLA+ and tiger-tla (ttla) agent skill covering " ++
                "workflow, commands, flags, MCP tools, exit codes, and guide routing.\"," ++
                "\"mimeType\":\"text/markdown\"}",
        );
        for (skill.guides) |g| {
            try buf.appendSlice(self.gpa, ",{\"uri\":");
            try lsp_text.append_json_string(self.gpa, &buf, g.uri);
            try buf.appendSlice(self.gpa, ",\"name\":");
            try lsp_text.append_json_string(self.gpa, &buf, g.title);
            try buf.appendSlice(self.gpa, ",\"description\":");
            try lsp_text.append_json_string(self.gpa, &buf, g.summary);
            try buf.appendSlice(self.gpa, ",\"mimeType\":\"text/markdown\"}");
        }
        try buf.appendSlice(self.gpa, "]}");
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_resources_read(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const uri = get_str(params, "uri") orelse {
            try self.push_error(id, -32602, "Missing required parameter: uri", out_msgs);
            return;
        };
        assert(uri.len <= max_rpc_bytes);
        const text: []const u8 = if (std.mem.eql(u8, uri, skill.resource_uri))
            skill.skill_markdown
        else if (skill.find_guide_by_uri(uri)) |g|
            g.content
        else {
            try self.push_error(id, -32002, "Resource not found", out_msgs);
            return;
        };
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"contents\":[{\"uri\":");
        try lsp_text.append_json_string(self.gpa, &buf, uri);
        try buf.appendSlice(self.gpa, ",\"mimeType\":\"text/markdown\",\"text\":");
        try lsp_text.append_json_string(self.gpa, &buf, text);
        try buf.appendSlice(self.gpa, "}]}");
        try self.push_result(id, buf.items, out_msgs);
    }

    fn on_tools_call(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const name = get_str(params, "name") orelse {
            try self.push_error(id, -32602, "Missing tool name", out_msgs);
            return;
        };
        const args = get_obj_field(params, "arguments");
        assert(name.len > 0);
        const outcome = try self.dispatch_tool(name, args);
        if (outcome == null) {
            try self.push_error(id, -32602, "Unknown tool", out_msgs);
            return;
        }
        const res = outcome.?;
        defer self.gpa.free(res.payload);
        try self.push_tool_result(id, res.payload, res.is_error, out_msgs);
    }

    fn dispatch_tool(self: *Server, name: []const u8, args: ?std.json.Value) !?ToolOutcome {
        assert(name.len > 0);
        assert(name.len <= 128);
        if (std.mem.eql(u8, name, "sany_parse")) {
            return try run_sany_parse(self.gpa, self.io, args);
        }
        if (std.mem.eql(u8, name, "sany_symbol")) {
            return try run_sany_symbol(self.gpa, self.io, args);
        }
        if (std.mem.eql(u8, name, "tlc_smoke")) {
            return try run_tlc_smoke(self.gpa, self.io, args);
        }
        if (std.mem.eql(u8, name, "tlc_explore")) {
            return try run_tlc_explore(self.gpa, self.io, args);
        }
        if (std.mem.eql(u8, name, "tlc_check")) {
            return try run_tlc_check(self.gpa, self.io, args);
        }
        if (std.mem.eql(u8, name, "ttla_conform")) {
            return try run_ttla_conform(self.gpa, self.io, args);
        }
        if (std.mem.eql(u8, name, "ttla_explain")) {
            return try run_ttla_explain(self.gpa, args);
        }
        return null;
    }

    fn push_tool_result(
        self: *Server,
        id: ?std.json.Value,
        payload_json: []const u8,
        is_error: bool,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(payload_json.len > 0);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"content\":[{\"type\":\"text\",\"text\":");
        try lsp_text.append_json_string(self.gpa, &buf, payload_json);
        try buf.appendSlice(self.gpa, "}],\"structuredContent\":");
        try buf.appendSlice(self.gpa, payload_json);
        try buf.print(self.gpa, ",\"isError\":{s}}}", .{if (is_error) "true" else "false"});
        try self.push_result(id, buf.items, out_msgs);
    }

    fn push_result(
        self: *Server,
        id: ?std.json.Value,
        result_json: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(result_json.len > 0);
        assert(out_msgs.items.len <= 1024);
        const req_id = id orelse return;
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"jsonrpc\":\"2.0\",\"id\":");
        try append_json_id(self.gpa, &buf, req_id);
        try buf.appendSlice(self.gpa, ",\"result\":");
        try buf.appendSlice(self.gpa, result_json);
        try buf.append(self.gpa, '}');
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn push_error(
        self: *Server,
        id: ?std.json.Value,
        code: i32,
        msg: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(msg.len > 0);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"jsonrpc\":\"2.0\",\"id\":");
        if (id) |rid| try append_json_id(self.gpa, &buf, rid) else try buf.appendSlice(
            self.gpa,
            "null",
        );
        try buf.print(self.gpa, ",\"error\":{{\"code\":{d},\"message\":", .{code});
        try lsp_text.append_json_string(self.gpa, &buf, msg);
        try buf.appendSlice(self.gpa, "}}");
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }
};

// ---- Tool Manifest ----

const tools_list_json =
    "{\"tools\":[" ++
    "{\"name\":\"sany_parse\"," ++
    "\"description\":\"Parse a TLA+ .tla file or inline source with RFC #15 error codes and" ++
    " LLM quick-fix diagnostics.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\",\"description\":\"Path to .tla file\"}," ++
    "\"fileName\":{\"type\":\"string\",\"description\":\"Alias for file (vscode-tlaplus)\"}," ++
    "\"source\":{\"type\":\"string\",\"description\":\"Inline TLA+ module source\"}," ++
    "\"cfg\":{\"type\":\"string\",\"description\":\"Optional inline .cfg or path\"}," ++
    "\"unicode\":{\"type\":\"boolean\",\"description\":\"Normalize RFC-5 Unicode operators\"}," ++
    "\"auto_fix\":{\"type\":\"boolean\",\"description\":\"Apply LLM auto-fixes\"}}}}," ++
    "{\"name\":\"sany_symbol\"," ++
    "\"description\":\"Extract module symbols (variables, constants, operators, theorems," ++
    " extends, instances) from a .tla file or inline source.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\"},\"fileName\":{\"type\":\"string\"}," ++
    "\"source\":{\"type\":\"string\"},\"unicode\":{\"type\":\"boolean\"}}}}," ++
    "{\"name\":\"tlc_smoke\"," ++
    "\"description\":\"Run a fast bounded smoke check (simulate or dfid BFS) on a spec.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\"},\"fileName\":{\"type\":\"string\"}," ++
    "\"tla\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"}," ++
    "\"cfg\":{\"type\":\"string\"},\"config\":{\"type\":\"string\"}," ++
    "\"mode\":{\"type\":\"string\",\"enum\":[\"simulate\",\"dfid\"]}," ++
    "\"depth\":{\"type\":\"integer\"},\"traces\":{\"type\":\"integer\"}," ++
    "\"seed\":{\"type\":\"integer\"},\"deadlock\":{\"type\":\"boolean\"}," ++
    "\"unicode\":{\"type\":\"boolean\"}}}}," ++
    "{\"name\":\"tlc_explore\"," ++
    "\"description\":\"Explore initial states and transitions via depth-bounded BFS.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\"},\"fileName\":{\"type\":\"string\"}," ++
    "\"tla\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"}," ++
    "\"cfg\":{\"type\":\"string\"},\"config\":{\"type\":\"string\"}," ++
    "\"depth\":{\"type\":\"integer\"},\"max_states\":{\"type\":\"integer\"}," ++
    "\"state_index\":{\"type\":\"integer\"},\"unicode\":{\"type\":\"boolean\"}}}}," ++
    "{\"name\":\"tlc_check\"," ++
    "\"description\":\"Run full model checking, symbolic k-induction, or inductive proof.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\"},\"fileName\":{\"type\":\"string\"}," ++
    "\"tla\":{\"type\":\"string\"},\"source\":{\"type\":\"string\"}," ++
    "\"cfg\":{\"type\":\"string\"},\"config\":{\"type\":\"string\"}," ++
    "\"workers\":{\"type\":\"integer\"},\"deadlock\":{\"type\":\"boolean\"}," ++
    "\"por\":{\"type\":\"boolean\"},\"auto_symmetry\":{\"type\":\"boolean\"}," ++
    "\"symbolic\":{\"type\":\"boolean\"},\"symbolic_depth\":{\"type\":\"integer\"}," ++
    "\"prove\":{\"type\":\"boolean\"},\"triage_depth\":{\"type\":\"integer\"}," ++
    "\"dfid_depth\":{\"type\":\"integer\"},\"unicode\":{\"type\":\"boolean\"}," ++
    "\"library_dirs\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}}}," ++
    "{\"name\":\"ttla_conform\"," ++
    "\"description\":\"Validate NDJSON/JSON execution traces against a TLA+ spec.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\"},\"tla\":{\"type\":\"string\"}," ++
    "\"cfg\":{\"type\":\"string\"},\"trace\":{\"type\":\"string\"}," ++
    "\"trace_file\":{\"type\":\"string\"}," ++
    "\"mode\":{\"type\":\"string\",\"enum\":[\"trace\",\"conform\"]}," ++
    "\"max_hidden_steps\":{\"type\":\"integer\"}," ++
    "\"require_all_actions\":{\"type\":\"boolean\"}," ++
    "\"require_all_fields\":{\"type\":\"boolean\"}," ++
    "\"max_stutters\":{\"type\":\"integer\"}," ++
    "\"strict\":{\"type\":\"boolean\"},\"stutter\":{\"type\":\"boolean\"}," ++
    "\"limit\":{\"type\":\"integer\"},\"unicode\":{\"type\":\"boolean\"}}}}," ++
    "{\"name\":\"ttla_explain\"," ++
    "\"description\":\"Explain any tiger-tla RFC #15 error code (E4200), slug, or exit code.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"code\":{\"type\":\"string\",\"description\":\"Error code, slug, or exit status\"}," ++
    "\"list\":{\"type\":\"boolean\",\"description\":\"List all registered error codes\"}}}}" ++
    "]}";

// ---- Spec Input Loading ----

const LoadedSpec = struct {
    tla_src: []u8,
    cfg_src: ?[]u8 = null,
    spec_path: ?[]const u8 = null,
    cfg_path: ?[]const u8 = null,
    has_sibling_cfg: bool = false,
    inferred_cfg: bool = false,
    unicode_changed: bool = false,
    use_file_pipeline: bool = false,

    fn deinit(self: *LoadedSpec, gpa: std.mem.Allocator) void {
        assert(self.tla_src.len <= max_file_bytes + 65536);
        if (self.cfg_src) |c| assert(c.len <= max_file_bytes);
        gpa.free(self.tla_src);
        if (self.cfg_src) |c| gpa.free(c);
        self.* = undefined;
    }
};

fn read_disk_file(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(max_file_bytes == 16 * 1024 * 1024);
    if (comptime !allow_os_io) return error.FileSystemUnsupported;
    const limit: std.Io.Limit = .limited(max_file_bytes);
    if (std.fs.path.isAbsolute(path)) {
        const dir_p = std.fs.path.dirname(path) orelse "/";
        const base = std.fs.path.basename(path);
        var dir = try std.Io.Dir.openDirAbsolute(io, dir_p, .{});
        defer dir.close(io);
        return dir.readFileAlloc(io, base, gpa, limit);
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, limit);
}

fn make_tool_error(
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

fn load_spec_inputs(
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

fn read_optional_cfg_file(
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

// ---- Tool 1: sany_parse ----

fn run_sany_parse(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    const do_unicode = get_bool(args, "unicode") orelse false;
    const do_fix = get_bool(args, "auto_fix") orelse false;
    const raw_loaded = switch (try load_spec_inputs(gpa, io, args, false)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    var spec = raw_loaded;
    defer spec.deinit(gpa);

    // Run LLM failure-class detector (without altering text again if already applied).
    var fix_scan = try unicode_norm.analyze_and_fix(gpa, spec.tla_src, .{
        .unicode_only = false,
        .auto_fix = false,
    });
    defer fix_scan.deinit(gpa);

    var cat = lsp_cat.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var an = lsp_an.DocAnalysis.init(gpa);
    defer an.deinit();
    try lsp_an.analyze_tla(spec.tla_src, &cat, &an);

    var cfg_an = lsp_an.DocAnalysis.init(gpa);
    defer cfg_an.deinit();
    const cfg_arg = get_str(args, "cfg") orelse get_str(args, "config");
    var cfg_buf: ?[]u8 = null;
    defer if (cfg_buf) |b| gpa.free(b);
    if (cfg_arg) |ca| {
        if (allow_os_io and std.mem.indexOfScalar(u8, ca, '\n') == null and
            std.ascii.endsWithIgnoreCase(ca, ".cfg"))
        {
            cfg_buf = switch (try read_optional_cfg_file(gpa, io, ca)) {
                .found => |bytes| bytes,
                .missing => try gpa.dupe(u8, ca),
                .err => |err_out| return err_out,
            };
        } else {
            cfg_buf = try gpa.dupe(u8, ca);
        }
        try lsp_an.analyze_cfg(cfg_buf.?, &cfg_an);
        try lsp_an.couple_workspace(&an, &cfg_an, &cat);
    }

    const strict_ok = an.strict_parse_ok and strict_load_ok(gpa, io, spec.tla_src);
    assert(an.line_index.starts.items.len >= 1);
    return try format_sany_parse_json(
        gpa,
        &spec,
        &an,
        if (cfg_buf) |cb| .{ .src = cb, .an = &cfg_an } else null,
        &fix_scan,
        strict_ok,
        do_unicode or do_fix,
    );
}

const CfgDiagsView = struct {
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
};

fn strict_load_ok(gpa: std.mem.Allocator, io: std.Io, src: []const u8) bool {
    assert(src.len <= max_file_bytes + 65536);
    var strings: intern.StringPool = undefined;
    strings.init_in_place(gpa) catch return false;
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    module_loader.load_source(gpa, io, &strings, &store, src, &loaded, &diag) catch return false;
    loaded.deinit(gpa);
    assert(store.modules.items.len >= 1);
    return true;
}

fn format_sany_parse_json(
    gpa: std.mem.Allocator,
    spec: *const LoadedSpec,
    an: *const lsp_an.DocAnalysis,
    cfg_view: ?CfgDiagsView,
    fix_scan: *const unicode_norm.FixResult,
    strict_ok: bool,
    emit_fixed: bool,
) !ToolOutcome {
    assert(an.line_index.starts.items.len >= 1);
    var err_count: u32 = 0;
    var warn_count: u32 = 0;
    count_lsp_diags(an.diags.items, &err_count, &warn_count);
    count_lsp_diags(an.coupling_diags.items, &err_count, &warn_count);
    if (cfg_view) |cv| {
        count_lsp_diags(cv.an.diags.items, &err_count, &warn_count);
        count_lsp_diags(cv.an.coupling_diags.items, &err_count, &warn_count);
    }
    for (fix_scan.diagnostics.items) |_| warn_count += 1;
    const ok = strict_ok and err_count == 0;

    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.print("{{\"ok\":{s},\"module\":", .{if (ok) "true" else "false"});
    try error_codes.write_json_string(w, an.module_name);
    try w.print(
        ",\"strict_parse_ok\":{s},\"unicode_normalized\":{s}," ++
            "\"error_count\":{d},\"warning_count\":{d},\"diagnostics\":[",
        .{
            if (strict_ok) "true" else "false",
            if (spec.unicode_changed) "true" else "false",
            err_count,
            warn_count,
        },
    );
    var first = true;
    try write_lsp_diags_json(w, spec.tla_src, an, an.diags.items, &first);
    try write_lsp_diags_json(w, spec.tla_src, an, an.coupling_diags.items, &first);
    if (cfg_view) |cv| {
        try write_lsp_diags_json(w, cv.src, cv.an, cv.an.diags.items, &first);
        try write_lsp_diags_json(w, cv.src, cv.an, cv.an.coupling_diags.items, &first);
    }
    try write_fix_diags_json(w, fix_scan.diagnostics.items, &first);
    try w.writeByte(']');
    if (emit_fixed and spec.unicode_changed) {
        try w.writeAll(",\"fixed_source\":");
        try error_codes.write_json_string(w, spec.tla_src);
    }
    try w.writeByte('}');
    const out = try aw.toOwnedSlice();
    assert(out.len > 2);
    return .{ .payload = out, .is_error = false };
}

fn count_lsp_diags(list: []const lsp_an.Diag, errs: *u32, warns: *u32) void {
    assert(list.len <= 100_000);
    var seen: usize = 0;
    for (list) |d| {
        if (d.severity <= 1) errs.* += 1 else warns.* += 1;
        seen += 1;
    }
    assert(seen == list.len);
}

fn write_lsp_diags_json(
    w: *std.Io.Writer,
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
    list: []const lsp_an.Diag,
    first: *bool,
) !void {
    assert(src.len <= max_file_bytes + 65536);
    assert(an.line_index.starts.items.len >= 1);
    for (list) |d| {
        if (!first.*) try w.writeByte(',');
        first.* = false;
        const info = error_codes.classify_lsp_code(d.code, d.message);
        const clamped = lsp_text.clamp_span(d.span, @intCast(src.len));
        const pos = an.line_index.byte_to_pos(src, clamped.start);
        const sev = if (d.severity <= 1) "error" else "warning";
        try w.writeAll("{\"code\":");
        try error_codes.write_json_string(w, info.code);
        try w.writeAll(",\"slug\":");
        try error_codes.write_json_string(w, info.slug);
        try w.print(",\"severity\":\"{s}\",\"line\":{d},\"column\":{d},\"message\":", .{
            sev, pos.line + 1, pos.character + 1,
        });
        try error_codes.write_json_string(w, d.message);
        try w.writeAll(",\"hint\":");
        try error_codes.write_json_string(w, info.hints[0]);
        if (d.fix_kind != .none) {
            try w.print(",\"fix_kind\":\"{s}\",\"fix_data\":", .{@tagName(d.fix_kind)});
            try error_codes.write_json_string(w, d.fix_data);
        }
        try w.writeByte('}');
    }
}

fn write_fix_diags_json(
    w: *std.Io.Writer,
    list: []const unicode_norm.FixDiag,
    first: *bool,
) !void {
    assert(list.len <= 1024);
    var emitted: usize = 0;
    for (list) |d| {
        if (!first.*) try w.writeByte(',');
        first.* = false;
        try w.writeAll("{\"code\":");
        try error_codes.write_json_string(w, d.code);
        try w.print(",\"severity\":\"warning\",\"line\":{d},\"column\":{d},\"message\":", .{
            d.line, d.column,
        });
        try error_codes.write_json_string(w, d.message);
        try w.writeAll(",\"hint\":");
        try error_codes.write_json_string(w, d.suggestion);
        try w.writeByte('}');
        emitted += 1;
    }
    assert(emitted == list.len);
}

// ---- Tool 2: sany_symbol ----

fn run_sany_symbol(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    var spec = switch (try load_spec_inputs(gpa, io, args, false)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    var cat = lsp_cat.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var an = lsp_an.DocAnalysis.init(gpa);
    defer an.deinit();
    try lsp_an.analyze_tla(spec.tla_src, &cat, &an);
    assert(an.line_index.starts.items.len >= 1);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"ok\":true,\"module\":");
    try error_codes.write_json_string(w, an.module_name);
    try w.print(",\"has_pluscal\":{s},\"extends\":[", .{
        if (an.has_pluscal) "true" else "false",
    });
    for (an.extends.items, 0..) |ext, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, ext.name);
    }
    try w.writeAll("],\"variables\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .variable);
    try w.writeAll("],\"constants\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .constant);
    try w.writeAll("],\"operators\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .operator);
    try w.writeAll("],\"instances\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .instance);
    try w.writeAll("],\"assumptions\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .assumption);
    try w.writeAll("],\"theorems\":[");
    try write_theorems_array(w, spec.tla_src, &an);
    try w.writeAll("]}");
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn write_sym_kind_array(
    w: *std.Io.Writer,
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
    kind: lsp_an.SymKind,
) !void {
    assert(src.len <= max_file_bytes + 65536);
    assert(an.line_index.starts.items.len >= 1);
    var first = true;
    for (an.symbols.items) |s| {
        if (s.kind != kind) continue;
        if (!first) try w.writeByte(',');
        first = false;
        const off = @min(s.name_span.start, @as(u32, @intCast(src.len)));
        const pos = an.line_index.byte_to_pos(src, off);
        try w.writeAll("{\"name\":");
        try error_codes.write_json_string(w, s.name);
        try w.print(",\"arity\":{d},\"local\":{s},\"line\":{d},\"column\":{d}", .{
            s.arity,
            if (s.is_local) "true" else "false",
            pos.line + 1,
            pos.character + 1,
        });
        if (s.detail.len > 0) {
            try w.writeAll(",\"detail\":");
            try error_codes.write_json_string(w, s.detail);
        }
        try w.writeByte('}');
    }
}

fn write_theorems_array(w: *std.Io.Writer, src: []const u8, an: *const lsp_an.DocAnalysis) !void {
    assert(src.len <= max_file_bytes + 65536);
    assert(an.line_index.starts.items.len >= 1);
    const toks = an.tokens.items;
    var first = true;
    var i: usize = 0;
    while (i < toks.len) : (i += 1) {
        if (toks[i].kind != .keyword) continue;
        const kw = toks[i].slice(src);
        if (!std.mem.eql(u8, kw, "THEOREM") and !std.mem.eql(u8, kw, "LEMMA") and
            !std.mem.eql(u8, kw, "PROPOSITION") and !std.mem.eql(u8, kw, "COROLLARY"))
        {
            continue;
        }
        var name: []const u8 = kw;
        var j = i + 1;
        while (j < toks.len and toks[j].kind == .comment) : (j += 1) {}
        if (j + 1 < toks.len and toks[j].kind == .ident and toks[j + 1].is_text(src, "==")) {
            name = toks[j].slice(src);
        }
        if (!first) try w.writeByte(',');
        first = false;
        const pos = an.line_index.byte_to_pos(src, toks[i].start);
        try w.writeAll("{\"kind\":");
        try error_codes.write_json_string(w, kw);
        try w.writeAll(",\"name\":");
        try error_codes.write_json_string(w, name);
        try w.print(",\"line\":{d},\"column\":{d}}}", .{ pos.line + 1, pos.character + 1 });
    }
}

// ---- Tool 3: tlc_smoke ----

fn run_tlc_smoke(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_smoke_depth >= 100);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    const mode = get_str(args, "mode") orelse "simulate";
    const is_dfid = std.mem.eql(u8, mode, "dfid");
    const default_depth: u32 = if (is_dfid) 6 else 20;
    const raw_depth = clamp_u32(get_int(args, "depth"), default_depth, 1, max_smoke_depth);
    const traces = clamp_u64(get_int(args, "traces") orelse get_int(args, "num"), 50, 1, 100_000);
    const seed_opt = get_int(args, "seed");
    const check_deadlock = get_bool(args, "deadlock") orelse true;

    var opts: types.CheckOptions = .{
        .workers = 1,
        .check_deadlock = check_deadlock,
        .diff_trace = true,
        .quiet = true,
        .simulate = !is_dfid,
        .sim_depth = raw_depth,
        .sim_num = traces,
        .sim_seed = if (seed_opt) |s| @bitCast(s) else 0,
        .sim_seed_set = seed_opt != null,
        .dfid_depth = if (is_dfid) raw_depth else 0,
    };
    var res = run_pipeline_for_spec(gpa, io, &spec, &opts);
    defer res.deinit(gpa);
    assert(res.distinct <= res.generated or res.generated == 0);
    return try format_check_result_json(gpa, &res, &spec);
}

// ---- Tool 4: tlc_explore ----

fn run_tlc_explore(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_explore_states >= 64);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    const depth = clamp_u32(get_int(args, "depth"), 3, 1, max_explore_depth);
    const max_states = clamp_u32(get_int(args, "max_states"), 64, 1, max_explore_states);
    const filter_state: ?u32 = if (get_int(args, "state_index")) |idx|
        (if (idx >= 0 and idx <= max_explore_states) @intCast(idx) else null)
    else
        null;

    var opts: types.CheckOptions = .{
        .workers = 1,
        .check_deadlock = false,
        .tier_mode = .force_general,
        .dfid_depth = depth,
        .capture_graph_max = max_states,
        .quiet = true,
    };
    var res = run_pipeline_for_spec(gpa, io, &spec, &opts);
    defer res.deinit(gpa);
    assert(res.distinct <= res.generated or res.generated == 0);
    return try format_explore_json(gpa, &res, &spec, filter_state);
}

fn format_explore_json(
    gpa: std.mem.Allocator,
    res: *const types.CheckResult,
    spec: *const LoadedSpec,
    filter_state: ?u32,
) !ToolOutcome {
    assert(res.distinct <= res.generated or res.generated == 0);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"status\":");
    try error_codes.write_json_string(w, res.status.label());
    try w.print(",\"exit_code\":{d},\"generated\":{d},\"distinct\":{d},\"depth\":{d}", .{
        res.exit_code(), res.generated, res.distinct, res.depth,
    });
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try error_codes.write_json_string(w, m);
    }
    try error_codes.write_check_json_fields(w, res);
    try w.print(",\"inferred_cfg\":{s}", .{if (spec.inferred_cfg) "true" else "false"});
    if (res.graph_export) |ge| {
        try write_graph_export_fields(w, ge, res.distinct, filter_state);
    }
    try w.writeByte('}');
    const out = try aw.toOwnedSlice();
    assert(out.len > 2);
    return .{ .payload = out, .is_error = false };
}

fn write_graph_export_fields(
    w: *std.Io.Writer,
    ge: *const types.GraphExport,
    total_distinct: u64,
    filter_state: ?u32,
) !void {
    assert(ge.states_text.len == 0 or ge.states_text.len == ge.graph.state_count);
    const truncated = ge.graph.state_count == 0 and total_distinct > 0;
    try w.print(",\"truncated\":{s},\"vars\":[", .{if (truncated) "true" else "false"});
    for (ge.vars, 0..) |v, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, v);
    }
    try w.writeAll("],\"actions\":[");
    for (ge.actions, 0..) |a, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, a);
    }
    try w.writeAll("],\"init_indices\":[");
    for (ge.graph.init_indices, 0..) |idx, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{idx});
    }
    try w.writeAll("],\"level_counts\":[");
    for (ge.level_counts, 0..) |lc, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{lc});
    }
    try w.writeAll("],\"states\":[");
    try write_explore_states(w, ge);
    try w.writeAll("],\"transitions\":[");
    try write_explore_transitions(w, ge, filter_state);
    try w.writeByte(']');
}

fn write_explore_states(w: *std.Io.Writer, ge: *const types.GraphExport) !void {
    assert(ge.states_text.len == 0 or ge.states_text.len == ge.graph.state_count);
    var i: u32 = 0;
    while (i < ge.graph.state_count) : (i += 1) {
        if (i > 0) try w.writeByte(',');
        const parent = ge.graph.parent[i];
        const act_id = ge.graph.in_act[i];
        const act_name = action_name_for(ge.actions, act_id);
        try w.print("{{\"index\":{d},\"level\":{d},\"parent\":{d},\"in_action\":", .{
            i,
            ge.graph.level[i],
            if (parent == std.math.maxInt(u32)) @as(i64, -1) else @as(i64, parent),
        });
        try error_codes.write_json_string(w, act_name);
        try w.writeAll(",\"text\":");
        try error_codes.write_json_string(w, ge.states_text[i]);
        try w.writeByte('}');
    }
    assert(i == ge.graph.state_count);
}

fn write_explore_transitions(
    w: *std.Io.Writer,
    ge: *const types.GraphExport,
    filter_state: ?u32,
) !void {
    assert(ge.graph.state_count == 0 or ge.graph.offsets.len == ge.graph.state_count + 1);
    var first = true;
    var emitted: u32 = 0;
    var u: u32 = 0;
    while (u < ge.graph.state_count) : (u += 1) {
        if (filter_state) |fs| if (u != fs) continue;
        const start = ge.graph.offsets[u];
        const end = ge.graph.offsets[u + 1];
        var e = start;
        while (e < end and emitted < 4096) : (e += 1) {
            if (!first) try w.writeByte(',');
            first = false;
            const act = action_name_for(ge.actions, ge.graph.edge_acts[e]);
            try w.print("{{\"from\":{d},\"to\":{d},\"action\":", .{ u, ge.graph.edges[e] });
            try error_codes.write_json_string(w, act);
            try w.writeByte('}');
            emitted += 1;
        }
    }
    assert(emitted <= 4096);
}

fn action_name_for(actions: []const []u8, act_id: i32) []const u8 {
    assert(actions.len <= 100_000);
    if (act_id >= 0 and @as(usize, @intCast(act_id)) < actions.len) {
        const name = actions[@intCast(act_id)];
        assert(name.len > 0);
        return name;
    }
    return if (act_id == -1) "Init" else "Next";
}

// ---- Tool 5: tlc_check ----

fn run_tlc_check(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_workers >= 1);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    var lib_dirs: std.ArrayList([]const u8) = .empty;
    defer lib_dirs.deinit(gpa);
    if (get_arr_field(args, "library_dirs")) |items| {
        for (items) |it| {
            if (it == .string and it.string.len > 0 and lib_dirs.items.len < 16) {
                try lib_dirs.append(gpa, it.string);
            }
        }
    }

    const do_prove = get_bool(args, "prove") orelse false;
    const triage_depth = clamp_u32(get_int(args, "triage_depth"), 8, 1, 1024);
    const diff_trace = get_bool(args, "diff_trace") orelse true;
    if (do_prove) {
        return try run_tlc_prove(gpa, io, &spec, triage_depth, diff_trace, lib_dirs.items);
    }
    var opts: types.CheckOptions = .{
        .workers = clamp_u32(get_int(args, "workers"), 1, 1, max_workers),
        .check_deadlock = get_bool(args, "deadlock") orelse true,
        .por = get_bool(args, "por") orelse false,
        .auto_symmetry = get_bool(args, "auto_symmetry") orelse false,
        .symbolic = get_bool(args, "symbolic") orelse false,
        .symbolic_depth = clamp_u32(get_int(args, "symbolic_depth"), 32, 1, 1024),
        .dfid_depth = clamp_u32(get_int(args, "dfid_depth"), 0, 0, 100_000),
        .diff_trace = diff_trace,
        .library_dirs = lib_dirs.items,
        .quiet = true,
    };
    var res = run_pipeline_for_spec(gpa, io, &spec, &opts);
    defer res.deinit(gpa);
    assert(res.distinct <= res.generated or res.generated == 0);
    return try format_check_result_json(gpa, &res, &spec);
}

fn run_pipeline_for_spec(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    opts: *const types.CheckOptions,
) types.CheckResult {
    assert(spec.tla_src.len > 0);
    assert(opts.workers >= 1);
    if (spec.use_file_pipeline) {
        if (spec.spec_path) |sp| {
            return pipeline.check_file(gpa, io, sp, spec.cfg_path, opts.*);
        }
    }
    return pipeline.check_buffers(gpa, io, spec.tla_src, spec.cfg_src, opts.*);
}

fn format_prove_outcome(
    gpa: std.mem.Allocator,
    pr: *const symbolic.ProveResult,
    spec: *const LoadedSpec,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(pr.triage != .proved or (pr.initiation_proved and pr.consecution_proved));
    const base = try pr.format_json(gpa);
    if (!spec.inferred_cfg) return .{ .payload = base, .is_error = false };
    defer gpa.free(base);
    assert(base.len >= 2 and base[base.len - 1] == '}');
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(base[0 .. base.len - 1]);
    try w.writeAll(",\"inferred_cfg\":true,\"inferred_cfg_text\":");
    try error_codes.write_json_string(w, spec.cfg_src orelse "");
    try w.writeByte('}');
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn run_tlc_prove(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    triage_depth: u32,
    diff_trace: bool,
    library_dirs: []const []const u8,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(triage_depth <= 1024);
    if (spec.use_file_pipeline) {
        if (spec.spec_path) |sp| {
            var pr = try pipeline.prove_file(gpa, io, sp, spec.cfg_path, .{
                .triage_depth = triage_depth,
                .diff_trace = diff_trace,
                .library_dirs = library_dirs,
            });
            defer pr.deinit(gpa);
            return try format_prove_outcome(gpa, &pr, spec);
        }
    }
    return try prove_inline_buffers(gpa, io, spec, triage_depth, diff_trace);
}

fn prove_inline_buffers(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    triage_depth: u32,
    diff_trace: bool,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(triage_depth <= 1024);
    const cfg_src = spec.cfg_src orelse return try make_tool_error(
        gpa,
        "E2001",
        "Missing `.cfg` configuration for `--prove`.",
        .{},
    );
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    ast.CfgSpec.init_in_place(&cfg);
    defer cfg.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    module_loader.load_source(gpa, io, &strings, &store, spec.tla_src, &loaded, &diag) catch |e| {
        return try make_tool_error(
            gpa,
            "E1001",
            "Parse failed for prove: {s} at line {d}, col {d}",
            .{ @errorName(e), diag.line, diag.column },
        );
    };
    const root = loaded.root;
    loaded.deinit(gpa);
    cfg_parser.parse(gpa, &strings, cfg_src, &cfg) catch |e| {
        return try make_tool_error(gpa, "E2002", "Config parse failed: {s}", .{@errorName(e)});
    };
    var env: eval.ModelEnv = undefined;
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    eval.ModelEnv.init_in_place_seeded(
        &env,
        gpa,
        &strings,
        &store,
        root,
        &cfg,
        &err_buf,
        io,
        null,
    ) catch |e| {
        const msg = if (err_buf.items.len > 0) err_buf.items else @errorName(e);
        return try make_tool_error(gpa, "E3001", "Model setup failed: {s}", .{msg});
    };
    defer env.deinit();
    var pr = try symbolic.prove_model(gpa, &env, .{
        .triage_depth = triage_depth,
        .diff_trace = diff_trace,
    });
    defer pr.deinit(gpa);
    return try format_prove_outcome(gpa, &pr, spec);
}

fn format_check_result_json(
    gpa: std.mem.Allocator,
    res: *const types.CheckResult,
    spec: *const LoadedSpec,
) !ToolOutcome {
    assert(res.distinct <= res.generated or res.generated == 0);
    assert(res.outdegree.min <= res.outdegree.max);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"status\":");
    try error_codes.write_json_string(w, res.status.label());
    try w.print(",\"exit_code\":{d}", .{res.exit_code()});
    if (res.violated_name) |n| {
        try w.writeAll(",\"violated_name\":");
        try error_codes.write_json_string(w, n);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try error_codes.write_json_string(w, m);
    }
    if (res.trace_text) |tr| {
        try w.writeAll(",\"trace_text\":");
        try error_codes.write_json_string(w, tr);
    }
    try error_codes.write_check_json_fields(w, res);
    try write_check_stats_json(w, res, spec);
    try w.writeByte('}');
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn write_check_stats_json(
    w: *std.Io.Writer,
    res: *const types.CheckResult,
    spec: *const LoadedSpec,
) !void {
    assert(res.outdegree.min <= res.outdegree.max);
    assert(res.distinct <= res.generated or res.generated == 0);
    const o = res.outdegree;
    try w.print(
        ",\"generated\":{d},\"distinct\":{d},\"queue\":{d},\"depth\":{d}," ++
            "\"init_generated\":{d},\"init_distinct\":{d},\"elapsed_ms\":{d}," ++
            "\"outdegree\":{{\"min\":{d},\"avg\":{d},\"p95\":{d},\"max\":{d}}}",
        .{
            res.generated,      res.distinct,      res.queue,      res.depth,
            res.init_generated, res.init_distinct, res.elapsed_ms, o.min,
            o.avg,              o.p95,             o.max,
        },
    );
    if (res.simulated) {
        try w.print(",\"traces\":{d},\"avg_depth\":{d},\"seed\":{d}", .{
            res.sim_traces, res.sim_avg_depth, @as(i64, @bitCast(res.sim_seed)),
        });
    }
    if (res.loop_to) |l| try w.print(",\"loop_to\":{d}", .{l});
    if (res.por_active) {
        try w.print(",\"por_active\":true,\"por_ample_commits\":{d}", .{res.por_ample_commits});
    }
    if (res.symbolic_active) {
        try w.print(",\"symbolic_active\":true,\"symbolic_proved\":{s},\"symbolic_k\":{d}", .{
            if (res.symbolic_proved) "true" else "false", res.symbolic_k,
        });
    }
    if (res.auto_sym_active) {
        try w.print(",\"auto_sym_active\":true,\"auto_sym_blocks\":{d},\"auto_sym_elems\":{d}", .{
            res.auto_sym_blocks, res.auto_sym_elems,
        });
    }
    if (spec.inferred_cfg) {
        try w.writeAll(",\"inferred_cfg\":true,\"inferred_cfg_text\":");
        try error_codes.write_json_string(w, spec.cfg_src orelse "");
    }
}

// ---- Tool 6: ttla_conform ----

fn run_ttla_conform(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    var spec = switch (try load_spec_inputs(gpa, io, args, true)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    const trace_inline = get_str(args, "trace");
    const trace_file = get_str(args, "trace_file") orelse get_str(args, "trace_path");
    if (trace_inline == null and trace_file == null) {
        return try make_tool_error(
            gpa,
            "E5011",
            "Provide either `trace` (inline NDJSON/JSON) or `trace_file`.",
            .{},
        );
    }
    const trace_bytes: []u8 = if (trace_inline) |s|
        try gpa.dupe(u8, s)
    else
        read_disk_file(gpa, io, trace_file.?) catch |e| {
            return try make_tool_error(
                gpa,
                "E5011",
                "Cannot read trace `{s}`: {s}",
                .{ trace_file.?, @errorName(e) },
            );
        };
    defer gpa.free(trace_bytes);
    assert(trace_bytes.len <= max_file_bytes);

    const mode = get_str(args, "mode") orelse "trace";
    if (std.mem.eql(u8, mode, "conform")) {
        return try run_everystate_conform(gpa, io, &spec, trace_bytes, args);
    }
    return try run_ndjson_trace(gpa, io, &spec, trace_bytes, args);
}

fn run_ndjson_trace(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    trace_bytes: []const u8,
    args: ?std.json.Value,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(trace_bytes.len <= max_file_bytes);
    const max_stutters_opt: ?u32 = if (get_int(args, "max_stutters")) |ms|
        (if (ms >= 0) @intCast(@min(ms, std.math.maxInt(u32))) else null)
    else
        null;
    const opts: trace_mod.TraceOptions = .{
        .max_hidden_steps = clamp_u32(get_int(args, "max_hidden_steps"), 0, 0, 1024),
        .require_all_actions = get_bool(args, "require_all_actions") orelse false,
        .require_all_fields = get_bool(args, "require_all_fields") orelse false,
        .max_stutters = max_stutters_opt,
        .json_output = true,
        .diff_trace = true,
    };
    var res = if (spec.use_file_pipeline and spec.spec_path != null)
        try pipeline.validate_trace_file(
            gpa,
            io,
            spec.spec_path.?,
            spec.cfg_path,
            &.{},
            trace_bytes,
            opts,
        )
    else
        trace_mod.validate_ndjson(gpa, io, spec.tla_src, spec.cfg_src, trace_bytes, opts);
    defer res.deinit(gpa);
    const base_json = try trace_mod.format_json(gpa, &res);
    defer gpa.free(base_json);
    const info = error_codes.classify_trace_status(res.status, res.exit_code);
    return try enrich_json_object(gpa, base_json, info);
}

fn run_everystate_conform(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    trace_bytes: []const u8,
    args: ?std.json.Value,
) !ToolOutcome {
    assert(spec.tla_src.len > 0);
    assert(trace_bytes.len <= max_file_bytes);
    const opts: conform.ConformOptions = .{
        .strict = get_bool(args, "strict") orelse false,
        .stutter = get_bool(args, "stutter") orelse false,
        .limit = clamp_u32(get_int(args, "limit"), 100_000, 1, 10_000_000),
    };
    var res: conform.ConformResult = if (spec.use_file_pipeline and spec.spec_path != null)
        try pipeline.check_conform_file(
            gpa,
            io,
            spec.spec_path.?,
            spec.cfg_path,
            trace_bytes,
            opts,
        )
    else
        try conform_inline_buffers(gpa, io, spec, trace_bytes, opts);
    defer res.deinit(gpa);
    return try format_conform_json(gpa, &res);
}

fn conform_inline_buffers(
    gpa: std.mem.Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    trace_bytes: []const u8,
    opts: conform.ConformOptions,
) !conform.ConformResult {
    assert(spec.tla_src.len > 0);
    assert(opts.limit >= 1);
    const cfg_src = spec.cfg_src orelse return .{
        .kind = .runtime_error,
        .message = try gpa.dupe(u8, "Missing configuration (.cfg) for conform."),
    };
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    ast.CfgSpec.init_in_place(&cfg);
    defer cfg.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    module_loader.load_source(gpa, io, &strings, &store, spec.tla_src, &loaded, &diag) catch |e| {
        return .{
            .kind = .runtime_error,
            .message = try std.fmt.allocPrint(gpa, "Parse failed: {s}", .{@errorName(e)}),
        };
    };
    const root = loaded.root;
    loaded.deinit(gpa);
    cfg_parser.parse(gpa, &strings, cfg_src, &cfg) catch |e| {
        return .{
            .kind = .runtime_error,
            .message = try std.fmt.allocPrint(gpa, "Config error: {s}", .{@errorName(e)}),
        };
    };
    var env: eval.ModelEnv = undefined;
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    eval.ModelEnv.init_in_place_seeded(
        &env,
        gpa,
        &strings,
        &store,
        root,
        &cfg,
        &err_buf,
        io,
        null,
    ) catch |e| {
        const msg = if (err_buf.items.len > 0) err_buf.items else @errorName(e);
        return .{ .kind = .runtime_error, .message = try gpa.dupe(u8, msg) };
    };
    defer env.deinit();
    return conform.check_trace(gpa, &env, trace_bytes, opts);
}

fn format_conform_json(gpa: std.mem.Allocator, res: *const conform.ConformResult) !ToolOutcome {
    assert(res.matched <= res.observations);
    assert(res.step_index <= res.observations);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    const ambiguous = res.notes != null or res.candidates > 1;
    try w.print(
        "{{\"kind\":\"{s}\",\"exit_code\":{d},\"matched\":{d},\"observations\":{d}," ++
            "\"ignored\":{d},\"candidates\":{d},\"ambiguous\":{s},\"line\":{d}",
        .{
            @tagName(res.kind),
            res.exit_code(),
            res.matched,
            res.observations,
            res.ignored,
            res.candidates,
            if (ambiguous) "true" else "false",
            res.line,
        },
    );
    if (res.notes) |n| {
        try w.writeAll(",\"notes\":");
        try error_codes.write_json_string(w, n);
    }
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try error_codes.write_json_string(w, m);
    }
    if (res.trace_text) |tr| {
        try w.writeAll(",\"trace_text\":");
        try error_codes.write_json_string(w, tr);
    }
    if (error_codes.classify_conform_kind(res.kind)) |info| {
        try w.writeAll(",\"error_code\":");
        try error_codes.write_json_string(w, info.code);
        try w.writeAll(",\"hints\":[");
        for (info.hints, 0..) |h, i| {
            if (i > 0) try w.writeByte(',');
            try error_codes.write_json_string(w, h);
        }
        try w.writeByte(']');
    }
    try w.writeByte('}');
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn enrich_json_object(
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

// ---- Tool 7: ttla_explain ----

fn run_ttla_explain(gpa: std.mem.Allocator, args: ?std.json.Value) !ToolOutcome {
    assert(error_codes.catalog.len >= 30);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    const want_list = get_bool(args, "list") orelse false;
    var num_buf: [32]u8 = undefined;
    const code_query: ?[]const u8 = if (get_str(args, "code")) |s|
        s
    else if (get_int(args, "code")) |n|
        (std.fmt.bufPrint(&num_buf, "{d}", .{n}) catch null)
    else
        null;

    if (want_list or code_query == null) {
        try error_codes.write_list_json(w);
        const s = std.mem.trimEnd(u8, aw.written(), "\r\n");
        const dup = try gpa.dupe(u8, s);
        aw.deinit();
        assert(dup.len > 2);
        return .{ .payload = dup, .is_error = false };
    }
    const q = code_query.?;
    if (error_codes.is_exit_ok_query(q)) {
        try error_codes.write_exit_ok_json(w);
    } else if (error_codes.lookup(q)) |info| {
        try error_codes.write_explain_json(w, info);
    } else {
        aw.deinit();
        return try make_tool_error(gpa, "E5020", "Unknown error or exit code `{s}`.", .{q});
    }
    const s = std.mem.trimEnd(u8, aw.written(), "\r\n");
    const dup = try gpa.dupe(u8, s);
    aw.deinit();
    assert(dup.len > 2);
    return .{ .payload = dup, .is_error = false };
}

// ---- Native stdio transport (disabled on wasm32 / freestanding) ----

pub const mcp_usage =
    \\Usage: ttla mcp
    \\
    \\Start the headless tiger-tla MCP server on stdio (JSON-RPC 2.0, supports both
    \\newline-delimited JSON and Content-Length framing).
    \\
;

pub fn run_mcp_cli(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(mcp_usage.len > 0);
    for (argv) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            try w.writeAll(mcp_usage);
            return 0;
        }
        try w.print("Error: unsupported mcp option {s}\n{s}", .{ arg, mcp_usage });
        return 1;
    }
    return run_stdio(gpa, io);
}

pub fn run_stdio(gpa: std.mem.Allocator, io: std.Io) !u8 {
    if (comptime !allow_os_io) return 1;
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var stdin_r = std.Io.File.stdin().readerStreaming(io, &rbuf);
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &wbuf);
    assert(rbuf.len == 8192);
    assert(wbuf.len == 8192);
    return run_stream(gpa, io, &stdin_r.interface, &stdout_w.interface);
}

pub fn run_stream(
    gpa: std.mem.Allocator,
    io: std.Io,
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
) !u8 {
    var server = Server.init(gpa, io);
    var out_msgs: std.ArrayList([]u8) = .empty;
    defer out_msgs.deinit(gpa);
    assert(!server.exit_requested);
    assert(!server.shutdown_requested);

    while (!server.exit_requested) {
        var framing: Framing = .ndjson;
        const payload = read_message(gpa, reader, &framing) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        defer gpa.free(payload);
        out_msgs.clearRetainingCapacity();
        try server.handle_json(payload, &out_msgs);
        defer {
            for (out_msgs.items) |m| gpa.free(m);
            out_msgs.clearRetainingCapacity();
        }
        for (out_msgs.items) |msg| {
            try write_message(writer, msg, framing);
        }
        try writer.flush();
    }
    return if (server.shutdown_requested or !server.exit_requested) 0 else 1;
}

fn read_message(gpa: std.mem.Allocator, reader: *std.Io.Reader, framing: *Framing) ![]u8 {
    assert(max_rpc_bytes > 0);
    assert(jsonrpc.max_headers == 64);
    var ws_skipped: usize = 0;
    while (ws_skipped < max_rpc_bytes) : (ws_skipped += 1) {
        const b = try reader.takeByte();
        if (b == ' ' or b == '\t' or b == '\r' or b == '\n') continue;
        if (b == '{' or b == '[') {
            framing.* = .ndjson;
            return read_ndjson_line(gpa, reader, b);
        }
        framing.* = .content_length;
        return jsonrpc.read_content_length_message(gpa, reader, b);
    }
    return error.MessageTooLarge;
}

fn read_ndjson_line(gpa: std.mem.Allocator, reader: *std.Io.Reader, first: u8) ![]u8 {
    assert(first == '{' or first == '[');
    var line: std.ArrayList(u8) = .empty;
    errdefer line.deinit(gpa);
    try line.append(gpa, first);
    while (line.items.len < max_rpc_bytes) {
        const b = reader.takeByte() catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (b == '\n') break;
        if (b != '\r') try line.append(gpa, b);
    }
    if (line.items.len >= max_rpc_bytes) return error.MessageTooLarge;
    assert(line.items.len >= 1);
    return line.toOwnedSlice(gpa);
}

fn write_message(writer: *std.Io.Writer, msg: []const u8, framing: Framing) !void {
    assert(msg.len > 0);
    assert(msg.len <= max_rpc_bytes);
    switch (framing) {
        .ndjson => {
            try writer.writeAll(msg);
            try writer.writeByte('\n');
        },
        .content_length => {
            try jsonrpc.write_framed_message(writer, msg);
        },
    }
}

// ---- JSON helpers ----

fn clamp_u32(val: ?i64, default_val: u32, min_val: u32, max_val: u32) u32 {
    assert(min_val <= max_val);
    assert(default_val >= min_val and default_val <= max_val);
    const raw = val orelse return default_val;
    if (raw < min_val) return min_val;
    if (raw > max_val) return max_val;
    return @intCast(raw);
}

fn clamp_u64(val: ?i64, default_val: u64, min_val: u64, max_val: u64) u64 {
    assert(min_val <= max_val);
    assert(default_val >= min_val and default_val <= max_val);
    const raw = val orelse return default_val;
    if (raw < 0) return min_val;
    const u: u64 = @intCast(raw);
    return @min(@max(u, min_val), max_val);
}

// ---- Unit tests ----

const testing = std.testing;

fn call_rpc(srv: *Server, req: []const u8) ![]u8 {
    assert(req.len > 0);
    var msgs: std.ArrayList([]u8) = .empty;
    defer {
        for (msgs.items) |m| srv.gpa.free(m);
        msgs.deinit(srv.gpa);
    }
    try srv.handle_json(req, &msgs);
    assert(msgs.items.len <= 1);
    if (msgs.items.len == 0) return try srv.gpa.dupe(u8, "");
    return try srv.gpa.dupe(u8, msgs.items[0]);
}

test "mcp: handshake, ping, tools/list, resources/list, resources/read, both framings" {
    const gpa = testing.allocator;
    const ndjson_session =
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\"," ++
        "\"params\":{\"protocolVersion\":\"2025-03-26\"}}\n" ++
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/list\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"resources/list\"}\n" ++
        "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"resources/read\"," ++
        "\"params\":{\"uri\":\"ttla://skill\"}}\n";
    var in_r = std.Io.Reader.fixed(ndjson_session);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try run_stream(gpa, .failing, &in_r, &aw.writer);
    try testing.expectEqual(@as(u8, 0), rc);
    const out = aw.written();
    try testing.expect(std.mem.indexOf(u8, out, "\"protocolVersion\":\"2025-03-26\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"sany_parse\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"sany_symbol\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"tlc_smoke\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"tlc_explore\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"tlc_check\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"ttla_conform\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"ttla_explain\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "\"ttla://skill\"") != null);
    try testing.expect(std.mem.indexOf(u8, out, "name: tiger-tla") != null);

    // Content-Length framing round-trip
    const ping_body = "{\"jsonrpc\":\"2.0\",\"id\":\"p1\",\"method\":\"ping\"}";
    const cl_msg = try std.fmt.allocPrint(
        gpa,
        "Content-Length: {d}\r\n\r\n{s}",
        .{ ping_body.len, ping_body },
    );
    defer gpa.free(cl_msg);
    var cl_r = std.Io.Reader.fixed(cl_msg);
    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_stream(gpa, .failing, &cl_r, &aw.writer));
    try testing.expect(std.mem.startsWith(u8, aw.written(), "Content-Length: "));
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"id\":\"p1\"") != null);
}

test "mcp: sany_parse, sany_symbol, and ttla_explain tools" {
    const gpa = testing.allocator;
    var srv = Server.init(gpa, .failing);

    // sany_parse with Unicode normalization + RFC #15 arity & missing-unchanged diags
    const r_parse = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"sany_parse\",\"arguments\":{" ++
            "\"unicode\":true,\"source\":" ++
            "\"---- MODULE Demo ----\\nEXTENDS Sequences\\nVARIABLES x, y\\n" ++
            "Init ≜ x = 0 ∧ y = 0\\nNext ≜ x′ = x + 1 ∧ Len(x, y) = 2\\n====\\n\"}}}",
    );
    defer gpa.free(r_parse);
    try testing.expect(std.mem.indexOf(u8, r_parse, "\"E4201\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_parse, "\"E4203\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_parse, "\"unicode_normalized\":true") != null);

    // sany_symbol extracts variables, constants, operators, extends, theorems
    const r_sym = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"sany_symbol\",\"arguments\":{\"source\":" ++
            "\"---- MODULE Sym ----\\nEXTENDS Naturals\\nCONSTANT N\\nVARIABLE x\\n" ++
            "Init == x = 0\\nTHEOREM Safe == x >= 0\\n====\\n\"}}}",
    );
    defer gpa.free(r_sym);
    try testing.expect(std.mem.indexOf(u8, r_sym, "\"Naturals\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_sym, "\"Safe\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_sym, "\"Init\"") != null);

    // ttla_explain by code and exit status
    const r_exp = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"ttla_explain\",\"arguments\":{\"code\":\"E4200\"}}}",
    );
    defer gpa.free(r_exp);
    try testing.expect(std.mem.indexOf(u8, r_exp, "undefined-symbol") != null);
}

test "mcp: tlc_check (auto-cfg, violation, symbolic, prove), tlc_smoke, tlc_explore, conform" {
    const gpa = testing.allocator;
    var srv = Server.init(gpa, .failing);

    // tlc_check with auto-inferred .cfg (no cfg passed!)
    const r_chk = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_check\",\"arguments\":{\"deadlock\":false,\"tla\":" ++
            "\"---- MODULE Cnt ----\\nEXTENDS Naturals\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x < 3 /\\\\ x' = x + 1\\n" ++
            "TypeOK == x \\\\in 0..3\\n====\\n\"}}}",
    );
    defer gpa.free(r_chk);
    try testing.expect(std.mem.indexOf(u8, r_chk, "\"status\":\"ok\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_chk, "\"distinct\":4") != null);
    try testing.expect(std.mem.indexOf(u8, r_chk, "\"inferred_cfg\":true") != null);

    // tlc_check invariant violation emits E5003 and counterexample trace_text
    const r_bad = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_check\",\"arguments\":{\"deadlock\":false,\"tla\":" ++
            "\"---- MODULE Bad ----\\nEXTENDS Naturals\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x <= 3 /\\\\ x' = x + 1\\n" ++
            "TypeOK == x \\\\in 0..3\\n====\\n\"}}}",
    );
    defer gpa.free(r_bad);
    try testing.expect(std.mem.indexOf(u8, r_bad, "\"status\":\"invariant\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_bad, "\"error_code\":\"E5003\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_bad, "\"trace_text\"") != null);

    // tlc_explore returns states and transitions
    const r_exp = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_explore\",\"arguments\":{\"depth\":3,\"state_index\":0,\"tla\":" ++
            "\"---- MODULE Exp ----\\nEXTENDS Naturals\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x < 3 /\\\\ x' = x + 1\\n====\\n\"}}}",
    );
    defer gpa.free(r_exp);
    try testing.expect(std.mem.indexOf(u8, r_exp, "\"states\":[") != null);
    try testing.expect(std.mem.indexOf(u8, r_exp, "\"from\":0,\"to\":1") != null);

    // tlc_smoke bounded check
    const r_smk = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_smoke\",\"arguments\":{\"mode\":\"simulate\",\"depth\":5," ++
            "\"traces\":4,\"deadlock\":false,\"tla\":" ++
            "\"---- MODULE Smk ----\\nEXTENDS Naturals\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x < 2 /\\\\ x' = x + 1\\n" ++
            "TypeOK == x \\\\in 0..2\\n====\\n\"}}}",
    );
    defer gpa.free(r_smk);
    try testing.expect(std.mem.indexOf(u8, r_smk, "\"status\":\"ok\"") != null);

    // ttla_conform validates inline NDJSON trace (ok and diverged)
    const r_cnf = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"ttla_conform\",\"arguments\":{\"tla\":" ++
            "\"---- MODULE Tr ----\\nEXTENDS Naturals\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x < 2 /\\\\ x' = x + 1\\n====\\n\"," ++
            "\"trace\":\"{\\\"x\\\":0}\\n{\\\"x\\\":1}\\n\"}}}",
    );
    defer gpa.free(r_cnf);
    try testing.expect(std.mem.indexOf(u8, r_cnf, "\"status\":\"ok\"") != null);

    const r_div = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"ttla_conform\",\"arguments\":{\"mode\":\"conform\",\"tla\":" ++
            "\"---- MODULE Tr2 ----\\nEXTENDS Naturals\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x < 2 /\\\\ x' = x + 1\\n====\\n\"," ++
            "\"trace\":\"{\\\"x\\\":0}\\n{\\\"x\\\":5}\\n\"}}}",
    );
    defer gpa.free(r_div);
    try testing.expect(std.mem.indexOf(u8, r_div, "\"error_code\":\"E5010\"") != null);

    // tlc_check with symbolic: true and prove: true
    const r_sym = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":16,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_check\",\"arguments\":{\"symbolic\":true,\"tla\":" ++
            "\"---- MODULE SymB ----\\nEXTENDS Integers\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x' = x + 1\\nInv == x >= 0\\n====\\n\"}}}",
    );
    defer gpa.free(r_sym);
    try testing.expect(std.mem.indexOf(u8, r_sym, "\"symbolic_proved\":true") != null);

    const r_prv = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":17,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_check\",\"arguments\":{\"prove\":true,\"tla\":" ++
            "\"---- MODULE Prv ----\\nEXTENDS Integers\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x' = x + 1\\nInv == x >= 0\\n====\\n\"}}}",
    );
    defer gpa.free(r_prv);
    try testing.expect(std.mem.indexOf(u8, r_prv, "\"proved\":true") != null);
}

test "mcp P0: conform JSON exposes ignored, ambiguous, notes; unreadable cfg returns E2001" {
    const gpa = testing.allocator;
    const plain: conform.ConformResult = .{
        .kind = .ok,
        .matched = 2,
        .observations = 2,
        .ignored = 0,
        .candidates = 1,
    };
    const out_plain = try format_conform_json(gpa, &plain);
    defer gpa.free(out_plain.payload);
    const p_plain = try std.json.parseFromSlice(std.json.Value, gpa, out_plain.payload, .{});
    defer p_plain.deinit();
    try testing.expectEqual(@as(i64, 0), p_plain.value.object.get("ignored").?.integer);
    try testing.expect(!p_plain.value.object.get("ambiguous").?.bool);
    try testing.expect(p_plain.value.object.get("notes") == null);

    const amb: conform.ConformResult = .{
        .kind = .ok,
        .matched = 3,
        .observations = 3,
        .ignored = 2,
        .candidates = 2,
        .notes = "Invariant Inv violated in 1 of 2 states.\n",
    };
    const out_amb = try format_conform_json(gpa, &amb);
    defer gpa.free(out_amb.payload);
    const p_amb = try std.json.parseFromSlice(std.json.Value, gpa, out_amb.payload, .{});
    defer p_amb.deinit();
    try testing.expectEqual(@as(i64, 2), p_amb.value.object.get("ignored").?.integer);
    try testing.expect(p_amb.value.object.get("ambiguous").?.bool);
    try testing.expectEqualStrings(
        "Invariant Inv violated in 1 of 2 states.\n",
        p_amb.value.object.get("notes").?.string,
    );

    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "McpCfg.tla", .data =
        \\---- MODULE McpCfg ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\====
    });
    try tmp.dir.createDirPath(io, "McpCfg.cfg");
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "McpCfg.tla" });
    defer gpa.free(spec_p);

    var srv = Server.init(gpa, io);
    const req = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"id\":18,\"method\":\"tools/call\",\"params\":{{" ++
            "\"name\":\"tlc_check\",\"arguments\":{{\"file\":{f}}}}}}}",
        .{std.json.fmt(spec_p, .{})},
    );
    defer gpa.free(req);
    const resp = try call_rpc(&srv, req);
    defer gpa.free(resp);
    try testing.expect(std.mem.indexOf(u8, resp, "\"isError\":true") != null);
    try testing.expect(std.mem.indexOf(u8, resp, "\"E2001\"") != null);
    try testing.expect(std.mem.indexOf(u8, resp, "\"inferred_cfg\"") == null);
}

test "mcp P1: sibling cfg keeps file pipeline for local EXTENDS and prove reports inferred_cfg" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Helper.tla", .data =
        \\---- MODULE Helper ----
        \\HelperZero == 0
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "MainSib.tla", .data =
        \\---- MODULE MainSib ----
        \\EXTENDS Helper
        \\VARIABLE x
        \\Init == x = HelperZero
        \\Next == x' = x
        \\Inv == x = 0
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "MainSib.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    });
    const base = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(base);
    const spec_p = try std.fs.path.join(gpa, &.{ base, "MainSib.tla" });
    defer gpa.free(spec_p);

    var srv = Server.init(gpa, io);
    const req_chk = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"id\":19,\"method\":\"tools/call\",\"params\":{{" ++
            "\"name\":\"tlc_check\",\"arguments\":{{\"file\":{f}}}}}}}",
        .{std.json.fmt(spec_p, .{})},
    );
    defer gpa.free(req_chk);
    const resp_chk = try call_rpc(&srv, req_chk);
    defer gpa.free(resp_chk);
    try testing.expect(std.mem.indexOf(u8, resp_chk, "\"status\":\"ok\"") != null);
    try testing.expect(std.mem.indexOf(u8, resp_chk, "\"inferred_cfg\"") == null);

    const req_prv = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"id\":20,\"method\":\"tools/call\",\"params\":{{" ++
            "\"name\":\"tlc_check\",\"arguments\":{{\"file\":{f},\"prove\":true}}}}}}",
        .{std.json.fmt(spec_p, .{})},
    );
    defer gpa.free(req_prv);
    const resp_prv = try call_rpc(&srv, req_prv);
    defer gpa.free(resp_prv);
    try testing.expect(std.mem.indexOf(u8, resp_prv, "\"proved\":true") != null);
    try testing.expect(std.mem.indexOf(u8, resp_prv, "\"inferred_cfg\"") == null);

    // Inline prove without cfg reports inferred_cfg: true.
    const r_inf = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":21,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"tlc_check\",\"arguments\":{\"prove\":true,\"tla\":" ++
            "\"---- MODULE PrvInf ----\\nEXTENDS Integers\\nVARIABLE x\\n" ++
            "Init == x = 0\\nNext == x' = x + 1\\nInv == x >= 0\\n====\\n\"}}}",
    );
    defer gpa.free(r_inf);
    try testing.expect(std.mem.indexOf(u8, r_inf, "\"proved\":true") != null);
    try testing.expect(std.mem.indexOf(u8, r_inf, "\"inferred_cfg\":true") != null);

    // resources/list exposes ttla://skill + all 8 deep guides; unknown URI returns -32002.
    const r_list = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":22,\"method\":\"resources/list\"}",
    );
    defer gpa.free(r_list);
    const p_list = try std.json.parseFromSlice(std.json.Value, gpa, r_list, .{});
    defer p_list.deinit();
    const res_arr = p_list.value.object.get("result").?.object.get("resources").?.array.items;
    try testing.expectEqual(@as(usize, 9), res_arr.len);

    const r_guide = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":23,\"method\":\"resources/read\"," ++
            "\"params\":{\"uri\":\"ttla://skill/references/progress.md\"}}",
    );
    defer gpa.free(r_guide);
    try testing.expect(std.mem.indexOf(u8, r_guide, "implied_inits") != null);

    const r_miss = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":24,\"method\":\"resources/read\"," ++
            "\"params\":{\"uri\":\"ttla://skill/references/nope.md\"}}",
    );
    defer gpa.free(r_miss);
    try testing.expect(std.mem.indexOf(u8, r_miss, "-32002") != null);
}
