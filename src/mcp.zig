//! Headless stdio MCP (Model Context Protocol) server for tiger-tla (`ttla mcp`).
//! Speaks JSON-RPC 2.0 over stdin/stdout with automatic newline-delimited and Content-Length
//! framing detection, mirrors `vscode-tlaplus` tool names (`sany_parse`, `sany_symbol`,
//! `tlc_smoke`, `tlc_explore`, `tlc_check`) plus `ttla_conform`, `ttla_explain`, and exposes
//! the built-in `ttla://skill` resource.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const conform = eng.conform;
const jsonrpc = eng.lsp.jsonrpc;
const lsp_text = eng.lsp_text;
const skill = @import("skill.zig");
const test_support = eng.test_support;
const mcp_check = @import("mcp_check.zig");
const mcp_conform = @import("mcp_conform.zig");
const mcp_observe = @import("mcp_observe.zig");
const mcp_parse = @import("mcp_parse.zig");
const mcp_tools = @import("mcp_tools.zig");

pub const server_version = build_options.version;
const default_protocol_version = "2025-03-26";
const max_rpc_bytes: usize = jsonrpc.max_message_bytes;
const get_obj_field = jsonrpc.get_field;
const get_str = jsonrpc.get_str;
const max_file_bytes = mcp_tools.max_file_bytes;
const allow_os_io = mcp_tools.allow_os_io;
const ToolOutcome = mcp_tools.ToolOutcome;
const format_conform_json = mcp_conform.format_conform_json;

pub const Framing = enum(u8) {
    ndjson,
    content_length,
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
        return jsonrpc.handle_request(self, raw_input, out_msgs);
    }

    const mcp_methods = std.StaticStringMap(enum {
        initialize,
        noop,
        ping,
        shutdown,
        exit,
        tools_list,
        tools_call,
        resources_list,
        resources_read,
    }).initComptime(.{
        .{ "initialize", .initialize },         .{ "notifications/initialized", .noop },
        .{ "initialized", .noop },              .{ "notifications/cancelled", .noop },
        .{ "$/cancelRequest", .noop },          .{ "ping", .ping },
        .{ "shutdown", .shutdown },             .{ "exit", .exit },
        .{ "tools/list", .tools_list },         .{ "tools/call", .tools_call },
        .{ "resources/list", .resources_list }, .{ "resources/read", .resources_read },
    });

    pub fn dispatch(
        self: *Server,
        id: ?std.json.Value,
        method: []const u8,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(method.len > 0);
        assert(out_msgs.items.len <= 1024);
        const kind = mcp_methods.get(method) orelse {
            if (id != null) {
                try jsonrpc.push_error(self.gpa, id, -32601, "Method not found", out_msgs);
            }
            return;
        };
        switch (kind) {
            .initialize => {
                self.initialized = true;
                try self.on_initialize(id, params, out_msgs);
            },
            .noop => if (id != null) try jsonrpc.push_result(self.gpa, id, "{}", out_msgs),
            .ping => try jsonrpc.push_result(self.gpa, id, "{}", out_msgs),
            .shutdown => {
                self.shutdown_requested = true;
                try jsonrpc.push_result(self.gpa, id, "{}", out_msgs);
            },
            .exit => self.exit_requested = true,
            .tools_list => try jsonrpc.push_result(self.gpa, id, tools_list_json, out_msgs),
            .tools_call => try self.on_tools_call(id, params, out_msgs),
            .resources_list => try self.on_resources_list(id, out_msgs),
            .resources_read => try self.on_resources_read(id, params, out_msgs),
        }
    }

    const protocol_versions = std.StaticStringMap(void).initComptime(.{
        .{ "2024-11-05", {} }, .{ "2025-03-26", {} }, .{ "2025-06-18", {} },
    });

    fn on_initialize(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(self.initialized);
        assert(out_msgs.items.len <= 1024);
        const req_ver = get_str(params, "protocolVersion") orelse default_protocol_version;
        const ver = if (protocol_versions.has(req_ver)) req_ver else default_protocol_version;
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
        try jsonrpc.push_result(self.gpa, id, buf.items, out_msgs);
    }

    fn on_resources_list(
        self: *Server,
        id: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(skill.guides.len == 9);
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
        try jsonrpc.push_result(self.gpa, id, buf.items, out_msgs);
    }

    fn on_resources_read(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const uri = get_str(params, "uri") orelse {
            const msg = "Missing required parameter: uri";
            try jsonrpc.push_error(self.gpa, id, -32602, msg, out_msgs);
            return;
        };
        assert(uri.len <= max_rpc_bytes);
        const text: []const u8 = if (std.mem.eql(u8, uri, skill.resource_uri))
            skill.skill_markdown
        else if (skill.find_guide_by_uri(uri)) |g|
            g.content
        else {
            try jsonrpc.push_error(self.gpa, id, -32002, "Resource not found", out_msgs);
            return;
        };
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        try buf.appendSlice(self.gpa, "{\"contents\":[{\"uri\":");
        try lsp_text.append_json_string(self.gpa, &buf, uri);
        try buf.appendSlice(self.gpa, ",\"mimeType\":\"text/markdown\",\"text\":");
        try lsp_text.append_json_string(self.gpa, &buf, text);
        try buf.appendSlice(self.gpa, "}]}");
        try jsonrpc.push_result(self.gpa, id, buf.items, out_msgs);
    }

    fn on_tools_call(
        self: *Server,
        id: ?std.json.Value,
        params: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const name = get_str(params, "name") orelse {
            try jsonrpc.push_error(self.gpa, id, -32602, "Missing tool name", out_msgs);
            return;
        };
        const args = get_obj_field(params, "arguments");
        assert(name.len > 0);
        const res = (try self.dispatch_tool(name, args)) orelse
            return jsonrpc.push_error(self.gpa, id, -32602, "Unknown tool", out_msgs);
        defer self.gpa.free(res.payload);
        try self.push_tool_result(id, res.payload, res.is_error, out_msgs);
    }

    const Tool = enum { parse, symbol, smoke, explore, check, conform, observe, explain };
    const tool_map = std.StaticStringMap(Tool).initComptime(.{
        .{ "sany_parse", .parse },     .{ "sany_symbol", .symbol },   .{ "tlc_smoke", .smoke },
        .{ "tlc_explore", .explore },  .{ "tlc_check", .check },      .{ "ttla_conform", .conform },
        .{ "ttla_observe", .observe }, .{ "ttla_explain", .explain },
    });

    fn dispatch_tool(self: *Server, name: []const u8, args: ?std.json.Value) !?ToolOutcome {
        assert(name.len > 0);
        assert(name.len <= 128);
        const tool = tool_map.get(name) orelse return null;
        return switch (tool) {
            .parse => try mcp_parse.run_sany_parse(self.gpa, self.io, args),
            .symbol => try mcp_parse.run_sany_symbol(self.gpa, self.io, args),
            .smoke => try mcp_check.run_tlc_smoke(self.gpa, self.io, args),
            .explore => try mcp_check.run_tlc_explore(self.gpa, self.io, args),
            .check => try mcp_check.run_tlc_check(self.gpa, self.io, args),
            .conform => try mcp_conform.run_ttla_conform(self.gpa, self.io, args),
            .observe => try mcp_observe.run_ttla_observe(self.gpa, self.io, args),
            .explain => try mcp_conform.run_ttla_explain(self.gpa, args),
        };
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
        try jsonrpc.push_result(self.gpa, id, buf.items, out_msgs);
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
    "{\"name\":\"ttla_observe\"," ++
    "\"description\":\"Analyze log schema observability sufficiency and synthesize minimal " ++
    "loggable fields that expose bad execution traces while keeping legal traces accepted.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"file\":{\"type\":\"string\"},\"tla\":{\"type\":\"string\"}," ++
    "\"cfg\":{\"type\":\"string\"}," ++
    "\"schema\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"loggable_fields\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"bad_traces\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"bad_trace_files\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"fault_cfgs\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"legal_traces\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"legal_trace_files\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}," ++
    "\"on_change\":{\"type\":\"string\"},\"max_add\":{\"type\":\"integer\"}," ++
    "\"max_hidden_steps\":{\"type\":\"integer\"},\"keep_actions\":{\"type\":\"boolean\"}," ++
    "\"state_limit\":{\"type\":\"integer\"},\"unicode\":{\"type\":\"boolean\"}}}}," ++
    "{\"name\":\"ttla_explain\"," ++
    "\"description\":\"Explain any tiger-tla RFC #15 error code (E4200), slug, or exit code.\"," ++
    "\"inputSchema\":{\"type\":\"object\",\"properties\":{" ++
    "\"code\":{\"type\":\"string\",\"description\":\"Error code, slug, or exit status\"}," ++
    "\"list\":{\"type\":\"boolean\",\"description\":\"List all registered error codes\"}}}}" ++
    "]}";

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
    try testing.expect(std.mem.indexOf(u8, out, "\"ttla_observe\"") != null);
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
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("McpCfg.tla",
        \\---- MODULE McpCfg ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x
        \\====
    );
    try tmp.tmp.dir.createDirPath(io, "McpCfg.cfg");
    const spec_p = try tmp.join(gpa, "McpCfg.tla");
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
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    try tmp.write_file("Helper.tla",
        \\---- MODULE Helper ----
        \\HelperZero == 0
        \\====
    );
    try tmp.write_file("MainSib.tla",
        \\---- MODULE MainSib ----
        \\EXTENDS Helper
        \\VARIABLE x
        \\Init == x = HelperZero
        \\Next == x' = x
        \\Inv == x = 0
        \\====
    );
    try tmp.write_file(
        "MainSib.cfg",
        "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    );
    const spec_p = try tmp.join(gpa, "MainSib.tla");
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

    // resources/list exposes ttla://skill + all 9 deep guides; unknown URI returns -32002.
    const r_list = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":22,\"method\":\"resources/list\"}",
    );
    defer gpa.free(r_list);
    const p_list = try std.json.parseFromSlice(std.json.Value, gpa, r_list, .{});
    defer p_list.deinit();
    const res_arr = p_list.value.object.get("result").?.object.get("resources").?.array.items;
    try testing.expectEqual(@as(usize, 10), res_arr.len);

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

    // ttla_observe detects masquerading bad trace and synthesizes minimal loggable field.
    const r_obs = try call_rpc(
        &srv,
        "{\"jsonrpc\":\"2.0\",\"id\":25,\"method\":\"tools/call\",\"params\":{" ++
            "\"name\":\"ttla_observe\",\"arguments\":{\"tla\":" ++
            "\"---- MODULE ObsMcp ----\\nEXTENDS Naturals\\nVARIABLES x, y, ghost\\n" ++
            "Init == x = 0 /\\\\ y = 0 /\\\\ ghost = 0\\n" ++
            "Next == x < 2 /\\\\ x' = x + 1 /\\\\ y' = x' /\\\\ ghost' = x'\\n====\\n\"," ++
            "\"cfg\":\"INIT Init\\nNEXT Next\\nCHECK_DEADLOCK FALSE\\n\"," ++
            "\"schema\":[\"x\"],\"loggable_fields\":[\"x\",\"y\"]," ++
            "\"bad_traces\":[\"{\\\"x\\\":0,\\\"y\\\":0,\\\"ghost\\\":0}\\n" ++
            "{\\\"x\\\":1,\\\"y\\\":9,\\\"ghost\\\":9}\\n\"]," ++
            "\"legal_traces\":[\"{\\\"x\\\":0,\\\"y\\\":0,\\\"ghost\\\":0}\\n" ++
            "{\\\"x\\\":1,\\\"y\\\":1,\\\"ghost\\\":1}\\n\"]}}}",
    );
    defer gpa.free(r_obs);
    try testing.expect(std.mem.indexOf(u8, r_obs, "\"status\":\"ambiguous_fixable\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_obs, "\"minimal_field_sets\":[[\"y\"]]") != null);
    try testing.expect(std.mem.indexOf(u8, r_obs, "\"error_code\":\"E5015\"") != null);
}
