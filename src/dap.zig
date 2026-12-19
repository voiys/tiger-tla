//! Pure-Zig Time-Travel Debug Adapter Protocol (DAP) server (`ttla debug`), compatible with
//! `vscode-tlaplus` and standard DAP clients.
//!
//! Supports two unified debugging modes:
//!   1. Counterexample Replay Mode: runs `ttla`'s checker, hydrates the counterexample (including
//!      liveness lasso cycle index) into live permanent `ValueId`s, and enables instant O(1)
//!      forward/backward time-travel (`next`, `stepBack`, `continue`, `reverseContinue`).
//!   2. Interactive State-Space Explorer Mode (`--explore` or passing spec): starts at `Init`,
//!      explores reachable successors on demand, supports `stepBack` undo/redo, and resolves
//!      conditional breakpoints (e.g. `x > 5`) via bounded BFS with full path history.
//!
//! `DapSession.handle_message()` is pure in-memory JSON (unit-testable and WASM-compatible).
//! Native `--stdio` and TCP `--port N` (default 4712) transports are gated off on wasm32.
const std = @import("std");
const assert = std.debug.assert;
const builtin = @import("builtin");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const jsonrpc = @import("jsonrpc.zig");
const mem_util = @import("mem_util.zig");
const module_loader = @import("module_loader.zig");
const lsp_text = @import("lsp_text.zig");
const parser = @import("parser.zig");
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const has_native_io = builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;
const max_dap_bytes: usize = jsonrpc.max_message_bytes;
const strip_content_length = jsonrpc.strip_content_length;
const get_str = jsonrpc.get_str;
const get_int = jsonrpc.get_int;
const dap_types = @import("dap_types.zig");
const dap_util = @import("dap_util.zig");
const dap_hydrate = @import("dap_hydrate.zig");
const dap_cmds = @import("dap_cmds.zig");
const dap_vars = @import("dap_vars.zig");
const dap_step = @import("dap_step.zig");
const dap_eval = @import("dap_eval.zig");

const Breakpoint = dap_types.Breakpoint;
const DebugStep = dap_types.DebugStep;
const VarHandle = dap_types.VarHandle;
const ModelBundle = dap_types.ModelBundle;
const StepStopReason = dap_types.StepStopReason;
const max_history_steps = dap_types.max_history_steps;
const resolve_cfg_path_owned = dap_util.resolve_cfg_path_owned;

pub const DebugMode = dap_types.DebugMode;
pub const LaunchOptions = dap_types.LaunchOptions;

pub const DapSession = struct {
    gpa: Allocator,
    io: ?std.Io,
    defaults: LaunchOptions,
    seq_out: u32 = 1,
    initialized: bool = false,
    configured: bool = false,
    launched: bool = false,
    should_exit: bool = false,
    mode: DebugMode = .counterexample,
    bundle: ?*ModelBundle = null,
    source_path: ?[]u8 = null,
    source_name: ?[]u8 = null,
    check_status: types.CheckStatus = .ok,
    violated_name: ?[]u8 = null,
    history: std.ArrayList(DebugStep) = .empty,
    cursor: usize = 0,
    loop_to: ?usize = null,
    loop_action: ?[]u8 = null,
    stuttering: bool = false,
    breakpoints: std.ArrayList(Breakpoint) = .empty,
    next_bp_id: u32 = 1,
    var_handles: std.ArrayList(VarHandle) = .empty,
    eval_promoted_count: usize = 0,
    init_line_start: u32 = 1,
    init_line_end: u32 = 1,
    next_line_start: u32 = 1,
    next_line_end: u32 = 1,
    eval_seq: u32 = 0,

    pub const cache_spec_lines = dap_hydrate.cache_spec_lines;
    pub const resolve_pred_loc = dap_hydrate.resolve_pred_loc;
    pub const populate_from_check_result = dap_hydrate.populate_from_check_result;
    pub const populate_explorer_init = dap_hydrate.populate_explorer_init;
    pub const step_loc_from_action = dap_hydrate.step_loc_from_action;
    pub const on_initialize = dap_cmds.on_initialize;
    pub const on_launch = dap_cmds.on_launch;
    pub const on_set_breakpoints = dap_cmds.on_set_breakpoints;
    pub const on_threads = dap_cmds.on_threads;
    pub const on_stack_trace = dap_cmds.on_stack_trace;
    pub const on_scopes = dap_cmds.on_scopes;
    pub const on_variables = dap_cmds.on_variables;
    pub const emit_handle_variables = dap_vars.emit_handle_variables;
    pub const on_step_forward = dap_step.on_step_forward;
    pub const on_step_back = dap_step.on_step_back;
    pub const on_continue = dap_step.on_continue;
    pub const on_reverse_continue = dap_step.on_reverse_continue;
    pub const explore_one_step = dap_step.explore_one_step;
    pub const on_evaluate = dap_eval.on_evaluate;
    pub const count_successors_at = dap_eval.count_successors_at;
    pub const format_action_label = dap_eval.format_action_label;
    pub const step_idx_from_frame = dap_vars.step_idx_from_frame;
    pub const reset_var_handles = dap_vars.reset_var_handles;
    pub const alloc_var_handle = dap_vars.alloc_var_handle;

    pub fn init(gpa: Allocator, io: ?std.Io, defaults: LaunchOptions) DapSession {
        assert(defaults.port > 0 or defaults.use_stdio);
        assert(max_dap_bytes >= 1024);
        return .{
            .gpa = gpa,
            .io = io,
            .defaults = defaults,
        };
    }

    pub fn deinit(self: *DapSession) void {
        assert(self.history.items.len <= max_history_steps);
        self.clear_session_model();
        for (self.breakpoints.items) |*bp| bp.deinit(self.gpa);
        mem_util.deinit_fields(self, self.gpa);
        assert(self.bundle == null);
    }

    fn clear_session_model(self: *DapSession) void {
        assert(self.history.items.len <= max_history_steps);
        for (self.history.items) |*st| st.deinit(self.gpa);
        self.history.clearRetainingCapacity();
        self.var_handles.clearRetainingCapacity();
        self.eval_promoted_count = 0;
        self.cursor = 0;
        self.loop_to = null;
        if (self.loop_action) |la| self.gpa.free(la);
        self.loop_action = null;
        self.stuttering = false;
        if (self.violated_name) |vn| self.gpa.free(vn);
        self.violated_name = null;
        if (self.source_path) |sp| self.gpa.free(sp);
        self.source_path = null;
        if (self.source_name) |sn| self.gpa.free(sn);
        self.source_name = null;
        if (self.bundle) |b| b.destroy(self.gpa);
        self.bundle = null;
        self.launched = false;
        assert(self.history.items.len == 0);
    }

    /// Loads an in-memory TLA+ spec & optional `.cfg` into the DAP session (100% WASM-safe).
    pub fn load_buffers(
        self: *DapSession,
        tla_src: []const u8,
        cfg_src: ?[]const u8,
        source_name: []const u8,
        explore: bool,
    ) !void {
        assert(tla_src.len > 0);
        assert(source_name.len > 0);
        self.clear_session_model();

        const b = try ModelBundle.create(self.gpa);
        errdefer b.destroy(self.gpa);
        var loaded: module_loader.Loaded = undefined;
        var pdiag: parser.Diagnostic = .{};
        const io_val = self.io orelse std.Io.failing;
        try module_loader.load_source(
            self.gpa,
            io_val,
            &b.strings,
            &b.store,
            tla_src,
            &loaded,
            &pdiag,
        );
        defer loaded.deinit(self.gpa);
        b.root = loaded.root;

        if (cfg_src) |cs| {
            var cdiag: cfg_parser.Diagnostic = .{};
            try cfg_parser.parse_diagnostic(self.gpa, &b.strings, cs, &b.cfg, &cdiag);
        }
        try eval.ModelEnv.init_in_place_io(
            &b.env,
            self.gpa,
            &b.strings,
            &b.store,
            b.root,
            &b.cfg,
            null,
            self.io,
        );
        b.env_ready = true;
        self.bundle = b;
        self.source_path = try self.gpa.dupe(u8, source_name);
        self.source_name = try self.gpa.dupe(u8, std.fs.path.basename(source_name));
        self.cache_spec_lines();

        if (!explore) {
            var res = pipeline.check_buffers(self.gpa, io_val, tla_src, cfg_src, .{
                .workers = 1,
                .check_deadlock = true,
            });
            defer res.deinit(self.gpa);
            try self.populate_from_check_result(&res);
        }
        if (self.history.items.len == 0) try self.populate_explorer_init();
        self.launched = true;
        assert(self.launched);
    }

    /// Loads a `.tla` file (and optional `.cfg`) from disk into the DAP session.
    pub fn load_file(
        self: *DapSession,
        spec_path: []const u8,
        cfg_path_opt: ?[]const u8,
        explore: bool,
    ) !void {
        assert(spec_path.len > 0);
        if (comptime !has_native_io) return error.UnsupportedPlatform;
        const io = self.io orelse return error.MissingIo;
        self.clear_session_model();

        const b = try ModelBundle.create(self.gpa);
        errdefer b.destroy(self.gpa);
        var loaded: module_loader.Loaded = undefined;
        var ldiag: module_loader.LoadDiagnostic = .{};
        defer ldiag.deinit(self.gpa);
        try module_loader.load_diag_opts(
            self.gpa,
            io,
            &b.strings,
            &b.store,
            spec_path,
            &loaded,
            &ldiag,
            .{ .library_dirs = self.defaults.library_dirs },
        );
        defer loaded.deinit(self.gpa);
        b.root = loaded.root;

        const cfg_path = try resolve_cfg_path_owned(self.gpa, spec_path, cfg_path_opt);
        defer self.gpa.free(cfg_path);
        const cfg_src = try read_optional_cfg(self.gpa, io, cfg_path);
        if (cfg_src) |cs| {
            defer self.gpa.free(cs);
            var cdiag: cfg_parser.Diagnostic = .{};
            try cfg_parser.parse_diagnostic(self.gpa, &b.strings, cs, &b.cfg, &cdiag);
        }
        try eval.ModelEnv.init_in_place_io(
            &b.env,
            self.gpa,
            &b.strings,
            &b.store,
            b.root,
            &b.cfg,
            null,
            io,
        );
        b.env_ready = true;
        self.bundle = b;
        self.source_path = try self.gpa.dupe(u8, spec_path);
        self.source_name = try self.gpa.dupe(u8, std.fs.path.basename(spec_path));
        self.cache_spec_lines();

        if (!explore) {
            var res = pipeline.check_file(self.gpa, io, spec_path, cfg_path_opt, .{
                .workers = 1,
                .check_deadlock = true,
                .library_dirs = self.defaults.library_dirs,
            });
            defer res.deinit(self.gpa);
            try self.populate_from_check_result(&res);
        }
        if (self.history.items.len == 0) try self.populate_explorer_init();
        self.launched = true;
        assert(self.launched);
    }

    /// Handles one DAP JSON message (raw JSON or Content-Length framed) and appends 0 or more
    /// serialized DAP JSON messages (responses + events) to `out_msgs`.
    pub fn handle_message(
        self: *DapSession,
        raw_input: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(raw_input.len <= max_dap_bytes);
        assert(out_msgs.items.len <= 1024);
        const body = strip_content_length(raw_input);
        var parsed = std.json.parseFromSlice(std.json.Value, self.gpa, body, .{}) catch {
            try self.push_error(0, "unknown", "Malformed JSON request", out_msgs);
            return;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            try self.push_error(0, "unknown", "DAP message must be a JSON object", out_msgs);
            return;
        }
        const obj = parsed.value.object;
        const req_seq: i64 = get_int(parsed.value, "seq") orelse 0;
        const msg_type = get_str(parsed.value, "type") orelse "";
        if (!std.mem.eql(u8, msg_type, "request")) return;
        const cmd = get_str(parsed.value, "command") orelse {
            try self.push_error(req_seq, "unknown", "Missing command", out_msgs);
            return;
        };
        const args = obj.get("arguments");
        try self.dispatch_command(req_seq, cmd, args, out_msgs);
    }

    /// Convenience helper for WASM and tests: handles one DAP message and returns a JSON array
    /// `[...]` of all outgoing responses and events.
    pub fn handle_message_batch(self: *DapSession, raw_input: []const u8) ![]u8 {
        assert(raw_input.len <= max_dap_bytes);
        return jsonrpc.handle_batch(self, DapSession.handle_message, raw_input);
    }

    const dap_commands = std.StaticStringMap(enum {
        initialize,
        launch,
        configuration_done,
        set_breakpoints,
        set_exc_bp,
        threads,
        stack_trace,
        scopes,
        variables,
        step_forward,
        step_back,
        cont,
        reverse_continue,
        pause,
        evaluate,
        terminate,
        disconnect,
    }).initComptime(.{
        .{ "initialize", .initialize },                .{ "launch", .launch },
        .{ "attach", .launch },                        .{ "threads", .threads },
        .{ "configurationDone", .configuration_done }, .{ "setBreakpoints", .set_breakpoints },
        .{ "scopes", .scopes },                        .{ "setExceptionBreakpoints", .set_exc_bp },
        .{ "stackTrace", .stack_trace },               .{ "variables", .variables },
        .{ "next", .step_forward },                    .{ "stepIn", .step_forward },
        .{ "stepOut", .step_forward },                 .{ "stepBack", .step_back },
        .{ "continue", .cont },                        .{ "pause", .pause },
        .{ "reverseContinue", .reverse_continue },     .{ "evaluate", .evaluate },
        .{ "terminate", .terminate },                  .{ "disconnect", .disconnect },
    });

    fn dispatch_command(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        const kind = dap_commands.get(cmd) orelse
            return self.push_error(req_seq, cmd, "Unsupported DAP command", out_msgs);
        switch (kind) {
            .initialize => try self.on_initialize(req_seq, out_msgs),
            .launch => try self.on_launch(req_seq, cmd, args, out_msgs),
            .configuration_done => {
                self.configured = true;
                try self.push_ok(req_seq, cmd, null, out_msgs);
            },
            .set_breakpoints => try self.on_set_breakpoints(req_seq, args, out_msgs),
            .set_exc_bp => try self.push_ok(
                req_seq,
                cmd,
                "{\"breakpoints\":[]}",
                out_msgs,
            ),
            .threads => try self.on_threads(req_seq, out_msgs),
            .stack_trace => try self.on_stack_trace(req_seq, args, out_msgs),
            .scopes => try self.on_scopes(req_seq, args, out_msgs),
            .variables => try self.on_variables(req_seq, args, out_msgs),
            .step_forward => try self.on_step_forward(req_seq, cmd, out_msgs),
            .step_back => try self.on_step_back(req_seq, out_msgs),
            .cont => try self.on_continue(req_seq, out_msgs),
            .reverse_continue => try self.on_reverse_continue(req_seq, out_msgs),
            .pause => {
                try self.push_ok(req_seq, cmd, null, out_msgs);
                try self.push_stopped(.pause, "Paused by user", out_msgs);
            },
            .evaluate => try self.on_evaluate(req_seq, args, out_msgs),
            .terminate => {
                self.should_exit = true;
                try self.push_ok(req_seq, cmd, null, out_msgs);
                try self.push_event("terminated", null, out_msgs);
            },
            .disconnect => {
                self.should_exit = true;
                try self.push_ok(req_seq, cmd, null, out_msgs);
            },
        }
    }

    fn next_seq(self: *DapSession) u32 {
        assert(self.seq_out >= 1);
        const s = self.seq_out;
        self.seq_out +%= 1;
        if (self.seq_out == 0) self.seq_out = 1;
        assert(s >= 1);
        return s;
    }

    const WireKind = enum { ok, failure, event };

    /// Appends one DAP response or event. `payload` is raw JSON for `.ok`/`.event` (as `body`)
    /// and plain text for `.failure` (as `message`).
    fn push_wire(
        self: *DapSession,
        kind: WireKind,
        req_seq: i64,
        name: []const u8,
        payload: ?[]const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(name.len > 0);
        assert(out_msgs.items.len <= 1024);
        assert(kind != .failure or payload != null);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        const seq = self.next_seq();
        switch (kind) {
            .ok, .failure => try buf.print(
                self.gpa,
                "{{\"seq\":{d},\"type\":\"response\",\"request_seq\":{d}," ++
                    "\"success\":{s},\"command\":",
                .{ seq, req_seq, if (kind == .ok) "true" else "false" },
            ),
            .event => try buf.print(
                self.gpa,
                "{{\"seq\":{d},\"type\":\"event\",\"event\":",
                .{seq},
            ),
        }
        try lsp_text.append_json_string(self.gpa, &buf, name);
        if (payload) |p| {
            if (kind == .failure) {
                try buf.appendSlice(self.gpa, ",\"message\":");
                try lsp_text.append_json_string(self.gpa, &buf, p);
            } else {
                try buf.appendSlice(self.gpa, ",\"body\":");
                try buf.appendSlice(self.gpa, p);
            }
        }
        try buf.append(self.gpa, '}');
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    pub fn push_ok(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        body_json: ?[]const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        try self.push_wire(.ok, req_seq, cmd, body_json, out_msgs);
    }

    pub fn push_error(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        message: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        try self.push_wire(.failure, req_seq, cmd, message, out_msgs);
    }

    pub fn push_event(
        self: *DapSession,
        event_name: []const u8,
        body_json: ?[]const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(event_name.len > 0);
        assert(out_msgs.items.len <= 1024);
        try self.push_wire(.event, 0, event_name, body_json, out_msgs);
    }

    pub fn push_stopped(
        self: *DapSession,
        reason: StepStopReason,
        desc: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(desc.len > 0);
        assert(out_msgs.items.len <= 1024);
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.print(
            self.gpa,
            "{{\"reason\":\"{s}\",\"description\":",
            .{reason.as_str()},
        );
        try lsp_text.append_json_string(self.gpa, &body, desc);
        try body.appendSlice(self.gpa, ",\"threadId\":1,\"allThreadsStopped\":true}");
        try self.push_event("stopped", body.items, out_msgs);
    }
};

/// The `.cfg` text at `cfg_path`, or null when it cannot be read (the file is optional);
/// running out of memory is an error. The caller owns the result.
fn read_optional_cfg(gpa: Allocator, io: std.Io, cfg_path: []const u8) error{OutOfMemory}!?[]u8 {
    assert(cfg_path.len > 0);
    assert(cfg_path.len <= std.fs.max_path_bytes);
    const cfg_max = 4 * 1024 * 1024;
    return mem_util.read_file_capped(gpa, io, cfg_path, cfg_max) catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => null,
    };
}

// ==================================================================== Native Transports

/// Runs a Content-Length framed DAP session over any `std.Io.Reader` / `std.Io.Writer`.
pub fn run_stream(
    gpa: Allocator,
    io: ?std.Io,
    opts: LaunchOptions,
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
) !u8 {
    var session = DapSession.init(gpa, io, opts);
    defer session.deinit();
    assert(!session.should_exit);
    assert(session.seq_out == 1);
    const handle = DapSession.handle_message;
    try jsonrpc.serve_framed(gpa, &session, handle, &session.should_exit, reader, writer);
    return 0;
}

/// Runs the DAP server over native stdin/stdout (disabled on wasm32/freestanding).
pub fn run_stdio(gpa: Allocator, io: std.Io, opts: LaunchOptions) !u8 {
    if (comptime !has_native_io) return 1;
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var stdin_r = std.Io.File.stdin().readerStreaming(io, &rbuf);
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &wbuf);
    assert(rbuf.len == 8192);
    assert(wbuf.len == 8192);
    return run_stream(gpa, io, opts, &stdin_r.interface, &stdout_w.interface);
}

/// Runs the DAP server listening on TCP `127.0.0.1:<opts.port>` (default 4712).
/// Disabled cleanly on wasm32/freestanding.
pub fn run_tcp(
    gpa: Allocator,
    io: std.Io,
    opts: LaunchOptions,
    status_w: ?*std.Io.Writer,
) !u8 {
    if (comptime !has_native_io) return 1;
    assert(opts.port > 0);
    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", opts.port);
    var server = try addr.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);
    if (status_w) |sw| {
        try sw.print(
            "ttla debug: DAP server listening on 127.0.0.1:{d} (waiting for client...)\n",
            .{opts.port},
        );
        try sw.flush();
    }
    const stream = try server.accept(io);
    defer stream.close(io);
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;
    var sr = stream.reader(io, &rbuf);
    var sw = stream.writer(io, &wbuf);
    assert(rbuf.len == 8192);
    return run_stream(gpa, io, opts, &sr.interface, &sw.interface);
}

// ==================================================================== Unit Tests

const testing = std.testing;

test "dap: counterexample replay, stepBack, scopes, variables, and TLA+ evaluate" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE CounterBug ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES x, rec, seq
        \\Init == x = 0 /\ rec = [a |-> 1, b |-> "ok"] /\ seq = <<10, 20>>
        \\Inc == x' = x + 1 /\ rec' = [rec EXCEPT !.a = @ + 1] /\ seq' = Append(seq, x + 1)
        \\Next == Inc
        \\Inv == x < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var sess = DapSession.init(gpa, testing.io, .{ .use_stdio = true });
    defer sess.deinit();
    try sess.load_buffers(tla, cfg, "CounterBug.tla", false);
    try testing.expectEqual(DebugMode.counterexample, sess.mode);
    try testing.expectEqual(@as(usize, 4), sess.history.items.len);

    // 1. initialize -> capabilities + initialized event
    const r_init = try sess.handle_message_batch(
        "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\",\"arguments\":{}}",
    );
    defer gpa.free(r_init);
    try testing.expect(std.mem.indexOf(u8, r_init, "\"supportsStepBack\":true") != null);
    try testing.expect(
        std.mem.indexOf(u8, r_init, "\"supportsConditionalBreakpoints\":true") != null,
    );
    try testing.expect(std.mem.indexOf(u8, r_init, "\"event\":\"initialized\"") != null);

    // 2. launch -> stopped at State 1
    const r_launch = try sess.handle_message_batch(
        "{\"seq\":2,\"type\":\"request\",\"command\":\"launch\",\"arguments\":{}}",
    );
    defer gpa.free(r_launch);
    try testing.expect(std.mem.indexOf(u8, r_launch, "\"event\":\"stopped\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_launch, "\"reason\":\"entry\"") != null);

    // 3. next twice -> cursor moves 0 -> 1 -> 2
    const r_n1 = try sess.handle_message_batch(
        "{\"seq\":3,\"type\":\"request\",\"command\":\"next\",\"arguments\":{\"threadId\":1}}",
    );
    defer gpa.free(r_n1);
    const r_n2 = try sess.handle_message_batch(
        "{\"seq\":4,\"type\":\"request\",\"command\":\"next\",\"arguments\":{\"threadId\":1}}",
    );
    defer gpa.free(r_n2);
    try testing.expectEqual(@as(usize, 2), sess.cursor);

    // 4. evaluate live TLA+ expression in State 3 (x = 2, rec.a = 3, Len(seq) = 4)
    const r_ev = try sess.handle_message_batch(
        "{\"seq\":5,\"type\":\"request\",\"command\":\"evaluate\"," ++
            "\"arguments\":{\"expression\":\"x * 10 + rec.a + Len(seq)\"}}",
    );
    defer gpa.free(r_ev);
    try testing.expect(std.mem.indexOf(u8, r_ev, "\"result\":\"27\"") != null);

    // 5. stepBack -> instant time-travel backward to State 2 (x = 1)
    const r_sb = try sess.handle_message_batch(
        "{\"seq\":6,\"type\":\"request\",\"command\":\"stepBack\",\"arguments\":{\"threadId\":1}}",
    );
    defer gpa.free(r_sb);
    try testing.expectEqual(@as(usize, 1), sess.cursor);
    const r_ev_back = try sess.handle_message_batch(
        "{\"seq\":7,\"type\":\"request\",\"command\":\"evaluate\"," ++
            "\"arguments\":{\"expression\":\"x = 1 /\\\\ rec.a = 2\"}}",
    );
    defer gpa.free(r_ev_back);
    try testing.expect(std.mem.indexOf(u8, r_ev_back, "\"result\":\"TRUE\"") != null);

    // 6. scopes + variables + structured expansion of record `rec`
    const r_sc = try sess.handle_message_batch(
        "{\"seq\":8,\"type\":\"request\",\"command\":\"scopes\",\"arguments\":{\"frameId\":2}}",
    );
    defer gpa.free(r_sc);
    try testing.expect(std.mem.indexOf(u8, r_sc, "\"State Variables\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_sc, "\"Changed Variables\"") != null);

    const r_vars = try sess.handle_message_batch(
        "{\"seq\":9,\"type\":\"request\",\"command\":\"variables\"," ++
            "\"arguments\":{\"variablesReference\":1}}",
    );
    defer gpa.free(r_vars);
    try testing.expect(std.mem.indexOf(u8, r_vars, "\"name\":\"rec\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_vars, "\"type\":\"Record\"") != null);

    // Expand `rec` (first compound child handle allocated after the 4 scopes -> ref 5)
    const r_rec = try sess.handle_message_batch(
        "{\"seq\":10,\"type\":\"request\",\"command\":\"variables\"," ++
            "\"arguments\":{\"variablesReference\":5}}",
    );
    defer gpa.free(r_rec);
    try testing.expect(std.mem.indexOf(u8, r_rec, "\"name\":\"a\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_rec, "\"value\":\"2\"") != null);

    // 7. disconnect sets should_exit
    const r_disc = try sess.handle_message_batch(
        "{\"seq\":11,\"type\":\"request\",\"command\":\"disconnect\",\"arguments\":{}}",
    );
    defer gpa.free(r_disc);
    try testing.expect(sess.should_exit);
}

test "dap: explorer mode conditional breakpoint (x > 5), hitCondition, and reverseContinue" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE ExploreSpec ----
        \\EXTENDS Naturals
        \\CONSTANTS MaxVal
        \\VARIABLES x
        \\Init == x = 0
        \\Step == x' = IF x < MaxVal THEN x + 1 ELSE 0
        \\Next == Step
        \\Inv == x <= MaxVal
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANTS MaxVal = 10\nINVARIANT Inv\n";
    var sess = DapSession.init(gpa, testing.io, .{ .use_stdio = true });
    defer sess.deinit();
    try sess.load_buffers(tla, cfg, "ExploreSpec.tla", false);
    try testing.expectEqual(DebugMode.explorer, sess.mode);
    try testing.expectEqual(@as(usize, 1), sess.history.items.len);

    // Set conditional breakpoint `x > 5` with hitCondition `>= 2` -> stops at x = 7!
    const r_bp = try sess.handle_message_batch(
        "{\"seq\":1,\"type\":\"request\",\"command\":\"setBreakpoints\",\"arguments\":{" ++
            "\"source\":{\"path\":\"ExploreSpec.tla\"}," ++
            "\"breakpoints\":[{\"line\":6,\"condition\":\"x > 5\",\"hitCondition\":\">= 2\"}]}}",
    );
    defer gpa.free(r_bp);
    try testing.expect(std.mem.indexOf(u8, r_bp, "\"verified\":true") != null);

    const r_cont = try sess.handle_message_batch(
        "{\"seq\":2,\"type\":\"request\",\"command\":\"continue\",\"arguments\":{\"threadId\":1}}",
    );
    defer gpa.free(r_cont);
    try testing.expect(std.mem.indexOf(u8, r_cont, "\"reason\":\"breakpoint\"") != null);
    try testing.expectEqual(@as(usize, 7), sess.cursor);

    const r_ev = try sess.handle_message_batch(
        "{\"seq\":3,\"type\":\"request\",\"command\":\"evaluate\"," ++
            "\"arguments\":{\"expression\":\"x\"}}",
    );
    defer gpa.free(r_ev);
    try testing.expect(std.mem.indexOf(u8, r_ev, "\"result\":\"7\"") != null);

    // reverseContinue should hit x = 6 (the earlier matching state!)
    const r_rev = try sess.handle_message_batch(
        "{\"seq\":4,\"type\":\"request\",\"command\":\"reverseContinue\"," ++
            "\"arguments\":{\"threadId\":1}}",
    );
    defer gpa.free(r_rev);
    try testing.expect(std.mem.indexOf(u8, r_rev, "\"reason\":\"breakpoint\"") != null);
    try testing.expectEqual(@as(usize, 6), sess.cursor);

    // Inspect Constants scope and :goto / :successors REPL meta-commands
    const r_sc = try sess.handle_message_batch(
        "{\"seq\":5,\"type\":\"request\",\"command\":\"scopes\",\"arguments\":{\"frameId\":7}}",
    );
    defer gpa.free(r_sc);
    try testing.expect(std.mem.indexOf(u8, r_sc, "\"Constants\"") != null);
    const r_consts = try sess.handle_message_batch(
        "{\"seq\":6,\"type\":\"request\",\"command\":\"variables\"," ++
            "\"arguments\":{\"variablesReference\":3}}",
    );
    defer gpa.free(r_consts);
    try testing.expect(std.mem.indexOf(u8, r_consts, "\"name\":\"MaxVal\"") != null);
    try testing.expect(std.mem.indexOf(u8, r_consts, "\"value\":\"10\"") != null);

    const r_succ = try sess.handle_message_batch(
        "{\"seq\":7,\"type\":\"request\",\"command\":\"evaluate\"," ++
            "\"arguments\":{\"expression\":\":successors\"}}",
    );
    defer gpa.free(r_succ);
    try testing.expect(std.mem.indexOf(u8, r_succ, "Step") != null);

    const r_goto = try sess.handle_message_batch(
        "{\"seq\":8,\"type\":\"request\",\"command\":\"evaluate\"," ++
            "\"arguments\":{\"expression\":\":goto 2\"}}",
    );
    defer gpa.free(r_goto);
    try testing.expectEqual(@as(usize, 1), sess.cursor);
}

test "dap: liveness lasso counterexample hydrates loop_to and wraps on step" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE LiveLoop ----
        \\EXTENDS Naturals
        \\VARIABLES x
        \\Init == x = 0
        \\Flip == x' = 1 - x
        \\Next == Flip
        \\Spec == Init /\ [][Next]_x /\ WF_x(Next)
        \\Prop == <>(x = 2)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY Prop\n";
    var sess = DapSession.init(gpa, testing.io, .{ .use_stdio = true });
    defer sess.deinit();
    try sess.load_buffers(tla, cfg, "LiveLoop.tla", false);
    try testing.expectEqual(DebugMode.counterexample, sess.mode);
    try testing.expect(sess.loop_to != null);
    try testing.expect(sess.history.items.len >= 2);

    // Jump to end of lasso and step forward -> wraps to lasso target!
    sess.cursor = sess.history.items.len - 1;
    const r_wrap = try sess.handle_message_batch(
        "{\"seq\":1,\"type\":\"request\",\"command\":\"next\",\"arguments\":{\"threadId\":1}}",
    );
    defer gpa.free(r_wrap);
    try testing.expectEqual(sess.loop_to.?, sess.cursor);
    try testing.expect(std.mem.indexOf(u8, r_wrap, "lasso") != null);
}

test "dap: Content-Length stream transport handles framed request/response cycle" {
    const gpa = testing.allocator;
    const req1 = "{\"seq\":1,\"type\":\"request\",\"command\":\"initialize\",\"arguments\":{}}";
    const req2 = "{\"seq\":2,\"type\":\"request\",\"command\":\"disconnect\",\"arguments\":{}}";
    const wire = try std.fmt.allocPrint(
        gpa,
        "Content-Length: {d}\r\n\r\n{s}Content-Length: {d}\r\n\r\n{s}",
        .{ req1.len, req1, req2.len, req2 },
    );
    defer gpa.free(wire);

    var reader = std.Io.Reader.fixed(wire);
    var out_aw: std.Io.Writer.Allocating = .init(gpa);
    defer out_aw.deinit();

    const code = try run_stream(gpa, testing.io, .{ .use_stdio = true }, &reader, &out_aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    const written = out_aw.written();
    try testing.expect(std.mem.indexOf(u8, written, "Content-Length:") != null);
    try testing.expect(std.mem.indexOf(u8, written, "\"supportsStepBack\":true") != null);
    try testing.expect(std.mem.indexOf(u8, written, "\"command\":\"disconnect\"") != null);
}
