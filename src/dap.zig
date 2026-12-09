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
const builtin = @import("builtin");
const assert = std.debug.assert;
const types = @import("types.zig");
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const module_loader = @import("module_loader.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const pipeline = @import("pipeline.zig");
const trace_viz = @import("trace_viz.zig");
const lsp_text = @import("lsp_text.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const StrId = intern.StrId;
const invalid = intern.invalid_id;

const has_native_io = builtin.cpu.arch != .wasm32 and builtin.os.tag != .freestanding;
const max_dap_bytes: usize = 16 * 1024 * 1024;
const max_history_steps: usize = 65_536;
const max_breakpoints: usize = 256;
const max_var_handles: usize = 32_768;
const max_eval_promoted: usize = 256;
const max_explorer_bfs_states: usize = 4096;
const max_expand_elems: u32 = 256;
const default_dap_port: u16 = 4712;

pub const DebugMode = enum(u8) {
    counterexample,
    explorer,

    pub fn label(self: DebugMode) []const u8 {
        const s: []const u8 = switch (self) {
            .counterexample => "counterexample",
            .explorer => "explorer",
        };
        assert(s.len > 0);
        return s;
    }
};

pub const LaunchOptions = struct {
    spec_path: ?[]const u8 = null,
    cfg_path: ?[]const u8 = null,
    library_dirs: []const []const u8 = &.{},
    explore: bool = false,
    port: u16 = default_dap_port,
    use_stdio: bool = false,
};

const HitOp = enum(u8) {
    none,
    eq,
    ge,
    gt,
    mod,
};

const Breakpoint = struct {
    id: u32,
    source_path: []u8,
    line: u32,
    condition: ?[]u8 = null,
    hit_op: HitOp = .none,
    hit_target: u32 = 0,
    hit_count: u32 = 0,

    fn deinit(self: *Breakpoint, gpa: Allocator) void {
        assert(self.id >= 1);
        assert(self.line >= 1);
        gpa.free(self.source_path);
        if (self.condition) |c| gpa.free(c);
    }

    fn hit_satisfied(self: *const Breakpoint) bool {
        assert(self.id >= 1);
        assert(self.hit_target > 0 or self.hit_op == .none);
        return switch (self.hit_op) {
            .none => true,
            .eq => self.hit_count == self.hit_target,
            .ge => self.hit_count >= self.hit_target,
            .gt => self.hit_count > self.hit_target,
            .mod => self.hit_target > 0 and (self.hit_count % self.hit_target) == 0,
        };
    }
};

const DebugStep = struct {
    vals: []ValueId,
    action_idx: i32,
    action_label: []u8,
    line_start: u32,
    line_end: u32,
    col_start: u32,

    fn deinit(self: *DebugStep, gpa: Allocator) void {
        assert(self.action_label.len > 0);
        assert(self.line_start >= 1);
        gpa.free(self.vals);
        gpa.free(self.action_label);
    }
};

const VarHandle = union(enum) {
    scope_state: usize,
    scope_changed: usize,
    scope_constants: void,
    scope_meta: usize,
    value_ref: ValueId,
};

/// Heap-allocated model bundle so `env`'s internal pointers to `strings`, `store`, and `cfg`
/// never move across session mutations.
const ModelBundle = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    root: ast.ModuleId = invalid,
    env: eval.ModelEnv = undefined,
    env_ready: bool = false,

    fn create(gpa: Allocator) !*ModelBundle {
        assert(@sizeOf(ModelBundle) > 0);
        const b = try gpa.create(ModelBundle);
        errdefer gpa.destroy(b);
        try b.strings.init_in_place(gpa);
        errdefer b.strings.deinit(gpa);
        ast.AstStore.init_in_place(&b.store);
        ast.CfgSpec.init_in_place(&b.cfg);
        b.root = invalid;
        b.env_ready = false;
        assert(!b.env_ready);
        return b;
    }

    fn destroy(self: *ModelBundle, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }
};

const StepStopReason = enum(u8) {
    entry,
    step,
    breakpoint,
    pause,
    exception,

    fn as_str(self: StepStopReason) []const u8 {
        const s: []const u8 = switch (self) {
            .entry => "entry",
            .step => "step",
            .breakpoint => "breakpoint",
            .pause => "pause",
            .exception => "exception",
        };
        assert(s.len > 0);
        return s;
    }
};

const EvalOutcome = struct {
    ok: bool,
    text: []u8,
    type_name: []const u8 = "",
    var_ref: u32 = 0,

    fn deinit(self: *EvalOutcome, gpa: Allocator) void {
        assert(self.text.len <= max_dap_bytes);
        assert(self.var_ref <= max_var_handles);
        gpa.free(self.text);
    }
};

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
        self.breakpoints.deinit(self.gpa);
        self.var_handles.deinit(self.gpa);
        self.history.deinit(self.gpa);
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
        if (self.history.items.len == 0) {
            try self.populate_explorer_init();
        }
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
        const cfg_src = read_file_native(self.gpa, io, cfg_path) catch null;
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
        if (self.history.items.len == 0) {
            try self.populate_explorer_init();
        }
        self.launched = true;
        assert(self.launched);
    }

    fn cache_spec_lines(self: *DapSession) void {
        const b = self.bundle orelse return;
        assert(b.env_ready);
        self.init_line_start = 1;
        self.init_line_end = 1;
        self.next_line_start = 1;
        self.next_line_end = 1;
        if (b.env.init_preds.items.len > 0) {
            const p = b.env.init_preds.items[0];
            const loc = self.resolve_pred_loc(p.name, p.node);
            if (loc.line_start > 0) {
                self.init_line_start = loc.line_start;
                self.init_line_end = @max(loc.line_start, loc.line_end);
            }
        }
        if (b.env.next_root) |nr| {
            const loc = self.resolve_pred_loc(nr.name, nr.node);
            if (loc.line_start > 0) {
                self.next_line_start = loc.line_start;
                self.next_line_end = @max(loc.line_start, loc.line_end);
            }
        }
        assert(self.init_line_end >= self.init_line_start);
    }

    fn resolve_pred_loc(self: *const DapSession, name: StrId, node: ast.NodeId) ast.SrcLoc {
        const b = self.bundle.?;
        assert(b.env_ready);
        if (name != invalid) {
            if (b.env.lookup_sym_with_parent(b.root, name)) |sym| {
                if (sym.kind == .def) {
                    const def = b.env.def_of(sym.id);
                    if (def.loc.line_start > 0) return def.loc;
                }
            }
        }
        if (node != invalid and node < b.store.locs.items.len) {
            const l = b.store.loc_of(node);
            if (l.line_start > 0) return l;
        }
        assert(b.root < b.store.modules.items.len);
        return .{ .line_start = 1, .col_start = 1, .line_end = 1, .col_end = 1 };
    }

    fn populate_from_check_result(self: *DapSession, res: *const types.CheckResult) !void {
        const b = self.bundle orelse return;
        assert(b.env_ready);
        self.check_status = res.status;
        if (res.violated_name) |vn| {
            self.violated_name = try self.gpa.dupe(u8, vn);
        }
        const trace_txt = res.trace_text orelse return;
        if (res.status == .ok or trace_txt.len == 0) return;

        var parsed = try trace_viz.parse_trace(self.gpa, trace_txt, .{
            .status = res.status,
            .violated_name = res.violated_name,
            .loop_to = res.loop_to,
        });
        defer parsed.deinit(self.gpa);
        if (parsed.steps.items.len == 0) return;

        self.mode = .counterexample;
        try self.hydrate_parsed_trace(&parsed);
        if (parsed.loop_to) |lt| {
            if (lt >= 1 and lt <= self.history.items.len) {
                self.loop_to = lt - 1;
            }
        }
        if (parsed.loop_action) |la| {
            self.loop_action = try self.gpa.dupe(u8, la);
        }
        self.stuttering = parsed.stuttering;
        assert(self.cursor == 0);
    }

    fn hydrate_parsed_trace(self: *DapSession, parsed: *const trace_viz.ParsedTrace) !void {
        const b = self.bundle.?;
        assert(b.env_ready);
        assert(parsed.steps.items.len > 0);
        const n = b.env.var_count();

        const step0 = &parsed.steps.items[0];
        const row0 = try self.hydrate_init_step(step0, n);
        errdefer self.gpa.free(row0);
        const lbl0 = try self.gpa.dupe(u8, step0.action_short);
        errdefer self.gpa.free(lbl0);
        try self.history.append(self.gpa, .{
            .vals = row0,
            .action_idx = -1,
            .action_label = lbl0,
            .line_start = self.init_line_start,
            .line_end = self.init_line_end,
            .col_start = 1,
        });

        var i: usize = 1;
        while (i < parsed.steps.items.len and
            self.history.items.len < max_history_steps) : (i += 1)
        {
            const st = &parsed.steps.items[i];
            const prev = &self.history.items[i - 1];
            const hydrated = try self.hydrate_next_step(prev.vals, st, n);
            try self.history.append(self.gpa, hydrated);
        }
    }

    fn hydrate_init_step(
        self: *DapSession,
        step0: *const trace_viz.TraceStep,
        n: u32,
    ) ![]ValueId {
        const b = self.bundle.?;
        assert(b.env_ready);
        assert(step0.state_num >= 1);
        if (n == 0) return try self.gpa.alloc(ValueId, 0);

        var init_rows: std.ArrayList(ValueId) = .empty;
        defer init_rows.deinit(self.gpa);
        b.env.eval_init(&init_rows) catch {};
        defer b.env.reset_scratch();

        if (find_matching_row_idx(self.gpa, &b.env, init_rows.items, step0, null, null)) |idx| {
            return try promote_row(self.gpa, &b.env, init_rows.items[idx * n .. (idx + 1) * n]);
        }
        return try self.hydrate_step_by_eval(step0, n);
    }

    fn hydrate_next_step(
        self: *DapSession,
        prev_vals: []const ValueId,
        st: *const trace_viz.TraceStep,
        n: u32,
    ) !DebugStep {
        const b = self.bundle.?;
        assert(b.env_ready);
        assert(prev_vals.len == n);

        var succ_rows: std.ArrayList(ValueId) = .empty;
        defer succ_rows.deinit(self.gpa);
        var succ_acts: std.ArrayList(u32) = .empty;
        defer succ_acts.deinit(self.gpa);

        var matched_row: ?[]ValueId = null;
        var matched_act: i32 = -1;
        if (n > 0) {
            b.env.eval_next(prev_vals, &succ_rows, &succ_acts) catch {};
            if (find_matching_row_idx(
                self.gpa,
                &b.env,
                succ_rows.items,
                st,
                succ_acts.items,
                st.action_short,
            )) |idx| {
                matched_row = try promote_row(
                    self.gpa,
                    &b.env,
                    succ_rows.items[idx * n .. (idx + 1) * n],
                );
                matched_act = @intCast(succ_acts.items[idx]);
            }
            b.env.reset_scratch();
        }
        const vals = matched_row orelse try self.hydrate_step_by_eval(st, n);
        errdefer self.gpa.free(vals);
        const loc = self.step_loc_from_action(matched_act, st.location);
        const lbl = try self.gpa.dupe(u8, st.action_short);
        errdefer self.gpa.free(lbl);
        return .{
            .vals = vals,
            .action_idx = matched_act,
            .action_label = lbl,
            .line_start = loc.line_start,
            .line_end = @max(loc.line_start, loc.line_end),
            .col_start = @max(@as(u32, 1), loc.col_start),
        };
    }

    fn hydrate_step_by_eval(
        self: *DapSession,
        st: *const trace_viz.TraceStep,
        n: u32,
    ) ![]ValueId {
        const b = self.bundle.?;
        assert(b.env_ready);
        assert(n == b.env.var_count());
        const out = try self.gpa.alloc(ValueId, n);
        errdefer self.gpa.free(out);
        for (b.env.vars.items, 0..) |vname, k| {
            const entry = st.find_var(b.env.name_text(vname));
            if (entry) |e| {
                out[k] = self.eval_promoted_const(e.value) catch value.false_id;
            } else {
                out[k] = value.false_id;
            }
        }
        return out;
    }

    fn eval_promoted_const(self: *DapSession, expr_text: []const u8) !ValueId {
        const b = self.bundle.?;
        assert(b.env_ready);
        assert(expr_text.len > 0);
        const cp = parser.StoreCheckpoint.init(&b.store);
        const old_cache = b.env.node_cache.items.len;
        const wrapped = try std.fmt.allocPrint(
            self.gpa,
            "---- MODULE __DapHydrate ----\n__dap_h == {s}\n====\n",
            .{expr_text},
        );
        defer self.gpa.free(wrapped);
        var pdiag: parser.Diagnostic = .{};
        const mod_id = try parser.parse_module_diagnostic(
            self.gpa,
            &b.strings,
            &b.store,
            wrapped,
            &pdiag,
        );
        defer {
            b.env.reset_scratch();
            b.env.node_cache.shrinkRetainingCapacity(old_cache);
            cp.restore(&b.store);
        }
        try b.env.sync_node_cache();
        const mod = b.store.modules.items[mod_id];
        const defs = ast.AstStore.get_slice(ast.DefId, &b.store.def_ids, mod.defs);
        if (defs.len == 0) return error.EmptyExpr;
        const def = b.env.def_of(defs[0]);
        const v = try b.env.eval_value(.{
            .name = def.name,
            .node = def.body,
            .env = b.env.root_env(),
        }, null, null);
        return try b.env.pool.promote(v);
    }

    fn populate_explorer_init(self: *DapSession) !void {
        const b = self.bundle orelse return;
        assert(b.env_ready);
        self.mode = .explorer;
        const n = b.env.var_count();
        var init_rows: std.ArrayList(ValueId) = .empty;
        defer init_rows.deinit(self.gpa);
        if (n > 0) b.env.eval_init(&init_rows) catch {};
        defer b.env.reset_scratch();

        const row = if (n > 0 and init_rows.items.len >= n)
            try promote_row(self.gpa, &b.env, init_rows.items[0..n])
        else
            try self.gpa.alloc(ValueId, 0);
        errdefer self.gpa.free(row);
        const lbl = try self.gpa.dupe(u8, "Initial predicate");
        errdefer self.gpa.free(lbl);
        try self.history.append(self.gpa, .{
            .vals = row,
            .action_idx = -1,
            .action_label = lbl,
            .line_start = self.init_line_start,
            .line_end = self.init_line_end,
            .col_start = 1,
        });
        assert(self.history.items.len == 1);
    }

    fn step_loc_from_action(
        self: *const DapSession,
        act_idx: i32,
        loc_text: ?[]const u8,
    ) ast.SrcLoc {
        const b = self.bundle.?;
        assert(b.env_ready);
        if (act_idx >= 0 and @as(usize, @intCast(act_idx)) < b.env.actions.items.len) {
            const a = b.env.actions.items[@intCast(act_idx)];
            const loc = self.resolve_pred_loc(a.name, a.node);
            if (loc.line_start > 0) return loc;
        }
        if (loc_text) |lt| {
            if (parse_line_number_from_loc(lt)) |ln| {
                return .{ .line_start = ln, .col_start = 1, .line_end = ln, .col_end = 1 };
            }
        }
        assert(self.next_line_start >= 1);
        return .{
            .line_start = self.next_line_start,
            .col_start = 1,
            .line_end = self.next_line_end,
            .col_end = 1,
        };
    }

    // ==================================================================== DAP Message Dispatch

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
        var msgs: std.ArrayList([]u8) = .empty;
        defer {
            for (msgs.items) |m| self.gpa.free(m);
            msgs.deinit(self.gpa);
        }
        try self.handle_message(raw_input, &msgs);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.append(self.gpa, '[');
        for (msgs.items, 0..) |m, i| {
            if (i > 0) try buf.append(self.gpa, ',');
            try buf.appendSlice(self.gpa, m);
        }
        try buf.append(self.gpa, ']');
        assert(buf.items.len >= 2);
        return buf.toOwnedSlice(self.gpa);
    }

    fn dispatch_command(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        if (std.mem.eql(u8, cmd, "initialize")) {
            try self.on_initialize(req_seq, out_msgs);
        } else if (std.mem.eql(u8, cmd, "launch") or std.mem.eql(u8, cmd, "attach")) {
            try self.on_launch(req_seq, cmd, args, out_msgs);
        } else if (std.mem.eql(u8, cmd, "configurationDone")) {
            self.configured = true;
            try self.push_ok(req_seq, cmd, null, out_msgs);
        } else if (std.mem.eql(u8, cmd, "setBreakpoints")) {
            try self.on_set_breakpoints(req_seq, args, out_msgs);
        } else if (std.mem.eql(u8, cmd, "setExceptionBreakpoints")) {
            try self.push_ok(req_seq, cmd, "{\"breakpoints\":[]}", out_msgs);
        } else if (std.mem.eql(u8, cmd, "threads")) {
            try self.on_threads(req_seq, out_msgs);
        } else if (std.mem.eql(u8, cmd, "stackTrace")) {
            try self.on_stack_trace(req_seq, args, out_msgs);
        } else if (std.mem.eql(u8, cmd, "scopes")) {
            try self.on_scopes(req_seq, args, out_msgs);
        } else if (std.mem.eql(u8, cmd, "variables")) {
            try self.on_variables(req_seq, args, out_msgs);
        } else {
            try self.dispatch_control(req_seq, cmd, args, out_msgs);
        }
    }

    fn dispatch_control(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        if (std.mem.eql(u8, cmd, "next") or
            std.mem.eql(u8, cmd, "stepIn") or
            std.mem.eql(u8, cmd, "stepOut"))
        {
            try self.on_step_forward(req_seq, cmd, out_msgs);
        } else if (std.mem.eql(u8, cmd, "stepBack")) {
            try self.on_step_back(req_seq, out_msgs);
        } else if (std.mem.eql(u8, cmd, "continue")) {
            try self.on_continue(req_seq, out_msgs);
        } else if (std.mem.eql(u8, cmd, "reverseContinue")) {
            try self.on_reverse_continue(req_seq, out_msgs);
        } else if (std.mem.eql(u8, cmd, "pause")) {
            try self.push_ok(req_seq, cmd, null, out_msgs);
            try self.push_stopped(.pause, "Paused by user", out_msgs);
        } else if (std.mem.eql(u8, cmd, "evaluate")) {
            try self.on_evaluate(req_seq, args, out_msgs);
        } else if (std.mem.eql(u8, cmd, "terminate")) {
            self.should_exit = true;
            try self.push_ok(req_seq, cmd, null, out_msgs);
            try self.push_event("terminated", null, out_msgs);
        } else if (std.mem.eql(u8, cmd, "disconnect")) {
            self.should_exit = true;
            try self.push_ok(req_seq, cmd, null, out_msgs);
        } else {
            try self.push_error(req_seq, cmd, "Unsupported DAP command", out_msgs);
        }
    }

    fn on_initialize(self: *DapSession, req_seq: i64, out_msgs: *std.ArrayList([]u8)) !void {
        assert(out_msgs.items.len <= 1024);
        self.initialized = true;
        const caps =
            "{" ++
            "\"supportsConfigurationDoneRequest\":true," ++
            "\"supportsStepBack\":true," ++
            "\"supportsConditionalBreakpoints\":true," ++
            "\"supportsHitConditionalBreakpoints\":true," ++
            "\"supportsEvaluateForHovers\":true," ++
            "\"supportsTerminateRequest\":true," ++
            "\"supportsDelayedStackTraceLoading\":false" ++
            "}";
        try self.push_ok(req_seq, "initialize", caps, out_msgs);
        try self.push_event("initialized", null, out_msgs);
        assert(self.initialized);
    }

    fn on_launch(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        const explore = get_bool(args, "explore") orelse self.defaults.explore;
        const spec_arg = get_str(args, "spec") orelse
            get_str(args, "program") orelse
            get_str(args, "file") orelse
            get_str(args, "specFile") orelse
            self.defaults.spec_path;
        const cfg_arg = get_str(args, "config") orelse
            get_str(args, "cfg") orelse
            get_str(args, "configFile") orelse
            self.defaults.cfg_path;

        if (!self.launched or spec_arg != null) {
            if (get_str(args, "sourceText")) |src_txt| {
                const name = spec_arg orelse "Spec.tla";
                const cfg_txt = get_str(args, "configText");
                self.load_buffers(src_txt, cfg_txt, name, explore) catch |err| {
                    return try self.push_error(req_seq, cmd, @errorName(err), out_msgs);
                };
            } else if (spec_arg) |sp| {
                self.load_file(sp, cfg_arg, explore) catch |err| {
                    return try self.push_error(req_seq, cmd, @errorName(err), out_msgs);
                };
            } else if (!self.launched) {
                return try self.push_error(
                    req_seq,
                    cmd,
                    "No TLA+ specification provided in launch arguments or CLI",
                    out_msgs,
                );
            }
        }
        self.reset_var_handles();
        try self.push_ok(req_seq, cmd, null, out_msgs);
        try self.push_launch_banner(out_msgs);
        try self.push_stopped(.entry, "Stopped at State 1 (Init)", out_msgs);
    }

    fn push_launch_banner(self: *DapSession, out_msgs: *std.ArrayList([]u8)) !void {
        assert(self.launched);
        var txt: std.ArrayList(u8) = .empty;
        defer txt.deinit(self.gpa);
        try txt.print(
            self.gpa,
            "ttla debug [{s} mode]: {d} state(s) loaded",
            .{ self.mode.label(), self.history.items.len },
        );
        if (self.violated_name) |vn| {
            try txt.print(self.gpa, " | violated: {s} ({s})", .{ vn, self.check_status.label() });
        }
        if (self.loop_to) |lt| {
            try txt.print(self.gpa, " | lasso -> State {d}", .{lt + 1});
        }
        try txt.append(self.gpa, '\n');

        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.appendSlice(self.gpa, "{\"category\":\"console\",\"output\":");
        try lsp_text.append_json_string(self.gpa, &body, txt.items);
        try body.append(self.gpa, '}');
        try self.push_event("output", body.items, out_msgs);
        assert(out_msgs.items.len > 0);
    }

    fn on_set_breakpoints(
        self: *DapSession,
        req_seq: i64,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const src_obj = get_field(args, "source");
        const path = get_str(src_obj, "path") orelse
            get_str(src_obj, "name") orelse
            (self.source_path orelse "Spec.tla");

        self.remove_breakpoints_for_source(path);

        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.appendSlice(self.gpa, "{\"breakpoints\":[");

        const bps_val = get_field(args, "breakpoints");
        var emitted: usize = 0;
        if (bps_val) |bv| {
            if (bv == .array) {
                for (bv.array.items) |item| {
                    if (self.breakpoints.items.len >= max_breakpoints) break;
                    const line_i = get_int(item, "line") orelse continue;
                    if (line_i < 1) continue;
                    const line: u32 = @intCast(line_i);
                    const cond = get_str(item, "condition");
                    const hit_str = get_str(item, "hitCondition");
                    const bp = try self.add_breakpoint(path, line, cond, hit_str);
                    if (emitted > 0) try body.append(self.gpa, ',');
                    try body.print(
                        self.gpa,
                        "{{\"id\":{d},\"verified\":true,\"line\":{d}}}",
                        .{ bp.id, bp.line },
                    );
                    emitted += 1;
                }
            }
        }
        try body.appendSlice(self.gpa, "]}");
        try self.push_ok(req_seq, "setBreakpoints", body.items, out_msgs);
        assert(self.breakpoints.items.len <= max_breakpoints);
    }

    fn remove_breakpoints_for_source(self: *DapSession, path: []const u8) void {
        assert(path.len > 0);
        assert(self.breakpoints.items.len <= max_breakpoints);
        var i: usize = 0;
        while (i < self.breakpoints.items.len) {
            if (paths_match(self.breakpoints.items[i].source_path, path)) {
                var removed = self.breakpoints.orderedRemove(i);
                removed.deinit(self.gpa);
            } else {
                i += 1;
            }
        }
    }

    fn add_breakpoint(
        self: *DapSession,
        path: []const u8,
        line: u32,
        cond_opt: ?[]const u8,
        hit_opt: ?[]const u8,
    ) !*const Breakpoint {
        assert(path.len > 0);
        assert(line >= 1);
        const owned_path = try self.gpa.dupe(u8, path);
        errdefer self.gpa.free(owned_path);
        const trimmed_cond = if (cond_opt) |c| std.mem.trim(u8, c, " \t\r\n") else "";
        const owned_cond = if (trimmed_cond.len > 0) try self.gpa.dupe(u8, trimmed_cond) else null;
        errdefer if (owned_cond) |c| self.gpa.free(c);

        const parsed_hit = parse_hit_condition(hit_opt);
        const id = self.next_bp_id;
        self.next_bp_id += 1;
        try self.breakpoints.append(self.gpa, .{
            .id = id,
            .source_path = owned_path,
            .line = line,
            .condition = owned_cond,
            .hit_op = parsed_hit.op,
            .hit_target = parsed_hit.target,
        });
        return &self.breakpoints.items[self.breakpoints.items.len - 1];
    }

    fn on_threads(self: *DapSession, req_seq: i64, out_msgs: *std.ArrayList([]u8)) !void {
        assert(out_msgs.items.len <= 1024);
        const label = if (self.mode == .counterexample)
            "TLA+ Trace Replay"
        else
            "TLA+ State Explorer";
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.print(self.gpa, "{{\"threads\":[{{\"id\":1,\"name\":\"{s}\"}}]}}", .{label});
        try self.push_ok(req_seq, "threads", body.items, out_msgs);
        assert(body.items.len > 0);
    }

    fn on_stack_trace(
        self: *DapSession,
        req_seq: i64,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.appendSlice(self.gpa, "{\"stackFrames\":[");

        if (self.history.items.len == 0) {
            try body.appendSlice(self.gpa, "],\"totalFrames\":0}");
            return try self.push_ok(req_seq, "stackTrace", body.items, out_msgs);
        }
        const total = self.cursor + 1;
        const start_f: usize = @intCast(@max(@as(i64, 0), get_int(args, "startFrame") orelse 0));
        const max_levels: usize = @intCast(@max(@as(i64, 1), get_int(args, "levels") orelse 64));
        const lim = @min(total, start_f + @min(max_levels, 64));

        var emitted: usize = 0;
        var f = start_f;
        while (f < lim) : (f += 1) {
            const step_idx = self.cursor - f;
            if (emitted > 0) try body.append(self.gpa, ',');
            try self.append_stack_frame_json(&body, step_idx);
            emitted += 1;
        }
        try body.print(self.gpa, "],\"totalFrames\":{d}}}", .{total});
        try self.push_ok(req_seq, "stackTrace", body.items, out_msgs);
        assert(self.cursor < self.history.items.len);
    }

    fn append_stack_frame_json(
        self: *const DapSession,
        out: *std.ArrayList(u8),
        step_idx: usize,
    ) !void {
        assert(step_idx < self.history.items.len);
        const st = &self.history.items[step_idx];
        var name_buf: std.ArrayList(u8) = .empty;
        defer name_buf.deinit(self.gpa);
        try name_buf.print(self.gpa, "State {d}: {s}", .{ step_idx + 1, st.action_label });
        if (self.mode == .counterexample and step_idx + 1 == self.history.items.len and
            self.check_status != .ok)
        {
            try name_buf.print(self.gpa, " [{s}]", .{self.check_status.label()});
        }
        if (self.loop_to) |lt| {
            if (lt == step_idx) try name_buf.appendSlice(self.gpa, " [lasso]");
        }

        const src_name = self.source_name orelse "Spec.tla";
        const src_path = self.source_path orelse src_name;
        try out.print(self.gpa, "{{\"id\":{d},\"name\":", .{step_idx + 1});
        try lsp_text.append_json_string(self.gpa, out, name_buf.items);
        try out.appendSlice(self.gpa, ",\"source\":{\"name\":");
        try lsp_text.append_json_string(self.gpa, out, src_name);
        try out.appendSlice(self.gpa, ",\"path\":");
        try lsp_text.append_json_string(self.gpa, out, src_path);
        try out.print(
            self.gpa,
            "}},\"line\":{d},\"column\":{d},\"endLine\":{d}}}",
            .{ st.line_start, st.col_start, st.line_end },
        );
        assert(st.line_end >= st.line_start);
    }

    fn on_scopes(
        self: *DapSession,
        req_seq: i64,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const step_idx = self.step_idx_from_frame(get_int(args, "frameId"));
        const ref_state = try self.alloc_var_handle(.{ .scope_state = step_idx });
        const ref_changed = try self.alloc_var_handle(.{ .scope_changed = step_idx });
        const ref_consts = try self.alloc_var_handle(.{ .scope_constants = {} });
        const ref_meta = try self.alloc_var_handle(.{ .scope_meta = step_idx });

        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.print(
            self.gpa,
            "{{\"scopes\":[" ++
                "{{\"name\":\"State Variables\",\"variablesReference\":{d}," ++
                "\"expensive\":false}}," ++
                "{{\"name\":\"Changed Variables\",\"variablesReference\":{d}," ++
                "\"expensive\":false}}," ++
                "{{\"name\":\"Constants\",\"variablesReference\":{d},\"expensive\":false}}," ++
                "{{\"name\":\"Trace Metadata\",\"variablesReference\":{d},\"expensive\":false}}" ++
                "]}}",
            .{ ref_state, ref_changed, ref_consts, ref_meta },
        );
        try self.push_ok(req_seq, "scopes", body.items, out_msgs);
        assert(ref_meta > 0);
    }

    fn on_variables(
        self: *DapSession,
        req_seq: i64,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const ref_i = get_int(args, "variablesReference") orelse 0;
        const start_i: usize = @intCast(@max(@as(i64, 0), get_int(args, "start") orelse 0));
        const count_i: usize = @intCast(@max(@as(i64, 0), get_int(args, "count") orelse 0));

        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.appendSlice(self.gpa, "{\"variables\":[");

        if (ref_i >= 1 and @as(usize, @intCast(ref_i)) <= self.var_handles.items.len) {
            const handle = self.var_handles.items[@as(usize, @intCast(ref_i)) - 1];
            try self.emit_handle_variables(&body, handle, start_i, count_i);
        }
        try body.appendSlice(self.gpa, "]}");
        try self.push_ok(req_seq, "variables", body.items, out_msgs);
        assert(body.items.len >= 15);
    }

    fn emit_handle_variables(
        self: *DapSession,
        out: *std.ArrayList(u8),
        handle: VarHandle,
        start: usize,
        count: usize,
    ) !void {
        assert(out.items.len > 0);
        assert(self.var_handles.items.len <= max_var_handles);
        switch (handle) {
            .scope_state => |idx| try self.emit_state_vars(out, idx, false),
            .scope_changed => |idx| try self.emit_state_vars(out, idx, true),
            .scope_constants => try self.emit_constant_vars(out),
            .scope_meta => |idx| try self.emit_meta_vars(out, idx),
            .value_ref => |vid| try self.emit_compound_value(out, vid, start, count),
        }
    }

    fn emit_state_vars(
        self: *DapSession,
        out: *std.ArrayList(u8),
        step_idx: usize,
        only_changed: bool,
    ) !void {
        const b = self.bundle orelse return;
        if (step_idx >= self.history.items.len) return;
        assert(b.env_ready);
        const st = &self.history.items[step_idx];
        const prev: ?*const DebugStep = if (step_idx > 0)
            &self.history.items[step_idx - 1]
        else
            null;

        var emitted: usize = 0;
        var fmt_buf: std.ArrayList(u8) = .empty;
        defer fmt_buf.deinit(self.gpa);

        for (b.env.vars.items, 0..) |vname, k| {
            if (k >= st.vals.len) break;
            const cur_v = st.vals[k];
            if (only_changed and prev != null and k < prev.?.vals.len) {
                const pv = prev.?.vals[k];
                const same = cur_v == pv or (b.env.pool.value_eq(cur_v, pv) catch false);
                if (same) continue;
            }
            fmt_buf.clearRetainingCapacity();
            b.env.pool.format_value(cur_v, &fmt_buf) catch try fmt_buf.appendSlice(self.gpa, "?");
            if (only_changed and prev != null and k < prev.?.vals.len) {
                try fmt_buf.appendSlice(self.gpa, "  (was: ");
                b.env.pool.format_value(prev.?.vals[k], &fmt_buf) catch {};
                try fmt_buf.append(self.gpa, ')');
            }
            const child_ref = try self.maybe_value_handle(cur_v);
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                b.env.name_text(vname),
                fmt_buf.items,
                value_type_name(&b.env.pool, cur_v),
                child_ref,
            );
            emitted += 1;
        }
        assert(emitted <= b.env.vars.items.len);
    }

    fn emit_constant_vars(self: *DapSession, out: *std.ArrayList(u8)) !void {
        const b = self.bundle orelse return;
        assert(b.env_ready);
        var fmt_buf: std.ArrayList(u8) = .empty;
        defer fmt_buf.deinit(self.gpa);
        var emitted: usize = 0;
        var it = b.env.const_vals.iterator();
        while (it.next()) |entry| {
            const ov = entry.value_ptr.*;
            if (ov.val == value.none) continue;
            fmt_buf.clearRetainingCapacity();
            b.env.pool.format_value(ov.val, &fmt_buf) catch try fmt_buf.appendSlice(self.gpa, "?");
            const child_ref = try self.maybe_value_handle(ov.val);
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                b.env.name_text(entry.key_ptr.*),
                fmt_buf.items,
                value_type_name(&b.env.pool, ov.val),
                child_ref,
            );
            emitted += 1;
        }
        assert(emitted <= b.env.const_vals.count());
    }

    fn emit_meta_vars(self: *DapSession, out: *std.ArrayList(u8), step_idx: usize) !void {
        assert(out.items.len > 0);
        if (step_idx >= self.history.items.len) return;
        const st = &self.history.items[step_idx];
        var num_buf: [64]u8 = undefined;

        try append_dap_variable_json(self.gpa, out, "mode", self.mode.label(), "String", 0);
        const step_str = std.fmt.bufPrint(&num_buf, "{d}", .{step_idx + 1}) catch "1";
        try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, "step", step_str, "Int", 0);

        const len_str = std.fmt.bufPrint(&num_buf, "{d}", .{self.history.items.len}) catch "1";
        try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, "traceLength", len_str, "Int", 0);

        try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, "action", st.action_label, "String", 0);

        try out.append(self.gpa, ',');
        try append_dap_variable_json(
            self.gpa,
            out,
            "status",
            self.check_status.label(),
            "String",
            0,
        );
        if (self.violated_name) |vn| {
            try out.append(self.gpa, ',');
            try append_dap_variable_json(self.gpa, out, "violated", vn, "String", 0);
        }
        if (self.loop_to) |lt| {
            const lstr = std.fmt.bufPrint(&num_buf, "State {d}", .{lt + 1}) catch "State 1";
            try out.append(self.gpa, ',');
            try append_dap_variable_json(self.gpa, out, "lassoTarget", lstr, "String", 0);
        }
        const succ_n = self.count_successors_at(step_idx);
        const sstr = std.fmt.bufPrint(&num_buf, "{d}", .{succ_n}) catch "0";
        try out.append(self.gpa, ',');
        try append_dap_variable_json(self.gpa, out, "enabledSuccessors", sstr, "Int", 0);
        assert(step_idx < self.history.items.len);
    }

    fn emit_compound_value(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const b = self.bundle orelse return;
        assert(b.env_ready);
        assert(vid != value.none);
        const p = &b.env.pool;
        const t = p.tag(vid);
        switch (t) {
            .record => try self.emit_record_children(out, vid, start, count),
            .fcn => try self.emit_fcn_children(out, vid, start, count),
            .tuple => try self.emit_tuple_children(out, vid, start, count),
            .set_enum => try self.emit_set_children(out, vid, start, count),
            .interval => try self.emit_interval_children(out, vid, start, count),
            else => try self.emit_enumerable_set_children(out, vid, start, count),
        }
    }

    fn emit_record_children(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const p = &self.bundle.?.env.pool;
        assert(p.tag(vid) == .record);
        const n = p.fcn_len(vid);
        const lim = page_limit(n, start, count);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(self.gpa);
        var k: usize = start;
        var emitted: usize = 0;
        while (k < lim) : (k += 1) {
            const key = p.strings.get(p.kid(vid, @intCast(k)));
            const cv = p.fcn_val_at(vid, @intCast(k));
            buf.clearRetainingCapacity();
            p.format_value(cv, &buf) catch try buf.appendSlice(self.gpa, "?");
            const cref = try self.maybe_value_handle(cv);
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                key,
                buf.items,
                value_type_name(p, cv),
                cref,
            );
            emitted += 1;
        }
        assert(emitted <= max_expand_elems);
    }

    fn emit_fcn_children(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const p = &self.bundle.?.env.pool;
        assert(p.tag(vid) == .fcn);
        const n = p.fcn_len(vid);
        const lim = page_limit(n, start, count);
        var kbuf: std.ArrayList(u8) = .empty;
        defer kbuf.deinit(self.gpa);
        var vbuf: std.ArrayList(u8) = .empty;
        defer vbuf.deinit(self.gpa);
        var k: usize = start;
        var emitted: usize = 0;
        while (k < lim) : (k += 1) {
            const dom = p.kid(vid, @intCast(k));
            const cv = p.fcn_val_at(vid, @intCast(k));
            kbuf.clearRetainingCapacity();
            try kbuf.append(self.gpa, '[');
            p.format_value(dom, &kbuf) catch try kbuf.appendSlice(self.gpa, "?");
            try kbuf.append(self.gpa, ']');
            vbuf.clearRetainingCapacity();
            p.format_value(cv, &vbuf) catch try vbuf.appendSlice(self.gpa, "?");
            const cref = try self.maybe_value_handle(cv);
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                kbuf.items,
                vbuf.items,
                value_type_name(p, cv),
                cref,
            );
            emitted += 1;
        }
        assert(emitted <= max_expand_elems);
    }

    fn emit_tuple_children(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const p = &self.bundle.?.env.pool;
        assert(p.tag(vid) == .tuple);
        const n = p.fcn_len(vid);
        const lim = page_limit(n, start, count);
        var vbuf: std.ArrayList(u8) = .empty;
        defer vbuf.deinit(self.gpa);
        var kbuf: [24]u8 = undefined;
        var k: usize = start;
        var emitted: usize = 0;
        while (k < lim) : (k += 1) {
            const cv = p.fcn_val_at(vid, @intCast(k));
            const key = std.fmt.bufPrint(&kbuf, "[{d}]", .{k + 1}) catch "[?]";
            vbuf.clearRetainingCapacity();
            p.format_value(cv, &vbuf) catch try vbuf.appendSlice(self.gpa, "?");
            const cref = try self.maybe_value_handle(cv);
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                key,
                vbuf.items,
                value_type_name(p, cv),
                cref,
            );
            emitted += 1;
        }
        assert(emitted <= max_expand_elems);
    }

    fn emit_set_children(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const p = &self.bundle.?.env.pool;
        assert(p.tag(vid) == .set_enum);
        const kids = p.kids_slice(vid);
        const lim = page_limit(@intCast(kids.len), start, count);
        var vbuf: std.ArrayList(u8) = .empty;
        defer vbuf.deinit(self.gpa);
        var kbuf: [24]u8 = undefined;
        var k: usize = start;
        var emitted: usize = 0;
        while (k < lim) : (k += 1) {
            const cv = kids[k];
            const key = std.fmt.bufPrint(&kbuf, "{{{d}}}", .{k}) catch "{?}";
            vbuf.clearRetainingCapacity();
            p.format_value(cv, &vbuf) catch try vbuf.appendSlice(self.gpa, "?");
            const cref = try self.maybe_value_handle(cv);
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                key,
                vbuf.items,
                value_type_name(p, cv),
                cref,
            );
            emitted += 1;
        }
        assert(emitted <= max_expand_elems);
    }

    fn emit_interval_children(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const p = &self.bundle.?.env.pool;
        assert(p.tag(vid) == .interval);
        const e = p.get(vid);
        const lo = e.i;
        const hi = p.interval_hi(vid);
        const span: i64 = if (hi < lo) 0 else @min(@as(i64, max_expand_elems), hi - lo + 1);
        const total: u32 = @intCast(span);
        const lim = page_limit(total, start, count);
        var kbuf: [24]u8 = undefined;
        var vbuf: [32]u8 = undefined;
        var k: usize = start;
        var emitted: usize = 0;
        while (k < lim) : (k += 1) {
            const key = std.fmt.bufPrint(&kbuf, "{{{d}}}", .{k}) catch "{?}";
            const val = std.fmt.bufPrint(&vbuf, "{d}", .{lo + @as(i64, @intCast(k))}) catch "?";
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(self.gpa, out, key, val, "Int", 0);
            emitted += 1;
        }
        assert(emitted <= max_expand_elems);
    }

    fn emit_enumerable_set_children(
        self: *DapSession,
        out: *std.ArrayList(u8),
        vid: ValueId,
        start: usize,
        count: usize,
    ) !void {
        const b = self.bundle.?;
        const p = &b.env.pool;
        assert(vid != value.none);
        if (!p.is_set(vid) or !p.enumerable(vid)) return;
        const sz = p.finite_size(vid) catch return;
        if (sz == null or sz.? <= 0 or sz.? > max_expand_elems) return;
        const enum_id = p.elems(vid) catch return;
        defer b.env.reset_scratch();
        if (p.tag(enum_id) != .set_enum) return;
        const kids = p.kids_slice(enum_id);
        const lim = page_limit(@intCast(kids.len), start, count);
        var vbuf: std.ArrayList(u8) = .empty;
        defer vbuf.deinit(self.gpa);
        var kbuf: [24]u8 = undefined;
        var k: usize = start;
        var emitted: usize = 0;
        while (k < lim) : (k += 1) {
            const key = std.fmt.bufPrint(&kbuf, "{{{d}}}", .{k}) catch "{?}";
            vbuf.clearRetainingCapacity();
            p.format_value(kids[k], &vbuf) catch try vbuf.appendSlice(self.gpa, "?");
            if (emitted > 0) try out.append(self.gpa, ',');
            try append_dap_variable_json(
                self.gpa,
                out,
                key,
                vbuf.items,
                value_type_name(p, kids[k]),
                0,
            );
            emitted += 1;
        }
        assert(emitted <= max_expand_elems);
    }

    // ==================================================================== Stepping & Time-Travel

    fn on_step_forward(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        try self.push_ok(req_seq, cmd, null, out_msgs);
        if (self.history.items.len == 0) {
            return try self.push_stopped(.step, "No trace loaded", out_msgs);
        }
        if (self.cursor + 1 < self.history.items.len) {
            self.cursor += 1;
            self.reset_var_handles();
            return try self.push_stopped(.step, "Stepped forward", out_msgs);
        }
        if (self.mode == .explorer) {
            const advanced = try self.explore_one_step(null);
            self.reset_var_handles();
            if (advanced) {
                return try self.push_stopped(.step, "Explored next state", out_msgs);
            }
            return try self.push_stopped(.exception, "Deadlock: no enabled successors", out_msgs);
        }
        if (self.loop_to) |lt| {
            self.cursor = lt;
            self.reset_var_handles();
            return try self.push_stopped(.step, "Followed liveness lasso back-edge", out_msgs);
        }
        try self.push_stopped(.step, "At end of counterexample trace", out_msgs);
    }

    fn on_step_back(
        self: *DapSession,
        req_seq: i64,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        try self.push_ok(req_seq, "stepBack", null, out_msgs);
        if (self.cursor > 0) {
            self.cursor -= 1;
            self.reset_var_handles();
            return try self.push_stopped(.step, "Time-traveled backward 1 step", out_msgs);
        }
        assert(self.cursor == 0);
        try self.push_stopped(.entry, "At initial state (State 1)", out_msgs);
    }

    fn on_continue(
        self: *DapSession,
        req_seq: i64,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        try self.push_ok(req_seq, "continue", "{\"allThreadsContinued\":true}", out_msgs);
        if (self.history.items.len == 0) {
            return try self.push_stopped(.step, "No trace loaded", out_msgs);
        }

        // First scan any existing future history steps for breakpoints.
        var idx = self.cursor + 1;
        while (idx < self.history.items.len) : (idx += 1) {
            if (self.check_breakpoints_at_history(idx, true)) {
                self.cursor = idx;
                self.reset_var_handles();
                return try self.push_stopped(.breakpoint, "Hit breakpoint", out_msgs);
            }
        }
        if (self.mode == .counterexample) {
            self.cursor = self.history.items.len - 1;
            self.reset_var_handles();
            const reason: StepStopReason = if (self.check_status != .ok) .exception else .step;
            return try self.push_stopped(reason, "Reached end of counterexample", out_msgs);
        }

        // Explorer mode: if breakpoints exist, BFS to first matching state; else advance 1 step.
        if (self.breakpoints.items.len > 0) {
            if (try self.explore_until_breakpoint()) {
                self.reset_var_handles();
                return try self.push_stopped(
                    .breakpoint,
                    "Hit breakpoint in state space",
                    out_msgs,
                );
            }
            self.reset_var_handles();
            return try self.push_stopped(
                .step,
                "No breakpoint hit within bounded state exploration",
                out_msgs,
            );
        }
        const ok = try self.explore_one_step(null);
        self.reset_var_handles();
        try self.push_stopped(
            if (ok) .step else .exception,
            if (ok) "Advanced explorer state" else "Deadlock: no enabled successors",
            out_msgs,
        );
    }

    fn on_reverse_continue(
        self: *DapSession,
        req_seq: i64,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        try self.push_ok(req_seq, "reverseContinue", null, out_msgs);
        if (self.cursor == 0) {
            return try self.push_stopped(.entry, "At initial state (State 1)", out_msgs);
        }
        var idx = self.cursor;
        while (idx > 0) {
            idx -= 1;
            if (self.check_breakpoints_at_history(idx, false)) {
                self.cursor = idx;
                self.reset_var_handles();
                return try self.push_stopped(.breakpoint, "Hit breakpoint (reverse)", out_msgs);
            }
        }
        self.cursor = 0;
        self.reset_var_handles();
        try self.push_stopped(.entry, "Reverse-continued to State 1 (Init)", out_msgs);
    }

    fn explore_one_step(self: *DapSession, pick_index: ?usize) !bool {
        const b = self.bundle orelse return false;
        assert(b.env_ready);
        assert(self.history.items.len <= max_history_steps);
        if (self.history.items.len == 0 or self.history.items.len >= max_history_steps) {
            return false;
        }
        const n = b.env.var_count();
        if (n == 0) return false;

        var succ_rows: std.ArrayList(ValueId) = .empty;
        defer succ_rows.deinit(self.gpa);
        var succ_acts: std.ArrayList(u32) = .empty;
        defer succ_acts.deinit(self.gpa);

        b.env.eval_next(self.history.items[self.cursor].vals, &succ_rows, &succ_acts) catch {
            b.env.reset_scratch();
            return false;
        };
        defer b.env.reset_scratch();

        const count = succ_acts.items.len;
        if (count == 0) return false;
        const chosen = if (pick_index) |pi|
            (if (pi < count) pi else return false)
        else
            self.choose_explorer_successor(succ_rows.items, count, n);

        // If branching from an earlier cursor position, drop the undone future branch.
        if (self.cursor + 1 < self.history.items.len) {
            while (self.history.items.len > self.cursor + 1) {
                var dropped = self.history.pop().?;
                dropped.deinit(self.gpa);
            }
        }
        const raw_slice = succ_rows.items[chosen * n .. (chosen + 1) * n];
        const vals = try promote_row(self.gpa, &b.env, raw_slice);
        errdefer self.gpa.free(vals);
        const ai: i32 = @intCast(succ_acts.items[chosen]);
        const lbl = try self.format_action_label(ai);
        errdefer self.gpa.free(lbl);
        const loc = self.step_loc_from_action(ai, null);
        try self.history.append(self.gpa, .{
            .vals = vals,
            .action_idx = ai,
            .action_label = lbl,
            .line_start = loc.line_start,
            .line_end = @max(loc.line_start, loc.line_end),
            .col_start = @max(@as(u32, 1), loc.col_start),
        });
        self.cursor = self.history.items.len - 1;
        return true;
    }

    fn choose_explorer_successor(
        self: *DapSession,
        rows: []const ValueId,
        count: usize,
        n: u32,
    ) usize {
        assert(count > 0);
        assert(rows.len == count * n);
        const b = self.bundle.?;
        var first_non_self: ?usize = null;
        var r: usize = 0;
        while (r < count) : (r += 1) {
            const cand = rows[r * n .. (r + 1) * n];
            if (!self.row_in_history(cand)) return r;
            if (first_non_self == null and
                !rows_equal(&b.env.pool, cand, self.history.items[self.cursor].vals))
            {
                first_non_self = r;
            }
        }
        return first_non_self orelse 0;
    }

    fn row_in_history(self: *DapSession, cand: []const ValueId) bool {
        const b = self.bundle.?;
        assert(b.env_ready);
        assert(cand.len == b.env.var_count());
        for (self.history.items) |st| {
            if (rows_equal(&b.env.pool, cand, st.vals)) return true;
        }
        return false;
    }

    const BfsNode = struct {
        vals: []ValueId,
        parent: ?usize,
        action_idx: i32,
    };

    fn explore_until_breakpoint(self: *DapSession) !bool {
        const b = self.bundle orelse return false;
        assert(b.env_ready);
        const n = b.env.var_count();
        if (n == 0 or self.history.items.len == 0) return false;

        var queue: std.ArrayList(BfsNode) = .empty;
        defer {
            for (queue.items) |node| self.gpa.free(node.vals);
            queue.deinit(self.gpa);
        }
        var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer seen.deinit(self.gpa);

        const seed = try self.gpa.dupe(ValueId, self.history.items[self.cursor].vals);
        try queue.append(self.gpa, .{ .vals = seed, .parent = null, .action_idx = -1 });
        try seen.put(self.gpa, hash_row(&b.env.pool, seed), {});

        var head: usize = 0;
        var found: ?usize = null;
        while (head < queue.items.len and queue.items.len < max_explorer_bfs_states) : (head += 1) {
            var succ_rows: std.ArrayList(ValueId) = .empty;
            defer succ_rows.deinit(self.gpa);
            var succ_acts: std.ArrayList(u32) = .empty;
            defer succ_acts.deinit(self.gpa);
            b.env.eval_next(queue.items[head].vals, &succ_rows, &succ_acts) catch {
                b.env.reset_scratch();
                continue;
            };
            const cnt = succ_acts.items.len;
            var r: usize = 0;
            while (r < cnt and queue.items.len < max_explorer_bfs_states) : (r += 1) {
                const raw = succ_rows.items[r * n .. (r + 1) * n];
                const h = hash_row(&b.env.pool, raw);
                if (seen.contains(h)) continue;
                const prom = try promote_row(self.gpa, &b.env, raw);
                errdefer self.gpa.free(prom);
                const ai: i32 = @intCast(succ_acts.items[r]);
                try seen.put(self.gpa, h, {});
                try queue.append(self.gpa, .{ .vals = prom, .parent = head, .action_idx = ai });
                if (self.check_breakpoints_for_state(ai, prom, null, true)) {
                    found = queue.items.len - 1;
                    break;
                }
            }
            b.env.reset_scratch();
            if (found != null) break;
        }
        const hit_idx = found orelse return false;
        try self.append_bfs_path(queue.items, hit_idx);
        return true;
    }

    fn append_bfs_path(self: *DapSession, nodes: []const BfsNode, target: usize) !void {
        assert(target > 0 and target < nodes.len);
        var rev_path: std.ArrayList(usize) = .empty;
        defer rev_path.deinit(self.gpa);
        var cur: ?usize = target;
        var guard: usize = 0;
        while (cur) |idx| : (guard += 1) {
            assert(guard <= nodes.len);
            if (idx == 0) break;
            try rev_path.append(self.gpa, idx);
            cur = nodes[idx].parent;
        }
        while (self.history.items.len > self.cursor + 1) {
            var dropped = self.history.pop().?;
            dropped.deinit(self.gpa);
        }
        var k = rev_path.items.len;
        while (k > 0 and self.history.items.len < max_history_steps) {
            k -= 1;
            const node = nodes[rev_path.items[k]];
            const vals = try self.gpa.dupe(ValueId, node.vals);
            errdefer self.gpa.free(vals);
            const lbl = try self.format_action_label(node.action_idx);
            errdefer self.gpa.free(lbl);
            const loc = self.step_loc_from_action(node.action_idx, null);
            try self.history.append(self.gpa, .{
                .vals = vals,
                .action_idx = node.action_idx,
                .action_label = lbl,
                .line_start = loc.line_start,
                .line_end = @max(loc.line_start, loc.line_end),
                .col_start = @max(@as(u32, 1), loc.col_start),
            });
        }
        self.cursor = self.history.items.len - 1;
    }

    // ==================================================================== Breakpoint Evaluation

    fn check_breakpoints_at_history(
        self: *DapSession,
        step_idx: usize,
        count_hits: bool,
    ) bool {
        assert(step_idx < self.history.items.len);
        assert(self.breakpoints.items.len <= max_breakpoints);
        const st = &self.history.items[step_idx];
        const nxt: ?[]const ValueId = if (step_idx + 1 < self.history.items.len)
            self.history.items[step_idx + 1].vals
        else if (self.loop_to) |lt|
            self.history.items[lt].vals
        else
            null;
        return self.check_breakpoints_for_state(st.action_idx, st.vals, nxt, count_hits);
    }

    fn check_breakpoints_for_state(
        self: *DapSession,
        act_idx: i32,
        cur_vals: []const ValueId,
        nxt_vals: ?[]const ValueId,
        count_hits: bool,
    ) bool {
        assert(self.breakpoints.items.len <= max_breakpoints);
        const loc = self.step_loc_from_action(act_idx, null);
        const src = self.source_path orelse "Spec.tla";
        for (self.breakpoints.items) |*bp| {
            if (!paths_match(bp.source_path, src)) continue;
            if (!self.bp_line_matches(bp, act_idx, loc)) continue;
            if (bp.condition) |cond| {
                if (!self.eval_bool_condition(cond, cur_vals, nxt_vals)) continue;
            }
            if (count_hits) {
                bp.hit_count += 1;
                if (!bp.hit_satisfied()) continue;
            }
            return true;
        }
        assert(loc.line_start >= 1);
        return false;
    }

    fn bp_line_matches(
        self: *const DapSession,
        bp: *const Breakpoint,
        act_idx: i32,
        step_loc: ast.SrcLoc,
    ) bool {
        assert(bp.line >= 1);
        assert(step_loc.line_start >= 1);
        const ls = step_loc.line_start;
        const le = @max(step_loc.line_start, step_loc.line_end);
        if (bp.line >= ls and bp.line <= le) return true;
        if (act_idx >= 0 and bp.line >= self.next_line_start and bp.line <= self.next_line_end) {
            return true;
        }
        // Conditional breakpoints attached to non-action lines (e.g. Inv/VARIABLES) apply broadly.
        if (bp.condition != null and !self.line_inside_other_action(bp.line, act_idx)) {
            return true;
        }
        return false;
    }

    fn line_inside_other_action(self: *const DapSession, line: u32, cur_act: i32) bool {
        const b = self.bundle orelse return false;
        assert(b.env_ready);
        assert(line >= 1);
        for (b.env.actions.items, 0..) |a, ai| {
            if (@as(i32, @intCast(ai)) == cur_act) continue;
            const loc = self.resolve_pred_loc(a.name, a.node);
            if (loc.line_start > 0 and line >= loc.line_start and
                line <= @max(loc.line_start, loc.line_end))
            {
                return true;
            }
        }
        return false;
    }

    fn eval_bool_condition(
        self: *DapSession,
        cond_text: []const u8,
        cur_vals: []const ValueId,
        nxt_vals: ?[]const ValueId,
    ) bool {
        const b = self.bundle orelse return false;
        assert(b.env_ready);
        assert(cond_text.len > 0);
        const cp = parser.StoreCheckpoint.init(&b.store);
        const old_cache = b.env.node_cache.items.len;
        const wrapped = std.fmt.allocPrint(
            self.gpa,
            "---- MODULE __DapCond ----\n__dap_c == {s}\n====\n",
            .{cond_text},
        ) catch return false;
        defer self.gpa.free(wrapped);
        var pdiag: parser.Diagnostic = .{};
        const mod_id = parser.parse_module_diagnostic(
            self.gpa,
            &b.strings,
            &b.store,
            wrapped,
            &pdiag,
        ) catch {
            cp.restore(&b.store);
            return false;
        };
        defer {
            b.env.reset_scratch();
            b.env.node_cache.shrinkRetainingCapacity(old_cache);
            cp.restore(&b.store);
        }
        b.env.sync_node_cache() catch return false;
        const mod = b.store.modules.items[mod_id];
        const defs = ast.AstStore.get_slice(ast.DefId, &b.store.def_ids, mod.defs);
        if (defs.len == 0) return false;
        const def = b.env.def_of(defs[0]);
        const v = b.env.eval_value(.{
            .name = def.name,
            .node = def.body,
            .env = b.env.root_env(),
        }, cur_vals, nxt_vals) catch return false;
        return b.env.pool.tag(v) == .bool_v and b.env.pool.bool_of(v);
    }

    // ==================================================================== Live TLA+ Evaluate

    fn on_evaluate(
        self: *DapSession,
        req_seq: i64,
        args: ?std.json.Value,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(out_msgs.items.len <= 1024);
        const raw_expr = get_str(args, "expression") orelse {
            return try self.push_error(req_seq, "evaluate", "Missing expression", out_msgs);
        };
        const expr = std.mem.trim(u8, raw_expr, " \t\r\n");
        if (expr.len == 0) {
            return try self.push_error(req_seq, "evaluate", "Empty expression", out_msgs);
        }
        if (expr[0] == ':') {
            return try self.handle_meta_repl_command(req_seq, expr, out_msgs);
        }
        const step_idx = self.step_idx_from_frame(get_int(args, "frameId"));
        var outcome = try self.evaluate_tla_expression(expr, step_idx);
        defer outcome.deinit(self.gpa);
        if (!outcome.ok) {
            return try self.push_error(req_seq, "evaluate", outcome.text, out_msgs);
        }
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.appendSlice(self.gpa, "{\"result\":");
        try lsp_text.append_json_string(self.gpa, &body, outcome.text);
        try body.appendSlice(self.gpa, ",\"type\":");
        try lsp_text.append_json_string(self.gpa, &body, outcome.type_name);
        try body.print(self.gpa, ",\"variablesReference\":{d}}}", .{outcome.var_ref});
        try self.push_ok(req_seq, "evaluate", body.items, out_msgs);
        assert(body.items.len > 0);
    }

    fn handle_meta_repl_command(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0 and cmd[0] == ':');
        assert(out_msgs.items.len <= 1024);
        var reply: std.ArrayList(u8) = .empty;
        defer reply.deinit(self.gpa);
        var moved = false;

        if (std.mem.eql(u8, cmd, ":help")) {
            try reply.appendSlice(
                self.gpa,
                "Commands: :goto N, :successors, :pick K (0-based), or any TLA+ expression",
            );
        } else if (std.mem.startsWith(u8, cmd, ":goto ")) {
            const num = std.fmt.parseUnsigned(usize, std.mem.trim(u8, cmd[6..], " "), 10) catch 0;
            if (num == 0 or num > self.history.items.len) {
                return self.push_error(req_seq, "evaluate", "State index out of range", out_msgs);
            }
            self.cursor = num - 1;
            self.reset_var_handles();
            moved = true;
            try reply.print(self.gpa, "Jumped to State {d}", .{num});
        } else if (std.mem.eql(u8, cmd, ":successors")) {
            try self.format_successors_summary(&reply, self.cursor);
        } else if (std.mem.startsWith(u8, cmd, ":pick ")) {
            const k = std.fmt.parseUnsigned(usize, std.mem.trim(u8, cmd[6..], " "), 10) catch
                return self.push_error(req_seq, "evaluate", "Invalid successor index", out_msgs);
            if (!(try self.explore_one_step(k))) {
                return self.push_error(
                    req_seq,
                    "evaluate",
                    "Successor index out of range",
                    out_msgs,
                );
            }
            self.reset_var_handles();
            moved = true;
            try reply.print(self.gpa, "Stepped to successor {d} (State {d})", .{
                k, self.cursor + 1,
            });
        } else {
            return self.push_error(req_seq, "evaluate", "Unknown :command (try :help)", out_msgs);
        }
        var body: std.ArrayList(u8) = .empty;
        defer body.deinit(self.gpa);
        try body.appendSlice(self.gpa, "{\"result\":");
        try lsp_text.append_json_string(self.gpa, &body, reply.items);
        try body.appendSlice(self.gpa, ",\"variablesReference\":0}");
        try self.push_ok(req_seq, "evaluate", body.items, out_msgs);
        if (moved) try self.push_stopped(.step, reply.items, out_msgs);
    }

    fn evaluate_tla_expression(
        self: *DapSession,
        expr_text: []const u8,
        step_idx: usize,
    ) !EvalOutcome {
        const b = self.bundle orelse return .{
            .ok = false,
            .text = try self.gpa.dupe(u8, "No model loaded"),
        };
        assert(b.env_ready);
        assert(expr_text.len > 0);
        if (step_idx >= self.history.items.len) {
            return .{ .ok = false, .text = try self.gpa.dupe(u8, "No active state") };
        }
        self.eval_seq += 1;
        const cp = parser.StoreCheckpoint.init(&b.store);
        const old_cache = b.env.node_cache.items.len;
        const wrapped = try std.fmt.allocPrint(
            self.gpa,
            "---- MODULE __DapEval_{d} ----\n__dap_e == {s}\n====\n",
            .{ self.eval_seq, expr_text },
        );
        defer self.gpa.free(wrapped);
        var pdiag: parser.Diagnostic = .{};
        const mod_id = parser.parse_module_diagnostic(
            self.gpa,
            &b.strings,
            &b.store,
            wrapped,
            &pdiag,
        ) catch |err| {
            cp.restore(&b.store);
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "Parse error: {s} (col {d})",
                .{ @errorName(err), pdiag.column },
            );
            return .{ .ok = false, .text = msg };
        };
        defer {
            b.env.reset_scratch();
            b.env.node_cache.shrinkRetainingCapacity(old_cache);
            cp.restore(&b.store);
        }
        try b.env.sync_node_cache();
        return try self.eval_parsed_module_def(b, mod_id, step_idx);
    }

    fn eval_parsed_module_def(
        self: *DapSession,
        b: *ModelBundle,
        mod_id: ast.ModuleId,
        step_idx: usize,
    ) !EvalOutcome {
        assert(b.env_ready);
        assert(step_idx < self.history.items.len);
        const mod = b.store.modules.items[mod_id];
        const defs = ast.AstStore.get_slice(ast.DefId, &b.store.def_ids, mod.defs);
        if (defs.len == 0) {
            return .{ .ok = false, .text = try self.gpa.dupe(u8, "Could not parse expression") };
        }
        const def = b.env.def_of(defs[0]);
        const cur_vals = self.history.items[step_idx].vals;
        const nxt_vals: ?[]const ValueId = if (step_idx + 1 < self.history.items.len)
            self.history.items[step_idx + 1].vals
        else if (self.loop_to) |lt|
            self.history.items[lt].vals
        else
            null;
        const val = b.env.eval_value(.{
            .name = def.name,
            .node = def.body,
            .env = b.env.root_env(),
        }, cur_vals, nxt_vals) catch {
            const err_txt = b.env.error_text();
            const msg = if (err_txt.len > 0)
                try self.gpa.dupe(u8, err_txt)
            else
                try self.gpa.dupe(u8, "Evaluation failed");
            return .{ .ok = false, .text = msg };
        };
        return try self.format_eval_outcome(b, val);
    }

    fn format_eval_outcome(self: *DapSession, b: *ModelBundle, val: ValueId) !EvalOutcome {
        assert(b.env_ready);
        assert(val != value.none);
        var fmt_buf: std.ArrayList(u8) = .empty;
        errdefer fmt_buf.deinit(self.gpa);
        b.env.pool.format_value(val, &fmt_buf) catch try fmt_buf.appendSlice(self.gpa, "?");
        const tname = value_type_name(&b.env.pool, val);
        var vref: u32 = 0;
        const can_promote = self.eval_promoted_count < max_eval_promoted;
        if (can_promote and is_expandable_value(&b.env.pool, val)) {
            if (b.env.pool.promote(val)) |pv| {
                self.eval_promoted_count += 1;
                vref = try self.alloc_var_handle(.{ .value_ref = pv });
            } else |_| {}
        }
        return .{
            .ok = true,
            .text = try fmt_buf.toOwnedSlice(self.gpa),
            .type_name = tname,
            .var_ref = vref,
        };
    }

    // ==================================================================== Helpers

    fn count_successors_at(self: *DapSession, step_idx: usize) usize {
        const b = self.bundle orelse return 0;
        assert(b.env_ready);
        if (step_idx >= self.history.items.len or b.env.var_count() == 0) return 0;
        var rows: std.ArrayList(ValueId) = .empty;
        defer rows.deinit(self.gpa);
        var acts: std.ArrayList(u32) = .empty;
        defer acts.deinit(self.gpa);
        b.env.eval_next(self.history.items[step_idx].vals, &rows, &acts) catch {
            b.env.reset_scratch();
            return 0;
        };
        defer b.env.reset_scratch();
        return acts.items.len;
    }

    fn format_successors_summary(
        self: *DapSession,
        out: *std.ArrayList(u8),
        step_idx: usize,
    ) !void {
        const b = self.bundle orelse return;
        assert(b.env_ready);
        if (step_idx >= self.history.items.len or b.env.var_count() == 0) {
            try out.appendSlice(self.gpa, "0 successors");
            return;
        }
        const n = b.env.var_count();
        var rows: std.ArrayList(ValueId) = .empty;
        defer rows.deinit(self.gpa);
        var acts: std.ArrayList(u32) = .empty;
        defer acts.deinit(self.gpa);
        b.env.eval_next(self.history.items[step_idx].vals, &rows, &acts) catch {
            b.env.reset_scratch();
            try out.appendSlice(self.gpa, "Error evaluating Next");
            return;
        };
        defer b.env.reset_scratch();
        if (acts.items.len == 0) {
            try out.appendSlice(self.gpa, "0 successors (deadlock)");
            return;
        }
        const lim = @min(acts.items.len, 16);
        for (acts.items[0..lim], 0..) |ai, idx| {
            if (idx > 0) try out.appendSlice(self.gpa, "; ");
            const a = b.env.actions.items[ai];
            try out.print(self.gpa, "[{d}] {s}{s}(", .{
                idx, b.env.name_text(a.name), b.env.action_params(a),
            });
            for (b.env.vars.items, 0..) |vn, k| {
                if (k > 0) try out.appendSlice(self.gpa, ", ");
                try out.print(self.gpa, "{s}=", .{b.env.name_text(vn)});
                b.env.pool.format_value(rows.items[idx * n + k], out) catch {};
            }
            try out.append(self.gpa, ')');
        }
        if (acts.items.len > lim) {
            try out.print(self.gpa, " (+{d} more)", .{acts.items.len - lim});
        }
    }

    fn format_action_label(self: *const DapSession, act_idx: i32) ![]u8 {
        const b = self.bundle.?;
        assert(b.env_ready);
        if (act_idx < 0 or @as(usize, @intCast(act_idx)) >= b.env.actions.items.len) {
            return try self.gpa.dupe(u8, "Next");
        }
        const a = b.env.actions.items[@intCast(act_idx)];
        const out = try std.fmt.allocPrint(
            self.gpa,
            "{s}{s}",
            .{ b.env.name_text(a.name), b.env.action_params(a) },
        );
        assert(out.len > 0);
        return out;
    }

    fn step_idx_from_frame(self: *const DapSession, frame_id: ?i64) usize {
        assert(self.history.items.len <= max_history_steps);
        if (self.history.items.len == 0) return 0;
        if (frame_id) |fid| {
            if (fid >= 1 and @as(usize, @intCast(fid)) <= self.history.items.len) {
                return @intCast(fid - 1);
            }
        }
        assert(self.cursor < self.history.items.len);
        return self.cursor;
    }

    fn reset_var_handles(self: *DapSession) void {
        assert(self.var_handles.items.len <= max_var_handles);
        self.var_handles.clearRetainingCapacity();
        assert(self.var_handles.items.len == 0);
    }

    fn alloc_var_handle(self: *DapSession, h: VarHandle) !u32 {
        assert(self.var_handles.items.len <= max_var_handles);
        if (self.var_handles.items.len >= max_var_handles) return 0;
        try self.var_handles.append(self.gpa, h);
        const ref: u32 = @intCast(self.var_handles.items.len);
        assert(ref >= 1);
        return ref;
    }

    fn maybe_value_handle(self: *DapSession, vid: ValueId) !u32 {
        const b = self.bundle orelse return 0;
        assert(b.env_ready);
        assert(vid != value.none);
        if (!is_expandable_value(&b.env.pool, vid)) return 0;
        return try self.alloc_var_handle(.{ .value_ref = vid });
    }

    // ==================================================================== Wire Builders

    fn next_seq(self: *DapSession) u32 {
        assert(self.seq_out >= 1);
        const s = self.seq_out;
        self.seq_out +%= 1;
        if (self.seq_out == 0) self.seq_out = 1;
        assert(s >= 1);
        return s;
    }

    fn push_ok(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        body_json: ?[]const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.print(
            self.gpa,
            "{{\"seq\":{d},\"type\":\"response\",\"request_seq\":{d}," ++
                "\"success\":true,\"command\":",
            .{ self.next_seq(), req_seq },
        );
        try lsp_text.append_json_string(self.gpa, &buf, cmd);
        if (body_json) |b| {
            try buf.appendSlice(self.gpa, ",\"body\":");
            try buf.appendSlice(self.gpa, b);
        }
        try buf.append(self.gpa, '}');
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn push_error(
        self: *DapSession,
        req_seq: i64,
        cmd: []const u8,
        message: []const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(cmd.len > 0);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.print(
            self.gpa,
            "{{\"seq\":{d},\"type\":\"response\",\"request_seq\":{d}," ++
                "\"success\":false,\"command\":",
            .{ self.next_seq(), req_seq },
        );
        try lsp_text.append_json_string(self.gpa, &buf, cmd);
        try buf.appendSlice(self.gpa, ",\"message\":");
        try lsp_text.append_json_string(self.gpa, &buf, message);
        try buf.append(self.gpa, '}');
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn push_event(
        self: *DapSession,
        event_name: []const u8,
        body_json: ?[]const u8,
        out_msgs: *std.ArrayList([]u8),
    ) !void {
        assert(event_name.len > 0);
        assert(out_msgs.items.len <= 1024);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(self.gpa);
        try buf.print(self.gpa, "{{\"seq\":{d},\"type\":\"event\",\"event\":", .{self.next_seq()});
        try lsp_text.append_json_string(self.gpa, &buf, event_name);
        if (body_json) |b| {
            try buf.appendSlice(self.gpa, ",\"body\":");
            try buf.appendSlice(self.gpa, b);
        }
        try buf.append(self.gpa, '}');
        try out_msgs.append(self.gpa, try buf.toOwnedSlice(self.gpa));
    }

    fn push_stopped(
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
    var out_msgs: std.ArrayList([]u8) = .empty;
    defer out_msgs.deinit(gpa);
    assert(!session.should_exit);
    assert(session.seq_out == 1);

    while (!session.should_exit) {
        const payload = read_framed_message(gpa, reader) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        defer gpa.free(payload);
        out_msgs.clearRetainingCapacity();
        try session.handle_message(payload, &out_msgs);
        defer {
            for (out_msgs.items) |m| gpa.free(m);
            out_msgs.clearRetainingCapacity();
        }
        for (out_msgs.items) |msg| {
            try writer.print("Content-Length: {d}\r\n\r\n", .{msg.len});
            try writer.writeAll(msg);
        }
        try writer.flush();
    }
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

fn read_framed_message(gpa: Allocator, reader: *std.Io.Reader) ![]u8 {
    var content_len: ?usize = null;
    var header_line: std.ArrayList(u8) = .empty;
    defer header_line.deinit(gpa);
    var headers_seen: u32 = 0;
    while (headers_seen < 64) : (headers_seen += 1) {
        header_line.clearRetainingCapacity();
        var saw_nl = false;
        while (header_line.items.len < 4096) {
            const b = try reader.takeByte();
            if (b == '\n') {
                saw_nl = true;
                break;
            }
            if (b != '\r') try header_line.append(gpa, b);
        }
        if (!saw_nl) return error.InvalidHeader;
        if (header_line.items.len == 0) break;
        if (std.ascii.startsWithIgnoreCase(header_line.items, "Content-Length:")) {
            const raw = std.mem.trim(u8, header_line.items["Content-Length:".len..], " \t");
            content_len = std.fmt.parseUnsigned(usize, raw, 10) catch return error.InvalidHeader;
        }
    }
    const len = content_len orelse return error.MissingContentLength;
    assert(headers_seen <= 64);
    if (len == 0 or len > max_dap_bytes) return error.MessageTooLarge;
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    try reader.readSliceAll(buf);
    assert(buf.len == len);
    return buf;
}

// ==================================================================== Value & Utility Helpers

fn append_dap_variable_json(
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

fn value_type_name(p: *const value.ValuePool, vid: ValueId) []const u8 {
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

fn is_expandable_value(p: *const value.ValuePool, vid: ValueId) bool {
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

fn page_limit(total: u32, start: usize, count: usize) usize {
    const cap = @min(@as(usize, total), @as(usize, max_expand_elems));
    if (start >= cap) return start;
    const lim = if (count == 0) cap else @min(cap, start + count);
    assert(lim >= start);
    assert(lim <= max_expand_elems);
    return lim;
}

fn promote_row(gpa: Allocator, env: *eval.ModelEnv, raw: []const ValueId) ![]ValueId {
    assert(raw.len == env.var_count());
    assert(raw.len > 0);
    const out = try gpa.alloc(ValueId, raw.len);
    errdefer gpa.free(out);
    for (raw, 0..) |v, k| out[k] = try env.pool.promote(v);
    return out;
}

fn rows_equal(p: *value.ValuePool, a: []const ValueId, b: []const ValueId) bool {
    assert(a.len == b.len);
    assert(a.len <= 4096);
    for (a, b) |av, bv| {
        if (av == bv) continue;
        if (!(p.value_eq(av, bv) catch false)) return false;
    }
    return true;
}

fn hash_row(p: *value.ValuePool, row: []const ValueId) u64 {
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

fn find_matching_row_idx(
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
    step: *const trace_viz.TraceStep,
    acts_opt: ?[]const u32,
    want_action: ?[]const u8,
) ?usize {
    const n = env.var_count();
    assert(n > 0);
    assert(rows.len % n == 0);
    const count = rows.len / n;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    var first_match: ?usize = null;
    var r: usize = 0;
    while (r < count) : (r += 1) {
        var all_ok = true;
        for (env.vars.items, 0..) |vname, k| {
            const want = step.find_var(env.name_text(vname)) orelse continue;
            buf.clearRetainingCapacity();
            env.pool.format_value(rows[r * n + k], &buf) catch {
                all_ok = false;
                break;
            };
            if (!std.mem.eql(u8, buf.items, want.value)) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) continue;
        if (first_match == null) first_match = r;
        if (acts_opt != null and want_action != null) {
            const a = env.actions.items[acts_opt.?[r]];
            if (std.mem.startsWith(u8, want_action.?, env.name_text(a.name))) return r;
        } else {
            return r;
        }
    }
    return first_match;
}

const ParsedHit = struct { op: HitOp = .none, target: u32 = 0 };

fn parse_hit_condition(raw_opt: ?[]const u8) ParsedHit {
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

fn parse_line_number_from_loc(loc: []const u8) ?u32 {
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

fn paths_match(a: []const u8, b: []const u8) bool {
    assert(a.len > 0);
    assert(b.len > 0);
    if (std.mem.eql(u8, a, b)) return true;
    return std.mem.eql(u8, std.fs.path.basename(a), std.fs.path.basename(b));
}

fn resolve_cfg_path_owned(gpa: Allocator, spec_path: []const u8, cfg_opt: ?[]const u8) ![]u8 {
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

fn read_file_native(gpa: Allocator, io: std.Io, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(has_native_io);
    const dir_path = std.fs.path.dirname(path) orelse ".";
    const base = std.fs.path.basename(path);
    var dir = if (std.fs.path.isAbsolute(dir_path))
        try std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    return dir.readFileAlloc(io, base, gpa, .limited(4 * 1024 * 1024));
}

fn strip_content_length(raw: []const u8) []const u8 {
    assert(raw.len <= max_dap_bytes);
    const trimmed = std.mem.trimStart(u8, raw, " \t\r\n");
    if (!std.ascii.startsWithIgnoreCase(trimmed, "Content-Length:")) return trimmed;
    const sep = std.mem.indexOf(u8, trimmed, "\r\n\r\n") orelse
        (std.mem.indexOf(u8, trimmed, "\n\n") orelse return trimmed);
    const off: usize = if (trimmed[sep] == '\r') sep + 4 else sep + 2;
    assert(off <= trimmed.len);
    return trimmed[off..];
}

fn get_field(val: ?std.json.Value, key: []const u8) ?std.json.Value {
    assert(key.len > 0);
    assert(key.len <= 64);
    const v = val orelse return null;
    if (v != .object) return null;
    return v.object.get(key);
}

fn get_str(val: ?std.json.Value, key: []const u8) ?[]const u8 {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .string) f.string else null;
}

fn get_int(val: ?std.json.Value, key: []const u8) ?i64 {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .integer) f.integer else null;
}

fn get_bool(val: ?std.json.Value, key: []const u8) ?bool {
    assert(key.len > 0);
    assert(key.len <= 64);
    const f = get_field(val, key) orelse return null;
    return if (f == .bool) f.bool else null;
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
