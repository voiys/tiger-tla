//! Trace state/action formatting helpers and `TestModel` fixture for `simulate.zig`.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const parser = @import("parser.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const invalid = intern.invalid_id;
const Error = error{OutOfMemory};

/// The action of a trace state that repeats the previous one (`write_state`).
pub const stutter_act: i32 = -2;

/// `<Initial predicate>` (act -1), `<Stuttering>` (`stutter_act`) or `<Action(params) location>`.
pub fn write_label(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    act: i32,
) Error!void {
    assert(act >= stutter_act);
    assert(act < 0 or @as(usize, @intCast(act)) < env.actions.items.len);
    if (act == stutter_act) return out.appendSlice(gpa, "<Stuttering>");
    if (act < 0) return out.appendSlice(gpa, "<Initial predicate>");
    const a = env.actions.items[@intCast(act)];
    try out.print(gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
    env.loc_text(a.node, out) catch return error.OutOfMemory;
    try out.append(gpa, '>');
}

/// `/\ x = 1` lines (one variable: `x = 1`), optionally filtering to variables changed vs `prev`.
pub fn write_vars(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    r: []const ValueId,
    prev: ?[]const ValueId,
) Error!void {
    assert(r.len == env.var_count());
    const before = out.items.len;
    var count: usize = r.len;
    if (prev) |pr| {
        assert(pr.len == r.len);
        count = 0;
        for (r, pr) |rv, pv| {
            if (!(try vals_same(env, rv, pv))) count += 1;
        }
        if (count == 0) {
            try out.appendSlice(gpa, "(unchanged)\n");
            return;
        }
    }
    for (env.vars.items, 0..) |v, k| {
        if (prev) |pr| {
            if (try vals_same(env, r[k], pr[k])) continue;
        }
        if (count > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(v)});
        env.pool.format_value(r[k], out) catch return error.OutOfMemory;
        try out.append(gpa, '\n');
    }
    assert(out.items.len >= before + count);
}

fn vals_same(env: *ModelEnv, a: ValueId, b: ValueId) Error!bool {
    assert(a != value.none);
    assert(b != value.none);
    if (a == b) return true;
    const eq = env.pool.value_eq(a, b) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => false,
    };
    assert(env.pool.consistent());
    return eq;
}

/// One trace state in the layout of `general_bfs` (`State N: <label>` then the variables, or
/// the fields of the ALIAS record).
pub fn write_state(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    r: []const ValueId,
    nxt: ?[]const ValueId,
) Error!void {
    assert(num >= 1);
    assert(r.len == env.var_count());
    return write_state_diff(gpa, env, out, num, act, r, nxt, null);
}

pub fn write_state_diff(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    r: []const ValueId,
    nxt: ?[]const ValueId,
    prev: ?[]const ValueId,
) Error!void {
    assert(num >= 1);
    assert(r.len == env.var_count());
    if (num > 1) try out.append(gpa, '\n');
    try out.print(gpa, "State {d}: ", .{num});
    try write_label(gpa, env, out, act);
    try out.append(gpa, '\n');
    if (env.alias) |al| {
        const mark = out.items.len;
        if (write_alias(gpa, env, out, al, r, nxt)) {
            return;
        } else |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            out.shrinkRetainingCapacity(mark);
        }
    }
    try write_vars(gpa, env, out, r, prev);
}

/// The fields of the ALIAS record, formatted like state variables.
pub fn write_alias(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    out: *std.ArrayList(u8),
    al: Pred,
    r: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!void {
    assert(r.len == env.var_count());
    assert(al.node != invalid);
    const rec = try env.eval_value(al, r, nxt orelse r);
    const p = &env.pool;
    if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
    var k: u32 = 0;
    while (k < p.fcn_len(rec)) : (k += 1) {
        if (p.fcn_len(rec) > 1) try out.appendSlice(gpa, "/\\ ");
        try out.print(gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
        try p.format_value(p.fcn_val_at(rec, k), out);
        try out.append(gpa, '\n');
    }
}

/// The result for the first false (exit 10) or failing ASSUME of the frozen `env`, or null when
/// all of them hold. Shared by every engine front end that checks ASSUMEs up front.
pub fn check_assumptions_failure(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
) Error!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    const got = env.check_assumptions() catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(
            gpa,
            "Evaluating the assumptions failed.\n{s}",
            .{env.error_text()},
        );
        return .{ .status = .assumption, .message = msg };
    };
    const fa = got orelse return null;
    var at: std.ArrayList(u8) = .empty;
    defer at.deinit(gpa);
    env.loc_text(fa.node, &at) catch return error.OutOfMemory;
    if (!fa.errored) {
        const msg = try std.fmt.allocPrint(gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }
    const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .assumption;
    const msg = try std.fmt.allocPrint(
        gpa,
        "Evaluating assumption {s} failed.\n{s}",
        .{ at.items, env.error_text() },
    );
    return .{ .status = status, .message = msg };
}

/// Evaluates every `POSTCONDITION` of the frozen `env`; a result means one failed. Shared by the
/// simulator and the BFS checker.
pub fn check_postconditions(gpa: std.mem.Allocator, env: *ModelEnv) Error!?types.CheckResult {
    assert(env.pool.consistent());
    assert(env.postconditions.items.len < std.math.maxInt(u32));
    for (env.postconditions.items) |p| {
        const ok = env.eval_pred(p, null, null) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const status: types.CheckStatus = if (env.ctx.assert_failed)
                .assertion
            else
                .assumption;
            const msg = try std.fmt.allocPrint(
                gpa,
                "Evaluating postcondition {s} failed.\n{s}",
                .{ env.name_text(p.name), env.error_text() },
            );
            return .{ .status = status, .message = msg };
        };
        if (!ok) {
            const msg = try std.fmt.allocPrint(
                gpa,
                "Postcondition {s} is false.",
                .{env.name_text(p.name)},
            );
            return .{ .status = .assumption, .message = msg };
        }
    }
    return null;
}

/// Formats an evaluation error with `pfx` and source location (if known).
pub fn eval_error_msg(gpa: std.mem.Allocator, env: *const ModelEnv, pfx: []const u8) Error![]u8 {
    assert(pfx.len < std.math.maxInt(u32));
    assert(env.frozen);
    var msg: std.ArrayList(u8) = .empty;
    errdefer msg.deinit(gpa);
    try msg.appendSlice(gpa, pfx);
    try msg.appendSlice(gpa, env.error_text());
    if (env.err_node != invalid) {
        try msg.appendSlice(gpa, "\n(evaluating the expression at ");
        env.loc_text(env.err_node, &msg) catch return error.OutOfMemory;
        try msg.append(gpa, ')');
    }
    assert(msg.items.len >= pfx.len);
    return msg.toOwnedSlice(gpa);
}

pub fn all_hold(
    env: *ModelEnv,
    preds: []const Pred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == env.var_count());
    for (preds) |p| {
        if (!try env.eval_pred(p, cur, nxt)) return false;
    }
    return true;
}

/// Whether some predicate is false; `which` is the index of the first false (or failing) one.
pub fn first_false(
    env: *ModelEnv,
    preds: []const Pred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    which: *usize,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == env.var_count());
    for (preds, 0..) |p, k| {
        which.* = k;
        if (!try env.eval_pred(p, cur, nxt)) return true;
    }
    return false;
}

pub fn same_row(env: *ModelEnv, n: u32, a: []const ValueId, b: []const ValueId) Error!bool {
    assert(a.len == n);
    assert(b.len == n);
    for (a, b) |x, y| {
        const eq = env.pool.value_eq(x, y) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!eq) return false;
    }
    return true;
}

/// `file=PREFIX`: writes a behaviour as a TLA+ module `PREFIX_0_<number>`, in TLC's layout.
pub fn write_trace_module(
    gpa: std.mem.Allocator,
    io: std.Io,
    env: *ModelEnv,
    n: u32,
    trace: []const ValueId,
    trace_act: []const i32,
    prefix: []const u8,
    number: u64,
) Error!?types.CheckResult {
    assert(prefix.len > 0);
    assert(trace_act.len >= 1);
    assert(trace.len == trace_act.len * n);
    const file = try std.fmt.allocPrint(gpa, "{s}_0_{d}", .{ prefix, number });
    defer gpa.free(file);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const base = std.fs.path.basename(file);
    try out.print(gpa, "---------------- MODULE {s} -----------------\n", .{base});
    var k: usize = 0;
    while (k < trace_act.len) : (k += 1) {
        try out.appendSlice(gpa, "\\* ");
        try write_label(gpa, env, &out, trace_act[k]);
        try out.print(gpa, "\nSTATE_{d} == \n", .{k + 1});
        try write_vars(gpa, env, &out, trace[k * n .. (k + 1) * n], null);
        try out.append(gpa, '\n');
    }
    try out.appendSlice(gpa, "=================================================\n");
    if (comptime builtin.target.os.tag == .freestanding) {
        return .{
            .status = .runtime_error,
            .message = try gpa.dupe(u8, "Trace files are unavailable on freestanding."),
        };
    }
    std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data = out.items }) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(
            gpa,
            "Failed to write the trace file {s}: {s}",
            .{ file, @errorName(e) },
        );
        return .{ .status = .runtime_error, .message = msg };
    };
    return null;
}

/// Formats a behaviour trace (plus optional extra state) as TLC prints it, omitting stuttering.
pub fn format_trace_text(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    n: u32,
    trace: []const ValueId,
    trace_act: []const i32,
    extra_row: ?[]const ValueId,
    extra_act: i32,
    diff_trace: bool,
) Error![]const u8 {
    assert(trace_act.len + @intFromBool(extra_row != null) >= 1);
    assert(trace.len == trace_act.len * n);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var prev: ?[]const ValueId = null;
    var num: usize = 0;
    const len = trace_act.len;
    const total = len + @intFromBool(extra_row != null);
    var k: usize = 0;
    while (k < total) : (k += 1) {
        const is_extra = k == len;
        const r = if (is_extra) extra_row.? else trace[k * n .. (k + 1) * n];
        const act = if (is_extra) extra_act else trace_act[k];
        if (prev) |p| if (try same_row(env, n, p, r)) continue;
        const nxt: ?[]const ValueId = if (k + 1 < len)
            trace[(k + 1) * n .. (k + 2) * n]
        else if (k + 1 == len and extra_row != null) extra_row.? else null;
        num += 1;
        if (num == 1) env.ce_clear();
        try env.ce_push(act, r);
        const diff_prev: ?[]const ValueId = if (diff_trace) prev else null;
        try write_state_diff(gpa, env, &out, num, act, r, nxt, diff_prev);
        prev = r;
    }
    assert(num >= 1);
    return out.toOwnedSlice(gpa);
}

/// splitmix64, seeded as everystate's `Rng::new(seed, aril)`.
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64, aril: u64) Rng {
        const mixed = std.math.rotl(u64, aril *% 0xD6E8_FEB8_6659_FD93, 29);
        var r: Rng = .{ .state = seed ^ mixed };
        _ = r.next();
        assert(aril != 0 or mixed == 0);
        assert(r.state == (seed ^ mixed) +% 0x9E37_79B9_7F4A_7C15);
        return r;
    }

    pub fn next(self: *Rng) u64 {
        const before = self.state;
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        assert(self.state != before);
        assert(self.state -% before == 0x9E37_79B9_7F4A_7C15);
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    /// A number in `0..n` (`n > 0`).
    pub fn below(self: *Rng, n: usize) usize {
        assert(n > 0);
        const wide: u128 = @as(u128, self.next()) * n;
        const r: usize = @intCast(wide >> 64);
        assert(r < n);
        return r;
    }
};

/// Optional distinct-state and per-action stats tracker (only populated when `track_stats`).
pub const SimStatsTracker = struct {
    distinct_fps: std.AutoHashMapUnmanaged(u64, void) = .empty,
    distinct_vals: std.AutoHashMapUnmanaged(u64, void) = .empty,
    welford_mean: f64 = 0.0,
    welford_m2: f64 = 0.0,
    action_names: std.ArrayList([]const u8) = .empty,
    behavior_actions: std.ArrayList(i64) = .empty,
    total_actions: std.ArrayList(i64) = .empty,

    pub fn deinit(self: *SimStatsTracker, gpa: std.mem.Allocator) void {
        assert(self.behavior_actions.items.len == self.action_names.items.len);
        assert(self.total_actions.items.len == self.action_names.items.len);
        self.distinct_fps.deinit(gpa);
        self.distinct_vals.deinit(gpa);
        self.action_names.deinit(gpa);
        self.behavior_actions.deinit(gpa);
        self.total_actions.deinit(gpa);
    }

    pub fn init_actions(
        self: *SimStatsTracker,
        gpa: std.mem.Allocator,
        env: *const ModelEnv,
    ) Error!void {
        assert(env.frozen);
        assert(self.action_names.items.len == 0);
        const nact = env.actions.items.len;
        try self.action_names.ensureTotalCapacity(gpa, nact);
        try self.behavior_actions.appendNTimes(gpa, 0, nact);
        try self.total_actions.appendNTimes(gpa, 0, nact);
        for (env.actions.items) |a| {
            self.action_names.appendAssumeCapacity(env.name_text(a.name));
        }
    }

    pub fn record_distinct(
        self: *SimStatsTracker,
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        row: []const ValueId,
    ) Error!void {
        assert(row.len == env.var_count());
        assert(env.frozen);
        var state_h: u64 = 0x9E37_79B9_7F4A_7C15;
        for (row) |v| {
            const fp = (env.pool.value_fp(v) catch return).fold64();
            state_h = std.hash.Wyhash.hash(state_h, std.mem.asBytes(&fp));
            _ = try self.distinct_vals.getOrPut(gpa, fp);
        }
        _ = try self.distinct_fps.getOrPut(gpa, state_h);
    }

    pub fn note_action(self: *SimStatsTracker, ai: u32) void {
        assert(self.behavior_actions.items.len == self.total_actions.items.len);
        assert(self.behavior_actions.items.len == self.action_names.items.len);
        if (ai < self.behavior_actions.items.len) {
            self.behavior_actions.items[ai] += 1;
            self.total_actions.items[ai] += 1;
        }
    }

    pub fn note_depth(self: *SimStatsTracker, depth: u32, completed: u64) void {
        assert(completed >= 1);
        assert(depth >= 1);
        const tl: f64 = @floatFromInt(depth);
        const delta = tl - self.welford_mean;
        self.welford_mean += delta / @as(f64, @floatFromInt(completed));
        self.welford_m2 += delta * (tl - self.welford_mean);
    }

    pub fn sync(
        self: *const SimStatsTracker,
        env: *ModelEnv,
        completed: u64,
        generated: u64,
        longest: u32,
        retries: u64,
    ) void {
        assert(self.behavior_actions.items.len == self.action_names.items.len);
        assert(self.total_actions.items.len == self.action_names.items.len);
        const st = &env.ctx.stats;
        st.sim_mode = true;
        st.traces = @intCast(@min(completed, std.math.maxInt(i64)));
        st.generated = @intCast(@min(generated, std.math.maxInt(i64)));
        st.diameter = longest;
        st.distinct = @intCast(self.distinct_fps.count());
        st.distinct_values = @intCast(self.distinct_vals.count());
        st.retries = @intCast(@min(retries, std.math.maxInt(i64)));
        st.level_mean = @intFromFloat(@round(self.welford_mean));
        const denom: f64 = @floatFromInt(completed + 1);
        st.level_variance = @intFromFloat(@round(self.welford_m2 / denom));
        st.action_names = self.action_names.items;
        st.behavior_actions = self.behavior_actions.items;
        st.total_actions = self.total_actions.items;
    }
};

/// Whether any AST node in `env` references `TLCGet` or `TLCGetOrDefault`.
/// Used by `simulate.zig` to gate per-step distinct-state hashing and stats syncing.
pub fn ast_uses_tlc_get(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const s_get = env.strings.lookup("TLCGet");
    const s_get_def = env.strings.lookup("TLCGetOrDefault");
    if (s_get == null and s_get_def == null) return false;
    for (env.store.nodes.items) |node| {
        const name = switch (node) {
            .ident => |n| n.name,
            .apply => |n| n.op_name,
            else => continue,
        };
        if (s_get != null and name == s_get.?) return true;
        if (s_get_def != null and name == s_get_def.?) return true;
    }
    return false;
}

/// A model parsed from TLA+ and configuration text (one module, standard modules built in).
/// Lives on the heap: the evaluator points into its string pool, AST and configuration.
pub const TestModel = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,

    pub fn create(gpa: std.mem.Allocator, tla: []const u8, cfg: []const u8) !*TestModel {
        assert(tla.len > 0);
        assert(cfg.len > 0);
        const m = try gpa.create(TestModel);
        errdefer gpa.destroy(m);
        try m.strings.init_in_place(gpa);
        errdefer m.strings.deinit(gpa);
        ast.AstStore.init_in_place(&m.store);
        errdefer m.store.deinit(gpa);
        ast.CfgSpec.init_in_place(&m.cfg);
        errdefer m.cfg.deinit(gpa);
        var diag: parser.Diagnostic = .{};
        const root = try parser.parse_module_diagnostic(gpa, &m.strings, &m.store, tla, &diag);
        try cfg_parser.parse(gpa, &m.strings, cfg, &m.cfg);
        m.env.init_in_place_io(
            gpa,
            &m.strings,
            &m.store,
            root,
            &m.cfg,
            null,
            std.testing.io,
        ) catch |err| {
            std.debug.print("model setup failed: {s}\n", .{m.env.pool.error_text()});
            return err;
        };
        return m;
    }

    pub fn destroy(m: *TestModel, gpa: std.mem.Allocator) void {
        assert(m.env.frozen);
        assert(m.store.nodes.items.len == m.store.locs.items.len);
        m.env.deinit();
        m.cfg.deinit(gpa);
        m.store.deinit(gpa);
        m.strings.deinit(gpa);
        gpa.destroy(m);
    }
};
