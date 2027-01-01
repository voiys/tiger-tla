//! Trace conformance (`tiger-tla conform`): is a recorded run of the real system a behaviour of
//! the specification? Semantics follow everystate's `conform`.
//!
//! The trace is JSON Lines (one JSON object per line, blank lines skipped) or one JSON array of
//! objects. An entry is either everystate's observation `{"action": "Send", "state": {"x": 1}}`
//! (both keys optional, other keys ignored, an entry with neither is ignored) or a bare state
//! `{"x": 1, "y": [1, 2]}` whose keys are all variables of the spec. Variables left out of an
//! observation are unconstrained (`strict` requires all of them).
//!
//! The check tracks the set of all spec states consistent with the observations so far: the
//! initial states matching the first observation (or, when the first observation names an action,
//! the successors of the initial states by it), then for every further observation the successors
//! of the current set that match it. The trace conforms when the set never becomes empty. JSON is
//! matched against the candidate state's actual TLA+ value (`matches`), never converted on a guess:
//!
//! | JSON | matches |
//! |---|---|
//! | `true` / `false` | the boolean |
//! | number | the integer of that value (`1.0` is 1; `1.5` matches nothing) |
//! | string | the string, or the model value of that name |
//! | array | a sequence (element by element), or a set (paired one to one in any order) |
//! | object | a record, or a function keyed by strings / model values / integers, or a sequence |
//! |        | keyed `"1"`, `"2"`, ..; the key `"..."` leaves further keys unconstrained |
//! | `null` | nothing |
//!
//! The run is also held to the configuration's INVARIANTs on the matched states and to its
//! PROPERTY entries that are initial predicates or action properties `[][A]_v`. A trace can match
//! several behaviours, so a violation is a verdict only when every match has one; otherwise the
//! trace conforms with a note. Unobserved (hidden) steps are not supported.
//!
//! JSON is parsed by `json_parse.zig` into a flat node array, and matching runs on an explicit
//! stack with a memo; no function in this file recurses.
const std = @import("std");
const assert = std.debug.assert;
const cf = @import("conform_fmt.zig");
const eval = @import("eval.zig");
const json_match = @import("json_match.zig");
const mem_util = @import("mem_util.zig");
const simulate = @import("simulate.zig");
const trace_eval = @import("trace_eval.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none_u32: u32 = std.math.maxInt(u32);

pub const Error = cf.Error;
pub const exit_mismatch = cf.exit_mismatch;
pub const exit_trace_error = cf.exit_trace_error;
pub const exit_limit = cf.exit_limit;

pub const JsonKind = cf.JsonKind;
pub const JsonNode = cf.JsonNode;
pub const JsonDoc = cf.JsonDoc;
pub const json_depth_max = cf.json_depth_max;
pub const rest_key = cf.rest_key;
pub const JsonDiag = cf.JsonDiag;
pub const JsonError = cf.JsonError;
pub const parse_json = cf.parse_json;
pub const parse_trace = cf.parse_trace;
pub const Matcher = cf.Matcher;
pub const json_to_value = cf.json_to_value;
pub const ConformKind = cf.ConformKind;
pub const ConformOptions = cf.ConformOptions;
pub const ConformResult = cf.ConformResult;
const eql = cf.eql;
const less_text = cf.less_text;

// ==================================================================== the check

/// Checks a trace (JSON Lines or a JSON array) against the model. Problems with the trace, the
/// spec or the run are reported in the result; only running out of memory is an error.
pub fn check_trace(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    trace: []const u8,
    opts: ConformOptions,
) Error!ConformResult {
    assert(env.frozen);
    assert(opts.limit >= 1);
    var fast = try trace_eval.ConformFast.init(gpa);
    defer fast.deinit(gpa, env.pool.gpa);
    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var eng = Engine.init(gpa, env, &doc, &fast, opts);
    defer eng.deinit();
    var r = try eng.run(trace);
    errdefer r.deinit(gpa);
    if (env.drivers.items.len == 0) env.reset_scratch();
    r.observations = @intCast(eng.obs.items.len);
    r.ignored = eng.ignored;
    if (eng.notes.items.len > 0) r.notes = try gpa.dupe(u8, eng.notes.items);
    return r;
}

const Observation = struct {
    line: u32,
    entry: u32,
    /// the named action (index of its name text in `doc`), or none
    action: u32,
    /// `var_count` JSON node ids (none: unobserved) at `obs_vals[vals..]`
    vals: u32,
};

const act_init: i32 = -1;
const act_stutter: i32 = simulate.stutter_act;

const Node = struct {
    parent: u32,
    act: i32,
    /// index of the observation this state was matched to (none: not matched yet)
    obs: u32,
    /// index into `Engine.bad` of the first property violated on the way here (none: none is)
    bad: u32,
};

/// A PROPERTY of the configuration violated by a behaviour.
const Bad = struct {
    /// where the violation is complete: the initial state, or the state after the step
    node: u32,
    /// index into `implied_inits` (`init`) or `implied_actions`
    prop: u32,
    init: bool,
};

const Slot = struct { pos: u32, clean: bool };

const Engine = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    doc: *JsonDoc,
    fast: *trace_eval.ConformFast,
    opts: ConformOptions,
    n: u32,
    entries: std.ArrayList(u32) = .empty,
    obs: std.ArrayList(Observation) = .empty,
    obs_vals: std.ArrayList(u32) = .empty,
    ignored: u32 = 0,
    nodes: std.ArrayList(Node) = .empty,
    /// `n` promoted values per node
    rows: std.ArrayList(ValueId) = .empty,
    bad: std.ArrayList(Bad) = .empty,
    frontier: std.ArrayList(u32) = .empty,
    next: std.ArrayList(u32) = .empty,
    /// row fingerprint (probed on collisions) -> position in `next`
    matched: std.AutoHashMapUnmanaged(u64, Slot) = .empty,
    succ_rows: std.ArrayList(ValueId) = .empty,
    succ_acts: std.ArrayList(u32) = .empty,
    cur: std.ArrayList(ValueId) = .empty,
    counts: std.ArrayList(u32) = .empty,
    noted_inv: std.ArrayList(bool) = .empty,
    noted_prop: std.ArrayList(bool) = .empty,
    notes: std.ArrayList(u8) = .empty,
    matcher: Matcher,
    /// matching states excluded by a CONSTRAINT / ACTION_CONSTRAINT at the current observation
    cut: u32 = 0,
    created: u32 = 0,
    /// some entry is an everystate observation: every entry is read as one (the others are
    /// ignored); else every entry is a bare state
    wrapped_mode: bool = false,
    has_violation_note: bool = false,

    fn init(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        doc: *JsonDoc,
        fast: *trace_eval.ConformFast,
        opts: ConformOptions,
    ) Engine {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        return .{
            .gpa = gpa,
            .env = env,
            .doc = doc,
            .fast = fast,
            .opts = opts,
            .n = env.var_count(),
            .matcher = Matcher.init(gpa, doc, &env.pool),
        };
    }

    fn deinit(e: *Engine) void {
        assert(e.rows.items.len == e.nodes.items.len * e.n);
        assert(e.obs_vals.items.len == e.obs.items.len * e.n);
        mem_util.deinit_fields(e, e.gpa);
        e.matcher.deinit();
    }

    fn row(e: *const Engine, id: u32) []const ValueId {
        assert(id < e.nodes.items.len);
        assert(e.rows.items.len == e.nodes.items.len * e.n);
        return e.rows.items[@as(usize, id) * e.n ..][0..e.n];
    }

    fn obs_val(e: *const Engine, oi: usize, k: usize) u32 {
        assert(oi < e.obs.items.len);
        assert(k < e.n);
        return e.obs_vals.items[e.obs.items[oi].vals + k];
    }

    fn run(e: *Engine, trace: []const u8) Error!ConformResult {
        assert(e.obs.items.len == 0);
        assert(e.nodes.items.len == 0);
        var diag: JsonDiag = .{};
        parse_trace(e.gpa, trace, e.doc, &e.entries, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidJson => return e.parse_failure(diag.line, "not valid JSON: {s}", .{
                diag.message,
            }),
        };
        for (e.entries.items) |j| {
            if (e.doc.node(j).kind == .obj and e.is_wrapped(j)) e.wrapped_mode = true;
        }
        for (e.entries.items) |j| {
            if (try e.read_one(j)) |r| return r;
        }
        if (e.obs.items.len == 0) {
            return if (e.ignored > 0)
                e.failure(
                    .parse_error,
                    "Trace contains no observation entries ({d} non-observation entry(ies) " ++
                        "ignored).",
                    .{e.ignored},
                )
            else
                e.failure(.parse_error, "Trace contains no observation entries.", .{});
        }
        if (e.ignored > 0) {
            try e.note("Ignored {d} non-observation entry(ies) in the trace.", .{e.ignored});
        }
        if (try e.assumptions()) |r| return r;
        if (e.env.init_preds.items.len == 0) return e.failure(
            .runtime_error,
            "The specification has no initial predicate.",
            .{},
        );
        if (e.n == 0) return e.failure(
            .runtime_error,
            "Conformance checking needs a specification with at least one variable.",
            .{},
        );
        if (try e.initial()) |r| return r;
        var oi: u32 = 0;
        while (oi < e.obs.items.len) : (oi += 1) {
            if (try e.observe(oi)) |r| return r;
        }
        const count: u32 = @intCast(e.obs.items.len);
        const cands: u32 = @intCast(e.frontier.items.len);
        if (cands > 1 and !e.has_violation_note) {
            try e.note(
                "Trace is ambiguous: {d} spec states match the final observation.",
                .{cands},
            );
        }
        return .{ .matched = count, .candidates = cands };
    }

    // ---------------------------------------------------------------- results

    fn failure(
        e: *Engine,
        kind: ConformKind,
        comptime fmt: []const u8,
        args: anytype,
    ) Error!ConformResult {
        assert(kind != .ok);
        assert(fmt.len > 0);
        return .{ .kind = kind, .message = try std.fmt.allocPrint(e.gpa, fmt, args) };
    }

    fn parse_failure(
        e: *Engine,
        line: u32,
        comptime fmt: []const u8,
        args: anytype,
    ) Error!ConformResult {
        assert(fmt.len > 0);
        assert(line >= 1 or e.doc.src.len == 0);
        var r = try e.failure(.parse_error, "The trace at line {d}: " ++ fmt, .{line} ++ args);
        r.line = line;
        return r;
    }

    fn eval_failure(e: *Engine, err: value.Error, prefix: []const u8) Error!ConformResult {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try simulate.eval_error_msg(e.gpa, e.env, prefix);
        assert(msg.len >= prefix.len);
        assert(e.env.frozen);
        return .{ .kind = .runtime_error, .message = msg };
    }

    fn note(e: *Engine, comptime fmt: []const u8, args: anytype) Error!void {
        assert(fmt.len > 0);
        const before = e.notes.items.len;
        try e.notes.print(e.gpa, fmt ++ "\n", args);
        assert(e.notes.items.len > before);
    }

    // ---------------------------------------------------------------- observations

    /// An everystate observation `{"action": .., "state": {..}}` (rather than a bare state).
    fn is_wrapped(e: *const Engine, j: u32) bool {
        assert(e.doc.node(j).kind == .obj);
        assert(e.n <= std.math.maxInt(u16));
        const has_action = e.doc.get(j, "action") != null and e.var_named("action") == null;
        const st = e.doc.get(j, "state");
        const has_state = st != null and e.var_named("state") == null;
        return has_action or has_state;
    }

    fn var_named(e: *const Engine, name: []const u8) ?u32 {
        assert(name.len > 0);
        assert(e.env.frozen);
        const sid = e.env.strings.lookup(name) orelse return null;
        return e.env.var_index.get(sid);
    }

    fn read_one(e: *Engine, j: u32) Error!?ConformResult {
        const line = e.doc.node(j).line;
        assert(line >= 1);
        assert(e.obs_vals.items.len == e.obs.items.len * e.n);
        if (e.doc.node(j).kind != .obj) return try e.parse_failure(
            line,
            "an observation must be a JSON object such as " ++
                "{{\"action\": \"Send\", \"state\": {{\"sent\": 1}}}}",
            .{},
        );
        var action: u32 = none_u32;
        var st: ?u32 = j;
        if (e.wrapped_mode) {
            if (try e.wrapped_parts(j, &action, &st)) |r| return r;
            if (action == none_u32 and st == null) {
                e.ignored += 1;
                return null;
            }
        } else if (e.doc.entry_count(j) == 0) {
            e.ignored += 1;
            return null;
        }
        try e.obs_vals.ensureUnusedCapacity(e.gpa, e.n);
        try e.obs.ensureUnusedCapacity(e.gpa, 1);
        const vals: u32 = @intCast(e.obs_vals.items.len);
        e.obs_vals.appendNTimesAssumeCapacity(none_u32, e.n);
        e.obs.appendAssumeCapacity(.{ .line = line, .entry = j, .action = action, .vals = vals });
        if (st) |s| if (try e.read_state(s, line)) |r| return r;
        if (e.opts.strict) if (try e.check_full(line)) |r| return r;
        if (action != none_u32) if (try e.check_action(action, line)) |r| return r;
        return null;
    }

    fn wrapped_parts(e: *Engine, j: u32, action: *u32, st: *?u32) Error!?ConformResult {
        const line = e.doc.node(j).line;
        assert(e.wrapped_mode);
        st.* = null;
        if (e.doc.get(j, "action")) |a| switch (e.doc.node(a).kind) {
            .null => {},
            .str => action.* = a,
            else => return try e.parse_failure(line, "\"action\" must be a string (the name " ++
                "of an action of the spec)", .{}),
        };
        if (e.doc.get(j, "state")) |s| switch (e.doc.node(s).kind) {
            .null => {},
            .obj => st.* = s,
            else => return try e.parse_failure(line, "\"state\" must be a JSON object " ++
                "mapping variable names to values", .{}),
        };
        if (e.doc.get(j, "params")) |p| if (e.doc.node(p).kind != .null) {
            return try e.parse_failure(line, "\"params\" is not supported; observe the " ++
                "variables the parameters affect instead", .{});
        };
        assert(action.* == none_u32 or e.doc.node(action.*).kind == .str);
        return null;
    }

    fn read_state(e: *Engine, s: u32, line: u32) Error!?ConformResult {
        assert(e.obs.items.len >= 1);
        const vals = e.obs_vals.items[e.obs.items[e.obs.items.len - 1].vals..][0..e.n];
        var k: u32 = 0;
        while (k < e.doc.entry_count(s)) : (k += 1) {
            const key = e.doc.entry_key(s, k);
            const idx = (if (key.len == 0) null else e.var_named(key)) orelse {
                const names = try e.name_list(.vars);
                defer e.gpa.free(names);
                return try e.parse_failure(line, "\"{s}\" is not a variable of the spec. " ++
                    "Its variables are: {s}.", .{ key, names });
            };
            if (vals[idx] != none_u32) return try e.parse_failure(
                line,
                "variable \"{s}\" is given twice in one observation",
                .{key},
            );
            vals[idx] = e.doc.entry_val(s, k);
        }
        assert(k == e.doc.entry_count(s));
        return null;
    }

    fn check_full(e: *Engine, line: u32) Error!?ConformResult {
        assert(e.opts.strict);
        assert(e.obs.items.len >= 1);
        const oi = e.obs.items.len - 1;
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            if (e.obs_val(oi, k) != none_u32) continue;
            const name = e.env.name_text(e.env.vars.items[k]);
            return try e.parse_failure(line, "variable \"{s}\" is missing (every variable " ++
                "must be observed in strict mode)", .{name});
        }
        return null;
    }

    fn check_action(e: *Engine, a: u32, line: u32) Error!?ConformResult {
        const name = e.doc.str(a);
        assert(e.doc.node(a).kind == .str);
        assert(line >= 1);
        for (e.env.actions.items) |act| {
            if (eql(e.env.name_text(act.name), name)) return null;
        }
        const names = try e.name_list(.actions);
        defer e.gpa.free(names);
        return try e.parse_failure(line, "\"{s}\" is not an action of the spec. Its " ++
            "actions are: {s}.", .{ name, names });
    }

    /// The variable or action names, sorted and without duplicates, joined by ", ".
    fn name_list(e: *Engine, what: enum { vars, actions }) Error![]u8 {
        assert(e.env.frozen);
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(e.gpa);
        const count = if (what == .vars) e.n else e.env.actions.items.len;
        var k: usize = 0;
        while (k < count) : (k += 1) {
            const sid = if (what == .vars) e.env.vars.items[k] else e.env.actions.items[k].name;
            try names.append(e.gpa, e.env.name_text(sid));
        }
        std.mem.sort([]const u8, names.items, {}, less_text);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(e.gpa);
        for (names.items, 0..) |text, i| {
            if (i > 0 and eql(names.items[i - 1], text)) continue;
            if (out.items.len > 0) try out.appendSlice(e.gpa, ", ");
            try out.appendSlice(e.gpa, text);
        }
        assert(out.items.len >= @min(count, 1));
        return out.toOwnedSlice(e.gpa);
    }

    // ---------------------------------------------------------------- the spec's states

    fn assumptions(e: *Engine) Error!?ConformResult {
        assert(e.env.frozen);
        assert(e.env.frames.items.len == 0);
        const got = e.env.check_assumptions() catch |err| {
            return try e.eval_failure(err, "Evaluating the assumptions failed.\n");
        };
        const fa = got orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(e.gpa);
        e.env.loc_text(fa.node, &at) catch return error.OutOfMemory;
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                e.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer e.gpa.free(prefix);
            return try e.eval_failure(error.EvalFailed, prefix);
        }
        return try e.failure(.assumption, "Assumption {s} is false.", .{at.items});
    }

    /// The first PROPERTY violated by `s` as an initial state (`t` null) or by the step `s -> t`.
    fn violated(e: *Engine, s: []const ValueId, t: ?[]const ValueId) value.Error!u32 {
        assert(s.len == e.n);
        const props = if (t == null) e.env.implied_inits.items else e.env.implied_actions.items;
        const comp = if (t == null) &.{} else e.env.compiled.implied_actions;
        assert(props.len < none_u32);
        const all = std.math.maxInt(u64);
        return trace_eval.first_false_pred_vm(e.fast.vm, e.env, props, comp, s, t, all);
    }

    fn prop_failure(e: *Engine, err: value.Error, initial_state: bool) Error!ConformResult {
        assert(err == error.EvalFailed or err == error.OutOfMemory);
        assert(e.env.frozen);
        const what = if (initial_state) "a property" else "an action property";
        const prefix = try std.fmt.allocPrint(e.gpa, "Evaluating {s} failed.\n", .{what});
        defer e.gpa.free(prefix);
        return e.eval_failure(err, prefix);
    }

    fn in_model(e: *Engine, s: ?[]const ValueId, t: []const ValueId) value.Error!bool {
        assert(t.len == e.n);
        if (!e.opts.constraints) return true;
        const cm = &e.env.compiled;
        const cs = e.env.constraints.items;
        if (!try trace_eval.all_preds_vm(e.fast.vm, e.env, cs, cm.constraints, t, null)) {
            return false;
        }
        const from = s orelse return true;
        assert(from.len == e.n);
        const acs = e.env.action_constraints.items;
        return trace_eval.all_preds_vm(e.fast.vm, e.env, acs, cm.action_constraints, from, t);
    }

    /// The key of `matched` for row `t`: the entry of an equal row, or a free key.
    fn find_key(e: *Engine, t: []const ValueId) value.Error!u64 {
        assert(t.len == e.n);
        assert(e.matched.count() <= e.next.items.len);
        return json_match.find_matched_key(
            &e.env.pool,
            0x5BD1_E995_0000_0001,
            &e.matched,
            e.rows.items,
            e.n,
            e.next.items,
            t,
        );
    }

    /// Stores `r` (promoting it) as a new node.
    fn add_node(e: *Engine, r: []const ValueId, nd: Node) value.Error!u32 {
        assert(r.len == e.n);
        assert(nd.parent == none_u32 or nd.parent < e.nodes.items.len);
        const id: u32 = @intCast(e.nodes.items.len);
        const before = e.rows.items.len;
        errdefer e.rows.shrinkRetainingCapacity(before);
        for (r) |v| try e.rows.append(e.gpa, try e.env.pool.promote(v));
        try e.nodes.append(e.gpa, nd);
        return id;
    }

    fn initial(e: *Engine) Error!?ConformResult {
        assert(e.frontier.items.len == 0);
        assert(e.n > 0 or e.obs.items.len == 0);
        e.succ_rows.clearRetainingCapacity();
        e.env.eval_init(&e.succ_rows) catch |err| return try e.eval_failure(err, "");
        const total = if (e.n == 0) 0 else e.succ_rows.items.len / e.n;
        e.next.clearRetainingCapacity();
        e.matched.clearRetainingCapacity();
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const r = e.succ_rows.items[k * e.n ..][0..e.n];
            if (try e.initial_one(r)) |res| return res;
            if (e.next.items.len > e.opts.limit) return try e.failure(
                .limit,
                "The spec has more than {d} initial states.",
                .{e.opts.limit},
            );
        }
        std.mem.swap(std.ArrayList(u32), &e.frontier, &e.next);
        e.env.reset_scratch();
        return null;
    }

    fn initial_one(e: *Engine, r: []const ValueId) Error!?ConformResult {
        assert(r.len == e.n);
        assert(e.next.items.len <= e.opts.limit);
        const key = e.find_key(r) catch |err| return try e.eval_failure(err, "");
        if (e.matched.contains(key)) return null;
        const ok = e.in_model(null, r) catch |err| return try e.eval_failure(err, "");
        if (!ok) return null;
        const prop = e.violated(r, null) catch |err| return try e.prop_failure(err, true);
        var nd: Node = .{ .parent = none_u32, .act = act_init, .obs = none_u32, .bad = none_u32 };
        if (prop != none_u32) {
            nd.bad = @intCast(e.bad.items.len);
            const at: u32 = @intCast(e.nodes.items.len);
            try e.bad.append(e.gpa, .{ .node = at, .prop = prop, .init = true });
        }
        const id = e.add_node(r, nd) catch |err| return try e.eval_failure(err, "");
        const slot: Slot = .{ .pos = @intCast(e.next.items.len), .clean = prop == none_u32 };
        try e.matched.put(e.gpa, key, slot);
        try e.next.append(e.gpa, id);
        return null;
    }

    fn obs_match(e: *Engine, oi: usize, r: []const ValueId) value.Error!bool {
        assert(r.len == e.n);
        assert(oi < e.obs.items.len);
        return e.fast.match_obs(&e.matcher.core, r);
    }

    // ---------------------------------------------------------------- one observation

    fn observe(e: *Engine, oi: u32) Error!?ConformResult {
        assert(oi < e.obs.items.len);
        assert(e.frontier.items.len > 0 or oi == 0);
        e.cut = 0;
        e.created = 0;
        e.next.clearRetainingCapacity();
        e.matched.clearRetainingCapacity();
        const o = e.obs.items[oi];
        const ov = e.obs_vals.items[o.vals .. o.vals + e.n];
        try e.fast.prepare_obs(e.gpa, e.env, e.doc, ov, o.action);
        if (try e.advance(oi)) |r| return r;
        e.env.reset_scratch();
        if (e.next.items.len == 0) return try e.mismatch(oi);
        if (try e.check_invariants(oi)) |r| return r;
        if (try e.check_props(oi)) |r| return r;
        std.mem.swap(std.ArrayList(u32), &e.frontier, &e.next);
        assert(e.frontier.items.len > 0);
        return null;
    }

    /// Fills `next` with the states matching observation `oi` reachable from `frontier`: the
    /// initial states themselves for a first observation without an action, else by one step
    /// (or by no step with `stutter`).
    fn advance(e: *Engine, oi: u32) Error!?ConformResult {
        const o = e.obs.items[oi];
        assert(e.next.items.len == 0);
        const plain = o.action == none_u32;
        if (oi == 0 and plain) {
            for (e.frontier.items) |f| {
                const ok = e.obs_match(oi, e.row(f)) catch |err| return try e.eval_failure(err, "");
                if (!ok) continue;
                e.nodes.items[f].obs = oi;
                try e.next.append(e.gpa, f);
            }
            return null;
        }
        if (e.opts.stutter and plain) {
            if (try e.stutter_matches(oi)) |r| return r;
        }
        var k: usize = 0;
        while (k < e.frontier.items.len) : (k += 1) {
            if (try e.expand(e.frontier.items[k], oi)) |r| return r;
            e.env.reset_scratch();
        }
        assert(k == e.frontier.items.len);
        return null;
    }

    /// The current states that match `oi` without a step (a stuttering step satisfies every
    /// `[A]_v`).
    fn stutter_matches(e: *Engine, oi: u32) Error!?ConformResult {
        assert(e.opts.stutter);
        assert(e.next.items.len == 0);
        for (e.frontier.items) |f| {
            const r = e.row(f);
            const ok = e.obs_match(oi, r) catch |err| return try e.eval_failure(err, "");
            if (!ok) continue;
            const key = e.find_key(r) catch |err| return try e.eval_failure(err, "");
            if (e.matched.contains(key)) continue;
            const bad = e.nodes.items[f].bad;
            const nd: Node = .{ .parent = f, .act = act_stutter, .obs = oi, .bad = bad };
            e.cur.clearRetainingCapacity();
            try e.cur.appendSlice(e.gpa, r);
            const id = e.add_node(e.cur.items, nd) catch |err| return try e.eval_failure(err, "");
            const slot: Slot = .{ .pos = @intCast(e.next.items.len), .clean = bad == none_u32 };
            try e.matched.put(e.gpa, key, slot);
            try e.next.append(e.gpa, id);
            e.created += 1;
            if (e.created > e.opts.limit) return try e.limit_failure(oi);
        }
        return null;
    }

    fn expand(e: *Engine, f: u32, oi: u32) Error!?ConformResult {
        assert(f < e.nodes.items.len);
        const o = e.obs.items[oi];
        e.cur.clearRetainingCapacity();
        try e.cur.appendSlice(e.gpa, e.row(f));
        const s = e.cur.items;
        e.succ_rows.clearRetainingCapacity();
        e.succ_acts.clearRetainingCapacity();
        e.fast.expand_obs(e.env, e.doc, o.action, s, &e.succ_rows, &e.succ_acts) catch |er|
            return try e.eval_failure(er, "");
        for (e.succ_acts.items, 0..) |ai, k| {
            const t = e.succ_rows.items[k * e.n ..][0..e.n];
            const r = e.successor(f, s, t, ai, oi) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return try e.eval_failure(err, ""),
            };
            if (r) |res| return res;
        }
        assert(e.succ_rows.items.len == e.succ_acts.items.len * e.n);
        return null;
    }

    fn successor(
        e: *Engine,
        f: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: u32,
        oi: u32,
    ) value.Error!?ConformResult {
        assert(s.len == e.n);
        assert(t.len == e.n);
        assert(ai < e.env.actions.items.len);
        if (!try e.obs_match(oi, t)) return null;
        const key = try e.find_key(t);
        const was = e.matched.get(key);
        if (was != null and was.?.clean) return null;
        if (!try e.in_model(s, t)) {
            if (was == null) e.cut += 1;
            return null;
        }
        const from = e.nodes.items[f].bad;
        var prop: u32 = none_u32;
        if (from == none_u32) prop = e.violated(s, t) catch |err| {
            return try e.prop_failure(err, false);
        };
        const clean = from == none_u32 and prop == none_u32;
        if (was != null and !clean) return null;
        var nd: Node = .{ .parent = f, .act = @intCast(ai), .obs = oi, .bad = from };
        if (prop != none_u32) {
            nd.bad = @intCast(e.bad.items.len);
            const at: u32 = @intCast(e.nodes.items.len);
            try e.bad.append(e.gpa, .{ .node = at, .prop = prop, .init = false });
        }
        const id = try e.add_node(t, nd);
        if (was) |w| {
            e.next.items[w.pos] = id;
        } else try e.next.append(e.gpa, id);
        const pos: u32 = if (was) |w| w.pos else @intCast(e.next.items.len - 1);
        try e.matched.put(e.gpa, key, .{ .pos = pos, .clean = clean });
        e.created += 1;
        if (e.created <= e.opts.limit) return null;
        return try e.limit_failure(oi);
    }

    fn limit_failure(e: *Engine, oi: u32) Error!ConformResult {
        const line = e.obs.items[oi].line;
        assert(e.created > e.opts.limit);
        var r = try e.failure(.limit, "More than {d} spec states are consistent with the " ++
            "trace at line {d}; the check was stopped without a verdict.", .{ e.opts.limit, line });
        r.step_index = oi;
        r.line = line;
        r.matched = oi;
        assert(r.kind == .limit);
        return r;
    }

    // ---------------------------------------------------------------- verdicts

    /// The INVARIANTs on the matched states: a violation when every one of them violates one.
    fn check_invariants(e: *Engine, oi: u32) Error!?ConformResult {
        const invs = e.env.invariants.items;
        assert(e.next.items.len > 0);
        assert(oi < e.obs.items.len);
        if (invs.len == 0) return null;
        try e.counts.resize(e.gpa, invs.len);
        @memset(e.counts.items, 0);
        var bad_total: usize = 0;
        var first: u32 = none_u32;
        var first_inv: usize = 0;
        for (e.next.items) |id| {
            for (invs, 0..) |p, k| {
                const cinv = e.env.compiled.invariants;
                const ok = trace_eval.eval_pred_vm(
                    e.fast.vm,
                    e.env,
                    p,
                    cinv,
                    k,
                    e.row(id),
                    null,
                ) catch |err| {
                    if (err == error.OutOfMemory) return error.OutOfMemory;
                    const prefix = try std.fmt.allocPrint(e.gpa, "Evaluating invariant {s} " ++
                        "failed.\n", .{e.env.name_text(p.name)});
                    defer e.gpa.free(prefix);
                    return try e.eval_failure(err, prefix);
                };
                if (ok) continue;
                e.counts.items[k] += 1;
                bad_total += 1;
                if (first == none_u32) {
                    first = id;
                    first_inv = k;
                }
                break;
            }
        }
        e.env.reset_scratch();
        const line = e.obs.items[oi].line;
        if (bad_total == e.next.items.len) {
            const name = e.env.name_text(invs[first_inv].name);
            var r = try e.verdict(.invariant_violation, oi, first, name);
            r.message = try std.fmt.allocPrint(e.gpa, "Invariant {s} is violated by the " ++
                "recorded behaviour at line {d}.", .{ name, line });
            return r;
        }
        try e.invariant_notes(line);
        return null;
    }

    fn invariant_notes(e: *Engine, line: u32) Error!void {
        const invs = e.env.invariants.items;
        assert(e.counts.items.len == invs.len);
        assert(e.obs.items.len > 0);
        if (e.noted_inv.items.len < invs.len) {
            try e.noted_inv.appendNTimes(e.gpa, false, invs.len - e.noted_inv.items.len);
        }
        for (invs, 0..) |p, k| {
            if (e.counts.items[k] == 0 or e.noted_inv.items[k]) continue;
            e.noted_inv.items[k] = true;
            e.has_violation_note = true;
            try e.note("Invariant {s} is violated in {d} of the {d} spec states consistent " ++
                "with the trace at line {d}. The trace does not say which state the system " ++
                "was in; model-check the spec.", .{
                e.env.name_text(p.name), e.counts.items[k], e.next.items.len, line,
            });
        }
        assert(e.noted_inv.items.len == invs.len);
    }

    /// The PROPERTY entries on the behaviours to the matched states: a violation when every one
    /// of them has one.
    fn check_props(e: *Engine, oi: u32) Error!?ConformResult {
        assert(e.next.items.len > 0);
        assert(oi < e.obs.items.len);
        var with: usize = 0;
        for (e.next.items) |id| with += @intFromBool(e.nodes.items[id].bad != none_u32);
        if (with < e.next.items.len) return try e.prop_notes(oi, with);
        const b = e.bad.items[e.nodes.items[e.next.items[0]].bad];
        const name = e.prop_name(b);
        const at = e.line_at(e.next.items[0], b.node);
        const kind: ConformKind = if (b.init) .property_violation else .action_property_violation;
        var r = try e.verdict(kind, oi, b.node, name);
        r.line = at;
        r.message = if (b.init)
            try std.fmt.allocPrint(e.gpa, "Property {s} is violated by the initial state of " ++
                "the recorded behaviour.", .{name})
        else
            try std.fmt.allocPrint(e.gpa, "Action property {s} is violated by the recorded " ++
                "behaviour at line {d}.", .{ name, at });
        return r;
    }

    fn prop_notes(e: *Engine, oi: u32, with: usize) Error!?ConformResult {
        assert(with < e.next.items.len);
        const total = e.env.implied_inits.items.len + e.env.implied_actions.items.len;
        if (with == 0) return null;
        if (e.noted_prop.items.len < total) {
            try e.noted_prop.appendNTimes(e.gpa, false, total - e.noted_prop.items.len);
        }
        assert(e.noted_prop.items.len == total);
        for (e.next.items) |id| {
            const bi = e.nodes.items[id].bad;
            if (bi == none_u32) continue;
            const b = e.bad.items[bi];
            const slot = if (b.init) b.prop else e.env.implied_inits.items.len + b.prop;
            if (e.noted_prop.items[slot]) continue;
            e.noted_prop.items[slot] = true;
            e.has_violation_note = true;
            const what = if (b.init) "Property" else "Action property";
            try e.note("{s} {s} is violated on the way to {d} of the {d} spec states consistent " ++
                "with the trace at line {d}. The trace does not say which state the system was " ++
                "in; model-check the spec.", .{
                what, e.prop_name(b), with, e.next.items.len, e.obs.items[oi].line,
            });
        }
        return null;
    }

    fn prop_name(e: *const Engine, b: Bad) []const u8 {
        const props = if (b.init) e.env.implied_inits.items else e.env.implied_actions.items;
        assert(b.prop < props.len);
        assert(b.node < e.nodes.items.len);
        return e.env.name_text(props[b.prop].name);
    }

    /// The trace line of the observation state `at` was matched to on the behaviour to `node`
    /// (the first observation's line for an unobserved initial state).
    fn line_at(e: *const Engine, node: u32, at: u32) u32 {
        assert(node < e.nodes.items.len);
        assert(at < e.nodes.items.len);
        var i = node;
        var line: u32 = e.obs.items[0].line;
        var guard: usize = 0;
        while (guard <= e.nodes.items.len) : (guard += 1) {
            const nd = e.nodes.items[i];
            if (nd.obs != none_u32) line = e.obs.items[nd.obs].line;
            if (i == at or nd.parent == none_u32) return line;
            i = nd.parent;
        }
        unreachable;
    }

    /// A verdict about observation `oi` with the behaviour to `node` as its trace.
    fn verdict(
        e: *Engine,
        kind: ConformKind,
        oi: u32,
        node: u32,
        name: []const u8,
    ) Error!ConformResult {
        assert(kind != .ok);
        assert(node < e.nodes.items.len);
        const owned = try e.gpa.dupe(u8, name);
        errdefer e.gpa.free(owned);
        return .{
            .kind = kind,
            .step_index = oi,
            .line = e.obs.items[oi].line,
            .violated_name = owned,
            .trace_text = try e.behaviour_text(node, null),
            .matched = oi + 1,
            .candidates = @intCast(e.next.items.len),
        };
    }

    /// The behaviour to `node` (and then `extra`, a scratch row, when given) in TLC's layout.
    fn behaviour_text(e: *Engine, node: u32, extra: ?[]const ValueId) Error![]const u8 {
        return cf.write_behaviour(e.gpa, e.env, e.nodes.items, e.rows.items, e.n, node, extra);
    }

    // ---------------------------------------------------------------- mismatch diagnosis

    /// Observation `oi` matches nothing: what was observed and how the nearest spec states
    /// differ from it.
    fn mismatch(e: *Engine, oi: u32) Error!ConformResult {
        const o = e.obs.items[oi];
        assert(e.next.items.len == 0);
        assert(e.frontier.items.len > 0 or oi == 0);
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(e.gpa);
        const initial_only = oi == 0 and o.action == none_u32;
        const prev_line = if (oi == 0) 0 else e.obs.items[oi - 1].line;
        try cf.write_mismatch_header(e.gpa, &msg, .{
            .initial_only = initial_only,
            .oi = oi,
            .prev_line = prev_line,
            .line = o.line,
            .raw = e.doc.raw(o.entry),
            .frontier_len = e.frontier.items.len,
            .cut = e.cut,
        });
        var r: ConformResult = .{
            .kind = if (oi == 0) .init_mismatch else .step_mismatch,
            .step_index = oi,
            .line = o.line,
            .matched = oi,
            .candidates = @intCast(e.frontier.items.len),
        };
        errdefer r.deinit(e.gpa);
        if (e.frontier.items.len == 0) {
            try msg.appendSlice(
                e.gpa,
                "The spec has 0 initial states matching the configuration.\n",
            );
        } else {
            const w = e.witness();
            if (initial_only) try e.nearest_inits(oi, &msg) else try e.nearest_steps(oi, w, &msg);
            e.env.reset_scratch();
            if (!initial_only) r.trace_text = try e.behaviour_text(w, null);
        }
        while (msg.items.len > 0 and msg.items[msg.items.len - 1] == '\n') _ = msg.pop();
        r.message = try msg.toOwnedSlice(e.gpa);
        return r;
    }

    /// The candidate to explain a mismatch from: the first reached without a violation.
    fn witness(e: *const Engine) u32 {
        assert(e.frontier.items.len > 0);
        for (e.frontier.items) |f| {
            if (e.nodes.items[f].bad == none_u32) return f;
        }
        assert(e.frontier.items[0] < e.nodes.items.len);
        return e.frontier.items[0];
    }

    fn nearest_inits(e: *Engine, oi: u32, msg: *std.ArrayList(u8)) Error!void {
        assert(oi == 0);
        const ov = e.obs_vals.items[oi * e.n ..][0..e.n];
        const fr = e.frontier.items;
        return cf.write_nearest_inits(e.gpa, e.env, e.doc, &e.matcher, fr, e.rows.items, ov, msg);
    }

    fn nearest_steps(e: *Engine, oi: u32, w: u32, msg: *std.ArrayList(u8)) Error!void {
        const o = e.obs.items[oi];
        assert(w < e.nodes.items.len);
        assert(oi > 0 or o.action != none_u32);
        e.cur.clearRetainingCapacity();
        try e.cur.appendSlice(e.gpa, e.row(w));
        e.succ_rows.clearRetainingCapacity();
        e.succ_acts.clearRetainingCapacity();
        e.env.eval_next(e.cur.items, &e.succ_rows, &e.succ_acts) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            try msg.print(e.gpa, "Computing the steps from there failed: {s}\n", .{
                e.env.error_text(),
            });
            return;
        };
        const ov = e.obs_vals.items[oi * e.n ..][0..e.n];
        const sa = e.succ_acts.items;
        const sr = e.succ_rows.items;
        return cf.write_nearest_steps(e.gpa, e.env, e.doc, &e.matcher, o.action, ov, sa, sr, msg);
    }
};

test {
    _ = @import("conform_tests.zig");
}
