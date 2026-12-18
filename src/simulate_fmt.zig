//! Trace state/action formatting helpers and `TestModel` fixture for `simulate.zig`.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const parser = @import("parser.zig");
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
