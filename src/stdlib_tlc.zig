//! The TLC module builtins: Print, Assert, TLCGet, TLCSet and RandomElement.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const StrId = intern.StrId;
const stdlib = @import("stdlib.zig");
const stdlib_args = @import("stdlib_args.zig");
const stdlib_table = @import("stdlib_table.zig");

const Ctx = stdlib.Ctx;
const Stats = stdlib.Stats;
const arg_err = stdlib_args.arg_err;
const int_arg = stdlib_args.int_arg;
const set_arg = stdlib_args.set_arg;
const Fn = stdlib_table.Fn;

// ==================================================================== TLC module

pub fn call_tlc(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    assert(args.len <= 2);
    return switch (id) {
        .print => blk: {
            try log_values(ctx, args[0], args[1]);
            break :blk args[1];
        },
        .print_t => blk: {
            try log_values(ctx, args[0], none);
            break :blk p.mk_bool(true);
        },
        .assert_op => assert_builtin(ctx, args[0], args[1]),
        .java_time => p.mk_int(@mod(ctx.java_time, value.tlc_int_max + 1)),
        .tlc_get => tlc_get(ctx, args[0]),
        .tlc_set => tlc_set(ctx, args[0], args[1]),
        .random_element => random_element(ctx, args[0]),
        .assert_eq => blk: {
            const eq = try p.value_eq(args[0], args[1]);
            if (!eq) {
                try ctx.print_log.appendSlice(ctx.gpa, "\nAssertion failed:\n");
                try p.format_value(args[0], &ctx.print_log);
                try ctx.print_log.appendSlice(ctx.gpa, "\n!=\n");
                try p.format_value(args[1], &ctx.print_log);
                try ctx.print_log.appendSlice(ctx.gpa, "\n");
            }
            break :blk p.mk_bool(eq);
        },
        else => unreachable,
    };
}

fn log_values(ctx: *Ctx, a: ValueId, b: ValueId) Error!void {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    if (ctx.pool.is_raw_set(a)) _ = try ctx.pool.elems(a);
    if (b != none and ctx.pool.is_raw_set(b)) _ = try ctx.pool.elems(b);
    const start = ctx.print_log.items.len;
    try ctx.pool.format_value(a, &ctx.print_log);
    if (b != none) {
        try ctx.print_log.appendSlice(ctx.gpa, "  ");
        try ctx.pool.format_value(b, &ctx.print_log);
    }
    try ctx.print_log.append(ctx.gpa, '\n');
    assert(ctx.print_log.items.len > start);
    if (comptime builtin.target.os.tag == .freestanding or builtin.target.cpu.arch.isWasm() or
        !build_options.enable_hosted_io)
    {
        return;
    }
    if (!ctx.echo) return;
    const io = ctx.io orelse std.Io.Threaded.global_single_threaded.io();
    var wbuf: [1024]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &wbuf);
    out.interface.writeAll(ctx.print_log.items[start..]) catch |err| switch (err) {
        error.WriteFailed => {},
    };
    out.interface.flush() catch |err| switch (err) {
        error.WriteFailed => {},
    };
}

fn assert_builtin(ctx: *Ctx, c: ValueId, msg: ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    assert(c != none);
    assert(msg != none);
    const p = ctx.pool;
    if (p.tag(c) != .bool_v) return arg_err(p, 0, "Assert", "boolean", c);
    if (p.bool_of(c)) return p.mk_bool(true);
    ctx.assert_failed = true;
    return p.fail_value(
        "The first argument of Assert evaluated to FALSE; the second argument was:\n",
        msg,
        "",
    );
}

fn register_index(ctx: *Ctx, key: ValueId) Error!?usize {
    assert(key != none);
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    for (ctx.reg_keys.items, 0..) |k, i| {
        if (ctx.pool.tag(k) == ctx.pool.tag(key) and try ctx.pool.value_eq(k, key)) return i;
    }
    return null;
}

pub fn tlc_get(ctx: *Ctx, key: ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    assert(key != none);
    const p = ctx.pool;
    if (p.tag(key) == .str_v) {
        const k = p.text_of(key);
        if (std.mem.eql(u8, k, "all")) return tlc_get_all(ctx, false);
        if (std.mem.eql(u8, k, "all:named")) return tlc_get_all(ctx, true);
        if (std.mem.eql(u8, k, "config")) return tlc_config(ctx);
        if (std.mem.eql(u8, k, "-Dtlc2.tool.impl.Tool.cdot")) return p.mk_str_text("true");
        if (std.mem.startsWith(u8, k, "-D")) return key;
        if (is_tlc_stat_key(k)) {
            if (ctx.in_const_setup) return p.fail_value("TLCGet(", key, ") was undefined.");
            return tlc_get_stat(ctx, k);
        }
        if (!std.mem.startsWith(u8, k, "s:"))
            return p.fail_value("TLCGet(", key, ") is not supported.");
    } else _ = try int_arg(p, key, "TLCGet", 0);
    if (try register_index(ctx, key)) |i| return ctx.reg_vals.items[i];
    return p.fail_value("TLCGet(", key, ") was undefined.");
}

fn is_tlc_stat_key(k: []const u8) bool {
    assert(k.len <= std.math.maxInt(u32));
    const keys = [_][]const u8{
        "level", "distinct", "generated", "queue", "diameter", "duration", "stats",
    };
    comptime assert(keys.len == 7);
    for (keys) |x| {
        if (std.mem.eql(u8, k, x)) return true;
    }
    return false;
}

fn tlc_get_stat(ctx: *Ctx, k: []const u8) Error!ValueId {
    assert(is_tlc_stat_key(k));
    const p = ctx.pool;
    const st = ctx.stats;
    assert(p.consistent());
    if (std.mem.eql(u8, k, "level")) {
        return p.mk_int(st.level + @as(i64, @intCast(ctx.prime_depth)));
    }
    if (std.mem.eql(u8, k, "distinct")) return p.mk_int(st.distinct);
    if (std.mem.eql(u8, k, "generated")) return p.mk_int(st.generated);
    if (std.mem.eql(u8, k, "queue")) return p.mk_int(st.queue);
    if (std.mem.eql(u8, k, "diameter")) return p.mk_int(st.diameter);
    if (std.mem.eql(u8, k, "duration")) return p.mk_int(st.duration);
    return tlc_stats_record(p, st);
}

fn tlc_action_counts_rec(
    p: *ValuePool,
    names: []const []const u8,
    counts: []const i64,
) Error!ValueId {
    assert(p.consistent());
    assert(names.len == counts.len);
    if (names.len == 0) return p.empty_tuple;
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    for (names, counts) |nm, cnt| {
        const kv = try p.mk_str_text(nm);
        var found = false;
        for (keys.items, 0..) |prev, i| {
            if (prev == kv) {
                vals.items[i] = try p.mk_int(p.int_of(vals.items[i]) + cnt);
                found = true;
                break;
            }
        }
        if (!found) {
            try keys.append(p.gpa, kv);
            try vals.append(p.gpa, try p.mk_int(cnt));
        }
    }
    return p.mk_fcn_pairs(keys.items, vals.items);
}

fn tlc_sim_stats_record(p: *ValuePool, st: Stats) Error!ValueId {
    assert(p.consistent());
    assert(st.sim_mode);
    const beh_acts = try tlc_action_counts_rec(p, st.action_names, st.behavior_actions);
    const bnames = [_][]const u8{ "actions", "id" };
    const bvals = [2]ValueId{ beh_acts, try p.mk_int(st.behavior_id) };
    var bids: [2]StrId = undefined;
    for (bnames, &bids) |nm, *id| id.* = p.str_of(try p.mk_str_text(nm));
    const beh_rec = try p.mk_record(&bids, &bvals);
    const all_acts = try tlc_action_counts_rec(p, st.action_names, st.total_actions);
    const names = [_][]const u8{
        "traces",        "duration",       "generated", "behavior", "worker",
        "distinct",      "distinctvalues", "retries",   "actions",  "levelmean",
        "levelvariance",
    };
    const vals = [names.len]ValueId{
        try p.mk_int(st.traces),
        try p.mk_int(st.duration),
        try p.mk_int(st.generated),
        beh_rec,
        try p.mk_int(st.worker),
        try p.mk_int(st.distinct),
        try p.mk_int(st.distinct_values),
        try p.mk_int(st.retries),
        all_acts,
        try p.mk_int(st.level_mean),
        try p.mk_int(st.level_variance),
    };
    var ids: [names.len]StrId = undefined;
    for (names, &ids) |name, *id| id.* = p.str_of(try p.mk_str_text(name));
    const rec = try p.mk_record(&ids, &vals);
    assert(p.fcn_len(rec) == names.len);
    return rec;
}

fn tlc_stats_record(p: *ValuePool, st: Stats) Error!ValueId {
    assert(p.consistent());
    if (st.sim_mode) return tlc_sim_stats_record(p, st);
    const names = [_][]const u8{
        "queue", "distinct", "initial", "generated", "diameter", "duration", "worker", "traces",
    };
    const vals = [names.len]ValueId{
        try p.mk_int(st.queue),
        try p.mk_int(st.distinct),
        try p.mk_int(st.initial),
        try p.mk_int(st.generated),
        try p.mk_int(st.diameter),
        try p.mk_int(st.duration),
        try p.mk_int(st.worker),
        try p.mk_int(st.traces),
    };
    var ids: [names.len]StrId = undefined;
    for (names, &ids) |name, *id| id.* = p.str_of(try p.mk_str_text(name));
    const rec = try p.mk_record(&ids, &vals);
    assert(p.fcn_len(rec) == names.len);
    return rec;
}

/// `TLCGet("all")` (integer registers) or `TLCGet("all:named")` (`"s:*"` string registers),
/// each mapped to a 1-tuple `<<val>>` for worker 1.
fn tlc_get_all(ctx: *Ctx, named: bool) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    for (ctx.reg_keys.items, ctx.reg_vals.items) |k, v| {
        const match = if (named) p.tag(k) == .str_v else p.tag(k) == .int_v;
        if (!match) continue;
        try keys.append(p.gpa, k);
        try vals.append(p.gpa, try p.mk_tuple(&.{v}));
    }
    assert(keys.items.len == vals.items.len);
    return p.mk_fcn_pairs(keys.items, vals.items);
}

fn tlc_config(ctx: *Ctx) Error!ValueId {
    const p = ctx.pool;
    const c = ctx.config;
    assert(p.consistent());
    assert(c.workers > 0);
    var digits: [2][24]u8 = undefined;
    const seed = std.fmt.bufPrint(&digits[0], "{d}", .{c.seed}) catch unreachable;
    const fingerprint = std.fmt.bufPrint(&digits[1], "{d}", .{c.fingerprint}) catch unreachable;
    const names = [_][]const u8{ "mode", "deadlock", "worker", "seed", "fingerprint", "install" };
    const vals = [names.len]ValueId{
        try p.mk_str_text(c.mode),
        p.mk_bool(c.deadlock),
        try p.mk_int(c.workers),
        try p.mk_str_text(seed),
        try p.mk_str_text(fingerprint),
        try p.mk_str_text(c.install),
    };
    var ids: [names.len]StrId = undefined;
    for (names, &ids) |name, *id| id.* = p.str_of(try p.mk_str_text(name));
    const record = try p.mk_record(&ids, &vals);
    assert(p.fcn_len(record) == names.len);
    return record;
}

pub fn tlc_set(ctx: *Ctx, key: ValueId, v: ValueId) Error!ValueId {
    assert(key != none);
    const p = ctx.pool;
    if (p.tag(key) == .str_v) {
        const k = p.text_of(key);
        if (std.mem.eql(u8, k, "exit")) {
            if (p.tag(v) == .bool_v and p.bool_of(v)) ctx.stop_requested = true;
            return p.mk_bool(true);
        }
        if (!std.mem.startsWith(u8, k, "s:")) return p.mk_bool(true);
    } else _ = try int_arg(p, key, "TLCSet", 0);
    const kept = try p.promote_keep_lazy(v);
    if (try register_index(ctx, key)) |i| {
        ctx.reg_vals.items[i] = kept;
    } else {
        try ctx.reg_keys.append(ctx.gpa, try p.promote(key));
        try ctx.reg_vals.append(ctx.gpa, kept);
    }
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    return p.mk_bool(true);
}

pub fn random_element(ctx: *Ctx, s: ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    const set = try set_arg(p, s, "RandomElement", 0);
    const n = try p.set_size(set);
    if (n == 0) return p.fail("Attempted to apply RandomElement to the empty set.", .{});
    assert(n > 0);
    if (n == std.math.maxInt(i64)) return p.lazy_sample(set, &ctx.rng);
    return p.lazy_index_at(set, ctx.random() % @as(u64, @intCast(n)));
}
