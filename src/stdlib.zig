//! Native implementations of the TLA+ standard modules (Naturals, Integers, Reals, Sequences,
//! FiniteSets, TLC, Bags) and of the core community modules (FiniteSetsExt, SequencesExt,
//! Functions, Folds, Bitwise).
//!
//! Builtins that take operator arguments (SelectSeq, FoldSet, SortSeq, ...) never call back into
//! the evaluator. They are written as small coroutines (`ho_step`): each step either asks the
//! evaluator to apply one of the operator arguments to some values, or returns the result. The
//! evaluator drives them from its explicit frame stack, so no call chain ever recurses.

const std = @import("std");
const assert = std.debug.assert;
const community = @import("community.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib_args = @import("stdlib_args.zig");
const stdlib_bags = @import("stdlib_bags.zig");
const stdlib_ext = @import("stdlib_ext.zig");
const stdlib_ho = @import("stdlib_ho.zig");
const stdlib_json = @import("stdlib_json.zig");
const stdlib_modules = @import("stdlib_modules.zig");
const stdlib_seq = @import("stdlib_seq.zig");
const stdlib_sets = @import("stdlib_sets.zig");
const stdlib_table = @import("stdlib_table.zig");
const v_agg = @import("value_agg.zig");

const call_modules = stdlib_seq.call_modules;

pub const Fn = stdlib_table.Fn;
pub const Kind = stdlib_table.Kind;
pub const Info = stdlib_table.Info;
pub const table = stdlib_table.table;
pub const index_of = stdlib_table.index_of;
pub const find = stdlib_table.find;
pub const std_modules = stdlib_modules.std_modules;
pub const std_module_exports = stdlib_modules.std_module_exports;
pub const std_symbol_count = stdlib_modules.std_symbol_count;
pub const is_std_module = stdlib_modules.is_std_module;
pub const std_mask_naturals = stdlib_modules.std_mask_naturals;
pub const std_mask_integers = stdlib_modules.std_mask_integers;
pub const std_mask_reals = stdlib_modules.std_mask_reals;
pub const std_mask_sequences = stdlib_modules.std_mask_sequences;
pub const std_mask_finitesets = stdlib_modules.std_mask_finitesets;
pub const std_mask_tlc = stdlib_modules.std_mask_tlc;
pub const std_mask_bags = stdlib_modules.std_mask_bags;
pub const std_mask_tlcext = stdlib_modules.std_mask_tlcext;
pub const std_mask_randomization = stdlib_modules.std_mask_randomization;
pub const std_mask_json = stdlib_modules.std_mask_json;
pub const std_mask_community_only = stdlib_modules.std_mask_community_only;
pub const std_module_mask = stdlib_modules.std_module_mask;
pub const builtin_std_mask = stdlib_modules.builtin_std_mask;
pub const is_community_module = stdlib_modules.is_community_module;
pub const arg_err = stdlib_args.arg_err;
pub const one_arg_err = stdlib_args.one_arg_err;
pub const int_arg = stdlib_args.int_arg;
pub const seq_arg = stdlib_args.seq_arg;
pub const set_arg = stdlib_args.set_arg;
pub const bool_arg = stdlib_args.bool_arg;
pub const set_elems = stdlib_args.set_elems;
pub const arith = stdlib_sets.arith;
pub const negate = stdlib_sets.negate;
pub const set_union = stdlib_sets.set_union;
pub const set_union_elem = stdlib_sets.set_union_elem;
pub const set_intersect = stdlib_sets.set_intersect;
pub const set_difference = stdlib_sets.set_difference;
pub const set_diff_elem = stdlib_sets.set_diff_elem;
pub const subseteq = stdlib_sets.subseteq;
pub const big_union_parts = stdlib_sets.big_union_parts;
pub const big_union = stdlib_sets.big_union;
pub const seq_concat = stdlib_sets.seq_concat;
pub const colon_gt = stdlib_sets.colon_gt;
pub const at_at = stdlib_sets.at_at;
pub const to_json = stdlib_json.to_json;
pub const HoState = stdlib_ho.HoState;
pub const HoCall = stdlib_ho.HoCall;
pub const HoStep = stdlib_ho.HoStep;
pub const ho_step = stdlib_ho.ho_step;

// ==================================================================== context

/// Search statistics that TLCGet reports; the model checker keeps them current.
pub const Stats = struct {
    level: i64 = 0,
    distinct: i64 = 0,
    initial: i64 = 0,
    generated: i64 = 0,
    queue: i64 = 0,
    diameter: i64 = 0,
    duration: i64 = 0,
    worker: i64 = 0,
    traces: i64 = 0,
    sim_mode: bool = false,
    behavior_id: i64 = 0,
    distinct_values: i64 = 0,
    retries: i64 = 0,
    level_mean: i64 = 0,
    level_variance: i64 = 0,
    action_names: []const []const u8 = &.{},
    behavior_actions: []const i64 = &.{},
    total_actions: []const i64 = &.{},
};

/// What `TLCGet("config")` reports, as TLC v1.8.0's `ModelChecker.createConfig` builds it in
/// breadth-first or simulation mode.
pub const Config = struct {
    mode: []const u8 = "bfs",
    deadlock: bool = true,
    workers: i64 = 1,
    seed: i64 = 0,
    fingerprint: i64 = 0,
    install: []const u8 = "",
};

pub const PermOpEntry = struct {
    a: ValueId = none,
    b: ValueId = none,
    res: ValueId = none,
    op: u8 = 0,
};

const perm_op_cache_cap: usize = 1024;
const perm_op_cache_mask: usize = perm_op_cache_cap - 1;

/// Evaluator state the impure builtins read or write.
pub const Ctx = struct {
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    print_log: std.ArrayList(u8) = .empty,
    /// also write Print output to stderr
    echo: bool = false,
    reg_keys: std.ArrayList(ValueId) = .empty,
    reg_vals: std.ArrayList(ValueId) = .empty,
    /// Lazily allocated per-worker cache for permanent `BagAdd`/`BagRemove`/`RemoveAt`.
    op_cache: std.ArrayList(PermOpEntry) = .empty,
    op_cache_pool: usize = 0,
    op_cache_perm_len: u32 = 0,
    rng: u64 = 0x9E37_79B9_7F4A_7C15,
    /// seconds since the epoch reported by JavaTime (set by the host; 0 by default)
    java_time: i64 = 0,
    stats: Stats = .{},
    config: Config = .{},
    /// set when the last failure came from Assert (TLC reports those as assertion failures)
    assert_failed: bool = false,
    /// set by TLCSet("exit", TRUE)
    stop_requested: bool = false,
    /// true while eagerly evaluating CONSTANT overrides in setup (rejects TLCGet stats)
    in_const_setup: bool = false,
    /// current prime nesting depth (for TLCGet("level")')
    prime_depth: u32 = 0,
    /// File access for IOUtils/CSV/Json/SVG (null: the process-wide default Io).
    io: ?std.Io = null,

    pub fn init(gpa: std.mem.Allocator, pool: *ValuePool) Ctx {
        assert(pool.consistent());
        const c: Ctx = .{ .gpa = gpa, .pool = pool };
        assert(c.reg_keys.items.len == 0);
        return c;
    }

    pub fn deinit(self: *Ctx) void {
        assert(self.pool.consistent());
        assert(self.reg_keys.items.len == self.reg_vals.items.len);
        mem_util.deinit_fields(self, self.gpa);
    }

    /// Resets per-run impure context state in place (zero allocations) for prepared-model reuse.
    pub fn reset_for_reuse(self: *Ctx, base_rng: u64, base_config: Config) void {
        assert(self.pool.consistent());
        assert(base_rng != 0);
        self.print_log.clearRetainingCapacity();
        self.reg_keys.clearRetainingCapacity();
        self.reg_vals.clearRetainingCapacity();
        if (self.op_cache.items.len > 0) @memset(self.op_cache.items, .{});
        self.op_cache_perm_len = 0;
        self.rng = base_rng;
        self.stats = .{};
        self.config = base_config;
        self.assert_failed = false;
        self.stop_requested = false;
        self.in_const_setup = false;
        self.prime_depth = 0;
        self.echo = false;
    }

    pub fn random(self: *Ctx) u64 {
        assert(self.rng != 0);
        var x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        assert(self.rng != 0);
        return x *% 0x2545_F491_4F6C_DD1D;
    }
};

// ==================================================================== pure dispatch

inline fn perm_op_slot(op: u8, a: ValueId, b: ValueId) usize {
    assert(op >= 1);
    assert(a != none);
    var h: u64 = (@as(u64, op) *% 0x9E37_79B9_7F4A_7C15) ^
        (@as(u64, a) *% 0xBF58_476D_1CE4_E5B9) ^
        (@as(u64, b) *% 0x94D0_49BB_1331_11EB);
    h ^= h >> 27;
    return @intCast(h & perm_op_cache_mask);
}

fn call_perm_op(
    ctx: *Ctx,
    comptime op: u8,
    a: ValueId,
    b: ValueId,
    comptime func: fn (*ValuePool, ValueId, ValueId) Error!ValueId,
) Error!ValueId {
    const p = ctx.pool;
    assert(p.consistent());
    assert(op >= 1);
    if (ValuePool.is_scratch(a)) return func(p, a, b);
    const pb = if (ValuePool.is_scratch(b))
        (v_agg.find_perm_val(p, b) orelse return func(p, a, b))
    else
        b;
    const perm_pool = p.shared_perm_pool orelse p;
    const perm_len: u32 = @intCast(perm_pool.arenas[0].entries.items.len);
    const pool_ptr = @intFromPtr(perm_pool);
    if (ctx.op_cache_pool != pool_ptr or perm_len < ctx.op_cache_perm_len) {
        if (ctx.op_cache.items.len > 0) @memset(ctx.op_cache.items, .{});
        ctx.op_cache_pool = pool_ptr;
    }
    ctx.op_cache_perm_len = perm_len;
    const idx = perm_op_slot(op, a, pb);
    if (ctx.op_cache.items.len == perm_op_cache_cap) {
        const ent = ctx.op_cache.items[idx];
        if (ent.op == op and ent.a == a and ent.b == pb) return ent.res;
    }
    const raw = try func(p, a, pb);
    const res = v_agg.find_perm_val(p, raw) orelse raw;
    if (!ValuePool.is_scratch(res)) {
        if (ctx.op_cache.items.len == 0) {
            try ctx.op_cache.resize(ctx.gpa, perm_op_cache_cap);
            @memset(ctx.op_cache.items, .{});
        }
        ctx.op_cache.items[idx] = .{ .a = a, .b = pb, .res = res, .op = op };
    }
    return res;
}

/// Calls a constant, pure or impure builtin. Higher-order builtins go through `ho_step`.
pub fn call(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    errdefer {
        p.fault_origin = .module;
        p.fault_operator = id;
    }
    for (args) |a| assert(a != none);
    // Every builtin after `shift_r` lives in community.zig (some take no arguments).
    if (@backingInt(id) > @backingInt(Fn.shift_r)) return community.call(ctx, id, args);
    return switch (id) {
        .nat => p.mk_inf(.inf_nat),
        .int_set => p.mk_inf(.inf_int),
        .real_set => p.mk_inf(.inf_real),
        .string_set => p.mk_inf(.inf_string),
        .any_set => p.mk_inf(.any_set),
        .boolean_set => p.mk_set(&.{ p.mk_bool(false), p.mk_bool(true) }),
        .empty_bag => p.empty_tuple,
        .infinity => p.fail("TLC cannot evaluate Infinity.", .{}),
        .plus, .minus, .times, .lt, .le, .gt, .ge => arith(p, id, args[0], args[1]),
        .div_floor, .div_real, .mod_op, .pow_op, .dot_dot => arith(p, id, args[0], args[1]),
        .uminus => negate(p, args[0]),
        .cup => set_union(p, args[0], args[1]),
        .cap => set_intersect(p, args[0], args[1]),
        .set_minus => set_difference(p, args[0], args[1]),
        .concat => seq_concat(p, args[0], args[1]),
        .colon_gt => colon_gt(p, args[0], args[1]),
        .at_at => at_at(p, args[0], args[1]),
        .bag_add => call_perm_op(ctx, 1, args[0], args[1], stdlib_bags.bag_add),
        .bag_remove => call_perm_op(ctx, 2, args[0], args[1], stdlib_bags.bag_remove),
        .remove_at => call_perm_op(ctx, 3, args[0], args[1], stdlib_ext.remove_at),
        else => call_modules(ctx, id, args),
    };
}

// ==================================================================== tests

const testing = std.testing;

test {
    _ = community;
}

const T = struct {
    pools: @import("test_support.zig").TestPools,

    fn init(self: *T) !void {
        try self.pools.init();
        assert(self.pools.pool.consistent());
        assert(self.pools.ctx.pool == &self.pools.pool);
    }

    fn deinit(self: *T) void {
        assert(self.pools.pool.consistent());
        assert(self.pools.ctx.pool == &self.pools.pool);
        self.pools.deinit();
    }

    fn int(self: *T, x: i64) !ValueId {
        assert(self.pools.pool.consistent());
        assert(self.pools.ctx.pool == &self.pools.pool);
        return self.pools.pool.mk_int(x);
    }

    fn seq(self: *T, xs: []const i64) !ValueId {
        var buf: [16]ValueId = undefined;
        assert(self.pools.pool.consistent());
        assert(xs.len <= buf.len);
        for (xs, 0..) |x, k| buf[k] = try self.pools.pool.mk_int(x);
        return self.pools.pool.mk_tuple(buf[0..xs.len]);
    }

    fn set(self: *T, xs: []const i64) !ValueId {
        var buf: [16]ValueId = undefined;
        assert(self.pools.pool.consistent());
        assert(xs.len <= buf.len);
        for (xs, 0..) |x, k| buf[k] = try self.pools.pool.mk_int(x);
        return self.pools.pool.mk_set(buf[0..xs.len]);
    }

    fn callb(self: *T, name: []const u8, args: []const ValueId) !ValueId {
        assert(name.len <= std.math.maxInt(u32));
        assert(args.len <= std.math.maxInt(u32));
        const info = find(name) orelse return error.TestUnexpectedResult;
        return call(&self.pools.ctx, info.id, args);
    }

    fn expect(self: *T, v: ValueId, want: []const u8) !void {
        assert(v != none);
        assert(want.len <= std.math.maxInt(u32));
        return self.pools.expect(v, want);
    }

    /// Runs a higher-order builtin, answering its operator calls with `op`.
    fn run_ho(
        self: *T,
        name: []const u8,
        args: []const ValueId,
        op: *const fn (*T, HoCall) anyerror!ValueId,
    ) !ValueId {
        assert(name.len <= std.math.maxInt(u32));
        assert(args.len <= std.math.maxInt(u32));
        const info = find(name) orelse return error.TestUnexpectedResult;
        var st: HoState = .{ .id = info.id };
        defer st.deinit(testing.allocator);
        var last_v: ValueId = none;
        var guard: u32 = 0;
        while (guard < 10_000) : (guard += 1) {
            switch (try ho_step(&self.pools.ctx, &st, args, last_v)) {
                .done => |v| return v,
                .call => |c| last_v = try op(self, c),
            }
        }
        return error.TestUnexpectedResult;
    }
};

fn op_is_even(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return t.pools.pool.mk_bool(@mod(t.pools.pool.int_of(c.argv[0]), 2) == 0);
}

fn op_plus(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return arith(&t.pools.pool, .plus, c.argv[0], c.argv[1]);
}

fn op_minus(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return arith(&t.pools.pool, .minus, c.argv[0], c.argv[1]);
}

fn op_greater(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return arith(&t.pools.pool, .gt, c.argv[0], c.argv[1]);
}

test "Naturals and Integers: floor division, Euclidean modulus, 32-bit overflow" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;
    try testing.expectEqual(
        @as(i64, -4),
        p.int_of(try arith(p, .div_floor, try t.int(-7), try t.int(2))),
    );
    try testing.expectEqual(
        @as(i64, 1),
        p.int_of(try arith(p, .mod_op, try t.int(-7), try t.int(2))),
    );
    try testing.expectEqual(
        @as(i64, 3),
        p.int_of(try arith(p, .mod_op, try t.int(7), try t.int(4))),
    );
    try testing.expectError(error.EvalFailed, arith(p, .mod_op, try t.int(7), try t.int(0)));
    try testing.expectError(error.EvalFailed, arith(p, .div_floor, try t.int(7), try t.int(0)));
    const big = try t.int(value.tlc_int_max);
    try testing.expectError(error.EvalFailed, arith(p, .plus, big, try t.int(1)));
    try testing.expect(std.mem.indexOf(u8, p.error_text(), "Overflow") != null);
    try testing.expectEqual(
        @as(i64, 1024),
        p.int_of(try arith(p, .pow_op, try t.int(2), try t.int(10))),
    );
    try testing.expectError(error.EvalFailed, arith(p, .pow_op, try t.int(2), try t.int(40)));
    try t.expect(try arith(p, .dot_dot, try t.int(2), try t.int(4)), "2..4");
    try testing.expectEqual(@as(i64, -5), p.int_of(try negate(p, try t.int(5))));
}

test "Sequences: Len, Append, Head, Tail, SubSeq, \\o, errors" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const s = try t.seq(&.{ 1, 2, 3 });
    const p = &t.pools.pool;
    try testing.expectEqual(@as(i64, 3), p.int_of(try t.callb("Len", &.{s})));
    try t.expect(try t.callb("Append", &.{ s, try t.int(4) }), "<<1, 2, 3, 4>>");
    try testing.expectEqual(@as(i64, 1), p.int_of(try t.callb("Head", &.{s})));
    try t.expect(try t.callb("Tail", &.{s}), "<<2, 3>>");
    try t.expect(try t.callb("SubSeq", &.{ s, try t.int(2), try t.int(3) }), "<<2, 3>>");
    try t.expect(try t.callb("SubSeq", &.{ s, try t.int(3), try t.int(2) }), "<<>>");
    try testing.expectError(
        error.EvalFailed,
        t.callb("SubSeq", &.{ s, try t.int(0), try t.int(2) }),
    );
    try t.expect(try seq_concat(p, s, try t.seq(&.{9})), "<<1, 2, 3, 9>>");
    try testing.expectError(error.EvalFailed, t.callb("Head", &.{p.empty_tuple}));
    const ab = try seq_concat(p, try p.mk_str_text("ab"), try p.mk_str_text("cd"));
    try t.expect(ab, "\"abcd\"");
    try testing.expectEqual(@as(i64, 4), p.int_of(try t.callb("Len", &.{ab})));
    const nat = try t.callb("Nat", &.{});
    try testing.expect(try p.contains(try t.callb("Seq", &.{nat}), s));
}

test "FiniteSets, TLC, Bags, FiniteSetsExt, SequencesExt, Functions, Bitwise" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;
    const s = try t.set(&.{ 3, 1, 2 });
    try testing.expectEqual(@as(i64, 3), p.int_of(try t.callb("Cardinality", &.{s})));
    try testing.expectError(error.EvalFailed, t.callb("Cardinality", &.{try t.callb("Nat", &.{})}));
    try testing.expectEqual(
        @as(i64, 6),
        p.int_of(try t.callb("Cardinality", &.{try t.callb("Permutations", &.{s})})),
    );
    try testing.expectEqual(@as(i64, 6), p.int_of(try t.callb("SumSet", &.{s})));
    try testing.expectEqual(@as(i64, 3), p.int_of(try t.callb("Max", &.{s})));
    try t.expect(try t.callb("kSubset", &.{ try t.int(2), s }), "{{1, 2}, {1, 3}, {2, 3}}");
    const bag = try t.callb("SetToBag", &.{s});
    const two = try t.callb("(+)", &.{ bag, bag });
    try t.expect(two, "<<2, 2, 2>>");
    try testing.expectEqual(@as(i64, 6), p.int_of(try t.callb("BagCardinality", &.{two})));
    try t.expect(try t.callb("(-)", &.{ two, bag }), "<<1, 1, 1>>");
    const q = try t.seq(&.{ 1, 2, 3 });
    try t.expect(try t.callb("Reverse", &.{q}), "<<3, 2, 1>>");
    try t.expect(try t.callb("Cons", &.{ try t.int(0), q }), "<<0, 1, 2, 3>>");
    try t.expect(try t.callb("InsertAt", &.{ q, try t.int(2), try t.int(9) }), "<<1, 9, 2, 3>>");
    try t.expect(try t.callb("Range", &.{q}), "{1, 2, 3}");
    try t.expect(try t.callb("Print", &.{ q, try t.int(5) }), "5");
    try testing.expectEqualStrings("<<1, 2, 3>>  5\n", t.pools.ctx.print_log.items);
    try testing.expectError(error.EvalFailed, t.callb("Assert", &.{ p.mk_bool(false), q }));
    try testing.expect(t.pools.ctx.assert_failed);
    try testing.expectEqual(
        @as(i64, 4),
        p.int_of(try t.callb("&", &.{ try t.int(12), try t.int(6) })),
    );
    _ = try t.callb("TLCSet", &.{ try t.int(1), q });
    try t.expect(try t.callb("TLCGet", &.{try t.int(1)}), "<<1, 2, 3>>");
    try t.expect(
        try at_at(p, try colon_gt(p, try t.int(1), q), try colon_gt(p, try t.int(2), q)),
        "<<<<1, 2, 3>>, <<1, 2, 3>>>>",
    );
}

test "higher-order builtins run as coroutines" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const q = try t.seq(&.{ 1, 2, 3, 4 });
    try t.expect(try t.run_ho("SelectSeq", &.{ q, none }, &op_is_even), "<<2, 4>>");
    try t.expect(
        try t.run_ho("Quantify", &.{ try t.set(&.{ 1, 2, 3, 4 }), none }, &op_is_even),
        "2",
    );
    try t.expect(
        try t.run_ho("FoldSet", &.{ none, try t.int(0), try t.set(&.{ 1, 2, 3 }) }, &op_plus),
        "6",
    );
    // FoldLeft(-, 10, <<1,2>>) = (10 - 1) - 2; FoldRight(-, <<1,2>>, 10) = 1 - (2 - 10)
    try t.expect(
        try t.run_ho("FoldLeft", &.{ none, try t.int(10), try t.seq(&.{ 1, 2 }) }, &op_minus),
        "7",
    );
    try t.expect(
        try t.run_ho("FoldRight", &.{ none, try t.seq(&.{ 1, 2 }), try t.int(10) }, &op_minus),
        "9",
    );
    try t.expect(
        try t.run_ho("SortSeq", &.{ try t.seq(&.{ 2, 3, 1 }), none }, &op_greater),
        "<<3, 2, 1>>",
    );
    try t.expect(try t.run_ho("SelectInSeq", &.{ q, none }, &op_is_even), "2");
    try t.expect(try t.run_ho("SelectLastInSeq", &.{ q, none }, &op_is_even), "4");
}

test "TLCGet config and -D properties, LongestCommonPrefix" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;
    const cdot = try p.mk_str_text("-Dtlc2.tool.impl.Tool.cdot");
    try testing.expectEqual(try p.mk_str_text("true"), try t.callb("TLCGet", &.{cdot}));
    const other_d = try p.mk_str_text("-Dtlc2.tool.impl.Tool.unknown");
    try testing.expectEqual(other_d, try t.callb("TLCGet", &.{other_d}));
    try testing.expectError(error.EvalFailed, t.callb("TLCGet", &.{try p.mk_str_text("D")}));
    t.pools.ctx.config.deadlock = false;
    t.pools.ctx.config.seed = -7;
    try t.expect(
        try t.callb("TLCGet", &.{try p.mk_str_text("config")}),
        "[mode |-> \"bfs\", deadlock |-> FALSE, worker |-> 1, seed |-> \"-7\", " ++
            "fingerprint |-> \"0\", install |-> \"\"]",
    );
    var seqs = [_]ValueId{
        try t.seq(&.{ 1, 2, 3 }), try t.seq(&.{ 1, 2 }), try t.seq(&.{ 1, 2, 4 }),
    };
    try t.expect(try t.callb("LongestCommonPrefix", &.{try p.mk_set(&seqs)}), "<<1, 2>>");
    try t.expect(try t.callb("LongestCommonPrefix", &.{try p.mk_set(seqs[0..1])}), "<<1, 2, 3>>");
    seqs[1] = p.empty_tuple;
    try t.expect(try t.callb("LongestCommonPrefix", &.{try p.mk_set(seqs[0..2])}), "<<>>");
    seqs[1] = try t.seq(&.{2});
    try t.expect(try t.callb("LongestCommonPrefix", &.{try p.mk_set(seqs[0..2])}), "<<>>");
    var words = [_]ValueId{
        try p.mk_str_text("abc"), try p.mk_str_text("abd"), try p.mk_str_text("ab"),
    };
    try t.expect(try t.callb("LongestCommonPrefix", &.{try p.mk_set(&words)}), "\"ab\"");
    words[1] = try p.mk_str_text("x");
    try t.expect(try t.callb("LongestCommonPrefix", &.{try p.mk_set(words[0..2])}), "\"\"");
    const ints = try t.set(&.{ 1, 2 });
    try testing.expectError(error.EvalFailed, t.callb("LongestCommonPrefix", &.{ints}));
    const empty = try p.mk_set(&.{});
    try testing.expectError(error.EvalFailed, t.callb("LongestCommonPrefix", &.{empty}));
    const nat = try t.callb("Nat", &.{});
    try testing.expectError(error.EvalFailed, t.callb("LongestCommonPrefix", &.{nat}));
}

test "SequencesExt!BoundedSeq and SeqOf match UNION {[1..m -> S] : m \\in 0..n}" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;
    const s = try t.set(&.{ 1, 2 });
    const empty = try p.mk_set(&.{});
    try t.expect(try p.elems(try t.callb("BoundedSeq", &.{ s, try p.mk_int(0) })), "{<<>>}");
    try t.expect(
        try p.elems(try t.callb("BoundedSeq", &.{ s, try p.mk_int(1) })),
        "{<<>>, <<1>>, <<2>>}",
    );
    const b2 = try t.callb("BoundedSeq", &.{ s, try p.mk_int(2) });
    try t.expect(try p.elems(b2), "{<<>>, <<1>>, <<2>>, <<1, 1>>, <<1, 2>>, <<2, 1>>, <<2, 2>>}");
    try testing.expect(try p.value_eq(b2, try t.callb("SeqOf", &.{ s, try p.mk_int(2) })));
    try t.expect(try p.elems(try t.callb("BoundedSeq", &.{ empty, try p.mk_int(0) })), "{<<>>}");
    try t.expect(try p.elems(try t.callb("BoundedSeq", &.{ empty, try p.mk_int(2) })), "{<<>>}");
    try t.expect(try t.callb("BoundedSeq", &.{ s, try p.mk_int(-1) }), "{}");
    const b3 = try t.callb("BoundedSeq", &.{ s, try p.mk_int(3) });
    try t.expect(try t.callb("Cardinality", &.{b3}), "15");
    try testing.expect(try p.contains(b2, try t.seq(&.{ 1, 2 })));
    try testing.expect(!try p.contains(b2, try t.seq(&.{ 1, 2, 1 })));
    try testing.expectError(error.EvalFailed, t.callb("BoundedSeq", &.{ try p.mk_int(1), s }));
    try testing.expectError(error.EvalFailed, t.callb("BoundedSeq", &.{ s, s }));
}

test "zero-alloc sorted two-pointer set union, intersect, difference, and singletons" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;
    const s = try t.set(&.{ 1, 3, 5, 7 });
    const s2 = try t.set(&.{ 2, 3, 6, 7, 8 });
    const x3 = try t.set(&.{3});
    const x4 = try t.set(&.{4});
    const x0 = try t.set(&.{0});
    const x9 = try t.set(&.{9});
    const str_set = try p.mk_set(&.{try p.mk_str_text("a")});

    // Singleton no-op returns original handle with zero arena allocations.
    const before_noop = p.scratch_count();
    try testing.expectEqual(s, try set_union(p, s, x3));
    try testing.expectEqual(s, try set_union(p, x3, s));
    try testing.expectEqual(s, try set_difference(p, s, x4));
    try testing.expectEqual(x3, try set_intersect(p, s, x3));
    try testing.expectEqual(p.empty_set, try set_intersect(p, s, x4));
    try testing.expectEqual(before_noop, p.scratch_count());

    // Singleton insert/delete at start, middle, end.
    try t.expect(try set_union(p, s, x0), "{0, 1, 3, 5, 7}");
    try t.expect(try set_union(p, s, x4), "{1, 3, 4, 5, 7}");
    try t.expect(try set_union(p, s, x9), "{1, 3, 5, 7, 9}");
    try t.expect(try set_difference(p, s, x3), "{1, 5, 7}");
    try testing.expectEqual(p.empty_set, try set_difference(p, x3, x3));

    // General sorted two-pointer merge/intersect/diff.
    try t.expect(try set_union(p, s, s2), "{1, 2, 3, 5, 6, 7, 8}");
    try t.expect(try set_intersect(p, s, s2), "{3, 7}");
    try t.expect(try set_difference(p, s, s2), "{1, 5}");
    try t.expect(try set_difference(p, s2, s), "{2, 6, 8}");

    // Subset/superset identity preservation.
    const sub = try t.set(&.{ 3, 7 });
    try testing.expectEqual(s, try set_union(p, s, sub));
    try testing.expectEqual(s, try set_union(p, sub, s));
    try testing.expectEqual(sub, try set_intersect(p, s, sub));
    try testing.expectEqual(s, try set_difference(p, s, try t.set(&.{ 2, 4 })));

    // Type mismatch error parity.
    try testing.expectError(error.EvalFailed, set_union(p, s, str_set));
    try testing.expectError(error.EvalFailed, set_intersect(p, s, str_set));
    try testing.expectError(error.EvalFailed, set_difference(p, s, str_set));
}

test "wave30: IsFiniteSet and Cardinality on infinite, Seq, cap, and diff sets" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;

    const nat = try t.callb("Nat", &.{});
    const ints = try t.callb("Int", &.{});
    const strs = try t.callb("STRING", &.{});
    const s1 = try t.set(&.{1});
    const s2 = try t.set(&.{2});
    const empty = p.empty_set;

    try testing.expect(!p.bool_of(try t.callb("IsFiniteSet", &.{nat})));
    try testing.expect(!p.bool_of(try t.callb("IsFiniteSet", &.{ints})));
    try testing.expect(!p.bool_of(try t.callb("IsFiniteSet", &.{strs})));
    try testing.expect(p.bool_of(try t.callb("IsFiniteSet", &.{try p.mk_seq_set(empty)})));
    try testing.expect(!p.bool_of(try t.callb("IsFiniteSet", &.{try p.mk_seq_set(s1)})));
    const empty_diff = try p.mk_binary_set(.diff, s1, s1);
    try testing.expect(p.bool_of(try t.callb("IsFiniteSet", &.{try p.mk_seq_set(empty_diff)})));

    const nat_minus_1 = try p.mk_binary_set(.diff, nat, s1);
    const nat_minus_1_2 = try p.mk_binary_set(.diff, nat_minus_1, s2);
    const one_minus_nat = try p.mk_binary_set(.diff, s1, nat);
    const nat_cap_1 = try p.mk_binary_set(.cap, nat, s1);
    const nat_minus_int = try p.mk_binary_set(.diff, nat, ints);
    const nat_cap_int = try p.mk_binary_set(.cap, nat, ints);

    try testing.expect(!p.bool_of(try t.callb("IsFiniteSet", &.{nat_minus_1})));
    try testing.expect(!p.bool_of(try t.callb("IsFiniteSet", &.{nat_minus_1_2})));
    try testing.expect(p.bool_of(try t.callb("IsFiniteSet", &.{one_minus_nat})));
    try testing.expect(p.bool_of(try t.callb("IsFiniteSet", &.{nat_cap_1})));
    try testing.expectError(error.EvalFailed, t.callb("IsFiniteSet", &.{nat_minus_int}));
    try testing.expectError(error.EvalFailed, t.callb("IsFiniteSet", &.{nat_cap_int}));

    try testing.expectError(error.EvalFailed, t.callb("Cardinality", &.{nat}));
    try testing.expectEqualStrings(
        "Attempted to compute the number of elements in the overridden value Nat.",
        p.error_text(),
    );
    try testing.expectError(error.EvalFailed, t.callb("Cardinality", &.{ints}));
    try testing.expectEqualStrings(
        "Attempted to compute the number of elements in the overridden value Int.",
        p.error_text(),
    );
}

test "v014: lazy UNION (SUBSET S) and KSubset/membership avoid large powerset enumeration" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pools.pool;

    const iv27 = try p.mk_interval(1, 27);
    const sub27 = try p.mk_subset(iv27);
    const un27 = try big_union(p, sub27);
    try testing.expect(try p.value_eq(un27, iv27));

    const sub_empty = try p.mk_subset(p.empty_set);
    const u_empty = try big_union(p, sub_empty);
    try testing.expect(try p.value_eq(u_empty, p.empty_set));

    const iv30 = try p.mk_interval(1, 30);
    const sub30 = try p.mk_subset(iv30);
    const un30 = try big_union(p, sub30);
    try testing.expect(try p.value_eq(un30, iv30));

    // Nested SUBSET, KSubset, and non-set error parity.
    const sub_sub27 = try p.mk_subset(sub27);
    try testing.expect(try p.value_eq(try big_union(p, sub_sub27), sub27));
    try testing.expect(try p.value_eq(try big_union(p, try big_union(p, sub_sub27)), iv27));

    const ks15 = try t.callb("kSubset", &.{ try p.mk_int(15), iv30 });
    try testing.expect(try p.value_eq(try big_union(p, ks15), iv30));
    const ks0 = try t.callb("kSubset", &.{ try p.mk_int(0), iv30 });
    try testing.expect(try p.value_eq(try big_union(p, ks0), p.empty_set));
    const ks_big = try t.callb("kSubset", &.{ try p.mk_int(5), try p.mk_interval(1, 2) });
    try testing.expect(try p.value_eq(try big_union(p, ks_big), p.empty_set));

    // KSubset over SUBSET (1..27) and membership in SUBSET (SUBSET ...) stay lazy.
    const ks_sub27 = try t.callb("kSubset", &.{ try p.mk_int(2), sub27 });
    try testing.expectEqual(value.Tag.k_subset, p.tag(ks_sub27));
    try testing.expect(try p.contains(try p.mk_subset(sub30), sub27));
    try testing.expect(!try p.contains(sub_sub27, sub30));
    try testing.expect(try p.contains(sub_sub27, sub27));
    try testing.expect(try p.contains(sub30, iv27));
    try testing.expect(!try p.contains(sub27, iv30));

    // set_union_elem / set_diff_elem stay lazy for large powerset elements like SUBSET (1..30).
    const u_lazy = try set_union_elem(p, p.empty_set, sub30);
    try testing.expect(try p.contains(u_lazy, sub30));
    const d_lazy = try set_diff_elem(p, u_lazy, sub30);
    try testing.expect(try p.value_eq(d_lazy, p.empty_set));
    const s1 = try p.mk_set(&.{try p.mk_int(1)});
    const s12 = try set_union_elem(p, s1, try p.mk_int(2));
    try testing.expect(try p.value_eq(try set_diff_elem(p, s12, try p.mk_int(2)), s1));
    try testing.expectError(error.EvalFailed, set_diff_elem(p, s1, sub30));

    try testing.expectError(error.EvalFailed, big_union(p, try p.mk_int(42)));
}
