//! Higher-order builtins as coroutines driven by the evaluator (`ho_step`).

const std = @import("std");
const assert = std.debug.assert;
const apalache_ops = @import("apalache_ops.zig");
const community = @import("community.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const stdlib = @import("stdlib.zig");
const stdlib_args = @import("stdlib_args.zig");
const stdlib_bags = @import("stdlib_bags.zig");
const stdlib_table = @import("stdlib_table.zig");

const Ctx = stdlib.Ctx;
const arg_err = stdlib_args.arg_err;
const seq_arg = stdlib_args.seq_arg;
const set_arg = stdlib_args.set_arg;
const tuple_of = stdlib_args.tuple_of;
const bag_arg = stdlib_bags.bag_arg;
const bag_int_val = stdlib_bags.bag_int_val;
const Fn = stdlib_table.Fn;

// ==================================================================== higher-order builtins

/// Progress of one higher-order builtin call. The evaluator owns it and hands it back to
/// `ho_step` with the result of the last operator application.
pub const HoState = struct {
    id: Fn,
    phase: u32 = 0,
    k: u32 = 0,
    n: u32 = 0,
    items: ValueId = none,
    acc: ValueId = none,
    count: i64 = 0,
    results: std.ArrayList(ValueId) = .empty,
    picked: std.ArrayList(ValueId) = .empty,

    pub fn deinit(self: *HoState, gpa: std.mem.Allocator) void {
        assert(self.picked.items.len <= std.math.maxInt(u32));
        assert(self.results.items.len <= std.math.maxInt(u32));
        mem_util.deinit_fields(self, gpa);
    }
};

/// Apply argument `op` (the position of an operator parameter) to `argc` values.
pub const HoCall = struct {
    op: u8,
    argc: u8,
    argv: [2]ValueId,
};

pub const HoStep = union(enum) {
    call: HoCall,
    done: ValueId,
};

fn ho_call1(op: u8, x: ValueId) HoStep {
    assert(x != none);
    assert(op < 5);
    return .{ .call = .{ .op = op, .argc = 1, .argv = .{ x, none } } };
}

fn ho_call2(op: u8, x: ValueId, y: ValueId) HoStep {
    assert(x != none);
    assert(y != none);
    return .{ .call = .{ .op = op, .argc = 2, .argv = .{ x, y } } };
}

/// One step of a higher-order builtin. `last` is the result of the previous call (none on the
/// first step). Operator positions of `args` hold `none`.
pub fn ho_step(ctx: *Ctx, st: *HoState, args: []const ValueId, last_v: ValueId) Error!HoStep {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    assert(args.len >= 2);
    if (apalache_ops.is_ho(st.id)) return apalache_ops.ho_step(ctx, st, args, last_v);
    if (st.phase == 0) {
        try ho_begin(p, st, args);
        st.phase = 1;
    } else if (last_v != none) {
        try st.results.append(p.gpa, last_v);
    }
    return switch (st.id) {
        .select_seq, .quantify, .restrict_domain, .restrict_values => ho_map(p, st, args),
        .bag_of_all, .select_in_seq, .select_last_in_seq => ho_map(p, st, args),
        .sort_seq, .set_to_sort_seq => ho_sort(p, st),
        .fold_set, .fold_function, .fold_seq, .fold_left, .fold_right => ho_fold(p, st, args),
        .fold_function_on_set => ho_fold(p, st, args),
        .fold_bag => ho_fold_bag(p, st),
        .causal_order => ho_causal_order(p, st),
        .is_causal_order => ho_is_causal_order(p, st),
        .dot_di_graph => ho_dot_di_graph(ctx, st),
        .map_then_fold_set => ho_map_then_fold(p, st, args),
        else => p.fail("Internal error: {s} is not a higher-order builtin.", .{@tagName(st.id)}),
    };
}

/// Sets `items` (a tuple or enumerated set to walk) and the initial accumulator.
fn ho_begin(p: *ValuePool, st: *HoState, args: []const ValueId) Error!void {
    assert(st.results.items.len == 0);
    switch (st.id) {
        .select_seq, .select_in_seq, .select_last_in_seq, .sort_seq => {
            _ = try seq_arg(p, args[0], @tagName(st.id), 0);
            st.items = args[0];
        },
        .quantify, .set_to_sort_seq => st.items = try p.elems(
            try set_arg(p, args[0], @tagName(st.id), 0),
        ),
        .restrict_domain, .restrict_values => {
            if (!p.is_fcn_like(args[0])) return arg_err(p, 0, @tagName(st.id), "function", args[0]);
            st.items = args[0];
        },
        .bag_of_all => {
            try bag_arg(p, args[1], "BagOfAll");
            st.items = args[1];
        },
        .causal_order, .is_causal_order => {
            _ = try seq_arg(p, args[0], @tagName(st.id), 0);
            st.items = args[0];
        },
        .dot_di_graph => {
            const g = try community.dot_di_graph_init(p, args[0]);
            st.items = g.nodes;
            st.acc = g.edges;
        },
        else => try ho_begin_fold(p, st, args),
    }
    st.n = item_count(p, st.items);
    assert(st.items != none);
}

fn ho_begin_fold(p: *ValuePool, st: *HoState, args: []const ValueId) Error!void {
    assert(st.results.items.len == 0);
    assert(args.len >= 3);
    switch (st.id) {
        .fold_set => {
            st.items = try p.elems(try set_arg(p, args[2], "FoldSet", 2));
            st.acc = args[1];
        },
        .fold_function_on_set => {
            if (!p.is_fcn_like(args[2])) {
                return arg_err(p, 2, "FoldFunctionOnSet", "function", args[2]);
            }
            st.items = try p.elems(try set_arg(p, args[3], "FoldFunctionOnSet", 3));
            st.acc = args[1];
        },
        .fold_function, .fold_seq => {
            if (!p.is_fcn_like(args[2])) {
                return arg_err(p, 2, "FoldFunction", "function", args[2]);
            }
            st.items = args[2];
            st.acc = args[1];
        },
        .fold_left => {
            _ = try seq_arg(p, args[2], "FoldLeft", 2);
            st.items = args[2];
            st.acc = args[1];
        },
        .fold_bag => {
            if (!p.is_fcn_like(args[2])) return arg_err(p, 2, "FoldBag", "bag", args[2]);
            var k: u32 = 0;
            while (k < p.fcn_len(args[2])) : (k += 1) {
                const v = p.fcn_val_at(args[2], k);
                if (p.tag(v) != .int_v or p.int_of(v) < 0) return fold_bag_count_err(p, v, args[2]);
            }
            st.items = args[2];
            st.acc = args[1];
        },
        .fold_right => {
            _ = try seq_arg(p, args[1], "FoldRight", 1);
            st.items = args[1];
            st.acc = args[2];
        },
        .map_then_fold_set => {
            if (!p.is_set(args[4])) {
                p.msg_reset();
                try p.msg_text("Attempted to check if the non-enumerable value\n");
                try p.msg_val(args[4]);
                try p.msg_text("\nis element of\nSUBSET ");
                try p.msg_val(args[4]);
                return error.EvalFailed;
            }
            st.items = try p.elems(args[4]);
            st.acc = args[1];
        },
        else => unreachable,
    }
}

fn item_count(p: *const ValuePool, items: ValueId) u32 {
    assert(p.consistent());
    const t = p.tag(items);
    assert(t == .set_enum or t == .tuple or t == .record or t == .fcn);
    return if (t == .set_enum) p.elem_count(items) else p.fcn_len(items);
}

fn item_at(p: *const ValuePool, items: ValueId, k: u32) ValueId {
    assert(p.consistent());
    const t = p.tag(items);
    assert(k < item_count(p, items));
    return if (t == .set_enum) p.elem_at(items, k) else p.fcn_val_at(items, k);
}

/// Builtins that apply their operator to each item independently, then combine.
fn ho_map(p: *ValuePool, st: *HoState, args: []const ValueId) Error!HoStep {
    assert(p.consistent());
    assert(st.items != none);
    const k: u32 = @intCast(st.results.items.len);
    const op: u8 = if (st.id == .bag_of_all) 0 else 1;
    if (k < st.n) {
        const x = switch (st.id) {
            .restrict_domain, .bag_of_all => try p.fcn_dom_at(st.items, k),
            .select_last_in_seq => item_at(p, st.items, st.n - 1 - k),
            else => item_at(p, st.items, k),
        };
        return ho_call1(op, x);
    }
    return .{ .done = try ho_map_finish(p, st, args) };
}

fn result_bool(p: *ValuePool, st: *const HoState, k: u32) Error!bool {
    assert(p.consistent());
    assert(k < st.results.items.len);
    const r = st.results.items[k];
    if (p.tag(r) != .bool_v) {
        return p.fail_value(
            "The operator argument of a higher-order builtin must return a boolean, " ++
                "but it returned:\n",
            r,
            "",
        );
    }
    return p.bool_of(r);
}

fn ho_map_finish(p: *ValuePool, st: *HoState, args: []const ValueId) Error!ValueId {
    assert(p.consistent());
    assert(st.results.items.len == st.n);
    var keep: std.ArrayList(ValueId) = .empty;
    defer keep.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var k: u32 = 0;
    switch (st.id) {
        .select_seq => {
            while (k < st.n) : (k += 1) {
                if (try result_bool(p, st, k)) try keep.append(p.gpa, item_at(p, st.items, k));
            }
            return tuple_of(p, keep.items);
        },
        .quantify => {
            var c: i64 = 0;
            while (k < st.n) : (k += 1) c += @intFromBool(try result_bool(p, st, k));
            return p.mk_int(c);
        },
        .select_in_seq, .select_last_in_seq => {
            while (k < st.n) : (k += 1) {
                if (!try result_bool(p, st, k)) continue;
                const pos: i64 = if (st.id == .select_in_seq) k + 1 else st.n - k;
                return p.mk_int(pos);
            }
            return p.mk_int(0);
        },
        .bag_of_all => return bag_of_all_finish(p, st, args),
        else => {
            while (k < st.n) : (k += 1) {
                if (!try result_bool(p, st, k)) continue;
                try keep.append(p.gpa, try p.fcn_dom_at(st.items, k));
                try vals.append(p.gpa, p.fcn_val_at(st.items, k));
            }
            return p.mk_fcn_sorted(.scratch, keep.items, vals.items);
        },
    }
}

fn bag_of_all_finish(p: *ValuePool, st: *HoState, args: []const ValueId) Error!ValueId {
    assert(args.len == 2);
    assert(st.results.items.len == st.n);
    var ks: std.ArrayList(ValueId) = .empty;
    defer ks.deinit(p.gpa);
    var vs: std.ArrayList(ValueId) = .empty;
    defer vs.deinit(p.gpa);
    var k: u32 = 0;
    while (k < st.n) : (k += 1) {
        const key = st.results.items[k];
        const val = p.fcn_val_at(st.items, k);
        var matched = false;
        for (ks.items, 0..) |x, i| {
            if (!try p.value_eq(x, key)) continue;
            const a_c = try bag_int_val(p, vs.items[i], "BagOfAll");
            const b_c = try bag_int_val(p, val, "BagOfAll");
            const sum = a_c + b_c;
            if (sum > value.tlc_int_max or sum < value.tlc_int_min) {
                return p.fail("Overflow when computing {d}+{d}", .{ a_c, b_c });
            }
            vs.items[i] = try p.mk_int(sum);
            matched = true;
            break;
        }
        if (!matched) {
            try ks.append(p.gpa, key);
            try vs.append(p.gpa, val);
        }
    }
    return p.mk_fcn_pairs(ks.items, vs.items);
}

/// SortSeq / SetToSortSeq: ask for Op(x, y) on every ordered pair, then sort with that table.
fn ho_sort(p: *ValuePool, st: *HoState) Error!HoStep {
    assert(p.consistent());
    const n = st.n;
    assert(st.items != none);
    const k: u32 = @intCast(st.results.items.len);
    if (k < n * n) {
        const i = k / n;
        const j = k % n;
        return ho_call2(1, item_at(p, st.items, i), item_at(p, st.items, j));
    }
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(p.gpa);
    var i: u32 = 0;
    while (i < n) : (i += 1) try order.append(p.gpa, i);
    var x: usize = 1;
    while (x < order.items.len) : (x += 1) {
        const cur = order.items[x];
        var y = x;
        while (y > 0 and try pair_less(
            p,
            st,
            cur,
            order.items[y - 1],
        )) : (y -= 1) order.items[y] = order.items[y - 1];
        order.items[y] = cur;
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    for (order.items) |o| try out.append(p.gpa, item_at(p, st.items, o));
    return .{ .done = try tuple_of(p, out.items) };
}

/// x < y under the user's ordering: Op(x, y) and not Op(y, x) decides; neither means equal.
fn pair_less(p: *ValuePool, st: *const HoState, x: u32, y: u32) Error!bool {
    assert(x < st.n);
    assert(y < st.n);
    if (try result_bool(p, st, x * st.n + y)) return true;
    return false;
}

fn ho_fold(p: *ValuePool, st: *HoState, args: []const ValueId) Error!HoStep {
    assert(p.consistent());
    assert(st.items != none);
    if (st.results.items.len > 0) st.acc = st.results.items[st.results.items.len - 1];
    const k = st.k;
    if (k >= st.n) return .{ .done = st.acc };
    st.k += 1;
    return switch (st.id) {
        .fold_left => ho_call2(0, st.acc, item_at(p, st.items, k)),
        .fold_right => ho_call2(0, item_at(p, st.items, st.n - 1 - k), st.acc),
        .fold_function_on_set => ho_call2(
            0,
            try p.fcn_apply(args[2], item_at(p, st.items, k)),
            st.acc,
        ),
        else => ho_call2(0, item_at(p, st.items, k), st.acc),
    };
}

fn ho_fold_bag(p: *ValuePool, st: *HoState) Error!HoStep {
    assert(p.consistent());
    assert(st.items != none);
    if (st.results.items.len > 0) {
        st.acc = st.results.items[st.results.items.len - 1];
        st.results.clearRetainingCapacity();
    }
    while (st.count == 0) {
        if (st.k >= st.n) return .{ .done = st.acc };
        st.count = p.int_of(p.fcn_val_at(st.items, st.k));
        st.k += 1;
    }
    st.count -= 1;
    const elem = try p.fcn_dom_at(st.items, st.k - 1);
    return ho_call2(0, st.acc, elem);
}

fn fold_bag_count_err(p: *ValuePool, v: ValueId, bag: ValueId) Error {
    assert(v != none);
    assert(bag != none);
    p.msg_reset();
    try p.msg_text("Applying FoldBag to the following value,\nwhich is not an element of Nat:\n");
    try p.msg_val(v);
    try p.msg_text(" (in: ");
    if (p.is_fcn_like(bag) and p.fcn_len(bag) == 1) {
        try p.msg_val(try p.fcn_dom_at(bag, 0));
        try p.msg_text(":>");
        try p.msg_val(p.fcn_val_at(bag, 0));
    } else {
        try p.msg_val(bag);
    }
    try p.msg_text(")");
    assert(p.error_text().len > 0);
    return error.EvalFailed;
}

/// `VectorClocks!CausalOrder(log, clock(_), node(_), domain(_))`: evaluates `clock` on each log
/// entry and sorts entries in O(N log N) by vector-clock sum (strictly monotone for `<`).
fn ho_causal_order(p: *ValuePool, st: *HoState) Error!HoStep {
    assert(p.consistent());
    assert(st.items != none);
    const k: u32 = @intCast(st.results.items.len);
    if (k < st.n) return ho_call1(1, p.kid(st.items, k));
    return .{ .done = try causal_order_sort(p, st.items, st.results.items) };
}

const VcRank = struct { sum: i128, idx: u32 };

fn vc_rank_lt(_: void, a: VcRank, b: VcRank) bool {
    return if (a.sum != b.sum) a.sum < b.sum else a.idx < b.idx;
}

fn vc_sum(p: *const ValuePool, clk: ValueId) i128 {
    assert(clk != none);
    assert(p.consistent());
    if (!p.is_fcn_like(clk)) return 0;
    var sum: i128 = 0;
    var k: u32 = 0;
    while (k < p.fcn_len(clk)) : (k += 1) {
        const v = p.fcn_val_at(clk, k);
        if (p.tag(v) == .int_v) sum += p.int_of(v);
    }
    return sum;
}

fn causal_order_sort(p: *ValuePool, log: ValueId, clocks: []const ValueId) Error!ValueId {
    const n: u32 = @intCast(clocks.len);
    assert(p.fcn_len(log) == n);
    if (n <= 1) return log;
    const ranks = try p.gpa.alloc(VcRank, n);
    defer p.gpa.free(ranks);
    var i: u32 = 0;
    while (i < n) : (i += 1) ranks[i] = .{ .sum = vc_sum(p, clocks[i]), .idx = i };
    std.mem.sort(VcRank, ranks, {}, vc_rank_lt);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    for (ranks) |r| try out.append(p.gpa, p.kid(log, r.idx));
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

/// `VectorClocks!IsCausalOrder(log, clock(_))`: evaluates `clock` on each log entry once and
/// checks `\A i \in 1..n: \A j \in 1..i-1: \E d: cj[d] < ci[d]` (missing keys = 0).
fn ho_is_causal_order(p: *ValuePool, st: *HoState) Error!HoStep {
    assert(p.consistent());
    assert(st.items != none);
    if (st.n <= 1) return .{ .done = p.mk_bool(true) };
    const k: u32 = @intCast(st.results.items.len);
    if (k < st.n) return ho_call1(1, p.kid(st.items, k));
    return .{ .done = try is_causal_order_check(p, st.results.items) };
}

fn vc_find_or_add_key(p: *ValuePool, keys: *std.ArrayList(ValueId), key: ValueId) Error!u32 {
    assert(p.consistent());
    assert(key != none);
    for (keys.items, 0..) |existing, idx| {
        if (try p.value_eq(existing, key)) return @intCast(idx);
    }
    const idx: u32 = @intCast(keys.items.len);
    try keys.append(p.gpa, key);
    return idx;
}

fn vc_fill_matrix(
    p: *ValuePool,
    clocks: []const ValueId,
    keys: *std.ArrayList(ValueId),
    mat: []i64,
) Error!void {
    assert(p.consistent());
    const width = keys.items.len;
    assert(mat.len == clocks.len * width);
    @memset(mat, 0);
    for (clocks, 0..) |clk, row| {
        var k: u32 = 0;
        while (k < p.fcn_len(clk)) : (k += 1) {
            const dk = try p.fcn_dom_at(clk, k);
            const col = try vc_find_or_add_key(p, keys, dk);
            const val = p.fcn_val_at(clk, k);
            if (p.tag(val) != .int_v) {
                return p.fail_value("Vector clock entry is not an integer: ", val, "");
            }
            mat[row * width + col] = p.int_of(val);
        }
    }
}

fn vc_matrix_is_causal(mat: []const i64, n: usize, width: usize) bool {
    assert(n >= 2);
    assert(mat.len == n * width);
    var i: usize = 1;
    while (i < n) : (i += 1) {
        const ri = mat[i * width .. (i + 1) * width];
        var j: usize = 0;
        while (j < i) : (j += 1) {
            const rj = mat[j * width .. (j + 1) * width];
            var ok = false;
            for (0..width) |d| {
                if (rj[d] < ri[d]) {
                    ok = true;
                    break;
                }
            }
            if (!ok) return false;
        }
    }
    return true;
}

fn is_causal_order_check(p: *ValuePool, clocks: []const ValueId) Error!ValueId {
    assert(p.consistent());
    assert(clocks.len >= 2);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    for (clocks) |clk| {
        if (!p.is_fcn_like(clk)) return arg_err(p, 1, "IsCausalOrder", "function", clk);
        var k: u32 = 0;
        while (k < p.fcn_len(clk)) : (k += 1) {
            _ = try vc_find_or_add_key(p, &keys, try p.fcn_dom_at(clk, k));
        }
    }
    const width = keys.items.len;
    if (width == 0) return p.mk_bool(false);
    const mat = try p.gpa.alloc(i64, clocks.len * width);
    defer p.gpa.free(mat);
    try vc_fill_matrix(p, clocks, &keys, mat);
    return p.mk_bool(vc_matrix_is_causal(mat, clocks.len, width));
}

/// `GraphViz!DotDiGraph(G, vl(_), el(_))`: evaluates `vl` per node and `el` per edge, then
/// formats the DOT string with TLC's exact `FP64` node identifiers.
fn ho_dot_di_graph(ctx: *Ctx, st: *HoState) Error!HoStep {
    const p = ctx.pool;
    assert(p.consistent());
    assert(st.items != none);
    assert(st.acc != none);
    const n_nodes = st.n;
    const n_edges = item_count(p, st.acc);
    const k: u32 = @intCast(st.results.items.len);
    if (k < n_nodes) return ho_call1(1, p.kid(st.items, k));
    if (k < n_nodes + n_edges) return ho_call1(2, p.kid(st.acc, k - n_nodes));
    return .{ .done = try community.dot_di_graph_format(ctx, st.items, st.acc, st.results.items) };
}

/// MapThenFoldSet(op, base, f, choose, S): pick elements with `choose` until S is used up, then
/// fold op(f(x), acc) from the element picked last.
fn ho_map_then_fold(p: *ValuePool, st: *HoState, args: []const ValueId) Error!HoStep {
    assert(p.consistent());
    assert(args.len == 5);
    if (st.phase == 1) {
        if (st.results.items.len > 0) {
            const x = st.results.items[0];
            st.results.clearRetainingCapacity();
            try ho_remove_pick(p, st, x);
        }
        if (item_count(p, st.items) > 0) return ho_call1(3, st.items);
        st.phase = 2;
        st.k = @intCast(st.picked.items.len);
    }
    if (st.phase == 3) {
        st.acc = st.results.items[st.results.items.len - 1];
        st.results.clearRetainingCapacity();
        st.phase = 2;
    }
    if (st.phase == 4) {
        const y = st.results.items[st.results.items.len - 1];
        st.results.clearRetainingCapacity();
        st.phase = 3;
        return ho_call2(0, y, st.acc);
    }
    if (st.k == 0) return .{ .done = st.acc };
    st.k -= 1;
    st.phase = 4;
    return ho_call1(2, st.picked.items[st.k]);
}

fn ho_remove_pick(p: *ValuePool, st: *HoState, x: ValueId) Error!void {
    assert(p.consistent());
    var rest: std.ArrayList(ValueId) = .empty;
    defer rest.deinit(p.gpa);
    var found = false;
    var k: u32 = 0;
    while (k < item_count(p, st.items)) : (k += 1) {
        const y = item_at(p, st.items, k);
        if (!found and try p.value_eq(x, y)) {
            found = true;
        } else try rest.append(p.gpa, y);
    }
    if (!found) {
        return p.fail_value(
            "The choose operator of MapThenFoldSet returned\n",
            x,
            "\nwhich is not an element of the set it was applied to.",
        );
    }
    try st.picked.append(p.gpa, x);
    st.items = try p.mk_set_sorted(.scratch, rest.items);
    assert(found);
}
