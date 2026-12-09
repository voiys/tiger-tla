//! Pure-Zig implementations of Apalache, Variants, and Option module operators.
//!
//! Covers `Apalache` (`ApaFoldSet`, `ApaFoldSeqLeft`, `MkSeq`, `SetAsFun`, `FunAsSeq`, `Repeat`,
//! `Skolem`, `Expand`, `ConstCardinality`, `Guess`, `Gen`), `Variants` (`Variant`, `VariantTag`,
//! `VariantGetUnsafe`, `VariantGetOrElse`, `VariantFilter`), and `Option` (`Some`, `None`,
//! `IsSome`, `IsNone`, `OptionGetOrElse`, `OptionMap`).
//!
//! Higher-order operators execute as zero-recursion coroutines (`ho_step`) driven by the
//! evaluator's explicit stack, matching `stdlib.zig`.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const intern = @import("intern.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const Fn = stdlib.Fn;
const Ctx = stdlib.Ctx;
const HoState = stdlib.HoState;
const HoStep = stdlib.HoStep;
const none = value.none;

/// Upper bound for `MkSeq`, `FunAsSeq`, and `Repeat` iteration counts to keep evaluation bounded.
pub const seq_len_max: i64 = 1 << 20;

/// Canonical string representation of `Variants!UNIT`.
pub const unit_value_text: []const u8 = "U_OF_UNIT";

comptime {
    assert(seq_len_max > 0 and seq_len_max <= std.math.maxInt(u32));
    assert(unit_value_text.len > 0);
}

/// Whether `id` is a first-order Apalache, Variants, or Option builtin handled by `call`.
pub fn is_pure(id: Fn) bool {
    const raw = @intFromEnum(id);
    assert(raw <= @intFromEnum(Fn.option_map));
    const ok = switch (id) {
        .apa_set_as_fun,
        .apa_fun_as_seq,
        .apa_skolem,
        .apa_expand,
        .apa_const_cardinality,
        .apa_guess,
        .apa_gen,
        .variant_mk,
        .variant_tag,
        .variant_get_unsafe,
        .variant_get_or_else,
        .variant_filter,
        .option_some,
        .option_none,
        .option_is_some,
        .option_is_none,
        .option_get_or_else,
        => true,
        else => false,
    };
    assert(!ok or raw >= @intFromEnum(Fn.apa_fold_set));
    return ok;
}

/// Whether `id` is a higher-order Apalache or Option builtin handled by `ho_step`.
pub fn is_ho(id: Fn) bool {
    const raw = @intFromEnum(id);
    assert(raw <= @intFromEnum(Fn.option_map));
    const ok = switch (id) {
        .apa_fold_set,
        .apa_fold_seq_left,
        .apa_mk_seq,
        .apa_repeat,
        .option_map,
        => true,
        else => false,
    };
    assert(!ok or raw >= @intFromEnum(Fn.apa_fold_set));
    return ok;
}

/// Dispatches first-order Apalache, Variants, and Option builtins.
pub fn call(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(is_pure(id));
    assert(args.len <= 3);
    for (args) |a| assert(a != none);
    const p = ctx.pool;
    return switch (id) {
        .apa_set_as_fun => set_as_fun(p, args[0]),
        .apa_fun_as_seq => fun_as_seq(p, args[0], args[1], args[2]),
        .apa_skolem => skolem(p, args[0]),
        .apa_expand => expand(p, args[0]),
        .apa_const_cardinality => const_cardinality(p, args[0]),
        .apa_guess => guess(p, args[0]),
        .apa_gen => gen(p, args[0]),
        .variant_mk => variant(p, args[0], args[1]),
        .variant_tag => variant_tag(p, args[0]),
        .variant_get_unsafe => variant_get_unsafe(p, args[0], args[1]),
        .variant_get_or_else => variant_get_or_else(p, args[0], args[1], args[2]),
        .variant_filter => variant_filter(p, args[0], args[1]),
        .option_some => some(p, args[0]),
        .option_none => none_val(p),
        .option_is_some => is_some(p, args[0]),
        .option_is_none => is_none(p, args[0]),
        .option_get_or_else => option_get_or_else(p, args[0], args[1]),
        else => unreachable,
    };
}

// ============================================================ Apalache pure operators

/// `Apalache!Skolem(e)`: annotation erasure returning `e`.
pub fn skolem(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    return v;
}

/// `Apalache!Expand(S)`: annotation erasure returning `S`.
pub fn expand(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    return s;
}

/// `Apalache!ConstCardinality(cardExpr)`: annotation erasure returning `cardExpr`.
pub fn const_cardinality(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    return v;
}

/// `Apalache!Gen(size)`: validates non-negative integer size; TLC erasure returns `{}`.
pub fn gen(p: *ValuePool, size_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(size_v != none);
    if (p.tag(size_v) != .int_v) {
        return p.fail("Apalache!Gen expects an integer bound.", .{});
    }
    if (p.int_of(size_v) < 0) {
        return p.fail("Apalache!Gen bound must be non-negative, got {d}.", .{p.int_of(size_v)});
    }
    return p.empty_set;
}

/// `Apalache!Guess(S)`: picks a deterministic element of non-empty finite set `S`
/// (TLC-compatible `CHOOSE x \in S : TRUE`).
pub fn guess(p: *ValuePool, set_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(set_v != none);
    if (!p.is_set(set_v)) {
        return p.fail("Apalache!Guess expects a set.", .{});
    }
    if (!p.enumerable(set_v)) {
        return p.fail("Apalache!Guess cannot enumerate an infinite set.", .{});
    }
    const es = try p.elems(set_v);
    if (p.elem_count(es) == 0) {
        return p.fail("Apalache!Guess attempted to choose from an empty set.", .{});
    }
    return p.elem_at(es, 0);
}

/// `Apalache!SetAsFun(S)`: converts a finite set of pairs `Set(<<k, v>>)` into a function.
pub fn set_as_fun(p: *ValuePool, set_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(set_v != none);
    if (!p.is_set(set_v)) {
        return p.fail("Apalache!SetAsFun expects a set of pairs.", .{});
    }
    if (!p.enumerable(set_v)) {
        return p.fail("Apalache!SetAsFun cannot enumerate an infinite set.", .{});
    }
    const es = try p.elems(set_v);
    const n = p.elem_count(es);
    if (n == 0) return p.empty_tuple;

    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    try keys.ensureTotalCapacity(p.gpa, n);
    try vals.ensureTotalCapacity(p.gpa, n);

    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const pair = p.elem_at(es, i);
        if (p.tag(pair) != .tuple or p.fcn_len(pair) != 2) {
            return p.fail("Apalache!SetAsFun element is not a 2-tuple <<k, v>>.", .{});
        }
        keys.appendAssumeCapacity(p.fcn_val_at(pair, 0));
        vals.appendAssumeCapacity(p.fcn_val_at(pair, 1));
    }
    assert(keys.items.len == n and vals.items.len == n);
    return p.mk_fcn_pairs(keys.items, vals.items);
}

/// `Apalache!FunAsSeq(fn, len, capacity)`: projects `fn` over `1..min(len, capacity)` to a tuple.
pub fn fun_as_seq(p: *ValuePool, fn_v: ValueId, len_v: ValueId, cap_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(fn_v != none and len_v != none and cap_v != none);
    if (!p.is_fcn_like(fn_v)) {
        return p.fail("Apalache!FunAsSeq first argument must be a function.", .{});
    }
    if (p.tag(len_v) != .int_v or p.tag(cap_v) != .int_v) {
        return p.fail("Apalache!FunAsSeq length and capacity must be integers.", .{});
    }
    const len_i = p.int_of(len_v);
    const cap_i = p.int_of(cap_v);
    if (cap_i < 0 or cap_i > seq_len_max) {
        return p.fail("Apalache!FunAsSeq capacity out of bounds: {d}.", .{cap_i});
    }
    if (len_i <= 0 or cap_i == 0) return p.empty_tuple;
    const count: u32 = @intCast(@min(len_i, cap_i));
    var items: std.ArrayList(ValueId) = .empty;
    defer items.deinit(p.gpa);
    try items.ensureTotalCapacity(p.gpa, count);
    var idx: u32 = 1;
    while (idx <= count) : (idx += 1) {
        const k = try p.mk_int(@intCast(idx));
        const elem = try p.fcn_apply(fn_v, k);
        items.appendAssumeCapacity(elem);
    }
    assert(items.items.len == count);
    return p.mk_tuple(items.items);
}

// ============================================================ Variants operators

/// `Variants!Variant(tagName, val)`: constructs `[ tagName |-> val ]`.
pub fn variant(p: *ValuePool, tag_v: ValueId, val_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(tag_v != none and val_v != none);
    if (p.tag(tag_v) != .str_v) {
        return p.fail("Variants!Variant tag name must be a string.", .{});
    }
    const names = [_]intern.StrId{p.str_of(tag_v)};
    const vals = [_]ValueId{val_v};
    return p.mk_record(&names, &vals);
}

/// `Variants!VariantTag(v)`: returns the single tag name of variant `v`.
pub fn variant_tag(p: *ValuePool, var_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(var_v != none);
    if (p.tag(var_v) != .record or p.fcn_len(var_v) != 1) {
        return p.fail("Variants!VariantTag expects a variant record with one tag.", .{});
    }
    const tag_v = try p.fcn_dom_at(var_v, 0);
    assert(p.tag(tag_v) == .str_v);
    return tag_v;
}

/// `Variants!VariantGetUnsafe(tagName, v)`: extracts payload when tagged `tagName`, else fails.
pub fn variant_get_unsafe(p: *ValuePool, tag_v: ValueId, var_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(tag_v != none and var_v != none);
    if (p.tag(tag_v) != .str_v) {
        return p.fail("Variants!VariantGetUnsafe tag name must be a string.", .{});
    }
    if (!p.is_fcn_like(var_v)) {
        return p.fail("Variants!VariantGetUnsafe expects a variant value.", .{});
    }
    return p.fcn_apply(var_v, tag_v);
}

/// `Variants!VariantGetOrElse(tagName, v, default)`: extracts payload or returns `default`.
pub fn variant_get_or_else(
    p: *ValuePool,
    tag_v: ValueId,
    var_v: ValueId,
    default_v: ValueId,
) Error!ValueId {
    assert(p.consistent());
    assert(tag_v != none and var_v != none and default_v != none);
    if (p.tag(tag_v) != .str_v) {
        return p.fail("Variants!VariantGetOrElse tag name must be a string.", .{});
    }
    if (!p.is_fcn_like(var_v)) {
        return p.fail("Variants!VariantGetOrElse expects a variant value.", .{});
    }
    if (try p.fcn_find(var_v, tag_v)) |idx| {
        return p.fcn_val_at(var_v, idx);
    }
    return default_v;
}

/// `Variants!VariantFilter(tagName, S)`: returns payloads of variants in `S` tagged `tagName`.
pub fn variant_filter(p: *ValuePool, tag_v: ValueId, set_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(tag_v != none and set_v != none);
    if (p.tag(tag_v) != .str_v) {
        return p.fail("Variants!VariantFilter tag name must be a string.", .{});
    }
    if (!p.is_set(set_v) or !p.enumerable(set_v)) {
        return p.fail("Variants!VariantFilter expects a finite set of variants.", .{});
    }
    const es = try p.elems(set_v);
    const n = p.elem_count(es);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const elem = p.elem_at(es, i);
        if (!p.is_fcn_like(elem)) {
            return p.fail("Variants!VariantFilter set element is not a variant.", .{});
        }
        if (try p.fcn_find(elem, tag_v)) |idx| {
            try out.append(p.gpa, p.fcn_val_at(elem, idx));
        }
    }
    assert(out.items.len <= n);
    return p.mk_set(out.items);
}

// ============================================================ Option operators

/// `Option!Some(x)`: constructs `Variant("Some", x)`.
pub fn some(p: *ValuePool, val_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(val_v != none);
    const tag_v = try p.mk_str_text("Some");
    return variant(p, tag_v, val_v);
}

/// `Option!None`: constructs `Variant("None", "U_OF_UNIT")`.
pub fn none_val(p: *ValuePool) Error!ValueId {
    assert(p.consistent());
    const tag_v = try p.mk_str_text("None");
    const unit_v = try p.mk_str_text(unit_value_text);
    const out = try variant(p, tag_v, unit_v);
    assert(p.tag(out) == .record);
    return out;
}

/// `Option!IsSome(o)`: `TRUE` iff `VariantTag(o) = "Some"`.
pub fn is_some(p: *ValuePool, opt_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(opt_v != none);
    const tag_v = try variant_tag(p, opt_v);
    return p.mk_bool(std.mem.eql(u8, p.text_of(tag_v), "Some"));
}

/// `Option!IsNone(o)`: `TRUE` iff `VariantTag(o) = "None"`.
pub fn is_none(p: *ValuePool, opt_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(opt_v != none);
    const tag_v = try variant_tag(p, opt_v);
    return p.mk_bool(std.mem.eql(u8, p.text_of(tag_v), "None"));
}

/// `Option!OptionGetOrElse(o, default)`: returns unwrapped `Some` value or `default`.
pub fn option_get_or_else(p: *ValuePool, opt_v: ValueId, default_v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(opt_v != none and default_v != none);
    const some_tag = try p.mk_str_text("Some");
    return variant_get_or_else(p, some_tag, opt_v, default_v);
}

// ============================================================ Higher-order coroutine driver

/// Executes one coroutine step for higher-order Apalache and Option builtins.
pub fn ho_step(ctx: *Ctx, st: *HoState, args: []const ValueId, last_v: ValueId) Error!HoStep {
    assert(is_ho(st.id));
    assert(args.len >= 2);
    const p = ctx.pool;
    return switch (st.id) {
        .apa_fold_set => ho_fold_set(p, st, args, last_v),
        .apa_fold_seq_left => ho_fold_seq_left(p, st, args, last_v),
        .apa_mk_seq => ho_mk_seq(p, st, args, last_v),
        .apa_repeat => ho_repeat(p, st, args, last_v),
        .option_map => ho_option_map(p, st, args, last_v),
        else => unreachable,
    };
}

fn ho_fold_set(p: *ValuePool, st: *HoState, args: []const ValueId, last_v: ValueId) Error!HoStep {
    assert(args.len == 3);
    assert(p.consistent());
    if (st.phase == 0) {
        if (!p.is_set(args[2]) or !p.enumerable(args[2])) {
            return p.fail("Apalache!ApaFoldSet expects a finite set.", .{});
        }
        st.items = try p.elems(args[2]);
        st.n = p.elem_count(st.items);
        st.acc = args[1];
        st.k = 0;
        st.phase = 1;
    } else {
        assert(last_v != none);
        st.acc = last_v;
    }
    if (st.k >= st.n) return .{ .done = st.acc };
    const elem = p.elem_at(st.items, st.k);
    st.k += 1;
    return .{ .call = .{ .op = 0, .argc = 2, .argv = .{ st.acc, elem } } };
}

fn ho_fold_seq_left(
    p: *ValuePool,
    st: *HoState,
    args: []const ValueId,
    last_v: ValueId,
) Error!HoStep {
    assert(args.len == 3);
    assert(p.consistent());
    if (st.phase == 0) {
        if (p.tag(args[2]) != .tuple) {
            return p.fail("Apalache!ApaFoldSeqLeft expects a sequence.", .{});
        }
        st.items = args[2];
        st.n = p.fcn_len(st.items);
        st.acc = args[1];
        st.k = 0;
        st.phase = 1;
    } else {
        assert(last_v != none);
        st.acc = last_v;
    }
    if (st.k >= st.n) return .{ .done = st.acc };
    const elem = p.fcn_val_at(st.items, st.k);
    st.k += 1;
    return .{ .call = .{ .op = 0, .argc = 2, .argv = .{ st.acc, elem } } };
}

fn ho_mk_seq(p: *ValuePool, st: *HoState, args: []const ValueId, last_v: ValueId) Error!HoStep {
    assert(args.len == 2);
    assert(p.consistent());
    if (st.phase == 0) {
        if (p.tag(args[0]) != .int_v) {
            return p.fail("Apalache!MkSeq expects an integer length.", .{});
        }
        const n_i = p.int_of(args[0]);
        if (n_i > seq_len_max) {
            return p.fail("Apalache!MkSeq length exceeds limit: {d}.", .{n_i});
        }
        st.n = if (n_i <= 0) 0 else @intCast(n_i);
        st.k = 0;
        st.phase = 1;
    } else {
        assert(last_v != none);
        try st.results.append(p.gpa, last_v);
    }
    if (st.k >= st.n) {
        assert(st.results.items.len == st.n);
        return .{ .done = try p.mk_tuple(st.results.items) };
    }
    st.k += 1;
    const idx_v = try p.mk_int(@intCast(st.k));
    return .{ .call = .{ .op = 1, .argc = 1, .argv = .{ idx_v, none } } };
}

fn ho_repeat(p: *ValuePool, st: *HoState, args: []const ValueId, last_v: ValueId) Error!HoStep {
    assert(args.len == 3);
    assert(p.consistent());
    if (st.phase == 0) {
        if (p.tag(args[1]) != .int_v) {
            return p.fail("Apalache!Repeat expects an integer iteration count.", .{});
        }
        const n_i = p.int_of(args[1]);
        if (n_i > seq_len_max) {
            return p.fail("Apalache!Repeat count exceeds limit: {d}.", .{n_i});
        }
        st.n = if (n_i <= 0) 0 else @intCast(n_i);
        st.acc = args[2];
        st.k = 0;
        st.phase = 1;
    } else {
        assert(last_v != none);
        st.acc = last_v;
    }
    if (st.k >= st.n) return .{ .done = st.acc };
    st.k += 1;
    const idx_v = try p.mk_int(@intCast(st.k));
    return .{ .call = .{ .op = 0, .argc = 2, .argv = .{ st.acc, idx_v } } };
}

fn ho_option_map(
    p: *ValuePool,
    st: *HoState,
    args: []const ValueId,
    last_v: ValueId,
) Error!HoStep {
    assert(args.len == 2);
    assert(p.consistent());
    if (st.phase == 0) {
        const tag_v = try variant_tag(p, args[1]);
        const tag_txt = p.text_of(tag_v);
        if (std.mem.eql(u8, tag_txt, "None")) {
            return .{ .done = try none_val(p) };
        }
        if (!std.mem.eql(u8, tag_txt, "Some")) {
            return p.fail("Option!OptionMap expects Some or None, got tag \"{s}\".", .{tag_txt});
        }
        st.phase = 1;
        const inner = p.fcn_val_at(args[1], 0);
        return .{ .call = .{ .op = 0, .argc = 1, .argv = .{ inner, none } } };
    }
    assert(last_v != none);
    return .{ .done = try some(p, last_v) };
}

// ============================================================ Unit tests

const testing = std.testing;

fn init_test_pool(gpa: std.mem.Allocator, strings: *intern.StringPool, pool: *ValuePool) !void {
    try strings.init_in_place(gpa);
    errdefer strings.deinit(gpa);
    try pool.init_in_place(gpa, strings);
    assert(pool.consistent());
    assert(strings.count() >= 0);
}

test "apalache_ops: SetAsFun, FunAsSeq, Guess, Gen, erasure ops" {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    var pool: ValuePool = undefined;
    try init_test_pool(gpa, &strings, &pool);
    defer pool.deinit();
    defer strings.deinit(gpa);

    const p1 = try pool.mk_tuple(&.{ try pool.mk_int(1), try pool.mk_str_text("a") });
    const p2 = try pool.mk_tuple(&.{ try pool.mk_int(2), try pool.mk_str_text("b") });
    const pairs = try pool.mk_set(&.{ p1, p2 });
    const fn_v = try set_as_fun(&pool, pairs);
    try testing.expectEqualStrings("a", pool.text_of(try pool.fcn_apply(fn_v, try pool.mk_int(1))));
    try testing.expectEqualStrings("b", pool.text_of(try pool.fcn_apply(fn_v, try pool.mk_int(2))));

    const seq_v = try fun_as_seq(&pool, fn_v, try pool.mk_int(2), try pool.mk_int(5));
    try testing.expectEqual(value.Tag.tuple, pool.tag(seq_v));
    try testing.expectEqual(@as(u32, 2), pool.fcn_len(seq_v));
    try testing.expectEqualStrings("a", pool.text_of(pool.fcn_val_at(seq_v, 0)));
    try testing.expectEqualStrings("b", pool.text_of(pool.fcn_val_at(seq_v, 1)));

    const num_set = try pool.mk_set(&.{ try pool.mk_int(10), try pool.mk_int(20) });
    const picked = try guess(&pool, num_set);
    try testing.expect(try pool.contains(num_set, picked));
    try testing.expectError(error.EvalFailed, guess(&pool, pool.empty_set));

    const generated = try gen(&pool, try pool.mk_int(4));
    try testing.expectEqual(pool.empty_set, generated);
    try testing.expectError(error.EvalFailed, gen(&pool, try pool.mk_int(-1)));

    try testing.expectEqual(num_set, try skolem(&pool, num_set));
    try testing.expectEqual(num_set, try expand(&pool, num_set));
    try testing.expectEqual(value.true_id, try const_cardinality(&pool, value.true_id));
}

test "apalache_ops: Variants and Option pure operators" {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    var pool: ValuePool = undefined;
    try init_test_pool(gpa, &strings, &pool);
    defer pool.deinit();
    defer strings.deinit(gpa);

    const t_a = try pool.mk_str_text("A");
    const t_b = try pool.mk_str_text("B");
    const va = try variant(&pool, t_a, try pool.mk_int(42));
    const vb = try variant(&pool, t_b, try pool.mk_str_text("hi"));

    try testing.expectEqualStrings("A", pool.text_of(try variant_tag(&pool, va)));
    try testing.expectEqualStrings("B", pool.text_of(try variant_tag(&pool, vb)));
    try testing.expectEqual(@as(i64, 42), pool.int_of(try variant_get_unsafe(&pool, t_a, va)));
    try testing.expectError(error.EvalFailed, variant_get_unsafe(&pool, t_b, va));
    try testing.expectEqual(
        @as(i64, 99),
        pool.int_of(try variant_get_or_else(&pool, t_b, va, try pool.mk_int(99))),
    );

    const va2 = try variant(&pool, t_a, try pool.mk_int(7));
    const vset = try pool.mk_set(&.{ va, vb, va2 });
    const filtered = try variant_filter(&pool, t_a, vset);
    const expected = try pool.mk_set(&.{ try pool.mk_int(7), try pool.mk_int(42) });
    try testing.expect(try pool.value_eq(filtered, expected));

    const s_val = try some(&pool, try pool.mk_int(5));
    const n_val = try none_val(&pool);
    try testing.expect(pool.bool_of(try is_some(&pool, s_val)));
    try testing.expect(!pool.bool_of(try is_some(&pool, n_val)));
    try testing.expect(pool.bool_of(try is_none(&pool, n_val)));
    try testing.expectEqual(
        @as(i64, 5),
        pool.int_of(try option_get_or_else(&pool, s_val, try pool.mk_int(0))),
    );
    try testing.expectEqual(
        @as(i64, 0),
        pool.int_of(try option_get_or_else(&pool, n_val, try pool.mk_int(0))),
    );
}

test "apalache_ops: higher-order ApaFoldSet, ApaFoldSeqLeft, MkSeq, Repeat, OptionMap" {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    var pool: ValuePool = undefined;
    try init_test_pool(gpa, &strings, &pool);
    defer pool.deinit();
    defer strings.deinit(gpa);
    var ctx = Ctx.init(gpa, &pool);
    defer ctx.deinit();

    // ApaFoldSet: sum {1, 2, 3} with base 10 -> 16 (acc first, elem second)
    {
        const s = try pool.mk_set(&.{ try pool.mk_int(1), try pool.mk_int(2), try pool.mk_int(3) });
        const args = [_]ValueId{ none, try pool.mk_int(10), s };
        var st: HoState = .{ .id = .apa_fold_set };
        defer st.deinit(gpa);
        var last: ValueId = none;
        const done = while (true) {
            switch (try ho_step(&ctx, &st, &args, last)) {
                .done => |v| break v,
                .call => |c| {
                    try testing.expectEqual(@as(u8, 2), c.argc);
                    last = try pool.mk_int(pool.int_of(c.argv[0]) * 10 + pool.int_of(c.argv[1]));
                },
            }
        };
        try testing.expectEqual(@as(i64, 10123), pool.int_of(done));
    }

    // ApaFoldSeqLeft: fold <<2, 3, 4>> starting at 1 with (acc, x) => acc * 10 + x -> 1234
    {
        const seq = try pool.mk_tuple(&.{
            try pool.mk_int(2), try pool.mk_int(3), try pool.mk_int(4),
        });
        const args = [_]ValueId{ none, try pool.mk_int(1), seq };
        var st: HoState = .{ .id = .apa_fold_seq_left };
        defer st.deinit(gpa);
        var last: ValueId = none;
        const done = while (true) {
            switch (try ho_step(&ctx, &st, &args, last)) {
                .done => |v| break v,
                .call => |c| {
                    last = try pool.mk_int(pool.int_of(c.argv[0]) * 10 + pool.int_of(c.argv[1]));
                },
            }
        };
        try testing.expectEqual(@as(i64, 1234), pool.int_of(done));
    }

    // MkSeq(4, i => i * i) -> <<1, 4, 9, 16>>
    {
        const args = [_]ValueId{ try pool.mk_int(4), none };
        var st: HoState = .{ .id = .apa_mk_seq };
        defer st.deinit(gpa);
        var last: ValueId = none;
        const done = while (true) {
            switch (try ho_step(&ctx, &st, &args, last)) {
                .done => |v| break v,
                .call => |c| {
                    const x = pool.int_of(c.argv[0]);
                    last = try pool.mk_int(x * x);
                },
            }
        };
        const expected = try pool.mk_tuple(&.{
            try pool.mk_int(1), try pool.mk_int(4), try pool.mk_int(9), try pool.mk_int(16),
        });
        try testing.expect(try pool.value_eq(done, expected));
    }

    // Repeat((acc, i) => acc + i, 5, 0) -> 15
    {
        const args = [_]ValueId{ none, try pool.mk_int(5), try pool.mk_int(0) };
        var st: HoState = .{ .id = .apa_repeat };
        defer st.deinit(gpa);
        var last: ValueId = none;
        const done = while (true) {
            switch (try ho_step(&ctx, &st, &args, last)) {
                .done => |v| break v,
                .call => |c| {
                    last = try pool.mk_int(pool.int_of(c.argv[0]) + pool.int_of(c.argv[1]));
                },
            }
        };
        try testing.expectEqual(@as(i64, 15), pool.int_of(done));
    }

    // OptionMap(x => x + 1, Some(41)) -> Some(42); OptionMap(f, None) -> None
    {
        const s_in = try some(&pool, try pool.mk_int(41));
        const args = [_]ValueId{ none, s_in };
        var st: HoState = .{ .id = .option_map };
        defer st.deinit(gpa);
        var last: ValueId = none;
        const done = while (true) {
            switch (try ho_step(&ctx, &st, &args, last)) {
                .done => |v| break v,
                .call => |c| {
                    last = try pool.mk_int(pool.int_of(c.argv[0]) + 1);
                },
            }
        };
        try testing.expect(try pool.value_eq(done, try some(&pool, try pool.mk_int(42))));

        const n_in = try none_val(&pool);
        const args2 = [_]ValueId{ none, n_in };
        var st2: HoState = .{ .id = .option_map };
        defer st2.deinit(gpa);
        const done2 = switch (try ho_step(&ctx, &st2, &args2, none)) {
            .done => |v| v,
            .call => return error.TestUnexpectedResult,
        };
        try testing.expect(try pool.value_eq(done2, n_in));
    }
}
