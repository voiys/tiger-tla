//! Native implementations of the operators TLC runs as Java code instead of their TLA+
//! definitions: the CommunityModules overrides (`tlc2.overrides.*` in CommunityModules-deps.jar)
//! and TLC's own `TLCExt` and `Randomization` modules (`tlc2.module.*`).
//!
//! `overrides` lists which definitions of a (bundled or on-disk) community module the evaluator
//! replaces with a builtin; every other definition of the module is evaluated as written. TLC's
//! rule is the same: a Java method overrides the definition with its name in its module.
//!
//! IO operators (files, processes, the environment) go through `Ctx.io`; without one they fail.
//! Nothing here recurses: SVG trees, JSON documents and graph searches use explicit stacks.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const stdlib = @import("stdlib.zig");
const apalache_ops = @import("apalache_ops.zig");
const value = @import("value.zig");
const cbor = @import("cbor.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const Fn = stdlib.Fn;
const Ctx = stdlib.Ctx;
const none = value.none;

/// Files, processes and the environment exist only on a hosted target (not wasm/freestanding);
/// elsewhere the IO operators are compiled out and fail when called.
const hosted = builtin.target.os.tag != .freestanding and !builtin.target.cpu.arch.isWasm();

/// Bytes an IO operator reads from one file or one process stream.
const io_bytes_max: usize = 64 << 20;
/// Nesting depth of a JSON document or an SVG element tree.
const nesting_max: u32 = 1 << 16;
/// Simple paths `SimplePath` may produce.
const simple_paths_max: u32 = 1 << 22;
/// Arguments of one process an IOExec operator starts.
const argv_max: u32 = 1 << 12;

comptime {
    assert(io_bytes_max <= std.math.maxInt(u32));
    assert(nesting_max < simple_paths_max);
}

pub const Override = struct { module: []const u8, name: []const u8, id: Fn };

fn ov(module: []const u8, name: []const u8, id: Fn) Override {
    assert(module.len > 0);
    assert(name.len > 0);
    return .{ .module = module, .name = name, .id = id };
}

/// The definitions the evaluator replaces with builtins, by module. Besides TLC's Java overrides
/// this includes plain TLA+ definitions with a faster native equivalent (`Max`, `Reverse`, ...).
pub const overrides = [_]Override{
    ov("FiniteSetsExt", "FoldSet", .fold_set),
    ov("FiniteSetsExt", "SumSet", .sum_set),
    ov("FiniteSetsExt", "ProductSet", .product_set),
    ov("FiniteSetsExt", "Quantify", .quantify),
    ov("FiniteSetsExt", "kSubset", .k_subset),
    ov("FiniteSetsExt", "Max", .max),
    ov("FiniteSetsExt", "Min", .min),
    ov("Folds", "MapThenFoldSet", .map_then_fold_set),
    ov("Functions", "Restrict", .restrict),
    ov("Functions", "RestrictDomain", .restrict_domain),
    ov("Functions", "RestrictValues", .restrict_values),
    ov("Functions", "Range", .range),
    ov("Functions", "AntiFunction", .anti_function),
    ov("Functions", "IsInjective", .is_injective),
    ov("Functions", "FoldFunctionOnSet", .fold_function_on_set),
    ov("Functions", "FoldFunction", .fold_function),
    ov("SequencesExt", "ToSet", .to_set),
    ov("SequencesExt", "SetToSeq", .set_to_seq),
    ov("SequencesExt", "SetToSortSeq", .set_to_sort_seq),
    ov("SequencesExt", "SeqOf", .seq_of),
    ov("SequencesExt", "BoundedSeq", .bounded_seq),
    ov("SequencesExt", "Contains", .contains),
    ov("SequencesExt", "Reverse", .reverse),
    ov("SequencesExt", "SelectInSeq", .select_in_seq),
    ov("SequencesExt", "SelectLastInSeq", .select_last_in_seq),
    ov("SequencesExt", "InsertAt", .insert_at),
    ov("SequencesExt", "ReplaceAt", .replace_at),
    ov("SequencesExt", "RemoveAt", .remove_at),
    ov("SequencesExt", "RemoveFirst", .remove_first),
    ov("SequencesExt", "Cons", .cons),
    ov("SequencesExt", "Front", .front),
    ov("SequencesExt", "Last", .last),
    ov("SequencesExt", "IsPrefix", .is_prefix),
    ov("SequencesExt", "IsSuffix", .is_suffix),
    ov("SequencesExt", "LongestCommonPrefix", .longest_common_prefix),
    ov("SequencesExt", "FoldSeq", .fold_seq),
    ov("SequencesExt", "FoldLeft", .fold_left),
    ov("SequencesExt", "FoldRight", .fold_right),
    ov("SequencesExt", "ReplaceAllSubSeqs", .replace_all_subseqs),
    ov("BagsExt", "FoldBag", .fold_bag),
    ov("VectorClocks", "CausalOrder", .causal_order),
    ov("VectorClocks", "IsCausalOrder", .is_causal_order),
    ov("GraphViz", "DotDiGraph", .dot_di_graph),
    ov("Combinatorics", "choose", .choose_binom),
    ov("_Possible", "_Counts", .possible_counts),
    ov("Bitwise", "&", .bit_and),
    ov("Bitwise", "|", .bit_or),
    ov("Bitwise", "^^", .bit_xor),
    ov("Bitwise", "Not", .bit_not),
    ov("Bitwise", "shiftR", .shift_r),
    ov("IOUtils", "IOEnv", .io_env),
    ov("IOUtils", "IOExec", .io_exec),
    ov("IOUtils", "IOEnvExec", .io_env_exec),
    ov("IOUtils", "IOExecTemplate", .io_exec_template),
    ov("IOUtils", "IOEnvExecTemplate", .io_env_exec_template),
    ov("IOUtils", "atoi", .atoi),
    ov("IOUtils", "Serialize", .serialize_txt),
    ov("IOUtils", "Deserialize", .deserialize_txt),
    ov("IOUtils", "IOSerialize", .io_serialize),
    ov("IOUtils", "IODeserialize", .io_deserialize),
    ov("CSV", "CSVWrite", .csv_write),
    ov("CSV", "CSVWriteRecord", .csv_write_record),
    ov("CSV", "CSVRead", .csv_read),
    ov("CSV", "CSVRecords", .csv_records),
    ov("SVG", "SVGElemToString", .svg_elem_to_string),
    ov("SVG", "NodeOfRingNetwork", .node_of_ring_network),
    ov("SVG", "NodesOfDirectedMultiGraph", .nodes_of_directed_multi_graph),
    ov("SVG", "PointOnLine", .point_on_line),
    ov("Graphs", "SimplePath", .graph_simple_path),
    ov("Graphs", "AreConnectedIn", .graph_are_connected_in),
    ov("Graphs", "IsStronglyConnected", .graph_is_strongly_connected),
    ov("UndirectedGraphs", "SimplePath", .ugraph_simple_path),
    ov("UndirectedGraphs", "AreConnectedIn", .ugraph_are_connected_in),
    ov("UndirectedGraphs", "ConnectedComponents", .ugraph_connected_components),
    ov("Statistics", "ChiSquare", .chi_square),
    ov("DyadicRationals", "Reduce", .dyadic_reduce),
    ov("DyadicRationals", "Add", .dyadic_add),
    ov("DyadicRationals", "Half", .dyadic_half),
    ov("DyadicRationals", "IsDyadicRational", .dyadic_is_dyadic),
    ov("Json", "ToJson", .to_json),
    ov("Json", "ToJsonArray", .to_json_array),
    ov("Json", "ToJsonObject", .to_json_object),
    ov("Json", "JsonSerialize", .json_serialize),
    ov("Json", "JsonDeserialize", .json_deserialize),
    ov("Json", "ndJsonSerialize", .nd_json_serialize),
    ov("Json", "ndJsonDeserialize", .nd_json_deserialize),
    ov("CBOR", "ToCBOR", .to_cbor),
    ov("CBOR", "FromCBOR", .from_cbor),
    ov("CBOR", "CBORSerialize", .cbor_serialize),
    ov("CBOR", "CBORDeserialize", .cbor_deserialize),
    ov("Apalache", "MkSeq", .apa_mk_seq),
    ov("Apalache", "SetAsFun", .apa_set_as_fun),
    // Apalache!FunAsSeq, Repeat, Gen, Variants!Variant/VariantTag/VariantGetUnsafe/
    // VariantGetOrElse/VariantFilter, and Option!OptionGetOrElse keep their TLA+ definitions:
    // TLC passes arguments lazily by name and defers `[t \in {tag} |-> v]` payloads in tuples.
    ov("Apalache", "Skolem", .apa_skolem),
    ov("Apalache", "Expand", .apa_expand),
    ov("Apalache", "ConstCardinality", .apa_const_cardinality),
    ov("Apalache", "Guess", .apa_guess),
    ov("Option", "Some", .option_some),
    ov("Option", "None", .option_none),
    ov("Option", "IsSome", .option_is_some),
    ov("Option", "IsNone", .option_is_none),
    ov("Option", "OptionMap", .option_map),
};

comptime {
    @setEvalBranchQuota(overrides.len * overrides.len * 64);
    for (overrides, 0..) |a, i| {
        for (overrides[i + 1 ..]) |b| {
            const same = std.mem.eql(u8, a.module, b.module) and std.mem.eql(u8, a.name, b.name);
            assert(!same);
        }
    }
}

/// Whether some definition of module `name` is replaced by a builtin.
pub fn is_module(name: []const u8) bool {
    comptime assert(overrides.len > 0);
    assert(name.len <= std.math.maxInt(u32));
    for (overrides) |x| {
        if (std.mem.eql(u8, x.module, name)) return true;
    }
    return false;
}

/// The builtin that replaces definition `name` of module `module`, or null.
pub fn native(module: []const u8, name: []const u8) ?Fn {
    comptime assert(overrides.len > 0);
    assert(name.len > 0);
    for (overrides) |x| {
        if (std.mem.eql(u8, x.module, module) and std.mem.eql(u8, x.name, name)) return x.id;
    }
    return null;
}

/// Builtins that read or write mutable checker state or external I/O (files, processes, TLC
/// registers): never cached as constants across states. Randomization ops ARE constant-cached
/// per TLC semantics (like RandomElement).
pub fn is_impure(id: Fn) bool {
    assert(stdlib.index_of(id) < stdlib.table.len);
    const impure = switch (id) {
        .tlc_get_or_default, .possible_counts => true,
        .json_serialize, .json_deserialize, .nd_json_serialize, .nd_json_deserialize => true,
        .cbor_serialize, .cbor_deserialize => true,
        .io_exec, .io_env_exec, .io_exec_template, .io_env_exec_template => true,
        .serialize_txt, .deserialize_txt, .io_serialize, .io_deserialize => true,
        .csv_write, .csv_write_record, .csv_read, .csv_records => true,
        else => false,
    };
    assert(!impure or stdlib.table[stdlib.index_of(id)].info.kind == .impure);
    return impure;
}

// ==================================================================== dispatch

/// Calls one of the builtins of this file (stdlib dispatches every id it does not own here).
pub fn call(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(args.len <= 5);
    for (args) |a| assert(a != none);
    if (apalache_ops.is_pure(id)) return apalache_ops.call(ctx, id, args);
    const p = ctx.pool;
    return switch (id) {
        .tlc_get_or_default => tlc_get_or_default(ctx, args[0], args[1]),
        .tlc_noop, .tlc_cache => args[0],
        .tlc_model_value => tlc_model_value(p, args[0]),
        .tlc_fp => tlc_fp(p, args[0]),
        .tlc_defer => p.mk_bool(true),
        .pick_successor => pick_successor(p, args[0]),
        .counter_example => counter_example(p),
        .to_trace => to_trace(p, args[0]),
        .tlc_trace, .assert_error, .tlc_eval_definition, .tlc_get_and_set => unsupported(p, id),
        .nodes_of_directed_multi_graph => unsupported(p, id),
        .random_subset => random_subset(ctx, args[0], args[1]),
        .random_set_of_subsets => random_set_of_subsets(ctx, args[0], args[1], args[2]),
        .test_random_set_of_subsets => test_random_set_of_subsets(ctx, args),
        .atoi => atoi(p, args[0]),
        .svg_elem_to_string => svg_elem_to_string(p, args[0]),
        .node_of_ring_network => node_of_ring_network(p, args),
        .point_on_line => point_on_line(p, args[0], args[1], args[2]),
        .graph_simple_path, .ugraph_simple_path => simple_path(p, id, args[0]),
        .graph_are_connected_in, .ugraph_are_connected_in => connected_in(p, id, args),
        .graph_is_strongly_connected => strongly_connected(p, args[0]),
        .ugraph_connected_components => connected_components(p, args[0]),
        .chi_square => chi_square(p, args[0], args[1], args[2]),
        .dyadic_reduce => dyadic_reduce(p, args[0]),
        .dyadic_add => dyadic_add(p, args[0], args[1]),
        .dyadic_half => dyadic_half(p, args[0]),
        .dyadic_is_dyadic => dyadic_is_dyadic(p, args[0]),
        .choose_binom => choose_binom(p, args[0], args[1]),
        .to_cbor => to_cbor(p, args[0]),
        .from_cbor => from_cbor(p, args[0]),
        .possible_counts => possible_counts(ctx),
        else => call_io(ctx, id, args),
    };
}

const call_io = if (hosted) call_io_hosted else call_io_unhosted;

fn call_io_unhosted(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(args.len <= 5);
    assert(!hosted);
    return ctx.pool.fail(
        "{s} needs files, processes or the environment, which this target does not have.",
        .{stdlib.table[stdlib.index_of(id)].name},
    );
}

fn call_io_hosted(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(args.len <= 5);
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    return switch (id) {
        .io_env => io_env(ctx),
        .io_exec => io_exec(ctx, none, args[0], none, "IOExec"),
        .io_env_exec => io_exec(ctx, args[0], args[1], none, "IOEnvExec"),
        .io_exec_template => io_exec(ctx, none, args[0], args[1], "IOExecTemplate"),
        .io_env_exec_template => io_exec(ctx, args[0], args[1], args[2], "IOEnvExecTemplate"),
        .serialize_txt => serialize_txt(ctx, args[0], args[1], args[2]),
        .deserialize_txt => deserialize_txt(ctx, args[0], args[1]),
        .io_serialize => io_serialize(ctx, args[0], args[1], args[2]),
        .io_deserialize => io_deserialize(ctx, args[0], args[1]),
        .csv_write => csv_write(ctx, args[0], args[1], args[2]),
        .csv_write_record => csv_write_record(ctx, args),
        .csv_read => csv_read(ctx, args[0], args[1], args[2]),
        .csv_records => csv_records(ctx, args[0]),
        .json_serialize, .nd_json_serialize => json_serialize(ctx, id, args[0], args[1]),
        .json_deserialize, .nd_json_deserialize => json_deserialize(ctx, id, args[0]),
        .cbor_serialize => cbor_serialize(ctx, args[0], args[1]),
        .cbor_deserialize => cbor_deserialize(ctx, args[0]),
        else => ctx.pool.fail("Internal error: builtin {s} has no native code.", .{@tagName(id)}),
    };
}

fn unsupported(p: *ValuePool, id: Fn) Error {
    assert(p.consistent());
    const entry = stdlib.table[stdlib.index_of(id)];
    assert(entry.info.id == id);
    return p.fail(
        "The operator {s} is not supported by tiger-tla: TLC implements it with access to its " ++
            "own internals ({s}).",
        .{ entry.name, @tagName(id) },
    );
}

// ==================================================================== value helpers

fn str_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error![]const u8 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .str_v) return stdlib.arg_err(p, i, op, "string", v);
    return p.text_of(v);
}

fn name_id(p: *ValuePool, text: []const u8) Error!StrId {
    assert(text.len > 0);
    const sid = p.str_of(try p.mk_str_text(text));
    assert(std.mem.eql(u8, p.strings.get(sid), text));
    return sid;
}

/// A record from field names and values in any order.
fn record(p: *ValuePool, names: []const []const u8, vals: []const ValueId) Error!ValueId {
    assert(names.len == vals.len);
    assert(names.len > 0 and names.len <= 8);
    var ids: [8]StrId = undefined;
    for (names, 0..) |n, k| ids[k] = try name_id(p, n);
    return p.mk_record(ids[0..names.len], vals);
}

/// Field `name` of record (or string-keyed function) `rec`, or null.
fn field(p: *ValuePool, rec: ValueId, name: []const u8) Error!?ValueId {
    assert(rec != none);
    assert(name.len > 0);
    if (!p.is_fcn_like(rec)) return null;
    const sid = p.strings.lookup(name) orelse return null;
    const k = try p.fcn_find(rec, try p.mk_str(sid)) orelse return null;
    return p.fcn_val_at(rec, k);
}

fn int_field(p: *ValuePool, rec: ValueId, name: []const u8, op: []const u8) Error!i64 {
    assert(rec != none);
    assert(op.len > 0);
    const v = try field(p, rec, name) orelse none;
    if (v != none and p.tag(v) == .int_v) return p.int_of(v);
    p.msg_reset();
    try p.msg_print("{s} needs a record with an integer field {s}, but got:\n", .{ op, name });
    try p.msg_val(rec);
    return error.EvalFailed;
}

/// `[exitValue |-> code, stdout |-> out, stderr |-> err]`, as IOUtils reports a command.
fn exec_record(p: *ValuePool, code: i64, out: []const u8, err: []const u8) Error!ValueId {
    assert(out.len <= io_bytes_max);
    assert(err.len <= io_bytes_max);
    const vals = [_]ValueId{ try p.mk_int(code), try p.mk_str_text(out), try p.mk_str_text(err) };
    return record(p, &.{ "exitValue", "stdout", "stderr" }, &vals);
}

/// TLC's `toString` of a value (strings keep their quotes), appended to `out`.
fn append_value(p: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    const start = out.items.len;
    try p.format_value(v, out);
    assert(out.items.len > start);
}

/// TLC's `toUnquotedString`: a string's text, any other value's TLA+ form.
fn append_unquoted(p: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    assert(p.consistent());
    if (p.tag(v) == .str_v) return out.appendSlice(p.gpa, p.text_of(v));
    return append_value(p, v, out);
}

// ==================================================================== TLCExt

fn tlc_get_or_default(ctx: *Ctx, key: ValueId, default: ValueId) Error!ValueId {
    assert(key != none and default != none);
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    const named = p.tag(key) == .str_v and std.mem.startsWith(u8, p.text_of(key), "s:");
    if (p.tag(key) != .int_v and !named) return default;
    for (ctx.reg_keys.items, ctx.reg_vals.items) |k, v| {
        if (p.tag(k) == p.tag(key) and try p.value_eq(k, key)) return v;
    }
    return default;
}

fn tlc_model_value(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    assert(p.consistent());
    if (p.tag(v) != .str_v) return stdlib.one_arg_err(p, "ModelValue", "string", v);
    return p.mk_model(p.str_of(v));
}

/// A fingerprint of the value (TLC's FP64 differs, so the number does too).
fn tlc_fp(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    assert(p.consistent());
    const fp = (try p.value_fp(v)).fold64();
    const folded: i32 = @bitCast(@as(u32, @truncate(fp ^ (fp >> 32))));
    return p.mk_int(folded);
}

/// TLC asks on stdin whether to keep a successor whose guard is FALSE; a model checker run
/// without a terminal cannot answer, so that case is an error.
fn pick_successor(p: *ValuePool, guard: ValueId) Error!ValueId {
    assert(guard != none);
    assert(p.consistent());
    if (p.tag(guard) != .bool_v) return p.fail_value(
        "In evaluating TLCExt!PickSuccessor, a non-boolean expression was used as the " ++
            "condition of an IF:\n",
        guard,
        "",
    );
    if (p.bool_of(guard)) return p.mk_bool(true);
    return p.fail("TLCExt!PickSuccessor needs an interactive answer on stdin; tiger-tla " ++
        "does not ask.", .{});
}

/// `CounterExample` outside a violation: TLC's empty `[action |-> {}, state |-> {}]`.
fn counter_example(p: *ValuePool) Error!ValueId {
    assert(p.consistent());
    const vals = [_]ValueId{ p.empty_set, p.empty_set };
    const r = try record(p, &.{ "action", "state" }, &vals);
    assert(p.tag(r) == .record);
    return r;
}

/// `ToTrace(CE)`: the states of a counterexample record ordered by their position.
fn to_trace(p: *ValuePool, ce: ValueId) Error!ValueId {
    assert(ce != none);
    assert(p.consistent());
    const states = try field(p, ce, "state") orelse {
        return stdlib.one_arg_err(p, "ToTrace", "CounterExample", ce);
    };
    if (!p.is_set(states)) return stdlib.one_arg_err(p, "ToTrace", "CounterExample", ce);
    const c = try p.elems(states);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var k: u32 = 0;
    while (k < p.elem_count(c)) : (k += 1) {
        const pair = p.elem_at(c, k);
        if (p.tag(pair) != .tuple or p.fcn_len(pair) != 2) {
            return stdlib.one_arg_err(p, "ToTrace", "CounterExample", ce);
        }
        try out.append(p.gpa, p.kid(pair, 1));
    }
    return p.mk_tuple(out.items);
}

// ==================================================================== Randomization

fn finite_set_arg(p: *ValuePool, s: ValueId, op: []const u8, i: u32) Error!ValueId {
    assert(s != none);
    assert(op.len > 0);
    if (!p.is_set(s) or !p.enumerable(s)) return stdlib.arg_err(p, i, op, "a finite set", s);
    return p.elems(s);
}

/// `RandomSubset(k, S)`: k distinct elements of S picked uniformly without materializing S.
/// When k >= |S|, returns S (or {} if S is empty), matching TLC's Randomization.java.
fn random_subset(ctx: *Ctx, kv: ValueId, s: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(kv != none and s != none);
    if (p.tag(kv) != .int_v) return stdlib.arg_err(p, 0, "RandomSubset", "nonnegative integer", kv);
    const k = p.int_of(kv);
    if (k < 0) return p.fail(
        "Attempted to apply the operator overridden by the Java method\n" ++
            "public static tlc2.value.impl.Value " ++
            "tlc2.module.Randomization.RandomSubset(" ++
            "tlc2.value.impl.Value,tlc2.value.impl.Value)," ++
            "\nbut it produced the following error:\n{d}",
        .{k},
    );
    if (!p.is_set(s) or !p.enumerable(s)) {
        return stdlib.arg_err(p, 1, "RandomSubset", "a finite set", s);
    }
    const n = try p.set_size(s);
    if (k == 0 or n == 0) return p.empty_set;
    if (k >= n) return s;
    const ku: u32 = @intCast(k);
    if (n == std.math.maxInt(i64)) return random_subset_huge(ctx, ku, s);
    return random_subset_floyd(ctx, ku, @intCast(n), s);
}

fn random_subset_floyd(ctx: *Ctx, k: u32, n: u64, s: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(k > 0 and k < n);
    var picked: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer picked.deinit(p.gpa);
    try picked.ensureTotalCapacity(p.gpa, k);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try out.ensureTotalCapacity(p.gpa, k);
    var j: u64 = n - k;
    while (j < n) : (j += 1) {
        const t = ctx.random() % (j + 1);
        const chosen = if (picked.contains(t)) j else t;
        try picked.put(p.gpa, chosen, {});
        out.appendAssumeCapacity(try p.lazy_index_at(s, chosen));
    }
    assert(out.items.len == k);
    return p.mk_set(out.items);
}

fn random_subset_huge(ctx: *Ctx, k: u32, s: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(k > 0);
    assert(p.enumerable(s));
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var seen: std.AutoHashMapUnmanaged(value.Fp128, void) = .empty;
    defer seen.deinit(p.gpa);
    var tries: u64 = 0;
    while (out.items.len < k and tries < @as(u64, k) * 64 + 1024) : (tries += 1) {
        const v = try p.lazy_sample(s, &ctx.rng);
        const fp = try p.value_fp(v);
        if ((try seen.getOrPut(p.gpa, fp)).found_existing) continue;
        try out.append(p.gpa, v);
    }
    return p.mk_set(out.items);
}

/// `Combinatorics!choose(n, k)`: exact binomial without factorial overflow.
fn choose_binom(p: *ValuePool, nv: ValueId, kv: ValueId) Error!ValueId {
    assert(nv != none and kv != none);
    const n = try stdlib.int_arg(p, nv, "choose", 0);
    const k = try stdlib.int_arg(p, kv, "choose", 1);
    if (n < 0) return stdlib.arg_err(p, 0, "choose", "natural number", nv);
    if (k < 0 or k > n) return p.mk_int(0);
    const c = value.binomial(n, @intCast(k));
    assert(c >= 0);
    return p.check_int(c, "choose({d}, {d})", .{ n, k });
}

/// `_Possible!_Counts`: current map of `_POSSIBLE` predicate names to hit counts.
fn possible_counts(ctx: *Ctx) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    const key = try p.mk_str_text("s:_possible");
    for (ctx.reg_keys.items, ctx.reg_vals.items) |k, v| {
        if (p.tag(k) == .str_v and try p.value_eq(k, key)) return v;
    }
    assert(p.consistent());
    return p.empty_tuple;
}

/// `RandomSetOfSubsets(k, n, S)`: up to k random subsets of S, each element kept with
/// probability n / Cardinality(S) (duplicates collapse, as in TLC).
fn random_set_of_subsets(ctx: *Ctx, kv: ValueId, nv: ValueId, s: ValueId) Error!ValueId {
    const p = ctx.pool;
    const op = "RandomSetOfSubsets";
    assert(kv != none and nv != none and s != none);
    if (p.tag(kv) != .int_v or p.int_of(kv) < 0) {
        return stdlib.arg_err(p, 0, op, "nonnegative integer", kv);
    }
    if (p.tag(nv) != .int_v or p.int_of(nv) < 0) {
        return stdlib.arg_err(p, 1, op, "nonnegative integer", nv);
    }
    const c = try finite_set_arg(p, s, op, 2);
    const size = p.elem_count(c);
    const picks = p.int_of(kv);
    if (size < 31 and picks > (@as(i64, 1) << @intCast(size))) return p.fail(
        "The first argument of {s} should be a nonnegative integer that is smaller than the " ++
            "subset's size of 2^{d}, but instead it is:\n{d}",
        .{ op, size, picks },
    );
    if (size < p.int_of(nv)) return stdlib.arg_err(p, 1, op, "nonnegative integer in range " ++
        "0..Cardinality(S)", nv);
    const n: u64 = @intCast(p.int_of(nv));
    var subsets: std.ArrayList(ValueId) = .empty;
    defer subsets.deinit(p.gpa);
    var members: std.ArrayList(ValueId) = .empty;
    defer members.deinit(p.gpa);
    var pick: i64 = 0;
    while (pick < picks) : (pick += 1) {
        members.clearRetainingCapacity();
        var i: u32 = 0;
        while (i < size) : (i += 1) {
            if (ctx.random() % size < n) try members.append(p.gpa, p.elem_at(c, i));
        }
        try subsets.append(p.gpa, try p.mk_set(members.items));
    }
    assert(subsets.items.len == picks);
    return p.mk_set(subsets.items);
}

fn test_random_set_of_subsets(ctx: *Ctx, args: []const ValueId) Error!ValueId {
    assert(args.len == 3);
    const p = ctx.pool;
    var sizes: [5]ValueId = undefined;
    for (&sizes) |*x| {
        const t = try random_set_of_subsets(ctx, args[0], args[1], args[2]);
        x.* = try p.mk_int(p.elem_count(try p.elems(t)));
    }
    assert(p.consistent());
    return p.mk_tuple(&sizes);
}

// ==================================================================== IOUtils

/// Java's `Integer.parseInt`, as IOUtils!atoi applies it.
fn atoi(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    assert(p.consistent());
    if (p.tag(v) == .str_v) {
        const text = p.text_of(v);
        // Java accepts one optional sign and decimal digits only (Zig would also take `1_0`).
        const signed = text.len > 0 and (text[0] == '+' or text[0] == '-');
        const digits = text[@intFromBool(signed)..];
        var ok = digits.len > 0;
        for (digits) |c| ok = ok and std.ascii.isDigit(c);
        if (ok) {
            if (std.fmt.parseInt(i32, text, 10)) |n| return p.mk_int(n) else |_| {}
        }
    }
    return stdlib.one_arg_err(p, "atoi", "string", v);
}

/// The Io for file access: the host's, else the process-wide one Zig's start code set up
/// (an evaluator built without `init_in_place_io` still reads and writes files).
fn io_of(ctx: *Ctx, op: []const u8) Error!std.Io {
    comptime assert(hosted);
    assert(op.len > 0);
    return ctx.io orelse std.Io.Threaded.global_single_threaded.io();
}

/// The process environment that Zig's start code recorded (main's own Io may not carry it).
fn environ_map(gpa: std.mem.Allocator) ?std.process.Environ.Map {
    comptime assert(hosted);
    const t = std.Options.debug_threaded_io orelse return null;
    const env = t.environ.process_environ;
    const map = std.process.Environ.createMap(env, gpa) catch return null;
    assert(map.count() <= std.math.maxInt(u32));
    return map;
}

/// `IOEnv`: the environment as a record from variable names to strings.
fn io_env(ctx: *Ctx) Error!ValueId {
    const p = ctx.pool;
    assert(p.consistent());
    var map = environ_map(p.gpa) orelse return p.fail("IOEnv: the process environment " ++
        "is not available on this platform.", .{});
    defer map.deinit();
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var it = map.iterator();
    while (it.next()) |entry| {
        try keys.append(p.gpa, try p.mk_str_text(entry.key_ptr.*));
        try vals.append(p.gpa, try p.mk_str_text(entry.value_ptr.*));
    }
    assert(keys.items.len == map.count());
    return p.mk_fcn_pairs(keys.items, vals.items);
}

/// Java's `String.format` for the specifiers TLC's IO operators meet: `%s`, `%S`, `%n$s`, `%%`
/// and `%n` (every argument is already a string).
fn java_format(
    p: *ValuePool,
    template: []const u8,
    params: []const []const u8,
    out: *std.ArrayList(u8),
) Error!void {
    assert(params.len <= argv_max);
    var next: usize = 0;
    var i: usize = 0;
    while (i < template.len) : (i += 1) {
        const c = template[i];
        if (c != '%') {
            try out.append(p.gpa, c);
            continue;
        }
        if (i + 1 >= template.len) return p.fail("Bad format string \"{s}\".", .{template});
        var j = i + 1;
        while (j < template.len and std.ascii.isDigit(template[j])) j += 1;
        var index: ?usize = null;
        if (j > i + 1 and j < template.len and template[j] == '$') {
            index = std.fmt.parseInt(usize, template[i + 1 .. j], 10) catch null;
            j += 1;
        } else j = i + 1;
        if (j >= template.len) return p.fail("Bad format string \"{s}\".", .{template});
        switch (template[j]) {
            '%' => try out.append(p.gpa, '%'),
            'n' => try out.append(p.gpa, '\n'),
            's', 'S' => {
                const k = if (index) |x| x -| 1 else blk: {
                    next += 1;
                    break :blk next - 1;
                };
                if (k >= params.len or index == @as(?usize, 0)) return p.fail(
                    "Format specifier '{s}' has no argument.",
                    .{template[i .. j + 1]},
                );
                const start = out.items.len;
                try out.appendSlice(p.gpa, params[k]);
                const text = out.items[start..];
                if (template[j] == 'S') _ = std.ascii.upperString(text, text);
            },
            else => return p.fail(
                "Unsupported format specifier '{s}' in \"{s}\".",
                .{ template[i .. j + 1], template },
            ),
        }
        i = j;
    }
    assert(i >= template.len);
}

/// The strings of sequence `seq` (`IOExec`'s command): every element must be a string.
fn string_items(
    p: *ValuePool,
    seq: ValueId,
    op: []const u8,
    out: *std.ArrayList([]const u8),
) Error!void {
    assert(seq != none);
    assert(op.len > 0);
    if (p.tag(seq) != .tuple and seq != p.empty_tuple) {
        return stdlib.one_arg_err(p, op, "sequence", seq);
    }
    const n = if (seq == p.empty_tuple) 0 else p.fcn_len(seq);
    if (n > argv_max) return p.fail("{s}: more than {d} arguments.", .{ op, argv_max });
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const item = p.kid(seq, k);
        if (p.tag(item) != .str_v) return stdlib.one_arg_err(p, op, "sequence", item);
        try out.append(p.gpa, p.text_of(item));
    }
}

/// IOExec, IOEnvExec, IOExecTemplate and IOEnvExecTemplate: runs a command (each template
/// element formatted with `params`), with `env` (a record, or none) added to the environment.
fn io_exec(
    ctx: *Ctx,
    env: ValueId,
    cmd: ValueId,
    params: ValueId,
    op: []const u8,
) Error!ValueId {
    const p = ctx.pool;
    assert(cmd != none);
    assert(op.len > 0);
    _ = try io_of(ctx, op);
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const argv = try exec_argv(p, a, cmd, params, op);
    var map = environ_map(a) orelse std.process.Environ.Map.init(a);
    if (env != none) try add_env(p, env, op, &map);
    // The host's Io may not be able to spawn processes (main's single-threaded one has no
    // allocator), so a process gets an Io of its own, with the environment to search PATH.
    const parent: std.process.Environ = if (std.Options.debug_threaded_io) |t|
        t.environ.process_environ
    else
        .empty;
    var threaded = std.Io.Threaded.init(p.gpa, .{ .async_limit = .nothing, .environ = parent });
    defer threaded.deinit();
    const run = std.process.run(a, threaded.io(), .{
        .argv = argv,
        .environ_map = &map,
        .stdout_limit = .limited(io_bytes_max),
        .stderr_limit = .limited(io_bytes_max),
    }) catch |err| return p.fail(
        "{s}: Cannot run program \"{s}\": {s}",
        .{ op, argv[0], @errorName(err) },
    );
    const code: i64 = switch (run.term) {
        .exited => |c| c,
        .signal => |sig| 128 + @as(i64, @backingInt(sig)),
        .stopped => |sig| 128 + @as(i64, @backingInt(sig)),
        .unknown => |u| u,
    };
    return exec_record(p, code, run.stdout, run.stderr);
}

/// The command line of an IOExec operator in `a` (copied: string pool text moves when the pool
/// grows), each element formatted with `params` when there are any.
fn exec_argv(
    p: *ValuePool,
    a: std.mem.Allocator,
    cmd: ValueId,
    params: ValueId,
    op: []const u8,
) Error![]const []const u8 {
    assert(cmd != none);
    assert(op.len > 0);
    var items: std.ArrayList([]const u8) = .empty;
    defer items.deinit(p.gpa);
    try string_items(p, cmd, op, &items);
    if (items.items.len == 0) return p.fail("{s}: the sequence is empty.", .{op});
    var values: std.ArrayList([]const u8) = .empty;
    defer values.deinit(p.gpa);
    if (params != none) try string_items(p, params, op, &values);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    const argv = try a.alloc([]const u8, items.items.len);
    for (items.items, argv) |item, *arg| {
        text.clearRetainingCapacity();
        if (params == none) {
            try text.appendSlice(p.gpa, item);
        } else try java_format(p, item, values.items, &text);
        arg.* = try a.dupe(u8, text.items);
    }
    return argv;
}

/// Adds the fields of record `env` to `map` (values as TLC's `toUnquotedString`).
fn add_env(p: *ValuePool, env: ValueId, op: []const u8, map: *std.process.Environ.Map) Error!void {
    assert(env != none);
    assert(op.len > 0);
    if (p.tag(env) != .record) return stdlib.one_arg_err(p, op, "record", env);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    var k: u32 = 0;
    while (k < p.fcn_len(env)) : (k += 1) {
        text.clearRetainingCapacity();
        try append_unquoted(p, p.fcn_val_at(env, k), &text);
        try map.put(p.strings.get(p.kid(env, k)), text.items);
    }
}

const WriteMode = enum { truncate, append, create_new, overwrite };

/// Why writing or reading `path` failed, as the Java exception TLC reports would read.
fn java_io_error(
    p: *ValuePool,
    err: anyerror,
    path: []const u8,
    out: *std.ArrayList(u8),
) Error!void {
    assert(p.consistent());
    const start = out.items.len;
    const text = switch (err) {
        error.FileNotFound => "java.nio.file.NoSuchFileException: ",
        error.PathAlreadyExists => "java.nio.file.FileAlreadyExistsException: ",
        error.AccessDenied, error.PermissionDenied => "java.nio.file.AccessDeniedException: ",
        else => "java.io.IOException: ",
    };
    try out.appendSlice(p.gpa, text);
    try out.appendSlice(p.gpa, path);
    if (std.mem.eql(u8, text, "java.io.IOException: ")) {
        try out.print(p.gpa, " ({s})", .{@errorName(err)});
    }
    assert(out.items.len > start);
}

/// Writes `bytes` to `path` (relative to the working directory, as for TLC's JVM).
fn write_file(io: std.Io, path: []const u8, bytes: []const u8, mode: WriteMode) !void {
    if (path.len == 0) return error.FileNotFound;
    assert(path.len > 0);
    assert(bytes.len <= std.math.maxInt(u32));
    const dir = std.Io.Dir.cwd();
    var file = switch (mode) {
        .truncate => try dir.createFile(io, path, .{ .truncate = true }),
        .append, .overwrite => try dir.createFile(io, path, .{ .truncate = false }),
        .create_new => try dir.createFile(io, path, .{ .exclusive = true }),
    };
    defer file.close(io);
    const offset: u64 = if (mode == .append) try file.length(io) else 0;
    try file.writePositionalAll(io, bytes, offset);
}

fn read_file(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    if (path.len == 0) return error.FileNotFound;
    assert(path.len > 0);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(io_bytes_max));
    assert(bytes.len <= io_bytes_max);
    return bytes;
}

/// The Java `StandardOpenOption`s of IOUtils!Serialize as one write mode.
fn open_mode(p: *ValuePool, options: ValueId) Error!?WriteMode {
    assert(options != none);
    if (options == p.empty_tuple) return .truncate;
    if (p.tag(options) != .tuple) return null;
    var truncate = false;
    var append = false;
    var create_new = false;
    var k: u32 = 0;
    while (k < p.fcn_len(options)) : (k += 1) {
        const o = p.kid(options, k);
        if (p.tag(o) != .str_v) return null;
        const t = p.text_of(o);
        if (std.mem.eql(u8, t, "TRUNCATE_EXISTING")) truncate = true;
        if (std.mem.eql(u8, t, "APPEND")) append = true;
        if (std.mem.eql(u8, t, "CREATE_NEW")) create_new = true;
    }
    assert(k == p.fcn_len(options));
    if (create_new) return .create_new;
    if (append) return .append;
    return if (truncate) .truncate else .overwrite;
}

fn utf8_charset(text: []const u8) bool {
    assert(text.len <= std.math.maxInt(u32));
    const names = [_][]const u8{ "UTF-8", "UTF8", "US-ASCII", "ASCII" };
    for (names) |n| {
        assert(n.len > 0);
        if (std.ascii.eqlIgnoreCase(n, text)) return true;
    }
    return false;
}

fn latin1_charset(text: []const u8) bool {
    assert(text.len <= std.math.maxInt(u32));
    const names = [_][]const u8{ "ISO-8859-1", "ISO8859-1", "ISO8859_1", "LATIN1", "LATIN-1" };
    for (names) |n| {
        assert(n.len > 0);
        if (std.ascii.eqlIgnoreCase(n, text)) return true;
    }
    return false;
}

fn latin1_to_utf8(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    assert(raw.len <= io_bytes_max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, raw.len);
    for (raw) |b| {
        if (b < 0x80) {
            try out.append(gpa, b);
        } else {
            try out.append(gpa, 0xC0 | (b >> 6));
            try out.append(gpa, 0x80 | (b & 0x3F));
        }
    }
    assert(out.items.len >= raw.len);
    return out.toOwnedSlice(gpa);
}

/// `Serialize(payload, path, [format |-> "TXT", charset |-> c, openOptions |-> o])`.
fn serialize_txt(ctx: *Ctx, payload: ValueId, path: ValueId, opts: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(payload != none and path != none and opts != none);
    const io = try io_of(ctx, "Serialize");
    const bad = "Serialize error invalid parameters: ";
    const format = try field(p, opts, "format") orelse return exec_record(p, 1, "", bad);
    if (p.tag(format) != .str_v or !std.mem.eql(u8, p.text_of(format), "TXT")) {
        return p.fail("Serialize: only the \"TXT\" format is supported (TLC falls back to " ++
            "the TLA+ definition, which it cannot evaluate).", .{});
    }
    const charset = try field(p, opts, "charset") orelse return exec_record(p, 1, "", bad);
    const options = try field(p, opts, "openOptions") orelse return exec_record(p, 1, "", bad);
    const mode = try open_mode(p, options);
    const types_ok = p.tag(payload) == .str_v and p.tag(path) == .str_v and
        p.tag(charset) == .str_v and mode != null;
    if (!types_ok) return exec_record(p, 1, "", bad ++ "java.lang.ClassCastException");
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(p.gpa);
    try msg.appendSlice(p.gpa, "Serialize error writing to the file: ");
    if (!utf8_charset(p.text_of(charset))) {
        try msg.print(p.gpa, "java.nio.charset.UnsupportedCharsetException: {s}", .{
            p.text_of(charset),
        });
        return exec_record(p, 1, "", msg.items);
    }
    assert(p.text_of(path).len <= std.math.maxInt(u32));
    write_file(io, p.text_of(path), p.text_of(payload), mode.?) catch |err| {
        try java_io_error(p, err, p.text_of(path), &msg);
        return exec_record(p, 1, "", msg.items);
    };
    return exec_record(p, 0, "Finish writing to the file with success!", "");
}

// ==================================================================== VOS binary IO

const VosHandle = union(enum) { empty, val: ValueId, str: StrId };

const VosReader = struct {
    data: []const u8,
    pos: usize = 0,

    fn read_u8(self: *VosReader, p: *ValuePool) Error!u8 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        if (self.pos >= self.data.len) {
            return p.fail("IODeserialize: unexpected end of stream.", .{});
        }
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn read_u16(self: *VosReader, p: *ValuePool) Error!u16 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        if (self.pos + 2 > self.data.len) {
            return p.fail("IODeserialize: unexpected end of stream.", .{});
        }
        const v = std.mem.readInt(u16, self.data[self.pos..][0..2], .big);
        self.pos += 2;
        return v;
    }

    fn read_i32(self: *VosReader, p: *ValuePool) Error!i32 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        if (self.pos + 4 > self.data.len) {
            return p.fail("IODeserialize: unexpected end of stream.", .{});
        }
        const v = std.mem.readInt(i32, self.data[self.pos..][0..4], .big);
        self.pos += 4;
        return v;
    }

    fn read_nat(self: *VosReader, p: *ValuePool) Error!u32 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        const hi: i16 = @bitCast(try self.read_u16(p));
        if (hi >= 0) return @intCast(hi);
        const lo: u16 = try self.read_u16(p);
        const full: i32 = (@as(i32, hi) << 16) | @as(i32, lo);
        if (full > 0) return p.fail("IODeserialize: invalid nat.", .{});
        return @intCast(-@as(i64, full));
    }

    fn read_unique_str(self: *VosReader, p: *ValuePool) Error![]const u8 {
        assert(self.pos <= self.data.len);
        assert(p.consistent());
        _ = try self.read_i32(p);
        _ = try self.read_i32(p);
        const n = try self.read_i32(p);
        if (n < 0 or self.pos + @as(usize, @intCast(n)) > self.data.len) {
            return p.fail("IODeserialize: invalid string length.", .{});
        }
        const slice = self.data[self.pos..][0..@intCast(n)];
        self.pos += @intCast(n);
        return slice;
    }
};

const VosFrameKind = enum { tuple, set_enum, record, fcn_int, fcn_pairs };

const VosFrame = struct {
    kind: VosFrameKind,
    handle: u32,
    rem: u32,
    base: usize,
    kbase: usize,
    lo: i32 = 0,
    expect_val: bool = false,
};

fn vos_alloc_handle(gpa: std.mem.Allocator, hs: *std.ArrayList(VosHandle)) Error!u32 {
    assert(hs.items.len <= std.math.maxInt(u32));
    const idx: u32 = @intCast(hs.items.len);
    try hs.append(gpa, .empty);
    assert(hs.items.len == idx + 1);
    return idx;
}

fn vos_read_start(
    p: *ValuePool,
    r: *VosReader,
    hs: *std.ArrayList(VosHandle),
    frames: *std.ArrayList(VosFrame),
    vals: *std.ArrayList(ValueId),
    keys: *std.ArrayList(StrId),
) Error!?ValueId {
    assert(r.pos <= r.data.len);
    assert(p.consistent());
    const tag = try r.read_u8(p);
    switch (tag) {
        0 => return p.mk_bool((try r.read_u8(p)) != 0),
        1 => return try p.mk_int(try r.read_i32(p)),
        3 => {
            const txt = try r.read_unique_str(p);
            const v = try p.mk_str_text(txt);
            const h = try vos_alloc_handle(p.gpa, hs);
            hs.items[h] = .{ .val = v };
            return v;
        },
        23 => {
            const lo = try r.read_i32(p);
            const hi = try r.read_i32(p);
            return try p.mk_interval(lo, hi);
        },
        26 => {
            const h = try r.read_nat(p);
            if (h >= hs.items.len or hs.items[h] != .val) {
                return p.fail("IODeserialize: invalid value handle {d}.", .{h});
            }
            return hs.items[h].val;
        },
        4, 5, 7, 9 => {
            if (frames.items.len >= nesting_max) {
                return p.fail("IODeserialize: too deeply nested.", .{});
            }
            try vos_push_container(p, r, tag, hs, frames, vals.items.len, keys.items.len);
            return null;
        },
        else => return p.fail("IODeserialize: unsupported value tag {d}.", .{tag}),
    }
}

fn vos_push_container(
    p: *ValuePool,
    r: *VosReader,
    tag: u8,
    hs: *std.ArrayList(VosHandle),
    frames: *std.ArrayList(VosFrame),
    base: usize,
    kbase: usize,
) Error!void {
    assert(tag == 4 or tag == 5 or tag == 7 or tag == 9);
    const h = try vos_alloc_handle(p.gpa, hs);
    if (tag == 7) {
        const n = try r.read_nat(p);
        try frames.append(p.gpa, .{
            .kind = .tuple,
            .handle = h,
            .rem = n,
            .base = base,
            .kbase = kbase,
        });
    } else if (tag == 5 or tag == 4) {
        const raw = try r.read_i32(p);
        const n: u32 = @intCast(@abs(@as(i64, raw)));
        const k: VosFrameKind = if (tag == 5) .set_enum else .record;
        try frames.append(p.gpa, .{
            .kind = k,
            .handle = h,
            .rem = n,
            .base = base,
            .kbase = kbase,
        });
    } else {
        const n = try r.read_nat(p);
        const fkind = try r.read_u8(p);
        if (fkind == 0) {
            const lo = try r.read_i32(p);
            _ = try r.read_i32(p);
            try frames.append(p.gpa, .{
                .kind = .fcn_int,
                .handle = h,
                .rem = n,
                .base = base,
                .kbase = kbase,
                .lo = lo,
            });
        } else {
            try frames.append(p.gpa, .{
                .kind = .fcn_pairs,
                .handle = h,
                .rem = n * 2,
                .base = base,
                .kbase = kbase,
            });
        }
    }
    assert(frames.items.len > 0);
}

fn vos_finish_frame(
    p: *ValuePool,
    f: VosFrame,
    hs: *std.ArrayList(VosHandle),
    vals: *std.ArrayList(ValueId),
    keys: *std.ArrayList(StrId),
) Error!ValueId {
    assert(f.handle < hs.items.len);
    const vs = vals.items[f.base..];
    const v: ValueId = switch (f.kind) {
        .tuple => try p.mk_tuple(vs),
        .set_enum => try p.mk_set(vs),
        .record => blk: {
            const ks = keys.items[f.kbase..];
            assert(ks.len == vs.len);
            break :blk try p.mk_record(ks, vs);
        },
        .fcn_int => blk: {
            var doms: std.ArrayList(ValueId) = .empty;
            defer doms.deinit(p.gpa);
            for (0..vs.len) |i| {
                try doms.append(p.gpa, try p.mk_int(@as(i64, f.lo) + @as(i64, @intCast(i))));
            }
            break :blk try p.mk_fcn_pairs(doms.items, vs);
        },
        .fcn_pairs => blk: {
            var doms: std.ArrayList(ValueId) = .empty;
            defer doms.deinit(p.gpa);
            var rngs: std.ArrayList(ValueId) = .empty;
            defer rngs.deinit(p.gpa);
            var i: usize = 0;
            while (i + 1 < vs.len) : (i += 2) {
                try doms.append(p.gpa, vs[i]);
                try rngs.append(p.gpa, vs[i + 1]);
            }
            break :blk try p.mk_fcn_pairs(doms.items, rngs.items);
        },
    };
    vals.shrinkRetainingCapacity(f.base);
    keys.shrinkRetainingCapacity(f.kbase);
    hs.items[f.handle] = .{ .val = v };
    assert(v != none);
    return v;
}

fn vos_read_rec_key(p: *ValuePool, r: *VosReader, hs: *std.ArrayList(VosHandle)) Error!StrId {
    assert(r.pos <= r.data.len);
    const b = try r.read_u8(p);
    if (b == 26) {
        const h = try r.read_nat(p);
        if (h >= hs.items.len) return p.fail("IODeserialize: invalid string handle {d}.", .{h});
        return switch (hs.items[h]) {
            .str => |s| s,
            .val => |v| if (p.tag(v) == .str_v) p.get(v).a else p.fail(
                "IODeserialize: expected string handle.",
                .{},
            ),
            .empty => p.fail("IODeserialize: empty string handle.", .{}),
        };
    }
    const h = try vos_alloc_handle(p.gpa, hs);
    const txt = try r.read_unique_str(p);
    const sid = try p.strings.intern(p.gpa, txt);
    hs.items[h] = .{ .str = sid };
    assert(sid != intern.invalid_id);
    return sid;
}

fn vos_decode(p: *ValuePool, bytes: []const u8) Error!ValueId {
    assert(p.consistent());
    var r: VosReader = .{ .data = bytes };
    var hs: std.ArrayList(VosHandle) = .empty;
    defer hs.deinit(p.gpa);
    var frames: std.ArrayList(VosFrame) = .empty;
    defer frames.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var keys: std.ArrayList(StrId) = .empty;
    defer keys.deinit(p.gpa);
    if (try vos_read_start(p, &r, &hs, &frames, &vals, &keys)) |v| return v;
    while (frames.items.len > 0) {
        const top = &frames.items[frames.items.len - 1];
        if (top.rem == 0) {
            const f = frames.pop().?;
            const v = try vos_finish_frame(p, f, &hs, &vals, &keys);
            if (frames.items.len == 0) return v;
            try vals.append(p.gpa, v);
            continue;
        }
        if (top.kind == .record and !top.expect_val) {
            try keys.append(p.gpa, try vos_read_rec_key(p, &r, &hs));
            top.expect_val = true;
        }
        top.rem -= 1;
        top.expect_val = false;
        if (try vos_read_start(p, &r, &hs, &frames, &vals, &keys)) |v| {
            try vals.append(p.gpa, v);
        }
    }
    assert(frames.items.len == 0);
    return p.fail("IODeserialize: empty value stream.", .{});
}

fn vos_put_u16(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: u16) Error!void {
    assert(out.items.len <= io_bytes_max);
    var b: [2]u8 = undefined;
    std.mem.writeInt(u16, &b, v, .big);
    try out.appendSlice(gpa, &b);
    assert(out.items.len >= 2);
}

fn vos_put_i32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: i32) Error!void {
    assert(out.items.len <= io_bytes_max);
    var b: [4]u8 = undefined;
    std.mem.writeInt(i32, &b, v, .big);
    try out.appendSlice(gpa, &b);
    assert(out.items.len >= 4);
}

fn vos_put_nat(gpa: std.mem.Allocator, out: *std.ArrayList(u8), n: u32) Error!void {
    assert(n <= std.math.maxInt(i32));
    if (n <= std.math.maxInt(i16)) {
        try vos_put_u16(gpa, out, @intCast(n));
        return;
    }
    const neg: i32 = -@as(i32, @intCast(n));
    try vos_put_i32(gpa, out, neg);
    assert(out.items.len >= 4);
}

fn vos_put_unique_str(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    text: []const u8,
) Error!void {
    assert(text.len <= std.math.maxInt(i32));
    try vos_put_i32(gpa, out, -1);
    try vos_put_i32(gpa, out, 0);
    try vos_put_i32(gpa, out, @intCast(text.len));
    try out.appendSlice(gpa, text);
    assert(out.items.len >= text.len + 12);
}

const VosWriteItem = union(enum) { val: ValueId, key: StrId };

fn vos_encode(p: *ValuePool, root: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(p.consistent());
    assert(root != none);
    var stack: std.ArrayList(VosWriteItem) = .empty;
    defer stack.deinit(p.gpa);
    try stack.append(p.gpa, .{ .val = root });
    while (stack.pop()) |item| {
        if (item == .key) {
            try out.append(p.gpa, 3);
            try vos_put_unique_str(p.gpa, out, p.strings.get(item.key));
            continue;
        }
        try vos_encode_val(p, item.val, out, &stack);
    }
}

fn vos_encode_val(
    p: *ValuePool,
    v0: ValueId,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(VosWriteItem),
) Error!void {
    assert(v0 != none);
    assert(p.consistent());
    const v = if ((p.is_set(v0) and p.tag(v0) != .interval and p.tag(v0) != .set_enum) or
        p.is_raw_set(v0))
        try p.elems(v0)
    else
        v0;
    const e = p.get(v);
    switch (e.tag) {
        .bool_v => try out.appendSlice(p.gpa, &.{ 0, if (e.i != 0) 1 else 0 }),
        .int_v => {
            try out.append(p.gpa, 1);
            try vos_put_i32(p.gpa, out, @intCast(e.i));
        },
        .str_v => {
            try out.append(p.gpa, 3);
            try vos_put_unique_str(p.gpa, out, p.text_of(v));
        },
        .interval => {
            try out.append(p.gpa, 23);
            try vos_put_i32(p.gpa, out, @intCast(e.i));
            try vos_put_i32(p.gpa, out, @intCast(p.interval_hi(v)));
        },
        .tuple, .set_enum, .record, .fcn => try vos_encode_compound(p, v, e, out, stack),
        else => return p.fail_value("IOSerialize: cannot serialize value ", v, ""),
    }
}

fn vos_encode_compound(
    p: *ValuePool,
    v: ValueId,
    e: value.Entry,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(VosWriteItem),
) Error!void {
    assert(v != none);
    assert(e.tag == .tuple or e.tag == .set_enum or e.tag == .record or e.tag == .fcn);
    var k: u32 = e.n;
    switch (e.tag) {
        .tuple => {
            try out.append(p.gpa, 7);
            try vos_put_nat(p.gpa, out, e.n);
            while (k > 0) : (k -= 1) try stack.append(p.gpa, .{ .val = p.kid(v, k - 1) });
        },
        .set_enum => {
            try out.append(p.gpa, 5);
            try vos_put_i32(p.gpa, out, -@as(i32, @intCast(e.n)));
            while (k > 0) : (k -= 1) try stack.append(p.gpa, .{ .val = p.kid(v, k - 1) });
        },
        .record => {
            try out.append(p.gpa, 4);
            try vos_put_i32(p.gpa, out, -@as(i32, @intCast(e.n)));
            while (k > 0) : (k -= 1) {
                try stack.append(p.gpa, .{ .val = p.kid(v, e.n + k - 1) });
                try stack.append(p.gpa, .{ .key = p.kid(v, k - 1) });
            }
        },
        .fcn => {
            try out.append(p.gpa, 9);
            try vos_put_nat(p.gpa, out, e.n);
            try out.append(p.gpa, 1);
            while (k > 0) : (k -= 1) {
                try stack.append(p.gpa, .{ .val = p.kid(v, e.n + k - 1) });
                try stack.append(p.gpa, .{ .val = p.kid(v, k - 1) });
            }
        },
        else => unreachable,
    }
}

fn gzip_decompress(p: *ValuePool, raw: []const u8) Error![]u8 {
    assert(p.consistent());
    assert(raw.len <= io_bytes_max);
    const win = try p.gpa.alloc(u8, std.compress.flate.max_window_len);
    defer p.gpa.free(win);
    var in_r = std.Io.Reader.fixed(raw);
    var dec = std.compress.flate.Decompress.init(&in_r, .gzip, win);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(p.gpa);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = dec.reader.readSliceShort(&chunk) catch {
            return p.fail("IODeserialize: gzip decompression failed.", .{});
        };
        if (n == 0) break;
        if (out.items.len + n > io_bytes_max) {
            return p.fail("IODeserialize: decompressed data exceeds limit.", .{});
        }
        try out.appendSlice(p.gpa, chunk[0..n]);
    }
    return out.toOwnedSlice(p.gpa);
}

fn gzip_compress(gpa: std.mem.Allocator, raw: []const u8) Error![]u8 {
    assert(raw.len <= io_bytes_max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x1f, 0x8b, 0x08, 0, 0, 0, 0, 0, 0, 0xff });
    var off: usize = 0;
    while (true) {
        const rem = raw.len - off;
        const n: u16 = @intCast(@min(rem, 65535));
        const last = (off + n == raw.len);
        try out.append(gpa, if (last) 1 else 0);
        var hdr: [4]u8 = undefined;
        std.mem.writeInt(u16, hdr[0..2], n, .little);
        std.mem.writeInt(u16, hdr[2..4], ~n, .little);
        try out.appendSlice(gpa, &hdr);
        try out.appendSlice(gpa, raw[off..][0..n]);
        off += n;
        if (last) break;
    }
    var trl: [8]u8 = undefined;
    std.mem.writeInt(u32, trl[0..4], std.hash.Crc32.hash(raw), .little);
    std.mem.writeInt(u32, trl[4..8], @truncate(raw.len), .little);
    try out.appendSlice(gpa, &trl);
    assert(out.items.len >= 18);
    return out.toOwnedSlice(gpa);
}

fn io_serialize(ctx: *Ctx, val: ValueId, path_v: ValueId, compress_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(val != none and path_v != none and compress_v != none);
    const io = try io_of(ctx, "IOSerialize");
    if (p.tag(path_v) != .str_v) {
        return p.fail_value("IOSerialize path must be a string, got ", path_v, "");
    }
    if (p.tag(compress_v) != .bool_v) {
        return p.fail_value("IOSerialize compress flag must be BOOLEAN, got ", compress_v, "");
    }
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(p.gpa);
    try vos_encode(p, val, &raw);
    const compress = p.bool_of(compress_v);
    const payload = if (compress) try gzip_compress(p.gpa, raw.items) else raw.items;
    defer if (compress) p.gpa.free(payload);
    write_file(io, p.text_of(path_v), payload, .truncate) catch |err| {
        return p.fail("IOSerialize failed on {s}: {s}", .{ p.text_of(path_v), @errorName(err) });
    };
    return p.mk_bool(true);
}

fn io_deserialize(ctx: *Ctx, path_v: ValueId, compress_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none and compress_v != none);
    const io = try io_of(ctx, "IODeserialize");
    if (p.tag(path_v) != .str_v) {
        return p.fail_value("IODeserialize path must be a string, got ", path_v, "");
    }
    if (p.tag(compress_v) != .bool_v) {
        return p.fail_value("IODeserialize compress flag must be BOOLEAN, got ", compress_v, "");
    }
    const raw = read_file(io, p.gpa, p.text_of(path_v)) catch |err| {
        return p.fail("IODeserialize failed on {s}: {s}", .{ p.text_of(path_v), @errorName(err) });
    };
    defer p.gpa.free(raw);
    const compress = p.bool_of(compress_v);
    const data = if (compress) try gzip_decompress(p, raw) else raw;
    defer if (compress) p.gpa.free(data);
    return vos_decode(p, data);
}

/// `Deserialize(path, [format |-> "TXT", charset |-> c])`.
fn deserialize_txt(ctx: *Ctx, path: ValueId, opts: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path != none and opts != none);
    const io = try io_of(ctx, "Deserialize");
    const bad = "Deserialize error invalid parameters: ";
    const format = try field(p, opts, "format") orelse return exec_record(p, 1, "", bad);
    if (p.tag(format) != .str_v or !std.mem.eql(u8, p.text_of(format), "TXT")) {
        return p.fail("Deserialize: only the \"TXT\" format is supported (TLC falls back to " ++
            "the TLA+ definition, which it cannot evaluate).", .{});
    }
    const charset = try field(p, opts, "charset") orelse return exec_record(p, 1, "", bad);
    if (p.tag(path) != .str_v or p.tag(charset) != .str_v) {
        return exec_record(p, 1, "", bad ++ "java.lang.ClassCastException");
    }
    var msg: std.ArrayList(u8) = .empty;
    defer msg.deinit(p.gpa);
    try msg.appendSlice(p.gpa, "Deserialize error reading from the file: ");
    const cs_name = p.text_of(charset);
    const is_latin1 = latin1_charset(cs_name);
    if (!utf8_charset(cs_name) and !is_latin1) {
        try msg.print(p.gpa, "java.nio.charset.UnsupportedCharsetException: {s}", .{cs_name});
        return exec_record(p, 1, "", msg.items);
    }
    const bytes = read_file(io, p.gpa, p.text_of(path)) catch |err| {
        try java_io_error(p, err, p.text_of(path), &msg);
        return exec_record(p, 1, "", msg.items);
    };
    defer p.gpa.free(bytes);
    assert(bytes.len <= io_bytes_max);
    if (is_latin1) {
        const text = try latin1_to_utf8(p.gpa, bytes);
        defer p.gpa.free(text);
        return exec_record(p, 0, text, "");
    }
    return exec_record(p, 0, bytes, "");
}

// ==================================================================== CSV

/// `CSVWrite(template, params, path)`: appends `String.format(template, params)` and a newline
/// (each parameter in its TLA+ form, strings quoted).
fn csv_write(ctx: *Ctx, template: ValueId, params: ValueId, path: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(template != none and params != none and path != none);
    const io = try io_of(ctx, "CSVWrite");
    const tmpl = try str_arg(p, template, "CSVWrite", 0);
    const file = try str_arg(p, path, "CSVWrite", 2);
    if (p.tag(params) != .tuple and params != p.empty_tuple) {
        return stdlib.one_arg_err(p, "CSVWrite", "sequence", params);
    }
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    var texts: std.ArrayList([]const u8) = .empty;
    defer texts.deinit(p.gpa);
    const n = if (params == p.empty_tuple) 0 else p.fcn_len(params);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        var one: std.ArrayList(u8) = .empty;
        defer one.deinit(p.gpa);
        try append_value(p, p.kid(params, k), &one);
        try texts.append(p.gpa, try arena.allocator().dupe(u8, one.items));
    }
    var line: std.ArrayList(u8) = .empty;
    defer line.deinit(p.gpa);
    try java_format(p, tmpl, texts.items, &line);
    try line.append(p.gpa, '\n');
    try append_or_fail(p, io, file, line.items, "CSVWrite");
    assert(line.items.len > 0);
    return p.mk_bool(true);
}

fn append_or_fail(
    p: *ValuePool,
    io: std.Io,
    path: []const u8,
    bytes: []const u8,
    op: []const u8,
) Error!void {
    assert(op.len > 0);
    assert(bytes.len > 0);
    if (path.len == 0) return p.fail("{s}: the file name is empty.", .{op});
    write_file(io, path, bytes, .append) catch |err| {
        var msg: std.ArrayList(u8) = .empty;
        defer msg.deinit(p.gpa);
        try java_io_error(p, err, path, &msg);
        return p.fail("{s} failed: {s}", .{ op, msg.items });
    };
}

/// `CSVWriteRecord(record, delim, headers, path)`.
fn csv_write_record(ctx: *Ctx, args: []const ValueId) Error!ValueId {
    assert(args.len == 4);
    const p = ctx.pool;
    const io = try io_of(ctx, "CSVWriteRecord");
    const rec = args[0];
    if (p.tag(rec) != .record) return stdlib.one_arg_err(p, "CSVWriteRecord", "record", rec);
    const delim = try str_arg(p, args[1], "CSVWriteRecord", 1);
    const headers = try stdlib.bool_arg(p, args[2], "CSVWriteRecord", 2);
    const path = try str_arg(p, args[3], "CSVWriteRecord", 3);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    const n = p.fcn_len(rec);
    if (headers) {
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            if (k > 0) try text.appendSlice(p.gpa, delim);
            try text.appendSlice(p.gpa, p.strings.get(p.kid(rec, k)));
        }
        try text.append(p.gpa, '\n');
    }
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (k > 0) try text.appendSlice(p.gpa, delim);
        try append_value(p, p.fcn_val_at(rec, k), &text);
    }
    try text.append(p.gpa, '\n');
    assert(text.items.len > 0);
    try append_or_fail(p, io, path, text.items, "CSVWriteRecord");
    return p.mk_bool(true);
}

/// `CSVRead(columns, delim, path)`: one record per line, fields named by `columns`; `<<>>` when
/// the file does not exist.
fn csv_read(ctx: *Ctx, columns: ValueId, delim_v: ValueId, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(columns != none and delim_v != none and path_v != none);
    const io = try io_of(ctx, "CSVRead");
    var arena = std.heap.ArenaAllocator.init(p.gpa);
    defer arena.deinit();
    // Copies: the cells interned below may move the string pool's text.
    const names = try exec_argv(p, arena.allocator(), columns, none, "CSVRead");
    const delim = try arena.allocator().dupe(u8, try str_arg(p, delim_v, "CSVRead", 1));
    const path = try arena.allocator().dupe(u8, try str_arg(p, path_v, "CSVRead", 2));
    if (delim.len == 0) return p.fail("CSVRead: the delimiter is empty.", .{});
    const bytes = read_file(io, p.gpa, path) catch |err| switch (err) {
        error.FileNotFound => return p.empty_tuple,
        else => return p.fail("CSVRead failed on {s}: {s}", .{ path, @errorName(err) }),
    };
    defer p.gpa.free(bytes);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(p.gpa);
    var ids: std.ArrayList(StrId) = .empty;
    defer ids.deinit(p.gpa);
    for (names) |n| try ids.append(p.gpa, try name_id(p, n));
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        if (lines.peek() == null and raw.len == 0) break;
        const line = std.mem.trimEnd(u8, raw, "\r");
        vals.clearRetainingCapacity();
        var cells = std.mem.splitSequence(u8, line, delim);
        while (cells.next()) |cell| try vals.append(p.gpa, try p.mk_str_text(cell));
        if (vals.items.len != ids.items.len or ids.items.len == 0) return p.fail(
            "CSVRead: a line of {s} has {d} fields, but {d} columns are named.",
            .{ path, vals.items.len, ids.items.len },
        );
        try rows.append(p.gpa, try p.mk_record(ids.items, vals.items));
    }
    assert(rows.items.len <= bytes.len + 1);
    return p.mk_tuple(rows.items);
}

/// `CSVRecords(path)`: the number of lines of the file (0 when it does not exist).
fn csv_records(ctx: *Ctx, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none);
    const io = try io_of(ctx, "CSVRecords");
    const path = try str_arg(p, path_v, "CSVRecords", 0);
    const bytes = read_file(io, p.gpa, path) catch |err| switch (err) {
        error.FileNotFound => return p.mk_int(0),
        else => return p.fail("CSVRecords failed on {s}: {s}", .{ path, @errorName(err) }),
    };
    defer p.gpa.free(bytes);
    var lines: i64 = @intCast(std.mem.count(u8, bytes, "\n"));
    if (bytes.len > 0 and bytes[bytes.len - 1] != '\n') lines += 1;
    assert(bytes.len == 0 or lines >= 1);
    return p.mk_int(lines);
}

// ==================================================================== Json

/// `JsonSerialize(path, v)` writes `ToJson(v)`; `ndJsonSerialize(path, seq)` one `ToJson` line
/// per element.
fn json_serialize(ctx: *Ctx, id: Fn, path_v: ValueId, v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(id == .json_serialize or id == .nd_json_serialize);
    assert(path_v != none and v != none);
    const op: []const u8 = if (id == .json_serialize) "JsonSerialize" else "ndJsonSerialize";
    const io = try io_of(ctx, op);
    // A copy: `to_json` interns its result, which may move the string pool's text.
    const path = try p.gpa.dupe(u8, try str_arg(p, path_v, op, 0));
    defer p.gpa.free(path);
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(p.gpa);
    if (id == .json_serialize) {
        if (!p.is_fcn_like(v)) return stdlib.arg_err(p, 1, op, "sequence or record", v);
        try text.appendSlice(p.gpa, p.text_of(try stdlib.to_json(p, v, .to_json)));
    } else {
        if (p.tag(v) != .tuple and v != p.empty_tuple) {
            return stdlib.arg_err(p, 1, op, "sequence", v);
        }
        const n = if (v == p.empty_tuple) 0 else p.fcn_len(v);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            try text.appendSlice(p.gpa, p.text_of(try stdlib.to_json(p, p.kid(v, k), .to_json)));
            try text.append(p.gpa, '\n');
        }
    }
    if (std.fs.path.dirname(path)) |parent| mem_util.ensure_dir_path(io, parent) catch {};
    write_file(io, path, text.items, .truncate) catch |err| {
        return p.fail("{s} failed on {s}: {s}", .{ op, path, @errorName(err) });
    };
    return p.mk_bool(true);
}

/// `JsonDeserialize(path)` / `ndJsonDeserialize(path)` (one document per non-blank line).
fn json_deserialize(ctx: *Ctx, id: Fn, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(id == .json_deserialize or id == .nd_json_deserialize);
    const op: []const u8 = if (id == .json_deserialize) "JsonDeserialize" else "ndJsonDeserialize";
    const io = try io_of(ctx, op);
    const path = try str_arg(p, path_v, op, 0);
    const bytes = read_file(io, p.gpa, path) catch |err| {
        return p.fail("{s} failed on {s}: {s}", .{ op, path, @errorName(err) });
    };
    defer p.gpa.free(bytes);
    if (id == .json_deserialize) return json_parse(p, bytes);
    var docs: std.ArrayList(ValueId) = .empty;
    defer docs.deinit(p.gpa);
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        try docs.append(p.gpa, try json_parse(p, line));
    }
    assert(docs.items.len <= bytes.len);
    return p.mk_tuple(docs.items);
}

// ==================================================================== CBOR

fn to_cbor(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    try cbor.encode_bytes(p, v, "ToCBOR", &bytes);
    const elems = try p.gpa.alloc(ValueId, bytes.items.len);
    defer p.gpa.free(elems);
    for (bytes.items, 0..) |b, i| elems[i] = try p.mk_int(b);
    return p.mk_tuple(elems);
}

fn cbor_extract_bytes(p: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!bool {
    assert(p.consistent());
    assert(v != none);
    const e = p.get(v);
    if (e.tag == .tuple) {
        try out.ensureUnusedCapacity(p.gpa, e.n);
        for (p.kids_slice(v)[0..e.n]) |el| {
            const ee = p.get(el);
            if (ee.tag != .int_v or ee.i < 0 or ee.i > 255) return false;
            out.appendAssumeCapacity(@intCast(ee.i));
        }
        return true;
    }
    if (e.tag == .record and e.n == 0) return true;
    if (e.tag == .fcn) {
        if (e.n == 0) return true;
        try out.resize(p.gpa, e.n);
        var seen = try p.gpa.alloc(bool, e.n);
        defer p.gpa.free(seen);
        @memset(seen, false);
        const dom = p.kids_slice(v)[0..e.n];
        const rng = p.kids_slice(v)[e.n .. 2 * e.n];
        for (dom, rng) |dk, rv| {
            const de = p.get(dk);
            const re = p.get(rv);
            if (de.tag != .int_v or de.i < 1 or de.i > e.n) return false;
            if (re.tag != .int_v or re.i < 0 or re.i > 255) return false;
            const pos: usize = @intCast(de.i - 1);
            if (seen[pos]) return false;
            seen[pos] = true;
            out.items[pos] = @intCast(re.i);
        }
        return true;
    }
    return false;
}

fn from_cbor(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    if (!try cbor_extract_bytes(p, v, &bytes)) {
        return stdlib.one_arg_err(p, "FromCBOR", "sequence of integers in 0..255", v);
    }
    return cbor.decode_bytes(p, bytes.items, "FromCBOR");
}

fn cbor_serialize(ctx: *Ctx, path_v: ValueId, v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none and v != none);
    const io = try io_of(ctx, "CBORSerialize");
    if (p.tag(path_v) != .str_v) {
        return stdlib.arg_err(p, 0, "CBORSerialize", "string", path_v);
    }
    const path = try p.gpa.dupe(u8, p.text_of(path_v));
    defer p.gpa.free(path);
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    // Encode the entire value before touching the filesystem so refused values leave files intact.
    try cbor.encode_bytes(p, v, "CBORSerialize", &bytes);
    if (std.fs.path.dirname(path)) |parent| mem_util.ensure_dir_path(io, parent) catch {};
    write_file(io, path, bytes.items, .truncate) catch |err| {
        return p.fail("CBORSerialize could not write {s}: {s}.", .{ path, @errorName(err) });
    };
    return p.mk_bool(true);
}

fn cbor_deserialize(ctx: *Ctx, path_v: ValueId) Error!ValueId {
    const p = ctx.pool;
    assert(path_v != none);
    const io = try io_of(ctx, "CBORDeserialize");
    if (p.tag(path_v) != .str_v) {
        return stdlib.one_arg_err(p, "CBORDeserialize", "string", path_v);
    }
    const path = try p.gpa.dupe(u8, p.text_of(path_v));
    defer p.gpa.free(path);
    const bytes = read_file(io, p.gpa, path) catch |err| {
        if (err == error.FileNotFound) {
            return p.fail("CBORDeserialize could not read {s}: the file does not exist.", .{path});
        }
        return p.fail("CBORDeserialize could not read {s}: {s}.", .{ path, @errorName(err) });
    };
    defer p.gpa.free(bytes);
    const prefix = try std.fmt.allocPrint(p.gpa, "CBORDeserialize could not read {s}", .{path});
    defer p.gpa.free(prefix);
    return cbor.decode_bytes(p, bytes, prefix);
}

// ---------------------------------------------------------------- JSON reader

/// A JSON document as Gson reads it for `tlc2.overrides.Json`: arrays become tuples, objects
/// records, numbers 32-bit integers (`getAsInt`), and `null` is an error.
const JsonReader = struct {
    p: *ValuePool,
    text: []const u8,
    pos: usize = 0,
    /// open containers: whether each is an object, where its values and keys start
    frames: std.ArrayList(struct { object: bool, vals: u32, keys: u32 }) = .empty,
    vals: std.ArrayList(ValueId) = .empty,
    keys: std.ArrayList(StrId) = .empty,
    buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *JsonReader) void {
        const gpa = self.p.gpa;
        assert(self.pos <= self.text.len);
        assert(self.keys.items.len <= self.text.len);
        self.frames.deinit(gpa);
        self.vals.deinit(gpa);
        self.keys.deinit(gpa);
        self.buf.deinit(gpa);
    }

    fn fail(self: *JsonReader, what: []const u8) Error {
        assert(what.len > 0);
        assert(self.pos <= self.text.len);
        return self.p.fail("Cannot parse JSON ({s}) at offset {d}.", .{ what, self.pos });
    }

    fn skip_ws(self: *JsonReader) ?u8 {
        assert(self.pos <= self.text.len);
        while (self.pos < self.text.len) : (self.pos += 1) {
            const c = self.text[self.pos];
            if (c != ' ' and c != '\t' and c != '\n' and c != '\r') return c;
        }
        assert(self.pos == self.text.len);
        return null;
    }

    /// Parses a scalar (pushed on `vals`) or opens a container: `true` when a value is complete.
    fn value(self: *JsonReader) Error!bool {
        const gpa = self.p.gpa;
        assert(self.pos <= self.text.len);
        const c = self.skip_ws() orelse return self.fail("unexpected end");
        if (c == '{' or c == '[') {
            self.pos += 1;
            if (self.frames.items.len >= nesting_max) return self.fail("nesting too deep");
            try self.frames.append(gpa, .{
                .object = c == '{',
                .vals = @intCast(self.vals.items.len),
                .keys = @intCast(self.keys.items.len),
            });
            const closer: u8 = if (c == '{') '}' else ']';
            if (self.skip_ws() == closer) {
                self.pos += 1;
                try self.close();
                return true;
            }
            if (c == '{') try self.key();
            return false;
        }
        const v = switch (c) {
            '"' => try self.p.mk_str_text(try self.string()),
            't', 'f', 'n' => try self.literal(),
            else => try self.number(),
        };
        try self.vals.append(gpa, v);
        assert(self.vals.items.len > 0);
        return true;
    }

    fn literal(self: *JsonReader) Error!ValueId {
        const rest = self.text[self.pos..];
        assert(rest.len > 0);
        if (std.mem.startsWith(u8, rest, "true")) {
            self.pos += 4;
            return self.p.mk_bool(true);
        }
        if (std.mem.startsWith(u8, rest, "false")) {
            self.pos += 5;
            return self.p.mk_bool(false);
        }
        assert(self.pos < self.text.len);
        return self.fail("unsupported JSON value (null or a bare word)");
    }

    /// Gson's `getAsInt`: integers wrap to 32 bits, fractions truncate toward zero.
    fn number(self: *JsonReader) Error!ValueId {
        const start = self.pos;
        assert(start < self.text.len);
        while (self.pos < self.text.len) : (self.pos += 1) {
            const c = self.text[self.pos];
            const ok = std.ascii.isDigit(c) or c == '-' or c == '+' or c == '.' or
                c == 'e' or c == 'E';
            if (!ok) break;
        }
        const t = self.text[start..self.pos];
        if (t.len == 0 or t[0] == '+') return self.fail("expected a value");
        if (std.fmt.parseInt(i64, t, 10)) |n| {
            return self.p.mk_int(@as(i32, @truncate(n)));
        } else |_| {}
        const f = std.fmt.parseFloat(f64, t) catch return self.fail("bad number");
        if (!std.math.isFinite(f) or @abs(f) >= 9.2e18) return self.fail("number out of range");
        assert(start < self.pos);
        return self.p.mk_int(@as(i32, @truncate(@as(i64, @intFromFloat(f)))));
    }

    /// The string at `pos` (after its opening quote is checked), unescaped into `buf`.
    fn string(self: *JsonReader) Error![]const u8 {
        assert(self.text[self.pos] == '"');
        self.pos += 1;
        self.buf.clearRetainingCapacity();
        while (self.pos < self.text.len) {
            const c = self.text[self.pos];
            self.pos += 1;
            if (c == '"') return self.buf.items;
            if (c != '\\') {
                try self.buf.append(self.p.gpa, c);
                continue;
            }
            if (self.pos >= self.text.len) break;
            const e = self.text[self.pos];
            self.pos += 1;
            const plain: ?u8 = switch (e) {
                '"' => '"',
                '\\' => '\\',
                '/' => '/',
                'b' => 8,
                'f' => 12,
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'u' => null,
                else => return self.fail("bad escape"),
            };
            if (plain) |x| try self.buf.append(self.p.gpa, x) else try self.unicode();
        }
        assert(self.pos == self.text.len);
        return self.fail("unterminated string");
    }

    fn hex4(self: *JsonReader) Error!u21 {
        assert(self.pos <= self.text.len);
        if (self.pos + 4 > self.text.len) return self.fail("bad \\u escape");
        const digits = self.text[self.pos .. self.pos + 4];
        self.pos += 4;
        const v = std.fmt.parseInt(u16, digits, 16) catch return self.fail("bad \\u escape");
        assert(self.pos <= self.text.len);
        return v;
    }

    fn unicode(self: *JsonReader) Error!void {
        assert(self.pos >= 3 and self.text[self.pos - 1] == 'u');
        var cp = try self.hex4();
        const high = cp >= 0xD800 and cp < 0xDC00;
        if (high and std.mem.startsWith(u8, self.text[self.pos..], "\\u")) {
            self.pos += 2;
            const low = try self.hex4();
            if (low < 0xDC00 or low >= 0xE000) return self.fail("bad surrogate pair");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
        }
        if (cp >= 0xD800 and cp < 0xE000) cp = 0xFFFD;
        var out: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &out) catch return self.fail("bad code point");
        assert(n > 0 and n <= 4);
        try self.buf.appendSlice(self.p.gpa, out[0..n]);
    }

    /// An object key and its colon.
    fn key(self: *JsonReader) Error!void {
        assert(self.frames.items.len > 0);
        if (self.skip_ws() != '"') return self.fail("expected an object key");
        const text = try self.string();
        const sid = self.p.str_of(try self.p.mk_str_text(text));
        try self.keys.append(self.p.gpa, sid);
        if (self.skip_ws() != ':') return self.fail("expected ':'");
        self.pos += 1;
        assert(self.keys.items.len > 0);
    }

    /// Closes the innermost container into one value (a later duplicate key wins, as in Gson).
    fn close(self: *JsonReader) Error!void {
        const gpa = self.p.gpa;
        const f = self.frames.pop() orelse unreachable;
        const items = self.vals.items[f.vals..];
        var v: ValueId = undefined;
        if (!f.object) {
            v = try self.p.mk_tuple(items);
        } else {
            const names = self.keys.items[f.keys..];
            assert(names.len == items.len);
            var n: usize = 0;
            for (names, items) |k, x| {
                const dup = std.mem.indexOfScalar(StrId, names[0..n], k);
                if (dup) |d| items[d] = x else {
                    names[n] = k;
                    items[n] = x;
                    n += 1;
                }
            }
            v = if (n == 0) self.p.empty_tuple else try self.p.mk_record(names[0..n], items[0..n]);
        }
        self.vals.shrinkRetainingCapacity(f.vals);
        self.keys.shrinkRetainingCapacity(f.keys);
        try self.vals.append(gpa, v);
        assert(self.vals.items.len == f.vals + 1);
    }
};

pub fn json_parse(p: *ValuePool, text: []const u8) Error!ValueId {
    assert(text.len <= io_bytes_max);
    var r: JsonReader = .{ .p = p, .text = text };
    defer r.deinit();
    var steps: usize = 0;
    const steps_max = text.len * 2 + 4;
    outer: while (steps <= steps_max) : (steps += 1) {
        if (!try r.value()) continue;
        while (r.frames.items.len > 0) {
            const top = r.frames.items[r.frames.items.len - 1];
            const c = r.skip_ws() orelse return r.fail("unexpected end");
            r.pos += 1;
            if (c == ',') {
                if (top.object) try r.key();
                continue :outer;
            }
            const closer: u8 = if (top.object) '}' else ']';
            if (c != closer) return r.fail("expected ',' or a closing bracket");
            try r.close();
        }
        if (r.skip_ws() != null) return r.fail("trailing characters");
        assert(r.vals.items.len == 1);
        return r.vals.items[0];
    }
    return r.fail("input exceeded parse step bound");
}

// ==================================================================== SVG

/// The text of an SVG element record `[name, attrs, children, innerText]` (SVG.java): attribute
/// names with `_` as `-`, values single-quoted, inner text before the children.
fn svg_elem_to_string(p: *ValuePool, root: ValueId) Error!ValueId {
    assert(root != none);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(p.gpa);
    const Job = struct { elem: ValueId, close: bool };
    var stack: std.ArrayList(Job) = .empty;
    defer stack.deinit(p.gpa);
    try stack.append(p.gpa, .{ .elem = root, .close = false });
    while (stack.pop()) |job| {
        if (stack.items.len >= simple_paths_max) return p.fail("The SVG tree is too large.", .{});
        const name = try svg_field(p, job.elem, "name");
        if (p.tag(name) != .str_v) {
            return p.fail_value("An SVG element name is not a string: ", name, "");
        }
        if (job.close) {
            try out.print(p.gpa, "</{s}>", .{p.text_of(name)});
            continue;
        }
        try out.print(p.gpa, "<{s}", .{p.text_of(name)});
        try svg_attrs(p, try svg_field(p, job.elem, "attrs"), &out);
        try out.append(p.gpa, '>');
        try svg_inner_text(p, try svg_field(p, job.elem, "innerText"), &out);
        try stack.append(p.gpa, .{ .elem = job.elem, .close = true });
        const children = try svg_field(p, job.elem, "children");
        var kids: std.ArrayList(ValueId) = .empty;
        defer kids.deinit(p.gpa);
        try values_in_order(p, children, &kids);
        var k = kids.items.len;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, .{ .elem = kids.items[k], .close = false });
        }
    }
    assert(out.items.len > 0);
    return p.mk_str_text(out.items);
}

fn svg_field(p: *ValuePool, elem: ValueId, name: []const u8) Error!ValueId {
    assert(elem != none);
    assert(name.len > 0);
    if (!p.is_fcn_like(elem) and elem != p.empty_tuple) {
        return p.fail_value("An SVG element must be a record. Value given: ", elem, "");
    }
    return try field(p, elem, name) orelse p.fail_value(
        "An SVG element lacks a field: ",
        elem,
        "",
    );
}

/// The values of a tuple in order, or of a record or function in the order of its domain
/// (record fields in string-intern order, as TLC's normalized records keep them).
fn values_in_order(p: *ValuePool, f: ValueId, out: *std.ArrayList(ValueId)) Error!void {
    assert(f != none);
    if (f == p.empty_tuple) return;
    if (!p.is_fcn_like(f)) return p.fail_value(
        "Was unable to convert element to a tuple or (function) record: ",
        f,
        "",
    );
    const start = out.items.len;
    var k: u32 = 0;
    while (k < p.fcn_len(f)) : (k += 1) try out.append(p.gpa, p.fcn_val_at(f, k));
    assert(out.items.len - start == p.fcn_len(f));
}

/// ` name='value'` per attribute, `_` in names written as `-`.
fn svg_attrs(p: *ValuePool, attrs: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(attrs != none);
    if (attrs == p.empty_tuple) return;
    if (p.tag(attrs) != .record) return p.fail_value(
        "Was unable to convert element to a record: ",
        attrs,
        "",
    );
    var k: u32 = 0;
    while (k < p.fcn_len(attrs)) : (k += 1) {
        const v = p.fcn_val_at(attrs, k);
        if (p.tag(v) != .str_v) return p.fail_value("An SVG attribute is not a string: ", v, "");
        try out.append(p.gpa, ' ');
        for (p.strings.get(p.kid(attrs, k))) |c| try out.append(p.gpa, if (c == '_') '-' else c);
        try out.print(p.gpa, "='{s}'", .{p.text_of(v)});
    }
    assert(k == p.fcn_len(attrs));
}

fn svg_inner_text(p: *ValuePool, text_v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(text_v != none);
    if (p.tag(text_v) != .str_v) {
        return p.fail_value("An SVG innerText is not a string: ", text_v, "");
    }
    const text = p.text_of(text_v);
    var i: usize = 0;
    while (i < text.len) {
        if (std.mem.startsWith(u8, text[i..], "<<")) {
            try out.appendSlice(p.gpa, "&lt;&lt;");
            i += 2;
        } else if (std.mem.startsWith(u8, text[i..], ">>")) {
            try out.appendSlice(p.gpa, "&gt;&gt;");
            i += 2;
        } else {
            try out.append(p.gpa, text[i]);
            i += 1;
        }
    }
    assert(i == text.len);
}

fn point(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    assert(x >= std.math.minInt(i32) and x <= std.math.maxInt(i32));
    assert(y >= std.math.minInt(i32) and y <= std.math.maxInt(i32));
    const vals = [_]ValueId{ try p.mk_int(x), try p.mk_int(y) };
    return record(p, &.{ "x", "y" }, &vals);
}

/// Java's `(int)` of a double: truncation toward zero, saturating, NaN as 0.
fn java_int(d: f64) i64 {
    if (std.math.isNan(d)) return 0;
    assert(!std.math.isNan(d));
    const lo: f64 = std.math.minInt(i32);
    const hi: f64 = std.math.maxInt(i32);
    const r: i64 = @intFromFloat(@trunc(std.math.clamp(d, lo, hi)));
    assert(r >= std.math.minInt(i32) and r <= std.math.maxInt(i32));
    return r;
}

/// `NodeOfRingNetwork(cx, cy, r, n, m)`: node n of m on a circle of radius r around (cx, cy).
fn node_of_ring_network(p: *ValuePool, args: []const ValueId) Error!ValueId {
    assert(args.len == 5);
    var v: [5]f64 = undefined;
    for (args, 0..) |a, k| {
        v[k] = @floatFromInt(try stdlib.int_arg(p, a, "NodeOfRingNetwork", @intCast(k)));
    }
    const angle = (2.0 * std.math.pi / v[4]) * v[3];
    const x = java_int(v[0] + v[2] * @cos(angle));
    const y = java_int(v[1] + v[2] * @sin(angle));
    assert(x >= std.math.minInt(i32) and y >= std.math.minInt(i32));
    return point(p, x, y);
}

/// `PointOnLine(from, to, segment)`: `from + (to - from) / segment`, per coordinate.
fn point_on_line(p: *ValuePool, from: ValueId, to: ValueId, seg: ValueId) Error!ValueId {
    const op = "PointOnLine";
    assert(from != none and to != none and seg != none);
    assert(p.consistent());
    const fx: f64 = @floatFromInt(try int_field(p, from, "x", op));
    const fy: f64 = @floatFromInt(try int_field(p, from, "y", op));
    const tx: f64 = @floatFromInt(try int_field(p, to, "x", op));
    const ty: f64 = @floatFromInt(try int_field(p, to, "y", op));
    const s: f64 = @floatFromInt(try stdlib.int_arg(p, seg, op, 2));
    return point(p, java_int(fx + (tx - fx) / s), java_int(fy + (ty - fy) / s));
}

// ==================================================================== Graphs

/// A graph record's nodes (TLC's normalized order) and its arcs between them, by node index.
const Graph = struct {
    nodes: ValueId,
    n: u32,
    /// arcs as (from, to) node indexes, in edge order (both orientations when undirected)
    arcs: std.ArrayList([2]u32) = .empty,

    fn deinit(self: *Graph, gpa: std.mem.Allocator) void {
        assert(self.arcs.items.len <= std.math.maxInt(u32));
        for (self.arcs.items) |arc| assert(arc[0] < self.n and arc[1] < self.n);
        self.arcs.deinit(gpa);
    }
};

fn graph_kind(id: Fn) []const u8 {
    const directed = id == .graph_simple_path or id == .graph_are_connected_in or
        id == .graph_is_strongly_connected;
    assert(directed or id == .ugraph_simple_path or id == .ugraph_are_connected_in or
        id == .ugraph_connected_components);
    const kind: []const u8 = if (directed) "graph" else "undirected graph";
    assert(directed == std.mem.eql(u8, kind, "graph"));
    return kind;
}

fn compatible_tag(p: *const ValuePool, a: ValueId, b: ValueId) bool {
    assert(a != none and b != none);
    assert(p.consistent());
    return p.tag(a) == p.tag(b) or (p.is_set(a) and p.is_set(b)) or
        (p.is_fcn_like(a) and p.is_fcn_like(b));
}

/// The position of `v` among the elements of enumerated set `c`, or null.
fn index_in(p: *ValuePool, c: ValueId, v: ValueId) Error!?u32 {
    assert(p.tag(c) == .set_enum);
    assert(v != none);
    var k: u32 = 0;
    while (k < p.elem_count(c)) : (k += 1) {
        const x = p.elem_at(c, k);
        if (compatible_tag(p, x, v) and try p.value_eq(x, v)) return k;
    }
    return null;
}

/// Validates `[node |-> N, edge |-> E]` (AbstractGraphs.toGraph) and collects its arcs: a
/// directed edge is a 2-tuple, an undirected one a set of one or two nodes; other edges and
/// edges leaving the node set are skipped.
fn load_graph(p: *ValuePool, id: Fn, g: ValueId, op: []const u8, pos: u32) Error!Graph {
    const kind = graph_kind(id);
    assert(op.len > 0);
    var what: std.ArrayList(u8) = .empty;
    defer what.deinit(p.gpa);
    try what.print(p.gpa, "{s} record with a node and an edge field", .{kind});
    const node_set = try field(p, g, "node") orelse none;
    const edge_set = try field(p, g, "edge") orelse none;
    const ok = node_set != none and edge_set != none and p.is_set(node_set) and p.is_set(edge_set);
    if (!ok) return stdlib.arg_err(p, pos, op, what.items, g);
    const directed = std.mem.eql(u8, kind, "graph");
    var graph: Graph = .{ .nodes = try p.elems(node_set), .n = 0 };
    errdefer graph.deinit(p.gpa);
    graph.n = p.elem_count(graph.nodes);
    const edges = try p.elems(edge_set);
    var k: u32 = 0;
    while (k < p.elem_count(edges)) : (k += 1) {
        const e = p.elem_at(edges, k);
        var ends: [2]ValueId = undefined;
        if (directed) {
            if (p.tag(e) != .tuple or p.fcn_len(e) != 2) continue;
            ends = .{ p.kid(e, 0), p.kid(e, 1) };
        } else {
            if (!p.is_set(e) or !p.enumerable(e)) continue;
            const c = try p.elems(e);
            const m = p.elem_count(c);
            if (m == 0 or m > 2) continue;
            ends = .{ p.elem_at(c, 0), p.elem_at(c, m - 1) };
        }
        const from = try index_in(p, graph.nodes, ends[0]) orelse continue;
        const to = try index_in(p, graph.nodes, ends[1]) orelse continue;
        try graph.arcs.append(p.gpa, .{ from, to });
        if (!directed and from != to) try graph.arcs.append(p.gpa, .{ to, from });
    }
    assert(graph.n == p.elem_count(graph.nodes));
    return graph;
}

/// Marks in `seen` every node reachable from `source` (inclusive) along the arcs, reversed when
/// `transpose`; returns how many there are.
fn reach(gpa: std.mem.Allocator, g: *const Graph, source: u32, transpose: bool, seen: []bool) !u32 {
    assert(source < g.n);
    assert(seen.len == g.n);
    @memset(seen, false);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(gpa);
    try queue.append(gpa, source);
    seen[source] = true;
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        for (g.arcs.items) |arc| {
            const from = if (transpose) arc[1] else arc[0];
            const to = if (transpose) arc[0] else arc[1];
            if (from != cur or seen[to]) continue;
            seen[to] = true;
            try queue.append(gpa, to);
        }
    }
    assert(queue.items.len <= g.n);
    return @intCast(queue.items.len);
}

/// `AreConnectedIn(m, n, G)`: FALSE unless both are nodes; then whether n is reachable from m.
fn connected_in(p: *ValuePool, id: Fn, args: []const ValueId) Error!ValueId {
    assert(args.len == 3);
    var g = try load_graph(p, id, args[2], "AreConnectedIn", 2);
    defer g.deinit(p.gpa);
    const m = try index_in(p, g.nodes, args[0]) orelse return p.mk_bool(false);
    const n = try index_in(p, g.nodes, args[1]) orelse return p.mk_bool(false);
    if (m == n) return p.mk_bool(true);
    const seen = try p.gpa.alloc(bool, g.n);
    defer p.gpa.free(seen);
    _ = try reach(p.gpa, &g, m, false, seen);
    assert(seen[m]);
    return p.mk_bool(seen[n]);
}

/// `IsStronglyConnected(G)` (Graphs): every node reaches the first one and back.
fn strongly_connected(p: *ValuePool, gv: ValueId) Error!ValueId {
    assert(gv != none);
    var g = try load_graph(p, .graph_is_strongly_connected, gv, "IsStronglyConnected", 0);
    defer g.deinit(p.gpa);
    if (g.n == 0) return p.mk_bool(true);
    const seen = try p.gpa.alloc(bool, g.n);
    defer p.gpa.free(seen);
    if (try reach(p.gpa, &g, 0, false, seen) != g.n) return p.mk_bool(false);
    const back = try reach(p.gpa, &g, 0, true, seen);
    assert(back >= 1 and back <= g.n);
    return p.mk_bool(back == g.n);
}

/// `SimplePath(G)`: every non-empty path without repeated nodes, by backtracking search.
fn simple_path(p: *ValuePool, id: Fn, gv: ValueId) Error!ValueId {
    assert(id == .graph_simple_path or id == .ugraph_simple_path);
    var g = try load_graph(p, id, gv, "SimplePath", 0);
    defer g.deinit(p.gpa);
    var paths: std.ArrayList(ValueId) = .empty;
    defer paths.deinit(p.gpa);
    var path: std.ArrayList(u32) = .empty;
    defer path.deinit(p.gpa);
    var next: std.ArrayList(u32) = .empty; // per path position: the next arc to try
    defer next.deinit(p.gpa);
    const on_path = try p.gpa.alloc(bool, g.n);
    defer p.gpa.free(on_path);
    @memset(on_path, false);
    var start: u32 = 0;
    while (start < g.n) : (start += 1) {
        try path.append(p.gpa, start);
        try next.append(p.gpa, 0);
        on_path[start] = true;
        try emit_path(p, &g, path.items, &paths);
        while (path.items.len > 0) {
            const top = path.items.len - 1;
            const arc = next_arc(&g, path.items[top], &next.items[top], on_path) orelse {
                on_path[path.items[top]] = false;
                path.items.len -= 1;
                next.items.len -= 1;
                continue;
            };
            try path.append(p.gpa, arc);
            try next.append(p.gpa, 0);
            on_path[arc] = true;
            try emit_path(p, &g, path.items, &paths);
            if (paths.items.len > simple_paths_max) return p.fail(
                "SimplePath: the graph has more than {d} simple paths.",
                .{simple_paths_max},
            );
        }
    }
    assert(path.items.len == 0);
    return p.mk_set(paths.items);
}

/// The successor of `node` along the next unused arc from `cursor` that leaves the path.
fn next_arc(g: *const Graph, node: u32, cursor: *u32, on_path: []const bool) ?u32 {
    assert(node < g.n);
    assert(on_path.len == g.n);
    while (cursor.* < g.arcs.items.len) {
        const arc = g.arcs.items[cursor.*];
        cursor.* += 1;
        if (arc[0] == node and !on_path[arc[1]]) return arc[1];
    }
    return null;
}

fn emit_path(
    p: *ValuePool,
    g: *const Graph,
    path: []const u32,
    out: *std.ArrayList(ValueId),
) Error!void {
    assert(path.len > 0);
    assert(path.len <= g.n);
    var items: std.ArrayList(ValueId) = .empty;
    defer items.deinit(p.gpa);
    for (path) |k| try items.append(p.gpa, p.elem_at(g.nodes, k));
    try out.append(p.gpa, try p.mk_tuple(items.items));
}

/// `ConnectedComponents(G)` (UndirectedGraphs): union-find over the nodes.
fn connected_components(p: *ValuePool, gv: ValueId) Error!ValueId {
    assert(gv != none);
    var g = try load_graph(p, .ugraph_connected_components, gv, "ConnectedComponents", 0);
    defer g.deinit(p.gpa);
    const parent = try p.gpa.alloc(u32, g.n);
    defer p.gpa.free(parent);
    for (parent, 0..) |*x, k| x.* = @intCast(k);
    for (g.arcs.items) |arc| {
        const a = find_root(parent, arc[0]);
        const b = find_root(parent, arc[1]);
        if (a != b) parent[b] = a;
    }
    var comps: std.ArrayList(ValueId) = .empty;
    defer comps.deinit(p.gpa);
    var members: std.ArrayList(ValueId) = .empty;
    defer members.deinit(p.gpa);
    var root: u32 = 0;
    while (root < g.n) : (root += 1) {
        if (find_root(parent, root) != root) continue;
        members.clearRetainingCapacity();
        var k: u32 = 0;
        while (k < g.n) : (k += 1) {
            if (find_root(parent, k) == root) try members.append(p.gpa, p.elem_at(g.nodes, k));
        }
        try comps.append(p.gpa, try p.mk_set(members.items));
    }
    assert(comps.items.len <= g.n);
    return p.mk_set(comps.items);
}

fn find_root(parent: []u32, x0: u32) u32 {
    assert(x0 < parent.len);
    var x = x0;
    var steps: usize = 0;
    while (parent[x] != x) : (steps += 1) {
        assert(steps < parent.len);
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

// ==================================================================== Statistics

/// `ChiSquare(expected, actual, alpha)`: FALSE iff Pearson's chi-square test rejects that
/// `actual` follows `expected` at significance `alpha` (Apache Commons Math `chiSquareTest`).
fn chi_square(p: *ValuePool, expected: ValueId, actual: ValueId, alpha_v: ValueId) Error!ValueId {
    const op = "ChiSquare";
    assert(expected != none and actual != none and alpha_v != none);
    if (!p.is_fcn_like(expected)) return stdlib.arg_err(p, 0, op, "function", expected);
    if (!p.is_fcn_like(actual)) return stdlib.arg_err(p, 1, op, "function", actual);
    if (p.tag(alpha_v) != .str_v) {
        return stdlib.arg_err(p, 2, op, "StringValue representing a double in (0, .5]", alpha_v);
    }
    const alpha = std.fmt.parseFloat(f64, p.text_of(alpha_v)) catch {
        return stdlib.arg_err(p, 2, op, "StringValue representing a double in (0, .5]", alpha_v);
    };
    const n = p.fcn_len(expected);
    if (n < 2 or n != p.fcn_len(actual)) return p.fail("ChiSquare: the functions must have the " ++
        "same domain of at least two elements.", .{});
    if (!(alpha > 0 and alpha <= 0.5)) return p.fail("ChiSquare: alpha must be in (0, 0.5].", .{});
    var sum_e: f64 = 0;
    var sum_o: f64 = 0;
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const dk_e = try p.fcn_dom_at(expected, k);
        const dk_o = try p.fcn_dom_at(actual, k);
        const same = compatible_tag(p, dk_e, dk_o) and try p.value_eq(dk_e, dk_o);
        if (!same) return p.fail("ChiSquare: the functions must have the same domain.", .{});
        const e = p.fcn_val_at(expected, k);
        const o = p.fcn_val_at(actual, k);
        if (p.tag(e) != .int_v or p.int_of(e) <= 0) return stdlib.arg_err(p, 0, op, "function " ++
            "to positive integers", expected);
        if (p.tag(o) != .int_v or p.int_of(o) < 0) return stdlib.arg_err(p, 1, op, "function " ++
            "to natural numbers", actual);
        sum_e += @floatFromInt(p.int_of(e));
        sum_o += @floatFromInt(p.int_of(o));
    }
    if (sum_o == 0) return p.fail("ChiSquare: observed counts sum to zero.", .{});
    const ratio: f64 = if (@abs(sum_e - sum_o) > 10e-6) sum_o / sum_e else 1.0;
    var stat: f64 = 0;
    k = 0;
    while (k < n) : (k += 1) {
        const e = ratio * @as(f64, @floatFromInt(p.int_of(p.fcn_val_at(expected, k))));
        const dev = @as(f64, @floatFromInt(p.int_of(p.fcn_val_at(actual, k)))) - e;
        stat += dev * dev / e;
    }
    const df: f64 = @floatFromInt(n - 1);
    const p_value = 1.0 - gamma_p(df / 2.0, stat / 2.0);
    assert(!std.math.isNan(p_value));
    return p.mk_bool(!(p_value < alpha));
}

/// The regularized lower incomplete gamma function P(a, x) (series, or continued fraction for
/// x >= a + 1), to about 1e-15.
fn gamma_p(a: f64, x: f64) f64 {
    assert(a > 0);
    assert(!std.math.isNan(x));
    if (x <= 0) return 0;
    const ln_pre = a * @log(x) - x - std.math.lgamma(f64, a);
    if (x < a + 1) {
        var term: f64 = 1.0 / a;
        var sum = term;
        var k: f64 = 1;
        while (k < 10_000) : (k += 1) {
            term *= x / (a + k);
            sum += term;
            if (@abs(term) < @abs(sum) * 1e-16) break;
        }
        return std.math.clamp(sum * @exp(ln_pre), 0, 1);
    }
    // Lentz's method for the continued fraction of Q(a, x).
    const tiny: f64 = 1e-300;
    var b = x + 1 - a;
    var c: f64 = 1 / tiny;
    var d = 1 / b;
    var h = d;
    var i: f64 = 1;
    while (i < 10_000) : (i += 1) {
        const an = -i * (i - a);
        b += 2;
        d = an * d + b;
        if (@abs(d) < tiny) d = tiny;
        c = b + an / c;
        if (@abs(c) < tiny) c = tiny;
        d = 1 / d;
        const delta = d * c;
        h *= delta;
        if (@abs(delta - 1) < 1e-16) break;
    }
    return std.math.clamp(1 - @exp(ln_pre) * h, 0, 1);
}

// ==================================================================== DyadicRationals

const DyadicParts = struct {
    num: i64,
    den: i64,
    fnames: [2]StrId = .{ intern.invalid_id, intern.invalid_id },
    den_first: bool = true,
};

fn dyadic_read_fast(p: *const ValuePool, r: ValueId) ?DyadicParts {
    assert(r != none and p.consistent());
    const e = p.get(r);
    if (e.tag != .record or e.n != 2) return null;
    const kids = p.kids_slice(r)[0..4];
    const k0 = kids[0];
    const k1 = kids[1];
    const v0 = kids[2];
    const v1 = kids[3];
    if (p.tag(v0) != .int_v or p.tag(v1) != .int_v) return null;
    const t0 = p.strings.get(k0);
    const t1 = p.strings.get(k1);
    if (std.mem.eql(u8, t0, "den") and std.mem.eql(u8, t1, "num")) {
        return .{
            .num = p.int_of(v1),
            .den = p.int_of(v0),
            .fnames = .{ k0, k1 },
            .den_first = true,
        };
    }
    if (std.mem.eql(u8, t0, "num") and std.mem.eql(u8, t1, "den")) {
        return .{
            .num = p.int_of(v0),
            .den = p.int_of(v1),
            .fnames = .{ k0, k1 },
            .den_first = false,
        };
    }
    return null;
}

fn dyadic_read(p: *ValuePool, r: ValueId, op: []const u8) Error!DyadicParts {
    assert(r != none and op.len > 0);
    if (dyadic_read_fast(p, r)) |dp| return dp;
    const num = try int_field(p, r, "num", op);
    const den = try int_field(p, r, "den", op);
    return .{ .num = num, .den = den };
}

fn mk_dyadic(p: *ValuePool, num: i64, den: i64, hint: DyadicParts) Error!ValueId {
    assert(p.consistent());
    const v_den = try p.mk_int(den);
    const v_num = try p.mk_int(num);
    if (hint.fnames[0] != intern.invalid_id) {
        const vals = if (hint.den_first)
            [_]ValueId{ v_den, v_num }
        else
            [_]ValueId{ v_num, v_den };
        return p.mk_record_sorted(.scratch, &hint.fnames, &vals);
    }
    const vals = [_]ValueId{ v_den, v_num };
    return record(p, &.{ "den", "num" }, &vals);
}

fn dyadic_reduce_parts(p: *ValuePool, num: i64, den: i64, hint: DyadicParts) Error!ValueId {
    assert(p.consistent());
    if (num == 0 and den == 0) return p.fail("Reduce: division by zero (the gcd of 0 and 0).", .{});
    const g = std.math.gcd(@abs(num), @abs(den));
    const gi = std.math.cast(i64, g) orelse return p.fail("Overflow when reducing dyadic.", .{});
    assert(gi >= 1);
    return mk_dyadic(p, @divTrunc(num, gi), @divTrunc(den, gi), hint);
}

/// `Reduce(p)`: the fraction `[num, den]` divided by the gcd of its parts.
fn dyadic_reduce(p: *ValuePool, r: ValueId) Error!ValueId {
    assert(r != none);
    if (p.tag(r) != .record) return stdlib.one_arg_err(p, "Reduce", "record", r);
    const dp = try dyadic_read(p, r, "Reduce");
    if (dp.num == 0 and dp.den == 0) {
        return p.fail("Reduce: division by zero (the gcd of 0 and 0).", .{});
    }
    const g = std.math.gcd(@abs(dp.num), @abs(dp.den));
    if (g == 1) return r;
    const gi = std.math.cast(i64, g) orelse return p.fail("Overflow when reducing dyadic.", .{});
    assert(gi > 1);
    return mk_dyadic(p, @divTrunc(dp.num, gi), @divTrunc(dp.den, gi), dp);
}

fn dyadic_check_mul(p: *ValuePool, a: i64, b: i64) Error!i64 {
    assert(p.consistent());
    const prod = std.math.mul(i64, a, b) catch std.math.maxInt(i64);
    if (prod < value.tlc_int_min or prod > value.tlc_int_max) {
        return p.fail("Overflow when computing {d}*{d}", .{ a, b });
    }
    return prod;
}

/// `Add(p, q)`: exact match for `DyadicRationals!Add`.
fn dyadic_add(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(a != none and b != none);
    if (dyadic_read_fast(p, a)) |pa| {
        if (pa.num == 0 and pa.den == 1) return b;
        const pb = try dyadic_read(p, b, "Add");
        return dyadic_add_parts(p, pa, pb);
    }
    const pa = try dyadic_read(p, a, "Add");
    if (p.tag(a) == .record and p.get(a).n == 2 and pa.num == 0 and pa.den == 1) return b;
    const pb = try dyadic_read(p, b, "Add");
    return dyadic_add_parts(p, pa, pb);
}

fn dyadic_add_parts(p: *ValuePool, pa: DyadicParts, pb: DyadicParts) Error!ValueId {
    assert(p.consistent());
    const lcn = @max(pa.den, pb.den);
    if (pa.den == 0 or pb.den == 0) return p.fail("Division by zero.", .{});
    if ((lcn == std.math.minInt(i64) and (pa.den == -1 or pb.den == -1))) {
        return p.fail("Overflow when computing dyadic Add.", .{});
    }
    const qd = @divFloor(lcn, pb.den);
    const pd = @divFloor(lcn, pa.den);
    const qn = try dyadic_check_mul(p, pb.num, qd);
    _ = try dyadic_check_mul(p, pb.den, qd);
    const pn = try dyadic_check_mul(p, pa.num, pd);
    _ = try dyadic_check_mul(p, pa.den, pd);
    const sum = std.math.add(i64, qn, pn) catch {
        return p.fail("Overflow when computing {d}+{d}", .{ qn, pn });
    };
    if (sum < value.tlc_int_min or sum > value.tlc_int_max) {
        return p.fail("Overflow when computing {d}+{d}", .{ qn, pn });
    }
    const hint = if (pa.fnames[0] != intern.invalid_id) pa else pb;
    return dyadic_reduce_parts(p, sum, lcn, hint);
}

/// `Half(p)`: exact match for `DyadicRationals!Half`.
fn dyadic_half(p: *ValuePool, r: ValueId) Error!ValueId {
    assert(r != none);
    const dp = try dyadic_read(p, r, "Half");
    const den2 = try dyadic_check_mul(p, dp.den, 2);
    return dyadic_reduce_parts(p, dp.num, den2, dp);
}

/// `IsDyadicRational(r)`: exact match for `\E i \in 0..r.den : 2^i = r.den`.
fn dyadic_is_dyadic(p: *ValuePool, r: ValueId) Error!ValueId {
    assert(r != none);
    const den = if (dyadic_read_fast(p, r)) |dp|
        dp.den
    else
        try int_field(p, r, "den", "IsDyadicRational");
    if (den <= 0) return p.mk_bool(false);
    if ((den & (den - 1)) == 0 and den <= (@as(i64, 1) << 30)) return p.mk_bool(true);
    if (den <= 30) return p.mk_bool(false);
    return p.fail("Overflow when computing 2^31", .{});
}

// ==================================================================== GraphViz & TLC FP64

/// TLC's 131 irreducible GF(2^64) polynomials (`tlc2.util.FP64.Polys`).
const fp64_polys = [131]u64{
    0x911498ae0e66bad6, 0xda8a0ba66dae0181, 0xc02f176b8f268d9f, 0xd617bb1220fc7812,
    0xc6fd951ad34f9f74, 0xdd1897bd991704d4, 0xf5394c541cbfd343, 0xb1dded37b5c7b8f7,
    0xb713ff61039dc632, 0xdfb340cb2fb03d43, 0xbc3e7e4c5ecb76a3, 0xdbb4b1349cd7058a,
    0xf53e9dcb9e915cdf, 0xca5f58e90dd01848, 0x80e7ff4406891aa1, 0xab541bf881fa8571,
    0xbf274e07ac5499d5, 0x939b1ea933040a4e, 0xb791a595448d75b1, 0x8bf88d6ef85563a2,
    0xecb33ec339513a53, 0xfa2d3e722db5208a, 0xb4e2058aac479d24, 0xafbd6474e7213b82,
    0x98c1694d14ffaeef, 0xe188fb5c0a125e24, 0xfa71cc3865487d80, 0x891135f7c1c94569,
    0xcf77cdd16d22e3e6, 0xeb5e3a1d2e2bb4b5, 0x92f7f5b69cd00c55, 0xa9fbbe40ca3b9ae9,
    0x84a7b33d85295bde, 0xebd4680dbb6fdee2, 0xa31fc46a0583b4d0, 0xa792c94f15de3e49,
    0xd9d60a9feff4521a, 0x9227ba31dfdda04b, 0xfb4c89c607ce162d, 0xa89b3b2e01479cc0,
    0xb35a0c2a28b89f7d, 0x91d0b700b99d9ec2, 0xf0646bbda05020b0, 0xcb5d5f63ce043056,
    0xd276b6a04f42a1b8, 0xbc1a7a7dbfeb47a3, 0xe138acff7a963036, 0xed860223c1557ee7,
    0x9b2491e980150ab6, 0xe7e03dd8a5b4e59e, 0xaaa3f5eac516783c, 0xfe78cc267a724180,
    0xc22519a21edfac64, 0xcdb2941933fec60f, 0xc5f485551ef38aa1, 0xa19293d250bd3335,
    0xa4d4c215a50b7afe, 0xc1155176406a5070, 0xecadaa8200e123ec, 0xbacfe629d58b2f08,
    0xded991082148cb42, 0x9a0ccbe5deaa88db, 0x9a83246f342061bb, 0xb71482842297ab05,
    0xf2407eeb997592bd, 0xb7b43d4b5c4c4bcc, 0xb339a2568221ffe7, 0xdb4b6b379446ef9e,
    0xe43c205bb5c0b2b6, 0xe8e1d141f19d6db0, 0xd19e8710a4ea1c86, 0x9704cecfa8d6d07b,
    0xb0a35716162c3f26, 0xa2a68c0cf56390ac, 0xe4a74bc601c95b46, 0xe668fff675595e56,
    0xe0ea77ebe06fabbb, 0xa8bb94f585279523, 0xbeb667b42b684f21, 0xd7b65410189e28af,
    0x85722037beffc5b9, 0xe7e7c5f773426204, 0xa5fd0cc8e060c6f4, 0xb8f91ee9065dcf95,
    0xb4047008040f8b50, 0xecb9ab6291c8cfcc, 0xe08bb9b70caad6df, 0xd6e086a301d95d56,
    0xf6a808f5f3fb9da3, 0xfa74b8a8ef86fbc5, 0xa0b6b33ba9e6381c, 0x8c78703427873dbb,
    0xc5516ea423011021, 0xb075cce8528ae7e2, 0x92e4a37979e2b13b, 0xafc9ab000ed81026,
    0xf1873f2a861a518a, 0xf885d6b35770192c, 0xd2a82f27f71f5f7e, 0xd5e7a4dd8beb2d9f,
    0xbab9e7e65dc23e0f, 0xd5fc877c0bdf5b85, 0xab428169b9f31c02, 0xb7b1351f9266d3ea,
    0xfad564914328f635, 0x9623ecb1000db9bd, 0x88d371ec6644c892, 0xd0a71270573e271c,
    0xbd200d763f9d81b4, 0x8484fd96374bf2ea, 0xe0d0810749432294, 0x8ebe9dadc88658ba,
    0xf6268c58993ae542, 0xd6cc88fed0d359c9, 0xbcaddb8d40a16690, 0x92817c6db421cbf6,
    0xac63721120a371b5, 0xd6cc137fdced0820, 0xf1c5fbaebb617bd7, 0xac35d78c765237a5,
    0xbd0a471fa9a23116, 0x943a7031b946a5ae, 0xe4e83520cb1aaebb, 0xe92a4b73246dd124,
    0xafc1e070787c4c86, 0xdfe84d42cf06286b, 0x8b29ec962e4b964b, 0x807eb5de812ede0f,
    0xa3cd71299c8b3bfd, 0x845b8031ef886f35, 0x91f5a5fa9c5515a5,
};

const Fp64 = struct {
    poly: u64,
    table: [256]u64,

    fn init(idx_in: i64) Fp64 {
        assert(idx_in >= 0);
        const idx: usize = @intCast(@mod(idx_in, @as(i64, fp64_polys.len)));
        const poly = fp64_polys[idx];
        assert(poly != 0);
        var powers: [72]u64 = undefined;
        var power: u64 = 0x8000_0000_0000_0000;
        for (&powers) |*slot| {
            slot.* = power;
            const mask: u64 = if ((power & 1) != 0) poly else 0;
            power = (power >> 1) ^ mask;
        }
        var table: [256]u64 = undefined;
        for (0..256) |j| {
            var v: u64 = 0;
            for (0..8) |k| {
                if ((j & (@as(usize, 1) << @intCast(k))) != 0) v ^= powers[71 - k];
            }
            table[j] = v;
        }
        return .{ .poly = poly, .table = table };
    }

    inline fn extend_byte(self: *const Fp64, fp: u64, b: u8) u64 {
        assert(self.poly != 0);
        const slot: u8 = @as(u8, @truncate(fp)) ^ b;
        assert(slot < self.table.len);
        return (fp >> 8) ^ self.table[slot];
    }

    fn extend_i32(self: *const Fp64, fp0: u64, val: i32) u64 {
        assert(self.poly != 0);
        var x: u32 = @bitCast(val);
        var fp = fp0;
        var k: u32 = 0;
        while (k < 4) : (k += 1) {
            fp = self.extend_byte(fp, @truncate(x));
            x >>= 8;
        }
        assert(k == 4);
        return fp;
    }

    fn extend_str(self: *const Fp64, fp0: u64, text: []const u8) u64 {
        assert(self.poly != 0);
        assert(text.len <= std.math.maxInt(i32));
        var fp = fp0;
        for (text) |c| fp = self.extend_byte(fp, c);
        return fp;
    }

    fn hash_value(self: *const Fp64, p: *ValuePool, root: ValueId) Error!i64 {
        assert(self.poly != 0);
        assert(root != none);
        var stack: std.ArrayList(ValueId) = .empty;
        defer stack.deinit(p.gpa);
        try stack.append(p.gpa, root);
        var fp = self.poly;
        var steps: u32 = 0;
        while (stack.pop()) |v| : (steps += 1) {
            if (steps >= simple_paths_max) {
                return p.fail("Value is too large to fingerprint.", .{});
            }
            fp = try self.hash_one(p, v, fp, &stack);
        }
        return @bitCast(fp);
    }

    fn hash_one(
        self: *const Fp64,
        p: *ValuePool,
        v: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(self.poly != 0);
        assert(v != none);
        return switch (p.tag(v)) {
            .bool_v => self.extend_byte(
                self.extend_byte(fp0, 0),
                if (p.bool_of(v)) 't' else 'f',
            ),
            .int_v => self.extend_i32(self.extend_byte(fp0, 1), @truncate(p.int_of(v))),
            .str_v => blk: {
                const s = p.text_of(v);
                var fp = self.extend_byte(fp0, 3);
                fp = self.extend_i32(fp, @intCast(s.len));
                break :blk self.extend_str(fp, s);
            },
            .model_v => self.extend_i32(
                self.extend_byte(fp0, 21),
                @intCast(p.get(v).a),
            ),
            .tuple => try self.push_tuple(p, v, fp0, stack),
            .record, .fcn => try self.push_fcn(p, v, fp0, stack),
            else => if (ValuePool.is_set_tag(p.tag(v)))
                try self.push_set(p, v, fp0, stack)
            else
                p.fail_value("Cannot fingerprint value: ", v, ""),
        };
    }

    fn push_set(
        self: *const Fp64,
        p: *ValuePool,
        s: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(s != none);
        const es = try p.elems(s);
        const n = p.get(es).n;
        var fp = self.extend_byte(fp0, 5);
        fp = self.extend_i32(fp, @intCast(n));
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, p.kid(es, k));
        }
        assert(k == 0);
        return fp;
    }

    fn push_tuple(
        self: *const Fp64,
        p: *ValuePool,
        t: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(p.tag(t) == .tuple);
        const n = p.fcn_len(t);
        var fp = self.extend_byte(fp0, 9);
        fp = self.extend_i32(fp, @intCast(n));
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, p.fcn_val_at(t, k));
            try stack.append(p.gpa, try p.mk_int(@as(i64, k) + 1));
        }
        assert(k == 0);
        return fp;
    }

    fn push_fcn(
        self: *const Fp64,
        p: *ValuePool,
        f: ValueId,
        fp0: u64,
        stack: *std.ArrayList(ValueId),
    ) Error!u64 {
        assert(p.tag(f) == .record or p.tag(f) == .fcn);
        const n = p.fcn_len(f);
        var fp = self.extend_byte(fp0, 9);
        fp = self.extend_i32(fp, @intCast(n));
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try stack.append(p.gpa, p.fcn_val_at(f, k));
            try stack.append(p.gpa, try p.fcn_dom_at(f, k));
        }
        assert(k == 0);
        return fp;
    }
};

pub const DiGraphSets = struct {
    nodes: ValueId,
    edges: ValueId,
};

/// Validates `G` (`[node |-> ..., edge |-> ...]`) and returns normalized node and edge sets.
pub fn dot_di_graph_init(p: *ValuePool, g: ValueId) Error!DiGraphSets {
    assert(p.consistent());
    assert(g != none);
    if (!p.is_fcn_like(g)) {
        return p.fail_value("An DiGraph must be a record. Value given: ", g, "");
    }
    const nv = try field(p, g, "node") orelse return p.fail_value(
        "A DiGraph record lacks field 'node': ",
        g,
        "",
    );
    const ev = try field(p, g, "edge") orelse return p.fail_value(
        "A DiGraph record lacks field 'edge': ",
        g,
        "",
    );
    const nodes = try p.elems(try stdlib.set_arg(p, nv, "DotDiGraph", 0));
    const edges = try p.elems(try stdlib.set_arg(p, ev, "DotDiGraph", 0));
    return .{ .nodes = nodes, .edges = edges };
}

/// Formats `GraphViz!DotDiGraph(G, vl, el)` matching `tlc2.overrides.GraphViz.dotDiGraph`.
pub fn dot_di_graph_format(
    ctx: *Ctx,
    nodes: ValueId,
    edges: ValueId,
    labels: []const ValueId,
) Error!ValueId {
    const p = ctx.pool;
    assert(p.consistent());
    const n_nodes = p.get(nodes).n;
    const n_edges = p.get(edges).n;
    assert(labels.len == n_nodes + n_edges);
    const hasher = Fp64.init(ctx.config.fingerprint);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(p.gpa);
    try out.appendSlice(p.gpa, "digraph MyGraph {");
    var i: u32 = 0;
    while (i < n_nodes) : (i += 1) {
        const node_fp = try hasher.hash_value(p, p.kid(nodes, i));
        try out.print(p.gpa, "{d}[label=", .{node_fp});
        try p.format_value(labels[i], &out);
        try out.appendSlice(p.gpa, "];");
    }
    var j: u32 = 0;
    while (j < n_edges) : (j += 1) {
        const e = p.kid(edges, j);
        if (p.tag(e) != .tuple or p.fcn_len(e) < 2) {
            return p.fail_value("DotDiGraph edge must be a tuple of length >= 2: ", e, "");
        }
        const from_fp = try hasher.hash_value(p, p.kid(e, 0));
        const to_fp = try hasher.hash_value(p, p.kid(e, 1));
        try out.print(p.gpa, "{d}->{d}[label=", .{ from_fp, to_fp });
        try p.format_value(labels[n_nodes + j], &out);
        try out.appendSlice(p.gpa, "];");
    }
    try out.append(p.gpa, '}');
    return p.mk_str_text(out.items);
}

// ==================================================================== tests

const testing = std.testing;

/// A string pool, value pool and builtin context for one test.
const TestPools = struct {
    strings: intern.StringPool,
    pool: ValuePool,
    ctx: Ctx,

    fn init(self: *TestPools) !void {
        try self.strings.init_in_place(testing.allocator);
        try self.pool.init_in_place(testing.allocator, &self.strings);
        self.ctx = Ctx.init(testing.allocator, &self.pool);
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
    }

    fn deinit(self: *TestPools) void {
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
        self.ctx.deinit();
        self.pool.deinit();
        self.strings.deinit(testing.allocator);
    }

    fn expect(self: *TestPools, v: ValueId, want: []const u8) !void {
        assert(v != none);
        assert(want.len > 0);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(testing.allocator);
        try self.pool.format_value(v, &out);
        try testing.expectEqualStrings(want, out.items);
    }
};

test "community: every override is a definition of its bundled module with the same arity" {
    const ast = @import("ast.zig");
    const parser = @import("parser.zig");
    const bundled = @import("bundled.zig");
    const gpa = testing.allocator;
    for (overrides) |o| {
        const source = bundled.get(o.module) orelse return error.TestUnexpectedResult;
        var strings: intern.StringPool = undefined;
        try strings.init_in_place(gpa);
        defer strings.deinit(gpa);
        var store: ast.AstStore = undefined;
        ast.AstStore.init_in_place(&store);
        defer store.deinit(gpa);
        const id = try parser.parse_module(gpa, &strings, &store, source);
        var arity: ?u32 = null;
        const defs = store.modules.items[id].defs;
        for (ast.AstStore.get_slice(ast.DefId, &store.def_ids, defs)) |d| {
            const def = store.defs.items[d];
            if (std.mem.eql(u8, strings.get(def.name), o.name)) arity = def.params.len;
        }
        const want: u32 = stdlib.table[stdlib.index_of(o.id)].info.arity;
        if (arity != want) std.debug.print("{s}!{s}\n", .{ o.module, o.name });
        try testing.expectEqual(@as(?u32, want), arity);
    }
}

test "community: JSON documents read as Gson reads them for tlc2.overrides.Json" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const doc =
        \\ {"b": [1, -2, 3.9, 1e2, true, false], "a": {"x": "é\n\"q\"", "x": "last"},
        \\  "e": [], "o": {}, "s": "😀"}
    ;
    const v = try json_parse(&t.pool, doc);
    try t.expect(v, "[b |-> <<1, -2, 3, 100, TRUE, FALSE>>, a |-> [x |-> \"last\"], " ++
        "e |-> <<>>, o |-> <<>>, s |-> \"\xf0\x9f\x98\x80\"]");
    try t.expect(try json_parse(&t.pool, "[[[]], 7]"), "<<<<<<>>>>, 7>>");
    const bad = [_][]const u8{ "", "[1,", "{\"a\" 1}", "[1] x", "null", "\"abc", "[1,]" };
    for (bad) |b| try testing.expectError(error.EvalFailed, json_parse(&t.pool, b));
}

test "community: Java String.format subset of the IO operators" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(testing.allocator);
    const params = [_][]const u8{ "a", "b" };
    try java_format(&t.pool, "%s-%s|%2$s%1$s|%1$S|100%%%n", &params, &out);
    try testing.expectEqualStrings("a-b|ba|A|100%\n", out.items);
    const bad = [_][]const u8{ "%d", "%s%s%s", "%3$s", "%", "%0$s" };
    for (bad) |b| {
        out.clearRetainingCapacity();
        try testing.expectError(error.EvalFailed, java_format(&t.pool, b, &params, &out));
    }
}

test "community: Bitwise follows Java's 32-bit semantics (tlc2.overrides.Bitwise)" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const Case = struct { id: Fn, a: i64, b: i64, want: []const u8 };
    const cases = [_]Case{
        .{ .id = .bit_not, .a = 5, .b = 0, .want = "2" },
        .{ .id = .bit_not, .a = 0, .b = 0, .want = "0" },
        .{ .id = .bit_not, .a = 8, .b = 0, .want = "7" },
        .{ .id = .bit_and, .a = 6, .b = 3, .want = "2" },
        .{ .id = .bit_or, .a = 6, .b = 3, .want = "7" },
        .{ .id = .bit_xor, .a = 6, .b = 3, .want = "5" },
        .{ .id = .shift_r, .a = 8, .b = 2, .want = "2" },
        .{ .id = .shift_r, .a = 8, .b = 32, .want = "8" },
        .{ .id = .shift_r, .a = -1, .b = 28, .want = "15" },
    };
    for (cases) |c| {
        const a = try t.pool.mk_int(c.a);
        const b = try t.pool.mk_int(c.b);
        const args: []const ValueId = if (c.id == .bit_not) &.{a} else &.{ a, b };
        try t.expect(try stdlib.call(&t.ctx, c.id, args), c.want);
    }
}

test "community: ChiSquare and Reduce agree with Apache Commons Math and DyadicRationals" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    // P(chi^2_2 <= 2) = 1 - e^-1; P(chi^2_1 <= 3.841459) = 0.95.
    try testing.expectApproxEqAbs(1 - @exp(@as(f64, -1)), gamma_p(1, 1), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.95), gamma_p(0.5, 3.841459 / 2.0), 1e-6);
    const p = &t.pool;
    var even: [6]ValueId = undefined;
    for (&even) |*x| x.* = try p.mk_int(10);
    const uniform = try p.mk_tuple(&even);
    var skew = even;
    skew[0] = try p.mk_int(60);
    const alpha = try p.mk_str_text("0.05");
    try t.expect(try chi_square(p, uniform, uniform, alpha), "TRUE");
    try t.expect(try chi_square(p, uniform, try p.mk_tuple(&skew), alpha), "FALSE");
    const vals = [_]ValueId{ try p.mk_int(8), try p.mk_int(6) };
    const r = try record(p, &.{ "den", "num" }, &vals);
    try t.expect(try dyadic_reduce(p, r), "[den |-> 4, num |-> 3]");
}

test "community: edge cases for Bitwise overflow, ChiSquare, Graphs, Json and empty paths" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const big = try p.mk_int(@as(i64, std.math.maxInt(i32)) + 10);
    const one = try p.mk_int(1);
    try testing.expectError(error.EvalFailed, stdlib.call(&t.ctx, .bit_and, &.{ big, one }));
    try testing.expectError(error.EvalFailed, stdlib.call(&t.ctx, .bit_not, &.{big}));
    const alpha = try p.mk_str_text("0.05");
    const zeros = try p.mk_tuple(&.{ try p.mk_int(0), try p.mk_int(0) });
    const pos = try p.mk_tuple(&.{ try p.mk_int(5), try p.mk_int(5) });
    try testing.expectError(error.EvalFailed, chi_square(p, pos, zeros, alpha));
    const rec = try record(p, &.{ "a", "b" }, &.{ try p.mk_int(5), try p.mk_int(5) });
    try testing.expectError(error.EvalFailed, chi_square(p, pos, rec, alpha));
    const s12 = try p.mk_set(&.{ try p.mk_int(1), try p.mk_int(2) });
    const nodes = try p.mk_set(&.{s12});
    try testing.expectEqual(@as(?u32, 0), try index_in(p, nodes, try p.mk_interval(1, 2)));
    try testing.expectError(error.EvalFailed, json_parse(p, "+1"));
    try t.expect(try json_parse(p, "{\"\": 1}"), "[\"\" |-> 1]");
    const empty = try p.mk_str_text("");
    try t.expect(try csv_records(&t.ctx, empty), "0");
}

test "community: VOS binary and gzip round-trip for IOSerialize and IODeserialize" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const rec = try record(p, &.{ "k", "v" }, &.{
        try p.mk_str_text("op"),
        try p.mk_set(&.{ try p.mk_int(1), try p.mk_int(2) }),
    });
    const tup = try p.mk_tuple(&.{ rec, p.mk_bool(true), try p.mk_interval(1, 3) });
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(testing.allocator);
    try vos_encode(p, tup, &raw);
    const decoded = try vos_decode(p, raw.items);
    try testing.expect(try p.value_eq(tup, decoded));
    const gz = try gzip_compress(testing.allocator, raw.items);
    defer testing.allocator.free(gz);
    const ungz = try gzip_decompress(p, gz);
    defer testing.allocator.free(ungz);
    try testing.expectEqualSlices(u8, raw.items, ungz);
    const decoded_gz = try vos_decode(p, ungz);
    try testing.expect(try p.value_eq(tup, decoded_gz));
}

test "wave30: DyadicRationals Add, Half, IsDyadicRational match TLA+ definition and errors" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const z = try record(p, &.{ "den", "num" }, &.{ try p.mk_int(1), try p.mk_int(0) });
    const half = try record(p, &.{ "den", "num" }, &.{ try p.mk_int(2), try p.mk_int(1) });
    const qtr = try record(p, &.{ "den", "num" }, &.{ try p.mk_int(4), try p.mk_int(1) });
    const bad = try record(p, &.{ "den", "num" }, &.{ try p.mk_int(3), try p.mk_int(1) });
    const zero_den = try record(p, &.{ "den", "num" }, &.{ try p.mk_int(0), try p.mk_int(1) });
    try t.expect(try dyadic_add(p, z, qtr), "[den |-> 4, num |-> 1]");
    try t.expect(try dyadic_add(p, half, half), "[den |-> 1, num |-> 1]");
    try t.expect(try dyadic_add(p, half, qtr), "[den |-> 4, num |-> 3]");
    try t.expect(try dyadic_half(p, half), "[den |-> 4, num |-> 1]");
    try t.expect(try dyadic_half(p, z), "[den |-> 1, num |-> 0]");
    try t.expect(try dyadic_is_dyadic(p, z), "TRUE");
    try t.expect(try dyadic_is_dyadic(p, half), "TRUE");
    try t.expect(try dyadic_is_dyadic(p, qtr), "TRUE");
    try t.expect(try dyadic_is_dyadic(p, bad), "FALSE");
    try t.expect(try dyadic_is_dyadic(p, zero_den), "FALSE");
    try testing.expectError(error.EvalFailed, dyadic_add(p, half, zero_den));
}
