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
const assert = std.debug.assert;
const apalache_ops = @import("apalache_ops.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const Fn = stdlib.Fn;
const Ctx = stdlib.Ctx;
const none = value.none;
const community_files = @import("community_files.zig");
const community_fp64 = @import("community_fp64.zig");
const community_graph = @import("community_graph.zig");
const community_io = @import("community_io.zig");
const community_json = @import("community_json.zig");
const community_math = @import("community_math.zig");
const community_util = @import("community_util.zig");
const community_vos = @import("community_vos.zig");

const cbor_deserialize = community_files.cbor_deserialize;
const cbor_serialize = community_files.cbor_serialize;
const csv_read = community_files.csv_read;
const csv_records = community_files.csv_records;
const csv_write = community_files.csv_write;
const csv_write_record = community_files.csv_write_record;
const deserialize_txt = community_files.deserialize_txt;
const from_cbor = community_files.from_cbor;
const io_deserialize = community_files.io_deserialize;
const io_serialize = community_files.io_serialize;
const json_deserialize = community_files.json_deserialize;
const json_serialize = community_files.json_serialize;
const to_cbor = community_files.to_cbor;
const connected_components = community_graph.connected_components;
const connected_in = community_graph.connected_in;
const index_in = community_graph.index_in;
const node_of_ring_network = community_graph.node_of_ring_network;
const point_on_line = community_graph.point_on_line;
const simple_path = community_graph.simple_path;
const strongly_connected = community_graph.strongly_connected;
const svg_elem_to_string = community_graph.svg_elem_to_string;
const atoi = community_io.atoi;
const io_env = community_io.io_env;
const io_exec = community_io.io_exec;
const java_format = community_io.java_format;
const serialize_txt = community_io.serialize_txt;
const chi_square = community_math.chi_square;
const dyadic_add = community_math.dyadic_add;
const dyadic_half = community_math.dyadic_half;
const dyadic_is_dyadic = community_math.dyadic_is_dyadic;
const dyadic_reduce = community_math.dyadic_reduce;
const gamma_p = community_math.gamma_p;
const field = community_util.field;
const hosted = community_util.hosted;
const record = community_util.record;
const gzip_compress = community_vos.gzip_compress;
const gzip_decompress = community_vos.gzip_decompress;
const vos_decode = community_vos.vos_decode;
const vos_encode = community_vos.vos_encode;

pub const json_parse = community_json.json_parse;
pub const DiGraphSets = community_fp64.DiGraphSets;
pub const dot_di_graph_init = community_fp64.dot_di_graph_init;
pub const dot_di_graph_format = community_fp64.dot_di_graph_format;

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

// ==================================================================== TLCExt

fn tlc_get_or_default(ctx: *Ctx, key: ValueId, default: ValueId) Error!ValueId {
    assert(key != none);
    assert(default != none);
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
    assert(kv != none);
    assert(s != none);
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
    assert(k > 0);
    assert(k < n);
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
    assert(nv != none);
    assert(kv != none);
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
    assert(kv != none);
    assert(nv != none);
    assert(s != none);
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

// ==================================================================== tests

const testing = std.testing;

/// A string pool, value pool and builtin context for one test.
const TestPools = @import("test_support.zig").TestPools;

test "community: every override is a definition of its bundled module with the same arity" {
    const ast = @import("ast.zig");
    const bundled = @import("bundled.zig");
    const parser = @import("parser.zig");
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
