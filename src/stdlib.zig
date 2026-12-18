//! Native implementations of the TLA+ standard modules (Naturals, Integers, Reals, Sequences,
//! FiniteSets, TLC, Bags) and of the core community modules (FiniteSetsExt, SequencesExt,
//! Functions, Folds, Bitwise).
//!
//! Builtins that take operator arguments (SelectSeq, FoldSet, SortSeq, ...) never call back into
//! the evaluator. They are written as small coroutines (`ho_step`): each step either asks the
//! evaluator to apply one of the operator arguments to some values, or returns the result. The
//! evaluator drives them from its explicit frame stack, so no call chain ever recurses.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");
const community = @import("community.zig");
const apalache_ops = @import("apalache_ops.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const Error = value.Error;
const none = value.none;
const StrId = intern.StrId;

pub const Fn = enum(u16) {
    // constants
    nat,
    int_set,
    real_set,
    boolean_set,
    string_set,
    any_set,
    empty_bag,
    infinity,
    // operators that are also written as symbols
    plus,
    minus,
    times,
    lt,
    le,
    gt,
    ge,
    div_floor,
    div_real,
    mod_op,
    pow_op,
    dot_dot,
    uminus,
    cup,
    cap,
    set_minus,
    concat,
    colon_gt,
    at_at,
    // Sequences
    seq,
    len,
    append,
    head,
    tail,
    sub_seq,
    select_seq,
    // FiniteSets
    is_finite_set,
    cardinality,
    // TLC
    print,
    print_t,
    assert_op,
    java_time,
    tlc_get,
    tlc_set,
    permutations,
    sort_seq,
    random_element,
    to_string,
    tlc_eval,
    assert_eq,
    // Bags
    is_a_bag,
    bag_to_set,
    set_to_bag,
    bag_in,
    bag_plus,
    bag_minus,
    bag_union,
    sq_subseteq,
    sub_bag,
    bag_of_all,
    bag_cardinality,
    copies_in,
    // FiniteSetsExt
    fold_set,
    quantify,
    sum_set,
    product_set,
    max,
    min,
    k_subset,
    // Functions
    range,
    is_injective,
    anti_function,
    restrict,
    restrict_domain,
    restrict_values,
    fold_function,
    fold_function_on_set,
    // Folds
    map_then_fold_set,
    // SequencesExt
    fold_seq,
    fold_left,
    fold_right,
    to_set,
    reverse,
    cons,
    front,
    last,
    is_prefix,
    is_suffix,
    contains,
    set_to_seq,
    remove_first,
    insert_at,
    remove_at,
    replace_at,
    select_in_seq,
    select_last_in_seq,
    set_to_sort_seq,
    longest_common_prefix,
    bounded_seq,
    seq_of,
    replace_all_subseqs,
    // BagsExt
    fold_bag,
    // VectorClocks
    causal_order,
    is_causal_order,
    // GraphViz
    dot_di_graph,
    // Json
    to_json,
    to_json_array,
    to_json_object,
    // Bitwise
    bit_and,
    bit_or,
    bit_xor,
    bit_not,
    shift_r,
    // TLCExt (TLC's Java module tlc2.module.TLCExt)
    tlc_get_or_default,
    tlc_get_and_set,
    tlc_noop,
    tlc_model_value,
    tlc_fp,
    tlc_defer,
    tlc_cache,
    tlc_eval_definition,
    pick_successor,
    counter_example,
    to_trace,
    tlc_trace,
    assert_error,
    // Randomization (tlc2.module.Randomization)
    random_subset,
    random_set_of_subsets,
    test_random_set_of_subsets,
    // Json (CommunityModules tlc2.overrides.Json)
    json_serialize,
    json_deserialize,
    nd_json_serialize,
    nd_json_deserialize,
    // CBOR (CommunityModules tlc2.overrides.CBOR)
    to_cbor,
    from_cbor,
    cbor_serialize,
    cbor_deserialize,
    // IOUtils
    io_env,
    io_exec,
    io_env_exec,
    io_exec_template,
    io_env_exec_template,
    atoi,
    serialize_txt,
    deserialize_txt,
    io_serialize,
    io_deserialize,
    // CSV
    csv_write,
    csv_write_record,
    csv_read,
    csv_records,
    // SVG
    svg_elem_to_string,
    node_of_ring_network,
    nodes_of_directed_multi_graph,
    point_on_line,
    // Graphs and UndirectedGraphs
    graph_simple_path,
    graph_are_connected_in,
    graph_is_strongly_connected,
    ugraph_simple_path,
    ugraph_are_connected_in,
    ugraph_connected_components,
    // Statistics and DyadicRationals
    chi_square,
    dyadic_reduce,
    dyadic_add,
    dyadic_half,
    dyadic_is_dyadic,
    // Combinatorics and _Possible
    choose_binom,
    possible_counts,
    // Apalache, Variants, Option. ApaFoldSet and ApaFoldSeqLeft are not builtins: TLC evaluates
    // their recursive definitions in Apalache.tla, which never force an ignored accumulator.
    apa_mk_seq,
    apa_set_as_fun,
    apa_fun_as_seq,
    apa_repeat,
    apa_skolem,
    apa_expand,
    apa_const_cardinality,
    apa_guess,
    apa_gen,
    variant_mk,
    variant_tag,
    variant_get_unsafe,
    variant_get_or_else,
    variant_filter,
    option_some,
    option_none,
    option_is_some,
    option_is_none,
    option_get_or_else,
    option_map,
};

pub const Kind = enum(u8) {
    /// zero-arity value (Nat, BOOLEAN, ...)
    constant,
    /// all arguments are values; the result depends only on them
    pure,
    /// reads or writes evaluator state (Print, TLCGet, RandomElement, ...)
    impure,
    /// takes operator arguments: run through `ho_step`
    higher_order,
};

pub const Info = struct {
    id: Fn,
    arity: u8,
    /// bit k set: parameter k is an operator
    ops: u8,
    kind: Kind,
};

const Entry = struct { name: []const u8, info: Info };

fn e(name: []const u8, id: Fn, arity: u8, ops: u8, kind: Kind) Entry {
    assert(name.len > 0);
    assert(arity <= 5);
    return .{ .name = name, .info = .{ .id = id, .arity = arity, .ops = ops, .kind = kind } };
}

/// Every builtin with the names TLA+ source can use for it.
pub const table = [_]Entry{
    e("Nat", .nat, 0, 0, .constant),
    e("Int", .int_set, 0, 0, .constant),
    e("Real", .real_set, 0, 0, .constant),
    e("BOOLEAN", .boolean_set, 0, 0, .constant),
    e("STRING", .string_set, 0, 0, .constant),
    e("Any", .any_set, 0, 0, .constant),
    e("EmptyBag", .empty_bag, 0, 0, .constant),
    e("Infinity", .infinity, 0, 0, .constant),
    e("+", .plus, 2, 0, .pure),
    e("-", .minus, 2, 0, .pure),
    e("*", .times, 2, 0, .pure),
    e("<", .lt, 2, 0, .pure),
    e("<=", .le, 2, 0, .pure),
    e("=<", .le, 2, 0, .pure),
    e("\\leq", .le, 2, 0, .pure),
    e(">", .gt, 2, 0, .pure),
    e(">=", .ge, 2, 0, .pure),
    e("\\geq", .ge, 2, 0, .pure),
    e("\\div", .div_floor, 2, 0, .pure),
    e("/", .div_real, 2, 0, .pure),
    e("%", .mod_op, 2, 0, .pure),
    e("^", .pow_op, 2, 0, .pure),
    e("..", .dot_dot, 2, 0, .pure),
    e("-.", .uminus, 1, 0, .pure),
    e("\\cup", .cup, 2, 0, .pure),
    e("\\union", .cup, 2, 0, .pure),
    e("\\cap", .cap, 2, 0, .pure),
    e("\\intersect", .cap, 2, 0, .pure),
    e("\\", .set_minus, 2, 0, .pure),
    e("\\o", .concat, 2, 0, .pure),
    e("\\circ", .concat, 2, 0, .pure),
    e(":>", .colon_gt, 2, 0, .pure),
    e("@@", .at_at, 2, 0, .pure),
    e("Seq", .seq, 1, 0, .pure),
    e("Len", .len, 1, 0, .pure),
    e("Append", .append, 2, 0, .pure),
    e("Head", .head, 1, 0, .pure),
    e("Tail", .tail, 1, 0, .pure),
    e("SubSeq", .sub_seq, 3, 0, .pure),
    e("SelectSeq", .select_seq, 2, 0b10, .higher_order),
    e("IsFiniteSet", .is_finite_set, 1, 0, .pure),
    e("Cardinality", .cardinality, 1, 0, .pure),
    e("Print", .print, 2, 0, .impure),
    e("PrintT", .print_t, 1, 0, .impure),
    e("Assert", .assert_op, 2, 0, .impure),
    e("JavaTime", .java_time, 0, 0, .impure),
    e("TLCGet", .tlc_get, 1, 0, .impure),
    e("TLCSet", .tlc_set, 2, 0, .impure),
    e("Permutations", .permutations, 1, 0, .pure),
    e("SortSeq", .sort_seq, 2, 0b10, .higher_order),
    e("RandomElement", .random_element, 1, 0, .impure),
    e("ToString", .to_string, 1, 0, .pure),
    e("TLCEval", .tlc_eval, 1, 0, .pure),
    e("AssertEq", .assert_eq, 2, 0, .impure),
    e("IsABag", .is_a_bag, 1, 0, .pure),
    e("BagToSet", .bag_to_set, 1, 0, .pure),
    e("SetToBag", .set_to_bag, 1, 0, .pure),
    e("BagIn", .bag_in, 2, 0, .pure),
    e("\\oplus", .bag_plus, 2, 0, .pure),
    e("(+)", .bag_plus, 2, 0, .pure),
    e("\\ominus", .bag_minus, 2, 0, .pure),
    e("(-)", .bag_minus, 2, 0, .pure),
    e("BagUnion", .bag_union, 1, 0, .pure),
    e("\\sqsubseteq", .sq_subseteq, 2, 0, .pure),
    e("SubBag", .sub_bag, 1, 0, .pure),
    e("BagOfAll", .bag_of_all, 2, 0b01, .higher_order),
    e("BagCardinality", .bag_cardinality, 1, 0, .pure),
    e("CopiesIn", .copies_in, 2, 0, .pure),
    e("FoldSet", .fold_set, 3, 0b001, .higher_order),
    e("Quantify", .quantify, 2, 0b10, .higher_order),
    e("SumSet", .sum_set, 1, 0, .pure),
    e("ProductSet", .product_set, 1, 0, .pure),
    e("Max", .max, 1, 0, .pure),
    e("Min", .min, 1, 0, .pure),
    e("kSubset", .k_subset, 2, 0, .pure),
    e("Range", .range, 1, 0, .pure),
    e("IsInjective", .is_injective, 1, 0, .pure),
    e("AntiFunction", .anti_function, 1, 0, .pure),
    e("Restrict", .restrict, 2, 0, .pure),
    e("RestrictDomain", .restrict_domain, 2, 0b10, .higher_order),
    e("RestrictValues", .restrict_values, 2, 0b10, .higher_order),
    e("FoldFunction", .fold_function, 3, 0b001, .higher_order),
    e("FoldFunctionOnSet", .fold_function_on_set, 4, 0b0001, .higher_order),
    e("MapThenFoldSet", .map_then_fold_set, 5, 0b01101, .higher_order),
    e("FoldSeq", .fold_seq, 3, 0b001, .higher_order),
    e("FoldLeft", .fold_left, 3, 0b001, .higher_order),
    e("FoldRight", .fold_right, 3, 0b001, .higher_order),
    e("ToSet", .to_set, 1, 0, .pure),
    e("Reverse", .reverse, 1, 0, .pure),
    e("Cons", .cons, 2, 0, .pure),
    e("Front", .front, 1, 0, .pure),
    e("Last", .last, 1, 0, .pure),
    e("IsPrefix", .is_prefix, 2, 0, .pure),
    e("IsSuffix", .is_suffix, 2, 0, .pure),
    e("Contains", .contains, 2, 0, .pure),
    e("SetToSeq", .set_to_seq, 1, 0, .pure),
    e("RemoveFirst", .remove_first, 2, 0, .pure),
    e("InsertAt", .insert_at, 3, 0, .pure),
    e("RemoveAt", .remove_at, 2, 0, .pure),
    e("ReplaceAt", .replace_at, 3, 0, .pure),
    e("SelectInSeq", .select_in_seq, 2, 0b10, .higher_order),
    e("SelectLastInSeq", .select_last_in_seq, 2, 0b10, .higher_order),
    e("SetToSortSeq", .set_to_sort_seq, 2, 0b10, .higher_order),
    e("LongestCommonPrefix", .longest_common_prefix, 1, 0, .pure),
    e("BoundedSeq", .bounded_seq, 2, 0, .pure),
    e("SeqOf", .seq_of, 2, 0, .pure),
    e("ReplaceAllSubSeqs", .replace_all_subseqs, 3, 0, .pure),
    e("FoldBag", .fold_bag, 3, 0b001, .higher_order),
    e("CausalOrder", .causal_order, 4, 0b1110, .higher_order),
    e("IsCausalOrder", .is_causal_order, 2, 0b10, .higher_order),
    e("DotDiGraph", .dot_di_graph, 3, 0b110, .higher_order),
    e("ToJson", .to_json, 1, 0, .pure),
    e("ToJsonArray", .to_json_array, 1, 0, .pure),
    e("ToJsonObject", .to_json_object, 1, 0, .pure),
    e("&", .bit_and, 2, 0, .pure),
    e("|", .bit_or, 2, 0, .pure),
    e("^^", .bit_xor, 2, 0, .pure),
    e("Not", .bit_not, 1, 0, .pure),
    e("shiftR", .shift_r, 2, 0, .pure),
    e("TLCGetOrDefault", .tlc_get_or_default, 2, 0, .impure),
    e("TLCGetAndSet", .tlc_get_and_set, 4, 0b0010, .pure),
    e("TLCNoOp", .tlc_noop, 1, 0, .pure),
    e("TLCModelValue", .tlc_model_value, 1, 0, .pure),
    e("TLCFP", .tlc_fp, 1, 0, .pure),
    e("TLCDefer", .tlc_defer, 1, 0, .pure),
    e("TLCCache", .tlc_cache, 2, 0, .pure),
    e("TLCEvalDefinition", .tlc_eval_definition, 1, 0, .pure),
    e("PickSuccessor", .pick_successor, 1, 0, .pure),
    e("CounterExample", .counter_example, 0, 0, .pure),
    e("ToTrace", .to_trace, 1, 0, .pure),
    e("Trace", .tlc_trace, 0, 0, .pure),
    e("AssertError", .assert_error, 2, 0, .pure),
    e("RandomSubset", .random_subset, 2, 0, .impure),
    e("RandomSetOfSubsets", .random_set_of_subsets, 3, 0, .impure),
    e("TestRandomSetOfSubsets", .test_random_set_of_subsets, 3, 0, .impure),
    e("JsonSerialize", .json_serialize, 2, 0, .impure),
    e("JsonDeserialize", .json_deserialize, 1, 0, .impure),
    e("ndJsonSerialize", .nd_json_serialize, 2, 0, .impure),
    e("ndJsonDeserialize", .nd_json_deserialize, 1, 0, .impure),
    e("ToCBOR", .to_cbor, 1, 0, .pure),
    e("FromCBOR", .from_cbor, 1, 0, .pure),
    e("CBORSerialize", .cbor_serialize, 2, 0, .impure),
    e("CBORDeserialize", .cbor_deserialize, 1, 0, .impure),
    e("IOEnv", .io_env, 0, 0, .pure),
    e("IOExec", .io_exec, 1, 0, .impure),
    e("IOEnvExec", .io_env_exec, 2, 0, .impure),
    e("IOExecTemplate", .io_exec_template, 2, 0, .impure),
    e("IOEnvExecTemplate", .io_env_exec_template, 3, 0, .impure),
    e("atoi", .atoi, 1, 0, .pure),
    e("Serialize", .serialize_txt, 3, 0, .impure),
    e("Deserialize", .deserialize_txt, 2, 0, .impure),
    e("IOSerialize", .io_serialize, 3, 0, .impure),
    e("IODeserialize", .io_deserialize, 2, 0, .impure),
    e("CSVWrite", .csv_write, 3, 0, .impure),
    e("CSVWriteRecord", .csv_write_record, 4, 0, .impure),
    e("CSVRead", .csv_read, 3, 0, .impure),
    e("CSVRecords", .csv_records, 1, 0, .impure),
    e("SVGElemToString", .svg_elem_to_string, 1, 0, .pure),
    e("NodeOfRingNetwork", .node_of_ring_network, 5, 0, .pure),
    e("NodesOfDirectedMultiGraph", .nodes_of_directed_multi_graph, 3, 0, .pure),
    e("PointOnLine", .point_on_line, 3, 0, .pure),
    e("SimplePath", .graph_simple_path, 1, 0, .pure),
    e("AreConnectedIn", .graph_are_connected_in, 3, 0, .pure),
    e("IsStronglyConnected", .graph_is_strongly_connected, 1, 0, .pure),
    e("SimplePath", .ugraph_simple_path, 1, 0, .pure),
    e("AreConnectedIn", .ugraph_are_connected_in, 3, 0, .pure),
    e("ConnectedComponents", .ugraph_connected_components, 1, 0, .pure),
    e("ChiSquare", .chi_square, 3, 0, .pure),
    e("Reduce", .dyadic_reduce, 1, 0, .pure),
    e("Add", .dyadic_add, 2, 0, .pure),
    e("Half", .dyadic_half, 1, 0, .pure),
    e("IsDyadicRational", .dyadic_is_dyadic, 1, 0, .pure),
    e("choose", .choose_binom, 2, 0, .pure),
    e("_Counts", .possible_counts, 0, 0, .impure),
    // Apalache, Variants, Option
    e("MkSeq", .apa_mk_seq, 2, 0b10, .higher_order),
    e("SetAsFun", .apa_set_as_fun, 1, 0, .pure),
    e("FunAsSeq", .apa_fun_as_seq, 3, 0, .pure),
    e("Repeat", .apa_repeat, 3, 0b001, .higher_order),
    e("Skolem", .apa_skolem, 1, 0, .pure),
    e("Expand", .apa_expand, 1, 0, .pure),
    e("ConstCardinality", .apa_const_cardinality, 1, 0, .pure),
    e("Guess", .apa_guess, 1, 0, .pure),
    e("Gen", .apa_gen, 1, 0, .pure),
    e("Variant", .variant_mk, 2, 0, .pure),
    e("VariantTag", .variant_tag, 1, 0, .pure),
    e("VariantGetUnsafe", .variant_get_unsafe, 2, 0, .pure),
    e("VariantGetOrElse", .variant_get_or_else, 3, 0, .pure),
    e("VariantFilter", .variant_filter, 2, 0, .pure),
    e("Some", .option_some, 1, 0, .pure),
    e("None", .option_none, 0, 0, .pure),
    e("IsSome", .option_is_some, 1, 0, .pure),
    e("IsNone", .option_is_none, 1, 0, .pure),
    e("OptionGetOrElse", .option_get_or_else, 2, 0, .pure),
    e("OptionMap", .option_map, 2, 0b01, .higher_order),
};

comptime {
    assert(table.len < 256);
    for (table) |x| assert(x.info.arity <= 5);
}

/// The first table entry for builtin `id` (two modules may give one name different builtins).
pub fn index_of(id: Fn) u32 {
    comptime assert(table.len < 256);
    for (table, 0..) |x, k| {
        if (x.info.id == id) {
            assert(x.name.len > 0);
            return @intCast(k);
        }
    }
    unreachable;
}

comptime {
    @setEvalBranchQuota(table.len * table.len * 8);
    for (std.enums.values(Fn)) |id| _ = index_of(id);
}

pub fn find(name: []const u8) ?Info {
    comptime assert(table.len > 0);
    assert(name.len <= std.math.maxInt(u32));
    for (table) |x| {
        if (std.mem.eql(u8, x.name, name)) return x.info;
    }
    return null;
}

/// Standard modules whose source is replaced entirely by the builtins above.
pub const std_modules = [_][]const u8{
    "Naturals", "Integers", "Reals",  "Sequences",     "FiniteSets",
    "TLC",      "Bags",     "TLCExt", "Randomization", "Json",
};

const naturals_exports = [_][]const u8{
    "Nat",   "+", "-",     "*",  "^", "<", ">", "<=", "=<", "\\leq", ">=",
    "\\geq", "%", "\\div", "..",
};
const integers_exports = naturals_exports ++ [_][]const u8{ "Int", "-." };
const reals_exports = integers_exports ++ [_][]const u8{ "Real", "/", "Infinity" };

/// The operators each standard module makes visible to a module that EXTENDS it (the non-LOCAL
/// definitions of its source in tla2tools.jar, with the modules it EXTENDS).
const std_export_table = [_]struct { module: []const u8, names: []const []const u8 }{
    .{ .module = "Naturals", .names = &naturals_exports },
    .{ .module = "Integers", .names = &integers_exports },
    .{ .module = "Reals", .names = &reals_exports },
    .{ .module = "Sequences", .names = &.{
        "Seq", "Len", "\\o", "\\circ", "Append", "Head", "Tail", "SubSeq", "SelectSeq",
    } },
    .{ .module = "FiniteSets", .names = &.{ "IsFiniteSet", "Cardinality" } },
    .{ .module = "TLC", .names = &.{
        "Print",        "PrintT",  "Assert",        "JavaTime", "TLCGet",   "TLCSet",  ":>", "@@",
        "Permutations", "SortSeq", "RandomElement", "Any",      "ToString", "TLCEval",
    } },
    .{ .module = "Bags", .names = &.{
        "IsABag",   "BagToSet",       "SetToBag", "BagIn",    "EmptyBag",     "(+)",
        "\\oplus",  "(-)",            "\\ominus", "BagUnion", "\\sqsubseteq", "SubBag",
        "BagOfAll", "BagCardinality", "CopiesIn",
    } },
    .{ .module = "TLCExt", .names = &.{
        "AssertEq",       "AssertError", "TLCGetOrDefault", "TLCGetAndSet",      "Trace",
        "CounterExample", "ToTrace",     "TLCModelValue",   "TLCDefer",          "TLCNoOp",
        "PickSuccessor",  "TLCCache",    "TLCFP",           "TLCEvalDefinition",
    } },
    .{ .module = "Randomization", .names = &.{
        "RandomSubset", "RandomSetOfSubsets", "TestRandomSetOfSubsets",
    } },
    .{ .module = "Json", .names = &.{
        "ToJson",          "ToJsonArray",     "ToJsonObject",      "JsonSerialize",
        "JsonDeserialize", "ndJsonSerialize", "ndJsonDeserialize",
    } },
};

comptime {
    assert(std_export_table.len == std_modules.len);
    for (std_export_table, std_modules) |x, m| assert(std.mem.eql(u8, x.module, m));
}

/// Whether the standard module `module` exports an operator named `name` (SANY rejects a module
/// that EXTENDS it and defines the same name).
pub fn std_module_exports(module: []const u8, name: []const u8) bool {
    assert(module.len > 0);
    assert(name.len > 0);
    for (std_export_table) |x| {
        if (!std.mem.eql(u8, x.module, module)) continue;
        for (x.names) |n| {
            if (std.mem.eql(u8, n, name)) return true;
        }
        return false;
    }
    return false;
}

/// Symbols SANY puts in the context for each standard module (used for TLC's variable order).
pub fn std_symbol_count(name: []const u8) ?u32 {
    assert(name.len <= std.math.maxInt(u32));
    const names = [_][]const u8{
        "Naturals", "Integers", "Reals",  "Sequences",     "FiniteSets",
        "TLC",      "Bags",     "TLCExt", "Randomization", "Json",
    };
    const counts = [_]u32{ 12, 2, 3, 8, 2, 14, 12, 14, 4, 7 };
    comptime assert(names.len == counts.len);
    for (names, counts) |n, c| {
        if (std.mem.eql(u8, n, name)) return c;
    }
    return null;
}

pub fn is_std_module(name: []const u8) bool {
    comptime assert(std_modules.len == 10);
    assert(name.len <= std.math.maxInt(u32));
    for (std_modules) |m| {
        if (std.mem.eql(u8, m, name)) return true;
    }
    return false;
}

pub const std_mask_naturals: u32 = 1 << 0;
pub const std_mask_integers: u32 = 1 << 1;
pub const std_mask_reals: u32 = 1 << 2;
pub const std_mask_sequences: u32 = 1 << 3;
pub const std_mask_finitesets: u32 = 1 << 4;
pub const std_mask_tlc: u32 = 1 << 5;
pub const std_mask_bags: u32 = 1 << 6;
pub const std_mask_tlcext: u32 = 1 << 7;
pub const std_mask_randomization: u32 = 1 << 8;
pub const std_mask_json: u32 = 1 << 9;
pub const std_mask_community_only: u32 = 1 << 31;

/// Bitmask of standard modules made visible by `EXTENDS name` (Integers extends Naturals;
/// Reals extends Integers; TLC/Sequences keep Naturals LOCAL).
pub fn std_module_mask(name: []const u8) u32 {
    comptime assert(std_modules.len == 10);
    assert(name.len <= std.math.maxInt(u32));
    if (std.mem.eql(u8, name, "Naturals")) return std_mask_naturals;
    if (std.mem.eql(u8, name, "Integers")) return std_mask_integers | std_mask_naturals;
    if (std.mem.eql(u8, name, "Reals")) {
        return std_mask_reals | std_mask_integers | std_mask_naturals;
    }
    if (std.mem.eql(u8, name, "Sequences")) return std_mask_sequences;
    if (std.mem.eql(u8, name, "FiniteSets")) return std_mask_finitesets;
    if (std.mem.eql(u8, name, "TLC")) return std_mask_tlc;
    if (std.mem.eql(u8, name, "Bags")) return std_mask_bags;
    if (std.mem.eql(u8, name, "TLCExt")) return std_mask_tlcext;
    if (std.mem.eql(u8, name, "Randomization")) return std_mask_randomization;
    if (std.mem.eql(u8, name, "Json")) return std_mask_json;
    return 0;
}

/// Required standard-module bit for builtin table index `bi` (0 = language built-in,
/// `std_mask_community_only` = must be imported via community module symbol table).
pub fn builtin_std_mask(bi: u32) u32 {
    assert(bi < table.len);
    const id = table[bi].info.id;
    assert(@backingInt(id) < std.enums.values(Fn).len);
    return switch (id) {
        .boolean_set, .string_set, .cup, .cap, .set_minus => 0,
        .nat, .plus, .minus, .times, .lt, .le, .gt, .ge => std_mask_naturals,
        .div_floor, .mod_op, .pow_op, .dot_dot => std_mask_naturals,
        .int_set, .uminus => std_mask_integers,
        .real_set, .div_real, .infinity => std_mask_reals,
        .seq, .len, .append, .head, .tail, .sub_seq, .select_seq, .concat => std_mask_sequences,
        .is_finite_set, .cardinality => std_mask_finitesets,
        .print, .print_t, .assert_op, .java_time, .tlc_get, .tlc_set => std_mask_tlc,
        .permutations, .sort_seq, .random_element, .any_set, .to_string => std_mask_tlc,
        .tlc_eval, .colon_gt, .at_at => std_mask_tlc,
        .empty_bag, .is_a_bag, .bag_to_set, .set_to_bag, .bag_in => std_mask_bags,
        .bag_plus, .bag_minus, .bag_union, .sq_subseteq, .sub_bag => std_mask_bags,
        .bag_of_all, .bag_cardinality, .copies_in => std_mask_bags,
        .assert_eq, .assert_error, .tlc_get_or_default, .tlc_get_and_set => std_mask_tlcext,
        .tlc_trace, .counter_example, .to_trace, .tlc_model_value => std_mask_tlcext,
        .tlc_defer, .tlc_noop, .pick_successor, .tlc_cache, .tlc_fp => std_mask_tlcext,
        .tlc_eval_definition => std_mask_tlcext,
        .random_subset,
        .random_set_of_subsets,
        .test_random_set_of_subsets,
        => std_mask_randomization,
        .to_json, .to_json_array, .to_json_object, .json_serialize => std_mask_json,
        .json_deserialize, .nd_json_serialize, .nd_json_deserialize => std_mask_json,
        else => std_mask_community_only,
    };
}

/// Modules whose bundled (or on-disk) source has definitions that `community.zig` replaces.
pub fn is_community_module(name: []const u8) bool {
    assert(name.len <= std.math.maxInt(u32));
    assert(community.overrides.len > 0);
    return community.is_module(name);
}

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

/// Evaluator state the impure builtins read or write.
pub const Ctx = struct {
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    print_log: std.ArrayList(u8) = .empty,
    /// also write Print output to stderr
    echo: bool = false,
    reg_keys: std.ArrayList(ValueId) = .empty,
    reg_vals: std.ArrayList(ValueId) = .empty,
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
        self.print_log.deinit(self.gpa);
        self.reg_keys.deinit(self.gpa);
        self.reg_vals.deinit(self.gpa);
    }

    /// Resets per-run impure context state in place (zero allocations) for prepared-model reuse.
    pub fn reset_for_reuse(self: *Ctx, base_rng: u64, base_config: Config) void {
        assert(self.pool.consistent());
        assert(base_rng != 0);
        self.print_log.clearRetainingCapacity();
        self.reg_keys.clearRetainingCapacity();
        self.reg_vals.clearRetainingCapacity();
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

// ==================================================================== argument helpers

const ord_names = [_][]const u8{ "first", "second", "third", "fourth", "fifth" };

fn indefinite_article(what: []const u8) []const u8 {
    assert(what.len > 0);
    assert(what[0] != 0);
    return switch (what[0]) {
        'a', 'e', 'i', 'o', 'u', 'A', 'E', 'I', 'O', 'U' => "an",
        else => "a",
    };
}

pub fn arg_err(p: *ValuePool, i: u32, op: []const u8, what: []const u8, v: ValueId) Error {
    assert(i < ord_names.len);
    assert(v != none);
    p.msg_reset();
    try p.msg_print(
        "The {s} argument of {s} should be {s} {s}, but instead it is:\n",
        .{ ord_names[i], op, indefinite_article(what), what },
    );
    try p.msg_val(v);
    return error.EvalFailed;
}

pub fn one_arg_err(p: *ValuePool, op: []const u8, what: []const u8, v: ValueId) Error {
    assert(op.len > 0);
    assert(v != none);
    p.msg_reset();
    try p.msg_print(
        "The argument of {s} should be {s} {s}, but instead it is:\n",
        .{ op, indefinite_article(what), what },
    );
    try p.msg_val(v);
    return error.EvalFailed;
}

pub fn int_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!i64 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .int_v) return arg_err(p, i, op, "integer", v);
    return p.int_of(v);
}

pub fn seq_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!u32 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .tuple) return arg_err(p, i, op, "sequence", v);
    return p.fcn_len(v);
}

pub fn set_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    if (!p.is_set(v)) return arg_err(p, i, op, "set", v);
    return v;
}

pub fn bool_arg(p: *ValuePool, v: ValueId, op: []const u8, i: u32) Error!bool {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .bool_v) return arg_err(p, i, op, "boolean", v);
    return p.bool_of(v);
}

fn tuple_of(p: *ValuePool, items: []const ValueId) Error!ValueId {
    assert(items.len <= std.math.maxInt(u32));
    const t = try p.mk_tuple(items);
    assert(p.tag(t) == .tuple);
    return t;
}

/// The elements of tuple `t` from `lo` (inclusive) to `hi` (exclusive) into `out`.
fn tuple_slice(
    p: *ValuePool,
    t: ValueId,
    lo: u32,
    hi: u32,
    out: *std.ArrayList(ValueId),
) Error!void {
    assert(lo <= hi);
    assert(hi <= p.fcn_len(t));
    if (lo == hi) return;
    try out.appendSlice(p.gpa, p.kids_slice(t)[lo..hi]);
}

pub fn set_elems(p: *ValuePool, s: ValueId, out: *std.ArrayList(ValueId)) Error!void {
    assert(p.consistent());
    const c = try p.elems(s);
    assert(p.tag(c) == .set_enum);
    if (p.elem_count(c) == 0) return;
    try out.appendSlice(p.gpa, p.set_kids_slice(c));
}

fn fcn_vals(p: *ValuePool, f: ValueId, out: *std.ArrayList(ValueId)) Error!void {
    assert(p.is_fcn_like(f));
    var k: u32 = 0;
    while (k < p.fcn_len(f)) : (k += 1) try out.append(p.gpa, p.fcn_val_at(f, k));
    assert(out.items.len >= p.fcn_len(f));
}

// ==================================================================== arithmetic and sets

pub fn arith(p: *ValuePool, id: Fn, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none and b != none);
    const name = arith_name(id);
    const x = try int_arg(p, a, name, 0);
    const y = try int_arg(p, b, name, 1);
    return switch (id) {
        .plus => p.check_int(x + y, "{d}+{d}", .{ x, y }),
        .minus => p.check_int(x - y, "{d}-{d}", .{ x, y }),
        .times => p.check_int(
            std.math.mul(i64, x, y) catch std.math.maxInt(i64),
            "{d}*{d}",
            .{ x, y },
        ),
        .lt => p.mk_bool(x < y),
        .le => p.mk_bool(x <= y),
        .gt => p.mk_bool(x > y),
        .ge => p.mk_bool(x >= y),
        .div_floor => div_floor(p, x, y),
        .div_real => div_real(p, x, y),
        .mod_op => mod_euclid(p, x, y),
        .pow_op => power(p, x, y),
        .dot_dot => p.mk_interval(x, y),
        else => unreachable,
    };
}

fn arith_name(id: Fn) []const u8 {
    const name: []const u8 = switch (id) {
        .plus => "+",
        .minus => "-",
        .times => "*",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
        .div_floor => "\\div",
        .div_real => "/",
        .mod_op => "%",
        .pow_op => "^",
        .dot_dot => "..",
        else => unreachable,
    };
    assert(name.len > 0);
    return name;
}

/// Floor division (TLC's \div rounds toward negative infinity).
fn div_floor(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    assert(p.consistent());
    if (y == 0) return p.fail("The second argument of \\div is 0.", .{});
    if (x == std.math.minInt(i64) and y == -1) {
        return p.fail("Overflow when computing {d} \\div {d}", .{ x, y });
    }
    const q = @divFloor(x, y);
    assert(std.math.mul(i64, q, y) catch x <= x or y < 0);
    return p.check_int(q, "{d} \\div {d}", .{ x, y });
}

fn div_real(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    assert(p.consistent());
    if (y == 0) return p.fail("The second argument of / is 0.", .{});
    if (x == std.math.minInt(i64) and y == -1) {
        return p.fail("Overflow when computing {d}/{d}", .{ x, y });
    }
    if (@rem(x, y) != 0) return p.fail(
        "TLC cannot handle real numbers that are not integers.",
        .{},
    );
    assert(@rem(x, y) == 0);
    return p.check_int(@divTrunc(x, y), "{d}/{d}", .{ x, y });
}

/// Euclidean remainder: the result is in 0..y-1 for a positive divisor.
fn mod_euclid(p: *ValuePool, x: i64, y: i64) Error!ValueId {
    if (y <= 0) {
        return p.fail(
            "The second argument of % should be a positive number, but instead it is:\n{d}",
            .{y},
        );
    }
    const r = @mod(x, y);
    assert(r >= 0);
    assert(r < y);
    return p.mk_int(r);
}

fn power(p: *ValuePool, b: i64, x: i64) Error!ValueId {
    assert(p.consistent());
    if (x < 0) {
        return p.fail(
            "The second argument of ^ should be a natural number, but instead it is:\n{d}",
            .{x},
        );
    }
    if (b == 0 and x == 0) {
        return p.fail(
            "The second argument of ^ must be positive when the first argument is 0.",
            .{},
        );
    }
    assert(x >= 0);
    var r: i64 = 1;
    var k: i64 = 0;
    while (k < x) : (k += 1) {
        r = std.math.mul(i64, r, b) catch return p.fail(
            "Overflow when computing {d}^{d}",
            .{ b, x },
        );
        if (r > value.tlc_int_max or r < value.tlc_int_min) return p.fail(
            "Overflow when computing {d}^{d}",
            .{ b, x },
        );
        if (r == 0 or r == 1) break;
    }
    if (r == 1 and b == -1 and @mod(x, 2) == 1) r = -1;
    return p.check_int(r, "{d}^{d}", .{ b, x });
}

pub fn negate(p: *ValuePool, a: ValueId) Error!ValueId {
    assert(p.consistent());
    const x = try int_arg(p, a, "-.", 0);
    assert(x >= std.math.minInt(i64) + 1);
    return p.check_int(-x, "-{d}", .{x});
}

/// S \cup T: zero-alloc sorted merge when both sides are normalized `.set_enum`, lazy otherwise.
pub fn set_union(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    _ = try set_arg(p, a, "\\cup", 0);
    _ = try set_arg(p, b, "\\cup", 1);
    if (p.known_size(a) == 0) return b;
    if (p.known_size(b) == 0) return a;
    if (p.is_sorted_set(a) and p.is_sorted_set(b)) return set_union_sorted(p, a, b);
    if (!reducible(p, a) or !reducible(p, b)) return p.mk_binary_set(.cup, a, b);
    var list: std.ArrayList(ValueId) = .empty;
    defer list.deinit(p.gpa);
    try set_elems(p, a, &list);
    try set_elems(p, b, &list);
    return p.mk_set(list.items);
}

inline fn cmp_deep_fast(p: *ValuePool, va: ValueId, vb: ValueId) Error!std.math.Order {
    assert(va != none);
    assert(vb != none);
    if (va == vb) return .eq;
    if (p.try_cmp_shallow(va, vb)) |o| return o;
    return p.core_cmp_deep(va, vb);
}

fn set_concat_sorted(p: *ValuePool, first: []const ValueId, second: []const ValueId) Error!ValueId {
    assert(first.len > 0 and second.len > 0);
    assert(p.consistent());
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, first.len + second.len);
    p.set_scratch.appendSliceAssumeCapacity(first);
    p.set_scratch.appendSliceAssumeCapacity(second);
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn set_union_sorted(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.is_sorted_set(a));
    assert(p.is_sorted_set(b));
    if (a == b) return a;
    const ka = p.set_kids_slice(a);
    const kb = p.set_kids_slice(b);
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (nb == 1) return set_union_singleton(p, a, kb[0]);
    if (na == 1) return set_union_singleton(p, b, ka[0]);
    if (try cmp_deep_fast(p, ka[na - 1], kb[0]) == .lt) return set_concat_sorted(p, ka, kb);
    if (try cmp_deep_fast(p, kb[nb - 1], ka[0]) == .lt) return set_concat_sorted(p, kb, ka);
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, @as(usize, na) + nb);
    var i: u32 = 0;
    var j: u32 = 0;
    var took_a_only = false;
    var took_b_only = false;
    if (na >= nb * 4) {
        const lb = try p.set_lower_bound(a, kb[0]);
        i = lb.pos;
        if (i > 0) {
            p.set_scratch.appendSliceAssumeCapacity(ka[0..i]);
            took_a_only = true;
        }
    } else if (nb >= na * 4) {
        const lb = try p.set_lower_bound(b, ka[0]);
        j = lb.pos;
        if (j > 0) {
            p.set_scratch.appendSliceAssumeCapacity(kb[0..j]);
            took_b_only = true;
        }
    }
    while (i < na and j < nb) {
        const va = ka[i];
        const vb = kb[j];
        switch (try cmp_deep_fast(p, va, vb)) {
            .eq => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
                j += 1;
            },
            .lt => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
                took_a_only = true;
            },
            .gt => {
                p.set_scratch.appendAssumeCapacity(vb);
                j += 1;
                took_b_only = true;
            },
        }
    }
    if (i < na) {
        p.set_scratch.appendSliceAssumeCapacity(ka[i..na]);
        took_a_only = true;
    } else if (j < nb) {
        p.set_scratch.appendSliceAssumeCapacity(kb[j..nb]);
        took_b_only = true;
    }
    if (!took_b_only) return a;
    if (!took_a_only) return b;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

/// S \cup {elem}: avoids allocating a throwaway singleton set when `a` is sorted and `elem` deep.
pub fn set_union_elem(p: *ValuePool, a: ValueId, elem: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none and elem != none);
    _ = try set_arg(p, a, "\\cup", 0);
    if (p.is_sorted_set(a) and p.is_deep(elem)) return set_union_singleton(p, a, elem);
    const rhs = try p.mk_set(&.{elem});
    return set_union(p, a, rhs);
}

fn set_union_singleton(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.is_sorted_set(s));
    assert(p.is_deep(x));
    const lb = try p.set_lower_bound(s, x);
    if (lb.found) return s;
    const n = p.get(s).n;
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, @as(usize, n) + 1);
    const slice = p.set_kids_slice(s);
    p.set_scratch.appendSliceAssumeCapacity(slice[0..lb.pos]);
    p.set_scratch.appendAssumeCapacity(x);
    p.set_scratch.appendSliceAssumeCapacity(slice[lb.pos..n]);
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn reducible(p: *const ValuePool, s: ValueId) bool {
    assert(p.consistent());
    const t = p.tag(s);
    assert(ValuePool.is_set_tag(t));
    return (t == .set_enum and !p.is_raw_set(s)) or t == .interval;
}

pub fn set_intersect(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    _ = try set_arg(p, a, "\\cap", 0);
    _ = try set_arg(p, b, "\\cap", 1);
    if (p.known_size(a) == 0 or p.known_size(b) == 0) return p.empty_set;
    if (p.is_sorted_set(a) and p.is_sorted_set(b)) return set_intersect_sorted(p, a, b);
    if (!reducible(p, a) or !reducible(p, b)) return p.mk_binary_set(.cap, a, b);
    return filter_by(p, a, b, true);
}

fn set_intersect_small(
    p: *ValuePool,
    small: ValueId,
    ks: []const ValueId,
    large: ValueId,
    nl: u32,
) Error!ValueId {
    assert(p.is_sorted_set(small));
    assert(p.is_sorted_set(large));
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, ks.len);
    for (ks) |x| {
        if (try p.bsearch_set_enum_deep(large, nl, x)) p.set_scratch.appendAssumeCapacity(x);
    }
    const out_len = p.set_scratch.items.len;
    if (out_len == 0) return p.empty_set;
    if (out_len == ks.len) return small;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn set_intersect_sorted(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.is_sorted_set(a));
    assert(p.is_sorted_set(b));
    if (a == b) return a;
    const ka = p.set_kids_slice(a);
    const kb = p.set_kids_slice(b);
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (na == 1) return if (try p.bsearch_set_enum_deep(b, nb, ka[0])) a else p.empty_set;
    if (nb == 1) return if (try p.bsearch_set_enum_deep(a, na, kb[0])) b else p.empty_set;
    if (try cmp_deep_fast(p, ka[na - 1], kb[0]) == .lt) return p.empty_set;
    if (try cmp_deep_fast(p, kb[nb - 1], ka[0]) == .lt) return p.empty_set;
    if (na >= nb * 4) return set_intersect_small(p, b, kb, a, na);
    if (nb >= na * 4) return set_intersect_small(p, a, ka, b, nb);
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, @min(na, nb));
    var i: u32 = 0;
    var j: u32 = 0;
    while (i < na and j < nb) {
        const va = ka[i];
        const vb = kb[j];
        switch (try cmp_deep_fast(p, va, vb)) {
            .eq => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
                j += 1;
            },
            .lt => i += 1,
            .gt => j += 1,
        }
    }
    const out_len = p.set_scratch.items.len;
    if (out_len == 0) return p.empty_set;
    if (out_len == na) return a;
    if (out_len == nb) return b;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

pub fn set_difference(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    _ = try set_arg(p, a, "\\", 0);
    _ = try set_arg(p, b, "\\", 1);
    if (p.known_size(a) == 0) return p.empty_set;
    if (p.known_size(b) == 0) return a;
    if (p.is_sorted_set(a) and p.is_sorted_set(b)) return set_diff_sorted(p, a, b);
    if (!reducible(p, a) or p.tag(b) == .filter_set) return p.mk_binary_set(.diff, a, b);
    return filter_by(p, a, b, false);
}

fn set_diff_sorted(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.is_sorted_set(a));
    assert(p.is_sorted_set(b));
    if (a == b) return p.empty_set;
    const ka = p.set_kids_slice(a);
    const kb = p.set_kids_slice(b);
    const na: u32 = @intCast(ka.len);
    const nb: u32 = @intCast(kb.len);
    if (nb == 1) return set_diff_singleton(p, a, kb[0]);
    if (try cmp_deep_fast(p, ka[na - 1], kb[0]) == .lt) return a;
    if (try cmp_deep_fast(p, kb[nb - 1], ka[0]) == .lt) return a;
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, na);
    var i: u32 = 0;
    var j: u32 = 0;
    if (na >= nb * 4) {
        const lb = try p.set_lower_bound(a, kb[0]);
        i = lb.pos;
        if (i > 0) p.set_scratch.appendSliceAssumeCapacity(ka[0..i]);
    }
    while (i < na and j < nb) {
        const va = ka[i];
        const vb = kb[j];
        switch (try cmp_deep_fast(p, va, vb)) {
            .eq => {
                i += 1;
                j += 1;
            },
            .lt => {
                p.set_scratch.appendAssumeCapacity(va);
                i += 1;
            },
            .gt => j += 1,
        }
    }
    if (i < na) p.set_scratch.appendSliceAssumeCapacity(ka[i..na]);
    const out_len = p.set_scratch.items.len;
    if (out_len == 0) return p.empty_set;
    if (out_len == na) return a;
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

/// S \ {elem}: avoids allocating a throwaway singleton set when `a` is sorted and `elem` deep.
pub fn set_diff_elem(p: *ValuePool, a: ValueId, elem: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none and elem != none);
    _ = try set_arg(p, a, "\\", 0);
    if (p.known_size(a) == 0) return p.empty_set;
    if (p.is_sorted_set(a) and p.is_deep(elem)) return set_diff_singleton(p, a, elem);
    const rhs = try p.mk_set(&.{elem});
    return set_difference(p, a, rhs);
}

fn set_diff_singleton(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.is_sorted_set(s));
    assert(p.is_deep(x));
    const slice = p.set_kids_slice(s);
    const n: u32 = @intCast(slice.len);
    const pos: u32 = if (n > 0 and slice[0] == x)
        0
    else blk: {
        const lb = try p.set_lower_bound(s, x);
        if (!lb.found) return s;
        break :blk lb.pos;
    };
    if (n == 1) return p.empty_set;
    value.truncate_list(&p.set_scratch, 0);
    try p.set_scratch.ensureTotalCapacity(p.gpa, n - 1);
    p.set_scratch.appendSliceAssumeCapacity(slice[0..pos]);
    p.set_scratch.appendSliceAssumeCapacity(slice[pos + 1 .. n]);
    return p.mk_set_sorted(.scratch, p.set_scratch.items);
}

fn filter_by(p: *ValuePool, a: ValueId, b: ValueId, keep_in: bool) Error!ValueId {
    assert(p.consistent());
    const ca = try p.elems(a);
    if (!p.is_deep(ca)) try p.ensure(.deep, ca);
    const n = p.elem_count(ca);
    if (n <= 64) {
        var out: [64]ValueId = undefined;
        var w: usize = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const x = p.elem_at(ca, k);
            if (try p.contains(b, x) == keep_in) {
                out[w] = x;
                w += 1;
            }
        }
        assert(w <= n);
        return p.mk_set_sorted(.scratch, out[0..w]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const x = p.elem_at(ca, k);
        if (try p.contains(b, x) == keep_in) try out.append(p.gpa, x);
    }
    assert(out.items.len <= n);
    return p.mk_set_sorted(.scratch, out.items);
}

/// S \subseteq T (SUBSET A \subseteq SUBSET B iff A \subseteq B).
pub fn subseteq(p: *ValuePool, a0: ValueId, b0: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a0 != none);
    var a = try set_arg(p, a0, "\\subseteq", 0);
    var b = try set_arg(p, b0, "\\subseteq", 1);
    while (p.tag(a) == .subset and p.tag(b) == .subset) {
        a = p.get(a).a;
        b = p.get(b).a;
    }
    if (!p.enumerable(a)) {
        return p.fail(
            "Attempted to evaluate an expression of form S \\subseteq T, but S was not enumerable.",
            .{},
        );
    }
    if (p.tag(a) == .interval and p.tag(b) == .interval) {
        const l1 = p.get(a).i;
        const h1 = p.interval_hi(a);
        return p.mk_bool(h1 < l1 or (l1 >= p.get(b).i and h1 <= p.interval_hi(b)));
    }
    const ca = try p.elems(a);
    const n = p.elem_count(ca);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (!try p.contains(b, p.elem_at(ca, k))) return p.mk_bool(false);
    }
    return p.mk_bool(true);
}

/// UNION S: lazy unless every element is a normalized enumerated set.
pub fn big_union_parts(p: *ValuePool, parts: []const ValueId) Error!ValueId {
    assert(p.consistent());
    assert(parts.len <= std.math.maxInt(u32));
    var all_enum = true;
    var total: usize = 0;
    for (parts) |x| {
        if (!p.is_set(x)) return p.fail_value(
            "Attempted to apply UNION to a set containing the non-set value ",
            x,
            "",
        );
        if (p.tag(x) != .set_enum or p.is_raw_set(x)) {
            all_enum = false;
        } else {
            total += p.get(x).n;
        }
    }
    if (parts.len == 1 and all_enum) return parts[0];
    if (!all_enum) return p.mk_union_set(parts);
    if (total <= 64) {
        var all: [64]ValueId = undefined;
        var w: usize = 0;
        for (parts) |x| {
            const ks = p.set_kids_slice(x);
            @memcpy(all[w .. w + ks.len], ks);
            w += ks.len;
        }
        assert(w == total);
        return p.mk_set(all[0..w]);
    }
    var all: std.ArrayList(ValueId) = .empty;
    defer all.deinit(p.gpa);
    try all.ensureTotalCapacity(p.gpa, total);
    for (parts) |x| all.appendSliceAssumeCapacity(p.set_kids_slice(x));
    return p.mk_set(all.items);
}

pub fn big_union(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    _ = try set_arg(p, s, "UNION", 0);
    if (p.tag(s) == .subset) {
        const base = p.get(s).a;
        assert(p.is_set(base));
        return base;
    }
    if (p.tag(s) == .k_subset) {
        const ent = p.get(s);
        if (ent.b == 0) return p.empty_set;
        if (p.enumerable(ent.a)) {
            const sz = try p.set_size(ent.a);
            return if (ent.b > sz) p.empty_set else ent.a;
        }
    }
    const src = if (p.is_raw_set(s)) s else try p.elems(s);
    const n = p.get(src).n;
    if (n <= 32) {
        var parts: [32]ValueId = undefined;
        @memcpy(parts[0..n], p.set_kids_slice(src));
        return big_union_parts(p, parts[0..n]);
    }
    var parts: std.ArrayList(ValueId) = .empty;
    defer parts.deinit(p.gpa);
    try parts.appendSlice(p.gpa, p.set_kids_slice(src));
    return big_union_parts(p, parts.items);
}

pub fn seq_concat(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    if (p.tag(a) == .str_v and p.tag(b) == .str_v) {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(p.gpa);
        try buf.appendSlice(p.gpa, p.text_of(a));
        try buf.appendSlice(p.gpa, p.text_of(b));
        return p.mk_str_text(buf.items);
    }
    const n = try seq_arg(p, a, "\\o", 0);
    const m = try seq_arg(p, b, "\\o", 1);
    if (n == 0) return b;
    if (m == 0) return a;
    const total = @as(usize, n) + m;
    if (total <= 64) {
        var out: [64]ValueId = undefined;
        @memcpy(out[0..n], p.kids_slice(a));
        @memcpy(out[n..total], p.kids_slice(b));
        return tuple_of(p, out[0..total]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try out.ensureTotalCapacity(p.gpa, total);
    out.appendSliceAssumeCapacity(p.kids_slice(a));
    out.appendSliceAssumeCapacity(p.kids_slice(b));
    return tuple_of(p, out.items);
}

pub fn colon_gt(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    try p.ensure(.deep, a);
    const f = try p.mk_fcn_sorted(.scratch, &.{a}, &.{b});
    assert(p.is_fcn_like(f));
    return f;
}

/// f @@ g: the first function wins on common points.
pub fn at_at(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    if (!p.is_fcn_like(a)) return arg_err(p, 0, "@@", "function", a);
    if (!p.is_fcn_like(b)) return arg_err(p, 1, "@@", "function", b);
    const na = p.fcn_len(a);
    const nb = p.fcn_len(b);
    if (nb == 0) return a;
    if (na == 0) return b;
    if (nb == 1 and p.tag(a) == .fcn) {
        const kb = try p.fcn_dom_at(b, 0);
        return p.fcn_at_at_singleton(a, kb, p.fcn_val_at(b, 0), false);
    }
    if (na == 1 and p.tag(b) == .fcn) {
        const ka = try p.fcn_dom_at(a, 0);
        return p.fcn_at_at_singleton(b, ka, p.fcn_val_at(a, 0), true);
    }
    const total = @as(usize, na) + nb;
    if (total <= 32) {
        var keys: [32]ValueId = undefined;
        var vals: [32]ValueId = undefined;
        var w: usize = 0;
        for ([_]ValueId{ a, b }) |f| {
            var k: u32 = 0;
            while (k < p.fcn_len(f)) : (k += 1) {
                keys[w] = try p.fcn_dom_at(f, k);
                vals[w] = p.fcn_val_at(f, k);
                w += 1;
            }
        }
        return p.mk_fcn_pairs(keys[0..w], vals[0..w]);
    }
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    for ([_]ValueId{ a, b }) |f| {
        var k: u32 = 0;
        while (k < p.fcn_len(f)) : (k += 1) {
            try keys.append(p.gpa, try p.fcn_dom_at(f, k));
            try vals.append(p.gpa, p.fcn_val_at(f, k));
        }
    }
    return p.mk_fcn_pairs(keys.items, vals.items);
}

// ==================================================================== pure dispatch

/// Calls a constant, pure or impure builtin. Higher-order builtins go through `ho_step`.
pub fn call(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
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
        else => call_modules(ctx, id, args),
    };
}

fn call_modules(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    assert(args.len <= 5);
    return switch (id) {
        .seq => p.mk_seq_set(try set_arg(p, args[0], "Seq", 0)),
        .len => len(p, args[0]),
        .append => append(p, args[0], args[1]),
        .head => head(p, args[0]),
        .tail => tail(p, args[0]),
        .sub_seq => sub_seq(p, args[0], args[1], args[2]),
        .is_finite_set => is_finite_set(p, args[0]),
        .cardinality => cardinality(p, args[0]),
        .print, .print_t, .assert_op, .java_time, .tlc_get, .tlc_set => call_tlc(ctx, id, args),
        .random_element, .assert_eq => call_tlc(ctx, id, args),
        .permutations => permutations(p, args[0]),
        .to_string => to_string(p, args[0]),
        .tlc_eval => tlc_eval(p, args[0]),
        else => call_bags(ctx, id, args),
    };
}

fn tlc_eval(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(v != none);
    if (p.is_raw_set(v)) return p.elems(v);
    if (p.is_set(v) and p.enumerable(v)) return p.elems(v);
    return v;
}

/// Decodes WTF-8 bytes (UTF-8 plus unpaired surrogate 3-byte sequences) into UTF-16 code units.
fn wtf8_to_utf16(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u16)) Error!void {
    assert(text.len <= std.math.maxInt(u32));
    assert(out.items.len == 0);
    var i: usize = 0;
    while (i < text.len) {
        const b0 = text[i];
        if (b0 < 0x80) {
            try out.append(gpa, b0);
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 and i + 1 < text.len) {
            const cp: u21 = (@as(u21, b0 & 0x1F) << 6) | @as(u21, text[i + 1] & 0x3F);
            try out.append(gpa, @intCast(cp));
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 and i + 2 < text.len) {
            const cp: u21 = (@as(u21, b0 & 0x0F) << 12) |
                (@as(u21, text[i + 1] & 0x3F) << 6) | @as(u21, text[i + 2] & 0x3F);
            try out.append(gpa, @intCast(cp));
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 and i + 3 < text.len) {
            const cp: u21 = (@as(u21, b0 & 0x07) << 18) |
                (@as(u21, text[i + 1] & 0x3F) << 12) |
                (@as(u21, text[i + 2] & 0x3F) << 6) | @as(u21, text[i + 3] & 0x3F);
            const sub = cp - 0x10000;
            try out.append(gpa, @intCast(0xD800 + (sub >> 10)));
            try out.append(gpa, @intCast(0xDC00 + (sub & 0x3FF)));
            i += 4;
        } else {
            try out.append(gpa, b0);
            i += 1;
        }
    }
}

/// Encodes UTF-16 code units back into WTF-8 bytes (preserving lone surrogates losslessly).
fn utf16_to_wtf8(gpa: std.mem.Allocator, units: []const u16, out: *std.ArrayList(u8)) Error!void {
    assert(units.len <= std.math.maxInt(u32));
    assert(out.items.len == 0);
    var i: usize = 0;
    while (i < units.len) {
        const u = units[i];
        if (u >= 0xD800 and u <= 0xDBFF and i + 1 < units.len and
            units[i + 1] >= 0xDC00 and units[i + 1] <= 0xDFFF)
        {
            const cp: u21 = 0x10000 +
                (@as(u21, u - 0xD800) << 10) + @as(u21, units[i + 1] - 0xDC00);
            try out.appendSlice(gpa, &.{
                @intCast(0xF0 | (cp >> 18)),
                @intCast(0x80 | ((cp >> 12) & 0x3F)),
                @intCast(0x80 | ((cp >> 6) & 0x3F)),
                @intCast(0x80 | (cp & 0x3F)),
            });
            i += 2;
        } else if (u < 0x80) {
            try out.append(gpa, @intCast(u));
            i += 1;
        } else if (u < 0x800) {
            try out.appendSlice(gpa, &.{
                @intCast(0xC0 | (u >> 6)),
                @intCast(0x80 | (u & 0x3F)),
            });
            i += 1;
        } else {
            try out.appendSlice(gpa, &.{
                @intCast(0xE0 | (u >> 12)),
                @intCast(0x80 | ((u >> 6) & 0x3F)),
                @intCast(0x80 | (u & 0x3F)),
            });
            i += 1;
        }
    }
}

fn utf16_len(text: []const u8) u32 {
    assert(text.len <= std.math.maxInt(u32));
    var n: u32 = 0;
    var i: usize = 0;
    while (i < text.len) {
        const b0 = text[i];
        if (b0 < 0x80) {
            n += 1;
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 and i + 1 < text.len) {
            n += 1;
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0 and i + 2 < text.len) {
            n += 1;
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0 and i + 3 < text.len) {
            n += 2;
            i += 4;
        } else {
            n += 1;
            i += 1;
        }
    }
    assert(n <= text.len);
    return n;
}

fn len(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    if (p.tag(s) == .str_v) return p.mk_int(utf16_len(p.text_of(s)));
    const n = try seq_arg(p, s, "Len", 0);
    return p.mk_int(n);
}

fn append(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "Append", 0);
    if (n < 64) {
        var out: [64]ValueId = undefined;
        if (n > 0) @memcpy(out[0..n], p.kids_slice(s));
        out[n] = x;
        assert(n + 1 <= out.len);
        return tuple_of(p, out[0 .. n + 1]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try out.ensureTotalCapacity(p.gpa, @as(usize, n) + 1);
    out.appendSliceAssumeCapacity(p.kids_slice(s));
    out.appendAssumeCapacity(x);
    assert(out.items.len == n + 1);
    return tuple_of(p, out.items);
}

fn head(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "Head", 0);
    if (n == 0) return p.fail("Attempted to apply Head to the empty sequence.", .{});
    assert(n > 0);
    return p.kid(s, 0);
}

fn tail(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) == .str_v) {
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        if (units.items.len == 0) {
            return p.fail("Attempted to apply Tail to the empty sequence.", .{});
        }
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items[1..], &buf);
        return p.mk_str_text(buf.items);
    }
    const n = try seq_arg(p, s, "Tail", 0);
    if (n == 0) return p.fail("Attempted to apply Tail to the empty sequence.", .{});
    if (n == 1) return p.empty_tuple;
    const rem = n - 1;
    if (rem <= 64) {
        var out: [64]ValueId = undefined;
        @memcpy(out[0..rem], p.kids_slice(s)[1..n]);
        assert(rem + 1 == n);
        return tuple_of(p, out[0..rem]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 1, n, &out);
    assert(out.items.len + 1 == n);
    return tuple_of(p, out.items);
}

fn sub_seq(p: *ValuePool, s: ValueId, mv: ValueId, nv: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(s != none);
    const m = try int_arg(p, mv, "SubSeq", 1);
    const n = try int_arg(p, nv, "SubSeq", 2);
    if (p.tag(s) == .str_v) {
        if (m > n) return p.mk_str_text("");
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        const ulen: i64 = @intCast(units.items.len);
        const lo: usize = @intCast(std.math.clamp(m - 1, 0, ulen));
        const hi: usize = @intCast(std.math.clamp(n, 0, ulen));
        if (lo >= hi) return p.mk_str_text("");
        var copy: std.ArrayList(u8) = .empty;
        defer copy.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items[lo..hi], &copy);
        return p.mk_str_text(copy.items);
    }
    const len_s = try seq_arg(p, s, "SubSeq", 0);
    if (m > n) return p.empty_tuple;
    if (m < 1 or n > len_s) {
        p.msg_reset();
        const which: []const u8 = if (m < 1) "second" else "third";
        try p.msg_print(
            "The {s} argument of SubSeq must be in the domain of its first argument:\n",
            .{which},
        );
        try p.msg_val(s);
        try p.msg_print("\n, but instead it is\n{d}", .{if (m < 1) m else n});
        return error.EvalFailed;
    }
    const lo: u32 = @intCast(m - 1);
    const hi: u32 = @intCast(n);
    const cnt = hi - lo;
    if (cnt <= 64) {
        var out: [64]ValueId = undefined;
        @memcpy(out[0..cnt], p.kids_slice(s)[lo..hi]);
        return tuple_of(p, out[0..cnt]);
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, lo, hi, &out);
    return tuple_of(p, out.items);
}

/// A product, record set or function set that an empty component makes empty although another
/// component is infinite.
fn empty_product(p: *const ValuePool, s: ValueId) bool {
    assert(p.consistent());
    const x = p.get(s);
    assert(ValuePool.is_set_tag(x.tag));
    return switch (x.tag) {
        .cross, .rec_set => blk: {
            const off: u32 = if (x.tag == .rec_set) x.n else 0;
            var k: u32 = 0;
            while (k < x.n) : (k += 1) {
                if (known_empty(p, p.kid(s, off + k))) break :blk true;
            }
            break :blk false;
        },
        .fcn_set => known_empty(p, x.b) and !known_empty(p, x.a),
        else => false,
    };
}

fn known_empty(p: *const ValuePool, s: ValueId) bool {
    assert(p.consistent());
    assert(s != none);
    const x = p.get(s);
    if (!ValuePool.is_set_tag(x.tag)) return false;
    return switch (x.tag) {
        .set_enum => x.n == 0,
        .interval => p.interval_hi(s) < x.i,
        else => false,
    };
}

fn filter_non_finite_base(p: *const ValuePool, root: ValueId) ?ValueId {
    assert(root != none);
    assert(p.consistent());
    var stack: [64]ValueId = undefined;
    var sp: usize = 0;
    stack[sp] = root;
    sp += 1;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        const ent = p.get(cur);
        switch (ent.tag) {
            .filter_set => if (!p.get(ent.a).fin) return ent.a,
            .cup => {
                if (sp + 2 <= stack.len) {
                    stack[sp] = ent.a;
                    stack[sp + 1] = ent.b;
                    sp += 2;
                }
            },
            .union_set => {
                if (sp + ent.n <= stack.len) {
                    var k: u32 = 0;
                    while (k < ent.n) : (k += 1) {
                        stack[sp] = p.kid(cur, k);
                        sp += 1;
                    }
                }
            },
            else => {},
        }
    }
    return null;
}

fn fail_filter_non_finite(p: *ValuePool, base: ValueId) Error {
    assert(p.consistent());
    assert(base != none);
    return p.fail_value(
        "Attempted to check if expression of form {x \\in S : p(x)} is a finite set, " ++
            "but cannot check if S:\n",
        base,
        "\nis finite.",
    );
}

fn is_set_finite_val(p: *ValuePool, root: ValueId) Error!bool {
    assert(p.consistent());
    assert(root != none);
    const Frame = struct { s: ValueId, next: u8 = 0 };
    var frames: [64]Frame = undefined;
    var vals: [64]bool = undefined;
    var fp: usize = 1;
    var vp: usize = 0;
    frames[0] = .{ .s = root };
    var steps: u32 = 0;
    while (fp > 0) : (steps += 1) {
        if (steps >= 1024) {
            return p.fail_value("Attempted to check if the set ", root, "is finite.");
        }
        const f = &frames[fp - 1];
        const ent = p.get(f.s);
        assert(ValuePool.is_set_tag(ent.tag));
        if (ent.tag == .cap or ent.tag == .diff) {
            if (f.next == 0) {
                if (fp >= frames.len) {
                    return p.fail_value("Attempted to check if the set ", f.s, "is finitent.");
                }
                f.next = 1;
                frames[fp] = .{ .s = ent.a };
                fp += 1;
            } else if (f.next == 1) {
                vp -= 1;
                if (vals[vp]) {
                    fp -= 1;
                    vals[vp] = true;
                    vp += 1;
                } else {
                    if (fp >= frames.len) {
                        return p.fail_value("Attempted to check if the set ", f.s, "is finitent.");
                    }
                    f.next = 2;
                    frames[fp] = .{ .s = ent.b };
                    fp += 1;
                }
            } else {
                vp -= 1;
                if (!vals[vp]) {
                    return p.fail_value("Attempted to check if the set ", f.s, "is finitent.");
                }
                fp -= 1;
                vals[vp] = (ent.tag == .cap);
                vp += 1;
            }
            continue;
        }
        if (filter_non_finite_base(p, f.s)) |base| return fail_filter_non_finite(p, base);
        const fin = ent.fin or p.enumerable(f.s) or empty_product(p, f.s) or
            (try p.finite_size(f.s)) != null;
        fp -= 1;
        vals[vp] = fin;
        vp += 1;
    }
    assert(vp == 1);
    return vals[0];
}

fn is_finite_set(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const v = try set_arg(p, s, "IsFiniteSet", 0);
    if (filter_non_finite_base(p, v)) |base| return fail_filter_non_finite(p, base);
    const fin = try is_set_finite_val(p, v);
    assert(v != none);
    return p.mk_bool(fin);
}

fn k_subset_card_overflow(p: *ValuePool, s: ValueId) Error {
    const x = p.get(s);
    assert(x.tag == .k_subset);
    const n = p.known_size(x.a);
    assert(n >= 0);
    return p.fail("k={d} and n={d}", .{ x.b, n });
}

fn cardinality(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    _ = try set_arg(p, s, "Cardinality", 0);
    if (!p.enumerable(s)) {
        if (empty_product(p, s)) return p.mk_int(0);
        const tag = p.tag(s);
        if (tag == .seq_set) {
            return p.fail_value("Attempted to compute cardinality of the value\n", s, "");
        }
        if (tag == .inf_nat or tag == .inf_int or tag == .inf_real or tag == .inf_string) {
            return p.mk_int(try p.set_size(s));
        }
        if (tag == .filter_set or tag == .cup or tag == .cap or tag == .diff or tag == .union_set) {
            return p.not_enumerable(s);
        }
        if (tag == .cross or tag == .rec_set or tag == .fcn_set or tag == .subset) {
            const sz = try p.set_size(s);
            if (sz <= value.tlc_int_max) return p.mk_int(sz);
            return p.fail_value("Overflow when computing the number of elements in:\n", s, "");
        }
        if (try p.finite_size(s)) |ks| {
            if (ks <= value.tlc_int_max) return p.mk_int(ks);
            if (tag == .k_subset) return k_subset_card_overflow(p, s);
            return p.fail_value("Overflow when computing the number of elements in:\n", s, "");
        }
        return p.fail_value("Attempted to compute the cardinality of the infinite set ", s, "");
    }
    const n = try p.set_size(s);
    if (n > value.tlc_int_max) {
        if (p.tag(s) == .k_subset) return k_subset_card_overflow(p, s);
        return p.fail_value("Overflow when computing the number of elements in:\n", s, "");
    }
    assert(n >= 0);
    return p.mk_int(n);
}

fn to_string(p: *ValuePool, v: ValueId) Error!ValueId {
    assert(p.consistent());
    var target = v;
    if (p.tag(target) == .k_subset) {
        const ent = p.get(target);
        const ks = (try p.finite_size(target)) orelse -1;
        if (ks > value.tlc_int_max) return k_subset_card_overflow(p, target);
        if (ent.b > 0 and ks > 0 and ks <= 50) {
            target = try p.mk_k_subset_enum(ent.a, ent.b);
        }
    } else if (p.is_raw_set(target)) {
        _ = try p.elems(target);
    }
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(p.gpa);
    try p.format_value(target, &buf);
    assert(buf.items.len > 0);
    return p.mk_str_text(buf.items);
}

/// Permutations(S): every bijection S -> S, in normalized set order.
fn permutations(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "Permutations", 0), &elems);
    const n = elems.items.len;
    if (n > 10) return p.fail(
        "Attempted to compute Permutations of a set with {d} elements; this is too large.",
        .{n},
    );
    var idx: std.ArrayList(u32) = .empty;
    defer idx.deinit(p.gpa);
    var k: u32 = 0;
    while (k < n) : (k += 1) try idx.append(p.gpa, k);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    while (true) {
        vals.clearRetainingCapacity();
        for (idx.items) |ix| try vals.append(p.gpa, elems.items[ix]);
        try out.append(p.gpa, try p.mk_fcn_sorted(.scratch, elems.items, vals.items));
        if (!next_permutation(idx.items)) break;
    }
    assert(out.items.len >= 1);
    return p.mk_set(out.items);
}

/// Lexicographic successor of an index permutation; false after the last one.
fn next_permutation(a: []u32) bool {
    assert(a.len <= std.math.maxInt(u32));
    if (a.len < 2) return false;
    var i: usize = a.len - 1;
    while (i > 0 and a[i - 1] >= a[i]) i -= 1;
    if (i == 0) return false;
    var j: usize = a.len - 1;
    while (a[j] <= a[i - 1]) j -= 1;
    std.mem.swap(u32, &a[i - 1], &a[j]);
    std.mem.reverse(u32, a[i..]);
    assert(i >= 1);
    return true;
}

// ==================================================================== TLC module

fn call_tlc(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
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
    if (comptime builtin.target.os.tag != .freestanding and !builtin.target.cpu.arch.isWasm()) {
        if (ctx.echo) {
            const io = ctx.io orelse std.Io.Threaded.global_single_threaded.io();
            var wbuf: [1024]u8 = undefined;
            var out = std.Io.File.stdout().writer(io, &wbuf);
            out.interface.writeAll(ctx.print_log.items[start..]) catch {};
            out.interface.flush() catch {};
        }
    }
}

fn assert_builtin(ctx: *Ctx, c: ValueId, msg: ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    assert(c != none and msg != none);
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

fn tlc_get(ctx: *Ctx, key: ValueId) Error!ValueId {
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
        if (!std.mem.startsWith(u8, k, "s:")) return p.fail_value(
            "TLCGet(",
            key,
            ") is not supported.",
        );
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

fn tlc_set(ctx: *Ctx, key: ValueId, v: ValueId) Error!ValueId {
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

fn random_element(ctx: *Ctx, s: ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    const set = try set_arg(p, s, "RandomElement", 0);
    const n = try p.set_size(set);
    if (n == 0) return p.fail("Attempted to apply RandomElement to the empty set.", .{});
    assert(n > 0);
    if (n == std.math.maxInt(i64)) return p.lazy_sample(set, &ctx.rng);
    return p.lazy_index_at(set, ctx.random() % @as(u64, @intCast(n)));
}

// ==================================================================== Bags

fn bag_arg(p: *ValuePool, b: ValueId, op: []const u8) Error!void {
    assert(p.consistent());
    assert(op.len > 0);
    if (!p.is_fcn_like(b)) return p.fail_value(
        "Attempted to apply the bag operator to the non-bag value:\n",
        b,
        "",
    );
}

fn bag_int_val(p: *ValuePool, v: ValueId, op: []const u8) Error!i64 {
    assert(p.consistent());
    assert(v != none);
    if (p.tag(v) != .int_v) return p.fail_value(
        "The argument of " ++ "{s}" ++ " should be a bag, but has non-integer count:\n",
        v,
        op,
    );
    return p.int_of(v);
}

fn bag_pos_val(p: *ValuePool, v: ValueId, op: []const u8) Error!i64 {
    assert(p.consistent());
    assert(op.len > 0);
    const c = try bag_int_val(p, v, op);
    if (c <= 0) return p.fail_value(
        "The argument of a bag operator should be a bag, but has non-positive count:\n",
        v,
        "",
    );
    return c;
}

/// A bag from (element, count) pairs; elements with a count of zero or less are dropped and
/// equal elements are added up.
fn mk_bag(p: *ValuePool, keys: []const ValueId, counts: []const i64) Error!ValueId {
    assert(p.consistent());
    assert(keys.len == counts.len);
    var ks: std.ArrayList(ValueId) = .empty;
    defer ks.deinit(p.gpa);
    var cs: std.ArrayList(i64) = .empty;
    defer cs.deinit(p.gpa);
    outer: for (keys, counts) |k, c| {
        for (ks.items, 0..) |x, i| {
            if (try p.value_eq(x, k)) {
                const sum = cs.items[i] + c;
                if (sum > value.tlc_int_max) {
                    return p.fail("Overflow when computing {d}+{d}", .{ cs.items[i], c });
                }
                cs.items[i] = sum;
                continue :outer;
            }
        }
        try ks.append(p.gpa, k);
        try cs.append(p.gpa, c);
    }
    var fk: std.ArrayList(ValueId) = .empty;
    defer fk.deinit(p.gpa);
    var fv: std.ArrayList(ValueId) = .empty;
    defer fv.deinit(p.gpa);
    for (ks.items, cs.items) |k, c| {
        if (c <= 0) continue;
        try fk.append(p.gpa, k);
        try fv.append(p.gpa, try p.check_int(c, "a bag count {d}", .{c}));
    }
    return p.mk_fcn_pairs(fk.items, fv.items);
}

fn bag_pairs(
    p: *ValuePool,
    b: ValueId,
    keys: *std.ArrayList(ValueId),
    counts: *std.ArrayList(i64),
    require_pos: bool,
    op: []const u8,
) Error!void {
    assert(p.consistent());
    try bag_arg(p, b, op);
    var k: u32 = 0;
    while (k < p.fcn_len(b)) : (k += 1) {
        try keys.append(p.gpa, try p.fcn_dom_at(b, k));
        const c = if (require_pos)
            try bag_pos_val(p, p.fcn_val_at(b, k), op)
        else
            try bag_int_val(p, p.fcn_val_at(b, k), op);
        try counts.append(p.gpa, c);
    }
    assert(keys.items.len == counts.items.len);
}

fn call_bags(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    assert(args.len >= 1 and args.len <= 5);
    const p = ctx.pool;
    return switch (id) {
        .is_a_bag => is_a_bag(p, args[0]),
        .bag_to_set => p.domain(blk: {
            try bag_arg(p, args[0], "BagToSet");
            break :blk args[0];
        }),
        .set_to_bag => set_to_bag(p, args[0]),
        .bag_in => blk: {
            try bag_arg(p, args[1], "BagIn");
            const k = try p.fcn_find(args[1], args[0]) orelse break :blk p.mk_bool(false);
            const c = try bag_int_val(p, p.fcn_val_at(args[1], k), "BagIn");
            break :blk p.mk_bool(c > 0);
        },
        .bag_plus, .bag_minus => bag_arith(p, args[0], args[1], id == .bag_plus),
        .bag_union => bag_union(p, args[0]),
        .sq_subseteq => sq_subseteq(p, args[0], args[1]),
        .sub_bag => sub_bag(p, args[0]),
        .bag_cardinality => bag_cardinality(p, args[0]),
        .copies_in => blk: {
            try bag_arg(p, args[1], "CopiesIn");
            const k = try p.fcn_find(args[1], args[0]) orelse break :blk p.mk_int(0);
            const v = p.fcn_val_at(args[1], k);
            _ = try bag_int_val(p, v, "CopiesIn");
            break :blk v;
        },
        else => call_ext(ctx, id, args),
    };
}

fn is_a_bag(p: *ValuePool, b: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(b)) return p.mk_bool(false);
    var k: u32 = 0;
    while (k < p.fcn_len(b)) : (k += 1) {
        const v = p.fcn_val_at(b, k);
        if (p.tag(v) != .int_v or p.int_of(v) <= 0) return p.mk_bool(false);
    }
    assert(k == p.fcn_len(b));
    return p.mk_bool(true);
}

fn set_to_bag(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "SetToBag", 0), &keys);
    var ones: std.ArrayList(ValueId) = .empty;
    defer ones.deinit(p.gpa);
    for (keys.items) |_| try ones.append(p.gpa, try p.mk_int(1));
    assert(ones.items.len == keys.items.len);
    return p.mk_fcn_sorted(.scratch, keys.items, ones.items);
}

fn bag_arith(p: *ValuePool, a: ValueId, b: ValueId, plus: bool) Error!ValueId {
    assert(p.consistent());
    const op = if (plus) "(+)" else "(-)";
    var ka: std.ArrayList(ValueId) = .empty;
    defer ka.deinit(p.gpa);
    var ca: std.ArrayList(i64) = .empty;
    defer ca.deinit(p.gpa);
    try bag_pairs(p, a, &ka, &ca, plus, op);
    if (!plus) {
        try bag_arg(p, b, op);
        for (ka.items, 0..) |k, i| {
            if (try p.fcn_find(b, k)) |j| {
                ca.items[i] -= try bag_int_val(p, p.fcn_val_at(b, j), op);
            }
        }
        return mk_bag(p, ka.items, ca.items);
    }
    var kb: std.ArrayList(ValueId) = .empty;
    defer kb.deinit(p.gpa);
    var cb: std.ArrayList(i64) = .empty;
    defer cb.deinit(p.gpa);
    try bag_pairs(p, b, &kb, &cb, true, op);
    try ka.appendSlice(p.gpa, kb.items);
    try ca.appendSlice(p.gpa, cb.items);
    assert(ka.items.len == ca.items.len);
    return mk_bag(p, ka.items, ca.items);
}

fn bag_union(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var bags: std.ArrayList(ValueId) = .empty;
    defer bags.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "BagUnion", 0), &bags);
    if (bags.items.len == 0) return p.empty_tuple;
    if (bags.items.len == 1) return bags.items[0];
    var ks: std.ArrayList(ValueId) = .empty;
    defer ks.deinit(p.gpa);
    var vs: std.ArrayList(ValueId) = .empty;
    defer vs.deinit(p.gpa);
    for (bags.items) |b| {
        try bag_arg(p, b, "BagUnion");
        var k: u32 = 0;
        while (k < p.fcn_len(b)) : (k += 1) {
            const key = try p.fcn_dom_at(b, k);
            const val = p.fcn_val_at(b, k);
            var matched = false;
            for (ks.items, 0..) |x, i| {
                if (!try p.value_eq(x, key)) continue;
                const a_c = try bag_int_val(p, vs.items[i], "BagUnion");
                const b_c = try bag_int_val(p, val, "BagUnion");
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
    }
    assert(ks.items.len == vs.items.len);
    return p.mk_fcn_pairs(ks.items, vs.items);
}

fn sq_subseteq(p: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(a != none);
    try bag_arg(p, a, "\\sqsubseteq");
    try bag_arg(p, b, "\\sqsubseteq");
    var k: u32 = 0;
    while (k < p.fcn_len(a)) : (k += 1) {
        const key = try p.fcn_dom_at(a, k);
        var rem = try bag_int_val(p, p.fcn_val_at(a, k), "\\sqsubseteq");
        if (try p.fcn_find(b, key)) |j| {
            rem -= try bag_int_val(p, p.fcn_val_at(b, j), "\\sqsubseteq");
        }
        if (rem > 0) return p.mk_bool(false);
    }
    return p.mk_bool(true);
}

/// SubBag(B): every bag below B, by an odometer over the counts of its elements.
fn sub_bag(p: *ValuePool, b: ValueId) Error!ValueId {
    assert(p.consistent());
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var counts: std.ArrayList(i64) = .empty;
    defer counts.deinit(p.gpa);
    try bag_pairs(p, b, &keys, &counts, false, "SubBag");
    var cur: std.ArrayList(i64) = .empty;
    defer cur.deinit(p.gpa);
    try cur.resize(p.gpa, keys.items.len);
    @memset(cur.items, 0);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        if (guard > 1_000_000) return p.fail(
            "Attempted to enumerate SubBag of a bag that is too large.",
            .{},
        );
        try out.append(p.gpa, try mk_bag(p, keys.items, cur.items));
        var k: usize = cur.items.len;
        while (k > 0) {
            k -= 1;
            cur.items[k] += 1;
            if (cur.items[k] <= counts.items[k]) break;
            cur.items[k] = 0;
        } else break;
    }
    assert(out.items.len >= 1);
    return p.mk_set(out.items);
}

fn bag_cardinality(p: *ValuePool, b: ValueId) Error!ValueId {
    assert(p.consistent());
    try bag_arg(p, b, "BagCardinality");
    var total: i64 = 0;
    var k: u32 = 0;
    while (k < p.fcn_len(b)) : (k += 1) {
        const add = try bag_pos_val(p, p.fcn_val_at(b, k), "BagCardinality");
        const next = total + add;
        if (next > value.tlc_int_max) {
            return p.fail("Overflow when computing {d}+{d}", .{ total, add });
        }
        total = next;
    }
    assert(total >= value.tlc_int_min);
    return p.mk_int(total);
}

// ==================================================================== community modules

fn call_ext(ctx: *Ctx, id: Fn, args: []const ValueId) Error!ValueId {
    assert(ctx.reg_keys.items.len == ctx.reg_vals.items.len);
    const p = ctx.pool;
    assert(args.len <= 5);
    return switch (id) {
        .sum_set, .product_set => sum_product(p, args[0], id == .sum_set),
        .max, .min => max_min(p, args[0], id == .max),
        .k_subset => k_subset(p, args[0], args[1]),
        .range => range(p, args[0]),
        .is_injective => is_injective(p, args[0]),
        .anti_function => anti_function(p, args[0]),
        .restrict => restrict(p, args[0], args[1]),
        .to_set => range(p, args[0]),
        .reverse => reverse(p, args[0]),
        .cons => insert_at(p, args[1], 1, args[0], "Cons"),
        .front => front(p, args[0]),
        .last => last(p, args[0]),
        .is_prefix, .is_suffix => is_prefix(p, args[0], args[1], id == .is_suffix),
        .contains => seq_contains(p, args[0], args[1]),
        .set_to_seq => set_to_seq(p, args[0]),
        .remove_first => remove_first(p, args[0], args[1]),
        .insert_at => insert_at(
            p,
            args[0],
            try int_arg(p, args[1], "InsertAt", 1),
            args[2],
            "InsertAt",
        ),
        .remove_at => remove_at(p, args[0], args[1]),
        .replace_at => replace_at(p, args[0], args[1], args[2]),
        .longest_common_prefix => longest_common_prefix(p, args[0]),
        .bounded_seq => bounded_seq(p, args[0], args[1], "BoundedSeq"),
        .seq_of => bounded_seq(p, args[0], args[1], "SeqOf"),
        .replace_all_subseqs => replace_all_subseqs(p, args[0], args[1], args[2]),
        .to_json, .to_json_array, .to_json_object => to_json(p, args[0], id),
        .bit_and, .bit_or, .bit_xor, .shift_r => bitwise(p, id, args[0], args[1]),
        .bit_not => bit_not(p, args[0]),
        else => community.call(ctx, id, args),
    };
}

// ==================================================================== Json

/// One step of the JSON writer: literal text, a value, an object key (a domain value), or the
/// key `"<index>"` of `ToJsonObject` on a tuple.
const JsonJob = struct {
    kind: enum(u8) { lit, value, key, index_key },
    v: ValueId = none,
    lit: []const u8 = "",
    index: u32 = 0,
};

/// `ToJson`, `ToJsonArray` and `ToJsonObject` as TLC's Java overrides (`tlc2.overrides.Json`)
/// compute them: compact output, sets and sequences as arrays, records and other functions as
/// objects, `ToJsonObject` of a tuple keyed by 0-based positions. Written with an explicit job
/// stack, so nested values never recurse.
pub fn to_json(p: *ValuePool, v: ValueId, id: Fn) Error!ValueId {
    assert(id == .to_json or id == .to_json_array or id == .to_json_object);
    assert(v != none);
    const t = p.tag(v);
    const scalar = t == .bool_v or t == .int_v or t == .str_v or t == .model_v;
    const ok = switch (id) {
        // TLC rejects a record literal here but not a function with a string domain; both are
        // records in the value pool, so both are accepted (and written as objects).
        .to_json_array => !scalar,
        .to_json_object => t == .tuple or t == .record or t == .fcn,
        else => true,
    };
    if (!ok) return json_unsupported(p, v, id);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(p.gpa);
    var jobs: std.ArrayList(JsonJob) = .empty;
    defer jobs.deinit(p.gpa);
    if (id == .to_json_object and t == .tuple and !p.is_fcn_tuple(v)) {
        try json_push_fcn(p, &jobs, v, true);
    } else {
        try jobs.append(p.gpa, .{ .kind = .value, .v = v });
    }
    var steps: u64 = 0;
    while (jobs.pop()) |job| : (steps += 1) {
        assert(steps < 1 << 40);
        switch (job.kind) {
            .lit => try out.appendSlice(p.gpa, job.lit),
            .index_key => try out.print(p.gpa, "\"{d}\":", .{job.index}),
            .key => try json_key(p, job.v, &out),
            .value => try json_value(p, job.v, id, &jobs, &out),
        }
    }
    return p.mk_str_text(out.items);
}

/// Writes a scalar, or pushes the jobs that write a tuple, record, function or set.
fn json_value(
    p: *ValuePool,
    v: ValueId,
    id: Fn,
    jobs: *std.ArrayList(JsonJob),
    out: *std.ArrayList(u8),
) Error!void {
    assert(v != none);
    assert(out.items.len <= std.math.maxInt(u32));
    switch (p.tag(v)) {
        .bool_v => try out.appendSlice(p.gpa, if (p.bool_of(v)) "true" else "false"),
        .int_v => try out.print(p.gpa, "{d}", .{p.int_of(v)}),
        .str_v, .model_v => try json_string(p.gpa, p.text_of(v), out),
        .tuple, .record, .fcn => try json_push_fcn(p, jobs, v, false),
        .lazy_fcn => return json_unsupported(p, v, id),
        else => {
            if (!p.is_set(v) or !p.enumerable(v)) return json_unsupported(p, v, id);
            try json_push_set(p, jobs, try p.elems(v));
        },
    }
}

/// Pushes the jobs for a tuple (an array, or with `positions` an object keyed "0", "1", ...),
/// a record or another function (an object keyed by its domain).
fn json_push_fcn(
    p: *ValuePool,
    jobs: *std.ArrayList(JsonJob),
    f: ValueId,
    positions: bool,
) Error!void {
    assert(p.is_fcn_like(f));
    const n = p.fcn_len(f);
    const array = p.tag(f) == .tuple and !positions;
    assert(!positions or p.tag(f) == .tuple);
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = if (array) "]" else "}" });
    var k = n;
    while (k > 0) {
        k -= 1;
        try jobs.append(p.gpa, .{ .kind = .value, .v = p.fcn_val_at(f, k) });
        if (positions) {
            try jobs.append(p.gpa, .{ .kind = .index_key, .index = k });
        } else if (!array) {
            try jobs.append(p.gpa, .{ .kind = .key, .v = try p.fcn_dom_at(f, k) });
        }
        if (k > 0) try jobs.append(p.gpa, .{ .kind = .lit, .lit = "," });
    }
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = if (array) "[" else "{" });
}

/// Pushes the jobs for the elements of an enumerated set, as an array in TLC's order.
fn json_push_set(p: *ValuePool, jobs: *std.ArrayList(JsonJob), c: ValueId) Error!void {
    assert(p.tag(c) == .set_enum);
    const n = p.elem_count(c);
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = "]" });
    var k = n;
    while (k > 0) {
        k -= 1;
        try jobs.append(p.gpa, .{ .kind = .value, .v = p.elem_at(c, k) });
        if (k > 0) try jobs.append(p.gpa, .{ .kind = .lit, .lit = "," });
    }
    try jobs.append(p.gpa, .{ .kind = .lit, .lit = "[" });
    assert(jobs.items.len >= 2);
}

/// An object key: a string's text, any other value as TLC prints it.
fn json_key(p: *ValuePool, key: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(key != none);
    assert(out.items.len <= std.math.maxInt(u32));
    if (p.tag(key) == .str_v) {
        try json_string(p.gpa, p.text_of(key), out);
    } else {
        var text: std.ArrayList(u8) = .empty;
        defer text.deinit(p.gpa);
        try p.format_value(key, &text);
        try json_string(p.gpa, text.items, out);
    }
    try out.append(p.gpa, ':');
}

/// A JSON string literal with the escapes of TLC's JSON writer.
fn json_string(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) Error!void {
    assert(text.len <= std.math.maxInt(u32));
    const start = out.items.len;
    try out.append(gpa, '"');
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => if (c < 0x20) {
                try out.print(gpa, "\\u{x:0>4}", .{c});
            } else if (c == 0xe2 and i + 2 < text.len and text[i + 1] == 0x80 and
                (text[i + 2] == 0xa8 or text[i + 2] == 0xa9))
            {
                // U+2028 and U+2029 are escaped too.
                try out.print(gpa, "\\u{x}", .{0x2000 + @as(u16, text[i + 2]) - 0x80});
                i += 2;
            } else try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
    assert(out.items.len >= start + 2);
}

fn json_unsupported(p: *ValuePool, v: ValueId, id: Fn) Error {
    assert(v != none);
    assert(id == .to_json or id == .to_json_array or id == .to_json_object);
    const method = switch (id) {
        .to_json_array => "toJsonArray",
        .to_json_object => "toJsonObject",
        else => "toJson",
    };
    const class = switch (p.tag(v)) {
        .bool_v => "BoolValue",
        .int_v => "IntValue",
        .str_v => "StringValue",
        .model_v => "ModelValue",
        .tuple => "TupleValue",
        .record => "RecordValue",
        .fcn => "FcnRcdValue",
        .set_enum => "SetEnumValue",
        .interval => "IntervalValue",
        .subset => "SubsetValue",
        .lazy_fcn => "FcnLambdaValue",
        else => "Value",
    };
    return p.fail(
        "Attempted to apply the operator overridden by the Java method\npublic static " ++
            "tlc2.value.impl.StringValue tlc2.overrides.Json.{s}(tlc2.value.IValue) throws " ++
            "java.io.IOException,\nbut it produced the following error:\nCannot convert value: " ++
            "unsupported value type tlc2.value.impl.{s}",
        .{ method, class },
    );
}

fn sum_product(p: *ValuePool, s: ValueId, sum: bool) Error!ValueId {
    assert(p.consistent());
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, if (sum) "SumSet" else "ProductSet", 0), &xs);
    var acc: i64 = if (sum) 0 else 1;
    for (xs.items) |x| {
        const y = try int_arg(p, x, if (sum) "+" else "*", 0);
        acc = if (sum) acc + y else std.math.mul(i64, acc, y) catch std.math.maxInt(i64);
        if (acc > value.tlc_int_max or acc < value.tlc_int_min) {
            return p.fail("Overflow when computing {s}", .{if (sum) "SumSet" else "ProductSet"});
        }
    }
    assert(acc <= value.tlc_int_max);
    return p.mk_int(acc);
}

const no_choice = "Attempted to compute the value of an expression of form\n" ++
    "CHOOSE x \\in S: P, but no " ++
    "element of S satisfied P.";

fn max_min_slice(p: *ValuePool, items: []const ValueId, is_max: bool) Error!ValueId {
    assert(p.consistent());
    if (items.len == 0) return p.fail(no_choice, .{});
    const op = if (is_max) ">=" else "=<";
    var best = try int_arg(p, items[0], op, 0);
    for (items[1..]) |x| {
        const y = try int_arg(p, x, op, 0);
        best = if (is_max) @max(best, y) else @min(best, y);
    }
    assert(items.len > 0);
    return p.mk_int(best);
}

fn max_min(p: *ValuePool, s: ValueId, is_max: bool) Error!ValueId {
    assert(p.consistent());
    const sv = try set_arg(p, s, if (is_max) "Max" else "Min", 0);
    const ent = p.get(sv);
    if (ent.tag == .interval) {
        const hi = p.interval_hi(sv);
        if (hi < ent.i) return p.fail(no_choice, .{});
        return p.mk_int(if (is_max) hi else ent.i);
    }
    if (ent.tag == .set_enum) {
        return max_min_slice(p, p.set_kids_slice(sv), is_max);
    }
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, sv, &xs);
    return max_min_slice(p, xs.items, is_max);
}

fn k_subset(p: *ValuePool, kv: ValueId, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const k = try int_arg(p, kv, "kSubset", 0);
    _ = try set_arg(p, s, "kSubset", 1);
    if (k < 0) return p.empty_set;
    if (k == 0 and p.enumerable(s)) return p.mk_set_sorted(.scratch, &.{p.empty_set});
    if (!p.enumerable(s) or k > std.math.maxInt(u32)) return p.mk_k_subset(
        @intCast(@min(k, std.math.maxInt(u32))),
        s,
    );
    const n_i = try p.set_size(s);
    if (k > n_i) return p.empty_set;
    const count = value.binomial(n_i, @intCast(k));
    const too_many = count > 50 or value.sat_mul(count, k) > 4_000_000;
    if (too_many) return p.mk_k_subset(@intCast(k), s);
    const c = try p.elems(s);
    return p.mk_k_subset_enum(c, @intCast(k));
}

fn range(p: *ValuePool, f: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(f)) return one_arg_err(p, "Range", "function", f);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    try fcn_vals(p, f, &vals);
    assert(vals.items.len == p.fcn_len(f));
    return p.mk_set(vals.items);
}

fn is_injective(p: *ValuePool, f: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(f) == .rec_set) {
        const n = p.get(f).n;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            var j = i + 1;
            while (j < n) : (j += 1) {
                if (try p.value_eq(p.kid(f, n + i), p.kid(f, n + j))) return p.mk_bool(false);
            }
        }
        assert(i == n);
        return p.mk_bool(true);
    }
    if (!p.is_fcn_like(f)) return one_arg_err(p, "IsInjective", "function", f);
    const n = p.fcn_len(f);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var j = i + 1;
        while (j < n) : (j += 1) {
            if (try p.value_eq(p.fcn_val_at(f, i), p.fcn_val_at(f, j))) return p.mk_bool(false);
        }
    }
    assert(i == n);
    return p.mk_bool(true);
}

fn anti_function(p: *ValuePool, f: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(f)) return one_arg_err(p, "AntiFunction", "functions", f);
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(p.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    var k: u32 = 0;
    while (k < p.fcn_len(f)) : (k += 1) {
        try keys.append(p.gpa, p.fcn_val_at(f, k));
        try vals.append(p.gpa, try p.fcn_dom_at(f, k));
    }
    assert(keys.items.len == vals.items.len);
    return p.mk_fcn_pairs(keys.items, vals.items);
}

/// Restrict(f, S) == [x \in S |-> f[x]]
fn restrict(p: *ValuePool, f: ValueId, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (!p.is_fcn_like(f)) return arg_err(p, 0, "Restrict", "function", f);
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "Restrict", 1), &dom);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(p.gpa);
    for (dom.items) |x| try vals.append(p.gpa, try p.fcn_apply(f, x));
    assert(vals.items.len == dom.items.len);
    return p.mk_fcn_sorted(.scratch, dom.items, vals.items);
}

fn reverse(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) == .str_v) {
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        std.mem.reverse(u16, units.items);
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items, &buf);
        return p.mk_str_text(buf.items);
    }
    const n = try seq_arg(p, s, "Reverse", 0);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, n, &out);
    std.mem.reverse(ValueId, out.items);
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

fn front(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) == .str_v) {
        var units: std.ArrayList(u16) = .empty;
        defer units.deinit(p.gpa);
        try wtf8_to_utf16(p.gpa, p.text_of(s), &units);
        if (units.items.len == 0) return s;
        var copy: std.ArrayList(u8) = .empty;
        defer copy.deinit(p.gpa);
        try utf16_to_wtf8(p.gpa, units.items[0 .. units.items.len - 1], &copy);
        return p.mk_str_text(copy.items);
    }
    const n = try seq_arg(p, s, "Front", 0);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    if (n > 0) try tuple_slice(p, s, 0, n - 1, &out);
    assert(out.items.len + 1 >= n);
    return tuple_of(p, out.items);
}

fn last(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "Last", 0);
    if (n == 0) return p.fcn_apply(s, try p.mk_int(0));
    assert(n > 0);
    return p.kid(s, n - 1);
}

fn is_prefix(p: *ValuePool, a: ValueId, b: ValueId, suffix: bool) Error!ValueId {
    assert(p.consistent());
    const op: []const u8 = if (suffix) "IsSuffix" else "IsPrefix";
    if (p.tag(a) == .str_v and p.tag(b) == .str_v) {
        const hit = if (suffix)
            std.mem.endsWith(u8, p.text_of(b), p.text_of(a))
        else
            std.mem.startsWith(u8, p.text_of(b), p.text_of(a));
        return p.mk_bool(hit);
    }
    const n = try seq_arg(p, a, op, 0);
    const m = try seq_arg(p, b, op, 1);
    if (n > m) return p.mk_bool(false);
    const off: u32 = if (suffix) m - n else 0;
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (!try p.value_eq(p.kid(a, k), p.kid(b, off + k))) return p.mk_bool(false);
    }
    assert(off + n <= m);
    return p.mk_bool(true);
}

/// `SequencesExt!ReplaceAllSubSeqs(r, s, t)` on both strings and sequences.
fn replace_all_subseqs(p: *ValuePool, r: ValueId, s: ValueId, t: ValueId) Error!ValueId {
    assert(p.consistent());
    assert(r != none and s != none and t != none);
    if (p.tag(r) == .str_v and p.tag(s) == .str_v and p.tag(t) == .str_v) {
        return replace_all_strings(p, r, s, t);
    }
    const rn = try seq_arg(p, r, "ReplaceAllSubSeqs", 0);
    const sn = try seq_arg(p, s, "ReplaceAllSubSeqs", 1);
    const tn = try seq_arg(p, t, "ReplaceAllSubSeqs", 2);
    if (try p.value_eq(s, t)) return r;
    if (try p.value_eq(r, s)) return t;
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    if (sn == 0) {
        var i: u32 = 0;
        while (i < tn) : (i += 1) {
            try tuple_slice(p, r, 0, rn, &out);
            try out.append(p.gpa, p.kid(t, i));
        }
        return tuple_of(p, out.items);
    }
    var i: u32 = 0;
    while (i < tn) {
        if (i + sn <= tn and try tuple_match_at(p, t, i, s, sn)) {
            try tuple_slice(p, r, 0, rn, &out);
            i += sn;
        } else {
            try out.append(p.gpa, p.kid(t, i));
            i += 1;
        }
    }
    return tuple_of(p, out.items);
}

fn tuple_match_at(p: *ValuePool, t: ValueId, off: u32, s: ValueId, sn: u32) Error!bool {
    assert(off + sn <= p.fcn_len(t));
    assert(sn <= p.fcn_len(s));
    var k: u32 = 0;
    while (k < sn) : (k += 1) {
        if (!try p.value_eq(p.kid(t, off + k), p.kid(s, k))) return false;
    }
    return true;
}

fn replace_all_strings(p: *ValuePool, r: ValueId, s: ValueId, t: ValueId) Error!ValueId {
    assert(p.tag(r) == .str_v and p.tag(s) == .str_v and p.tag(t) == .str_v);
    if (try p.value_eq(s, t)) return r;
    if (try p.value_eq(r, s)) return t;
    var ru: std.ArrayList(u16) = .empty;
    defer ru.deinit(p.gpa);
    var su: std.ArrayList(u16) = .empty;
    defer su.deinit(p.gpa);
    var tu: std.ArrayList(u16) = .empty;
    defer tu.deinit(p.gpa);
    try wtf8_to_utf16(p.gpa, p.text_of(r), &ru);
    try wtf8_to_utf16(p.gpa, p.text_of(s), &su);
    try wtf8_to_utf16(p.gpa, p.text_of(t), &tu);
    var out_u: std.ArrayList(u16) = .empty;
    defer out_u.deinit(p.gpa);
    if (su.items.len == 0) {
        for (tu.items) |ch| {
            try out_u.appendSlice(p.gpa, ru.items);
            try out_u.append(p.gpa, ch);
        }
    } else {
        var i: usize = 0;
        while (i < tu.items.len) {
            if (i + su.items.len <= tu.items.len and
                std.mem.eql(u16, tu.items[i .. i + su.items.len], su.items))
            {
                try out_u.appendSlice(p.gpa, ru.items);
                i += su.items.len;
            } else {
                try out_u.append(p.gpa, tu.items[i]);
                i += 1;
            }
        }
    }
    var bytes: std.ArrayList(u8) = .empty;
    defer bytes.deinit(p.gpa);
    try utf16_to_wtf8(p.gpa, out_u.items, &bytes);
    assert(out_u.items.len <= std.math.maxInt(u32));
    return p.mk_str_text(bytes.items);
}

/// `LongestCommonPrefix(S)` as TLC's override (`tlc2.overrides.SequencesExt`) computes it: the
/// longest sequence (or string, for a set of strings) that is a prefix of every element of S.
fn longest_common_prefix(p: *ValuePool, s: ValueId) Error!ValueId {
    const op = "LongestCommonPrefix";
    assert(p.consistent());
    assert(s != none);
    if (!p.is_set(s) or !p.enumerable(s)) return one_arg_err(p, op, "non-empty set", s);
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, s, &xs);
    if (xs.items.len == 0) return one_arg_err(p, op, "non-empty set", s);
    const first = xs.items[0];
    if (p.tag(first) == .str_v) return common_text_prefix(p, s, xs.items);
    if (p.tag(first) != .tuple) return one_arg_err(p, op, "sequence", s);
    var n = p.fcn_len(first);
    for (xs.items[1..]) |x| {
        if (p.tag(x) != .tuple) return one_arg_err(p, op, "sequence", s);
        n = @min(n, p.fcn_len(x));
        var k: u32 = 0;
        while (k < n and try p.value_eq(p.kid(first, k), p.kid(x, k))) k += 1;
        n = k;
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, first, 0, n, &out);
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

fn common_text_prefix(p: *ValuePool, s: ValueId, xs: []const ValueId) Error!ValueId {
    assert(xs.len > 0);
    assert(p.tag(xs[0]) == .str_v);
    var n: usize = p.text_of(xs[0]).len;
    for (xs[1..]) |x| {
        if (p.tag(x) != .str_v) return one_arg_err(p, "LongestCommonPrefix", "sequence", s);
        const a = p.text_of(xs[0]);
        const b = p.text_of(x);
        n = @min(n, b.len);
        n = std.mem.indexOfDiff(u8, a[0..n], b[0..n]) orelse n;
    }
    // Copy first: interning the result may move the bytes `text_of` points into.
    var copy: std.ArrayList(u8) = .empty;
    defer copy.deinit(p.gpa);
    try copy.appendSlice(p.gpa, p.text_of(xs[0])[0..n]);
    assert(copy.items.len == n);
    return p.mk_str_text(copy.items);
}

/// `SequencesExt!BoundedSeq(S, n)` / `SeqOf(S, n)`: `UNION {[1..m -> S] : m \in 0..n}`.
fn bounded_seq(p: *ValuePool, s: ValueId, n: ValueId, op: []const u8) Error!ValueId {
    assert(p.consistent());
    assert(op.len > 0);
    _ = try set_arg(p, s, op, 0);
    const hi = try int_arg(p, n, op, 1);
    if (hi < 0) return p.empty_set;
    if (hi > 1_000_000) return p.fail("{s} length bound {d} is too large.", .{ op, hi });
    var parts: std.ArrayList(ValueId) = .empty;
    defer parts.deinit(p.gpa);
    const count: usize = @intCast(hi + 1);
    try parts.ensureTotalCapacity(p.gpa, count);
    var m: i64 = 0;
    while (m <= hi) : (m += 1) {
        const dom = try p.mk_interval(1, m);
        parts.appendAssumeCapacity(try p.mk_fcn_set(dom, s));
    }
    assert(parts.items.len == count);
    return p.mk_union_set(parts.items);
}

fn seq_contains(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    if (p.tag(s) != .tuple) return one_arg_err(p, "Contains", "sequence", s);
    var k: u32 = 0;
    while (k < p.fcn_len(s)) : (k += 1) {
        if (try p.value_eq(p.kid(s, k), x)) return p.mk_bool(true);
    }
    assert(k == p.fcn_len(s));
    return p.mk_bool(false);
}

fn set_to_seq(p: *ValuePool, s: ValueId) Error!ValueId {
    assert(p.consistent());
    var xs: std.ArrayList(ValueId) = .empty;
    defer xs.deinit(p.gpa);
    try set_elems(p, try set_arg(p, s, "SetToSeq", 0), &xs);
    assert(xs.items.len <= std.math.maxInt(u32));
    return tuple_of(p, xs.items);
}

fn remove_first(p: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "RemoveFirst", 0);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        if (!try p.value_eq(p.kid(s, k), x)) continue;
        var out: std.ArrayList(ValueId) = .empty;
        defer out.deinit(p.gpa);
        try tuple_slice(p, s, 0, k, &out);
        try tuple_slice(p, s, k + 1, n, &out);
        return tuple_of(p, out.items);
    }
    assert(k == n);
    return s;
}

fn insert_at(p: *ValuePool, s: ValueId, i: i64, x: ValueId, op: []const u8) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, op, 0);
    if (i < 1 or i > @as(i64, n) + 1) {
        return p.fail(
            "The second argument of {s} must be in the domain of its first argument (" ++
                "or Len + 1), but instead it is {d}",
            .{ op, i },
        );
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    const at: u32 = @intCast(i - 1);
    try tuple_slice(p, s, 0, at, &out);
    try out.append(p.gpa, x);
    try tuple_slice(p, s, at, n, &out);
    assert(out.items.len == n + 1);
    return tuple_of(p, out.items);
}

fn remove_at(p: *ValuePool, s: ValueId, iv: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "RemoveAt", 0);
    const i = try int_arg(p, iv, "RemoveAt", 1);
    if (i < 1 or i > n) {
        p.msg_reset();
        try p.msg_text(
            "The second argument of RemoveAt must be in the domain of its first argument:\n",
        );
        try p.msg_val(s);
        try p.msg_print("\n, but instead it is\n{d}", .{i});
        return error.EvalFailed;
    }
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, @intCast(i - 1), &out);
    try tuple_slice(p, s, @intCast(i), n, &out);
    assert(out.items.len + 1 == n);
    return tuple_of(p, out.items);
}

fn replace_at(p: *ValuePool, s: ValueId, iv: ValueId, x: ValueId) Error!ValueId {
    assert(p.consistent());
    const n = try seq_arg(p, s, "ReplaceAt", 0);
    const i = try int_arg(p, iv, "ReplaceAt", 1);
    if (i < 1 or i > n) return p.fail(
        "The second argument of ReplaceAt is out of the domain: {d}",
        .{i},
    );
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(p.gpa);
    try tuple_slice(p, s, 0, n, &out);
    out.items[@intCast(i - 1)] = x;
    assert(out.items.len == n);
    return tuple_of(p, out.items);
}

/// `&`, `|`, `^^` and `shiftR` as `tlc2.overrides.Bitwise` computes them: on Java's 32-bit ints
/// (`shiftR` is `>>>`, whose shift distance Java takes modulo 32).
fn bitwise(p: *ValuePool, id: Fn, a: ValueId, b: ValueId) Error!ValueId {
    assert(p.consistent());
    const name: []const u8 = switch (id) {
        .bit_and => "&",
        .bit_or => "|",
        .bit_xor => "^^",
        else => "shiftR",
    };
    const x64 = try int_arg(p, a, name, 0);
    const y64 = try int_arg(p, b, name, 1);
    if (x64 < value.tlc_int_min or x64 > value.tlc_int_max or
        y64 < value.tlc_int_min or y64 > value.tlc_int_max)
    {
        return p.fail("Overflow when computing {s}.", .{name});
    }
    const x: i32 = @intCast(x64);
    const y: i32 = @intCast(y64);
    const r: i32 = switch (id) {
        .bit_and => x & y,
        .bit_or => x | y,
        .bit_xor => x ^ y,
        else => @bitCast(@as(u32, @bitCast(x)) >> @intCast(@as(u32, @bitCast(y)) & 31)),
    };
    assert(id != .shift_r or y & 31 != 0 or r == x);
    return p.mk_int(r);
}

/// `Not` as `tlc2.overrides.Bitwise` computes it: the bits of `x` below its highest set bit are
/// flipped (`~x & (Integer.MAX_VALUE >> (numberOfLeadingZeros(x) - 1))`).
fn bit_not(p: *ValuePool, a: ValueId) Error!ValueId {
    assert(p.consistent());
    const x64 = try int_arg(p, a, "Not", 0);
    if (x64 < value.tlc_int_min or x64 > value.tlc_int_max) {
        return p.fail("Overflow when computing Not.", .{});
    }
    const x: i32 = @intCast(x64);
    const nlz: i32 = @clz(@as(u32, @bitCast(x)));
    const shift: u5 = @intCast((nlz - 1) & 31);
    const mask: i32 = @as(i32, std.math.maxInt(i32)) >> shift;
    const r = ~x & mask;
    assert(r >= 0);
    return p.mk_int(r);
}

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
        self.results.deinit(gpa);
        self.picked.deinit(gpa);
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
    assert(v != none and bag != none);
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

// ==================================================================== tests

const testing = std.testing;

test {
    _ = community;
}

const T = struct {
    strings: intern.StringPool,
    pool: ValuePool,
    ctx: Ctx,

    fn init(self: *T) !void {
        try self.strings.init_in_place(testing.allocator);
        try self.pool.init_in_place(testing.allocator, &self.strings);
        self.ctx = Ctx.init(testing.allocator, &self.pool);
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
    }

    fn deinit(self: *T) void {
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
        self.ctx.deinit();
        self.pool.deinit();
        self.strings.deinit(testing.allocator);
    }

    fn int(self: *T, x: i64) !ValueId {
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
        return self.pool.mk_int(x);
    }

    fn seq(self: *T, xs: []const i64) !ValueId {
        var buf: [16]ValueId = undefined;
        assert(self.pool.consistent());
        assert(xs.len <= buf.len);
        for (xs, 0..) |x, k| buf[k] = try self.pool.mk_int(x);
        return self.pool.mk_tuple(buf[0..xs.len]);
    }

    fn set(self: *T, xs: []const i64) !ValueId {
        var buf: [16]ValueId = undefined;
        assert(self.pool.consistent());
        assert(xs.len <= buf.len);
        for (xs, 0..) |x, k| buf[k] = try self.pool.mk_int(x);
        return self.pool.mk_set(buf[0..xs.len]);
    }

    fn callb(self: *T, name: []const u8, args: []const ValueId) !ValueId {
        assert(name.len <= std.math.maxInt(u32));
        assert(args.len <= std.math.maxInt(u32));
        const info = find(name) orelse return error.TestUnexpectedResult;
        return call(&self.ctx, info.id, args);
    }

    fn expect(self: *T, v: ValueId, want: []const u8) !void {
        assert(v != none);
        assert(want.len <= std.math.maxInt(u32));
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(testing.allocator);
        try self.pool.format_value(v, &out);
        try testing.expectEqualStrings(want, out.items);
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
            switch (try ho_step(&self.ctx, &st, args, last_v)) {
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
    return t.pool.mk_bool(@mod(t.pool.int_of(c.argv[0]), 2) == 0);
}

fn op_plus(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return arith(&t.pool, .plus, c.argv[0], c.argv[1]);
}

fn op_minus(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return arith(&t.pool, .minus, c.argv[0], c.argv[1]);
}

fn op_greater(t: *T, c: HoCall) anyerror!ValueId {
    assert(c.argc >= 1);
    assert(c.argc <= 2);
    return arith(&t.pool, .gt, c.argv[0], c.argv[1]);
}

test "Naturals and Integers: floor division, Euclidean modulus, 32-bit overflow" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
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
    try testing.expectEqual(@as(i64, 3), t.pool.int_of(try t.callb("Len", &.{s})));
    try t.expect(try t.callb("Append", &.{ s, try t.int(4) }), "<<1, 2, 3, 4>>");
    try testing.expectEqual(@as(i64, 1), t.pool.int_of(try t.callb("Head", &.{s})));
    try t.expect(try t.callb("Tail", &.{s}), "<<2, 3>>");
    try t.expect(try t.callb("SubSeq", &.{ s, try t.int(2), try t.int(3) }), "<<2, 3>>");
    try t.expect(try t.callb("SubSeq", &.{ s, try t.int(3), try t.int(2) }), "<<>>");
    try testing.expectError(
        error.EvalFailed,
        t.callb("SubSeq", &.{ s, try t.int(0), try t.int(2) }),
    );
    try t.expect(try seq_concat(&t.pool, s, try t.seq(&.{9})), "<<1, 2, 3, 9>>");
    try testing.expectError(error.EvalFailed, t.callb("Head", &.{t.pool.empty_tuple}));
    const ab = try seq_concat(&t.pool, try t.pool.mk_str_text("ab"), try t.pool.mk_str_text("cd"));
    try t.expect(ab, "\"abcd\"");
    try testing.expectEqual(@as(i64, 4), t.pool.int_of(try t.callb("Len", &.{ab})));
    const nat = try t.callb("Nat", &.{});
    try testing.expect(try t.pool.contains(try t.callb("Seq", &.{nat}), s));
}

test "FiniteSets, TLC, Bags, FiniteSetsExt, SequencesExt, Functions, Bitwise" {
    var t: T = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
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
    try testing.expectEqualStrings("<<1, 2, 3>>  5\n", t.ctx.print_log.items);
    try testing.expectError(error.EvalFailed, t.callb("Assert", &.{ p.mk_bool(false), q }));
    try testing.expect(t.ctx.assert_failed);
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
    const p = &t.pool;
    const cdot = try p.mk_str_text("-Dtlc2.tool.impl.Tool.cdot");
    try testing.expectEqual(try p.mk_str_text("true"), try t.callb("TLCGet", &.{cdot}));
    const other_d = try p.mk_str_text("-Dtlc2.tool.impl.Tool.unknown");
    try testing.expectEqual(other_d, try t.callb("TLCGet", &.{other_d}));
    try testing.expectError(error.EvalFailed, t.callb("TLCGet", &.{try p.mk_str_text("D")}));
    t.ctx.config.deadlock = false;
    t.ctx.config.seed = -7;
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
    const p = &t.pool;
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
    const p = &t.pool;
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
    const p = &t.pool;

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
    const p = &t.pool;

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
