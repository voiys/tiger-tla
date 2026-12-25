//! Builtin identifiers (`Fn`), the builtin table and the standard-module export tables.

const std = @import("std");
const assert = std.debug.assert;
const stdlib_bags = @import("stdlib_bags.zig");
const stdlib_ext = @import("stdlib_ext.zig");
const stdlib_json = @import("stdlib_json.zig");
const stdlib_seq = @import("stdlib_seq.zig");
const stdlib_sets = @import("stdlib_sets.zig");
const stdlib_tlc = @import("stdlib_tlc.zig");

const bag_cardinality = stdlib_bags.bag_cardinality;
const bag_union = stdlib_bags.bag_union;
const is_a_bag = stdlib_bags.is_a_bag;
const set_to_bag = stdlib_bags.set_to_bag;
const sq_subseteq = stdlib_bags.sq_subseteq;
const sub_bag = stdlib_bags.sub_bag;
const anti_function = stdlib_ext.anti_function;
const bit_not = stdlib_ext.bit_not;
const bounded_seq = stdlib_ext.bounded_seq;
const front = stdlib_ext.front;
const insert_at = stdlib_ext.insert_at;
const is_injective = stdlib_ext.is_injective;
const is_prefix = stdlib_ext.is_prefix;
const k_subset = stdlib_ext.k_subset;
const last = stdlib_ext.last;
const longest_common_prefix = stdlib_ext.longest_common_prefix;
const range = stdlib_ext.range;
const remove_at = stdlib_ext.remove_at;
const remove_first = stdlib_ext.remove_first;
const replace_all_subseqs = stdlib_ext.replace_all_subseqs;
const replace_at = stdlib_ext.replace_at;
const restrict = stdlib_ext.restrict;
const reverse = stdlib_ext.reverse;
const set_to_seq = stdlib_ext.set_to_seq;
const to_json = stdlib_json.to_json;
const append = stdlib_seq.append;
const cardinality = stdlib_seq.cardinality;
const head = stdlib_seq.head;
const is_finite_set = stdlib_seq.is_finite_set;
const len = stdlib_seq.len;
const permutations = stdlib_seq.permutations;
const sub_seq = stdlib_seq.sub_seq;
const tail = stdlib_seq.tail;
const tlc_eval = stdlib_seq.tlc_eval;
const to_string = stdlib_seq.to_string;
const at_at = stdlib_sets.at_at;
const colon_gt = stdlib_sets.colon_gt;
const div_floor = stdlib_sets.div_floor;
const div_real = stdlib_sets.div_real;
const random_element = stdlib_tlc.random_element;
const tlc_get = stdlib_tlc.tlc_get;
const tlc_set = stdlib_tlc.tlc_set;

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
    bag_add,
    bag_remove,
    bag_remove_all,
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
    e("BagAdd", .bag_add, 2, 0, .pure),
    e("BagRemove", .bag_remove, 2, 0, .pure),
    e("BagRemoveAll", .bag_remove_all, 2, 0, .pure),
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
    e("IOEnv", .io_env, 0, 0, .impure),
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
