//! Builtin-operator equivariance allowlists for `--auto-symmetry` (see `auto_symmetry.zig`).

const std = @import("std");
const assert = std.debug.assert;
const stdlib = @import("stdlib.zig");

/// Explicit allowlist of provably equivariant (model-value permutation-preserving) builtins.
/// Any builtin NOT listed here (`TLCGet`, `TLCSet`, `ToString`, `Permutations`, `SortSeq`,
/// `SetToSeq`, `FoldSet`, `RandomElement`, `TLCModelValue`, `TLCFP`, `IO*`, `Json*`, `CBOR*`,
/// `Print`, `JavaTime`, etc.) causes conservative fallback.
pub fn is_equivariant_builtin(id: stdlib.Fn) bool {
    assert(@backingInt(id) < std.enums.values(stdlib.Fn).len);
    const ok = switch (id) {
        .nat, .int_set, .real_set, .boolean_set, .string_set, .empty_bag, .infinity => true,
        .plus, .minus, .times, .lt, .le, .gt, .ge, .div_floor, .div_real => true,
        .mod_op, .pow_op, .dot_dot, .uminus => true,
        .bit_and, .bit_or, .bit_xor, .bit_not, .shift_r => true,
        .sum_set, .product_set, .max, .min, .atoi, .dyadic_reduce, .choose_binom => true,
        .cup, .cap, .set_minus, .is_finite_set, .cardinality, .k_subset => true,
        .colon_gt, .at_at, .range, .is_injective, .anti_function => true,
        .restrict, .restrict_domain, .restrict_values => true,
        .concat, .seq, .len, .append, .head, .tail, .sub_seq, .select_seq => true,
        .to_set, .reverse, .cons, .front, .last, .is_prefix, .is_suffix, .contains => true,
        .remove_first, .insert_at, .remove_at, .replace_at => true,
        .select_in_seq, .select_last_in_seq, .longest_common_prefix => true,
        .bounded_seq, .seq_of, .replace_all_subseqs => true,
        .fold_seq, .fold_left, .fold_right => true,
        .is_a_bag, .bag_to_set, .set_to_bag, .bag_in, .bag_plus, .bag_minus => true,
        .bag_union, .sq_subseteq, .sub_bag, .bag_of_all, .bag_cardinality, .copies_in => true,
        .assert_op, .assert_eq, .tlc_eval, .tlc_noop, .tlc_defer, .tlc_cache, .quantify => true,
        .graph_simple_path, .graph_are_connected_in, .graph_is_strongly_connected => true,
        .ugraph_simple_path, .ugraph_are_connected_in, .ugraph_connected_components => true,
        else => false,
    };
    assert(!ok or id != .tlc_get);
    return ok;
}

pub fn is_order_or_arith_builtin(id: stdlib.Fn) bool {
    assert(@backingInt(id) < std.enums.values(stdlib.Fn).len);
    const res = switch (id) {
        .lt, .le, .gt, .ge, .plus, .minus, .times, .div_floor, .div_real => true,
        .mod_op, .pow_op, .dot_dot, .uminus, .min, .max, .sum_set, .product_set => true,
        .bit_and, .bit_or, .bit_xor, .bit_not, .shift_r => true,
        else => false,
    };
    assert(!res or is_equivariant_builtin(id));
    return res;
}
