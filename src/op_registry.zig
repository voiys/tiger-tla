//! Declarative single source of truth for standard, CommunityModules, and Apalache operators.
//!
//! Eliminates drift across `stdlib_table.zig`, `community.zig`, `eval_levels.zig`,
//! `apalache_ops.zig`, `general_ir_match.zig`, `stdlib_modules.zig`, and `core_opt_pins.zig`.
//! Zero runtime recursion and comptime-verified coverage of every `stdlib_table.Fn`.

const std = @import("std");
const assert = std.debug.assert;
const stdlib_table = @import("stdlib_table.zig");

pub const Fn = stdlib_table.Fn;
pub const Kind = stdlib_table.Kind;

pub const Flags = packed struct(u8) {
    pure: bool,
    const_cacheable: bool,
    total: bool,
    parallel_safe: bool,
    vm_lowerable: bool,
    unsupported: bool = false,
    _pad: u2 = 0,
};

pub const Impl = union(enum) {
    builtin: stdlib_table.Fn,
    tla_macro,
};

pub const OpSpec = struct {
    module: []const u8,
    name: []const u8,
    arity: u8,
    op_mask: u8 = 0,
    kind: stdlib_table.Kind,
    impl: Impl,
    flags: Flags,
    /// Legacy `stdlib_table.Fn` handle retained for `.tla_macro` ops implemented in Zig.
    fn_id: ?stdlib_table.Fn = null,
};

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

/// Pure value/constant operator: cacheable, parallel-safe, VM-lowerable (when first-order).
fn fl_pure(kind: Kind, op_mask: u8, total: bool) Flags {
    const vm = kind == .pure and op_mask == 0;
    return .{
        .pure = true,
        .const_cacheable = true,
        .total = total,
        .parallel_safe = true,
        .vm_lowerable = vm,
    };
}

/// Pure operator that stays out of the general IR VM (e.g. host/formatter-only or special).
fn fl_pure_no_vm(total: bool) Flags {
    return .{
        .pure = true,
        .const_cacheable = true,
        .total = total,
        .parallel_safe = true,
        .vm_lowerable = false,
    };
}

/// Pure operator touching checker metadata or interactive state: unsafe for parallel workers.
fn fl_pure_serial() Flags {
    return .{
        .pure = true,
        .const_cacheable = true,
        .total = false,
        .parallel_safe = false,
        .vm_lowerable = false,
    };
}

/// Impure operator that TLC still constant-caches (Print/PrintT/JavaTime/Random*/Assert*).
fn fl_impure_cached(parallel_safe: bool) Flags {
    return .{
        .pure = false,
        .const_cacheable = true,
        .total = false,
        .parallel_safe = parallel_safe,
        .vm_lowerable = false,
    };
}

/// Impure operator reading/writing mutable registers, env, files, or processes.
fn fl_impure_state() Flags {
    return .{
        .pure = false,
        .const_cacheable = false,
        .total = false,
        .parallel_safe = false,
        .vm_lowerable = false,
    };
}

/// Operator explicitly unsupported by the evaluator (always fails with diagnostic).
fn fl_unsupported() Flags {
    return .{
        .pure = false,
        .const_cacheable = false,
        .total = false,
        .parallel_safe = false,
        .vm_lowerable = false,
        .unsupported = true,
    };
}

fn b(mod: []const u8, name: []const u8, id: Fn, flags: Flags) OpSpec {
    @setEvalBranchQuota(1_000_000);
    const info = stdlib_table.table[stdlib_table.index_of(id)].info;
    return .{
        .module = mod,
        .name = name,
        .arity = info.arity,
        .op_mask = info.ops,
        .kind = info.kind,
        .impl = .{ .builtin = id },
        .flags = flags,
    };
}

fn bp(mod: []const u8, name: []const u8, id: Fn) OpSpec {
    @setEvalBranchQuota(1_000_000);
    const info = stdlib_table.table[stdlib_table.index_of(id)].info;
    return b(mod, name, id, fl_pure(info.kind, info.ops, true));
}

fn macro_op(mod: []const u8, name: []const u8, id: Fn, total: bool) OpSpec {
    @setEvalBranchQuota(1_000_000);
    const info = stdlib_table.table[stdlib_table.index_of(id)].info;
    return .{
        .module = mod,
        .name = name,
        .arity = info.arity,
        .op_mask = info.ops,
        .kind = info.kind,
        .impl = .tla_macro,
        .flags = fl_pure(info.kind, info.ops, total),
        .fn_id = id,
    };
}

fn b_id(mod: []const u8, id: Fn, flags: Flags) OpSpec {
    @setEvalBranchQuota(1_000_000);
    return b(mod, stdlib_table.table[stdlib_table.index_of(id)].name, id, flags);
}

fn partial_group(comptime mod: []const u8, comptime ids: []const Fn) [ids.len]OpSpec {
    @setEvalBranchQuota(1_000_000);
    var out: [ids.len]OpSpec = undefined;
    for (ids, 0..) |id, i| {
        const entry = stdlib_table.table[stdlib_table.index_of(id)];
        out[i] = b(mod, entry.name, id, fl_pure(entry.info.kind, entry.info.ops, false));
    }
    return out;
}

const builtin_specs = [_]OpSpec{
    bp("", "BOOLEAN", .boolean_set),
    bp("", "STRING", .string_set),
} ++ partial_group("", &.{ .cup, .cap, .set_minus });

const naturals_specs = [_]OpSpec{bp("Naturals", "Nat", .nat)} ++ partial_group("Naturals", &.{
    .plus, .minus, .times, .lt, .le, .gt, .ge, .div_floor, .mod_op, .pow_op, .dot_dot,
});

const sequences_specs = partial_group("Sequences", &.{
    .seq, .len, .append, .head, .tail, .sub_seq, .select_seq, .concat,
});

const bags_specs = [_]OpSpec{
    bp("Bags", "EmptyBag", .empty_bag),
    bp("Bags", "IsABag", .is_a_bag),
} ++ partial_group("Bags", &.{
    .bag_to_set, .set_to_bag,  .bag_in,  .bag_plus,   .bag_minus,
    .bag_union,  .sq_subseteq, .sub_bag, .bag_of_all, .bag_cardinality,
    .copies_in,
});

const finitesets_ext_specs = partial_group("FiniteSetsExt", &.{
    .fold_set, .quantify, .sum_set, .product_set, .max, .min, .k_subset,
});

const functions_specs = partial_group("Functions", &.{
    .range,           .is_injective,    .anti_function, .restrict,
    .restrict_domain, .restrict_values, .fold_function, .fold_function_on_set,
});

const sequences_ext_specs = partial_group("SequencesExt", &.{
    .fold_seq,      .fold_left,          .fold_right,          .to_set,
    .reverse,       .cons,               .front,               .last,
    .is_prefix,     .is_suffix,          .contains,            .set_to_seq,
    .remove_first,  .insert_at,          .remove_at,           .replace_at,
    .select_in_seq, .select_last_in_seq, .set_to_sort_seq,     .longest_common_prefix,
    .bounded_seq,   .seq_of,             .replace_all_subseqs,
});

const bitwise_specs = partial_group("Bitwise", &.{
    .bit_and, .bit_or, .bit_xor, .bit_not, .shift_r,
});

const graphs_specs = partial_group("Graphs", &.{
    .graph_simple_path, .graph_are_connected_in, .graph_is_strongly_connected,
}) ++ partial_group("UndirectedGraphs", &.{
    .ugraph_simple_path, .ugraph_are_connected_in, .ugraph_connected_components,
});

const dyadic_specs = partial_group("DyadicRationals", &.{
    .dyadic_reduce, .dyadic_add, .dyadic_half, .dyadic_is_dyadic,
});

pub const specs = builtin_specs ++ naturals_specs ++ [_]OpSpec{
    bp("Integers", "Int", .int_set),
    b_id("Integers", .uminus, fl_pure(.pure, 0, false)),
    bp("Reals", "Real", .real_set),
    b_id("Reals", .div_real, fl_pure(.pure, 0, false)),
    b_id("Reals", .infinity, fl_pure(.constant, 0, false)),
} ++ sequences_specs ++ [_]OpSpec{
    b_id("FiniteSets", .is_finite_set, fl_pure(.pure, 0, false)),
    b_id("FiniteSets", .cardinality, fl_pure(.pure, 0, false)),
    b_id("TLC", .print, fl_impure_cached(false)),
    b_id("TLC", .print_t, fl_impure_cached(false)),
    b_id("TLC", .assert_op, fl_impure_cached(true)),
    b_id("TLC", .java_time, fl_impure_cached(false)),
    b_id("TLC", .tlc_get, fl_impure_state()),
    b_id("TLC", .tlc_set, fl_impure_state()),
    b_id("TLC", .permutations, fl_pure(.pure, 0, false)),
    b_id("TLC", .sort_seq, fl_pure(.higher_order, 0b10, false)),
    b_id("TLC", .random_element, fl_impure_cached(false)),
    bp("TLC", "Any", .any_set),
    bp("TLC", "ToString", .to_string),
    b_id("TLC", .tlc_eval, fl_pure(.pure, 0, false)),
    b_id("TLC", .colon_gt, fl_pure(.pure, 0, false)),
    b_id("TLC", .at_at, fl_pure(.pure, 0, false)),
} ++ bags_specs ++ [_]OpSpec{
    b_id("TLCExt", .assert_eq, fl_impure_cached(false)),
    b_id("TLCExt", .assert_error, fl_unsupported()),
    b_id("TLCExt", .tlc_get_or_default, fl_impure_state()),
    b_id("TLCExt", .tlc_get_and_set, fl_unsupported()),
    b_id("TLCExt", .tlc_trace, fl_unsupported()),
    b_id("TLCExt", .counter_example, fl_pure_serial()),
    b_id("TLCExt", .to_trace, fl_pure_serial()),
    b_id("TLCExt", .tlc_model_value, fl_pure_no_vm(false)),
    b_id("TLCExt", .tlc_defer, fl_pure_no_vm(true)),
    bp("TLCExt", "TLCNoOp", .tlc_noop),
    b_id("TLCExt", .pick_successor, fl_pure_serial()),
    b_id("TLCExt", .tlc_cache, fl_pure_serial()),
    b_id("TLCExt", .tlc_fp, fl_pure(.pure, 0, false)),
    b_id("TLCExt", .tlc_eval_definition, fl_unsupported()),
    b_id("Randomization", .random_subset, fl_impure_cached(false)),
    b_id("Randomization", .random_set_of_subsets, fl_impure_cached(false)),
    b_id("Randomization", .test_random_set_of_subsets, fl_impure_cached(false)),
    b_id("Json", .to_json, fl_pure(.pure, 0, false)),
    b_id("Json", .to_json_array, fl_pure(.pure, 0, false)),
    b_id("Json", .to_json_object, fl_pure(.pure, 0, false)),
    b_id("Json", .json_serialize, fl_impure_state()),
    b_id("Json", .json_deserialize, fl_impure_state()),
    b_id("Json", .nd_json_serialize, fl_impure_state()),
    b_id("Json", .nd_json_deserialize, fl_impure_state()),
} ++ finitesets_ext_specs ++ [_]OpSpec{
    b_id("Folds", .map_then_fold_set, fl_pure(.higher_order, 0b01101, false)),
} ++ functions_specs ++ sequences_ext_specs ++ [_]OpSpec{
    b_id("BagsExt", .bag_add, fl_pure(.pure, 0, false)),
    b_id("BagsExt", .bag_remove, fl_pure(.pure, 0, false)),
    b_id("BagsExt", .bag_remove_all, fl_pure(.pure, 0, false)),
    b_id("BagsExt", .fold_bag, fl_pure(.higher_order, 0b001, false)),
    b_id("VectorClocks", .causal_order, fl_pure(.higher_order, 0b1110, false)),
    b_id("VectorClocks", .is_causal_order, fl_pure(.higher_order, 0b10, false)),
    b_id("GraphViz", .dot_di_graph, fl_pure(.higher_order, 0b110, false)),
    b_id("Combinatorics", .choose_binom, fl_pure(.pure, 0, false)),
    b_id("_Possible", .possible_counts, fl_impure_state()),
} ++ bitwise_specs ++ [_]OpSpec{
    b_id("CBOR", .to_cbor, fl_pure(.pure, 0, false)),
    b_id("CBOR", .from_cbor, fl_pure(.pure, 0, false)),
    b_id("CBOR", .cbor_serialize, fl_impure_state()),
    b_id("CBOR", .cbor_deserialize, fl_impure_state()),
    b_id("IOUtils", .io_env, fl_impure_cached(false)),
    b_id("IOUtils", .io_exec, fl_impure_state()),
    b_id("IOUtils", .io_env_exec, fl_impure_state()),
    b_id("IOUtils", .io_exec_template, fl_impure_state()),
    b_id("IOUtils", .io_env_exec_template, fl_impure_state()),
    b_id("IOUtils", .atoi, fl_pure(.pure, 0, false)),
    b_id("IOUtils", .serialize_txt, fl_impure_state()),
    b_id("IOUtils", .deserialize_txt, fl_impure_state()),
    b_id("IOUtils", .io_serialize, fl_impure_state()),
    b_id("IOUtils", .io_deserialize, fl_impure_state()),
    b_id("CSV", .csv_write, fl_impure_state()),
    b_id("CSV", .csv_write_record, fl_impure_state()),
    b_id("CSV", .csv_read, fl_impure_state()),
    b_id("CSV", .csv_records, fl_impure_state()),
    b_id("SVG", .svg_elem_to_string, fl_pure(.pure, 0, false)),
    b_id("SVG", .node_of_ring_network, fl_pure(.pure, 0, false)),
    b_id("SVG", .nodes_of_directed_multi_graph, fl_unsupported()),
    b_id("SVG", .point_on_line, fl_pure(.pure, 0, false)),
} ++ graphs_specs ++ [_]OpSpec{
    b_id("Statistics", .chi_square, fl_pure(.pure, 0, false)),
} ++ dyadic_specs ++ [_]OpSpec{
    // Apalache, Variants, Option: 11 native builtins vs 9 .tla_macro ops
    b_id("Apalache", .apa_mk_seq, fl_pure(.higher_order, 0b10, false)),
    b_id("Apalache", .apa_set_as_fun, fl_pure(.pure, 0, false)),
    bp("Apalache", "Skolem", .apa_skolem),
    bp("Apalache", "Expand", .apa_expand),
    bp("Apalache", "ConstCardinality", .apa_const_cardinality),
    b_id("Apalache", .apa_guess, fl_pure(.pure, 0, false)),
    bp("Option", "Some", .option_some),
    bp("Option", "None", .option_none),
    b_id("Option", .option_is_some, fl_pure(.pure, 0, false)),
    b_id("Option", .option_is_none, fl_pure(.pure, 0, false)),
    b_id("Option", .option_map, fl_pure(.higher_order, 0b01, false)),
    macro_op("Apalache", "FunAsSeq", .apa_fun_as_seq, false),
    macro_op("Apalache", "Repeat", .apa_repeat, false),
    macro_op("Apalache", "Gen", .apa_gen, false),
    macro_op("Variants", "Variant", .variant_mk, false),
    macro_op("Variants", "VariantTag", .variant_tag, false),
    macro_op("Variants", "VariantGetUnsafe", .variant_get_unsafe, false),
    macro_op("Variants", "VariantGetOrElse", .variant_get_or_else, false),
    macro_op("Variants", "VariantFilter", .variant_filter, false),
    macro_op("Option", "OptionGetOrElse", .option_get_or_else, false),
};

const fn_count = std.enums.values(Fn).len;

pub fn effective_fn(spec: OpSpec) ?Fn {
    return switch (spec.impl) {
        .builtin => |id| id,
        .tla_macro => spec.fn_id,
    };
}

const fn_to_idx: [fn_count]u16 = blk: {
    @setEvalBranchQuota(specs.len * specs.len * 64);
    var out: [fn_count]u16 = @splat(std.math.maxInt(u16));
    for (specs, 0..) |s, idx| {
        const fid = effective_fn(s) orelse continue;
        const slot = @backingInt(fid);
        assert(out[slot] == std.math.maxInt(u16));
        out[slot] = @intCast(idx);
    }
    for (out) |idx| assert(idx < specs.len);
    break :blk out;
};

comptime {
    @setEvalBranchQuota(specs.len * specs.len * 64);
    assert(specs.len == fn_count);
    for (specs, 0..) |a, i| {
        assert(a.name.len > 0);
        assert(a.arity <= 5);
        for (specs[i + 1 ..]) |c| {
            const dup = std.mem.eql(u8, a.module, c.module) and std.mem.eql(u8, a.name, c.name);
            assert(!dup);
        }
    }
    var apa_builtins: usize = 0;
    var apa_macros: usize = 0;
    for (specs) |s| {
        const in_apa = std.mem.eql(u8, s.module, "Apalache") or
            std.mem.eql(u8, s.module, "Variants") or
            std.mem.eql(u8, s.module, "Option");
        if (!in_apa) continue;
        switch (s.impl) {
            .builtin => apa_builtins += 1,
            .tla_macro => apa_macros += 1,
        }
    }
    assert(apa_builtins == 11);
    assert(apa_macros == 9);
}

pub fn spec_of(id: Fn) OpSpec {
    const slot = @backingInt(id);
    assert(slot < fn_count);
    const idx = fn_to_idx[slot];
    assert(idx < specs.len);
    return specs[idx];
}

pub fn find(module: []const u8, name: []const u8) ?OpSpec {
    assert(name.len > 0);
    assert(specs.len > 0);
    for (specs) |s| {
        if (std.mem.eql(u8, s.module, module) and std.mem.eql(u8, s.name, name)) return s;
    }
    return null;
}

pub fn std_mask_of_module(module: []const u8) u32 {
    assert(module.len <= std.math.maxInt(u32));
    assert(specs.len > 0);
    if (module.len == 0) return 0;
    if (std.mem.eql(u8, module, "Naturals")) return std_mask_naturals;
    if (std.mem.eql(u8, module, "Integers")) return std_mask_integers;
    if (std.mem.eql(u8, module, "Reals")) return std_mask_reals;
    if (std.mem.eql(u8, module, "Sequences")) return std_mask_sequences;
    if (std.mem.eql(u8, module, "FiniteSets")) return std_mask_finitesets;
    if (std.mem.eql(u8, module, "TLC")) return std_mask_tlc;
    if (std.mem.eql(u8, module, "Bags")) return std_mask_bags;
    if (std.mem.eql(u8, module, "TLCExt")) return std_mask_tlcext;
    if (std.mem.eql(u8, module, "Randomization")) return std_mask_randomization;
    if (std.mem.eql(u8, module, "Json")) return std_mask_json;
    return std_mask_community_only;
}

pub fn std_mask_of_fn(id: Fn) u32 {
    const s = spec_of(id);
    assert(s.name.len > 0);
    return std_mask_of_module(s.module);
}

/// Whether `spec` is replaced natively by `community.zig` overrides (excludes `.tla_macro`).
pub fn is_community_override(spec: OpSpec) bool {
    assert(spec.name.len > 0);
    if (spec.impl != .builtin) return false;
    const mask = std_mask_of_module(spec.module);
    const is_override = mask == std_mask_community_only or mask == std_mask_json;
    assert(!is_override or spec.module.len > 0);
    return is_override;
}

pub fn is_community_module(module: []const u8) bool {
    assert(module.len <= std.math.maxInt(u32));
    assert(specs.len > 0);
    for (specs) |s| {
        if (is_community_override(s) and std.mem.eql(u8, s.module, module)) return true;
    }
    return false;
}

pub fn native_override(module: []const u8, name: []const u8) ?Fn {
    assert(name.len > 0);
    assert(specs.len > 0);
    for (specs) |s| {
        if (!is_community_override(s)) continue;
        if (std.mem.eql(u8, s.module, module) and std.mem.eql(u8, s.name, name)) {
            return s.impl.builtin;
        }
    }
    return null;
}

/// True when `id` must not be constant-cached across states (stateful, IO, or unsupported).
pub fn is_const_impure(id: Fn) bool {
    const s = spec_of(id);
    assert(s.kind == .impure or s.flags.unsupported or s.flags.const_cacheable);
    return !s.flags.const_cacheable;
}

pub fn is_apalache_family(module: []const u8) bool {
    assert(module.len <= std.math.maxInt(u32));
    assert(specs.len > 0);
    return std.mem.eql(u8, module, "Apalache") or
        std.mem.eql(u8, module, "Variants") or
        std.mem.eql(u8, module, "Option");
}

pub fn is_apalache_pure(id: Fn) bool {
    const s = spec_of(id);
    assert(s.name.len > 0);
    return is_apalache_family(s.module) and s.kind != .higher_order;
}

pub fn is_apalache_ho(id: Fn) bool {
    const s = spec_of(id);
    assert(s.name.len > 0);
    return is_apalache_family(s.module) and s.kind == .higher_order;
}

pub fn is_vm_pure(id: Fn) bool {
    const s = spec_of(id);
    assert(s.arity <= 5);
    return s.flags.vm_lowerable;
}

pub fn is_parallel_unsafe(id: Fn) bool {
    const s = spec_of(id);
    assert(s.arity <= 5);
    return !s.flags.parallel_safe;
}

// ==================================================================== tests

const testing = std.testing;

test "op_registry: drift fixes for io_env, unsupported ops, assert_op, and Apalache split" {
    const io_env = spec_of(.io_env);
    try testing.expectEqual(Kind.impure, io_env.kind);
    try testing.expect(!io_env.flags.pure);
    try testing.expect(io_env.flags.const_cacheable);
    try testing.expect(!io_env.flags.parallel_safe);
    try testing.expect(!io_env.flags.vm_lowerable);
    try testing.expect(!is_const_impure(.io_env));
    try testing.expect(is_parallel_unsafe(.io_env));

    for ([_]Fn{ .tlc_get_and_set, .tlc_trace, .assert_error }) |uid| {
        const s = spec_of(uid);
        try testing.expect(s.flags.unsupported);
        try testing.expect(!s.flags.pure);
        try testing.expect(!s.flags.const_cacheable);
        try testing.expect(!s.flags.parallel_safe);
        try testing.expect(!s.flags.vm_lowerable);
    }

    const assert_s = spec_of(.assert_op);
    try testing.expect(!assert_s.flags.pure);
    try testing.expect(assert_s.flags.const_cacheable);
    try testing.expect(assert_s.flags.parallel_safe);
    try testing.expect(!is_parallel_unsafe(.assert_op));
    try testing.expect(!is_const_impure(.assert_op));

    try testing.expect(is_apalache_ho(.apa_mk_seq));
    try testing.expect(is_apalache_ho(.apa_repeat));
    try testing.expect(is_apalache_ho(.option_map));
    try testing.expect(is_apalache_pure(.apa_set_as_fun));
    try testing.expect(is_apalache_pure(.variant_mk));
    try testing.expect(is_apalache_pure(.option_get_or_else));

    try testing.expect(native_override("Apalache", "MkSeq") == .apa_mk_seq);
    try testing.expect(native_override("Apalache", "FunAsSeq") == null);
    try testing.expect(native_override("Variants", "Variant") == null);
    try testing.expect(native_override("Option", "OptionGetOrElse") == null);
    try testing.expect(!is_community_module("Variants"));
    try testing.expect(is_community_module("Apalache"));
    try testing.expect(is_community_module("Option"));
}

test "op_registry: every stdlib_table entry agrees with spec arity, op_mask, and kind" {
    for (stdlib_table.table) |entry| {
        const s = spec_of(entry.info.id);
        try testing.expectEqual(entry.info.arity, s.arity);
        try testing.expectEqual(entry.info.ops, s.op_mask);
        try testing.expectEqual(entry.info.kind, s.kind);
        try testing.expectEqual(entry.info.kind == .pure and entry.info.ops == 0 and
            !s.flags.unsupported and s.flags.parallel_safe and
            entry.info.id != .tlc_defer and entry.info.id != .tlc_model_value, is_vm_pure(
            entry.info.id,
        ));
    }
    try testing.expectEqual(@as(u32, 0), std_mask_of_fn(.boolean_set));
    try testing.expectEqual(std_mask_naturals, std_mask_of_fn(.plus));
    try testing.expectEqual(std_mask_integers, std_mask_of_fn(.int_set));
    try testing.expectEqual(std_mask_reals, std_mask_of_fn(.div_real));
    try testing.expectEqual(std_mask_sequences, std_mask_of_fn(.len));
    try testing.expectEqual(std_mask_finitesets, std_mask_of_fn(.cardinality));
    try testing.expectEqual(std_mask_tlc, std_mask_of_fn(.assert_op));
    try testing.expectEqual(std_mask_bags, std_mask_of_fn(.bag_union));
    try testing.expectEqual(std_mask_tlcext, std_mask_of_fn(.tlc_get_or_default));
    try testing.expectEqual(std_mask_randomization, std_mask_of_fn(.random_subset));
    try testing.expectEqual(std_mask_json, std_mask_of_fn(.to_json));
    try testing.expectEqual(std_mask_community_only, std_mask_of_fn(.apa_mk_seq));
}
