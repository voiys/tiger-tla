//! Standard module, CommunityModules & Apalache (52 bundled), keyword, and operator catalog for LSP
//! hover, completion, signatureHelp, and arity diagnostics.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const bundled = @import("bundled.zig");
const intern = @import("intern.zig");
const parser = @import("parser.zig");
const stdlib = @import("stdlib.zig");

pub const ExportedOp = struct {
    name: []const u8,
    module: []const u8,
    arity: u8,
    params: []const []const u8,
    signature: []const u8,
    doc: []const u8,
};

pub const StaticOp = struct {
    name: []const u8,
    module: []const u8,
    arity: u8,
    sig: []const u8,
    doc: []const u8,
};

pub const BackslashOp = struct {
    label: []const u8,
    detail: []const u8,
    doc: []const u8,
};

pub const KeywordDoc = struct {
    name: []const u8,
    doc: []const u8,
};

fn sop(
    name: []const u8,
    module: []const u8,
    arity: u8,
    sig: []const u8,
    doc: []const u8,
) StaticOp {
    assert(name.len > 0);
    assert(arity <= 5);
    return .{ .name = name, .module = module, .arity = arity, .sig = sig, .doc = doc };
}

pub const std_op_docs = [_]StaticOp{
    sop("Nat", "Naturals", 0, "Nat", "Set of natural numbers `{0, 1, 2, ...}`."),
    sop("Int", "Integers", 0, "Int", "Set of integers `{..., -1, 0, 1, ...}`."),
    sop("Real", "Reals", 0, "Real", "Set of real numbers."),
    sop("Infinity", "Reals", 0, "Infinity", "Positive infinity constant."),
    sop("BOOLEAN", "Built-in", 0, "BOOLEAN", "Set `{TRUE, FALSE}`."),
    sop("STRING", "Built-in", 0, "STRING", "Infinite set of all strings."),
    sop("Seq", "Sequences", 1, "Seq(S)", "Set of all finite sequences of elements of `S`."),
    sop("Len", "Sequences", 1, "Len(s)", "Length of sequence `s`."),
    sop("Head", "Sequences", 1, "Head(s)", "First element `s[1]` of non-empty sequence `s`."),
    sop("Tail", "Sequences", 1, "Tail(s)", "Sequence `s` with its first element removed."),
    sop("Append", "Sequences", 2, "Append(s, e)", "Sequence `s` with `e` appended at the end."),
    sop("SubSeq", "Sequences", 3, "SubSeq(s, m, n)", "Subsequence `<<s[m], ..., s[n]>>`."),
    sop(
        "SelectSeq",
        "Sequences",
        2,
        "SelectSeq(s, Test(_))",
        "Subsequence keeping elements `e` where `Test(e)` holds.",
    ),
    sop("IsFiniteSet", "FiniteSets", 1, "IsFiniteSet(S)", "`TRUE` iff set `S` is finite."),
    sop("Cardinality", "FiniteSets", 1, "Cardinality(S)", "Number of elements in finite set `S`."),
    sop("Print", "TLC", 2, "Print(out, val)", "Prints `out` and evaluates to `val`."),
    sop("PrintT", "TLC", 1, "PrintT(out)", "Prints `out` and evaluates to `TRUE`."),
    sop("Assert", "TLC", 2, "Assert(val, out)", "Fails with `out` unless `val` is `TRUE`."),
    sop("JavaTime", "TLC", 0, "JavaTime", "Current time in seconds."),
    sop("TLCGet", "TLC", 1, "TLCGet(i)", "Reads TLC register `i`."),
    sop("TLCSet", "TLC", 2, "TLCSet(i, v)", "Sets TLC register `i` to `v` and returns `TRUE`."),
    sop("Permutations", "TLC", 1, "Permutations(S)", "Bijections `[S -> S]` (for `SYMMETRY`)."),
    sop("SortSeq", "TLC", 2, "SortSeq(s, Op(_, _))", "Sorts sequence `s` with comparator `Op`."),
    sop("RandomElement", "TLC", 1, "RandomElement(S)", "Pseudo-random element of set `S`."),
    sop("ToString", "TLC", 1, "ToString(v)", "String representation of value `v`."),
    sop("TLCEval", "TLC", 1, "TLCEval(v)", "Eagerly evaluates `v` to a concrete TLC value."),
    sop("Any", "TLC", 0, "Any", "Universal set placeholder for TLC."),
    sop("EmptyBag", "Bags", 0, "EmptyBag", "The empty bag (multiset)."),
    sop("IsABag", "Bags", 1, "IsABag(B)", "`TRUE` iff `B` maps elements to positive counts."),
    sop("BagToSet", "Bags", 1, "BagToSet(B)", "Set of distinct elements in bag `B`."),
    sop("SetToBag", "Bags", 1, "SetToBag(S)", "Bag with one copy of each element of `S`."),
    sop("BagIn", "Bags", 2, "BagIn(e, B)", "`TRUE` iff `e` occurs at least once in bag `B`."),
    sop("BagUnion", "Bags", 1, "BagUnion(S)", "Bag sum over a set of bags `S`."),
    sop("SubBag", "Bags", 1, "SubBag(B)", "Set of all subbags of bag `B`."),
    sop("BagOfAll", "Bags", 2, "BagOfAll(F(_), B)", "Applies `F` to every element of bag `B`."),
    sop("BagCardinality", "Bags", 1, "BagCardinality(B)", "Total multiplicity in bag `B`."),
    sop("CopiesIn", "Bags", 2, "CopiesIn(e, B)", "Count of `e` in bag `B` (0 if absent)."),
};

pub const backslash_ops = [_]BackslashOp{
    .{ .label = "\\in", .detail = "∈", .doc = "Set membership (`x \\in S`)." },
    .{ .label = "\\notin", .detail = "∉", .doc = "Set non-membership (`x \\notin S`)." },
    .{ .label = "\\cup", .detail = "∪", .doc = "Set union (`S \\cup T`)." },
    .{ .label = "\\cap", .detail = "∩", .doc = "Set intersection (`S \\cap T`)." },
    .{ .label = "\\subseteq", .detail = "⊆", .doc = "Subset or equal (`S \\subseteq T`)." },
    .{ .label = "\\A", .detail = "∀", .doc = "Universal quantifier (`\\A x \\in S : P(x)`)." },
    .{ .label = "\\E", .detail = "∃", .doc = "Existential quantifier (`\\E x \\in S : P(x)`)." },
    .{ .label = "\\X", .detail = "×", .doc = "Cartesian product (`S \\X T`)." },
    .{ .label = "\\o", .detail = "∘", .doc = "Sequence concatenation (`Sequences`)." },
    .{ .label = "\\div", .detail = "÷", .doc = "Integer floor division (`Naturals`)." },
    .{ .label = "\\union", .detail = "∪", .doc = "Alias for `\\cup` (set union)." },
    .{ .label = "\\intersect", .detail = "∩", .doc = "Alias for `\\cap` (set intersection)." },
    .{ .label = "\\forall", .detail = "∀", .doc = "Alias for `\\A`." },
    .{ .label = "\\exists", .detail = "∃", .doc = "Alias for `\\E`." },
    .{ .label = "\\land", .detail = "∧", .doc = "Alias for `/\\` (conjunction)." },
    .{ .label = "\\lor", .detail = "∨", .doc = "Alias for `\\/` (disjunction)." },
    .{ .label = "\\lnot", .detail = "¬", .doc = "Alias for `~` (negation)." },
    .{ .label = "\\leq", .detail = "≤", .doc = "Alias for `<=`." },
    .{ .label = "\\geq", .detail = "≥", .doc = "Alias for `>=`." },
    .{ .label = "\\neq", .detail = "≠", .doc = "Alias for `/=`." },
    .{ .label = "\\equiv", .detail = "≡", .doc = "Alias for `<=>`." },
    .{ .label = "\\oplus", .detail = "⊕", .doc = "Bag sum (`Bags`)." },
    .{ .label = "\\ominus", .detail = "⊖", .doc = "Bag difference (`Bags`)." },
    .{ .label = "\\sqsubseteq", .detail = "⊑", .doc = "Subbag relation (`Bags`)." },
};

pub const keyword_docs = [_]KeywordDoc{
    .{ .name = "UNCHANGED", .doc = "`UNCHANGED e` equals `e' = e` (holds variables constant)." },
    .{ .name = "ENABLED", .doc = "`ENABLED A` holds iff some next state satisfies action `A`." },
    .{ .name = "EXCEPT", .doc = "`[f EXCEPT ![a] = b]` copies `f` with `a` mapped to `b`." },
    .{ .name = "CHOOSE", .doc = "`CHOOSE x \\in S : P(x)` picks an element satisfying `P`." },
    .{ .name = "DOMAIN", .doc = "`DOMAIN f` is the domain of function, sequence, or record `f`." },
    .{ .name = "SUBSET", .doc = "`SUBSET S` is the powerset of `S`." },
    .{ .name = "UNION", .doc = "`UNION S` is the flattened union of all sets in `S`." },
    .{ .name = "EXTENDS", .doc = "Imports all non-`LOCAL` declarations from listed modules." },
    .{ .name = "INSTANCE", .doc = "Instantiates a module with optional `WITH` substitutions." },
    .{ .name = "VARIABLES", .doc = "Declares state variables tracked across transitions." },
    .{ .name = "VARIABLE", .doc = "Declares a state variable tracked across transitions." },
    .{ .name = "CONSTANTS", .doc = "Declares specification parameters assigned in `.cfg`." },
    .{ .name = "CONSTANT", .doc = "Declares a specification parameter assigned in `.cfg`." },
    .{ .name = "WF_", .doc = "`WF_v(A)` asserts weak fairness of action `A` over `v`." },
    .{ .name = "SF_", .doc = "`SF_v(A)` asserts strong fairness of action `A` over `v`." },
    .{ .name = "LET", .doc = "`LET defs IN expr` introduces local operator definitions." },
    .{ .name = "CASE", .doc = "`CASE p1 -> e1 [] ... [] OTHER -> en` guarded choice." },
    .{ .name = "LAMBDA", .doc = "`LAMBDA x, y : expr` anonymous higher-order operator." },
    .{ .name = "ASSUME", .doc = "Assumption checked on constant assignments before checking." },
    .{ .name = "RECURSIVE", .doc = "Forward-declares a recursive operator signature." },
};

pub const cfg_section_docs = [_]KeywordDoc{
    .{ .name = "INIT", .doc = "Initial-state predicate operator name." },
    .{ .name = "NEXT", .doc = "Next-state relation (action) operator name." },
    .{ .name = "SPECIFICATION", .doc = "Temporal specification formula (e.g., `Spec`)." },
    .{ .name = "INVARIANT", .doc = "State predicate checked on every reachable state." },
    .{ .name = "INVARIANTS", .doc = "List of state predicates checked on every reachable state." },
    .{ .name = "PROPERTY", .doc = "Temporal property checked over all behaviors." },
    .{ .name = "PROPERTIES", .doc = "List of temporal properties checked over all behaviors." },
    .{ .name = "CONSTANT", .doc = "Assigns a value (`C = val`) or override (`C <- Op`)." },
    .{ .name = "CONSTANTS", .doc = "List of constant assignments and operator overrides." },
    .{ .name = "CONSTRAINT", .doc = "State predicate restricting state-space exploration." },
    .{ .name = "ACTION_CONSTRAINT", .doc = "Action predicate restricting explored transitions." },
    .{ .name = "SYMMETRY", .doc = "Operator returning a permutation set for symmetry reduction." },
    .{ .name = "VIEW", .doc = "State projection function for state equivalence." },
    .{ .name = "ALIAS", .doc = "Record operator transforming counterexample trace states." },
    .{ .name = "CHECK_DEADLOCK", .doc = "`TRUE` or `FALSE` to toggle deadlock checking." },
    .{ .name = "POSTCONDITION", .doc = "Operator evaluated once after model checking finishes." },
};

pub fn find_keyword_doc(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(keyword_docs.len > 0);
    for (keyword_docs) |k| {
        if (std.mem.eql(u8, k.name, name)) return k.doc;
    }
    return null;
}

pub fn find_cfg_doc(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(cfg_section_docs.len > 0);
    for (cfg_section_docs) |k| {
        if (std.mem.eql(u8, k.name, name)) return k.doc;
    }
    return null;
}

pub fn find_std_op_doc(name: []const u8) ?StaticOp {
    assert(name.len > 0);
    assert(std_op_docs.len > 0);
    for (std_op_docs) |op| {
        if (std.mem.eql(u8, op.name, name)) return op;
    }
    return null;
}

pub fn module_exists(name: []const u8) bool {
    assert(name.len <= std.math.maxInt(u32));
    assert(bundled.names.len == 52);
    if (name.len == 0) return false;
    return stdlib.is_std_module(name) or bundled.get(name) != null;
}

/// Lazily caches parsed operator exports of bundled CommunityModules so repeated hover,
/// completion, and arity checks stay O(1) without bloating startup or WASM memory.
pub const ModuleCatalog = struct {
    arena: std.heap.ArenaAllocator,
    bundled_cache: std.StringHashMapUnmanaged([]const ExportedOp) = .empty,

    pub fn init(gpa: std.mem.Allocator) ModuleCatalog {
        assert(bundled.names.len == 52);
        assert(stdlib.std_modules.len == 10);
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(self: *ModuleCatalog) void {
        assert(self.bundled_cache.count() <= bundled.names.len);
        assert(bundled.names.len == 52);
        self.arena.deinit();
        self.bundled_cache = .empty;
    }

    /// Returns cached exported operators for bundled CommunityModule `mod_name`, or `&.{}`.
    pub fn bundled_exports(self: *ModuleCatalog, mod_name: []const u8) ![]const ExportedOp {
        assert(mod_name.len <= std.math.maxInt(u32));
        assert(self.bundled_cache.count() <= bundled.names.len);
        if (self.bundled_cache.get(mod_name)) |cached| return cached;
        const src = bundled.get(mod_name) orelse return &.{};
        const a = self.arena.allocator();
        const canonical = try a.dupe(u8, mod_name);
        const ops = try extract_bundled_ops(a, canonical, src);
        try self.bundled_cache.put(a, canonical, ops);
        return ops;
    }

    /// Looks up `op_name` in `std_modules` or bundled CommunityModules listed in `extends`.
    pub fn lookup_in_extends(
        self: *ModuleCatalog,
        extends: []const []const u8,
        op_name: []const u8,
    ) !?ExportedOp {
        assert(op_name.len > 0);
        assert(extends.len <= 1024);
        for (extends) |mod_name| {
            if (stdlib.is_std_module(mod_name)) {
                if (lookup_std_module_op(mod_name, op_name)) |found| return found;
            } else if (bundled.get(mod_name) != null) {
                const ops = try self.bundled_exports(mod_name);
                for (ops) |op| {
                    if (std.mem.eql(u8, op.name, op_name)) return op;
                }
            }
        }
        return null;
    }
};

pub fn lookup_std_module_op(mod_name: []const u8, op_name: []const u8) ?ExportedOp {
    assert(mod_name.len > 0);
    assert(op_name.len > 0);
    if (!stdlib.std_module_exports(mod_name, op_name)) return null;
    if (find_std_op_doc(op_name)) |doc| {
        return .{
            .name = doc.name,
            .module = mod_name,
            .arity = doc.arity,
            .params = &.{},
            .signature = doc.sig,
            .doc = doc.doc,
        };
    }
    if (stdlib.find(op_name)) |info| {
        return .{
            .name = op_name,
            .module = mod_name,
            .arity = info.arity,
            .params = &.{},
            .signature = op_name,
            .doc = "Standard library operator.",
        };
    }
    return null;
}

fn extract_bundled_ops(
    a: std.mem.Allocator,
    mod_name: []const u8,
    source: []const u8,
) ![]const ExportedOp {
    assert(mod_name.len > 0);
    assert(source.len > 0);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(a);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    var diag: parser.Diagnostic = .{};
    const root_id = parser.parse_module_diagnostic(a, &pool, &store, source, &diag) catch {
        return &.{};
    };
    const mod = store.modules.items[root_id];
    const def_ids = ast.AstStore.get_slice(ast.DefId, &store.def_ids, mod.defs);
    var out: std.ArrayList(ExportedOp) = .empty;
    for (def_ids) |did| {
        const d = store.defs.items[did];
        if (d.is_local or d.is_statement) continue;
        const name = try a.dupe(u8, pool.get(d.name));
        const pslice = ast.AstStore.get_slice(ast.Param, &store.params, d.params);
        const pnames = try a.alloc([]const u8, pslice.len);
        for (pslice, 0..) |p, idx| pnames[idx] = try a.dupe(u8, pool.get(p.name));
        const sig = try format_signature(a, name, pnames);
        try out.append(a, .{
            .name = name,
            .module = mod_name,
            .arity = @intCast(@min(pslice.len, 255)),
            .params = pnames,
            .signature = sig,
            .doc = "Exported from CommunityModules.",
        });
    }
    return out.toOwnedSlice(a);
}

pub fn format_signature(
    a: std.mem.Allocator,
    name: []const u8,
    params: []const []const u8,
) ![]const u8 {
    assert(name.len > 0);
    assert(params.len <= 255);
    if (params.len == 0) return a.dupe(u8, name);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.appendSlice(a, name);
    try buf.append(a, '(');
    for (params, 0..) |p, idx| {
        if (idx > 0) try buf.appendSlice(a, ", ");
        try buf.appendSlice(a, p);
    }
    try buf.append(a, ')');
    return buf.toOwnedSlice(a);
}

const testing = std.testing;

test "catalog resolves standard modules and bundled CommunityModules without leaks" {
    const gpa = testing.allocator;
    var cat = ModuleCatalog.init(gpa);
    defer cat.deinit();

    const fse = try cat.bundled_exports("FiniteSetsExt");
    try testing.expect(fse.len > 0);
    const fold = (try cat.lookup_in_extends(&.{"FiniteSetsExt"}, "FoldSet")).?;
    try testing.expectEqual(@as(u8, 3), fold.arity);
    try testing.expectEqualStrings("FiniteSetsExt", fold.module);

    const app = (try cat.lookup_in_extends(&.{"Sequences"}, "Append")).?;
    try testing.expectEqual(@as(u8, 2), app.arity);
    try testing.expect(module_exists("Naturals"));
    try testing.expect(module_exists("SVG"));
    try testing.expect(!module_exists("DefinitelyNotAModule"));
}
