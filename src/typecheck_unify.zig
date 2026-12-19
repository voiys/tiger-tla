//! Snowcat unification: iterative row-polymorphic unification, mismatch diagnostics and
//! the builtin operator type schemes.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const SrcLoc = ast.SrcLoc;
const RangeSlice = ast.RangeSlice;

const typecheck = @import("typecheck.zig");
const typecheck_lexer = @import("typecheck_lexer.zig");
const typecheck_parser = @import("typecheck_parser.zig");
const typecheck_store = @import("typecheck_store.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;
const invalid_str = typecheck_store.invalid_str;
const DiagCode = typecheck.DiagCode;
const Diagnostic = typecheck.Diagnostic;
const TypeField = typecheck_store.TypeField;
const TypeNode = typecheck_store.TypeNode;
const TypeStore = typecheck_store.TypeStore;
const format_type = typecheck_store.format_type;
const AliasEntry = typecheck_parser.AliasEntry;
const parse_type_expr = typecheck_lexer.parse_type_expr;

// ============================================================ Iterative Unification

const UnifyPair = struct { a: TypeId, b: TypeId };

pub fn unify_types(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    a0: TypeId,
    b0: TypeId,
    loc: SrcLoc,
    context: []const u8,
) !void {
    assert(a0 < ts.nodes.items.len);
    assert(b0 < ts.nodes.items.len);
    assert(context.len > 0);
    var work: std.ArrayList(UnifyPair) = .empty;
    defer work.deinit(gpa);
    try work.append(gpa, .{ .a = a0, .b = b0 });

    var steps: u32 = 0;
    while (work.items.len > 0) : (steps += 1) {
        if (steps >= 16384) break;
        const pair = work.pop().?;
        const a = ts.find(pair.a);
        const b = ts.find(pair.b);
        if (a == b) continue;
        const na = ts.nodes.items[a];
        const nb = ts.nodes.items[b];
        if (na == .any or nb == .any) continue;
        if (na == .meta_var) {
            if (!try ts.occurs(gpa, a, b)) ts.uf.items[a] = b;
            continue;
        }
        if (nb == .meta_var) {
            if (!try ts.occurs(gpa, b, a)) ts.uf.items[b] = a;
            continue;
        }
        try unify_concrete(gpa, ts, strings, diags, a, b, loc, context, &work);
    }
}

fn unify_concrete(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    a: TypeId,
    b: TypeId,
    loc: SrcLoc,
    context: []const u8,
    work: *std.ArrayList(UnifyPair),
) !void {
    const na = ts.nodes.items[a];
    const nb = ts.nodes.items[b];
    assert(a != b);
    assert(na != .meta_var);
    assert(nb != .meta_var);
    switch (na) {
        .int => if (nb == .int) return,
        .bool_t => if (nb == .bool_t) return,
        .str => if (nb == .str) return,
        .real => if (nb == .real) return,
        .const_type => |sa| if (nb == .const_type and nb.const_type == sa) return,
        .type_var => |va| if (nb == .type_var and nb.type_var == va) return,
        .set => |ea| if (nb == .set) {
            try work.append(gpa, .{ .a = ea, .b = nb.set });
            return;
        },
        .seq => |ea| switch (nb) {
            .seq => |eb| {
                try work.append(gpa, .{ .a = ea, .b = eb });
                return;
            },
            .tuple => |rb| {
                for (ts.get_ids(rb)) |eb| try work.append(gpa, .{ .a = ea, .b = eb });
                return;
            },
            else => {},
        },
        .tuple, .fun, .oper, .record, .variant => {
            if (try unify_compound(gpa, ts, strings, diags, a, b, loc, context, work)) return;
        },
        else => {},
    }
    try report_mismatch(gpa, ts, strings, diags, a, b, loc, context);
}

fn unify_compound(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    a: TypeId,
    b: TypeId,
    loc: SrcLoc,
    context: []const u8,
    work: *std.ArrayList(UnifyPair),
) !bool {
    const na = ts.nodes.items[a];
    const nb = ts.nodes.items[b];
    assert(a != b);
    assert(a < ts.nodes.items.len);
    assert(b < ts.nodes.items.len);
    switch (na) {
        .tuple => |ra| switch (nb) {
            .seq => |eb| {
                for (ts.get_ids(ra)) |ea| try work.append(gpa, .{ .a = ea, .b = eb });
                return true;
            },
            .tuple => |rb| {
                const sa = ts.get_ids(ra);
                const sb = ts.get_ids(rb);
                if (sa.len != sb.len) {
                    try report_arity(gpa, diags, loc, context, sa.len, sb.len);
                    return true;
                }
                for (sa, sb) |ea, eb| try work.append(gpa, .{ .a = ea, .b = eb });
                return true;
            },
            else => return false,
        },
        .fun => |fa| if (nb == .fun) {
            try work.append(gpa, .{ .a = fa.dom, .b = nb.fun.dom });
            try work.append(gpa, .{ .a = fa.cod, .b = nb.fun.cod });
            return true;
        },
        .oper => |oa| if (nb == .oper) {
            const pa = ts.get_ids(oa.params);
            const pb = ts.get_ids(nb.oper.params);
            if (pa.len != pb.len) {
                try report_arity(gpa, diags, loc, context, pa.len, pb.len);
                return true;
            }
            for (pa, pb) |ea, eb| try work.append(gpa, .{ .a = ea, .b = eb });
            try work.append(gpa, .{ .a = oa.ret, .b = nb.oper.ret });
            return true;
        },
        .record, .variant => return unify_row_nodes(gpa, ts, strings, diags, na, nb, loc, work),
        else => {},
    }
    return false;
}

fn unify_row_nodes(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    na: TypeNode,
    nb: TypeNode,
    loc: SrcLoc,
    work: *std.ArrayList(UnifyPair),
) !bool {
    assert(na == .record or na == .variant);
    assert(ts.nodes.items.len < none_type);
    if (na == .record and nb == .record) {
        try unify_rows(gpa, ts, strings, diags, .{
            .fa = na.record.fields,
            .ta = na.record.row_tail,
            .fb = nb.record.fields,
            .tb = nb.record.row_tail,
            .is_variant = false,
        }, loc, work);
        return true;
    }
    if (na == .variant and nb == .variant) {
        try unify_rows(gpa, ts, strings, diags, .{
            .fa = na.variant.cases,
            .ta = na.variant.row_tail,
            .fb = nb.variant.cases,
            .tb = nb.variant.row_tail,
            .is_variant = true,
        }, loc, work);
        return true;
    }
    return false;
}

const RowSpec = struct {
    fa: RangeSlice,
    ta: TypeId,
    fb: RangeSlice,
    tb: TypeId,
    is_variant: bool,
};

fn unify_rows(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    spec: RowSpec,
    loc: SrcLoc,
    work: *std.ArrayList(UnifyPair),
) !void {
    const fa = ts.get_fields(spec.fa);
    const fb = ts.get_fields(spec.fb);
    assert(fa.len <= 1 << 16);
    assert(fb.len <= 1 << 16);
    var only_a: std.ArrayList(TypeField) = .empty;
    defer only_a.deinit(gpa);
    var only_b: std.ArrayList(TypeField) = .empty;
    defer only_b.deinit(gpa);

    for (fa) |f| {
        if (find_field(fb, f.name)) |bt| {
            try work.append(gpa, .{ .a = f.ty, .b = bt });
        } else {
            try only_a.append(gpa, f);
        }
    }
    for (fb) |f| {
        if (find_field(fa, f.name) == null) try only_b.append(gpa, f);
    }
    try bind_row_extras(gpa, ts, strings, diags, only_a.items, spec.tb, spec.is_variant, loc, work);
    try bind_row_extras(gpa, ts, strings, diags, only_b.items, spec.ta, spec.is_variant, loc, work);
    if (spec.ta != none_type and spec.tb != none_type and
        only_a.items.len == 0 and only_b.items.len == 0)
    {
        try work.append(gpa, .{ .a = spec.ta, .b = spec.tb });
    }
}

fn bind_row_extras(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    extras: []const TypeField,
    target_tail: TypeId,
    is_variant: bool,
    loc: SrcLoc,
    work: *std.ArrayList(UnifyPair),
) !void {
    assert(extras.len <= 1 << 16);
    if (extras.len == 0) return;
    if (target_tail == none_type) {
        const fname = strings.get(extras[0].name);
        if (is_variant) {
            try add_diag(
                gpa,
                diags,
                .variant_mismatch,
                loc_line(loc),
                loc_col(loc),
                "Variant tag '{s}' is not present in closed variant type.",
                .{fname},
            );
        } else {
            try add_diag(
                gpa,
                diags,
                .missing_field,
                loc_line(loc),
                loc_col(loc),
                "Record does not have field '{s}'.",
                .{fname},
            );
        }
        return;
    }
    const fresh_tail = try ts.fresh_meta(gpa);
    const fs = try ts.add_fields(gpa, extras);
    const ext_node: TypeNode = if (is_variant)
        .{ .variant = .{ .cases = fs, .row_tail = fresh_tail } }
    else
        .{ .record = .{ .fields = fs, .row_tail = fresh_tail } };
    const ext_id = try ts.add(gpa, ext_node);
    assert(ext_id < ts.nodes.items.len);
    try work.append(gpa, .{ .a = target_tail, .b = ext_id });
}

pub fn find_field(fs: []const TypeField, name: StrId) ?TypeId {
    assert(name != invalid_str);
    assert(fs.len <= 1 << 16);
    for (fs) |f| {
        if (f.name == name) return f.ty;
    }
    return null;
}

fn report_mismatch(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    a: TypeId,
    b: TypeId,
    loc: SrcLoc,
    context: []const u8,
) !void {
    assert(a < ts.nodes.items.len);
    assert(b < ts.nodes.items.len);
    const sa = try format_type(gpa, ts, strings, a);
    defer gpa.free(sa);
    const sb = try format_type(gpa, ts, strings, b);
    defer gpa.free(sb);
    try add_diag(
        gpa,
        diags,
        .type_mismatch,
        loc_line(loc),
        loc_col(loc),
        "Type mismatch in {s}: cannot unify '{s}' with '{s}'.",
        .{ context, sa, sb },
    );
}

pub fn report_arity(
    gpa: Allocator,
    diags: *std.ArrayList(Diagnostic),
    loc: SrcLoc,
    context: []const u8,
    expected: usize,
    got: usize,
) !void {
    assert(expected != got);
    assert(context.len > 0);
    try add_diag(
        gpa,
        diags,
        .arity_mismatch,
        loc_line(loc),
        loc_col(loc),
        "Arity mismatch in {s}: expected {d}, got {d}.",
        .{ context, expected, got },
    );
}

pub fn add_diag(
    gpa: Allocator,
    diags: *std.ArrayList(Diagnostic),
    code: DiagCode,
    line: u32,
    col: u32,
    comptime fmt: []const u8,
    args: anytype,
) !void {
    assert(line >= 1);
    assert(col >= 1);
    assert(diags.items.len <= 1 << 18);
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    try diags.append(gpa, .{
        .severity = .err,
        .code = code,
        .line = line,
        .col = col,
        .end_line = line,
        .end_col = col,
        .message = msg,
    });
}

pub fn loc_line(loc: SrcLoc) u32 {
    assert(loc.line_end >= loc.line_start or loc.line_end == 0);
    return if (loc.line_start > 0) loc.line_start else 1;
}

pub fn loc_col(loc: SrcLoc) u32 {
    assert(loc.col_start < 1 << 20);
    return if (loc.col_start > 0) loc.col_start else 1;
}

// ============================================================ Builtin Type Schemes

pub fn lookup_builtin_scheme(
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    name: []const u8,
) !?TypeId {
    assert(name.len > 0);
    assert(ts.nodes.items.len <= 1 << 22);
    const text = builtin_scheme_text(name) orelse return null;
    var empty_aliases: std.StringHashMapUnmanaged(AliasEntry) = .empty;
    var dummy_diags: std.ArrayList(Diagnostic) = .empty;
    defer dummy_diags.deinit(gpa);
    const scheme = try parse_type_expr(gpa, strings, ts, &empty_aliases, &dummy_diags, text, 1, 1);
    return try ts.instantiate(gpa, scheme);
}

const BuiltinScheme = struct { k: []const u8, t: []const u8 };

const builtin_schemes = [_]BuiltinScheme{
    // Standard constants
    .{ .k = "Nat", .t = "Set(Int)" },
    .{ .k = "Int", .t = "Set(Int)" },
    .{ .k = "Real", .t = "Set(Real)" },
    .{ .k = "BOOLEAN", .t = "Set(Bool)" },
    .{ .k = "STRING", .t = "Set(Str)" },
    .{ .k = "UNIT", .t = "UNIT" },
    // Sequences
    .{ .k = "Seq", .t = "Set(a) => Set(Seq(a))" },
    .{ .k = "Len", .t = "Seq(a) => Int" },
    .{ .k = "Head", .t = "Seq(a) => a" },
    .{ .k = "Tail", .t = "Seq(a) => Seq(a)" },
    .{ .k = "Append", .t = "(Seq(a), a) => Seq(a)" },
    .{ .k = "SubSeq", .t = "(Seq(a), Int, Int) => Seq(a)" },
    .{ .k = "SelectSeq", .t = "(Seq(a), a => Bool) => Seq(a)" },
    // FiniteSets
    .{ .k = "Cardinality", .t = "Set(a) => Int" },
    .{ .k = "IsFiniteSet", .t = "Set(a) => Bool" },
    // TLC
    .{ .k = "ToString", .t = "a => Str" },
    .{ .k = "Assert", .t = "(Bool, Str) => Bool" },
    .{ .k = "Print", .t = "(a, b) => b" },
    .{ .k = "PrintT", .t = "a => Bool" },
    .{ .k = "RandomElement", .t = "Set(a) => a" },
    .{ .k = "SortSeq", .t = "(Seq(a), (a, a) => Bool) => Seq(a)" },
    .{ .k = "Permutations", .t = "Set(a) => Set(a -> a)" },
    // CommunityModules
    .{ .k = "FoldSet", .t = "((a, b) => b, b, Set(a)) => b" },
    .{ .k = "FoldLeft", .t = "((a, b) => a, a, Seq(b)) => a" },
    .{ .k = "FoldRight", .t = "((a, b) => b, Seq(a), b) => b" },
    .{ .k = "Range", .t = "(a -> b) => Set(b)" },
    .{ .k = "ToSet", .t = "Seq(a) => Set(a)" },
    .{ .k = "Reverse", .t = "Seq(a) => Seq(a)" },
    .{ .k = "Cons", .t = "(a, Seq(a)) => Seq(a)" },
    .{ .k = "Front", .t = "Seq(a) => Seq(a)" },
    .{ .k = "Last", .t = "Seq(a) => a" },
    .{ .k = "Max", .t = "Set(Int) => Int" },
    .{ .k = "Min", .t = "Set(Int) => Int" },
    .{ .k = "SumSet", .t = "Set(Int) => Int" },
    .{ .k = "ProductSet", .t = "Set(Int) => Int" },
    .{ .k = "Restrict", .t = "(a -> b, Set(a)) => (a -> b)" },
    // Apalache
    .{ .k = ":=", .t = "(a, a) => Bool" },
    .{ .k = "ApaFoldSet", .t = "((a, b) => a, a, Set(b)) => a" },
    .{ .k = "ApaFoldSeqLeft", .t = "((a, b) => a, a, Seq(b)) => a" },
    .{ .k = "MkSeq", .t = "(Int, Int => a) => Seq(a)" },
    .{ .k = "SetAsFun", .t = "Set(<<a, b>>) => (a -> b)" },
    .{ .k = "FunAsSeq", .t = "(Int -> a, Int, Int) => Seq(a)" },
    .{ .k = "Repeat", .t = "((a, Int) => a, Int, a) => a" },
    .{ .k = "Skolem", .t = "Bool => Bool" },
    .{ .k = "Expand", .t = "Set(a) => Set(a)" },
    .{ .k = "ConstCardinality", .t = "Bool => Bool" },
    .{ .k = "Guess", .t = "Set(a) => a" },
    .{ .k = "Gen", .t = "Int => a" },
    // Option
    .{ .k = "Some", .t = "a => Some(a) | None(UNIT)" },
    .{ .k = "None", .t = "Some(a) | None(UNIT)" },
    .{ .k = "IsSome", .t = "(Some(a) | None(UNIT)) => Bool" },
    .{ .k = "IsNone", .t = "(Some(a) | None(UNIT)) => Bool" },
    .{ .k = "OptionCase", .t = "(Some(a) | None(UNIT), a => b, UNIT => b) => b" },
    .{ .k = "OptionMap", .t = "(a => b, Some(a) | None(UNIT)) => Some(b) | None(UNIT)" },
    .{
        .k = "OptionFlatMap",
        .t = "(a => Some(b) | None(UNIT), Some(a) | None(UNIT)) => Some(b) | None(UNIT)",
    },
    .{ .k = "OptionGetOrElse", .t = "(Some(a) | None(UNIT), a) => a" },
    .{ .k = "OptionToSeq", .t = "(Some(a) | None(UNIT)) => Seq(a)" },
    .{ .k = "OptionToSet", .t = "(Some(a) | None(UNIT)) => Set(a)" },
    .{ .k = "OptionGuess", .t = "Set(a) => Some(a) | None(UNIT)" },
    .{ .k = "OptionFunApp", .t = "(a -> b, Some(a) | None(UNIT)) => Some(b) | None(UNIT)" },
    .{ .k = "OptionPartialFun", .t = "(a -> b, Set(a)) => (a -> (Some(b) | None(UNIT)))" },
};

fn builtin_scheme_text(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(builtin_schemes.len > 30);
    for (builtin_schemes) |row| {
        if (std.mem.eql(u8, row.k, name)) return row.t;
    }
    return null;
}
