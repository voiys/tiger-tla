//! Apalache Snowcat Type System 1.2 (`@type:` and `@typeAlias:`, ADR-002 §1.3 & ADR-014)
//! parser and static typechecker for TLA+ specifications.
//!
//! Features:
//!   - Extracts `@type:` and `@typeAlias:` annotations from `\*` and `(* ... *)` comments
//!     attached to `VARIABLE`, `CONSTANT`, top-level operator, and `LET` definitions.
//!   - Full Snowcat TS 1.2 grammar: `Int`, `Bool`, `Str`, `Set(T)`, `Seq(T)`, `<<T1, T2>>`,
//!     `T1 -> T2`, `(T1, T2) => T3`, `[f1: T1, f2: T2]`, closed/open row records
//!     `{ f1: T1, a }`, tagged variants `Tag1(T1) | Tag2(T2) | a`, `Variant(a)`,
//!     internal rows `(| f: T | a |)`, type variables, uninterpreted sorts, and `$alias`.
//!   - Iterative constraint-based & bidirectional checker with row-polymorphic unification,
//!     exact `line:col` diagnostics (text + JSON), and pure-buffer API ready for LSP & WASM.
//!
//! Zero recursion throughout: parsing, unification, formatting, and AST walking all use
//! explicit bounded stacks.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const bundled = @import("bundled.zig");
const intern = @import("intern.zig");
const json_doc = @import("json_doc.zig");
const mem_util = @import("mem_util.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const DefId = ast.DefId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;

const typecheck_annot = @import("typecheck_annot.zig");
const typecheck_checker = @import("typecheck_checker.zig");
const typecheck_lexer = @import("typecheck_lexer.zig");
const typecheck_parser = @import("typecheck_parser.zig");
const typecheck_store = @import("typecheck_store.zig");
const typecheck_unify = @import("typecheck_unify.zig");

pub const TypeField = typecheck_store.TypeField;
pub const TypeNode = typecheck_store.TypeNode;
pub const TypeStore = typecheck_store.TypeStore;
pub const format_type = typecheck_store.format_type;

const RawAnnotation = typecheck_annot.RawAnnotation;
const extract_annotations = typecheck_annot.extract_annotations;
const AliasEntry = typecheck_parser.AliasEntry;
const resolve_all_aliases = typecheck_lexer.resolve_all_aliases;
const add_diag = typecheck_unify.add_diag;
const ScopeBinding = typecheck_checker.ScopeBinding;
const Checker = typecheck_checker.Checker;

pub const TypeId = u32;

pub const none_type: TypeId = std.math.maxInt(u32);

// ============================================================ Public API Types

pub const Severity = enum(u8) {
    err,
    warning,

    pub fn label(self: Severity) []const u8 {
        const s: []const u8 = switch (self) {
            .err => "error",
            .warning => "warning",
        };
        assert(s.len >= 5);
        assert(s.len <= 7);
        return s;
    }
};

pub const DiagCode = enum(u8) {
    parse_error,
    type_mismatch,
    arity_mismatch,
    missing_field,
    undeclared_alias,
    duplicate_alias,
    cyclic_alias,
    bad_annotation,
    index_out_of_bounds,
    variant_mismatch,

    pub fn label(self: DiagCode) []const u8 {
        const s: []const u8 = switch (self) {
            .parse_error => "parse_error",
            .type_mismatch => "type_mismatch",
            .arity_mismatch => "arity_mismatch",
            .missing_field => "missing_field",
            .undeclared_alias => "undeclared_alias",
            .duplicate_alias => "duplicate_alias",
            .cyclic_alias => "cyclic_alias",
            .bad_annotation => "bad_annotation",
            .index_out_of_bounds => "index_out_of_bounds",
            .variant_mismatch => "variant_mismatch",
        };
        assert(s.len > 0);
        assert(s.len <= 24);
        return s;
    }
};

pub const Diagnostic = struct {
    severity: Severity = .err,
    code: DiagCode,
    line: u32 = 1,
    col: u32 = 1,
    end_line: u32 = 1,
    end_col: u32 = 1,
    message: []u8,
};

pub const GpuDomKindHint = enum(u8) {
    boolean,
    integer,
    record,
    function,
    sequence,
    set_t,
    other,
};

/// Retained Snowcat variable type hints attached to `ModelEnv` when a spec has
/// `@type:` / `@typeAlias:` annotations and zero typechecker errors.
pub const TypedHints = struct {
    ts: TypeStore = .{},
    var_names: []StrId = &.{},
    var_type_ids: []TypeId = &.{},

    pub fn deinit(self: *TypedHints, gpa: Allocator) void {
        assert(self.var_names.len == self.var_type_ids.len);
        assert(self.var_type_ids.len <= 1 << 16);
        if (self.var_names.len > 0) gpa.free(self.var_names);
        if (self.var_type_ids.len > 0) gpa.free(self.var_type_ids);
        self.ts.deinit(gpa);
        self.* = .{};
    }

    pub fn var_type_of(self: *const TypedHints, name: StrId) ?TypeId {
        assert(self.var_names.len == self.var_type_ids.len);
        assert(name != intern.invalid_id);
        for (self.var_names, self.var_type_ids) |vn, tid| {
            if (vn == name) return self.ts.find_const(tid);
        }
        return null;
    }

    pub fn node_at(self: *const TypedHints, tid: TypeId) TypeNode {
        assert(tid < self.ts.nodes.items.len);
        const root = self.ts.find_const(tid);
        assert(root < self.ts.nodes.items.len);
        return self.ts.nodes.items[root];
    }

    /// Returns the field slice only for non-empty closed records (`row_tail == none_type`).
    pub fn closed_record_fields(self: *const TypedHints, name: StrId) ?[]const TypeField {
        assert(self.var_names.len == self.var_type_ids.len);
        assert(name != intern.invalid_id);
        const tid = self.var_type_of(name) orelse return null;
        return switch (self.node_at(tid)) {
            .record => |rec| if (rec.row_tail == none_type) blk: {
                const fs = self.ts.get_fields(rec.fields);
                break :blk if (fs.len > 0) fs else null;
            } else null,
            else => null,
        };
    }

    /// Coarse domain-kind hint ready for `gpu_lower_program.zig` without inventing bounds.
    pub fn gpu_dom_kind_hint(self: *const TypedHints, name: StrId) ?GpuDomKindHint {
        assert(self.var_names.len == self.var_type_ids.len);
        assert(name != intern.invalid_id);
        const tid = self.var_type_of(name) orelse return null;
        return switch (self.node_at(tid)) {
            .bool_t => .boolean,
            .int => .integer,
            .record => .record,
            .fun => .function,
            .seq => .sequence,
            .set => .set_t,
            .any, .meta_var, .type_var => null,
            else => .other,
        };
    }
};

pub const NamedType = struct {
    name: []u8,
    type_str: []u8,
};

pub const Result = struct {
    diagnostics: std.ArrayList(Diagnostic) = .empty,
    var_types: std.ArrayList(NamedType) = .empty,
    op_types: std.ArrayList(NamedType) = .empty,
    alias_count: u32 = 0,
    checked_defs: u32 = 0,

    pub fn has_errors(self: *const Result) bool {
        assert(self.diagnostics.items.len <= 1 << 20);
        var errs: u32 = 0;
        for (self.diagnostics.items) |d| {
            if (d.severity == .err) errs += 1;
        }
        assert(errs <= self.diagnostics.items.len);
        return errs > 0;
    }

    pub fn error_count(self: *const Result) u32 {
        assert(self.diagnostics.items.len <= 1 << 20);
        var n: u32 = 0;
        for (self.diagnostics.items) |d| {
            if (d.severity == .err) n += 1;
        }
        assert(n <= self.diagnostics.items.len);
        return n;
    }

    pub fn deinit(self: *Result, gpa: Allocator) void {
        assert(self.diagnostics.items.len <= 1 << 20);
        assert(self.var_types.items.len <= 1 << 16);
        for (self.diagnostics.items) |d| gpa.free(d.message);
        for ([_][]const NamedType{ self.var_types.items, self.op_types.items }) |named| {
            for (named) |v| {
                gpa.free(v.name);
                gpa.free(v.type_str);
            }
        }
        mem_util.deinit_fields(self, gpa);
        self.* = .{};
    }
};

// ============================================================ Public Entry Points

/// Records that parsing or loading failed with `err`; 0 (unknown) positions clamp to 1.
fn add_failure_diag(
    gpa: Allocator,
    res: *Result,
    line: u32,
    col: u32,
    comptime what: []const u8,
    err: anyerror,
) !void {
    assert(what.len > 0);
    assert(res.diagnostics.items.len <= 1 << 18);
    const diags = &res.diagnostics;
    const msg_args = .{@errorName(err)};
    try add_diag(gpa, diags, .parse_error, @max(line, 1), @max(col, 1), what ++ ": {s}.", msg_args);
}

/// Typechecks a single TLA+ module source buffer (WASM & LSP ready, zero host I/O).
pub fn check_source(gpa: Allocator, source: []const u8) !Result {
    assert(source.len <= 1 << 28);
    var res: Result = .{};
    errdefer res.deinit(gpa);

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);

    var pdiag: parser.Diagnostic = .{};
    const root_id = parser.parse_module_diagnostic(
        gpa,
        &strings,
        &store,
        source,
        &pdiag,
    ) catch |e| {
        try add_failure_diag(gpa, &res, pdiag.line, pdiag.column, "Parse error", e);
        return res;
    };

    var all_sources = [_][]const u8{source};
    var mod_ids = [_]ModuleId{root_id};
    try run_typecheck(gpa, &strings, &store, &mod_ids, &all_sources, root_id, &res);
    assert(res.checked_defs <= store.defs.items.len);
    return res;
}

/// Typechecks a TLA+ specification file and resolves `EXTENDS` modules (including bundled
/// `Apalache`, `Variants`, `Option`, and sibling alias modules like `typedefs.tla`).
pub fn check_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    library_dirs: []const []const u8,
) !Result {
    assert(spec_path.len > 0);
    assert(library_dirs.len <= 64);
    var res: Result = .{};
    errdefer res.deinit(gpa);

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: module_loader.Loaded = undefined;
    var ldiag: module_loader.LoadDiagnostic = .{};
    defer ldiag.deinit(gpa);
    module_loader.load_diag_opts(
        gpa,
        io,
        &strings,
        &store,
        spec_path,
        &loaded,
        &ldiag,
        .{ .library_dirs = library_dirs },
    ) catch |e| {
        try add_failure_diag(gpa, &res, ldiag.line, ldiag.column, "Module load error", e);
        return res;
    };
    defer loaded.deinit(gpa);

    var owned_srcs: std.ArrayList([]u8) = .empty;
    defer {
        for (owned_srcs.items) |s| gpa.free(s);
        owned_srcs.deinit(gpa);
    }
    var srcs: std.ArrayList([]const u8) = .empty;
    defer srcs.deinit(gpa);
    const dir_path = std.fs.path.dirname(spec_path) orelse ".";
    for (loaded.modules.items) |mid| {
        const mname = strings.get(store.modules.items[mid].name);
        const text = try load_module_source(
            gpa,
            io,
            spec_path,
            dir_path,
            library_dirs,
            mname,
            mid == loaded.root,
            &owned_srcs,
        );
        try srcs.append(gpa, text);
    }
    try run_typecheck(gpa, &strings, &store, loaded.modules.items, srcs.items, loaded.root, &res);
    return res;
}

fn load_module_source(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    dir_path: []const u8,
    library_dirs: []const []const u8,
    mod_name: []const u8,
    is_root: bool,
    owned: *std.ArrayList([]u8),
) ![]const u8 {
    assert(mod_name.len > 0);
    const limit: std.Io.Limit = .limited(32 * 1024 * 1024);
    if (is_root) {
        const data = std.Io.Dir.cwd().readFileAlloc(io, spec_path, gpa, limit) catch return "";
        try owned.append(gpa, data);
        return data;
    }
    const sib = try std.fmt.allocPrint(gpa, "{s}/{s}.tla", .{ dir_path, mod_name });
    defer gpa.free(sib);
    if (std.Io.Dir.cwd().readFileAlloc(io, sib, gpa, limit)) |data| {
        try owned.append(gpa, data);
        return data;
    } else |_| {}
    for (library_dirs) |ld| {
        const lp = try std.fmt.allocPrint(gpa, "{s}/{s}.tla", .{ ld, mod_name });
        defer gpa.free(lp);
        if (std.Io.Dir.cwd().readFileAlloc(io, lp, gpa, limit)) |data| {
            try owned.append(gpa, data);
            return data;
        } else |_| {}
    }
    assert(owned.items.len <= 1 << 16);
    return bundled.get(mod_name) orelse "";
}

fn has_annotation_marker(mod_srcs: []const []const u8) bool {
    assert(mod_srcs.len <= 1 << 16);
    var found = false;
    for (mod_srcs) |src| {
        if (std.mem.indexOf(u8, src, "@type:") != null or
            std.mem.indexOf(u8, src, "@typeAlias:") != null)
        {
            found = true;
            break;
        }
    }
    assert(!found or mod_srcs.len > 0);
    return found;
}

fn collect_mod_annots(
    gpa: Allocator,
    mod_ids: []const ModuleId,
    mod_srcs: []const []const u8,
    root_id: ModuleId,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    mod_annots: *std.ArrayList(std.ArrayList(RawAnnotation)),
    diags: *std.ArrayList(Diagnostic),
) !usize {
    assert(mod_ids.len == mod_srcs.len);
    assert(mod_annots.items.len == 0);
    var annot_total: usize = 0;
    for (mod_ids, mod_srcs) |mid, src| {
        var list = try extract_annotations(gpa, src);
        var pushed = false;
        errdefer if (!pushed) {
            for (list.items) |*a| a.deinit(gpa);
            list.deinit(gpa);
        };
        annot_total += list.items.len;
        try collect_aliases(gpa, list.items, mid == root_id, aliases, diags);
        try mod_annots.append(gpa, list);
        pushed = true;
    }
    return annot_total;
}

fn free_mod_annots(gpa: Allocator, mod_annots: *std.ArrayList(std.ArrayList(RawAnnotation))) void {
    assert(mod_annots.items.len <= 1 << 16);
    for (mod_annots.items) |*list| {
        for (list.items) |*a| a.deinit(gpa);
        list.deinit(gpa);
    }
    mod_annots.deinit(gpa);
    mod_annots.* = .empty;
}

/// Infers Snowcat variable type hints for a parsed module graph.
/// Returns `null` immediately when zero `@type:` / `@typeAlias:` annotations exist
/// or when typechecking produces any error diagnostic.
pub fn infer_var_types(
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    mod_ids: []const ModuleId,
    mod_srcs: []const []const u8,
    root_id: ModuleId,
) !?TypedHints {
    assert(mod_ids.len == mod_srcs.len);
    assert(root_id < store.modules.items.len);
    if (!has_annotation_marker(mod_srcs)) return null;

    var ts: TypeStore = .{};
    errdefer ts.deinit(gpa);
    var diags: std.ArrayList(Diagnostic) = .empty;
    defer {
        for (diags.items) |d| gpa.free(d.message);
        diags.deinit(gpa);
    }
    var aliases: std.StringHashMapUnmanaged(AliasEntry) = .empty;
    defer aliases.deinit(gpa);
    var mod_annots: std.ArrayList(std.ArrayList(RawAnnotation)) = .empty;
    defer free_mod_annots(gpa, &mod_annots);

    const annot_total = try collect_mod_annots(
        gpa,
        mod_ids,
        mod_srcs,
        root_id,
        &aliases,
        &mod_annots,
        &diags,
    );
    if (annot_total == 0) {
        ts.deinit(gpa);
        return null;
    }
    try resolve_all_aliases(gpa, strings, &ts, &aliases, &diags);

    var root_annot_slice: []const RawAnnotation = &.{};
    for (mod_ids, 0..) |mid, k| {
        if (mid == root_id) root_annot_slice = mod_annots.items[k].items;
    }
    var checker: Checker = .{
        .gpa = gpa,
        .strings = strings,
        .store = store,
        .ts = &ts,
        .aliases = &aliases,
        .annots = root_annot_slice,
        .diags = &diags,
    };
    defer checker.deinit();
    for (mod_ids, 0..) |mid, k| {
        if (mid == root_id) continue;
        checker.annots = mod_annots.items[k].items;
        try checker.declare_module(mid);
    }
    checker.annots = root_annot_slice;
    try checker.declare_module(root_id);
    _ = try checker.check_module_defs(root_id);
    for (diags.items) |d| {
        if (d.severity == .err) {
            ts.deinit(gpa);
            return null;
        }
    }
    return try build_typed_hints(gpa, store, &ts, &checker.globals, root_id);
}

fn build_typed_hints(
    gpa: Allocator,
    store: *const AstStore,
    ts: *TypeStore,
    globals: *const std.AutoHashMapUnmanaged(StrId, ScopeBinding),
    root_id: ModuleId,
) !?TypedHints {
    const mod = store.modules.items[root_id];
    assert(root_id < store.modules.items.len);
    const vars = AstStore.get_slice(StrId, &store.str_ids, mod.variables);
    if (vars.len == 0) {
        ts.deinit(gpa);
        return null;
    }
    var var_names = try gpa.alloc(StrId, vars.len);
    errdefer gpa.free(var_names);
    var var_type_ids = try gpa.alloc(TypeId, vars.len);
    errdefer gpa.free(var_type_ids);
    var count: usize = 0;
    for (vars) |vid| {
        if (globals.get(vid)) |b| {
            var_names[count] = vid;
            var_type_ids[count] = ts.find_const(b.ty);
            count += 1;
        }
    }
    if (count == 0) {
        gpa.free(var_names);
        gpa.free(var_type_ids);
        ts.deinit(gpa);
        return null;
    }
    var_names = try gpa.realloc(var_names, count);
    var_type_ids = try gpa.realloc(var_type_ids, count);
    assert(var_names.len == var_type_ids.len);
    return .{ .ts = ts.*, .var_names = var_names, .var_type_ids = var_type_ids };
}

fn run_typecheck(
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    mod_ids: []const ModuleId,
    mod_srcs: []const []const u8,
    root_id: ModuleId,
    res: *Result,
) !void {
    assert(mod_ids.len == mod_srcs.len);
    assert(root_id < store.modules.items.len);
    var ts: TypeStore = .{};
    defer ts.deinit(gpa);
    var aliases: std.StringHashMapUnmanaged(AliasEntry) = .empty;
    defer aliases.deinit(gpa);

    var mod_annots: std.ArrayList(std.ArrayList(RawAnnotation)) = .empty;
    defer {
        for (mod_annots.items) |*list| {
            for (list.items) |*a| a.deinit(gpa);
            list.deinit(gpa);
        }
        mod_annots.deinit(gpa);
    }
    for (mod_ids, mod_srcs) |mid, src| {
        const list = try extract_annotations(gpa, src);
        try collect_aliases(gpa, list.items, mid == root_id, &aliases, &res.diagnostics);
        try mod_annots.append(gpa, list);
    }
    res.alias_count = @intCast(aliases.count());
    try resolve_all_aliases(gpa, strings, &ts, &aliases, &res.diagnostics);

    var root_annot_slice: []const RawAnnotation = &.{};
    for (mod_ids, 0..) |mid, k| {
        if (mid == root_id) root_annot_slice = mod_annots.items[k].items;
    }
    var checker: Checker = .{
        .gpa = gpa,
        .strings = strings,
        .store = store,
        .ts = &ts,
        .aliases = &aliases,
        .annots = root_annot_slice,
        .diags = &res.diagnostics,
    };
    defer checker.deinit();

    for (mod_ids, 0..) |mid, k| {
        if (mid == root_id) continue;
        checker.annots = mod_annots.items[k].items;
        try checker.declare_module(mid);
    }
    checker.annots = root_annot_slice;
    try checker.declare_module(root_id);
    res.checked_defs = try checker.check_module_defs(root_id);
    try collect_summary(gpa, store, strings, &ts, &checker.globals, root_id, res);
}

fn collect_aliases(
    gpa: Allocator,
    annots: []const RawAnnotation,
    is_root: bool,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
) !void {
    assert(annots.len <= 1 << 16);
    var seen_local: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_local.deinit(gpa);
    for (annots) |a| {
        if (a.kind != .type_alias) continue;
        if (a.alias_name.len == 0) {
            if (is_root) {
                try add_diag(
                    gpa,
                    diags,
                    .bad_annotation,
                    a.line,
                    a.col,
                    "Malformed @typeAlias annotation (expected 'name = Type').",
                    .{},
                );
            }
            continue;
        }
        if (seen_local.contains(a.alias_name)) {
            if (is_root) {
                try add_diag(
                    gpa,
                    diags,
                    .duplicate_alias,
                    a.line,
                    a.col,
                    "Duplicate @typeAlias definition '{s}'.",
                    .{a.alias_name},
                );
            }
            continue;
        }
        try seen_local.put(gpa, a.alias_name, {});
        try aliases.put(gpa, a.alias_name, .{
            .raw = a.type_text,
            .line = a.line,
            .col = a.col,
        });
    }
    assert(aliases.count() <= 1 << 16);
}

fn collect_summary(
    gpa: Allocator,
    store: *const AstStore,
    strings: *const intern.StringPool,
    ts: *const TypeStore,
    globals: *const std.AutoHashMapUnmanaged(StrId, ScopeBinding),
    root_id: ModuleId,
    res: *Result,
) !void {
    const mod = store.modules.items[root_id];
    assert(root_id < store.modules.items.len);
    for (AstStore.get_slice(StrId, &store.str_ids, mod.variables)) |vid| {
        if (globals.get(vid)) |b| {
            try res.var_types.append(gpa, .{
                .name = try gpa.dupe(u8, strings.get(vid)),
                .type_str = try format_type(gpa, ts, strings, b.ty),
            });
        }
    }
    for (AstStore.get_slice(DefId, &store.def_ids, mod.defs)) |did| {
        const def = store.defs.items[did];
        if (def.inst_id != ast.invalid_id) continue;
        if (globals.get(def.name)) |b| {
            try res.op_types.append(gpa, .{
                .name = try gpa.dupe(u8, strings.get(def.name)),
                .type_str = try format_type(gpa, ts, strings, b.ty),
            });
        }
    }
    assert(res.var_types.items.len <= mod.variables.len);
}

// ============================================================ Text & JSON Formatters

/// Formats typecheck diagnostics in `file:line:col: severity[code]: message` form.
pub fn format_text(gpa: Allocator, file_label: []const u8, res: *const Result) ![]u8 {
    assert(file_label.len > 0);
    assert(res.diagnostics.items.len <= 1 << 20);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (res.diagnostics.items) |d| {
        const line = try std.fmt.allocPrint(gpa, "{s}:{d}:{d}: {s}[{s}]: {s}\n", .{
            file_label, d.line, d.col, d.severity.label(), d.code.label(), d.message,
        });
        defer gpa.free(line);
        try out.appendSlice(gpa, line);
    }
    if (!res.has_errors()) {
        const ok_msg = try std.fmt.allocPrint(
            gpa,
            "typecheck PASS: {s} ({d} defs, {d} vars, {d} aliases, 0 errors)\n",
            .{ file_label, res.checked_defs, res.var_types.items.len, res.alias_count },
        );
        defer gpa.free(ok_msg);
        try out.appendSlice(gpa, ok_msg);
    }
    return out.toOwnedSlice(gpa);
}

/// Formats typecheck results and diagnostics as a JSON object.
pub fn format_json(gpa: Allocator, file_label: []const u8, res: *const Result) ![]u8 {
    assert(file_label.len > 0);
    assert(res.diagnostics.items.len <= 1 << 20);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"ok\":");
    try out.appendSlice(gpa, if (res.has_errors()) "false" else "true");
    try out.appendSlice(gpa, ",\"file\":");
    try json_doc.append_json_string(gpa, &out, file_label);
    const counts = try std.fmt.allocPrint(
        gpa,
        ",\"checked_defs\":{d},\"aliases\":{d},\"errors\":{d},\"var_types\":{{",
        .{ res.checked_defs, res.alias_count, res.error_count() },
    );
    defer gpa.free(counts);
    try out.appendSlice(gpa, counts);
    for (res.var_types.items, 0..) |vt, k| {
        if (k > 0) try out.append(gpa, ',');
        try json_doc.append_json_string(gpa, &out, vt.name);
        try out.append(gpa, ':');
        try json_doc.append_json_string(gpa, &out, vt.type_str);
    }
    try out.appendSlice(gpa, "},\"diagnostics\":[");
    for (res.diagnostics.items, 0..) |d, k| {
        if (k > 0) try out.append(gpa, ',');
        const head = try std.fmt.allocPrint(
            gpa,
            "{{\"line\":{d},\"col\":{d},\"severity\":\"{s}\",\"code\":\"{s}\",\"message\":",
            .{ d.line, d.col, d.severity.label(), d.code.label() },
        );
        defer gpa.free(head);
        try out.appendSlice(gpa, head);
        try json_doc.append_json_string(gpa, &out, d.message);
        try out.append(gpa, '}');
    }
    try out.appendSlice(gpa, "]}\n");
    return out.toOwnedSlice(gpa);
}

test {
    _ = @import("typecheck_tests.zig");
}
