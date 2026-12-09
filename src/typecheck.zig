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
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const parser = @import("parser.zig");
const module_loader = @import("module_loader.zig");
const bundled = @import("bundled.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const SrcLoc = ast.SrcLoc;
const RangeSlice = ast.RangeSlice;

pub const TypeId = u32;
pub const none_type: TypeId = std.math.maxInt(u32);
const invalid_str: StrId = intern.invalid_id;
const steps_max: u32 = 1 << 20;
const depth_max: u32 = 256;

comptime {
    assert(none_type == 0xFFFF_FFFF);
    assert(depth_max >= 64);
}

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
        self.diagnostics.deinit(gpa);
        for (self.var_types.items) |v| {
            gpa.free(v.name);
            gpa.free(v.type_str);
        }
        self.var_types.deinit(gpa);
        for (self.op_types.items) |o| {
            gpa.free(o.name);
            gpa.free(o.type_str);
        }
        self.op_types.deinit(gpa);
        self.* = .{};
    }
};

// ============================================================ Type Arena

pub const TypeField = struct {
    name: StrId,
    ty: TypeId,
};

pub const TypeNode = union(enum) {
    any,
    int,
    bool_t,
    str,
    real,
    const_type: StrId,
    type_var: StrId,
    meta_var: u32,
    set: TypeId,
    seq: TypeId,
    tuple: RangeSlice,
    fun: struct { dom: TypeId, cod: TypeId },
    oper: struct { params: RangeSlice, ret: TypeId },
    record: struct { fields: RangeSlice, row_tail: TypeId },
    variant: struct { cases: RangeSlice, row_tail: TypeId },
};

pub const TypeStore = struct {
    nodes: std.ArrayList(TypeNode) = .empty,
    uf: std.ArrayList(TypeId) = .empty,
    type_ids: std.ArrayList(TypeId) = .empty,
    fields: std.ArrayList(TypeField) = .empty,
    next_meta: u32 = 0,

    pub fn deinit(self: *TypeStore, gpa: Allocator) void {
        assert(self.nodes.items.len == self.uf.items.len);
        assert(self.nodes.items.len <= 1 << 22);
        self.nodes.deinit(gpa);
        self.uf.deinit(gpa);
        self.type_ids.deinit(gpa);
        self.fields.deinit(gpa);
    }

    pub fn add(self: *TypeStore, gpa: Allocator, n: TypeNode) Allocator.Error!TypeId {
        assert(self.nodes.items.len == self.uf.items.len);
        const id: TypeId = @intCast(self.nodes.items.len);
        assert(id < none_type);
        try self.nodes.append(gpa, n);
        try self.uf.append(gpa, id);
        return id;
    }

    pub fn fresh_meta(self: *TypeStore, gpa: Allocator) Allocator.Error!TypeId {
        assert(self.nodes.items.len == self.uf.items.len);
        const m = self.next_meta;
        self.next_meta += 1;
        const id = try self.add(gpa, .{ .meta_var = m });
        assert(self.uf.items[id] == id);
        return id;
    }

    pub fn add_ids(
        self: *TypeStore,
        gpa: Allocator,
        xs: []const TypeId,
    ) Allocator.Error!RangeSlice {
        assert(xs.len <= 1 << 16);
        const start: u32 = @intCast(self.type_ids.items.len);
        try self.type_ids.appendSlice(gpa, xs);
        assert(self.type_ids.items.len == start + xs.len);
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn add_fields(
        self: *TypeStore,
        gpa: Allocator,
        fs: []const TypeField,
    ) Allocator.Error!RangeSlice {
        assert(fs.len <= 1 << 16);
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(gpa, fs);
        assert(self.fields.items.len == start + fs.len);
        return .{ .start = start, .len = @intCast(fs.len) };
    }

    pub fn get_ids(self: *const TypeStore, r: RangeSlice) []const TypeId {
        assert(@as(usize, r.start) + @as(usize, r.len) <= self.type_ids.items.len);
        assert(r.len <= 1 << 16);
        return self.type_ids.items[r.start .. r.start + r.len];
    }

    pub fn get_fields(self: *const TypeStore, r: RangeSlice) []const TypeField {
        assert(@as(usize, r.start) + @as(usize, r.len) <= self.fields.items.len);
        assert(r.len <= 1 << 16);
        return self.fields.items[r.start .. r.start + r.len];
    }

    /// Iterative Union-Find root lookup with path halving.
    pub fn find(self: *TypeStore, id0: TypeId) TypeId {
        assert(id0 < self.uf.items.len);
        var id = id0;
        var guard: u32 = 0;
        while (self.uf.items[id] != id) : (guard += 1) {
            assert(guard < steps_max);
            const p = self.uf.items[id];
            self.uf.items[id] = self.uf.items[p];
            id = self.uf.items[id];
        }
        assert(self.uf.items[id] == id);
        return id;
    }

    /// Iterative read-only Union-Find root lookup.
    pub fn find_const(self: *const TypeStore, id0: TypeId) TypeId {
        assert(id0 < self.uf.items.len);
        var id = id0;
        var guard: u32 = 0;
        while (self.uf.items[id] != id) : (guard += 1) {
            assert(guard < steps_max);
            id = self.uf.items[id];
        }
        assert(self.uf.items[id] == id);
        return id;
    }

    /// Iterative occurs check: true if `meta_root` appears anywhere inside `target`.
    pub fn occurs(self: *TypeStore, gpa: Allocator, meta_root: TypeId, target: TypeId) !bool {
        assert(meta_root < self.nodes.items.len);
        assert(target < self.nodes.items.len);
        var stack: std.ArrayList(TypeId) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, target);
        var steps: u32 = 0;
        while (stack.items.len > 0) : (steps += 1) {
            assert(steps < steps_max);
            const cur = self.find(stack.pop().?);
            if (cur == meta_root) return true;
            switch (self.nodes.items[cur]) {
                .set => |e| try stack.append(gpa, e),
                .seq => |e| try stack.append(gpa, e),
                .tuple => |r| try stack.appendSlice(gpa, self.get_ids(r)),
                .fun => |f| {
                    try stack.append(gpa, f.dom);
                    try stack.append(gpa, f.cod);
                },
                .oper => |o| {
                    try stack.appendSlice(gpa, self.get_ids(o.params));
                    try stack.append(gpa, o.ret);
                },
                .record => |rec| {
                    for (self.get_fields(rec.fields)) |f| try stack.append(gpa, f.ty);
                    if (rec.row_tail != none_type) try stack.append(gpa, rec.row_tail);
                },
                .variant => |vr| {
                    for (self.get_fields(vr.cases)) |c| try stack.append(gpa, c.ty);
                    if (vr.row_tail != none_type) try stack.append(gpa, vr.row_tail);
                },
                else => {},
            }
        }
        return false;
    }

    /// Iterative instantiation: replaces every `.type_var(s)` with a fresh `.meta_var`
    /// consistently across the type term (zero recursion).
    pub fn instantiate(self: *TypeStore, gpa: Allocator, root: TypeId) !TypeId {
        assert(root < self.nodes.items.len);
        var var_map: std.AutoHashMapUnmanaged(StrId, TypeId) = .empty;
        defer var_map.deinit(gpa);
        var memo: std.AutoHashMapUnmanaged(TypeId, TypeId) = .empty;
        defer memo.deinit(gpa);
        var stack: std.ArrayList(TypeId) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, root);

        var steps: u32 = 0;
        while (stack.items.len > 0) : (steps += 1) {
            assert(steps < steps_max);
            const top = self.find(stack.items[stack.items.len - 1]);
            if (memo.contains(top)) {
                _ = stack.pop();
                continue;
            }
            const before = stack.items.len;
            try self.push_unvisited_kids(gpa, top, &memo, &stack);
            if (stack.items.len > before) continue;
            const built = try self.clone_inst_node(gpa, top, &var_map, &memo);
            try memo.put(gpa, top, built);
            _ = stack.pop();
        }
        const out = memo.get(self.find(root)).?;
        assert(out < self.nodes.items.len);
        return out;
    }

    fn push_unvisited_kids(
        self: *TypeStore,
        gpa: Allocator,
        id: TypeId,
        memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
        stack: *std.ArrayList(TypeId),
    ) !void {
        assert(id < self.nodes.items.len);
        assert(stack.items.len > 0);
        switch (self.nodes.items[id]) {
            .set => |e| try push_if_missing(gpa, self.find(e), memo, stack),
            .seq => |e| try push_if_missing(gpa, self.find(e), memo, stack),
            .tuple => |r| for (self.get_ids(r)) |e| {
                try push_if_missing(gpa, self.find(e), memo, stack);
            },
            .fun => |f| {
                try push_if_missing(gpa, self.find(f.dom), memo, stack);
                try push_if_missing(gpa, self.find(f.cod), memo, stack);
            },
            .oper => |o| {
                for (self.get_ids(o.params)) |e| {
                    try push_if_missing(gpa, self.find(e), memo, stack);
                }
                try push_if_missing(gpa, self.find(o.ret), memo, stack);
            },
            .record => |rec| {
                for (self.get_fields(rec.fields)) |f| {
                    try push_if_missing(gpa, self.find(f.ty), memo, stack);
                }
                if (rec.row_tail != none_type) {
                    try push_if_missing(gpa, self.find(rec.row_tail), memo, stack);
                }
            },
            .variant => |vr| {
                for (self.get_fields(vr.cases)) |c| {
                    try push_if_missing(gpa, self.find(c.ty), memo, stack);
                }
                if (vr.row_tail != none_type) {
                    try push_if_missing(gpa, self.find(vr.row_tail), memo, stack);
                }
            },
            else => {},
        }
    }

    fn clone_inst_node(
        self: *TypeStore,
        gpa: Allocator,
        id: TypeId,
        var_map: *std.AutoHashMapUnmanaged(StrId, TypeId),
        memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
    ) !TypeId {
        assert(id < self.nodes.items.len);
        assert(self.uf.items[id] == id);
        return switch (self.nodes.items[id]) {
            .type_var => |sv| blk: {
                if (var_map.get(sv)) |existing| break :blk existing;
                const m = try self.fresh_meta(gpa);
                try var_map.put(gpa, sv, m);
                break :blk m;
            },
            .set => |e| self.add(gpa, .{ .set = memo.get(self.find(e)).? }),
            .seq => |e| self.add(gpa, .{ .seq = memo.get(self.find(e)).? }),
            .tuple => |r| blk: {
                const orig = self.get_ids(r);
                const buf = try gpa.alloc(TypeId, orig.len);
                defer gpa.free(buf);
                for (orig, 0..) |e, k| buf[k] = memo.get(self.find(e)).?;
                break :blk self.add(gpa, .{ .tuple = try self.add_ids(gpa, buf) });
            },
            .fun => |f| self.add(gpa, .{ .fun = .{
                .dom = memo.get(self.find(f.dom)).?,
                .cod = memo.get(self.find(f.cod)).?,
            } }),
            .oper => |o| blk: {
                const orig = self.get_ids(o.params);
                const buf = try gpa.alloc(TypeId, orig.len);
                defer gpa.free(buf);
                for (orig, 0..) |e, k| buf[k] = memo.get(self.find(e)).?;
                const ret = memo.get(self.find(o.ret)).?;
                break :blk self.add(gpa, .{ .oper = .{
                    .params = try self.add_ids(gpa, buf),
                    .ret = ret,
                } });
            },
            .record => |rec| blk: {
                const fs = try self.clone_fields(gpa, rec.fields, memo);
                const tail = if (rec.row_tail != none_type)
                    memo.get(self.find(rec.row_tail)).?
                else
                    none_type;
                break :blk self.add(gpa, .{ .record = .{ .fields = fs, .row_tail = tail } });
            },
            .variant => |vr| blk: {
                const cs = try self.clone_fields(gpa, vr.cases, memo);
                const tail = if (vr.row_tail != none_type)
                    memo.get(self.find(vr.row_tail)).?
                else
                    none_type;
                break :blk self.add(gpa, .{ .variant = .{ .cases = cs, .row_tail = tail } });
            },
            else => id,
        };
    }

    fn clone_fields(
        self: *TypeStore,
        gpa: Allocator,
        r: RangeSlice,
        memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
    ) !RangeSlice {
        const orig = self.get_fields(r);
        assert(orig.len <= 1 << 16);
        const buf = try gpa.alloc(TypeField, orig.len);
        defer gpa.free(buf);
        for (orig, 0..) |f, k| {
            buf[k] = .{ .name = f.name, .ty = memo.get(self.find(f.ty)).? };
        }
        assert(buf.len == orig.len);
        return self.add_fields(gpa, buf);
    }
};

fn push_if_missing(
    gpa: Allocator,
    id: TypeId,
    memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
    stack: *std.ArrayList(TypeId),
) !void {
    assert(id != none_type);
    assert(stack.items.len < steps_max);
    if (!memo.contains(id)) try stack.append(gpa, id);
}

// ============================================================ Iterative Type Formatter

const FmtFrame = union(enum) {
    ty: TypeId,
    text: []const u8,
};

/// Formats a type in canonical Snowcat TS 1.2 syntax (zero recursion).
pub fn format_type(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    root: TypeId,
) ![]u8 {
    assert(root < ts.nodes.items.len);
    assert(strings.count() < intern.invalid_id);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var stack: std.ArrayList(FmtFrame) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .ty = root });

    var steps: u32 = 0;
    while (stack.items.len > 0) : (steps += 1) {
        if (steps >= 4096) {
            try out.appendSlice(gpa, "...");
            break;
        }
        const item = stack.pop().?;
        switch (item) {
            .text => |t| try out.appendSlice(gpa, t),
            .ty => |raw_id| try fmt_push_node(
                gpa,
                ts,
                strings,
                ts.find_const(raw_id),
                &out,
                &stack,
            ),
        }
    }
    return out.toOwnedSlice(gpa);
}

fn fmt_push_node(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    id: TypeId,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(FmtFrame),
) !void {
    assert(id < ts.nodes.items.len);
    assert(ts.uf.items[id] == id);
    switch (ts.nodes.items[id]) {
        .any => try out.appendSlice(gpa, "Any"),
        .int => try out.appendSlice(gpa, "Int"),
        .bool_t => try out.appendSlice(gpa, "Bool"),
        .str => try out.appendSlice(gpa, "Str"),
        .real => try out.appendSlice(gpa, "Real"),
        .const_type => |s| try out.appendSlice(gpa, strings.get(s)),
        .type_var => |s| try out.appendSlice(gpa, strings.get(s)),
        .meta_var => |m| {
            var buf: [16]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "t{d}", .{m}) catch unreachable;
            try out.appendSlice(gpa, s);
        },
        .set => |e| {
            try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = e });
            try stack.append(gpa, .{ .text = "Set(" });
        },
        .seq => |e| {
            try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = e });
            try stack.append(gpa, .{ .text = "Seq(" });
        },
        .tuple => |r| try fmt_push_seq(gpa, ts.get_ids(r), "<<", ">>", stack),
        .fun => |f| {
            try stack.append(gpa, .{ .ty = f.cod });
            try stack.append(gpa, .{ .text = " -> " });
            const dom_r = ts.find_const(f.dom);
            const need_p = ts.nodes.items[dom_r] == .fun or ts.nodes.items[dom_r] == .oper;
            if (need_p) try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = f.dom });
            if (need_p) try stack.append(gpa, .{ .text = "(" });
        },
        .oper => |o| {
            try stack.append(gpa, .{ .ty = o.ret });
            try stack.append(gpa, .{ .text = " => " });
            try fmt_push_seq(gpa, ts.get_ids(o.params), "(", ")", stack);
        },
        .record => |rec| try fmt_push_record(gpa, ts, strings, rec.fields, rec.row_tail, stack),
        .variant => |vr| try fmt_push_variant(gpa, ts, strings, vr.cases, vr.row_tail, stack),
    }
}

fn fmt_push_seq(
    gpa: Allocator,
    ids: []const TypeId,
    open: []const u8,
    close: []const u8,
    stack: *std.ArrayList(FmtFrame),
) !void {
    assert(open.len > 0 and close.len > 0);
    assert(ids.len <= 1 << 16);
    try stack.append(gpa, .{ .text = close });
    var i: usize = ids.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .ty = ids[i] });
        if (i > 0) try stack.append(gpa, .{ .text = ", " });
    }
    try stack.append(gpa, .{ .text = open });
}

fn fmt_push_record(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    fields_r: RangeSlice,
    tail: TypeId,
    stack: *std.ArrayList(FmtFrame),
) !void {
    const fs = ts.get_fields(fields_r);
    assert(fs.len <= 1 << 16);
    assert(tail == none_type or tail < ts.nodes.items.len);
    try stack.append(gpa, .{ .text = " }" });
    if (tail != none_type) {
        try stack.append(gpa, .{ .ty = tail });
        if (fs.len > 0) try stack.append(gpa, .{ .text = ", " });
    }
    var i: usize = fs.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .ty = fs[i].ty });
        try stack.append(gpa, .{ .text = ": " });
        try stack.append(gpa, .{ .text = strings.get(fs[i].name) });
        if (i > 0) try stack.append(gpa, .{ .text = ", " });
    }
    try stack.append(gpa, .{ .text = "{ " });
}

fn fmt_push_variant(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    cases_r: RangeSlice,
    tail: TypeId,
    stack: *std.ArrayList(FmtFrame),
) !void {
    const cs = ts.get_fields(cases_r);
    assert(cs.len <= 1 << 16);
    assert(tail == none_type or tail < ts.nodes.items.len);
    if (cs.len == 0) {
        if (tail != none_type) {
            try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = tail });
            try stack.append(gpa, .{ .text = "Variant(" });
        } else {
            try stack.append(gpa, .{ .text = "Variant()" });
        }
        return;
    }
    if (tail != none_type) {
        try stack.append(gpa, .{ .ty = tail });
        try stack.append(gpa, .{ .text = " | " });
    }
    var i: usize = cs.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .text = ")" });
        try stack.append(gpa, .{ .ty = cs[i].ty });
        try stack.append(gpa, .{ .text = "(" });
        try stack.append(gpa, .{ .text = strings.get(cs[i].name) });
        if (i > 0) try stack.append(gpa, .{ .text = " | " });
    }
}

// ============================================================ Comment & Annotation Scanner

const AnnotKind = enum(u8) { type_annot, type_alias };

const RawAnnotation = struct {
    kind: AnnotKind,
    alias_name: []u8 = &.{},
    type_text: []u8,
    line: u32,
    col: u32,
    target_name: []u8 = &.{},
    target_line: u32 = 0,

    fn deinit(self: *RawAnnotation, gpa: Allocator) void {
        assert(self.line >= 1);
        assert(self.col >= 1);
        if (self.alias_name.len > 0) gpa.free(self.alias_name);
        gpa.free(self.type_text);
        if (self.target_name.len > 0) gpa.free(self.target_name);
    }
};

const CommentChunk = struct {
    text: []u8,
    line: u32,
    col: u32,
    end_offset: usize,
};

fn extract_annotations(gpa: Allocator, src: []const u8) !std.ArrayList(RawAnnotation) {
    assert(src.len <= 1 << 28);
    var out: std.ArrayList(RawAnnotation) = .empty;
    errdefer {
        for (out.items) |*a| a.deinit(gpa);
        out.deinit(gpa);
    }
    var chunks = try scan_comments(gpa, src);
    defer {
        for (chunks.items) |c| gpa.free(c.text);
        chunks.deinit(gpa);
    }
    for (chunks.items) |chunk| {
        try parse_comment_annotations(gpa, src, chunk, &out);
    }
    assert(out.items.len <= 1 << 16);
    return out;
}

fn scan_comments(gpa: Allocator, src: []const u8) !std.ArrayList(CommentChunk) {
    assert(src.len <= 1 << 28);
    var chunks: std.ArrayList(CommentChunk) = .empty;
    errdefer {
        for (chunks.items) |c| gpa.free(c.text);
        chunks.deinit(gpa);
    }
    var pos: usize = 0;
    var line: u32 = 1;
    var col: u32 = 1;
    while (pos < src.len) {
        const ch = src[pos];
        if (ch == '"') {
            skip_tla_string(src, &pos, &line, &col);
        } else if (ch == '\\' and pos + 1 < src.len and src[pos + 1] == '*') {
            try read_line_comment_group(gpa, src, &pos, &line, &col, &chunks);
        } else if (ch == '(' and pos + 1 < src.len and src[pos + 1] == '*') {
            try read_block_comment(gpa, src, &pos, &line, &col, &chunks);
        } else {
            advance_char(ch, &line, &col);
            pos += 1;
        }
    }
    assert(pos == src.len);
    return chunks;
}

fn advance_char(ch: u8, line: *u32, col: *u32) void {
    assert(line.* >= 1);
    assert(col.* >= 1);
    if (ch == '\n') {
        line.* += 1;
        col.* = 1;
    } else {
        col.* += 1;
    }
}

fn skip_tla_string(src: []const u8, pos: *usize, line: *u32, col: *u32) void {
    assert(pos.* < src.len and src[pos.*] == '"');
    advance_char('"', line, col);
    pos.* += 1;
    while (pos.* < src.len) {
        const c = src[pos.*];
        advance_char(c, line, col);
        pos.* += 1;
        if (c == '\\' and pos.* < src.len) {
            advance_char(src[pos.*], line, col);
            pos.* += 1;
        } else if (c == '"') {
            break;
        }
    }
    assert(pos.* <= src.len);
}

fn read_line_comment_group(
    gpa: Allocator,
    src: []const u8,
    pos: *usize,
    line: *u32,
    col: *u32,
    chunks: *std.ArrayList(CommentChunk),
) !void {
    assert(pos.* + 1 < src.len and src[pos.*] == '\\' and src[pos.* + 1] == '*');
    const start_line = line.*;
    const start_col = col.*;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    while (pos.* + 1 < src.len and src[pos.*] == '\\' and src[pos.* + 1] == '*') {
        pos.* += 2;
        col.* += 2;
        const body_start = pos.*;
        while (pos.* < src.len and src[pos.*] != '\n') {
            pos.* += 1;
            col.* += 1;
        }
        try buf.appendSlice(gpa, src[body_start..pos.*]);
        try buf.append(gpa, '\n');
        if (pos.* < src.len and src[pos.*] == '\n') {
            advance_char('\n', line, col);
            pos.* += 1;
        }
        const save_pos = pos.*;
        const save_line = line.*;
        const save_col = col.*;
        while (pos.* < src.len and
            (src[pos.*] == ' ' or src[pos.*] == '\t' or src[pos.*] == '\r'))
        {
            advance_char(src[pos.*], line, col);
            pos.* += 1;
        }
        if (!(pos.* + 1 < src.len and src[pos.*] == '\\' and src[pos.* + 1] == '*')) {
            pos.* = save_pos;
            line.* = save_line;
            col.* = save_col;
            break;
        }
    }
    assert(buf.items.len > 0);
    try chunks.append(gpa, .{
        .text = try buf.toOwnedSlice(gpa),
        .line = start_line,
        .col = start_col,
        .end_offset = pos.*,
    });
}

fn read_block_comment(
    gpa: Allocator,
    src: []const u8,
    pos: *usize,
    line: *u32,
    col: *u32,
    chunks: *std.ArrayList(CommentChunk),
) !void {
    assert(pos.* + 1 < src.len and src[pos.*] == '(' and src[pos.* + 1] == '*');
    const start_line = line.*;
    const start_col = col.*;
    pos.* += 2;
    col.* += 2;
    var depth: u32 = 1;
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    while (pos.* < src.len and depth > 0) {
        if (src[pos.*] == '(' and pos.* + 1 < src.len and src[pos.* + 1] == '*') {
            depth += 1;
            pos.* += 2;
            col.* += 2;
            continue;
        }
        if (src[pos.*] == '*' and pos.* + 1 < src.len and src[pos.* + 1] == ')') {
            depth -= 1;
            pos.* += 2;
            col.* += 2;
            if (depth == 0) break;
            continue;
        }
        const c = src[pos.*];
        try buf.append(gpa, c);
        advance_char(c, line, col);
        pos.* += 1;
    }
    assert(pos.* <= src.len);
    try chunks.append(gpa, .{
        .text = try buf.toOwnedSlice(gpa),
        .line = start_line,
        .col = start_col,
        .end_offset = pos.*,
    });
}

fn parse_comment_annotations(
    gpa: Allocator,
    src: []const u8,
    chunk: CommentChunk,
    out: *std.ArrayList(RawAnnotation),
) !void {
    assert(chunk.line >= 1);
    assert(chunk.end_offset <= src.len);
    const cleaned = try strip_comment_stars(gpa, chunk.text);
    defer gpa.free(cleaned);
    var pos: usize = 0;
    while (pos < cleaned.len) {
        const at_idx = std.mem.indexOfScalarPos(u8, cleaned, pos, '@') orelse break;
        const rest = cleaned[at_idx..];
        if (std.mem.startsWith(u8, rest, "@typeAlias:")) {
            pos = try extract_one_annot(
                gpa,
                src,
                cleaned,
                at_idx + "@typeAlias:".len,
                .type_alias,
                chunk,
                out,
            );
        } else if (std.mem.startsWith(u8, rest, "@type:")) {
            pos = try extract_one_annot(
                gpa,
                src,
                cleaned,
                at_idx + "@type:".len,
                .type_annot,
                chunk,
                out,
            );
        } else {
            pos = at_idx + 1;
        }
    }
}

fn strip_comment_stars(gpa: Allocator, raw: []const u8) ![]u8 {
    assert(raw.len <= 1 << 24);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        var s = std.mem.trimEnd(u8, line, "\r");
        const trimmed = std.mem.trimStart(u8, s, " \t");
        if (trimmed.len > 0 and trimmed[0] == '*') {
            s = std.mem.trimStart(u8, trimmed[1..], " \t");
        }
        try out.appendSlice(gpa, s);
        try out.append(gpa, '\n');
    }
    assert(out.items.len <= raw.len + 1);
    return out.toOwnedSlice(gpa);
}

fn extract_one_annot(
    gpa: Allocator,
    src: []const u8,
    cleaned: []const u8,
    start: usize,
    kind: AnnotKind,
    chunk: CommentChunk,
    out: *std.ArrayList(RawAnnotation),
) !usize {
    assert(start <= cleaned.len);
    const semi = std.mem.indexOfScalarPos(u8, cleaned, start, ';') orelse cleaned.len;
    const body = std.mem.trim(u8, cleaned[start..semi], " \t\r\n");
    const next_pos = if (semi < cleaned.len) semi + 1 else cleaned.len;
    const line_delta = count_newlines(cleaned[0..start]);
    const annot_line = chunk.line + line_delta;
    assert(annot_line >= chunk.line);

    if (kind == .type_alias) {
        const eq = std.mem.indexOfScalar(u8, body, '=') orelse {
            try out.append(gpa, .{
                .kind = .type_alias,
                .type_text = try gpa.dupe(u8, body),
                .line = annot_line,
                .col = chunk.col,
            });
            return next_pos;
        };
        const aname = std.mem.trim(u8, body[0..eq], " \t\r\n");
        const ttext = std.mem.trim(u8, body[eq + 1 ..], " \t\r\n");
        try out.append(gpa, .{
            .kind = .type_alias,
            .alias_name = try gpa.dupe(u8, aname),
            .type_text = try gpa.dupe(u8, ttext),
            .line = annot_line,
            .col = chunk.col,
        });
        return next_pos;
    }

    const target = scan_attached_target(src, chunk.end_offset);
    try out.append(gpa, .{
        .kind = .type_annot,
        .type_text = try gpa.dupe(u8, body),
        .line = annot_line,
        .col = chunk.col,
        .target_name = if (target.name.len > 0) try gpa.dupe(u8, target.name) else &.{},
        .target_line = target.line,
    });
    return next_pos;
}

fn count_newlines(s: []const u8) u32 {
    assert(s.len <= 1 << 24);
    var n: u32 = 0;
    for (s) |c| {
        if (c == '\n') n += 1;
    }
    assert(n <= s.len);
    return n;
}

const TargetDecl = struct {
    name: []const u8 = "",
    line: u32 = 0,
};

fn scan_attached_target(src: []const u8, start_offset: usize) TargetDecl {
    assert(start_offset <= src.len);
    var pos = start_offset;
    var guard: u32 = 0;
    while (pos < src.len and guard < 64) : (guard += 1) {
        pos = skip_tla_ws_and_comments(src, pos);
        if (pos >= src.len) return .{};
        const tok = read_ident_at(src, pos);
        if (tok.len == 0) return .{};
        if (is_decl_prefix_kw(tok)) {
            pos += tok.len;
            continue;
        }
        if (std.mem.eql(u8, tok, "RECURSIVE")) {
            pos = skip_to_eol(src, pos + tok.len);
            continue;
        }
        // Handle infix operator definitions like `__x := __e == ...`.
        const after_tok = skip_tla_ws_and_comments(src, pos + tok.len);
        if (after_tok + 1 < src.len and src[after_tok] == ':' and src[after_tok + 1] == '=') {
            return .{ .name = ":=", .line = 1 + count_newlines(src[0..after_tok]) };
        }
        return .{ .name = tok, .line = 1 + count_newlines(src[0..pos]) };
    }
    return .{};
}

fn is_decl_prefix_kw(tok: []const u8) bool {
    assert(tok.len > 0);
    const kws = [_][]const u8{
        "VARIABLE", "VARIABLES", "CONSTANT", "CONSTANTS", "LOCAL", "LET",
    };
    for (kws) |kw| {
        if (std.mem.eql(u8, tok, kw)) return true;
    }
    assert(tok.len < 1 << 20);
    return false;
}

fn skip_tla_ws_and_comments(src: []const u8, start: usize) usize {
    assert(start <= src.len);
    var p = start;
    while (p < src.len) {
        const c = src[p];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            p += 1;
        } else if (c == '\\' and p + 1 < src.len and src[p + 1] == '*') {
            p = skip_to_eol(src, p + 2);
        } else if (c == '(' and p + 1 < src.len and src[p + 1] == '*') {
            p += 2;
            var d: u32 = 1;
            while (p < src.len and d > 0) {
                if (src[p] == '(' and p + 1 < src.len and src[p + 1] == '*') {
                    d += 1;
                    p += 2;
                } else if (src[p] == '*' and p + 1 < src.len and src[p + 1] == ')') {
                    d -= 1;
                    p += 2;
                } else {
                    p += 1;
                }
            }
        } else {
            break;
        }
    }
    assert(p <= src.len);
    return p;
}

fn skip_to_eol(src: []const u8, start: usize) usize {
    assert(start <= src.len);
    var p = start;
    while (p < src.len and src[p] != '\n') : (p += 1) {}
    if (p < src.len) p += 1;
    assert(p <= src.len);
    return p;
}

fn read_ident_at(src: []const u8, pos: usize) []const u8 {
    assert(pos <= src.len);
    if (pos >= src.len or !is_ident_start(src[pos])) return "";
    var p = pos + 1;
    while (p < src.len and is_ident_cont(src[p])) : (p += 1) {}
    assert(p > pos);
    return src[pos..p];
}

fn is_ident_start(c: u8) bool {
    const ok = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
    assert(!ok or c >= 'A');
    return ok;
}

fn is_ident_cont(c: u8) bool {
    const ok = is_ident_start(c) or (c >= '0' and c <= '9');
    assert(!ok or c >= '0');
    return ok;
}

// ============================================================ Snowcat TS 1.2 Type Parser

const TypeTokKind = enum(u8) {
    ident,
    alias_ref,
    arrow,
    fat_arrow,
    l_tup,
    r_tup,
    l_row,
    r_row,
    lparen,
    rparen,
    lbrack,
    rbrack,
    lbrace,
    rbrace,
    pipe,
    comma,
    colon,
    eof,
    invalid,
};

const TypeTok = struct {
    kind: TypeTokKind,
    text: []const u8,
    pos: usize,
};

const TypeLexer = struct {
    src: []const u8,
    pos: usize = 0,

    fn next(self: *TypeLexer) TypeTok {
        assert(self.pos <= self.src.len);
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.pos += 1;
            } else if (c == '/' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') {
                self.pos = skip_to_eol(self.src, self.pos + 2);
            } else {
                break;
            }
        }
        if (self.pos >= self.src.len) return .{ .kind = .eof, .text = "", .pos = self.pos };
        const start = self.pos;
        const c = self.src[start];
        if (self.pos + 1 < self.src.len) {
            const c2 = self.src[start + 1];
            const two: ?TypeTokKind = if (c == '-' and c2 == '>')
                .arrow
            else if (c == '=' and c2 == '>')
                .fat_arrow
            else if (c == '<' and c2 == '<')
                .l_tup
            else if (c == '>' and c2 == '>')
                .r_tup
            else if (c == '(' and c2 == '|')
                .l_row
            else if (c == '|' and c2 == ')')
                .r_row
            else
                null;
            if (two) |k| {
                self.pos += 2;
                return .{ .kind = k, .text = self.src[start..self.pos], .pos = start };
            }
        }
        if (c == '$') {
            self.pos += 1;
            const id_start = self.pos;
            while (self.pos < self.src.len and is_ident_cont(self.src[self.pos])) {
                self.pos += 1;
            }
            if (self.pos == id_start) return .{ .kind = .invalid, .text = "$", .pos = start };
            return .{ .kind = .alias_ref, .text = self.src[id_start..self.pos], .pos = start };
        }
        if (is_ident_start(c)) {
            while (self.pos < self.src.len and is_ident_cont(self.src[self.pos])) {
                self.pos += 1;
            }
            return .{ .kind = .ident, .text = self.src[start..self.pos], .pos = start };
        }
        self.pos += 1;
        const single: TypeTokKind = switch (c) {
            '(' => .lparen,
            ')' => .rparen,
            '[' => .lbrack,
            ']' => .rbrack,
            '{' => .lbrace,
            '}' => .rbrace,
            '|' => .pipe,
            ',' => .comma,
            ':' => .colon,
            else => .invalid,
        };
        assert(self.pos == start + 1);
        return .{ .kind = single, .text = self.src[start..self.pos], .pos = start };
    }
};

const TypeParseError = error{ OutOfMemory, BadTypeSyntax };

const TFrameKind = enum(u8) {
    oper_rhs,
    fun_rhs,
    variant_rhs,
    set_arg,
    seq_arg,
    tuple_elems,
    paren_list,
    record_fields,
    variant_case_payload,
};

const TFrame = struct {
    kind: TFrameKind,
    start: u32 = 0,
    aux_str: StrId = invalid_str,
    close_tok: TypeTokKind = .rparen,
    row_tail: TypeId = none_type,
};

const AliasEntry = struct {
    raw: []const u8,
    line: u32,
    col: u32,
    resolved: TypeId = none_type,
    state: enum(u8) { unvisited, visiting, done } = .unvisited,
};

const TypeParser = struct {
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
    base_line: u32,
    base_col: u32,
    toks: []const TypeTok,
    idx: usize = 0,

    fn peek(self: *const TypeParser) TypeTok {
        assert(self.idx < self.toks.len);
        assert(self.toks[self.toks.len - 1].kind == .eof);
        return self.toks[self.idx];
    }

    fn peek_at(self: *const TypeParser, off: usize) TypeTok {
        assert(self.toks.len > 0);
        const pos = @min(self.idx + off, self.toks.len - 1);
        assert(pos < self.toks.len);
        return self.toks[pos];
    }

    fn bump(self: *TypeParser) TypeTok {
        const t = self.peek();
        if (self.idx + 1 < self.toks.len) self.idx += 1;
        assert(self.idx < self.toks.len);
        return t;
    }

    fn parse_root(self: *TypeParser) TypeParseError!TypeId {
        assert(self.toks.len > 0);
        assert(self.idx == 0);
        var frames: std.ArrayList(TFrame) = .empty;
        defer frames.deinit(self.gpa);
        var vals: std.ArrayList(TypeId) = .empty;
        defer vals.deinit(self.gpa);
        var field_buf: std.ArrayList(TypeField) = .empty;
        defer field_buf.deinit(self.gpa);

        var expect_primary = true;
        var steps: u32 = 0;
        while (steps < steps_max) : (steps += 1) {
            if (expect_primary) {
                try self.step_primary(&frames, &vals, &field_buf, &expect_primary);
            } else {
                const done = try self.step_reduce(&frames, &vals, &field_buf, &expect_primary);
                if (done) break;
            }
        }
        if (self.peek().kind != .eof or vals.items.len != 1) return error.BadTypeSyntax;
        return vals.items[0];
    }

    fn step_primary(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(expect_primary.*);
        assert(self.idx < self.toks.len);
        if (frames.items.len >= depth_max) return error.BadTypeSyntax;
        const tok = self.peek();
        switch (tok.kind) {
            .ident => try self.parse_ident_primary(frames, vals, expect_primary),
            .alias_ref => {
                _ = self.bump();
                const ty = try self.resolve_alias(tok.text);
                try vals.append(self.gpa, ty);
                expect_primary.* = false;
            },
            .l_tup => {
                _ = self.bump();
                if (self.peek().kind == .r_tup) {
                    _ = self.bump();
                    const empty = try self.ts.add_ids(self.gpa, &.{});
                    try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .tuple = empty }));
                    expect_primary.* = false;
                } else {
                    try frames.append(self.gpa, .{
                        .kind = .tuple_elems,
                        .start = @intCast(vals.items.len),
                    });
                }
            },
            .lparen => try self.parse_lparen_primary(frames, vals, expect_primary),
            .lbrack, .lbrace, .l_row => try self.parse_record_start(
                frames,
                vals,
                field_buf,
                expect_primary,
            ),
            else => return error.BadTypeSyntax,
        }
    }

    fn parse_ident_primary(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        const tok = self.bump();
        assert(tok.kind == .ident);
        assert(tok.text.len > 0);
        if (try self.parse_primitive_ident(tok.text)) |prim_id| {
            try vals.append(self.gpa, prim_id);
            expect_primary.* = false;
            return;
        }
        if (self.peek().kind == .lparen) {
            return self.parse_ident_call_primary(tok.text, frames, vals, expect_primary);
        }
        if (is_all_upper_ident(tok.text)) {
            if (self.aliases.contains(tok.text)) {
                try vals.append(self.gpa, try self.resolve_alias(tok.text));
            } else {
                const sid = try self.strings.intern(self.gpa, tok.text);
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .const_type = sid }));
            }
        } else {
            const sid = try self.strings.intern(self.gpa, tok.text);
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .type_var = sid }));
        }
        expect_primary.* = false;
    }

    fn parse_primitive_ident(self: *TypeParser, text: []const u8) TypeParseError!?TypeId {
        assert(text.len > 0);
        assert(self.ts.nodes.items.len < none_type);
        if (std.mem.eql(u8, text, "Int")) return try self.ts.add(self.gpa, .int);
        if (std.mem.eql(u8, text, "Bool")) return try self.ts.add(self.gpa, .bool_t);
        if (std.mem.eql(u8, text, "Str")) return try self.ts.add(self.gpa, .str);
        if (std.mem.eql(u8, text, "Real")) return try self.ts.add(self.gpa, .real);
        return null;
    }

    fn parse_ident_call_primary(
        self: *TypeParser,
        name: []const u8,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(name.len > 0);
        assert(self.peek().kind == .lparen);
        _ = self.bump();
        if (std.mem.eql(u8, name, "Set")) {
            try frames.append(self.gpa, .{ .kind = .set_arg });
            return;
        }
        if (std.mem.eql(u8, name, "Seq")) {
            try frames.append(self.gpa, .{ .kind = .seq_arg });
            return;
        }
        if (std.mem.eql(u8, name, "Variant")) {
            const vtok = self.bump();
            if (vtok.kind != .ident or self.bump().kind != .rparen) return error.BadTypeSyntax;
            const sid = try self.strings.intern(self.gpa, vtok.text);
            const row = try self.ts.add(self.gpa, .{ .type_var = sid });
            const empty = try self.ts.add_fields(self.gpa, &.{});
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .variant = .{ .cases = empty, .row_tail = row },
            }));
            expect_primary.* = false;
            return;
        }
        const tag_sid = try self.strings.intern(self.gpa, name);
        try frames.append(self.gpa, .{ .kind = .variant_case_payload, .aux_str = tag_sid });
    }

    fn parse_lparen_primary(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        const lp = self.bump();
        assert(lp.kind == .lparen);
        if (self.peek().kind == .rparen) {
            _ = self.bump();
            if (self.peek().kind != .fat_arrow) return error.BadTypeSyntax;
            _ = self.bump();
            try frames.append(self.gpa, .{
                .kind = .oper_rhs,
                .start = @intCast(vals.items.len),
            });
            assert(expect_primary.*);
            return;
        }
        try frames.append(self.gpa, .{
            .kind = .paren_list,
            .start = @intCast(vals.items.len),
        });
    }

    fn parse_record_start(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        const open = self.bump();
        const close_tok: TypeTokKind = switch (open.kind) {
            .lbrack => .rbrack,
            .lbrace => .rbrace,
            .l_row => .r_row,
            else => unreachable,
        };
        assert(close_tok != open.kind);
        if (self.peek().kind == close_tok) {
            _ = self.bump();
            const empty = try self.ts.add_fields(self.gpa, &.{});
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .record = .{ .fields = empty, .row_tail = none_type },
            }));
            expect_primary.* = false;
            return;
        }
        try frames.append(self.gpa, .{
            .kind = .record_fields,
            .start = @intCast(field_buf.items.len),
            .close_tok = close_tok,
        });
        try self.parse_next_record_entry(frames, vals, field_buf, expect_primary);
    }

    fn parse_next_record_entry(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = &frames.items[frames.items.len - 1];
        assert(top.kind == .record_fields);
        const name_tok = self.bump();
        if (name_tok.kind != .ident) return error.BadTypeSyntax;
        if (self.peek().kind == .colon) {
            _ = self.bump();
            top.aux_str = try self.strings.intern(self.gpa, name_tok.text);
            expect_primary.* = true;
            return;
        }
        // Trailing row variable `{ a: Int, b }` or `(| a: Int | b |)`.
        if (self.peek().kind != top.close_tok) return error.BadTypeSyntax;
        _ = self.bump();
        const sid = try self.strings.intern(self.gpa, name_tok.text);
        const tail = try self.ts.add(self.gpa, .{ .type_var = sid });
        const fslice = try self.ts.add_fields(self.gpa, field_buf.items[top.start..]);
        field_buf.shrinkRetainingCapacity(top.start);
        _ = frames.pop();
        try vals.append(self.gpa, try self.ts.add(self.gpa, .{
            .record = .{ .fields = fslice, .row_tail = tail },
        }));
        expect_primary.* = false;
    }

    fn step_reduce(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!bool {
        assert(!expect_primary.*);
        assert(vals.items.len > 0);
        const next_tok = self.peek();
        // Variant union `|` binds tighter than `->` and `=>` (skip if inside `(| ... |)` row).
        if (next_tok.kind == .pipe and !in_row_record(frames)) {
            return self.handle_pipe(frames, vals, field_buf, expect_primary);
        }
        if (frames.items.len > 0 and frames.items[frames.items.len - 1].kind == .variant_rhs) {
            try self.finish_variant_union(frames, vals, field_buf);
            return false;
        }
        // Function arrow `->` (right-associative, tighter than `=>`).
        if (next_tok.kind == .arrow) {
            _ = self.bump();
            try frames.append(self.gpa, .{
                .kind = .fun_rhs,
                .start = @intCast(vals.items.len - 1),
            });
            expect_primary.* = true;
            return false;
        }
        if (frames.items.len > 0 and frames.items[frames.items.len - 1].kind == .fun_rhs) {
            const cod = vals.pop().?;
            const dom = vals.pop().?;
            _ = frames.pop();
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .fun = .{ .dom = dom, .cod = cod },
            }));
            return false;
        }
        // Operator arrow `=>` (single-arg `a => b`, right-associative).
        if (next_tok.kind == .fat_arrow) {
            _ = self.bump();
            try frames.append(self.gpa, .{
                .kind = .oper_rhs,
                .start = @intCast(vals.items.len - 1),
            });
            expect_primary.* = true;
            return false;
        }
        if (frames.items.len > 0 and frames.items[frames.items.len - 1].kind == .oper_rhs) {
            const ret = vals.pop().?;
            const f = frames.pop().?;
            const ps = try self.ts.add_ids(self.gpa, vals.items[f.start..]);
            vals.shrinkRetainingCapacity(f.start);
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .oper = .{ .params = ps, .ret = ret },
            }));
            return false;
        }
        if (frames.items.len == 0) return true;
        try self.close_container_frame(frames, vals, field_buf, expect_primary);
        return false;
    }

    fn handle_pipe(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!bool {
        assert(self.peek().kind == .pipe);
        assert(vals.items.len > 0);
        const top_is_v = frames.items.len > 0 and
            frames.items[frames.items.len - 1].kind == .variant_rhs;
        if (!top_is_v) {
            const lhs = vals.pop().?;
            const node = self.ts.nodes.items[lhs];
            if (node != .variant or node.variant.row_tail != none_type) {
                return error.BadTypeSyntax;
            }
            const fstart: u32 = @intCast(field_buf.items.len);
            try field_buf.appendSlice(self.gpa, self.ts.get_fields(node.variant.cases));
            try frames.append(self.gpa, .{ .kind = .variant_rhs, .start = fstart });
        } else {
            const rhs = vals.pop().?;
            try self.append_variant_piece(frames, rhs, field_buf);
        }
        _ = self.bump();
        expect_primary.* = true;
        return false;
    }

    fn append_variant_piece(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        piece: TypeId,
        field_buf: *std.ArrayList(TypeField),
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = &frames.items[frames.items.len - 1];
        assert(top.kind == .variant_rhs);
        switch (self.ts.nodes.items[piece]) {
            .variant => |vr| {
                try field_buf.appendSlice(self.gpa, self.ts.get_fields(vr.cases));
                if (vr.row_tail != none_type) top.row_tail = vr.row_tail;
            },
            .type_var => {
                if (top.row_tail != none_type) return error.BadTypeSyntax;
                top.row_tail = piece;
            },
            else => return error.BadTypeSyntax,
        }
    }

    fn finish_variant_union(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
    ) TypeParseError!void {
        assert(vals.items.len > 0);
        const rhs = vals.pop().?;
        try self.append_variant_piece(frames, rhs, field_buf);
        const f = frames.pop().?;
        assert(f.kind == .variant_rhs);
        const cases = try self.ts.add_fields(self.gpa, field_buf.items[f.start..]);
        field_buf.shrinkRetainingCapacity(f.start);
        try vals.append(self.gpa, try self.ts.add(self.gpa, .{
            .variant = .{ .cases = cases, .row_tail = f.row_tail },
        }));
    }

    fn close_container_frame(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        assert(vals.items.len > 0);
        const top = frames.items[frames.items.len - 1];
        switch (top.kind) {
            .set_arg => {
                if (self.bump().kind != .rparen) return error.BadTypeSyntax;
                const inner = vals.pop().?;
                _ = frames.pop();
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .set = inner }));
            },
            .seq_arg => {
                if (self.bump().kind != .rparen) return error.BadTypeSyntax;
                const inner = vals.pop().?;
                _ = frames.pop();
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .seq = inner }));
            },
            .variant_case_payload => {
                if (self.bump().kind != .rparen) return error.BadTypeSyntax;
                const payload = vals.pop().?;
                _ = frames.pop();
                const cs = try self.ts.add_fields(self.gpa, &.{
                    .{ .name = top.aux_str, .ty = payload },
                });
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                    .variant = .{ .cases = cs, .row_tail = none_type },
                }));
            },
            .tuple_elems => {
                if (self.peek().kind == .comma) {
                    _ = self.bump();
                    expect_primary.* = true;
                    return;
                }
                if (self.bump().kind != .r_tup) return error.BadTypeSyntax;
                _ = frames.pop();
                const elems = try self.ts.add_ids(self.gpa, vals.items[top.start..]);
                vals.shrinkRetainingCapacity(top.start);
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .tuple = elems }));
            },
            .paren_list => try self.close_paren_list(frames, vals, expect_primary),
            .record_fields => try self.close_record_field(frames, vals, field_buf, expect_primary),
            else => return error.BadTypeSyntax,
        }
    }

    fn close_paren_list(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = frames.items[frames.items.len - 1];
        assert(top.kind == .paren_list);
        if (self.peek().kind == .comma) {
            _ = self.bump();
            expect_primary.* = true;
            return;
        }
        if (self.bump().kind != .rparen) return error.BadTypeSyntax;
        _ = frames.pop();
        if (self.peek().kind == .fat_arrow) {
            _ = self.bump();
            try frames.append(self.gpa, .{ .kind = .oper_rhs, .start = top.start });
            expect_primary.* = true;
            return;
        }
        if (vals.items.len != top.start + 1) return error.BadTypeSyntax;
    }

    fn close_record_field(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = frames.items[frames.items.len - 1];
        assert(top.kind == .record_fields);
        const fty = vals.pop().?;
        try field_buf.append(self.gpa, .{ .name = top.aux_str, .ty = fty });
        const sep: TypeTokKind = if (top.close_tok == .r_row) .pipe else .comma;
        if (self.peek().kind == sep) {
            _ = self.bump();
            if (self.peek().kind == top.close_tok) {
                _ = self.bump();
                const fs = try self.ts.add_fields(self.gpa, field_buf.items[top.start..]);
                field_buf.shrinkRetainingCapacity(top.start);
                _ = frames.pop();
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                    .record = .{ .fields = fs, .row_tail = none_type },
                }));
                return;
            }
            try self.parse_next_record_entry(frames, vals, field_buf, expect_primary);
            return;
        }
        if (self.bump().kind != top.close_tok) return error.BadTypeSyntax;
        const fs = try self.ts.add_fields(self.gpa, field_buf.items[top.start..]);
        field_buf.shrinkRetainingCapacity(top.start);
        _ = frames.pop();
        try vals.append(self.gpa, try self.ts.add(self.gpa, .{
            .record = .{ .fields = fs, .row_tail = none_type },
        }));
    }

    fn resolve_alias(self: *TypeParser, name: []const u8) TypeParseError!TypeId {
        assert(name.len > 0);
        const entry = self.aliases.getPtr(name) orelse {
            try add_diag(
                self.gpa,
                self.diags,
                .undeclared_alias,
                self.base_line,
                self.base_col,
                "Undeclared type alias '${s}'.",
                .{name},
            );
            return self.ts.add(self.gpa, .any);
        };
        if (entry.state == .done) {
            assert(entry.resolved != none_type);
            return entry.resolved;
        }
        if (entry.state == .visiting) {
            try add_diag(
                self.gpa,
                self.diags,
                .cyclic_alias,
                entry.line,
                entry.col,
                "Cyclic type alias definition for '{s}'.",
                .{name},
            );
            return self.ts.add(self.gpa, .any);
        }
        return self.ts.add(self.gpa, .any);
    }
};

fn in_row_record(frames: *const std.ArrayList(TFrame)) bool {
    assert(frames.items.len <= depth_max + 4);
    if (frames.items.len == 0) return false;
    const top = frames.items[frames.items.len - 1];
    assert(@intFromEnum(top.kind) < 16);
    return top.kind == .record_fields and top.close_tok == .r_row;
}

fn is_all_upper_ident(s: []const u8) bool {
    assert(s.len > 0);
    var has_upper = false;
    for (s) |c| {
        if (c >= 'a' and c <= 'z') return false;
        if (c >= 'A' and c <= 'Z') has_upper = true;
    }
    assert(s.len < 1 << 20);
    return has_upper;
}

fn lex_type_tokens(gpa: Allocator, text: []const u8) !std.ArrayList(TypeTok) {
    assert(text.len <= 1 << 20);
    var lex: TypeLexer = .{ .src = text };
    var out: std.ArrayList(TypeTok) = .empty;
    errdefer out.deinit(gpa);
    var steps: u32 = 0;
    while (steps < steps_max) : (steps += 1) {
        const tok = lex.next();
        try out.append(gpa, tok);
        if (tok.kind == .eof) break;
    }
    assert(out.items.len > 0 and out.items[out.items.len - 1].kind == .eof);
    return out;
}

fn parse_type_expr(
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
    text: []const u8,
    line: u32,
    col: u32,
) !TypeId {
    assert(line >= 1 and col >= 1);
    var toks = try lex_type_tokens(gpa, text);
    defer toks.deinit(gpa);
    var tp: TypeParser = .{
        .gpa = gpa,
        .strings = strings,
        .ts = ts,
        .aliases = aliases,
        .diags = diags,
        .base_line = line,
        .base_col = col,
        .toks = toks.items,
    };
    return tp.parse_root() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadTypeSyntax => {
            try add_diag(
                gpa,
                diags,
                .bad_annotation,
                line,
                col,
                "Invalid Snowcat type syntax: '{s}'.",
                .{text},
            );
            return ts.add(gpa, .any);
        },
    };
}

/// Resolves all `@typeAlias:` definitions in topological order without recursion,
/// detecting cyclic aliases and undeclared alias references.
fn resolve_all_aliases(
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
) !void {
    assert(aliases.count() <= 1 << 16);
    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(gpa);
    var it = aliases.keyIterator();
    while (it.next()) |k| try keys.append(gpa, k.*);

    var stack: std.ArrayList([]const u8) = .empty;
    defer stack.deinit(gpa);
    for (keys.items) |root_key| {
        if (aliases.get(root_key).?.state == .done) continue;
        try stack.append(gpa, root_key);
        var guard: u32 = 0;
        while (stack.items.len > 0) : (guard += 1) {
            assert(guard < steps_max);
            const cur = stack.items[stack.items.len - 1];
            const entry = aliases.getPtr(cur).?;
            if (entry.state == .done) {
                _ = stack.pop();
                continue;
            }
            entry.state = .visiting;
            const pushed = try push_alias_deps(gpa, entry.raw, aliases, diags, entry, &stack);
            if (pushed) continue;
            entry.resolved = try parse_type_expr(
                gpa,
                strings,
                ts,
                aliases,
                diags,
                entry.raw,
                entry.line,
                entry.col,
            );
            entry.state = .done;
            _ = stack.pop();
        }
    }
    assert(stack.items.len == 0);
}

fn push_alias_deps(
    gpa: Allocator,
    raw: []const u8,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
    owner: *const AliasEntry,
    stack: *std.ArrayList([]const u8),
) !bool {
    assert(owner.line >= 1);
    var toks = try lex_type_tokens(gpa, raw);
    defer toks.deinit(gpa);
    var pushed = false;
    for (toks.items) |tok| {
        const dep_name: ?[]const u8 = if (tok.kind == .alias_ref)
            tok.text
        else if (tok.kind == .ident and is_all_upper_ident(tok.text) and
            aliases.contains(tok.text))
            tok.text
        else
            null;
        const dn = dep_name orelse continue;
        const dep = aliases.getPtr(dn) orelse continue;
        if (dep.state == .unvisited) {
            try stack.append(gpa, dn);
            pushed = true;
        } else if (dep.state == .visiting) {
            try add_diag(
                gpa,
                diags,
                .cyclic_alias,
                owner.line,
                owner.col,
                "Cyclic type alias reference to '${s}'.",
                .{dn},
            );
            dep.resolved = none_type;
            dep.state = .done;
        }
    }
    assert(stack.items.len <= 1 << 16);
    return pushed;
}

// ============================================================ Iterative Unification

const UnifyPair = struct { a: TypeId, b: TypeId };

fn unify_types(
    gpa: Allocator,
    ts: *TypeStore,
    strings: *const intern.StringPool,
    diags: *std.ArrayList(Diagnostic),
    a0: TypeId,
    b0: TypeId,
    loc: SrcLoc,
    context: []const u8,
) !void {
    assert(a0 < ts.nodes.items.len and b0 < ts.nodes.items.len);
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
    assert(na != .meta_var and nb != .meta_var);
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
    assert(a < ts.nodes.items.len and b < ts.nodes.items.len);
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
    assert(fa.len <= 1 << 16 and fb.len <= 1 << 16);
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

fn find_field(fs: []const TypeField, name: StrId) ?TypeId {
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
    assert(a < ts.nodes.items.len and b < ts.nodes.items.len);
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

fn report_arity(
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

fn add_diag(
    gpa: Allocator,
    diags: *std.ArrayList(Diagnostic),
    code: DiagCode,
    line: u32,
    col: u32,
    comptime fmt: []const u8,
    args: anytype,
) !void {
    assert(line >= 1 and col >= 1);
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

fn loc_line(loc: SrcLoc) u32 {
    assert(loc.line_end >= loc.line_start or loc.line_end == 0);
    return if (loc.line_start > 0) loc.line_start else 1;
}

fn loc_col(loc: SrcLoc) u32 {
    assert(loc.col_start < 1 << 20);
    return if (loc.col_start > 0) loc.col_start else 1;
}

// ============================================================ Builtin Type Schemes

fn lookup_builtin_scheme(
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

// ============================================================ Iterative Expression Checker

const ScopeBinding = struct {
    name: StrId,
    ty: TypeId,
    is_scheme: bool = false,
};

const CheckFrameKind = enum(u8) {
    expr,
    def_check,
    except_update,
};

const CheckFrame = struct {
    kind: CheckFrameKind = .expr,
    node: NodeId = 0,
    def_id: DefId = 0,
    phase: u8 = 0,
    scope_mark: u32 = 0,
    val_mark: u32 = 0,
    aux_type: TypeId = none_type,
    idx: u32 = 0,
    at_type: TypeId = none_type,
};

const Checker = struct {
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    annots: []const RawAnnotation,
    diags: *std.ArrayList(Diagnostic),
    globals: std.AutoHashMapUnmanaged(StrId, ScopeBinding) = .empty,
    scope: std.ArrayList(ScopeBinding) = .empty,
    frames: std.ArrayList(CheckFrame) = .empty,
    vals: std.ArrayList(TypeId) = .empty,
    cur_at: TypeId = none_type,

    fn deinit(self: *Checker) void {
        assert(self.frames.items.len <= steps_max);
        assert(self.scope.items.len <= steps_max);
        self.globals.deinit(self.gpa);
        self.scope.deinit(self.gpa);
        self.frames.deinit(self.gpa);
        self.vals.deinit(self.gpa);
    }

    fn lookup_var(self: *Checker, name: StrId) !?TypeId {
        assert(name != invalid_str);
        assert(self.scope.items.len <= steps_max);
        var i: usize = self.scope.items.len;
        while (i > 0) {
            i -= 1;
            const b = self.scope.items[i];
            if (b.name == name) {
                return if (b.is_scheme) try self.ts.instantiate(self.gpa, b.ty) else b.ty;
            }
        }
        if (self.globals.get(name)) |g| {
            return if (g.is_scheme) try self.ts.instantiate(self.gpa, g.ty) else g.ty;
        }
        return lookup_builtin_scheme(self.gpa, self.strings, self.ts, self.strings.get(name));
    }

    fn find_annot_for(self: *const Checker, name: []const u8, line: u32) ?*const RawAnnotation {
        assert(name.len > 0);
        assert(self.annots.len <= 1 << 16);
        var best: ?*const RawAnnotation = null;
        for (self.annots) |*a| {
            if (a.kind != .type_annot) continue;
            if (!std.mem.eql(u8, a.target_name, name)) continue;
            if (line > 0 and a.target_line == line) return a;
            if (best == null) best = a;
        }
        return best;
    }

    fn declare_module(self: *Checker, mod_id: ModuleId) !void {
        const mod = self.store.modules.items[mod_id];
        assert(mod_id < self.store.modules.items.len);
        for (AstStore.get_slice(StrId, &self.store.str_ids, mod.variables)) |vid| {
            const vname = self.strings.get(vid);
            const ty = try self.annotated_or_fresh(vname, 0);
            try self.globals.put(self.gpa, vid, .{ .name = vid, .ty = ty });
        }
        for (AstStore.get_slice(ast.Param, &self.store.params, mod.constants)) |c| {
            const cname = self.strings.get(c.name);
            const ty = try self.annotated_or_fresh(cname, 0);
            try self.globals.put(self.gpa, c.name, .{
                .name = c.name,
                .ty = ty,
                .is_scheme = true,
            });
        }
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |did| {
            const def = self.store.defs.items[did];
            if (def.inst_id != ast.invalid_id) continue;
            const ty = try self.def_signature(def);
            try self.globals.put(self.gpa, def.name, .{
                .name = def.name,
                .ty = ty,
                .is_scheme = true,
            });
        }
        assert(self.globals.count() <= 1 << 16);
    }

    fn annotated_or_fresh(self: *Checker, name: []const u8, line: u32) !TypeId {
        assert(name.len > 0);
        assert(self.ts.nodes.items.len < none_type);
        if (self.find_annot_for(name, line)) |a| {
            return parse_type_expr(
                self.gpa,
                self.strings,
                self.ts,
                self.aliases,
                self.diags,
                a.type_text,
                a.line,
                a.col,
            );
        }
        return self.ts.fresh_meta(self.gpa);
    }

    fn def_signature(self: *Checker, def: ast.DefNode) !TypeId {
        const dname = self.strings.get(def.name);
        const params = AstStore.get_slice(ast.Param, &self.store.params, def.params);
        assert(dname.len > 0);
        assert(params.len <= 128);
        if (self.find_annot_for(dname, def.loc.line_start)) |a| {
            const ty = try parse_type_expr(
                self.gpa,
                self.strings,
                self.ts,
                self.aliases,
                self.diags,
                a.type_text,
                a.line,
                a.col,
            );
            const resolved = self.ts.find(ty);
            if (params.len > 0) {
                switch (self.ts.nodes.items[resolved]) {
                    .oper => |o| {
                        const ap = self.ts.get_ids(o.params);
                        if (ap.len != params.len) {
                            try report_arity(
                                self.gpa,
                                self.diags,
                                def.loc,
                                dname,
                                ap.len,
                                params.len,
                            );
                        }
                    },
                    .any => {},
                    else => {
                        try add_diag(
                            self.gpa,
                            self.diags,
                            .arity_mismatch,
                            loc_line(def.loc),
                            loc_col(def.loc),
                            "Operator '{s}' ({d} params) needs an operator type annotation.",
                            .{ dname, params.len },
                        );
                    },
                }
            }
            return ty;
        }
        if (params.len == 0) return self.ts.fresh_meta(self.gpa);
        const ptypes = try self.gpa.alloc(TypeId, params.len);
        defer self.gpa.free(ptypes);
        for (ptypes) |*pt| pt.* = try self.ts.fresh_meta(self.gpa);
        const ret = try self.ts.fresh_meta(self.gpa);
        return self.ts.add(self.gpa, .{ .oper = .{
            .params = try self.ts.add_ids(self.gpa, ptypes),
            .ret = ret,
        } });
    }

    fn check_module_defs(self: *Checker, mod_id: ModuleId) !u32 {
        const mod = self.store.modules.items[mod_id];
        assert(mod_id < self.store.modules.items.len);
        var checked: u32 = 0;
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |did| {
            const def = self.store.defs.items[did];
            if (def.inst_id != ast.invalid_id or def.body == ast.invalid_id) continue;
            const sig = if (self.globals.get(def.name)) |g|
                g.ty
            else
                try self.ts.fresh_meta(self.gpa);
            try self.run_def_check(did, sig);
            checked += 1;
        }
        for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |as| {
            if (as.body == ast.invalid_id) continue;
            const ty = try self.eval_expr_type(as.body);
            const bool_t = try self.ts.add(self.gpa, .bool_t);
            try self.unify(ty, bool_t, as.loc, "ASSUME");
        }
        assert(self.frames.items.len == 0);
        return checked;
    }

    fn run_def_check(self: *Checker, did: DefId, sig_ty: TypeId) !void {
        assert(did < self.store.defs.items.len);
        assert(self.frames.items.len == 0);
        self.vals.clearRetainingCapacity();
        self.scope.clearRetainingCapacity();
        try self.frames.append(self.gpa, .{
            .kind = .def_check,
            .def_id = did,
            .aux_type = sig_ty,
        });
        try self.drive_frames();
        self.vals.clearRetainingCapacity();
        self.scope.clearRetainingCapacity();
    }

    fn eval_expr_type(self: *Checker, root: NodeId) !TypeId {
        assert(root < self.store.nodes.items.len);
        assert(self.frames.items.len == 0);
        self.vals.clearRetainingCapacity();
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = root });
        try self.drive_frames();
        assert(self.vals.items.len == 1);
        return self.vals.pop().?;
    }

    fn drive_frames(self: *Checker) !void {
        assert(self.frames.items.len > 0);
        var steps: u32 = 0;
        while (self.frames.items.len > 0) : (steps += 1) {
            if (steps >= steps_max) break;
            const idx = self.frames.items.len - 1;
            switch (self.frames.items[idx].kind) {
                .def_check => try self.step_def_check(idx),
                .except_update => try self.step_except_update(idx),
                .expr => try self.step_expr(idx),
            }
        }
        assert(steps <= steps_max);
    }

    fn step_def_check(self: *Checker, idx: usize) !void {
        assert(idx < self.frames.items.len);
        const f = &self.frames.items[idx];
        const def = self.store.defs.items[f.def_id];
        assert(f.kind == .def_check);
        if (f.phase == 0) {
            f.scope_mark = @intCast(self.scope.items.len);
            const params = AstStore.get_slice(ast.Param, &self.store.params, def.params);
            const sig = self.ts.find(try self.ts.instantiate(self.gpa, f.aux_type));
            var ret_ty: TypeId = sig;
            if (self.ts.nodes.items[sig] == .oper) {
                const op_t = self.ts.nodes.items[sig].oper;
                const pt = self.ts.get_ids(op_t.params);
                ret_ty = op_t.ret;
                for (params, 0..) |prm, k| {
                    const p_ty = if (k < pt.len) pt[k] else try self.ts.fresh_meta(self.gpa);
                    try self.scope.append(self.gpa, .{ .name = prm.name, .ty = p_ty });
                }
            } else {
                for (params) |prm| {
                    const p_ty = try self.ts.fresh_meta(self.gpa);
                    try self.scope.append(self.gpa, .{ .name = prm.name, .ty = p_ty });
                }
            }
            f.aux_type = ret_ty;
            f.phase = 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = def.body });
            return;
        }
        const body_ty = self.vals.pop().?;
        const expected = f.aux_type;
        const smark = f.scope_mark;
        self.scope.shrinkRetainingCapacity(smark);
        _ = self.frames.pop();
        try unify_types(
            self.gpa,
            self.ts,
            self.strings,
            self.diags,
            body_ty,
            expected,
            def.loc,
            self.strings.get(def.name),
        );
    }

    fn step_expr(self: *Checker, idx: usize) !void {
        assert(idx < self.frames.items.len);
        const f = self.frames.items[idx];
        assert(f.node < self.store.nodes.items.len);
        const expr = self.store.nodes.items[f.node];
        switch (expr) {
            .bool_lit, .int_lit, .str_lit, .ident, .at_val => try self.step_leaf(expr),
            .op => |o| try self.step_op(idx, o.kind, o.args),
            .apply => |a| try self.step_apply(idx, a.op_name, a.args),
            .apply_expr => |ae| try self.step_apply_expr(idx, ae.callee, ae.args),
            .fcn_apply => |fa| try self.step_fcn_apply(idx, fa.fcn, fa.args),
            .field_access => |fa| try self.step_field_access(idx, fa.rec, fa.field),
            .if_expr => |ie| try self.step_if(idx, ie.cond, ie.then_br, ie.else_br),
            .case_expr => |ce| try self.step_case(idx, ce.arms, ce.other),
            .record => |r| try self.step_record(idx, r, false),
            .record_set => |r| try self.step_record(idx, r, true),
            .quant => |q| try self.step_bound_form(idx, q.bounds, q.body, .quant),
            .choose => |ch| try self.step_single_bound(idx, ch.bound, ch.body, .choose),
            .set_filter => |sf| try self.step_single_bound(idx, sf.bound, sf.pred, .set_filter),
            .set_map => |sm| try self.step_bound_form(idx, sm.bounds, sm.elem, .set_map),
            .fcn_def => |fd| try self.step_fcn_def(idx, fd.bounds, fd.body, fd.rec_name),
            .lambda => |lm| try self.step_lambda(idx, lm.params, lm.body),
            .let_in => |li| try self.step_let(idx, li.defs, li.body),
            .except => |ex| try self.step_except(idx, ex.base, ex.updates),
            .temporal_quant => |tq| try self.step_temporal_quant(idx, tq.names, tq.body),
            .label => |lb| {
                self.frames.items[idx].node = lb.body;
            },
            .subexpr => {
                _ = self.frames.pop();
                try self.vals.append(self.gpa, try self.ts.fresh_meta(self.gpa));
            },
        }
    }

    fn step_leaf(self: *Checker, expr: ast.Expr) !void {
        assert(self.frames.items.len > 0);
        _ = self.frames.pop();
        const ty: TypeId = switch (expr) {
            .bool_lit => try self.ts.add(self.gpa, .bool_t),
            .int_lit => try self.ts.add(self.gpa, .int),
            .str_lit => try self.ts.add(self.gpa, .str),
            .at_val => if (self.cur_at != none_type)
                self.cur_at
            else
                try self.ts.fresh_meta(self.gpa),
            .ident => |id| blk: {
                if (try self.lookup_var(id.name)) |t| {
                    const rt = self.ts.find(t);
                    // Nullary operator `() => T` used as identifier yields `T`.
                    if (self.ts.nodes.items[rt] == .oper) {
                        const o = self.ts.nodes.items[rt].oper;
                        if (o.params.len == 0) break :blk o.ret;
                    }
                    break :blk t;
                }
                break :blk try self.ts.fresh_meta(self.gpa);
            },
            else => unreachable,
        };
        assert(ty < self.ts.nodes.items.len);
        try self.vals.append(self.gpa, ty);
    }

    fn step_op(self: *Checker, idx: usize, kind: ast.OpKind, args_r: RangeSlice) !void {
        assert(idx < self.frames.items.len);
        const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            try self.push_children_rev(kids);
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + kids.len);
        const arg_tys = try self.gpa.dupe(TypeId, self.vals.items[base..]);
        defer self.gpa.free(arg_tys);
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
        const res = try self.check_op_kind(kind, arg_tys, loc);
        try self.vals.append(self.gpa, res);
    }

    fn check_op_kind(self: *Checker, kind: ast.OpKind, args: []const TypeId, loc: SrcLoc) !TypeId {
        assert(args.len <= 1 << 16);
        assert(self.ts.nodes.items.len < none_type);
        const int_t = try self.ts.add(self.gpa, .int);
        const bool_t = try self.ts.add(self.gpa, .bool_t);
        switch (kind) {
            .not_op,
            .and_op,
            .or_op,
            .imp,
            .eqv,
            .conj_list,
            .disj_list,
            .always,
            .eventually,
            .leads_to,
            .enabled,
            .guarantee,
            .cdot,
            => {
                for (args) |a| try self.unify(a, bool_t, loc, @tagName(kind));
                return bool_t;
            },
            .unchanged => return bool_t,
            .box_act, .angle_act => {
                if (args.len >= 1) try self.unify(args[0], bool_t, loc, @tagName(kind));
                return bool_t;
            },
            .wf, .sf => {
                if (args.len >= 2) try self.unify(args[1], bool_t, loc, @tagName(kind));
                return bool_t;
            },
            .eq, .ne => {
                if (args.len == 2) try self.unify(args[0], args[1], loc, "equality");
                return bool_t;
            },
            .lt, .le, .gt, .ge => {
                for (args) |a| try self.unify(a, int_t, loc, "comparison");
                return bool_t;
            },
            .neg, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => {
                for (args) |a| try self.unify(a, int_t, loc, "arithmetic");
                return int_t;
            },
            .div_real => return self.ts.add(self.gpa, .real),
            .dot_dot => {
                for (args) |a| try self.unify(a, int_t, loc, "..");
                return self.ts.add(self.gpa, .{ .set = int_t });
            },
            .prime => return if (args.len == 1) args[0] else self.ts.fresh_meta(self.gpa),
            else => return self.check_set_seq_op(kind, args, loc, bool_t),
        }
    }

    fn check_set_seq_op(
        self: *Checker,
        kind: ast.OpKind,
        args: []const TypeId,
        loc: SrcLoc,
        bool_t: TypeId,
    ) !TypeId {
        assert(args.len <= 1 << 16);
        assert(bool_t < self.ts.nodes.items.len);
        switch (kind) {
            .in_set, .not_in_set => {
                if (args.len == 2) {
                    const st = try self.ts.add(self.gpa, .{ .set = args[0] });
                    try self.unify(st, args[1], loc, "set membership");
                }
                return bool_t;
            },
            .subseteq => {
                if (args.len == 2) {
                    const elem = try self.ts.fresh_meta(self.gpa);
                    const st = try self.ts.add(self.gpa, .{ .set = elem });
                    try self.unify(args[0], st, loc, "\\subseteq");
                    try self.unify(args[1], st, loc, "\\subseteq");
                }
                return bool_t;
            },
            .cup, .cap, .set_diff => {
                const elem = try self.ts.fresh_meta(self.gpa);
                const st = try self.ts.add(self.gpa, .{ .set = elem });
                for (args) |a| try self.unify(a, st, loc, @tagName(kind));
                return st;
            },
            .powerset => {
                const elem = try self.ts.fresh_meta(self.gpa);
                const st = try self.ts.add(self.gpa, .{ .set = elem });
                if (args.len == 1) try self.unify(args[0], st, loc, "SUBSET");
                return self.ts.add(self.gpa, .{ .set = st });
            },
            .big_union => {
                const elem = try self.ts.fresh_meta(self.gpa);
                const inner = try self.ts.add(self.gpa, .{ .set = elem });
                const outer = try self.ts.add(self.gpa, .{ .set = inner });
                if (args.len == 1) try self.unify(args[0], outer, loc, "UNION");
                return inner;
            },
            .set_enum => {
                const elem = try self.ts.fresh_meta(self.gpa);
                for (args) |a| try self.unify(a, elem, loc, "set literal");
                return self.ts.add(self.gpa, .{ .set = elem });
            },
            else => return self.check_fcn_seq_op(kind, args, loc),
        }
    }

    fn check_fcn_seq_op(
        self: *Checker,
        kind: ast.OpKind,
        args: []const TypeId,
        loc: SrcLoc,
    ) !TypeId {
        assert(args.len <= 1 << 16);
        assert(self.ts.nodes.items.len < none_type);
        switch (kind) {
            .cross => {
                const elems = try self.gpa.alloc(TypeId, args.len);
                defer self.gpa.free(elems);
                for (args, 0..) |a, k| {
                    elems[k] = try self.ts.fresh_meta(self.gpa);
                    const st = try self.ts.add(self.gpa, .{ .set = elems[k] });
                    try self.unify(a, st, loc, "Cartesian product");
                }
                const tup = try self.ts.add(self.gpa, .{
                    .tuple = try self.ts.add_ids(self.gpa, elems),
                });
                return self.ts.add(self.gpa, .{ .set = tup });
            },
            .tuple => {
                if (args.len == 0) {
                    return self.ts.add(self.gpa, .{ .seq = try self.ts.fresh_meta(self.gpa) });
                }
                return self.ts.add(self.gpa, .{ .tuple = try self.ts.add_ids(self.gpa, args) });
            },
            .seq_cat => {
                const elem = try self.ts.fresh_meta(self.gpa);
                const sq = try self.ts.add(self.gpa, .{ .seq = elem });
                for (args) |a| try self.unify(a, sq, loc, "\\o");
                return sq;
            },
            .fcn_set => {
                const dom_e = try self.ts.fresh_meta(self.gpa);
                const cod_e = try self.ts.fresh_meta(self.gpa);
                if (args.len == 2) {
                    const ds = try self.ts.add(self.gpa, .{ .set = dom_e });
                    const cs = try self.ts.add(self.gpa, .{ .set = cod_e });
                    try self.unify(args[0], ds, loc, "[S -> T]");
                    try self.unify(args[1], cs, loc, "[S -> T]");
                }
                const ft = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom_e, .cod = cod_e } });
                return self.ts.add(self.gpa, .{ .set = ft });
            },
            .fcn_single => {
                const k = if (args.len >= 1) args[0] else try self.ts.fresh_meta(self.gpa);
                const v = if (args.len >= 2) args[1] else try self.ts.fresh_meta(self.gpa);
                return self.ts.add(self.gpa, .{ .fun = .{ .dom = k, .cod = v } });
            },
            .fcn_combine => {
                const dom = try self.ts.fresh_meta(self.gpa);
                const cod = try self.ts.fresh_meta(self.gpa);
                const ft = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom, .cod = cod } });
                for (args) |a| try self.unify(a, ft, loc, "@@");
                return ft;
            },
            .domain => return self.check_domain_op(args, loc),
            else => return self.ts.fresh_meta(self.gpa),
        }
    }

    fn check_domain_op(self: *Checker, args: []const TypeId, loc: SrcLoc) !TypeId {
        assert(args.len <= 16);
        assert(self.ts.nodes.items.len < none_type);
        if (args.len != 1) return self.ts.fresh_meta(self.gpa);
        const ft = self.ts.find(args[0]);
        return switch (self.ts.nodes.items[ft]) {
            .fun => |f| self.ts.add(self.gpa, .{ .set = f.dom }),
            .seq, .tuple => self.ts.add(self.gpa, .{ .set = try self.ts.add(self.gpa, .int) }),
            .record => self.ts.add(self.gpa, .{ .set = try self.ts.add(self.gpa, .str) }),
            .meta_var => blk: {
                const dom = try self.ts.fresh_meta(self.gpa);
                const cod = try self.ts.fresh_meta(self.gpa);
                const fun_t = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom, .cod = cod } });
                try self.unify(ft, fun_t, loc, "DOMAIN");
                break :blk self.ts.add(self.gpa, .{ .set = dom });
            },
            else => blk: {
                try add_diag(
                    self.gpa,
                    self.diags,
                    .type_mismatch,
                    loc_line(loc),
                    loc_col(loc),
                    "DOMAIN expects a function, sequence, tuple, or record.",
                    .{},
                );
                break :blk self.ts.add(self.gpa, .any);
            },
        };
    }

    fn step_apply(self: *Checker, idx: usize, op_name: StrId, args_r: RangeSlice) !void {
        assert(idx < self.frames.items.len);
        const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            try self.push_children_rev(kids);
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + kids.len);
        const arg_tys = try self.gpa.dupe(TypeId, self.vals.items[base..]);
        defer self.gpa.free(arg_tys);
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();

        const name_txt = self.strings.get(op_name);
        if (try self.check_variant_builtin(name_txt, kids, arg_tys, loc)) |vty| {
            try self.vals.append(self.gpa, vty);
            return;
        }
        const callee = (try self.lookup_var(op_name)) orelse {
            try self.vals.append(self.gpa, try self.ts.fresh_meta(self.gpa));
            return;
        };
        const res = try self.apply_callee_type(callee, arg_tys, loc, name_txt);
        try self.vals.append(self.gpa, res);
    }

    fn check_variant_builtin(
        self: *Checker,
        name: []const u8,
        arg_nodes: []const NodeId,
        arg_tys: []const TypeId,
        loc: SrcLoc,
    ) !?TypeId {
        assert(name.len > 0);
        assert(arg_nodes.len == arg_tys.len);
        const str_t = try self.ts.add(self.gpa, .str);
        if (std.mem.eql(u8, name, "Variant")) {
            if (arg_tys.len != 2) {
                try report_arity(self.gpa, self.diags, loc, "Variant", 2, arg_tys.len);
                return try self.ts.add(self.gpa, .any);
            }
            try self.unify(arg_tys[0], str_t, loc, "Variant tag");
            const tail = try self.ts.fresh_meta(self.gpa);
            if (self.store.nodes.items[arg_nodes[0]] == .str_lit) {
                const tag_sid = self.store.nodes.items[arg_nodes[0]].str_lit;
                const cs = try self.ts.add_fields(self.gpa, &.{
                    .{ .name = tag_sid, .ty = arg_tys[1] },
                });
                const vt: TypeNode = .{ .variant = .{ .cases = cs, .row_tail = tail } };
                return try self.ts.add(self.gpa, vt);
            }
            const empty = try self.ts.add_fields(self.gpa, &.{});
            return try self.ts.add(self.gpa, .{ .variant = .{ .cases = empty, .row_tail = tail } });
        }
        if (std.mem.eql(u8, name, "VariantTag")) {
            if (arg_tys.len != 1) {
                try report_arity(self.gpa, self.diags, loc, "VariantTag", 1, arg_tys.len);
                return str_t;
            }
            const v_t = try self.mk_open_variant(invalid_str, none_type);
            try self.unify(arg_tys[0], v_t, loc, "VariantTag");
            return str_t;
        }
        if (std.mem.eql(u8, name, "VariantGetUnsafe") or
            std.mem.eql(u8, name, "VariantGetOrElse") or
            std.mem.eql(u8, name, "VariantFilter"))
        {
            return try self.check_variant_extract(name, arg_nodes, arg_tys, loc, str_t);
        }
        return null;
    }

    fn check_variant_extract(
        self: *Checker,
        name: []const u8,
        arg_nodes: []const NodeId,
        arg_tys: []const TypeId,
        loc: SrcLoc,
        str_t: TypeId,
    ) !TypeId {
        assert(arg_nodes.len == arg_tys.len);
        const expected: usize = if (std.mem.eql(u8, name, "VariantGetOrElse")) 3 else 2;
        if (arg_tys.len != expected) {
            try report_arity(self.gpa, self.diags, loc, name, expected, arg_tys.len);
            return self.ts.add(self.gpa, .any);
        }
        try self.unify(arg_tys[0], str_t, loc, name);
        const payload = if (expected == 3) arg_tys[2] else try self.ts.fresh_meta(self.gpa);
        const tag_sid = if (self.store.nodes.items[arg_nodes[0]] == .str_lit)
            self.store.nodes.items[arg_nodes[0]].str_lit
        else
            invalid_str;
        const v_t = try self.mk_open_variant(tag_sid, payload);
        if (std.mem.eql(u8, name, "VariantFilter")) {
            try self.unify(arg_tys[1], try self.ts.add(self.gpa, .{ .set = v_t }), loc, name);
            return self.ts.add(self.gpa, .{ .set = payload });
        }
        try self.unify(arg_tys[1], v_t, loc, name);
        assert(payload < self.ts.nodes.items.len);
        return payload;
    }

    fn mk_open_variant(self: *Checker, tag_sid: StrId, payload: TypeId) !TypeId {
        assert(tag_sid == invalid_str or payload != none_type);
        const tail = try self.ts.fresh_meta(self.gpa);
        const cs = if (tag_sid != invalid_str)
            try self.ts.add_fields(self.gpa, &.{.{ .name = tag_sid, .ty = payload }})
        else
            try self.ts.add_fields(self.gpa, &.{});
        const out = try self.ts.add(self.gpa, .{ .variant = .{ .cases = cs, .row_tail = tail } });
        assert(out < self.ts.nodes.items.len);
        return out;
    }

    fn apply_callee_type(
        self: *Checker,
        callee0: TypeId,
        arg_tys: []const TypeId,
        loc: SrcLoc,
        name: []const u8,
    ) !TypeId {
        assert(name.len > 0);
        const callee = self.ts.find(callee0);
        assert(callee < self.ts.nodes.items.len);
        switch (self.ts.nodes.items[callee]) {
            .any => return self.ts.add(self.gpa, .any),
            .oper => |o| {
                const ps = self.ts.get_ids(o.params);
                if (ps.len != arg_tys.len) {
                    try report_arity(self.gpa, self.diags, loc, name, ps.len, arg_tys.len);
                    return o.ret;
                }
                for (ps, arg_tys) |p, a| try self.unify(a, p, loc, name);
                return o.ret;
            },
            .meta_var => {
                const ret = try self.ts.fresh_meta(self.gpa);
                const op_t = try self.ts.add(self.gpa, .{ .oper = .{
                    .params = try self.ts.add_ids(self.gpa, arg_tys),
                    .ret = ret,
                } });
                try self.unify(callee, op_t, loc, name);
                return ret;
            },
            else => {
                try add_diag(
                    self.gpa,
                    self.diags,
                    .type_mismatch,
                    loc_line(loc),
                    loc_col(loc),
                    "Cannot call non-operator '{s}'.",
                    .{name},
                );
                return self.ts.add(self.gpa, .any);
            },
        }
    }

    fn step_apply_expr(self: *Checker, idx: usize, callee: NodeId, args_r: RangeSlice) !void {
        assert(idx < self.frames.items.len);
        const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            try self.push_children_rev(kids);
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = callee });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + 1 + kids.len);
        const callee_ty = self.vals.items[base];
        const arg_tys = try self.gpa.dupe(TypeId, self.vals.items[base + 1 ..]);
        defer self.gpa.free(arg_tys);
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
        const res = try self.apply_callee_type(callee_ty, arg_tys, loc, "operator call");
        try self.vals.append(self.gpa, res);
    }

    fn step_fcn_apply(self: *Checker, idx: usize, fcn: NodeId, args_r: RangeSlice) !void {
        assert(idx < self.frames.items.len);
        const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            try self.push_children_rev(kids);
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = fcn });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + 1 + kids.len);
        const fcn_ty = self.ts.find(self.vals.items[base]);
        const key_ty = if (kids.len == 1)
            self.vals.items[base + 1]
        else
            try self.ts.add(self.gpa, .{
                .tuple = try self.ts.add_ids(self.gpa, self.vals.items[base + 1 ..]),
            });
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
        const res = try self.index_type(fcn_ty, key_ty, kids, loc);
        try self.vals.append(self.gpa, res);
    }

    fn index_type(
        self: *Checker,
        fcn_ty: TypeId,
        key_ty: TypeId,
        arg_nodes: []const NodeId,
        loc: SrcLoc,
    ) !TypeId {
        assert(fcn_ty < self.ts.nodes.items.len);
        assert(key_ty < self.ts.nodes.items.len);
        const int_t = try self.ts.add(self.gpa, .int);
        switch (self.ts.nodes.items[fcn_ty]) {
            .any => return self.ts.add(self.gpa, .any),
            .fun => |f| {
                try self.unify(key_ty, f.dom, loc, "function application");
                return f.cod;
            },
            .seq => |elem| {
                try self.unify(key_ty, int_t, loc, "sequence index");
                return elem;
            },
            .tuple => |r| {
                try self.unify(key_ty, int_t, loc, "tuple index");
                const elems = self.ts.get_ids(r);
                if (arg_nodes.len == 1 and self.store.nodes.items[arg_nodes[0]] == .int_lit) {
                    const k = self.store.nodes.items[arg_nodes[0]].int_lit;
                    if (k < 1 or k > @as(i64, @intCast(elems.len))) {
                        try add_diag(
                            self.gpa,
                            self.diags,
                            .index_out_of_bounds,
                            loc_line(loc),
                            loc_col(loc),
                            "Tuple index {d} out of bounds (1..{d}).",
                            .{ k, elems.len },
                        );
                        return self.ts.add(self.gpa, .any);
                    }
                    return elems[@intCast(k - 1)];
                }
                return if (elems.len > 0) elems[0] else self.ts.fresh_meta(self.gpa);
            },
            .record => |rec| {
                try self.unify(key_ty, try self.ts.add(self.gpa, .str), loc, "record index");
                if (arg_nodes.len == 1 and self.store.nodes.items[arg_nodes[0]] == .str_lit) {
                    const fsid = self.store.nodes.items[arg_nodes[0]].str_lit;
                    return self.lookup_record_field(fcn_ty, rec.fields, rec.row_tail, fsid, loc);
                }
                return self.ts.fresh_meta(self.gpa);
            },
            .meta_var => {
                const cod = try self.ts.fresh_meta(self.gpa);
                const ft = try self.ts.add(self.gpa, .{ .fun = .{ .dom = key_ty, .cod = cod } });
                try self.unify(fcn_ty, ft, loc, "function application");
                return cod;
            },
            else => {
                try add_diag(
                    self.gpa,
                    self.diags,
                    .type_mismatch,
                    loc_line(loc),
                    loc_col(loc),
                    "Cannot index into non-function/sequence/record value.",
                    .{},
                );
                return self.ts.add(self.gpa, .any);
            },
        }
    }

    fn lookup_record_field(
        self: *Checker,
        rec_ty: TypeId,
        fields_r: RangeSlice,
        row_tail: TypeId,
        field: StrId,
        loc: SrcLoc,
    ) !TypeId {
        assert(rec_ty < self.ts.nodes.items.len);
        assert(field != invalid_str);
        if (find_field(self.ts.get_fields(fields_r), field)) |ft| return ft;
        if (row_tail == none_type) {
            try add_diag(
                self.gpa,
                self.diags,
                .missing_field,
                loc_line(loc),
                loc_col(loc),
                "Record has no field '{s}'.",
                .{self.strings.get(field)},
            );
            return self.ts.add(self.gpa, .any);
        }
        const fty = try self.ts.fresh_meta(self.gpa);
        const new_tail = try self.ts.fresh_meta(self.gpa);
        const fs = try self.ts.add_fields(self.gpa, &.{.{ .name = field, .ty = fty }});
        const open_rec = try self.ts.add(self.gpa, .{
            .record = .{ .fields = fs, .row_tail = new_tail },
        });
        try self.unify(rec_ty, open_rec, loc, "field access");
        return fty;
    }

    fn step_field_access(self: *Checker, idx: usize, rec: NodeId, field: StrId) !void {
        assert(idx < self.frames.items.len);
        assert(field != invalid_str);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = rec });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const rec_ty = self.vals.pop().?;
        _ = self.frames.pop();
        const fty = try self.ts.fresh_meta(self.gpa);
        const tail = try self.ts.fresh_meta(self.gpa);
        const fs = try self.ts.add_fields(self.gpa, &.{.{ .name = field, .ty = fty }});
        const open_rec = try self.ts.add(self.gpa, .{
            .record = .{ .fields = fs, .row_tail = tail },
        });
        try self.unify(rec_ty, open_rec, loc, "field access");
        try self.vals.append(self.gpa, fty);
    }

    fn step_if(self: *Checker, idx: usize, cond: NodeId, then_br: NodeId, else_br: NodeId) !void {
        assert(idx < self.frames.items.len);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = else_br });
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = then_br });
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = cond });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + 3);
        const c_ty = self.vals.items[base];
        const t_ty = self.vals.items[base + 1];
        const e_ty = self.vals.items[base + 2];
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
        try self.unify(c_ty, try self.ts.add(self.gpa, .bool_t), loc, "IF condition");
        try self.unify(t_ty, e_ty, loc, "IF branches");
        try self.vals.append(self.gpa, t_ty);
    }

    fn step_case(self: *Checker, idx: usize, arms_r: RangeSlice, other: NodeId) !void {
        assert(idx < self.frames.items.len);
        const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            if (other != ast.invalid_id) {
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = other });
            }
            var i: usize = arms.len;
            while (i > 0) {
                i -= 1;
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = arms[i].body });
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = arms[i].guard });
            }
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        const has_other: usize = if (other != ast.invalid_id) 1 else 0;
        assert(self.vals.items.len == base + arms.len * 2 + has_other);
        const bool_t = try self.ts.add(self.gpa, .bool_t);
        const res = try self.ts.fresh_meta(self.gpa);
        var k: usize = 0;
        while (k < arms.len) : (k += 1) {
            try self.unify(self.vals.items[base + 2 * k], bool_t, loc, "CASE guard");
            try self.unify(self.vals.items[base + 2 * k + 1], res, loc, "CASE arm");
        }
        if (has_other == 1) {
            try self.unify(self.vals.items[base + arms.len * 2], res, loc, "CASE OTHER");
        }
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
        try self.vals.append(self.gpa, res);
    }

    fn step_record(self: *Checker, idx: usize, r: RangeSlice, is_set: bool) !void {
        assert(idx < self.frames.items.len);
        const fields = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            var i: usize = fields.len;
            while (i > 0) {
                i -= 1;
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = fields[i].node });
            }
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + fields.len);
        const fbuf = try self.gpa.alloc(TypeField, fields.len);
        defer self.gpa.free(fbuf);
        for (fields, 0..) |fn_node, k| {
            const vty = self.vals.items[base + k];
            if (is_set) {
                const elem = try self.ts.fresh_meta(self.gpa);
                try self.unify(vty, try self.ts.add(self.gpa, .{ .set = elem }), loc, "record set");
                fbuf[k] = .{ .name = fn_node.name, .ty = elem };
            } else {
                fbuf[k] = .{ .name = fn_node.name, .ty = vty };
            }
        }
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
        const rec_t = try self.ts.add(self.gpa, .{
            .record = .{ .fields = try self.ts.add_fields(self.gpa, fbuf), .row_tail = none_type },
        });
        const out = if (is_set) try self.ts.add(self.gpa, .{ .set = rec_t }) else rec_t;
        try self.vals.append(self.gpa, out);
    }

    const BoundKind = enum(u8) { quant, set_map, choose, set_filter };

    fn step_single_bound(
        self: *Checker,
        idx: usize,
        b: ast.Bound,
        body: NodeId,
        kind: BoundKind,
    ) !void {
        assert(idx < self.frames.items.len);
        assert(body < self.store.nodes.items.len);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
            if (b.set_node != ast.invalid_id) {
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = b.set_node });
            } else {
                try self.vals.append(self.gpa, try self.ts.add(self.gpa, .{
                    .set = try self.ts.fresh_meta(self.gpa),
                }));
            }
            return;
        }
        if (self.frames.items[idx].phase == 1) {
            const loc = self.store.locs.items[self.frames.items[idx].node];
            const set_ty = self.vals.pop().?;
            const elem_ty = try self.bind_one_bound(b, set_ty, loc);
            self.frames.items[idx].aux_type = elem_ty;
            self.frames.items[idx].phase = 2;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const body_ty = self.vals.pop().?;
        const elem_ty = self.frames.items[idx].aux_type;
        const smark = self.frames.items[idx].scope_mark;
        self.scope.shrinkRetainingCapacity(smark);
        _ = self.frames.pop();
        try self.unify(body_ty, try self.ts.add(self.gpa, .bool_t), loc, @tagName(kind));
        const res = if (kind == .set_filter)
            try self.ts.add(self.gpa, .{ .set = elem_ty })
        else
            elem_ty;
        try self.vals.append(self.gpa, res);
    }

    fn step_bound_form(
        self: *Checker,
        idx: usize,
        bounds_r: RangeSlice,
        body: NodeId,
        kind: BoundKind,
    ) !void {
        assert(idx < self.frames.items.len);
        assert(body < self.store.nodes.items.len);
        const bounds = AstStore.get_slice(ast.Bound, &self.store.bounds, bounds_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            var i: usize = bounds.len;
            while (i > 0) {
                i -= 1;
                if (bounds[i].set_node != ast.invalid_id) {
                    const bn = bounds[i].set_node;
                    try self.frames.append(self.gpa, .{ .kind = .expr, .node = bn });
                } else {
                    try self.vals.append(self.gpa, try self.ts.add(self.gpa, .{
                        .set = try self.ts.fresh_meta(self.gpa),
                    }));
                }
            }
            return;
        }
        if (self.frames.items[idx].phase == 1) {
            const loc = self.store.locs.items[self.frames.items[idx].node];
            const base = self.frames.items[idx].val_mark;
            assert(self.vals.items.len == base + bounds.len);
            for (bounds, 0..) |b, k| {
                _ = try self.bind_one_bound(b, self.vals.items[base + k], loc);
            }
            self.vals.shrinkRetainingCapacity(base);
            self.frames.items[idx].phase = 2;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const body_ty = self.vals.pop().?;
        self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
        _ = self.frames.pop();
        if (kind == .quant) {
            const bool_t = try self.ts.add(self.gpa, .bool_t);
            try self.unify(body_ty, bool_t, loc, "quantifier body");
            try self.vals.append(self.gpa, bool_t);
        } else {
            try self.vals.append(self.gpa, try self.ts.add(self.gpa, .{ .set = body_ty }));
        }
    }

    fn step_fcn_def(
        self: *Checker,
        idx: usize,
        bounds_r: RangeSlice,
        body: NodeId,
        rec_name: StrId,
    ) !void {
        assert(idx < self.frames.items.len);
        assert(body < self.store.nodes.items.len);
        const bounds = AstStore.get_slice(ast.Bound, &self.store.bounds, bounds_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            var i: usize = bounds.len;
            while (i > 0) {
                i -= 1;
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = bounds[i].set_node });
            }
            return;
        }
        if (self.frames.items[idx].phase == 1) {
            const loc = self.store.locs.items[self.frames.items[idx].node];
            const base = self.frames.items[idx].val_mark;
            assert(self.vals.items.len == base + bounds.len);
            var dom_elems: std.ArrayList(TypeId) = .empty;
            defer dom_elems.deinit(self.gpa);
            for (bounds, 0..) |b, k| {
                const et = try self.bind_one_bound(b, self.vals.items[base + k], loc);
                const names = AstStore.get_slice(StrId, &self.store.str_ids, b.names);
                if (b.is_tuple) {
                    try dom_elems.append(self.gpa, et);
                } else {
                    for (names) |_| try dom_elems.append(self.gpa, et);
                }
            }
            self.vals.shrinkRetainingCapacity(base);
            const dom_ty = if (dom_elems.items.len == 1)
                dom_elems.items[0]
            else
                try self.ts.add(self.gpa, .{
                    .tuple = try self.ts.add_ids(self.gpa, dom_elems.items),
                });
            const cod_ty = try self.ts.fresh_meta(self.gpa);
            const fcn_ty = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom_ty, .cod = cod_ty } });
            if (rec_name != invalid_str) {
                try self.scope.append(self.gpa, .{ .name = rec_name, .ty = fcn_ty });
            }
            self.frames.items[idx].aux_type = fcn_ty;
            self.frames.items[idx].phase = 2;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const body_ty = self.vals.pop().?;
        const fcn_ty = self.frames.items[idx].aux_type;
        self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
        _ = self.frames.pop();
        try self.unify(body_ty, self.ts.nodes.items[fcn_ty].fun.cod, loc, "function body");
        try self.vals.append(self.gpa, fcn_ty);
    }

    fn bind_one_bound(self: *Checker, b: ast.Bound, set_ty: TypeId, loc: SrcLoc) !TypeId {
        const names = AstStore.get_slice(StrId, &self.store.str_ids, b.names);
        assert(names.len > 0);
        if (b.is_tuple) {
            const etys = try self.gpa.alloc(TypeId, names.len);
            defer self.gpa.free(etys);
            for (names, 0..) |nm, k| {
                etys[k] = try self.ts.fresh_meta(self.gpa);
                try self.scope.append(self.gpa, .{ .name = nm, .ty = etys[k] });
            }
            const t_ids = try self.ts.add_ids(self.gpa, etys);
            const tup = try self.ts.add(self.gpa, .{ .tuple = t_ids });
            try self.unify(set_ty, try self.ts.add(self.gpa, .{ .set = tup }), loc, "tuple bound");
            return tup;
        }
        const elem = try self.ts.fresh_meta(self.gpa);
        try self.unify(set_ty, try self.ts.add(self.gpa, .{ .set = elem }), loc, "bound domain");
        for (names) |nm| {
            try self.scope.append(self.gpa, .{ .name = nm, .ty = elem });
        }
        assert(elem < self.ts.nodes.items.len);
        return elem;
    }

    fn step_lambda(self: *Checker, idx: usize, params_r: RangeSlice, body: NodeId) !void {
        assert(idx < self.frames.items.len);
        assert(body < self.store.nodes.items.len);
        const names = AstStore.get_slice(StrId, &self.store.str_ids, params_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
            const ptypes = try self.gpa.alloc(TypeId, names.len);
            defer self.gpa.free(ptypes);
            for (names, 0..) |nm, k| {
                ptypes[k] = try self.ts.fresh_meta(self.gpa);
                try self.scope.append(self.gpa, .{ .name = nm, .ty = ptypes[k] });
            }
            const ret = try self.ts.fresh_meta(self.gpa);
            self.frames.items[idx].aux_type = try self.ts.add(self.gpa, .{
                .oper = .{ .params = try self.ts.add_ids(self.gpa, ptypes), .ret = ret },
            });
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const body_ty = self.vals.pop().?;
        const op_ty = self.frames.items[idx].aux_type;
        self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
        _ = self.frames.pop();
        try self.unify(body_ty, self.ts.nodes.items[op_ty].oper.ret, loc, "LAMBDA");
        try self.vals.append(self.gpa, op_ty);
    }

    fn step_let(self: *Checker, idx: usize, defs_r: RangeSlice, body: NodeId) !void {
        assert(idx < self.frames.items.len);
        assert(body < self.store.nodes.items.len);
        const defs = AstStore.get_slice(DefId, &self.store.def_ids, defs_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
            const sigs = try self.gpa.alloc(TypeId, defs.len);
            defer self.gpa.free(sigs);
            for (defs, 0..) |did, k| {
                const def = self.store.defs.items[did];
                sigs[k] = try self.def_signature(def);
                try self.scope.append(self.gpa, .{
                    .name = def.name,
                    .ty = sigs[k],
                    .is_scheme = true,
                });
            }
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
            var i: usize = defs.len;
            while (i > 0) {
                i -= 1;
                const def = self.store.defs.items[defs[i]];
                if (def.body != ast.invalid_id) {
                    try self.frames.append(self.gpa, .{
                        .kind = .def_check,
                        .def_id = defs[i],
                        .aux_type = sigs[i],
                    });
                }
            }
            return;
        }
        self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
        _ = self.frames.pop();
    }

    fn step_except(self: *Checker, idx: usize, base: NodeId, updates_r: RangeSlice) !void {
        assert(idx < self.frames.items.len);
        assert(base < self.store.nodes.items.len);
        const updates = AstStore.get_slice(
            ast.ExceptUpdate,
            &self.store.except_updates,
            updates_r,
        );
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = base });
            return;
        }
        if (self.frames.items[idx].phase == 1) {
            const base_ty = self.vals.pop().?;
            self.frames.items[idx].aux_type = base_ty;
            self.frames.items[idx].phase = 2;
            var i: usize = updates.len;
            while (i > 0) {
                i -= 1;
                try self.frames.append(self.gpa, .{
                    .kind = .except_update,
                    .node = self.frames.items[idx].node,
                    .aux_type = base_ty,
                    .idx = @intCast(i),
                    .at_type = self.cur_at,
                });
            }
            return;
        }
        const base_ty = self.frames.items[idx].aux_type;
        _ = self.frames.pop();
        try self.vals.append(self.gpa, base_ty);
    }

    fn step_except_update(self: *Checker, idx: usize) !void {
        assert(idx < self.frames.items.len);
        const f = self.frames.items[idx];
        assert(f.kind == .except_update);
        const ex = self.store.nodes.items[f.node].except;
        const updates = AstStore.get_slice(
            ast.ExceptUpdate,
            &self.store.except_updates,
            ex.updates,
        );
        const upd = updates[f.idx];
        const path = AstStore.get_slice(ast.ExceptPathElem, &self.store.except_paths, upd.path);
        const loc = self.store.locs.items[f.node];
        if (f.phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
            var i: usize = path.len;
            while (i > 0) {
                i -= 1;
                if (!path[i].is_field and path[i].key_node != ast.invalid_id) {
                    try self.frames.append(self.gpa, .{ .kind = .expr, .node = path[i].key_node });
                }
            }
            return;
        }
        if (f.phase == 1) {
            const base_v = self.frames.items[idx].val_mark;
            var cur_ty = self.ts.find(f.aux_type);
            var vi: usize = base_v;
            for (path) |pe| {
                cur_ty = try self.walk_except_elem(cur_ty, pe, &vi, loc);
            }
            self.vals.shrinkRetainingCapacity(base_v);
            self.frames.items[idx].aux_type = cur_ty;
            self.frames.items[idx].at_type = self.cur_at;
            self.cur_at = cur_ty;
            self.frames.items[idx].phase = 2;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = upd.value });
            return;
        }
        const val_ty = self.vals.pop().?;
        const slot_ty = self.frames.items[idx].aux_type;
        self.cur_at = self.frames.items[idx].at_type;
        _ = self.frames.pop();
        try self.unify(val_ty, slot_ty, loc, "EXCEPT value");
    }

    fn walk_except_elem(
        self: *Checker,
        cur_ty0: TypeId,
        pe: ast.ExceptPathElem,
        vi: *usize,
        loc: SrcLoc,
    ) !TypeId {
        const cur_ty = self.ts.find(cur_ty0);
        assert(cur_ty < self.ts.nodes.items.len);
        if (pe.is_field) {
            const fty = try self.ts.fresh_meta(self.gpa);
            const tail = try self.ts.fresh_meta(self.gpa);
            const fs = try self.ts.add_fields(self.gpa, &.{.{ .name = pe.field_name, .ty = fty }});
            const open_rec = try self.ts.add(self.gpa, .{
                .record = .{ .fields = fs, .row_tail = tail },
            });
            try self.unify(cur_ty, open_rec, loc, "EXCEPT field");
            return fty;
        }
        const key_ty = if (pe.key_node != ast.invalid_id) blk: {
            const kt = self.vals.items[vi.*];
            vi.* += 1;
            break :blk kt;
        } else try self.ts.fresh_meta(self.gpa);
        const nodes = if (pe.key_node != ast.invalid_id)
            &[_]NodeId{pe.key_node}
        else
            &[_]NodeId{};
        return self.index_type(cur_ty, key_ty, nodes, loc);
    }

    fn step_temporal_quant(self: *Checker, idx: usize, names_r: RangeSlice, body: NodeId) !void {
        assert(idx < self.frames.items.len);
        assert(body < self.store.nodes.items.len);
        const names = AstStore.get_slice(StrId, &self.store.str_ids, names_r);
        if (self.frames.items[idx].phase == 0) {
            self.frames.items[idx].phase = 1;
            self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
            for (names) |nm| {
                try self.scope.append(self.gpa, .{
                    .name = nm,
                    .ty = try self.ts.fresh_meta(self.gpa),
                });
            }
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
            return;
        }
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const body_ty = self.vals.pop().?;
        self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
        _ = self.frames.pop();
        const bool_t = try self.ts.add(self.gpa, .bool_t);
        try self.unify(body_ty, bool_t, loc, "temporal quantifier");
        try self.vals.append(self.gpa, bool_t);
    }

    fn push_children_rev(self: *Checker, kids: []const NodeId) !void {
        assert(kids.len <= 1 << 16);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = kids[i] });
        }
        assert(self.frames.items.len <= steps_max);
    }

    fn unify(self: *Checker, a: TypeId, b: TypeId, loc: SrcLoc, ctx: []const u8) !void {
        assert(a < self.ts.nodes.items.len and b < self.ts.nodes.items.len);
        assert(ctx.len > 0);
        return unify_types(self.gpa, self.ts, self.strings, self.diags, a, b, loc, ctx);
    }
};

// ============================================================ Public Entry Points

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
        try add_diag(
            gpa,
            &res.diagnostics,
            .parse_error,
            if (pdiag.line > 0) pdiag.line else 1,
            if (pdiag.column > 0) pdiag.column else 1,
            "Parse error: {s}.",
            .{@errorName(e)},
        );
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
        try add_diag(
            gpa,
            &res.diagnostics,
            .parse_error,
            if (ldiag.line > 0) ldiag.line else 1,
            if (ldiag.column > 0) ldiag.column else 1,
            "Module load error: {s}.",
            .{@errorName(e)},
        );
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
    try append_json_str(gpa, &out, file_label);
    const counts = try std.fmt.allocPrint(
        gpa,
        ",\"checked_defs\":{d},\"aliases\":{d},\"errors\":{d},\"var_types\":{{",
        .{ res.checked_defs, res.alias_count, res.error_count() },
    );
    defer gpa.free(counts);
    try out.appendSlice(gpa, counts);
    for (res.var_types.items, 0..) |vt, k| {
        if (k > 0) try out.append(gpa, ',');
        try append_json_str(gpa, &out, vt.name);
        try out.append(gpa, ':');
        try append_json_str(gpa, &out, vt.type_str);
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
        try append_json_str(gpa, &out, d.message);
        try out.append(gpa, '}');
    }
    try out.appendSlice(gpa, "]}\n");
    return out.toOwnedSlice(gpa);
}

fn append_json_str(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    assert(s.len <= 1 << 24);
    assert(out.items.len <= 1 << 28);
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

// ============================================================ Unit tests

const testing = std.testing;

test "typecheck: full Snowcat TS 1.2 grammar with aliases, row records, and variants" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE SnowcatValid ----
        \\EXTENDS Integers, Sequences, Apalache, Variants, Option
        \\(*
        \\  @typeAlias: pid = PID;
        \\  @typeAlias: entry = {
        \\    // numeric id
        \\    id: Int,
        \\    tag: Str
        \\  };
        \\  @typeAlias: msg = Ping(Int) | Pong({ ok: Bool, id: Int });
        \\*)
        \\Typedefs == TRUE
        \\
        \\CONSTANTS
        \\  \* @type: Set($pid);
        \\  Procs
        \\
        \\VARIABLES
        \\  \* @type: $pid -> Int;
        \\  clock,
        \\  \* @type: Set($msg);
        \\  msgs,
        \\  \* @type: Seq($entry);
        \\  log,
        \\  \* @type: Some(Int) | None(UNIT);
        \\  leader
        \\
        \\\* @type: ({ id: Int, a }) => Int;
        \\GetId(r) == r.id
        \\
        \\\* @type: (Int, Str) => <<Int, Str>>;
        \\MkPair(n, s) == <<n, s>>
        \\
        \\Init ==
        \\  /\ clock := [p \in Procs |-> 0]
        \\  /\ msgs := { Variant("Ping", 1), Variant("Pong", [ok |-> TRUE, id |-> 2]) }
        \\  /\ log := <<[id |-> 1, tag |-> "init"]>>
        \\  /\ leader := Some(1)
        \\
        \\Next ==
        \\  /\ \E p \in Procs :
        \\       clock' := [clock EXCEPT ![p] = @ + 1]
        \\  /\ msgs' := msgs \cup { Variant("Ping", GetId(Head(log))) }
        \\  /\ log' := Append(log, [id |-> 2, tag |-> "step"])
        \\  /\ leader' := OptionMap(LAMBDA x : x + 1, leader)
        \\
        \\Inv ==
        \\  /\ ApaFoldSet(LAMBDA acc, x : acc + x, 0, VariantFilter("Ping", msgs)) >= 0
        \\  /\ OptionGetOrElse(leader, 0) >= 0
        \\  /\ MkPair(1, "a")[1] = 1
        \\====
    ;
    var res = try check_source(gpa, spec);
    defer res.deinit(gpa);
    try testing.expect(!res.has_errors());
    try testing.expectEqual(@as(u32, 3), res.alias_count);
    try testing.expectEqual(@as(usize, 4), res.var_types.items.len);

    const js = try format_json(gpa, "SnowcatValid.tla", &res);
    defer gpa.free(js);
    try testing.expect(std.mem.indexOf(u8, js, "\"ok\":true") != null);
}

test "typecheck: detects type mismatch, missing field, arity mismatch, undeclared alias" {
    const gpa = testing.allocator;
    const bad =
        \\---- MODULE SnowcatBad ----
        \\EXTENDS Integers
        \\VARIABLES
        \\  \* @type: Int;
        \\  x,
        \\  \* @type: $missingAlias;
        \\  bad_alias,
        \\  \* @type: { a: Int, b: Str };
        \\  rec
        \\
        \\\* @type: (Int, Int) => Int;
        \\Add(p, q) == p + q
        \\
        \\BadArithmetic == x + "not_an_int"
        \\BadField == rec.nonexistent
        \\BadArity == Add(1)
        \\BadPrime == x' = "oops"
        \\====
    ;
    var res = try check_source(gpa, bad);
    defer res.deinit(gpa);
    try testing.expect(res.has_errors());

    var saw_alias = false;
    var saw_mismatch = false;
    var saw_field = false;
    var saw_arity = false;
    for (res.diagnostics.items) |d| {
        if (d.code == .undeclared_alias) saw_alias = true;
        if (d.code == .type_mismatch) saw_mismatch = true;
        if (d.code == .missing_field) saw_field = true;
        if (d.code == .arity_mismatch) saw_arity = true;
    }
    try testing.expect(saw_alias);
    try testing.expect(saw_mismatch);
    try testing.expect(saw_field);
    try testing.expect(saw_arity);

    const txt = try format_text(gpa, "SnowcatBad.tla", &res);
    defer gpa.free(txt);
    try testing.expect(std.mem.indexOf(u8, txt, "SnowcatBad.tla:") != null);
}

test "typecheck: detects closed variant tag mismatch and tuple out-of-bounds" {
    const gpa = testing.allocator;
    const bad =
        \\---- MODULE VariantBad ----
        \\EXTENDS Variants
        \\VARIABLE
        \\  \* @type: A(Int) | B(Str);
        \\  v,
        \\  \* @type: <<Int, Str>>;
        \\  pair
        \\Init ==
        \\  /\ v = Variant("C", 1)
        \\  /\ pair[3] = 0
        \\====
    ;
    var res = try check_source(gpa, bad);
    defer res.deinit(gpa);
    var saw_variant = false;
    var saw_oob = false;
    for (res.diagnostics.items) |d| {
        if (d.code == .variant_mismatch) saw_variant = true;
        if (d.code == .index_out_of_bounds) saw_oob = true;
    }
    try testing.expect(saw_variant);
    try testing.expect(saw_oob);
}

test "typecheck: supports legacy TS 1 record syntax [f: T] and LET annotations" {
    const gpa = testing.allocator;
    const spec =
        \\---- MODULE LegacyRec ----
        \\EXTENDS Integers
        \\VARIABLE
        \\  \* @type: [ a: Int, b: Bool ];
        \\  r
        \\Init ==
        \\  LET \* @type: Int => Int;
        \\      Inc(n) == n + 1
        \\  IN r = [a |-> Inc(0), b |-> TRUE]
        \\====
    ;
    var res = try check_source(gpa, spec);
    defer res.deinit(gpa);
    try testing.expect(!res.has_errors());
}
