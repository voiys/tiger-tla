//! Specification mutation testing engine (`ttla mutate`) and shared AST/source-span utilities.
//!
//! Mutates model actions, guards, arithmetic, Next disjuncts, primed updates, and fairness
//! clauses (never invariants/properties themselves) using exact token/byte source spans, then
//! checks every mutant through `pipeline.check_buffers` to measure invariant/property strength.
//!
//! All AST traversals and definition reachability walks use explicit bounded worklists (zero
//! runtime recursion).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const bundled = @import("bundled.zig");
const cfg_parser = @import("cfg_parser.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const invalid_id = ast.invalid_id;

pub const exit_usage: u8 = 1;
pub const exit_gate_failed: u8 = 24;
pub const walk_steps_max: u32 = 1 << 20;
pub const mutants_hard_cap: u32 = 4096;
pub const default_max_mutants: u32 = 128;
pub const cfg_size_max: u32 = 1 << 20;
const snippet_max: usize = 72;
pub const workers_max: u32 = 1024;

comptime {
    assert(exit_gate_failed >= 10);
    assert(default_max_mutants <= mutants_hard_cap);
}

// ==================================================================== shared source & span utils

pub const ByteSpan = struct {
    start: u32,
    end: u32,
};

pub const ResolvedPaths = struct {
    spec_path: []u8,
    config_path: []u8,

    pub fn deinit(self: *ResolvedPaths, gpa: Allocator) void {
        assert(self.spec_path.len > 0);
        assert(self.config_path.len > 0);
        gpa.free(self.spec_path);
        gpa.free(self.config_path);
        self.* = undefined;
    }
};

/// `Foo` -> `Foo.tla`; config defaults to `Foo.cfg` next to spec.
pub fn resolve_spec_paths(gpa: Allocator, spec: []const u8, config: ?[]const u8) !ResolvedPaths {
    assert(spec.len > 0);
    if (config) |c| assert(c.len > 0);
    const spec_path = if (std.mem.endsWith(u8, spec, ".tla"))
        try gpa.dupe(u8, spec)
    else
        try std.mem.concat(gpa, u8, &.{ spec, ".tla" });
    errdefer gpa.free(spec_path);
    const config_path = if (config) |c|
        (if (std.mem.endsWith(u8, c, ".cfg"))
            try gpa.dupe(u8, c)
        else
            try std.mem.concat(gpa, u8, &.{ c, ".cfg" }))
    else
        try std.mem.concat(gpa, u8, &.{ spec_path[0 .. spec_path.len - ".tla".len], ".cfg" });
    return .{ .spec_path = spec_path, .config_path = config_path };
}

/// Maps 1-based `(line, col)` coordinates (using TLC's exact tab/UTF-16 column rules) to bytes.
pub const LineIndex = struct {
    source: []const u8 = "",
    line_starts: std.ArrayList(u32) = .empty,

    pub fn init(gpa: Allocator, source: []const u8) !LineIndex {
        assert(source.len <= lexer.source_size_max);
        var idx: LineIndex = .{ .source = source };
        errdefer idx.deinit(gpa);
        try idx.line_starts.append(gpa, 0);
        for (source, 0..) |b, i| {
            if (b == '\n') try idx.line_starts.append(gpa, @intCast(i + 1));
        }
        assert(idx.line_starts.items.len >= 1);
        return idx;
    }

    pub fn deinit(self: *LineIndex, gpa: Allocator) void {
        assert(self.source.len <= lexer.source_size_max);
        assert(self.line_starts.items.len <= self.source.len + 1);
        self.line_starts.deinit(gpa);
        self.* = .{};
    }

    fn line_bounds(self: *const LineIndex, line: u32) ?ByteSpan {
        assert(self.line_starts.items.len >= 1);
        assert(self.source.len <= lexer.source_size_max);
        if (line == 0 or line > self.line_starts.items.len) return null;
        const start = self.line_starts.items[line - 1];
        const end: u32 = if (line < self.line_starts.items.len)
            self.line_starts.items[line]
        else
            @intCast(self.source.len);
        return .{ .start = start, .end = end };
    }

    /// Exact byte offset where 1-based `(line, col)` starts.
    pub fn byte_start(self: *const LineIndex, line: u32, col: u32) ?u32 {
        assert(self.line_starts.items.len >= 1);
        if (col == 0) return null;
        const lb = self.line_bounds(line) orelse return null;
        var pos = lb.start;
        var c: u32 = 1;
        while (pos < lb.end and c < col) {
            step_char(self.source, lb.end, &pos, &c);
        }
        assert(pos <= lb.end);
        return pos;
    }

    /// Exact exclusive byte offset right after 1-based inclusive `(line, col_end)`.
    pub fn byte_end(self: *const LineIndex, line: u32, col_end: u32) ?u32 {
        assert(self.line_starts.items.len >= 1);
        if (col_end == 0) return null;
        const lb = self.line_bounds(line) orelse return null;
        var pos = lb.start;
        var c: u32 = 1;
        while (pos < lb.end and c <= col_end) {
            if (self.source[pos] == '\n') break;
            step_char(self.source, lb.end, &pos, &c);
        }
        assert(pos <= lb.end);
        return pos;
    }

    pub fn span_of(self: *const LineIndex, loc: ast.SrcLoc) ?ByteSpan {
        assert(self.line_starts.items.len >= 1);
        if (loc.line_start == 0 or loc.line_end < loc.line_start) return null;
        const s = self.byte_start(loc.line_start, loc.col_start) orelse return null;
        const e = self.byte_end(loc.line_end, loc.col_end) orelse return null;
        if (s > e or e > self.source.len) return null;
        assert(s <= e);
        return .{ .start = s, .end = e };
    }

    pub fn line_col_of(self: *const LineIndex, byte_offset: u32) struct { line: u32, col: u32 } {
        assert(self.line_starts.items.len >= 1);
        assert(byte_offset <= self.source.len);
        var lo: usize = 0;
        var hi: usize = self.line_starts.items.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.line_starts.items[mid] <= byte_offset) lo = mid else hi = mid;
        }
        const line: u32 = @intCast(lo + 1);
        var pos = self.line_starts.items[lo];
        var col: u32 = 1;
        while (pos < byte_offset) {
            step_char(self.source, byte_offset, &pos, &col);
        }
        assert(line >= 1 and col >= 1);
        return .{ .line = line, .col = col };
    }
};

fn step_char(src: []const u8, limit: u32, pos: *u32, col: *u32) void {
    assert(pos.* < limit);
    assert(limit <= src.len);
    const b = src[pos.*];
    pos.* += 1;
    if (b == '\t') {
        col.* += 8 - (col.* - 1) % 8;
        return;
    }
    while (pos.* < limit and (src[pos.*] & 0xC0) == 0x80) : (pos.* += 1) {}
    col.* += if (b >= 0xF0) @as(u32, 2) else 1;
}

/// Finds an operator token strictly between `left_loc` and `right_loc` whose text equals `op`.
pub fn find_op_token_between(
    tokens: []const lexer.Token,
    idx: *const LineIndex,
    left_loc: ast.SrcLoc,
    right_loc: ast.SrcLoc,
    expected_op: []const u8,
) ?ByteSpan {
    assert(tokens.len > 0);
    assert(expected_op.len > 0);
    const left_end = idx.byte_end(left_loc.line_end, left_loc.col_end) orelse return null;
    const right_start = idx.byte_start(right_loc.line_start, right_loc.col_start) orelse
        return null;
    if (left_end > right_start) return null;
    for (tokens) |tok| {
        if (tok.kind == .eof) break;
        if (tok.line < left_loc.line_end) continue;
        if (tok.line > right_loc.line_start) break;
        if (tok.kind != .op or !tok.is(expected_op)) continue;
        const ts = idx.byte_start(tok.line, tok.col) orelse continue;
        const te = idx.byte_end(tok.line, tok.col_end) orelse continue;
        if (ts >= left_end and te <= right_start and ts < te) {
            return .{ .start = ts, .end = te };
        }
    }
    return null;
}

pub fn splice_source(
    gpa: Allocator,
    src: []const u8,
    start: u32,
    end: u32,
    repl: []const u8,
) ![]u8 {
    assert(start <= end);
    assert(end <= src.len);
    const out = try gpa.alloc(u8, start + repl.len + (src.len - end));
    @memcpy(out[0..start], src[0..start]);
    @memcpy(out[start .. start + repl.len], repl);
    @memcpy(out[start + repl.len ..], src[end..]);
    return out;
}

/// Wraps `expr_text` with `prefix` and `suffix` without breaking TLA+ bullet-list alignment.
pub fn wrap_expr_preserving_cols(
    gpa: Allocator,
    prefix: []const u8,
    expr_text: []const u8,
    suffix: []const u8,
    loc: ast.SrcLoc,
) ![]u8 {
    assert(expr_text.len > 0);
    assert(loc.col_start >= 1);
    if (loc.line_start == loc.line_end) {
        return std.mem.concat(gpa, u8, &.{ prefix, expr_text, suffix });
    }
    const pad_len: usize = @min(@as(usize, loc.col_start - 1), 256);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, prefix);
    try out.append(gpa, '\n');
    try out.appendNTimes(gpa, ' ', pad_len);
    try out.appendSlice(gpa, expr_text);
    try out.append(gpa, '\n');
    try out.appendNTimes(gpa, ' ', pad_len);
    try out.appendSlice(gpa, suffix);
    return out.toOwnedSlice(gpa);
}

/// Inserts a TLA+ definition line directly before the root module's closing `====`.
pub fn inject_def_before_end(gpa: Allocator, root_src: []const u8, def_line: []const u8) ![]u8 {
    assert(root_src.len > 0);
    assert(def_line.len > 0);
    const tokens = try lexer.lex(gpa, root_src, .module);
    defer gpa.free(tokens);
    var end_tok: ?lexer.Token = null;
    for (tokens) |tok| {
        if (tok.kind == .end) end_tok = tok;
    }
    const tok = end_tok orelse return error.UnterminatedModule;
    var idx = try LineIndex.init(gpa, root_src);
    defer idx.deinit(gpa);
    const pos = idx.byte_start(tok.line, tok.col) orelse return error.UnterminatedModule;
    const block = try std.mem.concat(gpa, u8, &.{ "\n", def_line, "\n" });
    defer gpa.free(block);
    return splice_source(gpa, root_src, pos, pos, block);
}

const cfg_sections = std.StaticStringMap(bool).initComptime(.{
    .{ "CONSTANT", true },
    .{ "CONSTANTS", true },
    .{ "CONSTRAINT", true },
    .{ "CONSTRAINTS", true },
    .{ "ACTION_CONSTRAINT", true },
    .{ "ACTION_CONSTRAINTS", true },
    .{ "SPECIFICATION", true },
    .{ "INIT", true },
    .{ "NEXT", true },
    .{ "SYMMETRY", true },
    .{ "VIEW", true },
    .{ "ALIAS", true },
    .{ "INVARIANT", false },
    .{ "INVARIANTS", false },
    .{ "PROPERTY", false },
    .{ "PROPERTIES", false },
    .{ "POSTCONDITION", false },
    .{ "POSTCONDITIONS", false },
    .{ "_POSSIBLE", false },
    .{ "_RL_REWARD", false },
    .{ "CHECK_DEADLOCK", false },
});

/// Rewrites `cfg_src`, keeping state-space directives while replacing INVARIANT/PROPERTY/DEADLOCK.
pub fn rewrite_cfg_for_probe(
    gpa: Allocator,
    cfg_src: []const u8,
    probe_inv: ?[]const u8,
    check_deadlock: bool,
) ![]u8 {
    assert(cfg_src.len <= cfg_size_max);
    if (probe_inv) |inv| assert(inv.len > 0);
    const tokens = try lexer.lex(gpa, cfg_src, .config);
    defer gpa.free(tokens);
    var idx = try LineIndex.init(gpa, cfg_src);
    defer idx.deinit(gpa);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var sec_start: u32 = 0;
    var keep_sec = false;
    var have_sec = false;
    for (tokens) |tok| {
        const is_sec = (tok.kind == .ident or tok.kind == .keyword) and
            cfg_sections.has(tok.text);
        if (tok.kind == .eof or is_sec) {
            const cur_pos: u32 = if (tok.kind == .eof)
                @intCast(cfg_src.len)
            else
                idx.byte_start(tok.line, tok.col) orelse @intCast(cfg_src.len);
            if (have_sec and keep_sec and cur_pos >= sec_start) {
                try out.appendSlice(gpa, cfg_src[sec_start..cur_pos]);
                try out.append(gpa, '\n');
            }
            if (tok.kind == .eof) break;
            have_sec = true;
            keep_sec = cfg_sections.get(tok.text).?;
            sec_start = cur_pos;
        }
    }
    const dl_line = if (check_deadlock) "CHECK_DEADLOCK TRUE\n" else "CHECK_DEADLOCK FALSE\n";
    try out.appendSlice(gpa, dl_line);
    if (probe_inv) |inv| {
        try out.appendSlice(gpa, "INVARIANT ");
        try out.appendSlice(gpa, inv);
        try out.append(gpa, '\n');
    }
    return out.toOwnedSlice(gpa);
}

pub fn write_json_string(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    assert(s.len < std.math.maxInt(u32));
    assert(@sizeOf(@TypeOf(s)) > 0);
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

pub fn compact_snippet(gpa: Allocator, raw: []const u8) ![]u8 {
    assert(raw.len <= lexer.source_size_max);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var prev_space = true;
    for (raw) |c| {
        const is_ws = c == ' ' or c == '\t' or c == '\n' or c == '\r';
        if (is_ws) {
            if (!prev_space and out.items.len < snippet_max) {
                try out.append(gpa, ' ');
                prev_space = true;
            }
            continue;
        }
        if (out.items.len >= snippet_max) {
            try out.appendSlice(gpa, "...");
            break;
        }
        try out.append(gpa, c);
        prev_space = false;
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == ' ') {
        _ = out.pop();
    }
    assert(out.items.len <= snippet_max + 3);
    return out.toOwnedSlice(gpa);
}

// ==================================================================== loaded spec & AST analysis

pub const LoadedSpec = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    root: ast.ModuleId = invalid_id,
    sources: std.ArrayList(module_loader.SourceSlice) = .empty,
    indices: std.ArrayList(LineIndex) = .empty,
    token_lists: std.ArrayList([]lexer.Token) = .empty,
    cfg_text: []u8 = &.{},

    pub fn load_buffers(
        gpa: Allocator,
        io: std.Io,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !*LoadedSpec {
        assert(tla_src.len > 0);
        assert(cfg_src.len <= cfg_size_max);
        const s = try create_empty(gpa);
        errdefer s.destroy(gpa);
        var loaded: module_loader.Loaded = undefined;
        var diag: parser.Diagnostic = .{};
        try module_loader.load_source(gpa, io, &s.strings, &s.store, tla_src, &loaded, &diag);
        defer loaded.deinit(gpa);
        s.root = loaded.root;
        try cfg_parser.parse(gpa, &s.strings, cfg_src, &s.cfg);
        s.cfg_text = try gpa.dupe(u8, cfg_src);
        const root_name = s.strings.get(s.store.modules.items[s.root].name);
        try s.append_source_slice(gpa, root_name, tla_src);
        return s;
    }

    pub fn load_file(
        gpa: Allocator,
        io: std.Io,
        spec_path: []const u8,
        cfg_path_opt: ?[]const u8,
        library_dirs: []const []const u8,
    ) !*LoadedSpec {
        assert(spec_path.len > 0);
        assert(library_dirs.len <= 256);
        const s = try create_empty(gpa);
        errdefer s.destroy(gpa);
        var raw_sources: std.ArrayList(module_loader.SourceSlice) = .empty;
        defer module_loader.free_sources(gpa, &raw_sources);
        var loaded: module_loader.Loaded = undefined;
        var diag: module_loader.LoadDiagnostic = .{};
        defer diag.deinit(gpa);
        try module_loader.load_diag_opts(
            gpa,
            io,
            &s.strings,
            &s.store,
            spec_path,
            &loaded,
            &diag,
            .{ .library_dirs = library_dirs, .record_sources = &raw_sources },
        );
        defer loaded.deinit(gpa);
        s.root = loaded.root;
        var paths = try resolve_spec_paths(gpa, spec_path, cfg_path_opt);
        defer paths.deinit(gpa);
        s.cfg_text = try std.Io.Dir.cwd().readFileAlloc(
            io,
            paths.config_path,
            gpa,
            .limited(cfg_size_max),
        );
        try cfg_parser.parse(gpa, &s.strings, s.cfg_text, &s.cfg);
        for (raw_sources.items, 0..) |slice, i| {
            if (i > 0 and bundled.get(slice.name) != null) continue;
            try s.append_source_slice(gpa, slice.name, slice.bytes);
        }
        assert(s.sources.items.len >= 1);
        return s;
    }

    fn create_empty(gpa: Allocator) !*LoadedSpec {
        const s = try gpa.create(LoadedSpec);
        errdefer gpa.destroy(s);
        try s.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&s.store);
        ast.CfgSpec.init_in_place(&s.cfg);
        s.root = invalid_id;
        s.sources = .empty;
        s.indices = .empty;
        s.token_lists = .empty;
        s.cfg_text = &.{};
        assert(s.store.nodes.items.len == 0);
        assert(s.sources.items.len == 0);
        return s;
    }

    fn append_source_slice(
        self: *LoadedSpec,
        gpa: Allocator,
        name: []const u8,
        bytes: []const u8,
    ) !void {
        assert(name.len > 0);
        assert(bytes.len > 0);
        const name_copy = try gpa.dupe(u8, name);
        errdefer gpa.free(name_copy);
        const bytes_copy = try gpa.dupe(u8, bytes);
        errdefer gpa.free(bytes_copy);
        var idx = try LineIndex.init(gpa, bytes_copy);
        errdefer idx.deinit(gpa);
        const toks = try lexer.lex(gpa, bytes_copy, .module);
        errdefer gpa.free(toks);
        try self.sources.append(gpa, .{ .name = name_copy, .bytes = bytes_copy });
        errdefer _ = self.sources.pop();
        try self.indices.append(gpa, idx);
        errdefer _ = self.indices.pop();
        try self.token_lists.append(gpa, toks);
    }

    pub fn destroy(self: *LoadedSpec, gpa: Allocator) void {
        assert(self.sources.items.len == self.indices.items.len);
        assert(self.sources.items.len == self.token_lists.items.len);
        for (self.indices.items) |*idx| idx.deinit(gpa);
        self.indices.deinit(gpa);
        for (self.token_lists.items) |toks| gpa.free(toks);
        self.token_lists.deinit(gpa);
        module_loader.free_sources(gpa, &self.sources);
        if (self.cfg_text.len > 0) gpa.free(self.cfg_text);
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }

    pub fn module_index_for_loc(self: *const LoadedSpec, loc: ast.SrcLoc) ?u32 {
        assert(self.sources.items.len >= 1);
        if (loc.module_name == invalid_id) return null;
        const name = self.strings.get(loc.module_name);
        for (self.sources.items, 0..) |src, i| {
            if (std.mem.eql(u8, src.name, name)) return @intCast(i);
        }
        return null;
    }

    /// Combines all loaded user modules with `mod_idx` replaced by `mod_bytes` (root always first).
    pub fn build_combined(
        self: *const LoadedSpec,
        gpa: Allocator,
        mod_idx: u32,
        mod_bytes: []const u8,
    ) ![]u8 {
        assert(mod_idx < self.sources.items.len);
        assert(mod_bytes.len > 0);
        if (self.sources.items.len == 1) return gpa.dupe(u8, mod_bytes);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        for (self.sources.items, 0..) |src, i| {
            if (i > 0) try out.append(gpa, '\n');
            const slice = if (i == mod_idx) mod_bytes else src.bytes;
            try out.appendSlice(gpa, slice);
        }
        return out.toOwnedSlice(gpa);
    }

    pub fn find_def_by_name(self: *const LoadedSpec, name_id: StrId) ?DefId {
        assert(self.root < self.store.modules.items.len);
        assert(name_id < self.strings.count());
        var i: usize = self.store.modules.items.len;
        while (i > 0) {
            i -= 1;
            const mod = self.store.modules.items[i];
            const defs = ast.AstStore.get_slice(DefId, &self.store.def_ids, mod.defs);
            for (defs) |did| {
                const d = self.store.defs.items[did];
                if (d.name == name_id and d.body != invalid_id) return did;
            }
        }
        return null;
    }
};

/// Iterative classification of spec definitions: oracles vs Init vs Next actions & fairness.
pub const SpecRoles = struct {
    oracle_defs: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    init_defs: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    mod_vars: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    action_ops: std.AutoHashMapUnmanaged(StrId, void) = .empty,
    action_defs: std.ArrayList(DefId) = .empty,
    next_node: NodeId = invalid_id,
    next_disjuncts: std.ArrayList(NodeId) = .empty,
    fairness_nodes: std.ArrayList(NodeId) = .empty,

    pub fn deinit(self: *SpecRoles, gpa: Allocator) void {
        assert(self.action_defs.items.len <= walk_steps_max);
        assert(self.next_disjuncts.items.len <= walk_steps_max);
        self.oracle_defs.deinit(gpa);
        self.init_defs.deinit(gpa);
        self.mod_vars.deinit(gpa);
        self.action_ops.deinit(gpa);
        self.action_defs.deinit(gpa);
        self.next_disjuncts.deinit(gpa);
        self.fairness_nodes.deinit(gpa);
        self.* = .{};
    }

    pub fn analyze(gpa: Allocator, spec: *const LoadedSpec) !SpecRoles {
        assert(spec.root < spec.store.modules.items.len);
        assert(spec.sources.items.len >= 1);
        var roles: SpecRoles = .{};
        errdefer roles.deinit(gpa);
        try collect_vars_and_oracles(gpa, spec, &roles);
        try compute_action_op_names(gpa, spec, &roles);
        try extract_spec_roots(gpa, spec, &roles);
        if (roles.next_node != invalid_id) {
            try collect_next_disjuncts(gpa, spec, roles.next_node, &roles.next_disjuncts);
            try collect_reachable_action_defs(gpa, spec, roles.next_node, &roles);
        }
        return roles;
    }
};

fn collect_vars_and_oracles(gpa: Allocator, spec: *const LoadedSpec, roles: *SpecRoles) !void {
    assert(spec.root < spec.store.modules.items.len);
    assert(roles.mod_vars.count() == 0);
    for (spec.store.modules.items) |mod| {
        const vars = ast.AstStore.get_slice(StrId, &spec.store.str_ids, mod.variables);
        for (vars) |v| try roles.mod_vars.put(gpa, v, {});
        const defs = ast.AstStore.get_slice(DefId, &spec.store.def_ids, mod.defs);
        for (defs) |did| {
            const d = spec.store.defs.items[did];
            if (d.is_statement) try roles.oracle_defs.put(gpa, d.name, {});
        }
    }
    const cfg = &spec.cfg;
    for (cfg.invariants.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.properties.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.constraints.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.action_constraints.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.postconditions.items) |id| try roles.oracle_defs.put(gpa, id, {});
    for (cfg.possible.items) |id| try roles.oracle_defs.put(gpa, id, {});
    const single_oracles = [_]StrId{
        cfg.symmetry, cfg.view, cfg.alias, cfg.rl_reward,
    };
    for (single_oracles) |id| {
        if (id != invalid_id) try roles.oracle_defs.put(gpa, id, {});
    }
    for ([_][]const u8{ "TypeOK", "TypeInvariant", "TypeInv" }) |ty| {
        if (spec.strings.lookup(ty)) |sid| try roles.oracle_defs.put(gpa, sid, {});
    }
}

/// Fixed-point over all defs: marks every def containing primes or UNCHANGED transitively.
fn compute_action_op_names(gpa: Allocator, spec: *const LoadedSpec, roles: *SpecRoles) !void {
    assert(spec.store.defs.items.len < invalid_id);
    assert(roles.action_ops.count() == 0);
    var work: std.ArrayList(NodeId) = .empty;
    defer work.deinit(gpa);
    var pass: u32 = 0;
    while (pass < 16) : (pass += 1) {
        var changed = false;
        for (spec.store.defs.items) |def| {
            if (def.body == invalid_id or roles.action_ops.contains(def.name)) continue;
            if (try expr_is_action(gpa, &spec.store, def.body, &roles.action_ops, &work)) {
                try roles.action_ops.put(gpa, def.name, {});
                changed = true;
            }
        }
        if (!changed) break;
    }
}

pub fn expr_is_action(
    gpa: Allocator,
    store: *const ast.AstStore,
    root: NodeId,
    action_ops: *const std.AutoHashMapUnmanaged(StrId, void),
    work: *std.ArrayList(NodeId),
) !bool {
    assert(root < store.nodes.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    work.clearRetainingCapacity();
    try work.append(gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |nid| {
        if (steps >= walk_steps_max) break;
        steps += 1;
        switch (store.node(nid)) {
            .op => |op| {
                if (op.kind == .prime or op.kind == .unchanged or op.kind == .box_act or
                    op.kind == .angle_act or op.kind == .wf or op.kind == .sf) return true;
            },
            .ident => |id| if (action_ops.contains(id.name)) return true,
            .apply => |ap| if (action_ops.contains(ap.op_name)) return true,
            else => {},
        }
        try push_expr_children(gpa, store, nid, work);
    }
    return false;
}

fn extract_spec_roots(gpa: Allocator, spec: *const LoadedSpec, roles: *SpecRoles) !void {
    assert(spec.root < spec.store.modules.items.len);
    assert(roles.next_node == invalid_id);
    const cfg = &spec.cfg;
    if (cfg.init_name != invalid_id) try roles.init_defs.put(gpa, cfg.init_name, {});
    if (cfg.next_name != invalid_id) {
        if (spec.find_def_by_name(cfg.next_name)) |did| {
            roles.next_node = spec.store.defs.items[did].body;
            try roles.action_defs.append(gpa, did);
        }
        return;
    }
    if (cfg.spec_name == invalid_id) return;
    const spec_did = spec.find_def_by_name(cfg.spec_name) orelse return;
    var work: std.ArrayList(NodeId) = .empty;
    defer work.deinit(gpa);
    try work.append(gpa, spec.store.defs.items[spec_did].body);
    var seen_defs: std.AutoHashMapUnmanaged(DefId, void) = .empty;
    defer seen_defs.deinit(gpa);
    try seen_defs.put(gpa, spec_did, {});
    var steps: u32 = 0;
    while (work.pop()) |nid| {
        if (steps >= 4096) break;
        steps += 1;
        try classify_spec_conjunct(gpa, spec, nid, roles, &work, &seen_defs);
    }
}

fn classify_spec_conjunct(
    gpa: Allocator,
    spec: *const LoadedSpec,
    nid: NodeId,
    roles: *SpecRoles,
    work: *std.ArrayList(NodeId),
    seen_defs: *std.AutoHashMapUnmanaged(DefId, void),
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.root < spec.store.modules.items.len);
    switch (spec.store.node(nid)) {
        .op => |op| switch (op.kind) {
            .and_op, .conj_list => {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                for (args) |arg| try work.append(gpa, arg);
            },
            .always => {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                if (args.len == 1) {
                    const inner = spec.store.node(args[0]);
                    if (inner == .op and inner.op.kind == .box_act) {
                        const ba = ast.AstStore.get_slice(
                            NodeId,
                            &spec.store.node_ids,
                            inner.op.args,
                        );
                        if (ba.len >= 1) roles.next_node = ba[0];
                    }
                }
            },
            .wf, .sf => try roles.fairness_nodes.append(gpa, nid),
            else => {},
        },
        .quant => |q| if (q.is_forall) try work.append(gpa, q.body),
        .ident => |id| {
            if (spec.find_def_by_name(id.name)) |did| {
                const d = spec.store.defs.items[did];
                if (d.params.len == 0 and !seen_defs.contains(did)) {
                    try seen_defs.put(gpa, did, {});
                    const body = spec.store.node(d.body);
                    if (body == .op and (body.op.kind == .and_op or body.op.kind == .conj_list or
                        body.op.kind == .wf or body.op.kind == .sf or body.op.kind == .always))
                    {
                        try work.append(gpa, d.body);
                    } else {
                        try roles.init_defs.put(gpa, id.name, {});
                    }
                }
            }
        },
        else => {},
    }
}

/// Unwraps top-level `Next` definition reference, disjunctions (`\/`), and `\E` quantifiers.
pub fn collect_next_disjuncts(
    gpa: Allocator,
    spec: *const LoadedSpec,
    next_root: NodeId,
    out: *std.ArrayList(NodeId),
) !void {
    assert(next_root < spec.store.nodes.items.len);
    assert(out.items.len == 0);
    var start = next_root;
    var follow: u32 = 0;
    while (follow < 8) : (follow += 1) {
        const expr = spec.store.node(start);
        if (expr != .ident or expr.ident.module_alias != invalid_id) break;
        const did = spec.find_def_by_name(expr.ident.name) orelse break;
        const d = spec.store.defs.items[did];
        if (d.params.len != 0 or d.body == invalid_id) break;
        start = d.body;
    }
    var stack: std.ArrayList(NodeId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, start);
    var steps: u32 = 0;
    while (stack.pop()) |nid| {
        if (steps >= 4096) break;
        steps += 1;
        switch (spec.store.node(nid)) {
            .op => |op| if (op.kind == .disj_list or op.kind == .or_op) {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                var i: usize = args.len;
                while (i > 0) {
                    i -= 1;
                    try stack.append(gpa, args[i]);
                }
            } else {
                try out.append(gpa, nid);
            },
            .quant => |q| if (!q.is_forall) {
                try stack.append(gpa, q.body);
            } else {
                try out.append(gpa, nid);
            },
            else => try out.append(gpa, nid),
        }
    }
}

fn collect_reachable_action_defs(
    gpa: Allocator,
    spec: *const LoadedSpec,
    next_root: NodeId,
    roles: *SpecRoles,
) !void {
    assert(next_root < spec.store.nodes.items.len);
    assert(spec.root < spec.store.modules.items.len);
    var seen: std.AutoHashMapUnmanaged(DefId, void) = .empty;
    defer seen.deinit(gpa);
    for (roles.action_defs.items) |did| try seen.put(gpa, did, {});
    var work: std.ArrayList(NodeId) = .empty;
    defer work.deinit(gpa);
    try work.append(gpa, next_root);
    var steps: u32 = 0;
    while (work.pop()) |nid| {
        if (steps >= walk_steps_max) break;
        steps += 1;
        const ref_name: ?StrId = switch (spec.store.node(nid)) {
            .ident => |id| if (id.module_alias == invalid_id) id.name else null,
            .apply => |ap| if (ap.module_alias == invalid_id) ap.op_name else null,
            else => null,
        };
        if (ref_name) |rname| {
            if (!roles.oracle_defs.contains(rname) and !roles.init_defs.contains(rname)) {
                if (spec.find_def_by_name(rname)) |did| {
                    const d = spec.store.defs.items[did];
                    if (!seen.contains(did) and spec.module_index_for_loc(d.loc) != null) {
                        try seen.put(gpa, did, {});
                        try roles.action_defs.append(gpa, did);
                        try work.append(gpa, d.body);
                    }
                }
            }
        }
        try push_expr_children(gpa, &spec.store, nid, &work);
    }
}

pub fn push_expr_children(
    gpa: Allocator,
    store: *const ast.AstStore,
    nid: NodeId,
    work: *std.ArrayList(NodeId),
) !void {
    assert(nid < store.nodes.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    switch (store.node(nid)) {
        .bool_lit, .int_lit, .str_lit, .ident, .at_val => {},
        .op => |op| try push_range(gpa, store, op.args, work),
        .apply => |ap| try push_range(gpa, store, ap.args, work),
        .apply_expr => |ae| {
            try work.append(gpa, ae.callee);
            try push_range(gpa, store, ae.args, work);
        },
        .fcn_apply => |fa| {
            try work.append(gpa, fa.fcn);
            try push_range(gpa, store, fa.args, work);
        },
        .field_access => |fa| try work.append(gpa, fa.rec),
        .if_expr => |ie| {
            try work.append(gpa, ie.else_br);
            try work.append(gpa, ie.then_br);
            try work.append(gpa, ie.cond);
        },
        .case_expr => |ce| {
            if (ce.other != invalid_id) try work.append(gpa, ce.other);
            const arms = ast.AstStore.get_slice(ast.CaseArm, &store.case_arms, ce.arms);
            for (arms) |arm| {
                try work.append(gpa, arm.body);
                try work.append(gpa, arm.guard);
            }
        },
        .let_in => |li| {
            try work.append(gpa, li.body);
            const defs = ast.AstStore.get_slice(DefId, &store.def_ids, li.defs);
            for (defs) |did| {
                const d = store.defs.items[did];
                if (d.body != invalid_id) try work.append(gpa, d.body);
            }
        },
        else => try push_expr_children_ext(gpa, store, nid, work),
    }
}

fn push_expr_children_ext(
    gpa: Allocator,
    store: *const ast.AstStore,
    nid: NodeId,
    work: *std.ArrayList(NodeId),
) !void {
    assert(nid < store.nodes.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    switch (store.node(nid)) {
        .quant => |q| {
            try work.append(gpa, q.body);
            try push_bounds(gpa, store, q.bounds, work);
        },
        .choose => |ch| {
            try work.append(gpa, ch.body);
            if (ch.bound.set_node != invalid_id) try work.append(gpa, ch.bound.set_node);
        },
        .set_filter => |sf| {
            try work.append(gpa, sf.pred);
            if (sf.bound.set_node != invalid_id) try work.append(gpa, sf.bound.set_node);
        },
        .set_map => |sm| {
            try work.append(gpa, sm.elem);
            try push_bounds(gpa, store, sm.bounds, work);
        },
        .fcn_def => |fd| {
            try work.append(gpa, fd.body);
            try push_bounds(gpa, store, fd.bounds, work);
        },
        .record, .record_set => |r| {
            const fields = ast.AstStore.get_slice(ast.FieldNode, &store.field_nodes, r);
            for (fields) |f| try work.append(gpa, f.node);
        },
        .except => |ex| {
            try work.append(gpa, ex.base);
            const ups = ast.AstStore.get_slice(ast.ExceptUpdate, &store.except_updates, ex.updates);
            for (ups) |u| {
                try work.append(gpa, u.value);
                const elems = ast.AstStore.get_slice(
                    ast.ExceptPathElem,
                    &store.except_paths,
                    u.path,
                );
                for (elems) |el| {
                    if (!el.is_field and el.key_node != invalid_id) {
                        try work.append(gpa, el.key_node);
                    }
                }
            }
        },
        .lambda => |l| try work.append(gpa, l.body),
        .temporal_quant => |tq| try work.append(gpa, tq.body),
        .label => |lb| try work.append(gpa, lb.body),
        .subexpr => |se| {
            try work.append(gpa, se.base);
            if (se.part == .bind_args) try push_range(gpa, store, se.part.bind_args, work);
        },
        else => {},
    }
}

fn push_range(
    gpa: Allocator,
    store: *const ast.AstStore,
    range: ast.RangeSlice,
    work: *std.ArrayList(NodeId),
) !void {
    assert(range.start + range.len <= store.node_ids.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const items = ast.AstStore.get_slice(NodeId, &store.node_ids, range);
    var i: usize = items.len;
    while (i > 0) {
        i -= 1;
        try work.append(gpa, items[i]);
    }
}

fn push_bounds(
    gpa: Allocator,
    store: *const ast.AstStore,
    range: ast.RangeSlice,
    work: *std.ArrayList(NodeId),
) !void {
    assert(range.start + range.len <= store.bounds.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const items = ast.AstStore.get_slice(ast.Bound, &store.bounds, range);
    for (items) |b| {
        if (b.set_node != invalid_id) try work.append(gpa, b.set_node);
    }
}

// ==================================================================== mutation types & generator

pub const MutationKind = enum(u8) {
    relational_flip,
    boolean_flip,
    guard_drop,
    guard_negate,
    arith_flip,
    arith_zero,
    action_drop,
    update_omit,
    fairness_weaken,

    pub fn label(self: MutationKind) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(MutationKind.fairness_weaken));
        return s;
    }
};

pub const KillKind = enum(u8) {
    none,
    invariant,
    property,
    action_property,
    assertion,
    deadlock,
    assumption,

    pub fn label(self: KillKind) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(KillKind.assumption));
        return s;
    }
};

pub const MutantOutcome = enum(u8) {
    killed,
    killed_deadlock,
    killed_assumption,
    survived,
    errored,
    equivalent_or_error,
    skipped_timeout,

    pub fn label(self: MutantOutcome) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(MutantOutcome.skipped_timeout));
        return s;
    }
};

pub const MutateStatus = enum(u8) {
    ok,
    below_threshold,
    inconclusive,
    baseline_failed,
    no_oracles,
    spec_error,

    pub fn label(self: MutateStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(@backingInt(self) <= @backingInt(MutateStatus.spec_error));
        return s;
    }
};

pub const MutantSite = struct {
    id: u32,
    kind: MutationKind,
    module_index: u32,
    file_name: []u8,
    def_name: []u8,
    line: u32,
    col: u32,
    byte_start: u32,
    byte_end: u32,
    replacement: []u8,
    before_snippet: []u8,
    after_snippet: []u8,

    pub fn deinit(self: *MutantSite, gpa: Allocator) void {
        assert(self.byte_start <= self.byte_end);
        assert((self.replacement.len == 0) == (self.file_name.len == 0));
        if (self.replacement.len == 0) return;
        gpa.free(self.file_name);
        gpa.free(self.def_name);
        gpa.free(self.replacement);
        gpa.free(self.before_snippet);
        gpa.free(self.after_snippet);
        self.* = undefined;
    }
};

pub const MutantReport = struct {
    site: MutantSite,
    outcome: MutantOutcome = .skipped_timeout,
    kill_kind: KillKind = .none,
    killed_by: ?[]u8 = null,
    detail: ?[]u8 = null,
    elapsed_ms: u64 = 0,

    pub fn deinit(self: *MutantReport, gpa: Allocator) void {
        assert(self.elapsed_ms < 1 << 50);
        assert(@backingInt(self.outcome) <= @backingInt(MutantOutcome.skipped_timeout));
        self.site.deinit(gpa);
        if (self.killed_by) |s| gpa.free(s);
        if (self.detail) |s| gpa.free(s);
    }
};

pub const MutateOptions = struct {
    max_mutants: u32 = default_max_mutants,
    timeout_ms: u64 = 0,
    depth_limit: u32 = 0,
    workers: u32 = 1,
    check_deadlock: bool = true,
    min_score: ?f64 = null,
    oracle_only: bool = false,
    json_output: bool = false,
    library_dirs: []const []const u8 = &.{},
};

pub const MutateResult = struct {
    status: MutateStatus = .ok,
    message: ?[]u8 = null,
    baseline_status: types.CheckStatus = .ok,
    baseline_exit_code: u8 = 0,
    baseline_distinct: u64 = 0,
    baseline_generated: u64 = 0,
    baseline_elapsed_ms: u64 = 0,
    invariants_count: u32 = 0,
    properties_count: u32 = 0,
    total_generated: u32 = 0,
    killed: u32 = 0,
    killed_oracle: u32 = 0,
    killed_deadlock: u32 = 0,
    killed_assumption: u32 = 0,
    survived: u32 = 0,
    errored: u32 = 0,
    timed_out: u32 = 0,
    equivalent_or_error: u32 = 0,
    skipped_timeout: u32 = 0,
    score_pct: f64 = 0.0,
    oracle_score_pct: f64 = 0.0,
    min_score: ?f64 = null,
    oracle_only: bool = false,
    elapsed_ms: u64 = 0,
    reports: std.ArrayList(MutantReport) = .empty,

    pub fn valid_mutants(self: *const MutateResult) u32 {
        assert(self.killed <= mutants_hard_cap);
        assert(self.survived <= mutants_hard_cap);
        return self.killed + self.survived;
    }

    pub fn total_tested(self: *const MutateResult) u32 {
        assert(self.killed <= mutants_hard_cap);
        assert(self.survived + self.errored + self.timed_out <= mutants_hard_cap);
        return self.killed + self.survived + self.errored + self.timed_out;
    }

    pub fn exit_code(self: *const MutateResult) u8 {
        assert(self.killed + self.survived <= self.reports.items.len);
        assert(self.score_pct >= 0.0 and self.score_pct <= 100.0001);
        return switch (self.status) {
            .ok => 0,
            .below_threshold, .inconclusive => exit_gate_failed,
            .no_oracles => types.CheckStatus.config_error.exit_code(),
            .baseline_failed => if (self.baseline_exit_code != 0) self.baseline_exit_code else 12,
            .spec_error => types.CheckStatus.parse_error.exit_code(),
        };
    }

    pub fn deinit(self: *MutateResult, gpa: Allocator) void {
        assert(self.killed + self.survived <= self.reports.items.len);
        assert(self.elapsed_ms < 1 << 50);
        if (self.message) |m| gpa.free(m);
        for (self.reports.items) |*r| r.deinit(gpa);
        self.reports.deinit(gpa);
        self.* = .{};
    }
};

const GenCtx = struct {
    gpa: Allocator,
    spec: *const LoadedSpec,
    roles: *const SpecRoles,
    sites: *std.ArrayList(MutantSite),
    seen: std.StringHashMapUnmanaged(void) = .empty,
    scratch_work: std.ArrayList(NodeId) = .empty,

    fn deinit(self: *GenCtx) void {
        assert(self.sites.items.len <= mutants_hard_cap);
        assert(self.seen.count() <= mutants_hard_cap);
        var it = self.seen.keyIterator();
        while (it.next()) |k| self.gpa.free(k.*);
        self.seen.deinit(self.gpa);
        self.scratch_work.deinit(self.gpa);
    }

    fn add_site(
        self: *GenCtx,
        kind: MutationKind,
        mod_idx: u32,
        def_name: []const u8,
        line: u32,
        col: u32,
        span: ByteSpan,
        repl: []const u8,
        before_raw: []const u8,
        after_raw: []const u8,
    ) !void {
        assert(mod_idx < self.spec.sources.items.len);
        assert(span.start <= span.end);
        if (self.sites.items.len >= mutants_hard_cap) return;
        if (repl.len == 0) return;
        const src = self.spec.sources.items[mod_idx].bytes;
        if (span.end > src.len) return;
        if (std.mem.eql(u8, src[span.start..span.end], repl)) return;
        const key = try std.fmt.allocPrint(
            self.gpa,
            "{d}:{d}:{d}:{s}",
            .{ mod_idx, span.start, span.end, repl },
        );
        if (self.seen.contains(key)) {
            self.gpa.free(key);
            return;
        }
        try self.seen.put(self.gpa, key, {});
        const site = try make_site(
            self.gpa,
            @intCast(self.sites.items.len),
            kind,
            mod_idx,
            self.spec.sources.items[mod_idx].name,
            def_name,
            line,
            col,
            span,
            repl,
            before_raw,
            after_raw,
        );
        errdefer {
            var tmp = site;
            tmp.deinit(self.gpa);
        }
        try self.sites.append(self.gpa, site);
    }
};

fn make_site(
    gpa: Allocator,
    id: u32,
    kind: MutationKind,
    mod_idx: u32,
    file_name: []const u8,
    def_name: []const u8,
    line: u32,
    col: u32,
    span: ByteSpan,
    repl: []const u8,
    before_raw: []const u8,
    after_raw: []const u8,
) !MutantSite {
    assert(span.start <= span.end);
    assert(repl.len > 0);
    const fn_copy = try gpa.dupe(u8, file_name);
    errdefer gpa.free(fn_copy);
    const dn_copy = try gpa.dupe(u8, def_name);
    errdefer gpa.free(dn_copy);
    const rp_copy = try gpa.dupe(u8, repl);
    errdefer gpa.free(rp_copy);
    const bef = try compact_snippet(gpa, before_raw);
    errdefer gpa.free(bef);
    const aft = try compact_snippet(gpa, after_raw);
    errdefer gpa.free(aft);
    return .{
        .id = id,
        .kind = kind,
        .module_index = mod_idx,
        .file_name = fn_copy,
        .def_name = dn_copy,
        .line = line,
        .col = col,
        .byte_start = span.start,
        .byte_end = span.end,
        .replacement = rp_copy,
        .before_snippet = bef,
        .after_snippet = aft,
    };
}

/// Generates all syntactically valid AST/source-span mutants for `spec` (zero recursion).
pub fn generate_mutants(
    gpa: Allocator,
    spec: *const LoadedSpec,
    roles: *const SpecRoles,
) !std.ArrayList(MutantSite) {
    assert(spec.root < spec.store.modules.items.len);
    assert(spec.sources.items.len >= 1);
    var sites: std.ArrayList(MutantSite) = .empty;
    errdefer {
        for (sites.items) |*s| s.deinit(gpa);
        sites.deinit(gpa);
    }
    var ctx: GenCtx = .{ .gpa = gpa, .spec = spec, .roles = roles, .sites = &sites };
    defer ctx.deinit();

    if (roles.next_disjuncts.items.len >= 2) {
        try emit_disjunct_drops(&ctx, roles.next_disjuncts.items);
    }
    var visited_nodes: std.AutoHashMapUnmanaged(NodeId, void) = .empty;
    defer visited_nodes.deinit(gpa);
    for (roles.action_defs.items) |did| {
        const def = spec.store.defs.items[did];
        if (def.body == invalid_id) continue;
        const dname = spec.strings.get(def.name);
        try walk_action_expr(&ctx, def.body, dname, &visited_nodes);
    }
    if (roles.next_node != invalid_id and !visited_nodes.contains(roles.next_node)) {
        try walk_action_expr(&ctx, roles.next_node, "Next", &visited_nodes);
    }
    if (spec.cfg.properties.items.len > 0) {
        try emit_fairness_mutants(&ctx, roles.fairness_nodes.items);
    }
    return sites;
}

fn emit_disjunct_drops(ctx: *GenCtx, disjuncts: []const NodeId) !void {
    assert(disjuncts.len >= 2);
    assert(ctx.spec.sources.items.len >= 1);
    for (disjuncts) |nid| {
        const expr = ctx.spec.store.node(nid);
        if (expr == .bool_lit) continue;
        if (expr == .op and expr.op.kind == .unchanged) continue;
        const loc = ctx.spec.store.loc_of(nid);
        const mod_idx = ctx.spec.module_index_for_loc(loc) orelse continue;
        const span = ctx.spec.indices.items[mod_idx].span_of(loc) orelse continue;
        const raw = ctx.spec.sources.items[mod_idx].bytes[span.start..span.end];
        try ctx.add_site(
            .action_drop,
            mod_idx,
            "Next",
            loc.line_start,
            loc.col_start,
            span,
            "FALSE",
            raw,
            "FALSE",
        );
    }
}

fn emit_fairness_mutants(ctx: *GenCtx, fairness_nodes: []const NodeId) !void {
    assert(ctx.spec.cfg.properties.items.len > 0);
    assert(ctx.spec.sources.items.len >= 1);
    for (fairness_nodes) |nid| {
        const expr = ctx.spec.store.node(nid);
        if (expr != .op) continue;
        const loc = ctx.spec.store.loc_of(nid);
        const mod_idx = ctx.spec.module_index_for_loc(loc) orelse continue;
        const idx = &ctx.spec.indices.items[mod_idx];
        const span = idx.span_of(loc) orelse continue;
        const src = ctx.spec.sources.items[mod_idx].bytes;
        const raw = src[span.start..span.end];
        if (expr.op.kind == .sf and std.mem.startsWith(u8, raw, "SF_")) {
            const after = try std.mem.concat(ctx.gpa, u8, &.{ "WF_", raw[3..] });
            defer ctx.gpa.free(after);
            try ctx.add_site(
                .fairness_weaken,
                mod_idx,
                "Spec",
                loc.line_start,
                loc.col_start,
                .{ .start = span.start, .end = span.start + 3 },
                "WF_",
                raw,
                after,
            );
        } else if (expr.op.kind == .wf) {
            try ctx.add_site(
                .fairness_weaken,
                mod_idx,
                "Spec",
                loc.line_start,
                loc.col_start,
                span,
                "TRUE",
                raw,
                "TRUE",
            );
        }
    }
}

fn walk_action_expr(
    ctx: *GenCtx,
    root: NodeId,
    def_name: []const u8,
    visited: *std.AutoHashMapUnmanaged(NodeId, void),
) !void {
    assert(root < ctx.spec.store.nodes.items.len);
    assert(def_name.len > 0);
    var stack: std.ArrayList(NodeId) = .empty;
    defer stack.deinit(ctx.gpa);
    try stack.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (stack.pop()) |nid| {
        if (steps >= walk_steps_max or ctx.sites.items.len >= mutants_hard_cap) break;
        steps += 1;
        if (visited.contains(nid)) continue;
        try visited.put(ctx.gpa, nid, {});
        try emit_node_mutants(ctx, nid, def_name);
        try push_expr_children(ctx.gpa, &ctx.spec.store, nid, &stack);
    }
}

fn emit_node_mutants(ctx: *GenCtx, nid: NodeId, def_name: []const u8) !void {
    assert(nid < ctx.spec.store.nodes.items.len);
    assert(def_name.len > 0);
    const expr = ctx.spec.store.node(nid);
    const loc = ctx.spec.store.loc_of(nid);
    const mod_idx = ctx.spec.module_index_for_loc(loc) orelse return;
    switch (expr) {
        .op => |op| switch (op.kind) {
            .lt, .le, .gt, .ge, .eq, .ne => try emit_rel_or_update(ctx, nid, op, mod_idx, def_name),
            .in_set => try emit_primed_in_set(ctx, nid, op.args, mod_idx, def_name),
            .and_op, .or_op => try emit_bool_binary(ctx, op, mod_idx, def_name),
            .conj_list => try emit_conj_list_guards(ctx, op.args, mod_idx, def_name),
            .add, .sub => try emit_arith_mutants(ctx, nid, op, mod_idx, def_name),
            else => {},
        },
        .if_expr => |ie| try emit_guard_negation(ctx, ie.cond, mod_idx, def_name),
        else => {},
    }
}

fn primed_var_name(spec: *const LoadedSpec, roles: *const SpecRoles, nid: NodeId) ?[]const u8 {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.root < spec.store.modules.items.len);
    const expr = spec.store.node(nid);
    if (expr != .op or expr.op.kind != .prime) return null;
    const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, expr.op.args);
    if (args.len != 1) return null;
    const inner = spec.store.node(args[0]);
    if (inner != .ident or inner.ident.module_alias != invalid_id) return null;
    if (!roles.mod_vars.contains(inner.ident.name)) return null;
    return spec.strings.get(inner.ident.name);
}

fn is_same_var_ident(spec: *const LoadedSpec, nid: NodeId, var_name: []const u8) bool {
    assert(nid < spec.store.nodes.items.len);
    assert(var_name.len > 0);
    const e = spec.store.node(nid);
    if (e != .ident or e.ident.module_alias != invalid_id) return false;
    return std.mem.eql(u8, spec.strings.get(e.ident.name), var_name);
}

fn emit_rel_or_update(
    ctx: *GenCtx,
    nid: NodeId,
    op: anytype,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(def_name.len > 0);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, op.args);
    if (args.len != 2) return;
    if (op.kind == .eq) {
        const pv = primed_var_name(ctx.spec, ctx.roles, args[0]) orelse
            primed_var_name(ctx.spec, ctx.roles, args[1]);
        if (pv) |vname| {
            const other = if (primed_var_name(ctx.spec, ctx.roles, args[0]) != null)
                args[1]
            else
                args[0];
            if (!is_same_var_ident(ctx.spec, other, vname)) {
                try emit_unchanged_repl(ctx, nid, vname, mod_idx, def_name);
            }
            return;
        }
    }
    const lhs_act = try expr_is_action(
        ctx.gpa,
        &ctx.spec.store,
        args[0],
        &ctx.roles.action_ops,
        &ctx.scratch_work,
    );
    const rhs_act = try expr_is_action(
        ctx.gpa,
        &ctx.spec.store,
        args[1],
        &ctx.roles.action_ops,
        &ctx.scratch_work,
    );
    if ((op.kind == .eq or op.kind == .ne) and (lhs_act or rhs_act)) return;
    const pair: [2][]const u8 = switch (op.kind) {
        .lt => .{ "<", "<=" },
        .le => .{ "<=", "<" },
        .gt => .{ ">", ">=" },
        .ge => .{ ">=", ">" },
        .eq => .{ "=", "/=" },
        .ne => .{ "/=", "=" },
        else => return,
    };
    try emit_binary_op_swap(ctx, nid, args[0], args[1], mod_idx, def_name, .relational_flip, pair);
}

fn emit_primed_in_set(
    ctx: *GenCtx,
    nid: NodeId,
    args_range: ast.RangeSlice,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(def_name.len > 0);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, args_range);
    if (args.len != 2) return;
    const vname = primed_var_name(ctx.spec, ctx.roles, args[0]) orelse return;
    try emit_unchanged_repl(ctx, nid, vname, mod_idx, def_name);
}

fn emit_unchanged_repl(
    ctx: *GenCtx,
    nid: NodeId,
    var_name: []const u8,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(var_name.len > 0);
    assert(mod_idx < ctx.spec.sources.items.len);
    const loc = ctx.spec.store.loc_of(nid);
    const span = ctx.spec.indices.items[mod_idx].span_of(loc) orelse return;
    const raw = ctx.spec.sources.items[mod_idx].bytes[span.start..span.end];
    const repl = try std.mem.concat(ctx.gpa, u8, &.{ "(UNCHANGED ", var_name, ")" });
    defer ctx.gpa.free(repl);
    try ctx.add_site(
        .update_omit,
        mod_idx,
        def_name,
        loc.line_start,
        loc.col_start,
        span,
        repl,
        raw,
        repl,
    );
}

fn emit_binary_op_swap(
    ctx: *GenCtx,
    nid: NodeId,
    lhs: NodeId,
    rhs: NodeId,
    mod_idx: u32,
    def_name: []const u8,
    kind: MutationKind,
    pair: [2][]const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(pair[0].len > 0 and pair[1].len > 0);
    const idx = &ctx.spec.indices.items[mod_idx];
    const toks = ctx.spec.token_lists.items[mod_idx];
    const op_span = find_op_token_between(
        toks,
        idx,
        ctx.spec.store.loc_of(lhs),
        ctx.spec.store.loc_of(rhs),
        pair[0],
    ) orelse return;
    const expr_loc = ctx.spec.store.loc_of(nid);
    const expr_span = idx.span_of(expr_loc) orelse return;
    const src = ctx.spec.sources.items[mod_idx].bytes;
    if (op_span.start < expr_span.start or op_span.end > expr_span.end) return;
    const before_raw = src[expr_span.start..expr_span.end];
    const rel_s = op_span.start - expr_span.start;
    const rel_e = op_span.end - expr_span.start;
    const after_raw = try splice_source(ctx.gpa, before_raw, rel_s, rel_e, pair[1]);
    defer ctx.gpa.free(after_raw);
    const pos = idx.line_col_of(op_span.start);
    try ctx.add_site(
        kind,
        mod_idx,
        def_name,
        pos.line,
        pos.col,
        op_span,
        pair[1],
        before_raw,
        after_raw,
    );
}

fn emit_bool_binary(ctx: *GenCtx, op: anytype, mod_idx: u32, def_name: []const u8) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(op.kind == .and_op or op.kind == .or_op);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, op.args);
    if (args.len != 2) return;
    const l_act = try expr_is_action(
        ctx.gpa,
        &ctx.spec.store,
        args[0],
        &ctx.roles.action_ops,
        &ctx.scratch_work,
    );
    const r_act = try expr_is_action(
        ctx.gpa,
        &ctx.spec.store,
        args[1],
        &ctx.roles.action_ops,
        &ctx.scratch_work,
    );
    if (!l_act and !r_act) {
        const pair: [2][]const u8 = if (op.kind == .and_op)
            .{ "/\\", "\\/" }
        else
            .{ "\\/", "/\\" };
        const idx = &ctx.spec.indices.items[mod_idx];
        const op_span = find_op_token_between(
            ctx.spec.token_lists.items[mod_idx],
            idx,
            ctx.spec.store.loc_of(args[0]),
            ctx.spec.store.loc_of(args[1]),
            pair[0],
        );
        if (op_span) |sp| {
            const pos = idx.line_col_of(sp.start);
            try ctx.add_site(
                .boolean_flip,
                mod_idx,
                def_name,
                pos.line,
                pos.col,
                sp,
                pair[1],
                pair[0],
                pair[1],
            );
        }
    }
    if (op.kind == .and_op) {
        if (!l_act) try emit_guard_drop_and_neg(ctx, args[0], mod_idx, def_name);
        if (!r_act) try emit_guard_drop_and_neg(ctx, args[1], mod_idx, def_name);
    }
}

fn emit_conj_list_guards(
    ctx: *GenCtx,
    args_range: ast.RangeSlice,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(def_name.len > 0);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, args_range);
    for (args) |arg| {
        const act = try expr_is_action(
            ctx.gpa,
            &ctx.spec.store,
            arg,
            &ctx.roles.action_ops,
            &ctx.scratch_work,
        );
        if (!act) try emit_guard_drop_and_neg(ctx, arg, mod_idx, def_name);
    }
}

fn emit_guard_drop_and_neg(ctx: *GenCtx, nid: NodeId, mod_idx: u32, def_name: []const u8) !void {
    assert(nid < ctx.spec.store.nodes.items.len);
    assert(mod_idx < ctx.spec.sources.items.len);
    const expr = ctx.spec.store.node(nid);
    if (expr == .bool_lit) return;
    const loc = ctx.spec.store.loc_of(nid);
    const span = ctx.spec.indices.items[mod_idx].span_of(loc) orelse return;
    const raw = ctx.spec.sources.items[mod_idx].bytes[span.start..span.end];
    try ctx.add_site(
        .guard_drop,
        mod_idx,
        def_name,
        loc.line_start,
        loc.col_start,
        span,
        "TRUE",
        raw,
        "TRUE",
    );
    try emit_guard_negation(ctx, nid, mod_idx, def_name);
}

fn emit_guard_negation(ctx: *GenCtx, nid: NodeId, mod_idx: u32, def_name: []const u8) !void {
    assert(nid < ctx.spec.store.nodes.items.len);
    assert(mod_idx < ctx.spec.sources.items.len);
    const expr = ctx.spec.store.node(nid);
    if (expr == .bool_lit) return;
    if (try expr_is_action(
        ctx.gpa,
        &ctx.spec.store,
        nid,
        &ctx.roles.action_ops,
        &ctx.scratch_work,
    )) return;
    const loc = ctx.spec.store.loc_of(nid);
    const span = ctx.spec.indices.items[mod_idx].span_of(loc) orelse return;
    const raw = ctx.spec.sources.items[mod_idx].bytes[span.start..span.end];
    const repl = try wrap_expr_preserving_cols(ctx.gpa, "~(", raw, ")", loc);
    defer ctx.gpa.free(repl);
    try ctx.add_site(
        .guard_negate,
        mod_idx,
        def_name,
        loc.line_start,
        loc.col_start,
        span,
        repl,
        raw,
        repl,
    );
}

fn emit_arith_mutants(
    ctx: *GenCtx,
    nid: NodeId,
    op: anytype,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(op.kind == .add or op.kind == .sub);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, op.args);
    if (args.len != 2) return;
    const pair: [2][]const u8 = if (op.kind == .add) .{ "+", "-" } else .{ "-", "+" };
    try emit_binary_op_swap(ctx, nid, args[0], args[1], mod_idx, def_name, .arith_flip, pair);
    const lit_node: ?NodeId = switch (ctx.spec.store.node(args[1])) {
        .int_lit => |v| if (v != 0) args[1] else null,
        else => switch (ctx.spec.store.node(args[0])) {
            .int_lit => |v| if (v != 0) args[0] else null,
            else => null,
        },
    };
    const target = lit_node orelse return;
    const idx = &ctx.spec.indices.items[mod_idx];
    const lit_loc = ctx.spec.store.loc_of(target);
    const lit_span = idx.span_of(lit_loc) orelse return;
    const expr_span = idx.span_of(ctx.spec.store.loc_of(nid)) orelse return;
    const src = ctx.spec.sources.items[mod_idx].bytes;
    if (lit_span.start < expr_span.start or lit_span.end > expr_span.end) return;
    const before_raw = src[expr_span.start..expr_span.end];
    const after_raw = try splice_source(
        ctx.gpa,
        before_raw,
        lit_span.start - expr_span.start,
        lit_span.end - expr_span.start,
        "0",
    );
    defer ctx.gpa.free(after_raw);
    try ctx.add_site(
        .arith_zero,
        mod_idx,
        def_name,
        lit_loc.line_start,
        lit_loc.col_start,
        lit_span,
        "0",
        before_raw,
        after_raw,
    );
}

// ==================================================================== runner

/// Milliseconds since `start` (0 where there is no clock).
pub fn elapsed_ms_since(io: std.Io, start: std.Io.Timestamp) u64 {
    if (comptime builtin.target.os.tag == .freestanding) return 0;
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms < 1 << 50);
    assert(start.nanoseconds >= 0);
    return @intCast(@max(ms, 0));
}

/// Where a specification is loaded from.
pub const SpecSource = union(enum) {
    buffers: struct { tla_src: []const u8, cfg_src: []const u8 },
    file: struct {
        spec_path: []const u8,
        cfg_path: ?[]const u8,
        library_dirs: []const []const u8,
    },
};

/// Loads `source` and runs `run_loaded_fn(gpa, io, spec, opts, start)` on it. A specification that
/// cannot be loaded becomes a `.spec_error` `Result` (every quality engine's result has one).
pub fn run_source(
    comptime Result: type,
    comptime run_loaded_fn: anytype,
    gpa: Allocator,
    io: std.Io,
    source: SpecSource,
    opts: anytype,
) !Result {
    assert(opts.workers >= 1);
    const start = std.Io.Timestamp.now(io, .awake);
    const loaded = switch (source) {
        .buffers => |b| LoadedSpec.load_buffers(gpa, io, b.tla_src, b.cfg_src),
        .file => |f| LoadedSpec.load_file(gpa, io, f.spec_path, f.cfg_path, f.library_dirs),
    };
    const spec = loaded catch |err| {
        const elapsed = elapsed_ms_since(io, start);
        assert(elapsed < 1 << 50);
        const msg = try std.fmt.allocPrint(
            gpa,
            "Failed to load specification: {s}",
            .{@errorName(err)},
        );
        assert(msg.len > 0);
        return .{ .status = .spec_error, .message = msg, .elapsed_ms = elapsed };
    };
    defer spec.destroy(gpa);
    return run_loaded_fn(gpa, io, spec, opts, start);
}

/// Options for the unmodified-spec baseline run every quality engine starts with.
pub fn baseline_check_options(workers: u32, check_deadlock: bool) types.CheckOptions {
    assert(workers >= 1);
    assert(workers <= workers_max);
    return .{
        .workers = workers,
        .check_deadlock = check_deadlock,
        .quiet = true,
        .no_warning = true,
    };
}

/// The report message for a baseline run that did not pass.
pub fn baseline_failure_message(gpa: Allocator, base: *const types.CheckResult) ![]u8 {
    assert(base.status != .ok);
    return std.fmt.allocPrint(
        gpa,
        "Baseline specification failed ({s}): {s}",
        .{
            base.status.label(),
            base.violated_name orelse (base.message orelse "check failed"),
        },
    );
}

pub fn run_buffers(
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: []const u8,
    opts: MutateOptions,
) !MutateResult {
    assert(tla_src.len > 0);
    assert(opts.workers >= 1);
    const source: SpecSource = .{ .buffers = .{ .tla_src = tla_src, .cfg_src = cfg_src } };
    return run_source(MutateResult, run_loaded, gpa, io, source, opts);
}

pub fn run_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    opts: MutateOptions,
) !MutateResult {
    assert(spec_path.len > 0);
    assert(opts.workers >= 1);
    const source: SpecSource = .{ .file = .{
        .spec_path = spec_path,
        .cfg_path = cfg_path_opt,
        .library_dirs = opts.library_dirs,
    } };
    return run_source(MutateResult, run_loaded, gpa, io, source, opts);
}

fn run_loaded(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    opts: MutateOptions,
    start: std.Io.Timestamp,
) !MutateResult {
    assert(spec.sources.items.len >= 1);
    assert(opts.workers >= 1);
    var res: MutateResult = .{
        .invariants_count = @intCast(spec.cfg.invariants.items.len),
        .properties_count = @intCast(spec.cfg.properties.items.len),
        .min_score = opts.min_score,
        .oracle_only = opts.oracle_only,
    };
    errdefer res.deinit(gpa);
    if (res.invariants_count == 0 and res.properties_count == 0) {
        res.status = .no_oracles;
        res.message = try gpa.dupe(
            u8,
            "Mutation testing requires at least one INVARIANT or PROPERTY in the configuration.",
        );
        res.elapsed_ms = elapsed_ms_since(io, start);
        return res;
    }
    const base_buf = try spec.build_combined(gpa, 0, spec.sources.items[0].bytes);
    defer gpa.free(base_buf);
    const check_opts = baseline_check_options(opts.workers, opts.check_deadlock);
    var base = pipeline.check_buffers(gpa, io, base_buf, spec.cfg_text, check_opts);
    defer base.deinit(gpa);
    res.baseline_status = base.status;
    res.baseline_exit_code = base.exit_code();
    res.baseline_distinct = base.distinct;
    res.baseline_generated = base.generated;
    res.baseline_elapsed_ms = base.elapsed_ms;
    if (base.status != .ok) {
        res.status = .baseline_failed;
        res.message = try baseline_failure_message(gpa, &base);
        res.elapsed_ms = elapsed_ms_since(io, start);
        return res;
    }
    const mutant_depth: u32 = if (opts.depth_limit > 0)
        opts.depth_limit
    else
        @max(base.depth +| 4, 6);
    var mut_opts = check_opts;
    mut_opts.dfid_depth = mutant_depth;
    try execute_mutants(gpa, io, spec, mut_opts, opts, start, &res);
    try finalize_score(gpa, &res, elapsed_ms_since(io, start));
    return res;
}

fn execute_mutants(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    check_opts: types.CheckOptions,
    opts: MutateOptions,
    start: std.Io.Timestamp,
    res: *MutateResult,
) !void {
    assert(res.baseline_status == .ok);
    assert(check_opts.workers >= 1);
    var roles = try SpecRoles.analyze(gpa, spec);
    defer roles.deinit(gpa);
    var all_sites = try generate_mutants(gpa, spec, &roles);
    defer {
        for (all_sites.items) |*s| s.deinit(gpa);
        all_sites.deinit(gpa);
    }
    res.total_generated = @intCast(all_sites.items.len);
    const limit: usize = if (opts.max_mutants == 0)
        all_sites.items.len
    else
        @min(@as(usize, opts.max_mutants), all_sites.items.len);
    var k: usize = 0;
    while (k < limit) : (k += 1) {
        const pick = if (limit == all_sites.items.len) k else (k * all_sites.items.len) / limit;
        const site = take_site(&all_sites.items[pick], @intCast(k));
        var report: MutantReport = .{ .site = site };
        errdefer report.deinit(gpa);
        if (opts.timeout_ms > 0 and elapsed_ms_since(io, start) >= opts.timeout_ms) {
            report.outcome = .skipped_timeout;
            res.skipped_timeout += 1;
            res.timed_out += 1;
        } else {
            try evaluate_one_mutant(gpa, io, spec, check_opts, &report, res);
        }
        try res.reports.append(gpa, report);
    }
}

fn take_site(slot: *MutantSite, new_id: u32) MutantSite {
    assert(slot.replacement.len > 0);
    assert(slot.byte_start <= slot.byte_end);
    var moved = slot.*;
    moved.id = new_id;
    slot.* = .{
        .id = 0,
        .kind = .relational_flip,
        .module_index = 0,
        .file_name = &.{},
        .def_name = &.{},
        .line = 0,
        .col = 0,
        .byte_start = 0,
        .byte_end = 0,
        .replacement = &.{},
        .before_snippet = &.{},
        .after_snippet = &.{},
    };
    return moved;
}

fn evaluate_one_mutant(
    gpa: Allocator,
    io: std.Io,
    spec: *const LoadedSpec,
    check_opts: types.CheckOptions,
    report: *MutantReport,
    res: *MutateResult,
) !void {
    assert(report.site.module_index < spec.sources.items.len);
    assert(report.site.replacement.len > 0);
    const m_start = std.Io.Timestamp.now(io, .awake);
    const orig = spec.sources.items[report.site.module_index].bytes;
    const spliced = try splice_source(
        gpa,
        orig,
        report.site.byte_start,
        report.site.byte_end,
        report.site.replacement,
    );
    defer gpa.free(spliced);
    const combined = try spec.build_combined(gpa, report.site.module_index, spliced);
    defer gpa.free(combined);
    var check = pipeline.check_buffers(gpa, io, combined, spec.cfg_text, check_opts);
    defer check.deinit(gpa);
    report.elapsed_ms = elapsed_ms_since(io, m_start);
    switch (check.status) {
        .invariant, .property, .action_property, .assertion => |st| {
            report.outcome = .killed;
            report.kill_kind = switch (st) {
                .invariant => .invariant,
                .property => .property,
                .action_property => .action_property,
                .assertion => .assertion,
                else => unreachable,
            };
            res.killed += 1;
            res.killed_oracle += 1;
            const by = check.violated_name orelse st.label();
            report.killed_by = try gpa.dupe(u8, by);
        },
        .deadlock => {
            report.outcome = .killed_deadlock;
            report.kill_kind = .deadlock;
            res.killed += 1;
            res.killed_deadlock += 1;
            report.killed_by = try gpa.dupe(u8, "deadlock");
        },
        .assumption => {
            report.outcome = .killed_assumption;
            report.kill_kind = .assumption;
            res.killed += 1;
            res.killed_assumption += 1;
            const by = check.violated_name orelse "assumption";
            report.killed_by = try gpa.dupe(u8, by);
        },
        .ok => {
            report.outcome = .survived;
            res.survived += 1;
        },
        .parse_error, .config_error, .runtime_error, .tautology => {
            report.outcome = .errored;
            res.errored += 1;
            res.equivalent_or_error += 1;
            const why = check.message orelse check.status.label();
            report.detail = try compact_snippet(gpa, why);
        },
    }
    assert(res.killed == res.killed_oracle + res.killed_deadlock + res.killed_assumption);
}

fn finalize_score(gpa: Allocator, res: *MutateResult, elapsed_ms: u64) !void {
    assert(elapsed_ms < 1 << 50);
    assert(res.status == .ok);
    res.elapsed_ms = elapsed_ms;
    const total = res.total_tested();
    res.score_pct = if (total > 0)
        (@as(f64, @floatFromInt(res.killed)) * 100.0) / @as(f64, @floatFromInt(total))
    else
        0.0;
    res.oracle_score_pct = if (total > 0)
        (@as(f64, @floatFromInt(res.killed_oracle)) * 100.0) / @as(f64, @floatFromInt(total))
    else
        0.0;
    const gate_score = if (res.oracle_only) res.oracle_score_pct else res.score_pct;
    if (res.min_score) |min_s| {
        if (total == 0 or res.valid_mutants() == 0 or gate_score + 1e-9 < min_s) {
            res.status = .below_threshold;
            if (res.valid_mutants() == 0 and res.message == null) {
                res.message = try std.fmt.allocPrint(
                    gpa,
                    "No valid mutants evaluated ({d} errored, {d} timed out).",
                    .{ res.errored, res.timed_out },
                );
            }
        }
    } else if (res.valid_mutants() == 0) {
        res.status = .inconclusive;
        if (res.message == null) {
            res.message = try std.fmt.allocPrint(
                gpa,
                "Mutation testing inconclusive: 0 valid mutants ({d} errored, {d} timed out).",
                .{ res.errored, res.timed_out },
            );
        }
    }
}

// ==================================================================== formatting

pub fn write_text(w: *std.Io.Writer, res: *const MutateResult) std.Io.Writer.Error!void {
    assert(res.killed + res.survived <= res.reports.items.len);
    assert(res.elapsed_ms < 1 << 50);
    if (res.status == .no_oracles or res.status == .baseline_failed or res.status == .spec_error) {
        try w.print("Mutation testing aborted ({s}): {s}\n", .{
            res.status.label(),
            res.message orelse "unknown error",
        });
        return;
    }
    try w.print(
        "Baseline OK: {d} distinct states ({d} generated), {d} invariant(s), {d} property(ies) " ++
            "in {d}ms.\n",
        .{
            res.baseline_distinct,
            res.baseline_generated,
            res.invariants_count,
            res.properties_count,
            res.baseline_elapsed_ms,
        },
    );
    try w.print(
        "Mutation score: {d:.1}% ({d}/{d} killed [oracle={d}, deadlock={d}, assumption={d}], " ++
            "{d} survived, {d} errored, {d} timed_out) [{d} generated, {d}ms]\n",
        .{
            res.score_pct,
            res.killed,
            res.total_tested(),
            res.killed_oracle,
            res.killed_deadlock,
            res.killed_assumption,
            res.survived,
            res.errored,
            res.timed_out,
            res.total_generated,
            res.elapsed_ms,
        },
    );
    if (res.oracle_only or res.killed_deadlock > 0 or res.killed_assumption > 0) {
        try w.print(
            "Oracle-only score: {d:.1}% ({d}/{d} killed by invariant/property/assert)\n",
            .{ res.oracle_score_pct, res.killed_oracle, res.total_tested() },
        );
    }
    if (res.status == .inconclusive) {
        try w.print("\nInconclusive: {s}\n", .{res.message orelse "0 valid mutants evaluated"});
    }
    if (res.survived > 0) try write_surviving_mutants(w, res.reports.items);
    if (res.min_score) |min_s| {
        const tag = if (res.status == .ok) "PASS" else "FAIL";
        const shown = if (res.oracle_only) res.oracle_score_pct else res.score_pct;
        const mode = if (res.oracle_only) ", oracle-only" else "";
        try w.print("\nThreshold gate ({s}{s}): {d:.1}% vs --min-score {d:.1}%\n", .{
            tag, mode, shown, min_s,
        });
    }
}

fn write_surviving_mutants(
    w: *std.Io.Writer,
    reports: []const MutantReport,
) std.Io.Writer.Error!void {
    assert(reports.len > 0);
    assert(reports.len <= mutants_hard_cap);
    try w.writeAll("\nSurviving mutants (weak invariants or dead actions):\n");
    for (reports) |*r| {
        if (r.outcome != .survived) continue;
        try w.print("  {s}:{d}:{d} [{s}] in {s}: {s} -> {s}\n", .{
            r.site.file_name,
            r.site.line,
            r.site.col,
            r.site.kind.label(),
            r.site.def_name,
            r.site.before_snippet,
            r.site.after_snippet,
        });
    }
}

pub fn write_json(w: *std.Io.Writer, res: *const MutateResult) std.Io.Writer.Error!void {
    assert(res.killed + res.survived <= res.reports.items.len);
    assert(res.elapsed_ms < 1 << 50);
    try w.writeAll("{\"status\":");
    try write_json_string(w, res.status.label());
    if (res.message) |m| {
        try w.writeAll(",\"message\":");
        try write_json_string(w, m);
    }
    try w.print(
        ",\"baseline\":{{\"status\":\"{s}\",\"distinct\":{d}," ++
            "\"generated\":{d},\"elapsed_ms\":{d}}}",
        .{
            res.baseline_status.label(),
            res.baseline_distinct,
            res.baseline_generated,
            res.baseline_elapsed_ms,
        },
    );
    try w.print(
        ",\"killed\":{d},\"killed_oracle\":{d},\"killed_deadlock\":{d}," ++
            "\"killed_assumption\":{d},\"survived\":{d},\"errored\":{d},\"timed_out\":{d}," ++
            "\"equivalent_or_error\":{d},\"skipped_timeout\":{d},\"valid_mutants\":{d}," ++
            "\"total_tested\":{d},\"total_generated\":{d},\"score_pct\":{d:.2}," ++
            "\"oracle_score_pct\":{d:.2}",
        .{
            res.killed,
            res.killed_oracle,
            res.killed_deadlock,
            res.killed_assumption,
            res.survived,
            res.errored,
            res.timed_out,
            res.equivalent_or_error,
            res.skipped_timeout,
            res.valid_mutants(),
            res.total_tested(),
            res.total_generated,
            res.score_pct,
            res.oracle_score_pct,
        },
    );
    if (res.min_score) |ms| try w.print(",\"min_score\":{d:.2}", .{ms});
    if (res.oracle_only) try w.writeAll(",\"oracle_only\":true");
    try w.print(",\"elapsed_ms\":{d},\"mutants\":[", .{res.elapsed_ms});
    for (res.reports.items, 0..) |*r, i| {
        if (i > 0) try w.writeByte(',');
        try write_mutant_json(w, r);
    }
    try w.writeAll("]}\n");
}

fn write_mutant_json(w: *std.Io.Writer, r: *const MutantReport) std.Io.Writer.Error!void {
    assert(r.site.line >= 1);
    assert(r.site.col >= 1);
    try w.print(
        "{{\"id\":{d},\"kind\":\"{s}\",\"outcome\":\"{s}\",\"kill_kind\":\"{s}\",\"file\":",
        .{ r.site.id, r.site.kind.label(), r.outcome.label(), r.kill_kind.label() },
    );
    try write_json_string(w, r.site.file_name);
    try w.writeAll(",\"def\":");
    try write_json_string(w, r.site.def_name);
    try w.print(",\"line\":{d},\"col\":{d},\"before\":", .{ r.site.line, r.site.col });
    try write_json_string(w, r.site.before_snippet);
    try w.writeAll(",\"after\":");
    try write_json_string(w, r.site.after_snippet);
    if (r.killed_by) |kb| {
        try w.writeAll(",\"killed_by\":");
        try write_json_string(w, kb);
    }
    if (r.detail) |d| {
        try w.writeAll(",\"detail\":");
        try write_json_string(w, d);
    }
    try w.print(",\"elapsed_ms\":{d}}}", .{r.elapsed_ms});
}

// ==================================================================== CLI driver

const mutate_usage =
    \\Usage: ttla mutate [options] SPEC[.tla]
    \\
    \\Mutation testing for TLA+ specifications (verifies invariant & property strength).
    \\
    \\  -config FILE          configuration file (default: SPEC.cfg)
    \\  --max-mutants N       max mutants to test (default: 128, 0 = all)
    \\  --timeout-ms M        time budget in milliseconds (default: 0 = unlimited)
    \\  --depth-limit D       BFS depth cap per mutant (default: auto = baseline + 4)
    \\  --workers W           worker threads (or -workers N|auto, default: 1)
    \\  --min-score P         fail with exit 24 if mutation score < P (0..100)
    \\  --oracle-only         gate --min-score on invariant/property/assert kills only
    \\  -deadlock             disable deadlock checking
    \\  -DTLA-Library=DIRS    additional EXTENDS/INSTANCE module search directories
    \\  -json, --json         emit structured JSON report
    \\  --help, -help, -h     show this help
    \\
;

/// Command-line state every `ttla` quality subcommand (`mutate`, `quality`, `suite`) shares.
pub const CliBase = struct {
    /// The one positional argument (a spec or a suite manifest).
    positional: ?[]const u8 = null,
    help: bool = false,
    lib_dirs: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *CliBase, gpa: Allocator) void {
        assert(self.lib_dirs.items.len <= 256);
        assert(self.positional == null or self.positional.?.len > 0);
        self.lib_dirs.deinit(gpa);
    }
};

/// What a subcommand says to the user.
pub const CliText = struct {
    usage: []const u8,
    /// Printed (followed by the usage) when the positional argument is missing.
    missing: []const u8,
    /// Printed for an empty positional argument; null: fail without a message.
    empty_positional: ?[]const u8 = null,
};

/// Parses `argv` into `cli`, whose type has a `base: CliBase`, `fn parse_flag(*Cli, arg) bool`
/// for flags without a value and `fn parse_valued(*Cli, gpa, cpu_count, arg, val, w) !bool` for
/// options with one. Returns the exit code when the command is already decided (help, bad
/// usage, missing positional), or null when `cli.base.positional` is ready to run.
pub fn start_cli(
    comptime Cli: type,
    gpa: Allocator,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
    cli: *Cli,
    text: CliText,
) !?u8 {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    for (env_libs) |d| try cli.base.lib_dirs.append(gpa, d);
    if (!try parse_cli_argv(Cli, gpa, cpu_count, argv, cli, w, text)) return exit_usage;
    if (cli.base.help) {
        try w.writeAll(text.usage);
        return 0;
    }
    if (cli.base.positional == null) {
        try w.writeAll(text.missing);
        try w.writeAll(text.usage);
        return exit_usage;
    }
    return null;
}

fn parse_cli_argv(
    comptime Cli: type,
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    out: *Cli,
    w: *std.Io.Writer,
    text: CliText,
) !bool {
    assert(cpu_count >= 1);
    assert(out.base.positional == null);
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            out.base.help = true;
            return true;
        } else if (std.mem.eql(u8, arg, "-json") or std.mem.eql(u8, arg, "--json")) {
            out.opts.json_output = true;
        } else if (std.mem.startsWith(u8, arg, "-DTLA-Library=")) {
            try append_lib_list(gpa, &out.base.lib_dirs, arg["-DTLA-Library=".len..]);
        } else if (out.parse_flag(arg)) {
            continue;
        } else if (arg.len > 0 and arg[0] == '-') {
            if (!try parse_valued_cli(Cli, gpa, cpu_count, argv, &i, out, w)) return false;
        } else if (out.base.positional == null) {
            if (arg.len == 0) {
                if (text.empty_positional) |msg| try w.writeAll(msg);
                return false;
            }
            out.base.positional = arg;
        } else {
            try w.print("Error: unexpected extra argument {s}\n", .{arg});
            return false;
        }
    }
    return true;
}

fn parse_valued_cli(
    comptime Cli: type,
    gpa: Allocator,
    cpu_count: u32,
    argv: []const []const u8,
    idx: *usize,
    out: *Cli,
    w: *std.Io.Writer,
) !bool {
    const arg = argv[idx.*];
    assert(arg.len > 0 and arg[0] == '-');
    assert(cpu_count >= 1);
    if (idx.* + 1 >= argv.len) {
        try w.print("Error: missing value for option {s}\n", .{arg});
        return false;
    }
    const val = argv[idx.* + 1];
    if (std.mem.eql(u8, arg, "-DTLA-Library")) {
        try append_lib_list(gpa, &out.base.lib_dirs, val);
    } else if (!try out.parse_valued(gpa, cpu_count, arg, val, w)) {
        return false;
    }
    idx.* += 1;
    return true;
}

/// The worker count of `--workers VAL`: `auto` or 1..`workers_max`; null when invalid.
pub fn parse_workers(val: []const u8, cpu_count: u32) ?u32 {
    assert(cpu_count >= 1);
    if (std.mem.eql(u8, val, "auto")) return @min(cpu_count, workers_max);
    const n = std.fmt.parseUnsigned(u32, val, 10) catch 0;
    const res: ?u32 = if (n == 0 or n > workers_max) null else n;
    assert(res == null or res.? >= 1);
    assert(res == null or res.? <= workers_max);
    return res;
}

/// Appends the entries of a `:`-separated (`;` on Windows) directory list.
pub fn append_lib_list(gpa: Allocator, list: *std.ArrayList([]const u8), raw: []const u8) !void {
    assert(list.items.len <= 256);
    assert(raw.len < std.math.maxInt(u32));
    const sep: u8 = if (comptime builtin.target.os.tag == .windows) ';' else ':';
    var it = std.mem.splitScalar(u8, raw, sep);
    while (it.next()) |item| {
        if (item.len > 0 and list.items.len < 256) try list.append(gpa, item);
    }
}

/// `val` as an unsigned integer; null (after reporting `--name`) when it is not one.
fn parse_uint_option(
    comptime T: type,
    name: []const u8,
    val: []const u8,
    w: *std.Io.Writer,
) !?T {
    assert(name.len > 0);
    assert(@typeInfo(T).int.signedness == .unsigned);
    return std.fmt.parseUnsigned(T, val, 10) catch {
        try w.print("Error: invalid --{s} value: {s}\n", .{ name, val });
        return null;
    };
}

const ParsedCli = struct {
    base: CliBase = .{},
    config: ?[]const u8 = null,
    opts: MutateOptions = .{},

    fn deinit(self: *ParsedCli, gpa: Allocator) void {
        assert(self.opts.workers >= 1);
        self.base.deinit(gpa);
    }

    pub fn parse_flag(self: *ParsedCli, arg: []const u8) bool {
        assert(self.opts.workers >= 1);
        assert(self.opts.workers <= workers_max);
        if (std.mem.eql(u8, arg, "--oracle-only") or std.mem.eql(u8, arg, "-oracle-only")) {
            self.opts.oracle_only = true;
        } else if (std.mem.eql(u8, arg, "-deadlock")) {
            self.opts.check_deadlock = false;
        } else {
            return false;
        }
        return true;
    }

    pub fn parse_valued(
        self: *ParsedCli,
        gpa: Allocator,
        cpu_count: u32,
        arg: []const u8,
        val: []const u8,
        w: *std.Io.Writer,
    ) !bool {
        _ = gpa;
        assert(arg.len > 0 and arg[0] == '-');
        assert(cpu_count >= 1);
        if (std.mem.eql(u8, arg, "-config") or std.mem.eql(u8, arg, "--config")) {
            if (val.len == 0) return false;
            self.config = val;
        } else if (std.mem.eql(u8, arg, "--workers") or std.mem.eql(u8, arg, "-workers")) {
            self.opts.workers = parse_workers(val, cpu_count) orelse {
                try w.print("Error: invalid workers value: {s}\n", .{val});
                return false;
            };
        } else if (std.mem.eql(u8, arg, "--min-score") or std.mem.eql(u8, arg, "-min-score")) {
            const f = std.fmt.parseFloat(f64, val) catch -1.0;
            if (!std.math.isFinite(f) or f < 0.0 or f > 100.0) {
                try w.print("Error: --min-score expects 0..100, got {s}\n", .{val});
                return false;
            }
            self.opts.min_score = f;
        } else if (!try self.parse_numeric(arg, val, w)) {
            return false;
        }
        return true;
    }

    /// `--max-mutants`, `--timeout-ms` and `--depth-limit`.
    fn parse_numeric(self: *ParsedCli, arg: []const u8, val: []const u8, w: *std.Io.Writer) !bool {
        assert(arg.len > 0 and arg[0] == '-');
        assert(self.opts.workers >= 1);
        const name = if (std.mem.startsWith(u8, arg, "--")) arg[2..] else arg[1..];
        if (std.mem.eql(u8, name, "max-mutants")) {
            const n = try parse_uint_option(u32, name, val, w);
            self.opts.max_mutants = n orelse return false;
        } else if (std.mem.eql(u8, name, "timeout-ms")) {
            const n = try parse_uint_option(u64, name, val, w);
            self.opts.timeout_ms = n orelse return false;
        } else if (std.mem.eql(u8, name, "depth-limit")) {
            const n = try parse_uint_option(u32, name, val, w);
            self.opts.depth_limit = n orelse return false;
        } else {
            try w.print("Error: unsupported mutate option {s}\n", .{arg});
            return false;
        }
        return true;
    }
};

pub fn run_cli(
    gpa: Allocator,
    io: std.Io,
    cpu_count: u32,
    env_libs: []const []const u8,
    argv: []const []const u8,
    w: *std.Io.Writer,
) !u8 {
    assert(cpu_count >= 1);
    assert(argv.len < std.math.maxInt(u32));
    var parsed: ParsedCli = .{};
    defer parsed.deinit(gpa);
    const text: CliText = .{
        .usage = mutate_usage,
        .missing = "Error: mutate requires a SPEC[.tla] argument.\n",
        .empty_positional = "Error: empty spec path.\n",
    };
    if (try start_cli(ParsedCli, gpa, cpu_count, env_libs, argv, w, &parsed, text)) |code| {
        return code;
    }
    parsed.opts.library_dirs = parsed.base.lib_dirs.items;
    var paths = try resolve_spec_paths(gpa, parsed.base.positional.?, parsed.config);
    defer paths.deinit(gpa);
    var res = try run_file(gpa, io, paths.spec_path, paths.config_path, parsed.opts);
    defer res.deinit(gpa);
    if (parsed.opts.json_output) {
        try write_json(w, &res);
    } else {
        try write_text(w, &res);
    }
    return res.exit_code();
}

// ==================================================================== tests

const testing = std.testing;

test "LineIndex handles ASCII, tabs, and multi-byte UTF-8 spans" {
    const gpa = testing.allocator;
    const src = "  x <= 5\n\ty \xe2\x89\xa4 3\n";
    var idx = try LineIndex.init(gpa, src);
    defer idx.deinit(gpa);
    const s1 = idx.span_of(.{ .line_start = 1, .col_start = 5, .line_end = 1, .col_end = 6 }).?;
    try testing.expectEqualStrings("<=", src[s1.start..s1.end]);
    const s2 = idx.span_of(.{ .line_start = 2, .col_start = 11, .line_end = 2, .col_end = 11 }).?;
    try testing.expectEqualStrings("\xe2\x89\xa4", src[s2.start..s2.end]);
}

test "mutate distinguishes strong invariants from weak invariants on counter spec" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE MutCounter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == /\ x < 3
        \\       /\ x' = x + 1
        \\Reset == /\ x = 3
        \\         /\ x' = 0
        \\Next == Inc \/ Reset
        \\WeakInv == x >= 0
        \\StrongInv == x \in 0..3
        \\====
    ;
    const weak_cfg = "INIT Init\nNEXT Next\nINVARIANT WeakInv\nCHECK_DEADLOCK FALSE\n";
    const strong_cfg = "INIT Init\nNEXT Next\nINVARIANT StrongInv\nCHECK_DEADLOCK FALSE\n";

    var weak_res = try run_buffers(gpa, io, tla, weak_cfg, .{ .max_mutants = 64 });
    defer weak_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, weak_res.status);
    try testing.expect(weak_res.survived > 0);
    try testing.expect(weak_res.total_generated >= 6);

    var strong_res = try run_buffers(gpa, io, tla, strong_cfg, .{ .max_mutants = 64 });
    defer strong_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, strong_res.status);
    try testing.expect(strong_res.killed > weak_res.killed);
    try testing.expect(strong_res.score_pct > weak_res.score_pct);

    var gated = try run_buffers(gpa, io, tla, weak_cfg, .{ .max_mutants = 64, .min_score = 99.0 });
    defer gated.deinit(gpa);
    try testing.expectEqual(MutateStatus.below_threshold, gated.status);
    try testing.expectEqual(exit_gate_failed, gated.exit_code());
}

test "mutate kills fairness weakening when liveness property depends on fairness" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE MutFair ----
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x = 0 /\ x' = 1
        \\Next == Step \/ UNCHANGED x
        \\Spec == Init /\ [][Next]_x /\ WF_x(Step)
        \\EventuallyDone == <>(x = 1)
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nPROPERTY EventuallyDone\nCHECK_DEADLOCK FALSE\n";
    var res = try run_buffers(gpa, io, tla, cfg, .{ .max_mutants = 64 });
    defer res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, res.status);
    var saw_fairness_kill = false;
    for (res.reports.items) |r| {
        if (r.site.kind == .fairness_weaken and r.outcome == .killed) saw_fairness_kill = true;
    }
    try testing.expect(saw_fairness_kill);
}

test "mutate fast-fails on failing baseline or missing oracles and formats JSON/text" {
    const gpa = testing.allocator;
    const io = testing.io;
    const tla =
        \\---- MODULE MutFail ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1
        \\BadInv == x = 0
        \\====
    ;
    var no_inv = try run_buffers(gpa, io, tla, "INIT Init\nNEXT Next\n", .{});
    defer no_inv.deinit(gpa);
    try testing.expectEqual(MutateStatus.no_oracles, no_inv.status);
    try testing.expectEqual(@as(u8, 151), no_inv.exit_code());

    var bad_base = try run_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT BadInv\n", .{});
    defer bad_base.deinit(gpa);
    try testing.expectEqual(MutateStatus.baseline_failed, bad_base.status);
    try testing.expectEqual(@as(u8, 12), bad_base.exit_code());

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_json(&aw.writer, &bad_base);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"baseline_failed\"") != null);
    aw.clearRetainingCapacity();
    try write_text(&aw.writer, &bad_base);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "aborted") != null);
}

test "mutate kills SF->WF weakening and supports multi-module EXTENDS" {
    const gpa = testing.allocator;
    const io = testing.io;
    const sf_tla =
        \\---- MODULE MutSF ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Flip == x \in {0, 1} /\ x' = 1 - x
        \\Finish == x = 1 /\ x' = 2
        \\Next == Flip \/ Finish
        \\Spec == Init /\ [][Next]_x /\ WF_x(Flip) /\ SF_x(Finish)
        \\Done == <>(x = 2)
        \\====
    ;
    const sf_cfg = "SPECIFICATION Spec\nPROPERTY Done\nCHECK_DEADLOCK FALSE\n";
    var sf_res = try run_buffers(gpa, io, sf_tla, sf_cfg, .{ .max_mutants = 64 });
    defer sf_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, sf_res.status);
    var saw_sf_kill = false;
    for (sf_res.reports.items) |r| {
        if (r.site.kind == .fairness_weaken and r.outcome == .killed) saw_sf_kill = true;
    }
    try testing.expect(saw_sf_kill);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Helper.tla", .data =
        \\---- MODULE Helper ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x < 2 /\ x' = x + 1
        \\Reset == x = 2 /\ x' = 0
        \\Next == Step \/ Reset
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Root.tla", .data =
        \\---- MODULE Root ----
        \\EXTENDS Helper
        \\Safe == x \in 0..2
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "Root.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n",
    });
    const path = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "Root.tla" });
    defer gpa.free(path);
    var mm_res = try run_file(gpa, io, path, null, .{ .max_mutants = 24 });
    defer mm_res.deinit(gpa);
    try testing.expectEqual(MutateStatus.ok, mm_res.status);
    try testing.expect(mm_res.killed > 0);
}

test "mutate CLI runs end-to-end on temp files without leaks" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "M.tla", .data =
        \\---- MODULE M ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\Inv == x \in 0..2
        \\====
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "M.cfg",
        .data = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
    });
    const path = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "M.tla" });
    defer gpa.free(path);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const args = &.{ "--max-mutants", "20", "-json", path };
    const code = try run_cli(gpa, io, 2, &.{}, args, &aw.writer);
    try testing.expectEqual(@as(u8, 0), code);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"score_pct\":") != null);
}

test "mutate counts errored and timed_out mutants in denominator and distinguishes deadlock kills" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Errored mutants (out-of-bounds sequence index on mutation) must reduce score below 100%.
    const err_tla =
        \\---- MODULE MutErr ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE idx
        \\SeqVals == <<10, 20>>
        \\Init == idx = 1
        \\Next == (idx = 1 /\ idx' = idx + 1) \/ (idx = 2 /\ idx' = 1)
        \\Inv == SeqVals[idx] > 0 /\ idx \in 1..2
        \\====
    ;
    const err_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var err_res = try run_buffers(gpa, io, err_tla, err_cfg, .{
        .max_mutants = 64,
        .min_score = 100.0,
    });
    defer err_res.deinit(gpa);
    try testing.expect(err_res.errored > 0);
    try testing.expectEqual(
        err_res.total_tested(),
        err_res.killed + err_res.survived + err_res.errored + err_res.timed_out,
    );
    try testing.expect(err_res.score_pct < 100.0);
    try testing.expectEqual(MutateStatus.below_threshold, err_res.status);
    try testing.expectEqual(exit_gate_failed, err_res.exit_code());

    // 2. Timed-out mutants (and all-errored/timed-out cases) never inflate score to 100%.
    var synthetic: MutateResult = .{
        .killed = 2,
        .killed_oracle = 2,
        .errored = 1,
        .timed_out = 1,
        .equivalent_or_error = 1,
        .skipped_timeout = 1,
        .min_score = 80.0,
    };
    try synthetic.reports.appendNTimes(gpa, .{
        .site = .{
            .id = 0,
            .kind = .relational_flip,
            .module_index = 0,
            .file_name = &.{},
            .def_name = &.{},
            .line = 1,
            .col = 1,
            .byte_start = 0,
            .byte_end = 0,
            .replacement = &.{},
            .before_snippet = &.{},
            .after_snippet = &.{},
        },
        .outcome = .killed,
    }, 4);
    defer synthetic.deinit(gpa);
    try finalize_score(gpa, &synthetic, 10);
    try testing.expectEqual(@as(u32, 4), synthetic.total_tested());
    try testing.expectApproxEqAbs(@as(f64, 50.0), synthetic.score_pct, 0.01);
    try testing.expectEqual(MutateStatus.below_threshold, synthetic.status);

    var all_bad: MutateResult = .{
        .errored = 2,
        .timed_out = 1,
        .equivalent_or_error = 2,
        .skipped_timeout = 1,
    };
    defer all_bad.deinit(gpa);
    try finalize_score(gpa, &all_bad, 10);
    try testing.expectEqual(MutateStatus.inconclusive, all_bad.status);
    try testing.expectEqual(exit_gate_failed, all_bad.exit_code());

    // 3. Deadlock kills are tracked separately from oracle kills in counts and output.
    const dl_tla =
        \\---- MODULE MutDeadlock ----
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x = 0 /\ x' = 1
        \\Back == x = 1 /\ x' = 0
        \\Next == Step \/ Back
        \\TrueInv == x = x
        \\====
    ;
    const dl_cfg = "INIT Init\nNEXT Next\nINVARIANT TrueInv\nCHECK_DEADLOCK TRUE\n";
    var dl_res = try run_buffers(gpa, io, dl_tla, dl_cfg, .{ .max_mutants = 32 });
    defer dl_res.deinit(gpa);
    try testing.expect(dl_res.killed_deadlock > 0);
    try testing.expectEqual(@as(u32, 0), dl_res.killed_oracle);
    try testing.expectApproxEqAbs(@as(f64, 0.0), dl_res.oracle_score_pct, 0.01);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_text(&aw.writer, &dl_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "deadlock=") != null);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "Oracle-only score:") != null);
    aw.clearRetainingCapacity();
    try write_json(&aw.writer, &dl_res);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"killed_deadlock\":") != null);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"killed_oracle\":0") != null);

    // 4. --oracle-only rejects deadlock-only kills under --min-score.
    var oo_res = try run_buffers(gpa, io, dl_tla, dl_cfg, .{
        .max_mutants = 32,
        .min_score = 50.0,
        .oracle_only = true,
    });
    defer oo_res.deinit(gpa);
    try testing.expect(oo_res.killed_deadlock > 0);
    try testing.expectEqual(@as(u32, 0), oo_res.killed_oracle);
    try testing.expectEqual(MutateStatus.below_threshold, oo_res.status);
    try testing.expectEqual(exit_gate_failed, oo_res.exit_code());

    // 5. Boolean/relational operator mutation sites report exact operator (line, col).
    const pos_tla =
        \\---- MODULE PosCol ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x = 0   /\ x = 0) /\ x' = 1
        \\Inv == x \in {0, 1}
        \\====
    ;
    const pos_cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var pos_res = try run_buffers(gpa, io, pos_tla, pos_cfg, .{ .max_mutants = 32 });
    defer pos_res.deinit(gpa);
    var saw_bool = false;
    for (pos_res.reports.items) |*r| {
        if (r.site.kind == .boolean_flip) {
            saw_bool = true;
            try testing.expectEqual(@as(u32, 4), r.site.line);
            try testing.expectEqual(@as(u32, 18), r.site.col);
        }
    }
    try testing.expect(saw_bool);
}
