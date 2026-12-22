//! Shared test scaffolding for the lower engine layers (`parser`, `eval`, `general_ir`,
//! `general_bfs`, `symbolic`, `cache`, `liveness`, ...).
//!
//! This module must never import `pipeline.zig` (see the `zig-no-pipeline-cycle` ast-grep
//! rule): every lower module's tests depend on it. Pipeline-level helpers live in
//! `pipeline_check_tests.zig`.
//!
//! Only use it from `test` blocks: it relies on `std.testing` (`tmpDir`, `io`).
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const testing = std.testing;

const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const pcal = @import("pcal/mod.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ModelEnv = eval.ModelEnv;

/// `.cfg` with the usual explicit `INIT`/`NEXT` pair.
pub const cfg_init_next = "INIT Init\nNEXT Next\n";
/// `cfg_init_next` plus an `INVARIANT Inv`.
pub const cfg_init_next_inv = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
/// `.cfg` driven by a temporal `Spec` formula.
pub const cfg_spec = "SPECIFICATION Spec\n";
/// `cfg_spec` plus an `INVARIANT Inv`.
pub const cfg_spec_inv = "SPECIFICATION Spec\nINVARIANT Inv\n";

/// A scratch directory under `.zig-cache/tmp` plus a threaded `std.Io` for it.
///
/// Pinned: `io()` hands out a pointer into `threaded`, so place the value before calling
/// `io()` and never move it afterwards.
pub const TmpIo = struct {
    tmp: testing.TmpDir,
    threaded: std.Io.Threaded,

    /// Creates the directory. Release with `deinit`.
    pub fn init(gpa: Allocator) TmpIo {
        return .{
            .tmp = testing.tmpDir(.{}),
            .threaded = std.Io.Threaded.init(gpa, .{}),
        };
    }

    /// Deletes the directory tree and stops the IO threads.
    pub fn deinit(self: *TmpIo) void {
        self.tmp.cleanup();
        self.threaded.deinit();
        self.* = undefined;
    }

    pub fn io(self: *TmpIo) std.Io {
        return self.threaded.io();
    }

    /// The directory as a cwd-relative path, `.zig-cache/tmp/<sub_path>`. Caller frees.
    pub fn dir_path(self: *const TmpIo, gpa: Allocator) ![]u8 {
        const out = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &self.tmp.sub_path });
        assert(out.len > 0);
        return out;
    }

    /// `rel` inside the directory as a cwd-relative path. Caller frees.
    pub fn join(self: *const TmpIo, gpa: Allocator, rel: []const u8) ![]u8 {
        assert(rel.len > 0);
        assert(!std.fs.path.isAbsolute(rel));
        const out = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &self.tmp.sub_path, rel });
        assert(out.len > rel.len);
        return out;
    }

    /// Writes `data` to `rel` inside the directory, creating missing parent directories.
    pub fn write_file(self: *TmpIo, rel: []const u8, data: []const u8) !void {
        assert(rel.len > 0);
        assert(!std.fs.path.isAbsolute(rel));
        const io_ = self.io();
        if (std.fs.path.dirname(rel)) |parent| try self.tmp.dir.createDirPath(io_, parent);
        try self.tmp.dir.writeFile(io_, .{ .sub_path = rel, .data = data });
    }
};

/// A parsed `.tla` + `.cfg` pair: string pool, AST store, root module and cfg.
///
/// Pinned: the store and cfg point into `strings`, so initialize in place and do not move.
/// Failed inits free everything themselves; call `deinit` only after a successful init.
pub const ParsedSpec = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    root: ast.ModuleId,
    cfg_ready: bool,

    /// Parses `tla_src` as one module (no EXTENDS resolution through the loader) and `cfg_src`.
    pub fn init_in_place(
        self: *ParsedSpec,
        gpa: Allocator,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        return self.init_stubbed_in_place(gpa, &.{}, tla_src, cfg_src);
    }

    /// Like `init_in_place`, but first parses each module in `stubs` (dependencies of `tla_src`,
    /// in order) into the same store.
    pub fn init_stubbed_in_place(
        self: *ParsedSpec,
        gpa: Allocator,
        stubs: []const []const u8,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        try self.open(gpa);
        errdefer self.deinit(gpa);
        var diag: parser.Diagnostic = .{};
        for (stubs) |stub| {
            _ = try parser.parse_module_diagnostic(gpa, &self.strings, &self.store, stub, &diag);
        }
        self.root = try parser.parse_module_diagnostic(
            gpa,
            &self.strings,
            &self.store,
            tla_src,
            &diag,
        );
        try self.parse_cfg(gpa, cfg_src);
        assert(self.cfg_ready);
        assert(self.root < self.store.modules.items.len);
    }

    /// Like `init_in_place`, but resolves `tla_src` and its EXTENDS/INSTANCE dependencies
    /// (standard, community and sibling modules in the same text) through the module loader.
    pub fn init_loaded_in_place(
        self: *ParsedSpec,
        gpa: Allocator,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        try self.open(gpa);
        errdefer self.deinit(gpa);
        var loaded: module_loader.Loaded = .{};
        var diag: parser.Diagnostic = .{};
        try module_loader.load_source(
            gpa,
            testing.io,
            &self.strings,
            &self.store,
            tla_src,
            &loaded,
            &diag,
        );
        self.root = loaded.root;
        loaded.deinit(gpa);
        try self.parse_cfg(gpa, cfg_src);
        assert(self.cfg_ready);
        assert(self.root < self.store.modules.items.len);
    }

    fn open(self: *ParsedSpec, gpa: Allocator) !void {
        try intern.StringPool.init_in_place(&self.strings, gpa);
        ast.AstStore.init_in_place(&self.store);
        self.root = ast.invalid_id;
        self.cfg_ready = false;
        assert(self.store.nodes.items.len == 0);
        assert(!self.cfg_ready);
    }

    fn parse_cfg(self: *ParsedSpec, gpa: Allocator, cfg_src: []const u8) !void {
        assert(!self.cfg_ready);
        try cfg_parser.parse(gpa, &self.strings, cfg_src, &self.cfg);
        self.cfg_ready = true;
        assert(self.cfg_ready);
    }

    pub fn deinit(self: *ParsedSpec, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.cfg_ready) self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }
};

/// A `ParsedSpec` together with the frozen `eval.ModelEnv` built from it.
///
/// Pinned: `env` points into `spec`. Initialize in place; on error nothing is left to free,
/// on success release with `deinit`. Setup failures print TLC's error text to stderr.
pub const TestModel = struct {
    spec: ParsedSpec,
    env: ModelEnv,

    /// Parses `tla_src` and `cfg_src` into a ready `env`.
    pub fn init_in_place(
        self: *TestModel,
        gpa: Allocator,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        try self.spec.init_in_place(gpa, tla_src, cfg_src);
        errdefer self.spec.deinit(gpa);
        try self.open_env(gpa);
        assert(self.env.frozen);
    }

    /// Like `init_in_place`, but first parses each module in `stubs` into the same store.
    pub fn init_stubbed_in_place(
        self: *TestModel,
        gpa: Allocator,
        stubs: []const []const u8,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        try self.spec.init_stubbed_in_place(gpa, stubs, tla_src, cfg_src);
        errdefer self.spec.deinit(gpa);
        try self.open_env(gpa);
        assert(self.env.frozen);
    }

    /// Like `init_in_place`, but resolves `tla_src` and its EXTENDS through the module loader.
    pub fn init_loaded_in_place(
        self: *TestModel,
        gpa: Allocator,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        try self.spec.init_loaded_in_place(gpa, tla_src, cfg_src);
        errdefer self.spec.deinit(gpa);
        try self.open_env(gpa);
        assert(self.env.frozen);
    }

    fn open_env(self: *TestModel, gpa: Allocator) !void {
        assert(self.spec.cfg_ready);
        assert(self.spec.root < self.spec.store.modules.items.len);
        var err_text: std.ArrayList(u8) = .empty;
        defer err_text.deinit(gpa);
        ModelEnv.init_in_place_diag(
            &self.env,
            gpa,
            &self.spec.strings,
            &self.spec.store,
            self.spec.root,
            &self.spec.cfg,
            &err_text,
        ) catch |err| {
            std.debug.print("test model setup failed ({t}): {s}\n", .{ err, err_text.items });
            return err;
        };
        assert(self.env.frozen);
    }

    pub fn deinit(self: *TestModel, gpa: Allocator) void {
        assert(self.env.frozen);
        self.env.deinit();
        self.spec.deinit(gpa);
    }
};

/// A string pool, value pool and builtin context for one test.
pub const TestPools = struct {
    strings: intern.StringPool,
    pool: value.ValuePool,
    ctx: stdlib.Ctx,

    pub fn init(self: *TestPools) !void {
        try self.strings.init_in_place(testing.allocator);
        errdefer self.strings.deinit(testing.allocator);
        try self.pool.init_in_place(testing.allocator, &self.strings);
        self.ctx = stdlib.Ctx.init(testing.allocator, &self.pool);
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
    }

    pub fn deinit(self: *TestPools) void {
        assert(self.pool.consistent());
        assert(self.ctx.pool == &self.pool);
        self.ctx.deinit();
        self.pool.deinit();
        self.strings.deinit(testing.allocator);
    }

    pub fn expect(self: *TestPools, v: value.ValueId, want: []const u8) !void {
        assert(v != value.none);
        assert(want.len <= std.math.maxInt(u32));
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(testing.allocator);
        try self.pool.format_value(v, &out);
        try testing.expectEqualStrings(want, out.items);
    }
};

const toggle_spec =
    \\---- MODULE Toggle ----
    \\VARIABLE x
    \\Init == x = 0
    \\Next == x' = IF x = 0 THEN 1 ELSE 0
    \\Inv == x \in {0, 1}
    \\====
;

const count_spec =
    \\---- MODULE Count ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\Inv == x <= 3
    \\====
;

test "TmpIo writes nested files, names its directory and leaks nothing" {
    const gpa = testing.allocator;
    var t = TmpIo.init(gpa);
    defer t.deinit();
    try t.write_file("top.txt", "one");
    try t.write_file("sub/dir/leaf.txt", "two");

    const dir = try t.dir_path(gpa);
    defer gpa.free(dir);
    const leaf = try t.join(gpa, "sub/dir/leaf.txt");
    defer gpa.free(leaf);
    try testing.expect(std.mem.startsWith(u8, dir, ".zig-cache"));
    try testing.expect(std.mem.endsWith(u8, dir, &t.tmp.sub_path));
    try testing.expect(std.mem.startsWith(u8, leaf, dir));

    const got = try std.Io.Dir.cwd().readFileAlloc(t.io(), leaf, gpa, .limited(64));
    defer gpa.free(got);
    try testing.expectEqualStrings("two", got);
    const top = try t.tmp.dir.readFileAlloc(t.io(), "top.txt", gpa, .limited(64));
    defer gpa.free(top);
    try testing.expectEqualStrings("one", top);
}

test "ParsedSpec parses plain and loaded specs and leaks nothing" {
    const gpa = testing.allocator;
    var plain: ParsedSpec = undefined;
    try plain.init_in_place(gpa, toggle_spec, cfg_init_next_inv);
    defer plain.deinit(gpa);
    try testing.expectEqualStrings("Init", plain.strings.get(plain.cfg.init_name));
    try testing.expectEqualStrings("Next", plain.strings.get(plain.cfg.next_name));
    try testing.expectEqual(@as(usize, 1), plain.cfg.invariants.items.len);

    var loaded: ParsedSpec = undefined;
    try loaded.init_loaded_in_place(gpa, count_spec, cfg_init_next);
    defer loaded.deinit(gpa);
    try testing.expect(loaded.root < loaded.store.modules.items.len);
    try testing.expectEqual(@as(usize, 0), loaded.cfg.invariants.items.len);
}

test "ParsedSpec and TestModel free everything when init fails" {
    const gpa = testing.allocator;
    var bad: ParsedSpec = undefined;
    if (bad.init_in_place(gpa, "not a module", cfg_init_next)) |_| {
        bad.deinit(gpa);
        return error.TestUnexpectedResult;
    } else |err| try testing.expect(err != error.OutOfMemory);

    var bad_model: TestModel = undefined;
    if (bad_model.init_loaded_in_place(gpa, "not a module", cfg_init_next)) |_| {
        bad_model.deinit(gpa);
        return error.TestUnexpectedResult;
    } else |err| try testing.expect(err != error.OutOfMemory);
}

test "TestModel builds a frozen env in place, plain and loaded, and leaks nothing" {
    const gpa = testing.allocator;
    var plain: TestModel = undefined;
    try plain.init_in_place(gpa, toggle_spec, cfg_init_next_inv);
    defer plain.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), plain.env.var_count());

    var loaded: TestModel = undefined;
    try loaded.init_loaded_in_place(gpa, count_spec, cfg_init_next_inv);
    defer loaded.deinit(gpa);
    try testing.expectEqual(@as(u32, 1), loaded.env.var_count());
    try testing.expect(loaded.env.frozen);
}

test "TestPools initializes, formats a value and leaks nothing" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const v = try t.pool.mk_int(42);
    try t.expect(v, "42");
}

/// Reusable `pcal.elaborate.ParseHooks` adapter backed by `parser.parse_module`.
pub const PcalElabHooks = struct {
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *ast.AstStore,
    arena: std.heap.ArenaAllocator,

    pub fn init(gpa: Allocator, strings: *intern.StringPool, store: *ast.AstStore) PcalElabHooks {
        assert(store.nodes.items.len == store.locs.items.len);
        assert(strings.bytes.items.len <= std.math.maxInt(u32));
        return .{
            .gpa = gpa,
            .strings = strings,
            .store = store,
            .arena = std.heap.ArenaAllocator.init(gpa),
        };
    }

    pub fn deinit(self: *PcalElabHooks) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        assert(self.strings.bytes.items.len <= std.math.maxInt(u32));
        self.arena.deinit();
    }

    pub fn hooks(self: *PcalElabHooks) pcal.elaborate.ParseHooks {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        assert(self.strings.bytes.items.len <= std.math.maxInt(u32));
        return .{
            .ctx = self,
            .parse_expr = parse_expr_cb,
            .parse_defs = parse_defs_cb,
        };
    }

    fn shift_locs(self: *PcalElabHooks, from: usize, base: pcal.SrcLoc) void {
        assert(from <= self.store.locs.items.len);
        assert(base.line_start >= 1);
        for (self.store.locs.items[from..]) |*sl| {
            sl.line_start = base.line_start;
            sl.col_start = base.col_start;
            sl.line_end = base.line_end;
            sl.col_end = base.col_end;
        }
    }

    fn parse_frag_defs(
        self: *PcalElabHooks,
        frag: []const u8,
        loc: pcal.SrcLoc,
    ) anyerror![]const ast.DefId {
        assert(frag.len > 0);
        assert(loc.line_start >= 1);
        const n0 = self.store.locs.items.len;
        const mid = try parser.parse_module(self.gpa, self.strings, self.store, frag);
        self.shift_locs(n0, loc);
        return ast.AstStore.get_slice(
            ast.DefId,
            &self.store.def_ids,
            self.store.modules.items[mid].defs,
        );
    }

    fn parse_expr_cb(ctx: *anyopaque, text: []const u8, loc: pcal.SrcLoc) anyerror!u32 {
        const self: *PcalElabHooks = @ptrCast(@alignCast(ctx));
        const frag = try std.fmt.allocPrint(
            self.arena.allocator(),
            "---- MODULE _E ----\n_expr == {s}\n====\n",
            .{text},
        );
        const defs = try self.parse_frag_defs(frag, loc);
        assert(defs.len == 1);
        return self.store.defs.items[defs[0]].body;
    }

    fn parse_defs_cb(ctx: *anyopaque, text: []const u8, loc: pcal.SrcLoc) anyerror![]u32 {
        const self: *PcalElabHooks = @ptrCast(@alignCast(ctx));
        const frag = try std.fmt.allocPrint(
            self.arena.allocator(),
            "---- MODULE _D ----\n{s}\n====\n",
            .{text},
        );
        const defs = try self.parse_frag_defs(frag, loc);
        for (defs) |did| {
            self.store.defs.items[did].loc.line_start = loc.line_start;
            self.store.defs.items[did].loc.col_start = loc.col_start;
            self.store.defs.items[did].loc.line_end = loc.line_end;
            self.store.defs.items[did].loc.col_end = loc.col_end;
        }
        return self.arena.allocator().dupe(u32, defs);
    }
};

/// Translates `src` and parses the generated module into fresh `(strings, store)`.
pub fn parse_translated_pcal(
    gpa: Allocator,
    src: []const u8,
    strings: *intern.StringPool,
    store: *ast.AstStore,
) !ast.ModuleId {
    assert(src.len > 0);
    var tr = try pcal.translate_with_map(gpa, src, .{});
    defer tr.deinit(gpa);
    try strings.init_in_place(gpa);
    errdefer strings.deinit(gpa);
    ast.AstStore.init_in_place(store);
    errdefer store.deinit(gpa);
    return parser.parse_module(gpa, strings, store, tr.output);
}

/// Elaborates `src` directly into fresh `(strings, store)` and attaches `ext` module names.
pub fn elaborate_pcal_into_store(
    gpa: Allocator,
    src: []const u8,
    name: []const u8,
    ext: []const []const u8,
    strings: *intern.StringPool,
    store: *ast.AstStore,
) !?pcal.elaborate.ElabResult {
    assert(src.len > 0);
    assert(name.len > 0);
    try strings.init_in_place(gpa);
    errdefer strings.deinit(gpa);
    ast.AstStore.init_in_place(store);
    errdefer store.deinit(gpa);
    var eh = PcalElabHooks.init(gpa, strings, store);
    defer eh.deinit();
    var el = (try pcal.elaborate.elaborate_source(
        gpa,
        src,
        name,
        .{},
        strings,
        store,
        eh.hooks(),
    )) orelse return null;
    errdefer el.deinit(gpa);
    if (ext.len > 0) {
        var ext_ids: std.ArrayList(intern.StrId) = .empty;
        defer ext_ids.deinit(gpa);
        for (ext) |en| try ext_ids.append(gpa, try strings.intern(gpa, en));
        store.modules.items[el.module_id].extends = try ast.AstStore.add_slice(
            intern.StrId,
            &store.str_ids,
            gpa,
            ext_ids.items,
        );
    }
    return el;
}

fn expect_same_mod_shape(
    pa: *const intern.StringPool,
    sa: *const ast.AstStore,
    ma: ast.ModuleId,
    pb: *const intern.StringPool,
    sb: *const ast.AstStore,
    mb: ast.ModuleId,
) !void {
    const moda = sa.modules.items[ma];
    const modb = sb.modules.items[mb];
    const va = ast.AstStore.get_slice(ast.StrId, &sa.str_ids, moda.variables);
    const vb = ast.AstStore.get_slice(ast.StrId, &sb.str_ids, modb.variables);
    try testing.expectEqual(va.len, vb.len);
    for (va, vb) |a, b| try testing.expectEqualStrings(pa.get(a), pb.get(b));
    const ca = ast.AstStore.get_slice(ast.Param, &sa.params, moda.constants);
    const cb = ast.AstStore.get_slice(ast.Param, &sb.params, modb.constants);
    try testing.expectEqual(ca.len, cb.len);
    for (ca, cb) |a, b| {
        try testing.expectEqualStrings(pa.get(a.name), pb.get(b.name));
        try testing.expectEqual(a.arity, b.arity);
    }
    const da = ast.AstStore.get_slice(ast.DefId, &sa.def_ids, moda.defs);
    const db = ast.AstStore.get_slice(ast.DefId, &sb.def_ids, modb.defs);
    try testing.expectEqual(da.len, db.len);
    for (da, db) |ida, idb| {
        const dfa = sa.defs.items[ida];
        const dfb = sb.defs.items[idb];
        try testing.expectEqualStrings(pa.get(dfa.name), pb.get(dfb.name));
        try testing.expectEqual(dfa.params.len, dfb.params.len);
    }
}

test "pcal elaborate matches parse(translate) AST structure and SrcLoc provenance" {
    const gpa = testing.allocator;
    const cases = [_]struct { name: []const u8, src: []const u8, min_line: u32, max_line: u32 }{
        .{
            .name = "Single",
            .src = "---- MODULE Single ----\nEXTENDS Naturals\n" ++
                "(* --algorithm Single {\n" ++
                "  variables x = 0;\n" ++
                "  {\n" ++
                "    A: x := x + 1;\n" ++
                "    B: skip;\n" ++
                "  }\n" ++
                "} *)\n====\n",
            .min_line = 3,
            .max_line = 9,
        },
        .{
            .name = "Multi",
            .src = "---- MODULE Multi ----\nEXTENDS Naturals, Sequences\n" ++
                "(* --fair algorithm Multi {\n" ++
                "  variables g = 0;\n" ++
                "  define { Procs == {1, 2} }\n" ++
                "  procedure P(n = 0) variables v = 0; { save: v := n; return; }\n" ++
                "  fair process (w \\in Procs) {\n" ++
                "    a: either { g := self; } or { await g = 0; }\n" ++
                "    b: call P(g);\n" ++
                "    c: goto Done;\n" ++
                "  }\n" ++
                "} *)\n====\n",
            .min_line = 3,
            .max_line = 12,
        },
    };
    for (cases) |c| {
        var p1: intern.StringPool = undefined;
        var s1: ast.AstStore = undefined;
        const m1 = try parse_translated_pcal(gpa, c.src, &p1, &s1);
        defer s1.deinit(gpa);
        defer p1.deinit(gpa);

        var p2: intern.StringPool = undefined;
        var s2: ast.AstStore = undefined;
        var el = (try elaborate_pcal_into_store(
            gpa,
            c.src,
            c.name,
            &.{},
            &p2,
            &s2,
        )) orelse return error.TestUnexpectedResult;
        defer el.deinit(gpa);
        defer s2.deinit(gpa);
        defer p2.deinit(gpa);
        try expect_same_mod_shape(&p1, &s1, m1, &p2, &s2, el.module_id);
        const el_defs = ast.AstStore.get_slice(
            ast.DefId,
            &s2.def_ids,
            s2.modules.items[el.module_id].defs,
        );
        for (el_defs) |did| {
            const loc = s2.defs.items[did].loc;
            try testing.expect(loc.line_start >= c.min_line and loc.line_start <= c.max_line);
        }
    }

    // Check real PlusCal example specs from examples/tlaplus-examples/ (when present).
    const ex_paths = [_]struct { path: []const u8, name: []const u8 }{
        .{
            .path = "examples/tlaplus-examples/LoopInvariance/SumSequence.tla",
            .name = "SumSequence",
        },
        .{
            .path = "examples/tlaplus-examples/LoopInvariance/BinarySearch.tla",
            .name = "BinarySearch",
        },
    };
    for (ex_paths) |ep| {
        const ex_src = std.Io.Dir.cwd().readFileAlloc(
            testing.io,
            ep.path,
            gpa,
            .limited(1 << 20),
        ) catch continue;
        defer gpa.free(ex_src);
        var pe: intern.StringPool = undefined;
        var se: ast.AstStore = undefined;
        var ele = (try elaborate_pcal_into_store(
            gpa,
            ex_src,
            ep.name,
            &.{},
            &pe,
            &se,
        )) orelse return error.TestUnexpectedResult;
        defer ele.deinit(gpa);
        defer se.deinit(gpa);
        defer pe.deinit(gpa);
        try testing.expect(ele.src_map.len >= 5);
        for (ele.src_map) |sm| try testing.expect(sm.pcal_loc.line_start >= ele.base_line);
    }

    // Holdout BranchingPlusCal.tla is hand-written TLA+ (no PlusCal block): elaborate returns null.
    const holdout = std.Io.Dir.cwd().readFileAlloc(
        testing.io,
        "bench/holdout/BranchingPlusCal.tla",
        gpa,
        .limited(1 << 20),
    ) catch return;
    defer gpa.free(holdout);
    var ph: intern.StringPool = undefined;
    try ph.init_in_place(gpa);
    defer ph.deinit(gpa);
    var sh: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&sh);
    defer sh.deinit(gpa);
    var ehh = PcalElabHooks.init(gpa, &ph, &sh);
    defer ehh.deinit();
    try testing.expectEqual(
        @as(?pcal.elaborate.ElabResult, null),
        try pcal.elaborate.elaborate_source(
            gpa,
            holdout,
            "BranchingPlusCal",
            .{},
            &ph,
            &sh,
            ehh.hooks(),
        ),
    );
}
