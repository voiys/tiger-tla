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
