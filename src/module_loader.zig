const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const parser = @import("parser.zig");
const bundled = @import("bundled.zig");
const stdlib = @import("stdlib.zig");

const none = ast.invalid_id;
const dir_entries_max: u32 = 65536;

pub const Loaded = struct {
    root: ast.ModuleId = none,
    /// Source modules in dependency order. A module appears once.
    modules: std.ArrayList(ast.ModuleId) = .empty,
    builtins: std.ArrayList(ast.StrId) = .empty,

    pub fn deinit(self: *Loaded, gpa: std.mem.Allocator) void {
        if (self.root != none) {
            assert(self.modules.items.len > 0);
            assert(self.modules.items[self.modules.items.len - 1] == self.root);
        }
        self.modules.deinit(gpa);
        self.builtins.deinit(gpa);
        self.* = .{};
    }
};

pub const LoadDiagnostic = struct {
    line: u32 = 0,
    column: u32 = 0,
    module_name: ?[]u8 = null,

    pub fn deinit(self: *LoadDiagnostic, gpa: std.mem.Allocator) void {
        assert(self.line <= lexer.source_size_max);
        assert(self.column <= lexer.source_size_max * 8 + 1);
        if (self.module_name) |m| gpa.free(m);
        self.* = .{};
    }
};

/// Loads the root and its dependencies from the root file's directory.
/// The caller owns target and all entries appended to store and pool.
pub fn load(
    gpa: std.mem.Allocator,
    io: std.Io,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    root_path: []const u8,
    target: *Loaded,
) !void {
    assert(!pool.read_only);
    assert(store.modules.items.len < none);
    var diag: LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    return load_diag(gpa, io, pool, store, root_path, target, &diag);
}

/// Like `load`, also recording `{module_name, line, column}` in `diag` on failure.
pub fn load_diag(
    gpa: std.mem.Allocator,
    io: std.Io,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    root_path: []const u8,
    target: *Loaded,
    diag: *LoadDiagnostic,
) !void {
    assert(!pool.read_only);
    assert(store.modules.items.len < none);
    diag.* = .{};
    target.* = .{};
    errdefer target.deinit(gpa);
    const checkpoint = parser.StoreCheckpoint.init(store);
    errdefer checkpoint.restore(store);
    const file = std.fs.path.basename(root_path);
    if (!std.mem.endsWith(u8, file, ".tla")) return error.ExpectedTlaPath;
    const name = file[0 .. file.len - ".tla".len];
    if (name.len == 0) return error.ExpectedTlaPath;

    const dir_path = std.fs.path.dirname(root_path) orelse ".";
    var search_dir = try open_search_dir(io, dir_path);
    defer search_dir.dir.close(io);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var loader = Loader.init(
        gpa,
        arena.allocator(),
        io,
        search_dir.dir,
        search_dir.can_iterate,
        pool,
        store,
        target,
    );
    errdefer {
        diag.line = loader.diagnostic.line;
        diag.column = loader.diagnostic.column;
        if (loader.failed_name.len > 0) {
            diag.module_name = gpa.dupe(u8, loader.failed_name) catch null;
        }
    }
    const root_name = try pool.intern(gpa, name);
    const root = try loader.read_module(file, root_name);
    try loader.walk(root);
    target.root = root;
    assert(target.modules.items[target.modules.items.len - 1] == target.root);
}

/// Loads a root module given as source text (no file system): its dependencies are the modules
/// after it in the same text and the embedded CommunityModules/TLAPS sources.
pub fn load_source(
    gpa: std.mem.Allocator,
    io: std.Io,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    source: []const u8,
    target: *Loaded,
    diagnostic: *parser.Diagnostic,
) !void {
    assert(!pool.read_only);
    assert(source.len <= lexer.source_size_max);
    target.* = .{};
    errdefer target.deinit(gpa);
    const checkpoint = parser.StoreCheckpoint.init(store);
    errdefer checkpoint.restore(store);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var loader = Loader.init(gpa, arena.allocator(), io, null, false, pool, store, target);
    errdefer diagnostic.* = loader.diagnostic;
    const root = try loader.parse_source(source, none);
    try loader.walk(root);
    target.root = root;
    assert(target.modules.items[target.modules.items.len - 1] == target.root);
}

const SearchDir = struct {
    dir: std.Io.Dir,
    can_iterate: bool,
};

fn open_search_dir(io: std.Io, dir_path: []const u8) !SearchDir {
    assert(dir_path.len > 0);
    assert(dir_path.len <= std.fs.max_path_bytes);
    const is_abs = std.fs.path.isAbsolute(dir_path);
    const iter_dir = if (is_abs)
        std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true })
    else
        std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    if (iter_dir) |d| return .{ .dir = d, .can_iterate = true } else |err| switch (err) {
        error.AccessDenied => {
            const d = if (is_abs)
                try std.Io.Dir.openDirAbsolute(io, dir_path, .{})
            else
                try std.Io.Dir.cwd().openDir(io, dir_path, .{});
            return .{ .dir = d, .can_iterate = false };
        },
        else => return err,
    }
}

fn ascii_lower_copy(dst: []u8, src: []const u8) []const u8 {
    assert(src.len > 0);
    assert(dst.len >= src.len);
    for (src, dst[0..src.len]) |ch, *out| out.* = std.ascii.toLower(ch);
    return dst[0..src.len];
}

const Visit = enum { unseen, active, finished };

const ModuleState = struct {
    parent: ast.ModuleId = none,
    visit: Visit = .unseen,
};

const ScopeName = struct { scope: ast.ModuleId, name: ast.StrId };
const Work = struct {
    module: ast.ModuleId,
    child_index: u32 = 0,
    import_index: u32 = 0,
};

const Loader = struct {
    gpa: std.mem.Allocator,
    scratch: std.mem.Allocator,
    io: std.Io,
    /// the root file's directory; null when the root came as source text
    dir: ?std.Io.Dir,
    dir_can_iterate: bool = false,
    dir_scanned: bool = false,
    dir_scan_ok: bool = false,
    dir_tla_modules: std.StringHashMapUnmanaged(void) = .empty,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    target: *Loaded,
    imports: parser.Imports,
    first_module: ast.ModuleId,
    states: std.ArrayList(ModuleState) = .empty,
    scopes: std.AutoHashMapUnmanaged(ScopeName, ast.ModuleId) = .empty,
    siblings: std.AutoHashMapUnmanaged(ast.StrId, ast.ModuleId) = .empty,
    builtins: std.AutoHashMapUnmanaged(ast.StrId, void) = .empty,
    stack: std.ArrayList(Work) = .empty,
    /// where the last module failed to parse
    diagnostic: parser.Diagnostic = .{},
    failed_name: []const u8 = "",

    fn init(
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        io: std.Io,
        dir: ?std.Io.Dir,
        dir_can_iterate: bool,
        pool: *intern.StringPool,
        store: *ast.AstStore,
        target: *Loaded,
    ) Loader {
        assert(!pool.read_only);
        assert(store.modules.items.len < none);
        return .{
            .gpa = gpa,
            .scratch = scratch,
            .io = io,
            .dir = dir,
            .dir_can_iterate = dir_can_iterate,
            .pool = pool,
            .store = store,
            .target = target,
            .imports = .{ .allocator = scratch },
            .first_module = @intCast(store.modules.items.len),
        };
    }

    fn read_module(self: *Loader, file: []const u8, name: ast.StrId) !ast.ModuleId {
        assert(file.len > 0);
        assert(name < self.pool.count());
        self.failed_name = self.pool.get(name);
        const dir = self.dir orelse return error.FileNotFound;
        const source = try dir.readFileAlloc(
            self.io,
            file,
            self.gpa,
            .limited(lexer.source_size_max),
        );
        defer self.gpa.free(source);
        return self.parse_source(source, name);
    }

    /// Parses one module source (from disk or embedded) and registers its modules; `name` is
    /// the name it must have (none: any).
    fn parse_source(self: *Loader, source: []const u8, name: ast.StrId) !ast.ModuleId {
        assert(source.len <= lexer.source_size_max);
        assert(name == none or name < self.pool.count());
        const first: ast.ModuleId = @intCast(self.store.modules.items.len);
        self.diagnostic = .{};
        const module = try parser.parse_module_imports(
            self.gpa,
            self.pool,
            self.store,
            source,
            &self.diagnostic,
            &self.imports,
        );
        if (name != none and name != self.store.modules.items[module].name) {
            return error.ModuleNameMismatch;
        }
        try self.register_modules(first, module);
        return module;
    }

    fn register_modules(self: *Loader, first: ast.ModuleId, root: ast.ModuleId) !void {
        assert(first - self.first_module == self.states.items.len);
        assert(root < self.store.modules.items.len);
        const count = self.store.modules.items.len - first;
        try self.states.appendNTimes(self.scratch, .{}, count);
        for (self.store.modules.items[first..], first..) |module, index| {
            const id: ast.ModuleId = @intCast(index);
            const children = ast.AstStore.get_slice(
                ast.ModuleId,
                &self.store.module_ids,
                module.submodules,
            );
            for (children) |child| {
                assert(child < id);
                assert(self.state(child).parent == none);
                self.state(child).parent = id;
                self.store.modules.items[child].parent_module = id;
                try self.register_name(id, self.store.modules.items[child].name, child);
            }
        }
        try self.register_name(none, self.store.modules.items[root].name, root);
        for (self.store.modules.items[root + 1 ..], root + 1..) |module, index| {
            const id: ast.ModuleId = @intCast(index);
            if (self.state(id).parent != none) continue;
            const entry = try self.siblings.getOrPut(self.scratch, module.name);
            if (!entry.found_existing) entry.value_ptr.* = id;
        }
        assert(self.states.items.len == self.imports.modules.items.len);
    }

    fn register_name(self: *Loader, scope: ast.ModuleId, name: ast.StrId, id: ast.ModuleId) !void {
        assert(name < self.pool.count());
        assert(id < self.store.modules.items.len);
        const entry = try self.scopes.getOrPut(self.scratch, .{ .scope = scope, .name = name });
        if (entry.found_existing) return error.DuplicateModuleName;
        entry.value_ptr.* = id;
    }

    fn state(self: *Loader, id: ast.ModuleId) *ModuleState {
        assert(id >= self.first_module);
        assert(id - self.first_module < self.states.items.len);
        return &self.states.items[id - self.first_module];
    }

    fn walk(self: *Loader, root: ast.ModuleId) !void {
        assert(self.stack.items.len == 0);
        assert(self.state(root).visit == .unseen);
        try self.visit(root);
        while (self.stack.items.len > 0) {
            const work = &self.stack.items[self.stack.items.len - 1];
            const module = work.module;
            const dependency = try self.next_dependency(work);
            if (dependency) |id| {
                try self.visit(id);
            } else {
                _ = self.stack.pop();
                self.state(module).visit = .finished;
                try self.target.modules.append(self.gpa, module);
            }
        }
    }

    fn visit(self: *Loader, id: ast.ModuleId) !void {
        assert(id < self.store.modules.items.len);
        const entry = self.state(id);
        switch (entry.visit) {
            .active => return error.CircularModuleDependency,
            .finished => return,
            .unseen => {},
        }
        assert(self.stack.items.len < self.states.items.len);
        try self.stack.append(self.scratch, .{ .module = id });
        entry.visit = .active;
    }

    fn next_dependency(self: *Loader, work: *Work) !?ast.ModuleId {
        assert(work.module >= self.first_module);
        assert(work.module < self.store.modules.items.len);
        const local = self.store.modules.items[work.module].submodules;
        const imports = self.imports.modules.items[work.module - self.first_module];
        while (work.import_index < imports.len) {
            const name = self.imports.names.items[imports.start + work.import_index];
            work.import_index += 1;
            if (try self.resolve(work.module, name)) |id| return id;
        }
        if (work.child_index < local.len) {
            const child = self.store.module_ids.items[local.start + work.child_index];
            work.child_index += 1;
            return child;
        }
        return null;
    }

    fn resolve(self: *Loader, module: ast.ModuleId, name: ast.StrId) !?ast.ModuleId {
        assert(module < self.store.modules.items.len);
        assert(name < self.pool.count());
        var scope = module;
        while (scope != none) {
            if (self.scopes.get(.{ .scope = scope, .name = name })) |id| return id;
            const parent = self.state(scope).parent;
            assert(parent == none or parent > scope);
            scope = parent;
        }
        if (self.scopes.get(.{ .scope = none, .name = name })) |id| return id;
        const name_text = self.pool.get(name);
        if (self.dir != null and try self.may_exist_on_disk(name_text)) {
            const file = try std.fmt.allocPrint(self.scratch, "{s}.tla", .{name_text});
            if (self.read_module(file, name)) |id| {
                return id;
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            }
        }
        if (stdlib.is_std_module(name_text)) {
            const builtin = try self.builtins.getOrPut(self.scratch, name);
            if (!builtin.found_existing) try self.target.builtins.append(self.gpa, name);
            return null;
        }
        return try self.resolve_missing(name);
    }

    fn scan_dir(self: *Loader) !void {
        assert(!self.dir_scanned);
        assert(self.dir != null);
        self.dir_scanned = true;
        if (comptime @import("builtin").os.tag == .freestanding) return;
        if (!self.dir_can_iterate) return;
        var iter = self.dir.?.iterate();
        var seen: u32 = 0;
        while (true) {
            const maybe_entry = iter.next(self.io) catch return;
            const entry = maybe_entry orelse break;
            seen += 1;
            if (seen > dir_entries_max) return;
            if (entry.kind == .directory) continue;
            if (!std.ascii.endsWithIgnoreCase(entry.name, ".tla")) continue;
            const stem = entry.name[0 .. entry.name.len - ".tla".len];
            if (stem.len == 0) continue;
            const lowered = try self.scratch.alloc(u8, stem.len);
            _ = ascii_lower_copy(lowered, stem);
            try self.dir_tla_modules.put(self.scratch, lowered, {});
        }
        self.dir_scan_ok = true;
    }

    fn may_exist_on_disk(self: *Loader, name_text: []const u8) !bool {
        assert(self.dir != null);
        assert(name_text.len > 0);
        if (!self.dir_scanned) try self.scan_dir();
        if (!self.dir_scan_ok) return true;
        var stack_buf: [256]u8 = undefined;
        const lowered = if (name_text.len <= stack_buf.len)
            ascii_lower_copy(&stack_buf, name_text)
        else blk: {
            const heap_buf = try self.scratch.alloc(u8, name_text.len);
            break :blk ascii_lower_copy(heap_buf, name_text);
        };
        return self.dir_tla_modules.contains(lowered);
    }

    /// A module with no file next to the spec: a sibling module of the root file, else the
    /// embedded CommunityModules/TLAPS source (as TLC finds them on its classpath).
    fn resolve_missing(self: *Loader, name: ast.StrId) !ast.ModuleId {
        assert(name < self.pool.count());
        assert(self.scopes.get(.{ .scope = none, .name = name }) == null);
        self.failed_name = self.pool.get(name);
        if (self.siblings.get(name)) |sibling| {
            try self.register_name(none, name, sibling);
            return sibling;
        }
        const source = bundled.get(self.pool.get(name)) orelse return error.FileNotFound;
        return self.parse_source(source, name);
    }
};

test "load all official and adversarial module graphs" {
    const gpa = std.testing.allocator;
    const probe = lexer.fixtures[0] ++ ".tla";
    std.Io.Dir.cwd().access(std.testing.io, probe, .{}) catch return error.SkipZigTest;
    inline for (lexer.fixtures) |base| {
        var pool: intern.StringPool = undefined;
        try pool.init_in_place(gpa);
        defer pool.deinit(gpa);
        var store: ast.AstStore = undefined;
        ast.AstStore.init_in_place(&store);
        defer store.deinit(gpa);
        var loaded: Loaded = undefined;
        load(gpa, std.testing.io, &pool, &store, base ++ ".tla", &loaded) catch |err| {
            std.debug.print("{s}: {s}\n", .{ base, @errorName(err) });
            return err;
        };
        defer loaded.deinit(gpa);
        try std.testing.expectEqualStrings(
            std.fs.path.basename(base),
            pool.get(store.modules.items[loaded.root].name),
        );
        const last = loaded.modules.items[loaded.modules.items.len - 1];
        try std.testing.expectEqual(loaded.root, last);
    }
}

test "load nested instances and disk dependencies in order" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Root.tla", .data =
        \\---- MODULE Root ----
        \\EXTENDS Base, Naturals, Sibling
        \\---- MODULE Local ----
        \\EXTENDS Base
        \\X == 1
        \\====
        \\RootOp == LET LOCAL M == INSTANCE Local
        \\              N == INSTANCE Other WITH A <- M!X
        \\          IN N!B
        \\====
        \\---- MODULE Sibling ----
        \\EXTENDS Base
        \\SiblingOp == 1
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Base.tla", .data =
        \\---- MODULE Base ----
        \\EXTENDS Naturals
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Other.tla", .data =
        \\---- MODULE Other ----
        \\EXTENDS Base, TLC
        \\CONSTANT A
        \\B == A
        \\====
    });
    const path = try tmp_path(gpa, &tmp, "Root.tla");
    defer gpa.free(path);

    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: Loaded = undefined;
    try load(gpa, io, &pool, &store, path, &loaded);
    defer loaded.deinit(gpa);
    const expected = [_][]const u8{ "Base", "Sibling", "Local", "Other", "Root" };
    try std.testing.expectEqual(expected.len, loaded.modules.items.len);
    for (loaded.modules.items, expected) |id, name| {
        try std.testing.expectEqualStrings(name, pool.get(store.modules.items[id].name));
    }
    try std.testing.expectEqual(@as(u32, 2), loaded.builtins.items.len);
    try std.testing.expectEqualStrings("Naturals", pool.get(loaded.builtins.items[0]));
    try std.testing.expectEqualStrings("TLC", pool.get(loaded.builtins.items[1]));
}

fn tmp_path(gpa: std.mem.Allocator, tmp: *const std.testing.TmpDir, name: []const u8) ![]u8 {
    assert(name.len > 0);
    assert(tmp.sub_path.len > 0);
    return std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, name });
}

test "failed graphs roll back the AST" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "A.tla",
        .data = "---- MODULE A ----\nEXTENDS B\nAop == 0\n====",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "B.tla",
        .data = "---- MODULE B ----\nINSTANCE A\nBop == 0\n====",
    });
    const path = try tmp_path(gpa, &tmp, "A.tla");
    defer gpa.free(path);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: Loaded = undefined;
    try std.testing.expectError(
        error.CircularModuleDependency,
        load(gpa, io, &pool, &store, path, &loaded),
    );
    defer loaded.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), store.modules.items.len);
    try std.testing.expectEqual(@as(u32, 0), store.nodes.items.len);
}

test {
    _ = bundled;
}

test "load_source resolves bundled CommunityModules and their dependencies" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: Loaded = undefined;
    var diagnostic: parser.Diagnostic = .{};
    const text =
        \\---- MODULE Root ----
        \\EXTENDS Naturals, SVG, Sib
        \\====
        \\---- MODULE Sib ----
        \\EXTENDS TLAPS
        \\====
    ;
    try load_source(gpa, std.testing.io, &pool, &store, text, &loaded, &diagnostic);
    defer loaded.deinit(gpa);
    var names: std.ArrayList([]const u8) = .empty;
    defer names.deinit(gpa);
    for (loaded.modules.items) |id| try names.append(gpa, pool.get(store.modules.items[id].name));
    const want = [_][]const u8{ "SequencesExt", "IOUtils", "SVG", "TLAPS", "Sib", "Root" };
    for (want) |w| {
        var found = false;
        for (names.items) |n| found = found or std.mem.eql(u8, n, w);
        try std.testing.expect(found);
    }
    try std.testing.expectEqualStrings("Root", names.items[names.items.len - 1]);
    try std.testing.expectEqualStrings("Naturals", pool.get(loaded.builtins.items[0]));
    var bad: Loaded = undefined;
    const missing = "---- MODULE R ----\nEXTENDS NotBundled\n====\n";
    const err = load_source(gpa, std.testing.io, &pool, &store, missing, &bad, &diagnostic);
    try std.testing.expectError(error.FileNotFound, err);
}

test "local files still override stdlib and bundled modules when directory cache is active" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Root.tla", .data =
        \\---- MODULE Root ----
        \\EXTENDS Naturals, Sequences, SVG, TLAPS
        \\Op == LocalNat + LocalSvg
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "Naturals.tla", .data =
        \\---- MODULE Naturals ----
        \\LocalNat == 42
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "SVG.tla", .data =
        \\---- MODULE SVG ----
        \\LocalSvg == 7
        \\====
    });
    const path = try tmp_path(gpa, &tmp, "Root.tla");
    defer gpa.free(path);

    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: Loaded = undefined;
    try load(gpa, io, &pool, &store, path, &loaded);
    defer loaded.deinit(gpa);

    const expected = [_][]const u8{ "Naturals", "SVG", "TLAPS", "Root" };
    try std.testing.expectEqual(expected.len, loaded.modules.items.len);
    for (loaded.modules.items, expected) |id, name| {
        try std.testing.expectEqualStrings(name, pool.get(store.modules.items[id].name));
    }
    const nat_mod = store.modules.items[loaded.modules.items[0]];
    const nat_defs = ast.AstStore.get_slice(ast.DefId, &store.def_ids, nat_mod.defs);
    try std.testing.expectEqual(@as(usize, 1), nat_defs.len);
    try std.testing.expectEqualStrings("LocalNat", pool.get(store.defs.items[nat_defs[0]].name));
    const svg_mod = store.modules.items[loaded.modules.items[1]];
    const svg_defs = ast.AstStore.get_slice(ast.DefId, &store.def_ids, svg_mod.defs);
    try std.testing.expectEqual(@as(usize, 1), svg_defs.len);
    try std.testing.expectEqualStrings("LocalSvg", pool.get(store.defs.items[svg_defs[0]].name));

    try std.testing.expectEqual(@as(usize, 1), loaded.builtins.items.len);
    try std.testing.expectEqualStrings("Sequences", pool.get(loaded.builtins.items[0]));
}
