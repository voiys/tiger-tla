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

pub const VirtualSource = struct {
    name: []const u8,
    bytes: []const u8,
};

pub const SourceSlice = struct {
    name: []u8,
    bytes: []u8,
};

pub const LoadOptions = struct {
    library_dirs: []const []const u8 = &.{},
    record_sources: ?*std.ArrayList(SourceSlice) = null,
};

pub fn free_sources(gpa: std.mem.Allocator, list: *std.ArrayList(SourceSlice)) void {
    assert(list.items.len <= dir_entries_max);
    for (list.items) |s| {
        gpa.free(s.name);
        gpa.free(s.bytes);
    }
    list.deinit(gpa);
    list.* = .empty;
    assert(list.items.len == 0);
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
    return load_diag_opts(gpa, io, pool, store, root_path, target, diag, .{});
}

/// Like `load_diag`, also searching `opts.library_dirs` and optionally recording module sources.
pub fn load_diag_opts(
    gpa: std.mem.Allocator,
    io: std.Io,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    root_path: []const u8,
    target: *Loaded,
    diag: *LoadDiagnostic,
    opts: LoadOptions,
) !void {
    assert(!pool.read_only);
    assert(store.modules.items.len < none);
    diag.* = .{};
    target.* = .{};
    errdefer target.deinit(gpa);
    const checkpoint = parser.StoreCheckpoint.init(store);
    errdefer checkpoint.restore(store);
    const saved_sources = if (opts.record_sources) |rs| rs.items.len else 0;
    errdefer if (opts.record_sources) |rs| shrink_sources(gpa, rs, saved_sources);
    const file = std.fs.path.basename(root_path);
    if (!std.mem.endsWith(u8, file, ".tla")) return error.ExpectedTlaPath;
    const name = file[0 .. file.len - ".tla".len];
    if (name.len == 0) return error.ExpectedTlaPath;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const dir_path = std.fs.path.dirname(root_path) orelse ".";
    const dirs = try open_search_dirs(arena.allocator(), io, dir_path, opts.library_dirs);
    defer close_search_dirs(io, dirs);
    var loader = Loader.init(
        gpa,
        arena.allocator(),
        io,
        dirs,
        pool,
        store,
        target,
        opts.record_sources,
    );
    errdefer {
        diag.line = loader.diagnostic.line;
        diag.column = loader.diagnostic.column;
        // Resolve the name only now: the pool's bytes move as parsing interns more strings.
        if (loader.failed_name != none) {
            diag.module_name = gpa.dupe(u8, pool.get(loader.failed_name)) catch null;
        }
    }
    const root_name = try pool.intern(gpa, name);
    const root = try loader.read_module_in(dirs[0].dir, file, root_name);
    try loader.walk(root);
    target.root = root;
    assert(target.modules.items[target.modules.items.len - 1] == target.root);
}

fn shrink_sources(
    gpa: std.mem.Allocator,
    rs: *std.ArrayList(SourceSlice),
    saved: usize,
) void {
    assert(rs.items.len >= saved);
    assert(saved <= dir_entries_max);
    for (rs.items[saved..]) |s| {
        gpa.free(s.name);
        gpa.free(s.bytes);
    }
    rs.items.len = saved;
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
    var loader = Loader.init(gpa, arena.allocator(), io, &.{}, pool, store, target, null);
    errdefer diagnostic.* = loader.diagnostic;
    const root = try loader.parse_source(source, none);
    try loader.walk(root);
    target.root = root;
    assert(target.modules.items[target.modules.items.len - 1] == target.root);
}

/// Loads an in-memory workspace (`root_source` plus named `virtual_modules`) with zero filesystem
/// access. Lookup order: lexical/sibling modules -> `virtual_modules` -> standard modules ->
/// bundled CommunityModules/TLAPS sources.
pub fn load_workspace(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    root_name: []const u8,
    root_source: []const u8,
    virtual_modules: []const VirtualSource,
    target: *Loaded,
    diag: *LoadDiagnostic,
) !void {
    assert(!pool.read_only);
    assert(store.modules.items.len < none);
    diag.* = .{};
    target.* = .{};
    if (root_source.len == 0) return error.EmptySource;
    if (root_source.len > lexer.source_size_max) return error.SourceTooLarge;
    errdefer target.deinit(gpa);
    const checkpoint = parser.StoreCheckpoint.init(store);
    errdefer checkpoint.restore(store);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var loader = Loader.init(gpa, arena.allocator(), null, &.{}, pool, store, target, null);
    errdefer {
        diag.line = loader.diagnostic.line;
        diag.column = loader.diagnostic.column;
        if (loader.failed_name != none) {
            diag.module_name = gpa.dupe(u8, pool.get(loader.failed_name)) catch null;
        }
    }
    try register_virtual_sources(&loader, root_name, virtual_modules);
    const root_sid: ast.StrId = if (root_name.len > 0) blk: {
        const sid = try pool.intern(gpa, root_name);
        loader.failed_name = sid;
        break :blk sid;
    } else none;
    const root = try loader.parse_source(root_source, root_sid);
    try loader.walk(root);
    target.root = root;
    assert(target.modules.items[target.modules.items.len - 1] == target.root);
}

fn register_virtual_sources(
    loader: *Loader,
    root_name: []const u8,
    virtual_modules: []const VirtualSource,
) !void {
    assert(loader.virtual_modules.count() == 0);
    assert(loader.search_dirs.len == 0);
    for (virtual_modules) |vm| {
        if (vm.name.len == 0) return error.InvalidModuleName;
        if (vm.bytes.len == 0) return error.EmptySource;
        if (vm.bytes.len > lexer.source_size_max) return error.SourceTooLarge;
        if (root_name.len > 0 and std.mem.eql(u8, vm.name, root_name)) {
            loader.failed_name = try loader.pool.intern(loader.gpa, vm.name);
            return error.DuplicateModuleName;
        }
        const entry = try loader.virtual_modules.getOrPut(loader.scratch, vm.name);
        if (entry.found_existing) {
            loader.failed_name = try loader.pool.intern(loader.gpa, vm.name);
            return error.DuplicateModuleName;
        }
        entry.value_ptr.* = vm.bytes;
    }
}

const SearchDir = struct {
    dir: std.Io.Dir,
    can_iterate: bool,
    scanned: bool = false,
    scan_ok: bool = false,
    tla_modules: std.StringHashMapUnmanaged(void) = .empty,
};

fn open_search_dirs(
    scratch: std.mem.Allocator,
    io: std.Io,
    root_dir_path: []const u8,
    library_dirs: []const []const u8,
) ![]SearchDir {
    assert(root_dir_path.len > 0);
    assert(library_dirs.len <= 256);
    var list: std.ArrayList(SearchDir) = .empty;
    errdefer close_search_dirs(io, list.items);
    try list.append(scratch, try open_search_dir(io, root_dir_path));
    for (library_dirs) |lib_path| {
        if (lib_path.len == 0 or lib_path.len > std.fs.max_path_bytes) continue;
        const opened = open_search_dir(io, lib_path) catch continue;
        try list.append(scratch, opened);
    }
    return list.items;
}

fn close_search_dirs(io: std.Io, dirs: []SearchDir) void {
    assert(dirs.len <= 257);
    for (dirs) |*sd| sd.dir.close(io);
}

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
    io: ?std.Io,
    /// Search directories in priority order (root spec dir, then `-DTLA-Library`).
    search_dirs: []SearchDir,
    /// Explicitly supplied in-memory modules (searched before disk and stdlib).
    virtual_modules: std.StringHashMapUnmanaged([]const u8) = .empty,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    target: *Loaded,
    record_sources: ?*std.ArrayList(SourceSlice) = null,
    imports: parser.Imports,
    first_module: ast.ModuleId,
    states: std.ArrayList(ModuleState) = .empty,
    scopes: std.AutoHashMapUnmanaged(ScopeName, ast.ModuleId) = .empty,
    siblings: std.AutoHashMapUnmanaged(ast.StrId, ast.ModuleId) = .empty,
    builtins: std.AutoHashMapUnmanaged(ast.StrId, void) = .empty,
    stack: std.ArrayList(Work) = .empty,
    /// where the last module failed to parse
    diagnostic: parser.Diagnostic = .{},
    /// the module being read when loading failed: an id, since a slice into the pool would
    /// dangle once interning grows the pool's bytes
    failed_name: ast.StrId = none,

    fn init(
        gpa: std.mem.Allocator,
        scratch: std.mem.Allocator,
        io: ?std.Io,
        search_dirs: []SearchDir,
        pool: *intern.StringPool,
        store: *ast.AstStore,
        target: *Loaded,
        record_sources: ?*std.ArrayList(SourceSlice),
    ) Loader {
        assert(!pool.read_only);
        assert(store.modules.items.len < none);
        return .{
            .gpa = gpa,
            .scratch = scratch,
            .io = io,
            .search_dirs = search_dirs,
            .pool = pool,
            .store = store,
            .target = target,
            .record_sources = record_sources,
            .imports = .{ .allocator = scratch },
            .first_module = @intCast(store.modules.items.len),
        };
    }

    fn read_module_in(
        self: *Loader,
        dir: std.Io.Dir,
        file: []const u8,
        name: ast.StrId,
    ) !ast.ModuleId {
        assert(file.len > 0);
        assert(name < self.pool.count());
        const io = self.io orelse return error.FileNotFound;
        self.failed_name = name;
        const source = try dir.readFileAlloc(
            io,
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
        const first_top = try parser.parse_module_imports(
            self.gpa,
            self.pool,
            self.store,
            source,
            &self.diagnostic,
            &self.imports,
        );
        const module = try self.register_modules(first, first_top, name);
        if (self.record_sources) |rs| {
            const mod_name = self.pool.get(self.store.modules.items[module].name);
            const name_copy = try self.gpa.dupe(u8, mod_name);
            errdefer self.gpa.free(name_copy);
            const bytes_copy = try self.gpa.dupe(u8, source);
            errdefer self.gpa.free(bytes_copy);
            try rs.append(self.gpa, .{ .name = name_copy, .bytes = bytes_copy });
        }
        return module;
    }

    fn register_modules(
        self: *Loader,
        first: ast.ModuleId,
        first_top: ast.ModuleId,
        expected_name: ast.StrId,
    ) !ast.ModuleId {
        assert(first - self.first_module == self.states.items.len);
        assert(first_top < self.store.modules.items.len);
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
        var root: ast.ModuleId = first_top;
        if (expected_name != none) {
            var found: ?ast.ModuleId = null;
            for (self.store.modules.items[first..], first..) |module, index| {
                const id: ast.ModuleId = @intCast(index);
                if (self.state(id).parent != none) continue;
                if (module.name == expected_name) {
                    found = id;
                    break;
                }
            }
            root = found orelse return error.ModuleNameMismatch;
        }
        try self.register_name(none, self.store.modules.items[root].name, root);
        for (self.store.modules.items[first..], first..) |module, index| {
            const id: ast.ModuleId = @intCast(index);
            if (id == root or self.state(id).parent != none) continue;
            const entry = try self.siblings.getOrPut(self.scratch, module.name);
            if (!entry.found_existing) entry.value_ptr.* = id;
        }
        assert(self.states.items.len == self.imports.modules.items.len);
        return root;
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
        if (self.siblings.get(name)) |sibling| {
            try self.register_name(none, name, sibling);
            return sibling;
        }
        const name_text = self.pool.get(name);
        if (self.virtual_modules.get(name_text)) |vsrc| {
            self.failed_name = name;
            return try self.parse_source(vsrc, name);
        }
        for (self.search_dirs) |*sd| {
            if (!try self.may_exist_in_dir(sd, name_text)) continue;
            const file = try std.fmt.allocPrint(self.scratch, "{s}.tla", .{name_text});
            if (self.read_module_in(sd.dir, file, name)) |id| {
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

    fn scan_dir(self: *Loader, sd: *SearchDir) !void {
        assert(!sd.scanned);
        assert(self.search_dirs.len > 0);
        sd.scanned = true;
        if (comptime @import("builtin").os.tag == .freestanding) return;
        if (!sd.can_iterate) return;
        const io = self.io orelse return;
        var iter = sd.dir.iterate();
        var seen: u32 = 0;
        while (true) {
            const maybe_entry = iter.next(io) catch return;
            const entry = maybe_entry orelse break;
            seen += 1;
            if (seen > dir_entries_max) return;
            if (entry.kind == .directory) continue;
            if (!std.ascii.endsWithIgnoreCase(entry.name, ".tla")) continue;
            const stem = entry.name[0 .. entry.name.len - ".tla".len];
            if (stem.len == 0) continue;
            const lowered = try self.scratch.alloc(u8, stem.len);
            _ = ascii_lower_copy(lowered, stem);
            try sd.tla_modules.put(self.scratch, lowered, {});
        }
        sd.scan_ok = true;
    }

    fn may_exist_in_dir(self: *Loader, sd: *SearchDir, name_text: []const u8) !bool {
        assert(name_text.len > 0);
        assert(self.search_dirs.len > 0);
        if (!sd.scanned) try self.scan_dir(sd);
        if (!sd.scan_ok) return true;
        var stack_buf: [256]u8 = undefined;
        const lowered = if (name_text.len <= stack_buf.len)
            ascii_lower_copy(&stack_buf, name_text)
        else blk: {
            const heap_buf = try self.scratch.alloc(u8, name_text.len);
            break :blk ascii_lower_copy(heap_buf, name_text);
        };
        return sd.tla_modules.contains(lowered);
    }

    /// A module with no file next to the spec: a sibling module of the root file, else the
    /// embedded CommunityModules/TLAPS source (as TLC finds them on its classpath).
    fn resolve_missing(self: *Loader, name: ast.StrId) !ast.ModuleId {
        assert(name < self.pool.count());
        assert(self.scopes.get(.{ .scope = none, .name = name }) == null);
        self.failed_name = name;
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

test "w29 F3: a parse error names its module after the pool grows (>= 45 definitions)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    try text.appendSlice(gpa, "---- MODULE BigDefs ----\nEXTENDS Integers\nVARIABLE x\n");
    var k: u32 = 1;
    while (k <= 60) : (k += 1) try text.print(gpa, "Definition{d} == {d}\n", .{ k, k });
    try text.appendSlice(gpa, "Inv == [a \\in {1} |-> ]\n====\n");
    try tmp.dir.writeFile(io, .{ .sub_path = "BigDefs.tla", .data = text.items });
    const path = try tmp_path(gpa, &tmp, "BigDefs.tla");
    defer gpa.free(path);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: Loaded = undefined;
    var diag: LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    try std.testing.expectError(
        error.ExpectedExpression,
        load_diag(gpa, io, &pool, &store, path, &loaded, &diag),
    );
    defer loaded.deinit(gpa);
    try std.testing.expect(pool.count() > 64);
    try std.testing.expectEqualStrings("BigDefs", diag.module_name.?);
    // The error is at the token after `|->`, `====` on line 65.
    try std.testing.expectEqual(@as(u32, 65), diag.line);
    try std.testing.expectEqual(@as(u32, 0), store.modules.items.len);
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

test "load_diag_opts resolves library_dirs subfolders and records raw sources" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "lib/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "Main.tla", .data =
        \\---- MODULE Main ----
        \\EXTENDS Helper
        \\Op == HVal
        \\====
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "lib/sub/Helper.tla", .data =
        \\---- MODULE Helper ----
        \\HVal == 99
        \\====
    });
    const path = try tmp_path(gpa, &tmp, "Main.tla");
    defer gpa.free(path);
    const lib_path = try tmp_path(gpa, &tmp, "lib/sub");
    defer gpa.free(lib_path);

    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var loaded: Loaded = undefined;
    var diag: LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    var sources: std.ArrayList(SourceSlice) = .empty;
    defer free_sources(gpa, &sources);
    try load_diag_opts(gpa, io, &pool, &store, path, &loaded, &diag, .{
        .library_dirs = &.{ "/nonexistent_tla_lib_dir", lib_path },
        .record_sources = &sources,
    });
    defer loaded.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), loaded.modules.items.len);
    const mod0_name = pool.get(store.modules.items[loaded.modules.items[0]].name);
    try std.testing.expectEqualStrings("Helper", mod0_name);
    try std.testing.expectEqual(@as(usize, 2), sources.items.len);
}

test "wave25: multi-module file resolves root anywhere with sibling modules" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Root.tla", .data =
        \\---- MODULE Before ----
        \\BVal == 1
        \\====
        \\---- MODULE Root ----
        \\EXTENDS Before
        \\A == INSTANCE After
        \\Op == BVal + A!AVal
        \\====
        \\---- MODULE After ----
        \\AVal == 2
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
    try std.testing.expectEqual(@as(usize, 3), loaded.modules.items.len);
    const root_name = pool.get(store.modules.items[loaded.root].name);
    try std.testing.expectEqualStrings("Root", root_name);
}

test "load_workspace resolves virtual modules, stdlib, and rejects duplicates or mismatches" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const main_src =
        \\---- MODULE Main ----
        \\EXTENDS Naturals, Helper
        \\I == INSTANCE Leaf
        \\Op == HVal + I!LVal
        \\====
    ;
    const helper_src =
        \\---- MODULE Helper ----
        \\HVal == 1
        \\====
    ;
    const leaf_src =
        \\---- MODULE Leaf ----
        \\LVal == 2
        \\====
    ;
    var loaded: Loaded = undefined;
    var diag: LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    try load_workspace(
        gpa,
        &pool,
        &store,
        "Main",
        main_src,
        &.{
            .{ .name = "Helper", .bytes = helper_src },
            .{ .name = "Leaf", .bytes = leaf_src },
        },
        &loaded,
        &diag,
    );
    defer loaded.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), loaded.modules.items.len);
    try std.testing.expectEqualStrings("Main", pool.get(store.modules.items[loaded.root].name));

    var dup_loaded: Loaded = undefined;
    var dup_diag: LoadDiagnostic = .{};
    defer dup_diag.deinit(gpa);
    try std.testing.expectError(
        error.DuplicateModuleName,
        load_workspace(
            gpa,
            &pool,
            &store,
            "Main",
            main_src,
            &.{
                .{ .name = "Helper", .bytes = helper_src },
                .{ .name = "Helper", .bytes = helper_src },
            },
            &dup_loaded,
            &dup_diag,
        ),
    );
    try std.testing.expectEqualStrings("Helper", dup_diag.module_name.?);

    var mis_loaded: Loaded = undefined;
    var mis_diag: LoadDiagnostic = .{};
    defer mis_diag.deinit(gpa);
    try std.testing.expectError(
        error.ModuleNameMismatch,
        load_workspace(
            gpa,
            &pool,
            &store,
            "Main",
            main_src,
            &.{
                .{ .name = "Helper", .bytes = "---- MODULE Wrong ----\nHVal == 1\n====" },
                .{ .name = "Leaf", .bytes = leaf_src },
            },
            &mis_loaded,
            &mis_diag,
        ),
    );
    try std.testing.expectEqualStrings("Helper", mis_diag.module_name.?);
}
