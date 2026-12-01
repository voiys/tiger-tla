const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const parser = @import("parser.zig");

const none = ast.invalid_id;

const standard_modules = std.StaticStringMap(void).initComptime(.{
    .{"Naturals"},     .{"Integers"},  .{"Reals"}, .{"Sequences"},
    .{"FiniteSets"},   .{"TLC"},       .{"Bags"},  .{"FiniteSetsExt"},
    .{"SequencesExt"}, .{"Functions"}, .{"Folds"}, .{"Bitwise"},
    .{"Json"},
});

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
    target.* = .{};
    errdefer target.deinit(gpa);
    const checkpoint = parser.StoreCheckpoint.init(store);
    errdefer checkpoint.restore(store);
    const file = std.fs.path.basename(root_path);
    if (!std.mem.endsWith(u8, file, ".tla")) return error.ExpectedTlaPath;
    const name = file[0 .. file.len - ".tla".len];
    if (name.len == 0) return error.ExpectedTlaPath;

    const dir_path = std.fs.path.dirname(root_path) orelse ".";
    var dir = if (std.fs.path.isAbsolute(dir_path))
        try std.Io.Dir.openDirAbsolute(io, dir_path, .{})
    else
        try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const scratch = arena.allocator();
    var loader: Loader = .{
        .gpa = gpa,
        .scratch = scratch,
        .io = io,
        .dir = dir,
        .pool = pool,
        .store = store,
        .target = target,
        .imports = .{ .allocator = scratch },
        .first_module = @intCast(store.modules.items.len),
    };
    const root_name = try pool.intern(gpa, name);
    const root = try loader.read_module(file, root_name);
    try loader.walk(root);
    target.root = root;
    assert(target.modules.items[target.modules.items.len - 1] == target.root);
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
    dir: std.Io.Dir,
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

    fn read_module(self: *Loader, file: []const u8, name: ast.StrId) !ast.ModuleId {
        assert(file.len > 0);
        assert(name < self.pool.count());
        const source = try self.dir.readFileAlloc(
            self.io,
            file,
            self.gpa,
            .limited(lexer.source_size_max),
        );
        defer self.gpa.free(source);
        const first: ast.ModuleId = @intCast(self.store.modules.items.len);
        var diagnostic: parser.Diagnostic = .{};
        const module = try parser.parse_module_imports(
            self.gpa,
            self.pool,
            self.store,
            source,
            &diagnostic,
            &self.imports,
        );
        if (name != self.store.modules.items[module].name) return error.ModuleNameMismatch;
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
        if (standard_modules.has(name_text)) {
            const builtin = try self.builtins.getOrPut(self.scratch, name);
            if (!builtin.found_existing) try self.target.builtins.append(self.gpa, name);
            return null;
        }
        const file = try std.fmt.allocPrint(self.gpa, "{s}.tla", .{name_text});
        defer self.gpa.free(file);
        return self.read_module(file, name) catch |err| switch (err) {
            error.FileNotFound => blk: {
                const sibling = self.siblings.get(name) orelse return err;
                try self.register_name(none, name, sibling);
                break :blk sibling;
            },
            else => return err,
        };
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
