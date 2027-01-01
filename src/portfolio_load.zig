//! Shared read-only parse + lightweight per-worker `ModelEnv` setup for portfolio racers.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2 = @import("btor2.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const spec_load = @import("spec_load.zig");
const types = @import("types.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;

pub const SpecSource = union(enum) {
    file: struct {
        spec_path: []const u8,
        cfg_path: ?[]const u8,
        library_dirs: []const []const u8,
    },
    buffers: struct {
        tla_src: []const u8,
        cfg_src: ?[]const u8,
    },
};

/// A model parsed into its own pools, kept for compatibility.
pub const IsolatedModel = btor2.LoadedSpec;

/// Read-only parsed spec (`AstStore`, `CfgSpec`, and post-parse `StringPool` snapshot)
/// shared across all portfolio workers so disk I/O and parsing happen strictly once.
pub const SharedParsed = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    root_mod: ast.ModuleId,

    pub const Outcome = union(enum) {
        ok: SharedParsed,
        fail: types.CheckResult,
    };

    pub fn deinit(self: *SharedParsed, gpa: Allocator) void {
        assert(self.root_mod < self.store.modules.items.len or self.store.modules.items.len == 0);
        assert(self.strings.buckets.items.len >= 16);
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }

    pub fn parse_once(
        gpa: Allocator,
        io: std.Io,
        src: SpecSource,
    ) error{OutOfMemory}!Outcome {
        var sp: SharedParsed = .{
            .strings = undefined,
            .store = undefined,
            .cfg = undefined,
            .root_mod = 0,
        };
        try sp.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&sp.store);
        ast.CfgSpec.init_in_place(&sp.cfg);
        var keep = false;
        defer if (!keep) sp.deinit(gpa);
        const fail_opt = switch (src) {
            .file => |f| try parse_shared_file(
                &sp,
                gpa,
                io,
                f.spec_path,
                f.cfg_path,
                f.library_dirs,
            ),
            .buffers => |b| try parse_shared_buffers(&sp, gpa, io, b.tla_src, b.cfg_src),
        };
        if (fail_opt) |fail_res| return .{ .fail = fail_res };
        assert(sp.root_mod < sp.store.modules.items.len);
        assert(sp.strings.buckets.items.len >= 16);
        keep = true;
        return .{ .ok = sp };
    }
};

fn parse_shared_file(
    sp: *SharedParsed,
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    library_dirs: []const []const u8,
) error{OutOfMemory}!?types.CheckResult {
    assert(spec_path.len > 0);
    assert(sp.store.modules.items.len == 0);
    var files = switch (try spec_load.load_spec_and_cfg(
        gpa,
        io,
        &sp.strings,
        &sp.store,
        spec_path,
        cfg_path_opt,
        library_dirs,
        null,
    )) {
        .ok => |f| f,
        .fail => |fail| {
            const status: types.CheckStatus = if (fail.phase == .load_spec)
                .parse_error
            else
                .config_error;
            return .{ .status = status, .message = fail.message };
        },
    };
    defer files.deinit(gpa);
    sp.root_mod = files.loaded.root;
    return parse_shared_cfg(sp, gpa, files.cfg_text);
}

fn parse_shared_buffers(
    sp: *SharedParsed,
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: ?[]const u8,
) error{OutOfMemory}!?types.CheckResult {
    assert(tla_src.len > 0);
    assert(sp.store.modules.items.len == 0);
    var loaded: module_loader.Loaded = undefined;
    var diag: parser.Diagnostic = .{};
    module_loader.load_source(
        gpa,
        io,
        &sp.strings,
        &sp.store,
        tla_src,
        &loaded,
        &diag,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Parse failed: {s}", .{@errorName(err)});
        return .{ .status = .parse_error, .message = msg };
    };
    defer loaded.deinit(gpa);
    sp.root_mod = loaded.root;
    return parse_shared_cfg(sp, gpa, cfg_src orelse "");
}

fn parse_shared_cfg(
    sp: *SharedParsed,
    gpa: Allocator,
    cfg_text: []const u8,
) error{OutOfMemory}!?types.CheckResult {
    assert(sp.root_mod < sp.store.modules.items.len);
    assert(sp.strings.buckets.items.len >= 16);
    if (cfg_text.len == 0) return null;
    cfg_parser.parse(gpa, &sp.strings, cfg_text, &sp.cfg) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Config parse failed: {s}", .{@errorName(err)});
        return .{ .status = .config_error, .message = msg };
    };
    return null;
}

fn clone_string_pool(
    gpa: Allocator,
    src: *const intern.StringPool,
) error{OutOfMemory}!intern.StringPool {
    assert(src.buckets.items.len == @as(usize, src.mask) + 1);
    assert(std.math.isPowerOfTwo(src.buckets.items.len));
    var out: intern.StringPool = .{
        .bytes = .empty,
        .spans = .empty,
        .buckets = .empty,
        .mask = src.mask,
        .read_only = false,
    };
    errdefer out.deinit(gpa);
    try out.bytes.appendSlice(gpa, src.bytes.items);
    try out.spans.appendSlice(gpa, src.spans.items);
    try out.buckets.appendSlice(gpa, src.buckets.items);
    return out;
}

/// Thread-private `ModelEnv` + cloned `StringPool` referencing `SharedParsed.store` and `.cfg`
/// read-only (zero disk I/O and zero AST re-parsing per worker).
pub const WorkerModel = struct {
    strings: intern.StringPool = undefined,
    env: ModelEnv = undefined,
    strings_ready: bool = false,
    env_ready: bool = false,

    pub fn create(gpa: Allocator) error{OutOfMemory}!*WorkerModel {
        const wm = try gpa.create(WorkerModel);
        wm.* = .{};
        assert(!wm.env_ready);
        assert(!wm.strings_ready);
        return wm;
    }

    pub fn destroy(self: *WorkerModel, gpa: Allocator) void {
        assert(!self.env_ready or self.strings_ready);
        if (self.env_ready) self.env.deinit();
        if (self.strings_ready) self.strings.deinit(gpa);
        gpa.destroy(self);
    }

    pub fn init_from_shared(
        self: *WorkerModel,
        gpa: Allocator,
        io: std.Io,
        shared: *const SharedParsed,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!?types.CheckResult {
        assert(!self.env_ready);
        assert(!self.strings_ready);
        assert(shared.root_mod < shared.store.modules.items.len);
        self.strings = try clone_string_pool(gpa, &shared.strings);
        self.strings_ready = true;
        var err_buf: std.ArrayList(u8) = .empty;
        defer err_buf.deinit(gpa);
        ModelEnv.init_in_place_io(
            &self.env,
            gpa,
            &self.strings,
            &shared.store,
            shared.root_mod,
            &shared.cfg,
            &err_buf,
            if (comptime builtin.target.os.tag == .freestanding) null else io,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const detail = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
            return .{ .status = .runtime_error, .message = try gpa.dupe(u8, detail) };
        };
        self.env.ctx.config.deadlock = opts.check_deadlock and self.env.check_deadlock;
        self.env.ctx.config.workers = @intCast(opts.workers);
        self.env_ready = true;
        return null;
    }
};
