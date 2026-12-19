//! Isolated spec loading: each portfolio worker parses its own pools (no shared state).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");
const btor2 = @import("btor2.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const spec_load = @import("spec_load.zig");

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

/// A model parsed into its own pools, so a portfolio worker can run without sharing state.
pub const IsolatedModel = btor2.LoadedSpec;

pub fn load_isolated(
    self: *IsolatedModel,
    gpa: Allocator,
    io: std.Io,
    src: SpecSource,
    opts: types.CheckOptions,
) error{OutOfMemory}!?types.CheckResult {
    assert(!self.env_ready);
    assert(opts.workers >= 1);
    return switch (src) {
        .file => |f| load_isolated_file(
            self,
            gpa,
            io,
            f.spec_path,
            f.cfg_path,
            f.library_dirs,
            opts,
        ),
        .buffers => |b| load_isolated_buffers(self, gpa, io, b.tla_src, b.cfg_src, opts),
    };
}

fn load_isolated_file(
    self: *IsolatedModel,
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    library_dirs: []const []const u8,
    opts: types.CheckOptions,
) error{OutOfMemory}!?types.CheckResult {
    assert(spec_path.len > 0);
    assert(!self.env_ready);
    var files = switch (try spec_load.load_spec_and_cfg(
        gpa,
        io,
        &self.strings,
        &self.store,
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
    return finish_isolated_setup(self, gpa, io, files.loaded.root, files.cfg_text, opts);
}

fn load_isolated_buffers(
    self: *IsolatedModel,
    gpa: Allocator,
    io: std.Io,
    tla_src: []const u8,
    cfg_src: ?[]const u8,
    opts: types.CheckOptions,
) error{OutOfMemory}!?types.CheckResult {
    assert(tla_src.len > 0);
    assert(!self.env_ready);
    var loaded: module_loader.Loaded = undefined;
    var diag: parser.Diagnostic = .{};
    module_loader.load_source(
        gpa,
        io,
        &self.strings,
        &self.store,
        tla_src,
        &loaded,
        &diag,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(gpa, "Parse failed: {s}", .{@errorName(err)});
        return .{ .status = .parse_error, .message = msg };
    };
    defer loaded.deinit(gpa);
    return finish_isolated_setup(self, gpa, io, loaded.root, cfg_src orelse "", opts);
}

fn finish_isolated_setup(
    self: *IsolatedModel,
    gpa: Allocator,
    io: std.Io,
    root_mod: ast.ModuleId,
    cfg_text: []const u8,
    opts: types.CheckOptions,
) error{OutOfMemory}!?types.CheckResult {
    assert(root_mod < self.store.modules.items.len);
    assert(!self.env_ready);
    if (cfg_text.len > 0) {
        cfg_parser.parse(gpa, &self.strings, cfg_text, &self.cfg) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const msg = try std.fmt.allocPrint(gpa, "Config parse failed: {s}", .{
                @errorName(err),
            });
            return .{ .status = .config_error, .message = msg };
        };
    }
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    ModelEnv.init_in_place_io(
        &self.env,
        gpa,
        &self.strings,
        &self.store,
        root_mod,
        &self.cfg,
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
