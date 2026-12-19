//! File entry points: `LoadedSpec` model loading, BTOR2 file export and IC3 file runner.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");
const spec_load = @import("spec_load.zig");
const btor2_types = @import("btor2_types.zig");
const btor2_compiler = @import("btor2_compiler.zig");
const btor2_solver = @import("btor2_solver.zig");

const Allocator = std.mem.Allocator;
const ExportOptions = btor2_types.ExportOptions;
const ExportSummary = btor2_types.ExportSummary;
const Ic3Options = btor2_types.Ic3Options;
const ModelEnv = eval.ModelEnv;
const export_model = btor2_compiler.export_model;
const invalid = intern.invalid_id;
const run_ic3 = btor2_solver.run_ic3;

// ==================================================================== File entry points

/// A model parsed into its own string pool, AST and configuration (heap allocated: the
/// evaluator points into them). Also the isolated per-worker model of `portfolio.zig`.
pub const LoadedSpec = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    env_ready: bool = false,

    pub fn create(gpa: Allocator) error{OutOfMemory}!*LoadedSpec {
        const s = try gpa.create(LoadedSpec);
        errdefer gpa.destroy(s);
        try s.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&s.store);
        ast.CfgSpec.init_in_place(&s.cfg);
        s.env_ready = false;
        assert(!s.env_ready);
        return s;
    }

    pub fn destroy(self: *LoadedSpec, gpa: Allocator) void {
        assert(self.strings.count() < invalid);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }

    pub fn load_file(
        self: *LoadedSpec,
        gpa: Allocator,
        io: std.Io,
        spec_path: []const u8,
        cfg_path: ?[]const u8,
        library_dirs: []const []const u8,
    ) !?[]u8 {
        assert(spec_path.len > 0);
        assert(!self.env_ready);
        var files = switch (try spec_load.load_spec_and_cfg(
            gpa,
            io,
            &self.strings,
            &self.store,
            spec_path,
            cfg_path,
            library_dirs,
            &self.cfg,
        )) {
            .ok => |f| f,
            .fail => |fail| return fail.message,
        };
        defer files.deinit(gpa);
        var err_buf: std.ArrayList(u8) = .empty;
        defer err_buf.deinit(gpa);
        ModelEnv.init_in_place_io(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            files.loaded.root,
            &self.cfg,
            &err_buf,
            io,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            const detail = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
            return try std.fmt.allocPrint(gpa, "Model setup failed: {s}", .{detail});
        };
        self.env_ready = true;
        return null;
    }
};

pub fn export_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    out_path: []const u8,
    opts: ExportOptions,
) !ExportSummary {
    assert(spec_path.len > 0);
    assert(out_path.len > 0);
    if (comptime builtin.target.os.tag == .freestanding) {
        return .{ .ok = false, .message = try gpa.dupe(u8, "File export unavailable on wasm32.") };
    }
    const spec = try LoadedSpec.create(gpa);
    defer spec.destroy(gpa);
    if (try spec.load_file(gpa, io, spec_path, cfg_path, library_dirs)) |err_msg| {
        return .{ .ok = false, .message = err_msg };
    }
    var exported = export_model(gpa, &spec.env, opts) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .ok = false,
            .message = try std.fmt.allocPrint(gpa, "BTOR2 export failed: {s}", .{@errorName(err)}),
        };
    };
    defer exported.deinit(gpa);
    const wf: std.Io.Dir.WriteFileOptions = .{ .sub_path = out_path, .data = exported.btor2_text };
    std.Io.Dir.cwd().writeFile(io, wf) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .{
            .ok = false,
            .message = try std.fmt.allocPrint(gpa, "Failed to write {s}: {s}", .{
                out_path, @errorName(err),
            }),
        };
    };
    return .{
        .ok = true,
        .state_count = @intCast(exported.states.len),
        .input_count = @intCast(exported.inputs.len),
        .action_count = exported.action_count,
        .bad_count = @intCast(exported.bads.len),
        .constraint_count = exported.constraint_count,
        .node_count = @intCast(exported.nodes.len),
        .use_init_done = exported.use_init_done,
    };
}

pub fn run_ic3_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    opts: Ic3Options,
) !types.CheckResult {
    assert(spec_path.len > 0);
    assert(opts.max_depth >= 1);
    if (comptime builtin.target.os.tag == .freestanding) {
        return .{
            .status = .runtime_error,
            .message = try gpa.dupe(u8, "External IC3 solver unavailable on wasm32."),
        };
    }
    const spec = try LoadedSpec.create(gpa);
    defer spec.destroy(gpa);
    if (try spec.load_file(gpa, io, spec_path, cfg_path, library_dirs)) |err_msg| {
        return .{ .status = .runtime_error, .message = err_msg };
    }
    return run_ic3(gpa, io, &spec.env, opts);
}
