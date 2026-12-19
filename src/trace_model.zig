//! Spec/config loading into an owned `ModelEnv` for in-memory trace validation.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const trace_types = @import("trace_types.zig");

const Allocator = std.mem.Allocator;
const invalid = intern.invalid_id;
const Error = trace_types.Error;
const exit_spec_error = trace_types.exit_spec_error;
const exit_cfg_error = trace_types.exit_cfg_error;
const exit_runtime_error = trace_types.exit_runtime_error;
const TraceStatus = trace_types.TraceStatus;
const TraceResult = trace_types.TraceResult;
const make_error = trace_types.make_error;

pub const TraceModel = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,
    root: ast.ModuleId,
    env_ready: bool,

    pub fn create(gpa: Allocator) Error!*TraceModel {
        const m = try gpa.create(TraceModel);
        errdefer gpa.destroy(m);
        try m.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&m.store);
        ast.CfgSpec.init_in_place(&m.cfg);
        m.root = invalid;
        m.env_ready = false;
        assert(m.store.nodes.items.len == 0);
        assert(!m.env_ready);
        return m;
    }

    pub fn destroy(self: *TraceModel, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.env_ready) assert(self.env.store == &self.store);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }
};

pub fn load_spec_buffers(
    gpa: Allocator,
    io: std.Io,
    m: *TraceModel,
    tla_buf: []const u8,
    cfg_src: []const u8,
) Error!?TraceResult {
    assert(tla_buf.len > 0);
    assert(!m.env_ready);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    module_loader.load_source(
        gpa,
        io,
        &m.strings,
        &m.store,
        tla_buf,
        &loaded,
        &diag,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return try make_error(
            gpa,
            .spec_error,
            exit_spec_error,
            0,
            "Could not parse TLA+ module: {s} at line {d}, column {d}.",
            .{ @errorName(err), diag.line, diag.column },
        );
    };
    m.root = loaded.root;
    loaded.deinit(gpa);
    cfg_parser.parse(gpa, &m.strings, cfg_src, &m.cfg) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return try make_error(
            gpa,
            .spec_error,
            exit_cfg_error,
            0,
            "Could not parse configuration: {s}.",
            .{@errorName(err)},
        );
    };
    return init_trace_env(gpa, io, m);
}

fn init_trace_env(gpa: Allocator, io: std.Io, m: *TraceModel) Error!?TraceResult {
    assert(m.root != invalid);
    assert(!m.env_ready);
    var err_buf: std.ArrayList(u8) = .empty;
    defer err_buf.deinit(gpa);
    eval.ModelEnv.init_in_place_seeded(
        &m.env,
        gpa,
        &m.strings,
        &m.store,
        m.root,
        &m.cfg,
        &err_buf,
        io,
        null,
    ) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const code: u8 = switch (err) {
            error.ParseFailed => exit_spec_error,
            error.ConfigFailed => exit_cfg_error,
            error.EvalFailed => exit_runtime_error,
            error.OutOfMemory => unreachable,
        };
        const st: TraceStatus = if (err == error.EvalFailed) .runtime_error else .spec_error;
        const msg = if (err_buf.items.len > 0) err_buf.items else @errorName(err);
        return try make_error(gpa, st, code, 0, "{s}", .{msg});
    };
    m.env_ready = true;
    return null;
}
