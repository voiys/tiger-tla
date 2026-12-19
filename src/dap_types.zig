//! Shared types, limits and launch options for the DAP session (`dap.zig`).
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const jsonrpc = @import("jsonrpc.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const max_dap_bytes: usize = jsonrpc.max_message_bytes;

pub const max_history_steps: usize = 65_536;
pub const max_breakpoints: usize = 256;
pub const max_var_handles: usize = 32_768;
pub const max_eval_promoted: usize = 256;
pub const max_explorer_bfs_states: usize = 4096;
pub const max_expand_elems: u32 = 256;
pub const default_dap_port: u16 = 4712;

pub const DebugMode = enum(u8) {
    counterexample,
    explorer,

    pub fn label(self: DebugMode) []const u8 {
        const s: []const u8 = switch (self) {
            .counterexample => "counterexample",
            .explorer => "explorer",
        };
        assert(s.len > 0);
        return s;
    }
};

pub const LaunchOptions = struct {
    spec_path: ?[]const u8 = null,
    cfg_path: ?[]const u8 = null,
    library_dirs: []const []const u8 = &.{},
    explore: bool = false,
    port: u16 = default_dap_port,
    use_stdio: bool = false,
};

pub const HitOp = enum(u8) {
    none,
    eq,
    ge,
    gt,
    mod,
};

pub const Breakpoint = struct {
    id: u32,
    source_path: []u8,
    line: u32,
    condition: ?[]u8 = null,
    hit_op: HitOp = .none,
    hit_target: u32 = 0,
    hit_count: u32 = 0,

    pub fn deinit(self: *Breakpoint, gpa: Allocator) void {
        assert(self.id >= 1);
        assert(self.line >= 1);
        gpa.free(self.source_path);
        if (self.condition) |c| gpa.free(c);
    }

    pub fn hit_satisfied(self: *const Breakpoint) bool {
        assert(self.id >= 1);
        assert(self.hit_target > 0 or self.hit_op == .none);
        return switch (self.hit_op) {
            .none => true,
            .eq => self.hit_count == self.hit_target,
            .ge => self.hit_count >= self.hit_target,
            .gt => self.hit_count > self.hit_target,
            .mod => self.hit_target > 0 and (self.hit_count % self.hit_target) == 0,
        };
    }
};

pub const DebugStep = struct {
    vals: []ValueId,
    action_idx: i32,
    action_label: []u8,
    line_start: u32,
    line_end: u32,
    col_start: u32,

    pub fn deinit(self: *DebugStep, gpa: Allocator) void {
        assert(self.action_label.len > 0);
        assert(self.line_start >= 1);
        gpa.free(self.vals);
        gpa.free(self.action_label);
    }
};

pub const VarHandle = union(enum) {
    scope_state: usize,
    scope_changed: usize,
    scope_constants: void,
    scope_meta: usize,
    value_ref: ValueId,
};

/// Heap-allocated model bundle so `env`'s internal pointers to `strings`, `store`, and `cfg`
/// never move across session mutations.
pub const ModelBundle = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    root: ast.ModuleId = invalid,
    env: eval.ModelEnv = undefined,
    env_ready: bool = false,

    pub fn create(gpa: Allocator) !*ModelBundle {
        const b = try gpa.create(ModelBundle);
        errdefer gpa.destroy(b);
        try b.strings.init_in_place(gpa);
        errdefer b.strings.deinit(gpa);
        ast.AstStore.init_in_place(&b.store);
        ast.CfgSpec.init_in_place(&b.cfg);
        b.root = invalid;
        b.env_ready = false;
        assert(!b.env_ready);
        return b;
    }

    pub fn destroy(self: *ModelBundle, gpa: Allocator) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        gpa.destroy(self);
    }
};

pub const StepStopReason = enum(u8) {
    entry,
    step,
    breakpoint,
    pause,
    exception,

    pub fn as_str(self: StepStopReason) []const u8 {
        const s: []const u8 = switch (self) {
            .entry => "entry",
            .step => "step",
            .breakpoint => "breakpoint",
            .pause => "pause",
            .exception => "exception",
        };
        assert(s.len > 0);
        return s;
    }
};

pub const EvalOutcome = struct {
    ok: bool,
    text: []u8,
    type_name: []const u8 = "",
    var_ref: u32 = 0,

    pub fn deinit(self: *EvalOutcome, gpa: Allocator) void {
        assert(self.text.len <= max_dap_bytes);
        assert(self.var_ref <= max_var_handles);
        gpa.free(self.text);
    }
};
