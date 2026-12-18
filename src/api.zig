//! Curated, portable public library API for `libtiger_tla`.
//!
//! Designed for embedding TLA+ model checking and repeated trace validation inside host processes
//! (deterministic simulation harnesses, editors, language bindings, and zero-import WASM) with
//! zero ambient filesystem, clock, or signal-handler assumptions.

const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const module_loader = @import("module_loader.zig");
const pipeline = @import("pipeline.zig");
const trace_mod = @import("trace.zig");

const Allocator = std.mem.Allocator;

pub const abi_version: u32 = 1;
pub const max_workspace_modules: usize = 4096;

pub const Error = error{
    OutOfMemory,
    Unsupported,
    InvalidOption,
    Busy,
};

pub const Source = struct {
    name: []const u8,
    bytes: []const u8,
};

pub const Workspace = struct {
    root: Source,
    modules: []const Source = &.{},
    config: ?[]const u8 = null,
};

pub const Limits = struct {
    max_states: ?u64 = null,
    /// Per-run dynamic allocation byte cap (returns `.memory_limit` fail-closed when exceeded).
    max_bytes: ?u64 = null,
};

/// Cooperative cancellation token polled at bounded intervals during checking and trace matching.
/// Safe to signal from another host thread while an operation is active.
pub const Control = struct {
    cancelled: std.atomic.Value(bool) = .init(false),

    pub fn cancel(self: *Control) void {
        self.cancelled.store(true, .release);
        assert(self.cancelled.load(.acquire));
    }

    pub fn reset(self: *Control) void {
        self.cancelled.store(false, .release);
        assert(!self.cancelled.load(.acquire));
    }

    pub fn isCancelled(self: *const Control) bool {
        return self.cancelled.load(.acquire);
    }
};

pub const CheckOptions = struct {
    check_deadlock: bool = true,
    workers: u32 = 1,
    limits: Limits = .{},
    control: ?*const Control = null,
};

pub const TraceOptions = struct {
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    max_stutters: ?u32 = null,
    check_invariants: bool = true,
    check_constraints: bool = true,
    diff_trace: bool = true,
    state_limit: u32 = 100_000,
    hidden_state_limit: u32 = 100_000,
    /// Per-run dynamic allocation byte cap (returns `.memory_limit` fail-closed when exceeded).
    max_bytes: ?u64 = null,
    control: ?*const Control = null,
};

pub const CheckStatus = enum(u8) {
    ok,
    invariant,
    deadlock,
    property,
    action_property,
    assumption,
    assertion,
    tautology,
    parse_error,
    config_error,
    runtime_error,
    state_limit,
    memory_limit,
    cancelled,

    pub fn label(self: CheckStatus) []const u8 {
        const s: []const u8 = switch (self) {
            .ok => "ok",
            .invariant => "invariant",
            .deadlock => "deadlock",
            .property => "property",
            .action_property => "action_property",
            .assumption => "assumption",
            .assertion => "assertion",
            .tautology => "tautology",
            .parse_error => "parse_error",
            .config_error => "config_error",
            .runtime_error => "runtime_error",
            .state_limit => "state_limit",
            .memory_limit => "memory_limit",
            .cancelled => "cancelled",
        };
        assert(s.len > 0);
        assert(s.len <= 20);
        return s;
    }
};

pub const TraceStatus = enum(u8) {
    ok,
    diverged,
    coverage_failed,
    parse_error,
    spec_error,
    runtime_error,
    memory_limit,
    cancelled,

    pub fn label(self: TraceStatus) []const u8 {
        const s: []const u8 = switch (self) {
            .ok => "ok",
            .diverged => "diverged",
            .coverage_failed => "coverage_failed",
            .parse_error => "parse_error",
            .spec_error => "spec_error",
            .runtime_error => "runtime_error",
            .memory_limit => "memory_limit",
            .cancelled => "cancelled",
        };
        assert(s.len > 0);
        assert(s.len <= 20);
        return s;
    }
};

pub const Diagnostic = struct {
    gpa: Allocator,
    status: CheckStatus,
    exit_code: u8,
    code: []const u8,
    module: ?[]u8 = null,
    line: u32 = 0,
    column: u32 = 0,
    message: []u8,

    pub fn deinit(self: *Diagnostic) void {
        assert(self.status != .ok);
        assert(self.exit_code != 0);
        if (self.module) |m| self.gpa.free(m);
        self.gpa.free(self.message);
        self.* = undefined;
    }
};

pub const CheckResult = struct {
    gpa: Allocator,
    status: CheckStatus,
    exit_code: u8,
    used_bitpack: bool = false,
    generated: u64 = 0,
    distinct: u64 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    depth: u32 = 0,
    loop_to: ?i64 = null,
    violated_name: ?[]u8 = null,
    message: ?[]u8 = null,
    trace_text: ?[]u8 = null,
    diagnostic: ?Diagnostic = null,

    pub fn deinit(self: *CheckResult) void {
        assert((self.exit_code == 0) == (self.status == .ok));
        assert(self.distinct <= self.generated or self.generated == 0);
        if (self.violated_name) |s| self.gpa.free(s);
        if (self.message) |s| self.gpa.free(s);
        if (self.trace_text) |s| self.gpa.free(s);
        if (self.diagnostic) |*d| d.deinit();
        self.* = undefined;
    }
};

pub const VarDiff = struct {
    variable: []u8,
    expected: []u8,
    observed: []u8,
};

pub const TraceResult = struct {
    gpa: Allocator,
    status: TraceStatus,
    exit_code: u8,
    lines_processed: u32 = 0,
    states_matched: u32 = 0,
    hidden_steps_used: u32 = 0,
    stutter_count: u32 = 0,
    diverged_line: u32 = 0,
    message: ?[]u8 = null,
    violated_invariant: ?[]u8 = null,
    matched_prefix: ?[]u8 = null,
    diffs: []VarDiff = &.{},
    candidate_actions: [][]u8 = &.{},
    covered_actions: [][]u8 = &.{},
    missing_actions: [][]u8 = &.{},
    covered_fields: [][]u8 = &.{},
    missing_fields: [][]u8 = &.{},
    diagnostic: ?Diagnostic = null,

    pub fn deinit(self: *TraceResult) void {
        assert((self.exit_code == 0) == (self.status == .ok));
        assert(self.states_matched <= self.lines_processed or self.lines_processed == 0);
        if (self.message) |s| self.gpa.free(s);
        if (self.violated_invariant) |s| self.gpa.free(s);
        if (self.matched_prefix) |s| self.gpa.free(s);
        for (self.diffs) |d| {
            self.gpa.free(d.variable);
            self.gpa.free(d.expected);
            self.gpa.free(d.observed);
        }
        if (self.diffs.len > 0) self.gpa.free(self.diffs);
        free_owned_strs(self.gpa, self.candidate_actions);
        free_owned_strs(self.gpa, self.covered_actions);
        free_owned_strs(self.gpa, self.missing_actions);
        free_owned_strs(self.gpa, self.covered_fields);
        free_owned_strs(self.gpa, self.missing_fields);
        if (self.diagnostic) |*d| d.deinit();
        self.* = undefined;
    }
};

pub const StepResult = struct {
    gpa: Allocator,
    status: TraceStatus,
    exit_code: u8,
    step: u32 = 0,
    candidates: u32 = 0,
    hidden_steps_used: u32 = 0,
    stutter_count: u32 = 0,
    /// Non-null only when `status != .ok`, carrying full diffs, prefix, and violation details.
    failure: ?TraceResult = null,

    pub fn deinit(self: *StepResult) void {
        assert((self.exit_code == 0) == (self.status == .ok));
        assert((self.failure == null) == (self.status == .ok));
        if (self.failure) |*f| f.deinit();
        self.* = undefined;
    }
};

pub const PrepareResult = union(enum) {
    ready: *Model,
    rejected: Diagnostic,
};

const BudgetAllocator = struct {
    child: Allocator,
    live: std.atomic.Value(usize) = .init(0),
    limit: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
    exceeded: std.atomic.Value(bool) = .init(false),

    fn allocator(self: *BudgetAllocator) Allocator {
        assert(self.child.vtable != &vtable);
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn begin_cap(self: *BudgetAllocator, max_bytes: ?u64) void {
        self.exceeded.store(false, .release);
        if (max_bytes) |cap_u64| {
            assert(cap_u64 >= 1);
            const cap: usize = std.math.cast(usize, cap_u64) orelse std.math.maxInt(usize);
            const base = self.live.load(.acquire);
            self.limit.store(base +| cap, .release);
        } else {
            self.limit.store(std.math.maxInt(usize), .release);
        }
    }

    fn set_abs_limit(self: *BudgetAllocator, abs_limit: usize) void {
        self.exceeded.store(false, .release);
        self.limit.store(abs_limit, .release);
        assert(self.limit.load(.acquire) == abs_limit);
    }

    fn end_cap(self: *BudgetAllocator) void {
        self.limit.store(std.math.maxInt(usize), .release);
        assert(self.limit.load(.acquire) == std.math.maxInt(usize));
    }

    fn was_exceeded(self: *const BudgetAllocator) bool {
        return self.exceeded.load(.acquire);
    }

    fn try_reserve(self: *BudgetAllocator, delta: usize) bool {
        if (delta == 0) return true;
        const lim = self.limit.load(.acquire);
        var cur = self.live.load(.monotonic);
        while (true) {
            const next = std.math.add(usize, cur, delta) catch {
                self.exceeded.store(true, .release);
                return false;
            };
            if (next > lim) {
                self.exceeded.store(true, .release);
                return false;
            }
            if (self.live.cmpxchgWeak(cur, next, .acq_rel, .monotonic)) |actual| {
                cur = actual;
            } else {
                assert(next <= lim);
                return true;
            }
        }
    }

    fn release_bytes(self: *BudgetAllocator, delta: usize) void {
        if (delta == 0) return;
        const prev = self.live.fetchSub(delta, .acq_rel);
        assert(prev >= delta);
    }

    const vtable: Allocator.VTable = .{
        .alloc = alloc_fn,
        .resize = resize_fn,
        .remap = remap_fn,
        .free = free_fn,
    };

    fn alloc_fn(
        ctx: *anyopaque,
        len: usize,
        alignment: std.mem.Alignment,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        if (!self.try_reserve(len)) return null;
        const ptr = self.child.rawAlloc(len, alignment, ret_addr) orelse {
            self.release_bytes(len);
            return null;
        };
        assert(std.mem.isAligned(@intFromPtr(ptr), alignment.toByteUnits()));
        return ptr;
    }

    fn resize_fn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) bool {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const grow = new_len - memory.len;
            if (!self.try_reserve(grow)) return false;
            if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) {
                self.release_bytes(grow);
                return false;
            }
            assert(new_len > memory.len);
            return true;
        }
        if (!self.child.rawResize(memory, alignment, new_len, ret_addr)) return false;
        self.release_bytes(memory.len - new_len);
        assert(new_len <= memory.len);
        return true;
    }

    fn remap_fn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        new_len: usize,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        if (new_len > memory.len) {
            const grow = new_len - memory.len;
            if (!self.try_reserve(grow)) return null;
            const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse {
                self.release_bytes(grow);
                return null;
            };
            assert(std.mem.isAligned(@intFromPtr(ptr), alignment.toByteUnits()));
            return ptr;
        }
        const ptr = self.child.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
        self.release_bytes(memory.len - new_len);
        assert(std.mem.isAligned(@intFromPtr(ptr), alignment.toByteUnits()));
        return ptr;
    }

    fn free_fn(
        ctx: *anyopaque,
        memory: []u8,
        alignment: std.mem.Alignment,
        ret_addr: usize,
    ) void {
        const self: *BudgetAllocator = @ptrCast(@alignCast(ctx));
        assert(self.live.load(.acquire) >= memory.len);
        self.child.rawFree(memory, alignment, ret_addr);
        self.release_bytes(memory.len);
    }
};

const ModelHandle = struct {
    gpa: Allocator,
    budget: BudgetAllocator,
    prepared: *pipeline.PreparedModel,
    active: std.atomic.Value(bool) = .init(false),
};

const SessionHandle = struct {
    gpa: Allocator,
    model: *ModelHandle,
    session: *trace_mod.Session,
    abs_limit: usize = std.math.maxInt(usize),
    busy: std.atomic.Value(bool) = .init(false),
};

fn raw_trace_options(opts: TraceOptions) trace_mod.TraceOptions {
    assert(opts.state_limit >= 1);
    assert(opts.hidden_state_limit >= 1);
    return .{
        .max_hidden_steps = opts.max_hidden_steps,
        .require_all_actions = opts.require_all_actions,
        .require_all_fields = opts.require_all_fields,
        .max_stutters = opts.max_stutters,
        .check_invariants = opts.check_invariants,
        .check_constraints = opts.check_constraints,
        .diff_trace = opts.diff_trace,
        .state_limit = opts.state_limit,
        .hidden_state_limit = opts.hidden_state_limit,
        .cancel_flag = if (opts.control) |c| &c.cancelled else null,
    };
}

/// Incremental online trace-validation oracle holding an exclusive lease on its parent `Model`.
/// Push observations one-by-one as a simulator runs, call `finish()` for coverage gates, or call
/// `reset()` to validate the next execution without re-preparing the spec.
pub const TraceSession = opaque {
    fn impl(self: *TraceSession) *SessionHandle {
        const sh: *SessionHandle = @ptrCast(@alignCast(self));
        assert(sh.model.active.load(.acquire));
        return sh;
    }

    pub fn push(self: *TraceSession, obs_json: []const u8) Error!StepResult {
        const sh = self.impl();
        if (sh.busy.swap(true, .acq_rel)) return error.Busy;
        defer sh.busy.store(false, .release);
        const outcome = sh.session.push(obs_json) catch |err| {
            if (err == error.OutOfMemory and sh.model.budget.was_exceeded()) {
                return try memory_limit_step_result(sh.gpa);
            }
            return err;
        };
        switch (outcome) {
            .ok => |info| {
                assert(info.candidates >= 1);
                return .{
                    .gpa = sh.gpa,
                    .status = .ok,
                    .exit_code = 0,
                    .step = info.step,
                    .candidates = info.candidates,
                    .hidden_steps_used = info.hidden_steps_used,
                    .stutter_count = info.stutter_count,
                    .failure = null,
                };
            },
            .failed => |raw_in| {
                var raw = raw_in;
                defer raw.deinit(sh.model.budget.allocator());
                var adopted = try adopt_trace_result(sh.gpa, &raw);
                errdefer adopted.deinit();
                assert(adopted.status != .ok);
                return .{
                    .gpa = sh.gpa,
                    .status = adopted.status,
                    .exit_code = adopted.exit_code,
                    .step = adopted.diverged_line,
                    .candidates = 0,
                    .hidden_steps_used = adopted.hidden_steps_used,
                    .stutter_count = adopted.stutter_count,
                    .failure = adopted,
                };
            },
        }
    }

    pub fn finish(self: *TraceSession) Error!TraceResult {
        const sh = self.impl();
        if (sh.busy.swap(true, .acq_rel)) return error.Busy;
        defer sh.busy.store(false, .release);
        var raw = sh.session.finish() catch |err| {
            if (err == error.OutOfMemory and sh.model.budget.was_exceeded()) {
                return try memory_limit_trace_result(sh.gpa);
            }
            return err;
        };
        defer raw.deinit(sh.model.budget.allocator());
        return try adopt_trace_result(sh.gpa, &raw);
    }

    /// Infallibly resets session buffers and restores the parent model snapshot for the next run.
    /// Returns `error.Busy` if another call is active on this session.
    pub fn reset(self: *TraceSession) error{Busy}!void {
        const sh = self.impl();
        if (sh.busy.swap(true, .acq_rel)) return error.Busy;
        defer sh.busy.store(false, .release);
        sh.model.budget.end_cap();
        sh.session.reset();
        sh.model.prepared.restore_trace_session();
        sh.model.budget.set_abs_limit(sh.abs_limit);
        assert(sh.model.active.load(.acquire));
    }

    /// Destroys the session, restores the parent model snapshot, and releases the model lease.
    pub fn deinit(self: *TraceSession) void {
        const sh = self.impl();
        assert(!sh.busy.load(.acquire));
        const gpa = sh.gpa;
        const model = sh.model;
        model.budget.end_cap();
        sh.session.destroy();
        model.prepared.restore_trace_session();
        model.active.store(false, .release);
        gpa.destroy(sh);
    }
};

/// Opaque prepared model handle. One active operation per handle; independently prepared models
/// own isolated state and may run concurrently.
pub const Model = opaque {
    fn impl(self: *Model) *ModelHandle {
        const h: *ModelHandle = @ptrCast(@alignCast(self));
        assert(h.budget.limit.load(.acquire) >= 1);
        return h;
    }

    pub fn check(self: *Model, opts: CheckOptions) Error!CheckResult {
        try validate_check_options(opts);
        const h = self.impl();
        if (h.active.swap(true, .acq_rel)) return error.Busy;
        defer h.active.store(false, .release);
        h.budget.begin_cap(opts.limits.max_bytes);
        defer h.budget.end_cap();
        const raw_opts: types.CheckOptions = .{
            .workers = opts.workers,
            .check_deadlock = opts.check_deadlock,
            .max_states = opts.limits.max_states orelse 0,
            .tier_mode = if (opts.limits.max_bytes != null) .force_general else .auto,
            .cancel_flag = if (opts.control) |c| &c.cancelled else null,
        };
        const b_gpa = h.budget.allocator();
        var raw = h.prepared.check_prepared(b_gpa, raw_opts) catch |err| {
            if (err == error.OutOfMemory and h.budget.was_exceeded()) {
                return try memory_limit_check_result(h.gpa);
            }
            return err;
        };
        defer raw.deinit(b_gpa);
        return try adopt_check_result(h.gpa, &raw);
    }

    pub fn validateTrace(
        self: *Model,
        ndjson: []const u8,
        opts: TraceOptions,
    ) Error!TraceResult {
        try validate_trace_options(opts);
        const h = self.impl();
        if (h.active.swap(true, .acq_rel)) return error.Busy;
        defer h.active.store(false, .release);
        h.budget.begin_cap(opts.max_bytes);
        defer h.budget.end_cap();
        const b_gpa = h.budget.allocator();
        const raw_opts = raw_trace_options(opts);
        var raw = h.prepared.validate_trace_prepared(b_gpa, ndjson, raw_opts) catch |err| {
            if (err == error.OutOfMemory and h.budget.was_exceeded()) {
                return try memory_limit_trace_result(h.gpa);
            }
            return err;
        };
        defer raw.deinit(b_gpa);
        return try adopt_trace_result(h.gpa, &raw);
    }

    /// Starts an incremental online trace-validation session, holding an exclusive lease on this
    /// `Model` until `TraceSession.deinit()` is called.
    pub fn startTraceSession(self: *Model, opts: TraceOptions) Error!*TraceSession {
        try validate_trace_options(opts);
        const h = self.impl();
        if (h.active.swap(true, .acq_rel)) return error.Busy;
        errdefer {
            h.budget.end_cap();
            h.prepared.restore_trace_session();
            h.active.store(false, .release);
        }
        const env = h.prepared.begin_trace_session();
        const sess = try trace_mod.Session.create(
            h.budget.allocator(),
            env,
            raw_trace_options(opts),
        );
        errdefer sess.destroy();
        const sh = try h.gpa.create(SessionHandle);
        const abs_lim: usize = if (opts.max_bytes) |cap_u64| blk: {
            const cap: usize = std.math.cast(usize, cap_u64) orelse std.math.maxInt(usize);
            break :blk h.budget.live.load(.acquire) +| cap;
        } else std.math.maxInt(usize);
        sh.* = .{ .gpa = h.gpa, .model = h, .session = sess, .abs_limit = abs_lim };
        h.budget.set_abs_limit(abs_lim);
        assert(h.active.load(.acquire));
        return @ptrCast(sh);
    }

    pub fn deinit(self: *Model) void {
        const h = self.impl();
        assert(!h.active.load(.acquire));
        const gpa = h.gpa;
        h.budget.end_cap();
        h.prepared.destroy(h.budget.allocator());
        assert(h.budget.live.load(.acquire) == 0);
        gpa.destroy(h);
    }
};

/// Prepares an in-memory multi-module workspace once for repeated checking or trace validation.
pub fn prepare(gpa: Allocator, ws: Workspace) Error!PrepareResult {
    if (ws.modules.len > max_workspace_modules) return error.InvalidOption;
    const vmods = try gpa.alloc(module_loader.VirtualSource, ws.modules.len);
    defer gpa.free(vmods);
    for (ws.modules, vmods) |src, *dst| {
        dst.* = .{ .name = src.name, .bytes = src.bytes };
    }
    const handle = try gpa.create(ModelHandle);
    errdefer gpa.destroy(handle);
    handle.* = .{
        .gpa = gpa,
        .budget = .{ .child = gpa },
        .prepared = undefined,
    };
    const b_gpa = handle.budget.allocator();
    var pdiag: ?pipeline.PrepareDiag = null;
    errdefer if (pdiag) |*d| d.deinit(b_gpa);
    const prepared_opt = try pipeline.PreparedModel.create_from_workspace(
        b_gpa,
        ws.root.name,
        ws.root.bytes,
        vmods,
        ws.config,
        &pdiag,
    );
    const prepared = prepared_opt orelse {
        assert(pdiag != null);
        const diag = try clone_diag(gpa, &pdiag.?);
        pdiag.?.deinit(b_gpa);
        pdiag = null;
        assert(handle.budget.live.load(.acquire) == 0);
        gpa.destroy(handle);
        return .{ .rejected = diag };
    };
    handle.prepared = prepared;
    assert(!handle.active.load(.acquire));
    return .{ .ready = @ptrCast(handle) };
}

/// One-shot convenience wrapper over `prepare` + `Model.check`.
pub fn check(gpa: Allocator, ws: Workspace, opts: CheckOptions) Error!CheckResult {
    try validate_check_options(opts);
    return switch (try prepare(gpa, ws)) {
        .ready => |model| blk: {
            defer model.deinit();
            break :blk try model.check(opts);
        },
        .rejected => |diag| try check_result_from_diag(gpa, diag),
    };
}

/// One-shot convenience wrapper over `prepare` + `Model.validateTrace`.
pub fn validateTrace(
    gpa: Allocator,
    ws: Workspace,
    ndjson: []const u8,
    opts: TraceOptions,
) Error!TraceResult {
    try validate_trace_options(opts);
    return switch (try prepare(gpa, ws)) {
        .ready => |model| blk: {
            defer model.deinit();
            break :blk try model.validateTrace(ndjson, opts);
        },
        .rejected => |diag| try trace_result_from_diag(gpa, diag),
    };
}

fn validate_check_options(opts: CheckOptions) Error!void {
    comptime assert(abi_version >= 1);
    if (opts.workers == 0 or opts.workers > 1024) return error.InvalidOption;
    if (opts.limits.max_states == 0) return error.InvalidOption;
    if (opts.limits.max_bytes == 0) return error.InvalidOption;
    if (opts.workers > 1 and !pipeline.supports_threads) return error.Unsupported;
    assert(opts.workers >= 1);
}

fn validate_trace_options(opts: TraceOptions) Error!void {
    comptime assert(abi_version >= 1);
    if (opts.max_bytes == 0) return error.InvalidOption;
    if (opts.state_limit == 0 or opts.hidden_state_limit == 0) return error.InvalidOption;
    if (opts.max_hidden_steps > 1024) return error.InvalidOption;
    assert(opts.state_limit >= 1);
}

fn diag_code_for(st: CheckStatus) []const u8 {
    const code: []const u8 = switch (st) {
        .parse_error => "E1001",
        .config_error => "E2001",
        .runtime_error => "E5001",
        else => "E5000",
    };
    assert(code.len == 5);
    assert(code[0] == 'E');
    return code;
}

fn map_check_status(raw: *const types.CheckResult) CheckStatus {
    assert(raw.distinct <= raw.generated or raw.generated == 0);
    if (raw.cancelled) return .cancelled;
    if (raw.hit_state_limit) return .state_limit;
    const mapped: CheckStatus = switch (raw.status) {
        .ok => .ok,
        .invariant => .invariant,
        .deadlock => .deadlock,
        .property => .property,
        .action_property => .action_property,
        .assumption => .assumption,
        .assertion => .assertion,
        .tautology => .tautology,
        .parse_error => .parse_error,
        .config_error => .config_error,
        .runtime_error => .runtime_error,
    };
    assert(mapped.label().len > 0);
    return mapped;
}

fn clone_diag(gpa: Allocator, pd: *const pipeline.PrepareDiag) Error!Diagnostic {
    assert(pd.status != .ok);
    assert(pd.exit_code != 0);
    const st: CheckStatus = switch (pd.status) {
        .parse_error => .parse_error,
        .config_error => .config_error,
        else => .runtime_error,
    };
    const mod_copy: ?[]u8 = if (pd.module_name) |m| try gpa.dupe(u8, m) else null;
    errdefer if (mod_copy) |m| gpa.free(m);
    const msg_copy = try gpa.dupe(u8, pd.message);
    return .{
        .gpa = gpa,
        .status = st,
        .exit_code = pd.exit_code,
        .code = diag_code_for(st),
        .module = mod_copy,
        .line = pd.line,
        .column = pd.column,
        .message = msg_copy,
    };
}

fn memory_limit_check_result(gpa: Allocator) Error!CheckResult {
    const msg = try gpa.dupe(u8, "Search stopped: max_bytes memory limit reached.");
    assert(msg.len > 0);
    assert(CheckStatus.memory_limit != .ok);
    return .{
        .gpa = gpa,
        .status = .memory_limit,
        .exit_code = 24,
        .message = msg,
    };
}

fn memory_limit_trace_result(gpa: Allocator) Error!TraceResult {
    const msg = try gpa.dupe(u8, "Trace validation stopped: max_bytes memory limit reached.");
    assert(msg.len > 0);
    assert(TraceStatus.memory_limit != .ok);
    return .{
        .gpa = gpa,
        .status = .memory_limit,
        .exit_code = 24,
        .message = msg,
    };
}

fn memory_limit_step_result(gpa: Allocator) Error!StepResult {
    const fail = try memory_limit_trace_result(gpa);
    assert(fail.status == .memory_limit);
    assert(fail.exit_code == 24);
    return .{
        .gpa = gpa,
        .status = .memory_limit,
        .exit_code = 24,
        .step = 0,
        .candidates = 0,
        .failure = fail,
    };
}

fn check_result_from_diag(gpa: Allocator, diag_in: Diagnostic) Error!CheckResult {
    var diag = diag_in;
    errdefer diag.deinit();
    assert(diag.status != .ok);
    assert(diag.exit_code != 0);
    const msg = try gpa.dupe(u8, diag.message);
    return .{
        .gpa = gpa,
        .status = diag.status,
        .exit_code = diag.exit_code,
        .message = msg,
        .diagnostic = diag,
    };
}

fn trace_result_from_diag(gpa: Allocator, diag_in: Diagnostic) Error!TraceResult {
    var diag = diag_in;
    errdefer diag.deinit();
    assert(diag.status != .ok);
    assert(diag.exit_code != 0);
    const st: TraceStatus = switch (diag.status) {
        .parse_error, .config_error => .spec_error,
        else => .runtime_error,
    };
    const msg = try gpa.dupe(u8, diag.message);
    return .{
        .gpa = gpa,
        .status = st,
        .exit_code = diag.exit_code,
        .message = msg,
        .diagnostic = diag,
    };
}

fn adopt_check_result(gpa: Allocator, raw: *const types.CheckResult) Error!CheckResult {
    const st = map_check_status(raw);
    const code: u8 = if (st == .cancelled or st == .state_limit) 24 else raw.exit_code();
    assert((code == 0) == (st == .ok));
    assert(raw.distinct <= raw.generated or raw.generated == 0);
    const vname = if (raw.violated_name) |s| try gpa.dupe(u8, s) else null;
    errdefer if (vname) |s| gpa.free(s);
    const msg: ?[]u8 = if (raw.message) |s|
        try gpa.dupe(u8, s)
    else if (st == .state_limit)
        try gpa.dupe(u8, "Search stopped: max_states limit reached.")
    else if (st == .cancelled)
        try gpa.dupe(u8, "Search cancelled by host control.")
    else
        null;
    errdefer if (msg) |s| gpa.free(s);
    const tr = if (raw.trace_text) |s| try gpa.dupe(u8, s) else null;
    return .{
        .gpa = gpa,
        .status = st,
        .exit_code = code,
        .used_bitpack = raw.used_bitpack,
        .generated = raw.generated,
        .distinct = raw.distinct,
        .init_generated = raw.init_generated,
        .init_distinct = raw.init_distinct,
        .depth = raw.depth,
        .loop_to = raw.loop_to,
        .violated_name = vname,
        .message = msg,
        .trace_text = tr,
    };
}

fn adopt_trace_result(gpa: Allocator, raw: *const trace_mod.TraceResult) Error!TraceResult {
    const st: TraceStatus = if (raw.cancelled) .cancelled else switch (raw.status) {
        .ok => .ok,
        .diverged => .diverged,
        .coverage_failed => .coverage_failed,
        .parse_error => .parse_error,
        .spec_error => .spec_error,
        .runtime_error => .runtime_error,
    };
    const code: u8 = if (st == .cancelled) 24 else raw.exit_code;
    assert((code == 0) == (st == .ok));
    assert(raw.states_matched <= raw.lines_processed or raw.lines_processed == 0);
    var out: TraceResult = .{
        .gpa = gpa,
        .status = st,
        .exit_code = code,
        .lines_processed = raw.lines_processed,
        .states_matched = raw.states_matched,
        .hidden_steps_used = raw.hidden_steps_used,
        .stutter_count = raw.stutter_count,
        .diverged_line = raw.diverged_line,
    };
    errdefer out.deinit();
    if (raw.message) |s| out.message = try gpa.dupe(u8, s);
    if (raw.violated_invariant) |s| out.violated_invariant = try gpa.dupe(u8, s);
    if (raw.matched_prefix) |s| out.matched_prefix = try gpa.dupe(u8, s);
    out.diffs = try dupe_diffs(gpa, raw.diffs);
    out.candidate_actions = try dupe_strs(gpa, raw.candidate_actions);
    out.covered_actions = try dupe_strs(gpa, raw.covered_actions);
    out.missing_actions = try dupe_strs(gpa, raw.missing_actions);
    out.covered_fields = try dupe_strs(gpa, raw.covered_fields);
    out.missing_fields = try dupe_strs(gpa, raw.missing_fields);
    return out;
}

fn dupe_diffs(gpa: Allocator, src: []const trace_mod.VarDiff) Error![]VarDiff {
    assert(src.len <= std.math.maxInt(u32));
    if (src.len == 0) return &.{};
    const out = try gpa.alloc(VarDiff, src.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |d| {
            gpa.free(d.variable);
            gpa.free(d.expected);
            gpa.free(d.observed);
        }
        gpa.free(out);
    }
    for (src) |d| {
        const v = try gpa.dupe(u8, d.variable);
        errdefer gpa.free(v);
        const e = try gpa.dupe(u8, d.expected);
        errdefer gpa.free(e);
        const o = try gpa.dupe(u8, d.observed);
        out[filled] = .{ .variable = v, .expected = e, .observed = o };
        filled += 1;
    }
    assert(filled == src.len);
    return out;
}

fn dupe_strs(gpa: Allocator, src: []const []const u8) Error![][]u8 {
    assert(src.len <= std.math.maxInt(u32));
    if (src.len == 0) return &.{};
    const out = try gpa.alloc([]u8, src.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |s| gpa.free(s);
        gpa.free(out);
    }
    for (src) |s| {
        out[filled] = try gpa.dupe(u8, s);
        filled += 1;
    }
    assert(filled == src.len);
    return out;
}

fn free_owned_strs(gpa: Allocator, list: [][]u8) void {
    assert(list.len <= std.math.maxInt(u32));
    for (list) |s| gpa.free(s);
    if (list.len > 0) gpa.free(list);
    assert(list.len <= std.math.maxInt(u32));
}

// ==================================================================== Tests

const testing = std.testing;

test "api: virtual workspace prepare, repeated trace reuse, and result outlives model" {
    const gpa = testing.allocator;
    const base_mod =
        \\---- MODULE Base ----
        \\EXTENDS Naturals
        \\Cap == 3
        \\====
    ;
    const main_mod =
        \\---- MODULE Main ----
        \\EXTENDS Naturals, Base
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < Cap /\ x' = x + 1
        \\Reset == x = Cap /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x <= Cap
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const ws: Workspace = .{
        .root = .{ .name = "Main", .bytes = main_mod },
        .modules = &.{.{ .name = "Base", .bytes = base_mod }},
        .config = cfg,
    };
    const model = switch (try prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            defer diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    var saved_ok: TraceResult = undefined;
    var saved_div: TraceResult = undefined;
    var saved_chk: CheckResult = undefined;
    {
        defer model.deinit();
        var i: u32 = 0;
        while (i < 16) : (i += 1) {
            var ok = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n", .{});
            try testing.expectEqual(TraceStatus.ok, ok.status);
            try testing.expectEqual(@as(u32, 3), ok.states_matched);
            if (i == 15) saved_ok = ok else ok.deinit();

            var bad = try model.validateTrace("{\"x\":0}\n{\"x\":99}\n", .{});
            try testing.expectEqual(TraceStatus.diverged, bad.status);
            try testing.expectEqual(@as(u32, 2), bad.diverged_line);
            try testing.expect(bad.diffs.len > 0);
            if (i == 15) saved_div = bad else bad.deinit();
        }
        saved_chk = try model.check(.{});
        try testing.expectEqual(CheckStatus.ok, saved_chk.status);
        try testing.expectEqual(@as(u64, 4), saved_chk.distinct);
    }
    // Results must remain valid and leak-free after `model.deinit()`.
    defer saved_ok.deinit();
    defer saved_div.deinit();
    defer saved_chk.deinit();
    try testing.expectEqual(TraceStatus.ok, saved_ok.status);
    try testing.expectEqual(TraceStatus.diverged, saved_div.status);
    try testing.expectEqual(@as(u64, 4), saved_chk.distinct);
}

test "api: max_states, max_bytes, and cancel fail closed as inconclusive" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Counter ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 100 /\ x' = x + 1
        \\Safe == x <= 100
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const ws: Workspace = .{ .root = .{ .name = "Counter", .bytes = tla }, .config = cfg };

    try testing.expectError(
        error.InvalidOption,
        check(gpa, ws, .{ .limits = .{ .max_bytes = 0 } }),
    );
    try testing.expectError(
        error.InvalidOption,
        check(gpa, ws, .{ .limits = .{ .max_states = 0 } }),
    );

    // Enforced max_bytes fails closed with .memory_limit and leaves prepared Model reusable.
    const model = switch (try prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();
    var mem_chk = try model.check(.{ .limits = .{ .max_bytes = 64 } });
    defer mem_chk.deinit();
    try testing.expectEqual(CheckStatus.memory_limit, mem_chk.status);
    try testing.expectEqual(@as(u8, 24), mem_chk.exit_code);

    var mem_tr = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n", .{ .max_bytes = 64 });
    defer mem_tr.deinit();
    try testing.expectEqual(TraceStatus.memory_limit, mem_tr.status);
    try testing.expectEqual(@as(u8, 24), mem_tr.exit_code);

    const mem_sess = try model.startTraceSession(.{ .max_bytes = 32 });
    var mem_step = try mem_sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.memory_limit, mem_step.status);
    try testing.expectEqual(@as(u8, 24), mem_step.exit_code);
    mem_step.deinit();
    mem_sess.deinit();

    // Prepared model stays healthy and reusable after hitting memory_limit.
    var ok_after = try model.check(.{});
    defer ok_after.deinit();
    try testing.expectEqual(CheckStatus.ok, ok_after.status);
    try testing.expectEqual(@as(u64, 101), ok_after.distinct);

    var lim = try model.check(.{ .limits = .{ .max_states = 5 } });
    defer lim.deinit();
    try testing.expectEqual(CheckStatus.state_limit, lim.status);
    try testing.expect(lim.exit_code != 0);

    var ctrl: Control = .{};
    ctrl.cancel();
    var c_res = try model.check(.{ .control = &ctrl });
    defer c_res.deinit();
    try testing.expectEqual(CheckStatus.cancelled, c_res.status);
    try testing.expect(c_res.exit_code != 0);

    var t_res = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n", .{ .control = &ctrl });
    defer t_res.deinit();
    try testing.expectEqual(TraceStatus.cancelled, t_res.status);
    try testing.expect(t_res.exit_code != 0);
}

test "api: failing allocator injection leaves zero leaks and prepared model stays reusable" {
    const base_gpa = testing.allocator;
    const tla =
        \\---- MODULE OomSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Safe == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const ws: Workspace = .{ .root = .{ .name = "OomSpec", .bytes = tla }, .config = cfg };

    // Inject OOM at early allocations during `prepare`.
    var fail_at: usize = 0;
    while (fail_at < 24) : (fail_at += 1) {
        var fa = testing.FailingAllocator.init(base_gpa, .{ .fail_index = fail_at });
        if (prepare(fa.allocator(), ws)) |pr| {
            switch (pr) {
                .ready => |m| m.deinit(),
                .rejected => |d| {
                    var diag = d;
                    diag.deinit();
                },
            }
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }

    // Prepare with a failing allocator whose budget triggers mid-trace, then verify reuse works.
    var fa = testing.FailingAllocator.init(base_gpa, .{ .fail_index = std.math.maxInt(usize) });
    const model = switch (try prepare(fa.allocator(), ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const baseline = fa.alloc_index;
    fa.fail_index = baseline + 3;
    try testing.expectError(
        error.OutOfMemory,
        model.validateTrace("{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n", .{}),
    );
    fa.fail_index = std.math.maxInt(usize);
    var recovered = try model.validateTrace("{\"x\":0}\n{\"x\":1}\n{\"x\":2}\n", .{});
    defer recovered.deinit();
    try testing.expectEqual(TraceStatus.ok, recovered.status);
    try testing.expectEqual(@as(u32, 3), recovered.states_matched);
}

test "api: independent prepared models run concurrently across host threads" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;
    const WorkerCtx = struct {
        ws: Workspace,
        failed: std.atomic.Value(bool) = .init(false),

        fn run(ctx: *@This()) void {
            const gpa = std.heap.smp_allocator;
            const model = switch (prepare(gpa, ctx.ws) catch {
                ctx.failed.store(true, .release);
                return;
            }) {
                .ready => |m| m,
                .rejected => |d| {
                    var diag = d;
                    diag.deinit();
                    ctx.failed.store(true, .release);
                    return;
                },
            };
            defer model.deinit();
            var i: u32 = 0;
            while (i < 40) : (i += 1) {
                var r = model.validateTrace("{\"x\":0}\n{\"x\":1}\n", .{}) catch {
                    ctx.failed.store(true, .release);
                    return;
                };
                defer r.deinit();
                if (r.status != .ok or r.states_matched != 2) {
                    ctx.failed.store(true, .release);
                    return;
                }
            }
        }
    };
    const tla =
        \\---- MODULE ParSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Safe == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    var ctx: WorkerCtx = .{
        .ws = .{ .root = .{ .name = "ParSpec", .bytes = tla }, .config = cfg },
    };
    var threads: [4]std.Thread = undefined;
    for (&threads) |*t| t.* = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctx});
    for (threads) |t| t.join();
    try testing.expect(!ctx.failed.load(.acquire));
}

test "api: TraceSession incremental push, hidden bridge, lease Busy, terminal fail, and reset" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE OnlineSpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Reset == x = 3 /\ x' = 0
        \\Next == Inc \/ Reset
        \\Safe == x <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\n";
    const ws: Workspace = .{ .root = .{ .name = "OnlineSpec", .bytes = tla }, .config = cfg };
    const model = switch (try prepare(gpa, ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const sess = try model.startTraceSession(.{
        .max_hidden_steps = 1,
        .require_all_actions = true,
    });
    // Exclusive lease rejects concurrent calls on parent model.
    try testing.expectError(error.Busy, model.check(.{}));
    try testing.expectError(error.Busy, model.validateTrace("{\"x\":0}\n", .{}));
    try testing.expectError(error.Busy, model.startTraceSession(.{}));

    // Finishing empty session fails closed (never ok).
    var empty_fin = try sess.finish();
    try testing.expectEqual(TraceStatus.parse_error, empty_fin.status);
    empty_fin.deinit();

    // Terminal state rejects subsequent pushes until reset().
    var after_empty = try sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.runtime_error, after_empty.status);
    after_empty.deinit();

    // Reset restores clean state; hidden-step trace exercising Inc only triggers coverage fail.
    try sess.reset();
    var s1 = try sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.ok, s1.status);
    try testing.expectEqual(@as(u32, 1), s1.step);
    try testing.expectEqual(@as(u32, 1), s1.candidates);
    s1.deinit();

    var s2 = try sess.push("{\"x\":2}");
    try testing.expectEqual(TraceStatus.ok, s2.status);
    try testing.expectEqual(@as(u32, 1), s2.hidden_steps_used);
    s2.deinit();

    var cov_fin = try sess.finish();
    try testing.expectEqual(TraceStatus.coverage_failed, cov_fin.status);
    try testing.expect(cov_fin.missing_actions.len == 1);
    cov_fin.deinit();

    // Reset and run full cycle exercising both Inc and Reset, then diverge on next seed.
    try sess.reset();
    for ([_][]const u8{ "{\"x\":0}", "{\"x\":1}", "{\"x\":2}", "{\"x\":3}", "{\"x\":0}" }) |obs| {
        var st = try sess.push(obs);
        try testing.expectEqual(TraceStatus.ok, st.status);
        st.deinit();
    }
    var ok_fin = try sess.finish();
    try testing.expectEqual(TraceStatus.ok, ok_fin.status);
    try testing.expectEqual(@as(u32, 5), ok_fin.states_matched);
    ok_fin.deinit();

    try sess.reset();
    var d1 = try sess.push("{\"x\":0}");
    try testing.expectEqual(TraceStatus.ok, d1.status);
    d1.deinit();
    var d2 = try sess.push("{\"x\":99}");
    try testing.expectEqual(TraceStatus.diverged, d2.status);
    try testing.expect(d2.failure != null and d2.failure.?.diffs.len > 0);
    d2.deinit();
    // Further push stays terminal failed.
    var d3 = try sess.push("{\"x\":1}");
    try testing.expectEqual(TraceStatus.runtime_error, d3.status);
    d3.deinit();

    // Closing session releases lease so parent model works again.
    sess.deinit();
    var chk = try model.check(.{});
    defer chk.deinit();
    try testing.expectEqual(CheckStatus.ok, chk.status);
    try testing.expectEqual(@as(u64, 4), chk.distinct);
}

test "api: TraceSession OOM mid-push forces terminal failed state and recovers on reset" {
    const base_gpa = testing.allocator;
    const tla =
        \\---- MODULE SessOom ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 4 /\ x' = x + 1
        \\Safe == x <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    const ws: Workspace = .{ .root = .{ .name = "SessOom", .bytes = tla }, .config = cfg };

    var fa = testing.FailingAllocator.init(base_gpa, .{ .fail_index = std.math.maxInt(usize) });
    const model = switch (try prepare(fa.allocator(), ws)) {
        .ready => |m| m,
        .rejected => |d| {
            var diag = d;
            diag.deinit();
            return error.TestUnexpectedResult;
        },
    };
    defer model.deinit();

    const sess = try model.startTraceSession(.{});
    defer sess.deinit();

    // Inject OOM across early allocations of a push; session must fail closed, then recover.
    var offset: usize = 0;
    while (offset < 12) : (offset += 1) {
        try sess.reset();
        const base_idx = fa.alloc_index;
        fa.fail_index = base_idx + offset;
        if (sess.push("{\"x\":0}")) |ok_step| {
            var st = ok_step;
            st.deinit();
            fa.fail_index = std.math.maxInt(usize);
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
            fa.fail_index = std.math.maxInt(usize);
            // Session must be in terminal failed state until reset().
            var blocked = try sess.push("{\"x\":1}");
            try testing.expectEqual(TraceStatus.runtime_error, blocked.status);
            blocked.deinit();
        }
    }

    // After resetting, full multi-step trace must succeed with zero leaks.
    try sess.reset();
    for ([_][]const u8{ "{\"x\":0}", "{\"x\":1}", "{\"x\":2}", "{\"x\":3}" }) |obs| {
        var st = try sess.push(obs);
        try testing.expectEqual(TraceStatus.ok, st.status);
        st.deinit();
    }
    var fin = try sess.finish();
    defer fin.deinit();
    try testing.expectEqual(TraceStatus.ok, fin.status);
    try testing.expectEqual(@as(u32, 4), fin.states_matched);
}
