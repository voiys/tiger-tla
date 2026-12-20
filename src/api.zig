//! Curated, portable public library API for `libtiger_tla`.
//!
//! Designed for embedding TLA+ model checking and repeated trace validation inside host processes
//! (deterministic simulation harnesses, editors, language bindings, and zero-import WASM) with
//! zero ambient filesystem, clock, or signal-handler assumptions.

const std = @import("std");
const assert = std.debug.assert;
const module_loader = @import("module_loader.zig");
const pipeline = @import("pipeline.zig");
const trace_mod = @import("trace.zig");
const types = @import("types.zig");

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

    fn cap_abs(self: *const BudgetAllocator, max_bytes: ?u64) usize {
        if (max_bytes) |cap_u64| {
            assert(cap_u64 >= 1);
            const cap: usize = std.math.cast(usize, cap_u64) orelse std.math.maxInt(usize);
            const base = self.live.load(.acquire);
            return base +| cap;
        }
        return std.math.maxInt(usize);
    }

    fn begin_cap(self: *BudgetAllocator, max_bytes: ?u64) void {
        self.exceeded.store(false, .release);
        self.limit.store(self.cap_abs(max_bytes), .release);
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
        const abs_lim = h.budget.cap_abs(opts.max_bytes);
        sh.* = .{ .gpa = h.gpa, .model = h, .session = sess, .abs_limit = abs_lim };
        h.budget.set_abs_limit(abs_lim);
        assert(h.active.load(.acquire));
        return @ptrCast(sh);
    }

    pub fn prepareWasmJit(self: *Model, check_deadlock: bool) Error!?pipeline.WasmJitCompiled {
        const h = self.impl();
        if (h.active.swap(true, .acq_rel)) return error.Busy;
        defer h.active.store(false, .release);
        return h.prepared.prepare_wasm_jit(h.budget.allocator(), check_deadlock);
    }

    pub fn attachWasmJit(self: *Model, slots: []const u32) Error!bool {
        const h = self.impl();
        if (h.active.swap(true, .acq_rel)) return error.Busy;
        defer h.active.store(false, .release);
        return h.prepared.attach_wasm_jit(h.budget.allocator(), slots);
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

test {
    _ = @import("api_tests.zig");
}
