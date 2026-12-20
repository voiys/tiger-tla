//! Shared pipeline foundations: result helpers, the heap-owned `Model`, TLC config hooks,
//! and the counterexample state writer used by every pipeline sibling module.
//!
//! Extracted from `pipeline.zig` as a lower-level sibling module (never imports `pipeline.zig`).
//! No function here calls itself.
const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const internal = @import("internal.zig");
const intern = @import("intern.zig");
const live_lower = @import("pipeline_live_lower.zig");
const liveness = @import("liveness.zig");
const simulate = @import("simulate.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const EnabledMap = live_lower.EnabledMap;

/// Native JIT accelerators require executable memory and are gated off in portable/WASM builds.
pub const allow_jit = builtin.target.cpu.arch != .wasm32 and
    builtin.target.os.tag != .freestanding and build_options.enable_jit;

pub const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;

pub const WasmJitCompiled = struct {
    bytes: []const u8,
    n_exports: u32,
};

fn alloc_pred_slots(
    gpa: Allocator,
    slots: []const u32,
    start: usize,
    count: u32,
) OomError![]const rt_types.PredFn {
    assert(start <= slots.len);
    assert(count <= slots.len - start);
    if (count == 0) return &.{};
    const out = try gpa.alloc(rt_types.PredFn, count);
    for (out, 0..) |*dst, i| dst.* = @ptrFromInt(@as(usize, slots[start + i]));
    return out;
}

/// Cached dynamic WebAssembly JIT artifact for a `PreparedModel`.
/// Zero runtime overhead on native builds; populated only via `prepare`.
pub const WasmJitCache = struct {
    prog: ?gpu_ir.GpuProgram = null,
    sym: ?rt_types.JitSym = null,
    wasm_bytes: []u8 = &.{},
    n_exports: u32 = 0,
    n_inv: u32 = 0,
    has_cons: bool = false,
    has_dom: bool = false,
    n_impl: u32 = 0,
    n_impl_init: u32 = 0,
    has_batch: bool = false,
    jp: ?rt_types.JitProg = null,
    attached: bool = false,
    compiled_for_deadlock: bool = false,
    tried: bool = false,
    declined: bool = false,

    pub fn deinit(self: *WasmJitCache, gpa: Allocator) void {
        assert(!self.attached or self.jp != null);
        assert(self.wasm_bytes.len == 0 or self.prog != null);
        if (self.jp) |*jp| {
            jp.deinit(gpa);
            self.jp = null;
        }
        if (self.sym) |*s| {
            s.deinit(gpa);
            self.sym = null;
        }
        if (self.wasm_bytes.len > 0) {
            gpa.free(self.wasm_bytes);
            self.wasm_bytes = &.{};
        }
        if (self.prog) |*p| {
            p.deinit(gpa);
            self.prog = null;
        }
        self.* = .{};
    }

    pub fn compiled_info(self: *const WasmJitCache) ?WasmJitCompiled {
        assert(!self.declined or self.wasm_bytes.len == 0);
        if (self.declined or self.wasm_bytes.len == 0 or self.n_exports == 0) return null;
        assert(self.prog != null);
        return .{ .bytes = self.wasm_bytes, .n_exports = self.n_exports };
    }

    pub fn prepare(
        self: *WasmJitCache,
        gpa: Allocator,
        env: *eval.ModelEnv,
        check_deadlock: bool,
    ) OomError!?WasmJitCompiled {
        assert(env.frozen);
        if (self.tried and self.compiled_for_deadlock == check_deadlock) {
            return self.compiled_info();
        }
        if (self.tried) self.deinit(gpa);
        self.tried = true;
        self.compiled_for_deadlock = check_deadlock;
        if (env.live_props.items.len > 0) {
            self.declined = true;
            return null;
        }
        var lowered = (try aot.lower_for_wasm_jit(gpa, env, check_deadlock)) orelse {
            self.declined = true;
            return null;
        };
        if (lowered.sym == null) {
            if (lowered.prog.symmetry) |sym| {
                lowered.sym = rt_types.JitSym.from_gpu_sym(
                    gpa,
                    lowered.prog.total_bits,
                    sym,
                ) catch |err| {
                    lowered.deinit(gpa);
                    switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.Unsupported => {
                            self.declined = true;
                            return null;
                        },
                    }
                };
            }
        }
        const sym_ptr: ?*const rt_types.JitSym = if (lowered.sym) |*s| s else null;
        const art = (internal.gpu_jit_wasm.compile_to_wasm(gpa, &lowered.prog, sym_ptr) catch |e| {
            lowered.deinit(gpa);
            return e;
        }) orelse {
            lowered.deinit(gpa);
            self.declined = true;
            return null;
        };
        self.prog = lowered.prog;
        self.sym = lowered.sym;
        self.wasm_bytes = art.bytes;
        self.n_exports = art.n_exports;
        self.n_inv = art.n_inv;
        self.has_cons = art.has_cons;
        self.has_dom = art.has_dom;
        self.n_impl = art.n_impl;
        self.n_impl_init = art.n_impl_init;
        self.has_batch = art.has_batch;
        assert(self.n_exports == 1 + self.n_inv + @intFromBool(self.has_cons) +
            @intFromBool(self.has_dom) + self.n_impl + self.n_impl_init +
            @intFromBool(self.has_batch));
        return self.compiled_info();
    }

    pub fn attach(self: *WasmJitCache, gpa: Allocator, slots: []const u32) OomError!bool {
        if (self.declined or self.prog == null or slots.len != self.n_exports or slots.len == 0) {
            return false;
        }
        for (slots) |s| if (s == 0) return false;
        if (self.jp) |*old_jp| {
            assert(self.sym == null);
            self.sym = old_jp.sym;
            old_jp.sym = null;
            old_jp.deinit(gpa);
            self.jp = null;
            self.attached = false;
        }
        const inv_fns = try alloc_pred_slots(gpa, slots, 1, self.n_inv);
        errdefer if (inv_fns.len > 0) gpa.free(inv_fns);
        var idx: usize = 1 + self.n_inv;
        const cons_fn: ?rt_types.PredFn = if (self.has_cons) blk: {
            const p: rt_types.PredFn = @ptrFromInt(@as(usize, slots[idx]));
            idx += 1;
            break :blk p;
        } else null;
        const dom_fn: ?rt_types.PredFn = if (self.has_dom) blk: {
            const p: rt_types.PredFn = @ptrFromInt(@as(usize, slots[idx]));
            idx += 1;
            break :blk p;
        } else null;
        const impl_fns = try alloc_pred_slots(gpa, slots, idx, self.n_impl);
        errdefer if (impl_fns.len > 0) gpa.free(impl_fns);
        idx += self.n_impl;
        const impl_init_fns = try alloc_pred_slots(gpa, slots, idx, self.n_impl_init);
        idx += self.n_impl_init;
        const batch_fn: ?rt_types.BatchFn = if (self.has_batch) blk: {
            const p: rt_types.BatchFn = @ptrFromInt(@as(usize, slots[idx]));
            idx += 1;
            break :blk p;
        } else null;
        assert(idx == slots.len);
        const sym_val = self.sym;
        self.sym = null;
        self.jp = .{
            .prog = &self.prog.?,
            .lanes = gpu_ir.kind_lanes(self.prog.?.word_kind),
            .expand_fn = @ptrFromInt(@as(usize, slots[0])),
            .batch_fn = batch_fn,
            .inv_fns = inv_fns,
            .cons_fn = cons_fn,
            .dom_fn = dom_fn,
            .impl_fns = impl_fns,
            .impl_init_fns = impl_init_fns,
            .sym = sym_val,
            .is_wasm_jit = true,
        };
        self.attached = true;
        return true;
    }
};

/// A check result plus what only the compare tier can report.
pub const Outcome = struct {
    result: types.CheckResult,
    tier_mismatch: bool = false,
};

pub const OomError = error{OutOfMemory};

pub fn elapsed_since(io: std.Io, start: std.Io.Timestamp) u64 {
    const ms = start.durationTo(std.Io.Timestamp.now(io, .awake)).toMilliseconds();
    assert(ms >= 0);
    assert(ms < 1 << 50);
    return @intCast(ms);
}

pub fn out_of_memory(gpa: Allocator) Outcome {
    comptime assert(types.CheckStatus.runtime_error.exit_code() == 255);
    const message = gpa.dupe(u8, "Out of memory.") catch |err| switch (err) {
        // Already reporting OOM: a missing message is the boundary's explicit fallback.
        error.OutOfMemory => null,
    };
    if (message) |m| assert(m.len > 0);
    return .{ .result = .{ .status = .runtime_error, .message = message } };
}

/// A result with `status` and a formatted message (owned by `gpa`).
pub fn failure(
    gpa: Allocator,
    status: types.CheckStatus,
    comptime fmt: []const u8,
    args: anytype,
) OomError!types.CheckResult {
    assert(status != .ok);
    assert(fmt.len > 0);
    return .{ .status = status, .message = try std.fmt.allocPrint(gpa, fmt, args) };
}

/// Replaces the outcome in `r` (keeping its counts) with `status` and a message.
pub fn set_failure(
    gpa: Allocator,
    r: *types.CheckResult,
    status: types.CheckStatus,
    comptime fmt: []const u8,
    args: anytype,
) OomError!void {
    assert(status != .ok);
    assert(fmt.len > 0);
    const message = try std.fmt.allocPrint(gpa, fmt, args);
    if (r.message) |m| gpa.free(m);
    if (r.violated_name) |n| gpa.free(n);
    if (r.trace_text) |t| gpa.free(t);
    r.status = status;
    r.message = message;
    r.violated_name = null;
    r.trace_text = null;
}

/// Owns everything the evaluator points into; lives on the heap so the pointers stay valid.
pub const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,
    root: ast.ModuleId,
    enabled: EnabledMap,
    env_ready: bool,

    pub fn create(gpa: Allocator) OomError!*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        try m.strings.init_in_place(gpa);
        ast.AstStore.init_in_place(&m.store);
        ast.CfgSpec.init_in_place(&m.cfg);
        m.root = invalid;
        m.enabled = .empty;
        m.env_ready = false;
        assert(m.store.nodes.items.len == 0);
        assert(m.cfg.invariants.items.len == 0);
        return m;
    }

    pub fn destroy(m: *Model, gpa: Allocator) void {
        assert(m.store.nodes.items.len == m.store.locs.items.len);
        if (m.env_ready) assert(m.env.store == &m.store);
        if (m.env_ready) m.env.deinit();
        m.enabled.deinit(gpa);
        m.cfg.deinit(gpa);
        m.store.deinit(gpa);
        m.strings.deinit(gpa);
        gpa.destroy(m);
    }
};

pub fn keep_eval_255(text: []const u8) bool {
    assert(text.len < std.math.maxInt(u32));
    const overflow = std.mem.startsWith(u8, text, "Stack overflow");
    return overflow or
        std.mem.startsWith(u8, text, "current state is not a legal state") or
        std.mem.startsWith(u8, text, "TLC can't handle a number this big.");
}

/// What `TLCGet("config")` reports: deadlock checking (off by `CHECK_DEADLOCK FALSE` or the
/// command line), the worker count, and an explicit `-seed`.
pub fn apply_tlc_config_with_time(io: std.Io, env: *eval.ModelEnv, opts: types.CheckOptions) void {
    assert(opts.workers >= 1);
    assert(env.frozen);
    set_tlc_config(env, opts);
    if (comptime builtin.target.os.tag != .freestanding) {
        const secs = std.Io.Timestamp.now(io, .real).toSeconds();
        if (secs > 0) env.ctx.java_time = secs;
    }
}

pub fn set_tlc_config(env: *eval.ModelEnv, opts: types.CheckOptions) void {
    assert(env.frozen);
    assert(opts.workers >= 1);
    env.ctx.config.deadlock = opts.check_deadlock and env.check_deadlock;
    env.ctx.config.workers = opts.workers;
    env.ctx.echo = opts.echo_prints;
    env.ctx.config.fingerprint = @intCast(opts.fp_index);
    if (opts.sim_seed_set) env.ctx.config.seed = @bitCast(opts.sim_seed);
}

/// A configuration with neither INIT nor SPECIFICATION. For a model without variables, NEXT,
/// invariants, action constraints, or properties TLC checks the assumptions and postconditions.
pub fn constant_only(gpa: Allocator, m: *Model) OomError!types.CheckResult {
    assert(m.env_ready);
    assert(m.cfg.spec_name == invalid);
    assert(m.cfg.init_name == invalid);
    const cfg = &m.cfg;
    const trivial = m.env.var_count() == 0 and cfg.next_name == invalid and
        cfg.invariants.items.len == 0 and cfg.properties.items.len == 0 and
        cfg.action_constraints.items.len == 0;
    if (!trivial) return failure(
        gpa,
        .config_error,
        "The configuration file did not specify the initial state predicate.",
        .{},
    );
    if (try assumption_failure(gpa, &m.env)) |r| return r;
    if (try simulate.check_postconditions(gpa, &m.env)) |r| return r;
    assert(m.env.init_preds.items.len == 0);
    return .{ .status = .ok, .generated = 0, .distinct = 0, .depth = 0 };
}

/// The result for the first false (exit 10) or failing ASSUME, or null when all of them hold.
pub fn assumption_failure(gpa: Allocator, env: *eval.ModelEnv) OomError!?types.CheckResult {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    if (env.assumptions_checked) return null;
    return simulate.check_assumptions_failure(gpa, env);
}

/// What the native JIT tier did with a model: a final verdict, or why it declined.
pub const JitStep = union(enum) {
    done: types.CheckResult,
    declined: []const u8,
};

pub fn live_failure(
    gpa: Allocator,
    err: liveness.Error,
    eval_text: []const u8,
    r: *types.CheckResult,
) OomError!void {
    assert(r.status == .ok);
    assert(eval_text.len < std.math.maxInt(u32));
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => {
            try set_failure(gpa, r, .runtime_error, "Evaluating a temporal property " ++
                "failed while checking liveness:\n{s}", .{eval_text});
            if (!keep_eval_255(eval_text)) r.eval_code = types.eval_code_spec;
        },
        error.ActionOutsideFairness => set_failure(
            gpa,
            r,
            .runtime_error,
            "Temporal formulas containing actions must be of forms <>[]A or []<>A.",
            .{},
        ),
        else => set_failure(gpa, r, .runtime_error, "Checking temporal properties failed: {s}.", .{
            @errorName(err),
        }),
    };
}

/// One trace state, formatted as `general_bfs` prints safety traces (ALIAS applied).
pub fn write_state(
    gpa: Allocator,
    env: *eval.ModelEnv,
    out: *std.ArrayList(u8),
    num: usize,
    act: i32,
    r: []const ValueId,
    nxt: ?[]const ValueId,
    prev: ?[]const ValueId,
) eval.Error!void {
    assert(num >= 1);
    assert(r.len == env.var_count());
    if (num == 1) env.ce_clear();
    try env.ce_push(act, r);
    try simulate.write_state_diff(gpa, env, out, num, act, r, nxt, prev);
}
