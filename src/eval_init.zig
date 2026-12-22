//! `ModelEnv` construction, teardown, worker cloning and small accessors / error helpers.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ModuleId = ast.ModuleId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const at_name: StrId = et.at_name;
const Action = et.Action;
const Cell = et.Cell;
const Scope = et.Scope;
const LazyFn = et.LazyFn;
const ModelEnv = ev_core.ModelEnv;

/// Optional setup inputs shared by every `init_in_place_*` entry point.
const InitOpts = struct {
    err_out: ?*std.ArrayList(u8) = null,
    io: ?std.Io = null,
    rng_init: ?u64 = null,
    symbolic_setup: bool = false,
};

pub fn init_in_place(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
) SetupError!void {
    assert(root_module < store.modules.items.len);
    assert(!strings.read_only);
    return init_in_place_full(target, gpa, strings, store, root_module, cfg, .{});
}

/// `init_in_place`, and when setup fails, TLC's error text is appended to `err_out` (the
/// evaluator and its own copy are freed).
pub fn init_in_place_diag(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
    err_out: ?*std.ArrayList(u8),
) SetupError!void {
    assert(root_module < store.modules.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const opts: InitOpts = .{ .err_out = err_out };
    return init_in_place_full(target, gpa, strings, store, root_module, cfg, opts);
}

/// As `init_in_place_diag`, with file/process access for the IO operators (IOUtils, CSV,
/// Json, SVG), which constant definitions and assumptions may already call during setup.
pub fn init_in_place_io(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
    err_out: ?*std.ArrayList(u8),
    io: ?std.Io,
) SetupError!void {
    assert(root_module < store.modules.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const opts: InitOpts = .{ .err_out = err_out, .io = io };
    return init_in_place_full(target, gpa, strings, store, root_module, cfg, opts);
}

/// As `init_in_place_io`, also initializing `ctx.rng` before `setup()` so constant-level
/// expressions evaluated during action splitting (e.g. `RandomElement`) observe `-seed`.
pub fn init_in_place_symbolic(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
    err_out: ?*std.ArrayList(u8),
    io: ?std.Io,
    rng_init: ?u64,
) SetupError!void {
    assert(root_module < store.modules.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const opts: InitOpts = .{
        .err_out = err_out,
        .io = io,
        .rng_init = rng_init,
        .symbolic_setup = true,
    };
    return init_in_place_full(target, gpa, strings, store, root_module, cfg, opts);
}

pub fn init_in_place_seeded(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
    err_out: ?*std.ArrayList(u8),
    io: ?std.Io,
    rng_init: ?u64,
) SetupError!void {
    assert(root_module < store.modules.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const opts: InitOpts = .{ .err_out = err_out, .io = io, .rng_init = rng_init };
    return init_in_place_full(target, gpa, strings, store, root_module, cfg, opts);
}

fn init_in_place_full(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
    opts: InitOpts,
) SetupError!void {
    assert(root_module < store.modules.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    target.* = blank(gpa, strings, store, root_module, cfg);
    target.symbolic_setup = opts.symbolic_setup;
    try target.pool.init_in_place(gpa, strings);
    target.ctx = stdlib.Ctx.init(gpa, &target.pool);
    target.ctx.io = opts.io;
    if (opts.rng_init) |r| {
        assert(r != 0);
        target.ctx.rng = r;
    }
    target.setup() catch |err| {
        defer target.deinit();
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (opts.err_out) |out| try out.appendSlice(gpa, target.pool.error_text());
        return err;
    };
    assert(target.frozen);
}

fn blank(
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    root_module: ModuleId,
    cfg: *const ast.CfgSpec,
) ModelEnv {
    assert(root_module < store.modules.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    return .{
        .gpa = gpa,
        .strings = strings,
        .store = store,
        .cfg = cfg,
        .root_module = root_module,
        .pool = undefined,
        .ctx = undefined,
    };
}

pub fn deinit(self: *ModelEnv) void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.scopes.items.len >= self.scopes_frozen);
    const gpa = self.gpa;
    for (self.mod_syms.items) |*t| t.deinit(gpa);
    for (self.hos.items) |*h| h.deinit(gpa);
    for (self.cursors.items) |*c| c.deinit(gpa);
    for (self.cdot_bufs.items) |*cb| cb.deinit(gpa);
    mem_util.deinit_fields(self, gpa);
    inline for (.{
        &self.scope_tmp, &self.lazy_index, &self.memo, &self.scratch_op_memo,
    }) |map| map.deinit(gpa);
    if (self.op_memo.len > 0) gpa.free(self.op_memo);
    self.compiled.deinit(gpa);
    if (self.var_type_hints) |*hints| {
        hints.deinit(gpa);
        self.var_type_hints = null;
    }
    self.ctx.deinit();
    self.pool.deinit();
}

/// Initializes a thread-local worker `ModelEnv` sharing `master`'s immutable tables and
/// permanent `ValueArena` read-only, with private scratch arena, caches, and VM stacks.
pub fn init_worker(
    target: *ModelEnv,
    gpa: std.mem.Allocator,
    master: *const ModelEnv,
) error{OutOfMemory}!void {
    assert(master.frozen);
    assert(!master.is_worker);
    target.* = master.*;
    target.gpa = gpa;
    target.is_worker = true;
    target.scope_tmp = .empty;
    target.cells = .empty;
    target.scopes = .empty;
    target.lazy_fns = .empty;
    target.lazy_state_vals = .empty;
    target.lazy_index = .empty;
    target.memo = .empty;
    target.perm_op_memo = .empty;
    target.scratch_op_memo = .empty;
    target.eval_marks = .empty;
    target.op_memo_stats = .empty;
    target.frames = .empty;
    target.vstack = .empty;
    target.aux = .empty;
    target.drivers = .empty;
    target.goals = .empty;
    target.cps = .empty;
    target.trail = .empty;
    target.enabled_binds = .empty;
    target.state_mem = .empty;
    target.hos = .empty;
    target.cursors = .empty;
    target.cdot_bufs = .empty;
    target.cdot_extra_generated = 0;
    target.scratch_list = .empty;
    target.node_cache = .empty;
    target.def_strict_mask = .empty;
    target.op_memo = &.{};
    target.op_memo_pending = .empty;
    target.op_memo_promotes = 0;
    target.op_memo_probes = 0;
    try target.pool.init_worker(gpa, &master.pool);
    errdefer target.pool.deinit_worker();
    target.ctx = stdlib.Ctx.init(gpa, &target.pool);
    target.ctx.config = master.ctx.config;
    target.ctx.rng = master.ctx.rng;
    target.ctx.stats = master.ctx.stats;
    errdefer target.ctx.deinit();
    errdefer target.free_worker_lists();
    try target.cells.appendSlice(gpa, master.cells.items[0..master.cells_frozen]);
    try target.scopes.appendSlice(gpa, master.scopes.items[0..master.scopes_frozen]);
    try target.lazy_fns.appendSlice(gpa, master.lazy_fns.items[0..master.lazy_frozen]);
    try target.lazy_state_vals.appendSlice(
        gpa,
        master.lazy_state_vals.items[0..master.lazy_vals_frozen],
    );
    try target.node_cache.appendSlice(gpa, master.node_cache.items);
    try target.state_mem.resize(gpa, 2 * @as(usize, master.var_count()));
    @memset(target.state_mem.items, none);
    target.cur = 0;
    target.nxt = invalid;
}

pub fn free_worker_lists(self: *ModelEnv) void {
    assert(self.is_worker);
    const gpa = self.gpa;
    for (self.hos.items) |*h| h.deinit(gpa);
    for (self.cursors.items) |*c| c.deinit(gpa);
    self.cursors.deinit(gpa);
    for (self.cdot_bufs.items) |*cb| cb.deinit(gpa);
    self.cdot_bufs.deinit(gpa);
    inline for (.{
        &self.cells,      &self.scopes,        &self.lazy_fns,      &self.lazy_state_vals,
        &self.frames,     &self.vstack,        &self.aux,           &self.drivers,
        &self.goals,      &self.cps,           &self.trail,         &self.state_mem,
        &self.hos,        &self.scratch_list,  &self.enabled_binds, &self.node_cache,
        &self.eval_marks, &self.op_memo_stats,
    }) |list| list.deinit(gpa);
    inline for (.{
        &self.scope_tmp, &self.lazy_index, &self.memo, &self.scratch_op_memo,
    }) |map| map.deinit(gpa);
}

pub fn deinit_worker(self: *ModelEnv) void {
    assert(self.is_worker);
    assert(self.frozen);
    self.free_worker_lists();
    self.ctx.deinit();
    self.pool.deinit_worker();
}

/// Synchronizes a worker clone with `master`'s frozen tables and current frontier arena.
pub fn sync_worker(
    self: *ModelEnv,
    master: *const ModelEnv,
    curr: ?*const value.Arena,
) error{OutOfMemory}!void {
    assert(self.is_worker);
    assert(master.frozen);
    assert(!master.is_worker);
    self.def_cache = master.def_cache;
    self.scope_cache = master.scope_cache;
    self.compiled = master.compiled;
    self.ctx.stats = master.ctx.stats;
    try self.sync_frozen_slice(
        Cell,
        &self.cells,
        &self.cells_frozen,
        master.cells.items,
        master.cells_frozen,
    );
    try self.sync_frozen_slice(
        Scope,
        &self.scopes,
        &self.scopes_frozen,
        master.scopes.items,
        master.scopes_frozen,
    );
    try self.sync_frozen_slice(
        LazyFn,
        &self.lazy_fns,
        &self.lazy_frozen,
        master.lazy_fns.items,
        master.lazy_frozen,
    );
    try self.sync_frozen_slice(
        ValueId,
        &self.lazy_state_vals,
        &self.lazy_vals_frozen,
        master.lazy_state_vals.items,
        master.lazy_vals_frozen,
    );
    try self.pool.sync_worker(&master.pool, curr);
}

pub inline fn sync_frozen_slice(
    self: *ModelEnv,
    T: type,
    dst: *std.ArrayList(T),
    dst_frozen: *u32,
    src: []const T,
    src_frozen: u32,
) error{OutOfMemory}!void {
    assert(src_frozen <= src.len);
    assert(dst_frozen.* <= src_frozen);
    if (src_frozen <= dst_frozen.*) return;
    dst.clearRetainingCapacity();
    try dst.appendSlice(self.gpa, src[0..src_frozen]);
    dst_frozen.* = src_frozen;
}

// ================================================================ small helpers

pub fn error_text(self: *const ModelEnv) []const u8 {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.pool.err_msg.items.len <= std.math.maxInt(u32));
    return self.pool.error_text();
}

pub fn ce_clear(self: *ModelEnv) void {
    assert(self.ce_acts.items.len <= std.math.maxInt(u32));
    assert(self.vars.items.len <= std.math.maxInt(u32));
    self.ce_rows.clearRetainingCapacity();
    self.ce_acts.clearRetainingCapacity();
}

pub fn ce_push(self: *ModelEnv, act: i32, row: []const ValueId) error{OutOfMemory}!void {
    assert(row.len == self.var_count());
    assert(self.frozen);
    if (!self.ce_capture) return;
    try self.ce_acts.append(self.gpa, act);
    try self.ce_rows.ensureUnusedCapacity(self.gpa, row.len);
    for (row) |v| {
        const pv = self.pool.promote(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => v,
        };
        self.ce_rows.appendAssumeCapacity(pv);
    }
}

pub fn loaded_trace_matches(
    self: *ModelEnv,
    level: u32,
    row: []const ValueId,
) value.Error!bool {
    assert(level >= 1);
    assert(row.len == self.var_count());
    if (self.loaded_trace_len == 0) return true;
    if (level > self.loaded_trace_len) return false;
    const n = self.var_count();
    const off = @as(usize, level - 1) * n;
    const expected = self.loaded_trace_rows.items[off .. off + n];
    for (row, expected) |actual, exp| {
        if (!try self.pool.value_eq(actual, exp)) return false;
    }
    return true;
}

pub fn var_count(self: *const ModelEnv) u32 {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.vars.items.len <= std.math.maxInt(u16));
    return @intCast(self.vars.items.len);
}

pub fn name_text(self: *const ModelEnv, s: StrId) []const u8 {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(s != invalid);
    if (s == at_name) return "@";
    return self.strings.get(s);
}

pub fn action_params(self: *const ModelEnv, a: Action) []const u8 {
    assert(a.params_start + a.params_len <= self.texts.items.len);
    assert(a.node != invalid);
    return self.texts.items[a.params_start .. a.params_start + a.params_len];
}

pub fn node(self: *const ModelEnv, id: NodeId) ast.Expr {
    assert(id != invalid);
    assert(id < self.store.nodes.items.len);
    return self.store.node(id);
}

pub fn node_ids(self: *const ModelEnv, r: RangeSlice) []const NodeId {
    assert(@as(u64, r.start) + r.len <= std.math.maxInt(u32));
    assert(r.start <= self.store.node_ids.items.len);
    return AstStore.get_slice(NodeId, &self.store.node_ids, r);
}

pub fn str_ids(self: *const ModelEnv, r: RangeSlice) []const StrId {
    assert(@as(u64, r.start) + r.len <= std.math.maxInt(u32));
    assert(r.start <= self.store.str_ids.items.len);
    return AstStore.get_slice(StrId, &self.store.str_ids, r);
}

pub fn def_of(self: *const ModelEnv, d: DefId) ast.DefNode {
    assert(d != invalid);
    assert(d < self.store.defs.items.len);
    return self.store.defs.items[d];
}

pub fn def_params(self: *const ModelEnv, d: DefId) []const ast.Param {
    assert(d < self.store.defs.items.len);
    const def = self.def_of(d);
    assert(def.params.start <= self.store.params.items.len);
    return AstStore.get_slice(ast.Param, &self.store.params, def.params);
}

pub fn bound_at(self: *const ModelEnv, idx: u32) ast.Bound {
    assert(idx < self.store.bounds.items.len);
    assert(idx != invalid);
    return self.store.bounds.items[idx];
}

pub fn fail(self: *ModelEnv, comptime fmt: []const u8, args: anytype) Error {
    assert(fmt.len > 0);
    assert(self.pool.consistent());
    return self.pool.fail(fmt, args);
}

pub fn config_fail(self: *ModelEnv, comptime fmt: []const u8, args: anytype) SetupError {
    assert(fmt.len <= std.math.maxInt(u32));
    assert(fmt.len > 0);
    const e = self.pool.fail(fmt, args);
    if (e == error.OutOfMemory) return error.OutOfMemory;
    return error.ConfigFailed;
}

pub fn undefined_ident(self: *ModelEnv, name: StrId) Error {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(name != invalid);
    return self.fail(
        "In evaluation, the identifier {s} is either undefined or not an operator.",
        .{self.name_text(name)},
    );
}

pub fn not_bool(self: *ModelEnv, what: []const u8, v: ValueId) Error {
    assert(what.len <= std.math.maxInt(u32));
    assert(v != none);
    self.pool.msg_reset();
    try self.pool.msg_print(
        "A non-boolean expression ({s}) was evaluated where a boolean was expected:\n",
        .{what},
    );
    try self.pool.msg_val(v);
    return error.EvalFailed;
}

pub fn want_bool(self: *ModelEnv, v: ValueId, what: []const u8) Error!bool {
    assert(what.len <= std.math.maxInt(u32));
    assert(v != none);
    if (self.pool.tag(v) != .bool_v) return self.not_bool(what, v);
    return self.pool.bool_of(v);
}

pub fn mod_name(self: *const ModelEnv, m: ModuleId) []const u8 {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(m < self.store.modules.items.len);
    const n = self.store.modules.items[m].name;
    return if (n == invalid) "?" else self.strings.get(n);
}
