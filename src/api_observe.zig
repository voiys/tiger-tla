//! Public observability sufficiency (`observe`) helpers for `libtiger_tla` (`api.zig`).
//!
//! Pure memory-buffer implementation (zero host I/O, zero recursion, WASM-safe).

const std = @import("std");
const assert = std.debug.assert;
const api_meta = @import("api_meta.zig");
const trace_observe = @import("trace_observe.zig");

const Allocator = std.mem.Allocator;
const dupe_strs = api_meta.dupe_strs;
const free_owned_strs = api_meta.free_owned_strs;

pub const ObserveStatus = enum(u8) {
    sufficient,
    ambiguous_fixable,
    ambiguous_unfixable,
    legal_trace_rejected,
    parse_error,
    spec_error,
    config_error,
    runtime_error,
    memory_limit,

    pub fn label(self: ObserveStatus) []const u8 {
        const s = @tagName(self);
        assert(s.len > 0);
        assert(s.len <= 24);
        return s;
    }
};

pub const ObserveOptions = struct {
    base_schema: []const []const u8 = &.{},
    loggable_fields: ?[]const []const u8 = null,
    on_change: ?[]const u8 = null,
    max_add: u32 = 3,
    keep_actions: bool = false,
    max_hidden_steps: u32 = 0,
    state_limit: u32 = 100_000,
    hidden_state_limit: u32 = 100_000,
    check_invariants: bool = true,
    check_constraints: bool = true,
    max_bytes: ?u64 = null,
};

pub const MasqueradeWitness = struct {
    bad_index: u32,
    label: []u8,
    lines_processed: u32,
    states_matched: u32,
    hidden_steps_used: u32,
    matched_prefix: ?[]u8 = null,

    pub fn deinit(self: *MasqueradeWitness, gpa: Allocator) void {
        assert(self.label.len > 0);
        assert(self.states_matched <= self.lines_processed or self.lines_processed == 0);
        gpa.free(self.label);
        if (self.matched_prefix) |mp| gpa.free(mp);
        self.* = undefined;
    }
};

pub const ObserveResult = struct {
    gpa: Allocator,
    status: ObserveStatus = .sufficient,
    exit_code: u8 = 0,
    ambiguous: bool = false,
    base_schema: [][]u8 = &.{},
    loggable_fields: [][]u8 = &.{},
    candidate_fields: [][]u8 = &.{},
    masquerading: []MasqueradeWitness = &.{},
    minimal_field_sets: [][][]u8 = &.{},
    recommended_schemas: [][][]u8 = &.{},
    message: ?[]u8 = null,

    pub fn deinit(self: *ObserveResult) void {
        assert((self.exit_code == 0) == (self.status == .sufficient));
        assert(self.minimal_field_sets.len == self.recommended_schemas.len);
        free_owned_strs(self.gpa, self.base_schema);
        free_owned_strs(self.gpa, self.loggable_fields);
        free_owned_strs(self.gpa, self.candidate_fields);
        for (self.masquerading) |*w| w.deinit(self.gpa);
        if (self.masquerading.len > 0) self.gpa.free(self.masquerading);
        free_owned_matrix(self.gpa, self.minimal_field_sets);
        free_owned_matrix(self.gpa, self.recommended_schemas);
        if (self.message) |m| self.gpa.free(m);
        self.* = undefined;
    }
};

fn free_owned_matrix(gpa: Allocator, mat: [][][]u8) void {
    assert(mat.len <= 4096);
    assert(mat.len == 0 or mat[0].len <= 1024);
    for (mat) |row| free_owned_strs(gpa, row);
    if (mat.len > 0) gpa.free(mat);
}

fn dupe_matrix(gpa: Allocator, src: []const []const []const u8) error{OutOfMemory}![][][]u8 {
    assert(src.len <= 4096);
    if (src.len == 0) return &.{};
    const out = try gpa.alloc([][]u8, src.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |row| free_owned_strs(gpa, row);
        gpa.free(out);
    }
    for (src) |row| {
        out[filled] = try dupe_strs(gpa, row);
        filled += 1;
    }
    assert(filled == src.len);
    return out;
}

fn dupe_witnesses(
    gpa: Allocator,
    src: []const trace_observe.MasqueradeWitness,
) error{OutOfMemory}![]MasqueradeWitness {
    assert(src.len <= 1024);
    if (src.len == 0) return &.{};
    const out = try gpa.alloc(MasqueradeWitness, src.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |*w| w.deinit(gpa);
        gpa.free(out);
    }
    for (src) |w| {
        const lbl = try gpa.dupe(u8, w.label);
        errdefer gpa.free(lbl);
        const mp: ?[]u8 = if (w.matched_prefix) |m| try gpa.dupe(u8, m) else null;
        out[filled] = .{
            .bad_index = w.bad_index,
            .label = lbl,
            .lines_processed = w.lines_processed,
            .states_matched = w.states_matched,
            .hidden_steps_used = w.hidden_steps_used,
            .matched_prefix = mp,
        };
        filled += 1;
    }
    assert(filled == src.len);
    return out;
}

pub fn validate_options(opts: ObserveOptions) error{InvalidOption}!void {
    if (opts.max_bytes == 0) return error.InvalidOption;
    if (opts.state_limit == 0 or opts.hidden_state_limit == 0) return error.InvalidOption;
    if (opts.max_hidden_steps > 1024) return error.InvalidOption;
    if (opts.max_add > trace_observe.max_add_cap) return error.InvalidOption;
    if (opts.on_change) |oc| {
        if (oc.len == 0) return error.InvalidOption;
    }
    assert(opts.state_limit >= 1);
    assert(opts.max_add <= trace_observe.max_add_cap);
}

pub fn memory_limit_result(gpa: Allocator) error{OutOfMemory}!ObserveResult {
    const msg = try gpa.dupe(u8, "Observe analysis stopped: max_bytes memory limit reached.");
    assert(msg.len > 0);
    assert(ObserveStatus.memory_limit != .sufficient);
    return .{
        .gpa = gpa,
        .status = .memory_limit,
        .exit_code = 24,
        .message = msg,
    };
}

pub fn error_result(
    gpa: Allocator,
    status: ObserveStatus,
    exit_code: u8,
    message: []const u8,
) error{OutOfMemory}!ObserveResult {
    assert(status != .sufficient);
    assert(exit_code != 0);
    return .{
        .gpa = gpa,
        .status = status,
        .exit_code = exit_code,
        .message = try gpa.dupe(u8, message),
    };
}

fn adopt_result(
    gpa: Allocator,
    raw: *const trace_observe.ObserveResult,
) error{OutOfMemory}!ObserveResult {
    const st: ObserveStatus = switch (raw.status) {
        .sufficient => .sufficient,
        .ambiguous_fixable => .ambiguous_fixable,
        .ambiguous_unfixable => .ambiguous_unfixable,
        .legal_trace_rejected => .legal_trace_rejected,
        .parse_error => .parse_error,
        .spec_error => .spec_error,
        .config_error => .config_error,
        .runtime_error => .runtime_error,
    };
    assert((raw.exit_code == 0) == (st == .sufficient));
    assert(raw.minimal_field_sets.len == raw.recommended_schemas.len);
    var out: ObserveResult = .{
        .gpa = gpa,
        .status = st,
        .exit_code = raw.exit_code,
        .ambiguous = raw.ambiguous,
    };
    errdefer out.deinit();
    out.base_schema = try dupe_strs(gpa, raw.base_schema);
    out.loggable_fields = try dupe_strs(gpa, raw.loggable_fields);
    out.candidate_fields = try dupe_strs(gpa, raw.candidate_fields);
    out.masquerading = try dupe_witnesses(gpa, raw.masquerading);
    out.minimal_field_sets = try dupe_matrix(gpa, raw.minimal_field_sets);
    out.recommended_schemas = try dupe_matrix(gpa, raw.recommended_schemas);
    if (raw.message) |m| out.message = try gpa.dupe(u8, m);
    return out;
}

const PreparedTraces = struct {
    owned: std.ArrayList([]u8) = .empty,
    bad_views: std.ArrayList([]const u8) = .empty,
    bad_labels: std.ArrayList([]const u8) = .empty,
    legal_views: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *PreparedTraces, gpa: Allocator) void {
        assert(self.bad_views.items.len == self.bad_labels.items.len);
        assert(self.owned.items.len <= 4096);
        for (self.owned.items) |b| gpa.free(b);
        self.owned.deinit(gpa);
        self.bad_views.deinit(gpa);
        self.bad_labels.deinit(gpa);
        self.legal_views.deinit(gpa);
    }
};

fn prepare_trace_views(
    gpa: Allocator,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    legal_traces: []const []const u8,
    on_change: ?[]const u8,
    out: *PreparedTraces,
) error{ OutOfMemory, ParseFailed }!void {
    assert(bad_labels.len == 0 or bad_labels.len == bad_traces.len);
    assert(out.owned.items.len == 0);
    for (bad_traces, 0..) |bt, i| {
        const view: []const u8 = if (on_change) |fld| blk: {
            const filt = trace_observe.filter_ndjson_on_change(gpa, bt, fld) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else error.ParseFailed;
            };
            try out.owned.append(gpa, filt);
            break :blk filt;
        } else bt;
        try out.bad_views.append(gpa, view);
        if (bad_labels.len > 0 and bad_labels[i].len > 0) {
            try out.bad_labels.append(gpa, bad_labels[i]);
        } else {
            const lbl = try std.fmt.allocPrint(gpa, "bad#{d}", .{i});
            try out.owned.append(gpa, lbl);
            try out.bad_labels.append(gpa, lbl);
        }
    }
    for (legal_traces) |lt| {
        const view: []const u8 = if (on_change) |fld| blk: {
            const filt = trace_observe.filter_ndjson_on_change(gpa, lt, fld) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else error.ParseFailed;
            };
            try out.owned.append(gpa, filt);
            break :blk filt;
        } else lt;
        try out.legal_views.append(gpa, view);
    }
}

pub fn run_prepared(
    gpa: Allocator,
    work_gpa: Allocator,
    prepared: anytype,
    bad_traces: []const []const u8,
    bad_labels: []const []const u8,
    legal_traces: []const []const u8,
    opts: ObserveOptions,
) error{ OutOfMemory, InvalidOption }!ObserveResult {
    try validate_options(opts);
    if (bad_labels.len != 0 and bad_labels.len != bad_traces.len) return error.InvalidOption;
    if (bad_traces.len > 256 or legal_traces.len > 256) return error.InvalidOption;
    assert(prepared.model.env_ready);
    assert(prepared.model.env.frozen);

    var pt: PreparedTraces = .{};
    defer pt.deinit(work_gpa);
    prepare_trace_views(
        work_gpa,
        bad_traces,
        bad_labels,
        legal_traces,
        opts.on_change,
        &pt,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ParseFailed => return try error_result(
            gpa,
            .parse_error,
            trace_observe.exit_parse_error,
            "Invalid NDJSON while applying on_change sampling.",
        ),
    };
    const raw_opts: trace_observe.ObserveOptions = .{
        .base_schema = opts.base_schema,
        .loggable_fields = opts.loggable_fields,
        .max_add = opts.max_add,
        .keep_actions = opts.keep_actions,
        .trace_opts = .{
            .max_hidden_steps = opts.max_hidden_steps,
            .state_limit = opts.state_limit,
            .hidden_state_limit = opts.hidden_state_limit,
            .check_invariants = opts.check_invariants,
            .check_constraints = opts.check_constraints,
        },
    };
    var raw = try prepared.observe_prepared(
        work_gpa,
        pt.bad_views.items,
        pt.bad_labels.items,
        pt.legal_views.items,
        raw_opts,
    );
    defer raw.deinit(work_gpa);
    return try adopt_result(gpa, &raw);
}
