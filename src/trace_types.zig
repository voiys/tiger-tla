//! Public trace-validator types, exit codes, and shared result helpers.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const StrId = intern.StrId;

pub const Error = error{OutOfMemory};

pub const exit_ok: u8 = 0;
pub const exit_invariant: u8 = types.CheckStatus.invariant.exit_code();
pub const exit_diverged: u8 = 20;
pub const exit_parse_error: u8 = 21;
pub const exit_coverage_failed: u8 = 23;
pub const exit_spec_error: u8 = types.CheckStatus.parse_error.exit_code();
pub const exit_cfg_error: u8 = types.CheckStatus.config_error.exit_code();
pub const exit_runtime_error: u8 = types.CheckStatus.runtime_error.exit_code();

pub const act_init: i32 = -1;
pub const act_stutter: i32 = -2;
pub const none_u32: u32 = std.math.maxInt(u32);

comptime {
    assert(exit_ok == 0);
    assert(exit_invariant == 12);
    assert(exit_diverged == 20);
    assert(exit_parse_error == 21);
    assert(exit_coverage_failed == 23);
    assert(exit_spec_error == 150);
    assert(exit_cfg_error == 151);
    assert(exit_runtime_error == 255);
}

pub const TraceOptions = struct {
    max_hidden_steps: u32 = 0,
    require_all_actions: bool = false,
    require_all_fields: bool = false,
    max_stutters: ?u32 = null,
    check_invariants: bool = true,
    json_output: bool = false,
    diff_trace: bool = true,
    state_limit: u32 = 100_000,
    hidden_state_limit: u32 = 100_000,
    check_constraints: bool = true,
    cancel_flag: ?*const std.atomic.Value(bool) = null,
};

pub const TraceStatus = enum(u8) {
    ok,
    diverged,
    coverage_failed,
    parse_error,
    spec_error,
    runtime_error,

    pub fn exit_code(self: TraceStatus) u8 {
        const code: u8 = switch (self) {
            .ok => exit_ok,
            .diverged => exit_diverged,
            .coverage_failed => exit_coverage_failed,
            .parse_error => exit_parse_error,
            .spec_error => exit_spec_error,
            .runtime_error => exit_runtime_error,
        };
        assert((code == 0) == (self == .ok));
        assert(code == 0 or code >= 12);
        return code;
    }

    pub fn label(self: TraceStatus) []const u8 {
        const name: []const u8 = switch (self) {
            .ok => "ok",
            .diverged => "diverged",
            .coverage_failed => "coverage_failed",
            .parse_error => "parse_error",
            .spec_error => "spec_error",
            .runtime_error => "runtime_error",
        };
        assert(name.len > 0);
        assert(name.len <= 20);
        return name;
    }
};

pub const VarDiff = struct {
    variable: []const u8,
    expected: []const u8,
    observed: []const u8,
};

pub const TraceResult = struct {
    status: TraceStatus = .ok,
    exit_code: u8 = 0,
    lines_processed: u32 = 0,
    states_matched: u32 = 0,
    hidden_steps_used: u32 = 0,
    stutter_count: u32 = 0,
    diverged_line: u32 = 0,
    message: ?[]const u8 = null,
    violated_invariant: ?[]const u8 = null,
    matched_prefix: ?[]const u8 = null,
    diffs: []VarDiff = &.{},
    candidate_actions: [][]const u8 = &.{},
    covered_actions: [][]const u8 = &.{},
    missing_actions: [][]const u8 = &.{},
    covered_fields: [][]const u8 = &.{},
    missing_fields: [][]const u8 = &.{},
    cancelled: bool = false,

    pub fn deinit(self: *TraceResult, gpa: Allocator) void {
        assert(self.states_matched <= self.lines_processed or self.lines_processed == 0);
        assert((self.exit_code == 0) == (self.status == .ok));
        if (self.message) |s| gpa.free(s);
        if (self.violated_invariant) |s| gpa.free(s);
        if (self.matched_prefix) |s| gpa.free(s);
        for (self.diffs) |d| {
            gpa.free(d.variable);
            gpa.free(d.expected);
            gpa.free(d.observed);
        }
        if (self.diffs.len > 0) gpa.free(self.diffs);
        free_str_slice(gpa, self.candidate_actions);
        free_str_slice(gpa, self.covered_actions);
        free_str_slice(gpa, self.missing_actions);
        free_str_slice(gpa, self.covered_fields);
        free_str_slice(gpa, self.missing_fields);
        self.* = .{};
    }
};

pub fn free_str_slice(gpa: Allocator, list: [][]const u8) void {
    assert(list.len <= std.math.maxInt(u32));
    for (list) |s| gpa.free(s);
    if (list.len > 0) gpa.free(list);
    assert(list.len <= std.math.maxInt(u32));
}

pub fn oom_result(gpa: Allocator) TraceResult {
    comptime assert(exit_runtime_error == 255);
    const msg = gpa.dupe(u8, "Out of memory.") catch |err| switch (err) {
        // Already reporting OOM: a missing message is the boundary's explicit fallback.
        error.OutOfMemory => null,
    };
    assert(msg == null or msg.?.len > 0);
    return .{
        .status = .runtime_error,
        .exit_code = exit_runtime_error,
        .message = msg,
    };
}

pub fn make_error(
    gpa: Allocator,
    status: TraceStatus,
    code: u8,
    line: u32,
    comptime fmt: []const u8,
    args: anytype,
) Error!TraceResult {
    assert(status != .ok);
    assert(code != 0);
    return .{
        .status = status,
        .exit_code = code,
        .diverged_line = line,
        .message = try std.fmt.allocPrint(gpa, fmt, args),
    };
}

pub const Observation = struct {
    line: u32,
    root: u32,
    action: u32,
    args: u32,
    vals: u32,
};

pub const StepNode = struct {
    parent: u32,
    act: i32,
    obs_idx: u32,
    hidden_total: u32,
    stutter_total: u32,
    is_stutter: bool,
    violated_inv: u32,
    violated_line: u32,
};

pub const ParamBinding = struct {
    name: StrId,
    val: ValueId,
};

pub const Slot = struct {
    pos: u32,
    clean: bool,
    hidden: u32,
    stutters: u32,
};

fn less_str(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len <= std.math.maxInt(u32));
    assert(b.len <= std.math.maxInt(u32));
    return std.mem.order(u8, a, b) == .lt;
}

pub fn sort_and_dedup_strings(gpa: Allocator, list: *std.ArrayList([]const u8)) void {
    assert(list.items.len <= std.math.maxInt(u32));
    if (list.items.len <= 1) return;
    std.mem.sort([]const u8, list.items, {}, less_str);
    var write: usize = 1;
    var read: usize = 1;
    while (read < list.items.len) : (read += 1) {
        if (std.mem.eql(u8, list.items[read], list.items[write - 1])) {
            gpa.free(list.items[read]);
        } else {
            list.items[write] = list.items[read];
            write += 1;
        }
    }
    list.shrinkRetainingCapacity(write);
    assert(list.items.len >= 1);
}

pub fn contains_sorted(list: []const []const u8, needle: []const u8) bool {
    assert(list.len <= std.math.maxInt(u32));
    assert(needle.len <= std.math.maxInt(u32));
    for (list) |s| {
        if (std.mem.eql(u8, s, needle)) return true;
    }
    return false;
}

pub fn free_list(gpa: Allocator, list: *std.ArrayList([]const u8)) void {
    assert(list.items.len <= std.math.maxInt(u32));
    for (list.items) |s| gpa.free(s);
    list.deinit(gpa);
    list.* = .empty;
    assert(list.items.len == 0);
}

pub fn free_diffs(gpa: Allocator, list: *std.ArrayList(VarDiff)) void {
    assert(list.items.len <= std.math.maxInt(u32));
    for (list.items) |d| {
        gpa.free(d.variable);
        gpa.free(d.expected);
        gpa.free(d.observed);
    }
    list.deinit(gpa);
    list.* = .empty;
    assert(list.items.len == 0);
}
