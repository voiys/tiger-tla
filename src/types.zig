const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");

pub const invalid_id: u32 = intern.invalid_id;

pub const CheckStatus = enum(u8) {
    ok,
    invariant,
    deadlock,
    property,
    action_property,
    assumption,
    assertion,
    parse_error,
    config_error,
    runtime_error,

    pub fn exit_code(self: CheckStatus) u8 {
        assert(@intFromEnum(self) <= @intFromEnum(CheckStatus.runtime_error));
        return switch (self) {
            .ok => 0,
            .assumption => 10,
            .deadlock => 11,
            .invariant, .action_property, .assertion => 12,
            .property => 13,
            .parse_error => 150,
            .config_error => 151,
            .runtime_error => 255,
        };
    }

    pub fn label(self: CheckStatus) []const u8 {
        assert(@intFromEnum(self) <= @intFromEnum(CheckStatus.runtime_error));
        return switch (self) {
            .ok => "ok",
            .invariant => "invariant",
            .deadlock => "deadlock",
            .property => "property",
            .action_property => "action_property",
            .assumption => "assumption",
            .assertion => "assertion",
            .parse_error => "parse_error",
            .config_error => "config_error",
            .runtime_error => "runtime_error",
        };
    }
};

pub const TierMode = enum(u8) {
    auto,
    force_general,
    force_bitpack,
    compare_tiers,
};

pub const CheckOptions = struct {
    workers: u32 = 1,
    auto_workers: bool = false,
    check_deadlock: bool = true,
    record_graph: bool = false,
    json_output: bool = false,
    quiet: bool = false,
    tier_mode: TierMode = .auto,
};

pub const OutdegreeStats = struct {
    min: u32 = 0,
    avg: u32 = 0,
    p95: u32 = 0,
    max: u32 = 0,
};

pub const CheckResult = struct {
    status: CheckStatus = .ok,
    violated_name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    trace_text: ?[]const u8 = null,
    generated: u64 = 0,
    distinct: u64 = 0,
    queue: u64 = 0,
    depth: u32 = 0,
    init_generated: u64 = 0,
    init_distinct: u64 = 0,
    loop_to: ?i64 = null,
    outdegree: OutdegreeStats = .{},
    used_bitpack: bool = false,
    elapsed_ms: u64 = 0,

    pub fn deinit(self: *CheckResult, gpa: std.mem.Allocator) void {
        assert(@intFromPtr(self) != 0);
        if (self.violated_name) |s| gpa.free(s);
        if (self.message) |s| gpa.free(s);
        if (self.trace_text) |s| gpa.free(s);
        self.* = .{};
    }
};

/// Flat Compressed Sparse Row state graph shared by BFS backends and CSR liveness.
/// Eliminates N separate per-state edge allocations.
pub const CsrGraph = struct {
    state_count: u32,
    init_indices: []u32,
    offsets: []u32,
    edges: []u32,
    edge_acts: []i32,
    parent: []u32,
    level: []u32,
    in_act: []i32,

    pub fn init_empty() CsrGraph {
        const empty_u32: []u32 = &.{};
        const empty_i32: []i32 = &.{};
        assert(empty_u32.len == 0);
        assert(empty_i32.len == 0);
        return .{
            .state_count = 0,
            .init_indices = empty_u32,
            .offsets = empty_u32,
            .edges = empty_u32,
            .edge_acts = empty_i32,
            .parent = empty_u32,
            .level = empty_u32,
            .in_act = empty_i32,
        };
    }

    pub fn deinit(self: *CsrGraph, gpa: std.mem.Allocator) void {
        assert(@intFromPtr(self) != 0);
        if (self.state_count == 0) {
            assert(self.offsets.len == 0);
            self.* = init_empty();
            return;
        }
        gpa.free(self.init_indices);
        gpa.free(self.offsets);
        gpa.free(self.edges);
        gpa.free(self.edge_acts);
        gpa.free(self.parent);
        gpa.free(self.level);
        gpa.free(self.in_act);
        self.* = init_empty();
    }

    pub fn validate(self: *const CsrGraph) void {
        if (self.state_count == 0) {
            assert(self.offsets.len == 0);
            return;
        }
        assert(self.offsets.len == @as(usize, self.state_count) + 1);
        assert(self.parent.len == self.state_count);
        assert(self.level.len == self.state_count);
        assert(self.in_act.len == self.state_count);
        const edge_count = self.offsets[self.state_count];
        assert(self.edges.len == edge_count);
        assert(self.edge_acts.len == edge_count);
    }
};

test "CheckStatus exit codes match TLC specification" {
    try std.testing.expectEqual(@as(u8, 0), CheckStatus.ok.exit_code());
    try std.testing.expectEqual(@as(u8, 10), CheckStatus.assumption.exit_code());
    try std.testing.expectEqual(@as(u8, 11), CheckStatus.deadlock.exit_code());
    try std.testing.expectEqual(@as(u8, 12), CheckStatus.invariant.exit_code());
    try std.testing.expectEqual(@as(u8, 13), CheckStatus.property.exit_code());
    try std.testing.expectEqual(@as(u8, 150), CheckStatus.parse_error.exit_code());
    try std.testing.expectEqual(@as(u8, 151), CheckStatus.config_error.exit_code());
}
