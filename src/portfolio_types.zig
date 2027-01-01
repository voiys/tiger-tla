//! Portfolio engine vocabulary: winner kinds, options, and outcome (`--portfolio`).
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");

const Allocator = std.mem.Allocator;

pub const max_hunters: u32 = 16;
const default_hunter_depth: u32 = 128;
const default_hunter_traces: u64 = 65_536;
const default_hunter_states: u64 = 4_000_000;

pub const WinnerKind = enum(u8) {
    none,
    bfs,
    hunter_walk,
    hunter_beam,
    ic3,

    pub fn label(self: WinnerKind) []const u8 {
        assert(@backingInt(self) <= @backingInt(WinnerKind.ic3));
        const name: []const u8 = switch (self) {
            .none => "none",
            .bfs => "bfs",
            .hunter_walk => "hunter_walk",
            .hunter_beam => "hunter_beam",
            .ic3 => "ic3",
        };
        assert(name.len > 0);
        return name;
    }
};

pub const PortfolioOptions = struct {
    /// Number of guided hunter threads; 0 selects default (2 when workers >= 2, else 1).
    hunters: u32 = 0,
    check_opts: types.CheckOptions = .{},
    /// Optional IC3/BTOR2 racer alongside BFS + hunters.
    enable_ic3: bool = false,
    ic3_solver: ?[]const u8 = null,
    ic3_path_env: ?[]const u8 = null,
    hunter_max_depth: u32 = default_hunter_depth,
    hunter_max_traces: u64 = default_hunter_traces,
    hunter_max_states: u64 = default_hunter_states,
    seed: u64 = 0x5EED_CAFE_BABE_1234,

    pub fn resolved_hunters(self: PortfolioOptions) u32 {
        assert(self.check_opts.workers >= 1);
        const raw: u32 = if (self.hunters > 0)
            self.hunters
        else if (self.check_opts.workers >= 2)
            2
        else
            1;
        const clamped = @min(raw, max_hunters);
        assert(clamped >= 1);
        assert(clamped <= max_hunters);
        return clamped;
    }
};

pub const PortfolioOutcome = struct {
    result: types.CheckResult,
    winner: WinnerKind = .none,
    winner_hunter_id: u32 = 0,
    hunters_launched: u32 = 0,
    hunter_states: u64 = 0,
    hunter_traces: u64 = 0,

    pub fn deinit(self: *PortfolioOutcome, gpa: Allocator) void {
        assert(@backingInt(self.winner) <= @backingInt(WinnerKind.ic3));
        assert(self.hunters_launched <= max_hunters);
        self.result.deinit(gpa);
        self.* = .{ .result = .{} };
    }
};
