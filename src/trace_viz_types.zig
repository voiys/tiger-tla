//! Shared limits, options and parsed-trace types for the trace visualizer (`trace_viz.zig`).
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;

pub const max_trace_steps: u32 = 16_384;
pub const max_vars_per_step: u32 = 4096;
pub const max_svg_nodes: usize = 65_536;
pub const max_participants: usize = 64;
pub const max_messages_per_step: usize = 32;
pub const max_line_scan: usize = 1 << 20;

pub const MermaidStyle = enum(u8) {
    state,
    sequence,
};

pub const SvgTheme = enum(u8) {
    dark,
    light,
};

pub const TraceMeta = struct {
    status: types.CheckStatus = .ok,
    violated_name: ?[]const u8 = null,
    loop_to: ?i64 = null,
    title: ?[]const u8 = null,
};

pub const MermaidOptions = struct {
    style: MermaidStyle = .state,
    show_unchanged: bool = false,
    max_value_len: u32 = 96,
};

pub const SvgOptions = struct {
    theme: SvgTheme = .dark,
    max_value_len: u32 = 84,
};

pub const VarEntry = struct {
    name: []u8,
    value: []u8,
    prev_value: ?[]u8 = null,
    changed: bool = false,

    pub fn deinit(self: *VarEntry, gpa: Allocator) void {
        assert(self.name.len > 0);
        assert(self.value.len <= max_line_scan);
        gpa.free(self.name);
        gpa.free(self.value);
        if (self.prev_value) |pv| gpa.free(pv);
    }
};

pub const TraceStep = struct {
    state_num: u32,
    action_raw: []u8,
    action_short: []u8,
    location: ?[]u8 = null,
    vars: std.ArrayList(VarEntry) = .empty,

    pub fn deinit(self: *TraceStep, gpa: Allocator) void {
        assert(self.state_num >= 1);
        assert(self.vars.items.len <= max_vars_per_step);
        gpa.free(self.action_raw);
        gpa.free(self.action_short);
        if (self.location) |loc| gpa.free(loc);
        for (self.vars.items) |*v| v.deinit(gpa);
        self.vars.deinit(gpa);
    }

    pub fn find_var(self: *const TraceStep, name: []const u8) ?*const VarEntry {
        assert(name.len > 0);
        assert(self.vars.items.len <= max_vars_per_step);
        for (self.vars.items) |*v| {
            if (std.mem.eql(u8, v.name, name)) return v;
        }
        return null;
    }

    pub fn changed_count(self: *const TraceStep) u32 {
        assert(self.state_num >= 1);
        assert(self.vars.items.len <= max_vars_per_step);
        var n: u32 = 0;
        for (self.vars.items) |v| {
            if (v.changed) n += 1;
        }
        return n;
    }
};

pub const ParsedTrace = struct {
    steps: std.ArrayList(TraceStep) = .empty,
    /// 1-based state number of the liveness lasso cycle target (`Back to state K`), if any.
    loop_to: ?u32 = null,
    loop_action: ?[]u8 = null,
    stuttering: bool = false,
    status: types.CheckStatus = .ok,
    violated_name: ?[]u8 = null,
    title: ?[]u8 = null,

    pub fn deinit(self: *ParsedTrace, gpa: Allocator) void {
        assert(self.steps.items.len <= max_trace_steps);
        for (self.steps.items) |*st| st.deinit(gpa);
        self.steps.deinit(gpa);
        if (self.loop_action) |a| gpa.free(a);
        if (self.violated_name) |n| gpa.free(n);
        if (self.title) |t| gpa.free(t);
        self.* = .{};
        assert(self.steps.items.len == 0);
    }
};
