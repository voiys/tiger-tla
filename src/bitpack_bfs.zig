const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");

pub fn placeholder(g: *const types.CsrGraph) bool {
    assert(@intFromPtr(g) != 0);
    assert(g.state_count <= std.math.maxInt(u32));
    return true;
}
