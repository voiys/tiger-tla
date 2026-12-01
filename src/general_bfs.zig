const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");

pub fn placeholder(res: *const types.CheckResult) bool {
    assert(@intFromPtr(res) != 0);
    assert(res.depth <= std.math.maxInt(u32));
    return true;
}
