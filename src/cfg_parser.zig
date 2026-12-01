const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");

pub fn placeholder(cfg: *const ast.CfgSpec) bool {
    assert(@intFromPtr(cfg) != 0);
    assert(cfg.constants.items.len <= std.math.maxInt(u32));
    return true;
}
