const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");

pub fn placeholder(store: *const ast.AstStore) bool {
    assert(@intFromPtr(store) != 0);
    assert(store.modules.items.len <= std.math.maxInt(u32));
    return true;
}
