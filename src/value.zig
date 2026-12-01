const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");

pub const ValueId = u32;

pub fn placeholder(pool: *const intern.StringPool) bool {
    assert(@intFromPtr(pool) != 0);
    assert(pool.count() < intern.invalid_id);
    return true;
}
