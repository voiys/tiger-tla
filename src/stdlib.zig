const std = @import("std");
const assert = std.debug.assert;

pub fn placeholder(x: u32) u32 {
    assert(x < std.math.maxInt(u32));
    assert(x + 1 > x);
    return x + 1;
}
