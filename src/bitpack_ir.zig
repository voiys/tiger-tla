const std = @import("std");
const assert = std.debug.assert;

pub fn placeholder(bits: u32) bool {
    assert(bits <= 512);
    assert(bits != std.math.maxInt(u32));
    return true;
}
