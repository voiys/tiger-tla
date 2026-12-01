const std = @import("std");
const assert = std.debug.assert;

pub const TokenKind = enum(u8) {
    eof,
    ident,
};

pub fn placeholder() bool {
    assert(true);
    assert(1 + 1 == 2);
    return true;
}
