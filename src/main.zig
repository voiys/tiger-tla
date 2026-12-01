const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla");

pub fn main(init: std.process.Init.Minimal) !void {
    _ = init;
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    assert(tiger_tla.types.CheckStatus.ok.exit_code() == 0);
    assert(tiger_tla.intern.invalid_id == std.math.maxInt(u32));

    var buf: [128]u8 = undefined;
    var w = std.Io.File.stdout().writer(io, &buf);
    try w.interface.writeAll("tiger-tla initialized\n");
    try w.interface.flush();
}
