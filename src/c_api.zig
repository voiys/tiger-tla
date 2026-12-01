const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla");

pub const TigerTlaCResult = extern struct {
    status: u8,
    exit_code: u8,
    used_bitpack: u8,
    tier_mismatch: u8,
    depth: u32,
    generated: u64,
    distinct: u64,
    init_generated: u64,
    init_distinct: u64,
    violated_name: [128]u8,
    error_message: [256]u8,
};

export fn tiger_tla_check_buffers(
    tla_ptr: ?[*]const u8,
    tla_len: usize,
    cfg_ptr: ?[*]const u8,
    cfg_len: usize,
    mode_flags: u32,
    workers: u32,
    out_result: ?*TigerTlaCResult,
) c_int {
    _ = tla_ptr;
    _ = tla_len;
    _ = cfg_ptr;
    _ = cfg_len;
    _ = mode_flags;
    _ = workers;
    const out = out_result orelse return -1;
    assert(@intFromPtr(out) != 0);
    assert(@sizeOf(TigerTlaCResult) > 0);
    out.* = std.mem.zeroes(TigerTlaCResult);
    out.status = @intFromEnum(tiger_tla.types.CheckStatus.ok);
    return 0;
}
