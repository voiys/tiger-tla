//! Shared BTOR2 lowering, witness and solver budgets (all compile-time checked).
const std = @import("std");
const assert = std.debug.assert;
const btor2_types = @import("btor2_types.zig");

const max_bv_bits = btor2_types.max_bv_bits;

pub const max_lower_steps: u32 = 250_000;
pub const max_lower_frames: u32 = 2048;
pub const max_bool_frames: u32 = 1024;
pub const max_bool_steps: u32 = 1 << 22;
pub const max_call_depth: u32 = 32;
pub const const_eval_budget: u64 = 100_000;
pub const max_witness_frames: u32 = 16_384;
pub const max_solver_output: usize = 32 * 1024 * 1024;
pub const solver_timeout_s: i64 = 120;

comptime {
    assert(max_bv_bits == 256);
    assert(max_call_depth <= 64);
    assert(max_lower_frames >= 256);
    assert(max_bool_frames >= 64);
    assert(max_bool_steps >= max_lower_steps);
}
