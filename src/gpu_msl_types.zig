//! Shared types for the MSL/CUDA kernel emitter: target enum, analysis plans,
//! op-record rows, and small formatting helpers.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const WordVal = gpu_ir.WordVal;

pub const Target = enum {
    msl,
    cuda,

    pub fn parse(text: []const u8) ?Target {
        assert(text.len < std.math.maxInt(u32));
        if (std.mem.eql(u8, text, "msl") or std.mem.eql(u8, text, "metal")) return .msl;
        if (std.mem.eql(u8, text, "cuda") or std.mem.eql(u8, text, "cu")) return .cuda;
        assert(!std.mem.eql(u8, text, "msl"));
        assert(!std.mem.eql(u8, text, "cuda"));
        return null;
    }

    pub fn label(self: Target) []const u8 {
        assert(@backingInt(self) <= 1);
        const s = switch (self) {
            .msl => "Metal Shading Language (MSL 3.1)",
            .cuda => "CUDA C++ / NVRTC",
        };
        assert(s.len > 0);
        return s;
    }
};

pub const max_direct_ops: usize = 384;

pub const max_pat_opt: usize = 512;

pub const MaskPat = struct {
    m: WordVal,
    v: WordVal,
};

pub const SwarDisj = struct {
    width: u8,
    lane_lo: [8]u64,
    lane_xor: [8]u64,
    active_lanes: u8,
};

pub const DirectActPlan = struct {
    max_sp: u8 = 0,
    used_locs: u16 = 0,
    uses_at: bool = false,
    uses_loops: bool = false,
    uses_jumps: bool = false,
    labels: [max_direct_ops + 1]bool = @splat(false),
    sp_at: [max_direct_ops + 1]?u8 = @splat(null),
    loop_depth: [max_direct_ops]u8 = @splat(0),
    loop_mode_at: [max_direct_ops]u8 = @splat(0),
    fast_chk: [max_direct_ops]bool = @splat(false),
};

pub const ProgUsage = struct {
    needs_vm_eval: bool = false,
    needs_vm_act: bool = false,
    needs_vm_helpers: bool = false,
    needs_k_ops: bool = false,
    needs_k_values: bool = false,
    needs_k_patterns: bool = false,
    needs_k_seqs: bool = false,
    needs_k_fcns: bool = false,
    vm_act_has_loops: bool = false,
};

pub const DirectLoopEmit = struct {
    pc: usize,
    slot: u4,
    mode: ir.LoopMode,
    base_sp: u8,
    uses_at: bool,
};

pub const NeGuardMatch = struct {
    off: u16,
    w: u8,
    val: u64,
};

pub const LoopAnaInfo = struct {
    end_pc: u32,
    mode: ir.LoopMode,
    entry_sp: u8,
    id: u16,
};

/// One `GpuOpRec` row of the bytecode table; unset fields stay zero.
pub const OpRec = struct {
    tag: []const u8,
    flags: u8 = 0,
    u16_a: u16 = 0,
    u32_a: u32 = 0,
    u32_b: u32 = 0,
    i32_a: i32 = 0,
    imm0: u64 = 0,
    imm1: u64 = 0,
    mask: WordVal = gpu_ir.word_zero,
};

pub fn cmp_str(c: ir.IntCmp) []const u8 {
    assert(@backingInt(c) <= @backingInt(ir.IntCmp.ge));
    const s = switch (c) {
        .eq => "==",
        .ne => "!=",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
    };
    assert(s.len >= 1);
    assert(s.len <= 2);
    return s;
}
