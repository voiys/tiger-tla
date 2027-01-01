//! Portable GPU Compute Kernel Emitter for Apple Silicon Metal Shading Language (MSL 3.1)
//! and NVIDIA CUDA C++ / NVRTC.
//!
//! Lowers `gpu_ir.GpuProgram` into a self-contained, syntactically valid GPU BFS step kernel
//! featuring:
//! - Exact bit-packing helpers matching `gpu_ir` word operations bit-for-bit (`w32`..`w512`).
//! - Lock-free open-addressing visited table (`atomic_compare_exchange_weak_explicit` in MSL,
//!   `atomicCAS` in CUDA): exact slots for <=64-bit states, 62-bit fingerprint + device fence +
//!   exact multi-word slot verification for 128/256/512-bit states.
//! - Divergence-free threadgroup/shared-memory frontier staging & generated-count aggregation.
//! - Direct inline emission of bit rules, delta rules, pop-grid rules, fast predicates, and a
//!   zero-recursion constant-table GPU bytecode VM for general actions and invariants.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const plan_usage = @import("gpu_msl_plan_usage.zig");
const types = @import("gpu_msl_types.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const DirectActPlan = types.DirectActPlan;

pub const Target = types.Target;

/// Emits a complete, self-contained MSL 3.1 or CUDA C++ compute kernel for `prog`, using the
/// dense visited bitmap (or single-pass 4B quotient table on Metal) whenever eligible.
pub fn emit_kernel(gpa: Allocator, prog: *const GpuProgram, target: Target) Allocator.Error![]u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    const mode = if (target == .msl)
        gpu_ir.select_visited_mode_msl(prog, false, true, 27)
    else
        gpu_ir.select_visited_mode(prog, false);
    return emit_kernel_mode(gpa, prog, target, mode);
}

/// Emits the kernel with an explicit visited-set representation (`.dense_bitmap` requires
/// `gpu_ir.dense_visited_eligible(prog)`, `.quotient_u32` requires MSL + `w64` eligible).
pub fn emit_kernel_mode(
    gpa: Allocator,
    prog: *const GpuProgram,
    target: Target,
    mode: gpu_ir.VisitedMode,
) Allocator.Error![]u8 {
    return emit_kernel_full(gpa, prog, target, mode, false);
}

/// Emits the parent-recording rerun kernel used strictly after a violation (0% pass overhead).
pub fn emit_kernel_trace_mode(
    gpa: Allocator,
    prog: *const GpuProgram,
    target: Target,
    mode: gpu_ir.VisitedMode,
) Allocator.Error![]u8 {
    assert(target == .msl or target == .cuda);
    return emit_kernel_full(gpa, prog, target, mode, true);
}

fn emit_kernel_full(
    gpa: Allocator,
    prog: *const GpuProgram,
    target: Target,
    mode: gpu_ir.VisitedMode,
    trace_parents: bool,
) Allocator.Error![]u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(mode != .dense_bitmap or gpu_ir.dense_visited_eligible(prog));
    assert(mode != .quotient_u32 or prog.word_kind == .w64);
    var em: Emitter = .{
        .gpa = gpa,
        .prog = prog,
        .target = target,
        .visited_mode = mode,
        .trace_parents = trace_parents,
    };
    errdefer em.deinit();
    em.direct_plans = try gpa.alloc(?DirectActPlan, prog.actions.len);
    @memset(em.direct_plans, null);
    em.inv_plans = try gpa.alloc(?DirectActPlan, prog.invariants.len);
    @memset(em.inv_plans, null);
    em.implied_plans = try gpa.alloc(?DirectActPlan, prog.implied_actions.len);
    @memset(em.implied_plans, null);
    defer em.free_plans();
    em.usage = try plan_usage.compute_prog_usage(gpa, prog, em.direct_plans, .{
        .constraint = &em.constraint_plan,
        .invs = em.inv_plans,
        .implied = em.implied_plans,
    });
    try em.emit_banner();
    try em.emit_preamble();
    try em.emit_word_type_and_ops();
    try em.emit_structs_and_hash_table();
    try em.emit_model_constants();
    try em.emit_vm_helpers();
    try em.emit_invariants_and_constraints();
    try em.emit_delta_helpers();
    try em.emit_candidate_helper();
    try em.emit_vm_action_fn();
    try em.emit_kernel_entry();
    return em.buf.toOwnedSlice(gpa);
}

test {
    _ = @import("gpu_msl_tests_emit.zig");
}
