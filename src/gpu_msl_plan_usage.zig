//! Program-usage scan for the MSL/CUDA emitter: decides which VM helpers and
//! constant tables a kernel needs.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;

const plan_direct = @import("gpu_msl_plan_direct.zig");
const plan_pat = @import("gpu_msl_plan_pat.zig");
const types = @import("gpu_msl_types.zig");

const analyze_direct_action = plan_direct.analyze_direct_action;
const fast_pred_needs_patterns = plan_pat.fast_pred_needs_patterns;
const DirectActPlan = types.DirectActPlan;
const ProgUsage = types.ProgUsage;

pub fn scan_ops_usage(prog: *const GpuProgram, ops: []const GpuOp, u: *ProgUsage) void {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(ops.len <= prog.ops.len);
    for (ops) |op| {
        switch (op) {
            .lut_lookup, .int_in_slice, .loop_idx => u.needs_k_values = true,
            .seq_len, .seq_head, .seq_index, .seq_tail, .seq_append, .seq_copy => {
                u.needs_k_seqs = true;
            },
            .fcn_index => |r| {
                u.needs_k_fcns = true;
                if (r.layout < prog.functions.len and prog.functions[r.layout].keys != null) {
                    u.needs_k_values = true;
                }
            },
            .except_update => |l| {
                u.needs_k_fcns = true;
                if (l < prog.functions.len and prog.functions[l].keys != null) {
                    u.needs_k_values = true;
                }
            },
            else => {},
        }
    }
}

pub fn scan_actions_usage(
    gpa: Allocator,
    prog: *const GpuProgram,
    direct_plans: []?DirectActPlan,
    u: *ProgUsage,
) Allocator.Error!bool {
    assert(direct_plans.len == prog.actions.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    var has_direct = false;
    for (prog.actions, 0..) |act, idx| {
        direct_plans[idx] = try analyze_direct_action(gpa, prog, act);
        if (act.pop_grid != null) continue;
        if (direct_plans[idx] != null) {
            has_direct = true;
            const start = act.ops.start + act.entry;
            scan_ops_usage(prog, prog.ops[start .. act.ops.start + act.ops.len], u);
        } else {
            u.needs_vm_act = true;
            const slice = prog.ops[act.ops.start..][0..act.ops.len];
            scan_ops_usage(prog, slice, u);
            for (slice) |op| {
                if (op == .loop_int or op == .loop_idx or op == .loop_set_bit) {
                    u.vm_act_has_loops = true;
                }
            }
        }
    }
    return has_direct;
}

pub fn compute_prog_usage(
    gpa: Allocator,
    prog: *const GpuProgram,
    direct_plans: []?DirectActPlan,
) Allocator.Error!ProgUsage {
    assert(direct_plans.len == prog.actions.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    var u: ProgUsage = .{};
    if (prog.constraints_fast) |cf| {
        if (fast_pred_needs_patterns(prog, cf)) u.needs_k_patterns = true;
    } else if (prog.constraints) |cr| {
        u.needs_vm_eval = true;
        scan_ops_usage(prog, prog.ops[cr.start..][0..cr.len], &u);
    }
    for (prog.invariants) |inv| {
        if (inv.fast) |fp| {
            if (fast_pred_needs_patterns(prog, fp)) u.needs_k_patterns = true;
        } else {
            u.needs_vm_eval = true;
            scan_ops_usage(prog, prog.ops[inv.ops.start..][0..inv.ops.len], &u);
        }
    }
    for (prog.implied_actions) |r| {
        u.needs_vm_eval = true;
        scan_ops_usage(prog, prog.ops[r.start..][0..r.len], &u);
    }
    for (prog.rule_guards) |rg| {
        if (fast_pred_needs_patterns(prog, rg)) u.needs_k_patterns = true;
    }
    for (prog.rule_updates) |upd| {
        switch (upd) {
            .field => |fu| if (fu.condition) |c| {
                if (fast_pred_needs_patterns(prog, c)) u.needs_k_patterns = true;
            },
            .conditional => |cw| {
                if (fast_pred_needs_patterns(prog, cw.condition)) u.needs_k_patterns = true;
            },
            .sequence => |su| {
                const src = prog.sequences[su.write.from.layout];
                const dst = prog.sequences[su.write.to];
                if (src.first.int_base != dst.first.int_base) u.needs_vm_helpers = true;
                if (su.operation == .append_head) {
                    const hs = prog.sequences[su.operation.append_head];
                    if (hs.first.int_base != dst.first.int_base) u.needs_vm_helpers = true;
                }
            },
        }
    }
    const has_direct = try scan_actions_usage(gpa, prog, direct_plans, &u);
    u.needs_k_ops = u.needs_vm_eval or u.needs_vm_act;
    u.needs_vm_helpers = u.needs_vm_helpers or u.needs_k_ops or has_direct;
    return u;
}
