//! Final `GpuProgram` assembly and `VarInfo` materialization for `gpu_lower_program.zig`.
//!
//! Zero imports of `ast.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const GpuProgram = gpu_ir.GpuProgram;
const WordVal = gpu_ir.WordVal;
const host_lower = @import("gpu_host_lower.zig");
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const rules = @import("gpu_lower_rules.zig");
const types = @import("types.zig");

/// Final-program attachments produced alongside the actions: `VIEW` mask and flat symmetry.
pub const ProgramExtras = struct {
    view: ?gpu_ir.GpuViewSpec = null,
    symmetry: ?gpu_ir.GpuSymmetrySpec = null,
};

pub const ProgramInits = struct {
    words: []const WordVal = &.{},
    packed_slice: gpu_ir.InitSeedSlice = .{ .words = &.{}, .count = 0, .stride = 8 },
};

pub fn build_gpu_program(
    scratch: Allocator,
    env: *eval.ModelEnv,
    comp: *const lower.ExtCompiler,
    tables: *const layout_mod.LayoutTables,
    var_infos: []const gpu_ir.VarInfo,
    inits: ProgramInits,
    invs: []const gpu_ir.GpuInvariant,
    imp_inits: []const ir.Range,
    imp_acts: []const ir.Range,
    constraints: ?ir.Range,
    extras: ProgramExtras,
    opts: types.CheckOptions,
    hdoms: host_lower.BuiltHostDoms,
) lower_types.Err!GpuProgram {
    assert(var_infos.len > 0);
    assert(inits.words.len > 0 or inits.packed_slice.count > 0);
    const spec_name = env.strings.get(env.store.modules.items[env.root_module].name);
    return .{
        .spec_name = try scratch.dupe(u8, spec_name),
        .word_kind = comp.word_kind,
        .total_bits = comp.total_bits,
        .state_mask = comp.state_mask,
        .required_assignments = 0,
        .check_deadlock = opts.check_deadlock and env.check_deadlock,
        .trusted_domains = rules.vars_trusted(comp.vars),
        .hash_layout = gpu_ir.HashLayout.for_word_kind(comp.word_kind),
        .vars = var_infos,
        .init_states = inits.words,
        .init_packed = inits.packed_slice.words,
        .init_packed_count = inits.packed_slice.count,
        .init_packed_stride = inits.packed_slice.stride,
        .bit_rules = comp.bit_rules.items,
        .delta_rules = comp.delta_rules.items,
        .actions = comp.actions.items,
        .ops = comp.ops.items,
        .compact_guards = comp.compact_guards.items,
        .rule_guards = &.{},
        .rule_updates = comp.rule_updates.items,
        .pred_ops = comp.pred_ops.items,
        .pattern_masks = comp.pattern_masks.items,
        .pattern_values = comp.pattern_values.items,
        .reject_bits = &.{},
        .pop_grid_cells = &.{},
        .sequences = tables.sequences.items,
        .functions = tables.functions.items,
        .values = tables.values.items,
        .invariants = invs,
        .except_invs = &.{},
        .action_inv_indices = comp.action_inv_indices,
        .inv_indices = comp.inv_indices,
        .constraints = constraints,
        .constraints_fast = comp.constraints_fast,
        .implied_inits = imp_inits,
        .implied_actions = imp_acts,
        .state_fields = &.{},
        .state_sequences = &.{},
        .state_domain = null,
        .view = extras.view,
        .symmetry = extras.symmetry,
        .has_liveness = env.live_props.items.len != 0,
        .exact_generated = comp.exact_generated,
        .host_doms = hdoms.doms,
        .host_var_doms = hdoms.var_doms,
        .host_regions = comp.host_regions.items,
        .arena = undefined,
    };
}

pub fn build_var_infos(
    scratch: Allocator,
    env: *const eval.ModelEnv,
    vars: []const lower_types.VarLayoutInfo,
) Allocator.Error![]const gpu_ir.VarInfo {
    assert(vars.len > 0);
    assert(vars.len == env.vars.items.len);
    const var_infos = try scratch.alloc(gpu_ir.VarInfo, vars.len);
    for (vars, var_infos, 0..) |v, *dst, idx| {
        dst.* = .{
            .name = try scratch.dupe(u8, env.strings.get(env.vars.items[idx])),
            .offset = v.offset,
            .width = v.width,
        };
    }
    return var_infos;
}
