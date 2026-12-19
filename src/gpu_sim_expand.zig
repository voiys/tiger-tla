//! Delta-rule, bit-rule, and action expansion for the GPU simulator.

const std = @import("std");
const assert = std.debug.assert;
const eval_mod = @import("gpu_sim_eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const seq_ops = @import("gpu_sim_seq.zig");
const vm_mod = @import("gpu_sim_vm.zig");

const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const GpuAction = gpu_ir.GpuAction;
const GpuDeltaRule = gpu_ir.GpuDeltaRule;
const GpuVm = vm_mod.GpuVm;
const Transition = vm_mod.Transition;
const eval_pop_rule = vm_mod.eval_pop_rule;
const eval_fast_pred = eval_mod.eval_fast_pred;
const compact_guards_match = eval_mod.compact_guards_match;

const EvalErr = ir.Bail;

const slice_pool = ir.pool_slice;

fn eval_update_value(
    kind: WordKind,
    state: WordVal,
    field: ir.Field,
    uv: ir.UpdateValue,
) EvalErr!?u64 {
    assert(field.width <= 64);
    assert(kind_bits_ok(kind, field.offset, field.width));
    return switch (uv) {
        .keep => null,
        .constant => |c| c,
        .copy => |src| blk: {
            const raw = gpu_ir.word_get_field(kind, state, src.offset, src.width);
            if (src.int_base == field.int_base) {
                if (raw > field.max_code) return error.Bail;
                break :blk raw;
            }
            break :blk try field.encode(try src.decode(raw));
        },
        .delta => |d| blk: {
            const raw = gpu_ir.word_get_field(kind, state, d.source.offset, d.source.width);
            const base = d.source.int_base orelse return error.Bail;
            const fbase = field.int_base orelse return error.Bail;
            const val = @as(i64, @intCast(raw)) + base + d.step;
            const dist = val - fbase;
            if (dist < 0 or dist > @as(i64, @intCast(field.max_code))) return error.Bail;
            break :blk @intCast(dist);
        },
    };
}

fn kind_bits_ok(kind: WordKind, off: u32, w: u32) bool {
    const bits = gpu_ir.kind_bits(kind);
    assert(bits >= 32);
    assert(bits <= 512);
    return off <= bits and w <= bits - off;
}

fn eval_delta_rule(
    prog: *const GpuProgram,
    state: WordVal,
    delta: GpuDeltaRule,
) EvalErr!?WordVal {
    const kind = prog.word_kind;
    const rule = delta.rule;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, rule.guard_mask), rule.guard_val)) {
        return null;
    }
    if (!compact_guards_match(prog, delta.compact_start, delta.compact_len, state)) return null;
    for (prog.rule_guards[delta.slow_start..][0..delta.slow_len]) |g| {
        if (!try eval_fast_pred(prog, g, state)) return null;
    }
    var next = gpu_ir.word_or(kind, gpu_ir.word_and(kind, state, rule.write_keep), rule.write_set);
    for (prog.rule_updates[delta.update_start..][0..delta.update_len]) |upd| {
        switch (upd) {
            .field => |fu| {
                const branch = if (fu.condition) |c|
                    if (try eval_fast_pred(prog, c, state)) fu.yes else fu.no
                else
                    fu.yes;
                if (try eval_update_value(kind, state, fu.field, branch)) |raw| {
                    next = gpu_ir.word_set_field(kind, next, fu.field.offset, fu.field.width, raw);
                }
            },
            .sequence => |su| next = try seq_ops.apply_seq_update(prog, state, next, su),
            .conditional => |cw| {
                const yes = try eval_fast_pred(prog, cw.condition, state);
                const keep = if (yes) cw.yes_keep else cw.no_keep;
                const set = if (yes) cw.yes_set else cw.no_set;
                const retained = gpu_ir.word_and(kind, next, gpu_ir.word_not(kind, cw.mask));
                const updated = gpu_ir.word_or(kind, gpu_ir.word_and(kind, state, keep), set);
                next = gpu_ir.word_or(kind, retained, updated);
            },
        }
    }
    assert(!gpu_ir.word_eql(kind, next, gpu_ir.word_empty(kind)));
    return next;
}

fn run_gpu_action(
    prog: *const GpuProgram,
    state: WordVal,
    act: GpuAction,
    ctx: anytype,
    comptime emit: anytype,
) EvalErr!void {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    if (act.has_guard_mask) {
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, act.guard_mask), act.guard_val)) {
            return;
        }
    }
    if (!compact_guards_match(prog, act.compact_start, act.compact_len, state)) return;
    if (act.slow_guard) |sg| {
        if (!try eval_fast_pred(prog, prog.rule_guards[sg], state)) return;
    }
    if (act.pop_grid) |range| {
        var next = gpu_ir.word_zero;
        const cells = try slice_pool(gpu_ir.GpuPopGridCell, prog.pop_grid_cells, range);
        for (cells) |cell| {
            if (try eval_pop_rule(prog, state, cell.rule)) {
                next = gpu_ir.word_set_bit(kind, next, cell.output_bit);
            }
        }
        return emit(ctx, Transition{ .state = next, .action_id = act.action_id });
    }
    const tape = try slice_pool(GpuOp, prog.ops, act.ops);
    if (act.entry > tape.len) return error.Bail;
    var vm: GpuVm = .{
        .prog = prog,
        .tape = tape,
        .pc = act.entry,
        .current = state,
        .action_id = act.action_id,
        .inv_mask = act.inv_mask,
        .track_except_layout = act.except_layout,
        .except_inv_mask = act.except_inv_mask,
    };
    try vm.run(ctx, emit);
    const assigned = !gpu_ir.word_eql(kind, vm.output.assigned, gpu_ir.word_zero) or
        vm.output.logical != 0;
    if (!vm.disabled and (vm.stack.len != 0 or (vm.emitted == 0 and assigned))) return error.Bail;
    assert(vm.loop_count == 0);
}

pub fn expand_state(
    prog: *const GpuProgram,
    state: WordVal,
    ctx: anytype,
    comptime emit: anytype,
) EvalErr!void {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    assert(!gpu_ir.word_eql(kind, state, gpu_ir.word_empty(kind)));
    for (prog.bit_rules) |br| {
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, state, br.guard_mask), br.guard_val)) {
            continue;
        }
        const next = gpu_ir.word_or(
            kind,
            gpu_ir.word_and(kind, state, br.write_keep),
            br.write_set,
        );
        try emit(ctx, Transition{
            .state = next,
            .action_id = br.action_id,
            .inv_mask = br.check_inv_mask,
        });
    }
    for (prog.delta_rules) |dr| {
        if (try eval_delta_rule(prog, state, dr)) |next| {
            try emit(ctx, Transition{
                .state = next,
                .action_id = dr.rule.action_id,
                .inv_mask = dr.rule.check_inv_mask,
            });
        }
    }
    for (prog.actions) |act| {
        try run_gpu_action(prog, state, act, ctx, emit);
    }
}
