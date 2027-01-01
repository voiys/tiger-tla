//! Direct-action signature, body, CFG, and loop emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const GpuOp = gpu_ir.GpuOp;

const plan_direct = @import("gpu_msl_plan_direct.zig");
const plan_pat = @import("gpu_msl_plan_pat.zig");
const types = @import("gpu_msl_types.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const match_ne_guard5 = plan_direct.match_ne_guard5;
const try_swar_lane_disj = plan_pat.try_swar_lane_disj;
const DirectActPlan = types.DirectActPlan;
const DirectLoopEmit = types.DirectLoopEmit;
const MaskPat = types.MaskPat;
const max_direct_ops = types.max_direct_ops;
const max_direct_value_ops = types.max_direct_value_ops;

pub fn emit_direct_action_sig(self: *Emitter, idx: usize) Allocator.Error!void {
    const fq = self.fn_qual();
    const tr = self.thr_ref();
    const vp = self.vis_param_type();
    assert(fq.len > 0);
    assert(vp.len > 0);
    assert(idx < self.prog.actions.len);
    if (self.target == .msl) {
        try self.fmt(
            "{s} void exec_act_{d}(\n" ++
                "    StateWord cur, u64 inv_mask,\n" ++
                "    constant BfsParams& params, device StateWord* frontier_out,\n" ++
                "    device atomic_uint* out_count, device atomic_uint* violation_flag,\n" ++
                "    device ViolationRecord* violation_out, {s} visited_primary,\n" ++
                "    const device StateWord* visited_slots,\n" ++
                "    threadgroup StateWord* tg_stage,\n" ++
                "    threadgroup atomic_uint* tg_count, {s}u32& local_gen,\n" ++
                "    {s}u32& local_emitted\n) {{\n",
            .{ fq, idx, vp, tr, tr },
        );
    } else {
        try self.fmt(
            "{s} void exec_act_{d}(\n" ++
                "    StateWord cur, u64 inv_mask,\n" ++
                "    BfsParams params, StateWord* frontier_out, u32* out_count,\n" ++
                "    u32* violation_flag, ViolationRecord* violation_out,\n" ++
                "    {s} visited_primary, StateWord* visited_slots,\n" ++
                "    StateWord* tg_stage, u32* tg_count,\n" ++
                "    u32& local_gen, u32& local_emitted\n) {{\n",
            .{ fq, idx, vp },
        );
    }
}

pub fn emit_direct_action_fn(
    self: *Emitter,
    act: gpu_ir.GpuAction,
    idx: usize,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    assert(idx < self.prog.actions.len);
    assert(act.entry < act.ops.len);
    try self.emit_direct_action_sig(idx);
    try self.str("    StateWord st = word_zero(); StateWord asgn = word_zero();\n");
    try self.str("    u64 logical = 0ULL;\n");
    if (plan.uses_at) try self.str("    u64 at_val = 0ULL; bool has_at = false;\n");
    if (plan.used_locs != 0) {
        try self.str("    u16 loc_mask = 0u;\n");
        for (0..16) |slot| {
            if ((plan.used_locs & (@as(u16, 1) << @intCast(slot))) != 0) {
                try self.fmt("    u64 loc{d} = 0ULL;\n", .{slot});
            }
        }
    }
    for (0..plan.max_sp) |si| {
        try self.fmt("    u64 s{d} = 0ULL;\n", .{si});
    }
    try self.emit_direct_action_body(act, plan);
    try self.str("}\n\n");
}

pub fn emit_direct_action_body(
    self: *Emitter,
    act: gpu_ir.GpuAction,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    const tape = self.prog.ops[act.ops.start..][0..act.ops.len];
    assert(act.entry < tape.len);
    assert(tape.len <= max_direct_ops);
    assert(plan.sp_at[act.entry] == 0);
    if (plan.uses_jumps) {
        try self.emit_direct_action_cfg(tape, act.entry, plan);
        return;
    }
    var lstack: [8]DirectLoopEmit = undefined;
    var lc: u8 = 0;
    var pc: usize = act.entry;
    while (pc < tape.len) {
        const sp = plan.sp_at[pc] orelse {
            pc += 1;
            continue;
        };
        if (tape[pc] == .loop_end) {
            assert(lc > 0);
            lc -= 1;
            try self.emit_direct_loop_close(lstack[lc], sp);
            pc += 1;
            continue;
        }
        if (try self.try_emit_direct_ne_run(tape, plan, pc, lc > 0)) |adv| {
            pc += adv;
            continue;
        }
        switch (tape[pc]) {
            .loop_int, .loop_idx, .loop_set_bit => {
                lstack[lc] = try self.emit_direct_loop_open(tape[pc], pc, sp, lc, plan);
                lc += 1;
            },
            else => try self.emit_direct_op_lo(tape[pc], sp, lc > 0, plan.fast_chk[pc]),
        }
        pc += 1;
    }
}

pub fn emit_direct_action_cfg(
    self: *Emitter,
    tape: []const GpuOp,
    entry: u32,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    assert(!plan.uses_loops);
    assert(plan.uses_jumps);
    assert(entry < tape.len);
    assert(tape.len <= max_direct_ops);
    try self.fmt(
        "    u32 bb = {d}u;\n    while (true) {{\n    switch (bb) {{\n    case {d}u:\n",
        .{ entry, entry },
    );
    var block_open = true;
    var pc: usize = entry;
    while (pc < tape.len) {
        const sp = plan.sp_at[pc] orelse {
            pc += 1;
            continue;
        };
        if (plan.labels[pc] and pc > entry) {
            if (block_open) try self.fmt("    bb = {d}u; break;\n", .{pc});
            try self.fmt("    case {d}u:\n", .{pc});
            block_open = true;
        }
        assert(block_open);
        if (try self.try_emit_direct_ne_run(tape, plan, pc, false)) |adv| {
            pc += adv;
            continue;
        }
        switch (tape[pc]) {
            .jump => |t| {
                try self.fmt("    bb = {d}u; break;\n", .{t});
                block_open = false;
            },
            .jump_if_false => |t| try self.fmt(
                "    if (s{d} > 1ULL) TTLA_VM_BAIL();\n" ++
                    "    if (s{d} == 0ULL) {{ bb = {d}u; break; }}\n",
                .{ sp - 1, sp - 1, t },
            ),
            .jump_if_true => |t| try self.fmt(
                "    if (s{d} > 1ULL) TTLA_VM_BAIL();\n" ++
                    "    if (s{d} != 0ULL) {{ bb = {d}u; break; }}\n",
                .{ sp - 1, sp - 1, t },
            ),
            .emit_state, .emit_state_mult, .bail => {
                try self.emit_direct_op_hi(tape[pc], sp, false, plan.fast_chk[pc]);
                block_open = false;
            },
            else => try self.emit_direct_op_lo(tape[pc], sp, false, plan.fast_chk[pc]),
        }
        pc += 1;
    }
    if (block_open) try self.str("    return;\n");
    if (plan.labels[tape.len]) try self.fmt("    case {d}u: return;\n", .{tape.len});
    try self.str("    default: return;\n    } }\n");
}

pub fn try_emit_direct_ne_run(
    self: *Emitter,
    tape: []const GpuOp,
    plan: *const DirectActPlan,
    start: usize,
    in_loop: bool,
) Allocator.Error!?usize {
    assert(start < tape.len);
    assert(tape.len <= max_direct_ops);
    if (start + 5 > tape.len) return null;
    const first = match_ne_guard5(tape, plan, start) orelse return null;
    const bail_stmt = if (in_loop) "continue;" else "return;";
    var pats: [64]MaskPat = undefined;
    var count: usize = 0;
    var cur_pc = start;
    while (cur_pc + 5 <= tape.len and count < pats.len) {
        if (cur_pc > start and plan.labels[cur_pc]) break;
        const m5 = match_ne_guard5(tape, plan, cur_pc) orelse break;
        if (m5.w != first.w or m5.val != first.val) break;
        const kind = self.prog.word_kind;
        const pm = gpu_ir.word_set_field(kind, gpu_ir.word_zero, m5.off, m5.w, ir.mask64(m5.w));
        const pv = gpu_ir.word_set_field(kind, gpu_ir.word_zero, m5.off, m5.w, m5.val);
        pats[count] = .{ .m = pm, .v = pv };
        count += 1;
        cur_pc += 5;
    }
    if (count >= 2) {
        if (try_swar_lane_disj(self.prog.word_kind, pats[0..count])) |swar| {
            try self.str("    {\n");
            try self.emit_swar_disj_check("cur", swar, "ne_hit");
            try self.fmt("    if (ne_hit) {s} }}\n", .{bail_stmt});
            return count * 5;
        }
    }
    try self.fmt(
        "    if (get_field(cur, {d}u, {d}u) == 0x{x}ULL) {s}\n",
        .{ first.off, first.w, first.val, bail_stmt },
    );
    return 5;
}

pub fn emit_direct_loop_hdr(
    self: *Emitter,
    op: GpuOp,
    pc: usize,
    sp: u8,
    slot: u4,
) Allocator.Error!void {
    assert(pc < max_direct_value_ops);
    assert(sp <= 64);
    switch (op) {
        .loop_int => try self.fmt(
            "      i32 lp_lo_{d} = 0, lp_hi_{d} = 0;\n" ++
                "      if (!vm_as_i32(s{d}, lp_hi_{d}) ||\n" ++
                "          !vm_as_i32(s{d}, lp_lo_{d})) TTLA_VM_BAIL();\n" ++
                "      if ((i64)lp_hi_{d} - (i64)lp_lo_{d} >= 65536LL) TTLA_VM_BAIL();\n" ++
                "      for (i64 li_{d} = (i64)lp_lo_{d}; li_{d} <= (i64)lp_hi_{d};\n" ++
                "           ++li_{d}) {{\n" ++
                "          loc{d} = (u64)li_{d}; loc_mask |= (1u << {d}u);\n",
            .{
                pc, pc, sp - 1, pc, sp - 2, pc, pc, pc, pc, pc, pc, pc, pc, slot, pc, slot,
            },
        ),
        .loop_idx => |lx| try self.fmt(
            "      for (u32 li_{d} = {d}u; li_{d} < {d}u; ++li_{d}) {{\n" ++
                "          loc{d} = K_VALUES[li_{d}]; loc_mask |= (1u << {d}u);\n",
            .{
                pc,
                lx.values.start,
                pc,
                lx.values.start + lx.values.len,
                pc,
                slot,
                pc,
                slot,
            },
        ),
        .loop_set_bit => |ls| try self.fmt(
            "      u64 lb_{d} = s{d};\n" ++
                "      while (lb_{d} != 0ULL) {{\n" ++
                "          u32 b_{d} = ctz64(lb_{d}); lb_{d} &= (lb_{d} - 1ULL);\n" ++
                "          u64 le_{d} = 0ULL;\n" ++
                "          if (!vm_fit_i32((i64)({d}) + (i64)b_{d}, le_{d}))\n" ++
                "              TTLA_VM_BAIL();\n" ++
                "          loc{d} = le_{d}; loc_mask |= (1u << {d}u);\n",
            .{
                pc, sp - 1, pc, pc, pc, pc, pc, pc, ls.base, pc, pc, slot, pc, slot,
            },
        ),
        else => unreachable,
    }
}

pub fn emit_direct_loop_open(
    self: *Emitter,
    op: GpuOp,
    pc: usize,
    sp: u8,
    depth: u8,
    plan: *const DirectActPlan,
) Allocator.Error!DirectLoopEmit {
    assert(depth < 8);
    assert(pc < max_direct_value_ops);
    const l: ir.Loop = switch (op) {
        .loop_int => |x| x,
        .loop_idx => |x| x.loop,
        .loop_set_bit => |x| x.loop,
        else => unreachable,
    };
    const pops: u8 = switch (op) {
        .loop_int => 2,
        .loop_set_bit => 1,
        .loop_idx => 0,
        else => unreachable,
    };
    const is_emit = l.mode == .emit;
    try self.fmt(
        "    {{ u64 lp_prev_{d} = loc{d}; u8 lp_had_{d} = (u8)((loc_mask >> {d}u) & 1u);\n",
        .{ pc, l.slot, pc, l.slot },
    );
    if (plan.uses_at) {
        try self.fmt("      u64 lp_at_{d} = at_val; bool lp_hat_{d} = has_at;\n", .{ pc, pc });
    }
    if (is_emit) {
        try self.fmt(
            "      StateWord lp_st_{d} = st; StateWord lp_as_{d} = asgn;\n" ++
                "      u64 lp_lg_{d} = logical;\n",
            .{ pc, pc, pc },
        );
    } else {
        try self.fmt("      u64 lp_res_{d} = {d}ULL;\n", .{
            pc, @as(u64, @intFromBool(l.mode == .all)),
        });
    }
    try self.emit_direct_loop_hdr(op, pc, sp, l.slot);
    if (is_emit) {
        try self.fmt(
            "          st = lp_st_{d}; asgn = lp_as_{d}; logical = lp_lg_{d};\n",
            .{ pc, pc, pc },
        );
    }
    if (plan.uses_at) {
        try self.fmt("          at_val = lp_at_{d}; has_at = lp_hat_{d};\n", .{ pc, pc });
    }
    return .{
        .pc = pc,
        .slot = l.slot,
        .mode = l.mode,
        .base_sp = sp - pops,
        .uses_at = plan.uses_at,
    };
}

pub fn emit_direct_loop_close(self: *Emitter, le: DirectLoopEmit, sp: u8) Allocator.Error!void {
    assert(le.pc < max_direct_value_ops);
    assert(le.mode == .emit or sp == le.base_sp + 1);
    if (le.mode != .emit) {
        const sc_cond = if (le.mode == .any) "pred != 0ULL" else "pred == 0ULL";
        try self.fmt(
            "          {{ u64 pred = s{d}; if (pred > 1ULL) TTLA_VM_BAIL();\n" ++
                "            if ({s}) {{ lp_res_{d} = pred; break; }} }}\n",
            .{ sp - 1, sc_cond, le.pc },
        );
    }
    try self.str("      }\n");
    if (le.mode == .emit) {
        try self.fmt(
            "      st = lp_st_{d}; asgn = lp_as_{d}; logical = lp_lg_{d};\n",
            .{ le.pc, le.pc, le.pc },
        );
    }
    if (le.uses_at) {
        try self.fmt("      at_val = lp_at_{d}; has_at = lp_hat_{d};\n", .{ le.pc, le.pc });
    }
    try self.fmt(
        "      if (lp_had_{d}) loc{d} = lp_prev_{d}; else loc_mask &= (u16)~(1u << {d}u);\n",
        .{ le.pc, le.slot, le.pc, le.slot },
    );
    if (le.mode != .emit) {
        try self.fmt("      s{d} = lp_res_{d};\n", .{ le.base_sp, le.pc });
    }
    try self.str("    }\n");
}
