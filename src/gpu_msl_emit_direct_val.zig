//! Structured direct value-tape emission (invariants, constraints, implied actions)
//! for MSL 3.1 / CUDA C++: compiles loop-free forward-jump CFGs into native `if`/`else`,
//! `do { ... break; } while (0)` short-circuit chains, and `return 0/1` early exits with
//! zero `goto`, zero `while (true)` dispatchers, and zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const GpuOp = gpu_ir.GpuOp;

const types = @import("gpu_msl_types.zig");
const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const DirectActPlan = types.DirectActPlan;
const DirectLoopEmit = types.DirectLoopEmit;
const max_direct_value_ops = types.max_direct_value_ops;

const no_target: usize = std.math.maxInt(usize);
const max_struct_depth: usize = 64;

const FrameKind = enum { root, if_then, if_else, do_body };

const StructFrame = struct {
    kind: FrameKind,
    end_pc: usize,
    else_start: usize = 0,
    else_end: usize = 0,
    sc_target: usize = no_target,
    sc_id: usize = 0,
    outer_sc_target: usize = no_target,
    outer_sc_id: usize = 0,
    close_extra_brace: bool = false,
};

fn eval_const_ret_at(tape: []const GpuOp, plan: *const DirectActPlan, start_pc: usize) i8 {
    assert(start_pc <= tape.len);
    assert(plan.sp_at.len == tape.len + 1);
    if (start_pc == tape.len) return -1;
    const init_sp = plan.sp_at[start_pc] orelse return -1;
    if (init_sp != 0) return -1;
    var cur = start_pc;
    var has_val = false;
    var val: u64 = 0;
    var steps: u32 = 0;
    while (steps < 16) : (steps += 1) {
        if (cur == tape.len) {
            if (has_val and val <= 1) return @intCast(val);
            return -1;
        }
        switch (tape[cur]) {
            .push => |v| {
                if (has_val or v > 1) return -1;
                has_val = true;
                val = v;
                cur += 1;
            },
            .jump => |t| cur = t,
            .jump_if_false => |t| {
                if (!has_val) return -1;
                has_val = false;
                cur = if (val == 0) t else cur + 1;
            },
            .jump_if_true => |t| {
                if (!has_val) return -1;
                has_val = false;
                cur = if (val != 0) t else cur + 1;
            },
            else => return -1,
        }
    }
    return -1;
}

fn has_inner_jump_to(
    tape: []const GpuOp,
    plan: *const DirectActPlan,
    lo: usize,
    hi: usize,
    target: usize,
) bool {
    assert(lo <= hi);
    assert(hi <= tape.len);
    var i = lo;
    while (i < hi) : (i += 1) {
        if (plan.sp_at[i] == null) continue;
        switch (tape[i]) {
            .jump, .jump_if_false, .jump_if_true => |t| if (t == target) return true,
            else => {},
        }
    }
    return false;
}

fn pop_or_transition(
    self: *Emitter,
    emit: bool,
    frames: *[max_struct_depth]StructFrame,
    top: *usize,
    pc: *usize,
) Allocator.Error!void {
    assert(top.* > 0);
    assert(top.* <= max_struct_depth);
    const f = frames[top.* - 1];
    switch (f.kind) {
        .root => top.* -= 1,
        .if_then => {
            if (f.else_end > f.else_start) {
                if (emit) try self.str("    } else {\n");
                frames[top.* - 1] = .{
                    .kind = .if_else,
                    .end_pc = f.else_end,
                    .sc_target = f.sc_target,
                    .sc_id = f.sc_id,
                };
                pc.* = f.else_start;
            } else {
                if (emit) try self.str("    }\n");
                top.* -= 1;
                pc.* = f.else_end;
            }
        },
        .do_body => {
            if (emit) try self.fmt("    }} while (0);\n    if (sc_{d}) {{\n", .{f.sc_id});
            frames[top.* - 1] = .{
                .kind = .if_else,
                .end_pc = f.else_end,
                .sc_target = f.outer_sc_target,
                .sc_id = f.outer_sc_id,
                .close_extra_brace = true,
            };
            pc.* = f.else_start;
        },
        .if_else => {
            if (emit) try self.str(if (f.close_extra_brace) "    } }\n" else "    }\n");
            top.* -= 1;
        },
    }
}

const StructCtx = struct {
    em: *Emitter,
    emit: bool,
    tape: []const GpuOp,
    plan: *const DirectActPlan,
};

fn push_structured_diamond(
    c: StructCtx,
    pc: usize,
    t: usize,
    end: usize,
    sp: u8,
    is_jf: bool,
    f: StructFrame,
    out_frame: *StructFrame,
) Allocator.Error!void {
    assert(t > pc + 1);
    assert(end >= t);
    const taken = if (is_jf) "== 0ULL" else "!= 0ULL";
    const fall = if (is_jf) "!= 0ULL" else "== 0ULL";
    if (has_inner_jump_to(c.tape, c.plan, pc + 1, t - 1, t)) {
        if (c.emit) {
            try c.em.fmt(
                "    {{ bool sc_{d} = false; do {{\n" ++
                    "    if (s{d} > 1ULL) return -1;\n" ++
                    "    if (s{d} {s}) {{ sc_{d} = true; break; }}\n",
                .{ pc, sp - 1, sp - 1, taken, pc },
            );
        }
        out_frame.* = .{
            .kind = .do_body,
            .end_pc = t - 1,
            .else_start = t,
            .else_end = end,
            .sc_target = t,
            .sc_id = pc,
            .outer_sc_target = f.sc_target,
            .outer_sc_id = f.sc_id,
        };
        return;
    }
    if (c.emit) {
        try c.em.fmt(
            "    if (s{d} > 1ULL) return -1;\n    if (s{d} {s}) {{\n",
            .{ sp - 1, sp - 1, fall },
        );
    }
    out_frame.* = .{
        .kind = .if_then,
        .end_pc = t - 1,
        .else_start = t,
        .else_end = end,
        .sc_target = f.sc_target,
        .sc_id = f.sc_id,
    };
}

fn step_structured_cond(
    c: StructCtx,
    pc: *usize,
    is_jf: bool,
    t: usize,
    sp: u8,
    frames: *[max_struct_depth]StructFrame,
    top: *usize,
) Allocator.Error!bool {
    assert(top.* > 0);
    assert(sp >= 1);
    const f = frames[top.* - 1];
    const taken = if (is_jf) "== 0ULL" else "!= 0ULL";
    const fall = if (is_jf) "!= 0ULL" else "== 0ULL";
    if (t == f.sc_target) {
        if (c.emit) try c.em.fmt(
            "    if (s{d} > 1ULL) return -1;\n    if (s{d} {s}) {{ sc_{d} = true; break; }}\n",
            .{ sp - 1, sp - 1, taken, f.sc_id },
        );
        pc.* += 1;
        return true;
    }
    const cret = eval_const_ret_at(c.tape, c.plan, t);
    if (cret >= 0) {
        if (c.emit) try c.em.fmt(
            "    if (s{d} > 1ULL) return -1;\n    if (s{d} {s}) return {d};\n",
            .{ sp - 1, sp - 1, taken, cret },
        );
        pc.* += 1;
        return true;
    }
    if (t <= pc.* + 1 or t > f.end_pc or top.* >= max_struct_depth) return false;
    if (t < f.end_pc and c.tape[t - 1] == .jump) {
        const end = c.tape[t - 1].jump;
        if (end < t or end > f.end_pc) return false;
        try push_structured_diamond(c, pc.*, t, end, sp, is_jf, f, &frames[top.*]);
        top.* += 1;
        pc.* += 1;
        return true;
    }
    if (c.emit) try c.em.fmt(
        "    if (s{d} > 1ULL) return -1;\n    if (s{d} {s}) {{\n",
        .{ sp - 1, sp - 1, fall },
    );
    frames[top.*] = .{
        .kind = .if_then,
        .end_pc = t,
        .else_start = t,
        .else_end = t,
        .sc_target = f.sc_target,
        .sc_id = f.sc_id,
    };
    top.* += 1;
    pc.* += 1;
    return true;
}

fn can_skip_dead_pad(
    tape: []const GpuOp,
    plan: *const DirectActPlan,
    lo: usize,
    hi: usize,
) bool {
    assert(lo <= hi);
    assert(hi <= tape.len);
    var k = lo;
    while (k < hi) : (k += 1) {
        if (plan.labels[k] and eval_const_ret_at(tape, plan, k) < 0) return false;
    }
    return true;
}

fn run_structured_pass(
    self: *Emitter,
    emit: bool,
    tape: []const GpuOp,
    plan: *const DirectActPlan,
) Allocator.Error!bool {
    assert(tape.len > 0);
    assert(!plan.uses_loops);
    const c: StructCtx = .{ .em = self, .emit = emit, .tape = tape, .plan = plan };
    var frames: [max_struct_depth]StructFrame = undefined;
    frames[0] = .{ .kind = .root, .end_pc = tape.len };
    var top: usize = 1;
    var pc: usize = 0;
    const max_iters = tape.len * 4 + 64;
    var iters: usize = 0;
    while (top > 0 and iters < max_iters) : (iters += 1) {
        const f = frames[top - 1];
        if (pc == f.end_pc) {
            try pop_or_transition(self, emit, &frames, &top, &pc);
            continue;
        }
        const sp = plan.sp_at[pc] orelse {
            pc += 1;
            continue;
        };
        switch (tape[pc]) {
            .jump_if_false, .jump_if_true => |t| {
                const jf = tape[pc] == .jump_if_false;
                if (!try step_structured_cond(c, &pc, jf, t, sp, &frames, &top)) return false;
            },
            .jump => |t| {
                if (t == f.sc_target) {
                    if (emit) try self.fmt("    sc_{d} = true; break;\n", .{f.sc_id});
                    pc += 1;
                } else if (eval_const_ret_at(tape, plan, t) >= 0) {
                    const cret = eval_const_ret_at(tape, plan, t);
                    if (emit) try self.fmt("    return {d};\n", .{cret});
                    pc += 1;
                } else if (t > pc and t <= f.end_pc and can_skip_dead_pad(tape, plan, pc + 1, t)) {
                    pc = t;
                } else {
                    return false;
                }
            },
            .bail => {
                if (emit) try self.str("    return -1;\n");
                pc += 1;
            },
            else => {
                if (emit) try self.emit_direct_op_lo(tape[pc], sp, false, false);
                pc += 1;
            },
        }
    }
    return top == 0;
}

pub fn emit_direct_value_fn(
    self: *Emitter,
    fn_name: []const u8,
    range: ir.Range,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    assert(fn_name.len > 0);
    assert(range.len > 0);
    assert(range.len <= max_direct_value_ops);
    const qual = if (range.len > 64) self.noinline_qual() else self.fn_qual();
    if (plan.has_nxt) {
        try self.fmt("{s} int {s}(StateWord cur, StateWord nxt) {{\n", .{ qual, fn_name });
    } else {
        try self.fmt("{s} int {s}(StateWord cur) {{\n", .{ qual, fn_name });
    }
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
    self.in_value_mode = true;
    self.val_has_nxt = plan.has_nxt;
    defer {
        self.in_value_mode = false;
        self.val_has_nxt = false;
    }
    const tape = self.prog.ops[range.start..][0..range.len];
    if (!plan.uses_loops and plan.uses_jumps and try run_structured_pass(self, false, tape, plan)) {
        const ok = try run_structured_pass(self, true, tape, plan);
        assert(ok);
        try emit_value_epilogue(self, tape, plan);
    } else {
        try emit_value_bb_body(self, tape, plan);
    }
    try self.str("}\n\n");
}

fn emit_value_epilogue(
    self: *Emitter,
    tape: []const GpuOp,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    assert(tape.len > 0);
    assert(plan.sp_at.len == tape.len + 1);
    if (plan.sp_at[tape.len] != null) {
        try self.str("    if (s0 > 1ULL) return -1;\n    return (s0 != 0ULL) ? 1 : 0;\n");
    } else {
        try self.str("    return -1;\n");
    }
}

fn emit_value_bb_body(
    self: *Emitter,
    tape: []const GpuOp,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    assert(tape.len > 0);
    assert(tape.len <= max_direct_value_ops);
    assert(plan.sp_at[0] == 0);
    if (plan.uses_jumps) try self.str("    u32 bb0 = 0u;\n");
    var lstack: [8]DirectLoopEmit = undefined;
    var blk_open: [9]bool = @splat(false);
    var lc: u8 = 0;
    for (tape, 0..) |op, pc| {
        const sp = plan.sp_at[pc] orelse continue;
        if (op == .loop_end) {
            if (plan.uses_jumps and blk_open[lc]) {
                try self.str("    }\n");
                blk_open[lc] = false;
            }
            assert(lc > 0);
            lc -= 1;
            try self.emit_direct_loop_close(lstack[lc], sp);
            continue;
        }
        if (plan.uses_jumps) {
            if (blk_open[lc] and plan.labels[pc] and pc > 0) {
                try self.fmt("    bb{d} = {d}u;\n    }}\n", .{ lc, pc });
                blk_open[lc] = false;
            }
            if (!blk_open[lc]) {
                try self.fmt("    if (bb{d} == {d}u) {{\n", .{ lc, pc });
                blk_open[lc] = true;
            }
        }
        try emit_value_bb_op(self, op, pc, sp, &lstack, &blk_open, &lc, plan);
    }
    assert(lc == 0);
    if (plan.uses_jumps and blk_open[0]) try self.str("    }\n");
    try emit_value_epilogue(self, tape, plan);
}

fn emit_value_bb_op(
    self: *Emitter,
    op: GpuOp,
    pc: usize,
    sp: u8,
    lstack: *[8]DirectLoopEmit,
    blk_open: *[9]bool,
    lc: *u8,
    plan: *const DirectActPlan,
) Allocator.Error!void {
    assert(lc.* <= 8);
    assert(sp <= 64);
    switch (op) {
        .loop_int, .loop_idx, .loop_set_bit => {
            lstack[lc.*] = try self.emit_direct_loop_open(op, pc, sp, lc.*, plan);
            lc.* += 1;
            blk_open[lc.*] = false;
            if (plan.uses_jumps) try self.fmt("      u32 bb{d} = {d}u;\n", .{ lc.*, pc + 1 });
        },
        .jump => |t| {
            try self.fmt("    bb{d} = {d}u;\n    }}\n", .{ lc.*, t });
            blk_open[lc.*] = false;
        },
        .jump_if_false => |t| {
            try self.fmt(
                "    if (s{d} > 1ULL) return -1;\n" ++
                    "    bb{d} = (s{d} == 0ULL) ? {d}u : {d}u;\n    }}\n",
                .{ sp - 1, lc.*, sp - 1, t, pc + 1 },
            );
            blk_open[lc.*] = false;
        },
        .jump_if_true => |t| {
            try self.fmt(
                "    if (s{d} > 1ULL) return -1;\n" ++
                    "    bb{d} = (s{d} != 0ULL) ? {d}u : {d}u;\n    }}\n",
                .{ sp - 1, lc.*, sp - 1, t, pc + 1 },
            );
            blk_open[lc.*] = false;
        },
        .bail => {
            try self.str("    return -1;\n");
            if (plan.uses_jumps) {
                try self.str("    }\n");
                blk_open[lc.*] = false;
            }
        },
        else => try self.emit_direct_op_lo(op, sp, lc.* > 0, false),
    }
}
