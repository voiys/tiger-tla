//! Cross-ISA lowering of cold-stub emission, Tier-B dispatch and the unit-compilation driver.
//! Free functions over `self: anytype` / `comptime C: type` (a backend `JitCompiler`); the ISA
//! lives behind `C.mac` / `C.R`, so each backend keeps today's instruction selection. Cold kinds
//! whose entry/exit sequence is ISA-specific (`leaf`, error/guard exits, interning) stay behind
//! the backend hook `emit_one_cold_arch`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lt = @import("jit_lower_tos.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const UnitSpan = jc.UnitSpan;
const ColdStub = arch.ColdStub;
const Err = error{OutOfMemory};

// ---------------------------------------------------------------- cold stubs

/// Patches each cold branch to the stub emitted for it; stubs may append further stubs.
pub fn emit_cold_stubs(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.exit_epilogue_pos > 0);
    assert(self.shared_guard_fail_pos > 0);
    assert(self.tos_depth == 0);
    var ci: usize = 0;
    while (ci < self.colds.items.len) : (ci += 1) {
        const cs = self.colds.items[ci];
        C.mac.bind(&self.a, .{ .pos = cs.patch_pos, .is_cond = cs.is_cond });
        try emit_one_cold(self, cs);
    }
}

pub fn emit_one_cold(self: anytype, cs: ColdStub) Err!void {
    assert(cs.abs_pc < self.code.len);
    assert(cs.tos_in <= 2);
    assert(cs.tos_out <= 2);
    assert(self.tos_depth == 0);
    switch (cs.kind) {
        .tier_a_load_var, .tier_a_stack_misc => try cold_inst_stack(self, cs),
        .tier_b_except, .tier_b_action, .tier_b_loop, .tier_b_call_ret => {
            try cold_tier_b(self, cs);
        },
        .tier_a_arith,
        .tier_a_neg,
        .tier_a_eq_push,
        .tier_a_field,
        .tier_a_apply1,
        .tier_a_mem,
        => try cold_tier_a(self, cs),
        .fused_add_const_slow,
        .fused_cmp_slow,
        .fused_eq_slow,
        .fused_eq_const_slow,
        .fused_cmp_const_slow,
        => try cold_fused(self, cs),
        .leaf,
        .eval_failed,
        .err_ret,
        .guard_fail,
        .tier_a_intern_ev,
        .tier_a_intern_ev_rec,
        .tier_a_intern_assign,
        .tier_a_intern_assign_rec,
        => try self.emit_one_cold_arch(cs),
    }
}

/// Moves `args` into the ABI argument registers in order (`R.arg[i]`).
fn marshal(self: anytype, args: []const arch.Arg(@TypeOf(self.*).mac.Reg)) Err!void {
    const C = @TypeOf(self.*);
    assert(args.len >= 1);
    assert(args.len <= C.R.arg.len);
    assert(std.meta.activeTag(args[0]) == .ctx);
    for (args, 0..) |arg, i| {
        const dst = C.R.arg[i];
        switch (arg) {
            .ctx => try C.mac.mov64(&self.a, dst, C.R.ctx),
            .reg => |r| {
                for (C.R.arg[0..i]) |prev| assert(r != prev);
                try C.mac.mov32(&self.a, dst, r);
            },
            .imm32 => |v| try C.mac.movi32(&self.a, dst, v),
            .imm64 => |v| try C.mac.movi64(&self.a, dst, v),
            .sp_load32 => |off| try C.mac.ld32(&self.a, dst, C.R.sp, off),
        }
    }
}

/// Marshals `args`, calls the slow-path helper and exits through the error check.
fn call_checked(
    self: anytype,
    cs: ColdStub,
    fn_addr: usize,
    args: []const arch.Arg(@TypeOf(self.*).mac.Reg),
) Err!void {
    const C = @TypeOf(self.*);
    assert(fn_addr != 0);
    assert(self.tos_depth == 0);
    assert(cs.abs_pc < self.code.len);
    try marshal(self, args);
    try C.mac.call_abs(&self.a, fn_addr);
    try self.emit_check_u64_err(cs.abs_pc);
}

fn cold_leave(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    assert(cs.resume_pos > 0);
    assert(cs.tos_out <= 2);
    try lt.emit_reload_tos_exact(self, cs.tos_out);
    try C.mac.jmp_to(&self.a, cs.resume_pos);
}

fn cold_inst_stack(self: anytype, cs: ColdStub) Err!void {
    assert(cs.resume_pos > 0);
    assert(cs.abs_pc < self.code.len);
    assert(cs.kind == .tier_a_load_var or cs.kind == .tier_a_stack_misc);
    const fn_addr = if (cs.kind == .tier_a_load_var)
        @intFromPtr(&rt.jit_op_load_var)
    else
        @intFromPtr(&rt.jit_op_stack_misc);
    try lt.emit_flush_tos_exact(self, cs.tos_in);
    try self.emit_tier_a_inst_stack(fn_addr, @bitCast(cs.aux), cs.abs_pc);
    try cold_leave(self, cs);
}

fn cold_tier_b(self: anytype, cs: ColdStub) Err!void {
    assert(cs.abs_pc < self.code.len);
    assert(cs.tos_in <= 2);
    assert(self.tos_depth == 0);
    const fn_addr = switch (cs.kind) {
        .tier_b_except => @intFromPtr(&rt.jit_op_except),
        .tier_b_action => @intFromPtr(&rt.jit_op_action),
        .tier_b_loop => @intFromPtr(&rt.jit_op_loop),
        .tier_b_call_ret => @intFromPtr(&rt.jit_op_call_ret),
        else => unreachable,
    };
    try lt.emit_flush_tos_exact(self, cs.tos_in);
    try self.emit_tier_b_direct(fn_addr, cs.abs_pc);
}

/// Slow paths that leave one result on the stack and resume the inline code.
fn cold_tier_a(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const a = &self.a;
    assert(cs.resume_pos > 0);
    assert(cs.abs_pc < self.code.len);
    try lt.emit_flush_tos_exact(self, cs.tos_in);
    switch (cs.kind) {
        .tier_a_eq_push => {
            const f = @intFromPtr(&rt.jit_op_eq_slow);
            try call_checked(self, cs, f, &.{ .ctx, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 } });
            if (cs.aux != 0) try m.xori32(a, C.R.ret, 1);
            try m.replace2(a, C.R.ret);
        },
        .tier_a_arith => {
            try self.emit_tier_a_arith_direct(@fromBackingInt(@intCast(cs.aux)), cs.abs_pc);
        },
        .tier_a_neg => {
            try call_checked(self, cs, @intFromPtr(&rt.jit_op_neg_slow), &.{
                .ctx, .{ .sp_load32 = -4 },
            });
            try m.st32(a, C.R.ret, C.R.sp, -4);
        },
        .tier_a_field => {
            try call_checked(self, cs, @intFromPtr(&rt.jit_op_field_access), &.{
                .ctx, .{ .sp_load32 = -4 }, .{ .imm32 = @intCast(cs.aux) },
            });
            try m.st32(a, C.R.ret, C.R.sp, -4);
        },
        .tier_a_apply1 => {
            try call_checked(self, cs, @intFromPtr(&rt.jit_op_fcn_apply1), &.{
                .ctx, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 },
            });
            try m.replace2(a, C.R.ret);
        },
        .tier_a_mem => {
            try call_checked(self, cs, @intFromPtr(&rt.jit_op_membership), &.{
                .ctx, .{ .imm32 = @intCast(cs.aux) }, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 },
            });
            try m.replace2(a, C.R.ret);
        },
        else => unreachable,
    }
    try cold_leave(self, cs);
}

/// Fused compare/equality slow paths: branch to `aux2` (taken) or resume (fall through).
fn cold_fused(self: anytype, cs: ColdStub) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const a = &self.a;
    assert(cs.resume_pos > 0);
    assert(cs.abs_pc < self.code.len);
    try lt.emit_flush_tos_exact(self, cs.tos_in);
    const arith = @intFromPtr(&rt.jit_op_arith_slow);
    const eq = @intFromPtr(&rt.jit_op_eq_slow);
    switch (cs.kind) {
        .fused_add_const_slow => {
            try call_checked(self, cs, arith, &.{
                .ctx, .{ .imm32 = cs.aux2 }, .{ .sp_load32 = -4 }, .{ .imm32 = @intCast(cs.aux) },
            });
            try m.st32(a, C.R.ret, C.R.sp, -4);
            return cold_leave(self, cs);
        },
        .fused_cmp_slow => {
            try call_checked(self, cs, arith, &.{
                .ctx, .{ .imm32 = @intCast(cs.aux) }, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 },
            });
            try m.subi64(a, C.R.sp, 8);
            try m.cmpi32(a, C.R.ret, cs.aux3);
            try m.jcc_to(a, .eq, cs.aux2);
        },
        .fused_cmp_const_slow => {
            try call_checked(self, cs, arith, &.{
                .ctx,
                .{ .imm32 = @truncate(cs.aux) },
                .{ .sp_load32 = -4 },
                .{ .imm32 = @truncate(cs.aux >> 32) },
            });
            try m.subi64(a, C.R.sp, 4);
            try m.cmpi32(a, C.R.ret, cs.aux3);
            try m.jcc_to(a, .eq, cs.aux2);
        },
        .fused_eq_slow => {
            try call_checked(self, cs, eq, &.{ .ctx, .{ .sp_load32 = -8 }, .{ .sp_load32 = -4 } });
            try m.subi64(a, C.R.sp, 8);
            try m.jnz32_to(a, C.R.ret, cs.resume_pos);
            return m.jmp_to(a, cs.aux2);
        },
        .fused_eq_const_slow => {
            try call_checked(self, cs, eq, &.{
                .ctx, .{ .sp_load32 = -4 }, .{ .imm32 = @intCast(cs.aux) },
            });
            try m.subi64(a, C.R.sp, 4);
            try m.jnz32_to(a, C.R.ret, cs.resume_pos);
            return m.jmp_to(a, cs.aux2);
        },
        else => unreachable,
    }
    try m.jmp_to(a, cs.resume_pos);
}

// ---------------------------------------------------------------- unit compilation driver

/// Emits the shared stubs and every unit of backend `C`; the whole emit path is analysed whether
/// or not `C` can execute on the host, so cross-ISA type errors surface everywhere.
pub fn Emitter(C: type) type {
    return struct {
        pub fn run(comp: *C, units: []const UnitSpan) Err!void {
            assert(units.len > 0);
            assert(comp.code.len > 0);
            try comp.emit_shared_stubs();
            for (units) |u| try comp.compile_unit(u);
            assert(comp.a.pos() > 0);
        }
    };
}

/// Binds `compile_units` to backend compiler `C` without repeating a wrapper per ISA file.
pub fn CompileUnit(C: type) type {
    return struct {
        pub fn run(
            gpa: std.mem.Allocator,
            model: *const CompiledModel,
            pool: *const value.ValuePool,
            pcode: ?*const PackedCode,
            schema: ?*const PackedSchema,
            code: []const Inst,
            units: []const UnitSpan,
        ) Err!rt.CodeBuf {
            return compile_units(C, gpa, model, pool, pcode, schema, code, units);
        }
    };
}

/// Shared `compile_units`: builds the backend compiler, emits all units, then maps the bytes
/// through `C.finalize_exec` (null on mmap failure, which yields an empty `CodeBuf`).
pub fn compile_units(
    C: type,
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    units: []const UnitSpan,
) Err!rt.CodeBuf {
    assert(code.len > 0);
    assert(units.len > 0);
    if (comptime !C.arch_supported) return .{};
    const pc_to_off = try gpa.alloc(u32, code.len);
    errdefer gpa.free(pc_to_off);
    @memset(pc_to_off, rt.invalid_pc);

    var comp: C = .{
        .gpa = gpa,
        .model = model,
        .pool = pool,
        .pcode = pcode,
        .schema = schema,
        .code = code,
        .a = C.mac.Asm.init(gpa),
        .pc_to_off = pc_to_off,
    };
    defer comp.deinit();

    try Emitter(C).run(&comp, units);
    const bytes = comp.a.buf.items;
    assert(bytes.len > 0);

    const bs_descs = try jc.build_jit_bitset_descs(gpa, pcode, schema);
    errdefer if (bs_descs.len > 0) gpa.free(bs_descs);

    const mem = C.finalize_exec(bytes) orelse {
        if (bs_descs.len > 0) gpa.free(bs_descs);
        gpa.free(pc_to_off);
        return .{};
    };
    return .{
        .code_ptr = mem.ptr,
        .code_len = mem.len,
        .pc_to_off = pc_to_off,
        .bs_descs = bs_descs,
        .code_src_ptr = @intFromPtr(code.ptr),
        .batch_tramp_off = if (comptime @hasField(C, "batch_tramp_pos"))
            comp.batch_tramp_pos
        else
            rt.invalid_pc,
    };
}

// ---------------------------------------------------------------- Tier-B dispatch

/// Tier-B (action/loop/call) instruction dispatch. `unreachable` for ops the planner never routes
/// here.
pub fn emit_inst_tier_b(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    switch (inst.op) {
        .except_var_begin,
        .except_var_slot,
        .except_var_step,
        .except_var_write,
        .except_var_end,
        => return self.emit_except_var_op(inst, abs_pc, rel),
        .except_step, .except_unwind => {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        },
        .unchanged_var,
        .unchanged_mask,
        .assign_nxt,
        .assign_nxt_set_add,
        .choice_disj,
        .choice_iter_init,
        .choice_iter_bitset,
        .emit_action,
        => return emit_action_op(self, inst, abs_pc, rel),
        .bitset_nxt_upd => if (C.native_bitset_nxt_upd) {
            return emit_action_op(self, inst, abs_pc, rel);
        } else {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        },
        .assign_nxt_in, .choice_powerset_init => {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        },
        .quant_init,
        .quant_init_bitset,
        .iter_push,
        .iter_push_bitset,
        .quant_next,
        .iter_next,
        .choose_next,
        => return self.emit_loop_op(inst, abs_pc, rel),
        .choose_init => if ((inst.flags & 0x40) != 0) {
            const stack_misc = @intFromPtr(&rt.jit_op_stack_misc);
            return self.emit_tier_a_inst_stack(stack_misc, inst, abs_pc);
        } else {
            return self.emit_loop_op(inst, abs_pc, rel);
        },
        .pair_quant_init, .pair_iter_push => if (C.native_pair_loop) {
            return self.emit_pair_loop_init(inst, abs_pc, rel);
        } else {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        },
        .seq_iter_push, .select_idx_next, .sort_begin, .sort_step => {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        },
        .call_def => return self.emit_call_def(inst, abs_pc, rel),
        .eval_enabled => return self.emit_tier_a_eval_enabled(inst, abs_pc),
        .load_or_call_thunk => return self.emit_load_or_call_thunk(inst, abs_pc, rel),
        .ret_thunk => return self.emit_ret_thunk(),
        .ret_def => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc),
        else => unreachable,
    }
}

/// Action-op dispatch (assignment, unchanged, choice and action emission).
pub fn emit_action_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    if (inst.op != .assign_nxt or inst.flags != 0) try self.flush_tos();
    switch (inst.op) {
        .unchanged_var => try self.emit_unchanged_var(inst.a, abs_pc, rel),
        .unchanged_mask => try self.emit_unchanged_mask(inst, abs_pc, rel),
        .assign_nxt => if (inst.flags != 0)
            try self.emit_assign_nxt_rec(inst, abs_pc, rel)
        else
            try self.emit_assign_nxt(inst.a, abs_pc, rel),
        .assign_nxt_set_add => try self.emit_assign_set_add(inst, abs_pc, rel),
        .bitset_nxt_upd => if (C.native_bitset_nxt_upd) {
            try self.emit_bitset_nxt_upd(inst, abs_pc);
        } else {
            unreachable;
        },
        .choice_disj => try self.emit_choice_disj(inst.a, abs_pc),
        .choice_iter_init => try self.emit_choice_iter_init(inst, abs_pc, rel),
        .choice_iter_bitset => try self.emit_choice_iter_bitset(inst, abs_pc, rel),
        .emit_action => try self.emit_emit_action(abs_pc, rel),
        else => unreachable,
    }
}
