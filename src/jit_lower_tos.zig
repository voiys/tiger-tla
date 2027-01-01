//! Cross-ISA lowering of the 2-register TOS cache, cold-stub plumbing and the small slot/branch
//! loaders. Free functions over `self: anytype` (a backend `JitCompiler`); the ISA lives behind
//! `C.mac` / `C.R`, so instruction selection per backend is unchanged and nothing is indirect.
//! The backend exposes these as methods with `pub const flush_tos = lt.flush_tos;`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const mac_a64 = @import("jit_mac_a64.zig");
const mac_x64 = @import("jit_mac_x64.zig");
const rt = @import("jit_rt.zig");

const Inst = general_ir.Inst;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;

// ---------------------------------------------------------------- 2-register TOS cache

/// Spills `depth` cached slots to the stack without changing `tos_depth` (cold-stub entry).
pub fn emit_flush_tos_exact(self: anytype, depth: u8) Err!void {
    const C = @TypeOf(self.*);
    assert(depth <= 2);
    assert(self.code.len > 0);
    switch (depth) {
        0 => {},
        1 => try C.mac.st32_post(&self.a, C.R.tos[0], C.R.sp, 4),
        else => {
            try C.mac.st32(&self.a, C.R.tos[0], C.R.sp, 0);
            try C.mac.st32(&self.a, C.R.tos[1], C.R.sp, 4);
            try C.mac.addi64(&self.a, C.R.sp, 8);
        },
    }
}

/// Reloads `depth` slots into the TOS registers (cold-stub exit); inverse of the exact flush.
pub fn emit_reload_tos_exact(self: anytype, depth: u8) Err!void {
    const C = @TypeOf(self.*);
    assert(depth <= 2);
    assert(self.code.len > 0);
    switch (depth) {
        0 => {},
        1 => try C.mac.ld32_pre(&self.a, C.R.tos[0], C.R.sp, 4),
        else => {
            try C.mac.subi64(&self.a, C.R.sp, 8);
            try C.mac.ld32(&self.a, C.R.tos[0], C.R.sp, 0);
            try C.mac.ld32(&self.a, C.R.tos[1], C.R.sp, 4);
        },
    }
}

pub fn flush_tos(self: anytype) Err!void {
    assert(self.tos_depth <= 2);
    assert(self.code.len > 0);
    try emit_flush_tos_exact(self, self.tos_depth);
    self.tos_depth = 0;
    assert(self.tos_depth == 0);
}

pub fn flush_to_max(self: anytype, max_d: u8) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(max_d <= 2);
    assert(self.code.len > 0);
    if (max_d == 0) return flush_tos(self);
    if (max_d == 1 and self.tos_depth == 2) {
        try C.mac.st32_post(&self.a, C.R.tos[0], C.R.sp, 4);
        try C.mac.mov32(&self.a, C.R.tos[0], C.R.tos[1]);
        self.tos_depth = 1;
    }
    assert(self.tos_depth <= max_d);
}

pub fn tos_push_imm(self: anytype, imm: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(self.code.len > 0);
    try flush_to_max(self, 1);
    assert(self.tos_depth <= 1);
    try C.mac.movi32(&self.a, C.R.tos[self.tos_depth], imm);
    self.tos_depth += 1;
    assert(self.tos_depth <= 2);
}

pub fn tos_push_reg(self: anytype, src: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(src != C.R.tos[0]);
    assert(src != C.R.tos[1]);
    assert(self.code.len > 0);
    try flush_to_max(self, 1);
    try C.mac.mov32(&self.a, C.R.tos[self.tos_depth], src);
    self.tos_depth += 1;
    assert(self.tos_depth <= 2);
}

pub fn tos_load_1(self: anytype, dst: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(dst != C.R.tos[0]);
    assert(dst != C.R.tos[1]);
    assert(self.code.len > 0);
    switch (self.tos_depth) {
        0 => try C.mac.ld32(&self.a, dst, C.R.sp, -4),
        1 => try C.mac.mov32(&self.a, dst, C.R.tos[0]),
        else => try C.mac.mov32(&self.a, dst, C.R.tos[1]),
    }
}

pub fn tos_load_at(self: anytype, dst: anytype, from_top: u8) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(from_top <= 1);
    assert(dst != C.R.tos[0]);
    assert(dst != C.R.tos[1]);
    if (from_top == 0) return tos_load_1(self, dst);
    switch (self.tos_depth) {
        0 => try C.mac.ld32(&self.a, dst, C.R.sp, -8),
        1 => try C.mac.ld32(&self.a, dst, C.R.sp, -4),
        else => try C.mac.mov32(&self.a, dst, C.R.tos[0]),
    }
}

pub fn tos_load_2(self: anytype, lo_dst: anytype, hi_dst: anytype) Err!void {
    assert(self.tos_depth <= 2);
    assert(lo_dst != hi_dst);
    assert(self.code.len > 0);
    try tos_load_at(self, lo_dst, 1);
    try tos_load_at(self, hi_dst, 0);
}

pub fn tos_replace_1(self: anytype, src: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(src != C.R.tos[0]);
    assert(src != C.R.tos[1]);
    assert(self.code.len > 0);
    switch (self.tos_depth) {
        0 => {
            try C.mac.subi64(&self.a, C.R.sp, 4);
            try C.mac.mov32(&self.a, C.R.tos[0], src);
            self.tos_depth = 1;
        },
        1 => try C.mac.mov32(&self.a, C.R.tos[0], src),
        else => try C.mac.mov32(&self.a, C.R.tos[1], src),
    }
}

pub fn tos_replace_1_imm(self: anytype, imm: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(self.code.len > 0);
    if (comptime C.mac.caps.replace_imm_via_w0) {
        try C.mac.movi32(&self.a, C.reg_w0, imm);
        return tos_replace_1(self, C.reg_w0);
    }
    if (self.tos_depth == 0) {
        try C.mac.subi64(&self.a, C.R.sp, 4);
        self.tos_depth = 1;
    }
    try C.mac.movi32(&self.a, C.R.tos[self.tos_depth - 1], imm);
}

pub fn tos_replace_2_with_1(self: anytype, src: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(src != C.R.tos[0]);
    assert(src != C.R.tos[1]);
    assert(self.code.len > 0);
    switch (self.tos_depth) {
        0 => try C.mac.subi64(&self.a, C.R.sp, 8),
        1 => try C.mac.subi64(&self.a, C.R.sp, 4),
        else => {},
    }
    try C.mac.mov32(&self.a, C.R.tos[0], src);
    self.tos_depth = 1;
}

pub fn tos_pop_1_commit(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(self.code.len > 0);
    if (self.tos_depth > 0) {
        self.tos_depth -= 1;
    } else {
        try C.mac.subi64(&self.a, C.R.sp, 4);
    }
}

pub fn tos_pop_2_commit(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth <= 2);
    assert(self.code.len > 0);
    switch (self.tos_depth) {
        0 => try C.mac.subi64(&self.a, C.R.sp, 8),
        1 => try C.mac.subi64(&self.a, C.R.sp, 4),
        else => {},
    }
    self.tos_depth = 0;
}

/// Pushes `w0` straight onto the in-memory stack (TOS cache must be empty).
pub fn emit_stack_push_w0(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth == 0);
    assert(self.code.len > 0);
    try C.mac.st32_post(&self.a, C.reg_w0, C.R.sp, 4);
}

/// Pushes the unpacked cur slot `slot` straight into the next free cached-TOS register.
pub fn emit_load_cur_tos_slot(self: anytype, slot: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth < 2);
    assert(slot < 1 << 20);
    try C.mac.ld32(&self.a, C.R.tos[self.tos_depth], C.R.cur, @as(i32, @intCast(slot)) * 4);
    self.tos_depth += 1;
}

// ---------------------------------------------------------------- cold-stub plumbing

pub fn push_cold(self: anytype, stub: arch.ColdStub) Err!void {
    assert(stub.abs_pc < self.code.len);
    assert(stub.rel_pc < self.unit_len);
    assert(stub.tos_in <= 2);
    assert(stub.tos_out <= 2);
    try self.colds.append(self.gpa, stub);
}

/// Positional `ColdStub` builder: `patch` is a `Miss`, a `.{ .pos, .is_cond }` literal, or a bare
/// conditional position (`u32`); `o` carries the optional resume/aux/TOS payload.
pub fn cold(
    self: anytype,
    kind: arch.ColdKind,
    patch: anytype,
    abs_pc: u32,
    rel_pc: u32,
    o: arch.ColdOpts,
) Err!void {
    const m = arch.as_miss(patch);
    assert(abs_pc < self.code.len);
    assert(rel_pc < self.unit_len);
    try push_cold(self, .{
        .kind = kind,
        .patch_pos = m.pos,
        .is_cond = m.is_cond,
        .abs_pc = abs_pc,
        .rel_pc = rel_pc,
        .resume_pos = o.resume_pos,
        .aux = o.aux,
        .aux2 = o.aux2,
        .aux3 = o.aux3,
        .tos_in = o.tos_in,
        .tos_out = o.tos_out,
    });
}

/// `cold(...)` with the current `tos_depth` as `tos_in` and no payload.
pub fn push_cold_at(
    self: anytype,
    kind: arch.ColdKind,
    patch: anytype,
    abs_pc: u32,
    rel_pc: u32,
) Err!void {
    assert(self.tos_depth <= 2);
    assert(abs_pc < self.code.len);
    assert(rel_pc < self.unit_len);
    try cold(self, kind, patch, abs_pc, rel_pc, .{ .tos_in = self.tos_depth });
}

/// Fills `resume_pos` (when unset) and the TOS depths of the `tier_a_load_var` colds from `start`.
pub fn patch_load_colds(
    self: anytype,
    start: usize,
    resume_pos: u32,
    tos_in: u8,
    tos_out: u8,
) void {
    assert(start <= self.colds.items.len);
    assert(resume_pos > 0);
    assert(tos_in <= 2);
    assert(tos_out <= 2);
    for (self.colds.items[start..]) |*cs| {
        if (cs.kind != .tier_a_load_var) continue;
        if (cs.resume_pos == 0) cs.resume_pos = resume_pos;
        cs.tos_in = tos_in;
        cs.tos_out = tos_out;
    }
}

pub fn push_load_colds(
    self: anytype,
    patches: []const arch.Miss,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
    res_pos: u32,
) Err!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.code.len > 0);
    for (patches) |jp| {
        try cold(self, .tier_a_load_var, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @bitCast(inst),
        });
    }
}

/// Resolves a leaf ValueId in `w0` to its global value (cold `leaf` stub when negative).
pub fn emit_leaf_resolve_w0(self: anytype, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.schema != null);
    const miss = try C.mac.jneg32(&self.a, C.reg_w0);
    try C.mac.ld32_idx(&self.a, C.reg_w0, C.R.gleaf, C.reg_w0, 0);
    try cold(self, .leaf, miss, abs_pc, rel, .{
        .resume_pos = self.a.pos(),
        .tos_in = self.tos_depth,
        .tos_out = self.tos_depth,
    });
}

// ---------------------------------------------------------------- slot loaders

/// Loads 32-bit slot `slot` of `base` into `w0`.
pub fn emit_load_w0_slot(self: anytype, base: anytype, slot: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(slot < 1 << 20);
    assert(self.code.len > 0);
    try C.mac.ld32(&self.a, C.reg_w0, base, @as(i32, @intCast(slot)) * 4);
}

/// Loads slot `w2 + first_slot` of `base` into `w0` (the a64 form clobbers `w2`).
pub fn emit_load_w0_indexed(self: anytype, base: anytype, first_slot: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(first_slot < 1 << 20);
    assert(self.code.len > 0);
    try C.mac.ld32_idx(&self.a, C.reg_w0, base, C.reg_w2, first_slot);
}

/// `reg *= n` (32-bit); emits nothing for `n == 1`.
pub fn emit_scale_reg(self: anytype, reg: anytype, n: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(n >= 1);
    assert(n < 1 << 20);
    if (n != 1) try C.mac.muli32(&self.a, reg, n);
}

/// `dst += src` (32-bit).
pub fn emit_add_regs(self: anytype, dst: anytype, src: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(dst != src);
    assert(self.code.len > 0);
    try C.mac.add32(&self.a, dst, src);
}

/// Branches (patched later by a cold stub) when `w0` is the `none` ValueId.
pub fn emit_jump_if_w0_none(self: anytype) Err!arch.Miss {
    const C = @TypeOf(self.*);
    assert(self.code.len > 0);
    assert(self.a.pos() > 0);
    return C.mac.jnone32(&self.a, C.reg_w0);
}

/// `w0` = bit `inst.b` of cur slot `inst.a`, inverted when `inst.flags != 0`.
pub fn emit_bit_test_slot(self: anytype, inst: Inst) Err!void {
    const C = @TypeOf(self.*);
    assert(inst.b != invalid_u16);
    assert(self.schema != null);
    assert(inst.b < 32);
    try emit_load_w0_slot(self, C.R.cur, inst.a);
    if (inst.b > 0) try C.mac.shri32(&self.a, C.reg_w0, @intCast(inst.b));
    try C.mac.lowbit32(&self.a, C.reg_w0, inst.flags != 0);
}

/// Calls the shared `ensure_nxt_copied` stub unless the nxt row is already materialised.
pub fn emit_ensure_nxt_copied(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.shared_ensure_nxt_pos > 0);
    assert(self.code.len > 0);
    const j_ok = try C.mac.jnz_mem32(&self.a, C.R.ctx, jc.off_ncopied);
    try C.mac.call_to(&self.a, self.shared_ensure_nxt_pos);
    C.mac.bind(&self.a, j_ok);
}

// ---------------------------------------------------------------- bytecode jumps

pub fn emit_jump_to_rel(self: anytype, rel: u32, target: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(target < self.unit_len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    if (target <= rel) {
        try self.emit_step_budget_check();
        try C.mac.jmp_to(&self.a, self.rel_offs.items[target]);
    } else {
        const m = try C.mac.jmp(&self.a);
        try self.jumps.append(self.gpa, .{
            .patch_pos = m.pos,
            .target_rel = target,
            .is_cond = false,
        });
    }
}

/// Conditional bytecode jump; a back edge inverts over the step-budget check plus a plain jump.
pub fn emit_cond_jump_to_rel(self: anytype, cond: arch.Cond, rel: u32, target: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(target < self.unit_len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    if (target <= rel) {
        const skip = try C.mac.jcc(&self.a, cond.invert());
        try self.emit_step_budget_check();
        try C.mac.jmp_to(&self.a, self.rel_offs.items[target]);
        C.mac.bind(&self.a, skip);
    } else {
        const m = try C.mac.jcc(&self.a, cond);
        try self.jumps.append(self.gpa, .{ .patch_pos = m.pos, .target_rel = target });
    }
}

/// Patches every forward jump of the finished unit to its (now known) target.
pub fn patch_unit_jumps(self: anytype) void {
    const C = @TypeOf(self.*);
    assert(self.rel_offs.items.len == self.unit_len);
    for (self.jumps.items) |jp| {
        const dst = self.rel_offs.items[jp.target_rel];
        assert(dst != rt.invalid_pc);
        C.mac.patch(&self.a, .{ .pos = jp.patch_pos, .is_cond = jp.is_cond }, dst);
    }
}

// ---------------------------------------------------------------- peephole fusion dispatch

pub inline fn is_branch_or_guard(inst: Inst, unit_len: u32) bool {
    assert(unit_len > 0);
    assert(unit_len <= general_ir.max_vm_steps);
    return switch (inst.op) {
        .guard_check => true,
        .jmp_false, .jmp_true => inst.a < unit_len,
        else => false,
    };
}

fn try_emit_fused_const_br(
    self: anytype,
    c: @import("value.zig").ValueId,
    op1: Inst,
    op2: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    assert(abs_pc + 2 < self.code.len);
    assert(rel + 2 < self.unit_len);
    if ((op1.op == .eq or op1.op == .ne) and op1.flags == 0) {
        return self.try_emit_fused_eq_const_br(c, op1.op == .eq, op2, abs_pc + 1, rel + 1);
    }
    if (op1.op != .lt and op1.op != .le and op1.op != .gt and op1.op != .ge) return false;
    if (c >= jc.small_int_base and c < jc.small_int_base + jc.small_int_count) {
        try self.emit_fused_cmp_const_br(c, op1.op, op2, abs_pc + 1, rel + 1);
        return true;
    }
    if (@import("value.zig").ValuePool.is_scratch(c)) return false;
    const ce = self.pool.get(c);
    if (ce.tag != .int_v) return false;
    try @import("jit_lower_int.zig").emit_fused_cmp_bigint_const_br(
        self,
        c,
        ce.i,
        op1.op,
        op2,
        abs_pc + 1,
        rel + 1,
    );
    return true;
}

pub fn try_emit_fused(self: anytype, abs_pc: u32, rel: u32) Err!?u32 {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.code.len > 0);
    const op0 = self.code[abs_pc];
    if (rel + 1 >= self.unit_len or self.is_target.items[rel + 1]) return null;
    const op1 = self.code[abs_pc + 1];

    // P1: load_const(small_int) + add/sub
    if (op0.op == .load_const and (op1.op == .add or op1.op == .sub)) {
        const c = self.model.consts[op0.a];
        if (c >= jc.small_int_base and c < jc.small_int_base + jc.small_int_count) {
            try self.emit_fused_add_const(c, op1.op == .add, abs_pc + 1, rel + 1);
            return 1;
        }
    }
    // P5, P8 & P9: packed schema peephole fusions
    if (self.schema != null) {
        if (try self.try_emit_fused_packed(op0, op1, abs_pc, rel)) return 1;
    }
    // P10: mk_tuple(2) + load_* + in_set/not_in_set -> zero-alloc jit_op_pair_in_set
    if (try self.try_emit_fused_pair_in_set(op0, op1, abs_pc, rel)) return 2;
    // P11: constructor + immediate consumer (`mk_record + field_access/eq`, `mk_tuple + eq/assign`)
    if (try @import("jit_lower_ctor.zig").try_emit_fused_ctor(self, op0, op1, abs_pc, rel)) {
        return 1;
    }
    // P4 & P7: load_const(C) + eq/ne/lt/le/gt/ge + jmp_false/jmp_true/guard_check
    if (op0.op == .load_const and rel + 2 < self.unit_len and !self.is_target.items[rel + 2]) {
        const op2 = self.code[abs_pc + 2];
        const c = self.model.consts[op0.a];
        if (is_branch_or_guard(op2, self.unit_len) and
            try try_emit_fused_const_br(self, c, op1, op2, abs_pc, rel))
        {
            return 2;
        }
    }
    // P6: not_op + jmp_false/jmp_true/guard_check
    if (op0.op == .not_op and is_branch_or_guard(op1, self.unit_len)) {
        try self.emit_fused_not_br(op1, abs_pc, rel);
        return 1;
    }
    // P2: lt/le/gt/ge + jmp_false/jmp_true/guard_check
    if ((op0.op == .lt or op0.op == .le or op0.op == .gt or op0.op == .ge) and
        is_branch_or_guard(op1, self.unit_len))
    {
        try self.emit_fused_cmp_br(op0.op, op1, abs_pc, rel);
        return 1;
    }
    // P3: eq/ne + jmp_false/jmp_true/guard_check
    if ((op0.op == .eq or op0.op == .ne) and op0.flags == 0 and
        is_branch_or_guard(op1, self.unit_len))
    {
        try self.emit_fused_eq_br(op0.op == .eq, op1, abs_pc, rel);
        return 1;
    }
    return null;
}

// ---------------------------------------------------------------- ISA-agnostic codegen tests

fn Harness(M: type) type {
    return struct {
        const Self = @This();
        pub const mac = M;
        pub const R = M.R;
        pub const reg_w0: M.Reg = M.R.ret;
        pub const reg_w2: M.Reg = M.R.arg[2];
        gpa: std.mem.Allocator,
        a: M.Asm,
        code: []const Inst,
        schema: ?u8 = 1,
        unit_len: u32 = 4,
        tos_depth: u8 = 0,
        colds: std.ArrayList(arch.ColdStub) = .empty,
        jumps: std.ArrayList(arch.JumpPatch) = .empty,
        rel_offs: std.ArrayList(u32) = .empty,

        fn init(code: []const Inst) Self {
            const gpa = std.testing.allocator;
            return .{ .gpa = gpa, .a = M.Asm.init(gpa), .code = code };
        }

        fn deinit(self: *Self) void {
            self.a.deinit();
            self.colds.deinit(self.gpa);
            self.jumps.deinit(self.gpa);
            self.rel_offs.deinit(self.gpa);
        }

        fn emit_step_budget_check(_: *Self) !void {}
    };
}

fn expect_tos(M: type) !void {
    const code = [_]Inst{.{ .op = .pop }};
    var h = Harness(M).init(&code);
    defer h.deinit();
    var raw = M.Asm.init(std.testing.allocator);
    defer raw.deinit();
    try tos_push_imm(&h, 7);
    try tos_push_imm(&h, 9);
    try flush_tos(&h);
    try tos_replace_1_imm(&h, 5);
    try tos_replace_2_with_1(&h, M.R.arg[1]);
    try std.testing.expectEqual(@as(u8, 1), h.tos_depth);
    const x = M.R;
    if (M == mac_a64) {
        try raw.mov_ri32(x.tos[0], 7);
        try raw.mov_ri32(x.tos[1], 9);
        try raw.str_u32(x.tos[0], x.sp, 0);
        try raw.str_u32(x.tos[1], x.sp, 4);
        try raw.add_ri64(x.sp, x.sp, 8);
        try raw.mov_ri32(x.ret, 5);
        try raw.sub_ri64(x.sp, x.sp, 4);
        try raw.mov_rr32(x.tos[0], x.ret);
        try raw.sub_ri64(x.sp, x.sp, 4);
        try raw.mov_rr32(x.tos[0], x.arg[1]);
    } else {
        try raw.mov_ri32(x.tos[0], 7);
        try raw.mov_ri32(x.tos[1], 9);
        try raw.mov_mr32(x.sp, 0, x.tos[0]);
        try raw.mov_mr32(x.sp, 4, x.tos[1]);
        try raw.alu_ri64(.add, x.sp, 8);
        try raw.alu_ri64(.sub, x.sp, 4);
        try raw.mov_ri32(x.tos[0], 5);
        try raw.alu_ri64(.sub, x.sp, 4);
        try raw.mov_rr32(x.tos[0], x.arg[1]);
    }
    try std.testing.expectEqualSlices(u8, raw.buf.items, h.a.buf.items);
}

fn expect_cold(M: type) !void {
    const code = [_]Inst{.{ .op = .pop }};
    var h = Harness(M).init(&code);
    defer h.deinit();
    try emit_leaf_resolve_w0(&h, 0, 0);
    const after_leaf = h.a.pos();
    try cold(&h, .guard_fail, try M.jmp(&h.a), 0, 1, .{ .aux = 3 });
    try push_cold_at(&h, .err_ret, @as(u32, 4), 0, 2);
    try std.testing.expectEqual(@as(usize, 3), h.colds.items.len);
    try std.testing.expect(h.colds.items[0].kind == .leaf and h.colds.items[0].is_cond);
    try std.testing.expectEqual(after_leaf, h.colds.items[0].resume_pos);
    try std.testing.expect(!h.colds.items[1].is_cond and h.colds.items[1].aux == 3);
    try std.testing.expect(h.colds.items[2].is_cond and h.colds.items[2].patch_pos == 4);
    try emit_jump_to_rel(&h, 0, 2);
    try std.testing.expect(!h.jumps.items[0].is_cond and h.jumps.items[0].target_rel == 2);
}

test "TOS lowering emits the exact raw sequence on a64 and x64 (any host)" {
    try expect_tos(mac_a64);
    try expect_tos(mac_x64);
}

test "cold builder keeps Miss.is_cond exact on a64 and x64 (any host)" {
    try expect_cold(mac_a64);
    try expect_cold(mac_x64);
}
