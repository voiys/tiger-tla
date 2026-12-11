//! Sub-10ms pure-Zig native x86_64 machine-code JIT compiler over `gpu_ir.GpuProgram`.
//!
//! Compiles bit-packed action tapes and predicate tapes (`invariants`, `constraints`,
//! `state_domain`, `implied_actions`) directly to executable x86_64 machine code via
//! `x64_asm.Asm` and `mmap`/`mprotect` with zero external compiler invocation or disk I/O.
//! Shares `aot.Engine`, `aot.Shared`, `aot.Worker`, and `gpu_host_rt.HostRuntime` via
//! `gpu_jit_rt.JitProg` so default-mode `-workers 1` and `-workers N` execute natively.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const aot = @import("aot.zig");
const emit = @import("aot_c_emit.zig");
const x64 = @import("x64_asm.zig");
const jrt = @import("gpu_jit_rt.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = x64.Asm;
const Reg = x64.Reg;
const ExecCtx = jrt.ExecCtx;

pub const supported: bool = jrt.supported;
pub const Error = error{ OutOfMemory, Unsupported };

const max_stack: u32 = 64;
const page_size: usize = jrt.page_size;

const off_sh: i32 = @intCast(@offsetOf(ExecCtx, "sh"));
const off_cur: i32 = @intCast(@offsetOf(ExecCtx, "cur"));
const off_wid: i32 = @intCast(@offsetOf(ExecCtx, "wid"));
const off_os: i32 = @intCast(@offsetOf(ExecCtx, "os"));
const off_oa: i32 = @intCast(@offsetOf(ExecCtx, "oa"));
const off_locals: i32 = @intCast(@offsetOf(ExecCtx, "locals"));
const off_lm: i32 = @intCast(@offsetOf(ExecCtx, "lm"));
const off_lg: i32 = @intCast(@offsetOf(ExecCtx, "lg"));
const off_atv: i32 = @intCast(@offsetOf(ExecCtx, "atv"));
const off_ath: i32 = @intCast(@offsetOf(ExecCtx, "ath"));
const off_emit_cnt: i32 = @intCast(@offsetOf(ExecCtx, "emit_count"));

const off_sh_host_ctx: i32 = @intCast(@offsetOf(aot.Shared, "host_ctx"));
const off_sh_host_eval: i32 = @intCast(@offsetOf(aot.Shared, "host_eval"));

pub fn compile(gpa: Allocator, prog: *const GpuProgram) Error!jrt.JitProg {
    if (comptime !supported) return error.Unsupported;
    assert(prog.vars.len > 0);
    if (!program_supported(prog)) return error.Unsupported;

    const lanes = gpu_ir.kind_lanes(prog.word_kind);
    var c: Compiler = .{
        .gpa = gpa,
        .prog = prog,
        .lanes = lanes,
        .a = Asm.init(gpa),
    };
    defer c.deinit();

    const inv_offs = try gpa.alloc(u32, prog.invariants.len);
    defer gpa.free(inv_offs);
    for (prog.invariants, inv_offs) |inv, *dst| {
        if (inv.fast != null or inv.ops.len == 0) return error.Unsupported;
        dst.* = try c.compile_pred(inv.ops);
    }
    const cons_off: ?u32 = if (prog.constraints) |r| blk: {
        if (prog.constraints_fast != null) return error.Unsupported;
        break :blk try c.compile_pred(r);
    } else null;
    const dom_off: ?u32 = if (!prog.trusted_domains) blk: {
        if (prog.state_domain) |r| break :blk try c.compile_pred(r);
        break :blk null;
    } else null;
    const impl_offs = try gpa.alloc(u32, prog.implied_actions.len);
    defer gpa.free(impl_offs);
    for (prog.implied_actions, impl_offs) |r, *dst| dst.* = try c.compile_pred(r);
    const impl_init_offs = try gpa.alloc(u32, prog.implied_inits.len);
    defer gpa.free(impl_init_offs);
    for (prog.implied_inits, impl_init_offs) |r, *dst| dst.* = try c.compile_pred(r);

    const act_offs = try gpa.alloc(u32, prog.actions.len);
    defer gpa.free(act_offs);
    for (prog.actions, act_offs) |act, *dst| {
        if (act.has_guard_mask or act.compact_len > 0 or
            act.slow_guard != null or act.pop_grid != null)
        {
            return error.Unsupported;
        }
        dst.* = try c.compile_action(act);
    }
    const expand_off = try c.compile_expand_all(act_offs);
    return finalize_code(gpa, prog, lanes, c.a.buf.items, .{
        .expand_off = expand_off,
        .inv_offs = inv_offs,
        .cons_off = cons_off,
        .dom_off = dom_off,
        .impl_offs = impl_offs,
        .impl_init_offs = impl_init_offs,
    });
}

fn program_supported(prog: *const GpuProgram) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (prog.ops.len == 0 or prog.actions.len == 0) return false;
    if (prog.bit_rules.len > 0 or prog.delta_rules.len > 0) return false;
    if (prog.view != null or prog.symmetry != null) return false;
    if (prog.except_invs.len > 0) return false;
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    return true;
}

const FinalOffs = struct {
    expand_off: u32,
    inv_offs: []const u32,
    cons_off: ?u32,
    dom_off: ?u32,
    impl_offs: []const u32,
    impl_init_offs: []const u32,
};

fn finalize_code(
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    bytes: []const u8,
    offs: FinalOffs,
) Error!jrt.JitProg {
    assert(bytes.len > 0);
    assert(lanes >= 1 and lanes <= 8);
    const map_len = std.mem.alignForward(usize, bytes.len, page_size);
    const raw = std.os.linux.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (std.os.linux.errno(raw) != .SUCCESS) return error.Unsupported;
    const ptr: [*]align(page_size) u8 = @ptrFromInt(raw);
    errdefer _ = std.os.linux.munmap(ptr, map_len);
    @memcpy(ptr[0..bytes.len], bytes);
    const mp = std.os.linux.mprotect(ptr, map_len, .{ .READ = true, .EXEC = true });
    if (std.os.linux.errno(mp) != .SUCCESS) return error.Unsupported;

    const base = @intFromPtr(ptr);
    const inv_fns = try offs_to_preds(gpa, base, offs.inv_offs);
    errdefer if (inv_fns.len > 0) gpa.free(inv_fns);
    const impl_fns = try offs_to_preds(gpa, base, offs.impl_offs);
    errdefer if (impl_fns.len > 0) gpa.free(impl_fns);
    const impl_init_fns = try offs_to_preds(gpa, base, offs.impl_init_offs);
    errdefer if (impl_init_fns.len > 0) gpa.free(impl_init_fns);

    return .{
        .code_ptr = ptr,
        .code_len = map_len,
        .prog = prog,
        .lanes = lanes,
        .expand_fn = @ptrFromInt(base + offs.expand_off),
        .inv_fns = inv_fns,
        .cons_fn = if (offs.cons_off) |o| @ptrFromInt(base + o) else null,
        .dom_fn = if (offs.dom_off) |o| @ptrFromInt(base + o) else null,
        .impl_fns = impl_fns,
        .impl_init_fns = impl_init_fns,
    };
}

fn offs_to_preds(gpa: Allocator, base: usize, offs: []const u32) Error![]const jrt.PredFn {
    assert(base != 0);
    if (offs.len == 0) return &.{};
    const out = try gpa.alloc(jrt.PredFn, offs.len);
    for (offs, out) |o, *dst| dst.* = @ptrFromInt(base + o);
    assert(out.len == offs.len);
    return out;
}

const JumpPatch = struct {
    patch_pos: u32,
    target_pc: u32,
};

const TapeCtx = struct {
    ops: []const GpuOp,
    in_h: []i32,
    pc_pos: []u32,
    is_target: []const bool,
    max_h: i32 = 0,
    is_action: bool,
    first_write_pc: u32 = 0,
    pred_uses_locals: bool = false,
    pred_uses_at: bool = false,
    aid: u32 = 0,
    im: u64 = gpu_ir.all_invariants,
    bail_patches: std.ArrayList(u32) = .empty,
    done_patches: std.ArrayList(u32) = .empty,
    jmp_patches: std.ArrayList(JumpPatch) = .empty,
};

const Compiler = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    a: Asm,

    fn deinit(self: *Compiler) void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert(self.prog.vars.len > 0);
        self.a.deinit();
    }

    fn slot_disp(h: u32) i32 {
        assert(h < max_stack);
        assert(h <= 63);
        return @intCast(16 + h * 8);
    }

    fn frame_size(max_h: i32) i32 {
        assert(max_h >= 0 and max_h <= max_stack);
        const raw: usize = 16 + @as(usize, @intCast(max_h)) * 8;
        const aligned = std.mem.alignForward(usize, raw, 16) + 8;
        assert(aligned % 16 == 8);
        return @intCast(aligned);
    }

    fn load_slot(self: *Compiler, dst: Reg, h: u32) Error!void {
        assert(h < max_stack);
        try self.a.mov_rm64(dst, .rsp, slot_disp(h));
        assert(self.a.pos() > 0);
    }

    fn store_slot(self: *Compiler, h: u32, src: Reg) Error!void {
        assert(h < max_stack);
        try self.a.mov_mr64(.rsp, slot_disp(h), src);
        assert(self.a.pos() > 0);
    }

    fn emit_bail_jcc(self: *Compiler, t: *TapeCtx, cc: x64.Cc) Error!void {
        assert(t.ops.len > 0);
        const p = try self.a.jcc_rel32(cc);
        try t.bail_patches.append(self.gpa, p);
        assert(t.bail_patches.items.len > 0);
    }

    fn emit_bail_jmp(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0);
        const p = try self.a.jmp_rel32();
        try t.bail_patches.append(self.gpa, p);
        assert(t.bail_patches.items.len > 0);
    }

    fn emit_done_jmp(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0);
        const p = try self.a.jmp_rel32();
        try t.done_patches.append(self.gpa, p);
        assert(t.done_patches.items.len > 0);
    }

    fn emit_as_bool(self: *Compiler, t: *TapeCtx, reg: Reg) Error!void {
        assert(t.ops.len > 0);
        try self.a.alu_ri64(.cmp, reg, 1);
        try self.emit_bail_jcc(t, .a);
        assert(self.a.pos() > 0);
    }

    fn emit_as_int(self: *Compiler, t: *TapeCtx, reg: Reg, tmp: Reg) Error!void {
        assert(reg != tmp);
        try self.a.movsx_r64_r32(tmp, reg);
        try self.a.alu_rr64(.cmp, reg, tmp);
        try self.emit_bail_jcc(t, .ne);
        assert(self.a.pos() > 0);
    }

    fn compile_expand_all(self: *Compiler, act_offs: []const u32) Error!u32 {
        assert(act_offs.len > 0);
        const start = self.a.pos();
        try self.a.push_r(.rbx);
        try self.a.mov_rr64(.rbx, .rdi);
        var fail_patches: std.ArrayList(u32) = .empty;
        defer fail_patches.deinit(self.gpa);
        for (act_offs) |off| {
            try self.a.mov_rr64(.rdi, .rbx);
            const cpos = try self.a.call_rel32();
            self.a.patch_rel32(cpos, off);
            try self.a.test_rr32(.rax, .rax);
            try fail_patches.append(self.gpa, try self.a.jcc_rel32(.ne));
        }
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        const done_pos = self.a.pos();
        for (fail_patches.items) |p| self.a.patch_rel32(p, done_pos);
        try self.a.pop_r(.rbx);
        try self.a.ret();
        assert(self.a.pos() > start);
        return start;
    }

    fn compile_pred(self: *Compiler, range: ir.Range) Error!u32 {
        assert(range.len > 0);
        const ops = slice_ops(self.prog, range) orelse return error.Unsupported;
        const in_h = try self.gpa.alloc(i32, ops.len + 1);
        defer self.gpa.free(in_h);
        const pc_pos = try self.gpa.alloc(u32, ops.len + 1);
        defer self.gpa.free(pc_pos);
        const is_tgt = try mark_jump_targets(self.gpa, ops);
        defer self.gpa.free(is_tgt);
        const pflags = scan_pred_flags(ops);
        var t: TapeCtx = .{
            .ops = ops,
            .in_h = in_h,
            .pc_pos = pc_pos,
            .is_target = is_tgt,
            .is_action = false,
            .pred_uses_locals = pflags.uses_locals,
            .pred_uses_at = pflags.uses_at,
        };
        defer t.bail_patches.deinit(self.gpa);
        defer t.done_patches.deinit(self.gpa);
        defer t.jmp_patches.deinit(self.gpa);
        try analyze_tape(&t);
        if (t.in_h[ops.len] >= 0 and t.in_h[ops.len] != 1) return error.Unsupported;

        const start = self.a.pos();
        const fsz = frame_size(t.max_h);
        try self.emit_prologue(&t, fsz);
        try self.emit_tape_body(&t);
        t.pc_pos[ops.len] = self.a.pos();
        if (t.in_h[ops.len] == 1) {
            try self.load_slot(.rax, 0);
            try self.emit_as_bool(&t, .rax);
            try self.a.mov_mr32(.r14, 0, .rax);
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            try self.emit_done_jmp(&t);
        }
        try self.emit_epilogue(&t, fsz, 1);
        assert(self.a.pos() > start);
        return start;
    }

    fn compile_action(self: *Compiler, act: gpu_ir.GpuAction) Error!u32 {
        assert(act.ops.len > 0);
        const ops = slice_ops(self.prog, act.ops) orelse return error.Unsupported;
        const in_h = try self.gpa.alloc(i32, ops.len + 1);
        defer self.gpa.free(in_h);
        const pc_pos = try self.gpa.alloc(u32, ops.len + 1);
        defer self.gpa.free(pc_pos);
        const is_tgt = try mark_jump_targets(self.gpa, ops);
        defer self.gpa.free(is_tgt);
        var t: TapeCtx = .{
            .ops = ops,
            .in_h = in_h,
            .pc_pos = pc_pos,
            .is_target = is_tgt,
            .is_action = true,
            .first_write_pc = compute_first_write_pc(ops),
            .aid = act.action_id,
            .im = act.inv_mask,
        };
        defer t.bail_patches.deinit(self.gpa);
        defer t.done_patches.deinit(self.gpa);
        defer t.jmp_patches.deinit(self.gpa);
        try analyze_tape(&t);

        const start = self.a.pos();
        const fsz = frame_size(t.max_h);
        try self.emit_prologue(&t, fsz);
        try self.emit_tape_body(&t);
        t.pc_pos[ops.len] = self.a.pos();
        if (t.first_write_pc == ops.len) try self.emit_zero_action_ctx();
        try self.emit_action_tail_check(&t);
        try self.emit_epilogue(&t, fsz, emit.status_bail);
        assert(self.a.pos() > start);
        return start;
    }

    fn emit_zero_action_ctx(self: *Compiler) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        for (0..self.lanes) |ln| {
            const d: i32 = @intCast(ln * 8);
            try self.a.mov_mr64(.rbx, off_os + d, .rax);
            try self.a.mov_mr64(.rbx, off_oa + d, .rax);
        }
        try self.a.mov_mr64(.rbx, off_lm, .rax);
        try self.a.mov_mr64(.rbx, off_lg, .rax);
        try self.a.mov_mr32(.rbx, off_ath, .rax);
        try self.a.mov_mr32(.rbx, off_emit_cnt, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_prologue(self: *Compiler, t: *const TapeCtx, fsz: i32) Error!void {
        assert(fsz >= 24 and @mod(fsz, 16) == 8);
        try self.a.push_r(.rbx);
        try self.a.push_r(.r12);
        if (!t.is_action) {
            try self.a.push_r(.r13);
            try self.a.push_r(.r14);
        }
        try self.a.mov_rr64(.rbx, .rdi);
        if (t.is_action) {
            try self.a.mov_rm64(.r12, .rbx, off_cur);
        } else {
            try self.a.mov_rr64(.r12, .rsi);
            try self.a.mov_rr64(.r13, .rdx);
            try self.a.mov_rr64(.r14, .rcx);
            if (t.pred_uses_locals or t.pred_uses_at) {
                try self.a.alu_rr32(.xor_op, .rax, .rax);
                if (t.pred_uses_locals) try self.a.mov_mr64(.rbx, off_lm, .rax);
                if (t.pred_uses_at) try self.a.mov_mr32(.rbx, off_ath, .rax);
            }
        }
        try self.a.alu_ri64(.sub, .rsp, fsz);
        assert(self.a.pos() > 0);
    }

    fn emit_action_tail_check(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.is_action);
        try self.a.cmp_mi8(.rbx, off_emit_cnt, 0);
        const j_emitted = try self.a.jcc_rel32(.ne);
        try self.a.mov_rm64(.rax, .rbx, off_lg);
        for (0..self.lanes) |ln| {
            try self.a.alu_rm64(.or_op, .rax, .rbx, off_oa + @as(i32, @intCast(ln * 8)));
        }
        try self.a.test_rr64(.rax, .rax);
        try self.emit_bail_jcc(t, .ne);
        self.a.patch_rel32(j_emitted, self.a.pos());
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        try self.emit_done_jmp(t);
        assert(t.done_patches.items.len > 0);
    }

    fn emit_epilogue(self: *Compiler, t: *TapeCtx, fsz: i32, bail_code: u32) Error!void {
        assert(fsz >= 24);
        const bail_pos = self.a.pos();
        for (t.bail_patches.items) |p| self.a.patch_rel32(p, bail_pos);
        try self.a.mov_ri32(.rax, bail_code);
        const done_pos = self.a.pos();
        for (t.done_patches.items) |p| self.a.patch_rel32(p, done_pos);
        for (t.jmp_patches.items) |jp| self.a.patch_rel32(jp.patch_pos, t.pc_pos[jp.target_pc]);
        try self.a.alu_ri64(.add, .rsp, fsz);
        if (!t.is_action) {
            try self.a.pop_r(.r14);
            try self.a.pop_r(.r13);
        }
        try self.a.pop_r(.r12);
        try self.a.pop_r(.rbx);
        try self.a.ret();
        assert(self.a.pos() > bail_pos);
    }

    fn emit_tape_body(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0);
        var i: usize = 0;
        while (i < t.ops.len) {
            t.pc_pos[i] = self.a.pos();
            if (t.is_action and i == t.first_write_pc) try self.emit_zero_action_ctx();
            const ih = t.in_h[i];
            if (ih < 0) {
                i += 1;
                continue;
            }
            const h: u32 = @intCast(ih);
            const adv = try self.try_emit_fused(t, i, h);
            if (adv > 0) {
                i += adv;
                continue;
            }
            try self.emit_op(t, t.ops[i], h);
            i += 1;
        }
        assert(self.a.pos() > 0);
    }

    fn can_fuse(t: *const TapeCtx, next_i: usize) bool {
        assert(t.ops.len > 0);
        if (next_i >= t.ops.len or t.is_target[next_i]) return false;
        if (t.is_action and next_i == t.first_write_pc) return false;
        return t.in_h[next_i] >= 0;
    }

    fn try_emit_fused(self: *Compiler, t: *TapeCtx, i: usize, h: u32) Error!usize {
        assert(i < t.ops.len);
        if (!can_fuse(t, i + 1)) return 0;
        const op0 = t.ops[i];
        const op1 = t.ops[i + 1];
        switch (op0) {
            .push => |v| return try self.try_fuse_push(t, i, h, v, op1),
            .read_bit => |bit| if (is_branch_op(op1)) {
                try self.emit_fused_read_bit_br(t, bit, op1);
                return 2;
            },
            .eq => if (is_branch_op(op1)) {
                try self.load_slot(.rax, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.emit_branch_cc(t, op1, .e);
                return 2;
            },
            .int_cmp => |cmp| if (is_branch_op(op1)) {
                try self.load_slot(.rax, h - 2);
                try self.emit_as_int(t, .rax, .rdx);
                try self.load_slot(.rcx, h - 1);
                try self.emit_as_int(t, .rcx, .rdx);
                try self.a.alu_rr32(.cmp, .rax, .rcx);
                try self.emit_branch_cc(t, op1, cmp_cc(cmp));
                return 2;
            },
            .test_mask_any, .test_mask_none => if (is_branch_op(op1)) {
                try self.emit_fused_mask_br(t, op0, op1);
                return 2;
            },
            else => {},
        }
        return 0;
    }

    fn try_fuse_push(
        self: *Compiler,
        t: *TapeCtx,
        i: usize,
        h: u32,
        v: u64,
        op1: GpuOp,
    ) Error!usize {
        assert(i + 1 < t.ops.len);
        switch (op1) {
            .seq_index => |r| {
                if (try self.try_emit_const_seq_index(t, r, v, h)) return 2;
                return 0;
            },
            .eq => {
                try self.load_slot(.rax, h - 1);
                try self.emit_cmp_u64_imm(.rax, v);
                if (can_fuse(t, i + 2) and is_branch_op(t.ops[i + 2])) {
                    try self.emit_branch_cc(t, t.ops[i + 2], .e);
                    return 3;
                }
                try self.a.setcc(.e, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(h - 1, .rax);
                return 2;
            },
            .int_cmp => |cmp| {
                const sv: i64 = @bitCast(v);
                const iv = std.math.cast(i32, sv) orelse return 0;
                try self.load_slot(.rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                try self.a.alu_ri32(.cmp, .rax, iv);
                if (can_fuse(t, i + 2) and is_branch_op(t.ops[i + 2])) {
                    try self.emit_branch_cc(t, t.ops[i + 2], cmp_cc(cmp));
                    return 3;
                }
                try self.a.setcc(cmp_cc(cmp), .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(h - 1, .rax);
                return 2;
            },
            else => return 0,
        }
    }

    fn try_emit_const_seq_index(
        self: *Compiler,
        t: *TapeCtx,
        r: ir.SequenceRead,
        idx_v: u64,
        h: u32,
    ) Error!bool {
        assert(h < max_stack);
        if (r.layout >= self.prog.sequences.len) return false;
        const seq = self.prog.sequences[r.layout];
        const sv: i64 = @bitCast(idx_v);
        const iv = std.math.cast(i32, sv) orelse return false;
        if (iv < 1 or @as(u64, @intCast(iv)) > seq.capacity) return false;
        const idx0: u32 = @intCast(iv - 1);
        const stride: u32 = if (seq.stride == 0) seq.first.width else seq.stride;
        const off: u32 = @as(u32, seq.first.offset) + idx0 * stride;
        if (off > std.math.maxInt(u16)) return false;
        var ef = seq.first;
        ef.offset = @intCast(off);
        try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
        try self.load_slot(.rax, h);
        try self.a.mov_ri64(.rcx, seq.capacity);
        try self.a.alu_rr64(.cmp, .rax, .rcx);
        try self.emit_bail_jcc(t, .a);
        try self.a.mov_ri64(.rcx, @intCast(iv));
        try self.a.alu_rr64(.cmp, .rax, .rcx);
        try self.emit_bail_jcc(t, .b);
        try self.emit_read_field(t, .{ .field = ef, .source = r.source }, h);
        assert(self.a.pos() > 0);
        return true;
    }

    fn emit_cmp_u64_imm(self: *Compiler, reg: Reg, v: u64) Error!void {
        assert(reg != .rcx);
        const sv: i64 = @bitCast(v);
        if (std.math.cast(i32, sv)) |imm| {
            try self.a.alu_ri64(.cmp, reg, imm);
        } else {
            try self.a.mov_ri64(.rcx, v);
            try self.a.alu_rr64(.cmp, reg, .rcx);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_fused_read_bit_br(self: *Compiler, t: *TapeCtx, bit: u16, br: GpuOp) Error!void {
        assert(is_branch_op(br));
        if (bit >= self.prog.total_bits) return self.emit_bail_jmp(t);
        const ln: i32 = @intCast((bit >> 6) * 8);
        const sh: u6 = @truncate(bit);
        try self.a.mov_rm64(.rax, .r12, ln);
        if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
        try self.a.test_ri32(.rax, 1);
        try self.emit_branch_cc(t, br, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_fused_mask_br(self: *Compiler, t: *TapeCtx, op: GpuOp, br: GpuOp) Error!void {
        assert(is_branch_op(br));
        const m: WordVal = switch (op) {
            .test_mask_any => |w| w,
            .test_mask_none => |w| w,
            else => unreachable,
        };
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        for (0..self.lanes) |ln| {
            if (m[ln] == 0) continue;
            try self.a.mov_rm64(.rcx, .r12, @intCast(ln * 8));
            try self.a.mov_ri64(.rdx, m[ln]);
            try self.a.alu_rr64(.and_op, .rcx, .rdx);
            try self.a.alu_rr64(.or_op, .rax, .rcx);
        }
        try self.a.test_rr64(.rax, .rax);
        const cc: x64.Cc = if (op == .test_mask_any) .ne else .e;
        try self.emit_branch_cc(t, br, cc);
        assert(self.a.pos() > 0);
    }

    fn emit_branch_cc(self: *Compiler, t: *TapeCtx, br: GpuOp, cc_true: x64.Cc) Error!void {
        assert(is_branch_op(br));
        switch (br) {
            .jump_if_true => |tgt| {
                const p = try self.a.jcc_rel32(cc_true);
                try t.jmp_patches.append(self.gpa, .{ .patch_pos = p, .target_pc = tgt });
            },
            .jump_if_false => |tgt| {
                const p = try self.a.jcc_rel32(invert_cc(cc_true));
                try t.jmp_patches.append(self.gpa, .{ .patch_pos = p, .target_pc = tgt });
            },
            .guard_bail_if_false => {
                const j_ok = try self.a.jcc_rel32(cc_true);
                try self.a.alu_rr32(.xor_op, .rax, .rax);
                try self.emit_done_jmp(t);
                self.a.patch_rel32(j_ok, self.a.pos());
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h <= max_stack);
        assert(t.ops.len > 0);
        switch (op) {
            .push, .drop, .dup, .load_local, .store_local, .at, .save_at => {
                try self.emit_stack_op(t, op, h);
            },
            .eq, .bool_not, .int_cmp, .int_in_range, .int_in_bit_mask, .int_in_slice => {
                try self.emit_logic_op(t, op, h);
            },
            .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
                try self.emit_arith_op(t, op, h);
            },
            .set_union, .set_inter, .set_diff, .set_subseteq, .set_card => {
                try self.emit_set_op(op, h);
            },
            .set_bit_test, .set_add_int, .set_rem_int => |dom| {
                try self.emit_set_elem_op(t, op, dom, h);
            },
            .read_bit, .read_next_bit, .read_field => try self.emit_read_op(t, op, h),
            .test_mask_any, .test_mask_all, .test_mask_none => try self.emit_mask_test(op, h),
            .jump, .jump_if_false, .jump_if_true, .guard_bail_if_false, .bail => {
                try self.emit_ctrl_op(t, op, h);
            },
            .seq_len,
            .seq_head,
            .seq_index,
            .seq_tail,
            .seq_append,
            .seq_copy,
            .fcn_index,
            .except_update,
            .lut_lookup,
            .patch_bit_set_dyn,
            => try self.emit_helper_op(t, op, h),
            .assign_field,
            .patch_field,
            .or_bit,
            .clear_bit,
            .patch_bit_set,
            .patch_bit_clear,
            .unchanged,
            .copy_unchanged,
            .mark_assigned,
            .write_zero_mask,
            .emit_state,
            .emit_state_mult,
            .host_eval_scalar,
            .host_write_place,
            => try self.emit_write_op(t, op, h),
            else => return error.Unsupported,
        }
    }

    fn emit_stack_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .push => |v| {
                try self.a.mov_ri64(.rax, v);
                try self.store_slot(h, .rax);
            },
            .drop => {},
            .dup => {
                try self.load_slot(.rax, h - 1);
                try self.store_slot(h, .rax);
            },
            .load_local => |slot| {
                try self.a.mov_rm64(.rax, .rbx, off_lm);
                try self.a.mov_ri64(.rcx, @as(u64, 1) << slot);
                try self.a.test_rr64(.rax, .rcx);
                try self.emit_bail_jcc(t, .e);
                try self.a.mov_rm64(.rax, .rbx, off_locals + @as(i32, slot) * 8);
                try self.store_slot(h, .rax);
            },
            .store_local => |slot| {
                try self.load_slot(.rax, h - 1);
                try self.a.mov_mr64(.rbx, off_locals + @as(i32, slot) * 8, .rax);
                try self.a.mov_ri64(.rcx, @as(u64, 1) << slot);
                try self.a.alu_mr64(.or_op, .rbx, off_lm, .rcx);
            },
            .at => {
                try self.a.cmp_mi8(.rbx, off_ath, 0);
                try self.emit_bail_jcc(t, .e);
                try self.a.mov_rm64(.rax, .rbx, off_atv);
                try self.store_slot(h, .rax);
            },
            .save_at => {
                try self.load_slot(.rax, h - 1);
                try self.a.mov_mr64(.rbx, off_atv, .rax);
                try self.a.mov_mi32(.rbx, off_ath, 1);
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_logic_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .eq => {
                try self.load_slot(.rax, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.a.setcc(.e, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(h - 2, .rax);
            },
            .bool_not => {
                try self.load_slot(.rax, h - 1);
                try self.emit_as_bool(t, .rax);
                try self.a.alu_ri64(.xor_op, .rax, 1);
                try self.store_slot(h - 1, .rax);
            },
            .int_cmp => |cmp| {
                try self.load_slot(.rax, h - 2);
                try self.emit_as_int(t, .rax, .rdx);
                try self.load_slot(.rcx, h - 1);
                try self.emit_as_int(t, .rcx, .rdx);
                try self.a.alu_rr32(.cmp, .rax, .rcx);
                const cc: x64.Cc = switch (cmp) {
                    .eq => .e,
                    .ne => .ne,
                    .lt => .l,
                    .le => .le,
                    .gt => .g,
                    .ge => .ge,
                };
                try self.a.setcc(cc, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(h - 2, .rax);
            },
            .int_in_range => |r| {
                try self.load_slot(.rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                try self.a.alu_ri32(.cmp, .rax, r.lo);
                try self.a.setcc(.ge, .rcx);
                try self.a.alu_ri32(.cmp, .rax, r.hi);
                try self.a.setcc(.le, .rdx);
                try self.a.movzx_r32_r8(.rcx, .rcx);
                try self.a.movzx_r32_r8(.rdx, .rdx);
                try self.a.alu_rr32(.and_op, .rcx, .rdx);
                try self.store_slot(h - 1, .rcx);
            },
            .int_in_bit_mask => |m| try self.emit_int_in_bit_mask(t, m, h),
            .int_in_slice => |r| try self.emit_int_in_slice(t, r, h),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_int_in_bit_mask(self: *Compiler, t: *TapeCtx, m: ir.IntMask, h: u32) Error!void {
        assert(h >= 1);
        try self.load_slot(.rax, h - 1);
        try self.emit_as_int(t, .rax, .rdx);
        try self.a.mov_ri64(.rdx, @bitCast(@as(i64, m.base)));
        try self.a.alu_rr64(.sub, .rax, .rdx);
        try self.a.alu_ri64(.cmp, .rax, 64);
        const j_oob = try self.a.jcc_rel32(.ae);
        try self.a.mov_rr64(.rcx, .rax);
        try self.a.mov_ri64(.rax, m.mask);
        try self.a.shr_cl64(.rax);
        try self.a.alu_ri32(.and_op, .rax, 1);
        const j_end = try self.a.jmp_rel32();
        self.a.patch_rel32(j_oob, self.a.pos());
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        self.a.patch_rel32(j_end, self.a.pos());
        try self.store_slot(h - 1, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_int_in_slice(self: *Compiler, t: *TapeCtx, r: ir.Range, h: u32) Error!void {
        assert(h >= 1);
        const vals = self.prog.values;
        if (r.start > vals.len or r.len > vals.len - r.start) return self.emit_bail_jmp(t);
        if (r.len <= 8) {
            try self.load_slot(.rax, h - 1);
            try self.emit_as_int(t, .rax, .rdx);
            var hits: [8]u32 = undefined;
            var nh: usize = 0;
            for (vals[r.start..][0..r.len]) |code| {
                const s: i64 = @bitCast(code);
                const iv = std.math.cast(i32, s) orelse return self.emit_bail_jmp(t);
                try self.a.alu_ri32(.cmp, .rax, iv);
                hits[nh] = try self.a.jcc_rel32(.e);
                nh += 1;
            }
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            const j_end = try self.a.jmp_rel32();
            const hit_pos = self.a.pos();
            for (hits[0..nh]) |p| self.a.patch_rel32(p, hit_pos);
            try self.a.mov_ri32(.rax, 1);
            self.a.patch_rel32(j_end, self.a.pos());
            try self.store_slot(h - 1, .rax);
            return;
        }
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, r.start);
        try self.a.mov_ri32(.rdx, r.len);
        try self.load_slot(.rcx, h - 1);
        try self.a.lea64(.r8, .rsp, slot_disp(h - 1));
        try self.a.call_abs(@intFromPtr(&jrt.jit_int_in_slice));
        try self.a.test_rr32(.rax, .rax);
        try self.emit_bail_jcc(t, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_arith_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .int_add, .int_sub, .int_mul => {
                try self.load_slot(.rax, h - 2);
                try self.emit_as_int(t, .rax, .rdx);
                try self.load_slot(.rcx, h - 1);
                try self.emit_as_int(t, .rcx, .rdx);
                switch (op) {
                    .int_add => try self.a.alu_rr64(.add, .rax, .rcx),
                    .int_sub => try self.a.alu_rr64(.sub, .rax, .rcx),
                    .int_mul => try self.a.imul_rr64(.rax, .rcx),
                    else => unreachable,
                }
                try self.emit_as_int(t, .rax, .rdx);
                try self.store_slot(h - 2, .rax);
            },
            .int_neg => {
                try self.load_slot(.rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                try self.a.neg_r64(.rax);
                try self.emit_as_int(t, .rax, .rdx);
                try self.store_slot(h - 1, .rax);
            },
            .int_div_floor, .int_mod => {
                try self.load_slot(.rdi, h - 2);
                try self.load_slot(.rsi, h - 1);
                try self.a.lea64(.rdx, .rsp, slot_disp(h - 2));
                const fn_ptr = if (op == .int_div_floor)
                    @intFromPtr(&jrt.jit_int_div_floor)
                else
                    @intFromPtr(&jrt.jit_int_mod);
                try self.a.call_abs(fn_ptr);
                try self.a.test_rr32(.rax, .rax);
                try self.emit_bail_jcc(t, .ne);
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_set_op(self: *Compiler, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .set_union => {
                try self.load_slot(.rax, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.alu_rr64(.or_op, .rax, .rcx);
                try self.store_slot(h - 2, .rax);
            },
            .set_inter => {
                try self.load_slot(.rax, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.alu_rr64(.and_op, .rax, .rcx);
                try self.store_slot(h - 2, .rax);
            },
            .set_diff => {
                try self.load_slot(.rax, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.not_r64(.rcx);
                try self.a.alu_rr64(.and_op, .rax, .rcx);
                try self.store_slot(h - 2, .rax);
            },
            .set_subseteq => {
                try self.load_slot(.rax, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.not_r64(.rcx);
                try self.a.test_rr64(.rax, .rcx);
                try self.a.setcc(.e, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(h - 2, .rax);
            },
            .set_card => {
                try self.load_slot(.rdi, h - 1);
                try self.a.call_abs(@intFromPtr(&jrt.jit_popcnt64));
                try self.store_slot(h - 1, .rax);
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_set_elem_op(
        self: *Compiler,
        t: *TapeCtx,
        op: GpuOp,
        dom: ir.IntRange,
        h: u32,
    ) Error!void {
        assert(h >= 2);
        try self.load_slot(.rax, h - 1);
        try self.emit_as_int(t, .rax, .rdx);
        if (op == .set_bit_test) {
            try self.a.mov_ri64(.rdx, @bitCast(@as(i64, dom.lo)));
            try self.a.alu_rr64(.sub, .rax, .rdx);
            try self.a.alu_ri64(.cmp, .rax, 64);
            const j_oob = try self.a.jcc_rel32(.ae);
            try self.a.mov_rr64(.rcx, .rax);
            try self.load_slot(.rax, h - 2);
            try self.a.shr_cl64(.rax);
            try self.a.alu_ri32(.and_op, .rax, 1);
            const j_end = try self.a.jmp_rel32();
            self.a.patch_rel32(j_oob, self.a.pos());
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            self.a.patch_rel32(j_end, self.a.pos());
            try self.store_slot(h - 2, .rax);
            return;
        }
        // `set_add_int` / `set_rem_int`: verify element in `dom.lo..dom.hi` (and width <= 64).
        try self.a.alu_ri32(.cmp, .rax, dom.lo);
        try self.emit_bail_jcc(t, .l);
        try self.a.alu_ri32(.cmp, .rax, dom.hi);
        try self.emit_bail_jcc(t, .g);
        try self.a.mov_ri64(.rdx, @bitCast(@as(i64, dom.lo)));
        try self.a.alu_rr64(.sub, .rax, .rdx);
        try self.a.alu_ri64(.cmp, .rax, 64);
        try self.emit_bail_jcc(t, .ae);
        try self.a.mov_rr64(.rcx, .rax);
        try self.a.mov_ri32(.rdx, 1);
        try self.a.shl_cl64(.rdx);
        try self.load_slot(.rax, h - 2);
        if (op == .set_add_int) {
            try self.a.alu_rr64(.or_op, .rax, .rdx);
        } else {
            try self.a.not_r64(.rdx);
            try self.a.alu_rr64(.and_op, .rax, .rdx);
        }
        try self.store_slot(h - 2, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_read_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h < max_stack);
        switch (op) {
            .read_bit => |bit| {
                if (bit >= self.prog.total_bits) return self.emit_bail_jmp(t);
                const ln: i32 = @intCast((bit >> 6) * 8);
                const sh: u6 = @truncate(bit);
                try self.a.mov_rm64(.rax, .r12, ln);
                if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
                try self.a.alu_ri32(.and_op, .rax, 1);
                try self.store_slot(h, .rax);
            },
            .read_next_bit => |bit| {
                if (bit >= self.prog.total_bits) return self.emit_bail_jmp(t);
                const ln: i32 = @intCast((bit >> 6) * 8);
                const sh: u6 = @truncate(bit);
                if (t.is_action) {
                    try self.a.mov_rm64(.rax, .rbx, off_oa + ln);
                    if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
                    try self.a.test_ri32(.rax, 1);
                    try self.emit_bail_jcc(t, .e);
                    try self.a.mov_rm64(.rax, .rbx, off_os + ln);
                } else {
                    try self.a.test_rr64(.r13, .r13);
                    try self.emit_bail_jcc(t, .e);
                    try self.a.mov_rm64(.rax, .r13, ln);
                }
                if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
                try self.a.alu_ri32(.and_op, .rax, 1);
                try self.store_slot(h, .rax);
            },
            .read_field => |r| try self.emit_read_field(t, r, h),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_read_field(self: *Compiler, t: *TapeCtx, r: ir.FieldRead, h: u32) Error!void {
        const f = r.field;
        assert(h < max_stack);
        if (@as(u32, f.offset) + f.width > self.prog.total_bits or f.width > 64) {
            return self.emit_bail_jmp(t);
        }
        if (f.width == 0) {
            try self.a.alu_rr32(.xor_op, .rax, .rax);
        } else {
            const base_reg: Reg = if (r.source == .current) .r12 else blk: {
                if (t.is_action) {
                    try self.emit_check_oa_field(t, f.offset, f.width);
                    try self.a.lea64(.r8, .rbx, off_os);
                    break :blk .r8;
                }
                try self.a.test_rr64(.r13, .r13);
                try self.emit_bail_jcc(t, .e);
                break :blk .r13;
            };
            const ln: i32 = @intCast((f.offset >> 6) * 8);
            const sh: u6 = @truncate(f.offset);
            try self.a.mov_rm64(.rax, base_reg, ln);
            if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
            if (@as(u32, sh) + f.width > 64) {
                const rem: u6 = @intCast(64 - @as(u32, sh));
                try self.a.mov_rm64(.rcx, base_reg, ln + 8);
                try self.a.shift_ri64(.shl, .rcx, rem);
                try self.a.alu_rr64(.or_op, .rax, .rcx);
            }
            if (f.width < 64) {
                const m = ir.mask64(f.width);
                if (m <= 0x7fff_ffff) {
                    try self.a.alu_ri64(.and_op, .rax, @intCast(m));
                } else {
                    try self.a.mov_ri64(.rcx, m);
                    try self.a.alu_rr64(.and_op, .rax, .rcx);
                }
            }
        }
        if (f.max_code < ir.mask64(f.width)) {
            try self.a.mov_ri64(.rcx, f.max_code);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .a);
        }
        if (f.int_base) |base| {
            try self.a.mov_ri64(.rcx, 0xffff_ffff);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .a);
            if (base != 0) {
                try self.a.mov_ri64(.rcx, @bitCast(@as(i64, base)));
                try self.a.alu_rr64(.add, .rax, .rcx);
            }
            try self.emit_as_int(t, .rax, .rdx);
        }
        try self.store_slot(h, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_check_oa_field(self: *Compiler, t: *TapeCtx, off: u16, wd: u8) Error!void {
        assert(wd > 0 and wd <= 64);
        const ln: i32 = @intCast((off >> 6) * 8);
        const sh: u6 = @truncate(off);
        const m = ir.mask64(wd);
        const lo_m = m << sh;
        try self.a.mov_rm64(.rax, .rbx, off_oa + ln);
        try self.a.mov_ri64(.rcx, lo_m);
        try self.a.alu_rr64(.and_op, .rax, .rcx);
        try self.a.alu_rr64(.cmp, .rax, .rcx);
        try self.emit_bail_jcc(t, .ne);
        if (@as(u32, sh) + wd > 64) {
            const rem: u6 = @intCast(64 - @as(u32, sh));
            const hi_m = m >> rem;
            try self.a.mov_rm64(.rax, .rbx, off_oa + ln + 8);
            try self.a.mov_ri64(.rcx, hi_m);
            try self.a.alu_rr64(.and_op, .rax, .rcx);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .ne);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_mask_test(self: *Compiler, op: GpuOp, h: u32) Error!void {
        assert(h < max_stack);
        const m: WordVal = switch (op) {
            .test_mask_any => |w| w,
            .test_mask_all => |w| w,
            .test_mask_none => |w| w,
            else => unreachable,
        };
        if (op == .test_mask_any or op == .test_mask_none) {
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            for (0..self.lanes) |ln| {
                if (m[ln] == 0) continue;
                try self.a.mov_rm64(.rcx, .r12, @intCast(ln * 8));
                try self.a.mov_ri64(.rdx, m[ln]);
                try self.a.alu_rr64(.and_op, .rcx, .rdx);
                try self.a.alu_rr64(.or_op, .rax, .rcx);
            }
            try self.a.test_rr64(.rax, .rax);
            try self.a.setcc(if (op == .test_mask_any) .ne else .e, .rax);
            try self.a.movzx_r32_r8(.rax, .rax);
            try self.store_slot(h, .rax);
            return;
        }
        // `test_mask_all`: `(cur[ln] & m[ln]) == m[ln]` for every non-zero lane.
        var fails: [8]u32 = undefined;
        var nf: usize = 0;
        for (0..self.lanes) |ln| {
            if (m[ln] == 0) continue;
            try self.a.mov_rm64(.rcx, .r12, @intCast(ln * 8));
            try self.a.mov_ri64(.rdx, m[ln]);
            try self.a.alu_rr64(.and_op, .rcx, .rdx);
            try self.a.alu_rr64(.cmp, .rcx, .rdx);
            fails[nf] = try self.a.jcc_rel32(.ne);
            nf += 1;
        }
        try self.a.mov_ri32(.rax, 1);
        const j_end = try self.a.jmp_rel32();
        const fail_pos = self.a.pos();
        for (fails[0..nf]) |p| self.a.patch_rel32(p, fail_pos);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        self.a.patch_rel32(j_end, self.a.pos());
        try self.store_slot(h, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_ctrl_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .jump => |tgt| {
                const p = try self.a.jmp_rel32();
                try t.jmp_patches.append(self.gpa, .{ .patch_pos = p, .target_pc = tgt });
            },
            .jump_if_false, .jump_if_true => |tgt| {
                try self.load_slot(.rax, h - 1);
                try self.emit_as_bool(t, .rax);
                try self.a.test_rr32(.rax, .rax);
                const cc: x64.Cc = if (op == .jump_if_false) .e else .ne;
                const p = try self.a.jcc_rel32(cc);
                try t.jmp_patches.append(self.gpa, .{ .patch_pos = p, .target_pc = tgt });
            },
            .guard_bail_if_false => {
                try self.load_slot(.rax, h - 1);
                try self.emit_as_bool(t, .rax);
                try self.a.test_rr32(.rax, .rax);
                const j_ok = try self.a.jcc_rel32(.ne);
                try self.a.alu_rr32(.xor_op, .rax, .rax);
                try self.emit_done_jmp(t);
                self.a.patch_rel32(j_ok, self.a.pos());
            },
            .bail => try self.emit_bail_jmp(t),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_src_ptr(self: *Compiler, t: *TapeCtx, src: ir.StateSource, dst: Reg) Error!u32 {
        assert(t.ops.len > 0);
        if (src == .current) {
            try self.a.mov_rr64(dst, .r12);
            return 0;
        }
        if (t.is_action) {
            try self.a.lea64(dst, .rbx, off_os);
            return 1;
        }
        try self.a.test_rr64(.r13, .r13);
        try self.emit_bail_jcc(t, .e);
        try self.a.mov_rr64(dst, .r13);
        assert(self.a.pos() > 0);
        return 0;
    }

    fn emit_helper_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .seq_len, .seq_head, .seq_index, .fcn_index, .seq_tail, .seq_copy, .seq_append => {
                try self.emit_seq_fcn_helper(t, op, h);
            },
            .except_update => |lay| {
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, lay);
                try self.load_slot(.rdx, h - 2);
                try self.load_slot(.rcx, h - 1);
                try self.a.call_abs(@intFromPtr(&jrt.jit_except_update));
            },
            .lut_lookup => |r| {
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, r.start);
                try self.a.mov_ri32(.rdx, r.len);
                try self.load_slot(.rcx, h - 1);
                try self.a.lea64(.r8, .rsp, slot_disp(h - 1));
                try self.a.call_abs(@intFromPtr(&jrt.jit_lut_lookup));
            },
            .patch_bit_set_dyn => {
                try self.a.mov_rr64(.rdi, .rbx);
                try self.load_slot(.rsi, h - 1);
                try self.a.call_abs(@intFromPtr(&jrt.jit_patch_bit_set_dyn));
            },
            else => unreachable,
        }
        try self.a.test_rr32(.rax, .rax);
        try self.emit_bail_jcc(t, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_seq_fcn_helper(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .seq_len => |r| {
                if (r.layout >= self.prog.sequences.len) return self.emit_bail_jmp(t);
                const seq = self.prog.sequences[r.layout];
                try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
                try self.load_slot(.rax, h);
                try self.a.mov_ri64(.rcx, seq.capacity);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.emit_bail_jcc(t, .a);
                try self.a.alu_rr32(.xor_op, .rax, .rax);
            },
            .seq_head => |r| {
                if (r.layout >= self.prog.sequences.len) return self.emit_bail_jmp(t);
                const seq = self.prog.sequences[r.layout];
                try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
                try self.load_slot(.rax, h);
                try self.a.test_rr64(.rax, .rax);
                try self.emit_bail_jcc(t, .e);
                try self.a.mov_ri64(.rcx, seq.capacity);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.emit_bail_jcc(t, .a);
                try self.emit_read_field(t, .{ .field = seq.first, .source = r.source }, h);
                try self.a.alu_rr32(.xor_op, .rax, .rax);
            },
            .seq_index, .fcn_index => {
                const src = if (op == .seq_index) op.seq_index.source else op.fcn_index.source;
                const lay = if (op == .seq_index) op.seq_index.layout else op.fcn_index.layout;
                const check_oa = try self.emit_src_ptr(t, src, .rsi);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rdx, lay);
                try self.a.mov_ri32(.rcx, check_oa);
                try self.load_slot(.r8, h - 1);
                try self.a.lea64(.r9, .rsp, slot_disp(h - 1));
                const fp = if (op == .seq_index)
                    @intFromPtr(&jrt.jit_seq_index)
                else
                    @intFromPtr(&jrt.jit_fcn_index);
                try self.a.call_abs(fp);
            },
            .seq_tail, .seq_copy => |sw| {
                const check_oa = try self.emit_src_ptr(t, sw.from.source, .rsi);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rdx, sw.from.layout);
                try self.a.mov_ri32(.rcx, sw.to);
                try self.a.mov_ri32(.r8, check_oa);
                try self.a.mov_ri32(.r9, @intFromBool(sw.patch));
                const fp = if (op == .seq_tail)
                    @intFromPtr(&jrt.jit_seq_tail)
                else
                    @intFromPtr(&jrt.jit_seq_copy);
                try self.a.call_abs(fp);
            },
            .seq_append => |sw| {
                const check_oa = try self.emit_src_ptr(t, sw.from.source, .rsi);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rdx, sw.from.layout);
                try self.a.mov_ri32(.rcx, sw.to);
                try self.load_slot(.r8, h - 1);
                const flags: u32 = check_oa | (@as(u32, @intFromBool(sw.patch)) << 1);
                try self.a.mov_ri32(.r9, flags);
                try self.a.call_abs(@intFromPtr(&jrt.jit_seq_append));
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_write_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .assign_field => |f| try self.emit_write_field(t, f, h, false),
            .patch_field => |f| try self.emit_write_field(t, f, h, true),
            .or_bit => |b| try self.emit_const_bit(t, b, 1, false),
            .clear_bit => |b| try self.emit_const_bit(t, b, 0, false),
            .patch_bit_set => |b| try self.emit_const_bit(t, b, 1, true),
            .patch_bit_clear => |b| try self.emit_const_bit(t, b, 0, true),
            .unchanged => |m| try self.emit_unchanged(t, m),
            .copy_unchanged => |cu| {
                try self.emit_unchanged(t, cu.mask);
                try self.a.mov_ri64(.rcx, cu.logical);
                try self.a.alu_mr64(.or_op, .rbx, off_lg, .rcx);
            },
            .mark_assigned => |a| {
                try self.a.mov_ri64(.rcx, @as(u64, 1) << a);
                try self.a.alu_mr64(.or_op, .rbx, off_lg, .rcx);
            },
            .write_zero_mask => |m| try self.emit_write_zero_mask(t, m),
            .emit_state => try self.emit_emit_state(t, null),
            .emit_state_mult => try self.emit_emit_state(t, h - 1),
            .host_eval_scalar => |rid| try self.emit_host_call(t, rid, h),
            .host_write_place => |rid| try self.emit_host_call(t, rid, null),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_write_field(self: *Compiler, t: *TapeCtx, f: ir.Field, h: u32, patch: bool) Error!void {
        assert(h >= 1);
        if (@as(u32, f.offset) + f.width > self.prog.total_bits or f.width > 64) {
            return self.emit_bail_jmp(t);
        }
        try self.load_slot(.rax, h - 1);
        if (f.int_base) |base| {
            try self.emit_as_int(t, .rax, .rdx);
            if (base != 0) {
                try self.a.mov_ri64(.rcx, @bitCast(@as(i64, base)));
                try self.a.alu_rr64(.sub, .rax, .rcx);
            }
            try self.a.test_rr64(.rax, .rax);
            try self.emit_bail_jcc(t, .l);
        }
        const limit = @min(f.max_code, ir.mask64(f.width));
        if (limit < std.math.maxInt(u64)) {
            try self.a.mov_ri64(.rcx, limit);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .a);
        }
        if (f.width > 0) {
            const ln: usize = f.offset >> 6;
            const sh: u6 = @truncate(f.offset);
            const m = ir.mask64(f.width);
            const lo_m = m << sh;
            if ((lo_m & ~self.prog.state_mask[ln]) != 0) return self.emit_bail_jmp(t);
            try self.a.mov_rr64(.rsi, .rax);
            if (sh > 0) try self.a.shift_ri64(.shl, .rsi, sh);
            try self.emit_write_lane(t, ln, lo_m, .rsi, patch);
            if (@as(u32, sh) + f.width > 64) {
                const rem: u6 = @intCast(64 - @as(u32, sh));
                const hi_m = m >> rem;
                if ((hi_m & ~self.prog.state_mask[ln + 1]) != 0) return self.emit_bail_jmp(t);
                try self.a.mov_rr64(.rsi, .rax);
                try self.a.shift_ri64(.shr, .rsi, rem);
                try self.emit_write_lane(t, ln + 1, hi_m, .rsi, patch);
            }
        }
        if (f.assignment) |a| {
            try self.a.mov_ri64(.rcx, @as(u64, 1) << a);
            try self.a.alu_mr64(.or_op, .rbx, off_lg, .rcx);
        }
        assert(self.a.pos() > 0);
    }

    /// Writes masked value `val_reg` into `os[ln]` / `oa[ln]` (clobbers `rcx`, `rdx`, `r8`, `r9`).
    fn emit_write_lane(
        self: *Compiler,
        t: *TapeCtx,
        ln: usize,
        mask: u64,
        val_reg: Reg,
        patch: bool,
    ) Error!void {
        assert(ln < self.lanes and mask != 0);
        const d: i32 = @intCast(ln * 8);
        try self.a.mov_ri64(.rcx, mask);
        try self.a.mov_rm64(.rdx, .rbx, off_oa + d);
        try self.a.alu_rr64(.and_op, .rdx, .rcx);
        if (patch) {
            try self.a.alu_rr64(.cmp, .rdx, .rcx);
            try self.emit_bail_jcc(t, .ne);
        } else {
            try self.a.mov_rr64(.r8, .rdx);
            try self.a.alu_rr64(.and_op, .r8, val_reg);
            try self.a.mov_rm64(.r9, .rbx, off_os + d);
            try self.a.alu_rr64(.and_op, .r9, .rdx);
            try self.a.alu_rr64(.cmp, .r8, .r9);
            try self.emit_bail_jcc(t, .ne);
        }
        try self.a.mov_rr64(.r8, .rcx);
        try self.a.not_r64(.r8);
        try self.a.mov_rm64(.r9, .rbx, off_os + d);
        try self.a.alu_rr64(.and_op, .r9, .r8);
        try self.a.mov_rr64(.rdx, val_reg);
        try self.a.alu_rr64(.and_op, .rdx, .rcx);
        try self.a.alu_rr64(.or_op, .r9, .rdx);
        try self.a.mov_mr64(.rbx, off_os + d, .r9);
        try self.a.alu_mr64(.or_op, .rbx, off_oa + d, .rcx);
        assert(self.a.pos() > 0);
    }

    fn emit_const_bit(self: *Compiler, t: *TapeCtx, bit: u16, val: u1, patch: bool) Error!void {
        assert(t.is_action);
        if (bit >= self.prog.total_bits) return self.emit_bail_jmp(t);
        const ln: usize = bit >> 6;
        const sh: u6 = @truncate(bit);
        const m: u64 = @as(u64, 1) << sh;
        if ((m & ~self.prog.state_mask[ln]) != 0) return self.emit_bail_jmp(t);
        try self.a.mov_ri64(.rsi, if (val == 1) m else 0);
        try self.emit_write_lane(t, ln, m, .rsi, patch);
        assert(ln < self.lanes);
    }

    fn emit_unchanged(self: *Compiler, t: *TapeCtx, mask: WordVal) Error!void {
        assert(t.is_action);
        for (0..self.lanes) |ln| {
            if (mask[ln] == 0) continue;
            if ((mask[ln] & ~self.prog.state_mask[ln]) != 0) return self.emit_bail_jmp(t);
            try self.a.mov_rm64(.rsi, .r12, @intCast(ln * 8));
            try self.emit_write_lane(t, ln, mask[ln], .rsi, false);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_write_zero_mask(self: *Compiler, t: *TapeCtx, mask: WordVal) Error!void {
        assert(t.is_action);
        for (0..self.lanes) |ln| {
            if (mask[ln] == 0) continue;
            if ((mask[ln] & ~self.prog.state_mask[ln]) != 0) return self.emit_bail_jmp(t);
            try self.a.alu_rr32(.xor_op, .rsi, .rsi);
            try self.emit_write_lane(t, ln, mask[ln], .rsi, false);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_emit_state(self: *Compiler, t: *TapeCtx, mult_slot: ?u32) Error!void {
        assert(t.is_action);
        for (0..self.lanes) |ln| {
            try self.a.mov_rm64(.rax, .rbx, off_oa + @as(i32, @intCast(ln * 8)));
            try self.a.mov_ri64(.rcx, self.prog.state_mask[ln]);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .ne);
        }
        if (self.prog.required_assignments != 0) {
            try self.a.mov_rm64(.rax, .rbx, off_lg);
            try self.a.mov_ri64(.rcx, self.prog.required_assignments);
            try self.a.alu_rr64(.and_op, .rax, .rcx);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .ne);
        }
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, t.aid);
        try self.a.mov_ri64(.rdx, t.im);
        if (mult_slot) |ms| {
            try self.load_slot(.rcx, ms);
        } else {
            try self.a.mov_ri32(.rcx, 1);
        }
        const fast_cand = self.prog.trusted_domains and self.prog.constraints == null and
            self.prog.implied_actions.len == 0;
        const cand_fn: usize = if (fast_cand) switch (self.lanes) {
            1 => @intFromPtr(&jrt.jit_emit_cand_fast_1),
            2 => @intFromPtr(&jrt.jit_emit_cand_fast_2),
            4 => @intFromPtr(&jrt.jit_emit_cand_fast_4),
            8 => @intFromPtr(&jrt.jit_emit_cand_fast_8),
            else => unreachable,
        } else switch (self.lanes) {
            1 => @intFromPtr(&jrt.jit_emit_cand_1),
            2 => @intFromPtr(&jrt.jit_emit_cand_2),
            4 => @intFromPtr(&jrt.jit_emit_cand_4),
            8 => @intFromPtr(&jrt.jit_emit_cand_8),
            else => unreachable,
        };
        try self.a.call_abs(cand_fn);
        try self.a.test_rr32(.rax, .rax);
        const j_ok = try self.a.jcc_rel32(.e);
        try self.emit_done_jmp(t);
        self.a.patch_rel32(j_ok, self.a.pos());
        try self.a.alu_mi32(.add, .rbx, off_emit_cnt, 1);
        assert(self.a.pos() > 0);
    }

    fn emit_host_call(self: *Compiler, t: *TapeCtx, rid: u16, out_slot: ?u32) Error!void {
        assert(rid < self.prog.host_regions.len);
        try self.a.mov_rm64(.r10, .rbx, off_sh);
        try self.a.mov_rm64(.r11, .r10, off_sh_host_eval);
        try self.a.test_rr64(.r11, .r11);
        try self.emit_bail_jcc(t, .e);
        try self.a.mov_rm64(.rdi, .r10, off_sh_host_ctx);
        try self.a.mov_rm32(.rsi, .rbx, off_wid);
        try self.a.mov_ri32(.rdx, rid);
        try self.a.mov_rr64(.rcx, .r12);
        if (out_slot) |slot| {
            try self.a.alu_rr32(.xor_op, .r8, .r8);
            try self.a.alu_rr32(.xor_op, .r9, .r9);
            try self.a.lea64(.rax, .rsp, slot_disp(slot));
            try self.a.mov_mr64(.rsp, 0, .rax);
        } else {
            try self.a.lea64(.r8, .rbx, off_os);
            try self.a.lea64(.r9, .rbx, off_oa);
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            try self.a.mov_mr64(.rsp, 0, .rax);
        }
        try self.a.call_r(.r11);
        try self.a.test_rr32(.rax, .rax);
        try self.emit_bail_jcc(t, .ne);
        assert(self.a.pos() > 0);
    }
};

fn invert_cc(cc: x64.Cc) x64.Cc {
    const raw: u4 = @intFromEnum(cc);
    assert(raw != 0xA and raw != 0xB);
    return @enumFromInt(raw ^ 1);
}

fn cmp_cc(cmp: ir.IntCmp) x64.Cc {
    assert(@intFromEnum(cmp) <= @intFromEnum(ir.IntCmp.ge));
    return switch (cmp) {
        .eq => .e,
        .ne => .ne,
        .lt => .l,
        .le => .le,
        .gt => .g,
        .ge => .ge,
    };
}

fn is_branch_op(op: GpuOp) bool {
    const tag = @intFromEnum(op);
    assert(tag < 128);
    return op == .jump_if_false or op == .jump_if_true or op == .guard_bail_if_false;
}

fn jump_target_of(op: GpuOp) ?u32 {
    const tag = @intFromEnum(op);
    assert(tag < 128);
    return switch (op) {
        .jump, .jump_if_false, .jump_if_true => |tgt| tgt,
        else => null,
    };
}

fn mark_jump_targets(gpa: Allocator, ops: []const GpuOp) Error![]bool {
    assert(ops.len > 0);
    const flags = try gpa.alloc(bool, ops.len + 1);
    @memset(flags, false);
    for (ops) |op| {
        if (jump_target_of(op)) |tgt| {
            if (tgt <= ops.len) flags[tgt] = true;
        }
    }
    assert(flags.len == ops.len + 1);
    return flags;
}

const PredFlags = struct { uses_locals: bool = false, uses_at: bool = false };

fn scan_pred_flags(ops: []const GpuOp) PredFlags {
    assert(ops.len > 0);
    var out: PredFlags = .{};
    for (ops) |op| {
        switch (op) {
            .load_local, .store_local => out.uses_locals = true,
            .at, .save_at => out.uses_at = true,
            else => {},
        }
    }
    assert(ops.len <= std.math.maxInt(u32));
    return out;
}

fn is_pure_guard_op(op: GpuOp) bool {
    const tag = @intFromEnum(op);
    assert(tag < 128);
    return switch (op) {
        .push,
        .drop,
        .dup,
        .eq,
        .bool_not,
        .int_cmp,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .int_add,
        .int_sub,
        .int_mul,
        .int_div_floor,
        .int_mod,
        .int_neg,
        .set_union,
        .set_inter,
        .set_diff,
        .set_subseteq,
        .set_card,
        .set_bit_test,
        .set_add_int,
        .set_rem_int,
        .read_bit,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        .lut_lookup,
        .jump,
        .jump_if_false,
        .jump_if_true,
        .guard_bail_if_false,
        .bail,
        => true,
        .read_field => |r| r.source == .current,
        .seq_len, .seq_head, .seq_index => |r| r.source == .current,
        .fcn_index => |r| r.source == .current,
        else => false,
    };
}

fn compute_first_write_pc(ops: []const GpuOp) u32 {
    assert(ops.len > 0);
    var k: u32 = 0;
    while (k < ops.len and is_pure_guard_op(ops[k])) : (k += 1) {}
    var changed = true;
    while (changed and k > 0) {
        changed = false;
        for (ops[0..k], 0..) |op, i| {
            if (jump_target_of(op)) |tgt| {
                if (tgt > k) {
                    k = @intCast(i);
                    changed = true;
                    break;
                }
            }
        }
        if (changed) continue;
        for (ops[k..]) |op| {
            if (jump_target_of(op)) |tgt| {
                if (tgt < k) {
                    k = tgt;
                    changed = true;
                    break;
                }
            }
        }
    }
    assert(k <= ops.len);
    return k;
}

fn slice_ops(prog: *const GpuProgram, r: ir.Range) ?[]const GpuOp {
    assert(r.len > 0);
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return null;
    assert(r.start + r.len <= prog.ops.len);
    return prog.ops[r.start..][0..r.len];
}

const StackEff = struct { pop: u8, push: u8 };

fn stack_effect(op: GpuOp) StackEff {
    const e: StackEff = switch (op) {
        .push,
        .load_local,
        .read_bit,
        .read_next_bit,
        .read_field,
        .pop_count,
        .pop_rule,
        .seq_len,
        .seq_head,
        .at,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        .host_eval_scalar,
        => .{ .pop = 0, .push = 1 },
        .dup => .{ .pop = 1, .push = 2 },
        .drop,
        .store_local,
        .save_at,
        .jump_if_false,
        .jump_if_true,
        .guard_bail_if_false,
        .assign_field,
        .patch_field,
        .patch_bit_set_dyn,
        .seq_append,
        .emit_state_mult,
        => .{ .pop = 1, .push = 0 },
        .eq,
        .int_cmp,
        .int_add,
        .int_sub,
        .int_mul,
        .int_div_floor,
        .int_mod,
        .set_union,
        .set_inter,
        .set_diff,
        .set_subseteq,
        .set_bit_test,
        .set_add_int,
        .set_rem_int,
        => .{ .pop = 2, .push = 1 },
        .bool_not,
        .int_neg,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .set_card,
        .seq_index,
        .fcn_index,
        .lut_lookup,
        => .{ .pop = 1, .push = 1 },
        .except_update => .{ .pop = 2, .push = 0 },
        else => .{ .pop = 0, .push = 0 },
    };
    assert(e.pop <= 2 and e.push <= 2);
    return e;
}

fn merge_h(t: *TapeCtx, target: u32, h: i32) Error!void {
    assert(target <= t.ops.len);
    assert(h >= 0 and h <= max_stack);
    if (t.in_h[target] < 0) {
        t.in_h[target] = h;
    } else if (t.in_h[target] != h) {
        return error.Unsupported;
    }
}

fn analyze_tape(t: *TapeCtx) Error!void {
    assert(t.ops.len > 0);
    @memset(t.in_h, -1);
    t.in_h[0] = 0;
    for (t.ops, 0..) |op, i| {
        const h = t.in_h[i];
        if (h < 0) continue;
        if (h > t.max_h) t.max_h = h;
        const e = stack_effect(op);
        if (h < e.pop) return error.Unsupported;
        const nh = h - @as(i32, e.pop) + @as(i32, e.push);
        if (nh > max_stack) return error.Unsupported;
        if (nh > t.max_h) t.max_h = nh;
        switch (op) {
            .jump => |tgt| {
                if (tgt <= i or tgt > t.ops.len) return error.Unsupported;
                try merge_h(t, tgt, nh);
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (tgt <= i or tgt > t.ops.len) return error.Unsupported;
                try merge_h(t, tgt, nh);
                try merge_h(t, @intCast(i + 1), nh);
            },
            .bail => {},
            .loop_int,
            .loop_idx,
            .loop_set_bit,
            .loop_end,
            .pop_count,
            .pop_rule,
            .bool_pop_grid,
            => return error.Unsupported,
            else => try merge_h(t, @intCast(i + 1), nh),
        }
    }
    assert(t.max_h <= max_stack);
}

const pipeline = @import("pipeline.zig");
const types = @import("types.zig");

fn check_parity(
    tla_src: []const u8,
    cfg_src: []const u8,
    expect_status: types.CheckStatus,
) !void {
    const gpa = std.testing.allocator;
    var io_t: std.Io.Threaded = .init_single_threaded;
    defer io_t.deinit();
    var res_auto = pipeline.check_buffers(gpa, io_t.io(), tla_src, cfg_src, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer res_auto.deinit(gpa);
    var res_gen = pipeline.check_buffers(gpa, io_t.io(), tla_src, cfg_src, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer res_gen.deinit(gpa);
    try std.testing.expectEqual(expect_status, res_auto.status);
    try std.testing.expectEqual(res_gen.status, res_auto.status);
    try std.testing.expectEqual(res_gen.distinct, res_auto.distinct);
    try std.testing.expectEqual(res_gen.generated, res_auto.generated);
    try std.testing.expectEqual(res_gen.depth, res_auto.depth);
}

test "gpu_jit_x64: composite witness multiplicity parity" {
    const tla =
        \\---- MODULE JitWitness ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES f, s
        \\Init == f = [k \in {1, 2} |-> 0] /\ s = {}
        \\Next ==
        \\  \/ /\ \E x \in {1, 2, 3} : x > f[1]
        \\     /\ f' = [f EXCEPT ![1] = IF f[1] < 2 THEN f[1] + 1 ELSE 0]
        \\     /\ s' = s \cup {f[1]}
        \\  \/ /\ f' = [f EXCEPT ![2] = IF f[2] < 2 THEN f[2] + 1 ELSE 0]
        \\     /\ UNCHANGED s
        \\Inv == f[1] \in 0..2 /\ f[2] \in 0..2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_parity(tla, cfg, .ok);
}

test "gpu_jit_x64: mixed-mode RECURSIVE host region parity" {
    const tla =
        \\---- MODULE JitHostRec ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES x, log
        \\RECURSIVE SumTo(_)
        \\SumTo(n) == IF n <= 0 THEN 0 ELSE n + SumTo(n - 1)
        \\Init == x = 0 /\ log = <<>>
        \\Next ==
        \\  /\ x < 4
        \\  /\ x' = x + 1
        \\  /\ log' = IF x > 1 THEN <<SumTo(x)>> ELSE log
        \\Inv == Len(log) <= 1 /\ (Len(log) = 1 => log[1] <= 6)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try check_parity(tla, cfg, .ok);
}

test "gpu_jit_x64: invariant violation and deadlock fallback" {
    const tla_inv =
        \\---- MODULE JitInvFail ----
        \\EXTENDS Integers
        \\VARIABLES f
        \\Init == f = [k \in {1, 2} |-> 0]
        \\Next == f' = [f EXCEPT ![1] = (f[1] + 1) % 4]
        \\Bad == f[1] < 3
        \\====
    ;
    try check_parity(tla_inv, "INIT Init\nNEXT Next\nINVARIANT Bad\n", .invariant);

    const tla_dl =
        \\---- MODULE JitDeadlock ----
        \\EXTENDS Integers
        \\VARIABLES f
        \\Init == f = [k \in {1, 2} |-> 0]
        \\Next == f[1] < 2 /\ f' = [f EXCEPT ![1] = f[1] + 1]
        \\====
    ;
    try check_parity(tla_dl, "INIT Init\nNEXT Next\n", .deadlock);
}

test "gpu_jit_x64: StateConstraint filtering parity" {
    const tla =
        \\---- MODULE JitCons ----
        \\EXTENDS Integers
        \\VARIABLES f
        \\Init == f = [k \in {1, 2} |-> 0]
        \\Next == \E k \in {1, 2} : f' = [f EXCEPT ![k] = f[k] + 1]
        \\Cons == f[1] <= 3 /\ f[2] <= 3
        \\Inv == f[1] + f[2] <= 7
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    try check_parity(tla, cfg, .ok);
}
