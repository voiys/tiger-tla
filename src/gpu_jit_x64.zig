//! Sub-10ms pure-Zig native x86_64 machine-code JIT compiler over `gpu_ir.GpuProgram`.
//!
//! Compiles bit-packed action tapes and predicate tapes (`invariants`, `constraints`,
//! `state_domain`, `implied_actions`) directly to executable x86_64 machine code via
//! `x64_asm.Asm` and `mmap`/`mprotect`. Tape/rule/write/seq/sym lowering lives in
//! `gpu_jit_lower_*` via `gpu_jit_mac_x64`.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower_read = @import("gpu_jit_lower_read.zig");
const lower_rules = @import("gpu_jit_lower_rules.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");
const lower_sym = @import("gpu_jit_lower_sym.zig");
const M = @import("gpu_jit_mac_x64.zig");
const x64 = @import("x64_asm.zig");
const exec_mem = @import("jit_exec_mem.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = x64.Asm;
const Reg = x64.Reg;
const FinalOffs = common.FinalOffs;
const Patch = M.Patch;

pub const supported: bool =
    builtin.target.cpu.arch == .x86_64 and builtin.target.os.tag == .linux;
pub const Error = common.Error;

const max_stack = common.max_stack;

pub fn compile(gpa: Allocator, prog: *const GpuProgram) Error!jrt.JitProg {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    return compile_with_sym(gpa, prog, null);
}

/// Driver hooks for `common.compile_program`.
pub const new_compiler = Compiler.init;

pub fn action_declined(act: gpu_ir.GpuAction) bool {
    assert(act.ops.len > 0 or act.pop_grid != null);
    assert(act.entry <= act.ops.len);
    return act.pop_grid != null;
}

pub fn compile_with_sym(
    gpa: Allocator,
    prog: *const GpuProgram,
    sym_override: ?*const jrt.JitSym,
) Error!jrt.JitProg {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    return common.compile_program(@This(), gpa, prog, sym_override);
}

pub fn program_decline_reason(prog: *const GpuProgram) ?[]const u8 {
    return common.base_program_decline_reason("x86_64 JIT: ", prog);
}

/// Driver hook for `common.compile_program`.
pub fn finalize_code(
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    bytes: []const u8,
    sym_plan: ?jrt.JitSym,
    offs: FinalOffs,
) Error!jrt.JitProg {
    assert(bytes.len > 0);
    assert(lanes >= 1);
    assert(lanes <= 8);
    const mem = exec_mem.map_linux_exec(bytes) orelse return error.Unsupported;
    errdefer exec_mem.free_linux_exec_mem(mem.ptr, mem.len);
    return common.link_prog(gpa, prog, lanes, mem.ptr[0..mem.len], sym_plan, offs);
}

pub const JumpPatch = struct {
    patch_pos: u32,
    target_pc: u32,
};

pub const TapeCtx = struct {
    ops: []const GpuOp,
    in_h: []i32,
    pc_pos: []u32,
    is_target: []const bool,
    max_h: i32 = 0,
    is_action: bool,
    entry: u32 = 0,
    first_write_pc: u32 = 0,
    pred_uses_locals: bool = false,
    pred_uses_at: bool = false,
    aid: u32 = 0,
    im: u64 = gpu_ir.all_invariants,
    skip_cons: bool = false,
    /// 2-register TOS cache (`r10`, `r11`): logical stack slot index per register, or `-1`.
    cache_slot: [2]i32 = .{ -1, -1 },
    bail_patches: std.ArrayList(u32) = .empty,
    done_patches: std.ArrayList(u32) = .empty,
    jmp_patches: std.ArrayList(JumpPatch) = .empty,

    pub fn reject(self: *const TapeCtx, reason: []const u8) error{Unsupported} {
        assert(reason.len > 0);
        assert(self.ops.len > 0);
        assert(self.entry <= self.ops.len);
        return error.Unsupported;
    }
};

pub const SymRegs = struct {
    active: usize,
    state_in_regs: bool,
    best: [4]Reg,
    cand: [4]Reg,
    state: [4]Reg,
    saved: [6]Reg,
    saved_len: usize,

    pub fn for_active(active: usize) SymRegs {
        assert(active >= 1);
        assert(active <= 4);
        const out: SymRegs = switch (active) {
            1 => .{
                .active = 1,
                .state_in_regs = true,
                .best = .{ .r9, .r9, .r9, .r9 },
                .cand = .{ .r10, .r10, .r10, .r10 },
                .state = .{ .r11, .r11, .r11, .r11 },
                .saved = .{ .rbx, .rbp, .r12, .r13, .r14, .r15 },
                .saved_len = 0,
            },
            2 => .{
                .active = 2,
                .state_in_regs = true,
                .best = .{ .r9, .r10, .r9, .r9 },
                .cand = .{ .r11, .rbx, .r11, .r11 },
                .state = .{ .rbp, .r12, .rbp, .rbp },
                .saved = .{ .rbx, .rbp, .r12, .r13, .r14, .r15 },
                .saved_len = 3,
            },
            3 => .{
                .active = 3,
                .state_in_regs = true,
                .best = .{ .r9, .r10, .r11, .r9 },
                .cand = .{ .rbx, .rbp, .r12, .rbx },
                .state = .{ .r13, .r14, .r15, .r13 },
                .saved = .{ .rbx, .rbp, .r12, .r13, .r14, .r15 },
                .saved_len = 6,
            },
            4 => .{
                .active = 4,
                .state_in_regs = false,
                .best = .{ .r9, .r10, .r11, .rbx },
                .cand = .{ .rbp, .r12, .r13, .r14 },
                .state = .{ .rdi, .rdi, .rdi, .rdi },
                .saved = .{ .rbx, .rbp, .r12, .r13, .r14, .r15 },
                .saved_len = 5,
            },
            else => unreachable,
        };
        assert(out.saved_len <= out.saved.len);
        return out;
    }
};

pub const Compiler = struct {
    pub const mac = M;
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    has_popcnt: bool = false,
    cons_mask: ?WordVal = null,
    a: Asm,

    pub fn init(gpa: Allocator, prog: *const GpuProgram, lanes: u8) Compiler {
        assert(lanes >= 1);
        assert(lanes <= 8);
        assert(prog.vars.len > 0);
        assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
        return .{
            .gpa = gpa,
            .prog = prog,
            .lanes = lanes,
            .has_popcnt = host_has_popcnt(),
            .cons_mask = jrt.cons_read_mask(prog),
            .a = Asm.init(gpa),
        };
    }

    pub fn deinit(self: *Compiler) void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        assert(self.prog.vars.len > 0);
        self.a.deinit();
    }

    pub fn slot_disp(h: u32) i32 {
        return common.slot_disp(16, h);
    }

    pub fn tape_frame_size(_: *const Compiler, t: *const TapeCtx) i32 {
        assert(t.max_h >= 0);
        assert(t.max_h <= max_stack);
        const raw: usize = 16 + @as(usize, @intCast(t.max_h)) * 8;
        const aligned = std.mem.alignForward(usize, raw, 16) + 8;
        assert(aligned % 16 == 8);
        return @intCast(aligned);
    }

    pub inline fn make_jmp_patch(p: Patch, target_pc: u32) JumpPatch {
        assert(p > 0);
        return .{ .patch_pos = p, .target_pc = target_pc };
    }

    pub const sym_regs_for = SymRegs.for_active;

    pub const flush_cache = arch.flush_cache;
    pub const load_slot = arch.load_slot;
    pub const store_slot = arch.store_slot;
    pub const store_imm_slot = arch.store_imm_slot;
    pub const emit_bail_cond = arch.emit_bail_cond;
    pub const emit_bail_zero = arch.emit_bail_zero;
    pub const emit_bail_nonzero = arch.emit_bail_nonzero;
    pub const emit_bail_jmp = arch.emit_bail_jmp;
    pub const emit_done_jmp = arch.emit_done_jmp;

    pub fn emit_popcnt_acc(self: *Compiler) Error!void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        const at = self.a.pos();
        if (self.has_popcnt) {
            try M.popcnt64_hw(&self.a, .rax, .rax);
        } else {
            try M.popcnt64_swar(&self.a);
        }
        assert(self.a.pos() > at);
    }

    pub fn emit_store_local_reg(
        self: *Compiler,
        t: *TapeCtx,
        pc: u32,
        slot: u4,
        val: Reg,
    ) Error!void {
        assert(pc < t.ops.len);
        assert(val != .rcx);
        const at = self.a.pos();
        try self.a.mov_mr64(.rbx, arch.off_locals + @as(i32, slot) * 8, val);
        try M.or_mem64_imm(&self.a, .rbx, arch.off_lm, .rcx, @as(u64, 1) << slot);
        assert(self.a.pos() > at);
    }

    pub const emit_read_field = lower_read.emit_read_field;

    pub fn emit_ctx_prologue(self: *Compiler, save_r13: bool) Error!void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        const at = self.a.pos();
        try self.a.push_r(.rbx);
        try self.a.push_r(.r12);
        if (save_r13) try self.a.push_r(.r13) else try self.a.alu_ri64(.sub, .rsp, 8);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.a.mov_rm64(.r12, .rbx, arch.off_cur);
        assert(self.a.pos() > at);
    }

    pub fn emit_ctx_epilogue(self: *Compiler, save_r13: bool) Error!void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        const at = self.a.pos();
        if (save_r13) try self.a.pop_r(.r13) else try self.a.alu_ri64(.add, .rsp, 8);
        try self.a.pop_r(.r12);
        try self.a.pop_r(.rbx);
        try self.a.ret();
        assert(self.a.pos() > at);
    }

    pub fn emit_prologue(self: *Compiler, t: *const TapeCtx, fsz: i32) Error!void {
        assert(fsz >= 24);
        assert(@mod(fsz, 16) == 8);
        const at = self.a.pos();
        try self.a.push_r(.rbx);
        try self.a.push_r(.r12);
        if (!t.is_action) {
            try self.a.push_r(.r13);
            try self.a.push_r(.r14);
        }
        try self.a.mov_rr64(.rbx, .rdi);
        if (t.is_action) {
            try self.a.mov_rm64(.r12, .rbx, arch.off_cur);
        } else {
            try self.a.mov_rr64(.r12, .rsi);
            try self.a.mov_rr64(.r13, .rdx);
            try self.a.mov_rr64(.r14, .rcx);
            if (t.pred_uses_locals or t.pred_uses_at) {
                try self.a.alu_rr32(.xor_op, .rax, .rax);
                if (t.pred_uses_locals) try self.a.mov_mr64(.rbx, arch.off_lm, .rax);
                if (t.pred_uses_at) try self.a.mov_mr32(.rbx, arch.off_ath, .rax);
            }
        }
        try self.a.alu_ri64(.sub, .rsp, fsz);
        assert(self.a.pos() > at);
    }

    pub fn emit_epilogue(self: *Compiler, t: *TapeCtx, fsz: i32, bail_code: u32) Error!void {
        assert(fsz >= 24);
        assert(@mod(fsz, 16) == 8);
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

    pub fn emit_sym_prologue(self: *Compiler, regs: SymRegs, active: usize) Error!void {
        assert(active >= 1);
        assert(active <= 4);
        assert(regs.saved_len <= regs.saved.len);
        const at = self.a.pos();
        for (regs.saved[0..regs.saved_len]) |r| try self.a.push_r(r);
        for (0..active) |i| {
            if (regs.state_in_regs) {
                try self.a.mov_rm64(regs.state[i], .rdi, @intCast(i * 8));
                try self.a.mov_rr64(regs.best[i], regs.state[i]);
            } else {
                try self.a.mov_rm64(regs.best[i], .rdi, @intCast(i * 8));
            }
        }
        assert(self.a.pos() > at);
    }

    pub fn emit_sym_epilogue_ok(self: *Compiler, regs: SymRegs, active: usize) Error!void {
        assert(active >= 1);
        assert(active <= 4);
        const at = self.a.pos();
        for (0..active) |i| try self.a.mov_mr64(.rsi, @intCast(i * 8), regs.best[i]);
        if (active < self.lanes) {
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            for (active..self.lanes) |i| try self.a.mov_mr64(.rsi, @intCast(i * 8), .rax);
        }
        try self.a.mov_ri32(.rax, 1);
        try self.emit_sym_pop_ret(regs);
        assert(self.a.pos() > at);
    }

    pub fn emit_sym_epilogue_bail(self: *Compiler, regs: SymRegs) Error!void {
        assert(regs.saved_len <= regs.saved.len);
        const at = self.a.pos();
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        try self.emit_sym_pop_ret(regs);
        assert(self.a.pos() > at);
    }

    fn emit_sym_pop_ret(self: *Compiler, regs: SymRegs) Error!void {
        assert(regs.saved_len <= regs.saved.len);
        const at = self.a.pos();
        var i = regs.saved_len;
        while (i > 0) {
            i -= 1;
            try self.a.pop_r(regs.saved[i]);
        }
        try self.a.ret();
        assert(self.a.pos() > at);
    }

    pub fn init_tape(
        self: *Compiler,
        ops: []const GpuOp,
        is_action: bool,
        entry: u32,
        aid: u32,
        im: u64,
    ) Error!TapeCtx {
        assert(ops.len > 0);
        assert(entry <= ops.len);
        const base = try common.init_tape_base(false, self.gpa, ops, is_action, entry);
        return .{
            .ops = ops,
            .in_h = base.in_h,
            .pc_pos = base.pc_pos,
            .is_target = base.is_target,
            .is_action = is_action,
            .entry = entry,
            .first_write_pc = base.first_write_pc,
            .pred_uses_locals = base.pflags.uses_locals,
            .pred_uses_at = base.pflags.uses_at,
            .aid = aid,
            .im = im,
        };
    }

    pub fn deinit_tape(self: *Compiler, t: *TapeCtx) void {
        common.deinit_tape_base(self.gpa, t);
    }

    pub const analyze_tape = lower_tape.analyze_tape_linear;

    // ---------------------------------------------------------------- shared lowering forwarders

    pub const compile_pred = lower_tape.compile_pred;
    pub const compile_action = lower_tape.compile_action;
    pub const compile_expand_all = lower_tape.compile_expand_all;
    pub const compile_fast_pred = lower_rules.compile_fast_pred;
    pub const compile_bit_rules = lower_rules.compile_bit_rules;
    pub const compile_delta_rule = lower_rules.compile_delta_rule;
    pub const compile_sym_canon = lower_sym.compile_sym_canon;
};

pub fn host_has_popcnt() bool {
    if (comptime !supported) return false;
    if (comptime builtin.cpu.has(.x86, .popcnt)) return true;
    var ecx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={ecx}" (ecx),
        : [_] "{eax}" (@as(u32, 1)),
        : .{ .eax = true, .ebx = true, .edx = true });
    const has = (ecx & (@as(u32, 1) << 23)) != 0;
    return has;
}
