//! Sub-10ms pure-Zig native AArch64 machine-code JIT compiler over `gpu_ir.GpuProgram`.
//!
//! Targets macOS Apple Silicon (`aarch64-macos` with `MAP_JIT` W^X + `sys_icache_invalidate`)
//! and Linux ARM64 (`aarch64-linux` with `mmap`/`mprotect` + `dc cvau`/`ic ivau`).
//! Tape/rule/write/seq/sym lowering lives in `gpu_jit_lower_*` via `gpu_jit_mac_a64`.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const arch = @import("gpu_jit_arch.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower_read = @import("gpu_jit_lower_read.zig");
const lower_rules = @import("gpu_jit_lower_rules.zig");
const lower_sym = @import("gpu_jit_lower_sym.zig");
const jit_common = @import("jit_common.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");
const static_facts = @import("gpu_jit_static_facts.zig");
const static_oa = @import("gpu_jit_static_oa.zig");
const M = @import("gpu_jit_mac_a64.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = a64.Asm;
const Reg = a64.Reg;
const Cc = a64.Cc;
const FinalOffs = common.FinalOffs;
const LoopInfo = common.LoopInfo;
const Patch = M.Patch;

pub const supported: bool = builtin.target.cpu.arch == .aarch64 and
    (builtin.target.os.tag == .macos or builtin.target.os.tag == .linux);
pub const Error = common.Error;

const max_stack = common.max_stack;
const page_size: usize = jrt.page_size;
const r_ctx: Reg = M.R.ctx;
const r_cur: Reg = M.R.cur;
const r_nx: Reg = M.R.nx;
const r_out_ok: Reg = M.R.out_ok;

const SpDir = enum { sub, add };
const XferDir = enum { save, restore };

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
    return act.pop_grid != null or act.action_id >= (1 << 24);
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

/// Frees AArch64 executable memory (`MAP_JIT` / Linux `mmap`) before releasing `JitProg` slices.
pub fn deinit_prog(jp: *jrt.JitProg, gpa: Allocator) void {
    assert(jp.lanes >= 1);
    assert(jp.lanes <= 8);
    assert(jp.code_len % page_size == 0);
    if (comptime supported) {
        if (jp.code_ptr) |ptr| {
            jit_common.free_a64_exec_mem(ptr, jp.code_len);
            jp.code_ptr = null;
            jp.code_len = 0;
        }
    }
    jp.deinit(gpa);
}

pub fn program_decline_reason(prog: *const GpuProgram) ?[]const u8 {
    if (common.base_program_decline_reason("aarch64 JIT: ", prog)) |why| return why;
    if (rules_decline_reason(prog)) |why| return why;
    if (lower_tape.tapes_decline_reason("aarch64 JIT: ", true, prog)) |why| return why;
    return null;
}

fn rules_decline_reason(prog: *const GpuProgram) ?[]const u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    for (prog.bit_rules) |br| {
        if (br.action_id >= (1 << 24)) return "aarch64 JIT: bit_rule action_id out of range";
    }
    for (prog.delta_rules) |dr| {
        if (dr.rule.action_id >= (1 << 24)) return "aarch64 JIT: delta_rule action_id out of range";
        if (dr.update_start > prog.rule_updates.len or
            dr.update_len > prog.rule_updates.len - dr.update_start)
        {
            return "aarch64 JIT: delta_rule update range out of bounds";
        }
    }
    for (prog.actions) |act| {
        if (act.action_id >= (1 << 24)) return "aarch64 JIT: action_id out of range";
    }
    return null;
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
    assert((bytes.len & 3) == 0);
    assert(lanes >= 1);
    assert(lanes <= 8);
    const mem = jit_common.alloc_exec_mem(bytes) orelse return error.Unsupported;
    errdefer jit_common.free_a64_exec_mem(mem.ptr, mem.len);
    return common.link_prog(gpa, prog, lanes, mem.ptr[0..mem.len], sym_plan, offs);
}

pub const JumpPatch = struct {
    patch: Patch,
    target_pc: u32,
};

pub const TapeCtx = struct {
    ops: []const GpuOp,
    in_h: []i32,
    ctx: []i32,
    bail_at: []bool,
    pc_pos: []u32,
    is_target: []bool,
    loops: std.ArrayList(LoopInfo) = .empty,
    max_h: i32 = 0,
    loop_bytes: u32 = 0,
    use_far: bool = false,
    is_action: bool,
    entry: u32 = 0,
    first_write_pc: u32 = 0,
    pred_uses_locals: bool = false,
    pred_uses_at: bool = false,
    aid: u32 = 0,
    im: u64 = gpu_ir.all_invariants,
    skip_cons: bool = false,
    /// 2-register TOS cache (`x14`, `x15`): logical stack slot index per register, or `-1`.
    cache_slot: [2]i32 = .{ -1, -1 },
    pred_cnt: []const u32 = &.{},
    static_oa: static_oa.StaticOa = .{},
    facts: static_facts.StaticFacts = .{},
    os_in_regs: bool = false,
    bail_patches: std.ArrayList(Patch) = .empty,
    done_patches: std.ArrayList(Patch) = .empty,
    jmp_patches: std.ArrayList(JumpPatch) = .empty,

    pub fn can_emit(self: *const TapeCtx, pc: u32) bool {
        assert(pc <= self.ops.len);
        assert(self.ctx.len == self.ops.len + 1);
        if (!self.is_action) return false;
        const k = self.ctx[pc];
        assert(k < 0 or @as(usize, @intCast(k)) < self.loops.items.len);
        return k < 0 or self.loops.items[@intCast(k)].mode == .emit;
    }

    pub fn reject(self: *const TapeCtx, reason: []const u8) error{Unsupported} {
        assert(reason.len > 0);
        assert(self.ops.len > 0);
        assert(self.entry <= self.ops.len);
        return error.Unsupported;
    }
};

pub const Compiler = struct {
    pub const mac = M;
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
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
        return common.slot_disp(0, h);
    }

    pub fn tape_frame_size(_: *const Compiler, t: *const TapeCtx) u32 {
        assert(t.max_h >= 0);
        assert(t.max_h <= max_stack);
        assert((t.loop_bytes & 7) == 0);
        const raw: u32 = @as(u32, @intCast(t.max_h)) * 8 + t.loop_bytes;
        const aligned: u32 = std.mem.alignForward(u32, raw, 16);
        assert((aligned & 15) == 0);
        return aligned;
    }

    pub inline fn make_jmp_patch(p: Patch, target_pc: u32) JumpPatch {
        assert((p.pos & 3) == 0);
        return .{ .patch = p, .target_pc = target_pc };
    }

    pub inline fn sym_regs_for(_: usize) type {
        return M.sym_fixed_regs;
    }

    pub const flush_cache = arch.flush_cache;
    pub const load_slot = arch.load_slot;
    pub const store_slot = arch.store_slot;
    pub const store_imm_slot = arch.store_imm_slot;
    pub const emit_bail_cond = arch.emit_bail_cond;
    pub const emit_bail_zero = arch.emit_bail_zero;
    pub const emit_bail_nonzero = arch.emit_bail_nonzero;
    pub const emit_bail_jmp = arch.emit_bail_jmp;
    pub const emit_done_jmp = arch.emit_done_jmp;

    pub fn emit_bail_jcc(self: *Compiler, t: *TapeCtx, cc: Cc) Error!void {
        assert(t.ops.len > 0);
        const p: Patch = if (t.use_far) blk: {
            const skip = try self.a.b_cond_placeholder(cc.invert());
            const b = try self.a.b_placeholder();
            self.a.patch_cond(skip);
            break :blk .{ .pos = b, .is_cond = false };
        } else .{ .pos = try self.a.b_cond_placeholder(cc), .is_cond = true };
        try t.bail_patches.append(self.gpa, p);
        assert(t.bail_patches.items.len > 0);
    }

    pub fn emit_popcnt_reg(self: *Compiler, dst: Reg) Error!void {
        assert(self.lanes >= 1);
        assert(dst != .sp_zr);
        try self.a.popcnt64_neon(dst, dst);
        assert(self.a.pos() > 0);
    }

    pub fn emit_popcnt_acc(self: *Compiler) Error!void {
        return self.emit_popcnt_reg(.x0);
    }

    pub fn peek_checked_int32(
        self: *Compiler,
        t: *TapeCtx,
        known_int32: bool,
        slot: u32,
        dst: Reg,
    ) Error!Reg {
        assert(t.ops.len > 0);
        assert(slot < max_stack);
        const reg = try arch.peek_slot(self, t, slot, dst);
        if (!known_int32) {
            try M.as_int_jcc(&self.a, reg, .x2);
            try self.emit_bail_jcc(t, .ne);
        }
        return reg;
    }

    /// Native hardware TLA+ floor division (`a \div b`) or Euclidean modulo (`a % b`).
    pub fn emit_divmod_inline(
        self: *Compiler,
        t: *TapeCtx,
        pc: u32,
        is_div: bool,
        h: u32,
    ) Error!void {
        assert(h >= 2);
        assert(pc < t.ops.len);
        const lhs = try self.peek_checked_int32(t, t.facts.top1_is_int32(pc), h - 2, .x0);
        const rhs = try self.peek_checked_int32(t, t.facts.top0_is_int32(pc), h - 1, .x1);
        try self.a.cmp_ri64(rhs, 0);
        try self.emit_bail_jcc(t, .le);
        try self.a.sdiv64(.x2, lhs, rhs);
        try self.a.msub64(.x3, .x2, rhs, lhs);
        if (is_div) {
            const j_exact = try self.a.cbz_placeholder(true, .x3);
            try self.a.eor_rr64(.x4, lhs, rhs);
            const j_same_sign = try self.a.tbz_placeholder(.x4, 63);
            try self.a.sub_ri64(.x2, .x2, 1);
            self.a.patch_tb(j_same_sign);
            self.a.patch_cond(j_exact);
            try M.as_int_jcc(&self.a, .x2, .x3);
            try self.emit_bail_jcc(t, .ne);
            common.discard_above(t, h - 1);
            const dst = try arch.alloc_slot(self, t, h - 2);
            try M.mov64(&self.a, dst, .x2);
        } else {
            try self.a.add_rr64(.x4, .x3, rhs);
            try self.a.cmp_ri64(.x3, 0);
            common.discard_above(t, h - 1);
            const dst = try arch.alloc_slot(self, t, h - 2);
            try self.a.csel64(dst, .x4, .x3, .lt);
        }
        assert(self.a.pos() > 0);
    }

    pub fn emit_store_local_reg(
        self: *Compiler,
        t: *TapeCtx,
        pc: u32,
        slot: u4,
        val: Reg,
    ) Error!void {
        assert(pc < t.ops.len);
        assert(val != .x2);
        assert(val != .x3);
        assert(val != .x4);
        assert(val != .x17);
        const at = self.a.pos();
        const k = t.ctx[pc];
        if (k >= 0) {
            const loop = t.loops.items[@intCast(k)];
            if (slot != loop.slot) {
                const meta_off: i32 = @intCast(loop.frame_off + 32);
                const sv_off = saved_local_off(loop, slot, self.lanes);
                const st_bit: u6 = @as(u6, 16) + slot;
                try self.a.ldr_u64(.x2, a64.sp, meta_off);
                const j_saved = try self.a.tbnz_placeholder(.x2, st_bit);
                try M.or_imm64(&self.a, .x2, .x2, @as(u64, 1) << st_bit);
                try self.a.ldr_u64(.x3, r_ctx, arch.off_lm);
                const j_absent = try self.a.tbz_placeholder(.x3, slot);
                try M.or_imm64(&self.a, .x2, .x2, @as(u64, 1) << (@as(u6, 32) + slot));
                try self.a.ldr_u64(.x4, r_ctx, arch.off_locals + @as(i32, slot) * 8);
                try self.a.str_u64(.x4, a64.sp, sv_off);
                self.a.patch_tb(j_absent);
                try self.a.str_u64(.x2, a64.sp, meta_off);
                self.a.patch_tb(j_saved);
            }
        }
        try self.a.str_u64(val, r_ctx, arch.off_locals + @as(i32, slot) * 8);
        try M.or_mem64_imm(&self.a, r_ctx, arch.off_lm, .x2, @as(u64, 1) << slot);
        assert(self.a.pos() > at);
    }

    pub const emit_read_field = lower_read.emit_read_field;

    pub fn emit_ctx_prologue(self: *Compiler, save_extra: bool) Error!void {
        return self.emit_ctx_prologue_cur(save_extra, false);
    }

    pub fn emit_ctx_epilogue(self: *Compiler, save_extra: bool) Error!void {
        return self.emit_ctx_epilogue_cur(save_extra, false);
    }

    fn ctx_save_bytes(self: *const Compiler, save_extra: bool, pin_cur: bool) i32 {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        assert(!pin_cur or self.lanes <= 4);
        if (pin_cur) return if (self.lanes <= 2) 64 else 80;
        return if (save_extra) 48 else 32;
    }

    pub fn emit_ctx_prologue_cur(self: *Compiler, save_extra: bool, pin_cur: bool) Error!void {
        const at = self.a.pos();
        const bytes = self.ctx_save_bytes(save_extra, pin_cur);
        try self.a.stp_pre(.fp, .lr, a64.sp, -bytes);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        if (bytes >= 48) try self.a.stp_off(.x21, .x22, a64.sp, 32);
        if (bytes >= 64) try self.a.stp_off(.x23, .x24, a64.sp, 48);
        if (bytes >= 80) try self.a.stp_off(.x25, .x26, a64.sp, 64);
        try self.a.mov_rr64(r_ctx, .x0);
        try self.a.ldr_u64(r_cur, r_ctx, arch.off_cur);
        if (pin_cur) {
            if (self.lanes == 1) {
                try self.a.ldr_u64(M.R.cur_regs[0], r_cur, 0);
            } else {
                try self.a.ldp_off(M.R.cur_regs[0], M.R.cur_regs[1], r_cur, 0);
                if (self.lanes == 4) {
                    try self.a.ldp_off(M.R.cur_regs[2], M.R.cur_regs[3], r_cur, 16);
                }
            }
        }
        assert(self.a.pos() > at);
    }

    pub fn emit_ctx_epilogue_cur(self: *Compiler, save_extra: bool, pin_cur: bool) Error!void {
        const at = self.a.pos();
        const bytes = self.ctx_save_bytes(save_extra, pin_cur);
        if (bytes >= 80) try self.a.ldp_off(.x25, .x26, a64.sp, 64);
        if (bytes >= 64) try self.a.ldp_off(.x23, .x24, a64.sp, 48);
        if (bytes >= 48) try self.a.ldp_off(.x21, .x22, a64.sp, 32);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, bytes);
        try self.a.ret();
        assert(self.a.pos() > at);
    }

    fn tape_save_bytes(self: *const Compiler, t: *const TapeCtx) i32 {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        if (!t.is_action) return 48;
        if (!t.os_in_regs) return 32;
        return if (self.lanes <= 2) 48 else 64;
    }

    pub fn emit_prologue(self: *Compiler, t: *const TapeCtx, fsz: u32) Error!void {
        assert((fsz & 15) == 0);
        const at = self.a.pos();
        const save_bytes = self.tape_save_bytes(t);
        try self.a.stp_pre(.fp, .lr, a64.sp, -save_bytes);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        if (save_bytes >= 48) try self.a.stp_off(.x21, .x22, a64.sp, 32);
        if (save_bytes >= 64) try self.a.stp_off(.x23, .x24, a64.sp, 48);
        try self.a.mov_rr64(r_ctx, .x0);
        if (t.is_action) {
            try self.a.ldr_u64(r_cur, r_ctx, arch.off_cur);
        } else {
            try self.a.mov_rr64(r_cur, .x1);
            try self.a.mov_rr64(r_nx, .x2);
            try self.a.mov_rr64(r_out_ok, .x3);
            if (t.pred_uses_locals) try self.a.str_u64(a64.xzr, r_ctx, arch.off_lm);
            if (t.pred_uses_at) try self.a.str_u32(a64.xzr, r_ctx, arch.off_ath);
        }
        if (fsz > 0) try self.emit_adj_sp(.sub, fsz);
        assert(self.a.pos() > at);
    }

    pub fn emit_epilogue(self: *Compiler, t: *TapeCtx, fsz: u32, bail_code: u32) Error!bool {
        assert((fsz & 15) == 0);
        const bail_pos = self.a.pos();
        try self.a.mov_ri32(.x0, bail_code);
        const done_pos = self.a.pos();
        if (!patches_in_range(t, bail_pos, done_pos)) return false;
        for (t.bail_patches.items) |p| M.patch_handle(&self.a, p, bail_pos);
        for (t.done_patches.items) |p| M.patch_handle(&self.a, p, done_pos);
        for (t.jmp_patches.items) |jp| M.patch_handle(&self.a, jp.patch, t.pc_pos[jp.target_pc]);
        if (fsz > 0) try self.emit_adj_sp(.add, fsz);
        const save_bytes = self.tape_save_bytes(t);
        if (save_bytes >= 64) try self.a.ldp_off(.x23, .x24, a64.sp, 48);
        if (save_bytes >= 48) try self.a.ldp_off(.x21, .x22, a64.sp, 32);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, save_bytes);
        try self.a.ret();
        assert(self.a.pos() > bail_pos);
        return true;
    }

    fn patches_in_range(t: *const TapeCtx, bail_pos: u32, done_pos: u32) bool {
        assert((bail_pos & 3) == 0);
        assert((done_pos & 3) == 0);
        for (t.bail_patches.items) |p| {
            if (!patch_fits(p, bail_pos)) return false;
        }
        for (t.done_patches.items) |p| {
            if (!patch_fits(p, done_pos)) return false;
        }
        for (t.jmp_patches.items) |jp| {
            if (!patch_fits(jp.patch, t.pc_pos[jp.target_pc])) return false;
        }
        return true;
    }

    fn patch_fits(p: Patch, target: u32) bool {
        assert((p.pos & 3) == 0);
        assert((target & 3) == 0);
        return if (p.is_cond) M.cond_in_range(p.pos, target) else M.b_in_range(p.pos, target);
    }

    fn emit_adj_sp(self: *Compiler, comptime dir: SpDir, bytes: u32) Error!void {
        assert((bytes & 15) == 0);
        assert(bytes <= 65536);
        assert(bytes > 0);
        const at = self.a.pos();
        const hi = bytes & ~@as(u32, 0xFFF);
        const lo = bytes & 0xFFF;
        inline for (.{ hi, lo }) |part| {
            if (part > 0) switch (dir) {
                .sub => try self.a.sub_ri64(a64.sp, a64.sp, part),
                .add => try self.a.add_ri64(a64.sp, a64.sp, part),
            };
        }
        assert(self.a.pos() > at);
    }

    pub fn emit_sym_prologue(self: *Compiler, regs: type, active: usize) Error!void {
        assert(active >= 1);
        assert(active <= 4);
        const at = self.a.pos();
        for (0..active) |i| {
            try self.a.ldr_u64(regs.state[i], .x0, @intCast(i * 8));
            try self.a.mov_rr64(regs.best[i], regs.state[i]);
        }
        assert(self.a.pos() > at);
    }

    pub fn emit_sym_epilogue_ok(self: *Compiler, regs: type, active: usize) Error!void {
        assert(active >= 1);
        assert(active <= 4);
        const at = self.a.pos();
        for (0..active) |i| try self.a.str_u64(regs.best[i], .x1, @intCast(i * 8));
        for (active..self.lanes) |i| try self.a.str_u64(a64.xzr, .x1, @intCast(i * 8));
        try self.a.movz(false, .x0, 1, 0);
        try self.a.ret();
        assert(self.a.pos() > at);
    }

    pub fn emit_sym_epilogue_bail(self: *Compiler, _: type) Error!void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        const at = self.a.pos();
        try self.a.movz(false, .x0, 0, 0);
        try self.a.ret();
        assert(self.a.pos() == at + 8);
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
        const base = try common.init_tape_base(true, self.gpa, ops, is_action, entry);
        errdefer {
            self.gpa.free(base.in_h);
            self.gpa.free(base.pc_pos);
            self.gpa.free(base.is_target);
        }
        const ctx = try self.gpa.alloc(i32, ops.len + 1);
        errdefer self.gpa.free(ctx);
        const bail_at = try self.gpa.alloc(bool, ops.len + 1);
        return .{
            .ops = ops,
            .in_h = base.in_h,
            .ctx = ctx,
            .bail_at = bail_at,
            .pc_pos = base.pc_pos,
            .is_target = base.is_target,
            .use_far = false,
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
        assert(t.ctx.len == t.ops.len + 1);
        assert(t.bail_at.len == t.ops.len + 1);
        self.gpa.free(t.ctx);
        self.gpa.free(t.bail_at);
        t.loops.deinit(self.gpa);
        t.static_oa.deinit(self.gpa);
        t.facts.deinit(self.gpa);
        common.deinit_tape_base(self.gpa, t);
    }

    // ---------------------------------------------------------------- structured loops

    fn emit_loop_next(self: *Compiler, t: *TapeCtx, k: usize) Error!u32 {
        assert(k < t.loops.items.len);
        const at = self.a.pos();
        const l = t.loops.items[k];
        const base_off: i32 = @intCast(l.frame_off);
        const j_empty = switch (l.kind) {
            .ints => blk: {
                try self.a.ldr_u64(.x2, a64.sp, base_off);
                try self.a.ldr_u64(.x3, a64.sp, base_off + 8);
                try self.a.cmp_rr64(.x2, .x3);
                const je = try M.jcc_far(&self.a, .gt);
                try self.a.mov_rr64(.x0, .x2);
                try self.a.add_ri64(.x2, .x2, 1);
                try self.a.str_u64(.x2, a64.sp, base_off);
                break :blk je;
            },
            .idx => blk: {
                if (l.values.len == 0) break :blk try self.a.b_placeholder();
                try self.a.ldr_u64(.x2, a64.sp, base_off);
                try M.cmp_u64_imm(&self.a, .x2, l.values.len);
                const je = try M.jcc_far(&self.a, .hs);
                const ptr = @intFromPtr(self.prog.values[l.values.start..].ptr);
                try self.a.mov_ri64(.x3, ptr);
                try self.a.ldr_reg64_lsl3(.x0, .x3, .x2);
                try self.a.add_ri64(.x2, .x2, 1);
                try self.a.str_u64(.x2, a64.sp, base_off);
                break :blk je;
            },
            .set => blk: {
                try self.a.ldr_u64(.x2, a64.sp, base_off);
                const je = try M.jz_far(&self.a, true, .x2);
                try self.a.rbit64(.x3, .x2);
                try self.a.clz64(.x3, .x3);
                try self.a.sub_ri64(.x4, .x2, 1);
                try self.a.and_rr64(.x2, .x2, .x4);
                try self.a.str_u64(.x2, a64.sp, base_off);
                try M.add_i64_imm(&self.a, .x0, .x3, @as(i64, l.base));
                if (@as(i64, l.base) + 63 > std.math.maxInt(i32)) {
                    try M.as_int_jcc(&self.a, .x0, .x4);
                    try self.emit_bail_jcc(t, .ne);
                }
                break :blk je;
            },
        };
        assert(j_empty >= at);
        assert(self.a.pos() > at);
        return j_empty;
    }

    pub fn emit_loop_begin(self: *Compiler, t: *TapeCtx, pc: u32, h: u32) Error!void {
        assert(pc < t.ops.len);
        const k = common.find_loop(t, pc) orelse unreachable;
        const l = &t.loops.items[k];
        assert(l.h0 >= 0);
        const h0: u32 = @intCast(l.h0);
        const base_off: i32 = @intCast(l.frame_off);
        switch (l.kind) {
            .ints => {
                const hi_r = try self.peek_checked_int32(t, t.facts.top0_is_int32(pc), h - 1, .x1);
                const lo_r = try self.peek_checked_int32(t, t.facts.top1_is_int32(pc), h - 2, .x0);
                try self.a.str_u64(lo_r, a64.sp, base_off);
                try self.a.str_u64(hi_r, a64.sp, base_off + 8);
            },
            .idx => try self.a.str_u64(a64.xzr, a64.sp, base_off),
            .set => {
                const r = try arch.peek_slot(self, t, h - 1, .x0);
                try self.a.str_u64(r, a64.sp, base_off);
            },
        }
        try self.flush_cache(t, h0);
        const j_empty = try self.emit_loop_next(t, k);
        try self.emit_loop_save_hdr(l.*, base_off);
        const j_body = try self.a.b_placeholder();
        self.a.patch_b(j_empty);
        if (l.mode != .emit) {
            try self.a.movz(false, .x0, @intFromBool(l.mode == .all), 0);
            try self.a.str_u64(.x0, a64.sp, slot_disp(h0));
        }
        const j_after = try self.a.b_placeholder();
        try t.jmp_patches.append(self.gpa, make_jmp_patch(
            .{ .pos = j_after, .is_cond = false },
            l.end,
        ));
        self.a.patch_b(j_body);
        l.body_pos = self.a.pos();
        assert(l.body_pos > 0);
        assert((l.body_pos & 3) == 0);
    }

    fn emit_loop_save_hdr(self: *Compiler, l: LoopInfo, base_off: i32) Error!void {
        assert((base_off & 7) == 0);
        assert(self.lanes >= 1);
        const at = self.a.pos();
        try self.a.ldr_u64(.x2, r_ctx, arch.off_locals + @as(i32, l.slot) * 8);
        try self.a.str_u64(.x2, a64.sp, base_off + 16);
        try self.a.ldr_u64(.x2, r_ctx, arch.off_atv);
        try self.a.str_u64(.x2, a64.sp, base_off + 24);
        try self.a.ldr_u64(.x2, r_ctx, arch.off_lm);
        try self.a.ubfx64(.x3, .x2, l.slot, 1);
        try self.a.ldr_u32(.x4, r_ctx, arch.off_ath);
        try self.a.cmp_ri32(.x4, 0);
        try self.a.cset32(.x4, .ne);
        try self.a.lsl_ri64(.x4, .x4, 1);
        try self.a.orr_rr64(.x3, .x3, .x4);
        try self.a.str_u64(.x3, a64.sp, base_off + 32);
        if (l.mode == .emit) try self.emit_loop_xfer_out(.save, base_off);
        try self.a.str_u64(.x0, r_ctx, arch.off_locals + @as(i32, l.slot) * 8);
        try M.or_imm64(&self.a, .x2, .x2, @as(u64, 1) << l.slot);
        try self.a.str_u64(.x2, r_ctx, arch.off_lm);
        assert(self.a.pos() > at);
    }

    fn emit_ctx_word_xfer(
        self: *Compiler,
        comptime dir: XferDir,
        ctx_off: i32,
        sp_off: i32,
    ) Error!void {
        assert(ctx_off >= 0);
        assert(sp_off >= 0);
        assert(((ctx_off | sp_off) & 7) == 0);
        const at = self.a.pos();
        if (dir == .save) {
            try self.a.ldr_u64(.x4, r_ctx, ctx_off);
            try self.a.str_u64(.x4, a64.sp, sp_off);
        } else {
            try self.a.ldr_u64(.x4, a64.sp, sp_off);
            try self.a.str_u64(.x4, r_ctx, ctx_off);
        }
        assert(self.a.pos() == at + 8);
    }

    fn emit_loop_xfer_out(self: *Compiler, comptime dir: XferDir, base_off: i32) Error!void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        assert((base_off & 7) == 0);
        const at = self.a.pos();
        try self.emit_ctx_word_xfer(dir, arch.off_lg, base_off + 40);
        const os_off = base_off + 48;
        const oa_off = os_off + @as(i32, self.lanes) * 8;
        for (0..self.lanes) |ln| {
            const d: i32 = @intCast(ln * 8);
            try self.emit_ctx_word_xfer(dir, arch.off_os + d, os_off + d);
            try self.emit_ctx_word_xfer(dir, arch.off_oa + d, oa_off + d);
        }
        assert(self.a.pos() > at);
    }

    fn emit_loop_restore_locals(self: *Compiler, l: LoopInfo, base_off: i32) Error!void {
        assert(l.stored != 0);
        assert((base_off & 7) == 0);
        const at = self.a.pos();
        try self.a.ldr_u64(.x2, a64.sp, base_off + 32);
        try self.a.ubfx64(.x3, .x2, 16, 16);
        const j_none = try M.jz_far(&self.a, true, .x3);
        try self.a.ubfx64(.x4, .x2, 32, 16);
        try self.a.ldr_u64(.x5, r_ctx, arch.off_lm);
        try self.a.bic_rr64(.x5, .x5, .x3);
        try self.a.orr_rr64(.x5, .x5, .x4);
        try self.a.str_u64(.x5, r_ctx, arch.off_lm);
        for (0..16) |j| {
            const slot: u4 = @intCast(j);
            if ((l.stored & (@as(u16, 1) << slot)) == 0) continue;
            const j_skip = try self.a.tbz_placeholder(.x4, slot);
            try self.a.ldr_u64(.x5, a64.sp, saved_local_off(l, slot, self.lanes));
            try self.a.str_u64(.x5, r_ctx, arch.off_locals + @as(i32, slot) * 8);
            self.a.patch_tb(j_skip);
        }
        try self.a.ubfx64(.x2, .x2, 0, 16);
        try self.a.str_u64(.x2, a64.sp, base_off + 32);
        self.a.patch_b(j_none);
        assert(self.a.pos() > at);
    }

    pub fn emit_loop_end(self: *Compiler, t: *TapeCtx, pc: u32) Error!void {
        assert(pc < t.ops.len);
        assert(t.ctx.len == t.ops.len + 1);
        const k_i = t.ctx[pc];
        if (k_i < 0) {
            if (t.in_h[pc] >= 0) try self.emit_bail_jmp(t);
            return;
        }
        const k: usize = @intCast(k_i);
        const l = t.loops.items[k];
        if (l.end != pc + 1) {
            if (t.in_h[pc] >= 0) try self.emit_bail_jmp(t);
            return;
        }
        if (l.h0 < 0 or (l.mode != .emit and t.in_h[pc] < 0)) return;
        const at = self.a.pos();
        const h0: u32 = @intCast(l.h0);
        const base_off: i32 = @intCast(l.frame_off);
        if (l.mode != .emit) {
            try self.a.ldr_u64(.x10, a64.sp, slot_disp(h0));
            if (!t.facts.top0_is_bool(pc)) {
                try M.as_bool_jcc(&self.a, .x10);
                try self.emit_bail_jcc(t, .hi);
            }
        }
        if (l.stored != 0) try self.emit_loop_restore_locals(l, base_off);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 24);
        try self.a.str_u64(.x2, r_ctx, arch.off_atv);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 32);
        try self.a.ubfx64(.x3, .x2, 1, 1);
        try self.a.str_u32(.x3, r_ctx, arch.off_ath);
        if (l.mode == .emit) try self.emit_loop_xfer_out(.restore, base_off);
        const j_short: ?u32 = switch (l.mode) {
            .all => try M.jz_far(&self.a, false, .x10),
            .any => try M.jnz_far(&self.a, false, .x10),
            .emit => null,
        };
        const j_done = try self.emit_loop_next(t, k);
        try self.a.str_u64(.x0, r_ctx, arch.off_locals + @as(i32, l.slot) * 8);
        try self.a.b_to(l.body_pos);
        self.a.patch_b(j_done);
        if (l.mode != .emit) try self.a.movz(false, .x10, @intFromBool(l.mode == .all), 0);
        if (j_short) |js| self.a.patch_b(js);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 32);
        const j_clr = try self.a.tbz_placeholder(.x2, 0);
        try self.a.ldr_u64(.x3, a64.sp, base_off + 16);
        try self.a.str_u64(.x3, r_ctx, arch.off_locals + @as(i32, l.slot) * 8);
        const j_rest_end = try self.a.b_placeholder();
        self.a.patch_tb(j_clr);
        try self.a.ldr_u64(.x3, r_ctx, arch.off_lm);
        try M.bic_imm64(&self.a, .x3, .x3, @as(u64, 1) << l.slot);
        try self.a.str_u64(.x3, r_ctx, arch.off_lm);
        self.a.patch_b(j_rest_end);
        if (l.mode != .emit) try self.a.str_u64(.x10, a64.sp, slot_disp(h0));
        assert(self.a.pos() > at);
    }

    // ---------------------------------------------------------------- static analysis

    pub fn analyze_tape(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0);
        assert(t.entry <= t.ops.len);
        @memset(t.in_h, -1);
        @memset(t.ctx, -1);
        @memset(t.bail_at, false);
        try common.scan_loops(self.gpa, t);
        t.in_h[t.entry] = 0;
        var pc: u32 = t.entry;
        while (pc < t.ops.len) : (pc += 1) {
            if (t.in_h[pc] < 0) continue;
            try self.analyze_op(t, pc);
        }
        const base_off: u32 = @as(u32, @intCast(t.max_h)) * 8;
        var cur_off: u32 = 0;
        for (t.loops.items) |*l| {
            l.frame_off = base_off + cur_off;
            cur_off += loop_frame_bytes(l.*, self.lanes);
        }
        if (base_off + cur_off > 32000) return error.Unsupported;
        t.loop_bytes = cur_off;
        assert(t.max_h <= max_stack);
    }

    fn analyze_op(self: *Compiler, t: *TapeCtx, pc: u32) Error!void {
        const op = t.ops[pc];
        const h = t.in_h[pc];
        assert(pc < t.ops.len);
        assert(h >= 0);
        assert(h <= max_stack);
        if (h > t.max_h) t.max_h = h;
        const e = common.stack_effect(op);
        if (t.bail_at[pc] or h - @as(i32, e.pop) < common.floor_at(t, pc) or
            h - @as(i32, e.pop) + @as(i32, e.push) > max_stack or
            op == .bail or ((op == .emit_state or op == .emit_state_mult) and !t.can_emit(pc)) or
            (common.op_writes(op) and !t.can_emit(pc)))
        {
            t.bail_at[pc] = true;
            return;
        }
        const nh = h - @as(i32, e.pop) + @as(i32, e.push);
        if (nh > t.max_h) t.max_h = nh;
        switch (op) {
            .jump => |tgt| try common.analyze_jump(t, pc, tgt, nh, false),
            .jump_if_false, .jump_if_true => |tgt| try common.analyze_jump(t, pc, tgt, nh, true),
            .loop_int, .loop_idx, .loop_set_bit => {
                try self.analyze_loop_begin(t, pc, h - @as(i32, e.pop));
            },
            .loop_end => try common.analyze_loop_end(t, pc, h),
            .pop_rule, .bool_pop_grid => return error.Unsupported,
            else => try common.merge_h(t, pc + 1, nh),
        }
    }

    fn analyze_loop_begin(self: *Compiler, t: *TapeCtx, pc: u32, h0: i32) Error!void {
        assert(pc < t.ops.len);
        assert(h0 >= 0);
        assert(h0 <= max_stack);
        const li = common.find_loop(t, pc) orelse unreachable;
        const loop = &t.loops.items[li];
        if (loop.mode == .emit and !t.can_emit(pc)) {
            t.bail_at[pc] = true;
            return;
        }
        if (loop.kind == .idx) {
            const r = loop.values;
            if (r.start > self.prog.values.len or r.len > self.prog.values.len - r.start) {
                t.bail_at[pc] = true;
                return;
            }
        }
        loop.h0 = h0;
        const after_h = h0 + @intFromBool(loop.mode != .emit);
        if (after_h > max_stack) return error.Unsupported;
        if (after_h > t.max_h) t.max_h = after_h;
        try common.merge_h(t, pc + 1, h0);
        try common.merge_h(t, loop.end, after_h);
    }

    // ---------------------------------------------------------------- shared lowering forwarders

    pub const compile_pred = lower_tape.compile_pred;
    pub const compile_action = lower_tape.compile_action;
    pub const compile_expand_all = lower_tape.compile_expand_all;
    pub const compile_fast_pred = lower_rules.compile_fast_pred;
    pub const compile_bit_rules = lower_rules.compile_bit_rules;
    pub const compile_delta_rule = lower_rules.compile_delta_rule;
    pub const compile_sym_canon = lower_sym.compile_sym_canon;
};

fn loop_frame_bytes(l: LoopInfo, lanes: u8) u32 {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(l.end > l.pc);
    var sz: u32 = 40;
    if (l.mode == .emit) sz += 8 + @as(u32, lanes) * 16;
    sz += @as(u32, @popCount(l.stored)) * 8;
    assert((sz & 7) == 0);
    return sz;
}

fn saved_local_off(l: LoopInfo, slot: u4, lanes: u8) i32 {
    assert((l.stored & (@as(u16, 1) << slot)) != 0);
    assert(lanes >= 1);
    assert(lanes <= 8);
    var off: u32 = l.frame_off + 40;
    if (l.mode == .emit) off += 8 + @as(u32, lanes) * 16;
    const below_mask: u16 = (@as(u16, 1) << slot) - 1;
    off += @as(u32, @popCount(l.stored & below_mask)) * 8;
    assert(off <= 32760);
    assert((off & 7) == 0);
    return @intCast(off);
}

fn test_build_add_chain(
    gpa: Allocator,
    init_v: u64,
    reps: usize,
    tail: []const GpuOp,
) ![]GpuOp {
    assert(reps > 0);
    assert(tail.len > 0);
    const ops = try gpa.alloc(GpuOp, 1 + reps * 2 + tail.len);
    ops[0] = .{ .push = init_v };
    for (0..reps) |k| {
        ops[1 + k * 2] = .{ .push = 0 };
        ops[2 + k * 2] = .int_add;
    }
    @memcpy(ops[1 + reps * 2 ..], tail);
    return ops;
}

test "gpu_jit_a64: near-branch >1024 ops stays compact and >1 MiB tape retries with far fallback" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};
    const sm: WordVal = .{ 0xff, 0, 0, 0, 0, 0, 0, 0 };

    // 1. Medium tape (>1024 ops, well under 1 MiB) compiles in near mode.
    const med_ops = try test_build_add_chain(gpa, 1, 600, &.{ .{ .push = 1 }, .eq });
    defer gpa.free(med_ops);
    const med_prog = common.test_prog("NearMed", .w64, 8, sm, &dummy_vars, med_ops);
    var cm = Compiler.init(gpa, &med_prog, 1);
    defer cm.deinit();
    const med_off = try cm.compile_pred(.{ .start = 0, .len = @intCast(med_ops.len) });
    const med_bytes = cm.a.buf.items[med_off..];
    try testing.expect(med_bytes.len < (1 << 20));
    // Verify no far pair (b.cc +8 followed by unconditional b) was emitted for bail checks.
    const words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, med_bytes));
    var far_pairs: usize = 0;
    for (0..words.len - 1) |wi| {
        const w0 = words[wi];
        const w1 = words[wi + 1];
        const is_skip_cond = ((w0 & 0xFF000010) == 0x54000000) and (((w0 >> 5) & 0x7FFFF) == 2);
        const is_b = (w1 & 0xFC000000) == 0x14000000;
        if (is_skip_cond and is_b) far_pairs += 1;
    }
    try testing.expectEqual(@as(usize, 0), far_pairs);

    // 2. Synthetic >1 MiB tape forces automatic far-branch relaxation and runs cleanly on ARM64.
    const big_ops = try test_build_add_chain(gpa, 0, 70000, &.{.bool_not});
    defer gpa.free(big_ops);
    const big_prog = common.test_prog("FarBig", .w64, 8, sm, &dummy_vars, big_ops);
    var cb = Compiler.init(gpa, &big_prog, 1);
    defer cb.deinit();
    const big_off = try cb.compile_pred(.{ .start = 0, .len = @intCast(big_ops.len) });
    try testing.expect(cb.a.buf.items.len - big_off > (1 << 20));
    if (comptime supported) {
        const mem = jit_common.alloc_exec_mem(cb.a.buf.items) orelse return error.SkipZigTest;
        defer jit_common.free_a64_exec_mem(mem.ptr, mem.len);
        const f: jrt.PredFn = @ptrFromInt(@intFromPtr(mem.ptr) + big_off);
        var ctx: jrt.ExecCtx = undefined;
        var st = gpu_ir.word_zero;
        var ok: u32 = 99;
        const rc = f(&ctx, &st, null, &ok);
        try testing.expectEqual(@as(c_int, 0), rc);
        try testing.expectEqual(@as(u32, 1), ok);
    }
}
