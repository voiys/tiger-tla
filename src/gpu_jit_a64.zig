//! Sub-10ms pure-Zig native AArch64 machine-code JIT compiler over `gpu_ir.GpuProgram`.
//!
//! Targets macOS Apple Silicon (`aarch64-macos` with `MAP_JIT` W^X + `sys_icache_invalidate`)
//! and Linux ARM64 (`aarch64-linux` with `mmap`/`mprotect` + `dc cvau`/`ic ivau`).
//! Compiles bit-packed action tapes, structured loops, bit/delta rules, and predicate tapes
//! directly into executable AArch64 machine code sharing `gpu_jit_rt.JitProg` and `aot.Engine`.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const aot = @import("aot.zig");
const emit = @import("aot_c_emit.zig");
const a64 = @import("a64_asm.zig");
const jrt = @import("gpu_jit_rt.zig");
const common = @import("gpu_jit_common.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = a64.Asm;
const Reg = a64.Reg;
const Cc = a64.Cc;
const ExecCtx = jrt.ExecCtx;
const FinalOffs = common.FinalOffs;
const FieldEqGuard = common.FieldEqGuard;
const ValCase = common.ValCase;
const LeadingGuard = common.LeadingGuard;
const PredFlags = common.PredFlags;
const StackEff = common.StackEff;
const LoopKind = common.LoopKind;
const LoopInfo = common.LoopInfo;
const max_jtab_span = common.max_jtab_span;

pub const supported: bool = builtin.target.cpu.arch == .aarch64 and
    (builtin.target.os.tag == .macos or builtin.target.os.tag == .linux);
pub const Error = common.Error;

const max_stack = common.max_stack;
const max_loops = common.max_loops;
const page_size: usize = jrt.page_size;
const far_tape_threshold: usize = 1024;

// Pinned AAPCS64 callee-saved registers (x18 is NEVER touched — macOS platform register):
const r_ctx: Reg = .x19;
const r_cur: Reg = .x20;
const r_nx: Reg = .x21; // pred: nx pointer; expand_all / bit_rules: extracted value / lane 0
const r_val: Reg = .x21;
const r_out_ok: Reg = .x22; // pred: *u32 out_ok
// 2-register TOS cache (caller-saved, flushed before calls, branches, jump targets, loops):
const r_tos0: Reg = .x14;
const r_tos1: Reg = .x15;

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

const darwin_jit = if (builtin.target.os.tag == .macos) struct {
    extern "c" fn pthread_jit_write_protect_np(enabled: c_int) void;
    extern "c" fn sys_icache_invalidate(start: *anyopaque, len: usize) void;
} else struct {};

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
    assert(jp.lanes >= 1 and jp.lanes <= 8);
    assert(jp.code_len % page_size == 0);
    if (comptime supported) {
        if (jp.code_ptr) |ptr| {
            free_exec_mem(ptr, jp.code_len);
            jp.code_ptr = null;
            jp.code_len = 0;
        }
    }
    jp.deinit(gpa);
}

pub fn program_decline_reason(prog: *const GpuProgram) ?[]const u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    if (prog.actions.len == 0 and prog.bit_rules.len == 0 and prog.delta_rules.len == 0) {
        return "aarch64 JIT: no lowered actions";
    }
    if (prog.view != null) return "aarch64 JIT: VIEW not supported";
    if (prog.symmetry) |sym| {
        if (!jrt.JitSym.gpu_sym_supported(sym)) {
            return "aarch64 JIT: SYMMETRY group exceeds |G| <= 24 limit";
        }
    }
    if (prog.except_invs.len > 0) return "aarch64 JIT: except-invariants not supported";
    if (rules_decline_reason(prog)) |why| return why;
    if (tapes_decline_reason(prog)) |why| return why;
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
        for (prog.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
            if (u == .sequence) return "aarch64 JIT: sequence delta updates not supported";
        }
    }
    for (prog.actions) |act| {
        if (act.pop_grid != null) return "aarch64 JIT: pop_grid actions not supported";
        if (act.action_id >= (1 << 24)) return "aarch64 JIT: action_id out of range";
    }
    return null;
}

fn range_has_unsupported_op(prog: *const GpuProgram, r: ir.Range) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (r.len == 0) return false;
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return true;
    assert(r.start + r.len <= prog.ops.len);
    for (prog.ops[r.start..][0..r.len]) |op| {
        switch (op) {
            .pop_count, .pop_rule, .bool_pop_grid => return true,
            else => {},
        }
    }
    return false;
}

fn tapes_decline_reason(prog: *const GpuProgram) ?[]const u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    for (prog.invariants) |inv| {
        if (inv.fast == null and (inv.ops.len == 0 or range_has_unsupported_op(prog, inv.ops))) {
            return "aarch64 JIT: unsupported invariant tape op";
        }
    }
    if (prog.constraints_fast == null) {
        if (prog.constraints) |r| {
            if (range_has_unsupported_op(prog, r)) {
                return "aarch64 JIT: unsupported constraint tape op";
            }
        }
    }
    if (!prog.trusted_domains) {
        if (prog.state_domain) |r| {
            if (range_has_unsupported_op(prog, r)) return "aarch64 JIT: unsupported domain op";
        }
    }
    for (prog.implied_actions) |r| {
        if (range_has_unsupported_op(prog, r)) return "aarch64 JIT: unsupported implied op";
    }
    for (prog.implied_inits) |r| {
        if (range_has_unsupported_op(prog, r)) return "aarch64 JIT: unsupported implied init op";
    }
    for (prog.actions) |act| {
        if (act.ops.len == 0 or range_has_unsupported_op(prog, act.ops)) {
            return "aarch64 JIT: unsupported action tape op";
        }
    }
    return null;
}

fn write_darwin_exec(ptr: [*]align(page_size) u8, bytes: []const u8) void {
    assert(bytes.len > 0);
    assert(@intFromPtr(ptr) % page_size == 0);
    if (comptime builtin.target.os.tag == .macos) {
        darwin_jit.pthread_jit_write_protect_np(0);
        defer darwin_jit.pthread_jit_write_protect_np(1);
        @memcpy(ptr[0..bytes.len], bytes);
    }
}

fn flush_icache_linux_a64(start: usize, end: usize) void {
    assert(start < end);
    assert(builtin.target.cpu.arch == .aarch64);
    if (comptime builtin.target.cpu.arch == .aarch64 and builtin.target.os.tag == .linux) {
        const ctr = asm volatile ("mrs %[c], ctr_el0"
            : [c] "=r" (-> u64),
        );
        const dline: usize = @as(usize, 4) << @intCast((ctr >> 16) & 0xF);
        const iline: usize = @as(usize, 4) << @intCast(ctr & 0xF);
        var addr = start & ~(dline - 1);
        while (addr < end) : (addr += dline) {
            asm volatile ("dc cvau, %[a]"
                :
                : [a] "r" (addr),
                : .{ .memory = true });
        }
        asm volatile ("dsb ish" ::: .{ .memory = true });
        addr = start & ~(iline - 1);
        while (addr < end) : (addr += iline) {
            asm volatile ("ic ivau, %[a]"
                :
                : [a] "r" (addr),
                : .{ .memory = true });
        }
        asm volatile ("dsb ish\nisb" ::: .{ .memory = true });
    }
}

fn alloc_exec_mem(bytes: []const u8) ?struct { ptr: [*]align(page_size) u8, len: usize } {
    assert(bytes.len > 0);
    assert(page_size >= 4096);
    const map_len = std.mem.alignForward(usize, bytes.len, std.heap.pageSize());
    if (comptime builtin.target.os.tag == .macos and builtin.target.cpu.arch == .aarch64) {
        const raw = std.c.mmap(
            null,
            map_len,
            .{ .READ = true, .WRITE = true, .EXEC = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .JIT = true },
            -1,
            0,
        );
        if (raw == std.c.MAP_FAILED) return null;
        const ptr: [*]align(page_size) u8 = @ptrCast(@alignCast(raw));
        write_darwin_exec(ptr, bytes);
        darwin_jit.sys_icache_invalidate(@ptrCast(ptr), bytes.len);
        return .{ .ptr = ptr, .len = map_len };
    } else if (comptime builtin.target.os.tag == .linux and builtin.target.cpu.arch == .aarch64) {
        const raw = std.os.linux.mmap(
            null,
            map_len,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
            -1,
            0,
        );
        if (std.os.linux.errno(raw) != .SUCCESS) return null;
        const ptr: [*]align(page_size) u8 = @ptrFromInt(raw);
        @memcpy(ptr[0..bytes.len], bytes);
        const mp = std.os.linux.mprotect(ptr, map_len, .{ .READ = true, .EXEC = true });
        if (std.os.linux.errno(mp) != .SUCCESS) {
            _ = std.os.linux.munmap(ptr, map_len);
            return null;
        }
        flush_icache_linux_a64(@intFromPtr(ptr), @intFromPtr(ptr) + bytes.len);
        return .{ .ptr = ptr, .len = map_len };
    }
    return null;
}

fn free_exec_mem(ptr: [*]align(page_size) u8, len: usize) void {
    assert(len > 0 and len % page_size == 0);
    assert(@intFromPtr(ptr) % page_size == 0);
    if (comptime builtin.target.os.tag == .macos) {
        _ = std.c.munmap(@ptrCast(ptr), len);
    } else if (comptime builtin.target.os.tag == .linux) {
        _ = std.os.linux.munmap(ptr, len);
    }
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
    assert(bytes.len > 0 and (bytes.len & 3) == 0);
    assert(lanes >= 1 and lanes <= 8);
    const mem = alloc_exec_mem(bytes) orelse return error.Unsupported;
    errdefer free_exec_mem(mem.ptr, mem.len);

    return common.link_prog(gpa, prog, lanes, mem.ptr[0..mem.len], sym_plan, offs);
}

const Patch = struct {
    pos: u32,
    is_cond: bool,
};

const JumpPatch = struct {
    patch: Patch,
    target_pc: u32,
};

const TapeCtx = struct {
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
    bail_patches: std.ArrayList(Patch) = .empty,
    done_patches: std.ArrayList(Patch) = .empty,
    jmp_patches: std.ArrayList(JumpPatch) = .empty,

    fn can_emit(self: *const TapeCtx, pc: u32) bool {
        assert(pc <= self.ops.len);
        assert(self.ctx.len == self.ops.len + 1);
        if (!self.is_action) return false;
        const k = self.ctx[pc];
        return k < 0 or self.loops.items[@intCast(k)].mode == .emit;
    }

    /// Analysis hook for `common`: this backend reports no decline reasons.
    pub fn reject(self: *const TapeCtx, reason: []const u8) error{Unsupported} {
        assert(reason.len > 0);
        assert(self.ops.len > 0);
        return error.Unsupported;
    }
};

const Compiler = struct {
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    cons_mask: ?WordVal = null,
    a: Asm,

    pub fn init(gpa: Allocator, prog: *const GpuProgram, lanes: u8) Compiler {
        assert(lanes >= 1 and lanes <= 8);
        assert(prog.vars.len > 0);
        return .{
            .gpa = gpa,
            .prog = prog,
            .lanes = lanes,
            .cons_mask = jrt.cons_read_mask(prog),
            .a = Asm.init(gpa),
        };
    }

    pub fn deinit(self: *Compiler) void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert(self.prog.vars.len > 0);
        self.a.deinit();
    }

    fn slot_disp(h: u32) i32 {
        assert(h < max_stack);
        assert(h <= 63);
        return @intCast(h * 8);
    }

    fn frame_size(max_h: i32, loop_bytes: u32) u32 {
        assert(max_h >= 0 and max_h <= max_stack);
        assert((loop_bytes & 7) == 0);
        const raw: u32 = @as(u32, @intCast(max_h)) * 8 + loop_bytes;
        const aligned: u32 = std.mem.alignForward(u32, raw, 16);
        assert((aligned & 15) == 0);
        return aligned;
    }

    fn cache_reg(idx: usize) Reg {
        assert(idx <= 1);
        assert(r_tos0 == .x14 and r_tos1 == .x15);
        return if (idx == 0) r_tos0 else r_tos1;
    }

    fn flush_cache(self: *Compiler, t: *TapeCtx, live_h: u32) Error!void {
        assert(live_h <= max_stack);
        common.discard_above(t, live_h);
        for (0..2) |k| {
            const s = t.cache_slot[k];
            if (s >= 0) {
                try self.a.str_u64(cache_reg(k), a64.sp, slot_disp(@intCast(s)));
                t.cache_slot[k] = -1;
            }
        }
        assert(t.cache_slot[0] == -1 and t.cache_slot[1] == -1);
    }

    fn alloc_cache_slot(self: *Compiler, t: *TapeCtx, h: u32) Error!Reg {
        assert(h < max_stack);
        common.discard_above(t, h + 1);
        const hi: i32 = @intCast(h);
        if (t.cache_slot[0] == hi) return r_tos0;
        if (t.cache_slot[1] == hi) return r_tos1;
        if (t.cache_slot[0] < 0) {
            t.cache_slot[0] = hi;
            return r_tos0;
        }
        if (t.cache_slot[1] < 0) {
            t.cache_slot[1] = hi;
            return r_tos1;
        }
        const ev: usize = if (t.cache_slot[0] < t.cache_slot[1]) 0 else 1;
        const reg = cache_reg(ev);
        try self.a.str_u64(reg, a64.sp, slot_disp(@intCast(t.cache_slot[ev])));
        t.cache_slot[ev] = hi;
        assert(t.cache_slot[0] != t.cache_slot[1]);
        return reg;
    }

    fn load_slot(self: *Compiler, t: *const TapeCtx, dst: Reg, h: u32) Error!void {
        assert(h < max_stack);
        assert(dst != r_tos0 and dst != r_tos1 and dst != .sp_zr);
        const hi: i32 = @intCast(h);
        if (t.cache_slot[0] == hi) {
            try self.a.mov_rr64(dst, r_tos0);
        } else if (t.cache_slot[1] == hi) {
            try self.a.mov_rr64(dst, r_tos1);
        } else {
            try self.a.ldr_u64(dst, a64.sp, slot_disp(h));
        }
    }

    fn store_slot(self: *Compiler, t: *TapeCtx, h: u32, src: Reg) Error!void {
        assert(h < max_stack);
        assert(src != r_tos0 and src != r_tos1 and src != .sp_zr);
        const dst = try self.alloc_cache_slot(t, h);
        try self.a.mov_rr64(dst, src);
    }

    fn store_imm_slot(self: *Compiler, t: *TapeCtx, h: u32, v: u64) Error!void {
        assert(h < max_stack);
        const dst = try self.alloc_cache_slot(t, h);
        try self.a.mov_ri64(dst, v);
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- encoding & branch helpers

    fn emit_sub_sp(self: *Compiler, bytes: u32) Error!void {
        assert((bytes & 15) == 0);
        assert(bytes <= 65536);
        const hi = bytes & ~@as(u32, 0xFFF);
        const lo = bytes & 0xFFF;
        if (hi > 0) try self.a.sub_ri64(a64.sp, a64.sp, hi);
        if (lo > 0) try self.a.sub_ri64(a64.sp, a64.sp, lo);
    }

    fn emit_add_sp(self: *Compiler, bytes: u32) Error!void {
        assert((bytes & 15) == 0);
        assert(bytes <= 65536);
        const hi = bytes & ~@as(u32, 0xFFF);
        const lo = bytes & 0xFFF;
        if (hi > 0) try self.a.add_ri64(a64.sp, a64.sp, hi);
        if (lo > 0) try self.a.add_ri64(a64.sp, a64.sp, lo);
    }

    fn emit_far_jcc(self: *Compiler, cc: Cc) Error!u32 {
        assert(@backingInt(cc) <= 0xD);
        const skip = try self.a.b_cond_placeholder(cc.invert());
        const p = try self.a.b_placeholder();
        self.a.patch_cond(skip);
        assert(self.a.pos() == p + 4);
        return p;
    }

    fn emit_far_cbz(self: *Compiler, is64: bool, reg: Reg) Error!u32 {
        assert(reg != .sp_zr);
        const skip = try self.a.cbnz_placeholder(is64, reg);
        const p = try self.a.b_placeholder();
        self.a.patch_cond(skip);
        assert(self.a.pos() == p + 4);
        return p;
    }

    fn emit_far_cbnz(self: *Compiler, is64: bool, reg: Reg) Error!u32 {
        assert(reg != .sp_zr);
        const skip = try self.a.cbz_placeholder(is64, reg);
        const p = try self.a.b_placeholder();
        self.a.patch_cond(skip);
        assert(self.a.pos() == p + 4);
        return p;
    }

    fn emit_patch_jcc(self: *Compiler, use_far: bool, cc: Cc) Error!Patch {
        assert(@backingInt(cc) <= 0xD);
        if (use_far) {
            const p = try self.emit_far_jcc(cc);
            assert((p & 3) == 0);
            return .{ .pos = p, .is_cond = false };
        }
        const p = try self.a.b_cond_placeholder(cc);
        assert((p & 3) == 0);
        return .{ .pos = p, .is_cond = true };
    }

    fn emit_patch_cbz(self: *Compiler, use_far: bool, is64: bool, reg: Reg) Error!Patch {
        assert(reg != .sp_zr);
        if (use_far) {
            const p = try self.emit_far_cbz(is64, reg);
            assert((p & 3) == 0);
            return .{ .pos = p, .is_cond = false };
        }
        const p = try self.a.cbz_placeholder(is64, reg);
        assert((p & 3) == 0);
        return .{ .pos = p, .is_cond = true };
    }

    fn emit_patch_cbnz(self: *Compiler, use_far: bool, is64: bool, reg: Reg) Error!Patch {
        assert(reg != .sp_zr);
        if (use_far) {
            const p = try self.emit_far_cbnz(is64, reg);
            assert((p & 3) == 0);
            return .{ .pos = p, .is_cond = false };
        }
        const p = try self.a.cbnz_placeholder(is64, reg);
        assert((p & 3) == 0);
        return .{ .pos = p, .is_cond = true };
    }

    fn patch_to(self: *Compiler, p: Patch, target: u32) void {
        assert((p.pos & 3) == 0 and (target & 3) == 0);
        assert(p.pos < self.a.pos());
        if (p.is_cond) {
            self.a.patch_cond_to(p.pos, target);
        } else {
            self.a.patch_b_to(p.pos, target);
        }
    }

    fn emit_bail_jcc(self: *Compiler, t: *TapeCtx, cc: Cc) Error!void {
        assert(t.ops.len > 0);
        const p = try self.emit_patch_jcc(t.use_far, cc);
        try t.bail_patches.append(self.gpa, p);
        assert(t.bail_patches.items.len > 0);
    }

    fn emit_bail_cbz(self: *Compiler, t: *TapeCtx, is64: bool, reg: Reg) Error!void {
        assert(t.ops.len > 0);
        const p = try self.emit_patch_cbz(t.use_far, is64, reg);
        try t.bail_patches.append(self.gpa, p);
        assert(t.bail_patches.items.len > 0);
    }

    fn emit_bail_cbnz(self: *Compiler, t: *TapeCtx, is64: bool, reg: Reg) Error!void {
        assert(t.ops.len > 0);
        const p = try self.emit_patch_cbnz(t.use_far, is64, reg);
        try t.bail_patches.append(self.gpa, p);
        assert(t.bail_patches.items.len > 0);
    }

    fn emit_bail_jmp(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0);
        const p = try self.a.b_placeholder();
        try t.bail_patches.append(self.gpa, .{ .pos = p, .is_cond = false });
        assert(t.bail_patches.items.len > 0);
    }

    fn emit_done_jmp(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0);
        const p = try self.a.b_placeholder();
        try t.done_patches.append(self.gpa, .{ .pos = p, .is_cond = false });
        assert(t.done_patches.items.len > 0);
    }

    fn emit_as_bool(self: *Compiler, t: *TapeCtx, reg: Reg) Error!void {
        assert(t.ops.len > 0 and reg != .sp_zr);
        try self.a.cmp_ri64(reg, 1);
        try self.emit_bail_jcc(t, .hi);
        assert(self.a.pos() > 0);
    }

    fn emit_as_int(self: *Compiler, t: *TapeCtx, reg: Reg, tmp: Reg) Error!void {
        assert(reg != tmp and reg != .sp_zr and tmp != .sp_zr);
        try self.a.sxtw(tmp, reg);
        try self.a.cmp_rr64(reg, tmp);
        try self.emit_bail_jcc(t, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_cmp_u64_imm(self: *Compiler, reg: Reg, v: u64) Error!void {
        assert(reg != .x17 and reg != .sp_zr);
        if (v <= 4095) {
            try self.a.cmp_ri64(reg, @intCast(v));
        } else {
            try self.a.mov_ri64(.x17, v);
            try self.a.cmp_rr64(reg, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_cmp_i32_imm(self: *Compiler, reg: Reg, iv: i32) Error!void {
        assert(reg != .x17 and reg != .sp_zr);
        if (iv >= 0 and iv <= 4095) {
            try self.a.cmp_ri32(reg, @intCast(iv));
        } else if (iv < 0 and iv >= -4095) {
            try self.a.cmn_ri32(reg, @intCast(-@as(i64, iv)));
        } else {
            try self.a.mov_ri32(.x17, @bitCast(iv));
            try self.a.cmp_rr32(reg, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_add_i64_imm(self: *Compiler, dst: Reg, src: Reg, delta: i64) Error!void {
        assert(dst != .x17 and src != .x17 and dst != .sp_zr and src != .sp_zr);
        if (delta == 0) {
            if (dst != src) try self.a.mov_rr64(dst, src);
            return;
        }
        if (delta > 0 and delta <= 4095) {
            try self.a.add_ri64(dst, src, @intCast(delta));
        } else if (delta < 0 and delta >= -4095) {
            try self.a.sub_ri64(dst, src, @intCast(-delta));
        } else {
            try self.a.mov_ri64(.x17, @bitCast(delta));
            try self.a.add_rr64(dst, src, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_sub_u64_imm(self: *Compiler, dst: Reg, src: Reg, v: u64) Error!void {
        assert(dst != .x17 and src != .x17 and dst != .sp_zr and src != .sp_zr);
        if (v == 0) {
            if (dst != src) try self.a.mov_rr64(dst, src);
            return;
        }
        if (v <= 4095) {
            try self.a.sub_ri64(dst, src, @intCast(v));
        } else {
            try self.a.mov_ri64(.x17, v);
            try self.a.sub_rr64(dst, src, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_and_u64_imm(self: *Compiler, dst: Reg, src: Reg, mask: u64) Error!void {
        assert(dst != .x17 and src != .x17 and dst != .sp_zr and src != .sp_zr);
        if (mask == std.math.maxInt(u64)) {
            if (dst != src) try self.a.mov_rr64(dst, src);
            return;
        }
        if (mask == 0) {
            try self.a.movz(false, dst, 0, 0);
            return;
        }
        try self.a.mov_ri64(.x17, mask);
        try self.a.and_rr64(dst, src, .x17);
        assert(self.a.pos() > 0);
    }

    fn emit_orr_u64_imm(self: *Compiler, dst: Reg, src: Reg, bits: u64) Error!void {
        assert(dst != .x17 and src != .x17 and dst != .sp_zr and src != .sp_zr);
        if (bits == 0) {
            if (dst != src) try self.a.mov_rr64(dst, src);
            return;
        }
        try self.a.mov_ri64(.x17, bits);
        try self.a.orr_rr64(dst, src, .x17);
        assert(self.a.pos() > 0);
    }

    fn emit_bic_u64_imm(self: *Compiler, dst: Reg, src: Reg, bits: u64) Error!void {
        assert(dst != .x17 and src != .x17 and dst != .sp_zr and src != .sp_zr);
        if (bits == 0) {
            if (dst != src) try self.a.mov_rr64(dst, src);
            return;
        }
        try self.a.mov_ri64(.x17, bits);
        try self.a.bic_rr64(dst, src, .x17);
        assert(self.a.pos() > 0);
    }

    /// Extracts raw unsigned `width`-bit field at `off` from `[base + lane*8]` into `dst`.
    /// Uses single-instruction `ubfx` for single-lane fields and `extr` + `ubfx` for cross-lane.
    fn emit_gf(self: *Compiler, base: Reg, off: u16, width: u8, dst: Reg, tmp: Reg) Error!void {
        assert(dst != base and tmp != base and dst != tmp);
        assert(width <= 64);
        if (width == 0) {
            try self.a.movz(false, dst, 0, 0);
            return;
        }
        const ln: i32 = @intCast((off >> 6) * 8);
        const sh: u6 = @truncate(off);
        try self.a.ldr_u64(dst, base, ln);
        if (@as(u32, sh) + width <= 64) {
            if (sh != 0 or width != 64) try self.a.ubfx64(dst, dst, sh, @intCast(width));
            return;
        }
        try self.a.ldr_u64(tmp, base, ln + 8);
        try self.a.extr64(dst, tmp, dst, sh);
        if (width < 64) try self.a.ubfx64(dst, dst, 0, @intCast(width));
    }

    /// Writes `width`-bit raw value in `val` into `ctx.os` at bit `off` (clobbers `x2`, `x3`).
    fn emit_setf_os(self: *Compiler, off: u16, width: u8, val: Reg) Error!void {
        assert(width <= 64 and val != .x2 and val != .x3 and val != .sp_zr);
        if (width == 0) return;
        const ln: usize = off >> 6;
        const sh: u6 = @truncate(off);
        const d0: i32 = off_os + @as(i32, @intCast(ln * 8));
        if (@as(u32, sh) + width <= 64) {
            if (sh == 0 and width == 64) {
                try self.a.str_u64(val, r_ctx, d0);
                return;
            }
            try self.a.ldr_u64(.x2, r_ctx, d0);
            try self.a.bfi64(.x2, val, sh, @intCast(width));
            try self.a.str_u64(.x2, r_ctx, d0);
            return;
        }
        const lo_w: u6 = @intCast(64 - @as(u32, sh));
        const hi_w: u7 = @intCast(@as(u32, width) - lo_w);
        try self.a.ldr_u64(.x2, r_ctx, d0);
        try self.a.bfi64(.x2, val, sh, lo_w);
        try self.a.str_u64(.x2, r_ctx, d0);
        try self.a.lsr_ri64(.x3, val, lo_w);
        try self.a.ldr_u64(.x2, r_ctx, d0 + 8);
        try self.a.bfi64(.x2, .x3, 0, hi_w);
        try self.a.str_u64(.x2, r_ctx, d0 + 8);
        assert(self.a.pos() > 0);
    }

    /// Jumps to `fails` if `(base[ln] & mask[ln]) != val[ln]` for any lane (clobbers `x0`, `x17`).
    fn emit_mtest_fail(
        self: *Compiler,
        base: Reg,
        mask: WordVal,
        val: WordVal,
        fails: *std.ArrayList(u32),
    ) Error!void {
        assert(self.lanes >= 1 and base != .x0 and base != .x17);
        for (0..self.lanes) |ln| {
            const m = mask[ln];
            const v = val[ln];
            if (m == 0) {
                if (v != 0) {
                    try fails.append(self.gpa, try self.a.b_placeholder());
                    return;
                }
                continue;
            }
            try self.a.ldr_u64(.x0, base, @intCast(ln * 8));
            if (m != std.math.maxInt(u64)) try self.emit_and_u64_imm(.x0, .x0, m);
            if (v == 0) {
                try fails.append(self.gpa, try self.emit_far_cbnz(true, .x0));
            } else {
                try self.emit_cmp_u64_imm(.x0, v);
                try fails.append(self.gpa, try self.emit_far_jcc(.ne));
            }
        }
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- expand_all & dispatch

    pub fn compile_expand_all(
        self: *Compiler,
        bit_off: ?u32,
        delta_offs: []const u32,
        act_offs: []const u32,
        act_guards: []const LeadingGuard,
    ) Error!u32 {
        assert(bit_off != null or delta_offs.len > 0 or act_offs.len > 0);
        assert(act_offs.len == act_guards.len);
        const start = self.a.pos();
        try self.a.stp_pre(.fp, .lr, a64.sp, -48);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        try self.a.stp_off(.x21, .x22, a64.sp, 32);
        try self.a.mov_rr64(r_ctx, .x0);
        try self.a.ldr_u64(r_cur, r_ctx, off_cur);

        var fails: std.ArrayList(u32) = .empty;
        defer fails.deinit(self.gpa);
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);

        if (bit_off) |off| try self.emit_expand_call(off, &fails);
        for (self.prog.delta_rules, delta_offs) |dr, off| {
            var skips: std.ArrayList(u32) = .empty;
            defer skips.deinit(self.gpa);
            try self.emit_mtest_fail(r_cur, dr.rule.guard_mask, dr.rule.guard_val, &skips);
            try self.emit_expand_call(off, &fails);
            const np = self.a.pos();
            for (skips.items) |p| self.a.patch_b_to(p, np);
        }
        try self.emit_expand_actions(act_offs, act_guards, &fails, &bails);
        try self.a.movz(false, .x0, 0, 0);
        if (bails.items.len > 0) {
            const j_ok = try self.a.b_placeholder();
            const bpos = self.a.pos();
            for (bails.items) |p| self.a.patch_b_to(p, bpos);
            try self.a.mov_ri32(.x0, emit.status_bail);
            self.a.patch_b(j_ok);
        }
        const done_pos = self.a.pos();
        for (fails.items) |p| self.a.patch_b_to(p, done_pos);
        try self.a.ldp_off(.x21, .x22, a64.sp, 32);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, 48);
        try self.a.ret();
        assert(self.a.pos() > start);
        return start;
    }

    fn emit_expand_actions(
        self: *Compiler,
        act_offs: []const u32,
        act_guards: []const LeadingGuard,
        fails: *std.ArrayList(u32),
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(act_offs.len == act_guards.len);
        var i: usize = 0;
        while (i < act_offs.len) {
            switch (act_guards[i]) {
                .none => {
                    try self.emit_expand_call(act_offs[i], fails);
                    i += 1;
                },
                .guard_mask => |gm| {
                    i = try self.emit_guard_mask_run(act_offs, act_guards, i, gm.mask, fails);
                },
                .bit_test => |bt| {
                    const ln: i32 = @intCast((bt.bit >> 6) * 8);
                    const sh: u6 = @truncate(bt.bit);
                    try self.a.ldr_u64(.x0, r_cur, ln);
                    try self.a.ubfx64(.x0, .x0, sh, 1);
                    const j_skip = if (bt.want == 1)
                        try self.emit_far_cbz(false, .x0)
                    else
                        try self.emit_far_cbnz(false, .x0);
                    var j_skip2: ?u32 = null;
                    if (bt.then_fe) |fe| {
                        try self.emit_gf(r_cur, fe.off, fe.width, .x0, .x2);
                        if (fe.max_code < ir.mask64(fe.width)) {
                            try self.emit_cmp_u64_imm(.x0, fe.max_code);
                            try bails.append(self.gpa, try self.emit_far_jcc(.hi));
                        }
                        try self.emit_cmp_u64_imm(.x0, fe.imm);
                        j_skip2 = try self.emit_far_jcc(.ne);
                    }
                    try self.emit_expand_call(act_offs[i], fails);
                    const end_bt = self.a.pos();
                    self.a.patch_b_to(j_skip, end_bt);
                    if (j_skip2) |j2| self.a.patch_b_to(j2, end_bt);
                    i += 1;
                },
                .field_eq => |fe| {
                    i = try self.emit_field_eq_run(act_offs, act_guards, i, fe, fails, bails);
                },
            }
        }
        assert(i == act_offs.len);
    }

    fn emit_field_eq_run(
        self: *Compiler,
        act_offs: []const u32,
        act_guards: []const LeadingGuard,
        start_i: usize,
        first: FieldEqGuard,
        fails: *std.ArrayList(u32),
        bails: *std.ArrayList(u32),
    ) Error!usize {
        assert(start_i < act_offs.len and first.width > 0);
        var cases: std.ArrayList(ValCase) = .empty;
        defer cases.deinit(self.gpa);
        var i = start_i;
        while (i < act_offs.len and act_guards[i] == .field_eq) {
            const g = act_guards[i].field_eq;
            if (g.off != first.off or g.width != first.width or g.max_code != first.max_code) break;
            if (common.cases_has_val(cases.items, g.imm)) break;
            const lo = i;
            while (i < act_offs.len and act_guards[i] == .field_eq) {
                const g2 = act_guards[i].field_eq;
                if (g2.off != first.off or g2.width != first.width or
                    g2.max_code != first.max_code or g2.imm != g.imm) break;
                i += 1;
            }
            try cases.append(self.gpa, .{ .val = g.imm, .lo = lo, .hi = i });
        }
        try self.emit_gf(r_cur, first.off, first.width, r_val, .x2);
        if (first.max_code < ir.mask64(first.width)) {
            try self.emit_cmp_u64_imm(r_val, first.max_code);
            try bails.append(self.gpa, try self.emit_far_jcc(.hi));
        }
        try self.emit_val_dispatch(act_offs, cases.items, fails);
        assert(i > start_i);
        return i;
    }

    fn emit_guard_mask_run(
        self: *Compiler,
        act_offs: []const u32,
        act_guards: []const LeadingGuard,
        start_i: usize,
        mask: WordVal,
        fails: *std.ArrayList(u32),
    ) Error!usize {
        assert(start_i < act_offs.len and self.lanes >= 1);
        if (common.single_active_lane(self.lanes, mask)) |ln| {
            const m = mask[ln];
            const tz: u6 = @intCast(@ctz(m));
            const wd: u8 = @intCast(@popCount(m));
            const contig = (m >> tz) == ir.mask64(wd);
            var cases: std.ArrayList(ValCase) = .empty;
            defer cases.deinit(self.gpa);
            const end_i = try common.collect_mask_cases(
                self.gpa,
                self.lanes,
                act_guards,
                start_i,
                mask,
                ln,
                contig,
                &cases,
            );
            if (cases.items.len >= 2) {
                if (contig) {
                    try self.emit_gf(r_cur, @intCast(ln * 64 + tz), wd, r_val, .x2);
                } else {
                    try self.a.ldr_u64(r_val, r_cur, @intCast(ln * 8));
                    if (m != std.math.maxInt(u64)) try self.emit_and_u64_imm(r_val, r_val, m);
                }
                try self.emit_val_dispatch(act_offs, cases.items, fails);
                assert(end_i > start_i);
                return end_i;
            }
        }
        const gm = act_guards[start_i].guard_mask;
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        try self.emit_mtest_fail(r_cur, gm.mask, gm.val, &skips);
        try self.emit_expand_call(act_offs[start_i], fails);
        const np = self.a.pos();
        for (skips.items) |p| self.a.patch_b_to(p, np);
        return start_i + 1;
    }

    fn emit_val_dispatch(
        self: *Compiler,
        act_offs: []const u32,
        cases: []const ValCase,
        fails: *std.ArrayList(u32),
    ) Error!void {
        assert(cases.len >= 1);
        assert(act_offs.len > 0);
        if (cases.len < 4) return self.emit_val_linear(act_offs, cases, fails);
        var min_v = cases[0].val;
        var max_v = cases[0].val;
        for (cases[1..]) |cs| {
            if (cs.val < min_v) min_v = cs.val;
            if (cs.val > max_v) max_v = cs.val;
        }
        const diff = max_v - min_v;
        if (diff < max_jtab_span and diff + 1 <= cases.len * 2) {
            return self.emit_val_jtab(act_offs, cases, min_v, diff + 1, fails);
        }
        return self.emit_val_bsearch(act_offs, cases, fails);
    }

    fn emit_val_linear(
        self: *Compiler,
        act_offs: []const u32,
        cases: []const ValCase,
        fails: *std.ArrayList(u32),
    ) Error!void {
        assert(cases.len >= 1 and cases.len <= 4);
        var done_jmps: [4]u32 = undefined;
        var nd: usize = 0;
        for (cases, 0..) |cs, ci| {
            try self.emit_cmp_u64_imm(r_val, cs.val);
            const j_next = try self.emit_far_jcc(.ne);
            for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
            if (ci + 1 < cases.len) {
                assert(nd < done_jmps.len);
                done_jmps[nd] = try self.a.b_placeholder();
                nd += 1;
            }
            self.a.patch_b(j_next);
        }
        const done_pos = self.a.pos();
        for (done_jmps[0..nd]) |p| self.a.patch_b_to(p, done_pos);
        assert(done_pos > 0);
    }

    /// Read-only W^X PC-relative jump table (`adr` + `ldrsw` + `add` + `br`).
    fn emit_val_jtab(
        self: *Compiler,
        act_offs: []const u32,
        cases: []const ValCase,
        min_v: u64,
        span: u64,
        fails: *std.ArrayList(u32),
    ) Error!void {
        assert(cases.len >= 4 and span >= cases.len and span <= max_jtab_span);
        assert(span <= std.math.maxInt(usize));
        try self.a.mov_rr64(.x0, r_val);
        if (min_v != 0) try self.emit_sub_u64_imm(.x0, .x0, min_v);
        try self.emit_cmp_u64_imm(.x0, span);
        const j_oob = try self.emit_far_jcc(.cs);
        const adr_pos = try self.a.adr_placeholder(.x1);
        try self.a.ldrsw_reg_lsl2(.x2, .x1, .x0);
        try self.a.add_rr64(.x2, .x1, .x2);
        try self.a.br(.x2);
        const tbl_pos = self.a.pos();
        self.a.patch_adr_to(adr_pos, tbl_pos);
        const span_u: usize = @intCast(span);
        try self.a.buf.appendNTimes(self.a.gpa, 0, span_u * 4);
        var done_jmps: std.ArrayList(u32) = .empty;
        defer done_jmps.deinit(self.gpa);
        var filled: [max_jtab_span]bool = @splat(false);
        for (cases, 0..) |cs, ci| {
            const idx: usize = @intCast(cs.val - min_v);
            assert(idx < span_u and !filled[idx]);
            filled[idx] = true;
            const off: i32 = @intCast(self.a.pos() - tbl_pos);
            const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(i32, off));
            @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &bytes);
            for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
            if (ci + 1 < cases.len) try done_jmps.append(self.gpa, try self.a.b_placeholder());
        }
        const done_pos = self.a.pos();
        self.a.patch_b_to(j_oob, done_pos);
        for (done_jmps.items) |p| self.a.patch_b_to(p, done_pos);
        const done_off: i32 = @intCast(done_pos - tbl_pos);
        const done_bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(i32, done_off));
        for (0..span_u) |idx| {
            if (!filled[idx]) @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &done_bytes);
        }
    }

    fn emit_val_bsearch(
        self: *Compiler,
        act_offs: []const u32,
        cases: []const ValCase,
        fails: *std.ArrayList(u32),
    ) Error!void {
        assert(cases.len >= 4);
        const sorted = try self.gpa.dupe(ValCase, cases);
        defer self.gpa.free(sorted);
        std.mem.sort(ValCase, sorted, {}, common.val_case_less);
        const Node = struct { lo: usize, hi: usize, patch: ?u32 };
        var stack: [64]Node = undefined;
        var sp: usize = 1;
        stack[0] = .{ .lo = 0, .hi = sorted.len, .patch = null };
        var done_jmps: std.ArrayList(u32) = .empty;
        defer done_jmps.deinit(self.gpa);
        while (sp > 0) {
            sp -= 1;
            const nd = stack[sp];
            if (nd.patch) |p| self.a.patch_b(p);
            if (nd.hi - nd.lo <= 3) {
                try self.emit_val_linear(act_offs, sorted[nd.lo..nd.hi], fails);
                if (sp > 0) try done_jmps.append(self.gpa, try self.a.b_placeholder());
                continue;
            }
            const mid = nd.lo + (nd.hi - nd.lo) / 2;
            try self.emit_cmp_u64_imm(r_val, sorted[mid].val);
            const j_right = try self.emit_far_jcc(.cs);
            assert(sp + 2 <= stack.len);
            stack[sp] = .{ .lo = mid, .hi = nd.hi, .patch = j_right };
            sp += 1;
            stack[sp] = .{ .lo = nd.lo, .hi = mid, .patch = null };
            sp += 1;
        }
        const done_pos = self.a.pos();
        for (done_jmps.items) |p| self.a.patch_b_to(p, done_pos);
        assert(done_pos > 0);
    }

    fn emit_expand_call(self: *Compiler, off: u32, fails: *std.ArrayList(u32)) Error!void {
        assert(off < self.a.pos() and (off & 3) == 0);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.bl_to(off);
        try fails.append(self.gpa, try self.emit_far_cbnz(false, .x0));
        assert(fails.items.len > 0);
    }

    // ---------------------------------------------------------------- tape compilation

    pub fn compile_pred(self: *Compiler, range: ir.Range) Error!u32 {
        assert(range.len > 0);
        const ops = common.slice_ops(self.prog, range) orelse return error.Unsupported;
        var t = try self.init_tape(ops, false, 0, 0, gpu_ir.all_invariants);
        defer self.deinit_tape(&t);
        try self.analyze_tape(&t);
        if (t.in_h[ops.len] >= 0 and t.in_h[ops.len] != 1) return error.Unsupported;

        const start = self.a.pos();
        const fsz = frame_size(t.max_h, t.loop_bytes);
        try self.emit_prologue(&t, fsz);
        try self.emit_tape_body(&t);
        if (t.in_h[ops.len] >= 0 and t.is_target[ops.len]) {
            try self.flush_cache(&t, @intCast(t.in_h[ops.len]));
        }
        t.pc_pos[ops.len] = self.a.pos();
        if (t.in_h[ops.len] == 1) {
            try self.load_slot(&t, .x0, 0);
            try self.emit_as_bool(&t, .x0);
            try self.a.str_u32(.x0, r_out_ok, 0);
            try self.a.movz(false, .x0, 0, 0);
            try self.emit_done_jmp(&t);
        }
        try self.emit_epilogue(&t, fsz, 1);
        assert(self.a.pos() > start);
        return start;
    }

    pub fn compile_action(self: *Compiler, act: gpu_ir.GpuAction, lg: LeadingGuard) Error!u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (act.ops.len == 0) return error.Unsupported;
        const ops = common.slice_ops(self.prog, act.ops) orelse return error.Unsupported;
        const skip_ops: u32 = switch (lg) {
            .field_eq => 4,
            .bit_test => |bt| bt.skip_ops,
            else => 0,
        };
        const entry = act.entry + skip_ops;
        if (entry > ops.len) return error.Unsupported;
        var t = try self.init_tape(ops, true, entry, act.action_id, act.inv_mask);
        defer self.deinit_tape(&t);
        t.skip_cons = jrt.action_can_skip_cons(self.prog, act, self.cons_mask);
        try self.analyze_tape(&t);
        if (t.in_h[ops.len] > 0) return error.Unsupported;

        const start = self.a.pos();
        const fsz = frame_size(t.max_h, t.loop_bytes);
        try self.emit_prologue(&t, fsz);
        try self.emit_action_pre_guards(&t, act, lg == .guard_mask);
        try self.emit_tape_body(&t);
        if (t.in_h[ops.len] >= 0 and t.is_target[ops.len]) {
            try self.flush_cache(&t, @intCast(t.in_h[ops.len]));
        }
        t.pc_pos[ops.len] = self.a.pos();
        if (t.in_h[ops.len] == 0) {
            if (t.first_write_pc == ops.len) {
                try self.a.movz(false, .x0, 0, 0);
                try self.emit_done_jmp(&t);
            } else {
                try self.emit_action_tail_check(&t);
            }
        }
        try self.emit_epilogue(&t, fsz, emit.status_bail);
        assert(self.a.pos() > start);
        return start;
    }

    fn init_tape(
        self: *Compiler,
        ops: []const GpuOp,
        is_action: bool,
        entry: u32,
        aid: u32,
        im: u64,
    ) Error!TapeCtx {
        assert(ops.len > 0 and entry <= ops.len);
        const in_h = try self.gpa.alloc(i32, ops.len + 1);
        errdefer self.gpa.free(in_h);
        const ctx = try self.gpa.alloc(i32, ops.len + 1);
        errdefer self.gpa.free(ctx);
        const bail_at = try self.gpa.alloc(bool, ops.len + 1);
        errdefer self.gpa.free(bail_at);
        const pc_pos = try self.gpa.alloc(u32, ops.len + 1);
        errdefer self.gpa.free(pc_pos);
        const is_tgt = try common.mark_jump_targets(true, self.gpa, ops);
        errdefer self.gpa.free(is_tgt);
        const pflags = if (is_action) PredFlags{} else common.scan_pred_flags(true, ops);
        assert(in_h.len == ops.len + 1);
        return .{
            .ops = ops,
            .in_h = in_h,
            .ctx = ctx,
            .bail_at = bail_at,
            .pc_pos = pc_pos,
            .is_target = is_tgt,
            .use_far = ops.len > far_tape_threshold,
            .is_action = is_action,
            .entry = entry,
            .first_write_pc = if (is_action) common.compute_first_write_pc(true, ops, entry) else 0,
            .pred_uses_locals = pflags.uses_locals,
            .pred_uses_at = pflags.uses_at,
            .aid = aid,
            .im = im,
        };
    }

    fn deinit_tape(self: *Compiler, t: *TapeCtx) void {
        assert(t.in_h.len == t.ops.len + 1);
        assert(t.ctx.len == t.ops.len + 1);
        self.gpa.free(t.in_h);
        self.gpa.free(t.ctx);
        self.gpa.free(t.bail_at);
        self.gpa.free(t.pc_pos);
        self.gpa.free(t.is_target);
        t.loops.deinit(self.gpa);
        t.bail_patches.deinit(self.gpa);
        t.done_patches.deinit(self.gpa);
        t.jmp_patches.deinit(self.gpa);
    }

    fn emit_zero_action_ctx(self: *Compiler) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        try self.a.movz(false, .x0, 0, 0);
        if (self.lanes == 1) {
            try self.a.str_u64(a64.xzr, r_ctx, off_os);
            try self.a.str_u64(a64.xzr, r_ctx, off_oa);
        } else {
            var ln: usize = 0;
            while (ln < self.lanes) : (ln += 2) {
                const d: i32 = @intCast(ln * 8);
                try self.a.stp_off(.x0, .x0, r_ctx, off_os + d);
                try self.a.stp_off(.x0, .x0, r_ctx, off_oa + d);
            }
        }
        try self.a.stp_off(.x0, .x0, r_ctx, off_lm); // lm (304) + lg (312)
        try self.a.str_u64(a64.xzr, r_ctx, off_ath); // ath (328, u32) + emit_count (332, u32)
        comptime {
            assert(off_lm + 8 == off_lg);
            assert(off_ath + 4 == off_emit_cnt and (off_ath & 7) == 0);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_prologue(self: *Compiler, t: *const TapeCtx, fsz: u32) Error!void {
        assert((fsz & 15) == 0);
        const save_bytes: i32 = if (t.is_action) 32 else 48;
        try self.a.stp_pre(.fp, .lr, a64.sp, -save_bytes);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        if (!t.is_action) try self.a.stp_off(.x21, .x22, a64.sp, 32);
        try self.a.mov_rr64(r_ctx, .x0);
        if (t.is_action) {
            try self.a.ldr_u64(r_cur, r_ctx, off_cur);
        } else {
            try self.a.mov_rr64(r_cur, .x1);
            try self.a.mov_rr64(r_nx, .x2);
            try self.a.mov_rr64(r_out_ok, .x3);
            if (t.pred_uses_locals) try self.a.str_u64(a64.xzr, r_ctx, off_lm);
            if (t.pred_uses_at) try self.a.str_u32(a64.xzr, r_ctx, off_ath);
        }
        if (fsz > 0) try self.emit_sub_sp(fsz);
        assert(self.a.pos() > 0);
    }

    fn emit_action_tail_check(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.is_action);
        try self.a.ldr_u32(.x0, r_ctx, off_emit_cnt);
        const j_emitted = try self.a.cbnz_placeholder(false, .x0);
        try self.a.ldr_u64(.x0, r_ctx, off_lg);
        for (0..self.lanes) |ln| {
            try self.a.ldr_u64(.x1, r_ctx, off_oa + @as(i32, @intCast(ln * 8)));
            try self.a.orr_rr64(.x0, .x0, .x1);
        }
        try self.emit_bail_cbnz(t, true, .x0);
        self.a.patch_cond(j_emitted);
        try self.a.movz(false, .x0, 0, 0);
        try self.emit_done_jmp(t);
        assert(t.done_patches.items.len > 0);
    }

    fn emit_epilogue(self: *Compiler, t: *TapeCtx, fsz: u32, bail_code: u32) Error!void {
        assert((fsz & 15) == 0);
        const bail_pos = self.a.pos();
        for (t.bail_patches.items) |p| self.patch_to(p, bail_pos);
        try self.a.mov_ri32(.x0, bail_code);
        const done_pos = self.a.pos();
        for (t.done_patches.items) |p| self.patch_to(p, done_pos);
        for (t.jmp_patches.items) |jp| self.patch_to(jp.patch, t.pc_pos[jp.target_pc]);
        if (fsz > 0) try self.emit_add_sp(fsz);
        const save_bytes: i32 = if (t.is_action) 32 else 48;
        if (!t.is_action) try self.a.ldp_off(.x21, .x22, a64.sp, 32);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, save_bytes);
        try self.a.ret();
        assert(self.a.pos() > bail_pos);
    }

    fn emit_tape_body(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0 and t.entry <= t.ops.len);
        var i: usize = t.entry;
        while (i < t.ops.len) {
            const ih = t.in_h[i];
            if (ih >= 0 and t.is_target[i]) try self.flush_cache(t, @intCast(ih));
            t.pc_pos[i] = self.a.pos();
            if (t.is_action and i == t.first_write_pc) try self.emit_zero_action_ctx();
            if (t.ops[i] == .loop_end) {
                try self.emit_loop_end(t, @intCast(i));
                t.cache_slot = .{ -1, -1 };
                i += 1;
                continue;
            }
            if (ih < 0) {
                t.cache_slot = .{ -1, -1 };
                i += 1;
                continue;
            }
            if (t.bail_at[i]) {
                t.cache_slot = .{ -1, -1 };
                try self.emit_bail_jmp(t);
                i += 1;
                continue;
            }
            const h: u32 = @intCast(ih);
            const adv = try self.try_emit_fused(t, i, h);
            if (adv > 0) {
                i += adv;
                continue;
            }
            try self.emit_op(t, @intCast(i), t.ops[i], h);
            i += 1;
        }
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- instruction fusion

    fn can_fuse(t: *const TapeCtx, next_i: usize) bool {
        assert(t.ops.len > 0);
        assert(t.in_h.len == t.ops.len + 1);
        if (next_i >= t.ops.len or t.is_target[next_i] or t.bail_at[next_i]) return false;
        if (t.is_action and next_i == t.first_write_pc) return false;
        return t.in_h[next_i] >= 0;
    }

    fn try_emit_fused(self: *Compiler, t: *TapeCtx, i: usize, h: u32) Error!usize {
        assert(i < t.ops.len);
        assert(h <= max_stack);
        if (!can_fuse(t, i + 1)) return 0;
        const op0 = t.ops[i];
        const op1 = t.ops[i + 1];
        const pc1: u32 = @intCast(i + 1);
        switch (op0) {
            .read_field => |rf| if (try self.try_fuse_read_field_eq(t, i, h, rf)) return 4,
            .push => |v| return try self.try_fuse_push(t, i, h, v, op1),
            .read_bit => |bit| if (common.is_branch_op(op1)) {
                try self.emit_fused_read_bit_br(t, pc1, bit, op1, h);
                return 2;
            },
            .bool_not => if (common.is_branch_op(op1)) {
                try self.load_slot(t, .x0, h - 1);
                try self.emit_as_bool(t, .x0);
                common.discard_above(t, h - 1);
                if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 1);
                try self.a.cmp_ri32(.x0, 0);
                try self.emit_branch_cc(t, pc1, op1, .eq);
                return 2;
            },
            .eq => if (common.is_branch_op(op1)) {
                try self.load_slot(t, .x0, h - 2);
                try self.load_slot(t, .x1, h - 1);
                common.discard_above(t, h - 2);
                if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
                try self.a.cmp_rr64(.x0, .x1);
                try self.emit_branch_cc(t, pc1, op1, .eq);
                return 2;
            },
            .int_cmp => |cmp| if (common.is_branch_op(op1)) {
                try self.load_slot(t, .x0, h - 2);
                try self.emit_as_int(t, .x0, .x2);
                try self.load_slot(t, .x1, h - 1);
                try self.emit_as_int(t, .x1, .x2);
                common.discard_above(t, h - 2);
                if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
                try self.a.cmp_rr32(.x0, .x1);
                try self.emit_branch_cc(t, pc1, op1, cmp_cc(cmp));
                return 2;
            },
            .test_mask_any, .test_mask_none => if (common.is_branch_op(op1)) {
                try self.emit_fused_mask_br(t, pc1, op0, op1, h);
                return 2;
            },
            else => {},
        }
        return 0;
    }

    fn try_fuse_read_field_eq(
        self: *Compiler,
        t: *TapeCtx,
        i: usize,
        h: u32,
        rf: ir.FieldRead,
    ) Error!bool {
        assert(i < t.ops.len);
        const f = rf.field;
        if (rf.source != .current or f.int_base != null or f.width == 0 or f.width > 64) {
            return false;
        }
        if (@as(u32, f.offset) + f.width > self.prog.total_bits) return false;
        if (!can_fuse(t, i + 1) or !can_fuse(t, i + 2) or !can_fuse(t, i + 3)) return false;
        if (t.ops[i + 1] != .push or t.ops[i + 2] != .eq or !common.is_branch_op(t.ops[i + 3])) {
            return false;
        }
        try self.emit_gf(r_cur, f.offset, f.width, .x0, .x2);
        if (f.max_code < ir.mask64(f.width)) {
            try self.emit_cmp_u64_imm(.x0, f.max_code);
            try self.emit_bail_jcc(t, .hi);
        }
        const br = t.ops[i + 3];
        if (br != .guard_bail_if_false) try self.flush_cache(t, h);
        try self.emit_cmp_u64_imm(.x0, t.ops[i + 1].push);
        try self.emit_branch_cc(t, @intCast(i + 3), br, .eq);
        assert(self.a.pos() > 0);
        return true;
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
        assert(h <= max_stack);
        switch (op1) {
            .seq_index => |r| return if (try self.try_emit_const_seq_index(t, r, v, h)) 2 else 0,
            .store_local => |slot| {
                try self.a.mov_ri64(.x0, v);
                try self.emit_store_local_reg(t, @intCast(i + 1), slot, .x0);
                return 2;
            },
            .int_add, .int_sub => return self.try_fuse_push_addsub(t, h, v, op1 == .int_add),
            .eq => return self.emit_fuse_push_cmp(t, i, h, v, null),
            .int_cmp => |cmp| return self.emit_fuse_push_cmp(t, i, h, v, cmp),
            else => return 0,
        }
    }

    fn try_fuse_push_addsub(
        self: *Compiler,
        t: *TapeCtx,
        h: u32,
        v: u64,
        is_add: bool,
    ) Error!usize {
        assert(h >= 1 and h <= max_stack);
        const sv: i64 = @bitCast(v);
        const iv = std.math.cast(i32, sv) orelse return 0;
        try self.load_slot(t, .x0, h - 1);
        try self.emit_as_int(t, .x0, .x2);
        try self.a.mov_ri32(.x1, @bitCast(iv));
        if (is_add) {
            try self.a.adds_rr32(.x0, .x0, .x1);
        } else {
            try self.a.subs_rr32(.x0, .x0, .x1);
        }
        try self.emit_bail_jcc(t, .vs);
        try self.a.sxtw(.x0, .x0);
        try self.store_slot(t, h - 1, .x0);
        assert(self.a.pos() > 0);
        return 2;
    }

    fn emit_fuse_push_cmp(
        self: *Compiler,
        t: *TapeCtx,
        i: usize,
        h: u32,
        v: u64,
        int_cmp: ?ir.IntCmp,
    ) Error!usize {
        assert(i + 1 < t.ops.len and h >= 1);
        const cc: Cc = if (int_cmp) |c| cmp_cc(c) else .eq;
        const iv_opt: ?i32 = if (int_cmp != null)
            std.math.cast(i32, @as(i64, @bitCast(v)))
        else
            null;
        if (int_cmp != null and iv_opt == null) return 0;
        try self.load_slot(t, .x0, h - 1);
        if (int_cmp != null) try self.emit_as_int(t, .x0, .x2);
        const fused_br = can_fuse(t, i + 2) and common.is_branch_op(t.ops[i + 2]);
        if (fused_br) {
            const br = t.ops[i + 2];
            common.discard_above(t, h - 1);
            if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
            if (iv_opt) |iv| {
                try self.emit_cmp_i32_imm(.x0, iv);
            } else {
                try self.emit_cmp_u64_imm(.x0, v);
            }
            try self.emit_branch_cc(t, @intCast(i + 2), br, cc);
            assert(self.a.pos() > 0);
            return 3;
        }
        if (iv_opt) |iv| {
            try self.emit_cmp_i32_imm(.x0, iv);
        } else {
            try self.emit_cmp_u64_imm(.x0, v);
        }
        try self.a.cset32(.x0, cc);
        try self.store_slot(t, h - 1, .x0);
        assert(self.a.pos() > 0);
        return 2;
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
        try self.load_slot(t, .x0, h);
        try self.emit_cmp_u64_imm(.x0, seq.capacity);
        try self.emit_bail_jcc(t, .hi);
        try self.emit_cmp_u64_imm(.x0, @intCast(iv));
        try self.emit_bail_jcc(t, .cc);
        try self.emit_read_field(t, .{ .field = ef, .source = r.source }, h);
        assert(self.a.pos() > 0);
        return true;
    }

    fn emit_fused_read_bit_br(
        self: *Compiler,
        t: *TapeCtx,
        br_pc: u32,
        bit: u16,
        br: GpuOp,
        h: u32,
    ) Error!void {
        assert(common.is_branch_op(br));
        if (bit >= self.prog.total_bits) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        if (br != .guard_bail_if_false) try self.flush_cache(t, h);
        const ln: i32 = @intCast((bit >> 6) * 8);
        const sh: u6 = @truncate(bit);
        try self.a.ldr_u64(.x0, r_cur, ln);
        try self.a.ubfx64(.x0, .x0, sh, 1);
        try self.a.cmp_ri32(.x0, 0);
        try self.emit_branch_cc(t, br_pc, br, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_fused_mask_br(
        self: *Compiler,
        t: *TapeCtx,
        br_pc: u32,
        op: GpuOp,
        br: GpuOp,
        h: u32,
    ) Error!void {
        assert(common.is_branch_op(br));
        const m: WordVal = switch (op) {
            .test_mask_any => |w| w,
            .test_mask_none => |w| w,
            else => unreachable,
        };
        if (br != .guard_bail_if_false) try self.flush_cache(t, h);
        try self.a.movz(false, .x0, 0, 0);
        for (0..self.lanes) |ln| {
            if (m[ln] == 0) continue;
            try self.a.ldr_u64(.x1, r_cur, @intCast(ln * 8));
            try self.emit_and_u64_imm(.x1, .x1, m[ln]);
            try self.a.orr_rr64(.x0, .x0, .x1);
        }
        try self.a.cmp_ri64(.x0, 0);
        const cc: Cc = if (op == .test_mask_any) .ne else .eq;
        try self.emit_branch_cc(t, br_pc, br, cc);
        assert(self.a.pos() > 0);
    }

    fn emit_branch_cc(
        self: *Compiler,
        t: *TapeCtx,
        br_pc: u32,
        br: GpuOp,
        cc_true: Cc,
    ) Error!void {
        assert(common.is_branch_op(br) and br_pc < t.ops.len);
        switch (br) {
            .jump_if_true => |tgt| {
                const p = try self.emit_patch_jcc(t.use_far, cc_true);
                try t.jmp_patches.append(self.gpa, .{ .patch = p, .target_pc = tgt });
            },
            .jump_if_false => |tgt| {
                const p = try self.emit_patch_jcc(t.use_far, cc_true.invert());
                try t.jmp_patches.append(self.gpa, .{ .patch = p, .target_pc = tgt });
            },
            .guard_bail_if_false => {
                if (!t.can_emit(br_pc)) {
                    try self.emit_bail_jcc(t, cc_true.invert());
                    return;
                }
                const k = t.ctx[br_pc];
                if (k >= 0) {
                    const loop = t.loops.items[@intCast(k)];
                    assert(loop.mode == .emit);
                    assert(t.cache_slot[0] < 0 or t.cache_slot[0] >= loop.h0);
                    assert(t.cache_slot[1] < 0 or t.cache_slot[1] >= loop.h0);
                    const p = try self.emit_patch_jcc(t.use_far, cc_true.invert());
                    try t.jmp_patches.append(self.gpa, .{
                        .patch = p,
                        .target_pc = loop.end - 1,
                    });
                    return;
                }
                const j_ok = try self.a.b_cond_placeholder(cc_true);
                try self.a.movz(false, .x0, 0, 0);
                try self.emit_done_jmp(t);
                self.a.patch_cond(j_ok);
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- tape op dispatch

    fn emit_op(self: *Compiler, t: *TapeCtx, pc: u32, op: GpuOp, h: u32) Error!void {
        assert(h <= max_stack);
        assert(pc < t.ops.len);
        switch (op) {
            .push, .drop, .dup, .load_local, .store_local, .at, .save_at => {
                try self.emit_stack_op(t, pc, op, h);
            },
            .eq, .bool_not, .int_cmp, .int_in_range, .int_in_bit_mask, .int_in_slice => {
                try self.emit_logic_op(t, op, h);
            },
            .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
                try self.emit_arith_op(t, op, h);
            },
            .set_union, .set_inter, .set_diff, .set_subseteq, .set_card => {
                try self.emit_set_op(t, op, h);
            },
            .set_bit_test, .set_add_int, .set_rem_int => |dom| {
                try self.emit_set_elem_op(t, op, dom, h);
            },
            .read_bit, .read_next_bit, .read_field => try self.emit_read_op(t, op, h),
            .test_mask_any, .test_mask_all, .test_mask_none => try self.emit_mask_test(t, op, h),
            .jump, .jump_if_false, .jump_if_true, .guard_bail_if_false, .bail => {
                try self.emit_ctrl_op(t, pc, op, h);
            },
            .loop_int, .loop_idx, .loop_set_bit => try self.emit_loop_begin(t, pc, h),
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

    fn emit_store_local_reg(self: *Compiler, t: *TapeCtx, pc: u32, slot: u4, val: Reg) Error!void {
        assert(pc < t.ops.len);
        assert(val != .x2 and val != .x3 and val != .x4 and val != .x17);
        const k = t.ctx[pc];
        if (k >= 0) {
            const loop = t.loops.items[@intCast(k)];
            if (slot != loop.slot) {
                const meta_off: i32 = @intCast(loop.frame_off + 32);
                const sv_off = saved_local_off(loop, slot, self.lanes);
                const st_bit: u6 = @as(u6, 16) + slot;
                try self.a.ldr_u64(.x2, a64.sp, meta_off);
                const j_saved = try self.a.tbnz_placeholder(.x2, st_bit);
                try self.emit_orr_u64_imm(.x2, .x2, @as(u64, 1) << st_bit);
                try self.a.ldr_u64(.x3, r_ctx, off_lm);
                const j_absent = try self.a.tbz_placeholder(.x3, slot);
                try self.emit_orr_u64_imm(.x2, .x2, @as(u64, 1) << (@as(u6, 32) + slot));
                try self.a.ldr_u64(.x4, r_ctx, off_locals + @as(i32, slot) * 8);
                try self.a.str_u64(.x4, a64.sp, sv_off);
                self.a.patch_tb(j_absent);
                try self.a.str_u64(.x2, a64.sp, meta_off);
                self.a.patch_tb(j_saved);
            }
        }
        try self.a.str_u64(val, r_ctx, off_locals + @as(i32, slot) * 8);
        try self.a.ldr_u64(.x2, r_ctx, off_lm);
        try self.emit_orr_u64_imm(.x2, .x2, @as(u64, 1) << slot);
        try self.a.str_u64(.x2, r_ctx, off_lm);
    }

    fn emit_stack_op(self: *Compiler, t: *TapeCtx, pc: u32, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0 and pc < t.ops.len);
        switch (op) {
            .push => |v| try self.store_imm_slot(t, h, v),
            .drop => common.discard_above(t, h - 1),
            .dup => {
                try self.load_slot(t, .x0, h - 1);
                try self.store_slot(t, h, .x0);
            },
            .load_local => |slot| {
                try self.a.ldr_u64(.x0, r_ctx, off_lm);
                try self.a.ubfx64(.x0, .x0, slot, 1);
                try self.emit_bail_cbz(t, false, .x0);
                try self.a.ldr_u64(.x0, r_ctx, off_locals + @as(i32, slot) * 8);
                try self.store_slot(t, h, .x0);
            },
            .store_local => |slot| {
                try self.load_slot(t, .x0, h - 1);
                common.discard_above(t, h - 1);
                try self.emit_store_local_reg(t, pc, slot, .x0);
            },
            .at => {
                try self.a.ldr_u32(.x0, r_ctx, off_ath);
                try self.emit_bail_cbz(t, false, .x0);
                try self.a.ldr_u64(.x0, r_ctx, off_atv);
                try self.store_slot(t, h, .x0);
            },
            .save_at => {
                try self.load_slot(t, .x0, h - 1);
                common.discard_above(t, h - 1);
                try self.a.str_u64(.x0, r_ctx, off_atv);
                try self.a.movz(false, .x1, 1, 0);
                try self.a.str_u32(.x1, r_ctx, off_ath);
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_logic_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .eq => {
                try self.load_slot(t, .x0, h - 2);
                try self.load_slot(t, .x1, h - 1);
                try self.a.cmp_rr64(.x0, .x1);
                try self.a.cset32(.x0, .eq);
                try self.store_slot(t, h - 2, .x0);
            },
            .bool_not => {
                try self.load_slot(t, .x0, h - 1);
                try self.emit_as_bool(t, .x0);
                try self.a.movz(false, .x1, 1, 0);
                try self.a.eor_rr32(.x0, .x0, .x1);
                try self.store_slot(t, h - 1, .x0);
            },
            .int_cmp => |cmp| {
                try self.load_slot(t, .x0, h - 2);
                try self.emit_as_int(t, .x0, .x2);
                try self.load_slot(t, .x1, h - 1);
                try self.emit_as_int(t, .x1, .x2);
                try self.a.cmp_rr32(.x0, .x1);
                try self.a.cset32(.x0, cmp_cc(cmp));
                try self.store_slot(t, h - 2, .x0);
            },
            .int_in_range => |r| {
                try self.load_slot(t, .x0, h - 1);
                try self.emit_as_int(t, .x0, .x2);
                if (r.lo > r.hi) {
                    try self.a.movz(false, .x0, 0, 0);
                } else {
                    const span: u64 = @intCast(@as(i64, r.hi) - @as(i64, r.lo));
                    try self.emit_add_i64_imm(.x0, .x0, -@as(i64, r.lo));
                    try self.emit_cmp_u64_imm(.x0, span);
                    try self.a.cset32(.x0, .ls);
                }
                try self.store_slot(t, h - 1, .x0);
            },
            .int_in_bit_mask => |m| try self.emit_int_in_bit_mask(t, m, h),
            .int_in_slice => |r| try self.emit_int_in_slice(t, r, h),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_int_in_bit_mask(self: *Compiler, t: *TapeCtx, m: ir.IntMask, h: u32) Error!void {
        assert(h >= 1);
        try self.load_slot(t, .x0, h - 1);
        try self.emit_as_int(t, .x0, .x2);
        try self.emit_add_i64_imm(.x0, .x0, -@as(i64, m.base));
        try self.a.cmp_ri64(.x0, 64);
        const j_oob = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri64(.x1, m.mask);
        try self.a.lsr_rr64(.x0, .x1, .x0);
        try self.a.ubfx64(.x0, .x0, 0, 1);
        const j_end = try self.a.b_placeholder();
        self.a.patch_cond(j_oob);
        try self.a.movz(false, .x0, 0, 0);
        self.a.patch_b(j_end);
        try self.store_slot(t, h - 1, .x0);
        assert(self.a.pos() > 0);
    }

    fn emit_int_in_slice(self: *Compiler, t: *TapeCtx, r: ir.Range, h: u32) Error!void {
        assert(h >= 1);
        const vals = self.prog.values;
        if (r.start > vals.len or r.len > vals.len - r.start) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        if (r.len <= 8) {
            try self.load_slot(t, .x0, h - 1);
            try self.emit_as_int(t, .x0, .x2);
            var hits: [8]u32 = undefined;
            var nh: usize = 0;
            for (vals[r.start..][0..r.len]) |code| {
                const s: i64 = @bitCast(code);
                const iv = std.math.cast(i32, s) orelse {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                };
                try self.emit_cmp_i32_imm(.x0, iv);
                hits[nh] = try self.a.b_cond_placeholder(.eq);
                nh += 1;
            }
            try self.a.movz(false, .x0, 0, 0);
            const j_end = try self.a.b_placeholder();
            const hit_pos = self.a.pos();
            for (hits[0..nh]) |p| self.a.patch_cond_to(p, hit_pos);
            try self.a.movz(false, .x0, 1, 0);
            self.a.patch_b(j_end);
            try self.store_slot(t, h - 1, .x0);
            return;
        }
        try self.load_slot(t, .x3, h - 1);
        try self.flush_cache(t, h - 1);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, r.start);
        try self.a.mov_ri32(.x2, r.len);
        try self.a.add_ri64(.x4, a64.sp, @intCast(slot_disp(h - 1)));
        try self.a.call_abs(@intFromPtr(&jrt.jit_int_in_slice));
        try self.emit_bail_cbnz(t, false, .x0);
        assert(self.a.pos() > 0);
    }

    fn emit_arith_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .int_add, .int_sub => {
                try self.load_slot(t, .x0, h - 2);
                try self.emit_as_int(t, .x0, .x2);
                try self.load_slot(t, .x1, h - 1);
                try self.emit_as_int(t, .x1, .x2);
                if (op == .int_add) {
                    try self.a.adds_rr32(.x0, .x0, .x1);
                } else {
                    try self.a.subs_rr32(.x0, .x0, .x1);
                }
                try self.emit_bail_jcc(t, .vs);
                try self.a.sxtw(.x0, .x0);
                try self.store_slot(t, h - 2, .x0);
            },
            .int_mul => {
                try self.load_slot(t, .x0, h - 2);
                try self.emit_as_int(t, .x0, .x2);
                try self.load_slot(t, .x1, h - 1);
                try self.emit_as_int(t, .x1, .x2);
                try self.a.smull(.x0, .x0, .x1);
                try self.emit_as_int(t, .x0, .x2);
                try self.store_slot(t, h - 2, .x0);
            },
            .int_neg => {
                try self.load_slot(t, .x0, h - 1);
                try self.emit_as_int(t, .x0, .x2);
                try self.a.negs32(.x0, .x0);
                try self.emit_bail_jcc(t, .vs);
                try self.a.sxtw(.x0, .x0);
                try self.store_slot(t, h - 1, .x0);
            },
            .int_div_floor => try self.emit_div_floor(t, h),
            .int_mod => try self.emit_mod_euclid(t, h),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    /// Native hardware TLA+ floor division (`a \div b`), rounding toward -infinity.
    fn emit_div_floor(self: *Compiler, t: *TapeCtx, h: u32) Error!void {
        assert(h >= 2);
        try self.load_slot(t, .x0, h - 2);
        try self.emit_as_int(t, .x0, .x2);
        try self.load_slot(t, .x1, h - 1);
        try self.emit_as_int(t, .x1, .x2);
        try self.a.cmp_ri64(.x1, 0);
        try self.emit_bail_jcc(t, .le);
        try self.a.sdiv64(.x2, .x0, .x1);
        try self.a.msub64(.x3, .x2, .x1, .x0); // x3 = a - q * b (truncating rem)
        const j_exact = try self.a.cbz_placeholder(true, .x3);
        try self.a.eor_rr64(.x4, .x0, .x1);
        const j_same_sign = try self.a.tbz_placeholder(.x4, 63);
        try self.a.sub_ri64(.x2, .x2, 1);
        self.a.patch_tb(j_same_sign);
        self.a.patch_cond(j_exact);
        try self.emit_as_int(t, .x2, .x3); // catches INT32_MIN \div -1 overflow
        try self.store_slot(t, h - 2, .x2);
        assert(self.a.pos() > 0);
    }

    /// Native branchless hardware TLA+ Euclidean modulo (`a % b`, requires `b > 0`).
    fn emit_mod_euclid(self: *Compiler, t: *TapeCtx, h: u32) Error!void {
        assert(h >= 2);
        try self.load_slot(t, .x0, h - 2);
        try self.emit_as_int(t, .x0, .x2);
        try self.load_slot(t, .x1, h - 1);
        try self.emit_as_int(t, .x1, .x2);
        try self.a.cmp_ri64(.x1, 0);
        try self.emit_bail_jcc(t, .le);
        try self.a.sdiv64(.x2, .x0, .x1);
        try self.a.msub64(.x3, .x2, .x1, .x0); // x3 = truncating rem in (-(b-1) .. b-1)
        try self.a.add_rr64(.x4, .x3, .x1);
        try self.a.cmp_ri64(.x3, 0);
        try self.a.csel64(.x0, .x4, .x3, .lt);
        try self.store_slot(t, h - 2, .x0);
        assert(self.a.pos() > 0);
    }

    fn emit_set_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .set_union => {
                try self.load_slot(t, .x0, h - 2);
                try self.load_slot(t, .x1, h - 1);
                try self.a.orr_rr64(.x0, .x0, .x1);
                try self.store_slot(t, h - 2, .x0);
            },
            .set_inter => {
                try self.load_slot(t, .x0, h - 2);
                try self.load_slot(t, .x1, h - 1);
                try self.a.and_rr64(.x0, .x0, .x1);
                try self.store_slot(t, h - 2, .x0);
            },
            .set_diff => {
                try self.load_slot(t, .x0, h - 2);
                try self.load_slot(t, .x1, h - 1);
                try self.a.bic_rr64(.x0, .x0, .x1);
                try self.store_slot(t, h - 2, .x0);
            },
            .set_subseteq => {
                try self.load_slot(t, .x0, h - 2);
                try self.load_slot(t, .x1, h - 1);
                try self.a.bic_rr64(.x0, .x0, .x1);
                try self.a.cmp_ri64(.x0, 0);
                try self.a.cset32(.x0, .eq);
                try self.store_slot(t, h - 2, .x0);
            },
            .set_card => {
                try self.load_slot(t, .x0, h - 1);
                try self.a.popcnt64_neon(.x0, .x0);
                try self.store_slot(t, h - 1, .x0);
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
        if (dom.lo > dom.hi or @as(i64, dom.hi) - @as(i64, dom.lo) >= 64) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        const span: u32 = @intCast(@as(i64, dom.hi) - @as(i64, dom.lo));
        assert(span <= 63);
        try self.load_slot(t, .x0, h - 1);
        try self.emit_as_int(t, .x0, .x2);
        try self.emit_add_i64_imm(.x0, .x0, -@as(i64, dom.lo));
        try self.a.cmp_ri64(.x0, span);
        if (op == .set_add_int) {
            try self.emit_bail_jcc(t, .hi);
            try self.a.movz(true, .x2, 1, 0);
            try self.a.lsl_rr64(.x2, .x2, .x0);
            try self.load_slot(t, .x1, h - 2);
            try self.a.orr_rr64(.x0, .x1, .x2);
            try self.store_slot(t, h - 2, .x0);
            return;
        }
        try self.load_slot(t, .x1, h - 2);
        const j_oob = try self.a.b_cond_placeholder(.hi);
        if (op == .set_bit_test) {
            try self.a.lsr_rr64(.x0, .x1, .x0);
            try self.a.ubfx64(.x0, .x0, 0, 1);
            const j_end = try self.a.b_placeholder();
            self.a.patch_cond(j_oob);
            try self.a.movz(false, .x0, 0, 0);
            self.a.patch_b(j_end);
            try self.store_slot(t, h - 2, .x0);
            return;
        }
        // `.set_rem_int`: out-of-domain leaves set unchanged (matches `gpu_sim.zig`).
        try self.a.movz(true, .x2, 1, 0);
        try self.a.lsl_rr64(.x2, .x2, .x0);
        try self.a.bic_rr64(.x1, .x1, .x2);
        self.a.patch_cond(j_oob);
        try self.store_slot(t, h - 2, .x1);
        assert(self.a.pos() > 0);
    }

    fn emit_read_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h < max_stack);
        switch (op) {
            .read_bit => |bit| {
                if (bit >= self.prog.total_bits) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
                const ln: i32 = @intCast((bit >> 6) * 8);
                const sh: u6 = @truncate(bit);
                try self.a.ldr_u64(.x0, r_cur, ln);
                try self.a.ubfx64(.x0, .x0, sh, 1);
                try self.store_slot(t, h, .x0);
            },
            .read_next_bit => |bit| {
                if (bit >= self.prog.total_bits) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
                const ln: i32 = @intCast((bit >> 6) * 8);
                const sh: u6 = @truncate(bit);
                if (t.is_action) {
                    try self.a.ldr_u64(.x0, r_ctx, off_oa + ln);
                    try self.a.ubfx64(.x0, .x0, sh, 1);
                    try self.emit_bail_cbz(t, false, .x0);
                    try self.a.ldr_u64(.x0, r_ctx, off_os + ln);
                } else {
                    try self.emit_bail_cbz(t, true, r_nx);
                    try self.a.ldr_u64(.x0, r_nx, ln);
                }
                try self.a.ubfx64(.x0, .x0, sh, 1);
                try self.store_slot(t, h, .x0);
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
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        if (f.width == 0) {
            if (r.source == .next) {
                if (t.is_action) {
                    if (f.assignment) |slot| {
                        try self.a.ldr_u64(.x0, r_ctx, off_lg);
                        try self.a.ubfx64(.x0, .x0, slot, 1);
                        try self.emit_bail_cbz(t, false, .x0);
                    }
                } else {
                    try self.emit_bail_cbz(t, true, r_nx);
                }
            }
            try self.a.movz(false, .x0, 0, 0);
        } else {
            const base_reg: Reg = if (r.source == .current) r_cur else blk: {
                if (t.is_action) {
                    try self.emit_check_oa_field(t, f.offset, f.width);
                    try self.a.add_ri64(.x8, r_ctx, off_os);
                    break :blk .x8;
                }
                try self.emit_bail_cbz(t, true, r_nx);
                break :blk r_nx;
            };
            try self.emit_gf(base_reg, f.offset, f.width, .x0, .x2);
        }
        const mask_w = ir.mask64(f.width);
        if (f.max_code < mask_w) {
            try self.emit_cmp_u64_imm(.x0, f.max_code);
            try self.emit_bail_jcc(t, .hi);
        }
        if (f.int_base) |base| {
            const max_raw = @min(f.max_code, mask_w);
            if (max_raw > std.math.maxInt(u32)) {
                try self.emit_cmp_u64_imm(.x0, std.math.maxInt(u32));
                try self.emit_bail_jcc(t, .hi);
            }
            if (base != 0) try self.emit_add_i64_imm(.x0, .x0, @as(i64, base));
            const hi_bound: i64 = @as(i64, base) +
                @as(i64, @intCast(@min(max_raw, std.math.maxInt(u32))));
            if (hi_bound > std.math.maxInt(i32)) try self.emit_as_int(t, .x0, .x2);
        }
        try self.store_slot(t, h, .x0);
        assert(self.a.pos() > 0);
    }

    fn emit_check_oa_field(self: *Compiler, t: *TapeCtx, off: u16, wd: u8) Error!void {
        assert(wd > 0 and wd <= 64);
        const ln: i32 = @intCast((off >> 6) * 8);
        const sh: u6 = @truncate(off);
        const m = ir.mask64(wd);
        const lo_m = m << sh;
        try self.a.ldr_u64(.x0, r_ctx, off_oa + ln);
        try self.a.mov_ri64(.x1, lo_m);
        try self.a.and_rr64(.x0, .x0, .x1);
        try self.a.cmp_rr64(.x0, .x1);
        try self.emit_bail_jcc(t, .ne);
        if (@as(u32, sh) + wd > 64) {
            const rem: u6 = @intCast(64 - @as(u32, sh));
            const hi_m = m >> rem;
            try self.a.ldr_u64(.x0, r_ctx, off_oa + ln + 8);
            try self.a.mov_ri64(.x1, hi_m);
            try self.a.and_rr64(.x0, .x0, .x1);
            try self.a.cmp_rr64(.x0, .x1);
            try self.emit_bail_jcc(t, .ne);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_mask_test(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h < max_stack);
        const m: WordVal = switch (op) {
            .test_mask_any => |w| w,
            .test_mask_all => |w| w,
            .test_mask_none => |w| w,
            else => unreachable,
        };
        if (op == .test_mask_any or op == .test_mask_none) {
            try self.a.movz(false, .x0, 0, 0);
            for (0..self.lanes) |ln| {
                if (m[ln] == 0) continue;
                try self.a.ldr_u64(.x1, r_cur, @intCast(ln * 8));
                try self.emit_and_u64_imm(.x1, .x1, m[ln]);
                try self.a.orr_rr64(.x0, .x0, .x1);
            }
            try self.a.cmp_ri64(.x0, 0);
            try self.a.cset32(.x0, if (op == .test_mask_any) .ne else .eq);
            try self.store_slot(t, h, .x0);
            return;
        }
        var fails: [8]u32 = undefined;
        var nf: usize = 0;
        for (0..self.lanes) |ln| {
            if (m[ln] == 0) continue;
            try self.a.ldr_u64(.x1, r_cur, @intCast(ln * 8));
            try self.a.mov_ri64(.x2, m[ln]);
            try self.a.and_rr64(.x1, .x1, .x2);
            try self.a.cmp_rr64(.x1, .x2);
            fails[nf] = try self.a.b_cond_placeholder(.ne);
            nf += 1;
        }
        try self.a.movz(false, .x0, 1, 0);
        const j_end = try self.a.b_placeholder();
        const fail_pos = self.a.pos();
        for (fails[0..nf]) |p| self.a.patch_cond_to(p, fail_pos);
        try self.a.movz(false, .x0, 0, 0);
        self.a.patch_b(j_end);
        try self.store_slot(t, h, .x0);
        assert(self.a.pos() > 0);
    }

    fn emit_ctrl_op(self: *Compiler, t: *TapeCtx, pc: u32, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0 and pc < t.ops.len);
        switch (op) {
            .jump => |tgt| {
                try self.flush_cache(t, h);
                const p = try self.a.b_placeholder();
                try t.jmp_patches.append(self.gpa, .{
                    .patch = .{ .pos = p, .is_cond = false },
                    .target_pc = tgt,
                });
            },
            .jump_if_false, .jump_if_true => |tgt| {
                try self.load_slot(t, .x0, h - 1);
                try self.flush_cache(t, h - 1);
                try self.emit_as_bool(t, .x0);
                const p = if (op == .jump_if_false)
                    try self.emit_patch_cbz(t.use_far, false, .x0)
                else
                    try self.emit_patch_cbnz(t.use_far, false, .x0);
                try t.jmp_patches.append(self.gpa, .{ .patch = p, .target_pc = tgt });
            },
            .guard_bail_if_false => {
                try self.load_slot(t, .x0, h - 1);
                common.discard_above(t, h - 1);
                try self.emit_as_bool(t, .x0);
                try self.a.cmp_ri32(.x0, 0);
                try self.emit_branch_cc(t, pc, op, .ne);
            },
            .bail => {
                t.cache_slot = .{ -1, -1 };
                try self.emit_bail_jmp(t);
            },
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- structured loops

    fn emit_loop_next(self: *Compiler, t: *TapeCtx, k: usize) Error!u32 {
        assert(k < t.loops.items.len);
        const l = t.loops.items[k];
        const base_off: i32 = @intCast(l.frame_off);
        switch (l.kind) {
            .ints => {
                try self.a.ldr_u64(.x2, a64.sp, base_off);
                try self.a.ldr_u64(.x3, a64.sp, base_off + 8);
                try self.a.cmp_rr64(.x2, .x3);
                const j_empty = try self.emit_far_jcc(.gt);
                try self.a.mov_rr64(.x0, .x2);
                try self.a.add_ri64(.x2, .x2, 1);
                try self.a.str_u64(.x2, a64.sp, base_off);
                assert(self.a.pos() > j_empty);
                return j_empty;
            },
            .idx => {
                if (l.values.len == 0) {
                    const j_empty = try self.a.b_placeholder();
                    assert(self.a.pos() == j_empty + 4);
                    return j_empty;
                }
                try self.a.ldr_u64(.x2, a64.sp, base_off);
                try self.emit_cmp_u64_imm(.x2, l.values.len);
                const j_empty = try self.emit_far_jcc(.cs);
                const ptr = @intFromPtr(self.prog.values[l.values.start..].ptr);
                try self.a.mov_ri64(.x3, ptr);
                try self.a.ldr_reg64_lsl3(.x0, .x3, .x2);
                try self.a.add_ri64(.x2, .x2, 1);
                try self.a.str_u64(.x2, a64.sp, base_off);
                assert(self.a.pos() > j_empty);
                return j_empty;
            },
            .set => {
                try self.a.ldr_u64(.x2, a64.sp, base_off);
                const j_empty = try self.emit_far_cbz(true, .x2);
                try self.a.rbit64(.x3, .x2);
                try self.a.clz64(.x3, .x3);
                try self.a.sub_ri64(.x4, .x2, 1);
                try self.a.and_rr64(.x2, .x2, .x4);
                try self.a.str_u64(.x2, a64.sp, base_off);
                try self.emit_add_i64_imm(.x0, .x3, @as(i64, l.base));
                if (@as(i64, l.base) + 63 > std.math.maxInt(i32)) {
                    try self.emit_as_int(t, .x0, .x4);
                }
                assert(self.a.pos() > j_empty);
                return j_empty;
            },
        }
    }

    fn emit_loop_begin(self: *Compiler, t: *TapeCtx, pc: u32, h: u32) Error!void {
        assert(pc < t.ops.len);
        const k = common.find_loop(t, pc) orelse unreachable;
        const l = &t.loops.items[k];
        assert(l.h0 >= 0);
        const h0: u32 = @intCast(l.h0);
        const base_off: i32 = @intCast(l.frame_off);
        switch (l.kind) {
            .ints => {
                try self.load_slot(t, .x1, h - 1);
                try self.emit_as_int(t, .x1, .x2);
                try self.load_slot(t, .x0, h - 2);
                try self.emit_as_int(t, .x0, .x2);
                try self.a.str_u64(.x0, a64.sp, base_off);
                try self.a.str_u64(.x1, a64.sp, base_off + 8);
            },
            .idx => try self.a.str_u64(a64.xzr, a64.sp, base_off),
            .set => {
                try self.load_slot(t, .x0, h - 1);
                try self.a.str_u64(.x0, a64.sp, base_off);
            },
        }
        try self.flush_cache(t, h0);
        const j_empty = try self.emit_loop_next(t, k);
        // First value is in x0; save outer local, at, and emit output state.
        try self.a.ldr_u64(.x2, r_ctx, off_locals + @as(i32, l.slot) * 8);
        try self.a.str_u64(.x2, a64.sp, base_off + 16);
        try self.a.ldr_u64(.x2, r_ctx, off_atv);
        try self.a.str_u64(.x2, a64.sp, base_off + 24);
        try self.a.ldr_u64(.x2, r_ctx, off_lm);
        try self.a.ubfx64(.x3, .x2, l.slot, 1);
        try self.a.ldr_u32(.x4, r_ctx, off_ath);
        try self.a.cmp_ri32(.x4, 0);
        try self.a.cset32(.x4, .ne);
        try self.a.lsl_ri64(.x4, .x4, 1);
        try self.a.orr_rr64(.x3, .x3, .x4);
        try self.a.str_u64(.x3, a64.sp, base_off + 32);
        if (l.mode == .emit) try self.emit_loop_save_out(base_off);
        try self.a.str_u64(.x0, r_ctx, off_locals + @as(i32, l.slot) * 8);
        try self.emit_orr_u64_imm(.x2, .x2, @as(u64, 1) << l.slot);
        try self.a.str_u64(.x2, r_ctx, off_lm);
        const j_body = try self.a.b_placeholder();
        self.a.patch_b(j_empty);
        if (l.mode != .emit) {
            try self.a.movz(false, .x0, @intFromBool(l.mode == .all), 0);
            try self.a.str_u64(.x0, a64.sp, slot_disp(h0));
        }
        const j_after = try self.a.b_placeholder();
        try t.jmp_patches.append(self.gpa, .{
            .patch = .{ .pos = j_after, .is_cond = false },
            .target_pc = l.end,
        });
        self.a.patch_b(j_body);
        l.body_pos = self.a.pos();
    }

    fn emit_loop_save_out(self: *Compiler, base_off: i32) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert((base_off & 7) == 0);
        try self.a.ldr_u64(.x4, r_ctx, off_lg);
        try self.a.str_u64(.x4, a64.sp, base_off + 40);
        const os_off = base_off + 48;
        const oa_off = os_off + @as(i32, self.lanes) * 8;
        for (0..self.lanes) |ln| {
            const d: i32 = @intCast(ln * 8);
            try self.a.ldr_u64(.x4, r_ctx, off_os + d);
            try self.a.str_u64(.x4, a64.sp, os_off + d);
            try self.a.ldr_u64(.x4, r_ctx, off_oa + d);
            try self.a.str_u64(.x4, a64.sp, oa_off + d);
        }
    }

    fn emit_loop_restore_out(self: *Compiler, base_off: i32) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert((base_off & 7) == 0);
        try self.a.ldr_u64(.x4, a64.sp, base_off + 40);
        try self.a.str_u64(.x4, r_ctx, off_lg);
        const os_off = base_off + 48;
        const oa_off = os_off + @as(i32, self.lanes) * 8;
        for (0..self.lanes) |ln| {
            const d: i32 = @intCast(ln * 8);
            try self.a.ldr_u64(.x4, a64.sp, os_off + d);
            try self.a.str_u64(.x4, r_ctx, off_os + d);
            try self.a.ldr_u64(.x4, a64.sp, oa_off + d);
            try self.a.str_u64(.x4, r_ctx, off_oa + d);
        }
    }

    fn emit_loop_restore_locals(self: *Compiler, l: LoopInfo, base_off: i32) Error!void {
        assert(l.stored != 0);
        assert((base_off & 7) == 0);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 32);
        try self.a.ubfx64(.x3, .x2, 16, 16); // stored mask
        const j_none = try self.emit_far_cbz(true, .x3);
        try self.a.ubfx64(.x4, .x2, 32, 16); // present mask
        try self.a.ldr_u64(.x5, r_ctx, off_lm);
        try self.a.bic_rr64(.x5, .x5, .x3);
        try self.a.orr_rr64(.x5, .x5, .x4);
        try self.a.str_u64(.x5, r_ctx, off_lm);
        for (0..16) |j| {
            const slot: u4 = @intCast(j);
            if ((l.stored & (@as(u16, 1) << slot)) == 0) continue;
            const j_skip = try self.a.tbz_placeholder(.x4, slot);
            try self.a.ldr_u64(.x5, a64.sp, saved_local_off(l, slot, self.lanes));
            try self.a.str_u64(.x5, r_ctx, off_locals + @as(i32, slot) * 8);
            self.a.patch_tb(j_skip);
        }
        try self.a.ubfx64(.x2, .x2, 0, 16);
        try self.a.str_u64(.x2, a64.sp, base_off + 32);
        self.a.patch_b(j_none);
    }

    fn emit_loop_end(self: *Compiler, t: *TapeCtx, pc: u32) Error!void {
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
        const h0: u32 = @intCast(l.h0);
        const base_off: i32 = @intCast(l.frame_off);
        if (l.mode != .emit) {
            try self.a.ldr_u64(.x10, a64.sp, slot_disp(h0));
            try self.emit_as_bool(t, .x10);
        }
        if (l.stored != 0) try self.emit_loop_restore_locals(l, base_off);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 24);
        try self.a.str_u64(.x2, r_ctx, off_atv);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 32);
        try self.a.ubfx64(.x3, .x2, 1, 1);
        try self.a.str_u32(.x3, r_ctx, off_ath);
        if (l.mode == .emit) try self.emit_loop_restore_out(base_off);
        var j_short: ?u32 = null;
        if (l.mode == .all) {
            j_short = try self.emit_far_cbz(false, .x10);
        } else if (l.mode == .any) {
            j_short = try self.emit_far_cbnz(false, .x10);
        }
        const j_done = try self.emit_loop_next(t, k);
        try self.a.str_u64(.x0, r_ctx, off_locals + @as(i32, l.slot) * 8);
        try self.a.b_to(l.body_pos);
        self.a.patch_b(j_done);
        if (l.mode != .emit) try self.a.movz(false, .x10, @intFromBool(l.mode == .all), 0);
        if (j_short) |js| self.a.patch_b(js);
        try self.a.ldr_u64(.x2, a64.sp, base_off + 32);
        const j_clr = try self.a.tbz_placeholder(.x2, 0);
        try self.a.ldr_u64(.x3, a64.sp, base_off + 16);
        try self.a.str_u64(.x3, r_ctx, off_locals + @as(i32, l.slot) * 8);
        const j_rest_end = try self.a.b_placeholder();
        self.a.patch_tb(j_clr);
        try self.a.ldr_u64(.x3, r_ctx, off_lm);
        try self.emit_bic_u64_imm(.x3, .x3, @as(u64, 1) << l.slot);
        try self.a.str_u64(.x3, r_ctx, off_lm);
        self.a.patch_b(j_rest_end);
        if (l.mode != .emit) try self.a.str_u64(.x10, a64.sp, slot_disp(h0));
    }

    // ---------------------------------------------------------------- C-ABI helper & write ops

    fn emit_src_ptr(self: *Compiler, t: *TapeCtx, src: ir.StateSource, dst: Reg) Error!u32 {
        assert(t.ops.len > 0 and dst != .sp_zr);
        if (src == .current) {
            try self.a.mov_rr64(dst, r_cur);
            return 0;
        }
        if (t.is_action) {
            try self.a.add_ri64(dst, r_ctx, off_os);
            return 1;
        }
        try self.emit_bail_cbz(t, true, r_nx);
        try self.a.mov_rr64(dst, r_nx);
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
                try self.load_slot(t, .x2, h - 2);
                try self.load_slot(t, .x3, h - 1);
                try self.flush_cache(t, h - 2);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, lay);
                try self.a.call_abs(@intFromPtr(&jrt.jit_except_update));
            },
            .lut_lookup => |r| {
                if (r.start > self.prog.values.len or r.len > self.prog.values.len - r.start) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
                try self.load_slot(t, .x3, h - 1);
                try self.flush_cache(t, h - 1);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, r.start);
                try self.a.mov_ri32(.x2, r.len);
                try self.a.add_ri64(.x4, a64.sp, @intCast(slot_disp(h - 1)));
                try self.a.call_abs(@intFromPtr(&jrt.jit_lut_lookup));
            },
            .patch_bit_set_dyn => {
                try self.load_slot(t, .x1, h - 1);
                try self.flush_cache(t, h - 1);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.call_abs(@intFromPtr(&jrt.jit_patch_bit_set_dyn));
            },
            else => unreachable,
        }
        try self.emit_bail_cbnz(t, false, .x0);
        assert(self.a.pos() > 0);
    }

    fn emit_seq_len_head(
        self: *Compiler,
        t: *TapeCtx,
        r: ir.SequenceRead,
        h: u32,
        is_head: bool,
    ) Error!void {
        assert(t.ops.len > 0);
        assert(h < max_stack);
        if (r.layout >= self.prog.sequences.len) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        const seq = self.prog.sequences[r.layout];
        try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
        try self.load_slot(t, .x0, h);
        if (is_head) try self.emit_bail_cbz(t, true, .x0);
        try self.emit_cmp_u64_imm(.x0, seq.capacity);
        try self.emit_bail_jcc(t, .hi);
        if (is_head) try self.emit_read_field(t, .{ .field = seq.first, .source = r.source }, h);
        try self.a.movz(false, .x0, 0, 0);
    }

    fn emit_seq_fcn_helper(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .seq_len => |r| try self.emit_seq_len_head(t, r, h, false),
            .seq_head => |r| try self.emit_seq_len_head(t, r, h, true),
            .seq_index, .fcn_index => {
                const src = if (op == .seq_index) op.seq_index.source else op.fcn_index.source;
                const lay = if (op == .seq_index) op.seq_index.layout else op.fcn_index.layout;
                try self.load_slot(t, .x4, h - 1);
                try self.flush_cache(t, h - 1);
                const check_oa = try self.emit_src_ptr(t, src, .x1);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x2, lay);
                try self.a.mov_ri32(.x3, check_oa);
                try self.a.add_ri64(.x5, a64.sp, @intCast(slot_disp(h - 1)));
                const fp = if (op == .seq_index)
                    @intFromPtr(&jrt.jit_seq_index)
                else
                    @intFromPtr(&jrt.jit_fcn_index);
                try self.a.call_abs(fp);
            },
            .seq_tail, .seq_copy => |sw| {
                try self.flush_cache(t, h);
                const check_oa = try self.emit_src_ptr(t, sw.from.source, .x1);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x2, sw.from.layout);
                try self.a.mov_ri32(.x3, sw.to);
                try self.a.mov_ri32(.x4, check_oa);
                try self.a.mov_ri32(.x5, @intFromBool(sw.patch));
                const fp = if (op == .seq_tail)
                    @intFromPtr(&jrt.jit_seq_tail)
                else
                    @intFromPtr(&jrt.jit_seq_copy);
                try self.a.call_abs(fp);
            },
            .seq_append => |sw| {
                try self.load_slot(t, .x4, h - 1);
                try self.flush_cache(t, h - 1);
                const check_oa = try self.emit_src_ptr(t, sw.from.source, .x1);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x2, sw.from.layout);
                try self.a.mov_ri32(.x3, sw.to);
                const flags: u32 = check_oa | (@as(u32, @intFromBool(sw.patch)) << 1);
                try self.a.mov_ri32(.x5, flags);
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
                try self.a.ldr_u64(.x0, r_ctx, off_lg);
                try self.emit_orr_u64_imm(.x0, .x0, cu.logical);
                try self.a.str_u64(.x0, r_ctx, off_lg);
            },
            .mark_assigned => |a| {
                try self.a.ldr_u64(.x0, r_ctx, off_lg);
                try self.emit_orr_u64_imm(.x0, .x0, @as(u64, 1) << a);
                try self.a.str_u64(.x0, r_ctx, off_lg);
            },
            .write_zero_mask => |m| try self.emit_write_zero_mask(t, m),
            .emit_state => try self.emit_emit_state(t, null, h),
            .emit_state_mult => try self.emit_emit_state(t, h - 1, h - 1),
            .host_eval_scalar => |rid| try self.emit_host_call(t, rid, h, h),
            .host_write_place => |rid| try self.emit_host_call(t, rid, null, h),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_write_field(self: *Compiler, t: *TapeCtx, f: ir.Field, h: u32, patch: bool) Error!void {
        assert(h >= 1);
        if (@as(u32, f.offset) + f.width > self.prog.total_bits or f.width > 64) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        try self.load_slot(t, .x0, h - 1);
        common.discard_above(t, h - 1);
        const limit = @min(f.max_code, ir.mask64(f.width));
        if (f.int_base) |base| {
            try self.emit_as_int(t, .x0, .x2);
            if (base != 0) try self.emit_add_i64_imm(.x0, .x0, -@as(i64, base));
            if (limit >= 0x8000_0000_0000_0000) {
                try self.a.cmp_ri64(.x0, 0);
                try self.emit_bail_jcc(t, .lt);
            }
        }
        if (limit < std.math.maxInt(u64)) {
            try self.emit_cmp_u64_imm(.x0, limit);
            try self.emit_bail_jcc(t, .hi);
        }
        if (f.width > 0) {
            const ln: usize = f.offset >> 6;
            const sh: u6 = @truncate(f.offset);
            const m = ir.mask64(f.width);
            const lo_m = m << sh;
            if ((lo_m & ~self.prog.state_mask[ln]) != 0) {
                t.cache_slot = .{ -1, -1 };
                return self.emit_bail_jmp(t);
            }
            try self.a.lsl_ri64(.x1, .x0, sh);
            try self.emit_write_lane(t, ln, lo_m, .x1, patch);
            if (@as(u32, sh) + f.width > 64) {
                const rem: u6 = @intCast(64 - @as(u32, sh));
                const hi_m = m >> rem;
                if ((hi_m & ~self.prog.state_mask[ln + 1]) != 0) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
                try self.a.lsr_ri64(.x1, .x0, rem);
                try self.emit_write_lane(t, ln + 1, hi_m, .x1, patch);
            }
        }
        if (f.assignment) |a| {
            try self.a.ldr_u64(.x2, r_ctx, off_lg);
            try self.emit_orr_u64_imm(.x2, .x2, @as(u64, 1) << a);
            try self.a.str_u64(.x2, r_ctx, off_lg);
        }
        assert(self.a.pos() > 0);
    }

    /// Writes masked value `val_reg` into `os[ln]` / `oa[ln]` (clobbers `x2..x6`, preserves `x0`).
    fn emit_write_lane(
        self: *Compiler,
        t: *TapeCtx,
        ln: usize,
        mask: u64,
        val_reg: Reg,
        patch: bool,
    ) Error!void {
        assert(ln < self.lanes and mask != 0);
        assert(val_reg == .x1);
        const d: i32 = @intCast(ln * 8);
        try self.a.mov_ri64(.x2, mask);
        try self.a.ldr_u64(.x3, r_ctx, off_oa + d);
        try self.a.and_rr64(.x4, .x3, .x2);
        try self.a.ldr_u64(.x6, r_ctx, off_os + d);
        if (patch) {
            try self.a.cmp_rr64(.x4, .x2);
            try self.emit_bail_jcc(t, .ne);
        } else {
            try self.a.and_rr64(.x5, .x4, val_reg);
            try self.a.and_rr64(.x4, .x4, .x6);
            try self.a.cmp_rr64(.x5, .x4);
            try self.emit_bail_jcc(t, .ne);
        }
        try self.a.bic_rr64(.x6, .x6, .x2);
        try self.a.and_rr64(.x5, val_reg, .x2);
        try self.a.orr_rr64(.x6, .x6, .x5);
        try self.a.str_u64(.x6, r_ctx, off_os + d);
        try self.a.orr_rr64(.x3, .x3, .x2);
        try self.a.str_u64(.x3, r_ctx, off_oa + d);
        assert(self.a.pos() > 0);
    }

    fn emit_const_bit(self: *Compiler, t: *TapeCtx, bit: u16, val: u1, patch: bool) Error!void {
        assert(t.is_action);
        if (bit >= self.prog.total_bits) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        const ln: usize = bit >> 6;
        const sh: u6 = @truncate(bit);
        const m: u64 = @as(u64, 1) << sh;
        if ((m & ~self.prog.state_mask[ln]) != 0) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        try self.a.mov_ri64(.x1, if (val == 1) m else 0);
        try self.emit_write_lane(t, ln, m, .x1, patch);
        assert(ln < self.lanes);
    }

    fn emit_unchanged(self: *Compiler, t: *TapeCtx, mask: WordVal) Error!void {
        assert(t.is_action);
        for (0..self.lanes) |ln| {
            if (mask[ln] == 0) continue;
            if ((mask[ln] & ~self.prog.state_mask[ln]) != 0) {
                t.cache_slot = .{ -1, -1 };
                return self.emit_bail_jmp(t);
            }
            try self.a.ldr_u64(.x1, r_cur, @intCast(ln * 8));
            try self.emit_write_lane(t, ln, mask[ln], .x1, false);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_write_zero_mask(self: *Compiler, t: *TapeCtx, mask: WordVal) Error!void {
        assert(t.is_action);
        for (0..self.lanes) |ln| {
            if (mask[ln] == 0) continue;
            if ((mask[ln] & ~self.prog.state_mask[ln]) != 0) {
                t.cache_slot = .{ -1, -1 };
                return self.emit_bail_jmp(t);
            }
            try self.a.movz(false, .x1, 0, 0);
            try self.emit_write_lane(t, ln, mask[ln], .x1, false);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_emit_state(self: *Compiler, t: *TapeCtx, mult_slot: ?u32, live_h: u32) Error!void {
        assert(t.is_action);
        if (mult_slot) |ms| {
            try self.load_slot(t, .x3, ms);
        }
        try self.flush_cache(t, live_h);
        var j_zero: ?u32 = null;
        if (mult_slot != null) j_zero = try self.emit_far_cbz(true, .x3);
        for (0..self.lanes) |ln| {
            try self.a.ldr_u64(.x0, r_ctx, off_oa + @as(i32, @intCast(ln * 8)));
            try self.emit_cmp_u64_imm(.x0, self.prog.state_mask[ln]);
            try self.emit_bail_jcc(t, .ne);
        }
        if (self.prog.required_assignments != 0) {
            try self.a.ldr_u64(.x0, r_ctx, off_lg);
            try self.a.mov_ri64(.x1, self.prog.required_assignments);
            try self.a.and_rr64(.x0, .x0, .x1);
            try self.a.cmp_rr64(.x0, .x1);
            try self.emit_bail_jcc(t, .ne);
        }
        if (mult_slot == null) try self.a.movz(true, .x3, 1, 0);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, t.aid);
        try self.a.mov_ri64(.x2, t.im);
        try self.a.call_abs(common.cand_fn_addr(self.prog, self.lanes, t.skip_cons));
        const j_ok = try self.a.cbz_placeholder(false, .x0);
        try self.emit_done_jmp(t);
        self.a.patch_cond(j_ok);
        try self.a.ldr_u32(.x0, r_ctx, off_emit_cnt);
        try self.a.add_ri32(.x0, .x0, 1);
        try self.a.str_u32(.x0, r_ctx, off_emit_cnt);
        if (j_zero) |jz| self.a.patch_b(jz);
        assert(self.a.pos() > 0);
    }

    fn emit_host_call(
        self: *Compiler,
        t: *TapeCtx,
        rid: u16,
        out_slot: ?u32,
        live_h: u32,
    ) Error!void {
        assert(t.ops.len > 0);
        if (rid >= self.prog.host_regions.len) {
            t.cache_slot = .{ -1, -1 };
            return self.emit_bail_jmp(t);
        }
        try self.flush_cache(t, live_h);
        try self.a.ldr_u64(.x9, r_ctx, off_sh);
        try self.a.ldr_u64(.x10, .x9, off_sh_host_eval);
        try self.emit_bail_cbz(t, true, .x10);
        try self.a.ldr_u64(.x0, .x9, off_sh_host_ctx);
        try self.a.ldr_u32(.x1, r_ctx, off_wid);
        try self.a.mov_ri32(.x2, rid);
        try self.a.mov_rr64(.x3, r_cur);
        if (out_slot) |slot| {
            try self.a.movz(true, .x4, 0, 0);
            try self.a.movz(true, .x5, 0, 0);
            try self.a.add_ri64(.x6, a64.sp, @intCast(slot_disp(slot)));
        } else {
            try self.a.add_ri64(.x4, r_ctx, off_os);
            try self.a.add_ri64(.x5, r_ctx, off_oa);
            try self.a.movz(true, .x6, 0, 0);
        }
        try self.a.blr(.x10);
        try self.emit_bail_cbnz(t, false, .x0);
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- fast preds & rules

    /// Evaluates `pt` on state `[base]` into `w0` (0/1); preserves `base`, `x8`, `x13`, `x19..x28`.
    fn emit_pred_test(
        self: *Compiler,
        base: Reg,
        pt: gpu_ir.GpuPredTest,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(base != .x0 and base != .x2 and base != .x4 and base != .x9 and base != .x17);
        switch (pt) {
            .mask => |m| {
                var fails: std.ArrayList(u32) = .empty;
                defer fails.deinit(self.gpa);
                try self.emit_mtest_fail(base, m.mask, m.value, &fails);
                try self.a.movz(false, .x0, @intFromBool(!m.negate), 0);
                if (fails.items.len > 0) {
                    const j_end = try self.a.b_placeholder();
                    const fpos = self.a.pos();
                    for (fails.items) |fp| self.a.patch_b_to(fp, fpos);
                    try self.a.movz(false, .x0, @intFromBool(m.negate), 0);
                    self.a.patch_b(j_end);
                }
            },
            .limit => |lim| {
                try self.emit_gf(base, lim.field.offset, lim.field.width, .x0, .x2);
                try self.emit_cmp_u64_imm(.x0, lim.cutoff);
                try self.a.cset32(.x0, if (lim.lower) .cc else .cs);
            },
            .relation => |rel| try self.emit_pred_relation(base, rel),
            .membership => |mem| {
                try self.emit_gf(base, mem.field.offset, mem.field.width, .x2, .x4);
                try self.a.cmp_ri64(.x2, 64);
                try bails.append(self.gpa, try self.emit_far_jcc(.cs));
                try self.a.mov_ri64(.x0, mem.codes);
                try self.a.lsr_rr64(.x0, .x0, .x2);
                try self.a.ubfx64(.x0, .x0, 0, 1);
                if (mem.negate) {
                    try self.a.movz(false, .x2, 1, 0);
                    try self.a.eor_rr32(.x0, .x0, .x2);
                }
            },
        }
        assert(self.a.pos() > 0);
    }

    fn emit_pred_relation(self: *Compiler, base: Reg, rel: ir.FieldRelation) Error!void {
        assert(rel.lhs.width <= 64 and rel.rhs.width <= 64);
        try self.emit_gf(base, rel.lhs.offset, rel.lhs.width, .x0, .x2);
        if (rel.lhs.int_base) |ba| {
            const bb = rel.rhs.int_base orelse return error.Unsupported;
            if (ba != 0) try self.emit_add_i64_imm(.x0, .x0, @as(i64, ba));
            try self.emit_gf(base, rel.rhs.offset, rel.rhs.width, .x9, .x2);
            if (bb != 0) try self.emit_add_i64_imm(.x9, .x9, @as(i64, bb));
            try self.a.cmp_rr64(.x0, .x9);
            try self.a.cset32(.x0, cmp_cc(rel.cmp));
        } else {
            if (rel.rhs.int_base != null) return error.Unsupported;
            try self.emit_gf(base, rel.rhs.offset, rel.rhs.width, .x9, .x2);
            try self.a.cmp_rr64(.x0, .x9);
            try self.a.cset32(.x0, ucmp_cc(rel.cmp));
        }
        assert(self.a.pos() > 0);
    }

    /// Evaluates `fp` on state `[base]` into `w0` (0/1); preserves `base`, `x13`, `x19..x28`.
    fn emit_fast_pred_inline(
        self: *Compiler,
        base: Reg,
        fp: gpu_ir.GpuFastPred,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(base == .x1 or base == r_cur);
        switch (fp) {
            .constant => |c| try self.a.movz(false, .x0, @intFromBool(c), 0),
            .test_ => |pt| try self.emit_pred_test(base, pt, bails),
            .program => |r| try self.emit_fast_pred_prog(base, r, bails),
            .reject_patterns => |r| try self.emit_fast_reject_pats(base, r),
            .reject_table => |tbl| try self.emit_fast_reject_tbl(base, tbl, bails),
        }
        assert(self.a.pos() > 0);
    }

    fn emit_fast_pred_prog(
        self: *Compiler,
        base: Reg,
        r: ir.Range,
        bails: *std.ArrayList(u32),
    ) Error!void {
        if (r.start > self.prog.pred_ops.len or r.len > self.prog.pred_ops.len - r.start) {
            return error.Unsupported;
        }
        assert(base == .x1 or base == r_cur);
        try self.a.movz(true, .x8, 0, 0);
        for (self.prog.pred_ops[r.start..][0..r.len]) |op| switch (op) {
            .test_ => |pt| {
                try self.emit_pred_test(base, pt, bails);
                try self.a.lsl_ri64(.x8, .x8, 1);
                try self.a.orr_rr64(.x8, .x8, .x0);
            },
            .constant => |c| {
                try self.a.lsl_ri64(.x8, .x8, 1);
                if (c) try self.emit_orr_u64_imm(.x8, .x8, 1);
            },
            .not => {
                try self.a.movz(true, .x2, 1, 0);
                try self.a.eor_rr64(.x8, .x8, .x2);
            },
            .and_ => {
                try self.a.movn(true, .x2, 1, 0); // ~1 = 0xFFFF_FFFF_FFFF_FFFE
                try self.a.orr_rr64(.x2, .x8, .x2);
                try self.a.lsr_ri64(.x8, .x8, 1);
                try self.a.and_rr64(.x8, .x8, .x2);
            },
            .or_ => {
                try self.a.ubfx64(.x2, .x8, 0, 1);
                try self.a.lsr_ri64(.x8, .x8, 1);
                try self.a.orr_rr64(.x8, .x8, .x2);
            },
            .implies => {
                try self.a.ubfx64(.x2, .x8, 0, 1);
                try self.a.lsr_ri64(.x8, .x8, 1);
                try self.a.movz(true, .x3, 1, 0);
                try self.a.eor_rr64(.x8, .x8, .x3);
                try self.a.orr_rr64(.x8, .x8, .x2);
            },
        };
        try self.a.cmp_ri64(.x8, 0);
        try self.a.cset32(.x0, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_fast_reject_pats(self: *Compiler, base: Reg, r: ir.Range) Error!void {
        const pm = self.prog.pattern_masks;
        const pv = self.prog.pattern_values;
        if (r.start > pm.len or r.len > pm.len - r.start or
            r.start > pv.len or r.len > pv.len - r.start) return error.Unsupported;
        assert(base == .x1 or base == r_cur);
        var rej: std.ArrayList(u32) = .empty;
        defer rej.deinit(self.gpa);
        for (pm[r.start..][0..r.len], pv[r.start..][0..r.len]) |m, v| {
            var next: std.ArrayList(u32) = .empty;
            defer next.deinit(self.gpa);
            try self.emit_mtest_fail(base, m, v, &next);
            try rej.append(self.gpa, try self.a.b_placeholder());
            const np = self.a.pos();
            for (next.items) |p| self.a.patch_b_to(p, np);
        }
        try self.a.movz(false, .x0, 1, 0);
        if (rej.items.len > 0) {
            const j_end = try self.a.b_placeholder();
            const rp = self.a.pos();
            for (rej.items) |p| self.a.patch_b_to(p, rp);
            try self.a.movz(false, .x0, 0, 0);
            self.a.patch_b(j_end);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_fast_reject_tbl(
        self: *Compiler,
        base: Reg,
        tbl: gpu_ir.GpuRejectTable,
        bails: *std.ArrayList(u32),
    ) Error!void {
        const rb = self.prog.reject_bits;
        if (tbl.rejects.start > rb.len or tbl.rejects.len > rb.len - tbl.rejects.start) {
            return error.Unsupported;
        }
        assert(base == .x1 or base == r_cur);
        if (tbl.rejects.len == 0) {
            try bails.append(self.gpa, try self.a.b_placeholder());
            assert(bails.items.len > 0);
            return;
        }
        try self.emit_gf(base, tbl.offset, tbl.width, .x0, .x2);
        try self.a.lsr_ri64(.x2, .x0, 6);
        try self.emit_cmp_u64_imm(.x2, tbl.rejects.len);
        try bails.append(self.gpa, try self.emit_far_jcc(.cs));
        const ptr = @intFromPtr(rb[tbl.rejects.start..].ptr);
        try self.a.mov_ri64(.x4, ptr);
        try self.a.ldr_reg64_lsl3(.x4, .x4, .x2);
        try self.a.lsr_rr64(.x0, .x4, .x0);
        try self.a.ubfx64(.x0, .x0, 0, 1);
        try self.a.movz(false, .x2, 1, 0);
        try self.a.eor_rr32(.x0, .x0, .x2);
        assert(self.a.pos() > 0);
    }

    /// Zero-frame leaf `PredFn(ctx: x0, s: x1, nx: x2, out_ok: x3) -> c_int` for `GpuFastPred`.
    pub fn compile_fast_pred(self: *Compiler, fp: gpu_ir.GpuFastPred) Error!u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        const start = self.a.pos();
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);
        try self.a.mov_rr64(.x13, .x3);
        try self.emit_fast_pred_inline(.x1, fp, &bails);
        try self.a.str_u32(.x0, .x13, 0);
        try self.a.movz(false, .x0, 0, 0);
        try self.a.ret();
        if (bails.items.len > 0) {
            const bpos = self.a.pos();
            for (bails.items) |p| self.a.patch_b_to(p, bpos);
            try self.a.movz(false, .x0, 1, 0);
            try self.a.ret();
        }
        assert(self.a.pos() > start);
        return start;
    }

    fn emit_compact_guards_fail(
        self: *Compiler,
        base: Reg,
        start: u32,
        len: u16,
        fails: *std.ArrayList(u32),
    ) Error!void {
        if (len == 0) return;
        const all = self.prog.compact_guards;
        if (@as(usize, start) + len > all.len) return error.Unsupported;
        assert(base == r_cur);
        for (all[start..][0..len]) |cg| switch (cg.kind) {
            .membership => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .x2, .x4);
                try self.a.cmp_ri64(.x2, 64);
                try fails.append(self.gpa, try self.emit_far_jcc(.cs));
                try self.a.mov_ri64(.x0, cg.imm);
                try self.a.lsr_rr64(.x0, .x0, .x2);
                try self.a.ubfx64(.x0, .x0, 0, 1);
                try fails.append(self.gpa, try self.emit_far_cbz(false, .x0));
            },
            .limit_lt => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .x0, .x2);
                try self.emit_cmp_u64_imm(.x0, cg.imm);
                try fails.append(self.gpa, try self.emit_far_jcc(.cs));
            },
            .limit_ge => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .x0, .x2);
                try self.emit_cmp_u64_imm(.x0, cg.imm);
                try fails.append(self.gpa, try self.emit_far_jcc(.cc));
            },
            .rel_eq, .rel_ne, .rel_lt, .rel_le => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .x0, .x2);
                try self.emit_gf(base, cg.off_b, cg.width_b, .x9, .x2);
                try self.a.cmp_rr64(.x0, .x9);
                const fail_cc: Cc = switch (cg.kind) {
                    .rel_eq => .ne,
                    .rel_ne => .eq,
                    .rel_lt => .cs,
                    .rel_le => .hi,
                    else => unreachable,
                };
                try fails.append(self.gpa, try self.emit_far_jcc(fail_cc));
            },
        };
        assert(self.a.pos() > 0);
    }

    fn emit_action_pre_guards(
        self: *Compiler,
        t: *TapeCtx,
        act: gpu_ir.GpuAction,
        hoisted_mask: bool,
    ) Error!void {
        assert(t.is_action);
        const need_mask = act.has_guard_mask and !hoisted_mask;
        if (!need_mask and act.compact_len == 0 and act.slow_guard == null) return;
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        var slow_bails: std.ArrayList(u32) = .empty;
        defer slow_bails.deinit(self.gpa);
        if (need_mask) {
            try self.emit_mtest_fail(r_cur, act.guard_mask, act.guard_val, &skips);
        }
        try self.emit_compact_guards_fail(r_cur, act.compact_start, act.compact_len, &skips);
        if (act.slow_guard) |sg| {
            if (sg >= self.prog.rule_guards.len) return error.Unsupported;
            try self.emit_fast_pred_inline(r_cur, self.prog.rule_guards[sg], &slow_bails);
            try skips.append(self.gpa, try self.emit_far_cbz(false, .x0));
        }
        for (slow_bails.items) |p| {
            try t.bail_patches.append(self.gpa, .{ .pos = p, .is_cond = false });
        }
        if (skips.items.len > 0) {
            const j_ok = try self.a.b_placeholder();
            const spos = self.a.pos();
            for (skips.items) |p| self.a.patch_b_to(p, spos);
            try self.a.movz(false, .x0, 0, 0);
            try self.emit_done_jmp(t);
            self.a.patch_b(j_ok);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_write_base_os(self: *Compiler, keep: WordVal, set: WordVal) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        for (0..self.lanes) |ln| {
            const d: i32 = @intCast(ln * 8);
            const kp = keep[ln];
            const st = set[ln];
            if (kp == 0) {
                try self.a.mov_ri64(.x0, st);
            } else {
                try self.a.ldr_u64(.x0, r_cur, d);
                if (kp != std.math.maxInt(u64)) try self.emit_and_u64_imm(.x0, .x0, kp);
                if (st != 0) try self.emit_orr_u64_imm(.x0, .x0, st);
            }
            try self.a.str_u64(.x0, r_ctx, off_os + d);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_call_cand_rule(self: *Compiler, action_id: u32, inv_mask: u64) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, action_id);
        try self.a.mov_ri64(.x2, inv_mask);
        try self.a.movz(true, .x3, 1, 0);
        try self.a.call_abs(common.cand_fn_addr(self.prog, self.lanes, false));
        assert(self.a.pos() > 0);
    }

    pub fn compile_bit_rules(self: *Compiler) Error!?u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (self.prog.bit_rules.len == 0) return null;
        const start = self.a.pos();
        try self.a.stp_pre(.fp, .lr, a64.sp, -48);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        try self.a.stp_off(.x21, .x22, a64.sp, 32);
        try self.a.mov_rr64(r_ctx, .x0);
        try self.a.ldr_u64(r_cur, r_ctx, off_cur);
        if (self.lanes == 1) try self.a.ldr_u64(r_val, r_cur, 0);
        var fails: std.ArrayList(u32) = .empty;
        defer fails.deinit(self.gpa);
        for (self.prog.bit_rules) |br| {
            var skips: std.ArrayList(u32) = .empty;
            defer skips.deinit(self.gpa);
            if (self.lanes == 1) {
                try self.emit_bit_rule_l1(br, &skips);
            } else {
                try self.emit_mtest_fail(r_cur, br.guard_mask, br.guard_val, &skips);
                try self.emit_write_base_os(br.write_keep, br.write_set);
            }
            try self.emit_call_cand_rule(br.action_id, br.check_inv_mask);
            try fails.append(self.gpa, try self.emit_far_cbnz(false, .x0));
            const next_pos = self.a.pos();
            for (skips.items) |p| self.a.patch_b_to(p, next_pos);
        }
        try self.a.movz(false, .x0, 0, 0);
        const done_pos = self.a.pos();
        for (fails.items) |p| self.a.patch_b_to(p, done_pos);
        try self.a.ldp_off(.x21, .x22, a64.sp, 32);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, 48);
        try self.a.ret();
        assert(self.a.pos() > start);
        return start;
    }

    fn emit_bit_rule_l1(
        self: *Compiler,
        br: gpu_ir.GpuBitRule,
        skips: *std.ArrayList(u32),
    ) Error!void {
        assert(self.lanes == 1);
        const gm = br.guard_mask[0];
        const gv = br.guard_val[0];
        if (gm != 0) {
            try self.a.mov_rr64(.x0, r_val);
            if (gm != std.math.maxInt(u64)) try self.emit_and_u64_imm(.x0, .x0, gm);
            if (gv == 0) {
                try skips.append(self.gpa, try self.emit_far_cbnz(true, .x0));
            } else {
                try self.emit_cmp_u64_imm(.x0, gv);
                try skips.append(self.gpa, try self.emit_far_jcc(.ne));
            }
        } else if (gv != 0) {
            try skips.append(self.gpa, try self.a.b_placeholder());
        }
        const kp = br.write_keep[0];
        const st = br.write_set[0];
        if (kp == 0) {
            try self.a.mov_ri64(.x0, st);
        } else {
            try self.a.mov_rr64(.x0, r_val);
            if (kp != std.math.maxInt(u64)) try self.emit_and_u64_imm(.x0, .x0, kp);
            if (st != 0) try self.emit_orr_u64_imm(.x0, .x0, st);
        }
        try self.a.str_u64(.x0, r_ctx, off_os);
        assert(self.a.pos() > 0);
    }

    pub fn compile_delta_rule(self: *Compiler, dr: gpu_ir.GpuDeltaRule) Error!u32 {
        const prog = self.prog;
        if (dr.slow_start > prog.rule_guards.len or
            dr.slow_len > prog.rule_guards.len - dr.slow_start) return error.Unsupported;
        if (dr.update_start > prog.rule_updates.len or
            dr.update_len > prog.rule_updates.len - dr.update_start) return error.Unsupported;
        assert(self.lanes >= 1 and self.lanes <= 8);
        const start = self.a.pos();
        try self.a.stp_pre(.fp, .lr, a64.sp, -32);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        try self.a.mov_rr64(r_ctx, .x0);
        try self.a.ldr_u64(r_cur, r_ctx, off_cur);
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);
        try self.emit_compact_guards_fail(r_cur, dr.compact_start, dr.compact_len, &skips);
        for (prog.rule_guards[dr.slow_start..][0..dr.slow_len]) |fp| {
            try self.emit_fast_pred_inline(r_cur, fp, &bails);
            try skips.append(self.gpa, try self.emit_far_cbz(false, .x0));
        }
        try self.emit_write_base_os(dr.rule.write_keep, dr.rule.write_set);
        for (prog.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
            try self.emit_rule_update(u, &bails);
        }
        try self.emit_call_cand_rule(dr.rule.action_id, dr.rule.check_inv_mask);
        const j_ret = try self.a.b_placeholder();
        const skip_pos = self.a.pos();
        for (skips.items) |p| self.a.patch_b_to(p, skip_pos);
        try self.a.movz(false, .x0, 0, 0);
        const j_ret2 = try self.a.b_placeholder();
        const bail_pos = self.a.pos();
        for (bails.items) |p| self.a.patch_b_to(p, bail_pos);
        try self.a.mov_ri32(.x0, emit.status_bail);
        const end_pos = self.a.pos();
        self.a.patch_b_to(j_ret, end_pos);
        self.a.patch_b_to(j_ret2, end_pos);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, 32);
        try self.a.ret();
        assert(self.a.pos() > start);
        return start;
    }

    fn emit_rule_update(
        self: *Compiler,
        u: gpu_ir.GpuRuleUpdate,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        switch (u) {
            .field => |fu| {
                if (fu.condition) |cond| {
                    try self.emit_fast_pred_inline(r_cur, cond, bails);
                    const j_no = try self.emit_far_cbz(false, .x0);
                    try self.emit_update_val(fu.field, fu.yes, bails);
                    const j_end = try self.a.b_placeholder();
                    self.a.patch_b(j_no);
                    try self.emit_update_val(fu.field, fu.no, bails);
                    self.a.patch_b(j_end);
                } else {
                    try self.emit_update_val(fu.field, fu.yes, bails);
                }
            },
            .conditional => |cw| try self.emit_cond_write(cw, bails),
            .sequence => return error.Unsupported,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_cond_write(
        self: *Compiler,
        cw: gpu_ir.GpuCondWrite,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        try self.emit_fast_pred_inline(r_cur, cw.condition, bails);
        const j_no = try self.emit_far_cbz(false, .x0);
        try self.emit_masked_os_write(cw.mask, cw.yes_keep, cw.yes_set);
        const j_end = try self.a.b_placeholder();
        self.a.patch_b(j_no);
        try self.emit_masked_os_write(cw.mask, cw.no_keep, cw.no_set);
        self.a.patch_b(j_end);
        assert(self.a.pos() > 0);
    }

    fn emit_masked_os_write(
        self: *Compiler,
        mask: WordVal,
        keep: WordVal,
        set: WordVal,
    ) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        for (0..self.lanes) |ln| {
            if (mask[ln] == 0) continue;
            const d: i32 = @intCast(ln * 8);
            try self.a.ldr_u64(.x8, r_ctx, off_os + d);
            try self.emit_bic_u64_imm(.x8, .x8, mask[ln]);
            try self.a.ldr_u64(.x0, r_cur, d);
            try self.emit_and_u64_imm(.x0, .x0, keep[ln]);
            if (set[ln] != 0) try self.emit_orr_u64_imm(.x0, .x0, set[ln]);
            try self.a.orr_rr64(.x8, .x8, .x0);
            try self.a.str_u64(.x8, r_ctx, off_os + d);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_update_val(
        self: *Compiler,
        f: ir.Field,
        uv: ir.UpdateValue,
        bails: *std.ArrayList(u32),
    ) Error!void {
        const kb = gpu_ir.kind_bits(self.prog.word_kind);
        assert(kb >= 32);
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (uv == .keep) return;
        if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) {
            try bails.append(self.gpa, try self.a.b_placeholder());
            return;
        }
        switch (uv) {
            .keep => {},
            .constant => |cval| {
                if (cval > ir.mask64(f.width)) {
                    try bails.append(self.gpa, try self.a.b_placeholder());
                    return;
                }
                try self.a.mov_ri64(.x0, cval);
                try self.emit_setf_os(f.offset, f.width, .x0);
            },
            .copy => |src| try self.emit_update_copy_delta(f, src, 0, true, bails),
            .delta => |d| try self.emit_update_copy_delta(f, d.source, d.step, false, bails),
        }
    }

    fn emit_update_copy_delta(
        self: *Compiler,
        f: ir.Field,
        src: ir.Field,
        step: i8,
        is_copy: bool,
        bails: *std.ArrayList(u32),
    ) Error!void {
        const kb = gpu_ir.kind_bits(self.prog.word_kind);
        assert(f.width <= 64);
        assert(kb >= 32 and self.lanes >= 1);
        if (src.width > 64 or src.offset > kb or src.width > kb - src.offset) {
            try bails.append(self.gpa, try self.a.b_placeholder());
            return;
        }
        const limit = @min(f.max_code, ir.mask64(f.width));
        if (is_copy) {
            const same = if (src.int_base) |a|
                (if (f.int_base) |b| a == b else false)
            else
                f.int_base == null;
            if (same) {
                try self.emit_gf(r_cur, src.offset, src.width, .x0, .x2);
                if (limit < std.math.maxInt(u64)) {
                    try self.emit_cmp_u64_imm(.x0, limit);
                    try bails.append(self.gpa, try self.emit_far_jcc(.hi));
                }
                try self.emit_setf_os(f.offset, f.width, .x0);
                return;
            }
        }
        const sb = src.int_base orelse {
            try bails.append(self.gpa, try self.a.b_placeholder());
            return;
        };
        const fb = f.int_base orelse {
            try bails.append(self.gpa, try self.a.b_placeholder());
            return;
        };
        if (f.max_code > std.math.maxInt(i64) or src.width >= 63) {
            try bails.append(self.gpa, try self.a.b_placeholder());
            return;
        }
        try self.emit_gf(r_cur, src.offset, src.width, .x0, .x2);
        if (is_copy and src.max_code < ir.mask64(src.width)) {
            try self.emit_cmp_u64_imm(.x0, src.max_code);
            try bails.append(self.gpa, try self.emit_far_jcc(.hi));
        }
        const bias: i64 = @as(i64, sb) + @as(i64, step) - @as(i64, fb);
        if (bias != 0) try self.emit_add_i64_imm(.x0, .x0, bias);
        try self.emit_cmp_u64_imm(.x0, limit);
        try bails.append(self.gpa, try self.emit_far_jcc(.hi));
        try self.emit_setf_os(f.offset, f.width, .x0);
    }

    // ---------------------------------------------------------------- static analysis

    fn analyze_tape(self: *Compiler, t: *TapeCtx) Error!void {
        assert(t.ops.len > 0 and t.entry <= t.ops.len);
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
        assert(h >= 0 and h <= max_stack);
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
            .pop_count, .pop_rule, .bool_pop_grid => return error.Unsupported,
            else => try common.merge_h(t, pc + 1, nh),
        }
    }

    fn analyze_loop_begin(self: *Compiler, t: *TapeCtx, pc: u32, h0: i32) Error!void {
        assert(pc < t.ops.len);
        assert(h0 >= 0 and h0 <= max_stack);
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

    // ---------------------------------------------------------------- native sym canonicalizer

    const sym_state_regs = [4]Reg{ .x3, .x4, .x5, .x6 };
    const sym_best_regs = [4]Reg{ .x7, .x8, .x9, .x10 };
    const sym_cand_regs = [4]Reg{ .x11, .x12, .x13, .x14 };

    fn emit_sym_extract(self: *Compiler, dst: Reg, off: u16, width: u8) Error!void {
        assert(width >= 1 and width <= 64);
        assert(@as(u32, off) + width <= 256);
        const ln: usize = off >> 6;
        const sh: u6 = @truncate(off);
        if (@as(u32, sh) + width <= 64) {
            if (width == 64) {
                try self.a.mov_rr64(dst, sym_state_regs[ln]);
            } else {
                try self.a.ubfx64(dst, sym_state_regs[ln], sh, @intCast(width));
            }
        } else {
            try self.a.extr64(dst, sym_state_regs[ln + 1], sym_state_regs[ln], sh);
            if (width < 64) try self.a.ubfx64(dst, dst, 0, @intCast(width));
        }
    }

    fn emit_sym_insert(self: *Compiler, off: u16, width: u8, val: Reg) Error!void {
        assert(width >= 1 and width <= 64 and val != .x16);
        assert(@as(u32, off) + width <= 256);
        const ln: usize = off >> 6;
        const sh: u6 = @truncate(off);
        if (@as(u32, sh) + width <= 64) {
            if (width == 64) {
                try self.a.mov_rr64(sym_cand_regs[ln], val);
            } else {
                try self.a.bfi64(sym_cand_regs[ln], val, sh, @intCast(width));
            }
        } else {
            const lo_w: u7 = @intCast(64 - @as(u32, sh));
            const hi_w: u7 = @intCast(@as(u32, width) - lo_w);
            try self.a.bfi64(sym_cand_regs[ln], val, sh, lo_w);
            try self.a.lsr_ri64(.x16, val, @intCast(lo_w));
            try self.a.bfi64(sym_cand_regs[ln + 1], .x16, 0, hi_w);
        }
    }

    fn emit_sym_leaf(
        self: *Compiler,
        sym: *const jrt.JitSym,
        instr: jrt.SymInstr,
        shift: u16,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(shift < 256);
        switch (instr) {
            .copy_field => |cf| {
                try self.emit_sym_extract(.x15, cf.src_off + shift, cf.width);
                try self.emit_sym_insert(cf.dst_off + shift, cf.width, .x15);
            },
            .map_enum => |me| {
                try self.emit_sym_extract(.x15, me.src_off + shift, me.width);
                const full = me.width < 16 and
                    @as(u32, me.domain_len) == (@as(u32, 1) << @intCast(me.width));
                if (!full) {
                    try self.emit_cmp_u64_imm(.x15, me.domain_len);
                    try bails.append(self.gpa, try self.a.b_cond_placeholder(.cs));
                }
                const byte_off: u64 = @as(u64, me.table_start) * 2;
                if (byte_off == 0) {
                    try self.a.ldrh_reg_lsl1(.x15, .x2, .x15);
                } else if (byte_off <= 4095) {
                    try self.a.add_ri64(.x16, .x2, @intCast(byte_off));
                    try self.a.ldrh_reg_lsl1(.x15, .x16, .x15);
                } else {
                    try self.a.mov_ri64(.x16, byte_off);
                    try self.a.add_rr64(.x16, .x2, .x16);
                    try self.a.ldrh_reg_lsl1(.x15, .x16, .x15);
                }
                try self.emit_sym_insert(me.dst_off + shift, me.width, .x15);
            },
            .map_subset => |ms| {
                for (0..ms.len) |b| {
                    const sb: u16 = ms.src_off + shift + @as(u16, @intCast(b));
                    const db: u16 = sym.maps[ms.map_start + b] + shift;
                    try self.a.ubfx64(.x15, sym_state_regs[sb >> 6], @truncate(sb), 1);
                    try self.a.bfi64(sym_cand_regs[db >> 6], .x15, @truncate(db), 1);
                }
            },
            .map_wide_subset, .map_seq => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_sym_seq(
        self: *Compiler,
        sym: *const jrt.JitSym,
        sq: @FieldType(jrt.SymInstr, "map_seq"),
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(sq.capacity <= 16);
        if (sq.len_width == 0) return;
        try self.emit_sym_extract(.x0, sq.src_len_off, sq.len_width);
        const full_len = sq.len_width < 16 and
            (@as(u32, sq.capacity) + 1) == (@as(u32, 1) << @intCast(sq.len_width));
        if (!full_len) {
            try self.emit_cmp_u64_imm(.x0, sq.capacity);
            try bails.append(self.gpa, try self.a.b_cond_placeholder(.hi));
        }
        try self.emit_sym_insert(sq.dst_len_off, sq.len_width, .x0);
        const body = sym.seq_body[sq.body_start..][0..sq.body_len];
        var exits: [16]u32 = undefined;
        var n_exits: usize = 0;
        for (0..sq.capacity) |idx| {
            if (idx == 0) {
                exits[n_exits] = try self.a.cbz_placeholder(true, .x0);
            } else {
                try self.a.cmp_ri64(.x0, @intCast(idx));
                exits[n_exits] = try self.a.b_cond_placeholder(.ls);
            }
            n_exits += 1;
            const sh: u16 = @intCast(idx * @as(usize, sq.stride));
            for (body) |bi| try self.emit_sym_leaf(sym, bi, sh, bails);
        }
        for (exits[0..n_exits]) |ex| self.a.patch_cond(ex);
        assert(n_exits == sq.capacity);
    }

    fn emit_sym_min_update(self: *Compiler, active: usize) Error!void {
        assert(active >= 1 and active <= 4);
        if (active == 1) {
            try self.a.cmp_rr64(sym_cand_regs[0], sym_best_regs[0]);
            try self.a.csel64(sym_best_regs[0], sym_cand_regs[0], sym_best_regs[0], .cc);
            assert(self.a.pos() > 0);
            return;
        }
        var takes: [4]u32 = undefined;
        var n_takes: usize = 0;
        var skips: [4]u32 = undefined;
        var n_skips: usize = 0;
        var ln: usize = active;
        while (ln > 1) {
            ln -= 1;
            try self.a.cmp_rr64(sym_cand_regs[ln], sym_best_regs[ln]);
            takes[n_takes] = try self.a.b_cond_placeholder(.cc);
            n_takes += 1;
            skips[n_skips] = try self.a.b_cond_placeholder(.hi);
            n_skips += 1;
        }
        try self.a.cmp_rr64(sym_cand_regs[0], sym_best_regs[0]);
        skips[n_skips] = try self.a.b_cond_placeholder(.cs);
        n_skips += 1;
        for (takes[0..n_takes]) |tp| self.a.patch_cond(tp);
        for (0..active) |i| try self.a.mov_rr64(sym_best_regs[i], sym_cand_regs[i]);
        for (skips[0..n_skips]) |sp| self.a.patch_cond(sp);
        assert(n_skips == active);
    }

    /// Emits a zero-frame leaf AArch64 `SymCanonFn(state, out, maps) -> u32` for `L <= 4`.
    pub fn compile_sym_canon(self: *Compiler, sym: *const jrt.JitSym) Error!?u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (self.lanes > 4) return null;
        const active: usize = @min(
            @as(usize, self.lanes),
            @max(@as(usize, 1), (self.prog.total_bits + 63) / 64),
        );
        if (!common.sym_plan_jittable(sym, active)) return null;

        const start = self.a.pos();
        for (0..active) |i| {
            try self.a.ldr_u64(sym_state_regs[i], .x0, @intCast(i * 8));
            try self.a.mov_rr64(sym_best_regs[i], sym_state_regs[i]);
        }
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);
        for (0..sym.perm_count) |p| {
            for (0..active) |i| {
                const inv = sym.perm_inv[p][i];
                if (inv == 0) {
                    try self.a.movz(true, sym_cand_regs[i], 0, 0);
                } else if (inv == std.math.maxInt(u64)) {
                    try self.a.mov_rr64(sym_cand_regs[i], sym_state_regs[i]);
                } else {
                    try self.a.mov_ri64(.x16, inv);
                    try self.a.and_rr64(sym_cand_regs[i], sym_state_regs[i], .x16);
                }
            }
            const r = sym.perm_ranges[p];
            for (sym.instrs[r.start..][0..r.len]) |instr| {
                if (instr == .map_seq) {
                    try self.emit_sym_seq(sym, instr.map_seq, &bails);
                } else {
                    try self.emit_sym_leaf(sym, instr, 0, &bails);
                }
            }
            try self.emit_sym_min_update(active);
        }
        for (0..active) |i| try self.a.str_u64(sym_best_regs[i], .x1, @intCast(i * 8));
        for (active..self.lanes) |i| try self.a.str_u64(a64.xzr, .x1, @intCast(i * 8));
        try self.a.movz(false, .x0, 1, 0);
        try self.a.ret();
        if (bails.items.len > 0) {
            for (bails.items) |bp| self.a.patch_cond(bp);
            try self.a.movz(false, .x0, 0, 0);
            try self.a.ret();
        }
        assert(self.a.pos() > start);
        return start;
    }
};

// =========================================================================
// Pure Helpers
// =========================================================================

fn loop_frame_bytes(l: LoopInfo, lanes: u8) u32 {
    assert(lanes >= 1 and lanes <= 8);
    assert(l.end > l.pc);
    var sz: u32 = 40; // iter0, iter1, prev_val, at_val, meta
    if (l.mode == .emit) sz += 8 + @as(u32, lanes) * 16; // saved_lg + saved_os + saved_oa
    sz += @as(u32, @popCount(l.stored)) * 8;
    assert((sz & 7) == 0);
    return sz;
}

fn saved_local_off(l: LoopInfo, slot: u4, lanes: u8) i32 {
    assert((l.stored & (@as(u16, 1) << slot)) != 0);
    assert(lanes >= 1 and lanes <= 8);
    var off: u32 = l.frame_off + 40;
    if (l.mode == .emit) off += 8 + @as(u32, lanes) * 16;
    const below_mask: u16 = (@as(u16, 1) << slot) - 1;
    off += @as(u32, @popCount(l.stored & below_mask)) * 8;
    assert(off <= 32760 and (off & 7) == 0);
    return @intCast(off);
}

fn cmp_cc(cmp: ir.IntCmp) Cc {
    assert(@backingInt(cmp) <= @backingInt(ir.IntCmp.ge));
    const cc: Cc = switch (cmp) {
        .eq => .eq,
        .ne => .ne,
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
    };
    assert(@backingInt(cc) <= 0xD);
    return cc;
}

fn ucmp_cc(cmp: ir.IntCmp) Cc {
    assert(@backingInt(cmp) <= @backingInt(ir.IntCmp.ge));
    const cc: Cc = switch (cmp) {
        .eq => .eq,
        .ne => .ne,
        .lt => .cc,
        .le => .ls,
        .gt => .hi,
        .ge => .cs,
    };
    assert(@backingInt(cc) <= 0xD);
    return cc;
}

// =========================================================================
// Tests (Native Apple Silicon / ARM64 Execution & Parity)
// =========================================================================

const gpu_sim = @import("gpu_sim.zig");
const types = @import("types.zig");

const test_dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};

fn test_base_prog(kind: gpu_ir.WordKind, total_bits: u32, smask: WordVal) GpuProgram {
    assert(total_bits < gpu_ir.kind_bits(kind));
    assert(total_bits > 0);
    return common.test_prog("JitA64Test", kind, total_bits, smask, &test_dummy_vars, &.{});
}

const PredEvalRes = struct { status: c_int, ok: u32 };

fn test_eval_pred(
    gpa: Allocator,
    prog_in: *const GpuProgram,
    cur: *const WordVal,
    nx: ?*const WordVal,
) !PredEvalRes {
    assert(supported);
    assert(prog_in.invariants.len == 1);
    var jp = try compile(gpa, prog_in);
    defer deinit_prog(&jp, gpa);
    var dummy_tab: [16]u64 = @splat(0);
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    var sh: aot.Shared = .{
        .tab = &dummy_tab,
        .tab_mask = 15,
        .grow_at = 8,
        .reserved = &reserved,
        .stop = &stop,
        .front = cur,
        .front_len = 1,
        .cursor = &cursor,
        .chunk = 1,
        .jit_ctx = &jp,
        .single_worker = 1,
    };
    var w: aot.Worker = std.mem.zeroes(aot.Worker);
    w.sh = &sh;
    var ctx: ExecCtx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = cur, .single_worker = 1 };
    var ok: u32 = 99;
    const nx_ptr: ?[*]const u64 = if (nx) |p| p else null;
    const rc = jp.inv_fns[0](&ctx, cur, nx_ptr, &ok);
    return .{ .status = rc, .ok = ok };
}

fn test_run_pred_ops(
    gpa: Allocator,
    ops: []const GpuOp,
    vals: []const u64,
    cur: WordVal,
    nx: ?WordVal,
) !PredEvalRes {
    assert(ops.len > 0);
    assert(supported);
    const dummy_act = [_]gpu_ir.GpuBitRule{.{
        .guard_mask = gpu_ir.word_zero,
        .guard_val = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        .write_keep = gpu_ir.word_zero,
        .write_set = gpu_ir.word_zero,
        .check_inv_mask = 0,
        .action_id = 0,
    }};
    const invs = [_]gpu_ir.GpuInvariant{.{
        .name = "P",
        .ops = .{ .start = 0, .len = @intCast(ops.len) },
    }};
    var prog = test_base_prog(.w64, 63, .{ ir.mask64(63), 0, 0, 0, 0, 0, 0, 0 });
    prog.ops = ops;
    prog.values = vals;
    prog.bit_rules = &dummy_act;
    prog.invariants = &invs;
    return test_eval_pred(gpa, &prog, &cur, if (nx) |*n| n else null);
}

const JitRunStats = struct {
    status: c_int = 0,
    viol_kind: u32 = 0,
    viol_inv: i32 = -1,
    distinct: u64 = 0,
    generated: u64 = 0,
    depth: u32 = 0,
};

fn test_bfs_levels(
    gpa: Allocator,
    sh: *aot.Shared,
    w: *aot.Worker,
    out_buf: []u64,
    lanes: usize,
) !JitRunStats {
    assert(lanes >= 1 and lanes <= 8);
    assert(w.out_len <= w.out_cap);
    var cur_front = try gpa.alloc(u64, @max(w.out_len, 1) * lanes);
    defer gpa.free(cur_front);
    var cur_len: u64 = w.out_len;
    if (cur_len > 0) @memcpy(cur_front[0 .. cur_len * lanes], out_buf[0 .. cur_len * lanes]);
    w.out_len = 0;
    var depth: u32 = 0;
    while (cur_len > 0) {
        depth += 1;
        sh.cursor.* = 0;
        sh.front = cur_front.ptr;
        sh.front_len = cur_len;
        w.out_len = 0;
        const wr = jrt.work_entry(sh, w);
        if (wr != emit.status_done) {
            return .{
                .status = wr,
                .viol_kind = w.viol_kind,
                .viol_inv = w.viol_inv,
                .distinct = w.distinct,
                .generated = w.generated,
                .depth = depth,
            };
        }
        cur_len = w.out_len;
        if (cur_len > 0) {
            gpa.free(cur_front);
            cur_front = try gpa.alloc(u64, cur_len * lanes);
            @memcpy(cur_front[0 .. cur_len * lanes], out_buf[0 .. cur_len * lanes]);
        }
    }
    return .{ .status = 0, .distinct = w.distinct, .generated = w.generated, .depth = depth };
}

fn test_run_jit_bfs(
    gpa: Allocator,
    prog: *const GpuProgram,
    check_deadlock: bool,
    host_ctx: ?*anyopaque,
    host_eval: ?aot.HostEvalFn,
) !JitRunStats {
    assert(supported);
    assert(prog.init_states.len > 0);
    var jp = try compile(gpa, prog);
    defer deinit_prog(&jp, gpa);
    const lanes: usize = jp.lanes;
    const cap_slots: usize = 16384;
    const tab = try gpa.alloc(u64, cap_slots * lanes);
    defer gpa.free(tab);
    @memset(tab, 0);
    const out_cap: usize = emit.max_fresh + 1024;
    const out_buf = try gpa.alloc(u64, out_cap * lanes);
    defer gpa.free(out_buf);
    const front = try gpa.alloc(u64, prog.init_states.len * lanes);
    defer gpa.free(front);
    for (prog.init_states, 0..) |s, i| @memcpy(front[i * lanes ..][0..lanes], s[0..lanes]);
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    var sh: aot.Shared = .{
        .tab = tab.ptr,
        .tab_mask = cap_slots - 1,
        .grow_at = cap_slots - 256,
        .reserved = &reserved,
        .stop = &stop,
        .front = front.ptr,
        .front_len = prog.init_states.len,
        .cursor = &cursor,
        .chunk = 64,
        .host_ctx = host_ctx,
        .host_eval = host_eval,
        .jit_ctx = &jp,
        .single_worker = 1,
    };
    var w: aot.Worker = std.mem.zeroes(aot.Worker);
    w.sh = &sh;
    w.out = out_buf.ptr;
    w.out_cap = out_cap;
    w.budget = cap_slots - 512;
    w.check_deadlock = @intFromBool(check_deadlock);
    const sr = jrt.seed_entry(&sh, &w, front.ptr, prog.init_states.len);
    if (sr != 0) {
        return .{
            .status = sr,
            .viol_kind = w.viol_kind,
            .viol_inv = w.viol_inv,
            .distinct = w.distinct,
            .generated = w.generated,
        };
    }
    return test_bfs_levels(gpa, &sh, &w, out_buf, lanes);
}

test "gpu_jit_a64: native arithmetic, overflow traps, floor div, mod, cmp, range, mask, slice" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const zero = gpu_ir.word_zero;
    const iv = ir.int_value;
    const min32 = std.math.minInt(i32);
    const max32 = std.math.maxInt(i32);

    // Arithmetic & floor-div / Euclidean-mod exact results.
    const ArithCase = struct { a: i32, b: i32, op: GpuOp, want: i32 };
    const arith_cases = [_]ArithCase{
        .{ .a = 10, .b = 20, .op = .int_add, .want = 30 },
        .{ .a = -15, .b = 7, .op = .int_add, .want = -8 },
        .{ .a = max32 - 5, .b = 5, .op = .int_add, .want = max32 },
        .{ .a = 10, .b = 25, .op = .int_sub, .want = -15 },
        .{ .a = min32 + 5, .b = 5, .op = .int_sub, .want = min32 },
        .{ .a = -46340, .b = 46340, .op = .int_mul, .want = -2147395600 },
        .{ .a = 7, .b = 2, .op = .int_div_floor, .want = 3 },
        .{ .a = -7, .b = 2, .op = .int_div_floor, .want = -4 },
        .{ .a = -6, .b = 2, .op = .int_div_floor, .want = -3 },
        .{ .a = min32, .b = 1, .op = .int_div_floor, .want = min32 },
        .{ .a = 7, .b = 2, .op = .int_mod, .want = 1 },
        .{ .a = -7, .b = 2, .op = .int_mod, .want = 1 },
        .{ .a = -6, .b = 2, .op = .int_mod, .want = 0 },
        .{ .a = -1, .b = 5, .op = .int_mod, .want = 4 },
    };
    for (arith_cases) |tc| {
        const ops = [_]GpuOp{
            .{ .push = iv(tc.a) },
            .{ .push = iv(tc.b) },
            tc.op,
            .{ .push = iv(tc.want) },
            .eq,
        };
        const r = try test_run_pred_ops(gpa, &ops, &.{}, zero, null);
        try testing.expectEqual(@as(c_int, 0), r.status);
        try testing.expectEqual(@as(u32, 1), r.ok);
    }

    // Overflow and divide-by-zero / negative-mod runtime bails.
    const BailCase = struct { a: i32, b: i32, op: GpuOp };
    const bail_cases = [_]BailCase{
        .{ .a = max32, .b = 1, .op = .int_add },
        .{ .a = min32, .b = -1, .op = .int_add },
        .{ .a = min32, .b = 1, .op = .int_sub },
        .{ .a = 0, .b = min32, .op = .int_sub },
        .{ .a = 50000, .b = 50000, .op = .int_mul },
        .{ .a = min32, .b = -1, .op = .int_mul },
        .{ .a = 7, .b = 0, .op = .int_div_floor },
        .{ .a = 7, .b = -2, .op = .int_div_floor },
        .{ .a = -7, .b = -2, .op = .int_div_floor },
        .{ .a = min32, .b = -1, .op = .int_div_floor },
        .{ .a = 7, .b = 0, .op = .int_mod },
        .{ .a = 7, .b = -2, .op = .int_mod },
    };
    for (bail_cases) |tc| {
        const ops = [_]GpuOp{
            .{ .push = iv(tc.a) }, .{ .push = iv(tc.b) }, tc.op, .drop, .{ .push = 1 },
        };
        const r = try test_run_pred_ops(gpa, &ops, &.{}, zero, null);
        try testing.expectEqual(@as(c_int, 1), r.status);
    }

    // int_neg normal and INT32_MIN overflow bail.
    const neg_ok = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(-42) }, .int_neg, .{ .push = iv(42) }, .eq },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), neg_ok.status);
    try testing.expectEqual(@as(u32, 1), neg_ok.ok);
    const neg_bail = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(min32) }, .int_neg, .drop, .{ .push = 1 } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 1), neg_bail.status);

    // int_cmp, int_in_range (full i32 & empty), int_in_bit_mask, int_in_slice (<=8 and >8).
    const r_cmp = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(min32) }, .{ .push = iv(max32) }, .{ .int_cmp = .lt } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_cmp.status);
    try testing.expectEqual(@as(u32, 1), r_cmp.ok);

    const r_rng = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(min32) }, .{ .int_in_range = .{ .lo = min32, .hi = max32 } } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 1), r_rng.ok);

    const r_empty_rng = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(3) }, .{ .int_in_range = .{ .lo = 5, .hi = 2 } } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 0), r_empty_rng.ok);

    const r_bm = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(-2) }, .{ .int_in_bit_mask = .{ .base = -5, .mask = 0b101000 } } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 1), r_bm.ok);

    const slice_vals = [_]u64{
        iv(-10), iv(-5), iv(0), iv(3), iv(7), iv(11), iv(13), iv(17), iv(19), iv(23),
    };
    const r_sl_inline = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(-5) }, .{ .int_in_slice = .{ .start = 0, .len = 4 } } },
        &slice_vals,
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 1), r_sl_inline.ok);
    const r_sl_call = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(23) }, .{ .int_in_slice = .{ .start = 0, .len = 10 } } },
        &slice_vals,
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_sl_call.status);
    try testing.expectEqual(@as(u32, 1), r_sl_call.ok);
}

test "gpu_jit_a64: hardware NEON set_card popcount and set element ops" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const zero = gpu_ir.word_zero;
    const iv = ir.int_value;

    const samples = [_]u64{
        0,
        1,
        @as(u64, 1) << 63,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0123_4567_89AB_CDEF,
        std.math.maxInt(u64),
    };
    for (samples) |v| {
        const want: u64 = @popCount(v);
        const ops = [_]GpuOp{ .{ .push = v }, .set_card, .{ .push = want }, .eq };
        const r = try test_run_pred_ops(gpa, &ops, &.{}, zero, null);
        try testing.expectEqual(@as(c_int, 0), r.status);
        try testing.expectEqual(@as(u32, 1), r.ok);
    }

    // set_union, set_inter, set_diff, set_subseteq, set_bit_test, set_add_int, set_rem_int.
    const dom: ir.IntRange = .{ .lo = -2, .hi = 5 };
    const r_set = try test_run_pred_ops(
        gpa,
        &.{
            .{ .push = 0b0101 },
            .{ .push = iv(1) },
            .{ .set_add_int = dom }, // sets bit 3 -> 0b1101
            .{ .push = iv(10) },
            .{ .set_rem_int = dom }, // out-of-domain remove -> unchanged (no bail!)
            .{ .push = iv(-2) },
            .{ .set_rem_int = dom }, // clears bit 0 -> 0b1100
            .{ .push = 0b1110 },
            .set_subseteq,
        },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_set.status);
    try testing.expectEqual(@as(u32, 1), r_set.ok);

    // Out-of-domain set_add_int must bail; out-of-domain set_bit_test returns 0.
    const r_add_bail = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = 0 }, .{ .push = iv(6) }, .{ .set_add_int = dom }, .drop, .{ .push = 1 } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 1), r_add_bail.status);

    const r_bt_oob = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = std.math.maxInt(u64) }, .{ .push = iv(6) }, .{ .set_bit_test = dom } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_bt_oob.status);
    try testing.expectEqual(@as(u32, 0), r_bt_oob.ok);
}

test "gpu_jit_a64: multi-lane cross-lane fields, jump tables, fast preds, bit/delta rules" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Multi-lane w256 with cross-lane field at offset 60 width 8 (lanes 0..1) and offset 124
    // width 10 (lanes 1..2), plus guard_mask O(1) PC-relative jump table over 4 values (0..3).
    const f_tag: ir.Field = .{ .offset = 0, .width = 4, .max_code = 3 };
    const f_x1: ir.Field = .{ .offset = 60, .width = 8, .max_code = 255, .int_base = -10 };
    const f_x2: ir.Field = .{ .offset = 124, .width = 10, .max_code = 100, .int_base = 0 };
    const rest_m: WordVal = .{
        @as(u64, 0xF) << 60, 0xF | (@as(u64, 0xF) << 60), 0x3F, 0, 0, 0, 0, 0,
    };
    const smask: WordVal = .{
        0xF | (@as(u64, 0xF) << 60),
        0xF | (@as(u64, 0xF) << 60),
        0x3F,
        0,
        0,
        0,
        0,
        0,
    };
    const act0 = [_]GpuOp{
        .{ .push = 1 },
        .{ .assign_field = f_tag },
        .{ .read_field = .{ .field = f_x1 } },
        .{ .push = 1 },
        .int_add,
        .{ .assign_field = f_x1 },
        .{ .read_field = .{ .field = f_x2 } },
        .{ .push = 2 },
        .int_add,
        .{ .assign_field = f_x2 },
        .emit_state,
    };
    const act1 = [_]GpuOp{
        .{ .push = 2 }, .{ .assign_field = f_tag }, .{ .unchanged = rest_m }, .emit_state,
    };
    const act2 = [_]GpuOp{
        .{ .push = 3 }, .{ .assign_field = f_tag }, .{ .unchanged = rest_m }, .emit_state,
    };
    const act3 = [_]GpuOp{
        .{ .push = 0 }, .{ .assign_field = f_tag }, .{ .unchanged = rest_m }, .emit_state,
    };
    const all_ops = act0 ++ act1 ++ act2 ++ act3;
    const gm: WordVal = .{ 0xF, 0, 0, 0, 0, 0, 0, 0 };
    const acts = [_]gpu_ir.GpuAction{
        .{
            .ops = .{ .start = 0, .len = act0.len },
            .action_id = 0,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .ops = .{ .start = act0.len, .len = act1.len },
            .action_id = 1,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .ops = .{ .start = act0.len + act1.len, .len = act2.len },
            .action_id = 2,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 2, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .ops = .{ .start = act0.len + act1.len + act2.len, .len = act3.len },
            .action_id = 3,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 3, 0, 0, 0, 0, 0, 0, 0 },
        },
    };
    // Fast predicates: program (implies + limit + relation + membership) + reject_table + patterns.
    const pred_ops = [_]gpu_ir.GpuPredOp{
        .{ .test_ = .{ .limit = .{ .field = f_x2, .cutoff = 10, .lower = true } } },
        .{ .test_ = .{ .membership = .{ .field = f_tag, .codes = 0b1111, .negate = false } } },
        .and_,
        .{ .test_ = .{ .relation = .{ .lhs = f_x1, .rhs = f_x2, .cmp = .le } } },
        .implies,
    };
    const reject_bits = [_]u64{0};
    const pat_masks = [_]WordVal{.{ 0xF, 0, 0, 0, 0, 0, 0, 0 }};
    const pat_vals = [_]WordVal{.{ 15, 0, 0, 0, 0, 0, 0, 0 }};
    const invs = [_]gpu_ir.GpuInvariant{
        .{
            .name = "Prog",
            .ops = .{},
            .fast = .{ .program = .{ .start = 0, .len = pred_ops.len } },
        },
        .{ .name = "RejTbl", .ops = .{}, .fast = .{ .reject_table = .{
            .offset = 0,
            .width = 4,
            .rejects = .{ .start = 0, .len = 1 },
        } } },
        .{
            .name = "RejPat",
            .ops = .{},
            .fast = .{ .reject_patterns = .{ .start = 0, .len = 1 } },
        },
    };
    // Constraint stops x2 <= 4 (only raw 0, 2, 4 allowed).
    const cons_fp: gpu_ir.GpuFastPred = .{
        .test_ = .{ .limit = .{ .field = f_x2, .cutoff = 5, .lower = true } },
    };
    const init_s = [_]WordVal{gpu_ir.word_zero};
    var prog = test_base_prog(.w256, 134, smask);
    prog.init_states = &init_s;
    prog.ops = &all_ops;
    prog.actions = &acts;
    prog.pred_ops = &pred_ops;
    prog.reject_bits = &reject_bits;
    prog.pattern_masks = &pat_masks;
    prog.pattern_values = &pat_vals;
    prog.invariants = &invs;
    prog.constraints_fast = cons_fp;

    const jit_res = try test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_res = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(@as(c_int, 0), jit_res.status);
    try testing.expectEqual(types.CheckStatus.ok, sim_res.status);
    try testing.expectEqual(sim_res.distinct, jit_res.distinct);
    try testing.expectEqual(sim_res.generated, jit_res.generated);
    try testing.expectEqual(sim_res.depth, jit_res.depth);

    // 2. Verify delta_rule + compact_guards + bit_rule parity vs gpu_sim.
    const f_a: ir.Field = .{ .offset = 0, .width = 4, .max_code = 5, .int_base = 0 };
    const f_b: ir.Field = .{ .offset = 4, .width = 4, .max_code = 5, .int_base = 0 };
    const cguards = [_]ir.CompactGuard{.{
        .kind = .limit_lt,
        .off_a = 0,
        .width_a = 4,
        .imm = 3,
    }};
    const rupdates = [_]gpu_ir.GpuRuleUpdate{.{ .field = .{
        .field = f_a,
        .yes = .{ .delta = .{ .source = f_a, .step = 1 } },
    } }};
    const drules = [_]gpu_ir.GpuDeltaRule{.{
        .rule = .{
            .guard_mask = gpu_ir.word_zero,
            .guard_val = gpu_ir.word_zero,
            .write_keep = .{ 0xFF, 0, 0, 0, 0, 0, 0, 0 },
            .write_set = gpu_ir.word_zero,
            .check_inv_mask = gpu_ir.all_invariants,
            .action_id = 0,
        },
        .compact_start = 0,
        .compact_len = 1,
        .update_start = 0,
        .update_len = 1,
    }};
    const brules = [_]gpu_ir.GpuBitRule{.{
        .guard_mask = .{ 0xF0, 0, 0, 0, 0, 0, 0, 0 },
        .guard_val = gpu_ir.word_zero,
        .write_keep = .{ 0x0F, 0, 0, 0, 0, 0, 0, 0 },
        .write_set = .{ 0x10, 0, 0, 0, 0, 0, 0, 0 },
        .check_inv_mask = gpu_ir.all_invariants,
        .action_id = 1,
    }};
    const inv_ab = [_]gpu_ir.GpuInvariant{.{
        .name = "Rel",
        .ops = .{},
        .fast = .{ .test_ = .{ .relation = .{ .lhs = f_b, .rhs = f_a, .cmp = .le } } },
    }};
    var prog_r = test_base_prog(.w64, 8, .{ 0xFF, 0, 0, 0, 0, 0, 0, 0 });
    prog_r.init_states = &init_s;
    prog_r.bit_rules = &brules;
    prog_r.delta_rules = &drules;
    prog_r.compact_guards = &cguards;
    prog_r.rule_updates = &rupdates;
    prog_r.invariants = &inv_ab;
    // Note: from (a=0, b=0), bit_rule sets b=1 while a=0 -> violates b <= a!
    const jit_r = try test_run_jit_bfs(gpa, &prog_r, false, null, null);
    const sim_r = try gpu_sim.run_sim(gpa, &prog_r, .{ .check_deadlock = false });
    try testing.expectEqual(emit.status_violation, jit_r.status);
    try testing.expectEqual(emit.viol_invariant, jit_r.viol_kind);
    try testing.expectEqual(types.CheckStatus.invariant, sim_r.status);
}

test "gpu_jit_a64: sequences, functions, except_update, lut, loops parity vs gpu_sim" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    // State layout (w128, 70 bits):
    // seq (capacity 3): len at bit 0 (width 2, max 3), elems at bit 2,6,10 (width 4, int_base 0)
    // fcn [1..3 -> 0..7]: first at bit 14 (width 3, int_base 0), count 3 -> bits 14..22
    // bitset var s at bit 64 (width 4) -> lane 1 bits 0..3
    const seq_lay: ir.Sequence = .{
        .len = .{ .offset = 0, .width = 2, .max_code = 3 },
        .first = .{ .offset = 2, .width = 4, .max_code = 7, .int_base = 0 },
        .capacity = 3,
    };
    const fcn_lay: ir.Function = .{
        .first = .{ .offset = 14, .width = 3, .max_code = 7, .int_base = 0 },
        .count = 3,
        .key_base = 1,
    };
    const f_set: ir.Field = .{ .offset = 64, .width = 4, .max_code = 15 };
    const smask: WordVal = .{ ir.mask64(23), 0xF, 0, 0, 0, 0, 0, 0 };
    const lut_vals = [_]u64{ 1, 2, 3 };

    // Action 0: emit loop over k \in 1..3 (loop_int mode=.emit, slot 0):
    //   skip if f[k] >= 2 (guard_bail_if_false inside emit loop!),
    //   copy seq (or append lut[k-1] if len < 2 else tail),
    //   except_update f[k] = @ + 1 (uses save_at/at + local slot 1),
    //   add k to bitset s (domain 1..4), emit_state.
    const full_act = [_]GpuOp{
        .{ .push = 1 }, // 0
        .{ .push = 3 }, // 1
        .{ .loop_int = .{ .mode = .emit, .slot = 0, .end = 35 } }, // 2 (loop_end at 34)
        .{ .load_local = 0 }, // 3
        .{ .fcn_index = .{ .layout = 0, .source = .current } }, // 4
        .dup, // 5
        .save_at, // 6
        .{ .push = 2 }, // 7
        .{ .int_cmp = .lt }, // 8
        .guard_bail_if_false, // 9
        .{ .load_local = 0 }, // 10
        .{ .push = 1 }, // 11
        .int_sub, // 12
        .{ .lut_lookup = .{ .start = 0, .len = 3 } }, // 13
        .{ .store_local = 1 }, // 14
        .{ .seq_len = .{ .layout = 0, .source = .current } }, // 15
        .{ .push = 2 }, // 16
        .{ .int_cmp = .lt }, // 17
        .{ .jump_if_false = 22 }, // 18
        .{ .load_local = 1 }, // 19
        .{ .seq_append = .{ .from = .{ .layout = 0 }, .to = 0 } }, // 20
        .{ .jump = 23 }, // 21
        .{ .seq_tail = .{ .from = .{ .layout = 0 }, .to = 0 } }, // 22
        .{ .unchanged = .{ ir.mask64(9) << 14, 0, 0, 0, 0, 0, 0, 0 } }, // 23
        .{ .load_local = 0 }, // 24
        .at, // 25
        .{ .push = 1 }, // 26
        .int_add, // 27
        .{ .except_update = 0 }, // 28
        .{ .read_field = .{ .field = f_set } }, // 29
        .{ .load_local = 0 }, // 30
        .{ .set_add_int = .{ .lo = 1, .hi = 4 } }, // 31
        .{ .assign_field = f_set }, // 32
        .emit_state, // 33
        .loop_end, // 34
    };

    // Invariant 0: \A k \in {1,2,3} (loop_idx mode=.all) : f[k] <= 2
    const inv0 = [_]GpuOp{
        .{ .loop_idx = .{
            .loop = .{ .mode = .all, .slot = 0, .end = 6 },
            .values = .{ .start = 0, .len = 3 },
        } }, // 0
        .{ .load_local = 0 }, // 1
        .{ .fcn_index = .{ .layout = 0, .source = .current } }, // 2
        .{ .push = 2 }, // 3
        .{ .int_cmp = .le }, // 4
        .loop_end, // 5
    };

    // Invariant 1: (s = {}) \/ (\E x \in s (loop_set_bit mode=.any) : x >= 1) /\
    //              (Len(seq) = 0 \/ Head(seq) = seq[1])
    const inv1_clean = [_]GpuOp{
        .{ .read_field = .{ .field = f_set } }, // 0
        .{ .push = 0 }, // 1
        .eq, // 2
        .{ .jump_if_true = 11 }, // 3
        .{ .read_field = .{ .field = f_set } }, // 4
        .{ .loop_set_bit = .{ .loop = .{ .mode = .any, .slot = 0, .end = 10 }, .base = 1 } }, // 5
        .{ .load_local = 0 }, // 6
        .{ .push = 1 }, // 7
        .{ .int_cmp = .ge }, // 8
        .loop_end, // 9
        .{ .jump_if_false = 22 }, // 10 -> push 0
        .{ .seq_len = .{ .layout = 0, .source = .current } }, // 11
        .{ .push = 0 }, // 12
        .eq, // 13
        .{ .jump_if_true = 20 }, // 14 -> push 1
        .{ .seq_head = .{ .layout = 0, .source = .current } }, // 15
        .{ .push = 1 }, // 16
        .{ .seq_index = .{ .layout = 0, .source = .current } }, // 17
        .eq, // 18
        .{ .jump = 23 }, // 19 -> end
        .{ .push = 1 }, // 20
        .{ .jump = 23 }, // 21 -> end
        .{ .push = 0 }, // 22
    };

    const all_ops = full_act ++ inv0 ++ inv1_clean;
    const seqs = [_]ir.Sequence{seq_lay};
    const fcns = [_]ir.Function{fcn_lay};
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = full_act.len },
        .action_id = 0,
    }};
    const invs = [_]gpu_ir.GpuInvariant{
        .{ .name = "All", .ops = .{ .start = full_act.len, .len = inv0.len } },
        .{ .name = "AnySeq", .ops = .{ .start = full_act.len + inv0.len, .len = inv1_clean.len } },
    };
    const init_s = [_]WordVal{gpu_ir.word_zero};
    var prog = test_base_prog(.w128, 70, smask);
    prog.init_states = &init_s;
    prog.ops = &all_ops;
    prog.values = &lut_vals;
    prog.sequences = &seqs;
    prog.functions = &fcns;
    prog.actions = &acts;
    prog.invariants = &invs;

    const jit_res = try test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_res = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(@as(c_int, 0), jit_res.status);
    try testing.expectEqual(types.CheckStatus.ok, sim_res.status);
    try testing.expectEqual(sim_res.distinct, jit_res.distinct);
    try testing.expectEqual(sim_res.generated, jit_res.generated);
    try testing.expectEqual(sim_res.depth, jit_res.depth);
    try testing.expect(jit_res.distinct > 10);
}

test "gpu_jit_a64: host_eval C-ABI callbacks, null-host bail, and decline reasons" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    const MockHost = struct {
        var calls: u32 = 0;
        fn eval_c(
            hctx: ?*anyopaque,
            wid: u32,
            rid: u32,
            cur: [*]const u64,
            os: ?[*]u64,
            oa: ?[*]u64,
            out_val: ?*u64,
        ) callconv(.c) c_int {
            assert(wid == 0);
            const tag: *u32 = @ptrCast(@alignCast(hctx orelse return 1));
            assert(tag.* == 0xCAFE);
            calls += 1;
            if (rid == 0) {
                const dst = out_val orelse return 1;
                dst.* = (cur[0] & 0xF) + 1;
                return 0;
            }
            if (rid == 1) {
                const s = os orelse return 1;
                const a = oa orelse return 1;
                s[0] = (cur[0] + 1) & 0x3;
                a[0] = 0x3;
                return 0;
            }
            return 1;
        }
    };

    const f_x: ir.Field = .{ .offset = 0, .width = 2, .max_code = 3 };
    const hregs = [_]gpu_ir.HostRegion{
        .{
            .node = 0,
            .base_env = 0,
            .bindings = &.{},
            .kind = .eval_scalar,
            .read_vars_mask = 1,
            .read_word_mask = .{ 3, 0, 0, 0, 0, 0, 0, 0 },
            .memo_group = 0,
        },
        .{
            .node = 0,
            .base_env = 0,
            .bindings = &.{},
            .kind = .write_place,
            .read_vars_mask = 1,
            .read_word_mask = .{ 3, 0, 0, 0, 0, 0, 0, 0 },
            .memo_group = 1,
        },
    };
    const ops = [_]GpuOp{
        .{ .host_eval_scalar = 0 },
        .{ .push = 4 },
        .{ .int_cmp = .le },
        .guard_bail_if_false,
        .{ .host_write_place = 1 },
        .emit_state,
    };
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = ops.len },
        .action_id = 0,
    }};
    const init_s = [_]WordVal{gpu_ir.word_zero};
    var prog = test_base_prog(.w64, 2, .{ 3, 0, 0, 0, 0, 0, 0, 0 });
    prog.init_states = &init_s;
    prog.ops = &ops;
    prog.actions = &acts;
    prog.host_regions = &hregs;
    _ = f_x;

    // With host callback: explores 0 -> 1 -> 2 -> 3 -> 0 (4 distinct states).
    var tag: u32 = 0xCAFE;
    MockHost.calls = 0;
    const ok_res = try test_run_jit_bfs(gpa, &prog, false, &tag, MockHost.eval_c);
    try testing.expectEqual(@as(c_int, 0), ok_res.status);
    try testing.expectEqual(@as(u64, 4), ok_res.distinct);
    try testing.expectEqual(@as(u32, 8), MockHost.calls);

    // Without host callback (null): must bail cleanly with status_bail.
    const bail_res = try test_run_jit_bfs(gpa, &prog, false, null, null);
    try testing.expectEqual(emit.status_bail, bail_res.status);

    // Decline reasons: empty actions, VIEW, pop_grid, pop_count.
    var empty_p = test_base_prog(.w64, 4, .{ 0xF, 0, 0, 0, 0, 0, 0, 0 });
    try testing.expect(program_decline_reason(&empty_p) != null);
    var view_p = prog;
    view_p.view = .{ .mask = .{ 3, 0, 0, 0, 0, 0, 0, 0 } };
    try testing.expect(program_decline_reason(&view_p) != null);
    const bad_ops = [_]GpuOp{.{ .pop_count = .{ 3, 0, 0, 0, 0, 0, 0, 0 } }};
    const bad_acts = [_]gpu_ir.GpuAction{.{ .ops = .{ .start = 0, .len = 1 }, .action_id = 0 }};
    var pop_p = test_base_prog(.w64, 4, .{ 0xF, 0, 0, 0, 0, 0, 0, 0 });
    pop_p.ops = &bad_ops;
    pop_p.actions = &bad_acts;
    try testing.expect(program_decline_reason(&pop_p) != null);
}

test "gpu_jit_a64: end-to-end aot.try_run_jit parity vs gpu_sim (multi-action, host, violations)" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const Case = struct {
        tla: []const u8,
        cfg: []const u8,
        expect_jit_ok: bool,
        expect_sim_status: types.CheckStatus,
        has_host: bool = false,
    };
    const cases = [_]Case{
        // 1. Multi-action functions + sets + \E witness (bounded TypeOK for gpu_ir lowering).
        .{
            .tla =
            \\---- MODULE A64Witness ----
            \\EXTENDS Integers, FiniteSets
            \\VARIABLES f, s
            \\TypeOK == f \in [1..2 -> 0..2] /\ s \in SUBSET (0..2)
            \\Init == f = [k \in {1, 2} |-> 0] /\ s = {}
            \\Next ==
            \\  \/ /\ \E x \in {1, 2, 3} : x > f[1]
            \\     /\ f' = [f EXCEPT ![1] = IF f[1] < 2 THEN f[1] + 1 ELSE 0]
            \\     /\ s' = s \cup {f[1]}
            \\  \/ /\ f' = [f EXCEPT ![2] = IF f[2] < 2 THEN f[2] + 1 ELSE 0]
            \\     /\ UNCHANGED s
            \\Inv == TypeOK /\ Cardinality(s) <= 3
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            .expect_jit_ok = true,
            .expect_sim_status = .ok,
        },
        // 2. StateConstraint filtering + implied action.
        .{
            .tla =
            \\---- MODULE A64ConsImpl ----
            \\EXTENDS Integers
            \\VARIABLES f
            \\TypeOK == f \in [1..2 -> 0..4]
            \\Init == f = [k \in {1, 2} |-> 0]
            \\Next == \E k \in {1, 2} : f[k] < 4 /\ f' = [f EXCEPT ![k] = f[k] + 1]
            \\Cons == f[1] <= 3 /\ f[2] <= 3
            \\Inv == TypeOK /\ f[1] + f[2] <= 7
            \\Mono == [][f'[1] >= f[1] /\ f'[2] >= f[2]]_f
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nPROPERTY Mono\n" ++
                "CHECK_DEADLOCK FALSE\n",
            .expect_jit_ok = true,
            .expect_sim_status = .ok,
        },
        // 3. Mixed-mode RECURSIVE host region.
        .{
            .tla =
            \\---- MODULE A64HostRec ----
            \\EXTENDS Integers, Sequences
            \\VARIABLES x, log
            \\RECURSIVE SumTo(_)
            \\SumTo(n) == IF n <= 0 THEN 0 ELSE n + SumTo(n - 1)
            \\TypeOK == x \in 0..4 /\ log \in Seq(0..10) /\ Len(log) <= 1
            \\Init == x = 0 /\ log = <<>>
            \\Next ==
            \\  /\ x < 4
            \\  /\ x' = x + 1
            \\  /\ log' = IF x > 1 THEN <<SumTo(x)>> ELSE log
            \\Inv == TypeOK /\ (Len(log) = 1 => log[1] <= 6)
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            .expect_jit_ok = true,
            .expect_sim_status = .ok,
            .has_host = true,
        },
        // 4. Invariant violation -> declines cleanly for default trace rendering.
        .{
            .tla =
            \\---- MODULE A64InvFail ----
            \\EXTENDS Integers
            \\VARIABLES f
            \\TypeOK == f \in [1..2 -> 0..3]
            \\Init == f = [k \in {1, 2} |-> 0]
            \\Next == f' = [f EXCEPT ![1] = (f[1] + 1) % 4]
            \\Bad == TypeOK /\ f[1] < 3
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Bad\n",
            .expect_jit_ok = false,
            .expect_sim_status = .invariant,
        },
        // 5. Deadlock -> declines cleanly for default trace rendering.
        .{
            .tla =
            \\---- MODULE A64Deadlock ----
            \\EXTENDS Integers
            \\VARIABLES f
            \\TypeOK == f \in [1..2 -> 0..2]
            \\Init == f = [k \in {1, 2} |-> 0]
            \\Next == f[1] < 2 /\ f' = [f EXCEPT ![1] = f[1] + 1]
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
            .expect_jit_ok = false,
            .expect_sim_status = .deadlock,
        },
    };

    for (cases) |tc| {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, io, tc.tla, tc.cfg);
        defer loaded.deinit(gpa);
        const opts: types.CheckOptions = .{ .workers = 2 };
        const out = try aot.try_run_jit(gpa, &loaded.env, opts);
        if (tc.expect_jit_ok) {
            if (out == .declined) {
                std.debug.print("unexpected aarch64 JIT decline: {s}\n", .{out.declined});
                return error.TestUnexpectedResult;
            }
            var got = out.checked;
            defer got.deinit(gpa);
            try testing.expectEqual(types.CheckStatus.ok, got.status);
            if (!tc.has_host) {
                try testing.expectEqual(types.SubTier.jit_pure, got.perf.subtier);
                var diag: gpu_ir.LowerDiag = .{};
                var prog = try gpu_ir.lower_env(gpa, &loaded.env, opts, &diag);
                defer prog.deinit(gpa);
                const sim = try gpu_sim.run_sim(gpa, &prog, .{
                    .check_deadlock = prog.check_deadlock,
                });
                try testing.expectEqual(tc.expect_sim_status, sim.status);
                try testing.expectEqual(sim.distinct, got.distinct);
                try testing.expectEqual(sim.generated, got.generated);
                try testing.expectEqual(sim.depth, got.depth);
            } else {
                try testing.expectEqual(types.SubTier.jit_host_rt, got.perf.subtier);
                try testing.expectEqual(@as(u64, 5), got.distinct);
            }
        } else {
            try testing.expect(out == .declined);
            var diag: gpu_ir.LowerDiag = .{};
            var prog = try gpu_ir.lower_env(gpa, &loaded.env, opts, &diag);
            defer prog.deinit(gpa);
            const sim = try gpu_sim.run_sim(gpa, &prog, .{
                .check_deadlock = prog.check_deadlock,
            });
            try testing.expectEqual(tc.expect_sim_status, sim.status);
        }
    }
}

test "gpu_jit_a64: seq_copy, dynamic ops, emit_mult, nested loops, implied viol, jtab codegen" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Codegen verification (runs on all hosts): NEON popcnt, PC-rel jump table vs bsearch.
    const ops_pop = [_]GpuOp{ .{ .push = 10 }, .{ .push = 20 }, .int_add, .set_card };
    var p_enc = test_base_prog(.w64, 8, .{ 0xFF, 0, 0, 0, 0, 0, 0, 0 });
    p_enc.ops = &ops_pop;
    var c: Compiler = .{ .gpa = gpa, .prog = &p_enc, .lanes = 1, .a = Asm.init(gpa) };
    defer c.deinit();
    const pop_off = try c.compile_pred(.{ .start = 0, .len = ops_pop.len });
    const pop_words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.a.buf.items[pop_off..]));
    try testing.expect(std.mem.indexOfScalar(u32, pop_words, 0x0E205800) != null); // cnt v0.8b
    try testing.expect(std.mem.indexOfScalar(u32, pop_words, 0x0E31B800) != null); // addv b0

    const dummy_off = c.a.pos();
    try c.a.ret();
    const act_offs = [_]u32{ dummy_off, dummy_off, dummy_off, dummy_off, dummy_off };
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(gpa);
    const dense = [_]ValCase{
        .{ .val = 2, .lo = 0, .hi = 1 },
        .{ .val = 3, .lo = 1, .hi = 2 },
        .{ .val = 4, .lo = 2, .hi = 3 },
        .{ .val = 5, .lo = 3, .hi = 4 },
    };
    const jt_start = c.a.pos();
    try c.emit_val_dispatch(&act_offs, &dense, &fails);
    const jt_words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.a.buf.items[jt_start..]));
    try testing.expect(std.mem.indexOfScalar(u32, jt_words, 0xD61F0040) != null); // br x2

    const sparse = [_]ValCase{
        .{ .val = 1, .lo = 0, .hi = 1 },
        .{ .val = 1000, .lo = 1, .hi = 2 },
        .{ .val = 2000, .lo = 2, .hi = 3 },
        .{ .val = 3000, .lo = 3, .hi = 4 },
        .{ .val = 4000, .lo = 4, .hi = 5 },
    };
    const bs_start = c.a.pos();
    try c.emit_val_dispatch(&act_offs, &sparse, &fails);
    const bs_words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.a.buf.items[bs_start..]));
    try testing.expect(std.mem.indexOfScalar(u32, bs_words, 0xD61F0040) == null);

    if (comptime !supported) return;

    // 2. Execute nested loops (outer .all slot 0, inner .any slot 1, local 2 shadowing/restore),
    // test_mask_any/all/none, read_next_bit, dynamic seq_index.
    const nested_ops = [_]GpuOp{
        .{ .push = 99 }, // 0
        .{ .store_local = 2 }, // 1: outer local 2 = 99
        .{ .push = 1 }, // 2
        .{ .push = 3 }, // 3
        .{ .loop_int = .{ .mode = .all, .slot = 0, .end = 17 } }, // 4: x \in 1..3
        .{ .load_local = 0 }, // 5
        .{ .store_local = 2 }, // 6: shadow local 2 inside outer loop
        .{ .push = 1 }, // 7
        .{ .push = 3 }, // 8
        .{ .loop_int = .{ .mode = .any, .slot = 1, .end = 16 } }, // 9: y \in 1..3
        .{ .load_local = 2 }, // 10
        .{ .load_local = 1 }, // 11
        .int_add, // 12
        .{ .push = 4 }, // 13: x + y == 4
        .eq, // 14
        .loop_end, // 15
        .loop_end, // 16
        .{ .jump_if_false = 22 }, // 17
        .{ .load_local = 2 }, // 18: outer local 2 MUST be restored to 99!
        .{ .push = 99 }, // 19
        .eq, // 20
        .{ .jump = 23 }, // 21
        .{ .push = 0 }, // 22
    };
    const r_nest = try test_run_pred_ops(gpa, &nested_ops, &.{}, gpu_ir.word_zero, null);
    try testing.expectEqual(@as(c_int, 0), r_nest.status);
    try testing.expectEqual(@as(u32, 1), r_nest.ok);

    // 3. seq_copy, patch_field, or_bit/clear_bit/patch_bit_set/clear/dyn, write_zero_mask,
    // copy_unchanged, mark_assigned, emit_state_mult (0 and 3), and implied action violation!
    const seq_l: ir.Sequence = .{
        .len = .{ .offset = 0, .width = 2, .max_code = 2 },
        .first = .{ .offset = 2, .width = 3, .max_code = 7, .int_base = 0 },
        .capacity = 2,
    };
    // Bits: 0..7 = seq, 8 = flagA, 9 = flagB, 10..11 = tag.
    const act_ops = [_]GpuOp{
        .{ .seq_copy = .{ .from = .{ .layout = 0 }, .to = 0 } },
        .{ .write_zero_mask = .{ 0xF00, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .patch_bit_set = 8 },
        .{ .patch_bit_clear = 8 },
        .{ .push = 9 },
        .patch_bit_set_dyn,
        .{ .push = 2 },
        .{ .patch_field = .{ .offset = 10, .width = 2, .max_code = 3 } },
        .{ .mark_assigned = 0 },
        .{ .read_next_bit = 9 },
        .guard_bail_if_false,
        .{ .push = 0 },
        .emit_state_mult, // mult == 0 -> must not emit
        .{ .push = 3 },
        .emit_state_mult, // mult == 3 -> emits with generated += 3
    };
    // Implied action requiring next bit 9 == 0 -> violated when bit 9 becomes 1!
    const impl_ops = [_]GpuOp{ .{ .read_next_bit = 9 }, .bool_not };
    const all_ops = act_ops ++ impl_ops;
    const seqs = [_]ir.Sequence{seq_l};
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = act_ops.len },
        .action_id = 0,
    }};
    const impls = [_]ir.Range{.{ .start = act_ops.len, .len = impl_ops.len }};
    const init_s = [_]WordVal{.{ 0x1, 0, 0, 0, 0, 0, 0, 0 }}; // seq = <<0>>
    var prog = test_base_prog(.w64, 12, .{ 0xFFF, 0, 0, 0, 0, 0, 0, 0 });
    prog.required_assignments = 1;
    prog.init_states = &init_s;
    prog.ops = &all_ops;
    prog.sequences = &seqs;
    prog.actions = &acts;
    prog.implied_actions = &impls;

    const jit_r = try test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_r = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(emit.status_violation, jit_r.status);
    try testing.expectEqual(emit.viol_implied, jit_r.viol_kind);
    try testing.expectEqual(types.CheckStatus.action_property, sim_r.status);
    try testing.expectEqual(sim_r.generated, jit_r.generated);
}

test "gpu_jit_a64: native sym_fn matches canonicalize_lanes across composite fields and seqs" {
    if (comptime !supported) return;
    const testing = std.testing;
    const gpa = testing.allocator;

    // 4-lane (w256) program with total_bits = 140 (active_lanes = 3, lane 3 must be zeroed):
    //   [0..1]: 2-bit enum (domain 0..2, swaps 1 <-> 2; raw=3 must bail)
    //   [2..4]: 3-bit subset (swaps bit 2 <-> bit 4, bit 3 fixed)
    //   [5..7]: 3-bit invariant counter
    //   [8..15]: seq (2-bit len cap 2, stride 2, 2-bit enum elem swaps 1 <-> 2)
    //   [62..65]: 4-bit field crossing lane 0 -> lane 1, copied to [68..71] and vice versa
    //   [128..131]: 4-bit full-width enum on lane 2
    const maps_arr = [_]u16{
        0, 2, 1, // table_start=0: domain 3 enum swap 1<->2
        4, 3, 2, // map_start=3: 3-bit subset swap 2<->4
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, // table_start=6: 4-bit full enum
    };
    const seq_body = [_]jrt.SymInstr{.{ .map_enum = .{
        .src_off = 10,
        .dst_off = 10,
        .width = 2,
        .table_start = 0,
        .domain_len = 3,
    } }};
    const instrs = [_]jrt.SymInstr{
        .{ .map_enum = .{
            .src_off = 0,
            .dst_off = 0,
            .width = 2,
            .table_start = 0,
            .domain_len = 3,
        } },
        .{ .map_subset = .{ .src_off = 2, .len = 3, .map_start = 3 } },
        .{ .map_seq = .{
            .src_len_off = 8,
            .dst_len_off = 8,
            .len_width = 2,
            .capacity = 2,
            .stride = 2,
            .body_start = 0,
            .body_len = 1,
        } },
        .{ .copy_field = .{ .src_off = 62, .dst_off = 68, .width = 4 } },
        .{ .copy_field = .{ .src_off = 68, .dst_off = 62, .width = 4 } },
        .{ .map_enum = .{
            .src_off = 128,
            .dst_off = 128,
            .width = 4,
            .table_start = 6,
            .domain_len = 16,
        } },
    };
    var sym: jrt.JitSym = .{
        .perm_count = 1,
        .perm_inv = @splat(@splat(0)),
        .perm_ranges = @splat(.{}),
        .instrs = &instrs,
        .seq_body = &seq_body,
        .maps = &maps_arr,
    };
    sym.perm_inv[0][0] = 0b111 << 5;
    sym.perm_ranges[0] = .{ .start = 0, .len = instrs.len };

    const prog = test_base_prog(.w256, 140, .{ std.math.maxInt(u64), 0xFFF, 0xFFF, 0, 0, 0, 0, 0 });
    var c: Compiler = .{ .gpa = gpa, .prog = &prog, .lanes = 4, .a = Asm.init(gpa) };
    defer c.deinit();
    const off = (try c.compile_sym_canon(&sym)) orelse return error.TestUnexpectedResult;
    const mem = alloc_exec_mem(c.a.buf.items) orelse return error.TestUnexpectedResult;
    defer free_exec_mem(mem.ptr, mem.len);
    const sf: jrt.SymCanonFn = @ptrFromInt(@intFromPtr(mem.ptr) + off);

    const cases = [_][4]u64{
        .{
            2 | (@as(u64, 0b100) << 2) | (@as(u64, 5) << 5) |
                (@as(u64, 2) << 8) | (@as(u64, 2) << 10) | (@as(u64, 1) << 12) |
                (@as(u64, 0b11) << 62),
            0b10 | (@as(u64, 0b0101) << 4),
            13,
            0,
        },
        .{
            1 | (@as(u64, 0b001) << 2) | (@as(u64, 3) << 5) | (@as(u64, 0) << 8),
            @as(u64, 0b1010) << 4,
            0,
            0,
        },
        .{
            0 | (@as(u64, 0b010) << 2) | (@as(u64, 1) << 8) | (@as(u64, 2) << 10),
            0b01 | (@as(u64, 0b1111) << 4),
            8,
            0,
        },
    };
    for (cases) |st| {
        var ref: [4]u64 = .{ 9, 9, 9, 9 };
        var got: [4]u64 = .{ 9, 9, 9, 9 };
        const ref_ok = jrt.canonicalize_lanes(4, &sym, &st, &ref);
        const got_ok = sf(&st, &got, sym.maps.ptr) != 0;
        try testing.expectEqual(ref_ok, got_ok);
        try testing.expectEqual(ref, got);
    }

    // Out-of-domain enum (raw=3) and seq len (3 > cap=2) must bail (return 0).
    const bad_enum = [4]u64{ 3, 0, 0, 0 };
    var out_bad: [4]u64 = undefined;
    try testing.expectEqual(@as(u32, 0), sf(&bad_enum, &out_bad, sym.maps.ptr));
    const bad_len = [4]u64{ @as(u64, 3) << 8, 0, 0, 0 };
    try testing.expectEqual(@as(u32, 0), sf(&bad_len, &out_bad, sym.maps.ptr));
}
