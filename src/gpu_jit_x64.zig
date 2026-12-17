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
const common = @import("gpu_jit_common.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = x64.Asm;
const Reg = x64.Reg;
const ExecCtx = jrt.ExecCtx;
const FinalOffs = common.FinalOffs;
const FieldEqGuard = common.FieldEqGuard;
const ValCase = common.ValCase;
const LeadingGuard = common.LeadingGuard;
const PredFlags = common.PredFlags;
const StackEff = common.StackEff;
const max_jtab_span = common.max_jtab_span;

pub const supported: bool = jrt.supported;
pub const Error = common.Error;

const max_stack = common.max_stack;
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
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    if (prog.actions.len == 0 and prog.bit_rules.len == 0 and prog.delta_rules.len == 0) {
        return "x86_64 JIT: no lowered actions";
    }
    if (prog.view != null) return "x86_64 JIT: VIEW not supported";
    if (prog.symmetry) |sym| {
        if (!jrt.JitSym.gpu_sym_supported(sym)) {
            return "x86_64 JIT: SYMMETRY group exceeds |G| <= 24 limit";
        }
    }
    if (prog.except_invs.len > 0) return "x86_64 JIT: except-invariants not supported";
    for (prog.actions) |act| {
        if (act.pop_grid != null) return "x86_64 JIT: pop_grid actions not supported";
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

    return common.link_prog(gpa, prog, lanes, ptr[0..map_len], sym_plan, offs);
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
    has_popcnt: bool = false,
    cons_mask: ?WordVal = null,
    a: Asm,

    pub fn init(gpa: Allocator, prog: *const GpuProgram, lanes: u8) Compiler {
        assert(lanes >= 1 and lanes <= 8);
        assert(prog.vars.len > 0);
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

    fn cache_reg(idx: usize) Reg {
        assert(idx <= 1);
        assert(@backingInt(Reg.r10) == 10);
        return if (idx == 0) .r10 else .r11;
    }

    fn flush_cache(self: *Compiler, t: *TapeCtx, live_h: u32) Error!void {
        assert(live_h <= max_stack);
        common.discard_above(t, live_h);
        for (0..2) |k| {
            const s = t.cache_slot[k];
            if (s >= 0) {
                try self.a.mov_mr64(.rsp, slot_disp(@intCast(s)), cache_reg(k));
                t.cache_slot[k] = -1;
            }
        }
        assert(t.cache_slot[0] == -1 and t.cache_slot[1] == -1);
    }

    fn alloc_cache_slot(self: *Compiler, t: *TapeCtx, h: u32) Error!Reg {
        assert(h < max_stack);
        common.discard_above(t, h + 1);
        const hi: i32 = @intCast(h);
        if (t.cache_slot[0] == hi) return .r10;
        if (t.cache_slot[1] == hi) return .r11;
        if (t.cache_slot[0] < 0) {
            t.cache_slot[0] = hi;
            return .r10;
        }
        if (t.cache_slot[1] < 0) {
            t.cache_slot[1] = hi;
            return .r11;
        }
        const ev: usize = if (t.cache_slot[0] < t.cache_slot[1]) 0 else 1;
        const reg = cache_reg(ev);
        try self.a.mov_mr64(.rsp, slot_disp(@intCast(t.cache_slot[ev])), reg);
        t.cache_slot[ev] = hi;
        assert(t.cache_slot[0] != t.cache_slot[1]);
        return reg;
    }

    fn load_slot(self: *Compiler, t: *const TapeCtx, dst: Reg, h: u32) Error!void {
        assert(h < max_stack);
        assert(dst != .r10 and dst != .r11);
        const hi: i32 = @intCast(h);
        if (t.cache_slot[0] == hi) {
            try self.a.mov_rr64(dst, .r10);
        } else if (t.cache_slot[1] == hi) {
            try self.a.mov_rr64(dst, .r11);
        } else {
            try self.a.mov_rm64(dst, .rsp, slot_disp(h));
        }
    }

    fn store_slot(self: *Compiler, t: *TapeCtx, h: u32, src: Reg) Error!void {
        assert(h < max_stack);
        assert(src != .r10 and src != .r11);
        const dst = try self.alloc_cache_slot(t, h);
        try self.a.mov_rr64(dst, src);
    }

    fn store_imm_slot(self: *Compiler, t: *TapeCtx, h: u32, v: u64) Error!void {
        assert(h < max_stack);
        const dst = try self.alloc_cache_slot(t, h);
        if (v == 0) {
            try self.a.alu_rr32(.xor_op, dst, dst);
        } else {
            try self.a.mov_ri64(dst, v);
        }
        assert(self.a.pos() > 0);
    }

    /// Emits `lea dst, [rip + disp32]` and returns the patch position for `patch_rel32`.
    fn emit_lea_rip(self: *Compiler, dst: Reg) Error!u32 {
        assert(@backingInt(dst) <= 15);
        const before = self.a.pos();
        const rex: u8 = 0x48 | (@as(u8, dst.hi()) << 2);
        const modrm: u8 = (@as(u8, dst.lo()) << 3) | 5;
        try self.a.buf.appendSlice(self.a.gpa, &.{ rex, 0x8D, modrm, 0, 0, 0, 0 });
        assert(self.a.pos() == before + 7);
        return before + 3;
    }

    /// Emits native 64-bit `popcnt dst, src` (`F3 REX.W 0F B8 /r`).
    fn emit_popcnt64(self: *Compiler, dst: Reg, src: Reg) Error!void {
        assert(@backingInt(dst) <= 15 and @backingInt(src) <= 15);
        const before = self.a.pos();
        const rex: u8 = 0x48 | (@as(u8, dst.hi()) << 2) | @as(u8, src.hi());
        const modrm: u8 = 0xC0 | (@as(u8, dst.lo()) << 3) | @as(u8, src.lo());
        try self.a.buf.appendSlice(self.a.gpa, &.{ 0xF3, rex, 0x0F, 0xB8, modrm });
        assert(self.a.pos() == before + 5);
    }

    /// Branchless baseline-x86_64 SWAR 64-bit popcount on `rax` (clobbers `rcx`, `rdx`).
    fn emit_popcnt64_swar(self: *Compiler) Error!void {
        const before = self.a.pos();
        assert(before <= std.math.maxInt(u32) - 128);
        try self.a.mov_rr64(.rcx, .rax);
        try self.a.shift_ri64(.shr, .rcx, 1);
        try self.a.mov_ri64(.rdx, 0x5555_5555_5555_5555);
        try self.a.alu_rr64(.and_op, .rcx, .rdx);
        try self.a.alu_rr64(.sub, .rax, .rcx);
        try self.a.mov_ri64(.rdx, 0x3333_3333_3333_3333);
        try self.a.mov_rr64(.rcx, .rax);
        try self.a.shift_ri64(.shr, .rcx, 2);
        try self.a.alu_rr64(.and_op, .rax, .rdx);
        try self.a.alu_rr64(.and_op, .rcx, .rdx);
        try self.a.alu_rr64(.add, .rax, .rcx);
        try self.a.mov_rr64(.rcx, .rax);
        try self.a.shift_ri64(.shr, .rcx, 4);
        try self.a.alu_rr64(.add, .rax, .rcx);
        try self.a.mov_ri64(.rdx, 0x0f0f_0f0f_0f0f_0f0f);
        try self.a.alu_rr64(.and_op, .rax, .rdx);
        try self.a.mov_ri64(.rdx, 0x0101_0101_0101_0101);
        try self.a.imul_rr64(.rax, .rdx);
        try self.a.shift_ri64(.shr, .rax, 56);
        assert(self.a.pos() > before);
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
        try self.a.push_r(.rbx);
        try self.a.push_r(.r12);
        try self.a.push_r(.r13);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.a.mov_rm64(.r12, .rbx, off_cur);
        var fail_patches: std.ArrayList(u32) = .empty;
        defer fail_patches.deinit(self.gpa);
        var bail_patches: std.ArrayList(u32) = .empty;
        defer bail_patches.deinit(self.gpa);
        if (bit_off) |off| try self.emit_expand_call(off, &fail_patches);
        for (self.prog.delta_rules, delta_offs) |dr, off| {
            var skips: std.ArrayList(u32) = .empty;
            defer skips.deinit(self.gpa);
            try self.emit_mtest_fail(.r12, dr.rule.guard_mask, dr.rule.guard_val, &skips);
            try self.emit_expand_call(off, &fail_patches);
            const np = self.a.pos();
            for (skips.items) |p| self.a.patch_rel32(p, np);
        }
        try self.emit_expand_actions(act_offs, act_guards, &fail_patches, &bail_patches);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        if (bail_patches.items.len > 0) {
            const j_ok = try self.a.jmp_rel32();
            const bpos = self.a.pos();
            for (bail_patches.items) |p| self.a.patch_rel32(p, bpos);
            try self.a.mov_ri32(.rax, emit.status_bail);
            self.a.patch_rel32(j_ok, self.a.pos());
        }
        const done_pos = self.a.pos();
        for (fail_patches.items) |p| self.a.patch_rel32(p, done_pos);
        try self.a.pop_r(.r13);
        try self.a.pop_r(.r12);
        try self.a.pop_r(.rbx);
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
                    try self.a.mov_rm64(.rax, .r12, ln);
                    if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
                    try self.a.test_ri32(.rax, 1);
                    const j_skip = try self.a.jcc_rel32(if (bt.want == 1) .e else .ne);
                    var j_skip2: ?u32 = null;
                    if (bt.then_fe) |fe| {
                        try self.emit_gf(.r12, fe.off, fe.width, .rax, .rcx);
                        if (fe.max_code < ir.mask64(fe.width)) {
                            try self.emit_cmp_u64_imm(.rax, fe.max_code);
                            try bails.append(self.gpa, try self.a.jcc_rel32(.a));
                        }
                        try self.emit_cmp_u64_imm(.rax, fe.imm);
                        j_skip2 = try self.a.jcc_rel32(.ne);
                    }
                    try self.emit_expand_call(act_offs[i], fails);
                    const end_bt = self.a.pos();
                    self.a.patch_rel32(j_skip, end_bt);
                    if (j_skip2) |j2| self.a.patch_rel32(j2, end_bt);
                    i += 1;
                },
                .field_eq => |fe| {
                    i = try self.emit_field_eq_run(act_offs, act_guards, i, fe, fails, bails);
                },
            }
        }
        assert(i == act_offs.len);
    }

    /// Emits a consecutive run of actions guarded by the same `(off, width, max_code)` field:
    /// extracts once into `r13`, then dispatches by jump table, binary search, or early-exit chain.
    fn emit_field_eq_run(
        self: *Compiler,
        act_offs: []const u32,
        act_guards: []const LeadingGuard,
        start_i: usize,
        first: @FieldType(LeadingGuard, "field_eq"),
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
        try self.emit_gf(.r12, first.off, first.width, .r13, .rcx);
        if (first.max_code < ir.mask64(first.width)) {
            try self.emit_cmp_u64_imm(.r13, first.max_code);
            try bails.append(self.gpa, try self.a.jcc_rel32(.a));
        }
        try self.emit_val_dispatch(act_offs, cases.items, fails);
        assert(i > start_i);
        return i;
    }

    /// Dispatches consecutive `.guard_mask` actions sharing a single-lane mask once via `r13`
    /// (contiguous masks shift into a compact index for O(1) jump-table dispatch).
    fn emit_guard_mask_run(
        self: *Compiler,
        act_offs: []const u32,
        act_guards: []const LeadingGuard,
        start_i: usize,
        mask: WordVal,
        fails: *std.ArrayList(u32),
    ) Error!usize {
        assert(start_i < act_offs.len and self.lanes >= 1);
        const ln_opt = common.single_active_lane(self.lanes, mask);
        if (ln_opt) |ln| {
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
                    try self.emit_gf(.r12, @intCast(ln * 64 + tz), wd, .r13, .rcx);
                } else {
                    try self.a.mov_rm64(.r13, .r12, @intCast(ln * 8));
                    if (m != std.math.maxInt(u64)) try self.emit_alu_u64_imm(.and_op, .r13, m);
                }
                try self.emit_val_dispatch(act_offs, cases.items, fails);
                assert(end_i > start_i);
                return end_i;
            }
        }
        const gm = act_guards[start_i].guard_mask;
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        try self.emit_mtest_fail(.r12, gm.mask, gm.val, &skips);
        try self.emit_expand_call(act_offs[start_i], fails);
        const np = self.a.pos();
        for (skips.items) |p| self.a.patch_rel32(p, np);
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
        if (cases.len < 12) return self.emit_val_linear(act_offs, cases, fails);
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
        assert(cases.len >= 1 and cases.len <= 16);
        var done_jmps: [16]u32 = undefined;
        var nd: usize = 0;
        for (cases, 0..) |cs, ci| {
            try self.emit_cmp_u64_imm(.r13, cs.val);
            const j_next = try self.a.jcc_rel32(.ne);
            for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
            if (ci + 1 < cases.len) {
                assert(nd < done_jmps.len);
                done_jmps[nd] = try self.a.jmp_rel32();
                nd += 1;
            }
            self.a.patch_rel32(j_next, self.a.pos());
        }
        const done_pos = self.a.pos();
        for (done_jmps[0..nd]) |p| self.a.patch_rel32(p, done_pos);
        assert(done_pos > 0);
    }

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
        try self.a.mov_rr64(.rax, .r13);
        if (min_v != 0) try self.emit_alu_u64_imm(.sub, .rax, min_v);
        try self.emit_cmp_u64_imm(.rax, span);
        const j_oob = try self.a.jcc_rel32(.ae);
        const lea_patch = try self.emit_lea_rip(.rcx);
        try self.a.mov_rm32_sib(.rax, .rcx, .rax, 2, 0);
        try self.a.alu_rr64(.add, .rax, .rcx);
        try self.a.jmp_r(.rax);
        const tbl_pos = self.a.pos();
        self.a.patch_rel32(lea_patch, tbl_pos);
        const span_u: usize = @intCast(span);
        try self.a.buf.appendNTimes(self.a.gpa, 0, span_u * 4);
        var done_jmps: std.ArrayList(u32) = .empty;
        defer done_jmps.deinit(self.gpa);
        var filled: [max_jtab_span]bool = @splat(false);
        for (cases, 0..) |cs, ci| {
            const idx: usize = @intCast(cs.val - min_v);
            assert(idx < span_u and !filled[idx]);
            filled[idx] = true;
            const off: u32 = self.a.pos() - tbl_pos;
            const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, off));
            @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &bytes);
            for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
            if (ci + 1 < cases.len) try done_jmps.append(self.gpa, try self.a.jmp_rel32());
        }
        const done_pos = self.a.pos();
        self.a.patch_rel32(j_oob, done_pos);
        for (done_jmps.items) |p| self.a.patch_rel32(p, done_pos);
        const done_off: u32 = done_pos - tbl_pos;
        const done_bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, done_off));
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
            if (nd.patch) |p| self.a.patch_rel32(p, self.a.pos());
            if (nd.hi - nd.lo <= 3) {
                try self.emit_val_linear(act_offs, sorted[nd.lo..nd.hi], fails);
                if (sp > 0) try done_jmps.append(self.gpa, try self.a.jmp_rel32());
                continue;
            }
            const mid = nd.lo + (nd.hi - nd.lo) / 2;
            try self.emit_cmp_u64_imm(.r13, sorted[mid].val);
            const j_right = try self.a.jcc_rel32(.ae);
            assert(sp + 2 <= stack.len);
            stack[sp] = .{ .lo = mid, .hi = nd.hi, .patch = j_right };
            sp += 1;
            stack[sp] = .{ .lo = nd.lo, .hi = mid, .patch = null };
            sp += 1;
        }
        const done_pos = self.a.pos();
        for (done_jmps.items) |p| self.a.patch_rel32(p, done_pos);
        assert(done_pos > 0);
    }

    fn emit_expand_call(self: *Compiler, off: u32, fails: *std.ArrayList(u32)) Error!void {
        assert(off < self.a.pos());
        try self.a.mov_rr64(.rdi, .rbx);
        const cpos = try self.a.call_rel32();
        self.a.patch_rel32(cpos, off);
        try self.a.test_rr32(.rax, .rax);
        try fails.append(self.gpa, try self.a.jcc_rel32(.ne));
        assert(fails.items.len > 0);
    }

    pub fn compile_pred(self: *Compiler, range: ir.Range) Error!u32 {
        assert(range.len > 0);
        const ops = common.slice_ops(self.prog, range) orelse return error.Unsupported;
        const in_h = try self.gpa.alloc(i32, ops.len + 1);
        defer self.gpa.free(in_h);
        const pc_pos = try self.gpa.alloc(u32, ops.len + 1);
        defer self.gpa.free(pc_pos);
        const is_tgt = try common.mark_jump_targets(false, self.gpa, ops);
        defer self.gpa.free(is_tgt);
        const pflags = common.scan_pred_flags(false, ops);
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
        if (t.in_h[ops.len] >= 0 and t.is_target[ops.len]) {
            try self.flush_cache(&t, @intCast(t.in_h[ops.len]));
        }
        t.pc_pos[ops.len] = self.a.pos();
        if (t.in_h[ops.len] == 1) {
            try self.load_slot(&t, .rax, 0);
            try self.emit_as_bool(&t, .rax);
            try self.a.mov_mr32(.r14, 0, .rax);
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            try self.emit_done_jmp(&t);
        }
        try self.emit_epilogue(&t, fsz, 1);
        assert(self.a.pos() > start);
        return start;
    }

    pub fn compile_action(self: *Compiler, act: gpu_ir.GpuAction, lg: LeadingGuard) Error!u32 {
        if (act.ops.len == 0) return error.Unsupported;
        const ops = common.slice_ops(self.prog, act.ops) orelse return error.Unsupported;
        const skip_ops: u32 = switch (lg) {
            .field_eq => 4,
            .bit_test => |bt| bt.skip_ops,
            else => 0,
        };
        const entry = act.entry + skip_ops;
        if (entry > ops.len) return error.Unsupported;
        const in_h = try self.gpa.alloc(i32, ops.len + 1);
        defer self.gpa.free(in_h);
        const pc_pos = try self.gpa.alloc(u32, ops.len + 1);
        defer self.gpa.free(pc_pos);
        const is_tgt = try common.mark_jump_targets(false, self.gpa, ops);
        defer self.gpa.free(is_tgt);
        var t: TapeCtx = .{
            .ops = ops,
            .in_h = in_h,
            .pc_pos = pc_pos,
            .is_target = is_tgt,
            .is_action = true,
            .entry = entry,
            .first_write_pc = common.compute_first_write_pc(false, ops, entry),
            .aid = act.action_id,
            .im = act.inv_mask,
            .skip_cons = jrt.action_can_skip_cons(self.prog, act, self.cons_mask),
        };
        defer t.bail_patches.deinit(self.gpa);
        defer t.done_patches.deinit(self.gpa);
        defer t.jmp_patches.deinit(self.gpa);
        try analyze_tape(&t);

        const start = self.a.pos();
        const fsz = frame_size(t.max_h);
        try self.emit_prologue(&t, fsz);
        try self.emit_action_pre_guards(&t, act, lg == .guard_mask);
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
        assert(t.ops.len > 0 and t.entry <= t.ops.len);
        var i: usize = t.entry;
        while (i < t.ops.len) {
            const ih = t.in_h[i];
            if (ih >= 0 and t.is_target[i]) try self.flush_cache(t, @intCast(ih));
            t.pc_pos[i] = self.a.pos();
            if (t.is_action and i == t.first_write_pc) try self.emit_zero_action_ctx();
            if (ih < 0) {
                t.cache_slot = .{ -1, -1 };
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
        assert(h <= max_stack);
        if (!can_fuse(t, i + 1)) return 0;
        const op0 = t.ops[i];
        const op1 = t.ops[i + 1];
        switch (op0) {
            .read_field => |rf| {
                if (try self.try_fuse_read_field_eq(t, i, h, rf)) return 4;
            },
            .push => |v| return try self.try_fuse_push(t, i, h, v, op1),
            .read_bit => |bit| if (common.is_branch_op(op1)) {
                try self.emit_fused_read_bit_br(t, bit, op1, h);
                return 2;
            },
            .bool_not => if (common.is_branch_op(op1)) {
                try self.load_slot(t, .rax, h - 1);
                try self.emit_as_bool(t, .rax);
                common.discard_above(t, h - 1);
                if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 1);
                try self.a.test_rr32(.rax, .rax);
                try self.emit_branch_cc(t, op1, .e);
                return 2;
            },
            .eq => if (common.is_branch_op(op1)) {
                try self.load_slot(t, .rax, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                common.discard_above(t, h - 2);
                if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.emit_branch_cc(t, op1, .e);
                return 2;
            },
            .int_cmp => |cmp| if (common.is_branch_op(op1)) {
                try self.load_slot(t, .rax, h - 2);
                try self.emit_as_int(t, .rax, .rdx);
                try self.load_slot(t, .rcx, h - 1);
                try self.emit_as_int(t, .rcx, .rdx);
                common.discard_above(t, h - 2);
                if (op1 != .guard_bail_if_false) try self.flush_cache(t, h - 2);
                try self.a.alu_rr32(.cmp, .rax, .rcx);
                try self.emit_branch_cc(t, op1, cmp_cc(cmp));
                return 2;
            },
            .test_mask_any, .test_mask_none => if (common.is_branch_op(op1)) {
                try self.emit_fused_mask_br(t, op0, op1, h);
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
        try self.emit_gf(.r12, f.offset, f.width, .rax, .rcx);
        if (f.max_code < ir.mask64(f.width)) {
            try self.emit_cmp_u64_imm(.rax, f.max_code);
            try self.emit_bail_jcc(t, .a);
        }
        const br = t.ops[i + 3];
        if (br != .guard_bail_if_false) try self.flush_cache(t, h);
        try self.emit_cmp_u64_imm(.rax, t.ops[i + 1].push);
        try self.emit_branch_cc(t, br, .e);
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
            .seq_index => |r| {
                if (try self.try_emit_const_seq_index(t, r, v, h)) return 2;
                return 0;
            },
            .store_local => |slot| {
                try self.a.mov_ri64(.rax, v);
                try self.a.mov_mr64(.rbx, off_locals + @as(i32, slot) * 8, .rax);
                try self.a.mov_ri64(.rcx, @as(u64, 1) << slot);
                try self.a.alu_mr64(.or_op, .rbx, off_lm, .rcx);
                return 2;
            },
            .int_add, .int_sub => {
                const sv: i64 = @bitCast(v);
                const iv = std.math.cast(i32, sv) orelse return 0;
                try self.load_slot(t, .rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                try self.a.alu_ri64(if (op1 == .int_add) .add else .sub, .rax, iv);
                try self.emit_as_int(t, .rax, .rdx);
                try self.store_slot(t, h - 1, .rax);
                return 2;
            },
            .eq => {
                try self.load_slot(t, .rax, h - 1);
                if (can_fuse(t, i + 2) and common.is_branch_op(t.ops[i + 2])) {
                    const br = t.ops[i + 2];
                    common.discard_above(t, h - 1);
                    if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
                    try self.emit_cmp_u64_imm(.rax, v);
                    try self.emit_branch_cc(t, br, .e);
                    return 3;
                }
                try self.emit_cmp_u64_imm(.rax, v);
                try self.a.setcc(.e, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(t, h - 1, .rax);
                return 2;
            },
            .int_cmp => |cmp| {
                const sv: i64 = @bitCast(v);
                const iv = std.math.cast(i32, sv) orelse return 0;
                try self.load_slot(t, .rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                if (can_fuse(t, i + 2) and common.is_branch_op(t.ops[i + 2])) {
                    const br = t.ops[i + 2];
                    common.discard_above(t, h - 1);
                    if (br != .guard_bail_if_false) try self.flush_cache(t, h - 1);
                    try self.a.alu_ri32(.cmp, .rax, iv);
                    try self.emit_branch_cc(t, br, cmp_cc(cmp));
                    return 3;
                }
                try self.a.alu_ri32(.cmp, .rax, iv);
                try self.a.setcc(cmp_cc(cmp), .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(t, h - 1, .rax);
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
        try self.load_slot(t, .rax, h);
        try self.emit_cmp_u64_imm(.rax, seq.capacity);
        try self.emit_bail_jcc(t, .a);
        try self.emit_cmp_u64_imm(.rax, @intCast(iv));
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

    fn emit_fused_read_bit_br(
        self: *Compiler,
        t: *TapeCtx,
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
        try self.a.mov_rm64(.rax, .r12, ln);
        if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
        try self.a.test_ri32(.rax, 1);
        try self.emit_branch_cc(t, br, .ne);
        assert(self.a.pos() > 0);
    }

    fn emit_fused_mask_br(
        self: *Compiler,
        t: *TapeCtx,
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
        assert(common.is_branch_op(br));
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
                try self.emit_set_op(t, op, h);
            },
            .set_bit_test, .set_add_int, .set_rem_int => |dom| {
                try self.emit_set_elem_op(t, op, dom, h);
            },
            .read_bit, .read_next_bit, .read_field => try self.emit_read_op(t, op, h),
            .test_mask_any, .test_mask_all, .test_mask_none => try self.emit_mask_test(t, op, h),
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
            .push => |v| try self.store_imm_slot(t, h, v),
            .drop => common.discard_above(t, h - 1),
            .dup => {
                try self.load_slot(t, .rax, h - 1);
                try self.store_slot(t, h, .rax);
            },
            .load_local => |slot| {
                try self.a.mov_rm64(.rax, .rbx, off_lm);
                try self.a.mov_ri64(.rcx, @as(u64, 1) << slot);
                try self.a.test_rr64(.rax, .rcx);
                try self.emit_bail_jcc(t, .e);
                try self.a.mov_rm64(.rax, .rbx, off_locals + @as(i32, slot) * 8);
                try self.store_slot(t, h, .rax);
            },
            .store_local => |slot| {
                try self.load_slot(t, .rax, h - 1);
                common.discard_above(t, h - 1);
                try self.a.mov_mr64(.rbx, off_locals + @as(i32, slot) * 8, .rax);
                try self.a.mov_ri64(.rcx, @as(u64, 1) << slot);
                try self.a.alu_mr64(.or_op, .rbx, off_lm, .rcx);
            },
            .at => {
                try self.a.cmp_mi8(.rbx, off_ath, 0);
                try self.emit_bail_jcc(t, .e);
                try self.a.mov_rm64(.rax, .rbx, off_atv);
                try self.store_slot(t, h, .rax);
            },
            .save_at => {
                try self.load_slot(t, .rax, h - 1);
                common.discard_above(t, h - 1);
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
                try self.load_slot(t, .rax, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.a.setcc(.e, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(t, h - 2, .rax);
            },
            .bool_not => {
                try self.load_slot(t, .rax, h - 1);
                try self.emit_as_bool(t, .rax);
                try self.a.alu_ri64(.xor_op, .rax, 1);
                try self.store_slot(t, h - 1, .rax);
            },
            .int_cmp => |cmp| {
                try self.load_slot(t, .rax, h - 2);
                try self.emit_as_int(t, .rax, .rdx);
                try self.load_slot(t, .rcx, h - 1);
                try self.emit_as_int(t, .rcx, .rdx);
                try self.a.alu_rr32(.cmp, .rax, .rcx);
                try self.a.setcc(cmp_cc(cmp), .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(t, h - 2, .rax);
            },
            .int_in_range => |r| {
                try self.load_slot(t, .rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                try self.a.alu_ri32(.cmp, .rax, r.lo);
                try self.a.setcc(.ge, .rcx);
                try self.a.alu_ri32(.cmp, .rax, r.hi);
                try self.a.setcc(.le, .rdx);
                try self.a.movzx_r32_r8(.rcx, .rcx);
                try self.a.movzx_r32_r8(.rdx, .rdx);
                try self.a.alu_rr32(.and_op, .rcx, .rdx);
                try self.store_slot(t, h - 1, .rcx);
            },
            .int_in_bit_mask => |m| try self.emit_int_in_bit_mask(t, m, h),
            .int_in_slice => |r| try self.emit_int_in_slice(t, r, h),
            else => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_int_in_bit_mask(self: *Compiler, t: *TapeCtx, m: ir.IntMask, h: u32) Error!void {
        assert(h >= 1);
        try self.load_slot(t, .rax, h - 1);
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
        try self.store_slot(t, h - 1, .rax);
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
            try self.load_slot(t, .rax, h - 1);
            try self.emit_as_int(t, .rax, .rdx);
            var hits: [8]u32 = undefined;
            var nh: usize = 0;
            for (vals[r.start..][0..r.len]) |code| {
                const s: i64 = @bitCast(code);
                const iv = std.math.cast(i32, s) orelse {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                };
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
            try self.store_slot(t, h - 1, .rax);
            return;
        }
        try self.load_slot(t, .rcx, h - 1);
        try self.flush_cache(t, h - 1);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, r.start);
        try self.a.mov_ri32(.rdx, r.len);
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
                try self.load_slot(t, .rax, h - 2);
                try self.emit_as_int(t, .rax, .rdx);
                try self.load_slot(t, .rcx, h - 1);
                try self.emit_as_int(t, .rcx, .rdx);
                switch (op) {
                    .int_add => try self.a.alu_rr64(.add, .rax, .rcx),
                    .int_sub => try self.a.alu_rr64(.sub, .rax, .rcx),
                    .int_mul => try self.a.imul_rr64(.rax, .rcx),
                    else => unreachable,
                }
                try self.emit_as_int(t, .rax, .rdx);
                try self.store_slot(t, h - 2, .rax);
            },
            .int_neg => {
                try self.load_slot(t, .rax, h - 1);
                try self.emit_as_int(t, .rax, .rdx);
                try self.a.neg_r64(.rax);
                try self.emit_as_int(t, .rax, .rdx);
                try self.store_slot(t, h - 1, .rax);
            },
            .int_div_floor, .int_mod => {
                try self.load_slot(t, .rdi, h - 2);
                try self.load_slot(t, .rsi, h - 1);
                try self.flush_cache(t, h - 2);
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

    fn emit_set_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(h >= 1);
        switch (op) {
            .set_union => {
                try self.load_slot(t, .rax, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                try self.a.alu_rr64(.or_op, .rax, .rcx);
                try self.store_slot(t, h - 2, .rax);
            },
            .set_inter => {
                try self.load_slot(t, .rax, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                try self.a.alu_rr64(.and_op, .rax, .rcx);
                try self.store_slot(t, h - 2, .rax);
            },
            .set_diff => {
                try self.load_slot(t, .rax, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                try self.a.not_r64(.rcx);
                try self.a.alu_rr64(.and_op, .rax, .rcx);
                try self.store_slot(t, h - 2, .rax);
            },
            .set_subseteq => {
                try self.load_slot(t, .rax, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                try self.a.not_r64(.rcx);
                try self.a.test_rr64(.rax, .rcx);
                try self.a.setcc(.e, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
                try self.store_slot(t, h - 2, .rax);
            },
            .set_card => {
                try self.load_slot(t, .rax, h - 1);
                if (self.has_popcnt) {
                    try self.emit_popcnt64(.rax, .rax);
                } else {
                    try self.emit_popcnt64_swar();
                }
                try self.store_slot(t, h - 1, .rax);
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
        try self.load_slot(t, .rax, h - 1);
        try self.emit_as_int(t, .rax, .rdx);
        if (op == .set_bit_test) {
            try self.a.mov_ri64(.rdx, @bitCast(@as(i64, dom.lo)));
            try self.a.alu_rr64(.sub, .rax, .rdx);
            try self.a.alu_ri64(.cmp, .rax, 64);
            const j_oob = try self.a.jcc_rel32(.ae);
            try self.a.mov_rr64(.rcx, .rax);
            try self.load_slot(t, .rax, h - 2);
            try self.a.shr_cl64(.rax);
            try self.a.alu_ri32(.and_op, .rax, 1);
            const j_end = try self.a.jmp_rel32();
            self.a.patch_rel32(j_oob, self.a.pos());
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            self.a.patch_rel32(j_end, self.a.pos());
            try self.store_slot(t, h - 2, .rax);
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
        try self.load_slot(t, .rax, h - 2);
        if (op == .set_add_int) {
            try self.a.alu_rr64(.or_op, .rax, .rdx);
        } else {
            try self.a.not_r64(.rdx);
            try self.a.alu_rr64(.and_op, .rax, .rdx);
        }
        try self.store_slot(t, h - 2, .rax);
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
                try self.a.mov_rm64(.rax, .r12, ln);
                if (sh > 0) try self.a.shift_ri64(.shr, .rax, sh);
                try self.a.alu_ri32(.and_op, .rax, 1);
                try self.store_slot(t, h, .rax);
            },
            .read_next_bit => |bit| {
                if (bit >= self.prog.total_bits) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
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
                try self.store_slot(t, h, .rax);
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
            try self.emit_gf(base_reg, f.offset, f.width, .rax, .rcx);
        }
        const mask_w = ir.mask64(f.width);
        if (f.max_code < mask_w) {
            try self.emit_cmp_u64_imm(.rax, f.max_code);
            try self.emit_bail_jcc(t, .a);
        }
        if (f.int_base) |base| {
            const max_raw = @min(f.max_code, mask_w);
            if (max_raw > std.math.maxInt(u32)) {
                try self.a.mov_ri64(.rcx, 0xffff_ffff);
                try self.a.alu_rr64(.cmp, .rax, .rcx);
                try self.emit_bail_jcc(t, .a);
            }
            if (base != 0) try self.a.alu_ri64(.add, .rax, base);
            const hi_bound: i64 = @as(i64, base) +
                @as(i64, @intCast(@min(max_raw, std.math.maxInt(u32))));
            if (hi_bound > std.math.maxInt(i32)) try self.emit_as_int(t, .rax, .rdx);
        }
        try self.store_slot(t, h, .rax);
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

    fn emit_mask_test(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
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
            try self.store_slot(t, h, .rax);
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
        try self.store_slot(t, h, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_ctrl_op(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .jump => |tgt| {
                try self.flush_cache(t, h);
                const p = try self.a.jmp_rel32();
                try t.jmp_patches.append(self.gpa, .{ .patch_pos = p, .target_pc = tgt });
            },
            .jump_if_false, .jump_if_true => |tgt| {
                try self.load_slot(t, .rax, h - 1);
                try self.flush_cache(t, h - 1);
                try self.emit_as_bool(t, .rax);
                try self.a.test_rr32(.rax, .rax);
                const cc: x64.Cc = if (op == .jump_if_false) .e else .ne;
                const p = try self.a.jcc_rel32(cc);
                try t.jmp_patches.append(self.gpa, .{ .patch_pos = p, .target_pc = tgt });
            },
            .guard_bail_if_false => {
                try self.load_slot(t, .rax, h - 1);
                common.discard_above(t, h - 1);
                try self.emit_as_bool(t, .rax);
                try self.a.test_rr32(.rax, .rax);
                const j_ok = try self.a.jcc_rel32(.ne);
                try self.a.alu_rr32(.xor_op, .rax, .rax);
                try self.emit_done_jmp(t);
                self.a.patch_rel32(j_ok, self.a.pos());
            },
            .bail => {
                t.cache_slot = .{ -1, -1 };
                try self.emit_bail_jmp(t);
            },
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
                try self.load_slot(t, .rdx, h - 2);
                try self.load_slot(t, .rcx, h - 1);
                try self.flush_cache(t, h - 2);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, lay);
                try self.a.call_abs(@intFromPtr(&jrt.jit_except_update));
            },
            .lut_lookup => |r| {
                try self.load_slot(t, .rcx, h - 1);
                try self.flush_cache(t, h - 1);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rsi, r.start);
                try self.a.mov_ri32(.rdx, r.len);
                try self.a.lea64(.r8, .rsp, slot_disp(h - 1));
                try self.a.call_abs(@intFromPtr(&jrt.jit_lut_lookup));
            },
            .patch_bit_set_dyn => {
                try self.load_slot(t, .rsi, h - 1);
                try self.flush_cache(t, h - 1);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.call_abs(@intFromPtr(&jrt.jit_patch_bit_set_dyn));
            },
            else => unreachable,
        }
        try self.a.test_rr32(.rax, .rax);
        try self.emit_bail_jcc(t, .ne);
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
        try self.load_slot(t, .rax, h);
        if (is_head) {
            try self.a.test_rr64(.rax, .rax);
            try self.emit_bail_jcc(t, .e);
        }
        try self.emit_cmp_u64_imm(.rax, seq.capacity);
        try self.emit_bail_jcc(t, .a);
        if (is_head) try self.emit_read_field(t, .{ .field = seq.first, .source = r.source }, h);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
    }

    fn emit_seq_fcn_helper(self: *Compiler, t: *TapeCtx, op: GpuOp, h: u32) Error!void {
        assert(t.ops.len > 0);
        switch (op) {
            .seq_len => |r| try self.emit_seq_len_head(t, r, h, false),
            .seq_head => |r| try self.emit_seq_len_head(t, r, h, true),
            .seq_index, .fcn_index => {
                const src = if (op == .seq_index) op.seq_index.source else op.fcn_index.source;
                const lay = if (op == .seq_index) op.seq_index.layout else op.fcn_index.layout;
                const check_oa = try self.emit_src_ptr(t, src, .rsi);
                try self.load_slot(t, .r8, h - 1);
                try self.flush_cache(t, h - 1);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rdx, lay);
                try self.a.mov_ri32(.rcx, check_oa);
                try self.a.lea64(.r9, .rsp, slot_disp(h - 1));
                const fp = if (op == .seq_index)
                    @intFromPtr(&jrt.jit_seq_index)
                else
                    @intFromPtr(&jrt.jit_fcn_index);
                try self.a.call_abs(fp);
            },
            .seq_tail, .seq_copy => |sw| {
                const check_oa = try self.emit_src_ptr(t, sw.from.source, .rsi);
                try self.flush_cache(t, h);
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
                try self.load_slot(t, .r8, h - 1);
                try self.flush_cache(t, h - 1);
                try self.a.mov_rr64(.rdi, .rbx);
                try self.a.mov_ri32(.rdx, sw.from.layout);
                try self.a.mov_ri32(.rcx, sw.to);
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
        try self.load_slot(t, .rax, h - 1);
        common.discard_above(t, h - 1);
        const limit = @min(f.max_code, ir.mask64(f.width));
        if (f.int_base) |base| {
            try self.emit_as_int(t, .rax, .rdx);
            if (base != 0) try self.a.alu_ri64(.sub, .rax, base);
            if (limit >= 0x8000_0000_0000_0000) {
                try self.a.test_rr64(.rax, .rax);
                try self.emit_bail_jcc(t, .l);
            }
        }
        if (limit < std.math.maxInt(u64)) {
            try self.emit_cmp_u64_imm(.rax, limit);
            try self.emit_bail_jcc(t, .a);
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
            try self.a.mov_rr64(.rsi, .rax);
            if (sh > 0) try self.a.shift_ri64(.shl, .rsi, sh);
            try self.emit_write_lane(t, ln, lo_m, .rsi, patch);
            if (@as(u32, sh) + f.width > 64) {
                const rem: u6 = @intCast(64 - @as(u32, sh));
                const hi_m = m >> rem;
                if ((hi_m & ~self.prog.state_mask[ln + 1]) != 0) {
                    t.cache_slot = .{ -1, -1 };
                    return self.emit_bail_jmp(t);
                }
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

    fn emit_emit_state(self: *Compiler, t: *TapeCtx, mult_slot: ?u32, live_h: u32) Error!void {
        assert(t.is_action);
        if (mult_slot) |ms| {
            try self.load_slot(t, .r8, ms);
        }
        try self.flush_cache(t, live_h);
        var j_zero: ?u32 = null;
        if (mult_slot != null) {
            try self.a.test_rr64(.r8, .r8);
            j_zero = try self.a.jcc_rel32(.e);
        }
        for (0..self.lanes) |ln| {
            try self.a.mov_rm64(.rax, .rbx, off_oa + @as(i32, @intCast(ln * 8)));
            try self.emit_cmp_u64_imm(.rax, self.prog.state_mask[ln]);
            try self.emit_bail_jcc(t, .ne);
        }
        if (self.prog.required_assignments != 0) {
            try self.a.mov_rm64(.rax, .rbx, off_lg);
            try self.a.mov_ri64(.rcx, self.prog.required_assignments);
            try self.a.alu_rr64(.and_op, .rax, .rcx);
            try self.a.alu_rr64(.cmp, .rax, .rcx);
            try self.emit_bail_jcc(t, .ne);
        }
        if (mult_slot != null) {
            try self.a.mov_rr64(.rcx, .r8);
        } else {
            try self.a.mov_ri32(.rcx, 1);
        }
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, t.aid);
        try self.a.mov_ri64(.rdx, t.im);
        try self.a.call_abs(common.cand_fn_addr(self.prog, self.lanes, t.skip_cons));
        try self.a.test_rr32(.rax, .rax);
        const j_ok = try self.a.jcc_rel32(.e);
        try self.emit_done_jmp(t);
        self.a.patch_rel32(j_ok, self.a.pos());
        try self.a.alu_mi32(.add, .rbx, off_emit_cnt, 1);
        if (j_zero) |jz| self.a.patch_rel32(jz, self.a.pos());
        assert(self.a.pos() > 0);
    }

    fn emit_host_call(
        self: *Compiler,
        t: *TapeCtx,
        rid: u16,
        out_slot: ?u32,
        live_h: u32,
    ) Error!void {
        assert(rid < self.prog.host_regions.len);
        try self.flush_cache(t, live_h);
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

    fn emit_alu_u64_imm(self: *Compiler, op: x64.AluOp, reg: Reg, v: u64) Error!void {
        assert(reg != .rcx);
        const sv: i64 = @bitCast(v);
        if (std.math.cast(i32, sv)) |imm| {
            try self.a.alu_ri64(op, reg, imm);
        } else {
            try self.a.mov_ri64(.rcx, v);
            try self.a.alu_rr64(op, reg, .rcx);
        }
        assert(self.a.pos() > 0);
    }

    /// Extracts raw unsigned `width`-bit field at `off` from `[base + lane*8]` into `dst`.
    fn emit_gf(self: *Compiler, base: Reg, off: u16, width: u8, dst: Reg, tmp: Reg) Error!void {
        assert(dst != base and tmp != base and dst != tmp);
        assert(width <= 64);
        if (width == 0) {
            try self.a.alu_rr32(.xor_op, dst, dst);
            return;
        }
        const ln: i32 = @intCast((off >> 6) * 8);
        const sh: u6 = @truncate(off);
        try self.a.mov_rm64(dst, base, ln);
        if (sh > 0) try self.a.shift_ri64(.shr, dst, sh);
        if (@as(u32, sh) + width > 64) {
            const rem: u6 = @intCast(64 - @as(u32, sh));
            try self.a.mov_rm64(tmp, base, ln + 8);
            try self.a.shift_ri64(.shl, tmp, rem);
            try self.a.alu_rr64(.or_op, dst, tmp);
        }
        if (width < 64) {
            const m = ir.mask64(width);
            if (m <= 0x7fff_ffff) {
                try self.a.alu_ri64(.and_op, dst, @intCast(m));
            } else {
                try self.a.mov_ri64(tmp, m);
                try self.a.alu_rr64(.and_op, dst, tmp);
            }
        }
    }

    /// Writes `width`-bit raw value in `val` into `ctx.os` at bit `off` (clobbers rcx, rdx, r8).
    fn emit_setf_os(self: *Compiler, off: u16, width: u8, val: Reg) Error!void {
        assert(width <= 64 and val != .rcx and val != .rdx and val != .r8);
        if (width == 0) return;
        const ln: usize = off >> 6;
        const sh: u6 = @truncate(off);
        const m = ir.mask64(width);
        const lo_m = m << sh;
        const d0: i32 = off_os + @as(i32, @intCast(ln * 8));
        try self.a.mov_rm64(.r8, .rbx, d0);
        try self.emit_alu_u64_imm(.and_op, .r8, ~lo_m);
        try self.a.mov_rr64(.rdx, val);
        if (sh > 0) try self.a.shift_ri64(.shl, .rdx, sh);
        try self.emit_alu_u64_imm(.and_op, .rdx, lo_m);
        try self.a.alu_rr64(.or_op, .r8, .rdx);
        try self.a.mov_mr64(.rbx, d0, .r8);
        if (@as(u32, sh) + width > 64) {
            const rem: u6 = @intCast(64 - @as(u32, sh));
            const hi_m = m >> rem;
            const d1: i32 = off_os + @as(i32, @intCast((ln + 1) * 8));
            try self.a.mov_rm64(.r8, .rbx, d1);
            try self.emit_alu_u64_imm(.and_op, .r8, ~hi_m);
            try self.a.mov_rr64(.rdx, val);
            try self.a.shift_ri64(.shr, .rdx, rem);
            try self.emit_alu_u64_imm(.and_op, .rdx, hi_m);
            try self.a.alu_rr64(.or_op, .r8, .rdx);
            try self.a.mov_mr64(.rbx, d1, .r8);
        }
        assert(self.a.pos() > 0);
    }

    /// Jumps to `fails` if `(base[ln] & mask[ln]) != val[ln]` for any lane (clobbers rax, rcx).
    fn emit_mtest_fail(
        self: *Compiler,
        base: Reg,
        mask: WordVal,
        val: WordVal,
        fails: *std.ArrayList(u32),
    ) Error!void {
        assert(self.lanes >= 1 and base != .rax and base != .rcx);
        for (0..self.lanes) |ln| {
            const m = mask[ln];
            const v = val[ln];
            if (m == 0) {
                if (v != 0) {
                    try fails.append(self.gpa, try self.a.jmp_rel32());
                    return;
                }
                continue;
            }
            try self.a.mov_rm64(.rax, base, @intCast(ln * 8));
            if (m != std.math.maxInt(u64)) try self.emit_alu_u64_imm(.and_op, .rax, m);
            if (v == 0) {
                try self.a.test_rr64(.rax, .rax);
            } else {
                try self.emit_cmp_u64_imm(.rax, v);
            }
            try fails.append(self.gpa, try self.a.jcc_rel32(.ne));
        }
        assert(self.a.pos() > 0);
    }

    /// Evaluates `t` on state `[base]` into `eax` (0 or 1); preserves `base`, `r8`, `r11`, `rbx`.
    fn emit_pred_test(
        self: *Compiler,
        base: Reg,
        t: gpu_ir.GpuPredTest,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(base != .rax and base != .rcx and base != .rdx and base != .r9);
        switch (t) {
            .mask => |m| {
                var fails: std.ArrayList(u32) = .empty;
                defer fails.deinit(self.gpa);
                try self.emit_mtest_fail(base, m.mask, m.value, &fails);
                try self.a.mov_ri32(.rax, @intFromBool(!m.negate));
                if (fails.items.len > 0) {
                    const j_end = try self.a.jmp_rel32();
                    const fpos = self.a.pos();
                    for (fails.items) |fp| self.a.patch_rel32(fp, fpos);
                    try self.a.mov_ri32(.rax, @intFromBool(m.negate));
                    self.a.patch_rel32(j_end, self.a.pos());
                }
            },
            .limit => |lim| {
                try self.emit_gf(base, lim.field.offset, lim.field.width, .rax, .rcx);
                try self.emit_cmp_u64_imm(.rax, lim.cutoff);
                try self.a.setcc(if (lim.lower) .b else .ae, .rax);
                try self.a.movzx_r32_r8(.rax, .rax);
            },
            .relation => |rel| try self.emit_pred_relation(base, rel),
            .membership => |mem| {
                try self.emit_gf(base, mem.field.offset, mem.field.width, .rcx, .rdx);
                try self.a.alu_ri64(.cmp, .rcx, 64);
                try bails.append(self.gpa, try self.a.jcc_rel32(.ae));
                try self.a.mov_ri64(.rax, mem.codes);
                try self.a.shr_cl64(.rax);
                try self.a.alu_ri32(.and_op, .rax, 1);
                if (mem.negate) try self.a.alu_ri32(.xor_op, .rax, 1);
            },
        }
        assert(self.a.pos() > 0);
    }

    fn emit_pred_relation(self: *Compiler, base: Reg, rel: ir.FieldRelation) Error!void {
        assert(rel.lhs.width <= 64 and rel.rhs.width <= 64);
        try self.emit_gf(base, rel.lhs.offset, rel.lhs.width, .rax, .rcx);
        if (rel.lhs.int_base) |ba| {
            const bb = rel.rhs.int_base orelse return error.Unsupported;
            if (ba != 0) try self.emit_alu_u64_imm(.add, .rax, @bitCast(@as(i64, ba)));
            try self.emit_gf(base, rel.rhs.offset, rel.rhs.width, .r9, .rcx);
            if (bb != 0) try self.emit_alu_u64_imm(.add, .r9, @bitCast(@as(i64, bb)));
            try self.a.alu_rr64(.cmp, .rax, .r9);
            try self.a.setcc(cmp_cc(rel.cmp), .rax);
        } else {
            if (rel.rhs.int_base != null) return error.Unsupported;
            try self.emit_gf(base, rel.rhs.offset, rel.rhs.width, .r9, .rcx);
            try self.a.alu_rr64(.cmp, .rax, .r9);
            try self.a.setcc(ucmp_cc(rel.cmp), .rax);
        }
        try self.a.movzx_r32_r8(.rax, .rax);
        assert(self.a.pos() > 0);
    }

    /// Evaluates `fp` on state `[base]` into `eax` (0 or 1); preserves `base`, `r11`, `rbx`, `r12`.
    fn emit_fast_pred_inline(
        self: *Compiler,
        base: Reg,
        fp: gpu_ir.GpuFastPred,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(base == .rsi or base == .r12);
        switch (fp) {
            .constant => |c| try self.a.mov_ri32(.rax, @intFromBool(c)),
            .test_ => |t| try self.emit_pred_test(base, t, bails),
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
        assert(base == .rsi or base == .r12);
        try self.a.alu_rr32(.xor_op, .r8, .r8);
        for (self.prog.pred_ops[r.start..][0..r.len]) |op| switch (op) {
            .test_ => |t| {
                try self.emit_pred_test(base, t, bails);
                try self.a.shift_ri64(.shl, .r8, 1);
                try self.a.alu_rr64(.or_op, .r8, .rax);
            },
            .constant => |c| {
                try self.a.shift_ri64(.shl, .r8, 1);
                if (c) try self.a.alu_ri64(.or_op, .r8, 1);
            },
            .not => try self.a.alu_ri64(.xor_op, .r8, 1),
            .and_ => {
                try self.a.mov_rr64(.rax, .r8);
                try self.a.alu_ri64(.or_op, .rax, -2);
                try self.a.shift_ri64(.shr, .r8, 1);
                try self.a.alu_rr64(.and_op, .r8, .rax);
            },
            .or_ => {
                try self.a.mov_rr64(.rax, .r8);
                try self.a.alu_ri32(.and_op, .rax, 1);
                try self.a.shift_ri64(.shr, .r8, 1);
                try self.a.alu_rr64(.or_op, .r8, .rax);
            },
            .implies => {
                try self.a.mov_rr64(.rax, .r8);
                try self.a.alu_ri32(.and_op, .rax, 1);
                try self.a.shift_ri64(.shr, .r8, 1);
                try self.a.alu_ri64(.xor_op, .r8, 1);
                try self.a.alu_rr64(.or_op, .r8, .rax);
            },
        };
        try self.a.test_rr64(.r8, .r8);
        try self.a.setcc(.ne, .rax);
        try self.a.movzx_r32_r8(.rax, .rax);
        assert(self.a.pos() > 0);
    }

    fn emit_fast_reject_pats(self: *Compiler, base: Reg, r: ir.Range) Error!void {
        const pm = self.prog.pattern_masks;
        const pv = self.prog.pattern_values;
        if (r.start > pm.len or r.len > pm.len - r.start or
            r.start > pv.len or r.len > pv.len - r.start) return error.Unsupported;
        assert(base == .rsi or base == .r12);
        var rej: std.ArrayList(u32) = .empty;
        defer rej.deinit(self.gpa);
        for (pm[r.start..][0..r.len], pv[r.start..][0..r.len]) |m, v| {
            var next: std.ArrayList(u32) = .empty;
            defer next.deinit(self.gpa);
            try self.emit_mtest_fail(base, m, v, &next);
            try rej.append(self.gpa, try self.a.jmp_rel32());
            const np = self.a.pos();
            for (next.items) |p| self.a.patch_rel32(p, np);
        }
        try self.a.mov_ri32(.rax, 1);
        if (rej.items.len > 0) {
            const j_end = try self.a.jmp_rel32();
            const rp = self.a.pos();
            for (rej.items) |p| self.a.patch_rel32(p, rp);
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            self.a.patch_rel32(j_end, self.a.pos());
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
        assert(base == .rsi or base == .r12);
        try self.emit_gf(base, tbl.offset, tbl.width, .rax, .rdx);
        try self.a.mov_rr64(.rcx, .rax);
        try self.a.shift_ri64(.shr, .rax, 6);
        try self.emit_cmp_u64_imm(.rax, tbl.rejects.len);
        try bails.append(self.gpa, try self.a.jcc_rel32(.ae));
        const ptr = @intFromPtr(rb[tbl.rejects.start..].ptr);
        try self.a.mov_ri64(.r10, ptr);
        try self.a.mov_rm64_sib(.rax, .r10, .rax, 3, 0);
        try self.a.shr_cl64(.rax);
        try self.a.alu_ri32(.and_op, .rax, 1);
        try self.a.alu_ri32(.xor_op, .rax, 1);
        assert(self.a.pos() > 0);
    }

    /// Leaf `PredFn(ctx: rdi, s: rsi, nx: rdx, out_ok: rcx) -> c_int` for a `GpuFastPred`.
    pub fn compile_fast_pred(self: *Compiler, fp: gpu_ir.GpuFastPred) Error!u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        const start = self.a.pos();
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);
        try self.a.mov_rr64(.r11, .rcx);
        try self.emit_fast_pred_inline(.rsi, fp, &bails);
        try self.a.mov_mr32(.r11, 0, .rax);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        try self.a.ret();
        if (bails.items.len > 0) {
            const bpos = self.a.pos();
            for (bails.items) |p| self.a.patch_rel32(p, bpos);
            try self.a.mov_ri32(.rax, 1);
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
        assert(base == .r12);
        for (all[start..][0..len]) |cg| switch (cg.kind) {
            .membership => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .rcx, .rdx);
                try self.a.alu_ri64(.cmp, .rcx, 64);
                try fails.append(self.gpa, try self.a.jcc_rel32(.ae));
                try self.a.mov_ri64(.rax, cg.imm);
                try self.a.shr_cl64(.rax);
                try self.a.test_ri32(.rax, 1);
                try fails.append(self.gpa, try self.a.jcc_rel32(.e));
            },
            .limit_lt => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .rax, .rcx);
                try self.emit_cmp_u64_imm(.rax, cg.imm);
                try fails.append(self.gpa, try self.a.jcc_rel32(.ae));
            },
            .limit_ge => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .rax, .rcx);
                try self.emit_cmp_u64_imm(.rax, cg.imm);
                try fails.append(self.gpa, try self.a.jcc_rel32(.b));
            },
            .rel_eq, .rel_ne, .rel_lt, .rel_le => {
                try self.emit_gf(base, cg.off_a, cg.width_a, .rax, .rcx);
                try self.emit_gf(base, cg.off_b, cg.width_b, .r9, .rcx);
                try self.a.alu_rr64(.cmp, .rax, .r9);
                const fail_cc: x64.Cc = switch (cg.kind) {
                    .rel_eq => .ne,
                    .rel_ne => .e,
                    .rel_lt => .ae,
                    .rel_le => .a,
                    else => unreachable,
                };
                try fails.append(self.gpa, try self.a.jcc_rel32(fail_cc));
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
        if (need_mask) {
            try self.emit_mtest_fail(.r12, act.guard_mask, act.guard_val, &skips);
        }
        try self.emit_compact_guards_fail(.r12, act.compact_start, act.compact_len, &skips);
        if (act.slow_guard) |sg| {
            if (sg >= self.prog.rule_guards.len) return error.Unsupported;
            try self.emit_fast_pred_inline(.r12, self.prog.rule_guards[sg], &t.bail_patches);
            try self.a.test_rr32(.rax, .rax);
            try skips.append(self.gpa, try self.a.jcc_rel32(.e));
        }
        if (skips.items.len > 0) {
            const j_ok = try self.a.jmp_rel32();
            const spos = self.a.pos();
            for (skips.items) |p| self.a.patch_rel32(p, spos);
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            try self.emit_done_jmp(t);
            self.a.patch_rel32(j_ok, self.a.pos());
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
                if (st == 0) {
                    try self.a.alu_rr32(.xor_op, .rax, .rax);
                } else {
                    try self.a.mov_ri64(.rax, st);
                }
            } else {
                try self.a.mov_rm64(.rax, .r12, d);
                if (kp != std.math.maxInt(u64)) try self.emit_alu_u64_imm(.and_op, .rax, kp);
                if (st != 0) try self.emit_alu_u64_imm(.or_op, .rax, st);
            }
            try self.a.mov_mr64(.rbx, off_os + d, .rax);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_call_cand_rule(self: *Compiler, action_id: u32, inv_mask: u64) Error!void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        try self.a.mov_rr64(.rdi, .rbx);
        try self.a.mov_ri32(.rsi, action_id);
        try self.a.mov_ri64(.rdx, inv_mask);
        try self.a.mov_ri32(.rcx, 1);
        try self.a.call_abs(common.cand_fn_addr(self.prog, self.lanes, false));
        assert(self.a.pos() > 0);
    }

    pub fn compile_bit_rules(self: *Compiler) Error!?u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (self.prog.bit_rules.len == 0) return null;
        const start = self.a.pos();
        try self.a.push_r(.rbx);
        try self.a.push_r(.r12);
        try self.a.push_r(.r13);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.a.mov_rm64(.r12, .rbx, off_cur);
        if (self.lanes == 1) try self.a.mov_rm64(.r13, .r12, 0);
        var fails: std.ArrayList(u32) = .empty;
        defer fails.deinit(self.gpa);
        for (self.prog.bit_rules) |br| {
            var skips: std.ArrayList(u32) = .empty;
            defer skips.deinit(self.gpa);
            if (self.lanes == 1) {
                try self.emit_bit_rule_l1(br, &skips);
            } else {
                try self.emit_mtest_fail(.r12, br.guard_mask, br.guard_val, &skips);
                try self.emit_write_base_os(br.write_keep, br.write_set);
            }
            try self.emit_call_cand_rule(br.action_id, br.check_inv_mask);
            try self.a.test_rr32(.rax, .rax);
            try fails.append(self.gpa, try self.a.jcc_rel32(.ne));
            const next_pos = self.a.pos();
            for (skips.items) |p| self.a.patch_rel32(p, next_pos);
        }
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        const done_pos = self.a.pos();
        for (fails.items) |p| self.a.patch_rel32(p, done_pos);
        try self.a.pop_r(.r13);
        try self.a.pop_r(.r12);
        try self.a.pop_r(.rbx);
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
            try self.a.mov_rr64(.rax, .r13);
            if (gm != std.math.maxInt(u64)) try self.emit_alu_u64_imm(.and_op, .rax, gm);
            if (gv == 0) {
                try self.a.test_rr64(.rax, .rax);
            } else {
                try self.emit_cmp_u64_imm(.rax, gv);
            }
            try skips.append(self.gpa, try self.a.jcc_rel32(.ne));
        } else if (gv != 0) {
            try skips.append(self.gpa, try self.a.jmp_rel32());
        }
        const kp = br.write_keep[0];
        const st = br.write_set[0];
        if (kp == 0) {
            try self.a.mov_ri64(.rax, st);
        } else {
            try self.a.mov_rr64(.rax, .r13);
            if (kp != std.math.maxInt(u64)) try self.emit_alu_u64_imm(.and_op, .rax, kp);
            if (st != 0) try self.emit_alu_u64_imm(.or_op, .rax, st);
        }
        try self.a.mov_mr64(.rbx, off_os, .rax);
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
        try self.a.push_r(.rbx);
        try self.a.push_r(.r12);
        try self.a.alu_ri64(.sub, .rsp, 8);
        try self.a.mov_rr64(.rbx, .rdi);
        try self.a.mov_rm64(.r12, .rbx, off_cur);
        var skips: std.ArrayList(u32) = .empty;
        defer skips.deinit(self.gpa);
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);
        try self.emit_compact_guards_fail(.r12, dr.compact_start, dr.compact_len, &skips);
        for (prog.rule_guards[dr.slow_start..][0..dr.slow_len]) |fp| {
            try self.emit_fast_pred_inline(.r12, fp, &bails);
            try self.a.test_rr32(.rax, .rax);
            try skips.append(self.gpa, try self.a.jcc_rel32(.e));
        }
        try self.emit_write_base_os(dr.rule.write_keep, dr.rule.write_set);
        for (prog.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
            try self.emit_rule_update(u, &bails);
        }
        try self.emit_call_cand_rule(dr.rule.action_id, dr.rule.check_inv_mask);
        const j_ret = try self.a.jmp_rel32();
        const skip_pos = self.a.pos();
        for (skips.items) |p| self.a.patch_rel32(p, skip_pos);
        try self.a.alu_rr32(.xor_op, .rax, .rax);
        const j_ret2 = try self.a.jmp_rel32();
        const bail_pos = self.a.pos();
        for (bails.items) |p| self.a.patch_rel32(p, bail_pos);
        try self.a.mov_ri32(.rax, emit.status_bail);
        const end_pos = self.a.pos();
        self.a.patch_rel32(j_ret, end_pos);
        self.a.patch_rel32(j_ret2, end_pos);
        try self.a.alu_ri64(.add, .rsp, 8);
        try self.a.pop_r(.r12);
        try self.a.pop_r(.rbx);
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
                    try self.emit_fast_pred_inline(.r12, cond, bails);
                    try self.a.test_rr32(.rax, .rax);
                    const j_no = try self.a.jcc_rel32(.e);
                    try self.emit_update_val(fu.field, fu.yes, bails);
                    const j_end = try self.a.jmp_rel32();
                    self.a.patch_rel32(j_no, self.a.pos());
                    try self.emit_update_val(fu.field, fu.no, bails);
                    self.a.patch_rel32(j_end, self.a.pos());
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
        try self.emit_fast_pred_inline(.r12, cw.condition, bails);
        try self.a.test_rr32(.rax, .rax);
        const j_no = try self.a.jcc_rel32(.e);
        try self.emit_masked_os_write(cw.mask, cw.yes_keep, cw.yes_set);
        const j_end = try self.a.jmp_rel32();
        self.a.patch_rel32(j_no, self.a.pos());
        try self.emit_masked_os_write(cw.mask, cw.no_keep, cw.no_set);
        self.a.patch_rel32(j_end, self.a.pos());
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
            try self.a.mov_rm64(.r8, .rbx, off_os + d);
            try self.emit_alu_u64_imm(.and_op, .r8, ~mask[ln]);
            try self.a.mov_rm64(.rax, .r12, d);
            try self.emit_alu_u64_imm(.and_op, .rax, keep[ln]);
            if (set[ln] != 0) try self.emit_alu_u64_imm(.or_op, .rax, set[ln]);
            try self.a.alu_rr64(.or_op, .r8, .rax);
            try self.a.mov_mr64(.rbx, off_os + d, .r8);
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
        assert(kb >= 32 and self.lanes >= 1);
        if (uv == .keep) return;
        if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) {
            try bails.append(self.gpa, try self.a.jmp_rel32());
            return;
        }
        switch (uv) {
            .keep => {},
            .constant => |cval| {
                if (cval > ir.mask64(f.width)) {
                    try bails.append(self.gpa, try self.a.jmp_rel32());
                    return;
                }
                try self.a.mov_ri64(.rax, cval);
                try self.emit_setf_os(f.offset, f.width, .rax);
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
        assert(f.width <= 64 and kb >= 32);
        if (src.width > 64 or src.offset > kb or src.width > kb - src.offset) {
            try bails.append(self.gpa, try self.a.jmp_rel32());
            return;
        }
        const limit = @min(f.max_code, ir.mask64(f.width));
        if (is_copy) {
            const same = if (src.int_base) |a|
                (if (f.int_base) |b| a == b else false)
            else
                f.int_base == null;
            if (same) {
                try self.emit_gf(.r12, src.offset, src.width, .rax, .rcx);
                if (limit < std.math.maxInt(u64)) {
                    try self.emit_cmp_u64_imm(.rax, limit);
                    try bails.append(self.gpa, try self.a.jcc_rel32(.a));
                }
                try self.emit_setf_os(f.offset, f.width, .rax);
                return;
            }
        }
        const sb = src.int_base orelse {
            try bails.append(self.gpa, try self.a.jmp_rel32());
            return;
        };
        const fb = f.int_base orelse {
            try bails.append(self.gpa, try self.a.jmp_rel32());
            return;
        };
        if (f.max_code > std.math.maxInt(i64) or src.width >= 63) {
            try bails.append(self.gpa, try self.a.jmp_rel32());
            return;
        }
        try self.emit_gf(.r12, src.offset, src.width, .rax, .rcx);
        if (is_copy and src.max_code < ir.mask64(src.width)) {
            try self.emit_cmp_u64_imm(.rax, src.max_code);
            try bails.append(self.gpa, try self.a.jcc_rel32(.a));
        }
        const bias: i64 = @as(i64, sb) + @as(i64, step) - @as(i64, fb);
        if (bias != 0) try self.emit_alu_u64_imm(.add, .rax, @bitCast(bias));
        try self.emit_cmp_u64_imm(.rax, limit);
        try bails.append(self.gpa, try self.a.jcc_rel32(.a));
        try self.emit_setf_os(f.offset, f.width, .rax);
    }

    // ---------------------------------------------------------------- native sym canonicalizer

    const SymRegs = struct {
        active: usize,
        state_in_regs: bool,
        best: [4]Reg,
        cand: [4]Reg,
        state: [4]Reg,
        saved: [6]Reg,
        saved_len: usize,

        fn for_active(active: usize) SymRegs {
            assert(active >= 1 and active <= 4);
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

    fn emit_sym_load_state(self: *Compiler, regs: SymRegs, dst: Reg, ln: usize) Error!void {
        assert(ln < regs.active);
        assert(dst != .rdi and dst != .rsi and dst != .rdx);
        if (regs.state_in_regs) {
            try self.a.mov_rr64(dst, regs.state[ln]);
        } else {
            try self.a.mov_rm64(dst, .rdi, @intCast(ln * 8));
        }
    }

    fn emit_sym_mask_low(self: *Compiler, dst: Reg, width: u8) Error!void {
        assert(width >= 1 and width <= 63);
        assert(dst != .rcx);
        if (width <= 31) {
            const mask: u32 = @intCast(ir.mask64(width));
            try self.a.alu_ri32(.and_op, dst, @intCast(mask));
        } else if (width == 32) {
            try self.a.mov_rr32(dst, dst);
        } else {
            try self.a.mov_ri64(.rcx, ir.mask64(width));
            try self.a.alu_rr64(.and_op, dst, .rcx);
        }
    }

    fn emit_sym_extract(self: *Compiler, regs: SymRegs, dst: Reg, off: u16, width: u8) Error!void {
        assert(width >= 1 and width <= 64 and dst != .rcx);
        assert(@as(u32, off) + width <= regs.active * 64);
        const ln: usize = off >> 6;
        const sh: u6 = @truncate(off);
        try self.emit_sym_load_state(regs, dst, ln);
        if (@as(u32, sh) + width <= 64) {
            if (sh > 0) try self.a.shift_ri64(.shr, dst, sh);
            if (@as(u32, sh) + width < 64) try self.emit_sym_mask_low(dst, width);
        } else {
            assert(sh > 0);
            const lo_bits: u6 = @intCast(64 - @as(u32, sh));
            try self.a.shift_ri64(.shr, dst, sh);
            try self.emit_sym_load_state(regs, .rcx, ln + 1);
            try self.a.shift_ri64(.shl, .rcx, lo_bits);
            try self.a.alu_rr64(.or_op, dst, .rcx);
            if (width < 64) try self.emit_sym_mask_low(dst, width);
        }
    }

    fn emit_sym_insert(self: *Compiler, regs: SymRegs, off: u16, width: u8, val: Reg) Error!void {
        assert(width >= 1 and width <= 64 and val != .rcx);
        assert(@as(u32, off) + width <= regs.active * 64);
        const ln: usize = off >> 6;
        const sh: u6 = @truncate(off);
        if (@as(u32, sh) + width <= 64) {
            if (width == 64) {
                try self.a.mov_rr64(regs.cand[ln], val);
            } else if (sh == 0) {
                try self.a.alu_rr64(.or_op, regs.cand[ln], val);
            } else {
                try self.a.mov_rr64(.rcx, val);
                try self.a.shift_ri64(.shl, .rcx, sh);
                try self.a.alu_rr64(.or_op, regs.cand[ln], .rcx);
            }
        } else {
            assert(sh > 0);
            const lo_bits: u6 = @intCast(64 - @as(u32, sh));
            try self.a.mov_rr64(.rcx, val);
            try self.a.shift_ri64(.shl, .rcx, sh);
            try self.a.alu_rr64(.or_op, regs.cand[ln], .rcx);
            try self.a.mov_rr64(.rcx, val);
            try self.a.shift_ri64(.shr, .rcx, lo_bits);
            try self.a.alu_rr64(.or_op, regs.cand[ln + 1], .rcx);
        }
    }

    fn emit_sym_leaf(
        self: *Compiler,
        regs: SymRegs,
        sym: *const jrt.JitSym,
        instr: jrt.SymInstr,
        shift: u16,
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(shift < regs.active * 64);
        switch (instr) {
            .copy_field => |cf| {
                try self.emit_sym_extract(regs, .rax, cf.src_off + shift, cf.width);
                try self.emit_sym_insert(regs, cf.dst_off + shift, cf.width, .rax);
            },
            .map_enum => |me| {
                try self.emit_sym_extract(regs, .rax, me.src_off + shift, me.width);
                const full = me.width < 16 and
                    @as(u32, me.domain_len) == (@as(u32, 1) << @intCast(me.width));
                if (!full) {
                    try self.emit_cmp_u64_imm(.rax, me.domain_len);
                    try bails.append(self.gpa, try self.a.jcc_rel32(.ae));
                }
                const byte_off: u64 = @as(u64, me.table_start) * 2;
                if (std.math.cast(i32, byte_off)) |disp| {
                    try self.a.mov_rm16_zx_sib(.rax, .rdx, .rax, 1, disp);
                } else {
                    try self.a.mov_ri64(.rcx, byte_off);
                    try self.a.alu_rr64(.add, .rcx, .rdx);
                    try self.a.mov_rm16_zx_sib(.rax, .rcx, .rax, 1, 0);
                }
                try self.emit_sym_insert(regs, me.dst_off + shift, me.width, .rax);
            },
            .map_subset => |ms| {
                try self.emit_sym_extract(regs, .rax, ms.src_off + shift, ms.len);
                for (0..ms.len) |b| {
                    const db: u16 = sym.maps[ms.map_start + b] + shift;
                    const dst_ln: usize = db >> 6;
                    const dst_bit: u6 = @truncate(db);
                    try self.a.mov_rr64(.rcx, .rax);
                    if (dst_bit >= b) {
                        const mask: u32 = @as(u32, 1) << @intCast(b);
                        try self.a.alu_ri32(.and_op, .rcx, @bitCast(mask));
                        if (dst_bit > b) {
                            try self.a.shift_ri64(.shl, .rcx, @intCast(dst_bit - b));
                        }
                    } else {
                        try self.a.shift_ri64(.shr, .rcx, @intCast(b - dst_bit));
                        const mask: u32 = @as(u32, 1) << @intCast(dst_bit);
                        try self.a.alu_ri32(.and_op, .rcx, @bitCast(mask));
                    }
                    try self.a.alu_rr64(.or_op, regs.cand[dst_ln], .rcx);
                }
            },
            .map_wide_subset, .map_seq => unreachable,
        }
        assert(self.a.pos() > 0);
    }

    fn emit_sym_seq(
        self: *Compiler,
        regs: SymRegs,
        sym: *const jrt.JitSym,
        sq: @FieldType(jrt.SymInstr, "map_seq"),
        bails: *std.ArrayList(u32),
    ) Error!void {
        assert(sq.capacity <= 16);
        if (sq.len_width == 0) return;
        try self.emit_sym_extract(regs, .r8, sq.src_len_off, sq.len_width);
        const full_len = sq.len_width < 16 and
            (@as(u32, sq.capacity) + 1) == (@as(u32, 1) << @intCast(sq.len_width));
        if (!full_len) {
            try self.emit_cmp_u64_imm(.r8, sq.capacity);
            try bails.append(self.gpa, try self.a.jcc_rel32(.a));
        }
        try self.emit_sym_insert(regs, sq.dst_len_off, sq.len_width, .r8);
        const body = sym.seq_body[sq.body_start..][0..sq.body_len];
        var exits: [16]u32 = undefined;
        var n_exits: usize = 0;
        for (0..sq.capacity) |idx| {
            if (idx == 0) {
                try self.a.test_rr64(.r8, .r8);
                exits[n_exits] = try self.a.jcc_rel32(.e);
            } else {
                try self.a.alu_ri64(.cmp, .r8, @intCast(idx));
                exits[n_exits] = try self.a.jcc_rel32(.be);
            }
            n_exits += 1;
            const sh: u16 = @intCast(idx * @as(usize, sq.stride));
            for (body) |bi| try self.emit_sym_leaf(regs, sym, bi, sh, bails);
        }
        const done = self.a.pos();
        for (exits[0..n_exits]) |ex| self.a.patch_rel32(ex, done);
        assert(n_exits == sq.capacity);
    }

    fn emit_sym_min_update(self: *Compiler, regs: SymRegs) Error!void {
        assert(regs.active >= 1 and regs.active <= 4);
        if (regs.active == 1) {
            try self.a.alu_rr64(.cmp, regs.cand[0], regs.best[0]);
            try self.a.cmovcc64(.b, regs.best[0], regs.cand[0]);
            assert(self.a.pos() > 0);
            return;
        }
        var takes: [4]u32 = undefined;
        var n_takes: usize = 0;
        var skips: [4]u32 = undefined;
        var n_skips: usize = 0;
        var ln: usize = regs.active;
        while (ln > 1) {
            ln -= 1;
            try self.a.alu_rr64(.cmp, regs.cand[ln], regs.best[ln]);
            takes[n_takes] = try self.a.jcc_rel32(.b);
            n_takes += 1;
            skips[n_skips] = try self.a.jcc_rel32(.a);
            n_skips += 1;
        }
        try self.a.alu_rr64(.cmp, regs.cand[0], regs.best[0]);
        skips[n_skips] = try self.a.jcc_rel32(.ae);
        n_skips += 1;
        const take_pos = self.a.pos();
        for (takes[0..n_takes]) |tp| self.a.patch_rel32(tp, take_pos);
        for (0..regs.active) |i| try self.a.mov_rr64(regs.best[i], regs.cand[i]);
        const done_pos = self.a.pos();
        for (skips[0..n_skips]) |sp| self.a.patch_rel32(sp, done_pos);
        assert(n_skips == regs.active);
    }

    fn emit_sym_init_cand(self: *Compiler, regs: SymRegs, inv: *const [8]u64) Error!void {
        assert(regs.active >= 1 and regs.active <= 4);
        for (0..regs.active) |i| {
            const m = inv[i];
            if (m == 0) {
                try self.a.alu_rr32(.xor_op, regs.cand[i], regs.cand[i]);
            } else if (m == std.math.maxInt(u64)) {
                try self.emit_sym_load_state(regs, regs.cand[i], i);
            } else {
                try self.emit_sym_load_state(regs, regs.cand[i], i);
                const sm: i64 = @bitCast(m);
                if (std.math.cast(i32, sm)) |imm| {
                    try self.a.alu_ri64(.and_op, regs.cand[i], imm);
                } else {
                    try self.a.mov_ri64(.rax, m);
                    try self.a.alu_rr64(.and_op, regs.cand[i], .rax);
                }
            }
        }
        assert(self.a.pos() > 0);
    }

    fn emit_sym_epilogue(self: *Compiler, regs: SymRegs) Error!void {
        assert(regs.saved_len <= regs.saved.len);
        var i = regs.saved_len;
        while (i > 0) {
            i -= 1;
            try self.a.pop_r(regs.saved[i]);
        }
        try self.a.ret();
        assert(self.a.pos() > 0);
    }

    /// Emits a SysV AMD64 `SymCanonFn(state=rdi, out=rsi, maps=rdx) -> eax` for `L <= 4`.
    pub fn compile_sym_canon(self: *Compiler, sym: *const jrt.JitSym) Error!?u32 {
        assert(self.lanes >= 1 and self.lanes <= 8);
        if (self.lanes > 4) return null;
        const active: usize = @min(
            @as(usize, self.lanes),
            @max(@as(usize, 1), (self.prog.total_bits + 63) / 64),
        );
        if (!common.sym_plan_jittable(sym, active)) return null;

        const regs = SymRegs.for_active(active);
        const start = self.a.pos();
        for (regs.saved[0..regs.saved_len]) |r| try self.a.push_r(r);
        for (0..active) |i| {
            if (regs.state_in_regs) {
                try self.a.mov_rm64(regs.state[i], .rdi, @intCast(i * 8));
                try self.a.mov_rr64(regs.best[i], regs.state[i]);
            } else {
                try self.a.mov_rm64(regs.best[i], .rdi, @intCast(i * 8));
            }
        }
        var bails: std.ArrayList(u32) = .empty;
        defer bails.deinit(self.gpa);
        for (0..sym.perm_count) |p| {
            try self.emit_sym_init_cand(regs, &sym.perm_inv[p]);
            const r = sym.perm_ranges[p];
            for (sym.instrs[r.start..][0..r.len]) |instr| {
                if (instr == .map_seq) {
                    try self.emit_sym_seq(regs, sym, instr.map_seq, &bails);
                } else {
                    try self.emit_sym_leaf(regs, sym, instr, 0, &bails);
                }
            }
            try self.emit_sym_min_update(regs);
        }
        for (0..active) |i| try self.a.mov_mr64(.rsi, @intCast(i * 8), regs.best[i]);
        if (active < self.lanes) {
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            for (active..self.lanes) |i| try self.a.mov_mr64(.rsi, @intCast(i * 8), .rax);
        }
        try self.a.mov_ri32(.rax, 1);
        try self.emit_sym_epilogue(regs);
        if (bails.items.len > 0) {
            const bail_pos = self.a.pos();
            for (bails.items) |bp| self.a.patch_rel32(bp, bail_pos);
            try self.a.alu_rr32(.xor_op, .rax, .rax);
            try self.emit_sym_epilogue(regs);
        }
        assert(self.a.pos() > start);
        return start;
    }
};

fn host_has_popcnt() bool {
    assert(supported);
    if (comptime builtin.target.cpu.arch != .x86_64) return false;
    if (comptime builtin.cpu.has(.x86, .popcnt)) return true;
    var ecx: u32 = undefined;
    asm volatile ("cpuid"
        : [_] "={ecx}" (ecx),
        : [_] "{eax}" (@as(u32, 1)),
        : .{ .eax = true, .ebx = true, .edx = true });
    const has = (ecx & (@as(u32, 1) << 23)) != 0;
    assert(@intFromBool(has) <= 1);
    return has;
}

fn invert_cc(cc: x64.Cc) x64.Cc {
    const raw: u4 = @backingInt(cc);
    assert(raw != 0xA and raw != 0xB);
    return @fromBackingInt(@intCast(raw ^ 1));
}

fn cmp_cc(cmp: ir.IntCmp) x64.Cc {
    assert(@backingInt(cmp) <= @backingInt(ir.IntCmp.ge));
    return switch (cmp) {
        .eq => .e,
        .ne => .ne,
        .lt => .l,
        .le => .le,
        .gt => .g,
        .ge => .ge,
    };
}

fn ucmp_cc(cmp: ir.IntCmp) x64.Cc {
    assert(@backingInt(cmp) <= @backingInt(ir.IntCmp.ge));
    return switch (cmp) {
        .eq => .e,
        .ne => .ne,
        .lt => .b,
        .le => .be,
        .gt => .a,
        .ge => .ae,
    };
}

fn analyze_tape(t: *TapeCtx) Error!void {
    assert(t.ops.len > 0 and t.entry <= t.ops.len);
    @memset(t.in_h, -1);
    t.in_h[t.entry] = 0;
    for (t.ops[t.entry..], t.entry..) |op, i| {
        const h = t.in_h[i];
        if (h < 0) continue;
        if (h > t.max_h) t.max_h = h;
        const e = common.stack_effect(op);
        if (h < e.pop) return error.Unsupported;
        const nh = h - @as(i32, e.pop) + @as(i32, e.push);
        if (nh > max_stack) return error.Unsupported;
        if (nh > t.max_h) t.max_h = nh;
        switch (op) {
            .jump => |tgt| {
                if (tgt <= i or tgt > t.ops.len) return error.Unsupported;
                try common.merge_h(t, tgt, nh);
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (tgt <= i or tgt > t.ops.len) return error.Unsupported;
                try common.merge_h(t, tgt, nh);
                try common.merge_h(t, @intCast(i + 1), nh);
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
            else => try common.merge_h(t, @intCast(i + 1), nh),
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

test "gpu_jit_x64: inline popcnt, lea-rip, jump table, bsearch, and 2-reg TOS cache encodings" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{
        .name = "x",
        .offset = 0,
        .width = 8,
    }};
    const ops = [_]GpuOp{
        .{ .push = 10 },
        .{ .push = 20 },
        .int_add,
        .set_card,
    };
    const prog = common.test_prog(
        "Test",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &ops,
    );

    var c: Compiler = .{
        .gpa = gpa,
        .prog = &prog,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c.deinit();

    // 1. Hardware popcnt exact encodings.
    try c.emit_popcnt64(.rax, .rax);
    try testing.expectEqualSlices(u8, &.{ 0xF3, 0x48, 0x0F, 0xB8, 0xC0 }, c.a.buf.items);
    c.a.buf.clearRetainingCapacity();
    try c.emit_popcnt64(.r10, .r11);
    try testing.expectEqualSlices(u8, &.{ 0xF3, 0x4D, 0x0F, 0xB8, 0xD3 }, c.a.buf.items);

    // 2. RIP-relative LEA encoding + patching.
    c.a.buf.clearRetainingCapacity();
    const lp = try c.emit_lea_rip(.rcx);
    try c.a.mov_rm32_sib(.rax, .rcx, .rax, 2, 0);
    try c.a.alu_rr64(.add, .rax, .rcx);
    try c.a.jmp_r(.rax);
    c.a.patch_rel32(lp, c.a.pos());
    const want_lea = [_]u8{ 0x48, 0x8D, 0x0D, 0x08, 0x00, 0x00, 0x00 };
    try testing.expectEqualSlices(u8, &want_lea, c.a.buf.items[0..7]);

    // 3. Inline set_card with hardware popcnt emits 0xF3 0x48 0x0F 0xB8 0xC0 and no call.
    c.a.buf.clearRetainingCapacity();
    var in_h = [_]i32{ 0, 1, 2, 1, 1 };
    var pc_pos = [_]u32{ 0, 0, 0, 0, 0 };
    const is_tgt = [_]bool{ false, false, false, false, false };
    var t: TapeCtx = .{
        .ops = &ops,
        .in_h = &in_h,
        .pc_pos = &pc_pos,
        .is_target = &is_tgt,
        .is_action = false,
    };
    defer t.bail_patches.deinit(gpa);
    defer t.done_patches.deinit(gpa);
    defer t.jmp_patches.deinit(gpa);
    try c.emit_tape_body(&t);
    const popcnt_seq = [_]u8{ 0xF3, 0x48, 0x0F, 0xB8, 0xC0 };
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items, &popcnt_seq) != null);
    // Final slot 0 remains cached in r10/r11 (zero stack spills across push+push+add+set_card).
    try testing.expect(t.cache_slot[0] == 0 or t.cache_slot[1] == 0);

    // 4. SWAR fallback emits non-empty inline sequence (no indirect call `ff d3`).
    c.a.buf.clearRetainingCapacity();
    c.has_popcnt = false;
    t.cache_slot = .{ -1, -1 };
    try c.emit_op(&t, .set_card, 1);
    try testing.expect(c.a.buf.items.len > 30);
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items, &.{ 0xFF, 0xD3 }) == null);

    // 5. Dense jump table vs sparse binary search dispatch.
    c.a.buf.clearRetainingCapacity();
    try c.a.ret(); // dummy target at offset 0
    const act_offs = [_]u32{ 0, 0, 0, 0, 0 };
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(gpa);
    const dense = [_]ValCase{
        .{ .val = 2, .lo = 0, .hi = 1 },
        .{ .val = 3, .lo = 1, .hi = 2 },
        .{ .val = 4, .lo = 2, .hi = 3 },
        .{ .val = 5, .lo = 3, .hi = 4 },
        .{ .val = 6, .lo = 0, .hi = 1 },
        .{ .val = 7, .lo = 1, .hi = 2 },
        .{ .val = 8, .lo = 2, .hi = 3 },
        .{ .val = 9, .lo = 3, .hi = 4 },
        .{ .val = 10, .lo = 0, .hi = 1 },
        .{ .val = 11, .lo = 1, .hi = 2 },
        .{ .val = 12, .lo = 2, .hi = 3 },
        .{ .val = 13, .lo = 3, .hi = 4 },
    };
    const before_jt = c.a.pos();
    try c.emit_val_dispatch(&act_offs, &dense, &fails);
    // Dense jump table emits `lea rcx, [rip + disp32]` (`48 8d 0d`) + `jmp rax` (`ff e0`).
    const jt_code = c.a.buf.items[before_jt..];
    try testing.expect(std.mem.indexOf(u8, jt_code, &.{ 0x48, 0x8D, 0x0D }) != null);
    try testing.expect(std.mem.indexOf(u8, jt_code, &.{ 0xFF, 0xE0 }) != null);

    const sparse = [_]ValCase{
        .{ .val = 1, .lo = 0, .hi = 1 },
        .{ .val = 1000, .lo = 1, .hi = 2 },
        .{ .val = 2000, .lo = 2, .hi = 3 },
        .{ .val = 3000, .lo = 3, .hi = 4 },
        .{ .val = 4000, .lo = 4, .hi = 5 },
        .{ .val = 5000, .lo = 0, .hi = 1 },
        .{ .val = 6000, .lo = 1, .hi = 2 },
        .{ .val = 7000, .lo = 2, .hi = 3 },
        .{ .val = 8000, .lo = 3, .hi = 4 },
        .{ .val = 9000, .lo = 4, .hi = 5 },
        .{ .val = 10000, .lo = 0, .hi = 1 },
        .{ .val = 11000, .lo = 1, .hi = 2 },
    };
    const before_bs = c.a.pos();
    try c.emit_val_dispatch(&act_offs, &sparse, &fails);
    // Sparse binary search uses `jae` (`0f 83`) and no jump table (`ff e0`).
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items[before_bs..], &.{ 0x0F, 0x83 }) != null);
    try testing.expect(std.mem.indexOf(u8, c.a.buf.items[before_bs..], &.{ 0xFF, 0xE0 }) == null);

    // 6. Exercise full compile_pred, compile_action, and guard_mask/field_eq dispatch runs.
    const act_ops = [_]GpuOp{
        .{ .read_field = .{
            .field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 },
            .source = .current,
        } },
        .{ .push = 1 },
        .int_add,
        .{ .push = 2 },
        .int_sub,
        .{ .push = 0 },
        .{ .int_cmp = .ge },
        .bool_not,
        .{ .jump_if_true = 13 },
        .{ .push = 3 },
        .{ .store_local = 0 },
        .{ .load_local = 0 },
        .{ .assign_field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 } },
        .emit_state,
    };
    var prog2 = prog;
    prog2.ops = &act_ops;
    var c2: Compiler = .{
        .gpa = gpa,
        .prog = &prog2,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c2.deinit();
    const a_off = try c2.compile_action(.{
        .ops = .{ .start = 0, .len = act_ops.len },
        .action_id = 0,
    }, .none);
    const gm_offs = [_]u32{
        a_off, a_off, a_off, a_off, a_off, a_off,
        a_off, a_off, a_off, a_off, a_off, a_off,
    };
    const m_hi: WordVal = .{ 0xF0, 0, 0, 0, 0, 0, 0, 0 };
    const gm_guards = [_]LeadingGuard{
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x00, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x10, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x20, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x30, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x40, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x50, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x60, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x70, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x80, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0x90, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0xA0, 0, 0, 0, 0, 0, 0, 0 } } },
        .{ .guard_mask = .{ .mask = m_hi, .val = .{ 0xB0, 0, 0, 0, 0, 0, 0, 0 } } },
    };
    const exp_off = try c2.compile_expand_all(null, &.{}, &gm_offs, &gm_guards);
    try testing.expect(exp_off > a_off);
    // Single-lane contiguous guard_mask run of 12 values compiles to an O(1) jump table.
    const exp_code = c2.a.buf.items[exp_off..];
    try testing.expect(std.mem.indexOf(u8, exp_code, &.{ 0x48, 0x8D, 0x0D }) != null);
    try testing.expect(std.mem.indexOf(u8, exp_code, &.{ 0xFF, 0xE0 }) != null);
    if (comptime supported) {
        _ = host_has_popcnt();
        _ = &compile;
    }

    // 7. Verify SWAR formula bit-for-bit against `@popCount`.
    const samples = [_]u64{
        0,
        1,
        0x8000_0000_0000_0000,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0123_4567_89AB_CDEF,
        std.math.maxInt(u64),
    };
    for (samples) |v0| {
        var v = v0 -% ((v0 >> 1) & 0x5555_5555_5555_5555);
        v = (v & 0x3333_3333_3333_3333) +% ((v >> 2) & 0x3333_3333_3333_3333);
        v = (v +% (v >> 4)) & 0x0f0f_0f0f_0f0f_0f0f;
        const swar = (v *% 0x0101_0101_0101_0101) >> 56;
        try testing.expectEqual(@as(u64, @popCount(v0)), swar);
    }
}

test "gpu_jit_x64: emit_emit_state skips emit_count when mult == 0" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 4 }};
    const act_ops = [_]GpuOp{
        .{ .push = 0 },
        .{ .assign_field = .{ .offset = 0, .width = 4, .max_code = 10, .int_base = 0 } },
        .{ .push = 0 },
        .emit_state_mult,
    };
    const prog = common.test_prog(
        "MultZero",
        .w64,
        4,
        .{ 0xf, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &act_ops,
    );
    var c: Compiler = .{
        .gpa = gpa,
        .prog = &prog,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c.deinit();
    const off = try c.compile_action(.{
        .ops = .{ .start = 0, .len = act_ops.len },
        .action_id = 0,
    }, .none);
    const code = c.a.buf.items[off..];
    // Must test r8, r8 (`4D 85 C0`) and branch `je rel32` (`0F 84`) over emit + emit_count++.
    const test_r8 = [_]u8{ 0x4D, 0x85, 0xC0, 0x0F, 0x84 };
    try testing.expect(std.mem.indexOf(u8, code, &test_r8) != null);
}

test "gpu_jit_x64: compile_sym_canon encodes lanes 1..4, composite ops, |G|=2/6/24, and bail" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};

    // Composite symmetry instructions: enum, subset, seq (enum body), cross-lane copy, full enum.
    const maps_arr = [_]u16{
        2, 0, 1, // 0..3: 3-val enum perm
        4, 2, 3, // 3..6: 3-bit subset dst bit offsets
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, // 6..22: 16-val full enum
    };
    const seq_body = [_]jrt.SymInstr{
        .{ .map_enum = .{
            .src_off = 10,
            .dst_off = 10,
            .width = 2,
            .table_start = 0,
            .domain_len = 3,
        } },
    };
    const instrs_1 = [_]jrt.SymInstr{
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
    };
    const instrs_multi = [_]jrt.SymInstr{
        instrs_1[0],
        instrs_1[1],
        instrs_1[2],
        .{ .copy_field = .{ .src_off = 62, .dst_off = 68, .width = 4 } },
        .{ .map_enum = .{
            .src_off = 68,
            .dst_off = 62,
            .width = 4,
            .table_start = 6,
            .domain_len = 16,
        } },
    };

    const Case = struct {
        wk: ir.WordKind,
        bits: u32,
        lanes: u8,
        perms: u8,
        multi: bool,
    };
    const cases = [_]Case{
        .{ .wk = .w64, .bits = 20, .lanes = 1, .perms = 1, .multi = false },
        .{ .wk = .w64, .bits = 20, .lanes = 1, .perms = 5, .multi = false },
        .{ .wk = .w128, .bits = 100, .lanes = 2, .perms = 5, .multi = true },
        .{ .wk = .w256, .bits = 140, .lanes = 4, .perms = 23, .multi = true },
        .{ .wk = .w256, .bits = 250, .lanes = 4, .perms = 23, .multi = true },
    };

    for (cases) |tc| {
        const sl: []const jrt.SymInstr = if (tc.multi) &instrs_multi else &instrs_1;
        var sym: jrt.JitSym = .{
            .perm_count = tc.perms,
            .perm_inv = @splat(@splat(0)),
            .perm_ranges = @splat(.{}),
            .instrs = sl,
            .seq_body = &seq_body,
            .maps = &maps_arr,
        };
        for (0..tc.perms) |p| {
            sym.perm_inv[p][0] = 0b111 << 5;
            if (tc.bits > 192) sym.perm_inv[p][3] = 0x1234_5678_9ABC_DEF0;
            sym.perm_ranges[p] = .{ .start = 0, .len = @intCast(sl.len) };
        }
        const prog = common.test_prog(
            "SymX64",
            tc.wk,
            tc.bits,
            .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
            &dummy_vars,
            &.{},
        );
        var c: Compiler = .{
            .gpa = gpa,
            .prog = &prog,
            .lanes = tc.lanes,
            .has_popcnt = true,
            .a = Asm.init(gpa),
        };
        defer c.deinit();
        const off = (try c.compile_sym_canon(&sym)) orelse return error.TestUnexpectedResult;
        const code = c.a.buf.items[off..];
        try testing.expect(code.len > 32);
        try testing.expectEqual(@as(u8, 0xC3), code[code.len - 1]); // ends with ret
        // Uses `movzx eax, word [rdx + rax*2 ...]` (`0F B7`) for enum table lookup.
        try testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0xB7 }) != null);
        if (tc.lanes == 1) {
            // Single-lane leaf: uses `cmovb r9, r10` (`4D 0F 42 CA`) and zero callee-saved push.
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x4D, 0x0F, 0x42, 0xCA }) != null);
            try testing.expect(code[0] != 0x53); // no `push rbx`
        } else {
            // Multi-lane: pushes rbx (`53`) and uses unsigned `jb`/`ja`/`jae`.
            try testing.expectEqual(@as(u8, 0x53), code[0]);
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0x82 }) != null);
            try testing.expect(std.mem.indexOf(u8, code, &.{ 0x0F, 0x83 }) != null);
        }
    }

    // Lanes > 4 and map_wide_subset must cleanly decline (`null`) to fall back to interpreter.
    var sym_wide: jrt.JitSym = .{
        .perm_count = 1,
        .perm_inv = @splat(@splat(0)),
        .perm_ranges = @splat(.{}),
        .instrs = &.{.{ .map_wide_subset = .{ .src_off = 0, .len = 64, .map_start = 0 } }},
        .seq_body = &.{},
        .maps = &maps_arr,
    };
    sym_wide.perm_ranges[0] = .{ .start = 0, .len = 1 };
    const prog_w512 = common.test_prog(
        "SymWide",
        .w512,
        300,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &.{},
    );
    var c_w512: Compiler = .{
        .gpa = gpa,
        .prog = &prog_w512,
        .lanes = 8,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c_w512.deinit();
    try testing.expectEqual(@as(?u32, null), try c_w512.compile_sym_canon(&sym_wide));
    var prog_w64 = prog_w512;
    prog_w64.word_kind = .w64;
    prog_w64.total_bits = 60;
    var c_w64: Compiler = .{
        .gpa = gpa,
        .prog = &prog_w64,
        .lanes = 1,
        .has_popcnt = true,
        .a = Asm.init(gpa),
    };
    defer c_w64.deinit();
    try testing.expectEqual(@as(?u32, null), try c_w64.compile_sym_canon(&sym_wide));
}
