//! Native ARM64 (AArch64) JIT compiler for `general_ir` bytecode (macOS Apple Silicon & Linux).
//! Shares `jit_rt.zig` (`JitCtx`, `CodeBuf`, `exec_run`, Tier A/B C-ABI helpers) with `jit_x64`.
//! Exploits ARM64's 10 callee-saved registers (`x19..x28`) plus a 2-reg TOS cache (`w14`, `w15`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const packed_row = @import("packed_row.zig");
const general_ir = @import("general_ir.zig");
const a64 = @import("a64_asm.zig");
const rt = @import("jit_rt.zig");

const ValueId = value.ValueId;
const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const VmExec = general_ir.VmExec;
const LoopFrame = general_ir.LoopFrame;
const ChoicePoint = general_ir.ChoicePoint;
const JitCtx = rt.JitCtx;

pub const supported: bool = builtin.cpu.arch == .aarch64 and
    (builtin.os.tag == .macos or builtin.os.tag == .linux);
pub const exec_run = rt.exec_run;
const page_size: usize = rt.page_size;
const invalid_pc: u32 = rt.invalid_pc;
const invalid_u16: u16 = general_ir.invalid_u16;
const none: ValueId = value.none;

const small_int_base: u32 = rt.small_int_base;
const small_int_count: u32 = 2049;
const small_int_zero: u32 = small_int_base + 1024;
const domain_loop_flag: u8 = 0x80;

const tag_str_v: u8 = @intFromEnum(value.Tag.str_v);
const tag_model_v: u8 = @intFromEnum(value.Tag.model_v);
const tag_tuple: u8 = @intFromEnum(value.Tag.tuple);
const tag_record: u8 = @intFromEnum(value.Tag.record);
const tag_fcn: u8 = @intFromEnum(value.Tag.fcn);
const tag_set_enum: u8 = @intFromEnum(value.Tag.set_enum);
const tag_interval: u8 = @intFromEnum(value.Tag.interval);
const tag_any_set: u8 = @intFromEnum(value.Tag.any_set);

comptime {
    if (supported) {
        assert(@sizeOf(value.Entry) == 24);
        assert(@sizeOf(ValueId) == 4);
        assert(@offsetOf(std.ArrayList(u32), "items") == 0);
        assert(@sizeOf([]u32) == 16);
    }
}

const entry_off_tag: i32 = @intCast(@offsetOf(value.Entry, "tag"));
const entry_off_deep: i32 = @intCast(@offsetOf(value.Entry, "deep"));
const entry_off_n: i32 = @intCast(@offsetOf(value.Entry, "n"));
const entry_off_a: i32 = @intCast(@offsetOf(value.Entry, "a"));
const entry_off_b: i32 = @intCast(@offsetOf(value.Entry, "b"));
const entry_off_i: i32 = @intCast(@offsetOf(value.Entry, "i"));

const lf_size: i32 = @intCast(@sizeOf(LoopFrame));
const lf_off_intv: i32 = @intCast(@offsetOf(LoopFrame, "is_intv"));
const lf_off_bitset: i32 = @intCast(@offsetOf(LoopFrame, "is_bitset"));
const lf_off_pair: i32 = @intCast(@offsetOf(LoopFrame, "is_pair"));
const lf_off_seq: i32 = @intCast(@offsetOf(LoopFrame, "is_seq"));
const lf_off_seq_rev: i32 = @intCast(@offsetOf(LoopFrame, "is_seq_rev"));
const lf_off_fcn_dom: i32 = @intCast(@offsetOf(LoopFrame, "is_fcn_dom"));
const lf_off_rec_dom: i32 = @intCast(@offsetOf(LoopFrame, "is_rec_dom"));
const lf_off_forall: i32 = @intCast(@offsetOf(LoopFrame, "is_forall"));
const lf_off_slot: i32 = @intCast(@offsetOf(LoopFrame, "slot"));
const lf_off_arity: i32 = @intCast(@offsetOf(LoopFrame, "arity"));
const lf_off_cur_i: i32 = @intCast(@offsetOf(LoopFrame, "cur_i"));
const lf_off_hi_i: i32 = @intCast(@offsetOf(LoopFrame, "hi_i"));
const lf_off_set_c: i32 = @intCast(@offsetOf(LoopFrame, "set_c"));
const lf_off_idx: i32 = @intCast(@offsetOf(LoopFrame, "idx"));
const lf_off_len: i32 = @intCast(@offsetOf(LoopFrame, "len"));

const cp_size: i32 = @intCast(@sizeOf(ChoicePoint));
const cp_off_kind: i32 = @intCast(@offsetOf(ChoicePoint, "kind"));
const cp_off_alt: i32 = @intCast(@offsetOf(ChoicePoint, "alt_pc"));
const cp_off_trail: i32 = @intCast(@offsetOf(ChoicePoint, "trail_len"));
const cp_off_sp: i32 = @intCast(@offsetOf(ChoicePoint, "sp"));
const cp_off_lp: i32 = @intCast(@offsetOf(ChoicePoint, "lp"));
const cp_off_ep: i32 = @intCast(@offsetOf(ChoicePoint, "ep"));
const cp_off_bp: i32 = @intCast(@offsetOf(ChoicePoint, "bp"));
const cp_off_tp: i32 = @intCast(@offsetOf(ChoicePoint, "tp"));

const vm_off_cps: u32 = @intCast(@offsetOf(VmExec, "cps"));
const vm_off_call0: u32 = @intCast(@offsetOf(VmExec, "call0_vals"));
const vm_off_thunk_ret: u32 = @intCast(@offsetOf(VmExec, "thunk_ret"));

const al_off_ptr: i32 = 0;
const al_off_len: i32 = 8;
const al_off_cap: i32 = @intCast(@offsetOf(std.ArrayList(u32), "capacity"));
const lrc_off_rows: i32 = @intCast(@offsetOf(packed_row.LeafRangeCache, "rows"));
const lrc_row_size: i32 = @intCast(@sizeOf(std.ArrayList(u8)));

const off_cur: i32 = @intCast(@offsetOf(JitCtx, "cur_ptr"));
const off_sp: i32 = @intCast(@offsetOf(JitCtx, "sp_ptr"));
const off_loc: i32 = @intCast(@offsetOf(JitCtx, "locals_ptr"));
const off_gleaf: i32 = @intCast(@offsetOf(JitCtx, "global_leaf_vals"));
const off_pent: i32 = @intCast(@offsetOf(JitCtx, "perm_entries"));
const off_pids: i32 = @intCast(@offsetOf(JitCtx, "perm_ids"));
const off_cent: i32 = @intCast(@offsetOf(JitCtx, "curr_entries"));
const off_cids: i32 = @intCast(@offsetOf(JitCtx, "curr_ids"));
const off_sent: i32 = @intCast(@offsetOf(JitCtx, "scratch_entries"));
const off_sids: i32 = @intCast(@offsetOf(JitCtx, "scratch_ids"));
const off_clen: i32 = @intCast(@offsetOf(JitCtx, "curr_len"));
const off_nxtp: i32 = @intCast(@offsetOf(JitCtx, "nxt_packed"));
const off_nxtb: i32 = @intCast(@offsetOf(JitCtx, "nxt_buf"));
const off_nmask: i32 = @intCast(@offsetOf(JitCtx, "nxt_packed_mask"));
const off_nasg: i32 = @intCast(@offsetOf(JitCtx, "n_assigned"));
const off_cp: i32 = @intCast(@offsetOf(JitCtx, "cp"));
const off_lp: i32 = @intCast(@offsetOf(JitCtx, "lp"));
const off_bp: i32 = @intCast(@offsetOf(JitCtx, "bp"));
const off_ep: i32 = @intCast(@offsetOf(JitCtx, "ep"));
const off_tp: i32 = @intCast(@offsetOf(JitCtx, "tp"));
const off_otag: i32 = @intCast(@offsetOf(JitCtx, "outcome_tag"));
const off_oval: i32 = @intCast(@offsetOf(JitCtx, "outcome_val"));
const off_lbase: i32 = @intCast(@offsetOf(JitCtx, "local_base"));
const off_pdepth: i32 = @intCast(@offsetOf(JitCtx, "primed_depth"));
const off_steps: i32 = @intCast(@offsetOf(JitCtx, "steps_rem"));
const off_ncopied: i32 = @intCast(@offsetOf(JitCtx, "nxt_copied"));
const off_stride: i32 = @intCast(@offsetOf(JitCtx, "stride"));
const off_nvars: i32 = @intCast(@offsetOf(JitCtx, "n_vars"));
const off_actid: i32 = @intCast(@offsetOf(JitCtx, "action_id"));
const off_p2l_len: i32 = @intCast(@offsetOf(JitCtx, "p2l_len"));
const off_en_mode: i32 = @intCast(@offsetOf(JitCtx, "enabled_mode"));
const off_p2l_ptr: i32 = @intCast(@offsetOf(JitCtx, "p2l_ptr"));
const off_orows: i32 = @intCast(@offsetOf(JitCtx, "out_rows_ptr"));
const off_acts: i32 = @intCast(@offsetOf(JitCtx, "acts_ptr"));
const off_tcache: i32 = @intCast(@offsetOf(JitCtx, "type_cache_ptr"));
const off_sbase: i32 = @intCast(@offsetOf(JitCtx, "stack_base"));
const off_trail: i32 = @intCast(@offsetOf(JitCtx, "trail_ptr"));
const off_loops: i32 = @intCast(@offsetOf(JitCtx, "loops_ptr"));
const off_all_loc: i32 = @intCast(@offsetOf(JitCtx, "all_locals_ptr"));
const off_vm: i32 = @intCast(@offsetOf(JitCtx, "vm_ptr"));
const off_cbase: i32 = @intCast(@offsetOf(JitCtx, "code_base"));
const off_p2o: i32 = @intCast(@offsetOf(JitCtx, "pc_to_off_ptr"));
const off_call0m: i32 = @intCast(@offsetOf(JitCtx, "call0_mask"));

// Pinned callee-saved registers:
const r_ctx: a64.Reg = .x19;
const r_cur: a64.Reg = .x20;
const r_sp: a64.Reg = .x21;
const r_loc: a64.Reg = .x22;
const r_gleaf: a64.Reg = .x23;
const r_pent: a64.Reg = .x24;
const r_pids: a64.Reg = .x25;
const r_nxtp: a64.Reg = .x26;
const r_sbase: a64.Reg = .x27;
const r_cbase: a64.Reg = .x28;
// 2-register TOS cache (flushed on calls/jumps):
const r_tos0: a64.Reg = .x14;
const r_tos1: a64.Reg = .x15;

// macOS Apple Silicon W^X / icache APIs (always available via libSystem on darwin).
const darwin_jit = if (builtin.os.tag == .macos) struct {
    extern "c" fn pthread_jit_write_protect_np(enabled: c_int) void;
    extern "c" fn sys_icache_invalidate(start: *anyopaque, len: usize) void;
} else struct {};

pub const NativeJit = struct {
    buf: rt.CodeBuf = .{},

    pub const empty: NativeJit = .{};

    pub fn deinit(self: *NativeJit, gpa: std.mem.Allocator) void {
        assert(self.buf.code_ptr != null or self.buf.code_len == 0);
        assert(self.buf.code_len % page_size == 0);
        if (comptime supported) {
            if (self.buf.code_ptr) |ptr| free_exec_mem(ptr, self.buf.code_len);
        }
        if (self.buf.pc_to_off.len > 0) gpa.free(self.buf.pc_to_off);
        if (self.buf.bs_descs.len > 0) gpa.free(self.buf.bs_descs);
        self.* = .empty;
    }

    pub inline fn entry_addr(self: *const NativeJit, pc: u32) ?usize {
        assert(self.buf.code_ptr != null or self.buf.pc_to_off.len == 0);
        assert(self.buf.code_len % page_size == 0);
        return self.buf.entry_addr(pc);
    }

    pub fn build_model(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        pool: *const value.ValuePool,
    ) error{OutOfMemory}!NativeJit {
        assert(model.code.len == model.spans.len);
        assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
        assert(value.small_int_base == small_int_base);
        if (comptime !supported) return .empty;
        if (model.code.len == 0) return .empty;
        var units: std.ArrayList(UnitSpan) = .empty;
        defer units.deinit(gpa);
        try collect_model_units(gpa, model, &units);
        if (units.items.len == 0) return .empty;
        return .{ .buf = try compile_units(gpa, model, pool, null, null, model.code, units.items) };
    }

    pub fn build_packed(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        pool: *const value.ValuePool,
        pcode: *const PackedCode,
        schema: *const PackedSchema,
    ) error{OutOfMemory}!NativeJit {
        assert(schema.active and pcode.code.len == pcode.spans.len);
        assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
        assert(value.small_int_base == small_int_base);
        if (comptime !supported) return .empty;
        if (pcode.code.len == 0) return .empty;
        var units: std.ArrayList(UnitSpan) = .empty;
        defer units.deinit(gpa);
        try collect_packed_units(gpa, pcode, &units);
        if (units.items.len == 0) return .empty;
        return .{ .buf = try compile_units(
            gpa,
            model,
            pool,
            pcode,
            schema,
            pcode.code,
            units.items,
        ) };
    }

    pub fn build_live(
        gpa: std.mem.Allocator,
        model: *const CompiledModel,
        atoms: []const general_ir.LiveAtomPlan,
        pool: *const value.ValuePool,
        schema: ?*const PackedSchema,
    ) error{OutOfMemory}!NativeJit {
        assert(model.code.len == model.spans.len);
        assert(pool.bool_ids[0] == 0 and pool.bool_ids[1] == 1);
        if (comptime !supported) return .empty;
        if (model.code.len == 0) return .empty;
        var units: std.ArrayList(UnitSpan) = .empty;
        defer units.deinit(gpa);
        const clen = model.code.len;
        for (atoms) |a| try add_unit(gpa, &units, clen, a.entry, a.code_len);
        for (model.rec_defs) |rd| try add_unit(gpa, &units, clen, rd.entry, rd.code_len);
        if (units.items.len == 0) return .empty;
        return .{ .buf = try compile_units(
            gpa,
            model,
            pool,
            null,
            schema,
            model.code,
            units.items,
        ) };
    }
};

fn alloc_exec_mem(bytes: []const u8) ?struct { ptr: [*]align(page_size) u8, len: usize } {
    assert(bytes.len > 0);
    assert(page_size >= 4096);
    const map_len = std.mem.alignForward(usize, bytes.len, page_size);
    if (comptime builtin.os.tag == .macos) {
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
        darwin_jit.pthread_jit_write_protect_np(0);
        @memcpy(ptr[0..bytes.len], bytes);
        darwin_jit.pthread_jit_write_protect_np(1);
        darwin_jit.sys_icache_invalidate(@ptrCast(ptr), bytes.len);
        return .{ .ptr = ptr, .len = map_len };
    } else if (comptime builtin.os.tag == .linux and builtin.cpu.arch == .aarch64) {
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

fn flush_icache_linux_a64(start: usize, end: usize) void {
    assert(start < end);
    assert(builtin.cpu.arch == .aarch64);
    if (comptime builtin.cpu.arch == .aarch64) {
        var addr = start & ~@as(usize, 63);
        while (addr < end) : (addr += 64) {
            asm volatile ("dc cvau, %[a]"
                :
                : [a] "r" (addr),
            );
        }
        asm volatile ("dsb ish");
        addr = start & ~@as(usize, 63);
        while (addr < end) : (addr += 64) {
            asm volatile ("ic ivau, %[a]"
                :
                : [a] "r" (addr),
            );
        }
        asm volatile ("dsb ish\nisb");
    }
}

fn free_exec_mem(ptr: [*]align(page_size) u8, len: usize) void {
    assert(len > 0 and len % page_size == 0);
    if (comptime builtin.os.tag == .macos) {
        _ = std.c.munmap(@ptrCast(ptr), len);
    } else if (comptime builtin.os.tag == .linux) {
        _ = std.os.linux.munmap(ptr, len);
    }
}

const UnitSpan = struct { entry: u32, len: u32 };

fn add_unit(
    gpa: std.mem.Allocator,
    list: *std.ArrayList(UnitSpan),
    code_len: usize,
    entry: u32,
    len: u32,
) error{OutOfMemory}!void {
    assert(code_len <= std.math.maxInt(u32));
    if (entry == invalid_pc or len == 0) return;
    if (@as(usize, entry) + len > code_len) return;
    try list.append(gpa, .{ .entry = entry, .len = len });
    assert(list.items.len > 0);
}

fn collect_model_units(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    out: *std.ArrayList(UnitSpan),
) error{OutOfMemory}!void {
    assert(model.code.len > 0 and out.items.len == 0);
    const clen = model.code.len;
    for (model.invariants) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    for (model.constraints) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    for (model.action_constraints) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    for (model.implied_actions) |p| try add_unit(gpa, out, clen, p.entry, p.code_len);
    if (model.view) |vp| try add_unit(gpa, out, clen, vp.entry, vp.code_len);
    for (model.actions) |a| {
        try add_unit(gpa, out, clen, a.fast_body_entry, a.fast_body_len);
        try add_unit(gpa, out, clen, a.guard_entry, a.guard_len);
    }
    for (model.inv_clauses) |cl| {
        try add_unit(gpa, out, clen, cl.entry, cl.code_len);
        try add_unit(gpa, out, clen, cl.single_entry, cl.single_len);
    }
    for (model.rec_defs) |rd| try add_unit(gpa, out, clen, rd.entry, rd.code_len);
}

fn collect_packed_units(
    gpa: std.mem.Allocator,
    pcode: *const PackedCode,
    out: *std.ArrayList(UnitSpan),
) error{OutOfMemory}!void {
    assert(pcode.code.len > 0 and out.items.len == 0);
    var entries: std.ArrayList(u32) = .empty;
    defer entries.deinit(gpa);
    const arrays = [_][]const u32{
        pcode.inv_entries,           pcode.con_entries,    pcode.acon_entries,
        pcode.imp_entries,           pcode.action_entries, pcode.clause_entries,
        pcode.clause_single_entries, pcode.rec_entries,
    };
    for (arrays) |arr| {
        for (arr) |e| {
            if (e != invalid_pc and e < pcode.code.len) try entries.append(gpa, e);
        }
    }
    if (entries.items.len == 0) return;
    std.mem.sort(u32, entries.items, {}, std.sort.asc(u32));
    var w: usize = 0;
    for (entries.items) |e| {
        if (w == 0 or entries.items[w - 1] != e) {
            entries.items[w] = e;
            w += 1;
        }
    }
    const uniq = entries.items[0..w];
    for (uniq, 0..) |e, i| {
        const end: u32 = if (i + 1 < uniq.len) uniq[i + 1] else @intCast(pcode.code.len);
        if (end > e) try out.append(gpa, .{ .entry = e, .len = end - e });
    }
}

const JumpPatch = struct {
    patch_pos: u32,
    target_rel: u32,
    is_cond: bool,
};

const ColdKind = enum(u8) {
    eval_failed,
    guard_fail,
    err_ret,
    leaf_resolve,
    tier_a_arith,
    tier_a_neg,
    tier_a_eq_push,
    tier_a_load_var,
    tier_a_field,
    tier_a_apply1,
    tier_a_mem,
    tier_a_stack_misc,
    tier_a_intern_assign,
    tier_b_action,
    tier_b_loop,
    tier_b_call_ret,
};

const ColdStub = struct {
    kind: ColdKind,
    patch_pos: u32,
    is_cond: bool = true,
    abs_pc: u32,
    rel_pc: u32,
    resume_pos: u32 = 0,
    aux: u64 = 0,
    tos_in: u8 = 0,
    tos_out: u8 = 0,
};

const LoopMode = enum(u8) { quant, iter, choose };

const JitCompiler = struct {
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    a: a64.Asm,
    pc_to_off: []u32,
    unit_base: u32 = 0,
    unit_len: u32 = 0,
    rel_offs: std.ArrayList(u32) = .empty,
    jumps: std.ArrayList(JumpPatch) = .empty,
    colds: std.ArrayList(ColdStub) = .empty,
    is_target: std.ArrayList(u8) = .empty,
    tos_depth: u8 = 0,
    exit_epilogue_pos: u32 = 0,
    exit_action_done_pos: u32 = 0,
    exit_fallback_pos: u32 = 0,
    shared_guard_fail_pos: u32 = 0,
    shared_ensure_nxt_pos: u32 = 0,
    shared_resolve_scratch_pos: u32 = 0,

    fn deinit(self: *JitCompiler) void {
        assert(self.code.len == self.pc_to_off.len);
        assert(self.tos_depth <= 2);
        self.a.deinit();
        self.rel_offs.deinit(self.gpa);
        self.jumps.deinit(self.gpa);
        self.colds.deinit(self.gpa);
        self.is_target.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- shared stubs

    fn emit_load_pinned(self: *JitCompiler) error{OutOfMemory}!void {
        assert(off_cur == 0 and off_sp == 8 and off_loc == 16 and off_gleaf == 24);
        assert(off_pent == 32 and off_pids == 40);
        try self.a.ldp_off(r_cur, r_sp, r_ctx, off_cur);
        try self.a.ldp_off(r_loc, r_gleaf, r_ctx, off_loc);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, off_pent);
    }

    fn emit_shared_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() == 0);
        assert(self.code.len > 0);
        // Trampoline at offset 0: fn(ctx: *JitCtx [x0], target_addr: usize [x1]) callconv(.c) void
        try self.a.stp_pre(.fp, .lr, a64.sp, -96);
        try self.a.mov_rr64(.fp, a64.sp);
        try self.a.stp_off(.x19, .x20, a64.sp, 16);
        try self.a.stp_off(.x21, .x22, a64.sp, 32);
        try self.a.stp_off(.x23, .x24, a64.sp, 48);
        try self.a.stp_off(.x25, .x26, a64.sp, 64);
        try self.a.stp_off(.x27, .x28, a64.sp, 80);
        try self.a.mov_rr64(r_ctx, .x0);
        try self.emit_load_pinned();
        try self.a.ldr_u64(r_nxtp, r_ctx, off_nxtp);
        try self.a.ldr_u64(r_sbase, r_ctx, off_sbase);
        try self.a.ldr_u64(r_cbase, r_ctx, off_cbase);
        try self.a.br(.x1);

        // Shared epilogue:
        self.exit_epilogue_pos = self.a.pos();
        try self.a.ldp_off(.x27, .x28, a64.sp, 80);
        try self.a.ldp_off(.x25, .x26, a64.sp, 64);
        try self.a.ldp_off(.x23, .x24, a64.sp, 48);
        try self.a.ldp_off(.x21, .x22, a64.sp, 32);
        try self.a.ldp_off(.x19, .x20, a64.sp, 16);
        try self.a.ldp_post(.fp, .lr, a64.sp, 96);
        try self.a.ret();

        // Shared exit_action_done:
        self.exit_action_done_pos = self.a.pos();
        try self.a.mov_ri32(.x0, rt.out_action_done);
        try self.a.str_u32(.x0, r_ctx, off_otag);
        try self.a.b_to(self.exit_epilogue_pos);

        // Shared exit_fallback:
        self.exit_fallback_pos = self.a.pos();
        try self.a.mov_ri32(.x0, rt.out_fallback);
        try self.a.str_u32(.x0, r_ctx, off_otag);
        try self.a.b_to(self.exit_epilogue_pos);

        try self.emit_shared_ensure_nxt();
        try self.emit_shared_resolve_scratch();
        try self.emit_shared_guard_fail();
    }

    fn emit_shared_ensure_nxt(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
        // Called via `bl`; copies `stride` u32s from r_cur to r_nxtp if nxt_copied == 0.
        // Clobbers x9, x10, x11. Preserves x0..x7, x14, x15, x19..x28.
        self.shared_ensure_nxt_pos = self.a.pos();
        try self.a.ldr_u32(.x9, r_ctx, off_stride);
        const j_done = try self.a.cbz_placeholder(false, .x9);
        try self.a.mov_ri32(.x10, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x11, r_cur, .x10);
        try self.a.str_reg32_lsl2(.x11, r_nxtp, .x10);
        try self.a.add_ri32(.x10, .x10, 1);
        try self.a.cmp_rr32(.x10, .x9);
        try self.a.b_cond_to(.cc, lp);
        self.a.patch_cond(j_done);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, r_ctx, off_ncopied);
        try self.a.ret();
    }

    fn emit_shared_resolve_scratch(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
        // Input: w0 = scratch/curr ValueId (bit 31 set).
        // Output: x8 = &entry, x9 = ids. Clobbers w0, x8, x9, x10. Preserves x1..x7, x14..x28.
        self.shared_resolve_scratch_pos = self.a.pos();
        try self.a.mov_ri32(.x10, 0x7FFF_FFFF);
        try self.a.and_rr32(.x0, .x0, .x10);
        try self.a.ldr_u32(.x10, r_ctx, off_clen);
        try self.a.cmp_rr32(.x0, .x10);
        const j_scr = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x8, r_ctx, off_cent);
        try self.a.ldr_u64(.x9, r_ctx, off_cids);
        const j_mul = try self.a.b_placeholder();
        self.a.patch_cond(j_scr);
        try self.a.sub_rr32(.x0, .x0, .x10);
        try self.a.ldr_u64(.x8, r_ctx, off_sent);
        try self.a.ldr_u64(.x9, r_ctx, off_sids);
        self.a.patch_b(j_mul);
        try self.a.add_rr64_sh(.x10, .x0, .x0, .lsl, 1);
        try self.a.add_rr64_sh(.x8, .x8, .x10, .lsl, 3);
        try self.a.ret();
    }

    fn emit_shared_guard_fail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_action_done_pos > 0 and self.exit_epilogue_pos > 0);
        assert(self.code.len > 0);
        // Input: w1 = abs_pc. Assumes TOS already flushed to r_sp.
        self.shared_guard_fail_pos = self.a.pos();
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.a.cbz_to(false, .x0, self.exit_action_done_pos);
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.call_abs(@intFromPtr(&rt.jit_backtrack));
        try self.emit_load_pinned();
        try self.a.cbz_to(true, .x0, self.exit_epilogue_pos);
        try self.a.br(.x0);
    }

    // ---------------------------------------------------------------- 2-reg TOS cache (w14, w15)

    fn flush_tos(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        if (self.tos_depth == 1) {
            try self.a.str_u32_post(r_tos0, r_sp, 4);
        } else if (self.tos_depth == 2) {
            try self.a.str_u32(r_tos0, r_sp, 0);
            try self.a.str_u32(r_tos1, r_sp, 4);
            try self.a.add_ri64(r_sp, r_sp, 8);
        }
        self.tos_depth = 0;
    }

    fn flush_to_max(self: *JitCompiler, max_d: u8) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and max_d <= 2);
        assert(self.code.len > 0);
        if (max_d == 0) return self.flush_tos();
        if (max_d == 1 and self.tos_depth == 2) {
            try self.a.str_u32_post(r_tos0, r_sp, 4);
            try self.a.mov_rr32(r_tos0, r_tos1);
            self.tos_depth = 1;
        }
    }

    fn tos_push_imm(self: *JitCompiler, imm: u32) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const dst: a64.Reg = if (self.tos_depth == 0) r_tos0 else r_tos1;
        try self.a.mov_ri32(dst, imm);
        self.tos_depth += 1;
    }

    fn tos_push_reg(self: *JitCompiler, src: a64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and src != r_tos0 and src != r_tos1);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        const dst: a64.Reg = if (self.tos_depth == 0) r_tos0 else r_tos1;
        try self.a.mov_rr32(dst, src);
        self.tos_depth += 1;
    }

    fn tos_load_1(self: *JitCompiler, dst: a64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and dst != r_tos0 and dst != r_tos1);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => try self.a.ldr_u32(dst, r_sp, -4),
            1 => try self.a.mov_rr32(dst, r_tos0),
            2 => try self.a.mov_rr32(dst, r_tos1),
            else => unreachable,
        }
    }

    fn tos_load_2(self: *JitCompiler, lo_dst: a64.Reg, hi_dst: a64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and lo_dst != hi_dst);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => {
                try self.a.ldr_u32(lo_dst, r_sp, -8);
                try self.a.ldr_u32(hi_dst, r_sp, -4);
            },
            1 => {
                try self.a.ldr_u32(lo_dst, r_sp, -4);
                try self.a.mov_rr32(hi_dst, r_tos0);
            },
            2 => {
                try self.a.mov_rr32(lo_dst, r_tos0);
                try self.a.mov_rr32(hi_dst, r_tos1);
            },
            else => unreachable,
        }
    }

    fn tos_replace_1(self: *JitCompiler, src: a64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and src != r_tos0 and src != r_tos1);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => {
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.mov_rr32(r_tos0, src);
                self.tos_depth = 1;
            },
            1 => try self.a.mov_rr32(r_tos0, src),
            2 => try self.a.mov_rr32(r_tos1, src),
            else => unreachable,
        }
    }

    fn tos_replace_2_with_1(self: *JitCompiler, src: a64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and src != r_tos0 and src != r_tos1);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => {
                try self.a.sub_ri64(r_sp, r_sp, 8);
                try self.a.mov_rr32(r_tos0, src);
                self.tos_depth = 1;
            },
            1 => {
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.mov_rr32(r_tos0, src);
                self.tos_depth = 1;
            },
            2 => {
                try self.a.mov_rr32(r_tos0, src);
                self.tos_depth = 1;
            },
            else => unreachable,
        }
    }

    fn tos_pop_1_commit(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        if (self.tos_depth > 0) {
            self.tos_depth -= 1;
        } else {
            try self.a.sub_ri64(r_sp, r_sp, 4);
        }
    }

    fn tos_pop_2_commit(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2);
        assert(self.code.len > 0);
        switch (self.tos_depth) {
            0 => try self.a.sub_ri64(r_sp, r_sp, 8),
            1 => {
                try self.a.sub_ri64(r_sp, r_sp, 4);
                self.tos_depth = 0;
            },
            2 => self.tos_depth = 0,
            else => unreachable,
        }
    }

    fn emit_flush_tos_exact(self: *JitCompiler, depth: u8) error{OutOfMemory}!void {
        assert(depth <= 2 and self.code.len > 0);
        if (depth == 1) {
            try self.a.str_u32_post(r_tos0, r_sp, 4);
        } else if (depth == 2) {
            try self.a.str_u32(r_tos0, r_sp, 0);
            try self.a.str_u32(r_tos1, r_sp, 4);
            try self.a.add_ri64(r_sp, r_sp, 8);
        }
    }

    fn emit_reload_tos_exact(self: *JitCompiler, depth: u8) error{OutOfMemory}!void {
        assert(depth <= 2 and self.code.len > 0);
        if (depth == 1) {
            try self.a.ldr_u32_pre(r_tos0, r_sp, -4);
        } else if (depth == 2) {
            try self.a.sub_ri64(r_sp, r_sp, 8);
            try self.a.ldr_u32(r_tos0, r_sp, 0);
            try self.a.ldr_u32(r_tos1, r_sp, 4);
        }
    }

    fn emit_stack_push_w0(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.tos_depth == 0 and self.code.len > 0);
        try self.a.str_u32_post(.x0, r_sp, 4);
    }

    // ---------------------------------------------------------------- unit compilation

    fn push_cold(self: *JitCompiler, stub: ColdStub) error{OutOfMemory}!void {
        assert(stub.abs_pc < self.code.len and stub.rel_pc < self.unit_len);
        assert(self.code.len > 0);
        try self.colds.append(self.gpa, stub);
    }

    fn push_cold_at(
        self: *JitCompiler,
        kind: ColdKind,
        patch_pos: u32,
        is_cond: bool,
        abs_pc: u32,
        rel_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel_pc < self.unit_len);
        try self.colds.append(self.gpa, .{
            .kind = kind,
            .patch_pos = patch_pos,
            .is_cond = is_cond,
            .abs_pc = abs_pc,
            .rel_pc = rel_pc,
            .tos_in = self.tos_depth,
        });
    }

    fn mark_branch_targets(self: *JitCompiler, u: UnitSpan) error{OutOfMemory}!void {
        assert(u.len > 0 and @as(usize, u.entry) + u.len <= self.code.len);
        try self.is_target.resize(self.gpa, u.len);
        @memset(self.is_target.items, 0);
        self.is_target.items[0] = 1;
        var rel: u32 = 0;
        while (rel < u.len) : (rel += 1) {
            const inst = self.code[u.entry + rel];
            switch (inst.op) {
                .jmp,
                .jmp_false,
                .jmp_true,
                .jmp_false_keep,
                .jmp_true_keep,
                .imp_check,
                .choice_disj,
                .iter_next,
                .sort_step,
                => if (inst.a < u.len) {
                    self.is_target.items[inst.a] = 1;
                },
                .jmp_if_cached,
                .load_or_call_thunk,
                .except_step,
                .except_var_step,
                .quant_init,
                .quant_init_bitset,
                .pair_quant_init,
                .iter_push,
                .iter_push_bitset,
                .pair_iter_push,
                .seq_iter_push,
                .sort_begin,
                => if (inst.b < u.len) {
                    self.is_target.items[inst.b] = 1;
                },
                .choose_init => if ((inst.flags & 0x40) == 0 and inst.b < u.len) {
                    self.is_target.items[inst.b] = 1;
                },
                .except_var_begin => if (inst.flags == 1 and inst.b < u.len) {
                    self.is_target.items[inst.b] = 1;
                },
                .quant_next, .choose_next, .select_idx_next => {
                    if (inst.a < u.len) self.is_target.items[inst.a] = 1;
                    if (inst.b < u.len) self.is_target.items[inst.b] = 1;
                },
                else => {},
            }
            switch (inst.op) {
                .choice_iter_init,
                .choice_iter_bitset,
                .choice_powerset_init,
                .assign_nxt_in,
                .call_def,
                .load_or_call_thunk,
                => if (rel + 1 < u.len) {
                    self.is_target.items[rel + 1] = 1;
                },
                else => {},
            }
        }
    }

    fn compile_unit(self: *JitCompiler, u: UnitSpan) error{OutOfMemory}!void {
        assert(u.len > 0 and @as(usize, u.entry) + u.len <= self.code.len);
        assert(self.exit_epilogue_pos > 0);
        self.unit_base = u.entry;
        self.unit_len = u.len;
        self.rel_offs.clearRetainingCapacity();
        self.jumps.clearRetainingCapacity();
        self.colds.clearRetainingCapacity();
        self.tos_depth = 0;
        try self.rel_offs.resize(self.gpa, u.len);
        try self.mark_branch_targets(u);

        var rel: u32 = 0;
        while (rel < u.len) : (rel += 1) {
            if (self.is_target.items[rel] != 0) try self.flush_tos();
            const abs_pc = u.entry + rel;
            const off = self.a.pos();
            self.rel_offs.items[rel] = off;
            self.pc_to_off[abs_pc] = off;
            try self.emit_inst(self.code[abs_pc], abs_pc, rel);
        }
        try self.flush_tos();
        for (self.jumps.items) |jp| {
            const dst = self.rel_offs.items[jp.target_rel];
            if (jp.is_cond) {
                self.a.patch_cond_to(jp.patch_pos, dst);
            } else {
                self.a.patch_b_to(jp.patch_pos, dst);
            }
        }
        try self.emit_cold_stubs();
    }

    fn emit_jump_to_rel(self: *JitCompiler, rel: u32, target: u32) error{OutOfMemory}!void {
        assert(target < self.unit_len and self.tos_depth == 0);
        if (target <= rel) {
            try self.emit_step_budget_check();
            try self.a.b_to(self.rel_offs.items[target]);
        } else {
            const p = try self.a.b_placeholder();
            try self.jumps.append(self.gpa, .{
                .patch_pos = p,
                .target_rel = target,
                .is_cond = false,
            });
        }
    }

    fn emit_cond_jump_to_rel(
        self: *JitCompiler,
        cc: a64.Cc,
        rel: u32,
        target: u32,
    ) error{OutOfMemory}!void {
        assert(target < self.unit_len and self.tos_depth == 0);
        if (target <= rel) {
            const j_skip = try self.a.b_cond_placeholder(cc.invert());
            try self.emit_step_budget_check();
            try self.a.b_to(self.rel_offs.items[target]);
            self.a.patch_cond(j_skip);
        } else {
            const p = try self.a.b_cond_placeholder(cc);
            try self.jumps.append(self.gpa, .{
                .patch_pos = p,
                .target_rel = target,
                .is_cond = true,
            });
        }
    }

    fn emit_step_budget_check(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_fallback_pos > 0 and self.code.len > 0);
        try self.a.ldr_u64(.x9, r_ctx, off_steps);
        try self.a.subs_ri64(.x9, .x9, 1);
        try self.a.str_u64(.x9, r_ctx, off_steps);
        try self.a.b_cond_to(.le, self.exit_fallback_pos);
    }

    fn emit_ensure_nxt_copied(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_ensure_nxt_pos > 0 and self.code.len > 0);
        try self.a.ldr_u32(.x9, r_ctx, off_ncopied);
        const j_ok = try self.a.cbnz_placeholder(false, .x9);
        try self.a.bl_to(self.shared_ensure_nxt_pos);
        self.a.patch_cond(j_ok);
    }

    /// Resolves ValueId in w0 to x8 = &entry, x9 = ids. Clobbers w0 (on scratch), x8, x9, x10.
    fn emit_resolve_entry_x8_ids_x9(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_resolve_scratch_pos > 0 and self.code.len > 0);
        const j_scr = try self.a.tbnz_placeholder(.x0, 31);
        try self.a.add_rr64_sh(.x10, .x0, .x0, .lsl, 1);
        try self.a.add_rr64_sh(.x8, r_pent, .x10, .lsl, 3);
        try self.a.mov_rr64(.x9, r_pids);
        const j_done = try self.a.b_placeholder();
        self.a.patch_tb(j_scr);
        try self.a.bl_to(self.shared_resolve_scratch_pos);
        self.a.patch_b(j_done);
    }

    fn emit_leaf_resolve_w0(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const j_loc = try self.a.tbnz_placeholder(.x0, 31);
        try self.a.ldr_reg32_lsl2(.x0, r_gleaf, .x0);
        const res_pos = self.a.pos();
        const j_ok = try self.a.b_placeholder();
        self.a.patch_tb(j_loc);
        const j_cold = try self.a.b_placeholder();
        self.a.patch_b(j_ok);
        try self.push_cold(.{
            .kind = .leaf_resolve,
            .patch_pos = j_cold,
            .is_cond = false,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = res_pos,
            .tos_in = self.tos_depth,
            .tos_out = self.tos_depth,
        });
    }

    // ---------------------------------------------------------------- Tier A/B inline call helpers

    fn emit_check_u64_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        try self.a.lsr_ri64(.x9, .x0, 32);
        const j_ok = try self.a.cbz_placeholder(true, .x9);
        try self.a.mov_ri32(.x9, abs_pc);
        try self.a.str_u32(.x9, r_ctx, off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        self.a.patch_cond(j_ok);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, off_pent);
    }

    fn emit_check_u32_err(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        const j_ok = try self.a.cbz_placeholder(false, .x0);
        try self.a.mov_ri32(.x9, abs_pc);
        try self.a.str_u32(.x9, r_ctx, off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        self.a.patch_cond(j_ok);
        try self.a.ldr_u64(r_sp, r_ctx, off_sp);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, off_pent);
    }

    fn emit_tier_a_load_var_inline(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.code.len > 0);
        assert(self.exit_epilogue_pos > 0);
        try self.flush_tos();
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri64(.x1, @bitCast(inst));
        try self.a.call_abs(@intFromPtr(&rt.jit_op_load_var));
        try self.emit_check_u32_err(abs_pc);
        assert(self.tos_depth == 0);
    }

    fn emit_tier_a_inst_stack(
        self: *JitCompiler,
        fn_addr: usize,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(fn_addr != 0 and abs_pc < self.code.len);
        assert(self.exit_epilogue_pos > 0);
        try self.flush_tos();
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri64(.x1, @bitCast(inst));
        try self.a.call_abs(fn_addr);
        try self.emit_check_u32_err(abs_pc);
        assert(self.tos_depth == 0);
    }

    fn emit_tier_a_u32_stack(
        self: *JitCompiler,
        fn_addr: usize,
        arg: u32,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(fn_addr != 0 and abs_pc < self.code.len);
        assert(self.exit_epilogue_pos > 0);
        try self.flush_tos();
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, arg);
        try self.a.call_abs(fn_addr);
        try self.emit_check_u32_err(abs_pc);
        assert(self.tos_depth == 0);
    }

    fn emit_tier_a_arith_direct(self: *JitCompiler, op: Op, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.code.len > 0);
        assert(self.exit_epilogue_pos > 0);
        try self.flush_tos();
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, @intFromEnum(op));
        try self.a.ldr_u32(.x2, r_sp, -8);
        try self.a.ldr_u32(.x3, r_sp, -4);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
        try self.emit_check_u64_err(abs_pc);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.str_u32(.x0, r_sp, -4);
        assert(self.tos_depth == 0);
    }

    fn emit_tier_a_eval_enabled(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.code.len > 0);
        assert(self.exit_epilogue_pos > 0);
        try self.flush_tos();
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri64(.x1, @bitCast(inst));
        try self.a.mov_ri32(.x2, abs_pc);
        try self.a.call_abs(@intFromPtr(&rt.jit_op_eval_enabled));
        try self.emit_check_u32_err(abs_pc);
        try self.a.ldr_u64(r_gleaf, r_ctx, off_gleaf);
        assert(self.tos_depth == 0);
    }

    fn emit_tier_b_direct(self: *JitCompiler, fn_addr: usize, abs_pc: u32) error{OutOfMemory}!void {
        assert(fn_addr != 0 and abs_pc < self.code.len);
        assert(self.exit_epilogue_pos > 0);
        try self.flush_tos();
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, abs_pc);
        try self.a.call_abs(fn_addr);
        try self.emit_load_pinned();
        try self.a.cbz_to(true, .x0, self.exit_epilogue_pos);
        try self.a.br(.x0);
        assert(self.tos_depth == 0);
    }

    // ---------------------------------------------------------------- instruction dispatch

    fn emit_inst(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .load_const,
            .load_packed_const,
            .load_local,
            .store_local,
            .clear_locals,
            .pop,
            .dup,
            .jmp_if_cached,
            => return self.emit_stack_op(inst, abs_pc, rel),
            .load_cur_slot,
            .load_cur_var,
            .bit_test_slot,
            .in_cur_bitset,
            .load_cur_var_idx1,
            .load_cur_var_field,
            .load_schema_dom_idx1,
            .check_packed_type,
            .check_packed_type_idx1,
            => return self.emit_var_load_op(inst, abs_pc, rel),
            .load_nxt_var,
            .load_def_cache,
            .load_cur_var_idx2,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2_field,
            => return self.emit_tier_a_load_var_inline(inst, abs_pc),
            .check_cur_fcn => return self.emit_check_cur_fcn(inst, abs_pc),
            .add, .sub, .mul, .neg, .lt, .le, .gt, .ge => {
                return self.emit_arith_op(inst, abs_pc, rel);
            },
            .div_floor, .mod_op, .pow_op, .dot_dot => {
                return self.emit_tier_a_arith_direct(inst.op, abs_pc);
            },
            .eq, .ne, .eqv => return self.emit_eq_op(inst, abs_pc, rel),
            .not_op,
            .to_bool,
            .jmp,
            .jmp_false,
            .jmp_true,
            .jmp_false_keep,
            .jmp_true_keep,
            .imp_check,
            .guard_check,
            .ret_val,
            .ret_bool,
            .case_fail,
            .fallback_ast,
            => return self.emit_bool_ctrl_op(inst, abs_pc, rel),
            else => return self.emit_inst_rest(inst, abs_pc, rel),
        }
    }

    fn emit_check_cur_fcn(self: *JitCompiler, inst: Inst, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.op == .check_cur_fcn);
        if (self.schema) |sc| {
            if (inst.a < sc.n_vars) {
                const k = sc.nodes[sc.var_roots[inst.a]].kind;
                if (k == .fixed_fcn or k == .fixed_tuple or k == .fixed_record) return;
            }
        }
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }

    fn emit_inst_rest(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        switch (inst.op) {
            .field_access => return self.emit_field_access(inst, abs_pc, rel),
            .fcn_apply => return self.emit_fcn_apply(inst, abs_pc, rel),
            .in_set, .not_in_set => return self.emit_membership(inst, abs_pc, rel),
            .in_domain => return self.emit_tier_a_u32_stack(
                @intFromPtr(&rt.jit_op_in_domain),
                @intFromBool(inst.flags == 0),
                abs_pc,
            ),
            .set_cup, .set_cap, .set_diff, .seq_cat, .fcn_single, .fcn_combine, .fcn_set => {
                return self.emit_tier_a_u32_stack(
                    @intFromPtr(&rt.jit_op_binary_stdlib),
                    @intFromEnum(inst.op),
                    abs_pc,
                );
            },
            .powerset, .big_union, .domain => {
                return self.emit_tier_a_u32_stack(
                    @intFromPtr(&rt.jit_op_unary_val),
                    @intFromEnum(inst.op),
                    abs_pc,
                );
            },
            .call_builtin => return self.emit_builtin_op(inst, abs_pc, rel),
            .check_set => return self.emit_check_set(inst, abs_pc, rel),
            .check_in_set,
            .mk_tuple,
            .mk_record,
            .mk_rec_set,
            .mk_set,
            .cross,
            .subseteq,
            .set_enum_subseteq,
            .assert_true,
            => return self.emit_tier_a_inst_stack(
                @intFromPtr(&rt.jit_op_stack_misc),
                inst,
                abs_pc,
            ),
            .build_begin, .build_push_filter, .build_push_val, .build_push_kv, .build_end => {
                return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_build), inst, abs_pc);
            },
            else => return self.emit_inst_tier_b(inst, abs_pc, rel),
        }
    }

    fn emit_inst_tier_b(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        switch (inst.op) {
            .except_var_begin,
            .except_var_slot,
            .except_var_step,
            .except_var_write,
            .except_var_end,
            .except_step,
            .except_unwind,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc),
            .unchanged_var,
            .unchanged_mask,
            .assign_nxt,
            .assign_nxt_set_add,
            .choice_disj,
            .emit_action,
            => return self.emit_action_op(inst, abs_pc, rel),
            .assign_nxt_in,
            .choice_iter_init,
            .choice_iter_bitset,
            .choice_powerset_init,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc),
            .quant_init, .iter_push, .quant_next, .iter_next, .choose_next => {
                return self.emit_loop_op(inst, abs_pc, rel);
            },
            .choose_init => if ((inst.flags & 0x40) != 0)
                return self.emit_tier_a_inst_stack(
                    @intFromPtr(&rt.jit_op_stack_misc),
                    inst,
                    abs_pc,
                )
            else
                return self.emit_loop_op(inst, abs_pc, rel),
            .quant_init_bitset,
            .iter_push_bitset,
            .pair_quant_init,
            .pair_iter_push,
            .seq_iter_push,
            .select_idx_next,
            .sort_begin,
            .sort_step,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc),
            .call_def => return self.emit_call_def(inst, abs_pc, rel),
            .eval_enabled => return self.emit_tier_a_eval_enabled(inst, abs_pc),
            .load_or_call_thunk => return self.emit_load_or_call_thunk(inst, abs_pc, rel),
            .ret_thunk => return self.emit_ret_thunk(),
            .ret_def => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc),
            else => unreachable,
        }
    }

    // ---------------------------------------------------------------- stack & local ops

    fn emit_stack_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .load_const => try self.tos_push_imm(self.model.consts[inst.a]),
            .load_packed_const => {
                const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
                try self.tos_push_imm(pc.extra_consts[inst.a]);
            },
            .load_local => {
                try self.flush_to_max(1);
                const dst: a64.Reg = if (self.tos_depth == 0) r_tos0 else r_tos1;
                try self.a.ldr_u32(dst, r_loc, @as(i32, inst.a) * 4);
                self.tos_depth += 1;
            },
            .store_local => {
                const off: i32 = @as(i32, inst.a) * 4;
                if (self.tos_depth == 0) {
                    try self.a.ldr_u32_pre(.x0, r_sp, -4);
                    try self.a.str_u32(.x0, r_loc, off);
                } else {
                    const src: a64.Reg = if (self.tos_depth == 2) r_tos1 else r_tos0;
                    try self.a.str_u32(src, r_loc, off);
                    self.tos_depth -= 1;
                }
            },
            .clear_locals => {
                try self.a.mov_ri32(.x9, none);
                var k: u16 = 0;
                while (k < inst.b) : (k += 1) {
                    try self.a.str_u32(.x9, r_loc, @as(i32, inst.a + k) * 4);
                }
            },
            .pop => try self.tos_pop_1_commit(),
            .dup => {
                try self.tos_load_1(.x0);
                try self.tos_push_reg(.x0);
            },
            .jmp_if_cached => {
                try self.flush_tos();
                if (inst.b >= self.unit_len) {
                    return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
                }
                try self.a.ldr_u32(.x0, r_loc, @as(i32, inst.a) * 4);
                try self.a.cmn_ri32(.x0, 1);
                const j_miss = try self.a.b_cond_placeholder(.eq);
                try self.emit_stack_push_w0();
                try self.emit_jump_to_rel(rel, inst.b);
                self.a.patch_cond(j_miss);
            },
            else => unreachable,
        }
    }

    // ---------------------------------------------------------------- var & packed loads

    fn emit_key_to_dom_idx(
        self: *JitCompiler,
        sc: *const PackedSchema,
        node_idx: u16,
        key_reg: a64.Reg,
        out_reg: a64.Reg,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < sc.nodes.len and key_reg != out_reg);
        const nd = sc.nodes[node_idx];
        switch (nd.dom_kind) {
            .int_range, .tuple_idx => {
                if (nd.int_lo < value.small_int_min) return false;
                if (nd.int_lo + @as(i64, nd.len) - 1 > value.small_int_max) return false;
                const lo_id: u32 = @intCast(@as(i64, small_int_zero) + nd.int_lo);
                if (lo_id < 4096) {
                    try self.a.sub_ri32(out_reg, key_reg, lo_id);
                } else {
                    try self.a.mov_ri32(.x10, lo_id);
                    try self.a.sub_rr32(out_reg, key_reg, .x10);
                }
                if (nd.len < 4096) {
                    try self.a.cmp_ri32(out_reg, nd.len);
                } else {
                    try self.a.mov_ri32(.x10, nd.len);
                    try self.a.cmp_rr32(out_reg, .x10);
                }
                try self.push_cold(.{
                    .kind = .tier_a_load_var,
                    .patch_pos = try self.a.b_cond_placeholder(.cs),
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .aux = @bitCast(self.code[abs_pc]),
                });
                return true;
            },
            .perm_keys => {
                if (nd.len == 0 or nd.len > 8) return false;
                const keys = sc.dom_keys[nd.key_start..][0..nd.len];
                try self.a.mov_ri32(out_reg, 0xFFFF_FFFF);
                for (keys, 0..) |kv, idx| {
                    try self.a.mov_ri32(.x10, kv);
                    try self.a.cmp_rr32(key_reg, .x10);
                    try self.a.mov_ri32(.x11, @intCast(idx));
                    try self.a.csel32(out_reg, .x11, out_reg, .eq);
                }
                try self.a.cmn_ri32(out_reg, 1);
                try self.push_cold(.{
                    .kind = .tier_a_load_var,
                    .patch_pos = try self.a.b_cond_placeholder(.eq),
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .aux = @bitCast(self.code[abs_pc]),
                });
                return true;
            },
            else => return false,
        }
    }

    fn patch_load_colds(
        self: *JitCompiler,
        start: usize,
        resume_pos: u32,
        tos_in: u8,
        tos_out: u8,
    ) void {
        assert(start <= self.colds.items.len and resume_pos > 0);
        for (self.colds.items[start..]) |*cs| {
            if (cs.kind == .tier_a_load_var and cs.resume_pos == 0) {
                cs.resume_pos = resume_pos;
                cs.tos_in = tos_in;
                cs.tos_out = tos_out;
            }
        }
    }

    fn emit_var_load_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        switch (inst.op) {
            .load_cur_slot => {
                if (self.schema == null) return self.emit_tier_a_load_var_inline(inst, abs_pc);
                try self.flush_to_max(1);
                try self.a.ldr_u32(.x0, r_cur, @as(i32, inst.a) * 4);
                try self.emit_leaf_resolve_w0(abs_pc, rel);
                try self.tos_push_reg(.x0);
            },
            .load_cur_var => {
                if (self.schema) |sc| {
                    if (sc.nodes[sc.var_roots[inst.a]].kind != .leaf) {
                        return self.emit_tier_a_load_var_inline(inst, abs_pc);
                    }
                    try self.flush_to_max(1);
                    try self.a.ldr_u32(.x0, r_cur, @as(i32, sc.var_slot_start[inst.a]) * 4);
                    try self.emit_leaf_resolve_w0(abs_pc, rel);
                    try self.tos_push_reg(.x0);
                    return;
                }
                try self.flush_to_max(1);
                const dst: a64.Reg = if (self.tos_depth == 0) r_tos0 else r_tos1;
                try self.a.ldr_u32(dst, r_cur, @as(i32, inst.a) * 4);
                self.tos_depth += 1;
            },
            .bit_test_slot => {
                if (self.schema == null) return self.emit_tier_a_load_var_inline(inst, abs_pc);
                if (inst.b == invalid_u16) {
                    try self.tos_push_imm(@intFromBool(inst.flags != 0));
                    return;
                }
                try self.flush_to_max(1);
                try self.a.ldr_u32(.x0, r_cur, @as(i32, inst.a) * 4);
                if (inst.b > 0) try self.a.lsr_ri32(.x0, .x0, @intCast(inst.b));
                try self.a.mov_ri32(.x9, 1);
                try self.a.and_rr32(.x0, .x0, .x9);
                if (inst.flags != 0) try self.a.eor_rr32(.x0, .x0, .x9);
                try self.tos_push_reg(.x0);
            },
            .in_cur_bitset => try self.emit_in_cur_bitset(inst, abs_pc, rel),
            .load_cur_var_idx1 => try self.emit_load_idx1(inst, abs_pc, rel),
            .load_cur_var_field => try self.emit_load_cur_field(inst, abs_pc, rel),
            .load_schema_dom_idx1 => try self.emit_load_schema_dom_idx1(inst, abs_pc, rel),
            .check_packed_type => try self.emit_check_packed_type(inst, abs_pc, rel),
            .check_packed_type_idx1 => try self.emit_check_packed_type_idx1(inst, abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_in_cur_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.a >= sc.n_vars) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const univ = sc.bitset_univ_of_var(inst.a) orelse {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        };
        if (univ.perm_to_bit.len == 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.x0);
        try self.a.mov_ri32(.x9, @intCast(univ.perm_to_bit.len));
        try self.a.cmp_rr32(.x0, .x9);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri64(.x8, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.ldrh_reg_lsl1(.x1, .x8, .x0);
        try self.a.mov_ri32(.x9, packed_row.BitsetUniv.bit_none);
        try self.a.cmp_rr32(.x1, .x9);
        const j2 = try self.a.b_cond_placeholder(.eq);
        try self.a.lsr_ri32(.x2, .x1, 5);
        const base_slot: u32 = sc.var_slot_start[inst.a];
        if (base_slot > 0) try self.a.add_ri32(.x2, .x2, base_slot);
        try self.a.ldr_reg32_lsl2(.x0, r_cur, .x2);
        try self.a.mov_ri32(.x9, 31);
        try self.a.and_rr32(.x1, .x1, .x9);
        try self.a.lsr_rr32(.x0, .x0, .x1);
        try self.a.mov_ri32(.x9, 1);
        try self.a.and_rr32(.x0, .x0, .x9);
        if (inst.flags != 0) try self.a.eor_rr32(.x0, .x0, .x9);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        for ([_]u32{ j1, j2 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_load_var,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
        self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
    }

    fn emit_load_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.flags != 0 or inst.a >= sc.n_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        if (!nd.uniform or sc.nodes[nd.child_node].kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.x0);
        if (!try self.emit_key_to_dom_idx(sc, root, .x0, .x2, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const start: u32 = sc.var_slot_start[inst.a];
        if (start > 0) try self.a.add_ri32(.x2, .x2, start);
        try self.a.ldr_reg32_lsl2(.x0, r_cur, .x2);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.tos_replace_1(.x0);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    fn emit_load_cur_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.flags != 0 or inst.a >= sc.n_vars or inst.b >= self.model.field_names.len) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        if (nd.kind != .fixed_record) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const fname = self.model.field_names[inst.b];
        const d = sc.lookup_field(root, fname) orelse {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        };
        const step = sc.child_at(root, d);
        if (sc.nodes[step.child_node].kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const slot = sc.var_slot_start[inst.a] + step.rel_slot;
        try self.flush_to_max(1);
        try self.a.ldr_u32(.x0, r_cur, @as(i32, slot) * 4);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.tos_push_reg(.x0);
    }

    fn emit_load_schema_dom_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        if (inst.a >= sc.n_vars or inst.b >= pc.extra_consts.len) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.x0);
        if (!try self.emit_key_to_dom_idx(sc, sc.var_roots[inst.a], .x0, .x2, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        try self.a.mov_ri32(.x0, pc.extra_consts[inst.b]);
        try self.tos_replace_1(.x0);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    fn emit_check_packed_type_slot(
        self: *JitCompiler,
        set_idx: u16,
        neg: bool,
        push_new: bool,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        // Input: w0 = leaf_id from cur_slots.
        const j1 = try self.a.tbnz_placeholder(.x0, 31);
        try self.a.ldr_u64(.x8, r_ctx, off_tcache);
        const j2 = try self.a.cbz_placeholder(true, .x8);
        const row_off: i32 = lrc_off_rows + @as(i32, set_idx) * lrc_row_size;
        try self.a.ldr_u64(.x9, .x8, row_off + al_off_len);
        try self.a.cmp_rr64(.x0, .x9);
        const j3 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x9, .x8, row_off + al_off_ptr);
        try self.a.ldrb_reg(.x2, .x9, .x0);
        try self.a.sub_ri32(.x2, .x2, 1);
        try self.a.cmp_ri32(.x2, 1);
        const j4 = try self.a.b_cond_placeholder(.hi);
        if (neg) {
            try self.a.mov_ri32(.x9, 1);
            try self.a.eor_rr32(.x2, .x2, .x9);
        }
        const tos_in = self.tos_depth;
        if (push_new) try self.tos_push_reg(.x2) else try self.tos_replace_1(.x2);
        const res_pos = self.a.pos();
        const j_ok = try self.a.b_placeholder();
        self.a.patch_tb(j1);
        const j1b = try self.a.b_placeholder();
        self.a.patch_b(j_ok);
        for ([_]struct { p: u32, c: bool }{
            .{ .p = j1b, .c = false },
            .{ .p = j2, .c = true },
            .{ .p = j3, .c = true },
            .{ .p = j4, .c = true },
        }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_load_var,
                .patch_pos = jp.p,
                .is_cond = jp.c,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_check_packed_type(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tc = pc.type_checks[inst.a];
        if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const ts = pc.type_slots[tc.slot_start];
        try self.flush_to_max(1);
        const slot: i32 = (@as(i32, sc.var_slot_start[tc.var_idx]) + @as(i32, ts.rel_slot)) * 4;
        try self.a.ldr_u32(.x0, r_cur, slot);
        try self.emit_check_packed_type_slot(ts.set_idx, inst.flags != 0, true, inst, abs_pc, rel);
    }

    fn emit_check_packed_type_idx1(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tc = pc.type_checks[inst.a];
        if (tc.slot_len != 1) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.tos_load_1(.x0);
        if (!try self.emit_key_to_dom_idx(sc, sc.var_roots[tc.var_idx], .x0, .x2, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (tc.child_stride != 1) {
            try self.a.mov_ri32(.x9, tc.child_stride);
            try self.a.mul32(.x2, .x2, .x9);
        }
        const ts = pc.type_slots[tc.slot_start];
        const base_s: u32 = @as(u32, sc.var_slot_start[tc.var_idx]) + ts.rel_slot;
        if (base_s > 0) try self.a.add_ri32(.x2, .x2, base_s);
        try self.a.ldr_reg32_lsl2(.x0, r_cur, .x2);
        try self.emit_check_packed_type_slot(ts.set_idx, inst.flags != 0, false, inst, abs_pc, rel);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    // ---------------------------------------------------------------- arithmetic & comparisons

    fn emit_neg_op(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.x0);
        try self.a.sub_ri32(.x9, .x0, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri32(.x9, small_int_zero * 2);
        try self.a.sub_rr32(.x0, .x9, .x0);
        try self.tos_replace_1(.x0);
        try self.push_cold(.{
            .kind = .tier_a_neg,
            .patch_pos = j1,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = self.a.pos(),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
        assert(self.tos_depth <= 2);
    }

    fn emit_arith_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.op == .neg) return self.emit_neg_op(abs_pc, rel);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.x0, .x1);
        try self.a.sub_ri32(.x9, .x0, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x9, .x1, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j2 = try self.a.b_cond_placeholder(.cs);
        var j3: ?u32 = null;
        if (inst.op == .lt or inst.op == .le or inst.op == .gt or inst.op == .ge) {
            const cc: a64.Cc = switch (inst.op) {
                .lt => .cc,
                .le => .ls,
                .gt => .hi,
                .ge => .cs,
                else => unreachable,
            };
            try self.a.cmp_rr32(.x0, .x1);
            try self.a.cset32(.x0, cc);
        } else {
            switch (inst.op) {
                .add => {
                    try self.a.sub_ri32(.x9, .x0, small_int_zero);
                    try self.a.add_rr32(.x0, .x1, .x9);
                },
                .sub => {
                    try self.a.sub_rr32(.x9, .x0, .x1);
                    try self.a.add_ri32(.x0, .x9, small_int_zero);
                },
                .mul => {
                    try self.a.sub_ri32(.x2, .x0, small_int_zero);
                    try self.a.sub_ri32(.x3, .x1, small_int_zero);
                    try self.a.mul32(.x2, .x2, .x3);
                    try self.a.add_ri32(.x0, .x2, small_int_zero);
                },
                else => unreachable,
            }
            try self.a.sub_ri32(.x9, .x0, small_int_base);
            try self.a.cmp_ri32(.x9, small_int_count);
            j3 = try self.a.b_cond_placeholder(.cs);
        }
        try self.tos_replace_2_with_1(.x0);
        const res_pos = self.a.pos();
        const op_aux: u64 = @intFromEnum(inst.op);
        for ([_]?u32{ j1, j2, j3 }) |mj| {
            const jp = mj orelse continue;
            try self.push_cold(.{
                .kind = .tier_a_arith,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = op_aux,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
        assert(self.tos_depth == 1);
    }

    // ---------------------------------------------------------------- equality & bool ops

    fn emit_eq_op(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.op == .eqv) {
            try self.tos_load_2(.x0, .x1);
            try self.a.cmp_ri32(.x0, 1);
            try self.push_cold_at(
                .eval_failed,
                try self.a.b_cond_placeholder(.hi),
                true,
                abs_pc,
                rel,
            );
            try self.a.cmp_ri32(.x1, 1);
            try self.push_cold_at(
                .eval_failed,
                try self.a.b_cond_placeholder(.hi),
                true,
                abs_pc,
                rel,
            );
            try self.a.cmp_rr32(.x0, .x1);
            try self.a.cset32(.x0, .eq);
            try self.tos_replace_2_with_1(.x0);
            return;
        }
        if (inst.flags != 0) {
            return self.emit_tier_a_inst_stack(
                @intFromPtr(&rt.jit_op_stack_misc),
                inst,
                abs_pc,
            );
        }
        const tos_in = self.tos_depth;
        const eq_val: u32 = @intFromBool(inst.op == .eq);
        try self.tos_load_2(.x0, .x1);
        try self.a.cmp_rr32(.x0, .x1);
        const j_eq = try self.a.b_cond_placeholder(.eq);
        // Fast inequality for small ints or bools:
        try self.a.orr_rr32(.x9, .x0, .x1);
        try self.a.cmp_ri32(.x9, 1);
        const j_ne1 = try self.a.b_cond_placeholder(.ls);
        try self.a.sub_ri32(.x9, .x0, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j_s1 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x9, .x1, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j_s2 = try self.a.b_cond_placeholder(.cs);
        self.a.patch_cond(j_ne1);
        try self.a.mov_ri32(.x0, 1 - eq_val);
        const j_done = try self.a.b_placeholder();
        self.a.patch_cond(j_eq);
        try self.a.mov_ri32(.x0, eq_val);
        self.a.patch_b(j_done);
        try self.tos_replace_2_with_1(.x0);
        const res_pos = self.a.pos();
        for ([_]u32{ j_s1, j_s2 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_eq_push,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @intFromBool(inst.op == .ne),
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_ret_exit(
        self: *JitCompiler,
        tag: u32,
        check_bool: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(tag == rt.out_val or tag == rt.out_bool);
        try self.tos_load_1(.x0);
        if (check_bool) {
            try self.a.cmp_ri32(.x0, 1);
            try self.push_cold_at(
                .eval_failed,
                try self.a.b_cond_placeholder(.hi),
                true,
                abs_pc,
                rel,
            );
        }
        try self.a.mov_ri32(.x9, tag);
        try self.a.str_u32(.x9, r_ctx, off_otag);
        try self.a.str_u32(.x0, r_ctx, off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        self.tos_depth = 0;
        assert(self.tos_depth == 0);
    }

    fn emit_bool_ctrl_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .not_op => {
                try self.tos_load_1(.x0);
                try self.a.cmp_ri32(.x0, 1);
                try self.push_cold_at(
                    .eval_failed,
                    try self.a.b_cond_placeholder(.hi),
                    true,
                    abs_pc,
                    rel,
                );
                try self.a.mov_ri32(.x9, 1);
                try self.a.eor_rr32(.x0, .x0, .x9);
                try self.tos_replace_1(.x0);
            },
            .to_bool => {
                try self.tos_load_1(.x0);
                try self.a.cmp_ri32(.x0, 1);
                try self.push_cold_at(
                    .eval_failed,
                    try self.a.b_cond_placeholder(.hi),
                    true,
                    abs_pc,
                    rel,
                );
            },
            .jmp => {
                try self.flush_tos();
                try self.emit_jump_to_rel(rel, inst.a);
            },
            .jmp_false, .jmp_true => try self.emit_jmp_cond(inst, abs_pc, rel),
            .jmp_false_keep, .jmp_true_keep => try self.emit_jmp_keep(inst, abs_pc, rel),
            .imp_check => try self.emit_imp_check(inst, abs_pc, rel),
            .guard_check => try self.emit_guard_check(abs_pc, rel),
            .ret_val => try self.emit_ret_exit(rt.out_val, false, abs_pc, rel),
            .ret_bool => try self.emit_ret_exit(rt.out_bool, true, abs_pc, rel),
            .case_fail => {
                try self.push_cold_at(
                    .eval_failed,
                    try self.a.b_placeholder(),
                    false,
                    abs_pc,
                    rel,
                );
                self.tos_depth = 0;
            },
            .fallback_ast => {
                try self.a.b_to(self.exit_fallback_pos);
                self.tos_depth = 0;
            },
            else => unreachable,
        }
        assert(self.tos_depth <= 2);
    }

    fn emit_jmp_cond(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(inst.op == .jmp_false or inst.op == .jmp_true);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        try self.flush_to_max(1);
        const reg: a64.Reg = if (self.tos_depth == 1) blk: {
            self.tos_depth = 0;
            break :blk r_tos0;
        } else blk: {
            try self.a.ldr_u32_pre(.x0, r_sp, -4);
            break :blk .x0;
        };
        try self.a.cmp_ri32(reg, 1);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = try self.a.b_cond_placeholder(.hi),
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        const cc: a64.Cc = if (inst.op == .jmp_false) .cc else .eq;
        try self.emit_cond_jump_to_rel(cc, rel, inst.a);
    }

    fn emit_jmp_keep(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(inst.op == .jmp_false_keep or inst.op == .jmp_true_keep);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        try self.flush_tos();
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.cmp_ri32(.x0, 1);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = try self.a.b_cond_placeholder(.hi),
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        const cc: a64.Cc = if (inst.op == .jmp_false_keep) .cc else .eq;
        try self.emit_cond_jump_to_rel(cc, rel, inst.a);
        try self.a.sub_ri64(r_sp, r_sp, 4);
    }

    fn emit_imp_check(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(inst.op == .imp_check and abs_pc < self.code.len);
        try self.flush_tos();
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.cmp_ri32(.x0, 1);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = try self.a.b_cond_placeholder(.hi),
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        const j_true = try self.a.b_cond_placeholder(.eq);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, r_sp, -4);
        try self.emit_jump_to_rel(rel, inst.a);
        self.a.patch_cond(j_true);
        try self.a.sub_ri64(r_sp, r_sp, 4);
    }

    fn emit_guard_check(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        try self.flush_to_max(1);
        const reg: a64.Reg = if (self.tos_depth == 1) blk: {
            self.tos_depth = 0;
            break :blk r_tos0;
        } else blk: {
            try self.a.ldr_u32_pre(.x0, r_sp, -4);
            break :blk .x0;
        };
        try self.a.cmp_ri32(reg, 1);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = try self.a.b_cond_placeholder(.hi),
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        const j_ok = try self.a.b_cond_placeholder(.eq);
        try self.a.ldr_u32(.x9, r_ctx, off_cp);
        try self.a.cbz_to(false, .x9, self.exit_action_done_pos);
        try self.push_cold(.{
            .kind = .guard_fail,
            .patch_pos = try self.a.b_placeholder(),
            .is_cond = false,
            .abs_pc = abs_pc,
            .rel_pc = rel,
        });
        self.a.patch_cond(j_ok);
    }

    // ---------------------------------------------------------------- field, apply, mem, builtins

    fn emit_field_access(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < self.model.field_names.len);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        const fname = self.model.field_names[inst.a];
        try self.tos_load_1(.x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, tag_record);
        const m0 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x1, .x8, entry_off_n);
        const m1 = try self.a.cbz_placeholder(false, .x1);
        try self.a.cmp_ri32(.x1, 8);
        const m2 = try self.a.b_cond_placeholder(.hi);
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.add_rr64_sh(.x9, .x9, .x2, .lsl, 2);
        try self.a.mov_ri32(.x3, 0);
        try self.a.mov_ri32(.x4, fname);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x3);
        try self.a.cmp_rr32(.x5, .x4);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x3, .x3, 1);
        try self.a.cmp_rr32(.x3, .x1);
        try self.a.b_cond_to(.cc, lp);
        const m3 = try self.a.b_placeholder();
        self.a.patch_cond(j_hit);
        try self.a.add_rr32(.x3, .x3, .x1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        for ([_]struct { p: u32, c: bool }{
            .{ .p = m0, .c = true },
            .{ .p = m1, .c = true },
            .{ .p = m2, .c = true },
            .{ .p = m3, .c = false },
        }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_field,
                .patch_pos = jp.p,
                .is_cond = jp.c,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = inst.a,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_fcn_apply(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.a == 1) {
            const tos_in = self.tos_depth;
            try self.tos_load_2(.x0, .x1);
            try self.emit_resolve_entry_x8_ids_x9();
            try self.a.ldrb_u(.x2, .x8, entry_off_tag);
            try self.a.cmp_ri32(.x2, tag_tuple);
            const m0 = try self.a.b_cond_placeholder(.ne);
            try self.a.sub_ri32(.x2, .x1, small_int_zero + 1);
            try self.a.ldr_u32(.x3, .x8, entry_off_n);
            try self.a.cmp_rr32(.x2, .x3);
            const m1 = try self.a.b_cond_placeholder(.cs);
            try self.a.ldr_u32(.x3, .x8, entry_off_a);
            try self.a.add_rr32(.x2, .x2, .x3);
            try self.a.ldr_reg32_lsl2(.x0, .x9, .x2);
            try self.tos_replace_2_with_1(.x0);
            const res_pos = self.a.pos();
            for ([_]u32{ m0, m1 }) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_apply1,
                    .patch_pos = jp,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = res_pos,
                    .tos_in = tos_in,
                    .tos_out = self.tos_depth,
                });
            }
            return;
        }
        try self.flush_tos();
        if (inst.a == 2) {
            try self.a.mov_rr64(.x0, r_ctx);
            try self.a.ldr_u32(.x1, r_sp, -12);
            try self.a.ldr_u32(.x2, r_sp, -8);
            try self.a.ldr_u32(.x3, r_sp, -4);
            try self.a.call_abs(@intFromPtr(&rt.jit_op_fcn_apply2));
            try self.emit_check_u64_err(abs_pc);
            try self.a.str_u32(.x0, r_sp, -12);
            try self.a.sub_ri64(r_sp, r_sp, 8);
            return;
        }
        return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
    }

    fn emit_membership_intv(self: *JitCompiler, j_intv: u32) error{OutOfMemory}![3]u32 {
        assert(j_intv < self.a.pos());
        assert(self.code.len > 0);
        self.a.patch_cond(j_intv);
        try self.a.sub_ri32(.x2, .x1, small_int_base);
        try self.a.cmp_ri32(.x2, small_int_count);
        const m5 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x2, .x1, small_int_zero);
        try self.a.sxtw(.x2, .x2);
        try self.a.ldr_u64(.x3, .x8, entry_off_i);
        try self.a.cmp_rr64(.x2, .x3);
        const j_miss3 = try self.a.b_cond_placeholder(.lt);
        try self.a.ldr_u32(.x4, .x8, entry_off_a);
        try self.a.ldr_u32(.x5, .x8, entry_off_b);
        try self.a.lsl_ri64(.x5, .x5, 32);
        try self.a.orr_rr64(.x4, .x4, .x5);
        try self.a.cmp_rr64(.x2, .x4);
        const j_miss4 = try self.a.b_cond_placeholder(.gt);
        return .{ m5, j_miss3, j_miss4 };
    }

    fn emit_membership(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        const want_in: u32 = @intFromBool(inst.op == .in_set);
        try self.tos_load_2(.x1, .x0); // x1 = elem, x0 = set
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, tag_set_enum);
        const m0 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x2, .x8, entry_off_b);
        const m1 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, .x8, entry_off_n);
        try self.a.cmp_ri32(.x3, 32);
        const m2 = try self.a.b_cond_placeholder(.hi);
        const j_empty = try self.a.cbz_placeholder(false, .x3);
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.add_rr64_sh(.x9, .x9, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.cmp_rr32(.x5, .x1);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, lp);
        self.a.patch_cond(j_empty);
        try self.a.ldrb_u(.x2, .x8, entry_off_deep);
        const m3 = try self.a.cbz_placeholder(false, .x2);
        try self.a.cmp_ri32(.x1, 1);
        const j_miss1 = try self.a.b_cond_placeholder(.ls);
        try self.a.sub_ri32(.x2, .x1, small_int_base);
        try self.a.cmp_ri32(.x2, small_int_count);
        const j_miss2 = try self.a.b_cond_placeholder(.cc);
        const m4 = try self.a.b_placeholder();

        const iv = try self.emit_membership_intv(j_intv);
        self.a.patch_cond(j_hit);
        try self.a.mov_ri32(.x0, want_in);
        const j_done = try self.a.b_placeholder();
        for ([_]u32{ j_miss1, j_miss2, iv[1], iv[2] }) |jm| self.a.patch_cond(jm);
        try self.a.mov_ri32(.x0, 1 - want_in);
        self.a.patch_b(j_done);
        try self.tos_replace_2_with_1(.x0);
        const res_pos = self.a.pos();
        const patches = [_]u32{ m0, m1, m2, m3, m4, iv[0] };
        for (patches, 0..) |jp, idx| {
            try self.push_cold(.{
                .kind = .tier_a_mem,
                .patch_pos = jp,
                .is_cond = idx != 4,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = want_in,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
        assert(self.tos_depth == 1);
    }

    fn emit_check_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.flags <= 2);
        assert(self.unit_base + rel == abs_pc);
        if (inst.flags == 2) {
            return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
        }
        try self.tos_load_1(.x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        const base_t: u32 = if (inst.flags == 0) tag_set_enum else tag_tuple;
        const span_t: u32 = if (inst.flags == 0)
            tag_any_set - tag_set_enum
        else
            tag_fcn - tag_tuple;
        try self.a.sub_ri32(.x2, .x2, base_t);
        try self.a.cmp_ri32(.x2, span_t);
        try self.push_cold_at(
            .eval_failed,
            try self.a.b_cond_placeholder(.hi),
            true,
            abs_pc,
            rel,
        );
    }

    fn emit_builtin_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const fn_id: stdlib.Fn = @enumFromInt(inst.a);
        if (inst.b != 1 or (fn_id != .len and fn_id != .head and fn_id != .cardinality)) {
            return self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), inst, abs_pc);
        }
        const tos_in = self.tos_depth;
        const want_tag: u8 = if (fn_id == .cardinality) tag_set_enum else tag_tuple;
        try self.tos_load_1(.x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, want_tag);
        const m0 = try self.a.b_cond_placeholder(.ne);
        var m_extra: [3]?u32 = .{ null, null, null };
        switch (fn_id) {
            .len => {
                try self.a.ldr_u32(.x0, .x8, entry_off_n);
                try self.a.cmp_ri32(.x0, 1024);
                m_extra[0] = try self.a.b_cond_placeholder(.hi);
                try self.a.add_ri32(.x0, .x0, small_int_zero);
            },
            .head => {
                try self.a.ldr_u32(.x1, .x8, entry_off_n);
                m_extra[0] = try self.a.cbz_placeholder(false, .x1);
                try self.a.ldr_u32(.x2, .x8, entry_off_a);
                try self.a.ldr_reg32_lsl2(.x0, .x9, .x2);
            },
            .cardinality => {
                try self.a.ldrb_u(.x2, .x8, entry_off_deep);
                m_extra[0] = try self.a.cbz_placeholder(false, .x2);
                try self.a.ldr_u32(.x2, .x8, entry_off_b);
                m_extra[1] = try self.a.cbnz_placeholder(false, .x2);
                try self.a.ldr_u32(.x0, .x8, entry_off_n);
                try self.a.cmp_ri32(.x0, 1024);
                m_extra[2] = try self.a.b_cond_placeholder(.hi);
                try self.a.add_ri32(.x0, .x0, small_int_zero);
            },
            else => unreachable,
        }
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        const ibits: u64 = @bitCast(inst);
        for ([_]?u32{ m0, m_extra[0], m_extra[1], m_extra[2] }) |mj| {
            const jp = mj orelse continue;
            try self.push_cold(.{
                .kind = .tier_a_stack_misc,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = ibits,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    // ---------------------------------------------------------------- actions & choice points

    fn emit_action_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        if (inst.op != .assign_nxt or inst.flags != 0) try self.flush_tos();
        switch (inst.op) {
            .unchanged_var => try self.emit_unchanged_var(inst.a, abs_pc, rel),
            .unchanged_mask => try self.emit_unchanged_mask(inst, abs_pc, rel),
            .assign_nxt => if (inst.flags != 0)
                return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc)
            else
                try self.emit_assign_nxt(inst.a, abs_pc, rel),
            .assign_nxt_set_add => try self.emit_assign_set_add(inst, abs_pc, rel),
            .choice_disj => try self.emit_choice_disj(inst.a, abs_pc),
            .emit_action => try self.emit_emit_action(abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_unchanged_var(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (self.schema == null or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        try self.push_cold_at(
            .tier_b_action,
            try self.a.b_cond_placeholder(.ne),
            true,
            abs_pc,
            rel,
        );
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
    }

    fn emit_unchanged_mask(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (self.schema == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const mask: u64 = @as(u64, inst.a) | (@as(u64, inst.b) << 16);
        try self.a.mov_ri64(.x1, mask);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u32(.x5, r_ctx, off_cp);
        const j_cp = try self.a.cbnz_placeholder(false, .x5);
        try self.a.add_ri32(.x2, .x2, @intCast(@popCount(mask)));
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        const j_done = try self.a.b_placeholder();
        self.a.patch_cond(j_cp);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        var rem = mask;
        while (rem != 0) {
            const vi: u32 = @intCast(@ctz(rem));
            rem &= rem - 1;
            try self.a.mov_ri32(.x4, vi);
            try self.a.strb_reg(.x4, .x3, .x2);
            try self.a.add_ri32(.x2, .x2, 1);
        }
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        self.a.patch_b(j_done);
        try self.push_cold_at(.tier_b_action, j_dup, true, abs_pc, rel);
    }

    fn emit_assign_set_add(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const is_const = (inst.flags & 1) != 0;
        const is_del = (inst.flags & 2) != 0;
        if (!is_const or inst.a >= sc.n_vars or inst.a >= 64 or
            inst.b == packed_row.BitsetUniv.bit_none)
        {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(inst.a);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        try self.emit_ensure_nxt_copied();
        const slot_off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, inst.b >> 5)) * 4;
        const bmask: u32 = @as(u32, 1) << @intCast(inst.b & 31);
        try self.a.ldr_u32(.x2, r_cur, slot_off);
        if (is_del) {
            try self.a.mov_ri32(.x3, ~bmask);
            try self.a.and_rr32(.x2, .x2, .x3);
        } else {
            try self.a.mov_ri32(.x3, bmask);
            try self.a.orr_rr32(.x2, .x2, .x3);
        }
        try self.a.str_u32(.x2, r_nxtp, slot_off);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        try self.a.mov_ri32(.x4, inst.a);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        try self.push_cold_at(.tier_b_action, j_dup, true, abs_pc, rel);
    }

    fn emit_assign_nxt_unpacked(
        self: *JitCompiler,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.schema == null);
        if (vi >= general_ir.max_mask_vars) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.a.ldr_u64(.x8, r_ctx, off_nxtb);
        try self.a.ldr_u32(.x1, .x8, @as(i32, vi) * 4);
        try self.a.cmn_ri32(.x1, 1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        if (tos_in == 0) {
            try self.a.ldr_u32_pre(.x0, r_sp, -4);
            try self.a.str_u32(.x0, .x8, @as(i32, vi) * 4);
        } else {
            try self.a.str_u32(r_tos0, .x8, @as(i32, vi) * 4);
            self.tos_depth = 0;
        }
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x5, r_ctx, off_trail);
        try self.a.mov_ri32(.x6, vi);
        try self.a.strb_reg(.x6, .x5, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        try self.push_cold(.{
            .kind = .tier_b_action,
            .patch_pos = j_dup,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .tos_in = tos_in,
        });
        assert(self.tos_depth == 0);
    }

    fn emit_assign_nxt(self: *JitCompiler, vi: u16, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse return self.emit_assign_nxt_unpacked(vi, abs_pc, rel);
        if (vi >= sc.n_vars or vi >= 64 or sc.nodes[sc.var_roots[vi]].kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, off_nmask);
        try self.a.tst_rr64(.x4, .x3);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        try self.emit_ensure_nxt_copied();
        try self.tos_load_1(.x0);
        try self.a.ldr_u32(.x2, r_ctx, off_p2l_len);
        try self.a.cmp_rr32(.x0, .x2);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x5, r_ctx, off_p2l_ptr);
        try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
        try self.a.cmn_ri32(.x1, 1);
        const j2 = try self.a.b_cond_placeholder(.eq);
        const store_pos = self.a.pos();
        try self.tos_pop_1_commit();
        try self.a.str_u32(.x1, r_nxtp, @as(i32, sc.var_slot_start[vi]) * 4);
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, off_nmask);
        try self.a.orr_rr64(.x4, .x4, .x3);
        try self.a.str_u64(.x4, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x5, r_ctx, off_trail);
        try self.a.mov_ri32(.x6, vi);
        try self.a.strb_reg(.x6, .x5, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        try self.push_cold(.{
            .kind = .tier_b_action,
            .patch_pos = j_dup,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .tos_in = tos_in,
        });
        for ([_]u32{ j1, j2 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_intern_assign,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = store_pos,
                .aux = vi,
                .tos_in = tos_in,
            });
        }
        assert(self.tos_depth == 0);
    }

    fn emit_choice_disj(self: *JitCompiler, target_rel: u16, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and target_rel < self.unit_len);
        assert(self.tos_depth == 0);
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.a.cmp_ri32(.x0, 64);
        try self.a.b_cond_to(.cs, self.exit_fallback_pos);
        try self.a.mov_ri32(.x9, @intCast(cp_size));
        try self.a.mul64(.x1, .x0, .x9);
        try self.a.ldr_u64(.x2, r_ctx, off_vm);
        try self.a.mov_ri32(.x9, vm_off_cps);
        try self.a.add_rr64(.x2, .x2, .x9);
        try self.a.add_rr64(.x1, .x1, .x2); // x1 = &vm.cps[cp]
        try self.a.strb_u(a64.xzr, .x1, cp_off_kind);
        try self.a.mov_ri32(.x9, self.unit_base + target_rel);
        try self.a.str_u32(.x9, .x1, cp_off_alt);
        try self.a.ldr_u32(.x9, r_ctx, off_nasg);
        try self.a.str_u32(.x9, .x1, cp_off_trail);
        try self.a.sub_rr64(.x9, r_sp, r_sbase);
        try self.a.lsr_ri32(.x9, .x9, 2);
        try self.a.strh_u(.x9, .x1, cp_off_sp);
        try self.a.ldr_u32(.x9, r_ctx, off_lp);
        try self.a.strh_u(.x9, .x1, cp_off_lp);
        try self.a.ldr_u32(.x9, r_ctx, off_bp);
        try self.a.strh_u(.x9, .x1, cp_off_bp);
        try self.a.ldr_u32(.x9, r_ctx, off_ep);
        try self.a.strh_u(.x9, .x1, cp_off_ep);
        try self.a.ldr_u32(.x9, r_ctx, off_tp);
        try self.a.strh_u(.x9, .x1, cp_off_tp);
        try self.a.add_ri32(.x0, .x0, 1);
        try self.a.str_u32(.x0, r_ctx, off_cp);
    }

    fn emit_emit_action(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (self.schema == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.a.ldr_u64(.x0, r_ctx, off_orows);
        const j_no_emit = try self.a.cbz_placeholder(true, .x0);
        try self.a.ldr_u32(.x1, r_ctx, off_nasg);
        try self.a.ldr_u32(.x2, r_ctx, off_nvars);
        try self.a.cmp_rr32(.x1, .x2);
        const j_incomp = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x3, r_ctx, off_stride);
        try self.a.ldr_u64(.x4, .x0, al_off_len);
        try self.a.add_rr64(.x5, .x4, .x3);
        try self.a.ldr_u64(.x6, .x0, al_off_cap);
        try self.a.cmp_rr64(.x5, .x6);
        const j_grow1 = try self.a.b_cond_placeholder(.hi);
        try self.a.ldr_u64(.x1, r_ctx, off_acts);
        try self.a.ldr_u64(.x7, .x1, al_off_len);
        try self.a.ldr_u64(.x6, .x1, al_off_cap);
        try self.a.cmp_rr64(.x7, .x6);
        const j_grow2 = try self.a.b_cond_placeholder(.cs);
        // Copy stride u32s from r_cur (if nxt_copied == 0) or r_nxtp into out_rows[len..len+stride]
        try self.a.ldr_u64(.x8, .x0, al_off_ptr);
        try self.a.add_rr64_sh(.x8, .x8, .x4, .lsl, 2);
        try self.a.ldr_u32(.x9, r_ctx, off_ncopied);
        try self.a.cmp_ri32(.x9, 0);
        try self.a.csel64(.x9, r_cur, r_nxtp, .eq);
        try self.a.mov_ri32(.x10, 0);
        const j_z = try self.a.cbz_placeholder(false, .x3);
        const cp_lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x11, .x9, .x10);
        try self.a.str_reg32_lsl2(.x11, .x8, .x10);
        try self.a.add_ri32(.x10, .x10, 1);
        try self.a.cmp_rr32(.x10, .x3);
        try self.a.b_cond_to(.cc, cp_lp);
        self.a.patch_cond(j_z);
        try self.a.str_u64(.x5, .x0, al_off_len);
        try self.a.ldr_u64(.x8, .x1, al_off_ptr);
        try self.a.ldr_u32(.x9, r_ctx, off_actid);
        try self.a.str_reg32_lsl2(.x9, .x8, .x7);
        try self.a.add_ri64(.x7, .x7, 1);
        try self.a.str_u64(.x7, .x1, al_off_len);
        // Backtrack if cp > 0, else exit_action_done!
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.a.cbz_to(false, .x0, self.exit_action_done_pos);
        try self.a.mov_ri32(.x1, abs_pc);
        try self.a.b_to(self.shared_guard_fail_pos);
        for ([_]u32{ j_no_emit, j_incomp, j_grow1, j_grow2 }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, true, abs_pc, rel);
        }
    }

    // ---------------------------------------------------------------- loops, calls & thunks

    fn emit_call_def(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        try self.flush_tos();
        if (inst.flags != 0 or inst.a >= self.model.rec_defs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
        }
        const def = self.model.rec_defs[inst.a];
        if (def.arity == 0 and inst.a < 64) {
            try self.a.ldr_u32(.x0, r_ctx, off_pdepth);
            const j1 = try self.a.cbnz_placeholder(false, .x0);
            try self.a.ldr_u64(.x0, r_ctx, off_call0m);
            try self.a.mov_ri64(.x1, @as(u64, 1) << @intCast(inst.a));
            try self.a.tst_rr64(.x0, .x1);
            const j2 = try self.a.b_cond_placeholder(.eq);
            try self.a.ldr_u64(.x8, r_ctx, off_vm);
            try self.a.mov_ri32(.x9, vm_off_call0 + @as(u32, inst.a) * 4);
            try self.a.add_rr64(.x8, .x8, .x9);
            try self.a.ldr_u32(.x0, .x8, 0);
            try self.emit_stack_push_w0();
            try self.push_cold_at(.tier_b_call_ret, j1, true, abs_pc, rel);
            if (!def.is_pure) {
                try self.push_cold_at(.tier_b_call_ret, j2, true, abs_pc, rel);
                return;
            }
            const j_done = try self.a.b_placeholder();
            self.a.patch_cond(j2);
            try self.emit_call_def_memo_probe(inst.a, abs_pc, rel);
            self.a.patch_b(j_done);
            return;
        }
        if (def.is_pure) return self.emit_call_def_memo_probe(inst.a, abs_pc, rel);
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }

    fn emit_call_def_memo_probe(
        self: *JitCompiler,
        def_id: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and def_id < self.model.rec_defs.len);
        assert(self.tos_depth == 0);
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, def_id);
        try self.a.call_abs(@intFromPtr(&rt.jit_try_call_memo));
        try self.a.ldr_u64(r_sp, r_ctx, off_sp);
        try self.a.ldp_off(r_pent, r_pids, r_ctx, off_pent);
        try self.a.cmp_ri32(.x0, 1);
        try self.push_cold_at(
            .tier_b_call_ret,
            try self.a.b_cond_placeholder(.eq),
            true,
            abs_pc,
            rel,
        );
        try self.push_cold_at(.err_ret, try self.a.b_cond_placeholder(.hi), true, abs_pc, rel);
    }

    fn emit_load_or_call_thunk(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        try self.flush_tos();
        if (inst.b >= self.unit_len or rel + 1 >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
        }
        try self.a.ldr_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        try self.a.cmn_ri32(.x0, 1);
        const j_miss = try self.a.b_cond_placeholder(.eq);
        try self.emit_stack_push_w0();
        const j_done = try self.a.b_placeholder();
        self.a.patch_cond(j_miss);
        try self.a.ldr_u32(.x1, r_ctx, off_tp);
        try self.a.cmp_ri32(.x1, @intCast(general_ir.max_vm_thunks));
        try self.a.b_cond_to(.cs, self.exit_fallback_pos);
        try self.a.ldr_u64(.x8, r_ctx, off_vm);
        try self.a.mov_ri32(.x9, vm_off_thunk_ret);
        try self.a.add_rr64(.x8, .x8, .x9);
        try self.a.mov_ri32(.x2, abs_pc + 1);
        try self.a.str_reg32_lsl2(.x2, .x8, .x1);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.str_u32(.x1, r_ctx, off_tp);
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_b(j_done);
    }

    fn emit_ret_thunk(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        try self.flush_tos();
        assert(self.tos_depth == 0);
        try self.a.ldr_u32(.x1, r_ctx, off_tp);
        try self.a.sub_ri32(.x1, .x1, 1);
        try self.a.str_u32(.x1, r_ctx, off_tp);
        try self.a.ldr_u64(.x8, r_ctx, off_vm);
        try self.a.mov_ri32(.x9, vm_off_thunk_ret);
        try self.a.add_rr64(.x8, .x8, .x9);
        try self.a.ldr_reg32_lsl2(.x0, .x8, .x1);
        try self.a.ldr_u64(.x9, r_ctx, off_p2o);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x0);
        try self.a.add_rr64(.x0, .x0, r_cbase);
        try self.a.br(.x0);
    }

    fn emit_loop_op(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        try self.flush_tos();
        switch (inst.op) {
            .quant_init => try self.emit_quant_init(inst, abs_pc, rel, .quant),
            .iter_push => try self.emit_quant_init(inst, abs_pc, rel, .iter),
            .choose_init => try self.emit_quant_init(inst, abs_pc, rel, .choose),
            .quant_next => try self.emit_quant_next(inst, abs_pc, rel, .quant),
            .iter_next => try self.emit_quant_next(inst, abs_pc, rel, .iter),
            .choose_next => try self.emit_quant_next(inst, abs_pc, rel, .choose),
            else => unreachable,
        }
    }

    fn emit_zero_lf_flags(
        self: *JitCompiler,
        lf_reg: a64.Reg,
        is_intv: u8,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(is_intv <= 1 and is_fa <= 1);
        assert(lf_reg != .sp_zr);
        try self.a.mov_ri32(.x9, is_intv);
        try self.a.strb_u(.x9, lf_reg, lf_off_intv);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_bitset);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_pair);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_seq);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_seq_rev);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_fcn_dom);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_rec_dom);
        try self.a.mov_ri32(.x9, is_fa);
        try self.a.strb_u(.x9, lf_reg, lf_off_forall);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_arity);
    }

    fn emit_quant_init_intv(
        self: *JitCompiler,
        inst: Inst,
        is_fa: u8,
        j_intv: u32,
    ) error{OutOfMemory}![3]u32 {
        assert(j_intv < self.a.pos() and is_fa <= 1);
        assert(self.tos_depth == 0);
        self.a.patch_cond(j_intv);
        try self.a.ldr_u64(.x1, .x8, entry_off_i); // lo
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.ldr_u32(.x3, .x8, entry_off_b);
        try self.a.lsl_ri64(.x3, .x3, 32);
        try self.a.orr_rr64(.x2, .x2, .x3); // hi
        try self.a.cmp_rr64(.x2, .x1);
        const j_empty2 = try self.a.b_cond_placeholder(.lt);
        try self.a.add_ri64(.x3, .x1, 1024);
        try self.a.cmp_ri64(.x3, small_int_count);
        const m3 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.add_ri32(.x4, .x1, small_int_zero);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.emit_push_loop_frame_intv(inst.a, is_fa);
        const j_done2 = try self.a.b_placeholder();
        return .{ j_empty2, m3, j_done2 };
    }

    fn emit_quant_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const is_fa: u8 = if (mode == .quant) (inst.flags & 1) else 0;
        const raw_f: u8 = inst.flags & ~domain_loop_flag;
        const arity: u8 = if (mode == .quant) (raw_f >> 1) else raw_f;
        if (arity != 0 or (inst.flags & domain_loop_flag) != 0 or
            (mode != .choose and inst.b >= self.unit_len))
        {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.ldr_u32(.x5, r_ctx, off_lp);
        try self.a.cmp_ri32(.x5, @intCast(general_ir.max_vm_loops));
        const m0 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.mov_rr32(.x6, .x0); // save set ValueId
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x1, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x1, tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x1, tag_set_enum);
        const m1 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x1, .x8, entry_off_b);
        const m2 = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldr_u32(.x2, .x8, entry_off_n);
        const j_empty1 = try self.a.cbz_placeholder(false, .x2);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.ldr_u32(.x3, .x8, entry_off_a);
        try self.a.ldr_reg32_lsl2(.x4, .x9, .x3);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.emit_push_loop_frame_set(inst.a, is_fa);
        const j_done1 = try self.a.b_placeholder();

        const iv = try self.emit_quant_init_intv(inst, is_fa, j_intv);
        self.a.patch_cond(j_empty1);
        self.a.patch_cond(iv[0]);
        switch (mode) {
            .quant => {
                try self.a.mov_ri32(.x9, is_fa);
                try self.a.str_u32(.x9, r_sp, -4);
                try self.emit_jump_to_rel(rel, inst.b);
            },
            .iter => {
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.emit_jump_to_rel(rel, inst.b);
            },
            .choose => try self.push_cold_at(
                .eval_failed,
                try self.a.b_placeholder(),
                false,
                abs_pc,
                rel,
            ),
        }
        self.a.patch_b(j_done1);
        self.a.patch_b(iv[2]);
        for ([_]u32{ m0, m1, m2, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, true, abs_pc, rel);
        }
    }

    fn emit_push_loop_frame_set(self: *JitCompiler, slot: u16, is_fa: u8) error{OutOfMemory}!void {
        assert(is_fa <= 1 and self.code.len > 0);
        assert(self.tos_depth == 0);
        // x5 = lp, x6 = set_c, x2 = len
        try self.a.mov_ri32(.x9, @intCast(lf_size));
        try self.a.mul64(.x3, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, off_loops);
        try self.a.add_rr64(.x3, .x3, .x4);
        try self.emit_zero_lf_flags(.x3, 0, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, off_lbase);
        try self.a.add_ri32(.x9, .x9, slot);
        try self.a.strh_u(.x9, .x3, lf_off_slot);
        try self.a.str_u32(.x6, .x3, lf_off_set_c);
        try self.a.str_u32(a64.xzr, .x3, lf_off_idx);
        try self.a.str_u32(.x2, .x3, lf_off_len);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, off_lp);
    }

    fn emit_push_loop_frame_intv(self: *JitCompiler, slot: u16, is_fa: u8) error{OutOfMemory}!void {
        assert(is_fa <= 1 and self.code.len > 0);
        assert(self.tos_depth == 0);
        // x5 = lp, x1 = lo, x2 = hi
        try self.a.mov_ri32(.x9, @intCast(lf_size));
        try self.a.mul64(.x3, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, off_loops);
        try self.a.add_rr64(.x3, .x3, .x4);
        try self.emit_zero_lf_flags(.x3, 1, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, off_lbase);
        try self.a.add_ri32(.x9, .x9, slot);
        try self.a.strh_u(.x9, .x3, lf_off_slot);
        try self.a.str_u64(.x1, .x3, lf_off_cur_i);
        try self.a.str_u64(.x2, .x3, lf_off_hi_i);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, off_lp);
    }

    fn emit_quant_next(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const loop_target: u32 = if (mode == .iter) inst.a else inst.b;
        if (inst.a >= self.unit_len or (mode != .iter and inst.b >= self.unit_len)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.ldr_u32(.x5, r_ctx, off_lp);
        try self.a.sub_ri32(.x5, .x5, 1);
        try self.a.mov_ri32(.x9, @intCast(lf_size));
        try self.a.mul64(.x6, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, off_loops);
        try self.a.add_rr64(.x6, .x6, .x4); // x6 = &loops[lp - 1]
        if (mode == .quant or mode == .choose) {
            try self.a.ldr_u32(.x0, r_sp, -4);
            try self.a.cmp_ri32(.x0, 1);
            try self.push_cold_at(
                .eval_failed,
                try self.a.b_cond_placeholder(.hi),
                true,
                abs_pc,
                rel,
            );
            if (mode == .quant) {
                try self.a.ldrb_u(.x1, .x6, lf_off_forall);
                try self.a.cmp_rr32(.x0, .x1);
                const j_cont = try self.a.b_cond_placeholder(.eq);
                try self.a.str_u32(.x5, r_ctx, off_lp);
                try self.emit_jump_to_rel(rel, inst.a);
                self.a.patch_cond(j_cont);
            } else {
                const j_false = try self.a.cbz_placeholder(false, .x0);
                try self.a.str_u32(.x5, r_ctx, off_lp);
                try self.a.ldr_u32(.x0, r_loc, @as(i32, inst.c) * 4);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_jump_to_rel(rel, inst.a);
                self.a.patch_cond(j_false);
            }
        }
        // Reject exotic loop kinds -> Tier B:
        try self.a.ldrb_u(.x1, .x6, lf_off_bitset);
        try self.a.ldrb_u(.x2, .x6, lf_off_pair);
        try self.a.orr_rr32(.x1, .x1, .x2);
        try self.a.ldrb_u(.x2, .x6, lf_off_seq);
        try self.a.orr_rr32(.x1, .x1, .x2);
        try self.a.ldrb_u(.x2, .x6, lf_off_fcn_dom);
        try self.a.orr_rr32(.x1, .x1, .x2);
        try self.a.ldrb_u(.x2, .x6, lf_off_rec_dom);
        try self.a.orr_rr32(.x1, .x1, .x2);
        try self.a.ldrb_u(.x2, .x6, lf_off_arity);
        try self.a.orr_rr32(.x1, .x1, .x2);
        const m0 = try self.a.cbnz_placeholder(false, .x1);
        try self.emit_quant_next_advance(loop_target, abs_pc, rel, mode, m0);
    }

    fn emit_quant_next_advance(
        self: *JitCompiler,
        loop_target: u32,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
        m0: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and loop_target < self.unit_len);
        assert(self.tos_depth == 0);
        const pop_more = mode == .quant or mode == .choose;
        try self.a.ldrb_u(.x1, .x6, lf_off_intv);
        const j_intv = try self.a.cbnz_placeholder(false, .x1);
        // Set enum advance:
        try self.a.ldr_u32(.x1, .x6, lf_off_idx);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.ldr_u32(.x2, .x6, lf_off_len);
        try self.a.cmp_rr32(.x1, .x2);
        const j_done1 = try self.a.b_cond_placeholder(.cs);
        try self.a.str_u32(.x1, .x6, lf_off_idx);
        try self.a.ldr_u32(.x0, .x6, lf_off_set_c);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldr_u32(.x3, .x8, entry_off_a);
        try self.a.add_rr32(.x3, .x3, .x1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
        try self.a.ldrh_u(.x3, .x6, lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x4, .x3);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.emit_jump_to_rel(rel, loop_target);

        // Interval advance:
        self.a.patch_cond(j_intv);
        try self.a.ldr_u64(.x1, .x6, lf_off_cur_i);
        try self.a.ldr_u64(.x2, .x6, lf_off_hi_i);
        try self.a.cmp_rr64(.x1, .x2);
        const j_done2 = try self.a.b_cond_placeholder(.ge);
        try self.a.add_ri64(.x1, .x1, 1);
        try self.a.add_ri64(.x3, .x1, 1024);
        try self.a.cmp_ri64(.x3, small_int_count);
        const m1 = try self.a.b_cond_placeholder(.cs);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.str_u64(.x1, .x6, lf_off_cur_i);
        try self.a.add_ri32(.x0, .x1, small_int_zero);
        try self.a.ldrh_u(.x3, .x6, lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x4, .x3);
        try self.emit_jump_to_rel(rel, loop_target);

        // Loop exhausted:
        self.a.patch_cond(j_done1);
        self.a.patch_cond(j_done2);
        try self.a.str_u32(.x5, r_ctx, off_lp);
        if (mode == .quant) {
            try self.a.ldrb_u(.x0, .x6, lf_off_forall);
            try self.a.str_u32(.x0, r_sp, -4);
        } else if (mode == .choose) {
            try self.push_cold_at(.eval_failed, try self.a.b_placeholder(), false, abs_pc, rel);
        }
        try self.push_cold_at(.tier_b_loop, m0, true, abs_pc, rel);
        try self.push_cold_at(.tier_b_loop, m1, true, abs_pc, rel);
    }

    // ---------------------------------------------------------------- cold stubs

    fn emit_cold_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.shared_guard_fail_pos > 0);
        assert(self.code.len > 0);
        for (self.colds.items) |cs| {
            const pos = self.a.pos();
            if (cs.is_cond) {
                self.a.patch_cond_to(cs.patch_pos, pos);
            } else {
                self.a.patch_b_to(cs.patch_pos, pos);
            }
            try self.emit_one_cold(cs);
        }
    }

    fn emit_one_cold(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2 and cs.tos_out <= 2);
        switch (cs.kind) {
            .eval_failed => {
                try self.a.mov_ri32(.x9, rt.out_eval_failed);
                try self.a.str_u32(.x9, r_ctx, off_otag);
                try self.a.mov_ri32(.x9, cs.abs_pc);
                try self.a.str_u32(.x9, r_ctx, off_oval);
                try self.a.b_to(self.exit_epilogue_pos);
            },
            .guard_fail => {
                try self.a.mov_ri32(.x1, cs.abs_pc);
                try self.a.b_to(self.shared_guard_fail_pos);
            },
            .err_ret => {
                try self.a.mov_ri32(.x9, cs.abs_pc);
                try self.a.str_u32(.x9, r_ctx, off_oval);
                try self.a.b_to(self.exit_epilogue_pos);
            },
            .leaf_resolve => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr32(.x1, .x0);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.call_abs(@intFromPtr(&rt.jit_val_of_leaf));
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_arith => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, @intCast(cs.aux));
                try self.a.ldr_u32(.x2, r_sp, -8);
                try self.a.ldr_u32(.x3, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_neg => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_neg_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_eq_push => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -8);
                try self.a.ldr_u32(.x2, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_eq_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                if (cs.aux != 0) {
                    try self.a.mov_ri32(.x9, 1);
                    try self.a.eor_rr32(.x0, .x0, .x9);
                }
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            else => try self.emit_one_cold_rest(cs),
        }
    }

    fn emit_one_cold_rest(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2 and cs.tos_out <= 2);
        switch (cs.kind) {
            .tier_a_load_var, .tier_a_stack_misc => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.str_u64(r_sp, r_ctx, off_sp);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri64(.x1, cs.aux);
                const faddr: usize = if (cs.kind == .tier_a_load_var)
                    @intFromPtr(&rt.jit_op_load_var)
                else
                    @intFromPtr(&rt.jit_op_stack_misc);
                try self.a.call_abs(faddr);
                try self.emit_check_u32_err(cs.abs_pc);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_field => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -4);
                try self.a.mov_ri32(.x2, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_field_access));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_apply1 => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -8);
                try self.a.ldr_u32(.x2, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_fcn_apply1));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_mem => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, @intCast(cs.aux));
                try self.a.ldr_u32(.x2, r_sp, -8);
                try self.a.ldr_u32(.x3, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_membership));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .tier_a_intern_assign, .tier_b_action, .tier_b_loop, .tier_b_call_ret => {
                try self.emit_one_cold_tier_b(cs);
            },
            else => unreachable,
        }
    }

    fn emit_one_cold_tier_b(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2);
        try self.emit_flush_tos_exact(cs.tos_in);
        if (cs.kind == .tier_a_intern_assign) {
            try self.a.mov_rr64(.x0, r_ctx);
            try self.a.ldr_u32(.x1, r_sp, -4);
            try self.a.mov_ri32(.x2, @intCast(cs.aux));
            try self.a.call_abs(@intFromPtr(&rt.jit_intern_leaf));
            try self.emit_check_u64_err(cs.abs_pc);
            try self.a.ldr_u64(r_gleaf, r_ctx, off_gleaf);
            try self.a.mov_rr32(.x1, .x0);
            try self.emit_reload_tos_exact(cs.tos_in);
            try self.a.b_to(cs.resume_pos);
            return;
        }
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, cs.abs_pc);
        const faddr: usize = switch (cs.kind) {
            .tier_b_action => @intFromPtr(&rt.jit_op_action),
            .tier_b_loop => @intFromPtr(&rt.jit_op_loop),
            .tier_b_call_ret => @intFromPtr(&rt.jit_op_call_ret),
            else => unreachable,
        };
        try self.a.call_abs(faddr);
        try self.emit_load_pinned();
        try self.a.cbz_to(true, .x0, self.exit_epilogue_pos);
        try self.a.br(.x0);
    }
};

fn compile_units(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const value.ValuePool,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
    code: []const Inst,
    units: []const UnitSpan,
) error{OutOfMemory}!rt.CodeBuf {
    assert(code.len > 0 and units.len > 0);
    if (comptime !supported) return .{};
    const pc_to_off = try gpa.alloc(u32, code.len);
    errdefer gpa.free(pc_to_off);
    @memset(pc_to_off, invalid_pc);

    var comp: JitCompiler = .{
        .gpa = gpa,
        .model = model,
        .pool = pool,
        .pcode = pcode,
        .schema = schema,
        .code = code,
        .a = a64.Asm.init(gpa),
        .pc_to_off = pc_to_off,
    };
    defer comp.deinit();

    try comp.emit_shared_stubs();
    for (units) |u| try comp.compile_unit(u);
    const bytes = comp.a.buf.items;
    assert(bytes.len > 0);

    const bs_descs = try build_jit_bitset_descs(gpa, pcode, schema);
    errdefer if (bs_descs.len > 0) gpa.free(bs_descs);

    const mem = alloc_exec_mem(bytes) orelse {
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
    };
}

fn build_jit_bitset_descs(
    gpa: std.mem.Allocator,
    pcode: ?*const PackedCode,
    schema: ?*const PackedSchema,
) error{OutOfMemory}![]rt.JitBitsetDesc {
    assert(pcode == null or schema != null);
    const pc = pcode orelse return &.{};
    const sc = schema orelse return &.{};
    assert(sc.active);
    if (pc.bitset_descs.len == 0) return &.{};
    const out = try gpa.alloc(rt.JitBitsetDesc, pc.bitset_descs.len);
    for (pc.bitset_descs, 0..) |d, i| {
        const univ = sc.bitset_univ_of_var(d.vi);
        out[i] = .{
            .elems_ptr = if (univ) |u| @intFromPtr(u.elems.ptr) else 0,
            .mask_ptr = if (d.mask_off != invalid_u16)
                @intFromPtr(&pc.bitset_masks[d.mask_off])
            else
                0,
            .slot_start = sc.var_slot_start[d.vi],
            .slot_count = sc.var_slot_count[d.vi],
        };
    }
    return out;
}
