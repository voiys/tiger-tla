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
        assert(@sizeOf(rt.JitBitsetDesc) == 32);
        assert(@sizeOf(packed_row.RecBitSlot) == 16);
        assert(tag_tuple + 1 == tag_record and tag_record + 1 == tag_fcn);
        for (std.meta.tags(value.Tag)) |t| {
            const u = @intFromEnum(t);
            const in_range = u >= tag_set_enum and u <= tag_any_set;
            assert(in_range == value.ValuePool.is_set_tag(t));
        }
        assert(ev_rel_nodes >= 0 and ev_rel_nodes + 32 <= 4000 and (ev_rel_nodes & 1) == 0);
        assert(ev_rel_slots >= 0 and ev_rel_slots + 32 <= 4000 and (ev_rel_slots & 1) == 0);
        assert(ev_rel_var >= 0 and ev_rel_var <= 4000 and (ev_rel_var & 1) == 0);
        assert(ev_rel_ldepth >= 0 and ev_rel_ldepth <= 4000 and (ev_rel_ldepth & 1) == 0);
        assert(ev_rel_packed >= 0 and ev_rel_packed <= 4000);
        assert(ev_rel_direct >= 0 and ev_rel_direct <= 4000);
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
const cp_off_slot: i32 = @intCast(@offsetOf(ChoicePoint, "slot_or_var"));
const cp_off_arity: i32 = @intCast(@offsetOf(ChoicePoint, "arity"));
const cp_off_set_c: i32 = @intCast(@offsetOf(ChoicePoint, "set_c"));
const cp_off_idx: i32 = @intCast(@offsetOf(ChoicePoint, "idx"));
const cp_off_len: i32 = @intCast(@offsetOf(ChoicePoint, "len"));
const cp_off_cur_i: i32 = @intCast(@offsetOf(ChoicePoint, "cur_i"));
const cp_off_hi_i: i32 = @intCast(@offsetOf(ChoicePoint, "hi_i"));

const vm_off_cps: u32 = @intCast(@offsetOf(VmExec, "cps"));
const vm_off_ev_buf: u32 = @intCast(@offsetOf(VmExec, "except_buf"));
const vm_off_ev_nodes: u32 = @intCast(@offsetOf(VmExec, "except_nodes"));
const vm_off_ev_slots: u32 = @intCast(@offsetOf(VmExec, "except_slots"));
const vm_off_ev_var: u32 = @intCast(@offsetOf(VmExec, "except_var"));
const vm_off_ev_packed: u32 = @intCast(@offsetOf(VmExec, "except_packed"));
const vm_off_ev_direct: u32 = @intCast(@offsetOf(VmExec, "except_direct"));
const vm_off_ev_ldepth: u32 = @intCast(@offsetOf(VmExec, "except_leaf_depth"));
const vm_ev_meta_base: u32 = (@min(
    @min(vm_off_ev_nodes, vm_off_ev_slots),
    @min(@min(vm_off_ev_var, vm_off_ev_ldepth), @min(vm_off_ev_packed, vm_off_ev_direct)),
)) & ~@as(u32, 7);
const ev_rel_nodes: i32 = @intCast(vm_off_ev_nodes - vm_ev_meta_base);
const ev_rel_slots: i32 = @intCast(vm_off_ev_slots - vm_ev_meta_base);
const ev_rel_var: i32 = @intCast(vm_off_ev_var - vm_ev_meta_base);
const ev_rel_packed: i32 = @intCast(vm_off_ev_packed - vm_ev_meta_base);
const ev_rel_direct: i32 = @intCast(vm_off_ev_direct - vm_ev_meta_base);
const ev_rel_ldepth: i32 = @intCast(vm_off_ev_ldepth - vm_ev_meta_base);
const vm_off_call0: u32 = @intCast(@offsetOf(VmExec, "call0_vals"));
const vm_off_call0_primed: u32 = @intCast(@offsetOf(VmExec, "call0_primed_vals"));
const vm_off_call0_pmask: u32 = @intCast(@offsetOf(VmExec, "jit_call0_primed_mask"));
const vm_off_thunk_ret: u32 = @intCast(@offsetOf(VmExec, "thunk_ret"));
const bs_off_elems: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "elems_ptr"));
const bs_off_mask: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "mask_ptr"));
const bs_off_start: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "slot_start"));
const bs_off_cnt: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "slot_count"));
const bs_off_is_nxt: i32 = @intCast(@offsetOf(rt.JitBitsetDesc, "is_nxt"));
const rbs_off_hash: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "hash"));
const rbs_off_voff: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "vals_off"));
const rbs_off_bit: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "bit_idx"));
const rbs_off_shape: i32 = @intCast(@offsetOf(packed_row.RecBitSlot, "shape_id"));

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
const off_nxts: i32 = @intCast(@offsetOf(JitCtx, "nxt_slots_ptr"));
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
const off_ev_leaf: i32 = @intCast(@offsetOf(JitCtx, "except_is_leaf"));
const off_ev_touched: i32 = @intCast(@offsetOf(JitCtx, "except_touched"));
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
const off_vstarts: i32 = @intCast(@offsetOf(JitCtx, "var_starts_ptr"));
const off_vcnts: i32 = @intCast(@offsetOf(JitCtx, "var_counts_ptr"));
const off_tcache: i32 = @intCast(@offsetOf(JitCtx, "type_cache_ptr"));
const off_sbase: i32 = @intCast(@offsetOf(JitCtx, "stack_base"));
const off_send: i32 = @intCast(@offsetOf(JitCtx, "stack_end"));
const off_trail: i32 = @intCast(@offsetOf(JitCtx, "trail_ptr"));
const off_loops: i32 = @intCast(@offsetOf(JitCtx, "loops_ptr"));
const off_all_loc: i32 = @intCast(@offsetOf(JitCtx, "all_locals_ptr"));
const off_vm: i32 = @intCast(@offsetOf(JitCtx, "vm_ptr"));
const off_cbase: i32 = @intCast(@offsetOf(JitCtx, "code_base"));
const off_p2o: i32 = @intCast(@offsetOf(JitCtx, "pc_to_off_ptr"));
const off_bs_descs: i32 = @intCast(@offsetOf(JitCtx, "bs_descs_ptr"));
const off_ev_dst: i32 = @intCast(@offsetOf(JitCtx, "except_dst"));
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
    const map_len = std.mem.alignForward(usize, bytes.len, std.heap.pageSize());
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

const ColdPatch = struct {
    pos: u32,
    is_cond: bool = true,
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
    tier_a_intern_ev,
    tier_a_intern_ev_rec,
    tier_a_intern_assign,
    tier_a_intern_assign_rec,
    tier_b_except,
    tier_b_action,
    tier_b_loop,
    tier_b_call_ret,
    fused_cmp_slow,
    fused_eq_slow,
    fused_eq_const_slow,
    fused_cmp_const_slow,
    fused_add_const_slow,
};

const ColdStub = struct {
    kind: ColdKind,
    patch_pos: u32,
    is_cond: bool = true,
    abs_pc: u32,
    rel_pc: u32,
    resume_pos: u32 = 0,
    aux: u64 = 0,
    aux2: u32 = 0,
    aux3: u32 = 0,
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
    cur_ev: u16 = invalid_u16,
    cur_ev_child: u16 = invalid_u16,
    cur_ev_nodes: [4]u16 = .{invalid_u16} ** 4,
    rel_offs: std.ArrayList(u32) = .empty,
    jumps: std.ArrayList(JumpPatch) = .empty,
    colds: std.ArrayList(ColdStub) = .empty,
    is_target: std.ArrayList(u8) = .empty,
    block_hw: std.ArrayList(u16) = .empty,
    tos_depth: u8 = 0,
    exit_epilogue_pos: u32 = 0,
    exit_action_done_pos: u32 = 0,
    exit_fallback_pos: u32 = 0,
    shared_guard_fail_pos: u32 = 0,
    shared_ensure_nxt_pos: u32 = 0,
    shared_resolve_scratch_pos: u32 = 0,
    shared_next_bitset_pos: u32 = 0,

    fn deinit(self: *JitCompiler) void {
        assert(self.code.len == self.pc_to_off.len);
        assert(self.tos_depth <= 2);
        self.a.deinit();
        self.rel_offs.deinit(self.gpa);
        self.jumps.deinit(self.gpa);
        self.colds.deinit(self.gpa);
        self.is_target.deinit(self.gpa);
        self.block_hw.deinit(self.gpa);
    }

    // ---------------------------------------------------------------- encoding helpers

    fn emit_b_cond_far(self: *JitCompiler, cc: a64.Cc, target: u32) error{OutOfMemory}!void {
        assert((target & 3) == 0 and self.code.len > 0);
        const diff = @as(i64, target) - @as(i64, self.a.pos());
        if (diff > -(1 << 19) and diff < (1 << 19)) {
            try self.a.b_cond_to(cc, target);
            return;
        }
        const skip = try self.a.b_cond_placeholder(cc.invert());
        try self.a.b_to(target);
        self.a.patch_cond(skip);
        assert(self.a.pos() > skip);
    }

    fn emit_cbz_far(
        self: *JitCompiler,
        is64: bool,
        reg: a64.Reg,
        target: u32,
    ) error{OutOfMemory}!void {
        assert((target & 3) == 0 and reg != .sp_zr);
        const diff = @as(i64, target) - @as(i64, self.a.pos());
        if (diff > -(1 << 19) and diff < (1 << 19)) {
            try self.a.cbz_to(is64, reg, target);
            return;
        }
        const skip = try self.a.cbnz_placeholder(is64, reg);
        try self.a.b_to(target);
        self.a.patch_cond(skip);
        assert(self.a.pos() > skip);
    }

    fn emit_cbnz_far(
        self: *JitCompiler,
        is64: bool,
        reg: a64.Reg,
        target: u32,
    ) error{OutOfMemory}!void {
        assert((target & 3) == 0 and reg != .sp_zr);
        const diff = @as(i64, target) - @as(i64, self.a.pos());
        if (diff > -(1 << 19) and diff < (1 << 19)) {
            try self.a.cbnz_to(is64, reg, target);
            return;
        }
        const skip = try self.a.cbz_placeholder(is64, reg);
        try self.a.b_to(target);
        self.a.patch_cond(skip);
        assert(self.a.pos() > skip);
    }

    fn emit_ldr_u32_idx_imm(
        self: *JitCompiler,
        dst: a64.Reg,
        base: a64.Reg,
        idx: u32,
    ) error{OutOfMemory}!void {
        assert(dst != .sp_zr and base != .sp_zr);
        assert(self.code.len > 0);
        if (idx <= 4095) {
            try self.a.ldr_u32(dst, base, @as(i32, @intCast(idx)) * 4);
        } else {
            try self.a.mov_ri32(.x17, idx);
            try self.a.ldr_reg32_lsl2(dst, base, .x17);
        }
    }

    fn emit_add_u32(
        self: *JitCompiler,
        dst: a64.Reg,
        src: a64.Reg,
        imm: u32,
    ) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (imm == 0) {
            if (dst != src) try self.a.mov_rr32(dst, src);
            return;
        }
        if (imm <= 4095) {
            try self.a.add_ri32(dst, src, imm);
        } else {
            try self.a.mov_ri32(.x17, imm);
            try self.a.add_rr32(dst, src, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_sub_u32(
        self: *JitCompiler,
        dst: a64.Reg,
        src: a64.Reg,
        imm: u32,
    ) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (imm == 0) {
            if (dst != src) try self.a.mov_rr32(dst, src);
            return;
        }
        if (imm <= 4095) {
            try self.a.sub_ri32(dst, src, imm);
        } else {
            try self.a.mov_ri32(.x17, imm);
            try self.a.sub_rr32(dst, src, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_cmp_u32(self: *JitCompiler, reg: a64.Reg, imm: u32) error{OutOfMemory}!void {
        assert(reg != .sp_zr and self.code.len > 0);
        if (imm <= 4095) {
            try self.a.cmp_ri32(reg, imm);
        } else {
            try self.a.mov_ri32(.x17, imm);
            try self.a.cmp_rr32(reg, .x17);
        }
        assert(self.a.pos() > 0);
    }

    fn emit_add_u64_imm(
        self: *JitCompiler,
        dst: a64.Reg,
        src: a64.Reg,
        imm: u32,
    ) error{OutOfMemory}!void {
        assert(dst != .sp_zr and src != .sp_zr);
        if (imm == 0) {
            if (dst != src) try self.a.mov_rr64(dst, src);
            return;
        }
        if (imm <= 4095) {
            try self.a.add_ri64(dst, src, imm);
        } else {
            try self.a.mov_ri32(.x17, imm);
            try self.a.add_rr64(dst, src, .x17);
        }
        assert(self.a.pos() > 0);
    }

    // ---------------------------------------------------------------- shared stubs

    fn emit_load_ev_meta_x7(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert((vm_ev_meta_base & 7) == 0);
        try self.a.ldr_u64(.x7, r_ctx, off_vm);
        try self.emit_add_u64_imm(.x7, .x7, vm_ev_meta_base);
    }

    fn emit_copy_slots_dyn_x17_x16_x11(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        // Input: x17 = dst, x16 = src, w11 = cnt. Clobbers x9, x10, x11, x16, x17.
        try self.a.cmp_ri32(.x11, 4);
        const j_lt4 = try self.a.b_cond_placeholder(.cc);
        const lp4 = self.a.pos();
        try self.a.ldp_post(.x9, .x10, .x16, 16);
        try self.a.stp_post(.x9, .x10, .x17, 16);
        try self.a.sub_ri32(.x11, .x11, 4);
        try self.a.cmp_ri32(.x11, 4);
        try self.a.b_cond_to(.cs, lp4);
        self.a.patch_cond(j_lt4);
        try self.a.cmp_ri32(.x11, 2);
        const j_lt2 = try self.a.b_cond_placeholder(.cc);
        try self.a.ldr_u64(.x9, .x16, 0);
        try self.a.str_u64(.x9, .x17, 0);
        try self.a.add_ri64(.x16, .x16, 8);
        try self.a.add_ri64(.x17, .x17, 8);
        try self.a.sub_ri32(.x11, .x11, 2);
        self.a.patch_cond(j_lt2);
        const j_done = try self.a.cbz_placeholder(false, .x11);
        try self.a.ldr_u32(.x9, .x16, 0);
        try self.a.str_u32(.x9, .x17, 0);
        self.a.patch_cond(j_done);
    }

    fn emit_copy_slots_u32(
        self: *JitCompiler,
        dst_reg: a64.Reg,
        src_reg: a64.Reg,
        cnt: u32,
    ) error{OutOfMemory}!void {
        assert(dst_reg != .x9 and dst_reg != .x10 and dst_reg != .x11);
        assert(src_reg != .x9 and src_reg != .x10 and src_reg != .x11);
        assert(dst_reg != .x16 and dst_reg != .x17 and src_reg != .x16 and src_reg != .x17);
        assert(cnt <= packed_row.max_flat_slots);
        if (cnt == 0) return;
        if (cnt > 32) {
            try self.a.mov_rr64(.x17, dst_reg);
            try self.a.mov_rr64(.x16, src_reg);
            try self.a.mov_ri32(.x11, cnt);
            return self.emit_copy_slots_dyn_x17_x16_x11();
        }
        var off: i32 = 0;
        var rem: u32 = cnt;
        while (rem >= 4) : ({
            rem -= 4;
            off += 16;
        }) {
            try self.a.ldp_off(.x9, .x10, src_reg, off);
            try self.a.stp_off(.x9, .x10, dst_reg, off);
        }
        if (rem >= 2) {
            try self.a.ldr_u64(.x9, src_reg, off);
            try self.a.str_u64(.x9, dst_reg, off);
            rem -= 2;
            off += 8;
        }
        if (rem == 1) {
            try self.a.ldr_u32(.x9, src_reg, off);
            try self.a.str_u32(.x9, dst_reg, off);
        }
    }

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
        try self.emit_shared_next_bitset();
        try self.emit_shared_guard_fail();
        assert(self.shared_guard_fail_pos > self.shared_next_bitset_pos);
    }

    fn emit_shared_ensure_nxt(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0);
        assert(self.code.len > 0);
        // Called via `bl`; copies `stride` u32s from r_cur to r_nxtp if nxt_copied == 0.
        // Clobbers x9, x10, x11, x16, x17. Preserves x0..x8, x12..x15, x19..x28.
        self.shared_ensure_nxt_pos = self.a.pos();
        if (self.schema) |sc| {
            try self.emit_copy_slots_u32(r_nxtp, r_cur, sc.total_slots);
        } else {
            try self.a.ldr_u32(.x11, r_ctx, off_stride);
            const j_done = try self.a.cbz_placeholder(false, .x11);
            try self.a.mov_rr64(.x16, r_cur);
            try self.a.mov_rr64(.x17, r_nxtp);
            try self.emit_copy_slots_dyn_x17_x16_x11();
            self.a.patch_cond(j_done);
        }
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

    /// shared_next_bitset(w0 = desc_idx, w1 = start_bit) -> w0 = next_bit or -1, w2 = elem.
    /// Clobbers x0..x3, x8..x11. Preserves x4..x7, x12..x15, x19..x28.
    fn emit_shared_next_bitset(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.shared_resolve_scratch_pos > 0 and self.code.len > 0);
        assert(@sizeOf(rt.JitBitsetDesc) == 32);
        self.shared_next_bitset_pos = self.a.pos();
        try self.a.ldr_u64(.x8, r_ctx, off_bs_descs);
        try self.a.add_rr64_sh(.x8, .x8, .x0, .lsl, 5);
        try self.a.ldr_u32(.x3, .x8, bs_off_cnt);
        try self.a.ldr_u32(.x10, .x8, bs_off_start);
        try self.a.ldr_u32(.x2, .x8, bs_off_is_nxt);
        try self.a.mov_rr64(.x0, r_cur);
        const j_cur = try self.a.cbz_placeholder(false, .x2);
        try self.a.ldr_u64(.x0, r_ctx, off_nxts);
        self.a.patch_cond(j_cur);
        try self.a.add_rr64_sh(.x10, .x0, .x10, .lsl, 2);
        try self.a.ldr_u64(.x9, .x8, bs_off_mask);

        try self.a.lsr_ri32(.x11, .x1, 5);
        try self.a.cmp_rr32(.x11, .x3);
        const j_none1 = try self.a.b_cond_placeholder(.cs);

        try self.a.ldr_reg32_lsl2(.x0, .x10, .x11);
        const j_nm1 = try self.a.cbz_placeholder(true, .x9);
        try self.a.ldr_reg32_lsl2(.x2, .x9, .x11);
        try self.a.and_rr32(.x0, .x0, .x2);
        self.a.patch_cond(j_nm1);
        try self.a.mov_ri32(.x2, 31);
        try self.a.and_rr32(.x2, .x1, .x2);
        try self.a.lsr_rr32(.x0, .x0, .x2);
        const j_lp = try self.a.cbz_placeholder(false, .x0);
        try self.a.rbit64(.x0, .x0);
        try self.a.clz64(.x0, .x0);
        try self.a.add_rr32(.x0, .x0, .x1);
        const j_found1 = try self.a.b_placeholder();

        const lp_pos = self.a.pos();
        self.a.patch_cond(j_lp);
        try self.a.add_ri32(.x11, .x11, 1);
        try self.a.cmp_rr32(.x11, .x3);
        const j_none2 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_reg32_lsl2(.x0, .x10, .x11);
        const j_nm2 = try self.a.cbz_placeholder(true, .x9);
        try self.a.ldr_reg32_lsl2(.x2, .x9, .x11);
        try self.a.and_rr32(.x0, .x0, .x2);
        self.a.patch_cond(j_nm2);
        try self.a.cbz_to(false, .x0, lp_pos);
        try self.a.rbit64(.x0, .x0);
        try self.a.clz64(.x0, .x0);
        try self.a.lsl_ri32(.x11, .x11, 5);
        try self.a.add_rr32(.x0, .x0, .x11);

        self.a.patch_b(j_found1);
        try self.a.ldr_u64(.x8, .x8, bs_off_elems);
        try self.a.ldr_reg32_lsl2(.x2, .x8, .x0);
        try self.a.ret();

        self.a.patch_cond(j_none1);
        self.a.patch_cond(j_none2);
        try self.a.mov_ri32(.x0, 0xFFFF_FFFF);
        try self.a.ret();
    }

    fn emit_bt_unwind_trail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.code.len > 0);
        assert(off_trail > 0 and off_vstarts > 0);
        // On entry: x12 = &cps[cp - 1], w2 = n_assigned (> w3 = c.trail_len), stride != 0.
        try self.a.ldr_u64(.x4, r_ctx, off_trail);
        try self.a.ldr_u64(.x5, r_ctx, off_nmask);
        try self.a.ldr_u32(.x6, r_ctx, off_ncopied);
        try self.a.ldr_u64(.x7, r_ctx, off_vstarts);
        try self.a.ldr_u64(.x8, r_ctx, off_vcnts);
        const lp = self.a.pos();
        try self.a.sub_ri32(.x2, .x2, 1);
        try self.a.ldrb_reg(.x0, .x4, .x2);
        try self.a.mov_ri64(.x9, 1);
        try self.a.lsl_rr64(.x9, .x9, .x0);
        try self.a.bic_rr64(.x5, .x5, .x9);
        const j_skip = try self.a.cbz_placeholder(false, .x6);
        try self.a.ldrh_reg_lsl1(.x9, .x7, .x0);
        try self.a.ldrh_reg_lsl1(.x11, .x8, .x0);
        const j_skip2 = try self.a.cbz_placeholder(false, .x11);
        try self.a.add_rr64_sh(.x16, r_cur, .x9, .lsl, 2);
        try self.a.add_rr64_sh(.x17, r_nxtp, .x9, .lsl, 2);
        try self.emit_copy_slots_dyn_x17_x16_x11();
        self.a.patch_cond(j_skip);
        self.a.patch_cond(j_skip2);
        try self.a.cmp_rr32(.x2, .x3);
        try self.a.b_cond_to(.hi, lp);
        try self.a.str_u64(.x5, r_ctx, off_nmask);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
    }

    fn emit_bt_validate_cp(self: *JitCompiler) error{OutOfMemory}![4]u32 {
        assert(self.a.pos() > 0 and self.code.len > 0);
        assert(small_int_count == 2049);
        // Input: x12 = &vm.cps[cp - 1].
        try self.a.ldrb_u(.x2, .x12, cp_off_kind);
        try self.a.cmp_ri32(.x2, 3);
        const js4 = try self.a.b_cond_placeholder(.hi);
        const j_ok_kind = try self.a.cbz_placeholder(false, .x2);
        try self.a.ldrb_u(.x3, .x12, cp_off_arity);
        const js5 = try self.a.cbnz_placeholder(false, .x3);
        try self.a.cmp_ri32(.x2, 1);
        const j_ok2 = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, 2);
        const j_chk_bs = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u64(.x0, .x12, cp_off_cur_i);
        try self.a.add_ri64(.x3, .x0, 1024);
        try self.a.cmp_ri64(.x3, small_int_count);
        const js7 = try self.a.b_cond_placeholder(.cs);
        const j_ok3 = try self.a.b_placeholder();
        self.a.patch_cond(j_chk_bs);
        try self.a.ldr_u64(.x0, r_ctx, off_bs_descs);
        const js_bs = try self.a.cbz_placeholder(true, .x0);
        self.a.patch_cond(j_ok_kind);
        self.a.patch_cond(j_ok2);
        self.a.patch_b(j_ok3);
        return .{ js4, js5, js7, js_bs };
    }

    fn emit_bt_dispatch_bitset(self: *JitCompiler) error{OutOfMemory}!u32 {
        assert(self.shared_next_bitset_pos > 0 and self.a.pos() > 0);
        assert(self.code.len > 0);
        try self.a.ldr_u32(.x0, .x12, cp_off_set_c);
        try self.a.ldr_u32(.x1, .x12, cp_off_idx);
        try self.a.ldr_u64(.x8, r_ctx, off_bs_descs);
        try self.a.add_rr64_sh(.x8, .x8, .x0, .lsl, 5);
        try self.a.ldr_u64(.x8, .x8, bs_off_elems);
        try self.a.ldr_reg32_lsl2(.x2, .x8, .x1);
        try self.a.ldrh_u(.x4, .x12, cp_off_slot);
        try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x2, .x5, .x4);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_bs_pop = try self.a.b_cond_placeholder(.mi);
        try self.a.str_u32(.x0, .x12, cp_off_idx);
        const j_go5 = try self.a.b_placeholder();
        self.a.patch_cond(j_bs_pop);
        try self.a.ldr_u32(.x3, r_ctx, off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, off_cp);
        return j_go5;
    }

    fn emit_bt_dispatch_kind(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.a.pos() > 0 and self.shared_next_bitset_pos > 0);
        assert(self.shared_resolve_scratch_pos > 0);
        try self.a.ldrb_u(.x2, .x12, cp_off_kind);
        const j_not_disj = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, r_ctx, off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, off_cp);
        const j_go1 = try self.a.b_placeholder();

        self.a.patch_cond(j_not_disj);
        try self.a.cmp_ri32(.x2, 1);
        const j_intv = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, .x12, cp_off_set_c);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldr_u32(.x0, .x8, entry_off_a);
        try self.a.ldr_u32(.x3, .x12, cp_off_idx);
        try self.a.add_rr32(.x0, .x0, .x3);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x0);
        try self.a.ldrh_u(.x4, .x12, cp_off_slot);
        try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x5, .x4);
        try self.a.add_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, .x12, cp_off_idx);
        try self.a.ldr_u32(.x4, .x12, cp_off_len);
        try self.a.cmp_rr32(.x3, .x4);
        const j_keep1 = try self.a.b_cond_placeholder(.cc);
        try self.a.ldr_u32(.x3, r_ctx, off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, off_cp);
        const j_go2 = try self.a.b_placeholder();

        self.a.patch_cond(j_intv);
        try self.a.cmp_ri32(.x2, 2);
        const j_bs = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u64(.x0, .x12, cp_off_cur_i);
        try self.a.add_ri32(.x3, .x0, small_int_zero);
        try self.a.ldrh_u(.x4, .x12, cp_off_slot);
        try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x3, .x5, .x4);
        try self.a.ldr_u64(.x3, .x12, cp_off_hi_i);
        try self.a.cmp_rr64(.x0, .x3);
        const j_pop2 = try self.a.b_cond_placeholder(.ge);
        try self.a.add_ri64(.x0, .x0, 1);
        try self.a.str_u64(.x0, .x12, cp_off_cur_i);
        const j_go3 = try self.a.b_placeholder();
        self.a.patch_cond(j_pop2);
        try self.a.ldr_u32(.x3, r_ctx, off_cp);
        try self.a.sub_ri32(.x3, .x3, 1);
        try self.a.str_u32(.x3, r_ctx, off_cp);
        const j_go4 = try self.a.b_placeholder();

        self.a.patch_cond(j_bs);
        const j_go5 = try self.emit_bt_dispatch_bitset();

        self.a.patch_b(j_go1);
        self.a.patch_cond(j_keep1);
        self.a.patch_b(j_go2);
        self.a.patch_b(j_go3);
        self.a.patch_b(j_go4);
        self.a.patch_b(j_go5);
        try self.a.ldr_u32(.x0, .x12, cp_off_alt);
        try self.a.ldr_u64(.x8, r_ctx, off_p2o);
        try self.a.ldr_reg32_lsl2(.x0, .x8, .x0);
        try self.a.add_rr64(.x0, .x0, r_cbase);
        try self.a.br(.x0);
    }

    fn emit_shared_guard_fail(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_action_done_pos > 0 and self.exit_epilogue_pos > 0);
        assert(self.shared_next_bitset_pos > 0);
        // Input: w1 = abs_pc. Assumes TOS already flushed to r_sp.
        self.shared_guard_fail_pos = self.a.pos();
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.emit_cbz_far(false, .x0, self.exit_action_done_pos);
        try self.a.str_u32(.x1, r_ctx, off_oval);

        try self.a.ldr_u32(.x2, r_ctx, off_bp);
        const js1 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.sub_ri32(.x0, .x0, 1);
        try self.a.mov_ri32(.x9, @intCast(cp_size));
        try self.a.mul64(.x12, .x0, .x9);
        try self.a.ldr_u64(.x2, r_ctx, off_vm);
        try self.emit_add_u64_imm(.x2, .x2, vm_off_cps);
        try self.a.add_rr64(.x12, .x12, .x2);
        try self.a.ldrh_u(.x2, .x12, cp_off_ep);
        try self.a.ldr_u32(.x3, r_ctx, off_ep);
        try self.a.cmp_rr32(.x2, .x3);
        const js2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldrh_u(.x2, .x12, cp_off_tp);
        try self.a.ldr_u32(.x3, r_ctx, off_tp);
        try self.a.cmp_rr32(.x2, .x3);
        const js3 = try self.a.b_cond_placeholder(.ne);
        const vjs = try self.emit_bt_validate_cp();

        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u32(.x3, .x12, cp_off_trail);
        try self.a.cmp_rr32(.x2, .x3);
        const j_no_unw = try self.a.b_cond_placeholder(.ls);
        try self.a.ldr_u32(.x4, r_ctx, off_stride);
        const js8 = try self.a.cbz_placeholder(false, .x4);
        try self.emit_bt_unwind_trail();

        self.a.patch_cond(j_no_unw);
        try self.a.ldrh_u(.x2, .x12, cp_off_sp);
        try self.a.add_rr64_sh(r_sp, r_sbase, .x2, .lsl, 2);
        try self.a.ldrh_u(.x2, .x12, cp_off_lp);
        try self.a.str_u32(.x2, r_ctx, off_lp);
        try self.emit_step_budget_check();
        try self.emit_bt_dispatch_kind();

        for ([_]u32{ js1, js2, js3, vjs[0], vjs[1], vjs[2], vjs[3], js8 }) |jp| {
            self.a.patch_cond(jp);
        }
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.ldr_u32(.x1, r_ctx, off_oval);
        try self.a.call_abs(@intFromPtr(&rt.jit_backtrack));
        try self.emit_load_pinned();
        try self.emit_cbz_far(true, .x0, self.exit_epilogue_pos);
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

    fn tos_load_at(self: *JitCompiler, dst: a64.Reg, from_top: u8) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and from_top <= 1);
        assert(dst != r_tos0 and dst != r_tos1);
        if (from_top == 0) return self.tos_load_1(dst);
        switch (self.tos_depth) {
            0 => try self.a.ldr_u32(dst, r_sp, -8),
            1 => try self.a.ldr_u32(dst, r_sp, -4),
            2 => try self.a.mov_rr32(dst, r_tos0),
            else => unreachable,
        }
    }

    fn tos_load_2(self: *JitCompiler, lo_dst: a64.Reg, hi_dst: a64.Reg) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and lo_dst != hi_dst);
        assert(self.code.len > 0);
        try self.tos_load_at(lo_dst, 1);
        try self.tos_load_at(hi_dst, 0);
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

    fn tos_replace_1_imm(self: *JitCompiler, imm: u32) error{OutOfMemory}!void {
        assert(self.tos_depth <= 2 and self.code.len > 0);
        assert(self.a.pos() > 0);
        switch (self.tos_depth) {
            0 => {
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.mov_ri32(r_tos0, imm);
                self.tos_depth = 1;
            },
            1 => try self.a.mov_ri32(r_tos0, imm),
            2 => try self.a.mov_ri32(r_tos1, imm),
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

    fn op_push_delta(op: Op) i32 {
        assert(@intFromEnum(op) < 255);
        assert(@sizeOf(Op) == 1);
        return switch (op) {
            .load_const,
            .load_packed_const,
            .load_local,
            .load_cur_slot,
            .load_cur_var,
            .load_nxt_var,
            .eq_cur_nxt_var,
            .load_cur_var_field,
            .load_def_cache,
            .except_var_begin,
            .bit_test_slot,
            .eq_cur_bitset_const,
            .check_packed_type,
            .dup,
            .jmp_if_cached,
            .quant_init_bitset,
            .build_end,
            => 1,
            .pop,
            .store_local,
            .jmp_false,
            .jmp_true,
            .guard_check,
            .assign_nxt,
            .assign_nxt_in,
            .eq,
            .ne,
            .eqv,
            .lt,
            .le,
            .gt,
            .ge,
            .add,
            .sub,
            .mul,
            .div_floor,
            .mod_op,
            .pow_op,
            .dot_dot,
            .in_set,
            .not_in_set,
            .in_domain,
            .subseteq,
            .set_cup,
            .set_cap,
            .set_diff,
            .seq_cat,
            .fcn_single,
            .fcn_combine,
            .fcn_set,
            .load_cur_var_idx2,
            .load_cur_var_idx2_field,
            .eq_nxt_var_except1,
            .build_push_filter,
            .build_push_val,
            => -1,
            .build_push_kv, .check_in_set => -2,
            .eq_fcn_except1 => -3,
            else => 0,
        };
    }

    fn compute_block_high_waters(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.is_target.items.len == self.unit_len);
        self.block_hw.clearRetainingCapacity();
        try self.block_hw.resize(self.gpa, self.unit_len);
        @memset(self.block_hw.items, 0);
        var rel: u32 = 0;
        while (rel < self.unit_len) {
            const bstart = rel;
            var cur: i32 = 0;
            var hw: i32 = 0;
            while (rel < self.unit_len) : (rel += 1) {
                if (rel > bstart and self.is_target.items[rel] != 0) break;
                const inst = self.code[self.unit_base + rel];
                if (inst.op == .call_def or inst.op == .load_or_call_thunk) {
                    cur += 1;
                } else if (inst.op == .eval_enabled) {
                    cur += 1 - @as(i32, inst.b);
                } else {
                    cur += op_push_delta(inst.op);
                }
                if (cur > hw) hw = cur;
                if (cur < 0) cur = 0;
                if (inst.op == .jmp or inst.op == .ret_val or inst.op == .ret_bool or
                    inst.op == .ret_def or inst.op == .case_fail or inst.op == .fallback_ast)
                {
                    rel += 1;
                    break;
                }
            }
            self.block_hw.items[bstart] = @intCast(@min(hw, @as(i32, general_ir.max_vm_stack)));
        }
        assert(self.block_hw.items.len == self.unit_len);
    }

    fn compile_unit(self: *JitCompiler, u: UnitSpan) error{OutOfMemory}!void {
        assert(u.len > 0 and @as(usize, u.entry) + u.len <= self.code.len);
        assert(self.exit_epilogue_pos > 0);
        self.unit_base = u.entry;
        self.unit_len = u.len;
        self.cur_ev = invalid_u16;
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = .{invalid_u16} ** 4;
        self.rel_offs.clearRetainingCapacity();
        self.jumps.clearRetainingCapacity();
        self.colds.clearRetainingCapacity();
        self.tos_depth = 0;
        try self.rel_offs.resize(self.gpa, u.len);
        @memset(self.rel_offs.items, invalid_pc);
        try self.mark_branch_targets(u);
        try self.compute_block_high_waters();

        var rel: u32 = 0;
        while (rel < u.len) {
            const abs_pc = u.entry + rel;
            if (self.is_target.items[rel] != 0) {
                try self.flush_tos();
                self.cur_ev_child = invalid_u16;
                self.cur_ev_nodes = .{invalid_u16} ** 4;
            }
            const hw = self.block_hw.items[rel];
            if (hw > 0) try self.flush_tos();
            const off = self.a.pos();
            self.rel_offs.items[rel] = off;
            self.pc_to_off[abs_pc] = off;
            if (hw > 0) {
                assert(self.tos_depth == 0);
                try self.emit_add_u64_imm(.x9, r_sp, @as(u32, hw) * 4);
                try self.a.ldr_u64(.x10, r_ctx, off_send);
                try self.a.cmp_rr64(.x9, .x10);
                try self.emit_b_cond_far(.hi, self.exit_fallback_pos);
            }
            const step: u32 = if (try self.try_emit_fused(abs_pc, rel)) |extra|
                1 + extra
            else blk: {
                try self.emit_inst(self.code[abs_pc], abs_pc, rel);
                break :blk 1;
            };
            rel += step;
            if (rel < u.len and self.is_target.items[rel] != 0) try self.flush_tos();
        }
        try self.flush_tos();
        try self.emit_cold_stubs();
        for (self.jumps.items) |jp| {
            const dst = self.rel_offs.items[jp.target_rel];
            assert(dst != invalid_pc);
            if (jp.is_cond) {
                self.a.patch_cond_to(jp.patch_pos, dst);
            } else {
                self.a.patch_b_to(jp.patch_pos, dst);
            }
        }
    }

    // ---------------------------------------------------------------- peephole fusion (P1-P10)

    inline fn is_branch_or_guard(inst: Inst, unit_len: u32) bool {
        assert(unit_len > 0);
        assert(unit_len <= general_ir.max_vm_steps);
        return switch (inst.op) {
            .guard_check => true,
            .jmp_false, .jmp_true => inst.a < unit_len,
            else => false,
        };
    }

    fn try_emit_fused(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!?u32 {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const op0 = self.code[abs_pc];
        if (rel + 1 >= self.unit_len or self.is_target.items[rel + 1] != 0) return null;
        const op1 = self.code[abs_pc + 1];

        // P1: load_const(small_int) + add/sub
        if (op0.op == .load_const and (op1.op == .add or op1.op == .sub)) {
            const c = self.model.consts[op0.a];
            if (c >= small_int_base and c < small_int_base + small_int_count) {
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
        // P4 & P7: load_const(C) + eq/ne/lt/le/gt/ge + jmp_false/jmp_true/guard_check
        if (op0.op == .load_const and rel + 2 < self.unit_len and
            self.is_target.items[rel + 2] == 0)
        {
            const op2 = self.code[abs_pc + 2];
            if (is_branch_or_guard(op2, self.unit_len)) {
                const c = self.model.consts[op0.a];
                if ((op1.op == .eq or op1.op == .ne) and op1.flags == 0) {
                    if (try self.try_emit_fused_eq_const_br(
                        c,
                        op1.op == .eq,
                        op2,
                        abs_pc + 1,
                        rel + 1,
                    )) return 2;
                } else if ((op1.op == .lt or op1.op == .le or op1.op == .gt or op1.op == .ge) and
                    c >= small_int_base and c < small_int_base + small_int_count)
                {
                    try self.emit_fused_cmp_const_br(c, op1.op, op2, abs_pc + 1, rel + 1);
                    return 2;
                }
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

    fn emit_branch_outcome(
        self: *JitCompiler,
        br: Inst,
        cond_true: bool,
        br_abs: u32,
        br_rel: u32,
    ) error{OutOfMemory}!void {
        assert(br_abs < self.code.len and br_rel < self.unit_len);
        assert(self.tos_depth == 0);
        const take_branch = switch (br.op) {
            .jmp_false, .guard_check => !cond_true,
            .jmp_true => cond_true,
            else => unreachable,
        };
        if (!take_branch) return;
        if (br.op == .guard_check) {
            try self.a.ldr_u32(.x9, r_ctx, off_cp);
            try self.emit_cbz_far(false, .x9, self.exit_action_done_pos);
            try self.push_cold(.{
                .kind = .guard_fail,
                .patch_pos = try self.a.b_placeholder(),
                .is_cond = false,
                .abs_pc = br_abs,
                .rel_pc = br_rel,
            });
            return;
        }
        try self.emit_jump_to_rel(br_rel, br.a);
    }

    fn emit_fused_add_const(
        self: *JitCompiler,
        c_vid: ValueId,
        is_add: bool,
        arith_abs: u32,
        arith_rel: u32,
    ) error{OutOfMemory}!void {
        assert(c_vid >= small_int_base and c_vid < small_int_base + small_int_count);
        assert(arith_abs < self.code.len and arith_rel < self.unit_len);
        const tos_in = self.tos_depth;
        const signed_c: i32 = @as(i32, @intCast(c_vid)) - @as(i32, @intCast(small_int_zero));
        const delta: i32 = if (is_add) signed_c else -signed_c;
        try self.tos_load_1(.x0);
        try self.a.sub_ri32(.x9, .x0, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j1 = try self.a.b_cond_placeholder(.cs);
        if (delta > 0) {
            try self.a.add_ri32(.x2, .x0, @intCast(delta));
        } else if (delta < 0) {
            try self.a.sub_ri32(.x2, .x0, @intCast(-delta));
        } else {
            try self.a.mov_rr32(.x2, .x0);
        }
        try self.a.sub_ri32(.x9, .x2, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j2 = try self.a.b_cond_placeholder(.cs);
        try self.tos_replace_1(.x2);
        const res_pos = self.a.pos();
        const op_u32: u32 = @intFromEnum(if (is_add) Op.add else Op.sub);
        for ([_]u32{ j1, j2 }) |jp| {
            try self.push_cold(.{
                .kind = .fused_add_const_slow,
                .patch_pos = jp,
                .abs_pc = arith_abs,
                .rel_pc = arith_rel,
                .resume_pos = res_pos,
                .aux = c_vid,
                .aux2 = op_u32,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_fused_not_br(
        self: *JitCompiler,
        br: Inst,
        not_abs: u32,
        not_rel: u32,
    ) error{OutOfMemory}!void {
        assert(not_abs + 1 < self.code.len and not_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        try self.flush_to_max(1);
        try self.tos_load_1(.x0);
        try self.a.cmp_ri32(.x0, 1);
        try self.push_cold(.{
            .kind = .eval_failed,
            .patch_pos = try self.a.b_cond_placeholder(.hi),
            .abs_pc = not_abs,
            .rel_pc = not_rel,
        });
        try self.tos_pop_1_commit();
        if (br.op == .guard_check) {
            const j_ok = try self.a.cbz_placeholder(false, .x0);
            try self.a.ldr_u32(.x9, r_ctx, off_cp);
            try self.emit_cbz_far(false, .x9, self.exit_action_done_pos);
            try self.push_cold(.{
                .kind = .guard_fail,
                .patch_pos = try self.a.b_placeholder(),
                .is_cond = false,
                .abs_pc = not_abs + 1,
                .rel_pc = not_rel + 1,
            });
            self.a.patch_cond(j_ok);
            return;
        }
        const cc: a64.Cc = if (br.op == .jmp_false) .eq else .cc;
        try self.emit_cond_jump_to_rel(cc, not_rel + 1, br.a);
    }

    fn emit_fused_cmp_const_br(
        self: *JitCompiler,
        c_vid: ValueId,
        cmp_op: Op,
        br: Inst,
        cmp_abs: u32,
        cmp_rel: u32,
    ) error{OutOfMemory}!void {
        assert(cmp_abs + 1 < self.code.len and cmp_rel + 1 < self.unit_len);
        assert(c_vid >= small_int_base and c_vid < small_int_base + small_int_count);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.x0);
        try self.a.sub_ri32(.x9, .x0, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.tos_pop_1_commit();
        try self.emit_cmp_u32(.x0, c_vid);
        const true_cc: a64.Cc = switch (cmp_op) {
            .lt => .cc,
            .le => .ls,
            .gt => .hi,
            .ge => .cs,
            else => unreachable,
        };
        const take_cc: a64.Cc = if (br.op == .jmp_true) true_cc else true_cc.invert();
        const j_take = try self.a.b_cond_placeholder(take_cc);
        const fall_pos = self.a.pos();
        const j_end = try self.a.b_placeholder();
        const take_pos = self.a.pos();
        self.a.patch_cond(j_take);
        try self.emit_branch_outcome(br, br.op == .jmp_true, cmp_abs + 1, cmp_rel + 1);
        self.a.patch_b(j_end);
        const br_flag: u32 = @intFromBool(br.op == .jmp_true);
        const packed_aux: u64 = (@as(u64, c_vid) << 32) | @intFromEnum(cmp_op);
        try self.push_cold(.{
            .kind = .fused_cmp_const_slow,
            .patch_pos = j1,
            .abs_pc = cmp_abs,
            .rel_pc = cmp_rel,
            .resume_pos = fall_pos,
            .aux = packed_aux,
            .aux2 = take_pos,
            .aux3 = br_flag,
            .tos_in = tos_in,
        });
    }

    fn emit_fused_cmp_br(
        self: *JitCompiler,
        cmp_op: Op,
        br: Inst,
        cmp_abs: u32,
        cmp_rel: u32,
    ) error{OutOfMemory}!void {
        assert(cmp_abs + 1 < self.code.len and cmp_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.x0, .x1);
        try self.a.sub_ri32(.x9, .x0, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j1 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x9, .x1, small_int_base);
        try self.a.cmp_ri32(.x9, small_int_count);
        const j2 = try self.a.b_cond_placeholder(.cs);
        try self.tos_pop_2_commit();
        try self.a.cmp_rr32(.x0, .x1);
        const true_cc: a64.Cc = switch (cmp_op) {
            .lt => .cc,
            .le => .ls,
            .gt => .hi,
            .ge => .cs,
            else => unreachable,
        };
        const take_cc: a64.Cc = if (br.op == .jmp_true) true_cc else true_cc.invert();
        const j_take = try self.a.b_cond_placeholder(take_cc);
        const fall_pos = self.a.pos();
        const j_end = try self.a.b_placeholder();
        const take_pos = self.a.pos();
        self.a.patch_cond(j_take);
        try self.emit_branch_outcome(br, br.op == .jmp_true, cmp_abs + 1, cmp_rel + 1);
        self.a.patch_b(j_end);
        const br_flag: u32 = @intFromBool(br.op == .jmp_true);
        for ([_]u32{ j1, j2 }) |jp| {
            try self.push_cold(.{
                .kind = .fused_cmp_slow,
                .patch_pos = jp,
                .abs_pc = cmp_abs,
                .rel_pc = cmp_rel,
                .resume_pos = fall_pos,
                .aux = @intFromEnum(cmp_op),
                .aux2 = take_pos,
                .aux3 = br_flag,
                .tos_in = tos_in,
            });
        }
    }

    fn emit_eq_const_tag_guard(
        self: *JitCompiler,
        c_vid: ValueId,
        ce: value.Entry,
        is_small: bool,
        slow_j: *[3]u32,
        j_eq2: *u32,
    ) error{OutOfMemory}!usize {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(!value.ValuePool.is_scratch(c_vid));
        if (c_vid <= 1) {
            try self.a.cmp_ri32(.x0, 1);
            slow_j[0] = try self.a.b_cond_placeholder(.hi);
            return 1;
        }
        if (is_small) {
            try self.a.sub_ri32(.x2, .x0, small_int_base);
            try self.a.cmp_ri32(.x2, small_int_count);
            slow_j[0] = try self.a.b_cond_placeholder(.cs);
            return 1;
        }
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, @intFromEnum(ce.tag));
        slow_j[0] = try self.a.b_cond_placeholder(.ne);
        if (ce.tag == .tuple and ce.n == 0) {
            try self.a.ldr_u32(.x2, .x8, entry_off_n);
            j_eq2.* = try self.a.cbz_placeholder(false, .x2);
            return 1;
        }
        if (ce.tag == .set_enum and ce.b == 0 and ce.n == 0) {
            try self.a.ldr_u32(.x2, .x8, entry_off_b);
            slow_j[1] = try self.a.cbnz_placeholder(false, .x2);
            try self.a.ldr_u32(.x2, .x8, entry_off_n);
            j_eq2.* = try self.a.cbz_placeholder(false, .x2);
            return 2;
        }
        var n_slow: usize = 1;
        if (ce.tag == .model_v) {
            try self.a.ldr_u32(.x2, .x8, entry_off_b);
            try self.emit_cmp_u32(.x2, ce.b);
            slow_j[1] = try self.a.b_cond_placeholder(.ne);
            n_slow = 2;
        }
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.emit_cmp_u32(.x2, ce.a);
        j_eq2.* = try self.a.b_cond_placeholder(.eq);
        return n_slow;
    }

    fn try_emit_fused_eq_const_br(
        self: *JitCompiler,
        c_vid: ValueId,
        is_eq: bool,
        br: Inst,
        eq_abs: u32,
        eq_rel: u32,
    ) error{OutOfMemory}!bool {
        assert(eq_abs + 1 < self.code.len and eq_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        if (value.ValuePool.is_scratch(c_vid)) return false;
        const ce = self.pool.get(c_vid);
        const is_small = c_vid >= small_int_base and c_vid < small_int_base + small_int_count;
        const is_empty_col = (ce.tag == .tuple and ce.n == 0) or
            (ce.tag == .set_enum and ce.b == 0 and ce.n == 0);
        if (!(c_vid <= 1 or is_small or ce.tag == .str_v or ce.tag == .model_v or is_empty_col)) {
            return false;
        }
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        const take_on_eq = (is_eq and br.op == .jmp_true) or (!is_eq and br.op != .jmp_true);
        try self.tos_load_1(.x0);
        try self.emit_cmp_u32(.x0, c_vid);
        const j_eq1 = try self.a.b_cond_placeholder(.eq);
        var slow_j: [3]u32 = .{ 0, 0, 0 };
        var j_eq2: u32 = 0;
        const n_slow = try self.emit_eq_const_tag_guard(c_vid, ce, is_small, &slow_j, &j_eq2);
        if (tos_in == 0) try self.a.sub_ri64(r_sp, r_sp, 4);
        const ne_after = self.a.pos();
        self.tos_depth = 0;
        if (!take_on_eq) try self.emit_branch_outcome(br, !is_eq, eq_abs + 1, eq_rel + 1);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_eq1);
        if (j_eq2 != 0) self.a.patch_cond(j_eq2);
        if (tos_in == 0) try self.a.sub_ri64(r_sp, r_sp, 4);
        const eq_after = self.a.pos();
        if (take_on_eq) try self.emit_branch_outcome(br, is_eq, eq_abs + 1, eq_rel + 1);
        self.a.patch_b(j_done);
        for (slow_j[0..n_slow]) |jp| {
            try self.push_cold(.{
                .kind = .fused_eq_const_slow,
                .patch_pos = jp,
                .abs_pc = eq_abs,
                .rel_pc = eq_rel,
                .resume_pos = eq_after,
                .aux = c_vid,
                .aux2 = ne_after,
                .tos_in = tos_in,
            });
        }
        return true;
    }

    fn emit_fused_eq_br(
        self: *JitCompiler,
        is_eq: bool,
        br: Inst,
        eq_abs: u32,
        eq_rel: u32,
    ) error{OutOfMemory}!void {
        assert(eq_abs + 1 < self.code.len and eq_rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        const take_on_eq = (is_eq and br.op == .jmp_true) or (!is_eq and br.op != .jmp_true);
        const j = try self.emit_eq_core_checks();

        self.a.patch_cond(j.j_ne1);
        self.a.patch_cond(j.j_ne2);
        if (tos_in < 2) try self.a.sub_ri64(r_sp, r_sp, @as(u32, 2 - tos_in) * 4);
        const ne_after = self.a.pos();
        self.tos_depth = 0;
        if (!take_on_eq) try self.emit_branch_outcome(br, !is_eq, eq_abs + 1, eq_rel + 1);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j.j_eq1);
        self.a.patch_cond(j.j_eq2);
        if (tos_in < 2) try self.a.sub_ri64(r_sp, r_sp, @as(u32, 2 - tos_in) * 4);
        const eq_after = self.a.pos();
        if (take_on_eq) try self.emit_branch_outcome(br, is_eq, eq_abs + 1, eq_rel + 1);

        self.a.patch_b(j_done);
        for (j.slow) |jp| {
            try self.push_cold(.{
                .kind = .fused_eq_slow,
                .patch_pos = jp,
                .abs_pc = eq_abs,
                .rel_pc = eq_rel,
                .resume_pos = eq_after,
                .aux2 = ne_after,
                .tos_in = tos_in,
            });
        }
    }

    fn is_safe_pair_set_load(self: *const JitCompiler, inst: Inst) bool {
        assert(self.code.len > 0 and self.unit_len > 0);
        assert(@sizeOf(Op) == 1);
        return switch (inst.op) {
            .load_local, .load_const => true,
            .load_cur_var => blk: {
                if (inst.flags != 0) break :blk false;
                const sc = self.schema orelse break :blk true;
                break :blk inst.a < sc.n_vars and sc.nodes[sc.var_roots[inst.a]].kind == .leaf;
            },
            .load_nxt_var => blk: {
                if (inst.flags != 0) break :blk false;
                const sc = self.schema orelse break :blk false;
                break :blk inst.a < sc.n_vars and inst.a < 64 and
                    sc.nodes[sc.var_roots[inst.a]].kind == .leaf;
            },
            else => false,
        };
    }

    fn try_emit_fused_pair_in_set(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc + 1 < self.code.len and rel + 1 < self.unit_len);
        assert(self.code.len > 0);
        if (op0.op != .mk_tuple or op0.a != 2) return false;
        if (rel + 2 >= self.unit_len or self.is_target.items[rel + 2] != 0) return false;
        const op2 = self.code[abs_pc + 2];
        if (op2.op != .in_set and op2.op != .not_in_set) return false;
        if (!self.is_safe_pair_set_load(op1)) return false;
        try self.flush_tos();
        try self.emit_inst(op1, abs_pc + 1, rel + 1);
        try self.flush_tos();
        try self.a.ldr_u32(.x4, r_sp, -4);
        try self.a.ldr_u32(.x3, r_sp, -8);
        try self.a.ldr_u32(.x2, r_sp, -12);
        try self.a.sub_ri64(r_sp, r_sp, 12);
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, @intFromBool(op2.op == .in_set));
        try self.a.call_abs(@intFromPtr(&rt.jit_op_pair_in_set));
        try self.emit_check_u64_err(abs_pc + 2);
        try self.tos_push_reg(.x0);
        return true;
    }

    fn sort_rec_fields_perm(
        raw: []const value.StrId,
        sorted: *[8]value.StrId,
        perm: *[8]u8,
    ) void {
        assert(raw.len >= 1 and raw.len <= 8);
        assert(sorted.len == 8);
        for (raw, 0..) |nm, k| {
            var j = k;
            while (j > 0 and sorted[j - 1] > nm) : (j -= 1) {
                sorted[j] = sorted[j - 1];
                perm[j] = perm[j - 1];
            }
            sorted[j] = nm;
            perm[j] = @intCast(k);
        }
    }

    fn emit_rec_bitset_probe(
        self: *JitCompiler,
        univ: *const packed_row.BitsetUniv,
        shape_id: u16,
        n: usize,
        perm: []const u8,
        j_slows: *[10]u32,
        n_slow: *usize,
    ) error{OutOfMemory}!void {
        assert(n >= 1 and n <= 8 and univ.rec_slots.len > 0);
        assert(n_slow.* <= 1 and self.tos_depth == 0);
        const init_h: u32 = (packed_row.BitsetUniv.rec_hash_seed ^ shape_id) *%
            packed_row.BitsetUniv.rec_hash_prime;
        try self.a.mov_ri32(.x4, init_h);
        try self.a.mov_ri32(.x5, packed_row.BitsetUniv.rec_hash_prime);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - perm[k]) * 4));
            try self.a.ldr_u32(.x0, r_sp, stk_off);
            try self.a.cmp_ri32(.x0, 0);
            j_slows[n_slow.*] = try self.a.b_cond_placeholder(.mi);
            n_slow.* += 1;
            try self.a.eor_rr32(.x4, .x4, .x0);
            try self.a.mul32(.x4, .x4, .x5);
        }
        try self.a.mov_ri64(.x8, @intFromPtr(univ.rec_slots.ptr));
        try self.a.mov_ri64(.x9, @intFromPtr(univ.rec_vals.ptr));
        try self.a.mov_ri32(.x6, univ.rec_mask);
        try self.a.and_rr32(.x2, .x4, .x6);
        const probe_lp = self.a.pos();
        try self.a.add_rr64_sh(.x7, .x8, .x2, .lsl, 4);
        try self.a.ldrh_u(.x1, .x7, rbs_off_bit);
        try self.emit_cmp_u32(.x1, packed_row.BitsetUniv.bit_none);
        j_slows[n_slow.*] = try self.a.b_cond_placeholder(.eq);
        n_slow.* += 1;
        var j_nexts: [10]u32 = undefined;
        var n_next: usize = 0;
        try self.a.ldr_u32(.x0, .x7, rbs_off_hash);
        try self.a.cmp_rr32(.x4, .x0);
        j_nexts[n_next] = try self.a.b_cond_placeholder(.ne);
        n_next += 1;
        try self.a.ldrh_u(.x0, .x7, rbs_off_shape);
        try self.emit_cmp_u32(.x0, shape_id);
        j_nexts[n_next] = try self.a.b_cond_placeholder(.ne);
        n_next += 1;
        try self.a.ldr_u32(.x3, .x7, rbs_off_voff);
        try self.a.add_rr64_sh(.x10, .x9, .x3, .lsl, 2);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - perm[k]) * 4));
            try self.a.ldr_u32(.x0, r_sp, stk_off);
            try self.a.ldr_u32(.x11, .x10, @as(i32, @intCast(k)) * 4);
            try self.a.cmp_rr32(.x0, .x11);
            j_nexts[n_next] = try self.a.b_cond_placeholder(.ne);
            n_next += 1;
        }
        const j_hit = try self.a.b_placeholder();
        for (j_nexts[0..n_next]) |jp| self.a.patch_cond(jp);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.and_rr32(.x2, .x2, .x6);
        try self.a.b_to(probe_lp);
        self.a.patch_b(j_hit);
    }

    fn emit_rec_bitset_apply(
        self: *JitCompiler,
        sc: *const PackedSchema,
        op1: Inst,
        n: usize,
        vi: u16,
    ) error{OutOfMemory}!void {
        assert(n >= 1 and n <= 8 and vi < sc.n_vars);
        assert(vi < 64 and self.tos_depth == 0);
        // Input: w1 = bit_idx.
        try self.a.sub_ri64(r_sp, r_sp, @intCast(n * 4));
        try self.a.lsr_ri32(.x2, .x1, 5);
        try self.emit_add_u32(.x2, .x2, sc.var_slot_start[vi]);
        try self.a.mov_ri32(.x9, 31);
        try self.a.and_rr32(.x1, .x1, .x9);
        if (op1.op == .in_cur_bitset) {
            try self.a.ldr_reg32_lsl2(.x0, r_cur, .x2);
            try self.a.lsr_rr32(.x0, .x0, .x1);
            try self.a.mov_ri32(.x9, 1);
            try self.a.and_rr32(.x0, .x0, .x9);
            if (op1.flags != 0) try self.a.eor_rr32(.x0, .x0, .x9);
            try self.emit_stack_push_w0();
            return;
        }
        try self.a.mov_ri32(.x4, 1);
        try self.a.lsl_rr32(.x4, .x4, .x1);
        try self.a.ldr_reg32_lsl2(.x5, r_cur, .x2);
        if ((op1.flags & 2) != 0) {
            try self.a.bic_rr32(.x6, .x5, .x4);
        } else {
            try self.a.orr_rr32(.x6, .x5, .x4);
        }
        try self.a.cmp_rr32(.x5, .x6);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_reg32_lsl2(.x6, r_nxtp, .x2);
        self.a.patch_cond(j_same);
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
    }

    fn try_emit_fused_rec_bitset(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(op0.op == .mk_record and self.schema != null);
        assert(abs_pc + 1 < self.code.len);
        const sc = self.schema.?;
        const n: usize = op0.a;
        const vi = op1.a;
        if (n < 1 or n > 8 or vi >= sc.n_vars or vi >= 64) return false;
        const univ = sc.bitset_univ_of_var(vi) orelse return false;
        if (univ.rec_slots.len == 0) return false;
        var sorted: [8]value.StrId = undefined;
        var perm: [8]u8 = undefined;
        sort_rec_fields_perm(self.model.field_names[op0.b..][0..n], &sorted, &perm);
        const shape_id = univ.find_rec_shape(sorted[0..n]) orelse return false;
        try self.flush_tos();

        var j_slows: [10]u32 = undefined;
        var n_slow: usize = 0;
        if (op1.op == .assign_nxt_set_add) {
            const bit: u64 = @as(u64, 1) << @intCast(vi);
            try self.a.mov_ri64(.x1, bit);
            try self.a.ldr_u64(.x0, r_ctx, off_nmask);
            try self.a.tst_rr64(.x0, .x1);
            j_slows[n_slow] = try self.a.b_cond_placeholder(.ne);
            n_slow += 1;
        }
        try self.emit_rec_bitset_probe(univ, shape_id, n, perm[0..n], &j_slows, &n_slow);
        try self.emit_rec_bitset_apply(sc, op1, n, vi);
        const j_done = try self.a.b_placeholder();
        for (j_slows[0..n_slow]) |jp| self.a.patch_cond(jp);
        try self.emit_tier_a_inst_stack(@intFromPtr(&rt.jit_op_stack_misc), op0, abs_pc);
        if (op1.op == .in_cur_bitset) {
            try self.emit_tier_a_load_var_inline(op1, abs_pc + 1);
        } else {
            try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc + 1);
        }
        self.a.patch_b(j_done);
        _ = rel;
        return true;
    }

    fn try_emit_fused_packed(
        self: *JitCompiler,
        op0: Inst,
        op1: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc + 1 < self.code.len and self.schema != null);
        assert(rel + 1 < self.unit_len);
        if (op0.op == .load_const) {
            const c_vid = self.model.consts[op0.a];
            if (op1.op == .except_var_step and op1.c >= 1 and op1.c < 4 and
                self.cur_ev_nodes[op1.c - 1] != invalid_u16)
            {
                return self.try_emit_fused_ev_const_step(c_vid, op1, abs_pc + 1, rel + 1);
            }
            if (op1.op == .assign_nxt and op1.flags == 0) {
                return self.try_emit_fused_assign_const_packed(c_vid, op1.a, abs_pc + 1, rel + 1);
            }
            return false;
        }
        if (op0.op == .mk_record and
            ((op1.op == .in_cur_bitset and (op1.flags & 2) == 0) or
                (op1.op == .assign_nxt_set_add and (op1.flags & 1) == 0 and op1.flags < 4)))
        {
            return self.try_emit_fused_rec_bitset(op0, op1, abs_pc, rel);
        }
        return false;
    }

    fn extract_const_leaves(
        sc: *const PackedSchema,
        pool: *const value.ValuePool,
        root_node: u16,
        root_val: ValueId,
        out: *[16]ValueId,
    ) ?usize {
        assert(root_node < sc.nodes.len and root_val != none);
        assert(sc.active);
        const total = sc.nodes[root_node].slot_count;
        if (total == 0 or total > 16) return null;
        if (sc.nodes[root_node].kind == .leaf or sc.nodes[root_node].kind == .bitset_set) {
            return null;
        }
        var stk: [packed_row.max_shape_depth + 2]struct {
            ni: u16,
            val: ValueId,
            base: u16,
        } = undefined;
        var sp: usize = 1;
        stk[0] = .{ .ni = root_node, .val = root_val, .base = 0 };
        while (sp > 0) {
            sp -= 1;
            const fr = stk[sp];
            const nd = sc.nodes[fr.ni];
            if (nd.kind == .leaf) {
                if (value.ValuePool.is_scratch(fr.val)) return null;
                out[fr.base] = fr.val;
                continue;
            }
            if (nd.kind == .bitset_set or value.ValuePool.is_scratch(fr.val)) return null;
            const e = pool.get(fr.val);
            if (nd.kind == .fixed_record) {
                const kids = pool.record_kids(fr.val) orelse return null;
                if (e.n != nd.len) return null;
                const fnames = kids[0..nd.len];
                const vals = kids[nd.len..][0..nd.len];
                const sfields = sc.field_names[nd.key_start..][0..nd.len];
                for (0..nd.len) |k| {
                    if (fnames[k] != sfields[k]) return null;
                    const step = sc.child_at(fr.ni, @intCast(k));
                    if (sp >= stk.len) return null;
                    stk[sp] = .{
                        .ni = step.child_node,
                        .val = vals[k],
                        .base = fr.base + step.rel_slot,
                    };
                    sp += 1;
                }
            } else if (nd.kind == .fixed_tuple) {
                const vals = pool.tuple_kids(fr.val) orelse return null;
                if (vals.len != nd.len) return null;
                for (0..nd.len) |k| {
                    const step = sc.child_at(fr.ni, @intCast(k));
                    if (sp >= stk.len) return null;
                    stk[sp] = .{
                        .ni = step.child_node,
                        .val = vals[k],
                        .base = fr.base + step.rel_slot,
                    };
                    sp += 1;
                }
            } else return null;
        }
        return total;
    }

    fn try_emit_fused_assign_const_packed(
        self: *JitCompiler,
        c_vid: ValueId,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and self.schema != null);
        assert(c_vid != none);
        const sc = self.schema.?;
        if (vi >= sc.n_vars or vi >= 64) return false;
        var lvids: [16]ValueId = undefined;
        const cnt = extract_const_leaves(sc, self.pool, sc.var_roots[vi], c_vid, &lvids) orelse
            return false;
        try self.flush_tos();
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        var misses: [1 + 32]u32 = undefined;
        var n_miss: usize = 0;
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        misses[n_miss] = try self.a.b_cond_placeholder(.ne);
        n_miss += 1;
        try self.a.ldr_u64(.x8, r_ctx, off_p2l_ptr);
        try self.a.ldr_u32(.x2, r_ctx, off_p2l_len);
        var max_v: u32 = 0;
        for (lvids[0..cnt]) |lv| max_v = @max(max_v, lv);
        try self.emit_cmp_u32(.x2, max_v);
        misses[n_miss] = try self.a.b_cond_placeholder(.ls);
        n_miss += 1;
        for (lvids[0..cnt]) |lv| {
            try self.emit_ldr_u32_idx_imm(.x3, .x8, lv);
            try self.a.cmn_ri32(.x3, 1);
            misses[n_miss] = try self.a.b_cond_placeholder(.eq);
            n_miss += 1;
        }
        try self.emit_ensure_nxt_copied();
        for (lvids[0..cnt], 0..) |lv, k| {
            try self.emit_ldr_u32_idx_imm(.x3, .x8, lv);
            try self.a.str_u32(.x3, r_nxtp, start_b + @as(i32, @intCast(k)) * 4);
        }
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        const j_ok = try self.a.b_placeholder();
        for (misses[0..n_miss]) |jp| self.a.patch_cond(jp);
        try self.a.mov_ri32(.x0, c_vid);
        try self.emit_stack_push_w0();
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        self.a.patch_b(j_ok);
        _ = rel;
        return true;
    }

    fn try_emit_fused_ev_const_step(
        self: *JitCompiler,
        key_vid: ValueId,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(abs_pc < self.code.len and inst.c >= 1 and inst.c < 4);
        assert(self.schema != null and self.cur_ev_nodes[inst.c - 1] != invalid_u16);
        const sc = self.schema.?;
        const c = inst.c;
        const cni = self.cur_ev_nodes[c - 1];
        const cnd = sc.nodes[cni];
        if (cnd.kind == .leaf or cnd.kind == .bitset_set) return false;
        const di = sc.lookup_key(cni, self.pool, key_vid) orelse return false;
        const step = sc.child_at(cni, di);
        const gnd = sc.nodes[step.child_node];
        if (inst.flags == 1 and gnd.kind != .leaf) return false;
        try self.flush_tos();
        const prev_off: i32 = @as(i32, c - 1) * 2;
        const cur_off: i32 = @as(i32, c) * 2;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_ldepth);
        const j2 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_nodes + prev_off);
        try self.emit_cmp_u32(.x0, cni);
        const j3 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldrh_u(.x2, .x7, ev_rel_slots + prev_off);
        if (step.rel_slot != 0) try self.emit_add_u32(.x2, .x2, step.rel_slot);
        self.cur_ev_nodes[c] = step.child_node;
        for (c + 1..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
        try self.a.mov_ri32(.x9, step.child_node);
        try self.a.strh_u(.x9, .x7, ev_rel_nodes + cur_off);
        try self.a.strh_u(.x2, .x7, ev_rel_slots + cur_off);
        try self.a.mov_ri32(.x9, @intFromBool(gnd.kind == .leaf));
        try self.a.str_u32(.x9, r_ctx, off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
            try self.a.ldr_reg32_lsl2(.x0, .x8, .x2);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        const j_ok = try self.a.b_placeholder();
        self.a.patch_cond(j1);
        self.a.patch_cond(j2);
        self.a.patch_cond(j3);
        try self.a.mov_ri32(.x0, key_vid);
        try self.emit_stack_push_w0();
        try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        self.a.patch_b(j_ok);
        return true;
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
        try self.emit_b_cond_far(.le, self.exit_fallback_pos);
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
        assert(self.schema != null);
        try self.a.cmp_ri32(.x0, 0);
        const j_cold = try self.a.b_cond_placeholder(.mi);
        try self.a.ldr_reg32_lsl2(.x0, r_gleaf, .x0);
        const res_pos = self.a.pos();
        try self.push_cold(.{
            .kind = .leaf_resolve,
            .patch_pos = j_cold,
            .is_cond = true,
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
        try self.emit_cbz_far(true, .x0, self.exit_epilogue_pos);
        try self.a.br(.x0);
        assert(self.tos_depth == 0);
    }

    // ---------------------------------------------------------------- instruction dispatch

    fn emit_inst(self: *JitCompiler, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        switch (inst.op) {
            .emit_action,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .choice_powerset_init,
            .fallback_ast,
            .ret_val,
            .ret_bool,
            => {
                self.cur_ev = invalid_u16;
                self.cur_ev_child = invalid_u16;
                self.cur_ev_nodes = .{invalid_u16} ** 4;
            },
            else => {},
        }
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
            .load_nxt_var,
            .bit_test_slot,
            .eq_cur_bitset_const,
            .in_cur_bitset,
            .load_cur_var_idx1,
            .load_cur_var_idx1_field,
            .load_cur_var_idx2,
            .load_cur_var_idx2_field,
            .load_cur_var_field,
            .load_schema_dom_idx1,
            .check_packed_type,
            .check_packed_type_idx1,
            => return self.emit_var_load_op(inst, abs_pc, rel),
            .load_def_cache => return self.emit_tier_a_load_var_inline(inst, abs_pc),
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
            .eq_cur_nxt_var, .eq_nxt_var_except1, .eq_fcn_except1 => {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            },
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
                    @as(u32, @intFromEnum(inst.op)) | (@as(u32, inst.flags) << 8),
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
            .check_in_set => return self.emit_check_in_set(inst, abs_pc, rel),
            .check_set => if (inst.flags == 3)
                return self.emit_tier_a_inst_stack(
                    @intFromPtr(&rt.jit_op_stack_misc),
                    inst,
                    abs_pc,
                )
            else
                return self.emit_check_set(inst, abs_pc, rel),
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
            => return self.emit_except_var_op(inst, abs_pc, rel),
            .except_step,
            .except_unwind,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc),
            .unchanged_var,
            .unchanged_mask,
            .assign_nxt,
            .assign_nxt_set_add,
            .choice_disj,
            .choice_iter_init,
            .choice_iter_bitset,
            .emit_action,
            => return self.emit_action_op(inst, abs_pc, rel),
            .assign_nxt_in,
            .bitset_nxt_upd,
            .choice_powerset_init,
            => return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc),
            .quant_init,
            .quant_init_bitset,
            .iter_push,
            .iter_push_bitset,
            .quant_next,
            .iter_next,
            .choose_next,
            => return self.emit_loop_op(inst, abs_pc, rel),
            .choose_init => if ((inst.flags & 0x40) != 0)
                return self.emit_tier_a_inst_stack(
                    @intFromPtr(&rt.jit_op_stack_misc),
                    inst,
                    abs_pc,
                )
            else
                return self.emit_loop_op(inst, abs_pc, rel),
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

    fn emit_key_to_dom_perm(
        self: *JitCompiler,
        sc: *const PackedSchema,
        node_idx: u16,
        key_reg: a64.Reg,
        out_reg: a64.Reg,
        miss_kind: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < sc.nodes.len and key_reg != out_reg);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const nd = sc.nodes[node_idx];
        if (nd.len == 0) return false;
        const keys = sc.dom_keys[nd.key_start..][0..nd.len];
        var j_miss: u32 = 0;
        const is_cond = nd.len <= 8;
        if (is_cond) {
            try self.a.mov_ri32(out_reg, 0xFFFF_FFFF);
            for (keys, 0..) |kv, idx| {
                try self.a.mov_ri32(.x10, kv);
                try self.a.cmp_rr32(key_reg, .x10);
                try self.a.mov_ri32(.x11, @intCast(idx));
                try self.a.csel32(out_reg, .x11, out_reg, .eq);
            }
            try self.a.cmn_ri32(out_reg, 1);
            j_miss = try self.a.b_cond_placeholder(.eq);
        } else {
            try self.a.mov_ri64(.x10, @intFromPtr(keys.ptr));
            try self.a.mov_ri32(out_reg, 0);
            const lp = self.a.pos();
            try self.a.ldr_reg32_lsl2(.x11, .x10, out_reg);
            try self.a.cmp_rr32(key_reg, .x11);
            const j_hit = try self.a.b_cond_placeholder(.eq);
            try self.a.add_ri32(out_reg, out_reg, 1);
            try self.emit_cmp_u32(out_reg, nd.len);
            try self.a.b_cond_to(.cc, lp);
            j_miss = try self.a.b_placeholder();
            self.a.patch_cond(j_hit);
        }
        try self.push_cold(.{
            .kind = miss_kind,
            .patch_pos = j_miss,
            .is_cond = is_cond,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .aux = @bitCast(self.code[abs_pc]),
        });
        return true;
    }

    fn emit_key_to_dom_idx(
        self: *JitCompiler,
        sc: *const PackedSchema,
        node_idx: u16,
        key_reg: a64.Reg,
        out_reg: a64.Reg,
        miss_kind: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!bool {
        assert(node_idx < sc.nodes.len and key_reg != out_reg);
        assert(abs_pc < self.code.len and rel < self.unit_len);
        const nd = sc.nodes[node_idx];
        switch (nd.dom_kind) {
            .int_range, .tuple_idx => {
                if (nd.int_lo < value.small_int_min) return false;
                if (nd.int_lo + @as(i64, nd.len) - 1 > value.small_int_max) return false;
                const lo_id: u32 = @intCast(@as(i64, small_int_zero) + nd.int_lo);
                try self.emit_sub_u32(out_reg, key_reg, lo_id);
                try self.emit_cmp_u32(out_reg, nd.len);
                try self.push_cold(.{
                    .kind = miss_kind,
                    .patch_pos = try self.a.b_cond_placeholder(.cs),
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .aux = @bitCast(self.code[abs_pc]),
                });
                return true;
            },
            .perm_keys => return self.emit_key_to_dom_perm(
                sc,
                node_idx,
                key_reg,
                out_reg,
                miss_kind,
                abs_pc,
                rel,
            ),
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
        assert(tos_in <= 2 and tos_out <= 2);
        for (self.colds.items[start..]) |*cs| {
            if (cs.kind == .tier_a_load_var) {
                if (cs.resume_pos == 0) cs.resume_pos = resume_pos;
                cs.tos_in = tos_in;
                cs.tos_out = tos_out;
            }
        }
    }

    fn push_load_colds(
        self: *JitCompiler,
        patches: []const ColdPatch,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        res_pos: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        for (patches) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_load_var,
                .patch_pos = jp.pos,
                .is_cond = jp.is_cond,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = @bitCast(inst),
            });
        }
    }

    fn emit_load_base_reg(
        self: *JitCompiler,
        vi: u16,
        is_nxt: bool,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!a64.Reg {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(!is_nxt or self.tos_depth == 0);
        if (!is_nxt) return r_cur;
        try self.a.ldr_u64(.x6, r_ctx, off_nxts);
        const j_have = try self.a.cbnz_placeholder(true, .x6);
        if (self.schema != null) {
            const bit: u64 = @as(u64, 1) << @intCast(vi);
            try self.a.mov_ri64(.x9, bit);
            try self.a.ldr_u64(.x10, r_ctx, off_nmask);
            try self.a.tst_rr64(.x10, .x9);
            const j1 = try self.a.b_cond_placeholder(.eq);
            try self.a.ldr_u32(.x10, r_ctx, off_ncopied);
            const j2 = try self.a.cbz_placeholder(false, .x10);
            try self.a.mov_rr64(.x6, r_nxtp);
            try self.push_load_colds(&.{ .{ .pos = j1 }, .{ .pos = j2 } }, inst, abs_pc, rel, 0);
        } else {
            try self.a.ldr_u64(.x6, r_ctx, off_nxtb);
        }
        self.a.patch_cond(j_have);
        return .x6;
    }

    /// Input: w0 = rec ValueId. Output: w0 = field ValueId. Preserves x6, x7, x12..x28.
    fn emit_inline_rec_field_w0(
        self: *JitCompiler,
        fname: u32,
        misses: *[4]ColdPatch,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(self.shared_resolve_scratch_pos > 0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, tag_record);
        misses[0] = .{ .pos = try self.a.b_cond_placeholder(.ne) };
        try self.a.ldr_u32(.x1, .x8, entry_off_n);
        misses[1] = .{ .pos = try self.a.cbz_placeholder(false, .x1) };
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.add_rr64_sh(.x9, .x9, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, fname);
        try self.a.cmp_ri32(.x1, 8);
        const j_bs = try self.a.b_cond_placeholder(.hi);
        try self.a.mov_ri32(.x3, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x3);
        try self.a.cmp_rr32(.x5, .x4);
        const j_hit1 = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x3, .x3, 1);
        try self.a.cmp_rr32(.x3, .x1);
        try self.a.b_cond_to(.cc, lp);
        misses[2] = .{ .pos = try self.a.b_placeholder(), .is_cond = false };

        self.a.patch_cond(j_bs);
        try self.a.mov_ri32(.x2, 0);
        try self.a.mov_rr32(.x5, .x1);
        const blp = self.a.pos();
        try self.a.cmp_rr32(.x2, .x5);
        misses[3] = .{ .pos = try self.a.b_cond_placeholder(.cs) };
        try self.a.add_rr32(.x3, .x2, .x5);
        try self.a.lsr_ri32(.x3, .x3, 1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
        try self.a.cmp_rr32(.x0, .x4);
        const j_hit2 = try self.a.b_cond_placeholder(.eq);
        const j_hi = try self.a.b_cond_placeholder(.hi);
        try self.a.add_ri32(.x2, .x3, 1);
        try self.a.b_to(blp);
        self.a.patch_cond(j_hi);
        try self.a.mov_rr32(.x5, .x3);
        try self.a.b_to(blp);

        self.a.patch_cond(j_hit1);
        self.a.patch_cond(j_hit2);
        try self.a.add_rr32(.x3, .x3, .x1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x3);
    }

    /// Input: w0 = f, w1 = arg. Output: w0 = result. Preserves x1, x6, x7, x12..x28.
    fn emit_inline_apply1_w0_w1(
        self: *JitCompiler,
        misses: *[5]ColdPatch,
    ) error{OutOfMemory}!void {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(self.shared_resolve_scratch_pos > 0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, tag_tuple);
        const j_not_tup = try self.a.b_cond_placeholder(.ne);
        try self.a.sub_ri32(.x2, .x1, small_int_zero + 1);
        try self.a.ldr_u32(.x3, .x8, entry_off_n);
        try self.a.cmp_rr32(.x2, .x3);
        misses[0] = .{ .pos = try self.a.b_cond_placeholder(.cs) };
        try self.a.ldr_u32(.x3, .x8, entry_off_a);
        try self.a.add_rr32(.x2, .x2, .x3);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x2);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_not_tup);
        try self.a.cmp_ri32(.x2, tag_fcn);
        misses[1] = .{ .pos = try self.a.b_cond_placeholder(.ne) };
        try self.a.ldr_u32(.x3, .x8, entry_off_n);
        try self.a.cmp_ri32(.x3, 16);
        misses[2] = .{ .pos = try self.a.b_cond_placeholder(.hi) };
        misses[3] = .{ .pos = try self.a.cbz_placeholder(false, .x3) };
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
        misses[4] = .{ .pos = try self.a.b_placeholder(), .is_cond = false };
        self.a.patch_cond(j_hit);
        try self.a.add_rr32(.x4, .x4, .x3);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x4);
        self.a.patch_b(j_done);
    }

    fn emit_var_load_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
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
            .load_nxt_var => try self.emit_load_nxt_var(inst, abs_pc, rel),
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
            .eq_cur_bitset_const => return self.emit_tier_a_load_var_inline(inst, abs_pc),
            .in_cur_bitset => try self.emit_in_cur_bitset(inst, abs_pc, rel),
            .load_cur_var_idx1 => try self.emit_load_idx1(inst, abs_pc, rel),
            .load_cur_var_idx1_field => try self.emit_load_idx1_field(inst, abs_pc, rel),
            .load_cur_var_idx2 => try self.emit_load_idx2(inst, abs_pc, rel),
            .load_cur_var_idx2_field => try self.emit_load_idx2_field(inst, abs_pc, rel),
            .load_cur_var_field => try self.emit_load_var_field(inst, abs_pc, rel),
            .load_schema_dom_idx1 => try self.emit_load_schema_dom_idx1(inst, abs_pc, rel),
            .check_packed_type => try self.emit_check_packed_type(inst, abs_pc, rel),
            .check_packed_type_idx1 => try self.emit_check_packed_type_idx1(inst, abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_load_nxt_var(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        try self.flush_tos();
        if (self.schema) |sc| {
            if (inst.a >= sc.n_vars or inst.a >= 64 or
                sc.nodes[sc.var_roots[inst.a]].kind != .leaf)
            {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, true, inst, abs_pc, rel);
            try self.a.ldr_u32(.x0, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.emit_stack_push_w0();
            self.patch_load_colds(saved_c, self.a.pos(), 0, 0);
            return;
        }
        if (inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, true, inst, abs_pc, rel);
        try self.a.ldr_u32(.x0, base, @as(i32, inst.a) * 4);
        try self.a.cmn_ri32(.x0, 1);
        const j_none = try self.a.b_cond_placeholder(.eq);
        try self.emit_stack_push_w0();
        try self.push_load_colds(&.{.{ .pos = j_none }}, inst, abs_pc, rel, self.a.pos());
        self.patch_load_colds(saved_c, self.a.pos(), 0, 0);
    }

    fn emit_in_cur_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        if ((inst.flags & 2) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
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
        if (base_slot > 0) try self.emit_add_u32(.x2, .x2, base_slot);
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

    fn emit_load_idx1_unpacked(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.schema == null);
        const is_nxt = inst.flags != 0;
        if (is_nxt and inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.ldr_u32(.x0, base, @as(i32, inst.a) * 4);
        var j_none: ?u32 = null;
        if (is_nxt) {
            try self.a.cmn_ri32(.x0, 1);
            j_none = try self.a.b_cond_placeholder(.eq);
        }
        try self.tos_load_1(.x1);
        var misses: [5]ColdPatch = undefined;
        try self.emit_inline_apply1_w0_w1(&misses);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        if (j_none) |jn| try self.push_load_colds(&.{.{ .pos = jn }}, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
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
        const sc = self.schema orelse return self.emit_load_idx1_unpacked(inst, abs_pc, rel);
        const is_nxt = inst.flags != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        const start: u32 = sc.var_slot_start[inst.a];
        if (nd.kind == .leaf) {
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.ldr_u32(.x0, base, @as(i32, @intCast(start)) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.tos_load_1(.x1);
            var misses: [5]ColdPatch = undefined;
            try self.emit_inline_apply1_w0_w1(&misses);
            try self.tos_replace_1(.x0);
            const res_pos = self.a.pos();
            try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
            self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
            return;
        }
        if (!nd.uniform or sc.nodes[nd.child_node].kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_1(.x0);
        if (!try self.emit_key_to_dom_idx(sc, root, .x0, .x2, .tier_a_load_var, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        try self.emit_add_u32(.x2, .x2, start);
        try self.a.ldr_reg32_lsl2(.x0, base, .x2);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.tos_replace_1(.x0);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    fn emit_load_idx1_field_unpacked(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.schema == null);
        if (inst.flags != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        try self.a.ldr_u32(.x0, r_cur, @as(i32, inst.a) * 4);
        try self.tos_load_1(.x1);
        var m1: [5]ColdPatch = undefined;
        try self.emit_inline_apply1_w0_w1(&m1);
        var m2: [4]ColdPatch = undefined;
        try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &m2);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        try self.push_load_colds(&m1, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
        self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
    }

    fn emit_load_idx1_field_packed_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < sc.n_vars);
        assert(rel < self.unit_len);
        const is_nxt = inst.flags != 0;
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.ldr_u32(.x0, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.tos_load_1(.x1);
        var m1: [5]ColdPatch = undefined;
        try self.emit_inline_apply1_w0_w1(&m1);
        var m2: [4]ColdPatch = undefined;
        try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &m2);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        try self.push_load_colds(&m1, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
        self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
    }

    fn emit_load_idx1_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse return self.emit_load_idx1_field_unpacked(inst, abs_pc, rel);
        const is_nxt = inst.flags != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        if (nd.kind == .leaf) return self.emit_load_idx1_field_packed_leaf(sc, inst, abs_pc, rel);
        if (!nd.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const cnd = sc.nodes[nd.child_node];
        var rel_slot: u16 = 0;
        if (cnd.kind == .fixed_record) {
            const d2 = sc.lookup_field(nd.child_node, self.model.field_names[inst.b]) orelse {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            };
            const s2 = sc.child_at(nd.child_node, d2);
            if (sc.nodes[s2.child_node].kind != .leaf) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            rel_slot = s2.rel_slot;
        } else if (cnd.kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_1(.x0);
        if (!try self.emit_key_to_dom_idx(sc, root, .x0, .x2, .tier_a_load_var, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (cnd.slot_count != 1) {
            try self.a.mov_ri32(.x9, cnd.slot_count);
            try self.a.mul32(.x2, .x2, .x9);
        }
        try self.emit_add_u32(.x2, .x2, @as(u32, sc.var_slot_start[inst.a]) + rel_slot);
        try self.a.ldr_reg32_lsl2(.x0, base, .x2);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        var m2: [4]ColdPatch = undefined;
        if (cnd.kind == .leaf) {
            try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &m2);
        }
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        if (cnd.kind == .leaf) try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
        self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
    }

    fn emit_idx2_apply_tail(
        self: *JitCompiler,
        inst: Inst,
        with_field: bool,
        need_k1: bool,
        abs_pc: u32,
        rel: u32,
        saved_c: usize,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const tos_in = self.tos_depth;
        if (need_k1) {
            try self.tos_load_at(.x1, 1);
            var m1: [5]ColdPatch = undefined;
            try self.emit_inline_apply1_w0_w1(&m1);
            try self.push_load_colds(&m1, inst, abs_pc, rel, 0);
        }
        try self.tos_load_at(.x1, 0);
        var m2: [5]ColdPatch = undefined;
        try self.emit_inline_apply1_w0_w1(&m2);
        try self.push_load_colds(&m2, inst, abs_pc, rel, 0);
        if (with_field) {
            var mf: [4]ColdPatch = undefined;
            try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &mf);
            try self.push_load_colds(&mf, inst, abs_pc, rel, 0);
        }
        try self.tos_replace_2_with_1(.x0);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    fn emit_load_idx2_unpacked(
        self: *JitCompiler,
        inst: Inst,
        with_field: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.schema == null);
        assert(rel < self.unit_len);
        if ((inst.flags & ~@as(u8, 1)) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const is_nxt = (inst.flags & 1) != 0;
        if (is_nxt and inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (is_nxt) try self.flush_tos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.ldr_u32(.x0, base, @as(i32, inst.a) * 4);
        if (is_nxt) {
            try self.a.cmn_ri32(.x0, 1);
            const jn = try self.a.b_cond_placeholder(.eq);
            try self.push_load_colds(&.{.{ .pos = jn }}, inst, abs_pc, rel, 0);
        }
        try self.emit_idx2_apply_tail(inst, with_field, true, abs_pc, rel, saved_c);
    }

    fn emit_load_idx2_mid_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        with_field: bool,
        is_nxt: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < sc.n_vars);
        assert(rel < self.unit_len);
        if (is_nxt) try self.flush_tos();
        const root = sc.var_roots[inst.a];
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_at(.x0, 1);
        if (!try self.emit_key_to_dom_idx(sc, root, .x0, .x2, .tier_a_load_var, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        try self.emit_add_u32(.x2, .x2, sc.var_slot_start[inst.a]);
        try self.a.ldr_reg32_lsl2(.x0, base, .x2);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.emit_idx2_apply_tail(inst, with_field, false, abs_pc, rel, saved_c);
    }

    fn emit_load_idx2_packed_2d(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        is_nxt: bool,
        rel_slot: u16,
        tail_rec_field: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a < sc.n_vars);
        assert(rel < self.unit_len);
        const root = sc.var_roots[inst.a];
        const nd1 = sc.nodes[root];
        const nd2 = sc.nodes[nd1.child_node];
        const cnd = sc.nodes[nd2.child_node];
        if (is_nxt) try self.flush_tos();
        const tos_in = self.tos_depth;
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.tos_load_2(.x0, .x1);
        const ok1 = try self.emit_key_to_dom_idx(
            sc,
            root,
            .x0,
            .x2,
            .tier_a_load_var,
            abs_pc,
            rel,
        );
        const ok2 = ok1 and try self.emit_key_to_dom_idx(
            sc,
            nd1.child_node,
            .x1,
            .x3,
            .tier_a_load_var,
            abs_pc,
            rel,
        );
        if (!ok2) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (nd2.slot_count != 1) {
            try self.a.mov_ri32(.x9, nd2.slot_count);
            try self.a.mul32(.x2, .x2, .x9);
        }
        if (cnd.slot_count != 1) {
            try self.a.mov_ri32(.x9, cnd.slot_count);
            try self.a.mul32(.x3, .x3, .x9);
        }
        try self.a.add_rr32(.x2, .x2, .x3);
        try self.emit_add_u32(.x2, .x2, @as(u32, sc.var_slot_start[inst.a]) + rel_slot);
        try self.a.ldr_reg32_lsl2(.x0, base, .x2);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        if (tail_rec_field) {
            var mf: [4]ColdPatch = undefined;
            try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &mf);
            try self.push_load_colds(&mf, inst, abs_pc, rel, 0);
        }
        try self.tos_replace_2_with_1(.x0);
        self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }

    fn emit_load_idx2(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse return self.emit_load_idx2_unpacked(inst, false, abs_pc, rel);
        if ((inst.flags & 2) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const is_nxt = (inst.flags & 1) != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd1 = sc.nodes[root];
        if (nd1.kind == .leaf) {
            if (is_nxt) try self.flush_tos();
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.ldr_u32(.x0, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            return self.emit_idx2_apply_tail(inst, false, true, abs_pc, rel, saved_c);
        }
        if (!nd1.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const nd2 = sc.nodes[nd1.child_node];
        if (nd2.kind == .leaf) {
            return self.emit_load_idx2_mid_leaf(sc, inst, false, is_nxt, abs_pc, rel);
        }
        if (!nd2.uniform or sc.nodes[nd2.child_node].kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        return self.emit_load_idx2_packed_2d(sc, inst, is_nxt, 0, false, abs_pc, rel);
    }

    fn emit_load_idx2_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.code.len > 0);
        const sc = self.schema orelse return self.emit_load_idx2_unpacked(inst, true, abs_pc, rel);
        const is_nxt = inst.flags != 0;
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd1 = sc.nodes[root];
        if (nd1.kind == .leaf) {
            if (is_nxt) try self.flush_tos();
            const saved_c = self.colds.items.len;
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.ldr_u32(.x0, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            return self.emit_idx2_apply_tail(inst, true, true, abs_pc, rel, saved_c);
        }
        if (!nd1.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const nd2 = sc.nodes[nd1.child_node];
        if (nd2.kind == .leaf) {
            return self.emit_load_idx2_mid_leaf(sc, inst, true, is_nxt, abs_pc, rel);
        }
        if (!nd2.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
        const cnd = sc.nodes[nd2.child_node];
        var rel_slot: u16 = 0;
        if (cnd.kind == .fixed_record) {
            const d3 = sc.lookup_field(nd2.child_node, self.model.field_names[inst.b]) orelse {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            };
            const s3 = sc.child_at(nd2.child_node, d3);
            if (sc.nodes[s3.child_node].kind != .leaf) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            rel_slot = s3.rel_slot;
        } else if (cnd.kind != .leaf) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        return self.emit_load_idx2_packed_2d(
            sc,
            inst,
            is_nxt,
            rel_slot,
            cnd.kind == .leaf,
            abs_pc,
            rel,
        );
    }

    fn emit_load_var_field(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(inst.b < self.model.field_names.len);
        const fname = self.model.field_names[inst.b];
        const is_nxt = inst.flags != 0;
        if (is_nxt) try self.flush_tos() else try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        if (self.schema) |sc| {
            if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            const root = sc.var_roots[inst.a];
            const nd = sc.nodes[root];
            const saved_c = self.colds.items.len;
            if (nd.kind == .fixed_record) {
                const d = sc.lookup_field(root, fname) orelse {
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                };
                const step = sc.child_at(root, d);
                if (sc.nodes[step.child_node].kind != .leaf) {
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                }
                const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
                const slot = sc.var_slot_start[inst.a] + step.rel_slot;
                try self.a.ldr_u32(.x0, base, @as(i32, slot) * 4);
                try self.emit_leaf_resolve_w0(abs_pc, rel);
                try self.tos_push_reg(.x0);
                self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
                return;
            }
            if (nd.kind != .leaf) return self.emit_tier_a_load_var_inline(inst, abs_pc);
            const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
            try self.a.ldr_u32(.x0, base, @as(i32, sc.var_slot_start[inst.a]) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            var misses: [4]ColdPatch = undefined;
            try self.emit_inline_rec_field_w0(fname, &misses);
            try self.tos_push_reg(.x0);
            try self.push_load_colds(&misses, inst, abs_pc, rel, self.a.pos());
            self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
            return;
        }
        if (is_nxt and inst.a >= general_ir.max_mask_vars) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.a.ldr_u32(.x0, base, @as(i32, inst.a) * 4);
        var j_none: ?u32 = null;
        if (is_nxt) {
            try self.a.cmn_ri32(.x0, 1);
            j_none = try self.a.b_cond_placeholder(.eq);
        }
        var misses: [4]ColdPatch = undefined;
        try self.emit_inline_rec_field_w0(fname, &misses);
        try self.tos_push_reg(.x0);
        const res_pos = self.a.pos();
        if (j_none) |jn| try self.push_load_colds(&.{.{ .pos = jn }}, inst, abs_pc, rel, res_pos);
        try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
        self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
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
        if (!try self.emit_key_to_dom_idx(
            sc,
            sc.var_roots[inst.a],
            .x0,
            .x2,
            .tier_a_load_var,
            abs_pc,
            rel,
        )) {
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
        try self.a.cmp_ri32(.x0, 0);
        const j1 = try self.a.b_cond_placeholder(.mi);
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
        for ([_]u32{ j1, j2, j3, j4 }) |jp| {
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
        if (!try self.emit_key_to_dom_idx(
            sc,
            sc.var_roots[tc.var_idx],
            .x0,
            .x2,
            .tier_a_load_var,
            abs_pc,
            rel,
        )) {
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
        if (base_s > 0) try self.emit_add_u32(.x2, .x2, base_s);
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

    const EqCheckJumps = struct {
        j_eq1: u32,
        j_eq2: u32,
        j_ne1: u32,
        j_ne2: u32,
        slow: [4]u32,
    };

    fn emit_eq_core_checks(self: *JitCompiler) error{OutOfMemory}!EqCheckJumps {
        assert(entry_off_tag >= 0 and small_int_base == 9);
        assert(self.code.len > 0);
        try self.tos_load_2(.x0, .x1);
        try self.a.cmp_rr32(.x0, .x1);
        const j_eq1 = try self.a.b_cond_placeholder(.eq);
        try self.a.sub_ri32(.x2, .x0, small_int_base);
        try self.a.cmp_ri32(.x2, small_int_count);
        const j_nsi = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x3, .x1, small_int_base);
        try self.a.cmp_ri32(.x3, small_int_count);
        const j_ne1 = try self.a.b_cond_placeholder(.cc);

        self.a.patch_cond(j_nsi);
        try self.a.orr_rr32(.x2, .x0, .x1);
        try self.a.cmp_ri32(.x2, 0);
        const j_s1 = try self.a.b_cond_placeholder(.mi);
        try self.a.cmp_ri32(.x2, 1);
        const j_ne2 = try self.a.b_cond_placeholder(.ls);
        try self.a.add_rr64_sh(.x8, .x0, .x0, .lsl, 1);
        try self.a.add_rr64_sh(.x8, r_pent, .x8, .lsl, 3);
        try self.a.add_rr64_sh(.x9, .x1, .x1, .lsl, 1);
        try self.a.add_rr64_sh(.x9, r_pent, .x9, .lsl, 3);
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.ldrb_u(.x3, .x9, entry_off_tag);
        try self.a.cmp_rr32(.x2, .x3);
        const j_s2 = try self.a.b_cond_placeholder(.ne);
        try self.a.cmp_ri32(.x2, tag_str_v);
        const j_str = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, tag_model_v);
        const j_s3 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x4, .x8, entry_off_b);
        try self.a.ldr_u32(.x5, .x9, entry_off_b);
        try self.a.cmp_rr32(.x4, .x5);
        const j_s4 = try self.a.b_cond_placeholder(.ne);
        self.a.patch_cond(j_str);
        try self.a.ldr_u32(.x4, .x8, entry_off_a);
        try self.a.ldr_u32(.x5, .x9, entry_off_a);
        try self.a.cmp_rr32(.x4, .x5);
        const j_eq2 = try self.a.b_cond_placeholder(.eq);
        return .{
            .j_eq1 = j_eq1,
            .j_eq2 = j_eq2,
            .j_ne1 = j_ne1,
            .j_ne2 = j_ne2,
            .slow = .{ j_s1, j_s2, j_s3, j_s4 },
        };
    }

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
        const j = try self.emit_eq_core_checks();
        self.a.patch_cond(j.j_ne1);
        self.a.patch_cond(j.j_ne2);
        try self.a.mov_ri32(.x0, 1 - eq_val);
        const j_done = try self.a.b_placeholder();
        self.a.patch_cond(j.j_eq1);
        self.a.patch_cond(j.j_eq2);
        try self.a.mov_ri32(.x0, eq_val);
        self.a.patch_b(j_done);
        try self.tos_replace_2_with_1(.x0);
        const res_pos = self.a.pos();
        for (j.slow) |jp| {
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
        try self.emit_cbz_far(false, .x9, self.exit_action_done_pos);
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
        try self.tos_load_1(.x0);
        var misses: [4]ColdPatch = undefined;
        try self.emit_inline_rec_field_w0(self.model.field_names[inst.a], &misses);
        try self.tos_replace_1(.x0);
        const res_pos = self.a.pos();
        for (misses) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_field,
                .patch_pos = jp.pos,
                .is_cond = jp.is_cond,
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
            var misses: [5]ColdPatch = undefined;
            try self.emit_inline_apply1_w0_w1(&misses);
            try self.tos_replace_2_with_1(.x0);
            const res_pos = self.a.pos();
            for (misses) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_apply1,
                    .patch_pos = jp.pos,
                    .is_cond = jp.is_cond,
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

    const MemDefMiss = struct {
        m3: u32,
        j_bool: u32,
        j_int: u32,
        m4: u32,
    };

    fn emit_membership_def_miss(self: *JitCompiler) error{OutOfMemory}!MemDefMiss {
        assert(self.code.len > 0 and self.a.pos() > 0);
        assert(small_int_base > 1 and small_int_count > 0);
        try self.a.ldrb_u(.x2, .x8, entry_off_deep);
        const m3 = try self.a.cbz_placeholder(false, .x2);
        // Bool fast-miss: sound iff x <= 1 and every set element <= 1 (or_all in x6 <= 1).
        try self.a.cmp_ri32(.x1, 1);
        const j_not_bool = try self.a.b_cond_placeholder(.hi);
        try self.a.cmp_ri32(.x6, 1);
        const j_bool = try self.a.b_cond_placeholder(.ls);
        const j_bool_bad = try self.a.b_placeholder();
        self.a.patch_cond(j_not_bool);
        // Small-int fast-miss: sound iff x and every set element are small ints.
        try self.a.sub_ri32(.x2, .x1, small_int_base);
        try self.a.cmp_ri32(.x2, small_int_count);
        const j_not_int = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri32(.x4, 0);
        const chk_lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.sub_ri32(.x2, .x5, small_int_base);
        try self.a.cmp_ri32(.x2, small_int_count);
        const j_elem_bad = try self.a.b_cond_placeholder(.cs);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, chk_lp);
        const j_int = try self.a.b_placeholder();
        self.a.patch_b(j_bool_bad);
        self.a.patch_cond(j_not_int);
        self.a.patch_cond(j_elem_bad);
        const m4 = try self.a.b_placeholder();
        return .{ .m3 = m3, .j_bool = j_bool, .j_int = j_int, .m4 = m4 };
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
        try self.a.mov_ri32(.x6, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.cmp_rr32(.x5, .x1);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.orr_rr32(.x6, .x6, .x5);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, lp);
        const dm = try self.emit_membership_def_miss();

        const iv = try self.emit_membership_intv(j_intv);
        self.a.patch_cond(j_hit);
        try self.a.mov_ri32(.x0, want_in);
        const j_done = try self.a.b_placeholder();
        for ([_]u32{ j_empty, dm.j_bool, iv[1], iv[2] }) |jm| self.a.patch_cond(jm);
        self.a.patch_b(dm.j_int);
        try self.a.mov_ri32(.x0, 1 - want_in);
        self.a.patch_b(j_done);
        try self.tos_replace_2_with_1(.x0);
        const res_pos = self.a.pos();
        const patches = [_]u32{ m0, m1, m2, dm.m3, dm.m4, iv[0] };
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

    fn emit_check_in_set_intv(
        self: *JitCompiler,
        j_intv: u32,
        j_hit: u32,
    ) error{OutOfMemory}!u32 {
        assert(j_intv < self.a.pos() and self.exit_fallback_pos > 0);
        assert(self.code.len > 0);
        self.a.patch_cond(j_intv);
        try self.a.sub_ri32(.x2, .x1, small_int_base);
        try self.a.cmp_ri32(.x2, small_int_count);
        const j7 = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri32(.x2, .x1, small_int_zero);
        try self.a.sxtw(.x2, .x2);
        try self.a.ldr_u64(.x3, .x8, entry_off_i);
        try self.a.cmp_rr64(.x2, .x3);
        const j_lo_fail = try self.a.b_cond_placeholder(.lt);
        try self.a.ldr_u32(.x4, .x8, entry_off_a);
        try self.a.ldr_u32(.x5, .x8, entry_off_b);
        try self.a.lsl_ri64(.x5, .x5, 32);
        try self.a.orr_rr64(.x4, .x4, .x5);
        try self.a.cmp_rr64(.x2, .x4);
        const j_hi_ok = try self.a.b_cond_placeholder(.le);
        self.a.patch_cond(j_lo_fail);
        try self.a.b_to(self.exit_fallback_pos);
        self.a.patch_cond(j_hit);
        self.a.patch_cond(j_hi_ok);
        try self.tos_pop_2_commit();
        return j7;
    }

    fn emit_check_in_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        try self.tos_load_2(.x1, .x0); // x1 = elem, x0 = set
        try self.a.cmp_ri32(.x0, 0);
        const j1 = try self.a.b_cond_placeholder(.mi);
        try self.a.add_rr64_sh(.x10, .x0, .x0, .lsl, 1);
        try self.a.add_rr64_sh(.x8, r_pent, .x10, .lsl, 3);
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, tag_set_enum);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x2, .x8, entry_off_b);
        const j3 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, .x8, entry_off_n);
        try self.a.cmp_ri32(.x3, 16);
        const j4 = try self.a.b_cond_placeholder(.hi);
        const j5 = try self.a.cbz_placeholder(false, .x3);
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.add_rr64_sh(.x9, r_pids, .x2, .lsl, 2);
        try self.a.mov_ri32(.x4, 0);
        const lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x5, .x9, .x4);
        try self.a.cmp_rr32(.x5, .x1);
        const j_hit = try self.a.b_cond_placeholder(.eq);
        try self.a.add_ri32(.x4, .x4, 1);
        try self.a.cmp_rr32(.x4, .x3);
        try self.a.b_cond_to(.cc, lp);
        const j6 = try self.a.b_placeholder();
        const j7 = try self.emit_check_in_set_intv(j_intv, j_hit);
        const res_pos = self.a.pos();
        const ibits: u64 = @bitCast(inst);
        const patches = [_]ColdPatch{
            .{ .pos = j1 },
            .{ .pos = j2 },
            .{ .pos = j3 },
            .{ .pos = j4 },
            .{ .pos = j5 },
            .{ .pos = j6, .is_cond = false },
            .{ .pos = j7 },
        };
        for (patches) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_stack_misc,
                .patch_pos = jp.pos,
                .is_cond = jp.is_cond,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = res_pos,
                .aux = ibits,
                .tos_in = tos_in,
                .tos_out = self.tos_depth,
            });
        }
    }

    fn emit_check_set(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.flags <= 2);
        assert(self.unit_base + rel == abs_pc);
        const tos_in = self.tos_depth;
        try self.tos_load_1(.x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        if (inst.flags != 2) {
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
            return;
        }
        try self.a.cmp_ri32(.x2, tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, tag_set_enum);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x1, .x8, entry_off_n);
        try self.a.cmp_ri32(.x1, 0);
        try self.a.cset32(.x0, .ne);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_intv);
        try self.a.ldr_u32(.x1, .x8, entry_off_a);
        try self.a.ldr_u32(.x2, .x8, entry_off_b);
        try self.a.lsl_ri64(.x2, .x2, 32);
        try self.a.orr_rr64(.x1, .x1, .x2);
        try self.a.ldr_u64(.x3, .x8, entry_off_i);
        try self.a.cmp_rr64(.x1, .x3);
        try self.a.cset32(.x0, .ge);
        self.a.patch_b(j_done);
        try self.tos_replace_1(.x0);
        try self.push_cold(.{
            .kind = .tier_a_stack_misc,
            .patch_pos = j2,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .resume_pos = self.a.pos(),
            .aux = @bitCast(inst),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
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

    // ---------------------------------------------------------------- inline except_var_*

    fn emit_except_var_op(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        };
        if (inst.op != .except_var_write or inst.flags != 0) try self.flush_tos();
        switch (inst.op) {
            .except_var_begin => if (inst.flags != 0) {
                self.cur_ev = invalid_u16;
                self.cur_ev_child = invalid_u16;
                self.cur_ev_nodes = .{invalid_u16} ** 4;
                try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
            } else try self.emit_ev_begin(sc, inst.a, abs_pc, rel),
            .except_var_slot => try self.emit_ev_slot(inst, abs_pc, rel),
            .except_var_step => try self.emit_ev_step(sc, inst, abs_pc, rel),
            .except_var_write => if (inst.flags != 0)
                try self.emit_ev_write_compound(sc, inst, abs_pc, rel)
            else
                try self.emit_ev_write(inst, abs_pc, rel),
            .except_var_end => try self.emit_ev_end(sc, inst.a, abs_pc, rel),
            else => unreachable,
        }
    }

    fn emit_ev_begin(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = .{invalid_u16} ** 4;
        if (vi >= sc.n_vars or vi >= 64) {
            self.cur_ev = invalid_u16;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.emit_load_ev_meta_x7();
        try self.a.mov_ri32(.x9, vi);
        try self.a.strh_u(.x9, .x7, ev_rel_var);
        try self.a.strh_u(a64.xzr, .x7, ev_rel_ldepth);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, r_ctx, off_ev_touched);
        try self.a.str_u32(a64.xzr, r_ctx, off_ev_leaf);
        if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
            self.cur_ev = invalid_u16;
            try self.a.strb_u(a64.xzr, .x7, ev_rel_direct);
            try self.a.strb_u(a64.xzr, .x7, ev_rel_packed);
            try self.a.ldr_u32(.x0, r_cur, @as(i32, sc.var_slot_start[vi]) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.emit_stack_push_w0();
            return;
        }
        self.cur_ev = vi;
        const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
        const cnt: u32 = sc.var_slot_count[vi];
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.strb_u(.x9, .x7, ev_rel_packed);
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        const j_buf1 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_buf2 = try self.a.b_cond_placeholder(.ne);

        try self.emit_ensure_nxt_copied();
        try self.a.mov_ri32(.x9, 1);
        try self.a.strb_u(.x9, .x7, ev_rel_direct);
        try self.emit_add_u64_imm(.x8, r_nxtp, start_b);
        try self.a.str_u64(.x8, r_ctx, off_ev_dst);
        const j_done = try self.a.b_placeholder();

        self.a.patch_cond(j_buf1);
        self.a.patch_cond(j_buf2);
        try self.a.strb_u(a64.xzr, .x7, ev_rel_direct);
        try self.a.ldr_u64(.x0, r_ctx, off_vm);
        try self.emit_add_u64_imm(.x0, .x0, vm_off_ev_buf);
        try self.a.str_u64(.x0, r_ctx, off_ev_dst);
        try self.emit_add_u64_imm(.x1, r_cur, start_b);
        try self.emit_copy_slots_u32(.x0, .x1, cnt);
        self.a.patch_b(j_done);
    }

    fn emit_ev_slot(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        self.cur_ev_child = invalid_u16;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.strh_u(a64.xzr, .x7, ev_rel_ldepth);
        try self.a.mov_ri32(.x9, invalid_u16);
        try self.a.strh_u(.x9, .x7, ev_rel_nodes + @as(i32, inst.c) * 2);
        try self.a.mov_ri32(.x9, inst.b);
        try self.a.strh_u(.x9, .x7, ev_rel_slots + @as(i32, inst.c) * 2);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, r_ctx, off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
            try self.a.ldr_u32(.x0, .x8, @as(i32, inst.b) * 4);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        try self.push_cold_at(.tier_b_except, j1, true, abs_pc, rel);
    }

    fn emit_ev_step(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (inst.c >= 1 and inst.c < 4) return self.emit_ev_step_nested(sc, inst, abs_pc, rel);
        self.cur_ev_child = invalid_u16;
        if (inst.c != 0 or self.cur_ev == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const root = sc.var_roots[self.cur_ev];
        const nd = sc.nodes[root];
        if (nd.kind == .leaf or !nd.uniform) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const cnd = sc.nodes[nd.child_node];
        if (inst.flags == 1 and cnd.kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
        const j_nd = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_var);
        try self.emit_cmp_u32(.x0, self.cur_ev);
        const j_ev_mm = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_sp, -4);
        if (!try self.emit_key_to_dom_idx(sc, root, .x0, .x2, .tier_b_except, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        self.cur_ev_child = nd.child_node;
        self.cur_ev_nodes = .{ nd.child_node, invalid_u16, invalid_u16, invalid_u16 };
        try self.a.sub_ri64(r_sp, r_sp, 4);
        if (cnd.slot_count != 1) {
            try self.a.mov_ri32(.x9, cnd.slot_count);
            try self.a.mul32(.x2, .x2, .x9);
        }
        try self.a.strh_u(a64.xzr, .x7, ev_rel_ldepth);
        try self.a.mov_ri32(.x9, nd.child_node);
        try self.a.strh_u(.x9, .x7, ev_rel_nodes);
        try self.a.strh_u(.x2, .x7, ev_rel_slots);
        try self.a.mov_ri32(.x9, @intFromBool(cnd.kind == .leaf));
        try self.a.str_u32(.x9, r_ctx, off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
            try self.a.ldr_reg32_lsl2(.x0, .x8, .x2);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        try self.push_cold_at(.tier_b_except, j_nd, true, abs_pc, rel);
        try self.push_cold_at(.tier_b_except, j_ev_mm, true, abs_pc, rel);
    }

    fn emit_ev_step_nested(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.c >= 1 and inst.c < 4);
        assert(self.tos_depth == 0);
        const c = inst.c;
        const cni = self.cur_ev_nodes[c - 1];
        if (cni == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const cnd = sc.nodes[cni];
        if (cnd.kind == .leaf or !cnd.uniform) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const gnd = sc.nodes[cnd.child_node];
        if (inst.flags == 1 and gnd.kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const saved = self.a.pos();
        const saved_c = self.colds.items.len;
        const prev_off: i32 = @as(i32, c - 1) * 2;
        const cur_off: i32 = @as(i32, c) * 2;
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_ldepth);
        const j2 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_nodes + prev_off);
        try self.emit_cmp_u32(.x0, cni);
        const j3 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_sp, -4);
        if (!try self.emit_key_to_dom_idx(sc, cni, .x0, .x2, .tier_b_except, abs_pc, rel)) {
            self.a.buf.items.len = saved;
            self.colds.items.len = saved_c;
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.a.sub_ri64(r_sp, r_sp, 4);
        if (gnd.slot_count != 1) {
            try self.a.mov_ri32(.x9, gnd.slot_count);
            try self.a.mul32(.x2, .x2, .x9);
        }
        try self.a.ldrh_u(.x3, .x7, ev_rel_slots + prev_off);
        try self.a.add_rr32(.x2, .x2, .x3);
        self.cur_ev_nodes[c] = cnd.child_node;
        for (c + 1..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
        try self.a.mov_ri32(.x9, cnd.child_node);
        try self.a.strh_u(.x9, .x7, ev_rel_nodes + cur_off);
        try self.a.strh_u(.x2, .x7, ev_rel_slots + cur_off);
        try self.a.mov_ri32(.x9, @intFromBool(gnd.kind == .leaf));
        try self.a.str_u32(.x9, r_ctx, off_ev_leaf);
        if (inst.flags == 1) {
            try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
            try self.a.ldr_reg32_lsl2(.x0, .x8, .x2);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.a.str_u32(.x0, r_loc, @as(i32, inst.a) * 4);
        }
        for ([_]u32{ j1, j2, j3 }) |jp| {
            try self.push_cold_at(.tier_b_except, jp, true, abs_pc, rel);
        }
    }

    fn resolve_compound_leaf_slots(
        self: *const JitCompiler,
        sc: *const PackedSchema,
        target_node: u16,
        is_rec: bool,
        fnames_off: u16,
        n: usize,
        out_slots: *[16]u16,
    ) bool {
        assert(target_node < sc.nodes.len and n >= 1 and n <= 16);
        assert(sc.active);
        const nd = sc.nodes[target_node];
        if (nd.len != n) return false;
        if (is_rec) {
            if (nd.kind != .fixed_record) return false;
            const fnames = self.model.field_names[fnames_off..][0..n];
            var seen: u16 = 0;
            for (fnames, 0..) |fnm, k| {
                const d = sc.lookup_field(target_node, fnm) orelse return false;
                const b = @as(u16, 1) << @intCast(d);
                if ((seen & b) != 0) return false;
                seen |= b;
                const ch = sc.child_at(target_node, d);
                if (sc.nodes[ch.child_node].kind != .leaf) return false;
                out_slots[k] = ch.rel_slot;
            }
            return true;
        }
        if (nd.kind != .fixed_tuple) return false;
        for (0..n) |k| {
            const ch = sc.child_at(target_node, @intCast(k));
            if (sc.nodes[ch.child_node].kind != .leaf) return false;
            out_slots[k] = ch.rel_slot;
        }
        return true;
    }

    fn emit_ev_write_compound(
        self: *JitCompiler,
        sc: *const PackedSchema,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and (inst.flags == 1 or inst.flags == 2));
        assert(self.tos_depth == 0);
        const depth = inst.a;
        const n: usize = inst.c;
        if (depth < 1 or depth > 4 or n < 1 or n > 16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        const tnode = self.cur_ev_nodes[depth - 1];
        if (tnode == invalid_u16) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        var rel_slots: [16]u16 = undefined;
        if (!self.resolve_compound_leaf_slots(sc, tnode, inst.flags == 1, inst.b, n, &rel_slots)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.emit_load_ev_meta_x7();
        try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_ldepth);
        const j2 = try self.a.cbnz_placeholder(false, .x0);
        try self.a.ldrh_u(.x0, .x7, ev_rel_nodes + @as(i32, depth - 1) * 2);
        try self.emit_cmp_u32(.x0, tnode);
        const j3 = try self.a.b_cond_placeholder(.ne);
        for ([_]u32{ j1, j2, j3 }) |jp| {
            try self.push_cold_at(.tier_b_except, jp, true, abs_pc, rel);
        }

        try self.a.ldrh_u(.x2, .x7, ev_rel_slots + @as(i32, depth - 1) * 2);
        try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
        try self.a.add_rr64_sh(.x8, .x8, .x2, .lsl, 2);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - k) * 4));
            try self.a.ldr_u32(.x0, r_sp, stk_off);
            try self.a.ldr_u32(.x2, r_ctx, off_p2l_len);
            try self.a.cmp_rr32(.x0, .x2);
            const jc1 = try self.a.b_cond_placeholder(.cs);
            try self.a.ldr_u64(.x5, r_ctx, off_p2l_ptr);
            try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
            try self.a.cmn_ri32(.x1, 1);
            const jc2 = try self.a.b_cond_placeholder(.eq);
            const st_pos = self.a.pos();
            try self.a.str_u32(.x1, .x8, @as(i32, rel_slots[k]) * 4);
            for ([_]u32{ jc1, jc2 }) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_intern_ev_rec,
                    .patch_pos = jp,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = st_pos,
                    .aux = @as(u64, @as(u32, @bitCast(stk_off))),
                    .aux2 = depth - 1,
                });
            }
        }
        try self.a.sub_ri64(r_sp, r_sp, @intCast(n * 4));
        try self.a.str_u32(a64.xzr, r_ctx, off_ev_leaf);
    }

    fn emit_ev_write(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.a >= 1 and inst.a <= 16);
        assert(rel < self.unit_len);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        try self.a.ldr_u32(.x9, r_ctx, off_ev_leaf);
        const j1 = try self.a.cbz_placeholder(false, .x9);
        try self.tos_load_1(.x0);
        try self.a.ldr_u32(.x2, r_ctx, off_p2l_len);
        try self.a.cmp_rr32(.x0, .x2);
        const j2 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u64(.x5, r_ctx, off_p2l_ptr);
        try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
        try self.a.cmn_ri32(.x1, 1);
        const j3 = try self.a.b_cond_placeholder(.eq);
        const store_pos = self.a.pos();
        try self.tos_pop_1_commit();
        try self.emit_load_ev_meta_x7();
        try self.a.ldrh_u(.x2, .x7, ev_rel_slots + @as(i32, inst.a - 1) * 2);
        try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
        try self.a.str_reg32_lsl2(.x1, .x8, .x2);
        try self.a.str_u32(a64.xzr, r_ctx, off_ev_leaf);
        try self.push_cold(.{
            .kind = .tier_b_except,
            .patch_pos = j1,
            .abs_pc = abs_pc,
            .rel_pc = rel,
            .tos_in = tos_in,
        });
        for ([_]u32{ j2, j3 }) |jp| {
            try self.push_cold(.{
                .kind = .tier_a_intern_ev,
                .patch_pos = jp,
                .abs_pc = abs_pc,
                .rel_pc = rel,
                .resume_pos = store_pos,
                .tos_in = tos_in,
            });
        }
    }

    fn emit_ev_end(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        self.cur_ev = invalid_u16;
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = .{invalid_u16} ** 4;
        if (vi >= 64 or vi >= sc.n_vars) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        }
        try self.emit_load_ev_meta_x7();
        if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
            try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
            const j_pk = try self.a.cbnz_placeholder(false, .x0);
            try self.push_cold_at(.tier_b_except, j_pk, true, abs_pc, rel);
            try self.a.str_u32(a64.xzr, r_ctx, off_ev_touched);
            try self.a.str_u32(a64.xzr, r_ctx, off_ev_leaf);
            return self.emit_assign_nxt_leaf(sc, vi, .tier_b_except, abs_pc, rel);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
        const cnt: u32 = sc.var_slot_count[vi];
        try self.a.ldrb_u(.x0, .x7, ev_rel_packed);
        const j1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldrb_u(.x0, .x7, ev_rel_direct);
        const j_dir = try self.a.cbnz_placeholder(false, .x0);

        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.emit_ensure_nxt_copied();
        try self.emit_add_u64_imm(.x0, r_nxtp, start_b);
        try self.a.ldr_u64(.x1, r_ctx, off_vm);
        try self.emit_add_u64_imm(.x1, .x1, vm_off_ev_buf);
        try self.emit_copy_slots_u32(.x0, .x1, cnt);

        self.a.patch_cond(j_dir);
        try self.a.strb_u(a64.xzr, .x7, ev_rel_packed);
        try self.a.strb_u(a64.xzr, .x7, ev_rel_direct);
        try self.a.str_u32(a64.xzr, r_ctx, off_ev_leaf);
        try self.a.str_u32(a64.xzr, r_ctx, off_ev_touched);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.orr_rr64(.x0, .x0, .x1);
        try self.a.str_u64(.x0, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        try self.push_cold_at(.tier_b_except, j1, true, abs_pc, rel);
        try self.push_cold_at(.tier_b_except, j2, true, abs_pc, rel);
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
                try self.emit_assign_nxt_rec(inst, abs_pc, rel)
            else
                try self.emit_assign_nxt(inst.a, abs_pc, rel),
            .assign_nxt_set_add => try self.emit_assign_set_add(inst, abs_pc, rel),
            .choice_disj => try self.emit_choice_disj(inst.a, abs_pc),
            .choice_iter_init => try self.emit_choice_iter_init(inst, abs_pc, rel),
            .choice_iter_bitset => try self.emit_choice_iter_bitset(inst, abs_pc, rel),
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
        if (inst.flags >= 4 or inst.a >= sc.n_vars or inst.a >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const is_const = (inst.flags & 1) != 0;
        const is_del = (inst.flags & 2) != 0;
        if (!is_const) return self.emit_assign_set_add_dyn(sc, inst.a, is_del, abs_pc, rel);
        if (inst.b == packed_row.BitsetUniv.bit_none) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(inst.a);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x0, r_ctx, off_nmask);
        try self.a.tst_rr64(.x0, .x1);
        const j_dup = try self.a.b_cond_placeholder(.ne);
        const slot_off: i32 = (@as(i32, sc.var_slot_start[inst.a]) + @as(i32, inst.b >> 5)) * 4;
        const bmask: u32 = @as(u32, 1) << @intCast(inst.b & 31);
        try self.a.ldr_u32(.x2, r_cur, slot_off);
        if (is_del) {
            try self.a.mov_ri32(.x4, ~bmask);
            try self.a.and_rr32(.x3, .x2, .x4);
        } else {
            try self.a.mov_ri32(.x4, bmask);
            try self.a.orr_rr32(.x3, .x2, .x4);
        }
        try self.a.cmp_rr32(.x2, .x3);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_u32(.x3, r_nxtp, slot_off);
        self.a.patch_cond(j_same);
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

    fn emit_assign_set_add_dyn(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        is_del: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and vi < sc.n_vars);
        assert(self.tos_depth == 0 and vi < 64);
        const univ = sc.bitset_univ_of_var(vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (univ.perm_to_bit.len == 0) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x1, bit);
        try self.a.ldr_u64(.x6, r_ctx, off_nmask);
        try self.a.tst_rr64(.x6, .x1);
        const j1 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.emit_cmp_u32(.x0, @intCast(univ.perm_to_bit.len));
        const j2 = try self.a.b_cond_placeholder(.cs);
        try self.a.mov_ri64(.x8, @intFromPtr(univ.perm_to_bit.ptr));
        try self.a.ldrh_reg_lsl1(.x2, .x8, .x0);
        try self.emit_cmp_u32(.x2, packed_row.BitsetUniv.bit_none);
        const j3 = try self.a.b_cond_placeholder(.eq);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.lsr_ri32(.x3, .x2, 5);
        try self.emit_add_u32(.x3, .x3, sc.var_slot_start[vi]);
        try self.a.mov_ri32(.x9, 31);
        try self.a.and_rr32(.x2, .x2, .x9);
        try self.a.mov_ri32(.x4, 1);
        try self.a.lsl_rr32(.x4, .x4, .x2);
        try self.a.ldr_reg32_lsl2(.x5, r_cur, .x3);
        if (is_del) {
            try self.a.bic_rr32(.x7, .x5, .x4);
        } else {
            try self.a.orr_rr32(.x7, .x5, .x4);
        }
        try self.a.cmp_rr32(.x5, .x7);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_reg32_lsl2(.x7, r_nxtp, .x3);
        self.a.patch_cond(j_same);
        try self.a.orr_rr64(.x6, .x6, .x1);
        try self.a.str_u64(.x6, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x3, r_ctx, off_trail);
        try self.a.mov_ri32(.x4, vi);
        try self.a.strb_reg(.x4, .x3, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
        for ([_]u32{ j1, j2, j3 }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, true, abs_pc, rel);
        }
    }

    fn emit_assign_nxt_rec(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and inst.flags >= 1 and inst.flags <= 16);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const vi = inst.a;
        const n: usize = inst.flags;
        if (vi >= sc.n_vars or vi >= 64) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        var rel_slots: [16]u16 = undefined;
        if (!self.resolve_compound_leaf_slots(sc, sc.var_roots[vi], true, inst.b, n, &rel_slots)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, off_nmask);
        try self.a.tst_rr64(.x4, .x3);
        try self.push_cold_at(
            .tier_b_action,
            try self.a.b_cond_placeholder(.ne),
            true,
            abs_pc,
            rel,
        );
        try self.emit_ensure_nxt_copied();
        try self.emit_add_u64_imm(.x8, r_nxtp, start_b);
        for (0..n) |k| {
            const stk_off: i32 = -@as(i32, @intCast((n - k) * 4));
            try self.a.ldr_u32(.x0, r_sp, stk_off);
            try self.a.ldr_u32(.x2, r_ctx, off_p2l_len);
            try self.a.cmp_rr32(.x0, .x2);
            const jc1 = try self.a.b_cond_placeholder(.cs);
            try self.a.ldr_u64(.x5, r_ctx, off_p2l_ptr);
            try self.a.ldr_reg32_lsl2(.x1, .x5, .x0);
            try self.a.cmn_ri32(.x1, 1);
            const jc2 = try self.a.b_cond_placeholder(.eq);
            const st_pos = self.a.pos();
            try self.a.str_u32(.x1, .x8, @as(i32, rel_slots[k]) * 4);
            for ([_]u32{ jc1, jc2 }) |jp| {
                try self.push_cold(.{
                    .kind = .tier_a_intern_assign_rec,
                    .patch_pos = jp,
                    .abs_pc = abs_pc,
                    .rel_pc = rel,
                    .resume_pos = st_pos,
                    .aux = @as(u64, @as(u32, @bitCast(stk_off))),
                    .aux2 = vi,
                    .aux3 = start_b,
                });
            }
        }
        try self.a.sub_ri64(r_sp, r_sp, @intCast(n * 4));
        try self.emit_mark_var_assigned(vi);
    }

    fn emit_mark_var_assigned(self: *JitCompiler, vi: u16) error{OutOfMemory}!void {
        assert(vi < 64 and self.code.len > 0);
        assert(self.a.pos() > 0);
        try self.a.mov_ri64(.x3, @as(u64, 1) << @intCast(vi));
        try self.a.ldr_u64(.x4, r_ctx, off_nmask);
        try self.a.orr_rr64(.x4, .x4, .x3);
        try self.a.str_u64(.x4, r_ctx, off_nmask);
        try self.a.ldr_u32(.x2, r_ctx, off_nasg);
        try self.a.ldr_u64(.x5, r_ctx, off_trail);
        try self.a.mov_ri32(.x6, vi);
        try self.a.strb_reg(.x6, .x5, .x2);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.str_u32(.x2, r_ctx, off_nasg);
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

    fn emit_assign_nxt_leaf(
        self: *JitCompiler,
        sc: *const PackedSchema,
        vi: u16,
        dup_cold: ColdKind,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and vi < sc.n_vars and vi < 64);
        assert(sc.nodes[sc.var_roots[vi]].kind == .leaf);
        try self.flush_to_max(1);
        const tos_in = self.tos_depth;
        const bit: u64 = @as(u64, 1) << @intCast(vi);
        try self.a.mov_ri64(.x3, bit);
        try self.a.ldr_u64(.x4, r_ctx, off_nmask);
        try self.a.tst_rr64(.x4, .x3);
        const j_dup = try self.a.b_cond_placeholder(.ne);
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
        const slot_b: i32 = @as(i32, sc.var_slot_start[vi]) * 4;
        try self.a.ldr_u32(.x2, r_cur, slot_b);
        try self.a.cmp_rr32(.x1, .x2);
        const j_same = try self.a.b_cond_placeholder(.eq);
        try self.emit_ensure_nxt_copied();
        try self.a.str_u32(.x1, r_nxtp, slot_b);
        self.a.patch_cond(j_same);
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
            .kind = dup_cold,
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

    fn emit_assign_nxt(self: *JitCompiler, vi: u16, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        const sc = self.schema orelse return self.emit_assign_nxt_unpacked(vi, abs_pc, rel);
        if (vi >= sc.n_vars or vi >= 64 or sc.nodes[sc.var_roots[vi]].kind != .leaf) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        return self.emit_assign_nxt_leaf(sc, vi, .tier_b_action, abs_pc, rel);
    }

    fn emit_fill_cp_header(
        self: *JitCompiler,
        cp_reg: a64.Reg,
        kind: u8,
        alt_pc: u32,
    ) error{OutOfMemory}!void {
        assert(cp_reg != .x9 and cp_reg != .sp_zr);
        assert(self.code.len > 0 and self.tos_depth == 0);
        // Only clobbers x9!
        if (kind == 0) {
            try self.a.strb_u(a64.xzr, cp_reg, cp_off_kind);
        } else {
            try self.a.mov_ri32(.x9, kind);
            try self.a.strb_u(.x9, cp_reg, cp_off_kind);
        }
        try self.a.mov_ri32(.x9, alt_pc);
        try self.a.str_u32(.x9, cp_reg, cp_off_alt);
        try self.a.ldr_u32(.x9, r_ctx, off_nasg);
        try self.a.str_u32(.x9, cp_reg, cp_off_trail);
        try self.a.sub_rr64(.x9, r_sp, r_sbase);
        try self.a.lsr_ri32(.x9, .x9, 2);
        try self.a.strh_u(.x9, cp_reg, cp_off_sp);
        try self.a.ldr_u32(.x9, r_ctx, off_lp);
        try self.a.strh_u(.x9, cp_reg, cp_off_lp);
        try self.a.ldr_u32(.x9, r_ctx, off_bp);
        try self.a.strh_u(.x9, cp_reg, cp_off_bp);
        try self.a.ldr_u32(.x9, r_ctx, off_ep);
        try self.a.strh_u(.x9, cp_reg, cp_off_ep);
        try self.a.ldr_u32(.x9, r_ctx, off_tp);
        try self.a.strh_u(.x9, cp_reg, cp_off_tp);
    }

    fn emit_cp_addr_x1(self: *JitCompiler, cp_idx_reg: a64.Reg) error{OutOfMemory}!void {
        assert(cp_idx_reg != .x1 and cp_idx_reg != .x9 and cp_idx_reg != .x10);
        assert(self.code.len > 0);
        try self.a.mov_ri32(.x9, @intCast(cp_size));
        try self.a.mul64(.x1, cp_idx_reg, .x9);
        try self.a.ldr_u64(.x10, r_ctx, off_vm);
        try self.emit_add_u64_imm(.x10, .x10, vm_off_cps);
        try self.a.add_rr64(.x1, .x1, .x10);
    }

    fn emit_choice_disj(self: *JitCompiler, target_rel: u16, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and target_rel < self.unit_len);
        assert(self.tos_depth == 0);
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.a.cmp_ri32(.x0, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x0);
        try self.emit_fill_cp_header(.x1, 0, self.unit_base + target_rel);
        try self.a.add_ri32(.x0, .x0, 1);
        try self.a.str_u32(.x0, r_ctx, off_cp);
    }

    fn emit_choice_iter_intv(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        j_intv: u32,
    ) error{OutOfMemory}![3]u32 {
        assert(abs_pc < self.code.len and j_intv < self.a.pos());
        assert(self.tos_depth == 0);
        self.a.patch_cond(j_intv);
        try self.a.ldr_u64(.x0, .x8, entry_off_i);
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.ldr_u32(.x3, .x8, entry_off_b);
        try self.a.lsl_ri64(.x3, .x3, 32);
        try self.a.orr_rr64(.x2, .x2, .x3);
        try self.a.cmp_rr64(.x2, .x0);
        const j_empty2 = try self.a.b_cond_placeholder(.lt);
        try self.a.add_ri64(.x3, .x0, 1024);
        try self.a.cmp_ri64(.x3, small_int_count);
        const j_slow = try self.a.b_cond_placeholder(.cs);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.add_ri32(.x4, .x0, small_int_zero);
        try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
        try self.a.str_u32(.x4, .x5, @as(i32, inst.a) * 4);
        try self.a.cmp_rr64(.x0, .x2);
        const j_single = try self.a.b_cond_placeholder(.ge);
        try self.a.ldr_u32(.x5, r_ctx, off_cp);
        try self.a.cmp_ri32(.x5, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x5);
        try self.emit_fill_cp_header(.x1, 2, abs_pc + 1);
        try self.a.mov_ri32(.x9, inst.a);
        try self.a.strh_u(.x9, .x1, cp_off_slot);
        try self.a.strb_u(a64.xzr, .x1, cp_off_arity);
        try self.a.add_ri64(.x0, .x0, 1);
        try self.a.str_u64(.x0, .x1, cp_off_cur_i);
        try self.a.str_u64(.x2, .x1, cp_off_hi_i);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, off_cp);
        self.a.patch_cond(j_single);
        return .{ j_empty2, j_slow, try self.a.b_placeholder() };
    }

    fn emit_choice_iter_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        if (inst.flags != 0 or rel + 1 >= self.unit_len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.mov_rr32(.x6, .x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x2, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x2, tag_interval);
        const j_intv = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x2, tag_set_enum);
        const j2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x2, .x8, entry_off_b);
        const j3 = try self.a.cbnz_placeholder(false, .x2);
        try self.a.ldr_u32(.x3, .x8, entry_off_n);
        const j_empty1 = try self.a.cbz_placeholder(false, .x3);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.ldr_reg32_lsl2(.x4, .x9, .x2);
        try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
        try self.a.str_u32(.x4, .x5, @as(i32, inst.a) * 4);
        try self.a.cmp_ri32(.x3, 1);
        const j_single1 = try self.a.b_cond_placeholder(.ls);
        try self.a.ldr_u32(.x5, r_ctx, off_cp);
        try self.a.cmp_ri32(.x5, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x5);
        try self.emit_fill_cp_header(.x1, 1, abs_pc + 1);
        try self.a.mov_ri32(.x9, inst.a);
        try self.a.strh_u(.x9, .x1, cp_off_slot);
        try self.a.strb_u(a64.xzr, .x1, cp_off_arity);
        try self.a.str_u32(.x6, .x1, cp_off_set_c);
        try self.a.mov_ri32(.x9, 1);
        try self.a.str_u32(.x9, .x1, cp_off_idx);
        try self.a.str_u32(.x3, .x1, cp_off_len);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, off_cp);
        self.a.patch_cond(j_single1);
        const j_done1 = try self.a.b_placeholder();

        const iv = try self.emit_choice_iter_intv(inst, abs_pc, j_intv);
        self.a.patch_cond(j_empty1);
        self.a.patch_cond(iv[0]);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.push_cold_at(.guard_fail, try self.a.b_placeholder(), false, abs_pc, rel);
        self.a.patch_b(j_done1);
        self.a.patch_b(iv[2]);
        for ([_]u32{ j2, j3, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, true, abs_pc, rel);
        }
    }

    const BitsetBounds = struct { lo: u32, hi: u32, single_mask: u32 };

    fn bitset_mask_bounds(
        pc: *const PackedCode,
        sc: *const PackedSchema,
        desc_idx: u16,
    ) BitsetBounds {
        assert(desc_idx < pc.bitset_descs.len and sc.active);
        const desc = pc.bitset_descs[desc_idx];
        const cnt: u32 = sc.var_slot_count[desc.vi];
        if (desc.mask_off == invalid_u16) {
            return .{ .lo = 0, .hi = cnt, .single_mask = 0xFFFF_FFFF };
        }
        const masks = pc.bitset_masks[desc.mask_off..][0..cnt];
        var lo: u32 = cnt;
        var hi: u32 = 0;
        for (masks, 0..) |m, wi| {
            if (m != 0) {
                if (lo == cnt) lo = @intCast(wi);
                hi = @intCast(wi + 1);
            }
        }
        if (lo >= hi) return .{ .lo = 0, .hi = 0, .single_mask = 0 };
        return .{ .lo = lo, .hi = hi, .single_mask = if (lo + 1 == hi) masks[lo] else 0 };
    }

    fn emit_choice_iter_bitset_push_cp(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc + 1 < self.code.len and self.exit_fallback_pos > 0);
        assert(self.tos_depth == 0);
        // Input: w6 = next_bit index.
        try self.a.ldr_u32(.x5, r_ctx, off_cp);
        try self.a.cmp_ri32(.x5, 64);
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
        try self.emit_cp_addr_x1(.x5);
        try self.emit_fill_cp_header(.x1, 3, abs_pc + 1);
        try self.a.mov_ri32(.x9, inst.a);
        try self.a.strh_u(.x9, .x1, cp_off_slot);
        try self.a.strb_u(a64.xzr, .x1, cp_off_arity);
        try self.a.mov_ri32(.x9, inst.b);
        try self.a.str_u32(.x9, .x1, cp_off_set_c);
        try self.a.str_u32(.x6, .x1, cp_off_idx);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, off_cp);
    }

    fn emit_choice_iter_bitset(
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
        const pc = self.pcode orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        if (inst.flags != 0 or rel + 1 >= self.unit_len or inst.b >= pc.bitset_descs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        }
        const desc = pc.bitset_descs[inst.b];
        const univ = sc.bitset_univ_of_var(desc.vi) orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
        const bnd = bitset_mask_bounds(pc, sc, inst.b);
        if (bnd.lo >= bnd.hi) {
            try self.push_cold_at(.guard_fail, try self.a.b_placeholder(), false, abs_pc, rel);
            return;
        }
        if (bnd.lo + 1 == bnd.hi and @as(usize, bnd.lo) * 32 < univ.elems.len) {
            const slot_b: i32 = (@as(i32, sc.var_slot_start[desc.vi]) +
                @as(i32, @intCast(bnd.lo))) * 4;
            try self.a.ldr_u32(.x0, r_cur, slot_b);
            if (bnd.single_mask != 0xFFFF_FFFF) {
                try self.a.mov_ri32(.x9, bnd.single_mask);
                try self.a.and_rr32(.x0, .x0, .x9);
            }
            const j_empty = try self.a.cbz_placeholder(false, .x0);
            try self.push_cold_at(.guard_fail, j_empty, true, abs_pc, rel);
            try self.a.rbit64(.x1, .x0);
            try self.a.clz64(.x1, .x1);
            const eptr = @intFromPtr(univ.elems.ptr) + @as(usize, bnd.lo) * 32 * @sizeOf(ValueId);
            try self.a.mov_ri64(.x8, eptr);
            try self.a.ldr_reg32_lsl2(.x2, .x8, .x1);
            try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
            try self.a.str_u32(.x2, .x5, @as(i32, inst.a) * 4);
            try self.a.sub_ri32(.x3, .x0, 1);
            try self.a.and_rr32(.x0, .x0, .x3);
            const j_single = try self.a.cbz_placeholder(false, .x0);
            try self.a.rbit64(.x6, .x0);
            try self.a.clz64(.x6, .x6);
            if (bnd.lo > 0) try self.emit_add_u32(.x6, .x6, bnd.lo * 32);
            try self.emit_choice_iter_bitset_push_cp(inst, abs_pc);
            self.a.patch_cond(j_single);
            return;
        }
        try self.a.mov_ri32(.x0, inst.b);
        try self.a.mov_ri32(.x1, bnd.lo * 32);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_empty = try self.a.b_cond_placeholder(.mi);
        try self.push_cold_at(.guard_fail, j_empty, true, abs_pc, rel);
        try self.a.ldr_u64(.x5, r_ctx, off_all_loc);
        try self.a.str_u32(.x2, .x5, @as(i32, inst.a) * 4);
        try self.a.add_ri32(.x1, .x0, 1);
        try self.a.mov_ri32(.x0, inst.b);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_single = try self.a.b_cond_placeholder(.mi);
        try self.a.mov_rr32(.x6, .x0);
        try self.emit_choice_iter_bitset_push_cp(inst, abs_pc);
        self.a.patch_cond(j_single);
    }

    fn emit_emit_action_finish(self: *JitCompiler, abs_pc: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and self.exit_action_done_pos > 0);
        assert(self.shared_guard_fail_pos > 0);
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.a.ldr_u32(.x2, r_ctx, off_nvars);
        try self.a.ldr_u64(.x3, r_ctx, off_vm);
        try self.emit_add_u64_imm(.x3, .x3, vm_off_cps);
        try self.a.mov_ri32(.x4, @intCast(cp_size));
        const drop_lp = self.a.pos();
        const j_done = try self.a.cbz_placeholder(false, .x0);
        try self.a.sub_ri32(.x5, .x0, 1);
        try self.a.mul64(.x6, .x5, .x4);
        try self.a.add_rr64(.x6, .x6, .x3);
        try self.a.ldr_u32(.x7, .x6, cp_off_trail);
        try self.a.cmp_rr32(.x2, .x7);
        const j_bt = try self.a.b_cond_placeholder(.ne);
        try self.a.mov_rr32(.x0, .x5);
        try self.a.b_to(drop_lp);
        self.a.patch_cond(j_done);
        try self.a.str_u32(.x0, r_ctx, off_cp);
        try self.a.b_to(self.exit_action_done_pos);
        self.a.patch_cond(j_bt);
        try self.a.str_u32(.x0, r_ctx, off_cp);
        try self.a.mov_ri32(.x1, abs_pc);
        try self.a.b_to(self.shared_guard_fail_pos);
    }

    fn emit_emit_action_enabled(
        self: *JitCompiler,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.exit_epilogue_pos > 0 and self.shared_guard_fail_pos > 0);
        try self.a.ldr_u32(.x0, r_ctx, off_en_mode);
        const j_tb1 = try self.a.cbz_placeholder(false, .x0);
        try self.a.cmp_ri32(.x0, 2);
        const j_plain = try self.a.b_cond_placeholder(.eq);
        try self.a.ldr_u32(.x0, r_ctx, off_nasg);
        try self.a.ldr_u32(.x1, r_ctx, off_nvars);
        try self.a.cmp_rr32(.x0, .x1);
        const j_tb2 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldr_u32(.x0, r_ctx, off_ncopied);
        const j_stut0 = try self.a.cbz_placeholder(false, .x0);
        try self.a.ldr_u32(.x1, r_ctx, off_stride);
        const j_stut1 = try self.a.cbz_placeholder(false, .x1);
        try self.a.mov_ri32(.x2, 0);
        const cmp_lp = self.a.pos();
        try self.a.ldr_reg32_lsl2(.x3, r_cur, .x2);
        try self.a.ldr_reg32_lsl2(.x4, r_nxtp, .x2);
        try self.a.cmp_rr32(.x3, .x4);
        const j_changed = try self.a.b_cond_placeholder(.ne);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.cmp_rr32(.x2, .x1);
        try self.a.b_cond_to(.cc, cmp_lp);
        self.a.patch_cond(j_stut0);
        self.a.patch_cond(j_stut1);
        try self.a.ldr_u32(.x0, r_ctx, off_cp);
        try self.emit_cbz_far(false, .x0, self.exit_action_done_pos);
        try self.a.mov_ri32(.x1, abs_pc);
        try self.a.b_to(self.shared_guard_fail_pos);
        self.a.patch_cond(j_plain);
        self.a.patch_cond(j_changed);
        try self.a.mov_ri32(.x0, rt.out_bool);
        try self.a.str_u32(.x0, r_ctx, off_otag);
        try self.a.mov_ri32(.x0, 1);
        try self.a.str_u32(.x0, r_ctx, off_oval);
        try self.a.b_to(self.exit_epilogue_pos);
        try self.push_cold_at(.tier_b_action, j_tb1, true, abs_pc, rel);
        try self.push_cold_at(.tier_b_action, j_tb2, true, abs_pc, rel);
    }

    fn emit_emit_action(self: *JitCompiler, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_action), abs_pc);
        };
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
        try self.a.ldr_u64(.x8, .x0, al_off_ptr);
        try self.a.add_rr64_sh(.x8, .x8, .x4, .lsl, 2);
        try self.a.ldr_u32(.x9, r_ctx, off_ncopied);
        try self.a.cmp_ri32(.x9, 0);
        try self.a.csel64(.x2, r_cur, r_nxtp, .eq);
        try self.emit_copy_slots_u32(.x8, .x2, sc.total_slots);
        try self.a.str_u64(.x5, .x0, al_off_len);
        try self.a.ldr_u64(.x8, .x1, al_off_ptr);
        try self.a.ldr_u32(.x9, r_ctx, off_actid);
        try self.a.str_reg32_lsl2(.x9, .x8, .x7);
        try self.a.add_ri64(.x7, .x7, 1);
        try self.a.str_u64(.x7, .x1, al_off_len);
        try self.emit_emit_action_finish(abs_pc);
        self.a.patch_cond(j_no_emit);
        try self.emit_emit_action_enabled(abs_pc, rel);
        for ([_]u32{ j_incomp, j_grow1, j_grow2 }) |jp| {
            try self.push_cold_at(.tier_b_action, jp, true, abs_pc, rel);
        }
    }

    // ---------------------------------------------------------------- loops, calls & thunks

    fn emit_call_def_primed(
        self: *JitCompiler,
        def: general_ir.CompiledDef,
        def_id: u16,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(def_id < self.model.rec_defs.len);
        if (def.arity == 0 and def_id < 64) {
            try self.a.ldr_u32(.x0, r_ctx, off_pdepth);
            const j1 = try self.a.cbnz_placeholder(false, .x0);
            try self.a.ldr_u64(.x8, r_ctx, off_vm);
            try self.a.mov_ri32(.x9, vm_off_call0_pmask);
            try self.a.add_rr64(.x10, .x8, .x9);
            try self.a.ldr_u64(.x0, .x10, 0);
            try self.a.mov_ri64(.x1, @as(u64, 1) << @intCast(def_id));
            try self.a.tst_rr64(.x0, .x1);
            const j2 = try self.a.b_cond_placeholder(.eq);
            try self.a.mov_ri32(.x9, vm_off_call0_primed + @as(u32, def_id) * 4);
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
            try self.emit_call_def_memo_probe(def_id, true, abs_pc, rel);
            self.a.patch_b(j_done);
            return;
        }
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }

    fn emit_call_def(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.unit_base + rel == abs_pc);
        try self.flush_tos();
        if (inst.a >= self.model.rec_defs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
        }
        const def = self.model.rec_defs[inst.a];
        if (inst.flags != 0) {
            return self.emit_call_def_primed(def, inst.a, abs_pc, rel);
        }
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
            try self.emit_call_def_memo_probe(inst.a, false, abs_pc, rel);
            self.a.patch_b(j_done);
            return;
        }
        if (def.is_pure) return self.emit_call_def_memo_probe(inst.a, false, abs_pc, rel);
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_call_ret), abs_pc);
    }

    fn emit_call_def_memo_probe(
        self: *JitCompiler,
        def_id: u16,
        primed: bool,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and def_id < self.model.rec_defs.len);
        assert(self.tos_depth == 0);
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, def_id);
        const helper = if (primed)
            @intFromPtr(&rt.jit_try_call_memo_primed)
        else
            @intFromPtr(&rt.jit_try_call_memo);
        try self.a.call_abs(helper);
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
        try self.emit_b_cond_far(.cs, self.exit_fallback_pos);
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
            .quant_init_bitset => try self.emit_quant_init_bitset(inst, abs_pc, rel, true),
            .iter_push_bitset => try self.emit_quant_init_bitset(inst, abs_pc, rel, false),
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
        is_bs: u8,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(is_intv <= 1 and is_bs <= 1 and is_fa <= 1);
        assert(lf_reg != .sp_zr);
        try self.a.mov_ri32(.x9, is_intv);
        try self.a.strb_u(.x9, lf_reg, lf_off_intv);
        try self.a.mov_ri32(.x9, is_bs);
        try self.a.strb_u(.x9, lf_reg, lf_off_bitset);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_pair);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_seq);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_seq_rev);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_fcn_dom);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_rec_dom);
        try self.a.mov_ri32(.x9, is_fa);
        try self.a.strb_u(.x9, lf_reg, lf_off_forall);
        try self.a.strb_u(a64.xzr, lf_reg, lf_off_arity);
    }

    fn emit_loop_empty_exit(
        self: *JitCompiler,
        mode: LoopMode,
        is_fa: u8,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(is_fa <= 1 and self.tos_depth == 0);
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
    }

    fn emit_domain_loop_tuple(
        self: *JitCompiler,
        inst: Inst,
        is_fa: u8,
        j_tup: u32,
    ) error{OutOfMemory}![2]u32 {
        assert(j_tup < self.a.pos() and is_fa <= 1);
        assert(self.tos_depth == 0);
        self.a.patch_cond(j_tup);
        try self.a.ldr_u32(.x2, .x8, entry_off_n);
        const j_empty2 = try self.a.cbz_placeholder(false, .x2);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.mov_ri32(.x4, small_int_zero + 1);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.a.mov_ri64(.x1, 1);
        try self.emit_push_loop_frame_intv(inst.a, is_fa);
        return .{ j_empty2, try self.a.b_placeholder() };
    }

    fn emit_domain_loop_init(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
        is_fa: u8,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(is_fa <= 1 and self.tos_depth == 0);
        try self.a.ldr_u32(.x5, r_ctx, off_lp);
        try self.a.cmp_ri32(.x5, @intCast(general_ir.max_vm_loops));
        const m0 = try self.a.b_cond_placeholder(.cs);
        try self.a.ldr_u32(.x0, r_sp, -4);
        try self.a.mov_rr32(.x6, .x0);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldrb_u(.x1, .x8, entry_off_tag);
        try self.a.cmp_ri32(.x1, tag_tuple);
        const j_tup = try self.a.b_cond_placeholder(.eq);
        try self.a.cmp_ri32(.x1, tag_fcn);
        const m1 = try self.a.b_cond_placeholder(.ne);
        try self.a.ldrb_u(.x1, .x8, entry_off_deep);
        const m2 = try self.a.cbz_placeholder(false, .x1);
        try self.a.ldr_u32(.x2, .x8, entry_off_n);
        const j_empty1 = try self.a.cbz_placeholder(false, .x2);
        try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.a.ldr_u32(.x3, .x8, entry_off_a);
        try self.a.ldr_reg32_lsl2(.x4, .x9, .x3);
        try self.a.str_u32(.x4, r_loc, @as(i32, inst.a) * 4);
        try self.emit_push_loop_frame_set(inst.a, is_fa);
        try self.a.mov_ri32(.x9, 1);
        try self.a.strb_u(.x9, .x3, lf_off_fcn_dom);
        const j_done1 = try self.a.b_placeholder();

        const tup_j = try self.emit_domain_loop_tuple(inst, is_fa, j_tup);
        self.a.patch_cond(j_empty1);
        self.a.patch_cond(tup_j[0]);
        try self.emit_loop_empty_exit(mode, is_fa, inst, abs_pc, rel);
        self.a.patch_b(j_done1);
        self.a.patch_b(tup_j[1]);
        for ([_]u32{ m0, m1, m2 }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, true, abs_pc, rel);
        }
    }

    fn emit_quant_init_bitset(
        self: *JitCompiler,
        inst: Inst,
        abs_pc: u32,
        rel: u32,
        is_quant: bool,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and rel < self.unit_len);
        assert(self.tos_depth == 0);
        const sc = self.schema orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        };
        const pc = self.pcode orelse {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        };
        const is_fa: u8 = if (is_quant) (inst.flags & 1) else 0;
        const arity: u8 = if (is_quant) (inst.flags >> 1) else inst.flags;
        if (arity != 0 or inst.b >= self.unit_len or inst.c >= pc.bitset_descs.len) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        const desc = pc.bitset_descs[inst.c];
        if (sc.bitset_univ_of_var(desc.vi) == null) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        try self.a.ldr_u32(.x5, r_ctx, off_lp);
        try self.a.cmp_ri32(.x5, @intCast(general_ir.max_vm_loops));
        try self.push_cold_at(.tier_b_loop, try self.a.b_cond_placeholder(.cs), true, abs_pc, rel);
        const bnd = bitset_mask_bounds(pc, sc, inst.c);
        if (bnd.lo >= bnd.hi) {
            if (is_quant) {
                try self.a.mov_ri32(.x9, is_fa);
                try self.a.str_u32_post(.x9, r_sp, 4);
            }
            try self.emit_jump_to_rel(rel, inst.b);
            return;
        }
        try self.a.mov_ri32(.x0, inst.c);
        try self.a.mov_ri32(.x1, bnd.lo * 32);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_ne = try self.a.b_cond_placeholder(.pl);
        if (is_quant) {
            try self.a.mov_ri32(.x9, is_fa);
            try self.a.str_u32_post(.x9, r_sp, 4);
        }
        try self.emit_jump_to_rel(rel, inst.b);
        self.a.patch_cond(j_ne);
        try self.a.str_u32(.x2, r_loc, @as(i32, inst.a) * 4);
        try self.a.mov_ri32(.x9, @intCast(lf_size));
        try self.a.mul64(.x3, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, off_loops);
        try self.a.add_rr64(.x3, .x3, .x4);
        try self.emit_zero_lf_flags(.x3, 0, 1, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, off_lbase);
        try self.emit_add_u32(.x9, .x9, inst.a);
        try self.a.strh_u(.x9, .x3, lf_off_slot);
        try self.a.mov_ri32(.x9, inst.c);
        try self.a.str_u32(.x9, .x3, lf_off_set_c);
        try self.a.str_u32(.x0, .x3, lf_off_idx);
        try self.a.add_ri32(.x5, .x5, 1);
        try self.a.str_u32(.x5, r_ctx, off_lp);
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
        const is_dom = (inst.flags & domain_loop_flag) != 0;
        const is_fa: u8 = if (mode == .quant) (inst.flags & 1) else 0;
        const raw_f: u8 = inst.flags & ~domain_loop_flag;
        const arity: u8 = if (mode == .quant) (raw_f >> 1) else raw_f;
        if (arity != 0 or (mode != .choose and inst.b >= self.unit_len)) {
            return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_loop), abs_pc);
        }
        if (is_dom) return self.emit_domain_loop_init(inst, abs_pc, rel, mode, is_fa);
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
        try self.emit_loop_empty_exit(mode, is_fa, inst, abs_pc, rel);
        self.a.patch_b(j_done1);
        self.a.patch_b(iv[2]);
        for ([_]u32{ m0, m1, m2, iv[1] }) |jp| {
            try self.push_cold_at(.tier_b_loop, jp, true, abs_pc, rel);
        }
    }

    fn emit_push_loop_frame_set(self: *JitCompiler, slot: u16, is_fa: u8) error{OutOfMemory}!void {
        assert(is_fa <= 1 and self.code.len > 0);
        assert(self.tos_depth == 0);
        // x5 = lp, x6 = set_c, x2 = len. Returns x3 = &loops[lp].
        try self.a.mov_ri32(.x9, @intCast(lf_size));
        try self.a.mul64(.x3, .x5, .x9);
        try self.a.ldr_u64(.x4, r_ctx, off_loops);
        try self.a.add_rr64(.x3, .x3, .x4);
        try self.emit_zero_lf_flags(.x3, 0, 0, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, off_lbase);
        try self.emit_add_u32(.x9, .x9, slot);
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
        try self.emit_zero_lf_flags(.x3, 1, 0, is_fa);
        try self.a.ldr_u32(.x9, r_ctx, off_lbase);
        try self.emit_add_u32(.x9, .x9, slot);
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
        try self.emit_quant_next_advance(loop_target, abs_pc, rel, mode);
    }

    fn emit_quant_next_tail(
        self: *JitCompiler,
        loop_target: u32,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
        j_intv: u32,
        j_bs: u32,
        j_done1: u32,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and loop_target < self.unit_len);
        assert(self.tos_depth == 0 and self.shared_next_bitset_pos > 0);
        const pop_more = mode == .quant or mode == .choose;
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

        self.a.patch_cond(j_bs);
        try self.a.ldr_u32(.x0, .x6, lf_off_set_c);
        try self.a.ldr_u32(.x1, .x6, lf_off_idx);
        try self.a.add_ri32(.x1, .x1, 1);
        try self.a.bl_to(self.shared_next_bitset_pos);
        try self.a.cmp_ri32(.x0, 0);
        const j_bs_done = try self.a.b_cond_placeholder(.mi);
        try self.a.str_u32(.x0, .x6, lf_off_idx);
        try self.a.ldrh_u(.x3, .x6, lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x2, .x4, .x3);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.emit_jump_to_rel(rel, loop_target);

        self.a.patch_cond(j_done1);
        self.a.patch_cond(j_done2);
        self.a.patch_cond(j_bs_done);
        try self.a.str_u32(.x5, r_ctx, off_lp);
        if (mode == .quant) {
            try self.a.ldrb_u(.x0, .x6, lf_off_forall);
            try self.a.str_u32(.x0, r_sp, -4);
        } else if (mode == .choose) {
            try self.push_cold_at(.eval_failed, try self.a.b_placeholder(), false, abs_pc, rel);
        }
        try self.push_cold_at(.tier_b_loop, m1, true, abs_pc, rel);
    }

    fn emit_quant_next_advance(
        self: *JitCompiler,
        loop_target: u32,
        abs_pc: u32,
        rel: u32,
        mode: LoopMode,
    ) error{OutOfMemory}!void {
        assert(abs_pc < self.code.len and loop_target < self.unit_len);
        assert(self.tos_depth == 0);
        const pop_more = mode == .quant or mode == .choose;
        try self.a.ldrb_u(.x1, .x6, lf_off_arity);
        const j_ar = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldrb_u(.x1, .x6, lf_off_bitset);
        const j_bs = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldrb_u(.x1, .x6, lf_off_intv);
        const j_intv = try self.a.cbnz_placeholder(false, .x1);
        try self.a.ldrb_u(.x1, .x6, lf_off_seq);
        try self.a.ldrb_u(.x2, .x6, lf_off_rec_dom);
        try self.a.orr_rr32(.x1, .x1, .x2);
        const j_oth = try self.a.cbnz_placeholder(false, .x1);
        // Set enum / pair / fcn_dom advance:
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
        try self.a.ldrb_u(.x2, .x6, lf_off_pair);
        const j_np = try self.a.cbz_placeholder(false, .x2);
        try self.emit_resolve_entry_x8_ids_x9();
        try self.a.ldr_u32(.x2, .x8, entry_off_a);
        try self.a.add_ri32(.x2, .x2, 1);
        try self.a.ldr_reg32_lsl2(.x0, .x9, .x2);
        self.a.patch_cond(j_np);
        try self.a.ldrh_u(.x3, .x6, lf_off_slot);
        try self.a.ldr_u64(.x4, r_ctx, off_all_loc);
        try self.a.str_reg32_lsl2(.x0, .x4, .x3);
        if (pop_more) try self.a.sub_ri64(r_sp, r_sp, 4);
        try self.emit_jump_to_rel(rel, loop_target);

        try self.emit_quant_next_tail(loop_target, abs_pc, rel, mode, j_intv, j_bs, j_done1);
        try self.push_cold_at(.tier_b_loop, j_ar, true, abs_pc, rel);
        try self.push_cold_at(.tier_b_loop, j_oth, true, abs_pc, rel);
    }

    // ---------------------------------------------------------------- cold stubs

    fn emit_cold_stubs(self: *JitCompiler) error{OutOfMemory}!void {
        assert(self.exit_epilogue_pos > 0 and self.shared_guard_fail_pos > 0);
        assert(self.code.len > 0);
        var ci: usize = 0;
        while (ci < self.colds.items.len) : (ci += 1) {
            const cs = self.colds.items[ci];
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
                try self.a.mov_rr32(.x0, .x0);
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
            else => try self.emit_one_cold_rest(cs),
        }
    }

    fn emit_one_cold_rest(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2 and cs.tos_out <= 2);
        switch (cs.kind) {
            .tier_a_eq_push,
            .tier_a_load_var,
            .tier_a_stack_misc,
            .tier_a_field,
            .tier_a_apply1,
            .tier_a_mem,
            => try self.emit_one_cold_tier_a_val(cs),
            .tier_a_intern_ev,
            .tier_a_intern_ev_rec,
            .tier_a_intern_assign,
            .tier_a_intern_assign_rec,
            => try self.emit_one_cold_intern(cs),
            .tier_b_except, .tier_b_action, .tier_b_loop, .tier_b_call_ret => {
                try self.emit_one_cold_tier_b(cs);
            },
            else => try self.emit_one_cold_fused(cs),
        }
    }

    fn emit_one_cold_tier_a_val(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and cs.resume_pos > 0);
        assert(cs.tos_in <= 2 and cs.tos_out <= 2);
        try self.emit_flush_tos_exact(cs.tos_in);
        switch (cs.kind) {
            .tier_a_eq_push => {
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
            },
            .tier_a_load_var, .tier_a_stack_misc => {
                try self.a.str_u64(r_sp, r_ctx, off_sp);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri64(.x1, cs.aux);
                const faddr: usize = if (cs.kind == .tier_a_load_var)
                    @intFromPtr(&rt.jit_op_load_var)
                else
                    @intFromPtr(&rt.jit_op_stack_misc);
                try self.a.call_abs(faddr);
                try self.emit_check_u32_err(cs.abs_pc);
            },
            .tier_a_field => {
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -4);
                try self.a.mov_ri32(.x2, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_field_access));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.str_u32(.x0, r_sp, -4);
            },
            .tier_a_apply1 => {
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -8);
                try self.a.ldr_u32(.x2, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_fcn_apply1));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.str_u32(.x0, r_sp, -4);
            },
            .tier_a_mem => {
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, @intCast(cs.aux));
                try self.a.ldr_u32(.x2, r_sp, -8);
                try self.a.ldr_u32(.x3, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_membership));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.str_u32(.x0, r_sp, -4);
            },
            else => unreachable,
        }
        try self.emit_reload_tos_exact(cs.tos_out);
        try self.a.b_to(cs.resume_pos);
    }

    fn emit_one_cold_fused(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and cs.tos_in <= 2);
        assert(self.code.len > 0);
        switch (cs.kind) {
            .fused_add_const_slow => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, cs.aux2);
                try self.a.ldr_u32(.x2, r_sp, -4);
                try self.a.mov_ri32(.x3, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.str_u32(.x0, r_sp, -4);
                try self.emit_reload_tos_exact(cs.tos_out);
                try self.a.b_to(cs.resume_pos);
            },
            .fused_cmp_slow => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, @intCast(cs.aux));
                try self.a.ldr_u32(.x2, r_sp, -8);
                try self.a.ldr_u32(.x3, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 8);
                try self.a.cmp_ri32(.x0, cs.aux3);
                try self.emit_b_cond_far(.eq, cs.aux2);
                try self.a.b_to(cs.resume_pos);
            },
            .fused_cmp_const_slow => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.mov_ri32(.x1, @truncate(cs.aux));
                try self.a.ldr_u32(.x2, r_sp, -4);
                try self.a.mov_ri32(.x3, @truncate(cs.aux >> 32));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_arith_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.a.cmp_ri32(.x0, cs.aux3);
                try self.emit_b_cond_far(.eq, cs.aux2);
                try self.a.b_to(cs.resume_pos);
            },
            .fused_eq_slow => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -8);
                try self.a.ldr_u32(.x2, r_sp, -4);
                try self.a.call_abs(@intFromPtr(&rt.jit_op_eq_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 8);
                try self.emit_cbnz_far(false, .x0, cs.resume_pos);
                try self.a.b_to(cs.aux2);
            },
            .fused_eq_const_slow => {
                try self.emit_flush_tos_exact(cs.tos_in);
                try self.a.mov_rr64(.x0, r_ctx);
                try self.a.ldr_u32(.x1, r_sp, -4);
                try self.a.mov_ri32(.x2, @intCast(cs.aux));
                try self.a.call_abs(@intFromPtr(&rt.jit_op_eq_slow));
                try self.emit_check_u64_err(cs.abs_pc);
                try self.a.sub_ri64(r_sp, r_sp, 4);
                try self.emit_cbnz_far(false, .x0, cs.resume_pos);
                try self.a.b_to(cs.aux2);
            },
            else => unreachable,
        }
    }

    fn emit_one_cold_intern(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and cs.resume_pos > 0);
        assert(cs.tos_in <= 1);
        const is_rec = cs.kind == .tier_a_intern_ev_rec or cs.kind == .tier_a_intern_assign_rec;
        if (!is_rec and cs.tos_in == 1) {
            try self.a.mov_rr32(.x1, r_tos0);
        } else {
            const stk_off: i32 = if (is_rec) @bitCast(@as(u32, @truncate(cs.aux))) else -4;
            try self.a.ldr_u32(.x1, r_sp, stk_off);
        }
        if (cs.kind == .tier_a_intern_ev or cs.kind == .tier_a_intern_ev_rec) {
            try self.emit_load_ev_meta_x7();
            try self.a.ldrh_u(.x2, .x7, ev_rel_var);
        } else {
            const vi: u32 = if (cs.kind == .tier_a_intern_assign_rec) cs.aux2 else @intCast(cs.aux);
            try self.a.mov_ri32(.x2, vi);
        }
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.call_abs(@intFromPtr(&rt.jit_intern_leaf));
        try self.emit_check_u64_err(cs.abs_pc);
        try self.a.ldr_u64(r_gleaf, r_ctx, off_gleaf);
        try self.a.mov_rr32(.x1, .x0);
        if (cs.kind == .tier_a_intern_ev_rec) {
            try self.emit_load_ev_meta_x7();
            try self.a.ldrh_u(.x2, .x7, ev_rel_slots + @as(i32, @intCast(cs.aux2)) * 2);
            try self.a.ldr_u64(.x8, r_ctx, off_ev_dst);
            try self.a.add_rr64_sh(.x8, .x8, .x2, .lsl, 2);
        } else if (cs.kind == .tier_a_intern_assign_rec) {
            try self.emit_add_u64_imm(.x8, r_nxtp, cs.aux3);
        }
        try self.a.b_to(cs.resume_pos);
    }

    fn emit_one_cold_tier_b(self: *JitCompiler, cs: ColdStub) error{OutOfMemory}!void {
        assert(cs.abs_pc < self.code.len and self.exit_epilogue_pos > 0);
        assert(cs.tos_in <= 2);
        try self.emit_flush_tos_exact(cs.tos_in);
        try self.a.str_u64(r_sp, r_ctx, off_sp);
        try self.a.mov_rr64(.x0, r_ctx);
        try self.a.mov_ri32(.x1, cs.abs_pc);
        const faddr: usize = switch (cs.kind) {
            .tier_b_except => @intFromPtr(&rt.jit_op_except),
            .tier_b_action => @intFromPtr(&rt.jit_op_action),
            .tier_b_loop => @intFromPtr(&rt.jit_op_loop),
            .tier_b_call_ret => @intFromPtr(&rt.jit_op_call_ret),
            else => unreachable,
        };
        try self.a.call_abs(faddr);
        try self.emit_load_pinned();
        try self.emit_cbz_far(true, .x0, self.exit_epilogue_pos);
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
        var cnt: u32 = sc.var_slot_count[d.vi];
        if (d.mask_off != invalid_u16) {
            const masks = pc.bitset_masks[d.mask_off..][0..cnt];
            while (cnt > 0 and masks[cnt - 1] == 0) cnt -= 1;
        }
        out[i] = .{
            .elems_ptr = if (univ) |u| @intFromPtr(u.elems.ptr) else 0,
            .mask_ptr = if (d.mask_off != invalid_u16)
                @intFromPtr(&pc.bitset_masks[d.mask_off])
            else
                0,
            .slot_start = sc.var_slot_start[d.vi],
            .slot_count = cnt,
            .is_nxt = @intFromBool(d.is_nxt),
        };
    }
    return out;
}
