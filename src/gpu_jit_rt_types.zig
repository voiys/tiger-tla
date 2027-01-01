//! Shared constants, symmetry plan (`JitSym`), `ExecCtx`, and `JitProg` for the GPU-IR JIT runtime.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const rt_sym_lower = @import("gpu_jit_rt_sym_lower.zig");
const rt_work = @import("gpu_jit_rt_work.zig");

const lower_gpu_sym_perm = rt_sym_lower.lower_gpu_sym_perm;
const rehash_entry = rt_work.rehash_entry;
const seed_entry = rt_work.seed_entry;
const work_entry = rt_work.work_entry;

pub const is_wasm_or_freestanding: bool = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;
pub const page_size: usize = std.heap.page_size_min;
pub const supported: bool = (builtin.target.cpu.arch == .x86_64 and
    builtin.target.os.tag == .linux) or
    (builtin.target.cpu.arch == .aarch64 and
        (builtin.target.os.tag == .macos or builtin.target.os.tag == .linux));

pub const ring_cap: usize = 64;
pub const ring_mask: usize = ring_cap - 1;
pub const drain_step: usize = 16;
pub const topk: u64 = @as(u64, 1) << 63;
pub const emptyk: u64 = 0;
pub const busyk: u64 = 1;

/// Maximum non-identity permutations in small-group packed symmetry (`|G| = 1 + 23 = 24`).
pub const max_sym_perms: u32 = 23;

pub const SymPermRange = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const SymInstr = union(enum) {
    copy_field: struct { src_off: u16, dst_off: u16, width: u8 },
    map_enum: struct {
        src_off: u16,
        dst_off: u16,
        width: u8,
        table_start: u32,
        domain_len: u16,
    },
    map_subset: struct {
        src_off: u16,
        len: u8,
        map_start: u32,
    },
    map_wide_subset: struct {
        src_off: u16,
        len: u16,
        map_start: u32,
    },
    map_seq: struct {
        src_len_off: u16,
        dst_len_off: u16,
        len_width: u8,
        capacity: u16,
        stride: u16,
        body_start: u32,
        body_len: u16,
    },
};

/// Precomputed packed-word symmetry action plan for small groups (`|G| <= 24`).
/// Exact lexicographic minimum across all `g \in G` — never a lossy hash.
pub const JitSym = struct {
    perm_count: u8,
    perm_inv: [max_sym_perms][8]u64,
    perm_ranges: [max_sym_perms]SymPermRange,
    instrs: []const SymInstr,
    seq_body: []const SymInstr,
    maps: []const u16,

    pub fn deinit(self: *JitSym, gpa: Allocator) void {
        assert(self.perm_count >= 1);
        assert(self.perm_count <= max_sym_perms);
        assert(self.instrs.len > 0);
        gpa.free(self.instrs);
        if (self.seq_body.len > 0) gpa.free(self.seq_body);
        if (self.maps.len > 0) gpa.free(self.maps);
        self.* = undefined;
    }

    pub fn gpu_sym_supported(sym: gpu_ir.GpuSymmetrySpec) bool {
        assert(sym.maps.len <= std.math.maxInt(u32));
        assert(sym.ops.len <= std.math.maxInt(u32));
        if (sym.perm_count == 0 or sym.perm_count > max_sym_perms) return false;
        if (sym.ops.len == 0) return false;
        return true;
    }

    pub fn from_gpu_sym(
        gpa: Allocator,
        total_bits: u32,
        sym: gpu_ir.GpuSymmetrySpec,
    ) error{ OutOfMemory, Unsupported }!JitSym {
        assert(total_bits < 512);
        if (total_bits == 0 or !gpu_sym_supported(sym)) return error.Unsupported;
        var instrs: std.ArrayList(SymInstr) = .empty;
        errdefer instrs.deinit(gpa);
        var seq_body: std.ArrayList(SymInstr) = .empty;
        errdefer seq_body.deinit(gpa);
        var maps: std.ArrayList(u16) = .empty;
        errdefer maps.deinit(gpa);
        var perm_inv: [max_sym_perms][8]u64 = @splat(@splat(0));
        var perm_ranges: [max_sym_perms]SymPermRange = @splat(.{});
        for (0..sym.perm_count) |p| {
            perm_inv[p] = sym.invariant_mask;
            const start: u32 = @intCast(instrs.items.len);
            try lower_gpu_sym_perm(gpa, sym, @intCast(p), &perm_inv[p], &instrs, &seq_body, &maps);
            perm_ranges[p] = .{
                .start = start,
                .len = @as(u32, @intCast(instrs.items.len)) - start,
            };
        }
        if (instrs.items.len == 0) return error.Unsupported;
        const owned_instrs = try instrs.toOwnedSlice(gpa);
        errdefer gpa.free(owned_instrs);
        const owned_seq = try seq_body.toOwnedSlice(gpa);
        errdefer gpa.free(owned_seq);
        const owned_maps = try maps.toOwnedSlice(gpa);
        return .{
            .perm_count = @intCast(sym.perm_count),
            .perm_inv = perm_inv,
            .perm_ranges = perm_ranges,
            .instrs = owned_instrs,
            .seq_body = owned_seq,
            .maps = owned_maps,
        };
    }
};

pub const ExpandFn = *const fn (ctx: *ExecCtx) callconv(.c) c_int;
pub const BatchFn = *const fn (
    ctx: *ExecCtx,
    lo: u64,
    hi: u64,
    out_status: *c_int,
) callconv(.c) u64;
pub const SymCanonFn = *const fn (
    state: [*]const u64,
    out: [*]u64,
    maps: [*]const u16,
) callconv(.c) u32;
pub const PredFn = *const fn (
    ctx: *ExecCtx,
    cur: [*]const u64,
    nx: ?[*]const u64,
    out_ok: *u32,
) callconv(.c) c_int;

pub const ExecCtx = extern struct {
    sh: *aot.Shared,
    w: *aot.Worker,
    jp: *const JitProg,
    cur: [*]const u64,
    emitted: u32 = 0,
    fresh: u32 = 0,
    wid: u32 = 0,
    single_worker: u32 = 0,
    os: [8]u64 = @splat(0),
    oa: [8]u64 = @splat(0),
    locals: [16]u64 = @splat(0),
    lm: u64 = 0,
    lg: u64 = 0,
    atv: u64 = 0,
    ath: u32 = 0,
    emit_count: u32 = 0,
    pend_head: u32 = 0,
    pend_tail: u32 = 0,
    st_head: u32 = 0,
    st_tail: u32 = 0,
    cur_st_slot: u32 = 0,
    bail_slot: u32 = 0,
    pend_st: [ring_cap * 8]u64 = undefined,
    pend_h: [ring_cap]u64 = undefined,
    pend_h2: [ring_cap]u64 = undefined,
    pend_im: [ring_cap]u64 = undefined,
    pend_sid: [ring_cap]u8 = undefined,
    st_cur: [ring_cap][*]const u64 = undefined,
    st_fresh: [ring_cap]u32 = undefined,
    st_rem: [ring_cap]u32 = undefined,
    st_done: [ring_cap]u8 = undefined,
    pend_key: [ring_cap * 8]u64 = undefined,
    scratch_out: u64 = 0,
    inv_ok: u32 = 0,
    cur_seg_id: u32 = 0,
    st_u32_buf: [ring_cap]u64 = @splat(0),
    filt_cache_ptr: ?[*]u64 = null,
    filt_cache_mask: u32 = 0,
    filt_cache_pad: u32 = 0,
};

/// Only native multiword tables can use padding as a hash filter. WASM emits its own probes.
pub fn last_lane_mask(lanes: u8, bits: u32) u64 {
    assert(std.math.isPowerOfTwo(lanes));
    assert(lanes <= 8);
    assert(bits < @as(u32, lanes) * 64);
    if (lanes == 1) return ~topk;
    const used = bits -| (@as(u32, lanes - 1) * 64);
    return if (used >= 63) ~topk else (@as(u64, 1) << @intCast(used)) - 1;
}

pub const JitProg = struct {
    code_ptr: ?[*]align(page_size) u8 = null,
    code_len: usize = 0,
    is_wasm_jit: bool = false,
    prog: *const GpuProgram,
    lanes: u8,
    expand_fn: ExpandFn,
    batch_fn: ?BatchFn = null,
    inv_fns: []const PredFn = &.{},
    cons_fn: ?PredFn = null,
    dom_fn: ?PredFn = null,
    impl_fns: []const PredFn = &.{},
    impl_init_fns: []const PredFn = &.{},
    sym: ?JitSym = null,
    sym_fn: ?SymCanonFn = null,

    pub fn deinit(self: *JitProg, gpa: Allocator) void {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        assert(self.code_len % page_size == 0);
        if (comptime supported) {
            if (!self.is_wasm_jit) {
                if (self.code_ptr) |ptr| {
                    if (comptime builtin.target.os.tag == .macos) {
                        _ = std.c.munmap(ptr, self.code_len);
                    } else {
                        _ = std.os.linux.munmap(ptr, self.code_len);
                    }
                }
            }
        }
        if (self.inv_fns.len > 0) gpa.free(self.inv_fns);
        if (self.impl_fns.len > 0) gpa.free(self.impl_fns);
        if (self.impl_init_fns.len > 0) gpa.free(self.impl_init_fns);
        if (self.sym) |*s| s.deinit(gpa);
        self.* = undefined;
    }

    pub fn make_library(self: *const JitProg) aot.Library {
        assert(self.lanes >= 1);
        assert(self.lanes <= 8);
        assert(self.code_ptr != null or self.is_wasm_jit);
        const native = !self.is_wasm_jit and
            builtin.target.cpu.arch != .wasm32 and
            builtin.target.os.tag != .freestanding;
        return .{
            .work = work_entry,
            .seed = seed_entry,
            .rehash = rehash_entry,
            .tab_last_mask = if (self.is_wasm_jit)
                ~topk
            else
                last_lane_mask(self.lanes, self.prog.total_bits),
            .lanes = self.lanes,
            .total_bits = self.prog.total_bits,
            .use_compact_tab = native,
            .compact_front_u32 = native and self.prog.word_kind == .w32,
            .has_valid_prog = native,
        };
    }
};
