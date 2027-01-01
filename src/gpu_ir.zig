//! Portable GPU Bit-Packed BFS IR (`GpuProgram`) lowered by `gpu_lower.zig`.
//!
//! All state words, rules, guards, bytecode tapes, sequence/function tables, and invariant
//! specs are stored in flat, pointer-free arena-backed arrays suitable for direct emission
//! to Apple Silicon Metal Shading Language (MSL 3.1), CUDA C++ / NVRTC, and pure-Zig GPU
//! simulation (`gpu_sim.zig`).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const gpu_lower = @import("gpu_lower.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const module_loader = @import("module_loader.zig");
const parser = @import("parser.zig");
const plan = @import("plan.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;

pub const WordKind = ir.WordKind;
pub const WordVal = [8]u64;
pub const word_zero: WordVal = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
pub const no_action: u32 = std.math.maxInt(u32);
pub const all_invariants: u64 = ir.all_invariants;
pub const no_except_key: u64 = ir.no_except_key;
pub const max_init_states: usize = plan.GpuThresholds.max_init_states;

pub const LowerError = error{
    GpuUnsupported,
    OutOfMemory,
};

pub const LowerDiag = struct {
    reason: []const u8 = "",
};

pub fn kind_bits(kind: WordKind) u32 {
    comptime assert(@bitSizeOf(u32) == 32);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    return @as(u32, 32) << @backingInt(kind);
}

pub fn kind_lanes(kind: WordKind) u8 {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const lanes: u8 = switch (kind) {
        .w32, .w64 => 1,
        .w128 => 2,
        .w256 => 4,
        .w512 => 8,
    };
    assert(lanes >= 1);
    assert(lanes <= 8);
    return lanes;
}

pub fn word_empty(kind: WordKind) WordVal {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    var out = word_zero;
    if (kind == .w32) {
        out[0] = std.math.maxInt(u32);
    } else {
        const lanes = kind_lanes(kind);
        for (0..lanes) |i| out[i] = std.math.maxInt(u64);
    }
    assert(out[0] != 0);
    return out;
}

pub fn word_low_mask(kind: WordKind, width: u32) WordVal {
    const bits = kind_bits(kind);
    assert(width <= bits);
    assert(bits <= 512);
    var out = word_zero;
    var off: u32 = 0;
    while (off < width) : (off += 64) {
        const chunk = @min(width - off, 64);
        out[off / 64] = ir.mask64(chunk);
    }
    return out;
}

pub fn word_eql(kind: WordKind, a: WordVal, b: WordVal) bool {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    if (kind == .w32) {
        assert((a[0] >> 32) == 0);
        assert((b[0] >> 32) == 0);
        return @as(u32, @truncate(a[0])) == @as(u32, @truncate(b[0]));
    }
    return std.mem.eql(u64, a[0..lanes], b[0..lanes]);
}

pub fn word_less_than(kind: WordKind, a: WordVal, b: WordVal) bool {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    if (kind == .w32) {
        assert((a[0] >> 32) == 0);
        assert((b[0] >> 32) == 0);
        return @as(u32, @truncate(a[0])) < @as(u32, @truncate(b[0]));
    }
    var lane: usize = lanes;
    while (lane > 0) {
        lane -= 1;
        if (a[lane] != b[lane]) return a[lane] < b[lane];
    }
    return false;
}

fn word_bin_op(kind: WordKind, a: WordVal, b: WordVal, comptime op: u8) WordVal {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    var out = word_zero;
    for (0..lanes) |i| out[i] = switch (op) {
        '&' => a[i] & b[i],
        '|' => a[i] | b[i],
        '~' => ~a[i],
        else => comptime unreachable,
    };
    if (kind == .w32) out[0] &= std.math.maxInt(u32);
    assert(kind != .w32 or (out[0] >> 32) == 0);
    return out;
}

pub fn word_and(kind: WordKind, a: WordVal, b: WordVal) WordVal {
    return word_bin_op(kind, a, b, '&');
}

pub fn word_or(kind: WordKind, a: WordVal, b: WordVal) WordVal {
    return word_bin_op(kind, a, b, '|');
}

pub fn word_not(kind: WordKind, a: WordVal) WordVal {
    return word_bin_op(kind, a, word_zero, '~');
}

pub fn word_get_field(kind: WordKind, value_: WordVal, offset: u32, width: u32) u64 {
    const bits = kind_bits(kind);
    assert(width <= 64);
    assert(offset <= bits);
    assert(width <= bits - offset);
    if (width == 0) return 0;
    const lane = offset / 64;
    const shift: u6 = @truncate(offset);
    var raw = value_[lane] >> shift;
    if (@as(u32, shift) + width > 64) {
        raw |= value_[lane + 1] << @intCast(64 - @as(u32, shift));
    }
    return raw & ir.mask64(width);
}

pub fn word_set_field(kind: WordKind, value_: WordVal, offset: u32, width: u32, raw: u64) WordVal {
    const bits = kind_bits(kind);
    assert(width <= 64);
    assert(offset <= bits);
    assert(width <= bits - offset);
    assert(raw & ~ir.mask64(width) == 0);
    if (width == 0) return value_;
    var next = value_;
    const lane = offset / 64;
    const shift: u6 = @truncate(offset);
    next[lane] = (value_[lane] & ~(ir.mask64(width) << shift)) | (raw << shift);
    if (@as(u32, shift) + width > 64) {
        const remaining: u6 = @intCast(64 - @as(u32, shift));
        const high_mask = ir.mask64(width - remaining);
        next[lane + 1] = (value_[lane + 1] & ~high_mask) | (raw >> remaining);
    }
    if (kind == .w32) next[0] &= std.math.maxInt(u32);
    return next;
}

pub fn word_test_bit(kind: WordKind, value_: WordVal, bit: u32) bool {
    assert(bit < kind_bits(kind));
    const raw = word_get_field(kind, value_, bit, 1);
    assert(raw <= 1);
    return raw != 0;
}

pub fn word_set_bit(kind: WordKind, value_: WordVal, bit: u32) WordVal {
    assert(bit < kind_bits(kind));
    const out = word_set_field(kind, value_, bit, 1, 1);
    assert(word_test_bit(kind, out, bit));
    return out;
}

pub fn word_clear_bit(kind: WordKind, value_: WordVal, bit: u32) WordVal {
    assert(bit < kind_bits(kind));
    const out = word_set_field(kind, value_, bit, 1, 0);
    assert(!word_test_bit(kind, out, bit));
    return out;
}

pub fn word_popcount(kind: WordKind, value_: WordVal, mask: WordVal) u32 {
    const masked = word_and(kind, value_, mask);
    const lanes = kind_lanes(kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    var count: u32 = 0;
    for (0..lanes) |i| count += @popCount(masked[i]);
    assert(count <= kind_bits(kind));
    return count;
}

/// Mixes the active lanes of a word with `ir.mix64` / `ir.mix_words`.
pub fn word_mix64(kind: WordKind, value_: WordVal) u64 {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    assert(kind_lanes(kind) <= 8);
    return switch (kind) {
        .w32 => ir.mix64(@as(u32, @truncate(value_[0]))),
        .w64 => ir.mix64(value_[0]),
        .w128 => ir.mix_words(value_[0..2]),
        .w256 => ir.mix_words(value_[0..4]),
        .w512 => ir.mix_words(value_[0..8]),
    };
}

/// Folds `word_mix64` down to 32 bits.
pub fn word_hash32(kind: WordKind, value_: WordVal) u32 {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const mixed = word_mix64(kind, value_);
    const folded: u32 = @truncate(mixed ^ (mixed >> 32));
    assert(kind_bits(kind) >= 32);
    return folded;
}

// =========================================================================
// GPU Hash Table Layout Specification
// =========================================================================

pub const HashStrategy = enum(u8) {
    /// Open-addressing table of `atomic_uint` storing exact 32-bit state (`empty = 0xFFFFFFFF`).
    exact_u32,
    /// Open-addressing table of `atomic_ulong` storing exact 64-bit state (`empty = ~0ULL`).
    exact_u64,
    /// Lock-free 62-bit fingerprint tag (`0=empty, 1=writing, 2=ready`) + exact multi-word slot.
    fp64_verify_slot,
};

pub const HashLayout = struct {
    strategy: HashStrategy,
    word_kind: WordKind,
    slot_bytes: u32,
    tag_bytes: u32,
    empty_sentinel: u64,
    threadgroup_stage_cap: u32 = plan.GpuThresholds.threadgroup_stage_cap,
    max_probe: u32 = plan.GpuThresholds.max_probe,

    pub fn for_word_kind(kind: WordKind) HashLayout {
        assert(@backingInt(kind) <= @backingInt(WordKind.w512));
        const strategy: HashStrategy = switch (kind) {
            .w32 => .exact_u32,
            .w64 => .exact_u64,
            .w128, .w256, .w512 => .fp64_verify_slot,
        };
        const layout: HashLayout = .{
            .strategy = strategy,
            .word_kind = kind,
            .slot_bytes = kind_bits(kind) / 8,
            .tag_bytes = if (strategy == .fp64_verify_slot) 8 else 0,
            .empty_sentinel = switch (kind) {
                .w32 => std.math.maxInt(u32),
                .w64 => std.math.maxInt(u64),
                .w128, .w256, .w512 => 0,
            },
        };
        assert(layout.slot_bytes == kind_bits(kind) / 8);
        return layout;
    }
};

// =========================================================================
// Flat GPU Transition, Predicate, and Invariant IR
// =========================================================================

pub const VarInfo = struct {
    name: []const u8,
    offset: u16,
    width: u16,
};

pub const GpuMaskTest = struct {
    mask: WordVal,
    value: WordVal,
    negate: bool = false,
};

pub const GpuPredTest = union(enum) {
    mask: GpuMaskTest,
    limit: ir.FieldLimit,
    relation: ir.FieldRelation,
    membership: ir.FieldMembership,
};

pub const GpuPredOp = union(enum) {
    test_: GpuPredTest,
    constant: bool,
    not,
    and_,
    or_,
    implies,
};

pub const GpuRejectTable = struct {
    offset: u16,
    width: u8,
    rejects: ir.Range,
};

pub const GpuFastPred = union(enum) {
    constant: bool,
    test_: GpuPredTest,
    program: ir.Range,
    reject_patterns: ir.Range,
    reject_table: GpuRejectTable,
};

pub const GpuBitRule = struct {
    guard_mask: WordVal,
    guard_val: WordVal,
    write_keep: WordVal,
    write_set: WordVal,
    check_inv_mask: u64,
    action_id: u32,
};

pub const GpuFieldUpdate = struct {
    field: ir.Field,
    condition: ?GpuFastPred = null,
    yes: ir.UpdateValue,
    no: ir.UpdateValue = .keep,
};

pub const GpuCondWrite = struct {
    condition: GpuFastPred,
    mask: WordVal,
    yes_keep: WordVal,
    yes_set: WordVal,
    no_keep: WordVal,
    no_set: WordVal,
};

pub const GpuRuleUpdate = union(enum) {
    field: GpuFieldUpdate,
    sequence: ir.SequenceUpdate,
    conditional: GpuCondWrite,
};

pub const GpuDeltaRule = struct {
    rule: GpuBitRule,
    compact_start: u32 = 0,
    compact_len: u16 = 0,
    slow_start: u32 = 0,
    slow_len: u16 = 0,
    update_start: u32 = 0,
    update_len: u16 = 0,
};

pub const GpuPopRule = struct {
    self_bit: u16,
    nbr_mask: WordVal,
    alive_lut: u64,
    dead_lut: u64,
};

pub const GpuPopGridCell = struct {
    output_bit: u16,
    rule: GpuPopRule,
};

pub const GpuAction = struct {
    ops: ir.Range,
    pop_grid: ?ir.Range = null,
    guard_mask: WordVal = word_zero,
    guard_val: WordVal = word_zero,
    has_guard_mask: bool = false,
    compact_start: u32 = 0,
    compact_len: u16 = 0,
    slow_guard: ?u32 = null,
    entry: u32 = 0,
    action_id: u32,
    inv_mask: u64 = all_invariants,
    except_layout: ?u16 = null,
    except_inv_mask: u64 = 0,
    write_mask: WordVal = word_zero,
    has_write_mask: bool = false,
};

pub const GpuCopyUnchanged = struct {
    mask: WordVal,
    logical: u64,
};

pub const GpuOp = union(enum) {
    push: u64,
    drop,
    dup,
    load_local: u4,
    store_local: u4,
    read_bit: u16,
    read_field: ir.FieldRead,
    pop_count: WordVal,
    pop_rule: GpuPopRule,
    bool_pop_grid: ir.Range,
    eq,
    bool_not,
    int_cmp: ir.IntCmp,
    int_add,
    int_sub,
    int_mul,
    int_div_floor,
    int_mod,
    int_neg,
    int_in_range: ir.IntRange,
    int_in_bit_mask: ir.IntMask,
    int_in_slice: ir.Range,
    set_union,
    set_inter,
    set_diff,
    set_card,
    set_subseteq,
    set_bit_test: ir.IntRange,
    set_add_int: ir.IntRange,
    set_rem_int: ir.IntRange,
    seq_len: ir.SequenceRead,
    seq_head: ir.SequenceRead,
    seq_index: ir.SequenceRead,
    seq_tail: ir.SequenceWrite,
    seq_append: ir.SequenceWrite,
    seq_copy: ir.SequenceWrite,
    fcn_index: ir.FunctionRead,
    except_update: u32,
    at,
    save_at,
    jump: u32,
    jump_if_false: u32,
    jump_if_true: u32,
    loop_int: ir.Loop,
    loop_idx: ir.LoopIdx,
    loop_set_bit: ir.LoopSetBit,
    loop_end,
    guard_bail_if_false,
    assign_field: ir.Field,
    patch_field: ir.Field,
    or_bit: u16,
    clear_bit: u16,
    patch_bit_set: u16,
    patch_bit_clear: u16,
    patch_bit_set_dyn,
    read_next_bit: u16,
    unchanged: WordVal,
    copy_unchanged: GpuCopyUnchanged,
    mark_assigned: u6,
    lut_lookup: ir.Range,
    test_mask_any: WordVal,
    test_mask_all: WordVal,
    test_mask_none: WordVal,
    write_zero_mask: WordVal,
    emit_state,
    emit_state_mult,
    host_eval_scalar: u16,
    host_write_place: u16,
    bail,
};

pub const HostBinding = struct {
    name: ast.StrId,
    val: Id,
};

pub const HostRecField = struct {
    name: ast.StrId,
    dom: u32,
    rel_off: u16,
};

pub const HostDomKind = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    record: []const HostRecField,
    function: struct { keys: []const Id, elem: u32, elem_bits: u16 },
    sequence: struct { elem: u32, elem_bits: u16, len_bits: u8, capacity: u16 },
};

pub const HostDom = struct {
    kind: HostDomKind,
    bits: u16,
};

pub const HostVarDom = struct {
    dom: u32,
    offset: u16,
    width: u16,
};

pub const HostRegionKind = enum(u8) {
    eval_scalar,
    write_place,
};

pub const HostRegion = struct {
    node: ast.NodeId,
    base_env: u32,
    bindings: []const HostBinding,
    kind: HostRegionKind,
    read_vars_mask: u64,
    read_word_mask: WordVal,
    memo_group: u16,
    reads_primed: bool = false,
    target_dom: u32 = none,
    target_off: u16 = 0,
    target_bits: u16 = 0,
    target_patch: bool = false,
};

pub const GpuInvariant = struct {
    name: []const u8,
    ops: ir.Range,
    fast: ?GpuFastPred = null,
    read_mask: WordVal = word_zero,
    has_read_mask: bool = false,
    may_error: bool = true,
};

pub const GpuViewSpec = union(enum) {
    mask: WordVal,
    parts: []const ir.ViewPart,
};

pub const GpuSymmetrySpec = struct {
    invariant_mask: WordVal,
    perm_count: u32,
    ops: []const ir.SymOp,
    maps: []const u16,
};

pub const InitSeedSlice = struct {
    words: []const u64,
    count: usize,
    stride: u8,
};

pub const GpuProgram = struct {
    spec_name: []const u8,
    word_kind: WordKind,
    total_bits: u32,
    state_mask: WordVal,
    required_assignments: u64,
    check_deadlock: bool,
    trusted_domains: bool,
    hash_layout: HashLayout,
    vars: []const VarInfo,
    init_states: []const WordVal,
    init_packed: []const u64 = &.{},
    init_packed_count: usize = 0,
    init_packed_stride: u8 = 8,
    bit_rules: []const GpuBitRule,
    delta_rules: []const GpuDeltaRule,
    actions: []const GpuAction,
    ops: []const GpuOp,
    compact_guards: []const ir.CompactGuard,
    rule_guards: []const GpuFastPred,
    rule_updates: []const GpuRuleUpdate,
    pred_ops: []const GpuPredOp,
    pattern_masks: []const WordVal,
    pattern_values: []const WordVal,
    reject_bits: []const u64,
    pop_grid_cells: []const GpuPopGridCell,
    sequences: []const ir.Sequence,
    functions: []const ir.Function,
    values: []const u64,
    invariants: []const GpuInvariant,
    except_invs: []const ir.ExceptInv,
    action_inv_indices: []const ir.Range,
    inv_indices: []const u32,
    constraints: ?ir.Range,
    constraints_fast: ?GpuFastPred,
    implied_inits: []const ir.Range,
    implied_actions: []const ir.Range,
    state_fields: []const ir.Field,
    state_sequences: []const u32,
    state_domain: ?ir.Range,
    view: ?GpuViewSpec,
    symmetry: ?GpuSymmetrySpec,
    has_liveness: bool = false,
    exact_generated: bool = true,
    host_doms: []const HostDom = &.{},
    host_var_doms: []const HostVarDom = &.{},
    host_regions: []const HostRegion = &.{},
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *GpuProgram, gpa: Allocator) void {
        assert(self.total_bits < kind_bits(self.word_kind));
        assert(self.vars.len > 0);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }

    pub fn action_count(self: *const GpuProgram) usize {
        assert(self.total_bits < kind_bits(self.word_kind));
        assert(self.hash_layout.word_kind == self.word_kind);
        return self.bit_rules.len + self.delta_rules.len + self.actions.len;
    }

    pub fn init_seed_view(self: *const GpuProgram) InitSeedSlice {
        assert(self.init_packed_stride >= 1);
        assert(self.init_packed_stride <= 8);
        if (self.init_packed_count > 0) {
            assert(self.init_states.len == 0);
            assert(self.init_packed_stride == kind_lanes(self.word_kind));
            assert(self.init_packed.len == self.init_packed_count * self.init_packed_stride);
            return .{
                .words = self.init_packed,
                .count = self.init_packed_count,
                .stride = self.init_packed_stride,
            };
        }
        if (self.init_states.len == 0) return .{ .words = &.{}, .count = 0, .stride = 8 };
        const ptr: [*]const u64 = @ptrCast(self.init_states.ptr);
        const len = self.init_states.len;
        return .{ .words = ptr[0 .. len * 8], .count = len, .stride = 8 };
    }
};

// =========================================================================
// Visited-Set Representation Selection (dense bitmap vs. open-addressing hash)
// =========================================================================

/// Largest `total_bits` served by the dense 1-bit-per-state bitmap (2^28 bits = 32 MiB).
pub const dense_visited_max_bits: u32 = plan.GpuThresholds.dense_visited_max_bits;

pub const VisitedMode = enum(u8) {
    /// Lock-free open-addressing hash table (`HashLayout.strategy`).
    hash,
    /// Exact `atomic_fetch_or` bitmap indexed directly by the canonical key.
    dense_bitmap,
    /// Single-pass 32-bit-atomic bijective quotiented hash table (`4 B/slot` for `w64` keys
    /// with `total_bits <= table_pow2 + quot_q_bits`).
    quotient_u32,
};

/// Quotiented 32-bit slot layout: `0 = empty`, `(q << quot_d_bits) | (d + 1)` with
/// `d in 0..quot_max_disp` (`127` linear probes) and `quot_q_bits = 25` quotient bits.
pub const quot_d_bits: u5 = 7;
pub const quot_q_bits: u5 = 25;
pub const quot_max_disp: u32 = (@as(u32, 1) << quot_d_bits) - 2;
pub const quot_disp_mask: u32 = (@as(u32, 1) << quot_d_bits) - 1;
/// CPU triangular-probed 32-bit quotient layout: `5b disp` (`d in 0..30`) + `27b quotient`.
pub const quot_cpu_d_bits: u5 = 5;
pub const quot_cpu_q_bits: u5 = 27;
pub const quot_cpu_max_disp: u32 = (@as(u32, 1) << quot_cpu_d_bits) - 2;
pub const quot_cpu_disp_mask: u32 = (@as(u32, 1) << quot_cpu_d_bits) - 1;
pub const quot_mul1: u64 = 0xbf58476d1ce4e5b9;
pub const quot_mul2: u64 = 0x94d049bb133111eb;

fn inv_odd_u64(a: u64) u64 {
    assert((a & 1) == 1);
    var x: u64 = a;
    inline for (0..5) |_| x = x *% (2 -% a *% x);
    assert(x *% a == 1);
    return x;
}

fn unxorshift_right(v_in: u64, shift: u6, total_bits: u32, mask: u64) u64 {
    assert(shift >= 1);
    assert(shift < total_bits);
    var v = v_in & mask;
    var s: u32 = shift;
    while (s < total_bits) : (s <<= 1) {
        v = (v ^ (v >> @intCast(s))) & mask;
    }
    return v;
}

/// True iff `prog` fits in the single-pass 32-bit bijective quotiented table at `<= 2^max_pow2`.
pub fn quotient_u32_eligible(prog: *const GpuProgram, max_pow2: u6) bool {
    assert(prog.total_bits < kind_bits(prog.word_kind));
    assert(prog.hash_layout.word_kind == prog.word_kind);
    assert(max_pow2 >= 8);
    if (prog.word_kind != .w64) return false;
    if (prog.total_bits < 2 or prog.total_bits > 63) return false;
    if (prog.total_bits > @as(u32, max_pow2) + quot_q_bits) return false;
    if (prog.view) |v| {
        if (std.meta.activeTag(v) != .mask) return false;
    }
    return true;
}

/// Minimum `table_pow2` required so `total_bits <= table_pow2 + quot_q_bits` (zero truncation).
pub fn quotient_min_pow2(total_bits: u32) u6 {
    assert(total_bits >= 2);
    assert(total_bits <= 63);
    const need: u32 = if (total_bits > quot_q_bits) total_bits - quot_q_bits else 8;
    const clamped: u6 = @intCast(@max(need, 8));
    assert(@as(u32, clamped) + quot_q_bits >= total_bits);
    return clamped;
}

/// Shift schedule for the exact B-bit bijection `quotient_mix` (`1 <= sh < total_bits`).
pub fn quotient_shifts(total_bits: u32) [3]u6 {
    assert(total_bits >= 2);
    assert(total_bits <= 63);
    const s1: u6 = @intCast(@max(total_bits / 2, 1));
    const s2: u6 = @intCast(@max((total_bits + 1) / 3, 1));
    const s3: u6 = @intCast(@max(total_bits / 2, 1));
    return .{ s1, s2, s3 };
}

/// Exact mathematical bijection on `[0, 2^total_bits)`: every xorshift-right and odd multiply
/// modulo `2^total_bits` is invertible, so distinct keys produce distinct mixed values.
pub fn quotient_mix(total_bits: u32, x: u64) u64 {
    assert(total_bits >= 2);
    assert(total_bits <= 63);
    const mask: u64 = (@as(u64, 1) << @intCast(total_bits)) - 1;
    assert((x & ~mask) == 0);
    const sh = quotient_shifts(total_bits);
    var v = (x ^ (x >> sh[0])) & mask;
    v = (v *% quot_mul1) & mask;
    v = (v ^ (v >> sh[1])) & mask;
    v = (v *% quot_mul2) & mask;
    return (v ^ (v >> sh[2])) & mask;
}

/// Exact inverse of `quotient_mix` on `[0, 2^total_bits)`:
/// `quotient_unmix(B, quotient_mix(B, x)) == x`.
pub fn quotient_unmix(total_bits: u32, y: u64) u64 {
    assert(total_bits >= 2);
    assert(total_bits <= 63);
    const mask: u64 = (@as(u64, 1) << @intCast(total_bits)) - 1;
    assert((y & ~mask) == 0);
    const sh = quotient_shifts(total_bits);
    const inv1 = comptime inv_odd_u64(quot_mul1);
    const inv2 = comptime inv_odd_u64(quot_mul2);
    var v = unxorshift_right(y, sh[2], total_bits, mask);
    v = (v *% inv2) & mask;
    v = unxorshift_right(v, sh[1], total_bits, mask);
    v = (v *% inv1) & mask;
    return unxorshift_right(v, sh[0], total_bits, mask);
}

/// True iff every canonical visited key of `prog` is an exact u32 in `0 .. 2^total_bits`.
/// View `parts` re-pack keys into a different layout, so only identity/mask views qualify.
pub fn dense_visited_eligible(prog: *const GpuProgram) bool {
    assert(prog.total_bits < kind_bits(prog.word_kind));
    assert(prog.hash_layout.word_kind == prog.word_kind);
    if (prog.hash_layout.strategy != .exact_u32) return false;
    if (prog.total_bits == 0 or prog.total_bits > dense_visited_max_bits) return false;
    if (prog.view) |v| {
        if (std.meta.activeTag(v) != .mask) return false;
    }
    return true;
}

/// Picks the dense bitmap whenever eligible unless `force_hash` (testing / A-B override).
pub fn select_visited_mode(prog: *const GpuProgram, force_hash: bool) VisitedMode {
    assert(prog.total_bits < kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (force_hash or !dense_visited_eligible(prog)) return .hash;
    return .dense_bitmap;
}

/// Metal visited-set selection: dense (<=28b) -> single-pass 4B quotient (w64, <=54b) -> hash.
pub fn select_visited_mode_msl(
    prog: *const GpuProgram,
    force_hash: bool,
    allow_quotient: bool,
    max_pow2: u6,
) VisitedMode {
    assert(prog.total_bits < kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (!force_hash and dense_visited_eligible(prog)) return .dense_bitmap;
    if (allow_quotient and quotient_u32_eligible(prog, max_pow2)) return .quotient_u32;
    return .hash;
}

/// Number of u32 words backing a dense bitmap over `2^total_bits` keys (min 1 word).
pub fn dense_visited_words(total_bits: u32) usize {
    assert(total_bits >= 1);
    assert(total_bits <= dense_visited_max_bits);
    const keys: usize = @as(usize, 1) << @intCast(total_bits);
    const words = @max(@as(usize, 1), keys / 32);
    assert(words * 32 >= keys);
    return words;
}

/// Structural eligibility shared by `lower_env` and `gpu_lower.try_lower_extended`.
pub fn check_base_eligible(env: *const eval.ModelEnv, diag: *LowerDiag) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    if (env.var_count() == 0) {
        diag.reason = "specification declares zero state variables";
        return false;
    }
    if (env.var_count() > 64) {
        diag.reason = "more than 64 state variables exceeds GPU bit-packed limit";
        return false;
    }
    if (env.init_preds.items.len == 0 or env.actions.items.len == 0) {
        diag.reason = "specification lacks Init or Next actions";
        return false;
    }
    if (env.any_shadowed_ops != 0) {
        diag.reason = "shadowed standard-library operators require CPU evaluator";
        return false;
    }
    if (env.cfg.postconditions.items.len != 0 or env.cfg.possible.items.len != 0 or
        env.action_constraints.items.len != 0 or env.postconditions.items.len != 0 or
        env.possible.items.len != 0 or env.rl_reward != null)
    {
        diag.reason = "action constraints or postconditions require CPU evaluator";
        return false;
    }
    return true;
}

/// Lowers an initialized `eval.ModelEnv` into a `GpuProgram`.
/// First runs cheap O(1) top-level eligibility checks, then routes directly to
/// `gpu_lower.try_lower_extended` or returns `error.GpuUnsupported` with an explicit reason.
pub fn lower_env(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) LowerError!GpuProgram {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    diag.* = .{};
    if (!check_base_eligible(env, diag)) return error.GpuUnsupported;
    return gpu_lower.try_lower_extended(gpa, env, opts, diag);
}

// =========================================================================
// Standalone Model Loader Helper (used by CLI & Tests)
// =========================================================================

pub const LoadedEnv = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,

    fn load_into(
        self: *LoadedEnv,
        gpa: Allocator,
        io: std.Io,
        spec_path: ?[]const u8,
        cfg_path_opt: ?[]const u8,
        library_dirs: []const []const u8,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        try intern.StringPool.init_in_place(&self.strings, gpa);
        errdefer self.strings.deinit(gpa);
        ast.AstStore.init_in_place(&self.store);
        errdefer self.store.deinit(gpa);
        var loaded: module_loader.Loaded = undefined;
        const diag_ok = if (spec_path) |path| blk: {
            var diag: module_loader.LoadDiagnostic = .{};
            try module_loader.load_diag_opts(
                gpa,
                io,
                &self.strings,
                &self.store,
                path,
                &loaded,
                &diag,
                .{ .library_dirs = library_dirs },
            );
            break :blk true;
        } else blk: {
            var diag: parser.Diagnostic = .{};
            try module_loader.load_source(
                gpa,
                io,
                &self.strings,
                &self.store,
                tla_src,
                &loaded,
                &diag,
            );
            break :blk false;
        };
        defer loaded.deinit(gpa);
        ast.CfgSpec.init_in_place(&self.cfg);
        errdefer self.cfg.deinit(gpa);
        if (diag_ok) {
            try parse_cfg_for_file(gpa, io, spec_path.?, cfg_path_opt, &self.strings, &self.cfg);
        } else {
            try cfg_parser.parse(gpa, &self.strings, cfg_src, &self.cfg);
        }
        try eval.ModelEnv.init_in_place(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            loaded.root,
            &self.cfg,
        );
    }

    pub fn load_file(
        self: *LoadedEnv,
        gpa: Allocator,
        io: std.Io,
        spec_path: []const u8,
        cfg_path_opt: ?[]const u8,
        library_dirs: []const []const u8,
    ) !void {
        assert(spec_path.len > 0);
        assert(library_dirs.len <= 64);
        return self.load_into(gpa, io, spec_path, cfg_path_opt, library_dirs, "", "");
    }

    pub fn load_buffers(
        self: *LoadedEnv,
        gpa: Allocator,
        io: std.Io,
        tla_src: []const u8,
        cfg_src: []const u8,
    ) !void {
        assert(tla_src.len > 0);
        assert(cfg_src.len > 0);
        return self.load_into(gpa, io, null, null, &.{}, tla_src, cfg_src);
    }

    pub fn deinit(self: *LoadedEnv, gpa: Allocator) void {
        assert(self.env.store == &self.store);
        assert(self.env.cfg == &self.cfg);
        self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
    }
};

fn parse_cfg_for_file(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path_opt: ?[]const u8,
    strings: *intern.StringPool,
    cfg: *ast.CfgSpec,
) !void {
    assert(spec_path.len > 0);
    assert(cfg.invariants.items.len == 0);
    var derived: ?[]u8 = null;
    defer if (derived) |d| gpa.free(d);
    const cfg_path = cfg_path_opt orelse blk: {
        const stem = if (std.mem.endsWith(u8, spec_path, ".tla"))
            spec_path[0 .. spec_path.len - 4]
        else
            spec_path;
        derived = try std.fmt.allocPrint(gpa, "{s}.cfg", .{stem});
        break :blk derived.?;
    };
    const cfg_text = std.Io.Dir.cwd().readFileAlloc(
        io,
        cfg_path,
        gpa,
        .limited(4 * 1024 * 1024),
    ) catch |err| switch (err) {
        error.FileNotFound => if (cfg_path_opt == null) return else return err,
        else => return err,
    };
    defer gpa.free(cfg_text);
    try cfg_parser.parse(gpa, strings, cfg_text, cfg);
}

test {
    _ = @import("gpu_ir_tests.zig");
}
