//! Portable GPU Bit-Packed BFS IR (`GpuProgram`) lowered by `gpu_lower.zig`.
//!
//! All state words, rules, guards, bytecode tapes, sequence/function tables, and invariant
//! specs are stored in flat, pointer-free arena-backed arrays suitable for direct emission
//! to Apple Silicon Metal Shading Language (MSL 3.1), CUDA C++ / NVRTC, and pure-Zig GPU
//! simulation (`gpu_sim.zig`).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ir = @import("bitpack_ir.zig");
const gpu_lower = @import("gpu_lower.zig");
const types = @import("types.zig");
const module_loader = @import("module_loader.zig");
const cfg_parser = @import("cfg_parser.zig");
const parser = @import("parser.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;

pub const WordKind = ir.WordKind;
pub const WordVal = [8]u64;
pub const word_zero: WordVal = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
pub const no_action: u32 = std.math.maxInt(u32);
pub const all_invariants: u64 = ir.all_invariants;
pub const no_except_key: u64 = ir.no_except_key;
pub const max_init_states: usize = 1 << 22;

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
    assert(lanes >= 1 and lanes <= 8);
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
    assert(lanes >= 1 and lanes <= 8);
    if (kind == .w32) {
        assert((a[0] >> 32) == 0 and (b[0] >> 32) == 0);
        return @as(u32, @truncate(a[0])) == @as(u32, @truncate(b[0]));
    }
    for (0..lanes) |i| {
        if (a[i] != b[i]) return false;
    }
    return true;
}

pub fn word_less_than(kind: WordKind, a: WordVal, b: WordVal) bool {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1 and lanes <= 8);
    if (kind == .w32) {
        assert((a[0] >> 32) == 0 and (b[0] >> 32) == 0);
        return @as(u32, @truncate(a[0])) < @as(u32, @truncate(b[0]));
    }
    var lane: usize = lanes;
    while (lane > 0) {
        lane -= 1;
        if (a[lane] != b[lane]) return a[lane] < b[lane];
    }
    return false;
}

pub fn word_and(kind: WordKind, a: WordVal, b: WordVal) WordVal {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1 and lanes <= 8);
    var out = word_zero;
    for (0..lanes) |i| out[i] = a[i] & b[i];
    if (kind == .w32) out[0] &= std.math.maxInt(u32);
    assert(kind != .w32 or (out[0] >> 32) == 0);
    return out;
}

pub fn word_or(kind: WordKind, a: WordVal, b: WordVal) WordVal {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1 and lanes <= 8);
    var out = word_zero;
    for (0..lanes) |i| out[i] = a[i] | b[i];
    if (kind == .w32) out[0] &= std.math.maxInt(u32);
    assert(kind != .w32 or (out[0] >> 32) == 0);
    return out;
}

pub fn word_not(kind: WordKind, a: WordVal) WordVal {
    const lanes = kind_lanes(kind);
    assert(lanes >= 1 and lanes <= 8);
    var out = word_zero;
    for (0..lanes) |i| out[i] = ~a[i];
    if (kind == .w32) out[0] &= std.math.maxInt(u32);
    assert(kind != .w32 or (out[0] >> 32) == 0);
    return out;
}

pub fn word_get_field(kind: WordKind, value_: WordVal, offset: u32, width: u32) u64 {
    const bits = kind_bits(kind);
    assert(width <= 64);
    assert(offset <= bits and width <= bits - offset);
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
    assert(offset <= bits and width <= bits - offset);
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
    assert(lanes >= 1 and lanes <= 8);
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
    threadgroup_stage_cap: u32 = 256,
    max_probe: u32 = 4096,

    pub fn for_word_kind(kind: WordKind) HashLayout {
        assert(@backingInt(kind) <= @backingInt(WordKind.w512));
        const layout: HashLayout = switch (kind) {
            .w32 => .{
                .strategy = .exact_u32,
                .word_kind = .w32,
                .slot_bytes = 4,
                .tag_bytes = 0,
                .empty_sentinel = std.math.maxInt(u32),
            },
            .w64 => .{
                .strategy = .exact_u64,
                .word_kind = .w64,
                .slot_bytes = 8,
                .tag_bytes = 0,
                .empty_sentinel = std.math.maxInt(u64),
            },
            .w128 => .{
                .strategy = .fp64_verify_slot,
                .word_kind = .w128,
                .slot_bytes = 16,
                .tag_bytes = 8,
                .empty_sentinel = 0,
            },
            .w256 => .{
                .strategy = .fp64_verify_slot,
                .word_kind = .w256,
                .slot_bytes = 32,
                .tag_bytes = 8,
                .empty_sentinel = 0,
            },
            .w512 => .{
                .strategy = .fp64_verify_slot,
                .word_kind = .w512,
                .slot_bytes = 64,
                .tag_bytes = 8,
                .empty_sentinel = 0,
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
};

// =========================================================================
// Visited-Set Representation Selection (dense bitmap vs. open-addressing hash)
// =========================================================================

/// Largest `total_bits` served by the dense 1-bit-per-state bitmap (2^28 bits = 32 MiB).
pub const dense_visited_max_bits: u32 = 28;

pub const VisitedMode = enum(u8) {
    /// Lock-free open-addressing hash table (`HashLayout.strategy`).
    hash,
    /// Exact `atomic_fetch_or` bitmap indexed directly by the canonical key.
    dense_bitmap,
};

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

/// Number of u32 words backing a dense bitmap over `2^total_bits` keys (min 1 word).
pub fn dense_visited_words(total_bits: u32) usize {
    assert(total_bits >= 1 and total_bits <= dense_visited_max_bits);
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
        try intern.StringPool.init_in_place(&self.strings, gpa);
        errdefer self.strings.deinit(gpa);
        ast.AstStore.init_in_place(&self.store);
        errdefer self.store.deinit(gpa);
        var loaded: module_loader.Loaded = undefined;
        var diag: module_loader.LoadDiagnostic = .{};
        try module_loader.load_diag_opts(
            gpa,
            io,
            &self.strings,
            &self.store,
            spec_path,
            &loaded,
            &diag,
            .{ .library_dirs = library_dirs },
        );
        defer loaded.deinit(gpa);
        ast.CfgSpec.init_in_place(&self.cfg);
        errdefer self.cfg.deinit(gpa);
        try parse_cfg_for_file(gpa, io, spec_path, cfg_path_opt, &self.strings, &self.cfg);
        try eval.ModelEnv.init_in_place(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            loaded.root,
            &self.cfg,
        );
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
        try intern.StringPool.init_in_place(&self.strings, gpa);
        errdefer self.strings.deinit(gpa);
        ast.AstStore.init_in_place(&self.store);
        errdefer self.store.deinit(gpa);
        var loaded: module_loader.Loaded = undefined;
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
        defer loaded.deinit(gpa);
        ast.CfgSpec.init_in_place(&self.cfg);
        errdefer self.cfg.deinit(gpa);
        try cfg_parser.parse(gpa, &self.strings, cfg_src, &self.cfg);
        try eval.ModelEnv.init_in_place(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            loaded.root,
            &self.cfg,
        );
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

// =========================================================================
// Tests
// =========================================================================

test "WordVal field, bit, popcount and hash invariants hold across all widths" {
    const testing = std.testing;
    inline for (.{
        WordKind.w32,
        WordKind.w64,
        WordKind.w128,
        WordKind.w256,
        WordKind.w512,
    }) |kind| {
        const offset: u32 = if (kind == .w32) 11 else if (kind == .w64) 29 else 58;
        const width: u32 = if (kind == .w32 or kind == .w64) 17 else 61;
        const raw: u64 = ir.mask64(width) ^ 0x5A5;

        const w = word_set_field(kind, word_zero, offset, width, raw);
        try testing.expectEqual(raw, word_get_field(kind, w, offset, width));
        try testing.expectEqual(@as(u64, 0), word_get_field(kind, w, 0, offset));
        try testing.expectEqual(@as(u32, @popCount(raw)), word_popcount(kind, w, word_empty(kind)));
        const cleared = word_set_field(kind, w, offset, width, 0);
        try testing.expect(word_eql(kind, cleared, word_zero));

        const bit = kind_bits(kind) - 2;
        const with_bit = word_set_bit(kind, w, bit);
        try testing.expect(word_test_bit(kind, with_bit, bit));
        try testing.expect(!word_test_bit(kind, w, bit));
        try testing.expect(word_eql(kind, w, word_clear_bit(kind, with_bit, bit)));
        try testing.expectEqual(@as(u32, @popCount(raw)) + 1, word_popcount(
            kind,
            with_bit,
            word_empty(kind),
        ));

        const low = word_low_mask(kind, bit + 1);
        try testing.expectEqual(bit + 1, word_popcount(kind, low, word_empty(kind)));
        try testing.expect(word_eql(kind, word_low_mask(kind, kind_bits(kind)), word_empty(kind)));

        const mixed = word_mix64(kind, w);
        try testing.expect(mixed != word_mix64(kind, with_bit));
        try testing.expectEqual(mixed, word_mix64(kind, word_clear_bit(kind, with_bit, bit)));
        const folded: u32 = @truncate(mixed ^ (mixed >> 32));
        try testing.expectEqual(folded, word_hash32(kind, w));
    }
    try testing.expectEqual(ir.mix64(0x1234), word_mix64(.w64, .{ 0x1234, 0, 0, 0, 0, 0, 0, 0 }));
    const lanes4: WordVal = .{ 1, 2, 3, 4, 0, 0, 0, 0 };
    try testing.expectEqual(ir.mix_words(&.{ 1, 2, 3, 4 }), word_mix64(.w256, lanes4));
}

test "lower_env lowers DieHard and bitpack example specs cleanly" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const diehard_tla =
        \\---- MODULE DieHard ----
        \\EXTENDS Naturals
        \\VARIABLES small, big
        \\TypeOK == small \in 0..3 /\ big \in 0..5
        \\Init == small = 0 /\ big = 0
        \\FillSmall == small' = 3 /\ big' = big
        \\FillBig == big' = 5 /\ small' = small
        \\EmptySmall == small' = 0 /\ big' = big
        \\EmptyBig == big' = 0 /\ small' = small
        \\SmallToBig ==
        \\    IF big + small <= 5
        \\    THEN /\ big' = big + small /\ small' = 0
        \\    ELSE /\ big' = 5 /\ small' = small - (5 - big)
        \\BigToSmall ==
        \\    IF small + big <= 3
        \\    THEN /\ small' = small + big /\ big' = 0
        \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
        \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
        \\NotSolved == big /= 4
        \\====
    ;
    const diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";
    var loaded: LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, diehard_tla, diehard_cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(WordKind.w32, prog.word_kind);
    try testing.expectEqual(@as(usize, 1), prog.init_states.len);
    try testing.expect(prog.action_count() > 0);
    try testing.expectEqual(@as(usize, 1), prog.invariants.len);
    try testing.expectEqualStrings("NotSolved", prog.invariants[0].name);
    try testing.expect(dense_visited_eligible(&prog));
    try testing.expectEqual(VisitedMode.dense_bitmap, select_visited_mode(&prog, false));
    try testing.expectEqual(VisitedMode.hash, select_visited_mode(&prog, true));
    try testing.expectEqual(@as(usize, 1), dense_visited_words(1));
    try testing.expectEqual(@as(usize, 1), dense_visited_words(5));
    try testing.expectEqual(@as(usize, 2), dense_visited_words(6));
    try testing.expectEqual(@as(usize, 1) << 23, dense_visited_words(dense_visited_max_bits));

    const specs = [_][]const u8{
        "examples/tlaplus-examples/transaction_commit/TCommit.tla",
        "examples/tlaplus-examples/transaction_commit/TwoPhase.tla",
        "examples/fast-suite/Commit/Commit.tla",
        "examples/fast-suite/Pipeline36/Pipeline36.tla",
        "examples/fast-suite/Queue/Queue.tla",
        "examples/fast-suite/GameOfLife/GameOfLife.tla",
        "examples/fast-suite/Philosophers/Philosophers.tla",
        "examples/tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla",
        "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla",
        "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
    };
    for (specs) |spec_path| {
        std.Io.Dir.cwd().access(io, spec_path, .{}) catch continue;
        var file_env: LoadedEnv = undefined;
        try file_env.load_file(gpa, io, spec_path, null, &.{});
        defer file_env.deinit(gpa);
        var fdiag: LowerDiag = .{};
        var fprog = try lower_env(gpa, &file_env.env, .{}, &fdiag);
        defer fprog.deinit(gpa);
        try testing.expect(fprog.init_states.len > 0);
        try testing.expect(fprog.action_count() > 0);
        const dense_ok = fprog.hash_layout.strategy == .exact_u32 and
            fprog.total_bits <= dense_visited_max_bits;
        if (!dense_ok) try testing.expect(!dense_visited_eligible(&fprog));
        if (!dense_visited_eligible(&fprog)) {
            try testing.expectEqual(VisitedMode.hash, select_visited_mode(&fprog, false));
        }
    }

    // Store.tla lacks TypeOK bounds -> must decline cleanly with explicit diagnostic reason.
    const store_path = "examples/fast-suite/Store/Store.tla";
    if (std.Io.Dir.cwd().access(io, store_path, .{})) |_| {
        var senv: LoadedEnv = undefined;
        try senv.load_file(gpa, io, store_path, null, &.{});
        defer senv.deinit(gpa);
        var sdiag: LowerDiag = .{};
        try testing.expectError(error.GpuUnsupported, lower_env(gpa, &senv.env, .{}, &sdiag));
        try testing.expect(sdiag.reason.len > 0);
    } else |_| {}
}

test "gpu_ir: O(1) pre-decline on ACTION_CONSTRAINT, missing Next, extended VIEW/liveness" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const act_c_tla =
        \\---- MODULE ActConstr ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\AC == x' /= x
        \\====
    ;
    const act_c_cfg = "INIT Init\nNEXT Next\nACTION_CONSTRAINT AC\n";
    var env1: LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, act_c_tla, act_c_cfg);
    defer env1.deinit(gpa);
    var d1: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, lower_env(gpa, &env1.env, .{}, &d1));
    try testing.expect(d1.reason.len > 0);

    const no_next_tla =
        \\---- MODULE NoNext ----
        \\VARIABLE x
        \\Init == x = 0
        \\====
    ;
    var env2: LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, no_next_tla, "INIT Init\n");
    defer env2.deinit(gpa);
    var d2: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, lower_env(gpa, &env2.env, .{}, &d2));
    try testing.expect(d2.reason.len > 0);

    // Composite nested function with VIEW declines before invoking gpu_dom_infer.
    const view_tla =
        \\---- MODULE CompView ----
        \\EXTENDS Naturals
        \\VARIABLE f
        \\Init == f = [i \in 1..2 |-> [j \in 1..2 |-> 0]]
        \\Next == f' = [f EXCEPT ![1][1] = (@ + 1) % 3]
        \\TypeOK == f \in [1..2 -> [1..2 -> 0..2]]
        \\V == f[1][1]
        \\====
    ;
    const view_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nVIEW V\n";
    var env3: LoadedEnv = undefined;
    try env3.load_buffers(gpa, io, view_tla, view_cfg);
    defer env3.deinit(gpa);
    var d3: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, lower_env(gpa, &env3.env, .{}, &d3));
    try testing.expect(std.mem.indexOf(u8, d3.reason, "symmetry/view") != null);
}
