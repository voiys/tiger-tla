//! Direct (model-value) symmetry reduction state shared by the BFS checker.
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const std = @import("std");
const value = @import("value.zig");
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;
const mix64 = fast_fpset_mod.mix64;
const mix64_b = fast_fpset_mod.mix64_b;
const mix128 = fast_fpset_mod.mix128;

const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const max_sym_elems = general_bfs.max_sym_elems;
const BuildFrame = gb_sym_util.BuildFrame;
const FlatNode = gb_sym_util.FlatNode;
const OrbFrame = gb_sym_util.OrbFrame;
const OrbRes = gb_sym_util.OrbRes;
const OrbitSlot = gb_sym_util.OrbitSlot;
const PackedOrbRes = gb_sym_util.PackedOrbRes;
const PermCell = gb_sym_util.PermCell;
const SymCell = gb_sym_util.SymCell;
const SymFrame = gb_sym_util.SymFrame;
const SymUndo = gb_sym_util.SymUndo;
const max_perm_cells = gb_sym_util.max_perm_cells;
const max_small_elems = gb_sym_util.max_small_elems;
const max_small_group = gb_sym_util.max_small_group;
const max_sym_blocks = gb_sym_util.max_sym_blocks;

const gb_dsym_blocks = @import("general_bfs_dsym_blocks.zig");
const gb_dsym_colors = @import("general_bfs_dsym_colors.zig");
const gb_dsym_flat_term = @import("general_bfs_dsym_flat_term.zig");
const gb_dsym_orbit = @import("general_bfs_dsym_orbit.zig");
const gb_dsym_packed_eval = @import("general_bfs_dsym_packed_eval.zig");
const gb_dsym_search = @import("general_bfs_dsym_search.zig");
const gb_dsym_canon = @import("general_bfs_dsym_canon.zig");

/// Stabilizer-chain branch-and-bound canonicalizer for direct products of full symmetric groups
/// `Sym(B_0) x ... x Sym(B_{m-1})` with `|G| >= 2`. Strictly iterative (zero runtime recursion).
pub const DirectSym = struct {
    pub const term_cache_size: usize = 512;
    pub const term_cache_mask: usize = term_cache_size - 1;
    pub const flat_const_cache_size: usize = 4096;
    pub const flat_const_cache_mask: usize = flat_const_cache_size - 1;

    pub const TermCacheKey = struct {
        lid: packed_row.LeafId = packed_row.leaf_none,
        si: u16 = 0,
        epoch: u16 = 0,
    };

    pub const FlatConstSlot = struct {
        vid: ValueId = value.none,
        epoch: u64 = 0,
        fp: value.Fp128 = .zero,
    };

    pub const ViewPrefixCache = struct {
        sid: u32 = 0,
        level_epoch: u64 = 0,
        schema_ptr: usize = 0,
        plan_ptr: usize = 0,
        leaves_ptr: usize = 0,
        worker_ptr: usize = 0,
        slots_len: u16 = 0,
        valid_vars: u16 = 0,
        mask_after: [packed_row.max_vars]u32 = undefined,
        trace_slots: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
        hits: u64 = 0,
        misses: u64 = 0,
    };

    block_count: u8 = 0,
    block_off: [max_sym_blocks]u8 = @splat(0),
    block_len: [max_sym_blocks]u8 = @splat(0),
    elem_count: u8 = 0,
    elem_strs: [max_sym_elems]intern.StrId = @splat(invalid),
    elem_block: [max_sym_elems]u8 = @splat(0),
    elem_local: [max_sym_elems]u8 = @splat(0),
    elem_fps: [max_sym_elems]value.Fp128 = @splat(value.Fp128.zero),
    small: @import("general_bfs_dsym_full.zig").Small = .{},
    small_m: u8 = 0,
    small_elem_fps: [max_small_elems][max_small_group]value.Fp128 = undefined,
    small_elem_img: [max_small_elems][max_small_group]u8 = undefined,
    small_elem_pm_lo: [max_small_elems][max_small_group]u64 = undefined,
    small_elem_pm_hi: [max_small_elems][max_small_group]u64 = undefined,
    model_lut: std.ArrayList(u8) = .empty,
    cells: [max_sym_elems]SymCell = undefined,
    cell_count: u8 = 0,
    undo: std.ArrayList(SymUndo) = .empty,
    frames: std.ArrayList(SymFrame) = .empty,
    memo: value.EpochMap(u64, ValueId) = .empty,
    support: value.EpochMap(ValueId, u64) = .empty,
    memo_epoch: u64 = 0,
    memo_prefix: u64 = 0,
    memo_fwd: [max_sym_elems]u8 = @splat(0),
    inv_fwd: [max_sym_elems]u8 = undefined,
    moved: u64 = 0,
    scan_work: std.ArrayList(ValueId) = .empty,
    last_win_fwd: [max_sym_elems]u8 = @splat(0),
    has_last_win: bool = false,
    flat_nodes: std.ArrayList(FlatNode) = .empty,
    flat_children: std.ArrayList(u32) = .empty,
    flat_meta: std.ArrayList(u32) = .empty,
    flat_roots: std.ArrayList(u32) = .empty,
    flat_const_cache: std.ArrayList(FlatConstSlot) = .empty,
    build_stack: std.ArrayList(BuildFrame) = .empty,
    build_out: std.ArrayList(u32) = .empty,
    build_has_sym: std.ArrayList(bool) = .empty,
    node_h: std.ArrayList(u64) = .empty,
    node_ctx: std.ArrayList(u64) = .empty,
    fp_buf: std.ArrayList(value.Fp128) = .empty,
    moving_flags: std.ArrayList(u8) = .empty,
    moving_idx: std.ArrayList(u32) = .empty,
    moving_roots: std.ArrayList(u32) = .empty,
    sig_lo_buf: [max_sym_elems]u64 = @splat(0),
    sig_hi_buf: [max_sym_elems]u64 = @splat(0),
    color_buf: [max_sym_elems]u16 = @splat(0),
    new_color_buf: [max_sym_elems]u16 = @splat(0),
    order_buf: [max_sym_elems]u8 = @splat(0),
    fwd_buf: [max_sym_elems]u8 = @splat(0),
    perm_cells_buf: [max_perm_cells]PermCell = undefined,
    orbit_level_epoch: u64 = 1,
    orbit_parent_sid: u32 = no_parent,
    orbit_parent_level: u64 = 0,
    orbit_parent_acc: [max_small_group]value.Fp128 = @splat(value.Fp128.zero),
    orbit_work_acc: [max_small_group]value.Fp128 = @splat(value.Fp128.zero),
    orbit_parent_flat: FlatAcc = .{},
    orbit_work_flat: FlatAcc = .{},
    orbit_parent_min_fp: value.Fp128 = .zero,
    orbit_parent_slots: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    orbit_parent_slots_len: u16 = 0,
    orbit_parent_vars: std.ArrayList(value.Fp128) = .empty,
    orbit_parent_vids: std.ArrayList(ValueId) = .empty,
    view_prefix_cache: ViewPrefixCache = .{},
    lazy: @import("general_bfs_psym_lazy.zig").Cache = .{},
    orbit_slots: []OrbitSlot = &.{},
    orbit_fps: []value.Fp128 = &.{},
    term_cache_keys: []TermCacheKey = &.{},
    term_cache_lo: []u64 = &.{},
    term_cache_hi: []u64 = &.{},
    term_cache_m_pad: u8 = 0,
    term_local_epoch: u16 = 1,
    term_cache_hits: u64 = 0,
    term_cache_misses: u64 = 0,
    orb_stack: std.ArrayList(OrbFrame) = .empty,
    orb_res: std.ArrayList(OrbRes) = .empty,
    orb_fp_stk: std.ArrayList(value.Fp128) = .empty,
    packed_orb_res: std.ArrayList(PackedOrbRes) = .empty,
    packed_orb_fps: std.ArrayList(value.Fp128) = .empty,

    pub const UnorderedOrbAcc = struct {
        sums: [max_small_group]u128 = undefined,
        x_lo: [max_small_group]u64 = undefined,
        x_hi: [max_small_group]u64 = undefined,
        c_sum: u128 = 0,
        c_xlo: u64 = 0,
        c_xhi: u64 = 0,

        pub inline fn init(m: usize) UnorderedOrbAcc {
            std.debug.assert(m >= 2);
            std.debug.assert(m <= max_small_group);
            var acc: UnorderedOrbAcc = .{};
            @memset(acc.sums[0..m], 0);
            @memset(acc.x_lo[0..m], 0);
            @memset(acc.x_hi[0..m], 0);
            return acc;
        }

        pub inline fn add_const(self: *UnorderedOrbAcc, lo: u64, hi: u64) void {
            self.c_sum +%= (@as(u128, hi) << 64) | lo;
            self.c_xlo ^= lo;
            self.c_xhi ^= hi;
        }

        pub inline fn add_lane(self: *UnorderedOrbAcc, p: usize, lo: u64, hi: u64) void {
            std.debug.assert(p < max_small_group);
            self.sums[p] +%= (@as(u128, hi) << 64) | lo;
            self.x_lo[p] ^= lo;
            self.x_hi[p] ^= hi;
        }

        pub inline fn finish_one(
            sum: u128,
            xl: u64,
            xh: u64,
            cnt: u64,
            comptime hi_sh: u6,
            comptime rlo: u6,
            comptime rhi: u6,
        ) value.Fp128 {
            const fin = mix128(.{
                .lo = mix64(@as(u64, @truncate(sum)) ^ cnt) ^ std.math.rotl(u64, xl, rlo),
                .hi = mix64_b(@as(u64, @truncate(sum >> 64)) ^ (cnt << hi_sh)) ^
                    std.math.rotl(u64, xh, rhi),
            });
            return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }

        pub inline fn finish_all(
            self: *const UnorderedOrbAcc,
            m: usize,
            cnt: u64,
            comptime hi_sh: u6,
            comptime rlo: u6,
            comptime rhi: u6,
            out: []value.Fp128,
        ) void {
            std.debug.assert(m >= 2);
            std.debug.assert(out.len >= m);
            for (0..m) |p| {
                out[p] = finish_one(
                    self.sums[p] +% self.c_sum,
                    self.x_lo[p] ^ self.c_xlo,
                    self.x_hi[p] ^ self.c_xhi,
                    cnt,
                    hi_sh,
                    rlo,
                    rhi,
                );
            }
        }
    };

    pub const FlatV4 = @Vector(4, u64);

    pub const FlatAcc = struct {
        lo: [max_small_group]u64 = @splat(0),
        hi: [max_small_group]u64 = @splat(0),
    };

    pub const flat_rot_a: u6 = 17;
    pub const flat_rot_b: u6 = 30;
    pub const FlatV4Pair = struct { lo: FlatV4, hi: FlatV4 };

    pub const FlatPmPtrs = struct {
        lo: [*]const u64,
        hi: [*]const u64,
    };

    pub const FlatDeltaState = struct {
        changed_mask: u64 = 0,
        dmask: packed_row.SlotMask = packed_row.slot_mask_empty,
        has_work: bool = false,
        fixed_delta: value.Fp128 = .zero,
    };

    pub const active = gb_dsym_blocks.active;
    pub const lookup_sym = gb_dsym_blocks.lookup_sym;
    pub const lookup_ref = gb_dsym_blocks.lookup_ref;
    pub const clone_config = gb_dsym_blocks.clone_config;
    pub const deinit = gb_dsym_blocks.deinit;
    pub const begin_level = gb_dsym_blocks.begin_level;
    pub const reset = gb_dsym_blocks.reset;
    pub const clear_flat_bufs = gb_dsym_blocks.clear_flat_bufs;
    pub const rebuild_small_group = gb_dsym_blocks.rebuild_small_group;
    pub const add_block = gb_dsym_blocks.add_block;
    pub const find_cell = gb_dsym_blocks.find_cell;
    pub const split_singleton = gb_dsym_blocks.split_singleton;
    pub const restore = gb_dsym_blocks.restore;
    pub const fill_completion = gb_dsym_blocks.fill_completion;
    pub const permuted_fwd = gb_dsym_blocks.permuted_fwd;
    pub const permute_fwd = gb_dsym_blocks.permute_fwd;
    pub const fwd_lookup = gb_dsym_blocks.fwd_lookup;
    pub const permute_fwd_push = gb_dsym_blocks.permute_fwd_push;
    pub const permute_fwd_build = gb_dsym_blocks.permute_fwd_build;
    pub const norm_value = gb_dsym_blocks.norm_value;
    pub const scan_sym = gb_dsym_blocks.scan_sym;
    pub const refine_set_fast3 = gb_dsym_blocks.refine_set_fast3;
    pub const refine_block_by_values = gb_dsym_blocks.refine_block_by_values;
    pub const split_cell_runs = gb_dsym_blocks.split_cell_runs;
    pub const try_refine_fcn_fast4 = gb_dsym_blocks.try_refine_fcn_fast4;
    pub const refine_fcn_step = gb_dsym_search.refine_fcn_step;
    pub const push_fixed_dom_fcn_vals = gb_dsym_search.push_fixed_dom_fcn_vals;
    pub const refine_value = gb_dsym_search.refine_value;
    pub const seed_from_last_win = gb_dsym_search.seed_from_last_win;
    pub const canonicalize = gb_dsym_search.canonicalize;
    pub const step_search = gb_dsym_search.step_search;
    pub const step_slot = gb_dsym_search.step_slot;
    pub const flatten_leaf = gb_dsym_search.flatten_leaf;
    pub const flatten_push_children = gb_dsym_search.flatten_push_children;
    pub const flatten_pop_compound = gb_dsym_search.flatten_pop_compound;
    pub const flatten_value = gb_dsym_search.flatten_value;
    pub const flatten_row = gb_dsym_search.flatten_row;
    pub const refine_bottom_up = gb_dsym_search.refine_bottom_up;
    pub const refine_top_down = gb_dsym_colors.refine_top_down;
    pub const elem_key_less = gb_dsym_colors.elem_key_less;
    pub const same_elem_key = gb_dsym_colors.same_elem_key;
    pub const sort_and_recolor_blocks = gb_dsym_colors.sort_and_recolor_blocks;
    pub const refine_colors = gb_dsym_colors.refine_colors;
    pub const build_perm_cells = gb_dsym_colors.build_perm_cells;
    pub const apply_cell_perm = gb_dsym_colors.apply_cell_perm;
    pub const fp_flat_ordered = gb_dsym_colors.fp_flat_ordered;
    pub const fp_flat_unordered = gb_dsym_colors.fp_flat_unordered;
    pub const eval_flat_node_permuted = gb_dsym_colors.eval_flat_node_permuted;
    pub const fp_flat_permuted = gb_dsym_colors.fp_flat_permuted;
    pub const build_moving_nodes = gb_dsym_colors.build_moving_nodes;
    pub const fp_flat_permuted_subset = gb_dsym_colors.fp_flat_permuted_subset;
    pub const ensure_orbit_cache = gb_dsym_colors.ensure_orbit_cache;
    pub const orbit_epoch = gb_dsym_colors.orbit_epoch;
    pub const orbit_slot_idx = gb_dsym_colors.orbit_slot_idx;
    pub const orb_res_fp = gb_dsym_colors.orb_res_fp;
    pub const orb_try_fast = gb_dsym_colors.orb_try_fast;
    pub const orb_store_cache = gb_dsym_colors.orb_store_cache;
    pub const ordered_salts = gb_dsym_colors.ordered_salts;
    pub const ordered_init = gb_dsym_colors.ordered_init;
    pub const compute_ordered_orbs = gb_dsym_orbit.compute_ordered_orbs;
    pub const orb_compute_ordered = gb_dsym_orbit.orb_compute_ordered;
    pub const mix_set_elem = gb_dsym_orbit.mix_set_elem;
    pub const mix_fcn_pair = gb_dsym_orbit.mix_fcn_pair;
    pub const orb_compute_set = gb_dsym_orbit.orb_compute_set;
    pub const orb_compute_fcn = gb_dsym_orbit.orb_compute_fcn;
    pub const orb_pop_compound = gb_dsym_orbit.orb_pop_compound;
    pub const orb_expand_node = gb_dsym_orbit.orb_expand_node;
    pub const orb_eval_value = gb_dsym_orbit.orb_eval_value;
    pub const min_orbit_acc = gb_dsym_orbit.min_orbit_acc;
    pub const canonical_fp_small = gb_dsym_orbit.canonical_fp_small;
    pub const seed_orbit_parent_var = gb_dsym_orbit.seed_orbit_parent_var;
    pub const seed_orbit_parent = gb_dsym_orbit.seed_orbit_parent;
    pub const canonical_fp_small_delta = gb_dsym_orbit.canonical_fp_small_delta;
    pub const packed_orb_slice = gb_dsym_orbit.packed_orb_slice;
    pub const packed_leaf_orb = gb_dsym_orbit.packed_leaf_orb;
    pub const packed_eval_bitset_const = gb_dsym_orbit.packed_eval_bitset_const;
    pub const packed_eval_bitset_sym = gb_dsym_orbit.packed_eval_bitset_sym;
    pub const packed_eval_bitset = gb_dsym_packed_eval.packed_eval_bitset;
    pub const packed_compute_ordered_const = gb_dsym_packed_eval.packed_compute_ordered_const;
    pub const packed_compute_ordered = gb_dsym_packed_eval.packed_compute_ordered;
    pub const packed_compute_fcn_const = gb_dsym_packed_eval.packed_compute_fcn_const;
    pub const packed_compute_fcn = gb_dsym_packed_eval.packed_compute_fcn;
    pub const packed_eval_compound = gb_dsym_packed_eval.packed_eval_compound;
    pub const packed_eval_step_child = gb_dsym_packed_eval.packed_eval_step_child;
    pub const packed_eval_node = gb_dsym_packed_eval.packed_eval_node;
    pub const mix64_v4 = gb_dsym_packed_eval.mix64_v4;
    pub const mix64_b_v4 = gb_dsym_packed_eval.mix64_b_v4;
    pub const flat_premix = gb_dsym_packed_eval.flat_premix;
    pub const flat_term_premixed = gb_dsym_packed_eval.flat_term_premixed;
    pub const flat_term = gb_dsym_packed_eval.flat_term;
    pub const flat_v4_add = gb_dsym_packed_eval.flat_v4_add;
    pub const flat_v4_sub = gb_dsym_packed_eval.flat_v4_sub;
    pub const flat_add_const_all_from = gb_dsym_packed_eval.flat_add_const_all_from;
    pub const flat_add_const_all = gb_dsym_packed_eval.flat_add_const_all;
    pub const min_orbit_acc_flat_add = gb_dsym_packed_eval.min_orbit_acc_flat_add;
    pub const min_orbit_acc_flat = gb_dsym_packed_eval.min_orbit_acc_flat;
    pub const flat_bitset_word_from = gb_dsym_packed_eval.flat_bitset_word_from;
    pub const flat_bitset_word = gb_dsym_packed_eval.flat_bitset_word;
    pub const packed_orb_pm_ptrs = gb_dsym_packed_eval.packed_orb_pm_ptrs;
    pub const ensure_term_cache = gb_dsym_packed_eval.ensure_term_cache;
    pub const term_cache_idx = gb_dsym_packed_eval.term_cache_idx;
    pub const term_leaf_epoch = gb_dsym_packed_eval.term_leaf_epoch;
    pub const compute_flat_const_term = gb_dsym_flat_term.compute_flat_const_term;
    pub const compute_flat_leaf_term = gb_dsym_flat_term.compute_flat_leaf_term;
    pub const fill_term_cache_slot = gb_dsym_flat_term.fill_term_cache_slot;
    pub const flat_add_one_slice = gb_dsym_flat_term.flat_add_one_slice;
    pub const flat_delta_two_slices = gb_dsym_flat_term.flat_delta_two_slices;
    pub const flat_add_leaf_one = gb_dsym_flat_term.flat_add_leaf_one;
    pub const flat_delta_leaf_uncached = gb_dsym_flat_term.flat_delta_leaf_uncached;
    pub const flat_delta_leaf_cached = gb_dsym_flat_term.flat_delta_leaf_cached;
    pub const flat_full_acc = gb_dsym_flat_term.flat_full_acc;
    pub const flat_apply_slot_delta_core = gb_dsym_flat_term.flat_apply_slot_delta_core;
    pub const flat_step_parent_slot = gb_dsym_flat_term.flat_step_parent_slot;
    pub const flat_step_parent_acc = gb_dsym_flat_term.flat_step_parent_acc;
    pub const seed_packed_orbit_var = gb_dsym_flat_term.seed_packed_orbit_var;
    pub const seed_packed_orbit_parent = gb_dsym_flat_term.seed_packed_orbit_parent;
    pub const flat_apply_delta_slot = gb_dsym_canon.flat_apply_delta_slot;
    pub const packed_orbit_delta_flat = gb_dsym_canon.packed_orbit_delta_flat;
    pub const packed_orbit_delta_fp = gb_dsym_canon.packed_orbit_delta_fp;
    pub const mark_changed_var_slots = gb_dsym_canon.mark_changed_var_slots;
    pub const packed_orbit_full_fp = gb_dsym_canon.packed_orbit_full_fp;
    pub const canonical_fp = gb_dsym_canon.canonical_fp;
    pub const flat_stationary_acc = gb_dsym_canon.flat_stationary_acc;
    pub const canonical_fp_flat = gb_dsym_canon.canonical_fp_flat;
};
