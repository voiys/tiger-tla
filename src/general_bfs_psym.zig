//! Packed symmetry plan: per-slot orbit tables for packed-row canonicalization.
const std = @import("std");
const value = @import("value.zig");
const packed_row = @import("packed_row.zig");

const gb_sym_util = @import("general_bfs_sym_util.zig");
const OrbRes = gb_sym_util.OrbRes;
const max_small_group = gb_sym_util.max_small_group;

const gb_psym_init = @import("general_bfs_psym_init.zig");
const gb_psym_leaves = @import("general_bfs_psym_leaves.zig");

/// Precomputed schema & global-leaf symmetry orbit table for packed-row BFS (`|G| <= 48`).
pub const PackedSymPlan = struct {
    pub const max_slot_orb: usize = 8;

    active: bool = false,
    m: u8 = 0,
    node_meta_off: []u32 = &.{},
    key_is_sym: []bool = &.{},
    key_fps: []value.Fp128 = &.{},
    univ_off: []u32 = &.{},
    univ_has_sym: []bool = &.{},
    univ_is_sym: []bool = &.{},
    univ_fps: []value.Fp128 = &.{},
    empty_set_fp: value.Fp128 = .zero,
    leaf_orbs: std.ArrayList(OrbRes) = .empty,
    leaf_sym_fps: std.ArrayList(value.Fp128) = .empty,
    leaf_pm_lo: std.ArrayList(u64) = .empty,
    leaf_pm_hi: std.ArrayList(u64) = .empty,
    synced_leaves: u32 = 0,
    flat_active: bool = false,
    m_pad: u8 = 0,
    slot_perm_lo: []u64 = &.{},
    slot_perm_hi: []u64 = &.{},
    slot_fixed: [packed_row.max_flat_slots]bool = @splat(false),
    slot_orb_k: [packed_row.max_flat_slots]u8 = @splat(0),
    slot_orb_off: [packed_row.max_flat_slots]u16 = @splat(0),
    slot_orb_basis: []value.Fp128 = &.{},
    slot_orb_idx: []u8 = &.{},
    slot_basis: [packed_row.max_flat_slots]value.Fp128 = @splat(value.Fp128.zero),
    raw_slot_ui: [packed_row.max_flat_slots]u8 = @splat(0),
    raw_slot_word: [packed_row.max_flat_slots]u8 = @splat(0),
    bit_perm_lo: []u64 = &.{},
    bit_perm_hi: []u64 = &.{},

    pub const FlatWalkFrame = struct {
        node_idx: u16,
        src_base: u16,
        dst_base: [max_small_group]u16,
    };

    pub const deinit = gb_psym_init.deinit;
    pub const init = gb_psym_init.init;
    pub const init_univs = gb_psym_init.init_univs;
    pub const match_orbit_bijection = gb_psym_init.match_orbit_bijection;
    pub const walk_flat_fcn = gb_psym_init.walk_flat_fcn;
    pub const walk_flat_var = gb_psym_init.walk_flat_var;
    pub const init_flat_bitsets = gb_psym_init.init_flat_bitsets;
    pub const build_flat_soa = gb_psym_init.build_flat_soa;
    pub const free_flat_soa = gb_psym_init.free_flat_soa;
    pub const build_slot_orbits = gb_psym_init.build_slot_orbits;
    pub const init_flat_perm = gb_psym_leaves.init_flat_perm;
    pub const append_orb_entry = gb_psym_leaves.append_orb_entry;
    pub const append_compact_leaf_header = gb_psym_leaves.append_compact_leaf_header;
    pub const append_compact_leaf = gb_psym_leaves.append_compact_leaf;
    pub const append_compact_leaf_flat = gb_psym_leaves.append_compact_leaf_flat;
    pub const sync_global_leaves = gb_psym_leaves.sync_global_leaves;
    pub const copy_orbit_leaf = gb_psym_leaves.copy_orbit_leaf;
    pub const copy_from_worker = gb_psym_leaves.copy_from_worker;
};
