//! Flat value arenas for the general TLA+ engine.
//!
//! Every value lives in one of two append-only arenas and is named by a 32-bit `ValueId`:
//! - the permanent arena (bit 31 clear) holds constants, stored states and their parts.
//!   Values copied in through `promote` are hash-consed, so stored states share their
//!   unchanged parts.
//! - the scratch arena (bit 31 set) holds everything built while one state is expanded. It is reset
//!   as a whole (`reset_scratch`), so evaluation never frees individual values.
//! A permanent value never refers to a scratch value.
//!
//! Functions are kept canonical (domain 1..n is a tuple, a non-empty all-string domain is a record,
//! anything else a sorted `fcn`). Enumerated sets are sorted and duplicate-free under TLC's total
//! order (`value_cmp`). Lazy sets keep their structure and are enumerated on demand by the
//! iterative `ensure` driver, which caches the enumeration next to the lazy entry.
//!
//! No function in this file recurses: every walk over a value uses an explicit stack.
//!
//! `ValuePool` keeps its fields here; its methods live in the `value_*.zig` siblings and are
//! bound back below as one-line `pub const` aliases.
const builtin = @import("builtin");
const types = @import("types.zig");
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const v_agg = @import("value_agg.zig");
const v_ensure = @import("value_ensure.zig");
const v_fcn = @import("value_fcn.zig");
const v_lazy = @import("value_lazy.zig");
const v_life = @import("value_life.zig");
const v_make = @import("value_make.zig");
const v_pair = @import("value_pair.zig");
const value_fmt = @import("value_fmt.zig");
const v_mat = @import("value_mat.zig");
const v_cmp = @import("value_cmp.zig");
const v_eq = @import("value_eq.zig");
const v_contains = @import("value_contains.zig");
const v_memchk = @import("value_memchk.zig");
const v_fp = @import("value_fp.zig");
const v_promote = @import("value_promote.zig");
const v_cursor = @import("value_cursor.zig");

/// Truncates `list` to `new_len` without ReleaseSafe dead-tail `0xAA` poison memsets.
pub inline fn truncate_list(list: anytype, new_len: usize) void {
    assert(new_len <= list.items.len);
    assert(list.items.len <= list.capacity);
    if (builtin.mode == .debug) {
        list.shrinkRetainingCapacity(new_len);
    } else {
        list.items.len = new_len;
    }
}

pub const StrId = intern.StrId;
pub const ValueId = u32;
pub const none: ValueId = intern.invalid_id;
pub const scratch_bit: u32 = 1 << 31;
pub const arena_entries_max: u32 = scratch_bit - 2;
pub const scratch_ids_default_max: u32 = 1 << 28;
pub const tlc_int_min: i64 = -2147483648;
pub const tlc_int_max: i64 = 2147483647;
pub const small_int_min: i64 = -1024;
pub const small_int_max: i64 = 1024;
pub const subset_enum_max: u32 = 26;
pub const fcn_set_enum_max: u64 = 50_000_000;
pub const product_enum_max: u64 = 50_000_000;
pub const interval_enum_max: u64 = 50_000_000;

pub const small_int_count: u32 = @intCast(small_int_max - small_int_min + 1);
pub const false_id: ValueId = 0;
pub const true_id: ValueId = 1;
pub const empty_tuple_id: ValueId = 2;
pub const empty_set_id: ValueId = 3;
pub const small_int_base: ValueId = 9;
pub const small_int_end: ValueId = small_int_base + small_int_count;
pub const small_int_zero: ValueId = small_int_base + @as(u32, @intCast(-small_int_min));

comptime {
    assert(small_int_min < 0);
    assert(small_int_max > 0);
    assert(scratch_bit == 0x8000_0000);
    assert(@sizeOf(Entry) <= 24);
}

pub const Error = error{ EvalFailed, OutOfMemory };

pub const Tag = enum(u8) {
    undef,
    bool_v,
    int_v,
    str_v,
    model_v,
    tuple,
    record,
    fcn,
    set_enum,
    interval,
    subset,
    fcn_set,
    rec_set,
    cross,
    seq_set,
    k_subset,
    cup,
    cap,
    diff,
    union_set,
    filter_set,
    inf_nat,
    inf_int,
    inf_real,
    inf_string,
    any_set,
    lazy_fcn,
};

/// One arena slot. Field meaning depends on the tag:
/// bool/int: `i`. str/model: `a` = StrId. tuple/set_enum/cross/union_set: `n` kids at `a`.
/// record: `n` names then `n` values at `a`. fcn: `n` domain values then `n` values at `a`.
/// rec_set: `n` names then `n` sets at `a`. interval: `i` = lo, `a`/`b` = hi (low/high halves).
/// subset/seq_set: `a` = base. fcn_set: `a` = domain, `b` = range. k_subset: `a` = base, `b` = k.
/// cup/cap/diff: `a`, `b`. filter_set: `a` = base, `b` = evaluator handle.
/// lazy_fcn: `n` override keys then `n` values at `a`, `b` = evaluator handle.
/// Structured lazy sets keep their known size in `i` (-1 when unknown).
pub const Entry = struct {
    tag: Tag,
    /// Every enumerable lazy set reachable from this value has a cached enumeration.
    deep: bool = false,
    /// Membership tests against this set need no further preparation.
    prep: bool = false,
    /// The set is enumerable (always true for non-sets).
    fin: bool = true,
    n: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    i: i64 = 0,
};

pub const Where = enum(u1) { perm = 0, scratch = 1 };

pub const Fp128 = struct {
    lo: u64 = 0,
    hi: u64 = 0,

    pub const zero: Fp128 = .{ .lo = 0, .hi = 0 };

    pub inline fn is_zero(self: Fp128) bool {
        comptime assert(@sizeOf(Fp128) == 16);
        comptime assert(@bitSizeOf(u64) == 64);
        return (self.lo | self.hi) == 0;
    }

    pub inline fn eql(a: Fp128, b: Fp128) bool {
        comptime assert(@sizeOf(Fp128) == 16);
        comptime assert(@bitSizeOf(u64) == 64);
        return a.lo == b.lo and a.hi == b.hi;
    }

    pub fn fold64(self: Fp128) u64 {
        assert(@bitSizeOf(u64) == 64);
        assert(@sizeOf(Fp128) == 16);
        return self.lo ^ std.math.rotl(u64, self.hi, 31);
    }
};

pub const Arena = struct {
    entries: std.ArrayList(Entry) = .empty,
    ids: std.ArrayList(u32) = .empty,
    fps: std.ArrayList(Fp128) = .empty,
    enums: std.ArrayList(ValueId) = .empty,

    pub fn deinit(self: *Arena, gpa: std.mem.Allocator) void {
        assert(self.entries.items.len == self.fps.items.len);
        assert(self.entries.items.len == self.enums.items.len);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn reset(self: *Arena) void {
        assert(self.entries.items.len == self.fps.items.len);
        assert(self.entries.items.len == self.enums.items.len);
        truncate_list(&self.entries, 0);
        truncate_list(&self.ids, 0);
        truncate_list(&self.fps, 0);
        truncate_list(&self.enums, 0);
    }

    pub inline fn reserve_one(
        self: *Arena,
        gpa: std.mem.Allocator,
        kids_len: usize,
    ) error{OutOfMemory}!void {
        assert(self.entries.items.len == self.fps.items.len);
        assert(self.entries.items.len == self.enums.items.len);
        const n = self.entries.items.len + 1;
        const k = self.ids.items.len + kids_len;
        if (n <= self.entries.capacity and
            n <= self.fps.capacity and
            n <= self.enums.capacity and
            k <= self.ids.capacity) return;
        return self.reserve_one_slow(gpa, kids_len);
    }

    /// Appends `e` with a zero fingerprint and no enum cache; `reserve_one` must have run.
    pub inline fn push_entry(self: *Arena, e: Entry) void {
        assert(self.entries.items.len < self.entries.capacity);
        assert(self.entries.items.len == self.fps.items.len);
        self.entries.appendAssumeCapacity(e);
        self.fps.appendAssumeCapacity(.zero);
        self.enums.appendAssumeCapacity(none);
    }

    fn grow_arena_cap(cur: usize, need: usize) usize {
        assert(need > 0);
        assert(cur < need);
        if (cur == 0) return @max(need, 64);
        const mult: usize = if (cur < 256) 2 else 4;
        const grown = cur *| mult;
        return if (grown < need) need else grown;
    }

    noinline fn reserve_one_slow(
        self: *Arena,
        gpa: std.mem.Allocator,
        kids_len: usize,
    ) error{OutOfMemory}!void {
        assert(self.entries.items.len == self.fps.items.len);
        assert(self.entries.items.len == self.enums.items.len);
        const need_n = self.entries.items.len + 1;
        const need_k = self.ids.items.len + kids_len;
        if (need_k > self.ids.capacity) {
            const cap_k = @min(grow_arena_cap(self.ids.capacity, need_k), std.math.maxInt(u32));
            try self.ids.ensureTotalCapacityPrecise(gpa, cap_k);
        }
        if (need_n > self.entries.capacity) {
            const cap = grow_arena_cap(self.entries.capacity, need_n);
            try self.entries.ensureTotalCapacityPrecise(gpa, cap);
            if (self.fps.capacity < cap) try self.fps.ensureTotalCapacityPrecise(gpa, cap);
            if (self.enums.capacity < cap) try self.enums.ensureTotalCapacityPrecise(gpa, cap);
            return;
        }
        if (need_n > self.fps.capacity) {
            try self.fps.ensureTotalCapacityPrecise(gpa, grow_arena_cap(self.fps.capacity, need_n));
        }
        if (need_n > self.enums.capacity) {
            try self.enums.ensureTotalCapacityPrecise(
                gpa,
                grow_arena_cap(self.enums.capacity, need_n),
            );
        }
    }
};

pub const Task = enum(u32) { deep, prep };

pub const EpochMap = v_life.EpochMap;

pub const MonoKind = v_cursor.MonoKind;

pub const IntPrune = v_cursor.IntPrune;

pub const ProductCursor = v_cursor.ProductCursor;

pub const ScratchEnumDirty = struct {
    slot: u32,
    deep: bool,
    prep: bool,
};

pub const PoolScratchMark = struct {
    entries: u32,
    ids: u32,
    lazy_end: u32,
    dirty_len: u32,
    prev_mark_entries: u32,
};

pub const ValuePool = struct {
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    arenas: [2]Arena,
    buckets: std.ArrayList(u32),
    bucket_used: u32,
    small_ints: std.ArrayList(ValueId),
    str_vals: std.ArrayList(ValueId),
    model_vals: std.ArrayList(ValueId),
    str_hashes: std.ArrayList(Fp128),
    bool_ids: [2]ValueId,
    inf_ids: [5]ValueId,
    empty_tuple: ValueId,
    empty_set: ValueId,
    err_msg: std.ArrayList(u8),
    // Capture before the evaluator is reused by a diagnostic handler.
    fault_origin: types.FaultOrigin = .ordinary,
    fault_operator: ?types.ModuleOp = null,
    fault_wrapper: types.FaultWrapper = .direct,
    cmp_stack: std.ArrayList(u32),
    eq_stack: std.ArrayList(u32),
    mem_stack: std.ArrayList(u32),
    ens_stack: std.ArrayList(u32),
    fp_stack: std.ArrayList(u32),
    fmt_stack: std.ArrayList(u32),
    pro_stack: std.ArrayList(u32),
    pro_map: EpochMap(u32, u32),
    sort_tmp: std.ArrayList(u32),
    sort_buf: std.ArrayList(u32),
    gen_idx: std.ArrayList(u32),
    gen_kids: std.ArrayList(u32),
    mat_out: std.ArrayList(u32),
    kid_buf: std.ArrayList(u32),
    set_scratch: std.ArrayList(ValueId),
    /// Non-null only on parallel worker clones; points read-only to the master permanent arena.
    shared_perm: ?*const Arena = null,
    shared_perm_pool: ?*const ValuePool = null,
    /// Optional read-only current-level frontier arena shared by parallel workers.
    shared_curr: ?*const Arena = null,
    /// Number of entries in `shared_curr` (0 when no shared frontier arena is bound).
    curr_entries: u32 = 0,
    /// Entry count at which a scratch allocation fails with EvalFailed ("value arena is
    /// full"). `arena_entries_max` except while a caller bounds an attempt it can redo
    /// another way (`eval.ModelEnv.assumption_holds_vm`).
    scratch_entries_max: u32 = arena_entries_max,
    scratch_ids_max: u32 = scratch_ids_default_max,
    /// Read-only view of master's `small_ints` for worker pools.
    small_ints_ro: []const ValueId = &.{},
    /// Worker-local caches avoiding any writes into read-only `shared_perm` / `shared_curr`.
    worker_enums: EpochMap(ValueId, ValueId) = .empty,
    worker_fps: EpochMap(ValueId, Fp128) = .empty,
    worker_flags: EpochMap(ValueId, u8) = .empty,
    /// Set if a parallel worker needs to intern a new string (triggers serial level fallback).
    need_serial: bool = false,
    /// A value the core (compare, equality, membership) needed deep but may not make deep
    /// itself: set with an `EvalFailed` by `need_deep`, taken by a driver (`take_demand`).
    demand: ValueId = none,
    /// Optional cap on set materialization size during speculative compilation (0 = unlimited).
    enum_cap: u32 = 0,
    /// Monotonic counter bumped on `reset_scratch` so VM caches detect stale scratch IDs.
    scratch_epoch: u64 = 1,
    /// Upper bound (`max_handle + 1`) of lazy handles allocated in scratch since `reset_scratch`.
    scratch_lazy_end: u32 = 0,
    /// Upper bound (`max_handle + 1`) of lazy handles promoted into the permanent arena.
    perm_lazy_end: u32 = 0,
    /// Undo log for pre-mark scratch entries mutated during rewindable loops.
    scratch_enum_dirty: std.ArrayList(ScratchEnumDirty) = .empty,
    scratch_rewind_depth: u32 = 0,
    scratch_mark_entries: u32 = 0,
    /// Reusable scratch buffers for packed-row materialization (avoids per-call stack `memset`).
    mat_vals: [256]ValueId = @splat(none),
    mat_bitset: [512]ValueId = @splat(none),

    // ---------------------------------------------------------------- printing

    pub const init_in_place = v_life.init_in_place;
    pub const deinit = v_life.deinit;
    pub const init_worker = v_life.init_worker;
    pub const deinit_worker = v_life.deinit_worker;
    pub const sync_worker = v_life.sync_worker;
    pub fn fault(self: *const ValuePool, phase: types.EvalPhase) types.EvalFault {
        assert(self.consistent());
        assert(phase != .none);
        return .{ .phase = phase, .origin = self.fault_origin, .operator = self.fault_operator };
    }

    pub const consistent = v_life.consistent;
    pub const reset_scratch = v_life.reset_scratch;
    pub const push_scratch_mark = v_life.push_scratch_mark;
    pub const advance_scratch_mark = v_life.advance_scratch_mark;
    pub const pop_scratch_mark = v_life.pop_scratch_mark;
    pub const rewind_scratch = v_life.rewind_scratch;
    pub const note_scratch_dirty = v_life.note_scratch_dirty;
    pub const scratch_count = v_life.scratch_count;
    pub const perm_count = v_life.perm_count;
    pub const PermSnapshot = v_life.PermSnapshot;
    pub const capture_perm_snapshot = v_life.capture_perm_snapshot;
    pub const restore_perm_snapshot = v_life.restore_perm_snapshot;
    pub const is_scratch = v_make.is_scratch;
    pub const is_readonly_id = v_make.is_readonly_id;
    pub const ArenaRef = v_make.ArenaRef;
    pub const read_arena = v_make.read_arena;
    pub const local_slot = v_make.local_slot;
    pub const arena_of = v_make.arena_of;
    pub const slot = v_make.slot;
    pub const get = v_make.get;
    pub const entry_ptr = v_make.entry_ptr;
    pub const enum_slot = v_make.enum_slot;
    pub const tag = v_make.tag;
    pub const kid = v_make.kid;
    pub const kids_slice = v_make.kids_slice;
    pub const has_kids = v_make.has_kids;
    pub const kid_slots = v_make.kid_slots;
    pub const value_kid_range = v_make.value_kid_range;
    pub const aliases_pool = v_make.aliases_pool;
    pub const entries_used = v_make.entries_used;
    pub const alloc = v_make.alloc;
    pub const assert_perm_kids = v_make.assert_perm_kids;
    pub const fail = v_life.fail;
    pub const fail_value = v_life.fail_value;
    pub const msg_reset = v_life.msg_reset;
    pub const msg_text = v_life.msg_text;
    pub const msg_print = v_life.msg_print;
    pub const msg_val = v_life.msg_val;
    pub const error_text = v_life.error_text;
    pub const restore_err_len = v_life.restore_err_len;
    pub const is_bool = v_make.is_bool;
    pub const is_small_int = v_make.is_small_int;
    pub const small_int_of = v_make.small_int_of;
    pub const mk_small_int = v_make.mk_small_int;
    pub const mk_bool = v_make.mk_bool;
    pub const mk_int = v_make.mk_int;
    pub const mk_int_in = v_make.mk_int_in;
    pub const check_int = v_make.check_int;
    pub const mk_str = v_make.mk_str;
    pub const mk_model = v_make.mk_model;
    pub const mk_str_text = v_make.mk_str_text;
    pub const mk_inf = v_make.mk_inf;
    pub const int_of = v_make.int_of;
    pub const bool_of = v_make.bool_of;
    pub const str_of = v_make.str_of;
    pub const text_of = v_make.text_of;
    pub const is_deep = v_make.is_deep;
    pub const all_deep = v_make.all_deep;
    pub const mk_tuple = v_make.mk_tuple;
    pub const mk_tuple_append = v_make.mk_tuple_append;
    pub const mk_tuple_tail = v_make.mk_tuple_tail;
    pub const mk_sub_tuple = v_make.mk_sub_tuple;
    pub const mk_tuple_in = v_make.mk_tuple_in;
    pub const mk_tuple2_scratch = v_make.mk_tuple2_scratch;
    pub const mk_tuple_flags = v_make.mk_tuple_flags;
    pub const is_fcn_tuple = v_make.is_fcn_tuple;
    pub const mk_record_sorted = v_agg.mk_record_sorted;
    pub const alloc_from_kid_buf = v_agg.alloc_from_kid_buf;
    pub const find_perm_record = v_agg.find_perm_record;
    pub const find_perm_record2 = v_agg.find_perm_record2;
    pub const mk_record = v_agg.mk_record;
    pub const mk_fcn_sorted = v_agg.mk_fcn_sorted;
    pub const is_one_to_n = v_agg.is_one_to_n;
    pub const mk_fcn_pairs = v_agg.mk_fcn_pairs;
    pub const mk_set = v_agg.mk_set;
    pub const mk_set_raw = v_agg.mk_set_raw;
    pub const int_range_bounds = v_agg.int_range_bounds;
    pub const should_stream = v_agg.should_stream;
    pub const is_raw_set = v_agg.is_raw_set;
    pub const is_sorted_set = v_agg.is_sorted_set;
    pub const set_kids_slice = v_agg.set_kids_slice;
    pub const set_lower_bound = v_agg.set_lower_bound;
    pub const core_cmp_deep = v_agg.core_cmp_deep;
    pub const mk_set_sorted = v_agg.mk_set_sorted;
    pub const mk_set_filtered = v_agg.mk_set_filtered;
    pub const mk_interval = v_lazy.mk_interval;
    pub const interval_hi = v_lazy.interval_hi;
    pub const known_size = v_lazy.known_size;
    pub const is_definitely_nonempty = v_lazy.is_definitely_nonempty;
    pub const mk_subset = v_lazy.mk_subset;
    pub const mk_fcn_set = v_lazy.mk_fcn_set;
    pub const mk_rec_set = v_lazy.mk_rec_set;
    pub const mk_cross = v_lazy.mk_cross;
    pub const mk_seq_set = v_lazy.mk_seq_set;
    pub const mk_k_subset = v_lazy.mk_k_subset;
    pub const mk_binary_set = v_lazy.mk_binary_set;
    pub const mk_union_set = v_lazy.mk_union_set;
    pub const mk_filter_set = v_lazy.mk_filter_set;
    pub const mk_lazy_fcn_dom = v_lazy.mk_lazy_fcn_dom;
    pub const is_set_tag = v_fcn.is_set_tag;
    pub const is_set = v_fcn.is_set;
    pub const is_fcn_like = v_fcn.is_fcn_like;
    pub const enumerable = v_fcn.enumerable;
    pub const is_derived = v_fcn.is_derived;
    pub const fcn_len = v_fcn.fcn_len;
    pub const fcn_dom_at = v_fcn.fcn_dom_at;
    pub const fcn_val_at = v_fcn.fcn_val_at;
    pub const fcn_find_fast = v_fcn.fcn_find_fast;
    pub const fcn_dom_contains_fast = v_fcn.fcn_dom_contains_fast;
    pub const fcn_find = v_fcn.fcn_find;
    pub const record_kids = v_fcn.record_kids;
    pub const tuple_kids = v_fcn.tuple_kids;
    pub const record_field_fast = v_fcn.record_field_fast;
    pub const fcn_apply_fast = v_fcn.fcn_apply_fast;
    pub const fcn_apply_pair_fast = v_fcn.fcn_apply_pair_fast;
    pub const fcn_apply = v_fcn.fcn_apply;
    pub const fcn_replace = v_fcn.fcn_replace;
    pub const fcn_at_at_singleton = v_fcn.fcn_at_at_singleton;
    pub const domain = v_fcn.domain;
    pub const PairRange = v_pair.PairRange;
    pub const is_scalar_tag = v_pair.is_scalar_tag;
    pub const cmp_scalar_entries = v_pair.cmp_scalar_entries;
    pub const bsearch_slice_pos = v_pair.bsearch_slice_pos;
    pub const bsearch_set_enum_deep = v_pair.bsearch_set_enum_deep;
    pub const bsearch_kids = v_pair.bsearch_kids;
    pub const pair_prefix_range = v_pair.pair_prefix_range;
    pub const pair_contains_fast = v_pair.pair_contains_fast;
    pub const ensure = v_ensure.ensure;
    pub const meet_demand = v_ensure.meet_demand;
    pub const need_deep = v_ensure.need_deep;
    pub const take_demand = v_ensure.take_demand;
    pub const task_done = v_ensure.task_done;
    pub const elems = v_ensure.elems;
    pub const not_enumerable = v_ensure.not_enumerable;
    pub const cached_enum = v_ensure.cached_enum;
    pub const elem_count = v_ensure.elem_count;
    pub const elem_at = v_ensure.elem_at;
    pub const finite_size = v_ensure.finite_size;
    pub const set_size = v_ensure.set_size;
    pub const lazy_index_at = v_lazy.lazy_index_at;
    pub const lazy_sample = v_lazy.lazy_sample;
    pub const where_of = v_lazy.where_of;
    pub const enum_limit = v_lazy.enum_limit;
    pub const materialize = v_mat.materialize;
    pub const enum_chain = v_mat.enum_chain;
    pub const mk_k_subset_enum = v_mat.mk_k_subset_enum;
    pub const odometer_step = v_mat.odometer_step;
    pub const odometer_step_sizes = v_mat.odometer_step_sizes;
    pub const sort_dedup_slice = v_mat.sort_dedup_slice;
    pub const sort_dedup = v_mat.sort_dedup;
    pub const merge_sort = v_mat.merge_sort;
    pub const value_cmp = v_cmp.value_cmp;
    pub const kind_name = v_cmp.kind_name;
    pub const core_cmp = v_cmp.core_cmp;
    pub const model_type = v_cmp.model_type;
    pub const check_model_compat = v_cmp.check_model_compat;
    pub const try_cmp_scalar = v_cmp.try_cmp_scalar;
    pub const try_cmp_scalar_tuple = v_cmp.try_cmp_scalar_tuple;
    pub const is_shallow_compound = v_cmp.is_shallow_compound;
    pub const cmp_shallow_kids = v_cmp.cmp_shallow_kids;
    pub const try_cmp_slice_inline = v_cmp.try_cmp_slice_inline;
    pub const try_cmp_record_inline = v_cmp.try_cmp_record_inline;
    pub const try_cmp_shallow = v_cmp.try_cmp_shallow;
    pub const slice_fast = v_cmp.slice_fast;
    pub const is_scalar = v_cmp.is_scalar;
    pub const is_inf = v_cmp.is_inf;
    pub const is_user_set = v_cmp.is_user_set;
    pub const is_enumerable_filter_set = v_cmp.is_enumerable_filter_set;
    pub const has_lazy_one = v_cmp.has_lazy_one;
    pub const any_has_lazy = v_cmp.any_has_lazy;
    pub const has_lazy = v_cmp.has_lazy;
    pub const enum_for_core = v_cmp.enum_for_core;
    pub const push_pairs_rev = v_cmp.push_pairs_rev;
    pub const value_eq = v_eq.value_eq;
    pub const mem_eq = v_eq.mem_eq;
    pub const core_eq = v_eq.core_eq;
    pub const fail_overridden_cmp = v_eq.fail_overridden_cmp;
    pub const fail_enum_cup = v_eq.fail_enum_cup;
    pub const fail_enum_cap = v_eq.fail_enum_cap;
    pub const fail_enum_filter = v_eq.fail_enum_filter;
    pub const MemStep = v_contains.MemStep;
    pub const try_fast_contains = v_contains.try_fast_contains;
    pub const check_prod_membership = v_contains.check_prod_membership;
    pub const contains = v_contains.contains;
    pub const mem_begin = v_contains.mem_begin;
    pub const mem_step = v_contains.mem_step;
    pub const mem_push = v_contains.mem_push;
    pub const core_contains = v_contains.core_contains;
    pub const cmp_record_slices = v_memchk.cmp_record_slices;
    pub const same_domain_fast = v_memchk.same_domain_fast;
    pub const mem_check_slice_scalar = v_memchk.mem_check_slice_scalar;
    pub const mem_check_slice_mid = v_memchk.mem_check_slice_mid;
    pub const mem_subset = v_memchk.mem_subset;
    pub const mem_fcn_set = v_memchk.mem_fcn_set;
    pub const mem_rec_set = v_memchk.mem_rec_set;
    pub const mem_cross = v_memchk.mem_cross;
    pub const mem_seq = v_memchk.mem_seq;
    pub const mem_inf = v_memchk.mem_inf;
    pub const hash_seed = v_fp.hash_seed;
    pub const hash_seed2 = v_fp.hash_seed2;
    pub const mix_add = v_fp.mix_add;
    pub const mix_add2 = v_fp.mix_add2;
    pub const mix_finish = v_fp.mix_finish;
    pub const mix_finish2 = v_fp.mix_finish2;
    pub const int_fp = v_fp.int_fp;
    pub const str_hash = v_fp.str_hash;
    pub const fp_cached_opt = v_fp.fp_cached_opt;
    pub const try_fp_tuple_leaf = v_fp.try_fp_tuple_leaf;
    pub const try_fp_direct = v_fp.try_fp_direct;
    pub const value_fp = v_fp.value_fp;
    pub const fp_cached = v_fp.fp_cached;
    pub const fp_compute = v_fp.fp_compute;
    pub const promote = v_promote.promote;
    pub const promote_keep_lazy = v_promote.promote_keep_lazy;
    pub const promote_preserve_derived = v_promote.promote_preserve_derived;
    pub const has_lazy_above = v_promote.has_lazy_above;
    pub const promote_from = v_promote.promote_from;
    pub const clone_to_scratch_from = v_promote.clone_to_scratch_from;
    pub const struct_hash = v_promote.struct_hash;
    pub const intern_find = v_promote.intern_find;
    pub const format_value = value_fmt.format_value;
    pub const is_ident = value_fmt.is_ident;
    pub const fmt_string = value_fmt.fmt_string;
};

pub const sat_mul = v_agg.sat_mul;

pub const sat_pow = v_agg.sat_pow;

pub const binomial = v_agg.binomial;

// ==================================================================== tests

test {
    _ = @import("value_tests.zig");
}
