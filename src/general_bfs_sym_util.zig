//! Symmetry helper types and small functions shared by the BFS symmetry modules.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const invalid = intern.invalid_id;
const no_parent = fpset_mod.no_parent;

const gb_dsym = @import("general_bfs_dsym.zig");
const gb_psym = @import("general_bfs_psym.zig");
const general_bfs = @import("general_bfs.zig");
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const max_sym_elems = general_bfs.max_sym_elems;
const PackedSymPlan = gb_psym.PackedSymPlan;

pub fn sym_order_weight(p: *const value.ValuePool, v: ValueId) u64 {
    assert(v != none);
    const e = p.get(v);
    assert(e.tag != .undef);
    return switch (e.tag) {
        .bool_v, .int_v, .str_v, .model_v => 0,
        .tuple, .record, .fcn => blk: {
            if (e.n == 0) break :blk 0;
            const start: u32 = if (e.tag == .tuple) 0 else e.n;
            const vals = p.kids_slice(v)[start .. start + e.n];
            for (vals) |kv| {
                const kt = p.tag(kv);
                if (kt != .bool_v and kt != .int_v and kt != .str_v and kt != .model_v) {
                    break :blk 2;
                }
            }
            break :blk 1;
        },
        .lazy_fcn => 2,
        else => if (value.ValuePool.is_set_tag(e.tag)) 3 else 4,
    };
}

// ==================================================================== the checker

pub const Failure = struct {
    status: types.CheckStatus,
    name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// state ids of the trace (the last one may be `trace_extra` instead)
    trace_to: u32 = no_parent,
    /// a successor that is not (or not yet) stored, appended after `trace_to`
    extra_row: ?[]const ValueId = null,
    extra_act: i32 = -1,
    queue_adjust: u64 = 0,
    /// True when the failing successor was already stored in the model.
    stored_extra: bool = false,
    /// TLC's error code for an evaluation error (`eval_code_invariant`/`eval_code_spec`), or 0.
    eval_code: u16 = 0,
    /// the evaluation error happened on a state outside the model
    eval_nested: bool = false,
    initial_violation: bool = false,
    safety_temporal: bool = false,
    /// Pre-formatted trace from an on-the-fly safety temporal monitor or periodic liveness check.
    custom_trace: ?[]const u8 = null,
    periodic_result: ?types.CheckResult = null,
    /// Violated invariant index for Mode B unreduced trace verification.
    violated_inv_idx: u32 = invalid,
};

pub const PermMap = std.AutoHashMapUnmanaged(u32, u32);

pub const max_flat_sym: usize = 32;

pub const FlatPerm = struct {
    from_id: [max_flat_sym]ValueId = @splat(none),
    to_id: [max_flat_sym]ValueId = @splat(none),
    len: u8 = 0,
};

/// Sorts `keys` (all model values of one type) by name id, permuting `vals` alongside when given.
/// False (nothing changed) when they are not all of one model type or exceed 16 entries.
pub fn try_sort_model_pairs(
    pool: *const value.ValuePool,
    keys: []ValueId,
    vals: ?[]ValueId,
) bool {
    assert(vals == null or vals.?.len == keys.len);
    assert(pool.empty_set != none);
    if (keys.len == 0 or keys.len > 16) return false;
    const first = pool.get(keys[0]);
    if (first.tag != .model_v) return false;
    const mt = first.b;
    var str_ids: [16]u32 = undefined;
    str_ids[0] = first.a;
    for (keys[1..], 1..) |k, idx| {
        const e = pool.get(k);
        if (e.tag != .model_v or e.b != mt) return false;
        str_ids[idx] = e.a;
    }
    var i: usize = 1;
    while (i < keys.len) : (i += 1) {
        const ks = str_ids[i];
        const kv = keys[i];
        const vv = if (vals) |vs| vs[i] else none;
        var j = i;
        while (j > 0 and str_ids[j - 1] > ks) : (j -= 1) {
            str_ids[j] = str_ids[j - 1];
            keys[j] = keys[j - 1];
            if (vals) |vs| vs[j] = vs[j - 1];
        }
        str_ids[j] = ks;
        keys[j] = kv;
        if (vals) |vs| vs[j] = vv;
    }
    return true;
}

pub const direct_sym_threshold: u64 = 1;

pub const max_sym_blocks: usize = 8;

pub const SymElemRef = struct {
    block: u8,
    idx: u8,
};

pub const SymCell = struct {
    block: u8,
    src: u64,
    dst: u64,
};

pub const SymUndo = struct {
    ci: u8,
    prev: SymCell,
};

pub const SymRel = enum(u8) { eq, lt };

pub const SymFrame = struct {
    k: u32,
    rel: SymRel,
    branch_ci: u8,
    branch_u: u8,
    rem_dst: u64,
    undo_base: u32,
    cell_count_base: u8,
    child_undo_base: u32,
    child_cell_count: u8,
};

pub const SymBranch = struct {
    ci: u8,
    u: u8,
};

pub const RefineResult = union(enum) {
    invariant,
    resolved,
    need_branch: SymBranch,
};

pub fn sat_factorial(n: usize) u64 {
    assert(n <= max_sym_elems);
    assert(direct_sym_threshold >= 1);
    var acc: u64 = 1;
    var k: u64 = 2;
    while (k <= n) : (k += 1) acc = acc *| k;
    return acc;
}

pub fn low_bits(mask: u64, count: u32) u64 {
    assert(@popCount(mask) >= count);
    assert(count <= 64);
    var rem = mask;
    var out: u64 = 0;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const bit = rem & (~rem +% 1);
        out |= bit;
        rem ^= bit;
    }
    assert(@popCount(out) == count);
    return out;
}

pub fn block_full_mask(len: u8) u64 {
    assert(len >= 1);
    assert(len <= 64);
    const full: u64 = if (len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(len)) - 1;
    assert(@popCount(full) == len);
    return full;
}

pub const max_flat_nodes: usize = 4096;

pub const max_perm_cells: usize = 8;

pub const direct_fp_salt_lo: u64 = 0xD1AE_C759_4D00_0001;

pub const direct_fp_salt_hi: u64 = 0x594D_4650_5341_4C54;

pub const FlatKind = enum(u8) {
    const_val,
    sym_elem,
    tuple,
    record,
    set_enum,
    fcn,
};

pub const FlatNode = struct {
    kind: FlatKind,
    elem_idx: u8 = 0,
    child_start: u32 = 0,
    child_len: u32 = 0,
    meta_start: u32 = 0,
    fp: value.Fp128 = .zero,
};

pub const BuildFrame = struct {
    id: ValueId,
    expanded: bool = false,
    node_base: u32 = 0,
    child_base: u32 = 0,
    meta_base: u32 = 0,
    out_base: u32 = 0,
    child_count: u32 = 0,
};

pub const PermCell = struct {
    block: u8,
    len: u8,
    dst_start: u8,
    src: [5]u8 = undefined,
};

pub const max_small_group: usize = 48;

pub const max_small_elems: usize = 10;

pub const orbit_cache_size: usize = 8192;

pub const orbit_cache_mask: usize = orbit_cache_size - 1;

pub const orbit_sym_tag: u32 = 0x8000_0000;

pub inline fn pad_group_m(m: usize) usize {
    assert(m >= 2);
    assert(m <= max_small_group);
    const mp = (m + 3) & ~@as(usize, 3);
    assert(mp >= m);
    assert(mp <= max_small_group);
    return mp;
}

pub const PackedOrbFrame = struct {
    node_idx: u16,
    slot_base: u16,
    next_child: u16 = 0,
    res_base: u32,
    fp_base: u32,
};

pub const PackedOrbSrc = enum(u8) {
    const_fp,
    sym_elem,
    global_leaf,
    local_leaf,
    ephem_leaf,
    tmp_stk,
};

pub const PackedOrbRes = struct {
    src: PackedOrbSrc,
    const_fp: value.Fp128 = .zero,
    off: u32 = 0,
};

pub const PackedOrbitDelta = struct {
    fp: value.Fp128,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask = packed_row.slot_mask_empty,
};

/// Per-worker orbit cache strictly parallel to `WorkerLeafBuf.vals` and `ephem_live_vals`.
pub const WorkerLocalSym = struct {
    flat_mode: bool = false,
    orbs: std.ArrayList(OrbRes) = .empty,
    sym_fps: std.ArrayList(value.Fp128) = .empty,
    pm_lo: std.ArrayList(u64) = .empty,
    pm_hi: std.ArrayList(u64) = .empty,
    ephem_orbs: std.ArrayList(OrbRes) = .empty,
    ephem_sym_fps: std.ArrayList(value.Fp128) = .empty,
    ephem_pm_lo: std.ArrayList(u64) = .empty,
    ephem_pm_hi: std.ArrayList(u64) = .empty,

    pub fn deinit(self: *WorkerLocalSym, gpa: std.mem.Allocator) void {
        assert(self.orbs.items.len <= packed_row.max_local_leaves);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        mem_util.deinit_fields(self, gpa);
        self.* = .{};
    }

    pub fn reset(self: *WorkerLocalSym) void {
        assert(self.orbs.items.len <= packed_row.max_local_leaves);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        value.truncate_list(&self.orbs, 0);
        value.truncate_list(&self.sym_fps, 0);
        value.truncate_list(&self.pm_lo, 0);
        value.truncate_list(&self.pm_hi, 0);
        self.clear_ephem();
    }

    pub fn clear_ephem(self: *WorkerLocalSym) void {
        assert(self.ephem_orbs.items.len <= self.ephem_orbs.capacity);
        assert(self.ephem_pm_lo.items.len == self.ephem_pm_hi.items.len);
        value.truncate_list(&self.ephem_orbs, 0);
        value.truncate_list(&self.ephem_sym_fps, 0);
        value.truncate_list(&self.ephem_pm_lo, 0);
        value.truncate_list(&self.ephem_pm_hi, 0);
    }

    /// Appends the orbit of `vid` to the persistent (`ephem == false`) or ephemeral lane.
    pub fn append_orbit(
        self: *WorkerLocalSym,
        comptime ephem: bool,
        gpa: std.mem.Allocator,
        dsym: *DirectSym,
        pool: *value.ValuePool,
        vid: ValueId,
    ) value.Error!bool {
        const lane = if (ephem) &self.ephem_orbs else &self.orbs;
        const lo = if (ephem) &self.ephem_pm_lo else &self.pm_lo;
        const hi = if (ephem) &self.ephem_pm_hi else &self.pm_hi;
        const fps = if (ephem) &self.ephem_sym_fps else &self.sym_fps;
        assert(dsym.small_m >= 2);
        assert(vid != none);
        assert(lo.items.len == hi.items.len);
        try dsym.ensure_orbit_cache(gpa);
        const orb = (try dsym.orb_eval_value(gpa, pool, vid)) orelse return false;
        if (self.flat_mode) {
            const pad = pad_group_m(dsym.small_m);
            const m = dsym.small_m;
            try PackedSymPlan.append_compact_leaf_flat(gpa, dsym, orb, m, pad, lane, lo, hi);
        } else {
            try PackedSymPlan.append_compact_leaf(gpa, dsym, orb, dsym.small_m, lane, fps);
        }
        return true;
    }

    pub fn promote_ephem(
        self: *WorkerLocalSym,
        gpa: std.mem.Allocator,
        ei: usize,
        m: usize,
    ) error{OutOfMemory}!void {
        assert(ei < self.ephem_orbs.items.len);
        assert(m >= 2);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        return PackedSymPlan.copy_orbit_leaf(
            gpa,
            self.ephem_orbs.items[ei],
            self.flat_mode,
            m,
            &self.orbs,
            &self.sym_fps,
            self.ephem_sym_fps.items,
            &self.pm_lo,
            &self.pm_hi,
            self.ephem_pm_lo.items,
            self.ephem_pm_hi.items,
        );
    }
};

pub const OrbitSlot = struct {
    vid: ValueId = none,
    epoch: u64 = 0,
    is_sym: bool = false,
    const_fp: value.Fp128 = .zero,
};

pub const OrbFrame = struct {
    orig_id: ValueId,
    norm_id: ValueId,
    tag: value.Tag,
    child_count: u32,
    res_base: u32,
    fp_base: u32,
    expanded: bool = false,
};

pub const OrbRes = struct {
    is_sym: bool,
    const_fp: value.Fp128,
    fp_off: u32,
};

pub inline fn ensure_len_uninit(
    gpa: std.mem.Allocator,
    list: anytype,
    n: usize,
) BfsError!void {
    assert(n <= std.math.maxInt(u32));
    assert(list.items.len <= list.capacity);
    if (builtin.mode == .debug) {
        try list.resize(gpa, n);
        return;
    }
    if (n > list.capacity) try list.ensureTotalCapacity(gpa, n);
    list.items.len = n;
}
