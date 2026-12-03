//! Tier-2 breadth-first model checker over the general evaluator (`eval.ModelEnv`).
//!
//! Semantics follow TLC (and fasttlc's checker): initial states are counted as generated, a
//! state outside the CONSTRAINT is not stored but its invariants are still checked, invariants
//! are checked on every initial state and on every new successor in generation order, and a
//! violation reports the shortest trace (BFS parents) up to the offending state.
//!
//! Safety searches retain two levels of state values and replay the recorded shortest path.
//! Graph searches keep permanent rows for liveness. The search runs on one worker:
//! the evaluator and the value arenas are single-threaded, so `CheckOptions.workers` is accepted
//! but the search does not split across threads.
const std = @import("std");
const builtin = @import("builtin");
const ast = @import("ast.zig");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const general_ir = @import("general_ir.zig");
const por = @import("por.zig");
const disk_store = @import("disk_store.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const no_parent: u32 = std.math.maxInt(u32);
const disk_seen_id: u32 = no_parent - 1;

pub const BfsError = error{OutOfMemory};

pub const TemporalHit = union(enum) {
    violated: struct {
        prop_name: []const u8,
        states: []u32,
        actions: []i32,
    },
    eval_error: []const u8,
};

pub const TemporalHooks = struct {
    ctx: *anyopaque,
    on_init_fn: ?*const fn (
        ctx: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    on_step_fn: ?*const fn (
        ctx: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    periodic_live_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) BfsError!bool = null,
};

// ==================================================================== fingerprint set

const group_width: usize = 16;

const FpGroup = struct {
    ctrl: [group_width]u8,
    fps: [group_width]value.Fp128,
};

inline fn tag_byte(fp: value.Fp128) u8 {
    const low7: u7 = @truncate(fp.hi >> 57);
    const t: u8 = 0x80 | @as(u8, low7);
    assert(t >= 0x80);
    assert((t & 0x7F) == low7);
    return t;
}

inline fn match_byte(ctrl: *const [group_width]u8, needle: u8) u16 {
    comptime {
        assert(group_width == 16);
        const probe_v: @Vector(16, u8) = .{ 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        const ones: @Vector(16, u8) = @splat(1);
        const bits: u16 = @bitCast(probe_v == ones);
        assert(bits == 0x0009);
    }
    assert(needle == 0 or needle >= 0x80);
    const v: @Vector(group_width, u8) = ctrl.*;
    const target: @Vector(group_width, u8) = @splat(needle);
    return @bitCast(v == target);
}

/// Cache-line 16-slot SIMD-tagged open-addressing 128-bit fingerprint set.
/// `ctrl == 0` marks empty slots; `ctrl == 0x80 | (fp.hi >> 57)` marks occupied slots
/// so `Fp128.zero` is a valid key without sentinel remapping.
pub const FpSet128 = struct {
    groups: []FpGroup,
    ids: []u32,
    size: u32,
    group_mask: usize,

    pub const ProbeIter = struct {
        set: *const FpSet128,
        fp: value.Fp128,
        tag: u8,
        g: usize,
        step: usize,
        hits: u16,
        done: bool,

        pub fn next(self: *ProbeIter) ?u32 {
            assert(self.tag >= 0x80);
            assert(self.g <= self.set.group_mask);
            while (true) {
                while (self.hits != 0) {
                    const lane: usize = @intCast(@ctz(self.hits));
                    self.hits &= self.hits - 1;
                    const grp = &self.set.groups[self.g];
                    if (grp.fps[lane].eql(self.fp)) {
                        if (self.set.ids.len == 0) return 0;
                        return self.set.ids[self.g * group_width + lane];
                    }
                }
                if (self.done) return null;
                if (self.step >= self.set.group_mask) {
                    self.done = true;
                    return null;
                }
                self.step += 1;
                self.g = (self.g + self.step) & self.set.group_mask;
                const grp = &self.set.groups[self.g];
                self.hits = match_byte(&grp.ctrl, self.tag);
                if (match_byte(&grp.ctrl, 0) != 0) self.done = true;
            }
        }
    };

    pub fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= group_width);
        return init_mode(gpa, cap, true);
    }

    fn init_mode(gpa: std.mem.Allocator, cap: u64, save_ids: bool) BfsError!FpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= group_width);
        const num_groups_u64 = cap / group_width;
        if (num_groups_u64 > std.math.maxInt(usize) / @sizeOf(FpGroup)) return error.OutOfMemory;
        const num_groups: usize = @intCast(num_groups_u64);
        const groups = try gpa.alloc(FpGroup, num_groups);
        errdefer gpa.free(groups);
        const id_len: usize = if (save_ids) num_groups * group_width else 0;
        const ids = try gpa.alloc(u32, id_len);
        for (groups) |*grp| grp.ctrl = .{0} ** group_width;
        @memset(ids, 0);
        return .{ .groups = groups, .ids = ids, .size = 0, .group_mask = num_groups - 1 };
    }

    pub fn deinit(self: *FpSet128, gpa: std.mem.Allocator) void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.groups.len * group_width);
        gpa.free(self.groups);
        gpa.free(self.ids);
        self.* = undefined;
    }

    fn capacity(self: *const FpSet128) usize {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.groups.len >= 1);
        return self.groups.len * group_width;
    }

    fn max_load(self: *const FpSet128) usize {
        const cap = self.capacity();
        assert(cap >= group_width);
        return (cap / 4) * 3;
    }

    pub fn probe(self: *const FpSet128, fp: value.Fp128) ProbeIter {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.groups.len * group_width);
        const tag = tag_byte(fp);
        const g: usize = @intCast(fp.lo & self.group_mask);
        const grp = &self.groups[g];
        return .{
            .set = self,
            .fp = fp,
            .tag = tag,
            .g = g,
            .step = 0,
            .hits = match_byte(&grp.ctrl, tag),
            .done = match_byte(&grp.ctrl, 0) != 0,
        };
    }

    pub fn get(self: *const FpSet128, fp: value.Fp128) ?u32 {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = match_byte(&grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) {
                    return if (save_ids) self.ids[g * group_width + lane] else 0;
                }
            }
            if (match_byte(&grp.ctrl, 0) != 0) return null;
            step += 1;
            if (step > self.group_mask) return null;
            g = (g + step) & self.group_mask;
        }
    }

    /// Inserts `(fp, id)` if `fp` is not present; returns existing ID (or 0 without IDs) on hit.
    pub fn put(self: *FpSet128, gpa: std.mem.Allocator, fp: value.Fp128, id: u32) BfsError!?u32 {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = match_byte(&grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) {
                    return if (save_ids) self.ids[g * group_width + lane] else 0;
                }
            }
            const empties = match_byte(&grp.ctrl, 0);
            if (empties != 0) {
                if (self.size >= self.max_load()) {
                    try self.grow(gpa);
                    self.place_empty(fp, id);
                } else {
                    const lane: usize = @intCast(@ctz(empties));
                    grp.ctrl[lane] = tag;
                    grp.fps[lane] = fp;
                    if (save_ids) self.ids[g * group_width + lane] = id;
                    self.size += 1;
                }
                return null;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
        }
    }

    /// Inserts `(fp, id)` unconditionally into the first empty slot (used after exact-key probe).
    pub fn insert_new(
        self: *FpSet128,
        gpa: std.mem.Allocator,
        fp: value.Fp128,
        id: u32,
    ) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        if (self.size >= self.max_load()) try self.grow(gpa);
        self.place_empty(fp, id);
    }

    fn place_empty(self: *FpSet128, fp: value.Fp128, id: u32) void {
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            const empties = match_byte(&grp.ctrl, 0);
            if (empties != 0) {
                const lane: usize = @intCast(@ctz(empties));
                grp.ctrl[lane] = tag;
                grp.fps[lane] = fp;
                if (save_ids) self.ids[g * group_width + lane] = id;
                self.size += 1;
                return;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
        }
    }

    fn grow(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        const cap: u64 = @as(u64, self.capacity()) * 2;
        const save_ids = self.ids.len != 0;
        var bigger = try init_mode(gpa, cap, save_ids);
        for (self.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] == 0) continue;
                const old_id = if (save_ids) self.ids[g * group_width + lane] else 0;
                bigger.place_empty(grp.fps[lane], old_id);
            }
        }
        assert(bigger.size == self.size);
        self.deinit(gpa);
        self.* = bigger;
        assert(self.capacity() == cap);
    }

    pub fn clear(self: *FpSet128) void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.groups.len >= 1);
        for (self.groups) |*grp| grp.ctrl = .{0} ** group_width;
        self.size = 0;
    }

    pub fn collect_all(
        self: *const FpSet128,
        gpa: std.mem.Allocator,
        out: *std.ArrayList(value.Fp128),
    ) error{OutOfMemory}!void {
        assert(self.groups.len == self.group_mask + 1);
        const before = out.items.len;
        try out.ensureUnusedCapacity(gpa, self.size);
        for (self.groups) |*grp| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] != 0) out.appendAssumeCapacity(grp.fps[lane]);
            }
        }
        assert(out.items.len == before + self.size);
    }
};

pub const FpSet = FpSet128;

// ==================================================================== state fingerprints

fn mix64(x0: u64) u64 {
    const mult_a: u64 = 0xBF58_476D_1CE4_E5B9;
    const mult_b: u64 = 0x94D0_49BB_1331_11EB;
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> 30;
    x *%= mult_a;
    x ^= x >> 27;
    x *%= mult_b;
    return x ^ (x >> 31);
}

fn mix64_b(x0: u64) u64 {
    const mult_a: u64 = 0xD6E8_FEB8_6659_FD93;
    const mult_b: u64 = 0xA076_1D64_78BD_642F;
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> 32;
    x *%= mult_a;
    x ^= x >> 29;
    x *%= mult_b;
    return x ^ (x >> 32);
}

fn var_term128(i: u32, vfp: value.Fp128) value.Fp128 {
    assert(i < std.math.maxInt(u32));
    assert(!vfp.is_zero());
    const idx: u64 = @as(u64, i) + 1;
    return .{
        .lo = mix64(vfp.lo ^ (idx *% 0x9E37_79B9_7F4A_7C15)),
        .hi = mix64_b(vfp.hi ^ (idx *% 0x517C_C1B7_2722_0A95)),
    };
}

fn mix128(acc: value.Fp128) value.Fp128 {
    const seed_a: u64 = 0x243F_6A88_85A3_08D3;
    const seed_b: u64 = 0x1319_8A2E_0370_7344;
    comptime {
        assert(seed_a != seed_b);
        assert(seed_a != 0 and seed_b != 0);
    }
    const a = mix64(acc.lo ^ seed_a);
    const b = mix64_b(acc.hi ^ seed_b);
    return .{
        .lo = mix64(a ^ std.math.rotl(u64, b, 29)),
        .hi = mix64_b(b ^ std.math.rotl(u64, a, 37)),
    };
}

// ==================================================================== the checker

const Failure = struct {
    status: types.CheckStatus,
    name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// state ids of the trace (the last one may be `trace_extra` instead)
    trace_to: u32 = no_parent,
    /// a successor that is not (or not yet) stored, appended after `trace_to`
    extra_row: ?[]const ValueId = null,
    extra_act: i32 = -1,
    queue_adjust: u64 = 0,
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

const PermMap = std.AutoHashMapUnmanaged(u32, u32);
const max_flat_sym: usize = 32;

const FlatPerm = struct {
    from_id: [max_flat_sym]ValueId = .{none} ** max_flat_sym,
    to_id: [max_flat_sym]ValueId = .{none} ** max_flat_sym,
    len: u8 = 0,
};

fn try_sort_model_pairs(
    pool: *const value.ValuePool,
    keys: []ValueId,
    vals: []ValueId,
) bool {
    assert(keys.len == vals.len);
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
        const vv = vals[i];
        var j = i;
        while (j > 0 and str_ids[j - 1] > ks) : (j -= 1) {
            str_ids[j] = str_ids[j - 1];
            keys[j] = keys[j - 1];
            vals[j] = vals[j - 1];
        }
        str_ids[j] = ks;
        keys[j] = kv;
        vals[j] = vv;
    }
    return true;
}

fn try_sort_model_set(pool: *const value.ValuePool, vals: []ValueId) bool {
    assert(pool.empty_set != none);
    assert(vals.len <= std.math.maxInt(u32));
    if (vals.len == 0 or vals.len > 16) return false;
    const first = pool.get(vals[0]);
    if (first.tag != .model_v) return false;
    const mt = first.b;
    var str_ids: [16]u32 = undefined;
    str_ids[0] = first.a;
    for (vals[1..], 1..) |v, idx| {
        const e = pool.get(v);
        if (e.tag != .model_v or e.b != mt) return false;
        str_ids[idx] = e.a;
    }
    var i: usize = 1;
    while (i < vals.len) : (i += 1) {
        const vs = str_ids[i];
        const vv = vals[i];
        var j = i;
        while (j > 0 and str_ids[j - 1] > vs) : (j -= 1) {
            str_ids[j] = str_ids[j - 1];
            vals[j] = vals[j - 1];
        }
        str_ids[j] = vs;
        vals[j] = vv;
    }
    return true;
}

const sym_group_max: usize = 1 << 16;
const direct_sym_threshold: u64 = 120;
const max_sym_blocks: usize = 8;
const max_sym_elems: usize = 64;

const SymElemRef = struct {
    block: u8,
    idx: u8,
};

const SymCell = struct {
    block: u8,
    src: u64,
    dst: u64,
};

const SymUndo = struct {
    ci: u8,
    prev: SymCell,
};

const SymRel = enum(u8) { eq, lt };

const SymFrame = struct {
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

const SymBranch = struct {
    ci: u8,
    u: u8,
};

const RefineResult = union(enum) {
    invariant,
    resolved,
    need_branch: SymBranch,
};

fn sat_factorial(n: usize) u64 {
    assert(n <= max_sym_elems);
    assert(direct_sym_threshold == 120);
    var acc: u64 = 1;
    var k: u64 = 2;
    while (k <= n) : (k += 1) acc = acc *| k;
    return acc;
}

fn low_bits(mask: u64, count: u32) u64 {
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

fn block_full_mask(len: u8) u64 {
    assert(len >= 1 and len <= 64);
    const full: u64 = if (len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(len)) - 1;
    assert(@popCount(full) == len);
    return full;
}

/// Stabilizer-chain branch-and-bound canonicalizer for direct products of full symmetric groups
/// `Sym(B_0) x ... x Sym(B_{m-1})` with `|G| > 120`. Strictly iterative (zero runtime recursion).
const DirectSym = struct {
    block_count: u8 = 0,
    block_off: [max_sym_blocks]u8 = .{0} ** max_sym_blocks,
    block_len: [max_sym_blocks]u8 = .{0} ** max_sym_blocks,
    elem_count: u8 = 0,
    elem_strs: [max_sym_elems]intern.StrId = .{invalid} ** max_sym_elems,
    model_map: std.AutoHashMapUnmanaged(intern.StrId, SymElemRef) = .empty,
    cells: [max_sym_elems]SymCell = undefined,
    cell_count: u8 = 0,
    undo: std.ArrayList(SymUndo) = .empty,
    frames: std.ArrayList(SymFrame) = .empty,
    memo: value.EpochMap(ValueId, ValueId) = .empty,
    scan_work: std.ArrayList(ValueId) = .empty,
    last_win_fwd: [max_sym_elems]u8 = .{0} ** max_sym_elems,
    has_last_win: bool = false,

    fn active(self: *const DirectSym) bool {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        return self.block_count > 0;
    }

    fn clone_config(src: *const DirectSym, gpa: std.mem.Allocator) BfsError!DirectSym {
        assert(src.block_count <= max_sym_blocks);
        assert(src.elem_count <= max_sym_elems);
        var out: DirectSym = .{
            .block_count = src.block_count,
            .block_off = src.block_off,
            .block_len = src.block_len,
            .elem_count = src.elem_count,
            .elem_strs = src.elem_strs,
        };
        errdefer out.deinit(gpa);
        var it = src.model_map.iterator();
        while (it.next()) |e| try out.model_map.put(gpa, e.key_ptr.*, e.value_ptr.*);
        return out;
    }

    fn deinit(self: *DirectSym, gpa: std.mem.Allocator) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.model_map.deinit(gpa);
        self.undo.deinit(gpa);
        self.frames.deinit(gpa);
        self.memo.deinit(gpa);
        self.scan_work.deinit(gpa);
        self.* = .{};
    }

    fn reset(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.block_count = 0;
        self.elem_count = 0;
        self.cell_count = 0;
        self.has_last_win = false;
        self.model_map.clearRetainingCapacity();
        self.undo.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        self.memo.clear();
        self.scan_work.clearRetainingCapacity();
    }

    fn add_block(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        strs: []const intern.StrId,
    ) BfsError!void {
        assert(strs.len >= 2 and strs.len <= max_sym_elems);
        assert(self.block_count < max_sym_blocks);
        const b = self.block_count;
        const off = self.elem_count;
        assert(@as(usize, off) + strs.len <= max_sym_elems);
        self.block_off[b] = off;
        self.block_len[b] = @intCast(strs.len);
        for (strs, 0..) |s, i| {
            assert(i == 0 or strs[i - 1] < s);
            self.elem_strs[off + i] = s;
            try self.model_map.put(gpa, s, .{ .block = b, .idx = @intCast(i) });
        }
        self.elem_count += @intCast(strs.len);
        self.block_count += 1;
    }

    fn find_cell(self: *const DirectSym, block: u8, u: u8) u8 {
        assert(block < self.block_count);
        assert(u < self.block_len[block]);
        const bit = @as(u64, 1) << @intCast(u);
        for (self.cells[0..self.cell_count], 0..) |c, ci| {
            if (c.block == block and (c.src & bit) != 0) return @intCast(ci);
        }
        unreachable;
    }

    fn split_singleton(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        ci: u8,
        u: u8,
        t: u8,
    ) BfsError!void {
        assert(ci < self.cell_count);
        const prev = self.cells[ci];
        const ubit = @as(u64, 1) << @intCast(u);
        const tbit = @as(u64, 1) << @intCast(t);
        assert((prev.src & ubit) != 0 and (prev.dst & tbit) != 0);
        if (prev.src == ubit) return;
        assert(self.cell_count < max_sym_elems);
        try self.undo.append(gpa, .{ .ci = ci, .prev = prev });
        self.cells[ci] = .{ .block = prev.block, .src = ubit, .dst = tbit };
        self.cells[self.cell_count] = .{
            .block = prev.block,
            .src = prev.src ^ ubit,
            .dst = prev.dst ^ tbit,
        };
        self.cell_count += 1;
    }

    fn restore(self: *DirectSym, undo_base: u32, cell_count_base: u8) void {
        assert(undo_base <= self.undo.items.len);
        assert(cell_count_base <= self.cell_count);
        while (self.undo.items.len > undo_base) {
            const e = self.undo.pop().?;
            self.cells[e.ci] = e.prev;
        }
        self.cell_count = cell_count_base;
    }

    fn fill_completion(self: *const DirectSym, fwd: *[max_sym_elems]u8) void {
        assert(self.block_count > 0);
        assert(self.cell_count <= self.elem_count);
        for (self.cells[0..self.cell_count]) |c| {
            assert(@popCount(c.src) == @popCount(c.dst));
            const off = self.block_off[c.block];
            var sm = c.src;
            var dm = c.dst;
            while (sm != 0) {
                const u: u8 = @intCast(@ctz(sm));
                const t: u8 = @intCast(@ctz(dm));
                fwd[off + u] = t;
                sm &= sm - 1;
                dm &= dm - 1;
            }
        }
    }

    fn permuted_fwd(
        self: *const DirectSym,
        pool: *value.ValuePool,
        id: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!?ValueId {
        assert(id != none);
        assert(self.block_count > 0);
        return switch (pool.tag(id)) {
            .bool_v, .int_v, .str_v, .interval => id,
            .model_v => blk: {
                const ref = self.model_map.get(pool.str_of(id)) orelse break :blk id;
                const off = self.block_off[ref.block];
                const t = fwd[off + ref.idx];
                if (t == ref.idx) break :blk id;
                break :blk try pool.mk_model(self.elem_strs[off + t]);
            },
            else => self.memo.get(id),
        };
    }

    fn permute_fwd(
        self: *DirectSym,
        checker: anytype,
        root: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!ValueId {
        assert(root != none);
        assert(self.block_count > 0);
        const pool = &checker.env.pool;
        self.memo.clear();
        if (try self.permuted_fwd(pool, root, fwd)) |hit| return hit;
        assert(checker.perm_work.items.len == 0);
        try checker.perm_work.append(checker.gpa, .{ .id = root });
        defer value.truncate_list(&checker.perm_work, 0);
        while (checker.perm_work.items.len > 0) {
            const top = checker.perm_work.items.len - 1;
            const fr = checker.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted_fwd(pool, fr.id, fwd) != null) {
                    value.truncate_list(&checker.perm_work, top);
                    continue;
                }
                const src = if (pool.is_fcn_like(fr.id)) fr.id else try pool.elems(fr.id);
                checker.perm_work.items[top].src = src;
                checker.perm_work.items[top].expanded = true;
                if (try self.permute_fwd_push(checker, src, fwd)) continue;
            }
            const cur = checker.perm_work.items[top];
            const img = try self.permute_fwd_build(checker, cur.src, fwd);
            try self.memo.put(checker.gpa, cur.id, img);
            value.truncate_list(&checker.perm_work, top);
        }
        return (try self.permuted_fwd(pool, root, fwd)).?;
    }

    fn permute_fwd_push(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(e);
        const first = if (e.tag == .record) e.n else 0;
        assert(first <= kids);
        const before = checker.perm_work.items.len;
        for (pool.kids_slice(src)[first..kids]) |child| {
            switch (pool.tag(child)) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try self.permuted_fwd(pool, child, fwd) == null) {
                try checker.perm_work.append(checker.gpa, .{ .id = child });
            }
        }
        return checker.perm_work.items.len != before;
    }

    fn permute_fwd_build(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!ValueId {
        const pool = &checker.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        assert(self.block_count > 0);
        var unchanged = true;
        try checker.perm_values.resize(checker.gpa, e.n);
        const vals = checker.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        for (vals, 0..) |*item, k| {
            const orig = pool.kid(src, start + @as(u32, @intCast(k)));
            item.* = (try self.permuted_fwd(pool, orig, fwd)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) return self.permute_fwd_fcn(checker, src, fwd, unchanged);
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(vals),
            .set_enum => pool.mk_set(vals),
            .record => blk: {
                try checker.perm_keys.resize(checker.gpa, e.n);
                for (checker.perm_keys.items, 0..) |*key, k| key.* = pool.kid(src, @intCast(k));
                break :blk pool.mk_record_sorted(.scratch, checker.perm_keys.items, vals);
            },
            else => unreachable,
        };
    }

    fn permute_fwd_fcn(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
        same_vals: bool,
    ) value.Error!ValueId {
        const pool = &checker.env.pool;
        const e = pool.get(src);
        assert(e.tag == .fcn);
        assert(e.n == checker.perm_values.items.len);
        try checker.perm_keys.resize(checker.gpa, e.n);
        var same_keys = true;
        for (checker.perm_keys.items, 0..) |*key, k| {
            const orig = pool.kid(src, @intCast(k));
            key.* = (try self.permuted_fwd(pool, orig, fwd)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and same_vals) return src;
        if (same_keys) {
            return pool.mk_fcn_sorted(.scratch, checker.perm_keys.items, checker.perm_values.items);
        }
        return pool.mk_fcn_pairs(checker.perm_keys.items, checker.perm_values.items);
    }

    fn norm_value(pool: *value.ValuePool, id: ValueId) value.Error!ValueId {
        assert(id != none);
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval, .model_v, .tuple, .record, .fcn => id,
            .set_enum => if (e.b == 0) id else pool.elems(id),
            else => pool.elems(id),
        };
    }

    fn scan_sym(
        self: *DirectSym,
        checker: anytype,
        roots: []const ValueId,
        saw_sym: *bool,
        need_branch: bool,
    ) value.Error!?SymBranch {
        assert(self.block_count > 0);
        assert(self.scan_work.items.len == 0);
        const pool = &checker.env.pool;
        try self.scan_work.appendSlice(checker.gpa, roots);
        defer self.scan_work.clearRetainingCapacity();
        var best: ?SymBranch = null;
        var best_sz: u32 = std.math.maxInt(u32);
        while (self.scan_work.pop()) |id0| {
            const id = try norm_value(pool, id0);
            const e = pool.get(id);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => {
                    const ref = self.model_map.get(e.a) orelse continue;
                    saw_sym.* = true;
                    if (!need_branch) return null;
                    const ci = self.find_cell(ref.block, ref.idx);
                    const sz = @popCount(self.cells[ci].src);
                    if (sz > 1 and sz < best_sz) {
                        best = .{ .ci = ci, .u = ref.idx };
                        best_sz = sz;
                        if (best_sz == 2) return best;
                    }
                },
                .tuple, .set_enum, .record, .fcn => {
                    const kids = StoredValue.kid_count(e);
                    const first = if (e.tag == .record) e.n else 0;
                    for (first..kids) |k| {
                        try self.scan_work.append(checker.gpa, pool.kid(id, @intCast(k)));
                    }
                },
                else => unreachable,
            }
        }
        return best;
    }

    fn refine_set_fast3(
        self: *DirectSym,
        checker: anytype,
        s: ValueId,
        saw_sym: *bool,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(s);
        assert(e.tag == .set_enum and e.b == 0);
        assert(self.block_count > 0);
        var hit_mask: [max_sym_blocks]u64 = .{0} ** max_sym_blocks;
        var any_hit = false;
        for (0..e.n) |i| {
            const elem = pool.kid(s, @intCast(i));
            switch (pool.tag(elem)) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => if (self.model_map.get(pool.str_of(elem))) |ref| {
                    hit_mask[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                    any_hit = true;
                    saw_sym.* = true;
                },
                else => return false,
            }
        }
        if (!any_hit) return true;
        const orig_count = self.cell_count;
        for (0..orig_count) |ci| {
            const prev = self.cells[ci];
            const hit = prev.src & hit_mask[prev.block];
            if (hit == 0 or hit == prev.src) continue;
            assert(self.cell_count < max_sym_elems);
            try self.undo.append(checker.gpa, .{ .ci = @intCast(ci), .prev = prev });
            const low = low_bits(prev.dst, @popCount(hit));
            self.cells[ci] = .{ .block = prev.block, .src = hit, .dst = low };
            self.cells[self.cell_count] = .{
                .block = prev.block,
                .src = prev.src ^ hit,
                .dst = prev.dst ^ low,
            };
            self.cell_count += 1;
        }
        return true;
    }

    fn refine_block_by_values(
        self: *DirectSym,
        checker: anytype,
        block: u8,
        val_of: *const [max_sym_elems]ValueId,
    ) value.Error!void {
        assert(block < self.block_count);
        const pool = &checker.env.pool;
        const off = self.block_off[block];
        const orig_count = self.cell_count;
        for (0..orig_count) |ci| {
            const prev = self.cells[ci];
            if (prev.block != block or @popCount(prev.src) <= 1) continue;
            var elems: [max_sym_elems]u8 = undefined;
            var r: usize = 0;
            var sm = prev.src;
            while (sm != 0) : (sm &= sm - 1) {
                elems[r] = @intCast(@ctz(sm));
                r += 1;
            }
            assert(r >= 2);
            var i: usize = 1;
            while (i < r) : (i += 1) {
                const cur = elems[i];
                var j = i;
                while (j > 0 and try pool.value_cmp(
                    val_of[off + elems[j - 1]],
                    val_of[off + cur],
                ) == .gt) : (j -= 1) {
                    elems[j] = elems[j - 1];
                }
                elems[j] = cur;
            }
            if (try pool.value_cmp(val_of[off + elems[0]], val_of[off + elems[r - 1]]) == .eq) {
                continue;
            }
            try self.split_cell_runs(checker, @intCast(ci), prev, elems[0..r], off, val_of);
        }
    }

    fn split_cell_runs(
        self: *DirectSym,
        checker: anytype,
        ci: u8,
        prev: SymCell,
        elems: []const u8,
        off: u8,
        val_of: *const [max_sym_elems]ValueId,
    ) value.Error!void {
        assert(elems.len >= 2);
        assert(ci < self.cell_count);
        const pool = &checker.env.pool;
        try self.undo.append(checker.gpa, .{ .ci = ci, .prev = prev });
        var rem_dst = prev.dst;
        var pos: usize = 0;
        var first = true;
        while (pos < elems.len) {
            const rep = val_of[off + elems[pos]];
            var run_src: u64 = @as(u64, 1) << @intCast(elems[pos]);
            var run_len: u32 = 1;
            pos += 1;
            while (pos < elems.len and
                try pool.value_cmp(val_of[off + elems[pos]], rep) == .eq) : (pos += 1)
            {
                run_src |= @as(u64, 1) << @intCast(elems[pos]);
                run_len += 1;
            }
            const sub_dst = low_bits(rem_dst, run_len);
            rem_dst ^= sub_dst;
            const cell: SymCell = .{ .block = prev.block, .src = run_src, .dst = sub_dst };
            if (first) {
                self.cells[ci] = cell;
                first = false;
            } else {
                assert(self.cell_count < max_sym_elems);
                self.cells[self.cell_count] = cell;
                self.cell_count += 1;
            }
        }
        assert(rem_dst == 0);
    }

    fn try_refine_fcn_fast4(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        saw_sym: *bool,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn);
        assert(self.block_count > 0);
        var seen: [max_sym_blocks]u64 = .{0} ** max_sym_blocks;
        var val_of: [max_sym_elems]ValueId = .{none} ** max_sym_elems;
        var any_block = false;
        for (0..e.n) |i| {
            const key = pool.kid(f, @intCast(i));
            const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
            if (pool.tag(key) == .model_v) {
                if (self.model_map.get(pool.str_of(key))) |ref| {
                    seen[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                    val_of[self.block_off[ref.block] + ref.idx] = val;
                    any_block = true;
                    continue;
                }
            }
            var k_sym = false;
            _ = try self.scan_sym(checker, &.{key}, &k_sym, false);
            if (k_sym) return false;
        }
        if (!any_block) return false;
        for (0..self.block_count) |b| {
            if (seen[b] != 0 and seen[b] != block_full_mask(self.block_len[b])) return false;
        }
        for (0..e.n) |i| {
            var v_sym = false;
            const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
            _ = try self.scan_sym(checker, &.{val}, &v_sym, false);
            if (v_sym) return false;
        }
        saw_sym.* = true;
        for (0..self.block_count) |b| {
            if (seen[b] != 0) try self.refine_block_by_values(checker, @intCast(b), &val_of);
        }
        return true;
    }

    fn refine_fcn_step(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        walk: *[64]ValueId,
        wp: *usize,
        saw_sym: *bool,
    ) value.Error!?SymBranch {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn and e.n > 0);
        assert(wp.* <= walk.len);
        var dom_sym = false;
        var dom_hit: ?SymBranch = null;
        var best_sz: u32 = std.math.maxInt(u32);
        for (0..e.n) |i| {
            if (try self.scan_sym(checker, &.{pool.kid(f, @intCast(i))}, &dom_sym, true)) |h| {
                const sz = @popCount(self.cells[h.ci].src);
                if (sz < best_sz) {
                    dom_hit = h;
                    best_sz = sz;
                }
            }
        }
        if (dom_sym) saw_sym.* = true;
        if (dom_hit) |dh| {
            if (try self.try_refine_fcn_fast4(checker, f, saw_sym)) return null;
            return dh;
        }
        return self.push_fixed_dom_fcn_vals(checker, f, dom_sym, walk, wp, saw_sym);
    }

    fn push_fixed_dom_fcn_vals(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        dom_sym: bool,
        walk: *[64]ValueId,
        wp: *usize,
        saw_sym: *bool,
    ) value.Error!?SymBranch {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn and e.n > 0);
        assert(wp.* <= walk.len);
        if (e.n > 32 or wp.* + e.n > walk.len) {
            return self.scan_sym(checker, &.{f}, saw_sym, true);
        }
        var order: [32]u32 = undefined;
        for (0..e.n) |i| order[i] = @intCast(i);
        if (dom_sym) {
            var fwd: [max_sym_elems]u8 = .{0} ** max_sym_elems;
            self.fill_completion(&fwd);
            var imgs: [32]ValueId = undefined;
            for (0..e.n) |i| {
                imgs[i] = try self.permute_fwd(checker, pool.kid(f, @intCast(i)), &fwd);
            }
            var i: usize = 1;
            while (i < e.n) : (i += 1) {
                const cur = order[i];
                var j = i;
                while (j > 0 and
                    try pool.value_cmp(imgs[order[j - 1]], imgs[cur]) == .gt) : (j -= 1)
                {
                    order[j] = order[j - 1];
                }
                order[j] = cur;
            }
        }
        var k: usize = e.n;
        while (k > 0) {
            k -= 1;
            walk[wp.*] = pool.kid(f, e.n + order[k]);
            wp.* += 1;
        }
        return null;
    }

    fn refine_value(self: *DirectSym, checker: anytype, root: ValueId) value.Error!RefineResult {
        assert(root != none);
        assert(self.block_count > 0);
        const pool = &checker.env.pool;
        var walk: [64]ValueId = undefined;
        var wp: usize = 1;
        walk[0] = root;
        var saw_sym = false;
        while (wp > 0) {
            wp -= 1;
            const v = try norm_value(pool, walk[wp]);
            const e = pool.get(v);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => if (self.model_map.get(e.a)) |ref| {
                    saw_sym = true;
                    const ci = self.find_cell(ref.block, ref.idx);
                    if (@popCount(self.cells[ci].src) > 1) {
                        const t: u8 = @intCast(@ctz(self.cells[ci].dst));
                        try self.split_singleton(checker.gpa, ci, ref.idx, t);
                    }
                },
                .tuple, .record => {
                    if (wp + e.n <= walk.len) {
                        const base_k = if (e.tag == .record) e.n else 0;
                        var k: usize = e.n;
                        while (k > 0) {
                            k -= 1;
                            walk[wp] = pool.kid(v, base_k + @as(u32, @intCast(k)));
                            wp += 1;
                        }
                    } else if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                .set_enum => {
                    if (e.n == 0) continue;
                    if (e.n == 1 and wp < walk.len) {
                        walk[wp] = pool.kid(v, 0);
                        wp += 1;
                        continue;
                    }
                    if (try self.refine_set_fast3(checker, v, &saw_sym)) continue;
                    if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                .fcn => {
                    if (e.n == 0) continue;
                    if (try self.refine_fcn_step(checker, v, &walk, &wp, &saw_sym)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                else => unreachable,
            }
        }
        return if (saw_sym) .resolved else .invariant;
    }

    fn seed_from_last_win(
        self: *DirectSym,
        checker: anytype,
        base: []const ValueId,
    ) value.Error!void {
        assert(base.len == checker.n);
        assert(self.has_last_win);
        const order = checker.perm_order.items;
        const pool = &checker.env.pool;
        for (order, 0..) |slot, k| {
            const img = try self.permute_fwd(checker, base[slot], &self.last_win_fwd);
            checker.perm_candidate.items[slot] = img;
            const best = checker.perm_best.items[slot];
            if (img == best and pool.get(img).deep) continue;
            const cmp = try pool.value_cmp(img, best);
            if (cmp == .gt) return;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    checker.perm_candidate.items[rem] = try self.permute_fwd(
                        checker,
                        base[rem],
                        &self.last_win_fwd,
                    );
                }
                std.mem.swap(std.ArrayList(ValueId), &checker.perm_best, &checker.perm_candidate);
                return;
            }
        }
    }

    fn canonicalize(
        self: *DirectSym,
        checker: anytype,
        base: []const ValueId,
    ) value.Error![]const ValueId {
        assert(base.len == checker.n);
        assert(self.block_count > 0);
        try checker.perm_best.resize(checker.gpa, base.len);
        @memcpy(checker.perm_best.items, base);
        try checker.perm_candidate.resize(checker.gpa, base.len);
        try checker.perm_order.resize(checker.gpa, base.len);
        for (checker.perm_order.items, 0..) |*slot, i| slot.* = @intCast(i);
        checker.canonical_order(base);
        if (self.has_last_win) try self.seed_from_last_win(checker, base);
        for (0..self.block_count) |b| {
            const full = block_full_mask(self.block_len[b]);
            self.cells[b] = .{ .block = @intCast(b), .src = full, .dst = full };
        }
        self.cell_count = self.block_count;
        self.undo.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        try self.frames.append(checker.gpa, .{
            .k = 0,
            .rel = .eq,
            .branch_ci = 0xFF,
            .branch_u = 0,
            .rem_dst = 0,
            .undo_base = 0,
            .cell_count_base = self.cell_count,
            .child_undo_base = 0,
            .child_cell_count = self.cell_count,
        });
        while (self.frames.items.len > 0) try self.step_search(checker, base);
        return checker.perm_best.items;
    }

    fn step_search(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
        assert(self.frames.items.len > 0);
        assert(base.len == checker.n);
        const top = &self.frames.items[self.frames.items.len - 1];
        if (top.branch_ci != 0xFF) {
            self.restore(top.child_undo_base, top.child_cell_count);
            if (top.rem_dst == 0) {
                self.restore(top.undo_base, top.cell_count_base);
                _ = self.frames.pop();
                return;
            }
            const t: u8 = @intCast(@ctz(top.rem_dst));
            top.rem_dst &= top.rem_dst - 1;
            const k = top.k;
            const rel = top.rel;
            try self.split_singleton(checker.gpa, top.branch_ci, top.branch_u, t);
            try self.frames.append(checker.gpa, .{
                .k = k,
                .rel = rel,
                .branch_ci = 0xFF,
                .branch_u = 0,
                .rem_dst = 0,
                .undo_base = @intCast(self.undo.items.len),
                .cell_count_base = self.cell_count,
                .child_undo_base = @intCast(self.undo.items.len),
                .child_cell_count = self.cell_count,
            });
            return;
        }
        if (top.k == base.len) {
            if (top.rel == .lt) {
                @memcpy(checker.perm_best.items, checker.perm_candidate.items);
                self.fill_completion(&self.last_win_fwd);
                self.has_last_win = true;
                for (self.frames.items) |*fr| fr.rel = .eq;
            }
            self.restore(top.undo_base, top.cell_count_base);
            _ = self.frames.pop();
            return;
        }
        try self.step_slot(checker, base);
    }

    fn step_slot(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        const slot = checker.perm_order.items[top.k];
        assert(slot < base.len);
        const v = base[slot];
        const ref_res = try self.refine_value(checker, v);
        switch (ref_res) {
            .need_branch => |br| {
                top.branch_ci = br.ci;
                top.branch_u = br.u;
                top.rem_dst = self.cells[br.ci].dst;
                top.child_undo_base = @intCast(self.undo.items.len);
                top.child_cell_count = self.cell_count;
                return;
            },
            .invariant, .resolved => {},
        }
        const img = if (ref_res == .invariant) v else blk: {
            var fwd: [max_sym_elems]u8 = .{0} ** max_sym_elems;
            self.fill_completion(&fwd);
            break :blk try self.permute_fwd(checker, v, &fwd);
        };
        if (top.rel == .eq) {
            const best = checker.perm_best.items[slot];
            if (!(img == best and checker.env.pool.get(img).deep)) {
                const cmp = try checker.env.pool.value_cmp(img, best);
                if (cmp == .gt) {
                    self.restore(top.undo_base, top.cell_count_base);
                    _ = self.frames.pop();
                    return;
                }
                if (cmp == .lt) top.rel = .lt;
            }
        }
        checker.perm_candidate.items[slot] = img;
        top.k += 1;
    }
};

const ValueArena = @typeInfo(@FieldType(value.ValuePool, "arenas")).array.child;

const StoredValue = struct {
    entry: value.Entry,
    kids: []const ValueId,

    fn from_arena(arena: *const ValueArena, slot: u32) StoredValue {
        assert(slot < arena.entries.items.len);
        const entry = arena.entries.items[slot];
        const start = if (value.ValuePool.has_kids(entry.tag)) entry.a else 0;
        const end = start + kid_count(entry);
        assert(end <= arena.ids.items.len);
        return .{ .entry = entry, .kids = arena.ids.items[start..end] };
    }

    fn kid_count(entry: value.Entry) u32 {
        assert(entry.tag != .lazy_fcn and entry.tag != .filter_set);
        assert(entry.n <= std.math.maxInt(u32) / 2);
        return switch (entry.tag) {
            .record, .fcn, .rec_set => entry.n * 2,
            .tuple, .set_enum, .cross, .union_set => entry.n,
            else => 0,
        };
    }

    fn word(self: StoredValue) u64 {
        assert(self.kids.len == kid_count(self.entry));
        const e = self.entry;
        const a = if (value.ValuePool.has_kids(e.tag)) 0 else e.a;
        const header = [_]u64{ @intFromEnum(e.tag), e.n, a, e.b, @bitCast(e.i) };
        const seed = std.hash.Wyhash.hash(0, std.mem.asBytes(&header));
        assert(a == 0 or self.kids.len == 0);
        return std.hash.Wyhash.hash(seed, std.mem.sliceAsBytes(self.kids));
    }

    fn matches(self: StoredValue, other: StoredValue) bool {
        assert(self.kids.len == kid_count(self.entry));
        assert(other.kids.len == kid_count(other.entry));
        const a = self.entry;
        const b = other.entry;
        if (a.tag != b.tag or a.n != b.n or a.b != b.b or a.i != b.i) return false;
        if (!value.ValuePool.has_kids(a.tag)) return a.a == b.a;
        return std.mem.eql(ValueId, self.kids, other.kids);
    }
};

const LevelValueIndex = struct {
    arena: *const ValueArena,

    pub fn hash(self: LevelValueIndex, key: u32) u64 {
        assert(key < self.arena.entries.items.len);
        assert(self.arena.entries.items.len == self.arena.fps.items.len);
        return StoredValue.from_arena(self.arena, key).word();
    }

    pub fn eql(self: LevelValueIndex, a: u32, b: u32) bool {
        assert(a < self.arena.entries.items.len);
        assert(b < self.arena.entries.items.len);
        return a == b;
    }
};

const LevelValueLookup = struct {
    arena: *const ValueArena,

    pub fn hash(self: LevelValueLookup, key: StoredValue) u64 {
        assert(self.arena.entries.items.len == self.arena.fps.items.len);
        assert(key.kids.len == StoredValue.kid_count(key.entry));
        return key.word();
    }

    pub fn eql(self: LevelValueLookup, key: StoredValue, slot: u32) bool {
        assert(slot < self.arena.entries.items.len);
        assert(key.kids.len == StoredValue.kid_count(key.entry));
        return key.matches(StoredValue.from_arena(self.arena, slot));
    }
};

/// The evaluator's scratch arena contains the current level as a prefix, followed by temporary
/// values for one expansion. The next level has an independent arena with the same ID encoding.
const Frontier = struct {
    first: u32 = 0,
    end: u32 = 0,
    level: u32 = 1,
    curr_rows: std.ArrayList(ValueId) = .empty,
    next_rows: std.ArrayList(ValueId) = .empty,
    curr_accs: std.ArrayList(value.Fp128) = .empty,
    next_accs: std.ArrayList(value.Fp128) = .empty,
    next_level_arena: ValueArena = .{},
    next_has_shallow: bool = false,
    curr_entries: usize = 0,
    curr_ids: usize = 0,
    /// Values whose lazy caches may refer to expansion temporaries after evaluation.
    shallow: std.ArrayList(struct { slot: u32, deep: bool, prep: bool }) = .empty,
    curr_remap: value.EpochMap(u32, ValueId) = .empty,
    temp_remap: value.EpochMap(u32, ValueId) = .empty,
    work: std.ArrayList(ValueId) = .empty,
    kids: std.ArrayList(ValueId) = .empty,
    index: std.HashMapUnmanaged(u32, void, LevelValueIndex, 80) = .empty,

    fn release_arena(arena: *ValueArena, alloc: std.mem.Allocator) void {
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        arena.entries.deinit(alloc);
        arena.ids.deinit(alloc);
        arena.fps.deinit(alloc);
        arena.enums.deinit(alloc);
        arena.* = .{};
    }

    fn deinit(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator) void {
        assert(self.first <= self.end);
        assert(env.pool.consistent());
        if (self.curr_entries != 0) release_arena(&env.pool.arenas[1], env.gpa);
        release_arena(&self.next_level_arena, env.gpa);
        inline for (.{
            &self.curr_rows, &self.next_rows,  &self.curr_accs,  &self.next_accs,
            &self.shallow,   &self.curr_remap, &self.temp_remap, &self.work,
            &self.kids,      &self.index,
        }) |list| list.deinit(gpa);
    }

    fn advance(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator, end: u32) BfsError!void {
        assert(self.end <= end);
        assert(env.drivers.items.len == 0);
        const curr_level_arena = &env.pool.arenas[1];
        if (self.next_rows.items.len == 0 and self.next_level_arena.entries.items.len == 0) {
            release_arena(curr_level_arena, env.gpa);
            release_arena(&self.next_level_arena, env.gpa);
            self.curr_rows.deinit(gpa);
            self.curr_rows = .empty;
            self.next_rows.deinit(gpa);
            self.next_rows = .empty;
            self.curr_accs.deinit(gpa);
            self.curr_accs = .empty;
            self.next_accs.deinit(gpa);
            self.next_accs = .empty;
        } else {
            curr_level_arena.reset();
            std.mem.swap(ValueArena, curr_level_arena, &self.next_level_arena);
            value.truncate_list(&self.curr_rows, 0);
            std.mem.swap(std.ArrayList(ValueId), &self.curr_rows, &self.next_rows);
            value.truncate_list(&self.curr_accs, 0);
            std.mem.swap(std.ArrayList(value.Fp128), &self.curr_accs, &self.next_accs);
        }
        self.curr_entries = curr_level_arena.entries.items.len;
        self.curr_ids = curr_level_arena.ids.items.len;
        self.first = self.end;
        self.end = end;
        self.level += 1;
        self.index.clearRetainingCapacity();
        self.curr_remap.clear();
        self.temp_remap.clear();
        value.truncate_list(&self.shallow, 0);
        if (self.next_has_shallow) {
            self.next_has_shallow = false;
            for (curr_level_arena.entries.items, 0..) |e, slot| {
                if (!e.deep or !e.prep) {
                    try self.shallow.append(gpa, .{
                        .slot = @intCast(slot),
                        .deep = e.deep,
                        .prep = e.prep,
                    });
                }
            }
        }
    }

    fn reset_expansion(self: *Frontier, env: *ModelEnv) void {
        assert(self.curr_entries <= env.pool.scratch_count());
        assert(self.curr_ids <= env.pool.arenas[1].ids.items.len);
        // Reset evaluator frames and bindings without resetting the frontier's value IDs.
        var retained: ValueArena = .{};
        std.mem.swap(ValueArena, &retained, &env.pool.arenas[1]);
        env.reset_scratch();
        std.mem.swap(ValueArena, &retained, &env.pool.arenas[1]);
        const arena = &env.pool.arenas[1];
        for (self.shallow.items) |item| {
            const e = &arena.entries.items[item.slot];
            assert(!item.deep or arena.enums.items[item.slot] == none);
            e.deep = item.deep;
            arena.enums.items[item.slot] = none;
            e.prep = item.prep;
        }
        value.truncate_list(&arena.entries, self.curr_entries);
        value.truncate_list(&arena.fps, self.curr_entries);
        value.truncate_list(&arena.enums, self.curr_entries);
        value.truncate_list(&arena.ids, self.curr_ids);
        self.temp_remap.clear();
    }

    fn prepare_parallel(self: *Frontier, env: *ModelEnv) BfsError!void {
        assert(self.curr_entries <= env.pool.scratch_count());
        assert(self.curr_ids <= env.pool.arenas[1].ids.items.len);
        if (self.level <= 1 or self.shallow.items.len == 0) return;
        const arena = &env.pool.arenas[1];
        var keep: usize = 0;
        for (self.shallow.items) |item| {
            const id: ValueId = item.slot | value.scratch_bit;
            const e = arena.entries.items[item.slot];
            const sz = if (value.ValuePool.is_set_tag(e.tag)) env.pool.known_size(id) else -1;
            const want_deep = (e.tag == .set_enum and e.b != 0) or
                (value.ValuePool.is_set_tag(e.tag) and e.fin and sz >= 0 and sz <= 256);
            if (want_deep) {
                env.pool.ensure(.deep, id) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => {},
                };
            }
            const after = arena.entries.items[item.slot];
            if (!after.deep or !after.prep) {
                self.shallow.items[keep] = .{
                    .slot = item.slot,
                    .deep = after.deep,
                    .prep = after.prep,
                };
                keep += 1;
            }
        }
        self.shallow.shrinkRetainingCapacity(keep);
        self.curr_entries = arena.entries.items.len;
        self.curr_ids = arena.ids.items.len;
    }

    fn store_row(
        self: *Frontier,
        env: *ModelEnv,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        row_values: []const ValueId,
    ) value.Error!void {
        assert(row_values.len == env.var_count());
        assert(self.work.items.len == 0);
        const before = self.next_rows.items.len;
        errdefer self.next_rows.shrinkRetainingCapacity(before);
        try self.next_rows.ensureUnusedCapacity(gpa, row_values.len);
        const allow_lazy = env.view != null;
        for (row_values) |id| {
            const c = try self.copy_value(env, arena_alloc, gpa, id, allow_lazy);
            self.next_rows.appendAssumeCapacity(c);
        }
        assert(self.next_rows.items.len == before + row_values.len);
    }

    fn source(env: *ModelEnv, id: ValueId, allow_lazy: bool) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &env.pool;
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set => if (allow_lazy) blk: {
                const kept = try pool.promote_keep_lazy(id);
                try env.end_persistent();
                break :blk kept;
            } else pool.fail(
                "Attempted to fingerprint a non-value (operator or lazy function).",
                .{},
            ),
            .set_enum => if (e.b != 0) pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) pool.elems(id) else id,
            else => id,
        };
    }

    fn resolved(self: *const Frontier, id: ValueId) ValueId {
        assert(id != none);
        if (!value.ValuePool.is_scratch(id)) return id;
        const slot = id & ~value.scratch_bit;
        assert(slot < value.arena_entries_max);
        return if (slot < self.curr_entries)
            self.curr_remap.get(slot) orelse none
        else
            self.temp_remap.get(slot) orelse none;
    }

    fn copy_value(
        self: *Frontier,
        env: *ModelEnv,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        root: ValueId,
        allow_lazy: bool,
    ) value.Error!ValueId {
        const pool = &env.pool;
        assert(root != none);
        assert(self.work.items.len == 0);
        const existing = self.resolved(root);
        if (existing != none) return existing;
        try self.work.append(gpa, root);
        defer self.work.clearRetainingCapacity();
        while (self.work.getLastOrNull()) |id| {
            if (self.resolved(id) != none) {
                _ = self.work.pop();
                continue;
            }
            const src = try source(env, id, allow_lazy);
            if (value.ValuePool.is_scratch(src) and try self.push_children(pool, gpa, src)) {
                continue;
            }
            const copy = if (value.ValuePool.is_scratch(src))
                try self.copy_entry(pool, arena_alloc, gpa, src)
            else
                src;
            const slot = id & ~value.scratch_bit;
            if (slot < self.curr_entries) {
                try self.curr_remap.put(gpa, slot, copy);
            } else {
                try self.temp_remap.put(gpa, slot, copy);
            }
            _ = self.work.pop();
        }
        assert(self.resolved(root) != none);
        return self.resolved(root);
    }

    fn push_children(
        self: *Frontier,
        pool: *const value.ValuePool,
        gpa: std.mem.Allocator,
        src: ValueId,
    ) BfsError!bool {
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = self.work.items.len;
        for (first..count) |k| try self.push_child(gpa, pool.kid(src, @intCast(k)));
        switch (e.tag) {
            .subset, .seq_set, .k_subset => try self.push_child(gpa, e.a),
            .fcn_set, .cup, .cap, .diff => {
                try self.push_child(gpa, e.a);
                try self.push_child(gpa, e.b);
            },
            else => {},
        }
        return self.work.items.len != before;
    }

    fn push_child(self: *Frontier, gpa: std.mem.Allocator, id: ValueId) BfsError!void {
        assert(id != none);
        assert(self.work.items.len > 0);
        if (self.resolved(id) == none) try self.work.append(gpa, id);
    }

    fn copy_entry(
        self: *Frontier,
        pool: *const value.ValuePool,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        src: ValueId,
    ) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(src));
        assert(self.work.items.len > 0);
        var e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        try self.kids.resize(gpa, count);
        for (self.kids.items, 0..) |*kid, k| {
            const id = pool.kid(src, @intCast(k));
            kid.* = if (k < first) id else self.resolved(id);
            assert(k < first or kid.* != none);
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => e.a = self.resolved(e.a),
            .fcn_set, .cup, .cap, .diff => {
                e.a = self.resolved(e.a);
                e.b = self.resolved(e.b);
            },
            else => {},
        }
        switch (e.tag) {
            .tuple, .record, .fcn, .set_enum => {
                if (e.tag == .set_enum and e.b != 0) {
                    e.deep = false;
                    e.prep = true;
                } else {
                    e.deep = true;
                    for (self.kids.items[first..]) |id| if (value.ValuePool.is_scratch(id)) {
                        e.deep = e.deep and
                            self.next_level_arena.entries.items[id & ~value.scratch_bit].deep;
                    } else {
                        e.deep = e.deep and pool.get(id).deep;
                    };
                    e.prep = true;
                }
            },
            .interval,
            .subset,
            .seq_set,
            .k_subset,
            .fcn_set,
            .rec_set,
            .cross,
            .cup,
            .cap,
            .diff,
            .union_set,
            => {
                e.deep = false;
                e.prep = false;
            },
            else => {},
        }
        const fp = pool.fp_cached(src);
        return self.intern_value(arena_alloc, gpa, .{ .entry = e, .kids = self.kids.items }, fp);
    }

    fn intern_value(
        self: *Frontier,
        alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        item: StoredValue,
        fp: value.Fp128,
    ) BfsError!ValueId {
        const arena = &self.next_level_arena;
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        const lookup: LevelValueLookup = .{ .arena = arena };
        if (self.index.getKeyAdapted(item, lookup)) |slot| {
            if (!fp.is_zero()) arena.fps.items[slot] = fp;
            return slot | value.scratch_bit;
        }
        const slot: u32 = @intCast(arena.entries.items.len);
        if (slot >= value.arena_entries_max) return error.OutOfMemory;
        try arena.reserve_one(alloc, item.kids.len);
        try self.index.ensureUnusedCapacityContext(gpa, 1, .{ .arena = arena });
        var e = item.entry;
        if (value.ValuePool.has_kids(e.tag)) {
            e.a = @intCast(arena.ids.items.len);
            arena.ids.appendSliceAssumeCapacity(item.kids);
        }
        arena.entries.appendAssumeCapacity(e);
        arena.fps.appendAssumeCapacity(fp);
        arena.enums.appendAssumeCapacity(none);
        if (!e.deep or !e.prep) self.next_has_shallow = true;
        self.index.putAssumeCapacityNoClobberContext(slot, {}, .{ .arena = arena });
        return slot | value.scratch_bit;
    }
};

/// Re-executing an effectful transition may change its successors or repeat a side effect.
fn needs_retained_trace(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const count = comptime blk: {
        var n: usize = 0;
        for (stdlib.table) |entry| {
            if (entry.info.kind == .impure and entry.info.id != .assert_op and
                entry.info.id != .assert_eq) n += 1;
        }
        break :blk n;
    };
    comptime assert(count > 0);
    var blocked: [count]intern.StrId = @splat(invalid);
    var n_blocked: usize = 0;
    inline for (stdlib.table) |entry| {
        if (entry.info.kind == .impure and entry.info.id != .assert_op and
            entry.info.id != .assert_eq)
        {
            if (env.strings.lookup(entry.name)) |id| {
                blocked[n_blocked] = id;
                n_blocked += 1;
            }
        }
    }
    if (n_blocked == 0) return false;
    const active = blocked[0..n_blocked];
    for (env.store.nodes.items) |node| {
        const name = switch (node) {
            .ident => |n| n.name,
            .apply => |n| n.op_name,
            else => continue,
        };
        assert(name != invalid);
        if (std.mem.indexOfScalar(intern.StrId, active, name) != null) return true;
    }
    return false;
}

/// Keep the original expansion's closures alive when its rejected row will be used by ALIAS.
const ReplayBindings = struct {
    cells: @FieldType(ModelEnv, "cells") = .empty,
    scopes: @FieldType(ModelEnv, "scopes") = .empty,
    lazy_fns: @FieldType(ModelEnv, "lazy_fns") = .empty,

    fn save(self: *ReplayBindings, gpa: std.mem.Allocator, env: *const ModelEnv) BfsError!void {
        assert(env.frozen);
        assert(env.frames.items.len == 0);
        try self.cells.appendSlice(gpa, env.cells.items[env.cells_frozen..]);
        try self.scopes.appendSlice(gpa, env.scopes.items[env.scopes_frozen..]);
        try self.lazy_fns.appendSlice(gpa, env.lazy_fns.items[env.lazy_frozen..]);
    }

    fn restore(self: *const ReplayBindings, env: *ModelEnv) void {
        assert(env.cells.items.len == env.cells_frozen);
        assert(env.scopes.items.len == env.scopes_frozen);
        assert(env.lazy_fns.items.len == env.lazy_frozen);
        env.cells.appendSliceAssumeCapacity(self.cells.items);
        env.scopes.appendSliceAssumeCapacity(self.scopes.items);
        env.lazy_fns.appendSliceAssumeCapacity(self.lazy_fns.items);
    }

    fn deinit(self: *ReplayBindings, gpa: std.mem.Allocator) void {
        assert(self.cells.items.len == 0 or self.cells.items[0].name != invalid);
        assert(self.scopes.items.len == 0 or self.scopes.items[0].root != invalid);
        self.cells.deinit(gpa);
        self.scopes.deinit(gpa);
        self.lazy_fns.deinit(gpa);
    }
};

const max_general_workers: u32 = 16;
const parallel_frontier_min_default: u32 = 64;

const ThreadGate = enum(u32) { pending, running, cancelled };

const SpinBarrier = struct {
    total: u32,
    io: ?std.Io = null,
    arrived: std.atomic.Value(u32) = .init(0),
    generation: std.atomic.Value(u32) = .init(0),

    fn init(total: u32, io: ?std.Io) SpinBarrier {
        assert(total > 0);
        assert(total <= max_general_workers);
        return .{ .total = total, .io = io };
    }

    fn wait(self: *SpinBarrier) void {
        assert(self.total > 0);
        const gen = self.generation.load(.acquire);
        const prev = self.arrived.fetchAdd(1, .acq_rel);
        assert(prev < self.total);
        if (prev + 1 == self.total) {
            self.arrived.store(0, .monotonic);
            self.generation.store(gen +% 1, .release);
            if (comptime builtin.os.tag != .freestanding) {
                if (self.io) |io| io.futexWake(u32, &self.generation.raw, self.total);
            }
            return;
        }
        var spins: u32 = 0;
        while (self.generation.load(.acquire) == gen) {
            if (spins < 64) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else if (comptime builtin.os.tag != .freestanding) {
                if (self.io) |io| {
                    io.futexWaitUncancelable(u32, &self.generation.raw, gen);
                } else {
                    std.Thread.yield() catch {};
                }
            }
        }
    }
};

const LevelSlot = struct {
    meta: std.atomic.Value(u32) = .init(0),
    min_sid: std.atomic.Value(u32) = .init(no_parent),
    fp_lo: u64 = 0,
    fp_hi: u64 = 0,
};

const LevelHit = struct {
    hit: bool,
    need_stage: bool,
};

/// Lock-free epoch-stamped same-level fingerprint filter shared by workers during parallel BFS.
/// Entries are published ONLY after a successor passes all state invariants, preserving exact
/// minimum-parent determinism and never skipping invariant checks on failing states.
const AtomicLevelSet = struct {
    slots: []LevelSlot = &.{},
    mask: usize = 0,
    epoch: u32 = 0,
    active: bool = false,

    const max_probe: usize = 8;
    const max_slots: usize = 1 << 20;
    const max_epoch: u32 = (1 << 30) - 1;

    fn deinit(self: *AtomicLevelSet, gpa: std.mem.Allocator) void {
        assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        if (self.slots.len > 0) gpa.free(self.slots);
        self.* = .{};
    }

    fn prepare(
        self: *AtomicLevelSet,
        gpa: std.mem.Allocator,
        level_len: u32,
        enable: bool,
    ) BfsError!void {
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        self.active = enable;
        if (!enable) return;
        const want_raw = @max(@as(usize, 4096), @min(max_slots, @as(usize, level_len) * 4));
        const cap = std.math.ceilPowerOfTwoAssert(usize, want_raw);
        if (self.slots.len < cap) {
            const next = try gpa.alloc(LevelSlot, cap);
            @memset(next, .{});
            if (self.slots.len > 0) gpa.free(self.slots);
            self.slots = next;
            self.mask = cap - 1;
            self.epoch = 1;
            return;
        }
        self.epoch += 1;
        if (self.epoch > max_epoch) {
            @memset(self.slots, .{});
            self.epoch = 1;
        }
        assert(self.epoch > 0 and self.epoch <= max_epoch);
    }

    fn lookup(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) LevelHit {
        assert(self.active and self.slots.len > 0);
        assert(self.epoch > 0 and self.epoch <= max_epoch);
        const ep = self.epoch;
        const ready: u32 = (ep << 2) | 2;
        var idx: usize = @intCast(fp.lo & self.mask);
        var p: usize = 0;
        while (p < max_probe) : (p += 1) {
            const sl = &self.slots[idx];
            const m = sl.meta.load(.acquire);
            if (m == ready) {
                if (sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                    const prev = sl.min_sid.fetchMin(sid, .acq_rel);
                    return .{ .hit = true, .need_stage = sid < prev };
                }
            } else if ((m >> 2) != ep) {
                return .{ .hit = false, .need_stage = true };
            }
            idx = (idx + 1) & self.mask;
        }
        return .{ .hit = false, .need_stage = true };
    }

    fn insert_ok(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) bool {
        assert(self.active and self.slots.len > 0);
        assert(self.epoch > 0 and self.epoch <= max_epoch);
        const ep = self.epoch;
        const busy: u32 = (ep << 2) | 1;
        const ready: u32 = (ep << 2) | 2;
        var idx: usize = @intCast(fp.lo & self.mask);
        var p: usize = 0;
        while (p < max_probe) : (p += 1) {
            const sl = &self.slots[idx];
            var m = sl.meta.load(.acquire);
            if (m == ready) {
                if (sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                    const prev = sl.min_sid.fetchMin(sid, .acq_rel);
                    return sid < prev;
                }
            } else if ((m >> 2) != ep) {
                if (sl.meta.cmpxchgWeak(m, busy, .acq_rel, .acquire) == null) {
                    sl.fp_lo = fp.lo;
                    sl.fp_hi = fp.hi;
                    sl.min_sid.store(sid, .monotonic);
                    sl.meta.store(ready, .release);
                    return true;
                }
                m = sl.meta.load(.acquire);
                if (m == ready and sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                    const prev = sl.min_sid.fetchMin(sid, .acq_rel);
                    return sid < prev;
                }
            }
            idx = (idx + 1) & self.mask;
        }
        return true;
    }
};

const PendingSucc = struct {
    ordinal: u32,
    ai: i32,
    old_id: u32,
    fp: value.Fp128,
    acc: value.Fp128,
    best_perm: u32,
    row_start: u32,
    view_val: ValueId,
    canon_start: u32,
};

const PendingParent = struct {
    sid: u32,
    gen_count: u32,
    succ_start: u32,
    succ_len: u32,
    por_ample: bool = false,
};

const ChunkMeta = struct {
    worker_id: u16 = 0,
    parent_start: u32 = 0,
    parent_count: u32 = 0,
};

const StageSlot = struct {
    val: ValueId = none,
    epoch: u32 = 0,
};

const StageFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

const PermFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

const max_flat_curr_stage: u32 = 4_000_000;

const GeneralWorker = struct {
    gpa: std.mem.Allocator,
    env_storage: ModelEnv,
    env: *ModelEnv,
    n: u32,
    vm: general_ir.VmExec = .{},
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(Checker.StateKey) = .empty,
    perms: []const PermMap = &.{},
    flat_perms: []const FlatPerm = &.{},
    direct_sym: DirectSym = .{},
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    kept_arena: ValueArena = .{},
    staged_rows: std.ArrayList(ValueId) = .empty,
    parents: std.ArrayList(PendingParent) = .empty,
    succs: std.ArrayList(PendingSucc) = .empty,
    stage_work: std.ArrayList(StageFrame) = .empty,
    temp_stage: std.ArrayList(StageSlot) = .empty,
    temp_epoch: u32 = 1,
    curr_stage: std.ArrayList(StageSlot) = .empty,
    curr_epoch: u32 = 1,
    curr_stage_flat: bool = true,
    curr_stage_remap: value.EpochMap(u32, ValueId) = .empty,
    dedup_scratch: ?disk_store.LookupScratch = null,
    has_shallow: bool = false,
    initialized: bool = false,

    fn init_in_place(
        self: *GeneralWorker,
        gpa: std.mem.Allocator,
        ck: *const Checker,
    ) BfsError!void {
        assert(ck.env.frozen);
        assert(ck.n == ck.env.var_count());
        self.* = .{
            .gpa = gpa,
            .env_storage = undefined,
            .env = undefined,
            .n = ck.n,
            .perms = ck.perms.items,
            .flat_perms = ck.flat_perms.items,
        };
        self.env = &self.env_storage;
        try ModelEnv.init_worker(&self.env_storage, gpa, ck.env);
        errdefer self.env_storage.deinit_worker();
        if (ck.direct_sym.active()) {
            self.direct_sym = try DirectSym.clone_config(&ck.direct_sym, gpa);
        }
        self.initialized = true;
    }

    fn deinit(self: *GeneralWorker) void {
        if (!self.initialized) return;
        assert(self.env == &self.env_storage);
        assert(self.env_storage.is_worker);
        const gpa = self.gpa;
        if (self.dedup_scratch) |*ds| {
            ds.deinit(gpa);
            self.dedup_scratch = null;
        }
        self.kept_arena.deinit(gpa);
        self.direct_sym.deinit(gpa);
        self.vm.deinit(gpa);
        inline for (.{
            &self.rows,       &self.acts,             &self.por_ords,       &self.por_keys,
            &self.perm_memo,  &self.perm_work,        &self.perm_keys,      &self.perm_values,
            &self.perm_order, &self.perm_best,        &self.perm_candidate, &self.staged_rows,
            &self.parents,    &self.succs,            &self.stage_work,     &self.temp_stage,
            &self.curr_stage, &self.curr_stage_remap,
        }) |list| list.deinit(gpa);
        self.env_storage.deinit_worker();
        self.initialized = false;
    }

    fn reset_temp_stage(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.temp_epoch != 0);
        self.temp_epoch +%= 1;
        if (self.temp_epoch == 0) {
            @memset(self.temp_stage.items, .{});
            self.temp_epoch = 1;
        }
    }

    fn reset_level(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.env == &self.env_storage);
        self.kept_arena.reset();
        self.has_shallow = false;
        value.truncate_list(&self.staged_rows, 0);
        value.truncate_list(&self.parents, 0);
        value.truncate_list(&self.succs, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        value.truncate_list(&self.stage_work, 0);
        self.reset_temp_stage();
        self.curr_epoch +%= 1;
        if (self.curr_epoch == 0) {
            @memset(self.curr_stage.items, .{});
            self.curr_epoch = 1;
        }
        self.curr_stage_remap.clear();
        self.perm_memo.clear();
        self.env.reset_scratch();
    }

    fn weight(self: *const GeneralWorker, v: ValueId) u64 {
        assert(self.initialized);
        assert(v != none);
        return sym_order_weight(&self.env.pool, v);
    }

    fn canonical_order(self: *GeneralWorker, base: []const ValueId) void {
        const order = self.perm_order.items;
        assert(order.len == base.len);
        assert(self.initialized);
        if (order.len <= 64) {
            var weights: [64]u64 = undefined;
            for (base, 0..) |v, idx| weights[idx] = self.weight(v);
            var i: usize = 1;
            while (i < order.len) : (i += 1) {
                const slot = order[i];
                const cost = weights[slot];
                var j = i;
                while (j > 0 and weights[order[j - 1]] > cost) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = slot;
            }
            return;
        }
        var i: usize = 1;
        while (i < order.len) : (i += 1) {
            const slot = order[i];
            const cost = self.weight(base[slot]);
            var j = i;
            while (j > 0 and self.weight(base[order[j - 1]]) > cost) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = slot;
        }
    }

    inline fn permuted(self: *GeneralWorker, id: ValueId, permutation: u32) value.Error!?ValueId {
        assert(id != none);
        assert(permutation < self.perms.len);
        const pool = &self.env.pool;
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => id,
            .tuple, .record, .fcn, .set_enum => if (e.n == 0)
                id
            else
                self.perm_memo.get((@as(u64, permutation) << 32) | id),
            .model_v => blk: {
                if (self.flat_perms.len > 0 and !value.ValuePool.is_scratch(id)) {
                    const fp = &self.flat_perms[permutation];
                    for (fp.from_id[0..fp.len], 0..) |fid, idx| {
                        if (fid == id) break :blk fp.to_id[idx];
                    }
                    break :blk id;
                }
                break :blk try self.permuted_model_slow(id, permutation);
            },
            else => self.perm_memo.get((@as(u64, permutation) << 32) | id),
        };
    }

    noinline fn permuted_model_slow(
        self: *GeneralWorker,
        id: ValueId,
        permutation: u32,
    ) value.Error!ValueId {
        assert(id != none);
        assert(permutation < self.perms.len);
        const pool = &self.env.pool;
        return if (self.perms[permutation].get(pool.str_of(id))) |to|
            try pool.mk_model(to)
        else
            id;
    }

    fn permute(self: *GeneralWorker, root: ValueId, permutation: u32) value.Error!ValueId {
        assert(root != none);
        assert(permutation < self.perms.len);
        if (try self.permuted(root, permutation)) |id| return id;
        assert(self.perm_work.items.len == 0);
        try self.perm_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.perm_work, 0);
        while (self.perm_work.items.len > 0) {
            const top = self.perm_work.items.len - 1;
            const fr = self.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted(fr.id, permutation) != null) {
                    value.truncate_list(&self.perm_work, top);
                    continue;
                }
                const src = if (self.env.pool.is_fcn_like(fr.id))
                    fr.id
                else
                    try self.env.pool.elems(fr.id);
                self.perm_work.items[top].src = src;
                self.perm_work.items[top].expanded = true;
                if (try self.permute_push_children(src, permutation)) continue;
            }
            const cur = self.perm_work.items[top];
            const image = try self.permute_build(cur.src, permutation);
            const key = (@as(u64, permutation) << 32) | cur.id;
            try self.perm_memo.put(self.gpa, key, image);
            value.truncate_list(&self.perm_work, top);
        }
        return (try self.permuted(root, permutation)).?;
    }

    fn permute_push_children(
        self: *GeneralWorker,
        src: ValueId,
        permutation: u32,
    ) value.Error!bool {
        const pool = &self.env.pool;
        const entry = pool.get(src);
        assert(entry.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(entry);
        const first = if (entry.tag == .record) entry.n else 0;
        assert(first <= kids);
        const before = self.perm_work.items.len;
        for (pool.kids_slice(src)[first..kids]) |child| {
            switch (pool.tag(child)) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try self.permuted(child, permutation) == null) {
                try self.perm_work.append(self.gpa, .{ .id = child });
            }
        }
        return self.perm_work.items.len != before;
    }

    fn permute_build(self: *GeneralWorker, src: ValueId, permutation: u32) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        assert(permutation < self.perms.len);
        var unchanged = true;
        try self.perm_values.resize(self.gpa, e.n);
        const values = self.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        const src_vals = pool.kids_slice(src)[start .. start + e.n];
        for (values, src_vals) |*item, orig| {
            item.* = (try self.permuted(orig, permutation)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) return self.permute_build_fcn(src, permutation, unchanged);
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(values),
            .set_enum => if (e.b == 0 and try_sort_model_set(pool, values))
                pool.mk_set_sorted(.scratch, values)
            else
                pool.mk_set(values),
            .record => blk: {
                try self.perm_keys.resize(self.gpa, e.n);
                @memcpy(self.perm_keys.items, pool.kids_slice(src)[0..e.n]);
                break :blk pool.mk_record_sorted(.scratch, self.perm_keys.items, values);
            },
            else => unreachable,
        };
    }

    fn permute_build_fcn(
        self: *GeneralWorker,
        src: ValueId,
        permutation: u32,
        same_values: bool,
    ) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .fcn);
        assert(e.n == self.perm_values.items.len);
        try self.perm_keys.resize(self.gpa, e.n);
        var same_keys = true;
        const src_keys = pool.kids_slice(src)[0..e.n];
        for (self.perm_keys.items, src_keys) |*key, orig| {
            key.* = (try self.permuted(orig, permutation)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and same_values) return src;
        if (same_keys or try_sort_model_pairs(pool, self.perm_keys.items, self.perm_values.items)) {
            return pool.mk_fcn_sorted(.scratch, self.perm_keys.items, self.perm_values.items);
        }
        return pool.mk_fcn_pairs(self.perm_keys.items, self.perm_values.items);
    }

    fn try_perm_lazy(self: *GeneralWorker, base: []const ValueId, perm_idx: u32) value.Error!bool {
        assert(base.len == self.n);
        assert(perm_idx < self.perms.len);
        const order = self.perm_order.items;
        const pool = &self.env.pool;
        for (order, 0..) |slot, k| {
            const v = try self.permute(base[slot], perm_idx);
            self.perm_candidate.items[slot] = v;
            const b = self.perm_best.items[slot];
            if (v == b and pool.get(v).deep) continue;
            const cmp = try pool.value_cmp(v, b);
            if (cmp == .gt) return false;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    self.perm_candidate.items[rem] = try self.permute(base[rem], perm_idx);
                }
                std.mem.swap(std.ArrayList(ValueId), &self.perm_best, &self.perm_candidate);
                return true;
            }
        }
        return false;
    }

    fn canonical(
        self: *GeneralWorker,
        base: []const ValueId,
        seed_perm: u32,
        out_perm: *u32,
    ) value.Error![]const ValueId {
        assert(base.len == self.n);
        assert(self.perms.len > 0);
        try self.perm_best.resize(self.gpa, base.len);
        @memcpy(self.perm_best.items, base);
        try self.perm_candidate.resize(self.gpa, base.len);
        try self.perm_order.resize(self.gpa, base.len);
        for (self.perm_order.items, 0..) |*i, k| i.* = @intCast(k);
        self.canonical_order(base);
        var best_p: u32 = 0;
        if (seed_perm > 0 and seed_perm - 1 < self.perms.len) {
            if (try self.try_perm_lazy(base, seed_perm - 1)) best_p = seed_perm;
        }
        for (0..self.perms.len) |i| {
            if (i + 1 == seed_perm) continue;
            if (try self.try_perm_lazy(base, @intCast(i))) best_p = @intCast(i + 1);
        }
        out_perm.* = best_p;
        return self.perm_best.items;
    }

    inline fn stage_resolved(self: *const GeneralWorker, id: ValueId) ValueId {
        assert(id != none);
        if (!value.ValuePool.is_scratch(id)) return id;
        const slot = id & ~value.scratch_bit;
        const curr_entries = self.env.pool.curr_entries;
        if (slot < curr_entries) {
            if (self.curr_stage_flat) {
                if (slot < self.curr_stage.items.len and
                    self.curr_stage.items[slot].epoch == self.curr_epoch)
                {
                    return self.curr_stage.items[slot].val;
                }
                return none;
            }
            return self.curr_stage_remap.get(slot) orelse none;
        }
        const local = slot - curr_entries;
        if (local < self.temp_stage.items.len and
            self.temp_stage.items[local].epoch == self.temp_epoch)
        {
            return self.temp_stage.items[local].val;
        }
        return none;
    }

    fn stage_put(self: *GeneralWorker, id: ValueId, copy: ValueId) BfsError!void {
        assert(value.ValuePool.is_scratch(id));
        assert(copy != none);
        const slot = id & ~value.scratch_bit;
        const curr_entries = self.env.pool.curr_entries;
        if (slot < curr_entries) {
            if (self.curr_stage_flat) {
                if (slot >= self.curr_stage.items.len) {
                    const old_len = self.curr_stage.items.len;
                    const want = @min(
                        @as(usize, curr_entries),
                        @max(@as(usize, slot) + 1, old_len * 2 + 256),
                    );
                    try self.curr_stage.resize(self.gpa, want);
                    @memset(self.curr_stage.items[old_len..], .{});
                }
                self.curr_stage.items[slot] = .{ .val = copy, .epoch = self.curr_epoch };
                return;
            }
            try self.curr_stage_remap.put(self.gpa, slot, copy);
            return;
        }
        const local = slot - curr_entries;
        if (local >= self.temp_stage.items.len) {
            const old_len = self.temp_stage.items.len;
            const want = @max(@as(usize, local) + 1, old_len * 2 + 256);
            try self.temp_stage.resize(self.gpa, want);
            @memset(self.temp_stage.items[old_len..], .{});
        }
        self.temp_stage.items[local] = .{ .val = copy, .epoch = self.temp_epoch };
    }

    fn stage_source(self: *GeneralWorker, id: ValueId) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &self.env.pool;
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set => blk: {
                pool.need_serial = true;
                break :blk error.EvalFailed;
            },
            .set_enum => if (e.b != 0) pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) pool.elems(id) else id,
            else => id,
        };
    }

    fn stage_try_direct(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
        assert(value.ValuePool.is_scratch(root));
        const pool = &self.env.pool;
        const e0 = pool.get(root);
        if (e0.tag != .tuple and e0.tag != .record and e0.tag != .fcn and
            !(e0.tag == .set_enum and e0.b == 0)) return null;
        const ar = &self.kept_arena;
        assert(ar.entries.items.len == ar.fps.items.len);
        const count = StoredValue.kid_count(e0);
        const first: u32 = if (e0.tag == .record) e0.n else 0;
        const src_kids = pool.kids_slice(root)[0..count];
        if (count > first and self.stage_resolved(src_kids[first]) == none) return null;
        if (ar.entries.items.len >= value.arena_entries_max or
            ar.ids.items.len + count > std.math.maxInt(u32))
        {
            pool.need_serial = true;
            return error.EvalFailed;
        }
        try ar.reserve_one(self.gpa, count);
        const dst_start: u32 = @intCast(ar.ids.items.len);
        const dst = ar.ids.allocatedSlice()[dst_start..][0..count];
        if (first > 0) @memcpy(dst[0..first], src_kids[0..first]);
        var all_deep = true;
        for (src_kids[first..count], dst[first..count]) |kid_id, *out| {
            const res = self.stage_resolved(kid_id);
            if (res == none) return null;
            out.* = res;
            const kdeep = if (value.ValuePool.is_scratch(res))
                ar.entries.items[res & ~value.scratch_bit].deep
            else
                pool.get(res).deep;
            all_deep = all_deep and kdeep;
        }
        ar.ids.items.len = dst_start + count;
        var e = e0;
        e.a = dst_start;
        e.deep = all_deep;
        e.prep = true;
        if (!all_deep) self.has_shallow = true;
        const local_idx: u32 = @intCast(ar.entries.items.len);
        ar.entries.appendAssumeCapacity(e);
        ar.fps.appendAssumeCapacity(pool.fp_cached(root));
        ar.enums.appendAssumeCapacity(none);
        const copy: ValueId = local_idx | value.scratch_bit;
        try self.stage_put(root, copy);
        return copy;
    }

    fn stage_value(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
        assert(root != none);
        assert(self.stage_work.items.len == 0);
        if (!value.ValuePool.is_scratch(root)) return root;
        const existing = self.stage_resolved(root);
        if (existing != none) return existing;
        if (try self.stage_try_direct(root)) |direct| return direct;
        if (try self.stage_value_nested(root)) |nested| return nested;
        return self.stage_value_slow(root);
    }

    noinline fn stage_value_nested(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
        assert(value.ValuePool.is_scratch(root));
        assert(self.initialized);
        var work: [16]StageFrame = undefined;
        var wp: usize = 1;
        work[0] = .{ .id = root };
        while (wp > 0) {
            const top = wp - 1;
            const fr = work[top];
            if (!fr.expanded) {
                if (self.stage_resolved(fr.id) != none) {
                    wp = top;
                    continue;
                }
                const src = try self.stage_source(fr.id);
                work[top].src = src;
                work[top].expanded = true;
                if (self.stage_resolved(src) == none) {
                    const pushed = self.stage_push_fixed(src, &work, &wp) orelse return null;
                    if (pushed) continue;
                }
            }
            const cur = work[top];
            const copy = blk: {
                const res = self.stage_resolved(cur.src);
                if (res != none) break :blk res;
                break :blk try self.stage_copy_entry(cur.src);
            };
            try self.stage_put(cur.id, copy);
            if (cur.src != cur.id and value.ValuePool.is_scratch(cur.src)) {
                try self.stage_put(cur.src, copy);
            }
            wp = top;
        }
        return self.stage_resolved(root);
    }

    inline fn stage_push_fixed(
        self: *const GeneralWorker,
        src: ValueId,
        work: *[16]StageFrame,
        wp: *usize,
    ) ?bool {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = wp.*;
        if (count > first) {
            for (pool.kids_slice(src)[first..count]) |c| {
                if (self.stage_resolved(c) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = c };
                    wp.* += 1;
                }
            }
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => {
                if (self.stage_resolved(e.a) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = e.a };
                    wp.* += 1;
                }
            },
            .fcn_set, .cup, .cap, .diff => {
                if (self.stage_resolved(e.a) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = e.a };
                    wp.* += 1;
                }
                if (self.stage_resolved(e.b) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = e.b };
                    wp.* += 1;
                }
            },
            else => {},
        }
        return wp.* != before;
    }

    noinline fn stage_value_slow(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(root));
        assert(self.stage_work.items.len == 0);
        try self.stage_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.stage_work, 0);
        while (self.stage_work.items.len > 0) {
            const top = self.stage_work.items.len - 1;
            const fr = self.stage_work.items[top];
            if (!fr.expanded) {
                if (self.stage_resolved(fr.id) != none) {
                    value.truncate_list(&self.stage_work, top);
                    continue;
                }
                const src = try self.stage_source(fr.id);
                self.stage_work.items[top].src = src;
                self.stage_work.items[top].expanded = true;
                if (self.stage_resolved(src) == none and try self.stage_push_children(src)) {
                    continue;
                }
            }
            const cur = self.stage_work.items[top];
            const copy = blk: {
                const res = self.stage_resolved(cur.src);
                if (res != none) break :blk res;
                break :blk try self.stage_copy_entry(cur.src);
            };
            try self.stage_put(cur.id, copy);
            if (cur.src != cur.id and value.ValuePool.is_scratch(cur.src)) {
                try self.stage_put(cur.src, copy);
            }
            value.truncate_list(&self.stage_work, top);
        }
        return self.stage_resolved(root);
    }

    fn stage_push_children(self: *GeneralWorker, src: ValueId) BfsError!bool {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = self.stage_work.items.len;
        if (count > first) {
            for (pool.kids_slice(src)[first..count]) |c| {
                if (self.stage_resolved(c) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = c });
                }
            }
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => {
                if (self.stage_resolved(e.a) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = e.a });
                }
            },
            .fcn_set, .cup, .cap, .diff => {
                if (self.stage_resolved(e.a) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = e.a });
                }
                if (self.stage_resolved(e.b) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = e.b });
                }
            },
            else => {},
        }
        return self.stage_work.items.len != before;
    }

    fn stage_copy_entry(self: *GeneralWorker, src: ValueId) value.Error!ValueId {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const ar = &self.kept_arena;
        assert(ar.entries.items.len == ar.fps.items.len);
        var e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first: u32 = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        if (ar.entries.items.len >= value.arena_entries_max or
            ar.ids.items.len + count > std.math.maxInt(u32))
        {
            pool.need_serial = true;
            return error.EvalFailed;
        }
        try ar.reserve_one(self.gpa, count);
        var all_deep = true;
        if (value.ValuePool.has_kids(e.tag)) {
            const dst_start: u32 = @intCast(ar.ids.items.len);
            const src_kids = pool.kids_slice(src)[0..count];
            const dst = ar.ids.allocatedSlice()[dst_start..][0..count];
            if (first > 0) @memcpy(dst[0..first], src_kids[0..first]);
            for (src_kids[first..count], dst[first..count]) |kid_id, *out| {
                const res = self.stage_resolved(kid_id);
                assert(res != none);
                out.* = res;
                const kdeep = if (value.ValuePool.is_scratch(res))
                    ar.entries.items[res & ~value.scratch_bit].deep
                else
                    pool.get(res).deep;
                all_deep = all_deep and kdeep;
            }
            e.a = dst_start;
            ar.ids.items.len = dst_start + count;
        } else {
            switch (e.tag) {
                .subset, .seq_set, .k_subset => e.a = self.stage_resolved(e.a),
                .fcn_set, .cup, .cap, .diff => {
                    e.a = self.stage_resolved(e.a);
                    e.b = self.stage_resolved(e.b);
                },
                else => {},
            }
        }
        stage_set_flags(&e, all_deep);
        if (!e.deep or !e.prep) self.has_shallow = true;
        const local_idx: u32 = @intCast(ar.entries.items.len);
        ar.entries.appendAssumeCapacity(e);
        ar.fps.appendAssumeCapacity(pool.fp_cached(src));
        ar.enums.appendAssumeCapacity(none);
        return local_idx | value.scratch_bit;
    }

    fn stage_set_flags(e: *value.Entry, all_deep: bool) void {
        assert(e.tag != .lazy_fcn and e.tag != .filter_set);
        assert(e.n <= std.math.maxInt(u32) / 2);
        switch (e.tag) {
            .tuple, .record, .fcn, .set_enum => {
                if (e.tag == .set_enum and e.b != 0) {
                    e.deep = false;
                    e.prep = true;
                } else {
                    e.deep = all_deep;
                    e.prep = true;
                }
            },
            .interval,
            .subset,
            .seq_set,
            .k_subset,
            .fcn_set,
            .rec_set,
            .cross,
            .cup,
            .cap,
            .diff,
            .union_set,
            => {
                e.deep = false;
                e.prep = false;
            },
            else => {},
        }
    }

    fn stage_row(self: *GeneralWorker, r: []const ValueId) value.Error!u32 {
        assert(r.len == self.n);
        assert(self.stage_work.items.len == 0);
        const start: u32 = @intCast(self.staged_rows.items.len);
        try self.staged_rows.ensureUnusedCapacity(self.gpa, r.len);
        for (r) |v| {
            const sv = if (value.ValuePool.is_scratch(v)) try self.stage_value(v) else v;
            self.staged_rows.appendAssumeCapacity(sv);
        }
        return start;
    }

    fn eval_view(self: *GeneralWorker, v: Pred, input: []const ValueId) value.Error!ValueId {
        assert(input.len == self.n);
        assert(v.node != invalid);
        const cm = &self.env.compiled;
        if (cm.view) |cv| {
            if (cv.entry != general_ir.invalid_pc and cv.source_node == v.node) {
                const res = try self.vm.eval_val(cm, cv.entry, self.env, input, null);
                switch (res) {
                    .ok => |val| return val,
                    .fallback, .eval_failed => {},
                }
            }
        }
        return self.env.eval_value(v, input, null);
    }

    fn eval_compiled_pred(
        self: *GeneralWorker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(cur.len == self.n);
        if (cp) |c| {
            if (c.entry != general_ir.invalid_pc and c.source_node == p.node) {
                const cm = &self.env.compiled;
                const res = try self.vm.eval_bool(cm, c.entry, self.env, cur, nxt);
                switch (res) {
                    .ok => |b| return b,
                    .fallback, .eval_failed => {},
                }
            }
        }
        return self.env.eval_pred(p, cur, nxt);
    }

    fn all_hold_compiled(
        self: *GeneralWorker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_compiled_pred(p, cp, cur, nxt)) return false;
        }
        return true;
    }

    fn any_false_compiled(
        self: *GeneralWorker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        pins_action: ?general_ir.CompiledAction,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const can_pins = if (pins_action) |pa| pa.masks_closed else false;
        const dirty: u64 = if (pins_action) |pa|
            (pa.write_mask | pa.read_nxt_mask)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (can_pins) {
                if (cp) |ci| {
                    if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total and
                        (dirty & ci.read_cur_mask) == 0)
                    {
                        continue;
                    }
                }
            }
            if (!try self.eval_compiled_pred(p, cp, cur, nxt)) return true;
        }
        return false;
    }

    fn expand_one_action(
        self: *GeneralWorker,
        ai: u32,
        cur: []const ValueId,
        record_ords: bool,
    ) value.Error!void {
        assert(cur.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        const cm = &env.compiled;
        const ca = cm.actions[ai];
        const before = self.acts.items.len;
        if (ca.index_var != general_ir.invalid_u16) {
            if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        var handled = false;
        if (ca.fast_body_entry != general_ir.invalid_pc) {
            const ar = try self.vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                self.n,
                &self.rows,
                &self.acts,
                ai,
            );
            handled = ar == .done;
        } else if (ca.guard_entry != general_ir.invalid_pc) {
            const gr = try self.vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
        }
        if (!handled) try env.eval_next_one(ai, cur, &self.rows, &self.acts);
        if (record_ords) {
            const added = self.acts.items.len - before;
            try self.por_ords.ensureUnusedCapacity(self.gpa, added);
            for (0..added) |ord| self.por_ords.appendAssumeCapacity(@intCast(ord));
        }
    }

    fn expand_actions(self: *GeneralWorker, cur: []const ValueId) value.Error!void {
        assert(cur.len == self.n);
        const env = self.env;
        assert(env.compiled.actions.len == env.actions.items.len);
        for (env.actions.items, 0..) |_, ai| {
            try self.expand_one_action(@intCast(ai), cur, false);
        }
    }

    fn fingerprint_full(
        self: *GeneralWorker,
        ck: *const Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!Checker.StateKey {
        assert(r.len == self.n);
        assert(self.initialized);
        var best_perm: u32 = 0;
        const input = if (self.direct_sym.active())
            try self.direct_sym.canonicalize(self, r)
        else if (self.perms.len > 0)
            try self.canonical(r, seed_perm, &best_perm)
        else
            r;
        if (self.env.view) |v| {
            const vv = try self.eval_view(v, input);
            const term = var_term128(0, try Checker.fingerprint_value(&self.env.pool, vv));
            const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(term);
            return .{ .fp = fp, .best_perm = best_perm, .view_val = vv };
        }
        var acc: value.Fp128 = .zero;
        for (input, 0..) |x, i| {
            const term = var_term128(@intCast(i), try Checker.fingerprint_value(&self.env.pool, x));
            acc.lo ^= term.lo;
            acc.hi ^= term.hi;
        }
        const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(acc);
        return .{
            .fp = fp,
            .acc = acc,
            .best_perm = best_perm,
            .canon_row = if (ck.has_symmetry()) input else &.{},
        };
    }

    fn fingerprint_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    ) value.Error!Checker.StateKey {
        assert(s.len == self.n and t.len == self.n);
        assert(sid < ck.count());
        _ = ai;
        if (ck.can_delta_fp() and !ck.opts.force_zero_fp) {
            var changed: u32 = 0;
            for (s, t) |sv, tv| {
                if (sv != tv) changed += 1;
            }
            if (changed == 0) {
                const acc = ck.state_acc(sid);
                return .{ .fp = mix128(acc), .acc = acc };
            }
            if (changed * 2 < self.n) {
                var acc = ck.state_acc(sid);
                for (s, t, 0..) |sv, tv, idx| {
                    if (sv == tv) continue;
                    const i: u32 = @intCast(idx);
                    const old_t = var_term128(
                        i,
                        try Checker.fingerprint_value(&self.env.pool, sv),
                    );
                    const new_t = var_term128(
                        i,
                        try Checker.fingerprint_value(&self.env.pool, tv),
                    );
                    acc.lo ^= old_t.lo ^ new_t.lo;
                    acc.hi ^= old_t.hi ^ new_t.hi;
                }
                return .{ .fp = mix128(acc), .acc = acc };
            }
        }
        const seed_perm: u32 = if (ck.state_perm.items.len > 0) ck.state_perm.items[sid] else 0;
        return self.fingerprint_full(ck, t, seed_perm);
    }

    fn probe_frozen(
        self: *GeneralWorker,
        ck: *const Checker,
        r: []const ValueId,
        key: Checker.StateKey,
    ) value.Error!?u32 {
        assert(r.len == self.n);
        assert(self.initialized);
        if (!ck.exact_keys_active()) return ck.fps.get(key.fp);
        var it = ck.fps.probe(key.fp);
        while (it.next()) |stored_id| {
            const eq = if (self.env.view != null)
                try self.env.pool.value_eq(key.view_val, ck.view_keys.items[stored_id])
            else if (ck.has_symmetry())
                try Checker.rows_equal(
                    &self.env.pool,
                    key.canon_row,
                    ck.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
                )
            else
                try Checker.rows_equal(&self.env.pool, r, ck.row(stored_id));
            if (eq) return stored_id;
        }
        return null;
    }

    const WorkerPorAttempt = enum(u8) { empty_or_c3_fail, committed, failed_parent };

    fn try_worker_por_component(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        full_level_end: u32,
        cur: []const ValueId,
        comp_idx: u16,
    ) value.Error!WorkerPorAttempt {
        assert(cur.len == self.n);
        assert(ck.por_plan.active());
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        for (ck.por_plan.component_actions(comp_idx)) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .failed_parent,
            };
        }
        if (self.acts.items.len == 0) return .empty_or_c3_fail;
        const n = self.n;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const key = self.fingerprint_succ(ck, sid, cur, t, ai) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
            };
            const hit = self.probe_frozen(ck, t, key) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
            };
            if (hit != null and hit.? < full_level_end) return .empty_or_c3_fail;
            try self.por_keys.append(self.gpa, key);
        }
        const succ_start: u32 = @intCast(self.succs.items.len);
        k = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            if (!try self.check_succ_preds(cur, t, ai, true)) return .failed_parent;
            const ok = try self.stage_pending_succ(
                ck,
                t,
                ai,
                self.por_ords.items[k],
                no_parent,
                self.por_keys.items[k],
            );
            if (!ok) return .failed_parent;
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @intCast(self.acts.items.len),
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
            .por_ample = true,
        });
        return .committed;
    }

    fn process_parent_por(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        full_level_end: u32,
        cur: []const ValueId,
        deadlock: bool,
    ) value.Error!bool {
        assert(cur.len == self.n);
        assert(ck.por_plan.active());
        for (ck.por_plan.ample_order) |comp_idx| {
            switch (try self.try_worker_por_component(ck, sid, full_level_end, cur, comp_idx)) {
                .empty_or_c3_fail => {},
                .committed => return true,
                .failed_parent => return false,
            }
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        for (self.env.actions.items, 0..) |_, ai| {
            self.expand_one_action(@intCast(ai), cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
        }
        if (self.acts.items.len == 0 and deadlock) return false;
        const succ_start: u32 = @intCast(self.succs.items.len);
        const n = self.n;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            if (!try self.process_succ(ck, null, sid, cur, t, ai, self.por_ords.items[k])) {
                return false;
            }
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @intCast(self.acts.items.len),
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
            .por_ample = false,
        });
        return true;
    }

    fn process_parent(
        self: *GeneralWorker,
        ck: *const Checker,
        lset: ?*AtomicLevelSet,
        sid: u32,
        full_level_end: u32,
        deadlock: bool,
    ) value.Error!bool {
        assert(sid < ck.count());
        assert(self.initialized);
        defer {
            self.perm_memo.clear();
            self.reset_temp_stage();
            self.env.reset_scratch();
        }
        const cur = ck.row(sid);
        if (ck.por_plan.active()) {
            return self.process_parent_por(ck, sid, full_level_end, cur, deadlock);
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        self.expand_actions(cur) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (self.acts.items.len == 0 and deadlock) return false;
        const succ_start: u32 = @intCast(self.succs.items.len);
        const n = self.n;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const ok = try self.process_succ(ck, lset, sid, cur, t, ai, @intCast(k));
            if (!ok) return false;
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @intCast(self.acts.items.len),
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
        });
        return true;
    }

    fn process_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        lset: ?*AtomicLevelSet,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
    ) value.Error!bool {
        assert(s.len == self.n and t.len == self.n);
        assert(sid < ck.count());
        const env = self.env;
        var in_model = true;
        if (env.constraints.items.len > 0) {
            in_model = self.all_hold_compiled(
                env.constraints.items,
                env.compiled.constraints,
                t,
                null,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
        if (in_model and env.action_constraints.items.len > 0) {
            in_model = self.all_hold_compiled(
                env.action_constraints.items,
                env.compiled.action_constraints,
                s,
                t,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
        var old_id: u32 = no_parent;
        var key: Checker.StateKey = .{ .fp = .zero };
        if (in_model) {
            key = self.fingerprint_succ(ck, sid, s, t, ai) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            const hit = self.probe_frozen(ck, t, key) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            old_id = hit orelse no_parent;
        }
        if (in_model and old_id == no_parent) {
            if (lset) |ls| {
                if (ls.active) {
                    return self.process_succ_level_set(ck, ls, sid, s, t, ai, ordinal, key);
                }
            }
        }
        const unseen = !in_model or old_id == no_parent;
        if (!try self.check_succ_preds(s, t, ai, unseen)) return false;
        if (!in_model) return true;
        if (!ck.record and old_id != no_parent) return true;
        return self.stage_pending_succ(ck, t, ai, ordinal, old_id, key);
    }

    fn process_succ_level_set(
        self: *GeneralWorker,
        ck: *const Checker,
        ls: *AtomicLevelSet,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(ls.active and s.len == self.n and t.len == self.n);
        assert(!ck.has_symmetry() and self.env.view == null);
        const lh = ls.lookup(key.fp, sid);
        if (lh.hit) {
            if (!try self.check_succ_preds(s, t, ai, false)) return false;
            if (!lh.need_stage) {
                if (!ck.record) return true;
                try self.succs.append(self.gpa, .{
                    .ordinal = ordinal,
                    .ai = ai,
                    .old_id = no_parent,
                    .fp = key.fp,
                    .acc = key.acc,
                    .best_perm = key.best_perm,
                    .row_start = invalid,
                    .view_val = none,
                    .canon_start = 0,
                });
                return true;
            }
            return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, key);
        }
        if (!try self.check_succ_preds(s, t, ai, true)) return false;
        if (!ls.insert_ok(key.fp, sid)) {
            if (!ck.record) return true;
            try self.succs.append(self.gpa, .{
                .ordinal = ordinal,
                .ai = ai,
                .old_id = no_parent,
                .fp = key.fp,
                .acc = key.acc,
                .best_perm = key.best_perm,
                .row_start = invalid,
                .view_val = none,
                .canon_start = 0,
            });
            return true;
        }
        return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, key);
    }

    fn check_succ_preds(
        self: *GeneralWorker,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        unseen: bool,
    ) value.Error!bool {
        assert(s.len == self.n and t.len == self.n);
        const env = self.env;
        if (unseen) {
            const pins_act: ?general_ir.CompiledAction = if (ai >= 0 and
                @as(usize, @intCast(ai)) < env.compiled.actions.len)
                env.compiled.actions[@intCast(ai)]
            else
                null;
            const bad = self.any_false_compiled(
                env.invariants.items,
                env.compiled.invariants,
                t,
                null,
                pins_act,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (bad) return false;
        }
        if (env.implied_actions.items.len == 0) return true;
        const bad_act = self.any_false_compiled(
            env.implied_actions.items,
            env.compiled.implied_actions,
            s,
            t,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        return !bad_act;
    }

    fn stage_pending_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        old_id: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(t.len == self.n);
        assert(old_id == no_parent or ck.record);
        const need_row = old_id == no_parent or (ck.record and ck.has_symmetry());
        const row_start: u32 = if (need_row)
            self.stage_row(t) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            }
        else
            0;
        var view_val: ValueId = none;
        var canon_start: u32 = 0;
        if (old_id == no_parent and ck.exact_keys_active()) {
            if (self.env.view != null) {
                view_val = self.stage_value(key.view_val) catch |err| {
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                };
            } else if (ck.has_symmetry()) {
                canon_start = self.stage_row(key.canon_row) catch |err| {
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                };
            }
        }
        try self.succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = old_id,
            .fp = key.fp,
            .acc = key.acc,
            .best_perm = key.best_perm,
            .row_start = row_start,
            .view_val = view_val,
            .canon_start = canon_start,
        });
        return true;
    }
};

const WorkerThread = if (builtin.os.tag == .freestanding) void else std.Thread;

const PoolTask = enum(u8) { expand, dedup_disk };

fn encode_store_err(err: disk_store.StoreError) u8 {
    assert(err != error.OutOfMemory);
    const code: u8 = switch (err) {
        error.CorruptChunk => 1,
        error.BadMagic => 2,
        error.TruncatedStream => 3,
        error.CorruptData => 4,
        error.SignatureMismatch => 5,
        error.Unsupported => 6,
        error.IoError => 7,
        error.OutOfMemory => unreachable,
    };
    assert(code >= 1 and code <= 7);
    return code;
}

fn decode_store_err(code: u8) disk_store.StoreError {
    assert(code >= 1 and code <= 7);
    return switch (code) {
        1 => error.CorruptChunk,
        2 => error.BadMagic,
        3 => error.TruncatedStream,
        4 => error.CorruptData,
        5 => error.SignatureMismatch,
        6 => error.Unsupported,
        else => error.IoError,
    };
}

const GeneralWorkerPool = struct {
    gpa: std.mem.Allocator,
    workers: []GeneralWorker,
    threads: [max_general_workers - 1]WorkerThread = undefined,
    thread_count: u32 = 0,
    thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
    start: SpinBarrier,
    done: SpinBarrier,
    stopping: bool = false,
    task: PoolTask = .expand,
    checker: *const Checker = undefined,
    level_start: u32 = 0,
    level_end: u32 = 0,
    full_level_end: u32 = 0,
    chunk_size: u32 = 32,
    num_chunks: u32 = 0,
    deadlock: bool = false,
    chunks: std.ArrayList(ChunkMeta) = .empty,
    level_set: AtomicLevelSet = .{},
    next_chunk: std.atomic.Value(u32) = .init(0),
    min_fail_parent: std.atomic.Value(u32) = .init(no_parent),
    need_serial_flag: std.atomic.Value(bool) = .init(false),
    oom_flag: std.atomic.Value(bool) = .init(false),
    dedup_store: ?*const disk_store.DiskFpStore = null,
    dedup_queries: []const disk_store.BatchQuery = &.{},
    dedup_starts: [disk_store.fp_num_partitions + 1]usize = @splat(0),
    dedup_hits: []bool = &.{},
    next_part: std.atomic.Value(u32) = .init(0),
    dedup_err: std.atomic.Value(u8) = .init(0),

    fn create(
        gpa: std.mem.Allocator,
        ck: *const Checker,
        count: u32,
    ) BfsError!*GeneralWorkerPool {
        assert(count >= 1 and count <= max_general_workers);
        assert(ck.env.frozen);
        const pool = try gpa.create(GeneralWorkerPool);
        errdefer gpa.destroy(pool);
        const workers = try gpa.alloc(GeneralWorker, count);
        errdefer gpa.free(workers);
        for (workers) |*w| w.initialized = false;
        pool.* = .{
            .gpa = gpa,
            .workers = workers,
            .start = SpinBarrier.init(count, ck.env.ctx.io),
            .done = SpinBarrier.init(count, ck.env.ctx.io),
        };
        errdefer pool.deinit();
        for (pool.workers) |*w| try w.init_in_place(gpa, ck);
        try pool.start_threads();
        return pool;
    }

    fn deinit(self: *GeneralWorkerPool) void {
        assert(self.workers.len >= 1 and self.workers.len <= max_general_workers);
        self.stop_threads();
        for (self.workers) |*w| w.deinit();
        const gpa = self.gpa;
        self.level_set.deinit(gpa);
        self.chunks.deinit(gpa);
        gpa.free(self.workers);
        gpa.destroy(self);
    }

    fn start_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.thread_count == 0);
        assert(self.workers.len >= 1);
        if (comptime builtin.os.tag == .freestanding) return;
        if (self.workers.len == 1) return;
        self.stopping = false;
        self.thread_gate.store(.pending, .monotonic);
        errdefer {
            self.thread_gate.store(.cancelled, .release);
            for (self.threads[0..self.thread_count]) |t| t.join();
            self.thread_count = 0;
        }
        while (self.thread_count + 1 < self.workers.len) : (self.thread_count += 1) {
            const id: u32 = self.thread_count + 1;
            self.threads[self.thread_count] = std.Thread.spawn(
                .{},
                thread_main,
                .{ self, id },
            ) catch return error.OutOfMemory;
        }
        self.thread_gate.store(.running, .release);
    }

    fn stop_threads(self: *GeneralWorkerPool) void {
        if (comptime builtin.os.tag == .freestanding) return;
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.workers.len);
        assert(!self.stopping);
        self.stopping = true;
        self.start.wait();
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
    }

    fn dispatch(self: *GeneralWorkerPool, task: PoolTask) void {
        assert(self.workers.len >= 1);
        assert(!self.stopping);
        self.task = task;
        if (self.workers.len > 1) {
            self.start.wait();
            self.run_task(0);
            self.done.wait();
        } else {
            self.run_task(0);
        }
    }

    fn thread_main(self: *GeneralWorkerPool, id: u32) void {
        if (comptime builtin.os.tag == .freestanding) return;
        assert(id > 0 and id < self.workers.len);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        while (true) {
            self.start.wait();
            if (self.stopping) return;
            self.run_task(id);
            self.done.wait();
        }
    }

    fn run_task(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.workers.len <= max_general_workers);
        switch (self.task) {
            .expand => self.run_worker(id),
            .dedup_disk => self.run_dedup_worker(id),
        }
    }

    fn run_dedup_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const store = self.dedup_store.?;
        const w = &self.workers[id];
        if (w.dedup_scratch == null) {
            w.dedup_scratch = disk_store.LookupScratch.init(w.gpa) catch {
                self.oom_flag.store(true, .release);
                return;
            };
        }
        while (true) {
            if (self.oom_flag.load(.acquire) or self.dedup_err.load(.acquire) != 0) break;
            const pid = self.next_part.fetchAdd(1, .monotonic);
            if (pid >= disk_store.fp_num_partitions) break;
            const s = self.dedup_starts[pid];
            const e = self.dedup_starts[pid + 1];
            if (s == e) continue;
            store.lookup_partition_queries(
                w.gpa,
                @intCast(pid),
                self.dedup_queries[s..e],
                self.dedup_hits,
                &w.dedup_scratch.?,
            ) catch |err| {
                if (err == error.OutOfMemory) {
                    self.oom_flag.store(true, .release);
                } else {
                    _ = self.dedup_err.cmpxchgStrong(0, encode_store_err(err), .acq_rel, .acquire);
                }
                return;
            };
        }
    }

    fn run_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.chunk_size > 0);
        const w = &self.workers[id];
        const ck = self.checker;
        while (true) {
            if (self.oom_flag.load(.acquire) or self.need_serial_flag.load(.acquire)) break;
            const cid = self.next_chunk.fetchAdd(1, .monotonic);
            if (cid >= self.num_chunks) break;
            const p_start = self.level_start + cid * self.chunk_size;
            const p_end = @min(self.level_end, p_start + self.chunk_size);
            if (p_start >= self.min_fail_parent.load(.acquire)) break;
            const parent_start: u32 = @intCast(w.parents.items.len);
            var sid = p_start;
            while (sid < p_end) : (sid += 1) {
                if (sid >= self.min_fail_parent.load(.acquire)) break;
                const ok = w.process_parent(
                    ck,
                    &self.level_set,
                    sid,
                    self.full_level_end,
                    self.deadlock,
                ) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
                if (w.env.pool.need_serial) {
                    self.need_serial_flag.store(true, .release);
                    return;
                }
                if (!ok) {
                    _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
                    break;
                }
            }
            const p_count: u32 = @as(u32, @intCast(w.parents.items.len)) - parent_start;
            self.chunks.items[cid] = .{
                .worker_id = @intCast(id),
                .parent_start = parent_start,
                .parent_count = p_count,
            };
        }
    }
};

const Checker = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    n: u32,
    states: std.ArrayList(ValueId),
    parent: std.ArrayList(u32),
    level: std.ArrayList(u32),
    act: std.ArrayList(i32),
    step: std.ArrayList(u32),
    step_act: std.ArrayList(u16) = .empty,
    frontier: ?Frontier,
    inits: std.ArrayList(u32),
    fps: FpSet128,
    state_accs: std.ArrayList(value.Fp128) = .empty,
    view_keys: std.ArrayList(ValueId) = .empty,
    canon_keys: std.ArrayList(ValueId) = .empty,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    head: u32,
    outdeg: std.ArrayList(u32),
    outdeg_count: u32,
    outdeg_sum: u64,
    expand_row: std.ArrayList(ValueId),
    record: bool,
    edge_from: std.ArrayList(u32),
    edge_to: std.ArrayList(u32),
    edge_act: std.ArrayList(i32),
    edge_raw_rows: std.ArrayList(ValueId) = .empty,
    perms: std.ArrayList(PermMap),
    flat_perms: std.ArrayList(FlatPerm) = .empty,
    state_perm: std.ArrayList(u32) = .empty,
    direct_sym: DirectSym = .{},
    rows: std.ArrayList(ValueId),
    acts: std.ArrayList(u32),
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    possible_hits: std.ArrayList(u64) = .empty,
    hooks: ?TemporalHooks = null,
    next_live_check: u64 = 16384,
    next_live_gen: u64 = 262144,
    vm: general_ir.VmExec = .{},
    worker_pool: ?*GeneralWorkerPool = null,
    parallel_disabled: bool = false,
    parallel_min_frontier: u32 = parallel_frontier_min_default,
    por_plan: por.PorPlan = .empty,
    por_ample_commits: u64 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(StateKey) = .empty,
    disk_writer: ?disk_store.DiskLevelWriter = null,
    disk_reader: ?disk_store.DiskLevelReader = null,
    disk_batch_first: u32 = 0,
    disk_batch_end: u32 = 0,
    disk_written_lvl: u32 = 0,
    disk_reading_lvl: u32 = 0,
    last_ckpt_ms: i64 = 0,
    total_distinct: u32 = 0,
    disk_fp: ?disk_store.DiskFpStore = null,
    fp_budget: ?disk_store.FpBudget = null,
    fp_spill_limit: u32 = 0,
    disk_fp_dir: ?[]const u8 = null,
    trace_log: ?disk_store.DiskTraceLog = null,
    dedup_queries: std.ArrayList(disk_store.BatchQuery) = .empty,
    dedup_refs: std.ArrayList(DedupRef) = .empty,
    dedup_hits: std.ArrayList(bool) = .empty,
    spill_buf: std.ArrayList(value.Fp128) = .empty,

    const DedupRef = struct { worker_id: u16, succ_idx: u32 };
    const ckpt_flag_frontier: u8 = 0x01;
    const ckpt_flag_disk_fp: u8 = 0x02;
    const ckpt_flag_trace_log: u8 = 0x04;

    const disk_batch_max: u32 = 512;
    const disk_parallel_batch_max: u32 = 4096;
    const disk_parallel_batch_tight: u32 = 2048;
    const disk_batch_arena_cap: usize = 65536;

    const InitFpCfg = struct {
        budget: ?disk_store.FpBudget = null,
        spill_limit: u32 = 0,
        init_cap: u64 = 1 << 12,
        fp_dir: ?[]const u8 = null,
        trace_log: ?disk_store.DiskTraceLog = null,
    };

    fn init_fp_cfg(
        gpa: std.mem.Allocator,
        env: *const ModelEnv,
        opts: types.CheckOptions,
        retain_rows: bool,
        save_ids: bool,
    ) BfsError!InitFpCfg {
        assert(env.frozen);
        const want = !disk_store.is_wasm and opts.store_dir != null and !retain_rows and
            !save_ids and env.ctx.io != null and
            (opts.fp_mem_mib > 0 or opts.fp_spill_threshold > 0);
        if (!want) return .{};
        const budget = disk_store.compute_fp_budget(opts.fp_mem_mib, opts.fp_spill_threshold);
        const init_cap = @max(@as(u64, 64), @min(@as(u64, 1 << 12), budget.hot_cap));
        const tl = disk_store.DiskTraceLog.init(
            gpa,
            env.ctx.io,
            opts.store_dir.?,
            "trace.tgrd",
        ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else unreachable;
        assert(budget.hot_limit > 0);
        return .{
            .budget = budget,
            .spill_limit = budget.hot_limit,
            .init_cap = init_cap,
            .fp_dir = opts.store_dir,
            .trace_log = tl,
        };
    }

    fn init(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
        record: bool,
        keep_rows: bool,
        hooks: ?TemporalHooks,
    ) BfsError!Checker {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        var possible_hits: std.ArrayList(u64) = .empty;
        errdefer possible_hits.deinit(gpa);
        if (env.possible.items.len > 0) {
            try possible_hits.resize(gpa, env.possible.items.len);
            @memset(possible_hits.items, 0);
        }
        var por_plan: por.PorPlan = .empty;
        if (opts.por) por_plan = try por.PorPlan.build(gpa, env, opts);
        errdefer por_plan.deinit(gpa);
        const exact = record or opts.exact_keys;
        const save_ids = exact or hooks != null or por_plan.active();
        const retain_rows = keep_rows or exact or hooks != null or needs_retained_trace(env);
        var fp_cfg = try init_fp_cfg(gpa, env, opts, retain_rows, save_ids);
        errdefer if (fp_cfg.trace_log) |*tl| tl.deinit(gpa);
        return .{
            .gpa = gpa,
            .env = env,
            .opts = opts,
            .n = env.var_count(),
            .states = .empty,
            .parent = .empty,
            .level = .empty,
            .act = .empty,
            .step = .empty,
            .frontier = if (retain_rows) null else .{},
            .inits = .empty,
            .fps = try FpSet128.init_mode(gpa, fp_cfg.init_cap, save_ids),
            .generated = 0,
            .init_generated = 0,
            .init_distinct = 0,
            .depth = 0,
            .head = 0,
            .outdeg = .empty,
            .outdeg_count = 0,
            .outdeg_sum = 0,
            .expand_row = .empty,
            .record = record,
            .edge_from = .empty,
            .edge_to = .empty,
            .edge_act = .empty,
            .perms = .empty,
            .rows = .empty,
            .acts = .empty,
            .possible_hits = possible_hits,
            .hooks = hooks,
            .por_plan = por_plan,
            .fp_budget = fp_cfg.budget,
            .fp_spill_limit = fp_cfg.spill_limit,
            .disk_fp_dir = fp_cfg.fp_dir,
            .trace_log = fp_cfg.trace_log,
        };
    }

    fn deinit(self: *Checker) void {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        const gpa = self.gpa;
        if (self.disk_writer) |*dw| {
            dw.deinit(gpa);
            self.disk_writer = null;
            if (self.opts.store_dir) |d| {
                disk_store.delete_level_file(gpa, self.env.ctx.io, d, self.disk_written_lvl);
            }
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(gpa);
            self.disk_reader = null;
            if (self.opts.store_dir) |d| {
                disk_store.delete_level_file(gpa, self.env.ctx.io, d, self.disk_reading_lvl);
            }
        }
        if (self.disk_fp) |*dfp| {
            dfp.deinit(gpa);
            self.disk_fp = null;
        }
        if (self.trace_log) |*tl| {
            tl.deinit(gpa);
            self.trace_log = null;
        }
        if (self.worker_pool) |pool| pool.deinit();
        if (self.frontier) |*front| front.deinit(self.env, gpa);
        self.por_plan.deinit(gpa);
        self.vm.deinit(gpa);
        inline for (.{
            &self.states,        &self.parent,         &self.level,       &self.act,
            &self.inits,         &self.outdeg,         &self.edge_from,   &self.edge_to,
            &self.edge_act,      &self.edge_raw_rows,  &self.expand_row,  &self.perm_memo,
            &self.perm_work,     &self.perm_keys,      &self.perm_values, &self.perm_order,
            &self.perm_best,     &self.perm_candidate, &self.step,        &self.step_act,
            &self.possible_hits, &self.state_perm,     &self.state_accs,  &self.view_keys,
            &self.canon_keys,    &self.por_ords,       &self.por_keys,    &self.dedup_queries,
            &self.dedup_refs,    &self.dedup_hits,     &self.spill_buf,
        }) |list| list.deinit(gpa);
        self.direct_sym.deinit(gpa);
        self.rows.deinit(self.env.gpa);
        self.acts.deinit(self.env.gpa);
        for (self.perms.items) |*m| m.deinit(gpa);
        self.perms.deinit(gpa);
        self.flat_perms.deinit(gpa);
        self.fps.deinit(gpa);
    }

    fn metadata_valid(self: *const Checker) bool {
        assert(self.total_distinct <= disk_seen_id);
        assert(self.level.items.len == self.act.items.len);
        if (self.trace_log) |*tl| {
            return self.frontier != null and self.parent.items.len == 0 and
                self.step.items.len == 0 and tl.total_count == self.total_distinct;
        }
        if (self.parent.items.len != self.total_distinct) return false;
        if (self.frontier != null) {
            if (self.por_plan.active() and self.step_act.items.len != self.step.items.len) {
                return false;
            }
            return self.step.items.len + self.init_distinct == self.parent.items.len;
        }
        return self.level.items.len == self.parent.items.len and
            self.states.items.len == self.parent.items.len * self.n;
    }

    fn count(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(self.init_distinct <= self.total_distinct);
        return self.total_distinct;
    }

    fn has_spilled_fps(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        const dfp = self.disk_fp orelse return false;
        return dfp.on_disk_count > 0;
    }

    fn spill_hot_fps(self: *Checker) disk_store.StoreError!void {
        assert(self.fp_spill_limit > 0 and self.fp_budget != null);
        assert(self.disk_fp_dir != null);
        if (self.fps.size == 0) return;
        if (self.disk_fp == null) {
            self.disk_fp = try disk_store.DiskFpStore.init(
                self.gpa,
                self.env.ctx.io,
                self.disk_fp_dir.?,
                self.fp_budget.?,
            );
        }
        self.spill_buf.clearRetainingCapacity();
        try self.fps.collect_all(self.gpa, &self.spill_buf);
        try self.disk_fp.?.spill_unsorted(self.gpa, self.spill_buf.items);
        self.spill_buf.clearRetainingCapacity();
        self.fps.clear();
        assert(self.fps.size == 0);
    }

    fn put_fp(
        self: *Checker,
        fp: value.Fp128,
        id: u32,
        check_disk: bool,
    ) disk_store.StoreError!?u32 {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        assert(id < disk_seen_id);
        if (self.disk_fp == null) {
            const hit = try self.fps.put(self.gpa, fp, id);
            if (hit != null) return hit;
            if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
                try self.spill_hot_fps();
            }
            return null;
        }
        if (self.fps.get(fp)) |eid| return eid;
        if (check_disk and try self.disk_fp.?.contains(self.gpa, fp)) return 0;
        const dup = try self.fps.put(self.gpa, fp, id);
        assert(dup == null);
        if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
            try self.spill_hot_fps();
        }
        return null;
    }

    fn append_trace_rec(
        self: *Checker,
        parent: u32,
        ordinal: u32,
        act: i32,
    ) disk_store.StoreError!void {
        assert(self.total_distinct < disk_seen_id);
        if (self.trace_log) |*tl| {
            const sa: u16 = if (self.por_plan.active() and parent != no_parent)
                @intCast(act)
            else
                0;
            try tl.append(self.gpa, .{ .parent = parent, .ordinal = ordinal, .step_act = sa });
            self.total_distinct += 1;
            assert(tl.total_count == self.total_distinct);
            return;
        }
        self.parent.appendAssumeCapacity(parent);
        if (self.frontier != null and parent != no_parent) {
            self.step.appendAssumeCapacity(ordinal);
            if (self.por_plan.active()) self.step_act.appendAssumeCapacity(@intCast(act));
        }
        self.total_distinct += 1;
        assert(self.parent.items.len == self.total_distinct);
    }

    fn get_trace_rec(self: *const Checker, sid: u32) disk_store.StoreError!disk_store.TraceRec {
        assert(sid < self.count());
        assert(self.metadata_valid());
        if (self.trace_log) |*tl| return tl.get(sid);
        if (self.frontier != null and sid >= self.init_distinct) {
            const slot: usize = @intCast(sid - self.init_distinct);
            return .{
                .parent = self.parent.items[sid],
                .ordinal = self.step.items[slot],
                .step_act = if (self.por_plan.active()) self.step_act.items[slot] else 0,
            };
        }
        return .{ .parent = self.parent.items[sid], .ordinal = 0, .step_act = 0 };
    }

    fn row(self: *const Checker, id: u32) []const ValueId {
        assert(id < self.count());
        var values = self.states.items;
        var index = id;
        if (self.frontier) |*front| {
            assert(id < front.end and id >= front.first);
            if (front.level > 1) {
                values = front.curr_rows.items;
                index -= if (self.disk_reader != null) self.disk_batch_first else front.first;
            }
        }
        const start = @as(usize, index) * self.n;
        assert(start + self.n <= values.len);
        return values[start .. start + self.n];
    }

    fn sync_stats(self: *Checker, lvl: u32) void {
        assert(self.metadata_valid());
        const total = self.count();
        assert(self.head <= total);
        const st = &self.env.ctx.stats;
        st.level = lvl;
        st.distinct = total;
        st.generated = @intCast(self.generated);
        st.queue = total - self.head;
        st.diameter = self.depth;
    }

    // ---------------------------------------------------------------- symmetry

    fn perm_key(gpa: std.mem.Allocator, m: *const PermMap) error{OutOfMemory}![]u8 {
        assert(m.count() > 0);
        assert(m.count() < invalid);
        var pairs: std.ArrayList(u64) = .empty;
        defer pairs.deinit(gpa);
        try pairs.ensureTotalCapacity(gpa, m.count());
        var it = m.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const v = e.value_ptr.*;
            assert(k != v);
            pairs.appendAssumeCapacity((@as(u64, k) << 32) | v);
        }
        assert(pairs.items.len == m.count());
        std.mem.sort(u64, pairs.items, {}, std.sort.asc(u64));
        const bytes = try gpa.alloc(u8, pairs.items.len * 8);
        for (pairs.items, 0..) |pair, i| {
            std.mem.writeInt(u64, bytes[i * 8 ..][0..8], pair, .little);
        }
        return bytes;
    }

    fn compose_perm(
        gpa: std.mem.Allocator,
        p: *const PermMap,
        g: *const PermMap,
    ) error{OutOfMemory}!PermMap {
        assert(p.count() > 0);
        assert(g.count() > 0);
        var out: PermMap = .empty;
        errdefer out.deinit(gpa);
        var it_p = p.iterator();
        while (it_p.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            const t = g.get(b) orelse b;
            if (a != t) try out.put(gpa, a, t);
        }
        var it_g = g.iterator();
        while (it_g.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            if (!p.contains(a) and a != b) try out.put(gpa, a, b);
        }
        return out;
    }

    fn load_perm(gpa: std.mem.Allocator, env: *ModelEnv, f: ValueId) value.Error!PermMap {
        assert(f != none);
        if (!env.pool.is_fcn_like(f)) return env.pool.fail_value(
            "A symmetry permutation is not a function: ",
            f,
            "",
        );
        var m: PermMap = .empty;
        errdefer m.deinit(gpa);
        var j: u32 = 0;
        while (j < env.pool.fcn_len(f)) : (j += 1) {
            const from = try env.pool.fcn_dom_at(f, j);
            const to = env.pool.fcn_val_at(f, j);
            if (env.pool.tag(from) != .model_v or env.pool.tag(to) != .model_v) continue;
            const a = env.pool.str_of(from);
            const b = env.pool.str_of(to);
            if (a != b) try m.put(gpa, a, b);
        }
        assert(m.count() <= env.pool.fcn_len(f));
        return m;
    }

    fn add_unique_perm(
        self: *Checker,
        seen: *std.StringHashMapUnmanaged(void),
        m0: PermMap,
    ) error{OutOfMemory}!void {
        var m = m0;
        assert(self.perms.items.len <= sym_group_max);
        if (m.count() == 0 or self.perms.items.len >= sym_group_max) {
            m.deinit(self.gpa);
            return;
        }
        assert(m.count() > 0);
        errdefer m.deinit(self.gpa);
        const key = try perm_key(self.gpa, &m);
        errdefer self.gpa.free(key);
        const gop = try seen.getOrPut(self.gpa, key);
        if (gop.found_existing) {
            self.gpa.free(key);
            m.deinit(self.gpa);
            return;
        }
        errdefer {
            const removed = seen.remove(key);
            assert(removed);
        }
        try self.perms.append(self.gpa, m);
    }

    fn has_symmetry(self: *const Checker) bool {
        assert(self.perms.items.len <= sym_group_max);
        assert(self.direct_sym.block_count <= max_sym_blocks);
        return self.perms.items.len > 0 or self.direct_sym.active();
    }

    const SymSetNode = struct {
        node: ast.NodeId,
        env: u32,
    };

    fn push_sym_nodes_rev(
        stack: *[32]SymSetNode,
        sp: *usize,
        nodes: []const ast.NodeId,
        env_id: u32,
    ) bool {
        assert(sp.* <= stack.len);
        assert(nodes.len <= std.math.maxInt(u32));
        if (sp.* + nodes.len > stack.len) return false;
        var idx = nodes.len;
        while (idx > 0) {
            idx -= 1;
            stack[sp.*] = .{ .node = nodes[idx], .env = env_id };
            sp.* += 1;
        }
        return true;
    }

    fn extract_direct_perm_sets(
        env: *ModelEnv,
        root: Pred,
        out: *[max_sym_blocks]SymSetNode,
    ) value.Error!?usize {
        assert(root.node != invalid);
        assert(root.env < env.cells.items.len);
        var stack: [32]SymSetNode = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root.node, .env = root.env };
        var count_sets: usize = 0;
        var hops: u32 = 0;
        while (sp > 0 and hops < 64) : (hops += 1) {
            sp -= 1;
            const cur = stack[sp];
            const e = env.node(cur.node);
            if (e == .label) {
                if (!push_sym_nodes_rev(&stack, &sp, &.{e.label.body}, cur.env)) return null;
                continue;
            }
            if (e == .op and e.op.kind == .cup) {
                if (!push_sym_nodes_rev(&stack, &sp, env.node_ids(e.op.args), cur.env)) return null;
                continue;
            }
            if (e == .op and e.op.kind == .big_union) {
                const inner = env.node(env.node_ids(e.op.args)[0]);
                if (inner != .op or inner.op.kind != .set_enum) return null;
                if (!push_sym_nodes_rev(&stack, &sp, env.node_ids(inner.op.args), cur.env)) {
                    return null;
                }
                continue;
            }
            if (e == .apply) {
                const args = env.node_ids(e.apply.args);
                const res = env.resolve_ref(
                    e.apply.op_name,
                    e.apply.module_alias,
                    cur.env,
                    args,
                ) catch return null;
                if (res.kind == .builtin and stdlib.table[res.builtin].info.id == .permutations) {
                    if (args.len != 1 or count_sets >= out.len) return null;
                    out[count_sets] = .{ .node = args[0], .env = cur.env };
                    count_sets += 1;
                    continue;
                }
            }
            if (e == .ident or e == .apply) {
                const maybe = env.expand_goal(cur.node, cur.env) catch return null;
                const exp = maybe orelse return null;
                if (!push_sym_nodes_rev(&stack, &sp, &.{exp.node}, exp.env)) return null;
                continue;
            }
            return null;
        }
        return if (sp == 0 and count_sets > 0) count_sets else null;
    }

    fn try_load_direct_sym_ast(self: *Checker, p: Pred) value.Error!bool {
        assert(p.node != invalid);
        assert(!self.direct_sym.active());
        const env = self.env;
        var set_nodes: [max_sym_blocks]SymSetNode = undefined;
        const n_sets = (try extract_direct_perm_sets(env, p, &set_nodes)) orelse return false;
        var total_order: u64 = 1;
        var total_elems: usize = 0;
        var seen_strs: std.AutoHashMapUnmanaged(intern.StrId, void) = .empty;
        defer seen_strs.deinit(self.gpa);
        errdefer self.direct_sym.reset();
        var block_buf: [max_sym_elems]intern.StrId = undefined;
        for (set_nodes[0..n_sets]) |sn| {
            const pred: Pred = .{ .name = p.name, .node = sn.node, .env = sn.env };
            const sv = env.eval_value(pred, null, null) catch return false;
            if (!env.pool.is_set(sv)) return false;
            const c = env.pool.elems(sv) catch return false;
            const cnt = env.pool.elem_count(c);
            if (cnt <= 1) continue;
            if (cnt > max_sym_elems or total_elems + cnt > max_sym_elems) return false;
            const first_v = env.pool.elem_at(c, 0);
            for (0..cnt) |k| {
                const elem = env.pool.elem_at(c, @intCast(k));
                if (env.pool.tag(elem) != .model_v) return false;
                if (k > 0) _ = env.pool.value_cmp(first_v, elem) catch return false;
                const sid = env.pool.str_of(elem);
                const gop = try seen_strs.getOrPut(self.gpa, sid);
                if (gop.found_existing) return false;
                block_buf[k] = sid;
            }
            std.mem.sort(intern.StrId, block_buf[0..cnt], {}, std.sort.asc(intern.StrId));
            try self.direct_sym.add_block(self.gpa, block_buf[0..cnt]);
            total_elems += cnt;
            total_order = total_order *| sat_factorial(cnt);
        }
        if (total_order <= direct_sym_threshold or !self.direct_sym.active()) {
            self.direct_sym.reset();
            return false;
        }
        return true;
    }

    fn try_init_direct_from_gens(self: *Checker) value.Error!bool {
        assert(self.perms.items.len > 0);
        assert(!self.direct_sym.active());
        var moved: [max_sym_elems]intern.StrId = undefined;
        var moved_map: std.AutoHashMapUnmanaged(intern.StrId, u8) = .empty;
        defer moved_map.deinit(self.gpa);
        var n_moved: usize = 0;
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            while (it.next()) |e| {
                for ([2]u32{ e.key_ptr.*, e.value_ptr.* }) |s| {
                    if (moved_map.contains(s)) continue;
                    if (n_moved >= max_sym_elems) return false;
                    moved[n_moved] = s;
                    try moved_map.put(self.gpa, s, @intCast(n_moved));
                    n_moved += 1;
                }
            }
        }
        if (n_moved < 2) return false;
        var parent_uf: [max_sym_elems]u8 = undefined;
        for (0..n_moved) |i| parent_uf[i] = @intCast(i);
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            while (it.next()) |e| {
                var a = moved_map.get(e.key_ptr.*).?;
                var b = moved_map.get(e.value_ptr.*).?;
                while (parent_uf[a] != a) a = parent_uf[a];
                while (parent_uf[b] != b) b = parent_uf[b];
                if (a != b) parent_uf[b] = a;
            }
        }
        return self.build_direct_from_orbits(moved[0..n_moved], &moved_map, &parent_uf);
    }

    fn build_direct_from_orbits(
        self: *Checker,
        moved: []const intern.StrId,
        moved_map: *const std.AutoHashMapUnmanaged(intern.StrId, u8),
        parent_uf: *const [max_sym_elems]u8,
    ) value.Error!bool {
        assert(moved.len >= 2 and moved.len <= max_sym_elems);
        assert(!self.direct_sym.active());
        var roots: [max_sym_blocks]u8 = undefined;
        var comp_of: [max_sym_elems]u8 = undefined;
        var comp_sz: [max_sym_blocks]u8 = .{0} ** max_sym_blocks;
        var n_comp: usize = 0;
        for (0..moved.len) |i| {
            var r: u8 = @intCast(i);
            while (parent_uf[r] != r) r = parent_uf[r];
            var found: ?u8 = null;
            for (0..n_comp) |c| if (roots[c] == r) {
                found = @intCast(c);
                break;
            };
            const ci = found orelse blk: {
                if (n_comp >= max_sym_blocks) return false;
                roots[n_comp] = r;
                n_comp += 1;
                break :blk @as(u8, @intCast(n_comp - 1));
            };
            comp_of[i] = ci;
            comp_sz[ci] += 1;
        }
        var comp_gens: [max_sym_blocks]u64 = .{0} ** max_sym_blocks;
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            const first_c = comp_of[moved_map.get(it.next().?.key_ptr.*).?];
            while (it.next()) |e| {
                if (comp_of[moved_map.get(e.key_ptr.*).?] != first_c) return false;
            }
            comp_gens[first_c] += 1;
        }
        var total_order: u64 = 1;
        for (0..n_comp) |c| {
            if (comp_sz[c] > 10) return false;
            const fac = sat_factorial(comp_sz[c]);
            if (comp_gens[c] != fac - 1) return false;
            total_order = total_order *| fac;
        }
        if (total_order <= direct_sym_threshold) return false;
        errdefer self.direct_sym.reset();
        var buf: [max_sym_elems]intern.StrId = undefined;
        for (0..n_comp) |c| {
            var k: usize = 0;
            for (moved, 0..) |s, i| if (comp_of[i] == c) {
                buf[k] = s;
                k += 1;
            };
            std.mem.sort(intern.StrId, buf[0..k], {}, std.sort.asc(intern.StrId));
            const mv0 = try self.env.pool.mk_model(buf[0]);
            for (buf[1..k]) |s| {
                _ = self.env.pool.value_cmp(mv0, try self.env.pool.mk_model(s)) catch {
                    self.direct_sym.reset();
                    return false;
                };
            }
            try self.direct_sym.add_block(self.gpa, buf[0..k]);
        }
        return true;
    }

    /// SYMMETRY: closes the generator permutations under composition into the symmetry group,
    /// or installs the direct-product stabilizer-chain fast path when `|G| > 120`.
    fn load_symmetry(self: *Checker) value.Error!void {
        assert(self.metadata_valid());
        const p = self.env.symmetry orelse return;
        const env = self.env;
        if (try self.try_load_direct_sym_ast(p)) {
            env.reset_scratch();
            return;
        }
        env.reset_scratch();
        const set = try env.eval_value(p, null, null);
        const c = try env.pool.elems(set);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |kp| self.gpa.free(kp.*);
            seen.deinit(self.gpa);
        }
        var k: u32 = 0;
        while (k < env.pool.elem_count(c)) : (k += 1) {
            const m = try load_perm(self.gpa, env, env.pool.elem_at(c, k));
            try self.add_unique_perm(&seen, m);
        }
        if (self.perms.items.len > 0 and try self.try_init_direct_from_gens()) {
            for (self.perms.items) |*m| m.deinit(self.gpa);
            self.perms.clearRetainingCapacity();
            env.reset_scratch();
            return;
        }
        const gen_count = self.perms.items.len;
        var i: usize = 0;
        while (i < self.perms.items.len and self.perms.items.len < sym_group_max) : (i += 1) {
            for (0..gen_count) |j| {
                const comp = try compose_perm(
                    self.gpa,
                    &self.perms.items[i],
                    &self.perms.items[j],
                );
                try self.add_unique_perm(&seen, comp);
                if (self.perms.items.len >= sym_group_max) break;
            }
        }
        assert(self.perms.items.len <= sym_group_max);
        try self.build_flat_perms();
    }

    fn build_flat_perms(self: *Checker) value.Error!void {
        assert(self.perms.items.len <= sym_group_max);
        assert(self.flat_perms.items.len == 0);
        if (self.perms.items.len == 0) return;
        for (self.perms.items) |*m| {
            if (m.count() > max_flat_sym) return;
        }
        try self.flat_perms.ensureTotalCapacity(self.gpa, self.perms.items.len);
        for (self.perms.items) |*m| {
            var fp: FlatPerm = .{};
            var it = m.iterator();
            while (it.next()) |e| {
                const fv = try self.env.pool.mk_model(e.key_ptr.*);
                const tv = try self.env.pool.mk_model(e.value_ptr.*);
                fp.from_id[fp.len] = fv;
                fp.to_id[fp.len] = tv;
                fp.len += 1;
            }
            self.flat_perms.appendAssumeCapacity(fp);
        }
    }

    /// Reuse symmetry images of shared subvalues across an expansion.
    fn permute(self: *Checker, root: ValueId, permutation: u32) value.Error!ValueId {
        assert(root != none);
        assert(permutation < self.perms.items.len);
        if (try self.permuted(root, permutation)) |id| return id;
        assert(self.perm_work.items.len == 0);
        try self.perm_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.perm_work, 0);
        while (self.perm_work.items.len > 0) {
            const top = self.perm_work.items.len - 1;
            const fr = self.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted(fr.id, permutation) != null) {
                    value.truncate_list(&self.perm_work, top);
                    continue;
                }
                const src = if (self.env.pool.is_fcn_like(fr.id))
                    fr.id
                else
                    try self.env.pool.elems(fr.id);
                self.perm_work.items[top].src = src;
                self.perm_work.items[top].expanded = true;
                if (try self.permute_push_children(src, permutation)) continue;
            }
            const cur = self.perm_work.items[top];
            const image = try self.permute_build(cur.src, permutation);
            const key = (@as(u64, permutation) << 32) | cur.id;
            try self.perm_memo.put(self.gpa, key, image);
            value.truncate_list(&self.perm_work, top);
        }
        return (try self.permuted(root, permutation)).?;
    }

    inline fn permuted(self: *Checker, id: ValueId, permutation: u32) value.Error!?ValueId {
        assert(id != none);
        assert(permutation < self.perms.items.len);
        const pool = &self.env.pool;
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => id,
            .tuple, .record, .fcn, .set_enum => if (e.n == 0)
                id
            else
                self.perm_memo.get((@as(u64, permutation) << 32) | id),
            .model_v => blk: {
                if (self.flat_perms.items.len > 0 and !value.ValuePool.is_scratch(id)) {
                    const fp = &self.flat_perms.items[permutation];
                    for (fp.from_id[0..fp.len], 0..) |fid, idx| {
                        if (fid == id) break :blk fp.to_id[idx];
                    }
                    break :blk id;
                }
                break :blk try self.permuted_model_slow(id, permutation);
            },
            else => self.perm_memo.get((@as(u64, permutation) << 32) | id),
        };
    }

    noinline fn permuted_model_slow(
        self: *Checker,
        id: ValueId,
        permutation: u32,
    ) value.Error!ValueId {
        assert(id != none);
        assert(permutation < self.perms.items.len);
        const pool = &self.env.pool;
        return if (self.perms.items[permutation].get(pool.str_of(id))) |to|
            try pool.mk_model(to)
        else
            id;
    }

    fn permute_push_children(
        self: *Checker,
        src: ValueId,
        permutation: u32,
    ) value.Error!bool {
        const pool = &self.env.pool;
        const entry = pool.get(src);
        assert(entry.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(entry);
        const first = if (entry.tag == .record) entry.n else 0;
        assert(first <= kids);
        const before = self.perm_work.items.len;
        for (pool.kids_slice(src)[first..kids]) |child| {
            const tag = pool.tag(child);
            switch (tag) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try self.permuted(child, permutation) == null) {
                try self.perm_work.append(self.gpa, .{ .id = child });
            }
        }
        return self.perm_work.items.len != before;
    }

    fn permute_build(self: *Checker, src: ValueId, permutation: u32) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        assert(permutation < self.perms.items.len);
        var unchanged = true;
        try self.perm_values.resize(self.gpa, e.n);
        const values = self.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        const src_vals = pool.kids_slice(src)[start .. start + e.n];
        for (values, src_vals) |*item, orig| {
            item.* = (try self.permuted(orig, permutation)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) return self.permute_build_fcn(src, permutation, unchanged);
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(values),
            .set_enum => if (e.b == 0 and try_sort_model_set(pool, values))
                pool.mk_set_sorted(.scratch, values)
            else
                pool.mk_set(values),
            .record => blk: {
                try self.perm_keys.resize(self.gpa, e.n);
                @memcpy(self.perm_keys.items, pool.kids_slice(src)[0..e.n]);
                break :blk pool.mk_record_sorted(.scratch, self.perm_keys.items, values);
            },
            else => unreachable,
        };
    }

    fn permute_build_fcn(
        self: *Checker,
        src: ValueId,
        permutation: u32,
        same_values: bool,
    ) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .fcn);
        assert(e.n == self.perm_values.items.len);
        try self.perm_keys.resize(self.gpa, e.n);
        var same_keys = true;
        const src_keys = pool.kids_slice(src)[0..e.n];
        for (self.perm_keys.items, src_keys) |*key, orig| {
            key.* = (try self.permuted(orig, permutation)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and same_values) return src;
        if (same_keys or try_sort_model_pairs(pool, self.perm_keys.items, self.perm_values.items)) {
            return pool.mk_fcn_sorted(.scratch, self.perm_keys.items, self.perm_values.items);
        }
        return pool.mk_fcn_pairs(self.perm_keys.items, self.perm_values.items);
    }

    fn weight(self: *const Checker, v: ValueId) u64 {
        assert(self.metadata_valid());
        assert(v != none);
        return sym_order_weight(&self.env.pool, v);
    }

    /// Lazy prefix-pruning check of one permutation `perm_idx` against `self.perm_best`.
    fn try_perm_lazy(self: *Checker, base: []const ValueId, perm_idx: u32) value.Error!bool {
        assert(base.len == self.n);
        assert(perm_idx < self.perms.items.len);
        const order = self.perm_order.items;
        const pool = &self.env.pool;
        for (order, 0..) |slot, k| {
            const v = try self.permute(base[slot], perm_idx);
            self.perm_candidate.items[slot] = v;
            const b = self.perm_best.items[slot];
            if (v == b and pool.get(v).deep) continue;
            const cmp = try pool.value_cmp(v, b);
            if (cmp == .gt) return false;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    self.perm_candidate.items[rem] = try self.permute(base[rem], perm_idx);
                }
                std.mem.swap(std.ArrayList(ValueId), &self.perm_best, &self.perm_candidate);
                return true;
            }
        }
        return false;
    }

    /// The smallest image of the state under explicit symmetry permutations, testing the
    /// parent's winning permutation first and pruning variables lazily in `perm_order`.
    fn canonical(
        self: *Checker,
        base: []const ValueId,
        seed_perm: u32,
        out_perm: *u32,
    ) value.Error![]const ValueId {
        assert(base.len == self.n);
        assert(self.perms.items.len > 0);
        try self.perm_best.resize(self.gpa, base.len);
        @memcpy(self.perm_best.items, base);
        try self.perm_candidate.resize(self.gpa, base.len);
        try self.perm_order.resize(self.gpa, base.len);
        for (self.perm_order.items, 0..) |*i, k| i.* = @intCast(k);
        self.canonical_order(base);
        var best_p: u32 = 0;
        if (seed_perm > 0 and seed_perm - 1 < self.perms.items.len) {
            if (try self.try_perm_lazy(base, seed_perm - 1)) best_p = seed_perm;
        }
        for (0..self.perms.items.len) |i| {
            if (i + 1 == seed_perm) continue;
            if (try self.try_perm_lazy(base, @intCast(i))) best_p = @intCast(i + 1);
        }
        out_perm.* = best_p;
        return self.perm_best.items;
    }

    fn canonical_order(self: *Checker, base: []const ValueId) void {
        const order = self.perm_order.items;
        assert(order.len == base.len);
        assert(self.metadata_valid());
        if (order.len <= 64) {
            var weights: [64]u64 = undefined;
            for (base, 0..) |v, idx| weights[idx] = self.weight(v);
            var i: usize = 1;
            while (i < order.len) : (i += 1) {
                const slot = order[i];
                const cost = weights[slot];
                var j = i;
                while (j > 0 and weights[order[j - 1]] > cost) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = slot;
            }
            return;
        }
        var i: usize = 1;
        while (i < order.len) : (i += 1) {
            const slot = order[i];
            const cost = self.weight(base[slot]);
            var j = i;
            while (j > 0 and self.weight(base[order[j - 1]]) > cost) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = slot;
        }
    }

    const StateKey = struct {
        fp: value.Fp128,
        acc: value.Fp128 = .zero,
        best_perm: u32 = 0,
        view_val: ValueId = none,
        canon_row: []const ValueId = &.{},
    };

    fn exact_keys_active(self: *const Checker) bool {
        assert(self.metadata_valid());
        const active = self.record or self.opts.exact_keys;
        assert(!active or self.frontier == null);
        return active;
    }

    fn can_delta_fp(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        const ckpt = self.opts.store_dir != null or self.opts.recover_dir != null or
            self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0;
        return !ckpt and self.env.view == null and !self.has_symmetry() and self.n <= 64;
    }

    fn state_acc(self: *const Checker, id: u32) value.Fp128 {
        assert(id < self.count());
        assert(self.can_delta_fp());
        if (self.frontier) |*front| {
            if (front.level > 1) {
                assert(id >= front.first and id < front.end);
                return front.curr_accs.items[id - front.first];
            }
        }
        return self.state_accs.items[id];
    }

    /// Full 128-bit fingerprint of a state: VIEW and SYMMETRY applied, then XOR of per-var terms.
    fn fingerprint_full(
        self: *Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!StateKey {
        assert(r.len == self.n);
        assert(r.len <= std.math.maxInt(u32));
        var best_perm: u32 = 0;
        const input = if (self.direct_sym.active())
            try self.direct_sym.canonicalize(self, r)
        else if (self.perms.items.len > 0)
            try self.canonical(r, seed_perm, &best_perm)
        else
            r;
        if (self.env.view) |v| {
            const vv = try self.eval_view(v, input);
            const term = var_term128(0, try fingerprint_value(&self.env.pool, vv));
            const fp = if (self.opts.force_zero_fp) value.Fp128.zero else mix128(term);
            return .{ .fp = fp, .best_perm = best_perm, .view_val = vv };
        }
        var acc: value.Fp128 = .zero;
        for (input, 0..) |x, i| {
            const term = var_term128(@intCast(i), try fingerprint_value(&self.env.pool, x));
            acc.lo ^= term.lo;
            acc.hi ^= term.hi;
        }
        const fp = if (self.opts.force_zero_fp) value.Fp128.zero else mix128(acc);
        return .{
            .fp = fp,
            .acc = acc,
            .best_perm = best_perm,
            .canon_row = if (self.has_symmetry()) input else &.{},
        };
    }

    fn fingerprint_succ(self: *Checker, x: Succ) value.Error!StateKey {
        assert(x.s.len == self.n and x.t.len == self.n);
        assert(x.sid < self.count());
        if (self.can_delta_fp() and !self.opts.force_zero_fp) {
            var changed: u32 = 0;
            for (x.s, x.t) |sv, tv| {
                if (sv != tv) changed += 1;
            }
            if (changed == 0) {
                const acc = self.state_acc(x.sid);
                return .{ .fp = mix128(acc), .acc = acc };
            }
            if (changed * 2 < self.n) {
                var acc = self.state_acc(x.sid);
                for (x.s, x.t, 0..) |sv, tv, idx| {
                    if (sv == tv) continue;
                    const i: u32 = @intCast(idx);
                    const old_t = var_term128(i, try fingerprint_value(&self.env.pool, sv));
                    const new_t = var_term128(i, try fingerprint_value(&self.env.pool, tv));
                    acc.lo ^= old_t.lo ^ new_t.lo;
                    acc.hi ^= old_t.hi ^ new_t.hi;
                }
                return .{ .fp = mix128(acc), .acc = acc };
            }
        }
        const seed_perm: u32 = if (self.state_perm.items.len > 0)
            self.state_perm.items[x.sid]
        else
            0;
        return self.fingerprint_full(x.t, seed_perm);
    }

    fn rows_equal(
        pool: *value.ValuePool,
        a: []const ValueId,
        b: []const ValueId,
    ) value.Error!bool {
        assert(a.len == b.len);
        assert(pool.empty_set != none);
        for (a, b) |va, vb| {
            if (va == vb and pool.get(va).deep) continue;
            if (!try pool.value_eq(va, vb)) return false;
        }
        return true;
    }

    fn key_matches_stored(
        self: *Checker,
        r: []const ValueId,
        key: StateKey,
        stored_id: u32,
    ) value.Error!bool {
        assert(stored_id < self.count());
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            assert(stored_id < self.view_keys.items.len);
            return self.env.pool.value_eq(key.view_val, self.view_keys.items[stored_id]);
        }
        if (self.has_symmetry()) {
            const start = @as(usize, stored_id) * self.n;
            assert(start + self.n <= self.canon_keys.items.len);
            const stored = self.canon_keys.items[start..][0..self.n];
            return rows_equal(&self.env.pool, key.canon_row, stored);
        }
        return rows_equal(&self.env.pool, r, self.row(stored_id));
    }

    fn find_existing_exact(
        self: *Checker,
        r: []const ValueId,
        key: StateKey,
    ) value.Error!?u32 {
        assert(self.exact_keys_active());
        assert(r.len == self.n);
        var it = self.fps.probe(key.fp);
        while (it.next()) |stored_id| {
            if (try self.key_matches_stored(r, key, stored_id)) return stored_id;
        }
        return null;
    }

    inline fn fingerprint_value(pool: *value.ValuePool, id: ValueId) value.Error!value.Fp128 {
        assert(id != none);
        assert(pool.empty_set != none);
        const fp = pool.fp_cached(id);
        return if (!fp.is_zero()) fp else try pool.value_fp(id);
    }

    // ---------------------------------------------------------------- predicates

    fn eval_view(self: *Checker, v: Pred, input: []const ValueId) value.Error!ValueId {
        assert(input.len == self.n);
        assert(v.node != invalid);
        const cm = &self.env.compiled;
        if (cm.view) |cv| {
            if (cv.entry != general_ir.invalid_pc and cv.source_node == v.node) {
                const res = try self.vm.eval_val(cm, cv.entry, self.env, input, null);
                switch (res) {
                    .ok => |val| return val,
                    .fallback, .eval_failed => {},
                }
            }
        }
        return self.env.eval_value(v, input, null);
    }

    fn eval_compiled_pred(
        self: *Checker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(cur.len == self.n);
        if (cp) |c| {
            if (c.entry != general_ir.invalid_pc and c.source_node == p.node) {
                const cm = &self.env.compiled;
                const res = try self.vm.eval_bool(cm, c.entry, self.env, cur, nxt);
                switch (res) {
                    .ok => |b| return b,
                    .fallback, .eval_failed => {},
                }
            }
        }
        return self.env.eval_pred(p, cur, nxt);
    }

    fn all_hold_compiled(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_compiled_pred(p, cp, cur, nxt)) return false;
        }
        return true;
    }

    /// The first violated predicate (index), or null; skips PINS-untouched invariants when valid.
    fn first_false_compiled(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
        pins_action: ?general_ir.CompiledAction,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const can_pins = if (pins_action) |pa| pa.masks_closed else false;
        const dirty: u64 = if (pins_action) |pa|
            (pa.write_mask | pa.read_nxt_mask)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            which.* = k;
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (can_pins) {
                if (cp) |ci| {
                    if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total and
                        (dirty & ci.read_cur_mask) == 0)
                    {
                        continue;
                    }
                }
            }
            if (!try self.eval_compiled_pred(p, cp, cur, nxt)) return true;
        }
        return false;
    }

    /// The first violated predicate (index), or null.
    fn first_false(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            which.* = k;
            if (!try self.env.eval_pred(p, cur, nxt)) return true;
        }
        return false;
    }

    fn store_exact_key(self: *Checker, key: StateKey) value.Error!void {
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            assert(key.view_val != none);
            try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
            const pv = try self.env.pool.promote(key.view_val);
            self.view_keys.appendAssumeCapacity(pv);
            return;
        }
        if (self.has_symmetry()) {
            assert(key.canon_row.len == self.n);
            const before = self.canon_keys.items.len;
            errdefer self.canon_keys.shrinkRetainingCapacity(before);
            try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
            for (key.canon_row) |v| {
                self.canon_keys.appendAssumeCapacity(try self.env.pool.promote(v));
            }
        }
    }

    const StateStoreError = value.Error || disk_store.StoreError;

    fn store_state(
        self: *Checker,
        r: []const ValueId,
        parent: u32,
        lvl: u32,
        act: i32,
        ordinal: u32,
        key: StateKey,
    ) StateStoreError!u32 {
        const id = self.count();
        assert(r.len == self.n);
        assert(parent == no_parent or parent < id);
        const save_acc = self.can_delta_fp();
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
        if (self.exact_keys_active()) try self.store_exact_key(key);
        errdefer if (self.exact_keys_active()) {
            if (self.env.view != null) _ = self.view_keys.pop();
            if (self.env.view == null and self.has_symmetry()) {
                self.canon_keys.shrinkRetainingCapacity(self.canon_keys.items.len - self.n);
            }
        };
        if (self.frontier) |*front| {
            if (parent == no_parent) {
                if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
                try self.store_permanent_row(r);
                if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
            } else {
                if (self.trace_log == null) {
                    try self.step.ensureUnusedCapacity(self.gpa, 1);
                    if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
                }
                if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
                try front.store_row(self.env, self.env.gpa, self.gpa, r);
                if (save_acc) front.next_accs.appendAssumeCapacity(key.acc);
            }
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row(r);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(act);
            if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
        }
        try self.append_trace_rec(parent, ordinal, act);
        if (parent == no_parent) self.init_distinct += 1;
        if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(key.best_perm);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_permanent_row(self: *Checker, r: []const ValueId) value.Error!void {
        assert(r.len == self.n);
        const before = self.states.items.len;
        assert(before % @max(self.n, 1) == 0);
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, r.len);
        const allow_lazy = self.env.view != null;
        for (r) |v| {
            const p = if (allow_lazy)
                try self.env.pool.promote_keep_lazy(v)
            else
                try self.env.pool.promote(v);
            self.states.appendAssumeCapacity(p);
        }
        if (allow_lazy and self.env.lazy_fns.items.len > self.env.lazy_frozen) {
            try self.env.end_persistent();
        }
    }

    // ---------------------------------------------------------------- the search

    fn run(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.head == 0);
        if (try self.assumptions()) |f| return f;
        if (self.env.possible.items.len > 0) try self.publish_possible();
        self.load_symmetry() catch |err| return self.spec_eval_failure(
            err,
            "Evaluating the symmetry set failed.\n",
            no_parent,
            null,
            -1,
        );
        if (self.opts.recover_dir) |rdir| {
            if (try self.load_checkpoint(rdir)) |f| return f;
        } else {
            if (try self.initial()) |f| return f;
            if (self.env.init_preds.items.len == 0) return self.finish_ok();
            if (self.frontier) |*front| front.end = self.count();
        }
        if (self.env.actions.items.len == 0) {
            return .{
                .status = .runtime_error,
                .eval_code = types.eval_code_spec,
                .message = try self.gpa.dupe(
                    u8,
                    "No next state actions defined to generate successor states from.",
                ),
            };
        }
        self.last_ckpt_ms = self.now_ms();
        const deadlock = self.opts.check_deadlock and self.env.check_deadlock and
            !self.opts.continue_on_error;
        while (self.head < self.count()) {
            if (self.env.ctx.stop_requested) break;
            const lvl = if (self.frontier) |*front| front.level else self.level.items[self.head];
            if (self.opts.dfid_depth > 0 and lvl >= self.opts.dfid_depth) break;
            const level_end = self.current_level_end(lvl);
            if (try self.prepare_disk_state()) |f| return f;
            const batch_end = self.current_batch_end(level_end);
            if (self.can_parallel_level(batch_end - self.head)) {
                if (try self.run_parallel_level(batch_end, level_end, lvl, deadlock)) |f| return f;
                if (self.head == level_end) {
                    if (try self.maybe_save_checkpoint(lvl)) |f| return f;
                }
                if (try self.maybe_periodic_live()) |f| return f;
                continue;
            }
            const sid = self.head;
            self.head += 1;
            self.sync_stats(lvl);
            if (try self.expand(sid, lvl, level_end)) |f| return f;
            if (self.acts.items.len == 0 and deadlock) {
                return .{
                    .status = .deadlock,
                    .message = try self.gpa.dupe(u8, "Deadlock reached."),
                    .trace_to = sid,
                };
            }
            if (try self.post_expand_step(lvl, level_end)) |f| return f;
            if (try self.maybe_periodic_live()) |f| return f;
        }
        self.sync_stats(self.depth);
        return self.finish_ok();
    }

    fn post_expand_step(self: *Checker, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        self.perm_memo.clear();
        const at_level_end = self.head == level_end;
        if (self.frontier) |*front| {
            front.reset_expansion(self.env);
            if (self.disk_frontier_active()) {
                if (at_level_end) {
                    self.disk_advance(front, self.count()) catch |err| {
                        return try self.store_failure("Disk frontier advance failed", err);
                    };
                } else if (front.next_rows.items.len >=
                    @as(usize, disk_batch_max) * @max(self.n, 1))
                {
                    self.disk_flush_next(front) catch |err| {
                        return try self.store_failure("Disk frontier spill failed", err);
                    };
                }
            } else if (at_level_end) {
                try front.advance(self.env, self.gpa, self.count());
            }
        } else {
            self.env.reset_scratch();
        }
        if (at_level_end) {
            if (try self.maybe_save_checkpoint(lvl)) |f| return f;
        }
        return null;
    }

    fn disk_frontier_active(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        return !disk_store.is_wasm and self.opts.store_dir != null and
            self.frontier != null and self.env.ctx.io != null;
    }

    fn now_ms(self: *const Checker) i64 {
        assert(self.metadata_valid());
        if (comptime disk_store.is_wasm) return 0;
        const io = self.env.ctx.io orelse return 0;
        const ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
        assert(ns >= 0);
        return @intCast(@divTrunc(ns, std.time.ns_per_ms));
    }

    fn store_failure(
        self: *Checker,
        context: []const u8,
        err: disk_store.StoreError,
    ) BfsError!Failure {
        assert(context.len > 0);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(self.gpa, "{s}: {s}.", .{ context, @errorName(err) });
        assert(msg.len > 0);
        return .{ .status = .runtime_error, .message = msg };
    }

    fn prepare_disk_state(self: *Checker) BfsError!?Failure {
        assert(self.head < self.count());
        const front = &(self.frontier orelse return null);
        if (self.disk_reader == null or front.level <= 1) return null;
        if (self.head < self.disk_batch_end) return null;
        self.disk_refill_batch(front) catch |err| {
            return try self.store_failure("Disk frontier read failed", err);
        };
        assert(self.head < self.disk_batch_end);
        return null;
    }

    fn disk_flush_next(self: *Checker, front: *Frontier) disk_store.StoreError!void {
        assert(self.disk_frontier_active());
        if (front.next_rows.items.len == 0) return;
        const dir = self.opts.store_dir.?;
        if (self.disk_writer == null) {
            self.disk_writer = try disk_store.DiskLevelWriter.init(
                self.gpa,
                self.env.ctx.io,
                dir,
                front.level + 1,
            );
            self.disk_written_lvl = front.level + 1;
        }
        const n = self.n;
        const count_rows = if (n == 0) 0 else front.next_rows.items.len / n;
        std.mem.swap(ValueArena, &self.env.pool.arenas[1], &front.next_level_arena);
        defer std.mem.swap(ValueArena, &self.env.pool.arenas[1], &front.next_level_arena);
        var k: usize = 0;
        while (k < count_rows) : (k += 1) {
            const row_sl = front.next_rows.items[k * n .. (k + 1) * n];
            try self.disk_writer.?.append_row(self.gpa, &self.env.pool, row_sl);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        front.next_has_shallow = false;
        front.next_rows.clearRetainingCapacity();
        front.next_accs.clearRetainingCapacity();
        front.index.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        assert(front.next_rows.items.len == 0);
    }

    fn disk_advance(self: *Checker, front: *Frontier, end: u32) disk_store.StoreError!void {
        assert(self.disk_frontier_active());
        assert(front.end <= end);
        const dir = self.opts.store_dir.?;
        try self.disk_flush_next(front);
        if (self.disk_writer) |*dw| {
            try dw.finish();
            dw.deinit(self.gpa);
            self.disk_writer = null;
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(self.gpa);
            self.disk_reader = null;
            disk_store.delete_level_file(self.gpa, self.env.ctx.io, dir, self.disk_reading_lvl);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        front.curr_rows.clearRetainingCapacity();
        front.curr_accs.clearRetainingCapacity();
        front.next_accs.clearRetainingCapacity();
        front.shallow.clearRetainingCapacity();
        front.index.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        front.first = front.end;
        front.end = end;
        front.level += 1;
        front.curr_entries = 0;
        front.curr_ids = 0;
        self.disk_batch_first = front.first;
        self.disk_batch_end = front.first;
        if (front.first < front.end) {
            self.disk_reader = try disk_store.DiskLevelReader.init(
                self.gpa,
                self.env.ctx.io,
                dir,
                front.level,
            );
            self.disk_reading_lvl = front.level;
            try self.disk_refill_batch(front);
        }
    }

    fn disk_batch_cap(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(disk_batch_max <= disk_parallel_batch_tight);
        if (!self.can_parallel_base()) return disk_batch_max;
        if (self.opts.workers <= 1 and !self.has_spilled_fps()) return disk_batch_max;
        if (self.opts.fp_spill_threshold > 0) return disk_batch_max;
        if (self.opts.fp_mem_mib > 0 and self.opts.fp_mem_mib <= 32) {
            return disk_parallel_batch_tight;
        }
        return disk_parallel_batch_max;
    }

    fn current_batch_end(self: *const Checker, level_end: u32) u32 {
        assert(self.head < level_end and level_end <= self.count());
        if (!self.disk_frontier_active()) return level_end;
        const front = &(self.frontier.?);
        if (front.level > 1 and self.disk_reader != null) {
            assert(self.head >= self.disk_batch_first and self.head < self.disk_batch_end);
            return @min(level_end, self.disk_batch_end);
        }
        return @min(level_end, self.head + self.disk_batch_cap());
    }

    fn disk_refill_batch(self: *Checker, front: *Frontier) disk_store.StoreError!void {
        assert(self.disk_reader != null);
        assert(self.head < front.end);
        const arena = &self.env.pool.arenas[1];
        Frontier.release_arena(arena, self.env.gpa);
        front.curr_rows.clearRetainingCapacity();
        front.shallow.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        try self.expand_row.resize(self.gpa, self.n);
        var loaded: u32 = 0;
        const limit = @min(self.disk_batch_cap(), front.end - self.head);
        while (loaded < limit) : (loaded += 1) {
            if (loaded >= 64 and arena.entries.items.len >= disk_batch_arena_cap) break;
            const ok = try self.disk_reader.?.next_row(
                self.gpa,
                &self.env.pool,
                self.n,
                self.expand_row.items,
            );
            if (!ok) return error.TruncatedStream;
            try front.curr_rows.appendSlice(self.gpa, self.expand_row.items);
        }
        try self.index_frontier_arena(front);
        self.disk_batch_first = self.head;
        self.disk_batch_end = self.head + loaded;
        assert(loaded > 0 and loaded <= limit);
    }

    fn index_frontier_arena(self: *Checker, front: *Frontier) error{OutOfMemory}!void {
        const arena = &self.env.pool.arenas[1];
        assert(arena.entries.items.len == arena.fps.items.len);
        front.curr_entries = arena.entries.items.len;
        front.curr_ids = arena.ids.items.len;
        front.shallow.clearRetainingCapacity();
        for (arena.entries.items, 0..) |e, slot_i| {
            if (!e.deep or !e.prep) {
                try front.shallow.append(self.gpa, .{
                    .slot = @intCast(slot_i),
                    .deep = e.deep,
                    .prep = e.prep,
                });
            }
        }
        assert(front.curr_entries == arena.entries.items.len);
    }

    fn model_signature(self: *const Checker) u64 {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        var h = std.hash.Wyhash.init(0x7469_6765_725f_636b);
        var hdr: [4]u32 = .{
            self.n,
            @intCast(self.env.init_preds.items.len),
            @intCast(self.env.actions.items.len),
            @intCast(self.env.invariants.items.len),
        };
        h.update(std.mem.asBytes(&hdr));
        for (self.env.vars.items) |v| {
            const name = self.env.name_text(v);
            h.update(name);
            h.update(&.{0});
        }
        const flags: u8 = (@as(u8, @intFromBool(self.has_symmetry())) << 0) |
            (@as(u8, @intFromBool(self.env.view != null)) << 1) |
            (@as(u8, @intFromBool(self.por_plan.active())) << 2) |
            (@as(u8, @intFromBool(self.frontier != null)) << 3);
        h.update(&.{flags});
        return h.final();
    }

    fn maybe_save_checkpoint(self: *Checker, completed_lvl: u32) BfsError!?Failure {
        assert(self.metadata_valid());
        if (comptime disk_store.is_wasm) return null;
        const dir = self.opts.checkpoint_dir orelse return null;
        if (self.env.ctx.io == null) return null;
        var due = false;
        if (self.opts.checkpoint_levels > 0 and completed_lvl % self.opts.checkpoint_levels == 0) {
            due = true;
        }
        const now = self.now_ms();
        if (self.opts.checkpoint_mins > 0) {
            const iv_ms: i64 = @as(i64, self.opts.checkpoint_mins) * 60_000;
            if (now - self.last_ckpt_ms >= iv_ms) due = true;
        }
        if (!due) return null;
        self.save_checkpoint(dir) catch |err| {
            return try self.store_failure("Checkpoint write failed", err);
        };
        self.last_ckpt_ms = now;
        assert(self.last_ckpt_ms >= 0);
        return null;
    }

    fn save_checkpoint(self: *Checker, dir: []const u8) disk_store.StoreError!void {
        assert(dir.len > 0);
        assert(self.metadata_valid());
        if (self.disk_fp) |*dfp| {
            if (dfp.on_disk_count > 0) try dfp.save_checkpoint(self.gpa, dir);
        }
        if (self.trace_log) |*tl| {
            try tl.write_checkpoint_snapshot(self.gpa, dir, "ckpt_trace.tgrd");
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.gpa);
        try self.encode_ckpt_header(&out);
        try self.encode_ckpt_meta(&out);
        try self.encode_ckpt_fps(&out);
        try self.encode_ckpt_states(&out);
        try disk_store.write_atomic_file(
            self.gpa,
            self.env.ctx.io,
            dir,
            "checkpoint.tgrd",
            .checkpoint,
            out.items,
        );
    }

    fn encode_ckpt_header(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.metadata_valid());
        const gpa = self.gpa;
        var flags: u8 = 0;
        if (self.frontier != null) flags |= ckpt_flag_frontier;
        if (self.has_spilled_fps()) flags |= ckpt_flag_disk_fp;
        if (self.trace_log != null) flags |= ckpt_flag_trace_log;
        try disk_store.put_u64(gpa, out, self.model_signature());
        try disk_store.put_u32(gpa, out, self.n);
        try disk_store.put_u8(gpa, out, flags);
        try disk_store.put_u64(gpa, out, self.generated);
        try disk_store.put_u64(gpa, out, self.init_generated);
        try disk_store.put_u64(gpa, out, self.init_distinct);
        try disk_store.put_u32(gpa, out, self.depth);
        try disk_store.put_u32(gpa, out, self.head);
        try disk_store.put_u32(gpa, out, self.count());
        try disk_store.put_u32(gpa, out, self.outdeg_count);
        try disk_store.put_u64(gpa, out, self.outdeg_sum);
        const fl: u32 = if (self.frontier) |*fr| fr.level else 0;
        const ff: u32 = if (self.frontier) |*fr| fr.first else 0;
        const fe: u32 = if (self.frontier) |*fr| fr.end else 0;
        try disk_store.put_u32(gpa, out, fl);
        try disk_store.put_u32(gpa, out, ff);
        try disk_store.put_u32(gpa, out, fe);
        assert(out.items.len > 0);
    }

    fn encode_ckpt_meta(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.metadata_valid());
        const gpa = self.gpa;
        if (self.trace_log == null) {
            for (self.parent.items) |p| try disk_store.put_u32(gpa, out, p);
            if (self.frontier != null) {
                try disk_store.put_u32(gpa, out, @intCast(self.step.items.len));
                for (self.step.items) |s| try disk_store.put_u32(gpa, out, s);
                try disk_store.put_u32(gpa, out, @intCast(self.step_act.items.len));
                for (self.step_act.items) |sa| try disk_store.put_u32(gpa, out, sa);
            } else {
                for (self.level.items) |l| try disk_store.put_u32(gpa, out, l);
                for (self.act.items) |a| try disk_store.put_i32(gpa, out, a);
            }
        }
        try disk_store.put_u32(gpa, out, @intCast(self.state_perm.items.len));
        for (self.state_perm.items) |sp| try disk_store.put_u32(gpa, out, sp);
        try disk_store.put_u32(gpa, out, @intCast(self.outdeg.items.len));
        for (self.outdeg.items) |od| try disk_store.put_u32(gpa, out, od);
        assert(out.items.len > 0);
    }

    fn encode_ckpt_fps(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        const gpa = self.gpa;
        const has_ids = self.fps.ids.len != 0;
        try disk_store.put_u32(gpa, out, @intCast(self.fps.size));
        try disk_store.put_u8(gpa, out, @intFromBool(has_ids));
        var written: usize = 0;
        for (self.fps.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] == 0) continue;
                try disk_store.put_u64(gpa, out, grp.fps[lane].lo);
                try disk_store.put_u64(gpa, out, grp.fps[lane].hi);
                if (has_ids) {
                    const sid = self.fps.ids[g * group_width + lane];
                    try disk_store.put_u32(gpa, out, sid);
                }
                written += 1;
            }
        }
        assert(written == self.fps.size);
    }

    fn encode_ckpt_states(self: *Checker, out: *std.ArrayList(u8)) disk_store.StoreError!void {
        assert(self.metadata_valid());
        const n = self.n;
        const gpa = self.gpa;
        // Initial states (always permanent in self.states).
        var i: usize = 0;
        while (i < self.init_distinct) : (i += 1) {
            const r = self.states.items[i * n .. (i + 1) * n];
            try disk_store.encode_row(gpa, &self.env.pool, r, out);
        }
        if (self.frontier) |*front| {
            if (front.level <= 1 or self.head >= front.end) return;
            const want_rows = front.end - self.head;
            if (self.disk_reader != null) {
                var tmp_rd = try disk_store.DiskLevelReader.init(
                    gpa,
                    self.env.ctx.io,
                    self.opts.store_dir.?,
                    front.level,
                );
                defer tmp_rd.deinit(gpa);
                var dec_arena: ValueArena = .{};
                std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
                defer {
                    Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
                    std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
                }
                const row_buf = try gpa.alloc(ValueId, n);
                defer gpa.free(row_buf);
                var idx: u32 = front.first;
                while (idx < front.end) : (idx += 1) {
                    const ok = try tmp_rd.next_row(gpa, &self.env.pool, n, row_buf);
                    if (!ok) return error.TruncatedStream;
                    if (idx >= self.head) {
                        try disk_store.encode_row(gpa, &self.env.pool, row_buf, out);
                    }
                    Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
                }
            } else {
                var k: usize = 0;
                while (k < want_rows) : (k += 1) {
                    const r = front.curr_rows.items[(self.head - front.first + k) * n ..][0..n];
                    try disk_store.encode_row(gpa, &self.env.pool, r, out);
                }
            }
        } else {
            var sid: usize = @intCast(self.init_distinct);
            while (sid < self.count()) : (sid += 1) {
                const r = self.states.items[sid * n .. (sid + 1) * n];
                try disk_store.encode_row(gpa, &self.env.pool, r, out);
            }
        }
    }

    fn reset_partial_ckpt(self: *Checker) void {
        assert(self.n == self.env.var_count());
        self.head = 0;
        self.total_distinct = 0;
        self.init_distinct = 0;
        self.outdeg_count = 0;
        self.outdeg_sum = 0;
        self.parent.clearRetainingCapacity();
        self.step.clearRetainingCapacity();
        self.step_act.clearRetainingCapacity();
        self.level.clearRetainingCapacity();
        self.act.clearRetainingCapacity();
        self.states.clearRetainingCapacity();
        self.state_perm.clearRetainingCapacity();
        self.outdeg.clearRetainingCapacity();
        if (self.trace_log) |*tl| {
            tl.deinit(self.gpa);
            self.trace_log = null;
        }
        if (self.disk_fp) |*dfp| {
            dfp.deinit(self.gpa);
            self.disk_fp = null;
        }
        assert(self.metadata_valid());
    }

    fn load_checkpoint(self: *Checker, dir: []const u8) BfsError!?Failure {
        assert(dir.len > 0);
        assert(self.count() == 0);
        const payload = disk_store.read_verified_file(
            self.gpa,
            self.env.ctx.io,
            dir,
            "checkpoint.tgrd",
            .checkpoint,
        ) catch |err| return try self.store_failure("Checkpoint recovery failed", err);
        defer self.gpa.free(payload);
        var cur: disk_store.Cursor = .{ .data = payload };
        self.decode_ckpt_all(dir, &cur) catch |err| {
            self.reset_partial_ckpt();
            return try self.store_failure("Checkpoint recovery failed", err);
        };
        if (cur.pos != payload.len) {
            self.reset_partial_ckpt();
            return try self.store_failure("Checkpoint recovery failed", error.CorruptData);
        }
        assert(self.metadata_valid());
        return null;
    }

    fn decode_ckpt_all(
        self: *Checker,
        dir: []const u8,
        cur: *disk_store.Cursor,
    ) disk_store.StoreError!void {
        assert(self.count() == 0 and dir.len > 0);
        const sig = try cur.read_u64();
        const n_vars = try cur.read_u32();
        const flags = try cur.read_u8();
        const valid_mask = ckpt_flag_frontier | ckpt_flag_disk_fp | ckpt_flag_trace_log;
        if ((flags & ~valid_mask) != 0) return error.CorruptData;
        const is_front = (flags & ckpt_flag_frontier) != 0;
        const has_disk_fp = (flags & ckpt_flag_disk_fp) != 0;
        const has_trace_log = (flags & ckpt_flag_trace_log) != 0;
        if (sig != self.model_signature() or n_vars != self.n or
            is_front != (self.frontier != null)) return error.SignatureMismatch;
        if ((has_disk_fp or has_trace_log) and !is_front) return error.CorruptData;
        self.generated = try cur.read_u64();
        self.init_generated = try cur.read_u64();
        self.init_distinct = try cur.read_u64();
        self.depth = try cur.read_u32();
        self.head = try cur.read_u32();
        const total = try cur.read_u32();
        self.outdeg_count = try cur.read_u32();
        self.outdeg_sum = try cur.read_u64();
        const fl = try cur.read_u32();
        const ff = try cur.read_u32();
        const fe = try cur.read_u32();
        if (self.head > total or self.init_distinct > total) return error.CorruptData;
        try self.decode_ckpt_meta(dir, cur, total, has_trace_log);
        self.total_distinct = total;
        try self.decode_ckpt_fps(cur);
        if (has_disk_fp) try self.decode_ckpt_disk_fp(dir);
        try self.decode_ckpt_states(cur, total, fl, ff, fe);
        assert(self.count() == total);
    }

    fn decode_ckpt_disk_fp(self: *Checker, dir: []const u8) disk_store.StoreError!void {
        assert(dir.len > 0 and self.disk_fp == null);
        const work_dir = self.opts.store_dir orelse dir;
        const budget = self.fp_budget orelse disk_store.compute_fp_budget(
            if (self.opts.fp_mem_mib > 0) self.opts.fp_mem_mib else 64,
            self.opts.fp_spill_threshold,
        );
        const same_dir = std.mem.eql(u8, dir, work_dir);
        self.disk_fp = try disk_store.DiskFpStore.open_from_manifest(
            self.gpa,
            self.env.ctx.io,
            dir,
            "ckpt_fp_manifest.tgrd",
            work_dir,
            budget,
            same_dir,
        );
        self.fp_budget = budget;
        self.fp_spill_limit = budget.hot_limit;
        self.disk_fp_dir = work_dir;
        assert(self.disk_fp.?.on_disk_count > 0);
    }

    fn decode_ckpt_meta(
        self: *Checker,
        dir: []const u8,
        cur: *disk_store.Cursor,
        total: u32,
        has_trace_log: bool,
    ) disk_store.StoreError!void {
        assert(self.parent.items.len == 0 and dir.len > 0);
        const gpa = self.gpa;
        if (has_trace_log) {
            if (self.trace_log) |*old| {
                old.deinit(gpa);
                self.trace_log = null;
                const work_dir = self.opts.store_dir orelse dir;
                self.trace_log = try disk_store.DiskTraceLog.load_from_checkpoint(
                    gpa,
                    self.env.ctx.io,
                    dir,
                    "ckpt_trace.tgrd",
                    work_dir,
                    "trace.tgrd",
                    total,
                );
            } else {
                try disk_store.DiskTraceLog.load_checkpoint_into_ram(
                    gpa,
                    self.env.ctx.io,
                    dir,
                    "ckpt_trace.tgrd",
                    total,
                    self.init_distinct,
                    self.por_plan.active(),
                    &self.parent,
                    &self.step,
                    &self.step_act,
                );
            }
        } else {
            try self.decode_ckpt_ram_trace(cur, total);
        }
        const splen = try cur.read_u32();
        try self.state_perm.resize(gpa, splen);
        for (self.state_perm.items) |*sp| sp.* = try cur.read_u32();
        const odlen = try cur.read_u32();
        try self.outdeg.resize(gpa, odlen);
        for (self.outdeg.items) |*od| od.* = try cur.read_u32();
    }

    fn decode_ckpt_ram_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        total: u32,
    ) disk_store.StoreError!void {
        assert(self.parent.items.len == 0);
        const gpa = self.gpa;
        if (self.trace_log) |*old| {
            old.deinit(gpa);
            self.trace_log = null;
        }
        try self.parent.resize(gpa, total);
        for (self.parent.items) |*p| p.* = try cur.read_u32();
        if (self.frontier != null) {
            const slen = try cur.read_u32();
            if (slen + self.init_distinct != total) return error.CorruptData;
            try self.step.resize(gpa, slen);
            for (self.step.items) |*s| s.* = try cur.read_u32();
            const salen = try cur.read_u32();
            try self.step_act.resize(gpa, salen);
            for (self.step_act.items) |*sa| {
                const v = try cur.read_u32();
                if (v > std.math.maxInt(u16)) return error.CorruptData;
                sa.* = @intCast(v);
            }
        } else {
            try self.level.resize(gpa, total);
            for (self.level.items) |*l| l.* = try cur.read_u32();
            try self.act.resize(gpa, total);
            for (self.act.items) |*a| a.* = try cur.read_i32();
        }
        assert(self.parent.items.len == total);
    }

    fn decode_ckpt_fps(self: *Checker, cur: *disk_store.Cursor) disk_store.StoreError!void {
        assert(self.fps.size == 0);
        const n_fps = try cur.read_u32();
        const has_ids = try cur.read_u8();
        var i: u32 = 0;
        while (i < n_fps) : (i += 1) {
            const lo = try cur.read_u64();
            const hi = try cur.read_u64();
            const sid: u32 = if (has_ids != 0) try cur.read_u32() else 0;
            _ = try self.fps.put(self.gpa, .{ .lo = lo, .hi = hi }, sid);
        }
        assert(self.fps.size == n_fps);
    }

    fn decode_ckpt_states(
        self: *Checker,
        cur: *disk_store.Cursor,
        total: u32,
        fl: u32,
        ff: u32,
        fe: u32,
    ) disk_store.StoreError!void {
        assert(self.states.items.len == 0);
        const n = self.n;
        const gpa = self.gpa;
        const row_buf = try gpa.alloc(ValueId, n);
        defer gpa.free(row_buf);
        const perm_rows: usize = if (self.frontier != null) @intCast(self.init_distinct) else total;
        var i: usize = 0;
        while (i < perm_rows) : (i += 1) {
            try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
            self.store_permanent_row(row_buf) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else error.CorruptData;
            };
            self.env.reset_scratch();
        }
        if (self.frontier) |*front| {
            front.level = fl;
            front.first = ff;
            front.end = fe;
            if (fl <= 1 or self.head >= fe) return;
            const rem = fe - self.head;
            if (self.disk_frontier_active()) {
                const sdir = self.opts.store_dir.?;
                var dw = try disk_store.DiskLevelWriter.init(gpa, self.env.ctx.io, sdir, fl);
                errdefer dw.deinit(gpa);
                var k: u32 = 0;
                while (k < rem) : (k += 1) {
                    try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
                    try dw.append_row(gpa, &self.env.pool, row_buf);
                    self.env.reset_scratch();
                }
                try dw.finish();
                dw.deinit(gpa);
                front.first = self.head;
                self.disk_reader = try disk_store.DiskLevelReader.init(
                    gpa,
                    self.env.ctx.io,
                    sdir,
                    fl,
                );
                self.disk_reading_lvl = fl;
                try self.disk_refill_batch(front);
            } else {
                front.first = self.head;
                var k: u32 = 0;
                while (k < rem) : (k += 1) {
                    try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
                    try front.curr_rows.appendSlice(gpa, row_buf);
                }
                try self.index_frontier_arena(front);
            }
        }
    }

    fn current_level_end(self: *const Checker, lvl: u32) u32 {
        assert(self.head < self.count());
        assert(lvl >= 1);
        if (self.frontier) |*front| return front.end;
        var end = self.head + 1;
        const total = self.count();
        while (end < total and self.level.items[end] == lvl) : (end += 1) {}
        return end;
    }

    fn can_parallel_base(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        if (comptime builtin.os.tag == .freestanding) return false;
        if (self.parallel_disabled) return false;
        if (!self.env.compiled.parallel_safe) return false;
        if (self.hooks) |h| {
            if (h.on_step_fn != null) return false;
        }
        if (self.env.possible.items.len > 0) return false;
        if (self.opts.continue_on_error) return false;
        return true;
    }

    fn can_parallel_level(self: *const Checker, frontier_len: u32) bool {
        assert(self.metadata_valid());
        if (!self.can_parallel_base()) return false;
        const spilled_disk = self.disk_frontier_active() and self.has_spilled_fps();
        if (self.opts.workers <= 1 and !spilled_disk) return false;
        return frontier_len >= self.parallel_min_frontier;
    }

    fn run_parallel_level(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(batch_end > self.head and batch_end <= level_end);
        assert(self.can_parallel_level(batch_end - self.head));
        const wcount: u32 = @min(self.opts.workers, max_general_workers);
        if (self.worker_pool == null) {
            self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
        }
        const pool = self.worker_pool.?;
        if (self.frontier) |*front| try front.prepare_parallel(self.env);
        const curr_arena: ?*const ValueArena = if (self.frontier) |*front|
            (if (front.level > 1) &self.env.pool.arenas[1] else null)
        else
            null;
        for (pool.workers) |*w| {
            w.reset_level();
            try w.env.sync_worker(self.env, curr_arena);
            w.curr_stage_flat = w.env.pool.curr_entries <= max_flat_curr_stage;
        }
        const batch_len = batch_end - self.head;
        const use_lset = self.env.view == null and !self.has_symmetry() and
            !self.exact_keys_active() and !self.por_plan.active();
        try pool.level_set.prepare(self.gpa, batch_len, use_lset);
        const target_chunks = wcount * 8;
        const per_chunk = (batch_len + target_chunks - 1) / target_chunks;
        const chunk_size: u32 = @intCast(@max(8, @min(64, per_chunk)));
        const num_chunks: u32 = (batch_len + chunk_size - 1) / chunk_size;
        try pool.chunks.resize(self.gpa, num_chunks);
        @memset(pool.chunks.items, .{});
        pool.checker = self;
        pool.level_start = self.head;
        pool.level_end = batch_end;
        pool.full_level_end = level_end;
        pool.chunk_size = chunk_size;
        pool.num_chunks = num_chunks;
        pool.deadlock = deadlock;
        pool.next_chunk.store(0, .monotonic);
        pool.min_fail_parent.store(no_parent, .monotonic);
        pool.need_serial_flag.store(false, .monotonic);
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(.expand);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        if (pool.need_serial_flag.load(.acquire)) {
            self.parallel_disabled = true;
            return null;
        }
        return self.commit_parallel_level(pool, batch_end, level_end, lvl, deadlock);
    }

    fn dedup_parallel_batch_on_disk(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
    ) disk_store.StoreError!void {
        assert(self.has_spilled_fps());
        assert(pool.num_chunks == pool.chunks.items.len);
        const dfp = &(self.disk_fp.?);
        self.dedup_queries.clearRetainingCapacity();
        self.dedup_refs.clearRetainingCapacity();
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) break;
                var si: u32 = 0;
                while (si < pp.succ_len) : (si += 1) {
                    const sidx = pp.succ_start + si;
                    const ps = w.succs.items[sidx];
                    if (ps.old_id != no_parent or ps.row_start == invalid) continue;
                    if (!dfp.bloom_may_contain(ps.fp)) continue;
                    if (self.fps.get(ps.fp) != null) continue;
                    const qi: u32 = @intCast(self.dedup_queries.items.len);
                    try self.dedup_queries.append(self.gpa, .{ .fp = ps.fp, .out_idx = qi });
                    try self.dedup_refs.append(self.gpa, .{
                        .worker_id = cm.worker_id,
                        .succ_idx = sidx,
                    });
                }
            }
        }
        const nq = self.dedup_queries.items.len;
        if (nq == 0) return;
        try self.dedup_hits.resize(self.gpa, nq);
        @memset(self.dedup_hits.items, false);
        disk_store.sort_and_bucket_queries(self.dedup_queries.items, &pool.dedup_starts);
        pool.dedup_store = dfp;
        pool.dedup_queries = self.dedup_queries.items;
        pool.dedup_hits = self.dedup_hits.items;
        pool.next_part.store(0, .monotonic);
        pool.dedup_err.store(0, .monotonic);
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(.dedup_disk);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        const err_code = pool.dedup_err.load(.acquire);
        if (err_code != 0) return decode_store_err(err_code);
        for (self.dedup_hits.items, 0..) |hit, qi| {
            if (!hit) continue;
            const ref = self.dedup_refs.items[qi];
            pool.workers[ref.worker_id].succs.items[ref.succ_idx].old_id = disk_seen_id;
        }
    }

    fn commit_parallel_level(
        self: *Checker,
        pool: *GeneralWorkerPool,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(batch_end > self.head and batch_end <= level_end);
        assert(pool.num_chunks == pool.chunks.items.len);
        const fail_sid = pool.min_fail_parent.load(.acquire);
        if (self.has_spilled_fps()) {
            self.dedup_parallel_batch_on_disk(pool, fail_sid) catch |err| {
                return try self.store_failure("Disk fingerprint read failed", err);
            };
        }
        if (try self.commit_parallel_chunks_phase(pool, fail_sid, lvl)) |f| return f;
        if (fail_sid != no_parent) {
            return self.finish_parallel_fail_sid(fail_sid, level_end, lvl, deadlock);
        }
        assert(self.head == batch_end);
        return self.finish_parallel_batch_end(level_end);
    }

    fn commit_parallel_chunks_phase(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!?Failure {
        assert(pool.num_chunks == pool.chunks.items.len);
        if (self.frontier) |*front| {
            var entry_bases: [max_general_workers]u32 = @splat(0);
            defer {
                for (pool.workers) |*w| w.reset_level();
                self.env.pool.pro_map.clear();
                front.temp_remap.clear();
            }
            try self.bulk_merge_worker_arenas(front, pool, &entry_bases);
            self.commit_chunks(pool, fail_sid, lvl, &entry_bases) catch |err| {
                return try self.store_failure("Disk store write failed", err);
            };
        } else {
            for (pool.workers) |*w| {
                std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                w.env.pool.shared_curr = null;
                w.env.pool.curr_entries = 0;
            }
            defer {
                for (pool.workers) |*w| {
                    std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                    w.reset_level();
                }
                self.env.pool.pro_map.clear();
            }
            self.commit_chunks(pool, fail_sid, lvl, null) catch |err| {
                return try self.store_failure("Disk store write failed", err);
            };
        }
        assert(self.metadata_valid());
        return null;
    }

    fn finish_parallel_fail_sid(
        self: *Checker,
        fail_sid: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.head == fail_sid and fail_sid < level_end);
        self.head += 1;
        self.sync_stats(lvl);
        if (try self.expand(fail_sid, lvl, level_end)) |f| return f;
        if (self.acts.items.len == 0 and deadlock) {
            return .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = fail_sid,
            };
        }
        self.perm_memo.clear();
        if (self.frontier) |*front| {
            front.reset_expansion(self.env);
            if (self.disk_frontier_active()) {
                if (self.head == level_end) {
                    self.disk_advance(front, self.count()) catch |err| {
                        return try self.store_failure("Disk frontier advance failed", err);
                    };
                } else {
                    self.disk_flush_next(front) catch |err| {
                        return try self.store_failure("Disk frontier spill failed", err);
                    };
                }
            } else if (self.head == front.end) {
                try front.advance(self.env, self.gpa, self.count());
            }
        } else {
            self.env.reset_scratch();
        }
        return null;
    }

    fn finish_parallel_batch_end(self: *Checker, level_end: u32) BfsError!?Failure {
        assert(self.head <= level_end and level_end <= self.count());
        if (self.frontier) |*front| {
            if (self.disk_frontier_active()) {
                if (self.head == level_end) {
                    self.disk_advance(front, self.count()) catch |err| {
                        return try self.store_failure("Disk frontier advance failed", err);
                    };
                } else {
                    self.disk_flush_next(front) catch |err| {
                        return try self.store_failure("Disk frontier spill failed", err);
                    };
                }
            } else if (self.head == level_end) {
                try front.advance(self.env, self.gpa, self.count());
            }
        }
        assert(self.metadata_valid());
        return null;
    }

    fn bulk_merge_worker_arenas(
        self: *Checker,
        front: *Frontier,
        pool: *GeneralWorkerPool,
        entry_bases: *[max_general_workers]u32,
    ) BfsError!void {
        assert(!self.exact_keys_active() and !self.record);
        assert(pool.workers.len <= max_general_workers);
        const next = &front.next_level_arena;
        var total_entries: usize = next.entries.items.len;
        var total_ids: usize = next.ids.items.len;
        for (pool.workers) |*w| {
            total_entries += w.kept_arena.entries.items.len;
            total_ids += w.kept_arena.ids.items.len;
        }
        if (total_entries >= value.arena_entries_max or total_ids > std.math.maxInt(u32)) {
            return error.OutOfMemory;
        }
        const alloc = self.env.gpa;
        try next.entries.ensureTotalCapacity(alloc, total_entries);
        try next.fps.ensureTotalCapacity(alloc, total_entries);
        try next.enums.ensureTotalCapacity(alloc, total_entries);
        try next.ids.ensureTotalCapacity(alloc, total_ids);
        for (pool.workers, 0..) |*w, wi| {
            const eb: u32 = @intCast(next.entries.items.len);
            const kb: u32 = @intCast(next.ids.items.len);
            entry_bases[wi] = eb;
            const src = &w.kept_arena;
            if (src.entries.items.len == 0) continue;
            if (w.has_shallow) front.next_has_shallow = true;
            next.entries.appendSliceAssumeCapacity(src.entries.items);
            next.fps.appendSliceAssumeCapacity(src.fps.items);
            next.enums.appendSliceAssumeCapacity(src.enums.items);
            next.ids.appendSliceAssumeCapacity(src.ids.items);
            if (eb != 0 or kb != 0) rebase_merged_entries(next, eb, kb);
        }
    }

    fn rebase_merged_entries(next: *ValueArena, eb: u32, kb: u32) void {
        assert(eb <= next.entries.items.len);
        assert(kb <= next.ids.items.len);
        for (next.entries.items[eb..]) |*e| {
            if (value.ValuePool.has_kids(e.tag)) {
                e.a += kb;
                if (eb != 0) {
                    const kcount = StoredValue.kid_count(e.*);
                    const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
                    for (next.ids.items[e.a + first .. e.a + kcount]) |*kid| {
                        if (value.ValuePool.is_scratch(kid.*)) kid.* += eb;
                    }
                }
            } else if (eb != 0) {
                switch (e.tag) {
                    .subset, .seq_set, .k_subset => {
                        if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                    },
                    .fcn_set, .cup, .cap, .diff => {
                        if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                        if (value.ValuePool.is_scratch(e.b)) e.b += eb;
                    },
                    else => {},
                }
            }
        }
    }

    fn commit_chunks(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
        bulk_bases: ?*const [max_general_workers]u32,
    ) disk_store.StoreError!void {
        assert(pool.num_chunks == pool.chunks.items.len);
        assert((bulk_bases != null) == (self.frontier != null));
        var last_worker: u16 = std.math.maxInt(u16);
        var spilled_mid_batch = false;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            if (bulk_bases == null and cm.worker_id != last_worker) {
                self.env.pool.pro_map.clear();
                last_worker = cm.worker_id;
            }
            const w = &pool.workers[cm.worker_id];
            const bulk_base: ?u32 = if (bulk_bases) |bb| bb[cm.worker_id] else null;
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_s = ps_slice[0].succ_start;
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            assert(end_s <= w.succs.items.len and first_s <= end_s);
            const chunk_succs = end_s - first_s;
            if (chunk_succs > 0) try self.reserve_chunk_storage(chunk_succs);
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                if (pp.por_ample) self.por_ample_commits += 1;
                var fresh: u32 = 0;
                const ss = w.succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 12;
                    if (pf_idx < end_s) {
                        const pf_fp = w.succs.items[pf_idx].fp;
                        const gi: usize = @intCast(pf_fp.lo & self.fps.group_mask);
                        @prefetch(&self.fps.groups[gi], .{
                            .rw = .write,
                            .locality = 1,
                            .cache = .data,
                        });
                    }
                    try self.commit_one_succ(
                        w,
                        pp.sid,
                        ps,
                        lvl,
                        bulk_base,
                        &fresh,
                        &spilled_mid_batch,
                    );
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    fn reserve_chunk_storage(self: *Checker, chunk_succs: u32) BfsError!void {
        assert(chunk_succs > 0);
        assert(self.n == self.env.var_count());
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
        if (self.perms.items.len > 0) {
            try self.state_perm.ensureUnusedCapacity(self.gpa, chunk_succs);
        }
        if (self.frontier) |*front| {
            if (self.trace_log == null) {
                try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
                if (self.por_plan.active()) {
                    try self.step_act.ensureUnusedCapacity(self.gpa, chunk_succs);
                }
            }
            if (self.can_delta_fp()) {
                try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
            }
            try front.next_rows.ensureUnusedCapacity(self.gpa, @as(usize, chunk_succs) * self.n);
        }
    }

    fn commit_one_succ(
        self: *Checker,
        w: *GeneralWorker,
        sid: u32,
        ps: PendingSucc,
        lvl: u32,
        bulk_base: ?u32,
        fresh: *u32,
        spilled_mid_batch: *bool,
    ) disk_store.StoreError!void {
        assert(sid < self.head);
        assert(lvl >= 1);
        if (ps.old_id != no_parent) {
            assert(!self.record or ps.old_id != disk_seen_id);
            if (self.record) try self.add_edge_from_worker(sid, ps.old_id, ps.ai, w, ps.row_start);
            return;
        }
        if (ps.row_start == invalid) {
            assert(self.record and !self.has_symmetry() and !self.exact_keys_active());
            const eid = self.fps.get(ps.fp).?;
            try self.add_edge_from_worker(sid, eid, ps.ai, w, 0);
            return;
        }
        const cand = w.staged_rows.items[ps.row_start..][0..self.n];
        const prev_spills: u64 = if (self.disk_fp) |*dfp| dfp.spill_count else 0;
        const existing = if (self.exact_keys_active())
            try self.find_existing_exact_worker(w, cand, ps)
        else
            try self.put_fp(ps.fp, self.count(), spilled_mid_batch.*);
        if (self.disk_fp) |*dfp| {
            if (dfp.spill_count > prev_spills) spilled_mid_batch.* = true;
        }
        var id: u32 = undefined;
        if (existing) |eid| {
            id = eid;
        } else {
            id = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
            if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, ps.fp, id);
            fresh.* += 1;
        }
        if (self.record) try self.add_edge_from_worker(sid, id, ps.ai, w, ps.row_start);
    }

    fn find_existing_exact_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
        ps: PendingSucc,
    ) BfsError!?u32 {
        assert(self.exact_keys_active());
        assert(cand.len == self.n);
        var it = self.fps.probe(ps.fp);
        while (it.next()) |stored_id| {
            const matched = (if (self.env.view != null)
                w.env.pool.value_eq(ps.view_val, self.view_keys.items[stored_id])
            else if (self.has_symmetry())
                rows_equal(
                    &w.env.pool,
                    w.staged_rows.items[ps.canon_start..][0..self.n],
                    self.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
                )
            else
                rows_equal(&w.env.pool, cand, self.row(stored_id))) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            if (matched) return stored_id;
        }
        return null;
    }

    fn store_state_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
        parent: u32,
        lvl: u32,
        ps: PendingSucc,
        bulk_base: ?u32,
    ) disk_store.StoreError!u32 {
        const id = self.count();
        assert(cand.len == self.n);
        assert(parent < id);
        const save_acc = self.can_delta_fp();
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
        if (self.exact_keys_active()) try self.store_exact_key_from_worker(w, ps);
        if (self.frontier) |*front| {
            const eb = bulk_base.?;
            if (self.trace_log == null) {
                try self.step.ensureUnusedCapacity(self.gpa, 1);
                if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
            }
            if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
            try front.next_rows.ensureUnusedCapacity(self.gpa, cand.len);
            for (cand) |vid| {
                front.next_rows.appendAssumeCapacity(
                    if (value.ValuePool.is_scratch(vid)) vid + eb else vid,
                );
            }
            if (save_acc) front.next_accs.appendAssumeCapacity(ps.acc);
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row_from_worker(w, cand);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(ps.ai);
            if (save_acc) self.state_accs.appendAssumeCapacity(ps.acc);
        }
        try self.append_trace_rec(parent, ps.ordinal, ps.ai);
        if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(ps.best_perm);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_exact_key_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        ps: PendingSucc,
    ) BfsError!void {
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
            const pv = self.env.pool.promote_from(
                &w.env.pool,
                ps.view_val,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.view_keys.appendAssumeCapacity(pv);
            return;
        }
        if (self.has_symmetry()) {
            const canon = w.staged_rows.items[ps.canon_start..][0..self.n];
            try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
            for (canon) |v| {
                const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                self.canon_keys.appendAssumeCapacity(pv);
            }
        }
    }

    fn store_permanent_row_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
    ) BfsError!void {
        assert(cand.len == self.n);
        const before = self.states.items.len;
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, cand.len);
        for (cand) |v| {
            const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.states.appendAssumeCapacity(pv);
        }
    }

    fn add_edge_from_worker(
        self: *Checker,
        from: u32,
        to: u32,
        ai: i32,
        w: *GeneralWorker,
        row_start: u32,
    ) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        try self.edge_from.append(self.gpa, from);
        try self.edge_to.append(self.gpa, to);
        try self.edge_act.append(self.gpa, ai);
        if (self.has_symmetry()) {
            const raw_t = w.staged_rows.items[row_start..][0..self.n];
            for (raw_t) |v| {
                const kept = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    fn maybe_periodic_live(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const h = self.hooks orelse return null;
        const cb = h.periodic_live_fn orelse return null;
        const hit_distinct = self.count() >= self.next_live_check;
        const hit_gen = self.count() >= 1024 and self.generated >= self.next_live_gen;
        if (!hit_distinct and !hit_gen) return null;
        if (hit_distinct) {
            self.next_live_check = @max(self.next_live_check * 4, @as(u64, self.count()) * 2);
        }
        if (hit_gen) {
            self.next_live_gen = @max(self.next_live_gen * 4, self.generated * 2);
        }
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(self.gpa);
        try self.build_graph(&graph);
        var res: types.CheckResult = .{
            .status = .ok,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = self.count() - @min(self.head, self.count()),
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
        };
        errdefer res.deinit(self.gpa);
        if (try cb(h.ctx, &graph, self.states.items, &res)) {
            return .{ .status = res.status, .periodic_result = res };
        }
        res.deinit(self.gpa);
        return null;
    }

    fn finish_ok(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        if (self.env.possible.items.len > 0) try self.publish_possible();
        if (self.env.live_props.items.len == 0) {
            if (try self.check_postconditions()) |f| return f;
        }
        for (self.env.possible.items, self.possible_hits.items) |p, hits| {
            if (hits > 0) continue;
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "The _POSSIBLE predicate {s} was never satisfied.",
                .{self.env.name_text(p.name)},
            );
            return .{ .status = .assumption, .message = msg };
        }
        return .{ .status = .ok };
    }

    fn publish_possible(self: *Checker) BfsError!void {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        assert(self.env.possible.items.len > 0);
        const env = self.env;
        const p = &env.pool;
        var names: std.ArrayList(intern.StrId) = .empty;
        defer names.deinit(self.gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        defer vals.deinit(self.gpa);
        for (env.possible.items, self.possible_hits.items) |pred, hits| {
            try names.append(self.gpa, pred.name);
            const iv = p.mk_int(@intCast(@min(hits, std.math.maxInt(i64)))) catch {
                return error.OutOfMemory;
            };
            try vals.append(self.gpa, iv);
        }
        const rec = p.mk_record(names.items, vals.items) catch return error.OutOfMemory;
        const kept = p.promote(rec) catch return error.OutOfMemory;
        const key = p.mk_str_text("s:_possible") catch return error.OutOfMemory;
        const kept_key = p.promote(key) catch return error.OutOfMemory;
        const ctx = &env.ctx;
        for (ctx.reg_keys.items, 0..) |rk, i| {
            if (rk == kept_key) {
                ctx.reg_vals.items[i] = kept;
                return;
            }
        }
        try ctx.reg_keys.append(ctx.gpa, kept_key);
        try ctx.reg_vals.append(ctx.gpa, kept);
    }

    fn check_postconditions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const env = self.env;
        for (env.postconditions.items) |p| {
            const ok = env.eval_pred(p, null, null) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const status: types.CheckStatus = if (env.ctx.assert_failed)
                    .assertion
                else
                    .assumption;
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Evaluating postcondition {s} failed.\n{s}",
                    .{ env.name_text(p.name), env.error_text() },
                );
                return .{ .status = status, .message = msg };
            };
            if (!ok) {
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Postcondition {s} is false.",
                    .{env.name_text(p.name)},
                );
                return .{ .status = .assumption, .message = msg };
            }
        }
        return null;
    }

    fn check_possible(
        self: *Checker,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        sid: u32,
        ai: i32,
    ) BfsError!?Failure {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        const env = self.env;
        if (env.possible.items.len == 0) return null;
        for (env.possible.items, env.possible_is_action.items, 0..) |p, is_act, i| {
            if (is_act and nxt == null) continue;
            const ok = if (is_act)
                env.eval_pred(p, cur, nxt)
            else
                env.eval_pred(p, nxt orelse cur, null);
            const hit = ok catch |err| {
                const target = nxt orelse cur;
                return try self.spec_eval_failure(err, "", sid, target, ai);
            };
            if (hit) self.possible_hits.items[i] += 1;
        }
        return null;
    }

    fn assumptions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const r = self.env.check_assumptions() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const fa = r orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(self.gpa);
        try self.location_text(fa.node, &at);
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                self.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer self.gpa.free(prefix);
            var f = try self.eval_failure(error.EvalFailed, prefix, no_parent, null, -1);
            if (f.status == .runtime_error) f.status = .assumption;
            return f;
        }
        assert(!fa.errored);
        const msg = try std.fmt.allocPrint(self.gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }

    fn spec_eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        var f = try self.eval_failure(err, prefix, trace_to, extra, extra_act);
        if (f.status == .runtime_error) {
            const txt = self.env.error_text();
            const keep_255 = std.mem.startsWith(u8, txt, "Stack overflow") or
                std.mem.startsWith(u8, txt, "Attempted to compare the differently-typed model ") or
                std.mem.startsWith(u8, txt, "current state is not a legal state");
            if (!keep_255) {
                f.eval_code = types.eval_code_spec;
            }
        }
        return f;
    }

    /// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
    fn eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const env = self.env;
        var msg: std.ArrayList(u8) = .empty;
        errdefer msg.deinit(self.gpa);
        try msg.appendSlice(self.gpa, prefix);
        try msg.appendSlice(self.gpa, env.error_text());
        if (env.err_node != intern.invalid_id) {
            try msg.appendSlice(self.gpa, "\n(evaluating the expression at ");
            try self.location_text(env.err_node, &msg);
            try msg.append(self.gpa, ')');
        }
        const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .runtime_error;
        assert(msg.items.len >= prefix.len);
        return .{
            .status = status,
            .message = try msg.toOwnedSlice(self.gpa),
            .trace_to = trace_to,
            .extra_row = extra,
            .extra_act = extra_act,
        };
    }

    /// TLC's EC 2111 for an invariant whose evaluation failed on state `at.t`: exit 76, or 75
    /// (with the nested expressions) when the state is outside the model.
    fn invariant_failure(
        self: *Checker,
        err: value.Error,
        p: Pred,
        at: Succ,
        in_model: bool,
    ) BfsError!Failure {
        assert(p.node != invalid);
        assert(at.t.len == self.n);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating invariant {s} failed.\n",
            .{self.env.name_text(p.name)},
        );
        defer self.gpa.free(prefix);
        var f = try self.eval_failure(err, prefix, at.sid, at.t, at.ai);
        if (f.status != .runtime_error) return f;
        f.eval_code = types.eval_code_invariant;
        const err_txt = self.env.error_text();
        const is_cmp_or_eq = std.mem.startsWith(u8, err_txt, "Attempted to compare ") or
            std.mem.startsWith(u8, err_txt, "Attempted to check equality of ");
        const is_override = std.mem.startsWith(
            u8,
            err_txt,
            "Attempted to apply the operator overridden ",
        );
        f.eval_nested = !in_model or (at.sid == no_parent and !is_override) or is_cmp_or_eq;
        // A successor in the model was stored but is not on the queue yet.
        f.queue_adjust = @intFromBool(in_model and at.ai >= 0);
        return f;
    }

    fn initial(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        self.rows.clearRetainingCapacity();
        self.env.eval_init(&self.rows) catch |err| {
            var f = try self.spec_eval_failure(err, "", no_parent, null, -1);
            if (f.status == .runtime_error and
                std.mem.startsWith(u8, self.env.error_text(), "Stack overflow"))
            {
                f.eval_code = types.eval_code_spec;
            }
            return f;
        };
        const n = self.n;
        assert(self.rows.items.len % @max(n, 1) == 0);
        const total = if (n == 0) 0 else self.rows.items.len / n;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.init_generated += 1;
            if (self.depth == 0) self.depth = 1;
            self.sync_stats(1);
            if (try self.initial_one(r)) |f| return f;
        }
        self.perm_memo.clear();
        self.env.reset_scratch();
        return null;
    }

    fn initial_one(self: *Checker, r: []const ValueId) BfsError!?Failure {
        assert(r.len <= std.math.maxInt(u32));
        assert(self.metadata_valid());
        const env = self.env;
        var unseen = true;
        var id: u32 = no_parent;
        const in_model = self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            r,
            null,
        ) catch |err| return try self.spec_eval_failure(err, "", no_parent, r, -1);
        if (in_model) {
            const key = self.fingerprint_full(r, 0) catch |err| {
                return try self.spec_eval_failure(err, "", no_parent, r, -1);
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(r, key) catch |err| {
                    return try self.spec_eval_failure(err, "", no_parent, r, -1);
                }
            else
                self.put_fp(key.fp, self.count(), true) catch |err| {
                    return try self.store_failure("Disk fingerprint store failed", err);
                };
            if (existing) |eid| {
                unseen = false;
                id = eid;
            } else {
                id = self.store_state(r, no_parent, 1, -1, 0, key) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        no_parent,
                        r,
                        -1,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                if (self.record) try self.inits.append(self.gpa, id);
            }
            if (try self.check_possible(r, null, no_parent, -1)) |f| return f;
        }
        if (!unseen) return null;
        return self.initial_checks(id, r);
    }

    fn initial_checks(self: *Checker, id: u32, r: []const ValueId) BfsError!?Failure {
        assert(r.len == self.n);
        assert(self.metadata_valid());
        const env = self.env;
        self.sync_stats(1);
        var which: usize = 0;
        const bad = self.first_false_compiled(
            env.invariants.items,
            env.compiled.invariants,
            r,
            null,
            &which,
            null,
        ) catch |err| {
            const p = env.invariants.items[which];
            const at: Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
            return try self.invariant_failure(err, p, at, true);
        };
        if (bad and !self.opts.continue_on_error) {
            var f = try self.violation(.invariant, env.invariants.items[which], id, r, -1, 0);
            f.initial_violation = true;
            f.violated_inv_idx = @intCast(which);
            return f;
        }
        const bad_p = self.first_false(env.implied_inits.items, r, null, &which) catch |err| {
            return try self.spec_eval_failure(
                err,
                "Evaluating a property failed.\n",
                no_parent,
                r,
                -1,
            );
        };
        if (bad_p and !self.opts.continue_on_error) {
            var f = try self.violation(.property, env.implied_inits.items[which], id, r, -1, 0);
            f.initial_violation = true;
            return f;
        }
        if (self.hooks) |h| {
            if (h.on_init_fn) |cb| {
                if (try cb(h.ctx, id, r, self.states.items, self.n)) |hit| {
                    return try self.temporal_hit_failure(hit, r, -1, true);
                }
            }
        }
        return null;
    }

    fn temporal_hit_failure(
        self: *Checker,
        hit: TemporalHit,
        extra_row: []const ValueId,
        extra_act: i32,
        is_init: bool,
    ) BfsError!Failure {
        assert(extra_row.len == self.n);
        switch (hit) {
            .eval_error => |msg| {
                const is_undef = std.mem.indexOf(
                    u8,
                    msg,
                    "is either undefined or not an operator.",
                ) != null;
                return .{
                    .status = if (is_undef) .config_error else .runtime_error,
                    .message = msg,
                    .eval_code = if (is_undef) 0 else types.eval_code_spec,
                };
            },
            .violated => |v| {
                defer self.gpa.free(v.states);
                defer self.gpa.free(v.actions);
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(self.gpa);
                for (v.states, v.actions, 0..) |st, act, i| {
                    const cur = if (st == no_parent) extra_row else self.row(st);
                    const nxt: ?[]const ValueId = if (i + 1 < v.states.len) blk: {
                        const ns = v.states[i + 1];
                        break :blk if (ns == no_parent) extra_row else self.row(ns);
                    } else null;
                    const step_act = if (st == no_parent) extra_act else act;
                    const prev: ?[]const ValueId = if (self.opts.diff_trace and i > 0) blk: {
                        const ps = v.states[i - 1];
                        break :blk if (ps == no_parent) extra_row else self.row(ps);
                    } else null;
                    try self.trace_state(&out, i + 1, step_act, cur, nxt, prev);
                }
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Temporal property {s} was violated.",
                    .{v.prop_name},
                );
                errdefer self.gpa.free(msg);
                const trace = try out.toOwnedSlice(self.gpa);
                return .{
                    .status = .invariant,
                    .name = v.prop_name,
                    .message = msg,
                    .initial_violation = is_init and v.states.len == 1,
                    .safety_temporal = true,
                    .custom_trace = trace,
                };
            },
        }
    }

    fn violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        id: u32,
        r: []const ValueId,
        act: i32,
        adjust: u64,
    ) BfsError!Failure {
        assert(p.node != invalid);
        const name = try self.gpa.dupe(u8, self.env.name_text(p.name));
        errdefer self.gpa.free(name);
        const what: []const u8 = switch (status) {
            .invariant => "Invariant",
            .action_property => "Action property",
            else => "Property",
        };
        const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, name });
        assert(msg.len > 0);
        if (id != no_parent) return .{
            .status = status,
            .name = name,
            .message = msg,
            .trace_to = id,
            .queue_adjust = adjust,
        };
        return .{
            .status = status,
            .name = name,
            .message = msg,
            .extra_row = r,
            .extra_act = act,
            .queue_adjust = adjust,
        };
    }

    /// Generates and checks the successors of state `sid` (at level `lvl`).
    fn expand(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(sid < self.count());
        assert(sid < level_end and level_end <= self.count());
        if (self.por_plan.active()) return self.expand_por(sid, lvl, level_end);
        const n = self.n;
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        var cur = self.row(sid);
        if (self.frontier == null) {
            try self.expand_row.resize(self.gpa, n);
            @memcpy(self.expand_row.items, cur);
            cur = self.expand_row.items;
        }
        self.expand_actions(cur) catch |err| {
            return try self.spec_eval_failure(err, "", sid, null, -1);
        };
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const step: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor(step, @intCast(k), &fresh)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    const PorC3Result = union(enum) { pass, fail_c3, failure: Failure };

    fn check_por_c3(
        self: *Checker,
        sid: u32,
        lvl: u32,
        level_end: u32,
        cur: []const ValueId,
    ) BfsError!PorC3Result {
        assert(self.por_plan.active());
        assert(self.acts.items.len > 0);
        const n = self.n;
        self.por_keys.clearRetainingCapacity();
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            const key = self.fingerprint_succ(x) catch |err| {
                return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(t, key) catch |err| {
                    return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
                }
            else
                self.fps.get(key.fp);
            if (existing != null and existing.? < level_end) return .fail_c3;
            try self.por_keys.append(self.gpa, key);
        }
        return .pass;
    }

    fn commit_por_ample(
        self: *Checker,
        sid: u32,
        lvl: u32,
        level_end: u32,
        cur: []const ValueId,
    ) BfsError!?Failure {
        assert(self.por_plan.active());
        assert(self.por_keys.items.len == self.acts.items.len);
        const n = self.n;
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const key = self.por_keys.items[k];
            self.generated += 1;
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(t, key) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, t, ai);
                }
            else
                try self.fps.put(self.gpa, key.fp, self.count());
            var unseen = true;
            var id: u32 = no_parent;
            if (existing) |eid| {
                assert(eid >= level_end);
                unseen = false;
                id = eid;
            } else {
                const ord = self.por_ords.items[k];
                id = self.store_state(t, sid, lvl + 1, ai, ord, key) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        sid,
                        t,
                        ai,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                fresh += 1;
            }
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor_checks(x, id, true, unseen)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    fn expand_por(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(self.por_plan.active());
        assert(sid < level_end and level_end <= self.count());
        const n = self.n;
        var cur = self.row(sid);
        if (self.frontier == null) {
            try self.expand_row.resize(self.gpa, n);
            @memcpy(self.expand_row.items, cur);
            cur = self.expand_row.items;
        }
        for (self.por_plan.ample_order) |comp_idx| {
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            self.por_ords.clearRetainingCapacity();
            for (self.por_plan.component_actions(comp_idx)) |ai| {
                self.expand_one_action(ai, cur, true) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, null, -1);
                };
            }
            if (self.acts.items.len == 0) continue;
            switch (try self.check_por_c3(sid, lvl, level_end, cur)) {
                .pass => {
                    self.por_ample_commits += 1;
                    return self.commit_por_ample(sid, lvl, level_end, cur);
                },
                .fail_c3 => {},
                .failure => |f| return f,
            }
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        for (self.env.actions.items, 0..) |_, ai| {
            self.expand_one_action(@intCast(ai), cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor(x, self.por_ords.items[k], &fresh)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    fn expand_one_action(
        self: *Checker,
        ai: u32,
        cur: []const ValueId,
        record_ords: bool,
    ) value.Error!void {
        assert(cur.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        const cm = &env.compiled;
        const ca = cm.actions[ai];
        const before = self.acts.items.len;
        if (ca.index_var != general_ir.invalid_u16) {
            if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        var handled = false;
        if (ca.fast_body_entry != general_ir.invalid_pc) {
            const ar = try self.vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                self.n,
                &self.rows,
                &self.acts,
                ai,
            );
            handled = ar == .done;
        } else if (ca.guard_entry != general_ir.invalid_pc) {
            const gr = try self.vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
        }
        if (!handled) try env.eval_next_one(ai, cur, &self.rows, &self.acts);
        if (record_ords) {
            const added = self.acts.items.len - before;
            try self.por_ords.ensureUnusedCapacity(self.gpa, added);
            for (0..added) |ord| self.por_ords.appendAssumeCapacity(@intCast(ord));
        }
    }

    /// Expands all actions from `cur` using `CompiledModel` fast paths with exact AST fallback.
    fn expand_actions(self: *Checker, cur: []const ValueId) value.Error!void {
        assert(cur.len == self.n);
        const env = self.env;
        assert(env.compiled.actions.len == env.actions.items.len);
        for (env.actions.items, 0..) |_, ai| {
            try self.expand_one_action(@intCast(ai), cur, false);
        }
    }

    /// One generated successor `t` (by action `ai`) of state `sid` (`s`, at level `lvl`).
    const Succ = struct {
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    };

    fn successor(
        self: *Checker,
        x: Succ,
        ordinal: u32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(x.lvl >= 1);
        const env = self.env;
        self.sync_stats(x.lvl + 1);
        var in_model = self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            x.t,
            null,
        ) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        self.sync_stats(x.lvl);
        if (in_model) in_model = self.all_hold_compiled(
            env.action_constraints.items,
            env.compiled.action_constraints,
            x.s,
            x.t,
        ) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        self.sync_stats(x.lvl + 1);
        var unseen = true;
        var id: u32 = no_parent;
        if (in_model) {
            const key = self.fingerprint_succ(x) catch |err| {
                return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(x.t, key) catch |err| {
                    return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
                }
            else
                self.put_fp(key.fp, self.count(), true) catch |err| {
                    return try self.store_failure("Disk fingerprint store failed", err);
                };
            if (existing) |eid| {
                unseen = false;
                id = eid;
            } else {
                const stored = self.store_state(x.t, x.sid, x.lvl + 1, x.ai, ordinal, key);
                id = stored catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        x.sid,
                        x.t,
                        x.ai,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                fresh.* += 1;
            }
            if (self.record) try self.add_edge(x.sid, id, x.ai, x.t);
            self.sync_stats(x.lvl + 1);
            if (try self.check_possible(x.s, x.t, x.sid, x.ai)) |f| return f;
        }
        return self.successor_checks(x, id, in_model, unseen);
    }

    /// Invariants on a successor not seen before (also outside the constraint), then the
    /// action properties on the step, then on-the-fly safety temporal monitors.
    fn successor_checks(
        self: *Checker,
        x: Succ,
        id: u32,
        in_model: bool,
        unseen: bool,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        const env = self.env;
        var which: usize = 0;
        if (unseen) {
            self.sync_stats(x.lvl + 1);
            const pins_act: ?general_ir.CompiledAction = if (!self.opts.continue_on_error and
                x.ai >= 0 and @as(usize, @intCast(x.ai)) < env.compiled.actions.len)
                env.compiled.actions[@intCast(x.ai)]
            else
                null;
            const bad = self.first_false_compiled(
                env.invariants.items,
                env.compiled.invariants,
                x.t,
                null,
                &which,
                pins_act,
            ) catch |err| {
                const p = env.invariants.items[which];
                return try self.invariant_failure(err, p, x, in_model);
            };
            const inv = env.invariants.items;
            if (bad and !self.opts.continue_on_error) {
                var f = try self.violation_at(
                    .invariant,
                    inv[which],
                    x.sid,
                    id,
                    x.t,
                    x.ai,
                    in_model,
                );
                f.violated_inv_idx = @intCast(which);
                return f;
            }
        }
        self.sync_stats(x.lvl);
        const bad = self.first_false_compiled(
            env.implied_actions.items,
            env.compiled.implied_actions,
            x.s,
            x.t,
            &which,
            null,
        ) catch |err| {
            const what = "Evaluating an action property failed.\n";
            return try self.spec_eval_failure(err, what, x.sid, x.t, x.ai);
        };
        if (bad and !self.opts.continue_on_error) {
            const p = env.implied_actions.items[which];
            return try self.violation_at(
                .action_property,
                p,
                x.sid,
                id,
                x.t,
                x.ai,
                in_model and unseen,
            );
        }
        return self.check_step_hooks(x, id);
    }

    fn check_step_hooks(self: *Checker, x: Succ, id: u32) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        const h = self.hooks orelse return null;
        const cb = h.on_step_fn orelse return null;
        if (try cb(h.ctx, x.sid, id, x.t, x.ai, self.states.items, self.n)) |hit| {
            if (!self.opts.continue_on_error) {
                return try self.temporal_hit_failure(hit, x.t, x.ai, false);
            }
            switch (hit) {
                .violated => |v| {
                    self.gpa.free(v.prop_name);
                    self.gpa.free(v.states);
                    self.gpa.free(v.actions);
                },
                .eval_error => |m| self.gpa.free(m),
            }
        }
        return null;
    }

    /// A violation found on successor `t` of `sid`: the trace ends with `t`.
    fn violation_at(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        id: u32,
        t: []const ValueId,
        ai: i32,
        adjust: bool,
    ) BfsError!Failure {
        var f = try self.violation(status, p, no_parent, t, ai, @intFromBool(adjust));
        f.trace_to = sid;
        f.extra_row = t;
        f.extra_act = ai;
        assert(f.extra_row != null);
        assert(id == no_parent or id < self.count());
        return f;
    }

    fn add_edge(self: *Checker, from: u32, to: u32, ai: i32, raw_t: []const ValueId) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        try self.edge_from.append(self.gpa, from);
        try self.edge_to.append(self.gpa, to);
        try self.edge_act.append(self.gpa, ai);
        if (self.has_symmetry()) {
            assert(raw_t.len == self.n);
            const allow_lazy = self.env.view != null;
            for (raw_t) |v| {
                const kept = (if (allow_lazy)
                    self.env.pool.promote_keep_lazy(v)
                else
                    self.env.pool.promote(v)) catch return error.OutOfMemory;
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    // ---------------------------------------------------------------- results

    fn record_outdegree(self: *Checker, fresh: u32) BfsError!void {
        assert(self.outdeg_count < self.head);
        assert(fresh <= self.count());
        if (fresh >= self.outdeg.items.len) {
            const old = self.outdeg.items.len;
            try self.outdeg.resize(self.gpa, @as(usize, fresh) + 1);
            @memset(self.outdeg.items[old..], 0);
        }
        self.outdeg.items[fresh] += 1;
        self.outdeg_count += 1;
        self.outdeg_sum += fresh;
    }

    fn outdegree(self: *const Checker) types.OutdegreeStats {
        assert(self.outdeg_count <= self.head);
        if (self.outdeg_count == 0) return .{};
        const counts = self.outdeg.items;
        assert(counts[counts.len - 1] > 0);
        const expanded: u64 = self.outdeg_count;
        const rank = (expanded * 95 + 99) / 100;
        var min: ?u32 = null;
        var scanned: u64 = 0;
        for (counts, 0..) |frequency, degree| {
            if (frequency == 0) continue;
            if (min == null) min = @intCast(degree);
            scanned += frequency;
            if (scanned >= rank) return .{
                .min = min.?,
                .avg = @intCast((self.outdeg_sum * 2 + expanded) / (2 * expanded)),
                .p95 = @intCast(degree),
                .max = @intCast(counts.len - 1),
            };
        }
        unreachable;
    }

    fn result(self: *Checker, f: Failure) BfsError!types.CheckResult {
        assert(self.metadata_valid());
        if (f.periodic_result) |pr| return pr;
        const queue: u64 = self.count() - @min(self.head, self.count());
        var r: types.CheckResult = .{
            .status = f.status,
            .violated_name = f.name,
            .message = f.message,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = queue -| f.queue_adjust,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
            .eval_code = f.eval_code,
            .eval_nested = f.eval_nested,
            .initial_violation = f.initial_violation,
            .safety_temporal = f.safety_temporal,
            .trace_text = f.custom_trace,
            .por_active = self.por_plan.active(),
            .por_fallback_reason = if (!self.por_plan.active() and self.opts.por)
                self.por_plan.fallback_reason
            else
                null,
            .por_components = if (self.por_plan.active())
                @intCast(self.por_plan.components.len)
            else
                0,
            .por_invisible = if (self.por_plan.active())
                @intCast(self.por_plan.ample_order.len)
            else
                0,
            .por_ample_commits = self.por_ample_commits,
        };
        errdefer r.deinit(self.gpa);
        if (r.trace_text == null and (f.trace_to != no_parent or f.extra_row != null)) {
            r.trace_text = self.trace_text(f) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                if (r.violated_name) |s| self.gpa.free(s);
                if (r.message) |s| self.gpa.free(s);
                r.violated_name = null;
                r.status = .runtime_error;
                r.message = try std.fmt.allocPrint(
                    self.gpa,
                    "Disk trace read failed: {s}.",
                    .{@errorName(err)},
                );
                return r;
            };
        }
        assert(r.distinct == self.count());
        return r;
    }

    const TraceStep = struct {
        sid: u32,
        ordinal: u32,
        step_act: u16,
    };

    fn trace_text(self: *Checker, f: Failure) disk_store.StoreError![]const u8 {
        assert(self.metadata_valid());
        var steps: std.ArrayList(TraceStep) = .empty;
        defer steps.deinit(self.gpa);
        var i = f.trace_to;
        while (i != no_parent) {
            const rec = try self.get_trace_rec(i);
            try steps.append(self.gpa, .{
                .sid = i,
                .ordinal = rec.ordinal,
                .step_act = rec.step_act,
            });
            i = rec.parent;
        }
        std.mem.reverse(TraceStep, steps.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        const total = steps.items.len + @intFromBool(f.extra_row != null);
        assert(steps.items.len <= self.depth);
        if (self.frontier != null and steps.items.len > 0) {
            try self.trace_replay(&out, steps.items, f);
        } else {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(self.gpa);
            try ids.ensureTotalCapacity(self.gpa, steps.items.len);
            for (steps.items) |st| ids.appendAssumeCapacity(st.sid);
            if (self.por_plan.active() and (f.status == .invariant or f.status == .deadlock)) {
                try self.verify_retained_por_trace(ids.items, f);
            }
            for (ids.items, 0..) |sid, k| {
                const prev_row: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                    self.row(ids.items[k - 1])
                else
                    null;
                const next_row: ?[]const ValueId = if (k + 1 < ids.items.len)
                    self.row(ids.items[k + 1])
                else
                    f.extra_row;
                try self.trace_state(
                    &out,
                    k + 1,
                    self.act.items[sid],
                    self.row(sid),
                    next_row,
                    prev_row,
                );
            }
            if (f.extra_row) |t| {
                const prev_extra: ?[]const ValueId = if (self.opts.diff_trace and ids.items.len > 0)
                    self.row(ids.items[ids.items.len - 1])
                else
                    null;
                try self.trace_state(&out, total, f.extra_act, t, null, prev_extra);
            }
        }
        assert(total >= 1);
        return out.toOwnedSlice(self.gpa);
    }

    fn verify_retained_por_trace(self: *Checker, ids: []const u32, f: Failure) BfsError!void {
        assert(self.por_plan.active());
        assert(f.status == .invariant or f.status == .deadlock);
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const total = ids.len + @intFromBool(f.extra_row != null);
        try path.ensureTotalCapacity(self.gpa, total * self.n);
        for (ids) |sid| path.appendSliceAssumeCapacity(self.row(sid));
        if (f.extra_row) |extra| {
            for (extra) |v| {
                const pv = self.env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                path.appendAssumeCapacity(pv);
            }
        }
        try por.verify_counterexample_trace(self.env, path.items, f.status, f.violated_inv_idx);
    }

    fn trace_replay(
        self: *Checker,
        out: *std.ArrayList(u8),
        steps: []const TraceStep,
        f: Failure,
    ) BfsError!void {
        assert(steps[0].sid < self.init_distinct);
        assert(self.frontier != null);
        const env = self.env;
        const extra = f.extra_row;
        const start = @as(usize, steps[0].sid) * self.n;
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const extra_cnt: usize = @intFromBool(extra != null);
        const total_vals = std.math.mul(usize, steps.len + extra_cnt, self.n) catch
            return error.OutOfMemory;
        try path.ensureTotalCapacity(self.gpa, total_vals);
        path.appendSliceAssumeCapacity(self.states.items[start..][0..self.n]);
        var extra_perm: std.ArrayList(ValueId) = .empty;
        defer extra_perm.deinit(self.gpa);
        const want_verify = self.por_plan.active() and
            (f.status == .invariant or f.status == .deadlock);
        if (want_verify and extra != null) {
            try extra_perm.ensureTotalCapacity(self.gpa, self.n);
            for (extra.?) |v| {
                const pv = env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                extra_perm.appendAssumeCapacity(pv);
            }
        }
        var actions: std.ArrayList(i32) = .empty;
        defer actions.deinit(self.gpa);
        try actions.ensureTotalCapacity(self.gpa, steps.len);
        actions.appendAssumeCapacity(-1);
        // Keep the original expansion alive for a failing successor outside the stored path.
        var bindings: ReplayBindings = .{};
        defer bindings.deinit(self.gpa);
        if (env.alias != null and extra != null) try bindings.save(self.gpa, env);
        var replay_arena: ValueArena = .{};
        std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
        {
            defer {
                env.reset_scratch();
                std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
                bindings.restore(env);
                Frontier.release_arena(&replay_arena, env.gpa);
            }
            env.reset_scratch();
            try self.trace_replay_steps(steps, &path, &actions);
        }
        try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
        if (want_verify) {
            path.appendSliceAssumeCapacity(extra_perm.items);
            try por.verify_counterexample_trace(env, path.items, f.status, f.violated_inv_idx);
        }
    }

    fn emit_replayed_trace(
        self: *Checker,
        out: *std.ArrayList(u8),
        step_len: usize,
        path_items: []const ValueId,
        action_items: []const i32,
        f: Failure,
    ) BfsError!void {
        assert(step_len == action_items.len and step_len > 0);
        assert(path_items.len >= step_len * self.n);
        for (action_items, 0..) |action, k| {
            const cur = path_items[k * self.n ..][0..self.n];
            const prev: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                path_items[(k - 1) * self.n ..][0..self.n]
            else
                null;
            const next = if (k + 1 < step_len)
                path_items[(k + 1) * self.n ..][0..self.n]
            else
                f.extra_row;
            try self.trace_state(out, k + 1, action, cur, next, prev);
        }
        if (f.extra_row) |t| {
            const prev_extra: ?[]const ValueId = if (self.opts.diff_trace)
                path_items[(step_len - 1) * self.n ..][0..self.n]
            else
                null;
            try self.trace_state(out, step_len + 1, f.extra_act, t, null, prev_extra);
        }
    }

    fn trace_replay_steps(
        self: *Checker,
        steps: []const TraceStep,
        path: *std.ArrayList(ValueId),
        actions: *std.ArrayList(i32),
    ) BfsError!void {
        assert(steps.len > 0);
        assert(path.items.len == self.n);
        const env = self.env;
        var rows: std.ArrayList(ValueId) = .empty;
        var acts: std.ArrayList(u32) = .empty;
        defer rows.deinit(env.gpa);
        defer acts.deinit(env.gpa);
        for (steps[1..], 0..) |st, k| {
            const cur = path.items[k * self.n ..][0..self.n];
            rows.clearRetainingCapacity();
            acts.clearRetainingCapacity();
            if (self.por_plan.active()) {
                env.eval_next_one(st.step_act, cur, &rows, &acts) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => @panic("Next failed while replaying a counterexample"),
                };
            } else {
                env.eval_next(cur, &rows, &acts) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => @panic("Next failed while replaying a counterexample"),
                };
            }
            const ordinal = st.ordinal;
            if (ordinal >= acts.items.len) @panic("Missing successor while replaying a trace");
            const next = rows.items[@as(usize, ordinal) * self.n ..][0..self.n];
            for (next) |v| path.appendAssumeCapacity(env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => @panic("Could not store a replayed counterexample state"),
            });
            actions.appendAssumeCapacity(@intCast(acts.items[ordinal]));
            env.reset_scratch();
        }
    }

    fn trace_state(
        self: *Checker,
        out: *std.ArrayList(u8),
        num: usize,
        act: i32,
        r: []const ValueId,
        nxt: ?[]const ValueId,
        prev: ?[]const ValueId,
    ) BfsError!void {
        assert(num >= 1);
        assert(r.len == self.n);
        const env = self.env;
        if (num > 1) try out.append(self.gpa, '\n');
        try out.print(self.gpa, "State {d}: ", .{num});
        if (act < 0) {
            try out.appendSlice(self.gpa, "<Initial predicate>\n");
        } else {
            const a = env.actions.items[@intCast(act)];
            try out.print(self.gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
            try self.location_text(a.node, out);
            try out.appendSlice(self.gpa, ">\n");
        }
        if (env.alias) |al| {
            if (self.alias_text(out, al, r, nxt)) {
                return;
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        }
        if (prev) |pr| return self.trace_diff_vars(out, r, pr);
        for (env.vars.items, 0..) |v, k| {
            if (self.n > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(v)});
            try self.format_trace_value(r[k], out);
            try out.append(self.gpa, '\n');
        }
        assert(out.items.len > 0);
    }

    fn trace_diff_vars(
        self: *Checker,
        out: *std.ArrayList(u8),
        r: []const ValueId,
        pr: []const ValueId,
    ) BfsError!void {
        assert(r.len == self.n and pr.len == self.n);
        const env = self.env;
        var changed: usize = 0;
        for (r, pr) |rv, pv| {
            const same = rv == pv or (env.pool.value_eq(rv, pv) catch false);
            if (!same) changed += 1;
        }
        if (changed == 0) {
            try out.appendSlice(self.gpa, "(unchanged)\n");
            return;
        }
        for (env.vars.items, 0..) |v, k| {
            const same = r[k] == pr[k] or (env.pool.value_eq(r[k], pr[k]) catch false);
            if (same) continue;
            if (changed > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(v)});
            try self.format_trace_value(r[k], out);
            try out.append(self.gpa, '\n');
        }
        assert(out.items.len > 0);
    }

    fn location_text(self: *Checker, node: ast.NodeId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(env.frozen);
        assert(env.store.locs.items.len == env.store.nodes.items.len);
        if (node == invalid or node >= env.store.locs.items.len) return;
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.loc_text(node, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.loc_text(node, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    fn format_trace_value(self: *Checker, id: ValueId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(id != none);
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.pool.format_value(id, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.pool.format_value(id, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    /// With an ALIAS, a trace state prints the fields of the alias record instead.
    fn alias_text(
        self: *Checker,
        out: *std.ArrayList(u8),
        al: Pred,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!void {
        assert(r.len == self.n);
        const env = self.env;
        const rec = try env.eval_value(al, r, nxt orelse r);
        const p = &env.pool;
        if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
        var k: u32 = 0;
        while (k < p.fcn_len(rec)) : (k += 1) {
            if (p.fcn_len(rec) > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
            try self.format_trace_value(p.fcn_val_at(rec, k), out);
            try out.append(self.gpa, '\n');
        }
        assert(k == p.fcn_len(rec));
    }

    fn build_graph(self: *Checker, g: *types.CsrGraph) BfsError!void {
        assert(self.record);
        assert(self.frontier == null);
        const n = self.count();
        if (n == 0) {
            g.* = types.CsrGraph.init_empty();
            return;
        }
        const e: u32 = @intCast(self.edge_to.items.len);
        const init_indices = try self.gpa.dupe(u32, self.inits.items);
        errdefer self.gpa.free(init_indices);
        const offsets = try self.gpa.alloc(u32, n + 1);
        errdefer self.gpa.free(offsets);
        const edges = try self.gpa.dupe(u32, self.edge_to.items);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.gpa.dupe(i32, self.edge_act.items);
        errdefer self.gpa.free(edge_acts);
        const parent = try self.gpa.dupe(u32, self.parent.items);
        errdefer self.gpa.free(parent);
        const level = try self.gpa.dupe(u32, self.level.items);
        errdefer self.gpa.free(level);
        const in_act = try self.gpa.dupe(i32, self.act.items);
        errdefer self.gpa.free(in_act);
        const empty_u32: []u32 = &.{};
        const sym_rows = if (self.edge_raw_rows.items.len > 0)
            try self.gpa.dupe(u32, self.edge_raw_rows.items)
        else
            empty_u32;
        var graph: types.CsrGraph = .{
            .state_count = n,
            .init_indices = init_indices,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .sym_succ_rows = sym_rows,
        };
        @memset(graph.offsets, 0);
        for (self.edge_from.items) |from| graph.offsets[from + 1] += 1;
        var k: u32 = 0;
        while (k < n) : (k += 1) graph.offsets[k + 1] += graph.offsets[k];
        assert(graph.offsets[n] == e);
        graph.validate();
        g.* = graph;
    }
};

/// Runs the general breadth-first search. Evaluation errors are reported in the result (status
/// `runtime_error` or `assertion`); only running out of memory is returned as an error.
/// With `graph`, the reachable state graph is also returned (in-model edges, in generation order).
pub fn run_general_bfs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    return run_general_bfs_with_rows(gpa, env, opts, graph, null);
}

/// `run_general_bfs`, and with `out_rows` the stored state rows (`var_count` permanent values
/// per state, state `k` at `k * var_count`; the states of `graph`) are appended to it, so the
/// temporal check needs no second expansion.
pub fn run_general_bfs_with_rows(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
) BfsError!types.CheckResult {
    return run_general_bfs_ext(gpa, env, opts, graph, out_rows, null);
}

pub fn run_general_bfs_ext(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (out_rows) |rows| assert(rows.items.len == 0);
    const record = opts.record_graph or graph != null;
    var ck = try Checker.init(gpa, env, opts, record, record or out_rows != null, hooks);
    defer ck.deinit();
    defer if (env.drivers.items.len == 0) env.reset_scratch();
    const f = try ck.run();
    var r = try ck.result(f);
    errdefer r.deinit(gpa);
    r.used_bitpack = false;
    if (out_rows) |rows| {
        // Stored rows are promoted (permanent), so they outlive the scratch resets below.
        try rows.appendSlice(gpa, ck.states.items);
        assert(rows.items.len == @as(usize, ck.count()) * ck.n);
    }
    errdefer if (out_rows) |rows| rows.clearRetainingCapacity();
    if (graph) |g| try ck.build_graph(g);
    assert(r.generated >= r.distinct or r.status != .ok);
    return r;
}

// ==================================================================== tests

const testing = std.testing;
const TestBuilder = eval.TestBuilder;
const invalid = intern.invalid_id;

const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    started: bool,

    fn init(self: *Model) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        ast.AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        self.started = false;
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    fn start(self: *Model, root: ast.ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.started);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            return err;
        };
        self.started = true;
    }

    fn deinit(self: *Model) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    fn check(self: *Model, opts: types.CheckOptions) !types.CheckResult {
        assert(self.started);
        assert(self.env.frozen);
        return run_general_bfs(testing.allocator, &self.env, opts, null);
    }
};

fn fcn_apply(b: TestBuilder, f: ast.NodeId, arg: ast.NodeId) ast.NodeId {
    assert(f != invalid);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    return b.n(.{ .fcn_apply = .{ .fcn = f, .args = b.nodes(&.{arg}) } });
}

/// Load(c) and Save(c) of the Store model.
fn store_actions(b: TestBuilder) [2]ast.DefId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(b.store.defs.items.len < invalid);
    const load = b.def("Load", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("load") }),
        b.op(.eq, &.{ b.primed("read"), b.except1(b.id("read"), &.{b.id("c")}, b.id("memory")) }),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("save")) }),
            b.op(.unchanged, &.{b.id("memory")}),
        }),
    }));
    const save = b.def("Save", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("save") }),
        b.op(
            .eq,
            &.{
                b.primed("memory"),
                b.op(.add, &.{ fcn_apply(b, b.id("read"), b.id("c")), b.int(1) }),
            },
        ),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("done")) }),
            b.op(.unchanged, &.{b.id("read")}),
        }),
    }));
    return .{ load, save };
}

/// fasttlc's examples/Store.tla: two concurrent load/save calls lose an update.
fn build_store(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(m.cfg.invariants.items.len == 0);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    const calls = b.def("Calls", &.{}, b.op(.set_enum, &.{ b.str("a"), b.str("b") }));
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.eq, &.{ b.id("memory"), b.int(0) }),
        b.op(.eq, &.{ b.id("read"), b.fcn("c", b.id("Calls"), b.int(0)) }),
        b.op(.eq, &.{ b.id("pc"), b.fcn("c", b.id("Calls"), b.str("load")) }),
    }));
    const load, const save = store_actions(b);
    const next = b.def("Next", &.{}, b.quant(false, "c", b.id("Calls"), b.op(.or_op, &.{
        b.app("Load", &.{b.id("c")}),
        b.app("Save", &.{b.id("c")}),
    })));
    const all_done = b.quant(
        true,
        "c",
        b.id("Calls"),
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("done") }),
    );
    const inv = b.def(
        "NoLostUpdates",
        &.{},
        b.op(.imp, &.{ all_done, b.op(.eq, &.{ b.id("memory"), b.int(2) }) }),
    );
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.invariants.append(testing.allocator, b.s("NoLostUpdates"));
    m.cfg.check_deadlock = false;
    return b.module(
        "Store",
        &.{"Naturals"},
        &.{ "memory", "read", "pc" },
        &.{},
        &.{ calls, init, load, save, next, inv },
    );
}

test "FpSet128 stores, finds, grows and handles zero fingerprints without remapping" {
    var s = try FpSet128.init(testing.allocator, 16);
    defer s.deinit(testing.allocator);
    var k: u32 = 0;
    while (k < 1000) : (k += 1) {
        const fp: value.Fp128 = .{ .lo = mix64(k + 1), .hi = mix64_b(k + 1) };
        try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, fp, k));
    }
    const fp8: value.Fp128 = .{ .lo = mix64(8), .hi = mix64_b(8) };
    const fp1000: value.Fp128 = .{ .lo = mix64(1000), .hi = mix64_b(1000) };
    const fp5000: value.Fp128 = .{ .lo = mix64(5000), .hi = mix64_b(5000) };
    try testing.expectEqual(@as(?u32, 7), try s.put(testing.allocator, fp8, 99));
    try testing.expectEqual(@as(?u32, 999), s.get(fp1000));
    try testing.expectEqual(@as(?u32, null), s.get(fp5000));
    try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, .zero, 1));
    try testing.expectEqual(@as(?u32, 1), s.get(.zero));
    // Verify insert_new + ProbeIter returns all colliding entries.
    try s.insert_new(testing.allocator, .zero, 42);
    try s.insert_new(testing.allocator, .zero, 99);
    var seen_zero: u32 = 0;
    var it = s.probe(.zero);
    while (it.next()) |id| {
        if (id == 1 or id == 42 or id == 99) seen_zero += 1;
    }
    try testing.expectEqual(@as(u32, 3), seen_zero);
}

test "Store: lost update found with 13 generated, 12 distinct, depth 5" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try testing.expectEqual(@as(u64, 13), r.generated);
    try testing.expectEqual(@as(u64, 12), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 3), r.queue);
    try testing.expectEqual(@as(u64, 1), r.init_generated);
    const want =
        \\State 1: <Initial predicate>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "load", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 2: <Load("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 3: <Load("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "save"]
        \\/\ memory = 0
        \\
        \\State 4: <Save("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "save"]
        \\/\ memory = 1
        \\
        \\State 5: <Save("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "done"]
        \\/\ memory = 1
        \\
    ;
    try testing.expectEqualStrings(want, r.trace_text.?);
}

test "Store without the invariant: full state space, deadlock, outdegree, graph" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    m.cfg.invariants.clearRetainingCapacity();
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // fasttlc: 15 generated, 13 distinct, depth 5, outdegree avg 1 (min 0, max 2, p95 2)
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 15), r.generated);
    try testing.expectEqual(@as(u64, 13), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 0), r.queue);
    try testing.expectEqual(
        types.OutdegreeStats{ .min = 0, .avg = 1, .p95 = 2, .max = 2 },
        r.outdegree,
    );
    m.env.check_deadlock = true;
    var g = types.CsrGraph.init_empty();
    defer g.deinit(testing.allocator);
    var r2 = try run_general_bfs(testing.allocator, &m.env, .{}, &g);
    defer r2.deinit(testing.allocator);
    // fasttlc: deadlock after Load("a"), Save("a"), Load("b"), Save("b"); 15 / 13, 2 on queue
    try testing.expectEqual(types.CheckStatus.deadlock, r2.status);
    try testing.expectEqual(@as(u64, 15), r2.generated);
    try testing.expectEqual(@as(u64, 13), r2.distinct);
    try testing.expectEqual(@as(u64, 2), r2.queue);
    try testing.expectEqual(r2.distinct, g.state_count);
    const tr = r2.trace_text.?;
    const order = [_][]const u8{ "<Load(\"a\")", "<Save(\"a\")", "<Load(\"b\")", "<Save(\"b\")" };
    var at: usize = 0;
    for (order) |needle| {
        const i = std.mem.indexOfPos(u8, tr, at, needle) orelse return error.TestUnexpectedResult;
        at = i + needle.len;
    }
}

test "CONSTRAINT bounds the search but invariants still see rejected states" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
    );
    const cons = b.def("Small", &.{}, b.op(.lt, &.{ b.id("x"), b.int(3) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(4) }));
    const root = b.module("C", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, cons, inv });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.constraints.append(testing.allocator, b.s("Small"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored; x = 3 is generated from 2 but outside the constraint
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
    m.cfg.invariants.clearRetainingCapacity();
    m.env.invariants.items[0].node = b.op(.lt, &.{ b.id("x"), b.int(3) });
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.generated);
}

test "runtime errors and assertion failures carry a trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(1) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(
            .eq,
            &.{
                b.primed("x"),
                b.op(.div_floor, &.{ b.int(1), b.op(.sub, &.{ b.id("x"), b.int(1) }) }),
            },
        ),
    );
    const root = b.module("E", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expect(
        std.mem.indexOf(u8, r.message.?, "The second argument of \\div is 0.") != null,
    );
    try testing.expect(
        std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\nx = 1\n"),
    );
}

/// s grows by one model value of P per step (SPECIFICATION, CONSTANT P = {p1, p2, p3}).
fn build_sym(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(m.cfg.constants.items.len == 0);
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("s"), b.op(.set_enum, &.{}) }));
    const grow = b.op(.and_op, &.{
        b.op(.not_in_set, &.{ b.id("p"), b.id("s") }),
        b.op(.eq, &.{ b.primed("s"), b.op(.cup, &.{ b.id("s"), b.op(.set_enum, &.{b.id("p")}) }) }),
    });
    const next = b.def("Next", &.{}, b.quant(false, "p", b.id("P"), grow));
    const spec = b.def("Spec", &.{}, b.op(.and_op, &.{
        b.id("Init"),
        b.op(.always, &.{b.op(.box_act, &.{ b.id("Next"), b.id("s") })}),
    }));
    const perms = b.def("Perms", &.{}, b.app("Permutations", &.{b.id("P")}));
    const view = b.def("View", &.{}, b.app("Cardinality", &.{b.id("s")}));
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for ([_][]const u8{ "p1", "p2", "p3" }) |name| {
        try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(name) });
    }
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s("P"),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = 3 },
    });
    m.cfg.spec_name = b.s("Spec");
    m.cfg.check_deadlock = false;
    const ds = &.{ init, next, spec, perms, view };
    return b.module("Sym", &.{ "Naturals", "FiniteSets", "TLC" }, &.{"s"}, &.{"P"}, ds);
}

const SymVariant = enum { plain, symmetry, view };

fn expect_sym(variant: SymVariant, generated: u64, distinct: u64) !void {
    assert(generated >= distinct);
    assert(distinct > 0);
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_sym(b, &m);
    if (variant == .symmetry) m.cfg.symmetry = b.s("Perms");
    if (variant == .view) m.cfg.view = b.s("View");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqual(@as(u64, 1), r.init_distinct);
}

test "SPECIFICATION, model-value constants, SYMMETRY and VIEW match fasttlc" {
    // fasttlc: 13 generated / 8 distinct / depth 4; with SYMMETRY or VIEW: 7 / 4 / 4
    try expect_sym(.plain, 13, 8);
    try expect_sym(.symmetry, 7, 4);
    try expect_sym(.view, 7, 4);
}

test "ACTION_CONSTRAINT prunes steps and ALIAS rewrites the trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const step = b.op(.add, &.{ b.id("x"), b.int(1) });
    const next = b.def("Next", &.{}, b.op(.eq, &.{ b.primed("x"), step }));
    const small = b.def("SmallStep", &.{}, b.op(.lt, &.{ b.primed("x"), b.int(4) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(2) }));
    const field_list = [_]ast.FieldNode{
        .{ .name = b.s("x"), .node = b.id("x") },
        .{ .name = b.s("nx"), .node = b.primed("x") },
    };
    const nodes = &m.store.field_nodes;
    const fields = try ast.AstStore.add_slice(ast.FieldNode, nodes, testing.allocator, &field_list);
    const alias = b.def("Alias", &.{}, b.n(.{ .record = fields }));
    const ds = &.{ init, next, small, inv, alias };
    const root = b.module("A", &.{"Naturals"}, &.{"x"}, &.{}, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.action_constraints.append(testing.allocator, b.s("SmallStep"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    m.cfg.alias = b.s("Alias");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored before Inv fails on x = 2 (generated 3)
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u64, 3), r.generated);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    const want_tail = "State 3: <Next line 0, col 0 to line 0, col 0 of module A>\n" ++
        "/\\ x = 2\n/\\ nx = 2\n";
    try testing.expect(std.mem.endsWith(u8, r.trace_text.?, want_tail));
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "/\\ x = 0\n/\\ nx = 1\n") != null);
    m.env.invariants.clearRetainingCapacity();
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    // 0 -> 1 -> 2 -> 3 stored; the step 3 -> 4 is generated but cut by the action constraint
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.distinct);
    try testing.expectEqual(@as(u64, 5), r2.generated);
}

fn add_model_set(b: TestBuilder, m: *Model, cname: []const u8, vals: []const []const u8) !void {
    assert(cname.len > 0);
    assert(vals.len > 0);
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for (vals) |v| try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(v) });
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s(cname),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = @intCast(vals.len) },
    });
}

test "SYMMETRY closes Permutations(N) \\cup Permutations(D) under composition" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try add_model_set(b, &m, "N", &.{ "n1", "n2" });
    try add_model_set(b, &m, "D", &.{ "d1", "d2" });
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.in_set, &.{ b.id("x"), b.id("N") }),
        b.op(.in_set, &.{ b.id("y"), b.id("D") }),
    }));
    const unch = b.op(.tuple, &.{ b.id("x"), b.id("y") });
    const next = b.def("Next", &.{}, b.op(.unchanged, &.{unch}));
    const sym = b.def("Sym", &.{}, b.op(.cup, &.{
        b.app("Permutations", &.{b.id("N")}),
        b.app("Permutations", &.{b.id("D")}),
    }));
    const ds = &.{ init, next, sym };
    const root = b.module("SymUnion", &.{"TLC"}, &.{ "x", "y" }, &.{ "N", "D" }, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    m.cfg.symmetry = b.s("Sym");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 1), r.distinct);
    try testing.expectEqual(@as(u64, 5), r.generated);
}

const replay_model =
    \\---- MODULE Replay ----
    \\EXTENDS Naturals
    \\CONSTANT Limit
    \\VARIABLES x, payload
    \\vars == <<x, payload>>
    \\Init == x = 0 /\ payload = <<"root">>
    \\Step == /\ x < Limit
    \\        /\ x' = x + 1
    \\        /\ payload' = [value |-> x', previous |-> payload]
    \\Next == Step
    \\Inv == x < Limit
    \\SafeStep == [][x' # Limit]_vars
    \\====
;

fn parse_test_model(model: *Model, source: []const u8, cfg: []const u8) !void {
    assert(!model.started);
    assert(model.store.nodes.items.len == 0);
    const gpa = testing.allocator;
    const root = try @import("parser.zig").parse_module(gpa, &model.strings, &model.store, source);
    try @import("cfg_parser.zig").parse(gpa, &model.strings, cfg, &model.cfg);
    try model.start(root);
}

fn expect_replayed_trace(
    model: *Model,
    status: types.CheckStatus,
    steps: u32,
) !void {
    assert(model.started);
    assert(steps < no_parent);
    var replayed = try model.check(.{});
    defer replayed.deinit(testing.allocator);
    var retained = try model.check(.{ .record_graph = true });
    defer retained.deinit(testing.allocator);
    try testing.expectEqual(status, replayed.status);
    try testing.expectEqual(steps, std.mem.count(u8, replayed.trace_text.?, "\nState "));
    try testing.expectEqualStrings(retained.trace_text.?, replayed.trace_text.?);
    try testing.expectEqualStrings(retained.message.?, replayed.message.?);
    try testing.expectEqual(retained.generated, replayed.generated);
    try testing.expectEqual(retained.distinct, replayed.distinct);
    try testing.expectEqual(retained.depth, replayed.depth);
    try testing.expectEqual(retained.queue, replayed.queue);
    try testing.expectEqual(retained.outdegree, replayed.outdegree);
}

test "frontier traces match retained traces at depths zero, one, five, and twenty" {
    for ([_]u32{ 0, 1, 5, 20 }) |steps| {
        var model: Model = undefined;
        _ = try model.init();
        defer model.deinit();
        var cfg_buffer: [128]u8 = undefined;
        const cfg = try std.fmt.bufPrint(
            &cfg_buffer,
            "INIT Init\nNEXT Next\nCONSTANT Limit = {d}\nINVARIANT Inv\n",
            .{steps},
        );
        try parse_test_model(&model, replay_model, cfg);
        try expect_replayed_trace(&model, .invariant, steps);
    }
}

test "frontier traces replay deadlocks and failing action properties" {
    const options = [_]struct { suffix: []const u8, status: types.CheckStatus }{
        .{ .suffix = "", .status = .deadlock },
        .{ .suffix = "PROPERTY SafeStep\n", .status = .action_property },
    };
    for (options) |option| {
        var model: Model = undefined;
        _ = try model.init();
        defer model.deinit();
        const cfg = try std.fmt.allocPrint(
            testing.allocator,
            "INIT Init\nNEXT Next\nCONSTANT Limit = 5\n{s}",
            .{option.suffix},
        );
        defer testing.allocator.free(cfg);
        try parse_test_model(&model, replay_model, cfg);
        try expect_replayed_trace(&model, option.status, 5);
    }
}

const view_model =
    \\---- MODULE ReplayView ----
    \\EXTENDS Naturals, FiniteSets
    \\VARIABLES x, choice, hidden
    \\Init == x = 0 /\ choice = 0 /\ hidden = SUBSET (1..3)
    \\Next == /\ \E y \in hidden : y = {1, 2}
    \\        /\ x' \in {x + 1, x + 2}
    \\        /\ choice' \in {1, 2}
    \\        /\ hidden' = SUBSET (1..3)
    \\View == x
    \\Keep == x < 6
    \\Inv == x < 6
    \\Alias == [x |-> x, nextX |-> x', choice |-> choice]
    \\====
;

test "VIEW replay follows the first concrete state and includes a rejected state" {
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\nALIAS Alias\n";
    try parse_test_model(&model, view_model, cfg);
    try expect_replayed_trace(&model, .invariant, 3);

    var r = try model.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 6), r.distinct);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "choice = 2") == null);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "nextX = 6") != null);
}

test "frontier releases expanded values without promoting them" {
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 40\nCHECK_DEADLOCK FALSE\n";
    try parse_test_model(&model, replay_model, cfg);

    const gpa = testing.allocator;
    const permanent_count = model.env.pool.perm_count();
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    const result = try checker.run();
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u32, 41), checker.count());
    try testing.expectEqual(@as(usize, 2), checker.states.items.len);
    try testing.expectEqual(@as(u32, 0), model.env.pool.scratch_count());
    // The string atom and the single initial tuple are permanent.
    try testing.expectEqual(permanent_count + 2, model.env.pool.perm_count());
    const frontier = checker.frontier.?;
    try testing.expectEqual(checker.count(), frontier.first);
    try testing.expectEqual(@as(usize, 0), frontier.curr_rows.capacity);
    try testing.expectEqual(@as(usize, 0), frontier.next_level_arena.entries.capacity);
}

fn replay_with_allocator(
    gpa: std.mem.Allocator,
    source: []const u8,
    config: []const u8,
    distinct: u64,
) !void {
    assert(config.len > 0);
    assert(distinct > 0);
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, config);
    var result = try run_general_bfs(gpa, &model.env, .{}, null);
    defer result.deinit(gpa);
    assert(result.status == .invariant);
    try testing.expectEqual(distinct, result.distinct);
}

test "frontier and replay handle all checker allocation failures" {
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 5\nINVARIANT Inv\n";
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ replay_model, cfg, 6 },
    );
}

test "function set membership keeps singleton unions symbolic" {
    const source =
        \\---- MODULE Symbolic ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = [f |-> [i \in 1..10 |-> 0]]
        \\Next == UNCHANGED x
        \\TypeOk == x \in [f: UNION { [1..10 -> 0..10] }]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT TypeOk\n");
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 1), result.distinct);
}

test "SYMMETRY replay preserves the concrete first-discovered representative" {
    const source =
        \\---- MODULE ReplaySymmetry ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\CONSTANT Nodes
        \\VARIABLE picked
        \\Init == picked = {}
        \\Next == \E n \in Nodes \ picked : picked' = picked \cup {n}
        \\Sym == Permutations(Nodes)
        \\Inv == Cardinality(picked) < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Nodes = {a, b, c}\nSYMMETRY Sym\nINVARIANT Inv\n";
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, cfg);
    try expect_replayed_trace(&model, .invariant, 3);
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ source, cfg, 4 },
    );
}

test "effectful transitions retain states for tracing and execute once per expansion" {
    const source =
        \\---- MODULE ReplayEffects ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == PrintT(x) /\ x' = x + 1
        \\Inv == x < 3
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT Inv\n");

    const gpa = testing.allocator;
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    try testing.expect(checker.frontier == null);
    var result = try checker.result(try checker.run());
    defer result.deinit(gpa);
    try testing.expectEqualStrings("0\n1\n2\n", model.env.ctx.print_log.items);
    try testing.expectEqual(types.CheckStatus.invariant, result.status);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, result.trace_text.?, "\nState "));
}

test "replay preserves lazy bindings of a failing successor for ALIAS" {
    const source =
        \\---- MODULE ReplayAliasFailure ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x = 0 /\ s = {0}
        \\Next == /\ x' = x + 1
        \\        /\ s' = IF x' = 3 THEN {n \in Nat : n < x} ELSE {x'}
        \\Alias == [x |-> x, includesZero |-> 0 \in s]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nALIAS Alias\n");
    try expect_replayed_trace(&model, .runtime_error, 3);

    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    const trace = result.trace_text.?;
    try testing.expect(std.mem.endsWith(u8, trace, "/\\ x = 3\n/\\ includesZero = TRUE\n"));
}

test "action-position lazy function applications enumerate branches and primed assignments" {
    const source =
        \\---- MODULE ActionFcnApply ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Safe(b) == LET SA[bb \in 0..2] ==
        \\               \/ bb = 0
        \\               \/ bb > 0 /\ \E q \in {1, 2} : SA[bb - 1]
        \\           IN SA[b]
        \\Next == /\ Safe(2)
        \\        /\ ([k \in {0, 1} |-> k = 1 /\ x' = (x + 1) % 2])[1]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\n");
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 2), result.distinct);
    // Safe(2) has 2*2=4 witness branches per state -> 1 init + 2*4 = 9 generated (TLC parity).
    try testing.expectEqual(@as(u64, 9), result.generated);
}

test "zero-arity constant def caching: TLCGet is not cached, RandomElement is cached" {
    const tlc_get_spec =
        \\---- MODULE NoCacheTlcGet ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\L == TLCGet("level")
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == L < 2
        \\====
    ;
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, tlc_get_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    var r1 = try m1.check(.{});
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r1.status);
    try testing.expectEqual(@as(u64, 2), r1.distinct);

    const rand_spec =
        \\---- MODULE CacheRandConst ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\R == RandomElement(1..10000)
        \\S == {R}
        \\Init == x = R
        \\Next == \E v \in S : x' = v
        \\Inv == x = R
        \\====
    ;
    var m2: Model = undefined;
    _ = try m2.init();
    defer m2.deinit();
    try parse_test_model(&m2, rand_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    var r2 = try m2.check(.{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 1), r2.distinct);
}

fn brute_canonical_direct(
    checker: *Checker,
    base: []const ValueId,
    ds: *DirectSym,
    out: []ValueId,
) !void {
    assert(base.len == out.len and base.len == checker.n);
    assert(ds.block_count == 2);
    const n0 = ds.block_len[0];
    const n1 = ds.block_len[1];
    assert(n0 == 4 and n1 == 3);
    @memcpy(out, base);
    try checker.perm_order.resize(checker.gpa, base.len);
    for (checker.perm_order.items, 0..) |*slot, i| slot.* = @intCast(i);
    if (checker.env.view == null) checker.canonical_order(base);
    var p0 = [4]u8{ 0, 1, 2, 3 };
    var cand: [8]ValueId = undefined;
    var first0 = true;
    while (first0 or next_perm_u8(&p0)) {
        first0 = false;
        var p1 = [3]u8{ 0, 1, 2 };
        var first1 = true;
        while (first1 or next_perm_u8(&p1)) {
            first1 = false;
            var fwd: [max_sym_elems]u8 = .{0} ** max_sym_elems;
            for (p0, 0..) |t, u| fwd[ds.block_off[0] + u] = t;
            for (p1, 0..) |t, u| fwd[ds.block_off[1] + u] = t;
            for (base, 0..) |v, i| cand[i] = try ds.permute_fwd(checker, v, &fwd);
            for (checker.perm_order.items) |slot| {
                const cmp = try checker.env.pool.value_cmp(cand[slot], out[slot]);
                if (cmp == .lt) {
                    @memcpy(out, cand[0..base.len]);
                    break;
                }
                if (cmp == .gt) break;
            }
        }
    }
}

fn next_perm_u8(a: []u8) bool {
    assert(a.len >= 2 and a.len <= 16);
    var i: usize = a.len - 1;
    while (i > 0 and a[i - 1] >= a[i]) i -= 1;
    if (i == 0) return false;
    var j: usize = a.len - 1;
    while (a[j] <= a[i - 1]) j -= 1;
    std.mem.swap(u8, &a[i - 1], &a[j]);
    std.mem.reverse(u8, a[i..]);
    assert(i > 0);
    return true;
}

fn make_rand_sym_state(
    pool: *value.ValuePool,
    rnd: std.Random,
    a_mvs: [4]ValueId,
    b_mvs: [3]ValueId,
    fixed_mv: ValueId,
    f_names: [3]intern.StrId,
    out: *[6]ValueId,
) !void {
    assert(a_mvs[0] != none and b_mvs[0] != none);
    assert(fixed_mv != none);
    // Var 0: scalar model value from A or integer
    out[0] = if (rnd.boolean())
        a_mvs[rnd.uintLessThan(usize, 4)]
    else
        try pool.mk_int(rnd.intRangeAtMost(i64, 0, 2));
    // Var 1: subset of A union B
    var sbuf: [7]ValueId = undefined;
    var sn: usize = 0;
    for (a_mvs) |mv| if (rnd.boolean()) {
        sbuf[sn] = mv;
        sn += 1;
    };
    for (b_mvs) |mv| if (rnd.boolean()) {
        sbuf[sn] = mv;
        sn += 1;
    };
    out[1] = try pool.mk_set(sbuf[0..sn]);
    // Var 2: function [A \cup {fixed} -> 0..2] (Fast Case 4)
    var k2 = [5]ValueId{ a_mvs[0], a_mvs[1], a_mvs[2], a_mvs[3], fixed_mv };
    var v2: [5]ValueId = undefined;
    for (&v2) |*slot| slot.* = try pool.mk_int(rnd.intRangeAtMost(i64, 0, 2));
    out[2] = try pool.mk_fcn_pairs(&k2, &v2);
    // Var 3: function [B -> A] (cross-block function!)
    var v3: [3]ValueId = undefined;
    for (&v3) |*slot| slot.* = a_mvs[rnd.uintLessThan(usize, 4)];
    out[3] = try pool.mk_fcn_pairs(&b_mvs, &v3);
    // Var 4: set of records {[a |-> a_mv, b |-> b_mv, k |-> int]}
    var rbuf: [3]ValueId = undefined;
    const rn = rnd.intRangeAtMost(usize, 0, 3);
    for (0..rn) |i| {
        const rv = [3]ValueId{
            a_mvs[rnd.uintLessThan(usize, 4)],
            b_mvs[rnd.uintLessThan(usize, 3)],
            try pool.mk_int(rnd.intRangeAtMost(i64, 0, 1)),
        };
        rbuf[i] = try pool.mk_record(&f_names, &rv);
    }
    out[4] = try pool.mk_set(rbuf[0..rn]);
    // Var 5: nested function [B -> [A -> 0..1]]
    var v5: [3]ValueId = undefined;
    for (&v5) |*outer| {
        var inner_v: [4]ValueId = undefined;
        for (&inner_v) |*iv| iv.* = try pool.mk_int(rnd.intRangeAtMost(i64, 0, 1));
        outer.* = try pool.mk_fcn_pairs(&a_mvs, &inner_v);
    }
    out[5] = try pool.mk_fcn_pairs(&b_mvs, &v5);
}

test "DirectSym exactness oracle matches brute-force over all 144 perms of Sym(4) x Sym(3)" {
    const src =
        \\---- MODULE DirectSymOracle ----
        \\EXTENDS TLC
        \\CONSTANTS A, B, Fix
        \\VARIABLES v0, v1, v2, v3, v4, v5
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == v0 = 0 /\ v1 = {} /\ v2 = [x \in A |-> 0] /\ v3 = [x \in B |-> Fix]
        \\        /\ v4 = [ka |-> 0, kb |-> 0, kn |-> 0] /\ v5 = 0
        \\Next == UNCHANGED <<v0, v1, v2, v3, v4, v5>>
        \\====
    ;
    const cfg =
        \\CONSTANTS
        \\  A = {a1, a2, a3, a4}
        \\  B = {b1, b2, b3}
        \\  Fix = fix0
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, src, cfg);
    const gpa = testing.allocator;
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    try checker.load_symmetry();
    try testing.expect(checker.direct_sym.active());
    try testing.expectEqual(@as(usize, 0), checker.perms.items.len);
    const pool = &model.env.pool;
    const a_names = [4][]const u8{ "a1", "a2", "a3", "a4" };
    const b_names = [3][]const u8{ "b1", "b2", "b3" };
    var a_mvs: [4]ValueId = undefined;
    var b_mvs: [3]ValueId = undefined;
    for (a_names, 0..) |nm, i| a_mvs[i] = try pool.mk_model(model.env.strings.lookup(nm).?);
    for (b_names, 0..) |nm, i| b_mvs[i] = try pool.mk_model(model.env.strings.lookup(nm).?);
    const fixed_mv = try pool.mk_model(model.env.strings.lookup("fix0").?);
    const f_names = [3]intern.StrId{
        model.env.strings.lookup("ka").?,
        model.env.strings.lookup("kb").?,
        model.env.strings.lookup("kn").?,
    };
    var prng = std.Random.DefaultPrng.init(0x51AA_04AC1E);
    const rnd = prng.random();
    var trial: u32 = 0;
    while (trial < 200) : (trial += 1) {
        var st: [6]ValueId = undefined;
        try make_rand_sym_state(pool, rnd, a_mvs, b_mvs, fixed_mv, f_names, &st);
        const fast_res = try checker.direct_sym.canonicalize(&checker, &st);
        var fast_copy: [6]ValueId = undefined;
        @memcpy(&fast_copy, fast_res);
        var brute_res: [6]ValueId = undefined;
        try brute_canonical_direct(&checker, &st, &checker.direct_sym, &brute_res);
        for (0..6) |i| {
            try testing.expectEqual(
                std.math.Order.eq,
                try pool.value_cmp(fast_copy[i], brute_res[i]),
            );
        }
        model.env.reset_scratch();
    }
}

test "DirectSym handles Sym(9) (362,880 > sym_group_max) without truncation" {
    const src =
        \\---- MODULE Sym9Large ----
        \\EXTENDS TLC, Naturals, FiniteSets
        \\CONSTANT Nodes
        \\VARIABLES active, leader
        \\Sym == Permutations(Nodes)
        \\Init == active = {} /\ leader \in Nodes
        \\Next == /\ Cardinality(active) < 3
        \\        /\ \E n \in Nodes \ active : active' = active \cup {n} /\ UNCHANGED leader
        \\====
    ;
    const cfg =
        \\CONSTANT Nodes = {n1, n2, n3, n4, n5, n6, n7, n8, n9}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, src, cfg);
    var res = try model.check(.{ .check_deadlock = false });
    defer res.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, res.status);
    // Up to symmetry of 9 nodes:
    // |active|=0: 1 (leader outside)
    // |active|=1: 2 (leader in active, or outside)
    // |active|=2: 2 (leader in active, or outside)
    // |active|=3: 2 (leader in active, or outside)
    // Total distinct states = 1 + 2 + 2 + 2 = 7!
    try testing.expectEqual(@as(u64, 7), res.distinct);
}

fn expect_results_exact(a: *const types.CheckResult, b: *const types.CheckResult) !void {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    try testing.expectEqual(a.status, b.status);
    try testing.expectEqual(a.generated, b.generated);
    try testing.expectEqual(a.distinct, b.distinct);
    try testing.expectEqual(a.depth, b.depth);
    try testing.expectEqual(a.queue, b.queue);
    try testing.expectEqual(a.outdegree, b.outdegree);
    if (a.trace_text) |ta| {
        try testing.expectEqualStrings(ta, b.trace_text.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.trace_text);
    }
    if (a.message) |ma| {
        try testing.expectEqualStrings(ma, b.message.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.message);
    }
}

test "forced fp=0 collisions with --exact-keys produce zero false merges (plain, VIEW, SYMMETRY)" {
    // 1. Plain model (Store without invariant)
    {
        var m: Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try build_store(b, &m);
        m.cfg.invariants.clearRetainingCapacity();
        try m.start(root);
        var ref = try m.check(.{ .check_deadlock = false });
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{
            .check_deadlock = false,
            .exact_keys = true,
            .force_zero_fp = true,
        });
        defer zero_fp.deinit(testing.allocator);
        try expect_results_exact(&ref, &zero_fp);
        try testing.expectEqual(@as(u64, 13), zero_fp.distinct);
    }
    // 2. VIEW model with forced fp=0
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\n";
        try parse_test_model(&m, view_model, cfg);
        var ref = try m.check(.{});
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{ .exact_keys = true, .force_zero_fp = true });
        defer zero_fp.deinit(testing.allocator);
        try expect_results_exact(&ref, &zero_fp);
    }
    // 3. SYMMETRY model with forced fp=0
    {
        var m: Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try build_sym(b, &m);
        m.cfg.symmetry = b.s("Perms");
        try m.start(root);
        var ref = try m.check(.{});
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{ .exact_keys = true, .force_zero_fp = true });
        defer zero_fp.deinit(testing.allocator);
        try expect_results_exact(&ref, &zero_fp);
        try testing.expectEqual(@as(u64, 4), zero_fp.distinct);
    }
}

const parallel_wide_spec =
    \\---- MODULE ParallelWide ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c, d, e, f
    \\Init == a \in 0..2 /\ b \in 0..2 /\ c \in 0..2 /\ d = 0 /\ e = 0 /\ f = 0
    \\StepA == a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e, f>>
    \\StepB == b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e, f>>
    \\StepC == c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d, e, f>>
    \\StepD == d < 2 /\ d' = d + 1 /\ UNCHANGED <<a, b, c, e, f>>
    \\Next == StepA \/ StepB \/ StepC \/ StepD
    \\InvOk == a + b + c + d < 20
    \\InvBad == a + b + c + d < 7
    \\ActBad == [][a' + b' + c' + d' < 6]_<<a, b, c, d, e, f>>
    \\====
;

test "ordered parallel general BFS matches w=1 across w=2,4,8 (ok, inv, deadlock, act)" {
    const cases = [_]struct { cfg: []const u8, want: types.CheckStatus }{
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n", .want = .ok },
        .{
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
        },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n", .want = .deadlock },
        .{
            .cfg = "INIT Init\nNEXT Next\nPROPERTY ActBad\nCHECK_DEADLOCK FALSE\n",
            .want = .action_property,
        },
    };
    for (cases) |tc| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, parallel_wide_spec, tc.cfg);
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(tc.want, r1.status);
        for ([_]u32{ 2, 4, 8 }) |w| {
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{ .workers = w },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var rw = try ck.result(try ck.run());
            defer rw.deinit(testing.allocator);
            try expect_results_exact(&r1, &rw);
        }
    }
}

test "ordered parallel BFS matches w=1 with graph, exact_keys, force_zero_fp, SYMMETRY" {
    // 1. Graph recording + exact_keys + forced fp=0 on wide frontier (>=256 states on a level!)
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
        try parse_test_model(&m, parallel_wide_spec, cfg);
        var g1 = types.CsrGraph.init_empty();
        defer g1.deinit(testing.allocator);
        var r1 = try run_general_bfs(testing.allocator, &m.env, .{ .workers = 1 }, &g1);
        defer r1.deinit(testing.allocator);
        var g4 = types.CsrGraph.init_empty();
        defer g4.deinit(testing.allocator);
        var r4 = try run_general_bfs(
            testing.allocator,
            &m.env,
            .{ .workers = 4, .exact_keys = true, .force_zero_fp = true },
            &g4,
        );
        defer r4.deinit(testing.allocator);
        try expect_results_exact(&r1, &r4);
        try testing.expectEqual(g1.state_count, g4.state_count);
        try testing.expectEqualSlices(u32, g1.offsets, g4.offsets);
        try testing.expectEqualSlices(u32, g1.edges, g4.edges);
        try testing.expectEqualSlices(i32, g1.edge_acts, g4.edge_acts);
    }
    // 2. SYMMETRY (explicit perms) + DirectSym + VIEW under parallel workers
    {
        const sym_src =
            \\---- MODULE ParSym ----
            \\EXTENDS TLC, Naturals, FiniteSets
            \\CONSTANT N
            \\VARIABLES s, k
            \\Sym == Permutations(N)
            \\Init == s = {} /\ k = 0
            \\Next == \/ (\E x \in N \ s : s' = s \cup {x} /\ k' = k)
            \\        \/ (k < 3 /\ k' = k + 1 /\ UNCHANGED s)
            \\====
        ;
        const cfg =
            "CONSTANT N = {n1, n2, n3, n4, n5}\n" ++
            "INIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, sym_src, cfg);
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        var r4 = try ck.result(try ck.run());
        defer r4.deinit(testing.allocator);
        try expect_results_exact(&r1, &r4);
        try testing.expectEqual(@as(u64, 24), r4.distinct);
    }
}

fn sym_order_weight(p: *const value.ValuePool, v: ValueId) u64 {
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

test "parallel BFS safely materializes permanent lazy sets without mutating shared_perm" {
    const src =
        \\---- MODULE ParLazyPerm ----
        \\EXTENDS Naturals, FiniteSets
        \\S1 == 1..4
        \\S2 == SUBSET {1, 2}
        \\S3 == [1..2 -> 0..1]
        \\VARIABLES x, s
        \\Init == x \in 1..4 /\ s = {}
        \\Next ==
        \\  \/ (x < 4 /\ x' = x + 1 /\
        \\      s' = s \cup {Cardinality(S1), Cardinality(S2), Cardinality(S3)})
        \\  \/ (x = 4 /\ x' = 1 /\ s' = IF s = {} THEN S1 ELSE {})
        \\Inv == \A e \in s : e \in 1..4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, src, cfg);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    for ([_]bool{ false, true }) |exact| {
        var ck = try Checker.init(
            testing.allocator,
            &m.env,
            .{ .workers = 4, .exact_keys = exact },
            false,
            false,
            null,
        );
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        var r4 = try ck.result(try ck.run());
        defer r4.deinit(testing.allocator);
        try expect_results_exact(&r1, &r4);
    }
}

test "symmetry canonical_order is invariant across set representations" {
    const src =
        \\---- MODULE SymSetRep ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS P, p1, p2, p3
        \\VARIABLES a, b
        \\Sym == Permutations(P)
        \\Init == a = {p1} /\ b = {p2, p3}
        \\Next ==
        \\  \/ (a' = a \cup {p1} /\ b' = b)
        \\  \/ (a' = {p2} /\ b' = {p1, p3})
        \\====
    ;
    // Small group (|S3| = 6, explicit perms) and large group (|S6| = 720, DirectSym).
    const cfgs = [_][]const u8{
        "CONSTANT P = {p1, p2, p3}\nCONSTANT p1 = p1\nCONSTANT p2 = p2\nCONSTANT p3 = p3\n" ++
            "INIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n",
        "CONSTANT P = {p1, p2, p3, p4, p5, p6}\nCONSTANT p1 = p1\nCONSTANT p2 = p2\n" ++
            "CONSTANT p3 = p3\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n",
    };
    for (cfgs) |cfg| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, src, cfg);
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, r1.status);
        try testing.expectEqual(@as(u64, 1), r1.distinct);
    }
}

test "parallel bulk arena merge, AtomicLevelSet, and compiled box_act match w=1" {
    const src =
        \\---- MODULE BulkMergeBoxAct ----
        \\EXTENDS Naturals, Sequences
        \\P == {"a", "b"}
        \\SortedPairs == {s \in (1..3) \X (1..3) : s[1] <= s[2]}
        \\VARIABLES f, log
        \\Init == f = [p \in P |-> [x |-> 0, y |-> 0]] /\ log \in SortedPairs
        \\Step(p) ==
        \\  /\ f[p].x < 2
        \\  /\ f' = [f EXCEPT ![p] = [@ EXCEPT !.x = @ + 1, !.y = @ + log[1]]]
        \\  /\ log' = IF log[1] < log[2] THEN <<log[1] + 1, log[2]>> ELSE log
        \\Next == (\E p \in P : Step(p)) \/ UNCHANGED <<f, log>>
        \\Inv == \A p \in P : f[p].x <= 2 /\ f[p].y <= 6
        \\StepProp == [][Next]_<<f, log>>
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
        \\PROPERTY StepProp
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, src, cfg);
    try testing.expectEqual(@as(usize, 1), m.env.compiled.implied_actions.len);
    try testing.expect(m.env.compiled.implied_actions[0].entry != general_ir.invalid_pc);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
    defer ck.deinit();
    ck.parallel_min_frontier = 2;
    var r4 = try ck.result(try ck.run());
    defer r4.deinit(testing.allocator);
    try expect_results_exact(&r1, &r4);
}

test "VIEW + SYMMETRY with multi-tier sym_order_weight matches w=1 and w=4" {
    const src =
        \\---- MODULE ViewSymWeight ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS S, s1, s2, s3
        \\VARIABLES msgs, term, leader, ctr
        \\Sym == Permutations(S)
        \\View == <<msgs, term, leader>>
        \\Init ==
        \\  /\ msgs = {}
        \\  /\ term = [s \in S |-> 0]
        \\  /\ leader = s1
        \\  /\ ctr = 0
        \\Next ==
        \\  \/ \E a, b \in S :
        \\       /\ ctr < 2
        \\       /\ msgs' = msgs \cup {[src |-> a, dst |-> b]}
        \\       /\ term' = [term EXCEPT ![a] = (@ + 1) % 2]
        \\       /\ leader' = b
        \\       /\ ctr' = ctr + 1
        \\====
    ;
    const cfg =
        \\CONSTANTS S = {s1, s2, s3}
        \\          s1 = s1
        \\          s2 = s2
        \\          s3 = s3
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\VIEW View
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, src, cfg);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
    defer ck.deinit();
    ck.parallel_min_frontier = 2;
    var r4 = try ck.result(try ck.run());
    defer r4.deinit(testing.allocator);
    try expect_results_exact(&r1, &r4);
}

test "issues #3/#4: parallel -store & forced-spill FpSet128 match in-memory w=1 exactly" {
    if (comptime disk_store.is_wasm) return;
    const cases = [_]struct { cfg: []const u8, want: types.CheckStatus }{
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n", .want = .ok },
        .{
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
        },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n", .want = .deadlock },
        .{
            .cfg = "INIT Init\nNEXT Next\nPROPERTY ActBad\nCHECK_DEADLOCK FALSE\n",
            .want = .action_property,
        },
    };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fs.path.join(
        testing.allocator,
        &.{ ".zig-cache", "tmp", &tmp.sub_path },
    );
    defer testing.allocator.free(root_dir);
    var threaded = std.Io.Threaded.init(testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    for (cases, 0..) |tc, ci| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, parallel_wide_spec, tc.cfg);
        m.env.ctx.io = io;
        var ref = try m.check(.{ .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(tc.want, ref.status);

        const configs = [_]struct { workers: u32, spill: u32 }{
            .{ .workers = 1, .spill = 0 },
            .{ .workers = 4, .spill = 0 },
            .{ .workers = 1, .spill = 16 },
            .{ .workers = 4, .spill = 16 },
            .{ .workers = 8, .spill = 16 },
        };
        for (configs, 0..) |cfg_run, ri| {
            const sdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/c{d}_r{d}",
                .{ root_dir, ci, ri },
            );
            defer testing.allocator.free(sdir);
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{
                    .workers = cfg_run.workers,
                    .store_dir = sdir,
                    .fp_spill_threshold = cfg_run.spill,
                },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var res = try ck.result(try ck.run());
            defer res.deinit(testing.allocator);
            try expect_results_exact(&ref, &res);
            if (cfg_run.spill > 0 and ref.distinct >= cfg_run.spill) {
                try testing.expect(ck.disk_fp != null and ck.disk_fp.?.spill_count > 0);
            }
        }
    }
}

test "issue #3/#4: forced fp=0 spill and parallel checkpoint/recover with spilled FpSet128" {
    if (comptime disk_store.is_wasm) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fs.path.join(
        testing.allocator,
        &.{ ".zig-cache", "tmp", &tmp.sub_path },
    );
    defer testing.allocator.free(root_dir);
    var threaded = std.Io.Threaded.init(testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    // 1. Single-state fp==0 spill does not lose or confuse Fp128.zero.
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
        try parse_test_model(&m, parallel_wide_spec, cfg);
        m.env.ctx.io = io;
        const sdir = try std.fmt.allocPrint(testing.allocator, "{s}/zero_fp", .{root_dir});
        defer testing.allocator.free(sdir);
        var ck = try Checker.init(
            testing.allocator,
            &m.env,
            .{
                .workers = 1,
                .store_dir = sdir,
                .fp_spill_threshold = 1,
                .force_zero_fp = true,
            },
            false,
            false,
            null,
        );
        defer ck.deinit();
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, res.status);
        try testing.expectEqual(@as(u64, 1), res.distinct);
        try testing.expect(ck.disk_fp != null);
        try testing.expect(try ck.disk_fp.?.contains(testing.allocator, .zero));
    }

    // 2. Parallel -store + forced spill + checkpoint at depth 3, then recover with w=1 and w=4.
    {
        const deep_spec =
            \\---- MODULE DeepSpillCkpt ----
            \\EXTENDS Naturals
            \\VARIABLES a, b, c
            \\Init == a \in 0..2 /\ b \in 0..2 /\ c \in 0..2
            \\Next ==
            \\  \/ (a < 5 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
            \\  \/ (b < 5 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
            \\  \/ (c < 5 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
            \\InvDeep == a + b + c < 10
            \\====
        ;
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvDeep\nCHECK_DEADLOCK FALSE\n";
        try parse_test_model(&m, deep_spec, cfg);
        m.env.ctx.io = io;
        var ref = try m.check(.{ .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, ref.status);
        try testing.expect(ref.depth >= 4);

        const ckpt_dir = try std.fmt.allocPrint(testing.allocator, "{s}/ckpt_spill", .{root_dir});
        defer testing.allocator.free(ckpt_dir);
        {
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{
                    .workers = 4,
                    .store_dir = ckpt_dir,
                    .checkpoint_dir = ckpt_dir,
                    .checkpoint_levels = 1,
                    .dfid_depth = 3,
                    .fp_spill_threshold = 16,
                },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var part = try ck.result(try ck.run());
            defer part.deinit(testing.allocator);
            try testing.expectEqual(types.CheckStatus.ok, part.status);
            try testing.expect(ck.disk_fp != null and ck.disk_fp.?.spill_count > 0);
        }

        for ([_]u32{ 1, 4 }) |w| {
            const wdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/rec_w{d}",
                .{ root_dir, w },
            );
            defer testing.allocator.free(wdir);
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{
                    .workers = w,
                    .store_dir = wdir,
                    .recover_dir = ckpt_dir,
                    .fp_spill_threshold = 16,
                },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var res = try ck.result(try ck.run());
            defer res.deinit(testing.allocator);
            try expect_results_exact(&ref, &res);
        }
    }
}
