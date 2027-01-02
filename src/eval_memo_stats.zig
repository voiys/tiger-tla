//! Bounded per-(DefId, denv) memoization statistics, cold-sweep isolation, and phase recovery.
//! Plain-value table stored directly inside `ModelEnv.op_memo_stats` (zero inner heap pointers).
const std = @import("std");
const assert = std.debug.assert;
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const DefId = et.DefId;
const Error = value.Error;
const MemoStat = et.MemoStat;
const ModelEnv = ev_core.ModelEnv;
const invalid = intern.invalid_id;

const initial_cap: usize = 64;
const max_cap: usize = 1024;
const max_scratch_entries: usize = 128;
const reprobe_stride: u16 = 64;

inline fn slot_hash(d: DefId, denv: u32, mask: usize) usize {
    assert(d != invalid);
    assert(mask >= initial_cap - 1);
    const k: u64 = (@as(u64, d) << 32) | denv;
    var h = k *% 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 30;
    h *%= 0xBF58_476D_1CE4_E5B9;
    h ^= h >> 27;
    return @intCast(h & mask);
}

pub fn find(self: *ModelEnv, d: DefId, denv: u32) ?*MemoStat {
    assert(d != invalid);
    assert(denv < self.cells.items.len);
    const items = self.op_memo_stats.items;
    if (items.len == 0) return null;
    assert(std.math.isPowerOfTwo(items.len));
    const mask = items.len - 1;
    var i = slot_hash(d, denv, mask);
    var probes: usize = 0;
    while (probes < items.len) : (probes += 1) {
        const st = &items[i];
        if (st.def == invalid) return null;
        if (st.def == d and st.denv == denv) return st;
        i = (i + 1) & mask;
    }
    return null;
}

fn grow_table(self: *ModelEnv, new_cap: usize) Error!void {
    assert(std.math.isPowerOfTwo(new_cap));
    assert(new_cap <= max_cap);
    var next: std.ArrayList(MemoStat) = .empty;
    errdefer next.deinit(self.gpa);
    try next.resize(self.gpa, new_cap);
    @memset(next.items, .{});
    const mask = new_cap - 1;
    for (self.op_memo_stats.items) |old| {
        if (old.def == invalid) continue;
        var i = slot_hash(old.def, old.denv, mask);
        var probes: usize = 0;
        while (probes < new_cap) : (probes += 1) {
            if (next.items[i].def == invalid) {
                next.items[i] = old;
                break;
            }
            i = (i + 1) & mask;
        }
    }
    self.op_memo_stats.deinit(self.gpa);
    self.op_memo_stats = next;
}

fn get_or_put(self: *ModelEnv, d: DefId, denv: u32) Error!?*MemoStat {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    if (find(self, d, denv)) |st| return st;
    var live: usize = 0;
    var scratch_live: usize = 0;
    for (self.op_memo_stats.items) |st| {
        if (st.def == invalid) continue;
        live += 1;
        if (st.denv >= self.cells_frozen) scratch_live += 1;
    }
    if (denv >= self.cells_frozen and scratch_live >= max_scratch_entries) return null;
    if (self.op_memo_stats.items.len == 0) {
        try grow_table(self, initial_cap);
    } else if ((live + 1) * 2 > self.op_memo_stats.items.len) {
        if (self.op_memo_stats.items.len >= max_cap) return null;
        try grow_table(self, self.op_memo_stats.items.len * 2);
    }
    const items = self.op_memo_stats.items;
    const mask = items.len - 1;
    var i = slot_hash(d, denv, mask);
    var probes: usize = 0;
    while (probes < items.len) : (probes += 1) {
        if (items[i].def == invalid) {
            items[i] = .{ .def = d, .denv = denv };
            return &items[i];
        }
        i = (i + 1) & mask;
    }
    return null;
}

pub fn allow_call(self: *ModelEnv, d: DefId, denv: u32) bool {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    const st_opt = find(self, d, denv);
    if (self.init_mode) {
        const st = st_opt orelse return false;
        if (!st.admitted) return false;
    }
    const st = st_opt orelse return true;
    if (denv < self.cells_frozen and self.perm_op_memo.count() == 0 and st.admitted) {
        st.admitted = false;
    }
    if (!st.disabled) return true;
    if (!st.admitted) return false;
    if (denv >= self.cells_frozen and self.scratch_op_memo.len == 0) return false;
    st.cooldown += 1;
    if (st.cooldown < reprobe_stride) return false;
    st.cooldown = 0;
    return true;
}

pub fn note_probe(self: *ModelEnv, d: DefId, denv: u32, is_hit: bool) Error!void {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    const st = (try get_or_put(self, d, denv)) orelse return;
    st.probes +|= 1;
    if (is_hit) {
        st.hits +|= 1;
        if (st.disabled) {
            st.disabled = false;
            st.win_probes = 1;
            st.win_hits = 1;
            st.cooldown = 0;
            return;
        }
        st.win_probes +|= 1;
        st.win_hits +|= 1;
    } else {
        if (st.disabled) return;
        st.win_probes +|= 1;
    }
    // Give a first full sweep room before judging reuse.
    const window: u32 = if (st.costly and st.admitted)
        16384
    else if (st.win_hits > 0)
        1024
    else
        256;
    if (st.win_probes >= window) {
        if (@as(u32, st.win_hits) * 8 < st.win_probes) {
            st.disabled = true;
            st.cooldown = 0;
        } else if (st.win_probes >= 16384) {
            st.win_probes >>= 1;
            st.win_hits >>= 1;
        }
    }
}

pub fn should_admit(self: *ModelEnv, d: DefId, denv: u32) bool {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    const st = find(self, d, denv) orelse return false;
    return !st.disabled;
}

pub fn note_costly(self: *ModelEnv, d: DefId, denv: u32) void {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    if (find(self, d, denv)) |st| st.costly = true;
}

pub fn note_admitted(self: *ModelEnv, d: DefId, denv: u32) void {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    if (find(self, d, denv)) |st| st.admitted = true;
}

fn delete_slot(items: []MemoStat, pos0: usize) void {
    assert(items.len > 0);
    assert(std.math.isPowerOfTwo(items.len));
    const mask = items.len - 1;
    var hole = pos0;
    var cur = (hole + 1) & mask;
    var steps: usize = 0;
    while (items[cur].def != invalid and steps < items.len) : (steps += 1) {
        const home = slot_hash(items[cur].def, items[cur].denv, mask);
        const dist_cur = (cur -% home) & mask;
        const dist_hole = (cur -% hole) & mask;
        if (dist_cur >= dist_hole) {
            items[hole] = items[cur];
            hole = cur;
        }
        cur = (cur + 1) & mask;
    }
    items[hole] = .{};
}

pub fn prune_scratch(self: *ModelEnv, cells_len: usize) void {
    assert(cells_len >= self.cells_frozen);
    assert(cells_len <= self.cells.items.len);
    const items = self.op_memo_stats.items;
    if (items.len == 0) return;
    var i: usize = 0;
    while (i < items.len) {
        const st = items[i];
        if (st.def != invalid and st.denv >= cells_len) {
            delete_slot(items, i);
            continue;
        }
        if (st.def != invalid and st.denv >= self.cells_frozen) {
            items[i].admitted = false;
        }
        i += 1;
    }
}

pub fn on_reset_scratch(self: *ModelEnv) void {
    assert(self.frozen);
    assert(self.cells_frozen <= self.cells.items.len);
    const items = self.op_memo_stats.items;
    if (items.len == 0) return;
    var i: usize = 0;
    while (i < items.len) {
        const st = items[i];
        if (st.def != invalid and st.denv >= self.cells_frozen) {
            delete_slot(items, i);
            continue;
        }
        if (st.def != invalid) {
            items[i].disabled = false;
            items[i].win_probes = 0;
            items[i].win_hits = 0;
            items[i].cooldown = 0;
        }
        i += 1;
    }
}
