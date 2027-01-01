//! Compact consistency DAG representation, bitmask reachability (`u64` single-word and
//! multi-word for `> 64` candidates), and exact monotonicity + equivalence-class subset search
//! for `ttla observe` (`src/trace_observe.zig`).

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const trace_observe = @import("trace_observe.zig");

const Allocator = std.mem.Allocator;
const ModelEnv = eval.ModelEnv;
const ObserveOptions = trace_observe.ObserveOptions;

pub const max_dag_nodes: usize = 65_536;
pub const max_dag_edges: usize = 2_000_000;
pub const max_hnodes_per_layer: usize = 65_536;

pub const ReplayVerdict = enum(u8) {
    accepted,
    rejected,
    parse_error,
    runtime_error,
};

pub const WordMask = struct {
    word: u16,
    mask: u64,
};

/// Compact, backward-pruned layered consistency DAG for one trace under `base_schema`.
pub const CompactDag = struct {
    layer_start: []u32 = &.{},
    edge_off: []u32 = &.{},
    edge_dst: []u32 = &.{},
    fail_bits: []u64 = &.{},
    or_mask: []u64 = &.{},
    words: u16 = 0,

    pub fn deinit(self: *CompactDag, gpa: Allocator) void {
        assert(self.layer_start.len == 0 or self.layer_start.len >= 2);
        assert(self.edge_off.len == 0 or self.edge_off.len == self.node_count() + 1);
        inline for (.{ self.layer_start, self.edge_off, self.edge_dst }) |buf| {
            if (buf.len > 0) gpa.free(buf);
        }
        inline for (.{ self.fail_bits, self.or_mask }) |buf| {
            if (buf.len > 0) gpa.free(buf);
        }
        self.* = .{};
    }

    pub fn node_count(self: *const CompactDag) usize {
        assert(self.layer_start.len == 0 or self.layer_start[0] == 0);
        if (self.layer_start.len == 0) return 0;
        const n = self.layer_start[self.layer_start.len - 1];
        assert(n <= max_dag_nodes);
        return n;
    }

    pub fn has_fail_bit(self: *const CompactDag, cand_idx: usize) bool {
        assert(self.words > 0);
        const w = cand_idx >> 6;
        assert(w < self.words);
        const bit = @as(u64, 1) << @intCast(cand_idx & 63);
        return (self.or_mask[w] & bit) != 0;
    }

    pub fn node_bit_set(self: *const CompactDag, node: usize, cand_idx: usize) bool {
        assert(self.words > 0);
        const w = cand_idx >> 6;
        assert(w < self.words);
        const bit = @as(u64, 1) << @intCast(cand_idx & 63);
        return (self.fail_bits[node * self.words + w] & bit) != 0;
    }

    /// Returns true iff there exists a root-to-sink path where every node satisfies `smask`.
    pub fn accepts_u64(self: *const CompactDag, smask: u64, alive: []u8) bool {
        assert(self.words == 1);
        assert(self.layer_start.len >= 2);
        return self.accepts_with(true, smask, alive);
    }

    /// Multi-word bitmask reachability for `> 64` candidates (`sub_words.len <= max_add_cap`).
    pub fn accepts_multi(self: *const CompactDag, sub_words: []const WordMask, alive: []u8) bool {
        assert(self.words >= 1);
        assert(self.layer_start.len >= 2);
        return self.accepts_with(false, sub_words, alive);
    }

    fn accepts_with(
        self: *const CompactDag,
        comptime single_word: bool,
        query: anytype,
        alive: []u8,
    ) bool {
        assert(self.layer_start.len >= 2);
        const n_layers = self.layer_start.len - 1;
        assert(alive.len >= self.node_count());
        var cur_alive: u32 = 0;
        for (self.layer_start[0]..self.layer_start[1]) |v| {
            const pass = if (single_word)
                (self.fail_bits[v] & query) == 0
            else
                self.node_survives_multi(v, query);
            const ok: u8 = @intFromBool(pass);
            alive[v] = ok;
            cur_alive += ok;
        }
        if (cur_alive == 0) return false;
        var t: usize = 0;
        while (t + 1 < n_layers) : (t += 1) {
            const ns = self.layer_start[t + 1];
            const ne = self.layer_start[t + 2];
            @memset(alive[ns..ne], 0);
            var nxt_alive: u32 = 0;
            for (self.layer_start[t]..self.layer_start[t + 1]) |u| {
                if (alive[u] == 0) continue;
                for (self.edge_dst[self.edge_off[u]..self.edge_off[u + 1]]) |v| {
                    if (alive[v] != 0) continue;
                    const pass = if (single_word)
                        (self.fail_bits[v] & query) == 0
                    else
                        self.node_survives_multi(v, query);
                    if (pass) {
                        alive[v] = 1;
                        nxt_alive += 1;
                    }
                }
            }
            if (nxt_alive == 0) return false;
        }
        return true;
    }

    fn node_survives_multi(self: *const CompactDag, node: usize, sub_words: []const WordMask) bool {
        assert(self.words >= 1);
        const base = node * self.words;
        assert(base + self.words <= self.fail_bits.len);
        for (sub_words) |wm| {
            if ((self.fail_bits[base + wm.word] & wm.mask) != 0) return false;
        }
        return true;
    }
};

/// Returns true iff `opts` and `env` are eligible for the zero-replay consistency DAG path.
pub fn is_dag_eligible(env: *const ModelEnv, opts: ObserveOptions) bool {
    assert(env.frozen);
    assert(opts.trace_opts.state_limit >= 1);
    if (opts.trace_opts.require_all_actions) return false;
    if (opts.trace_opts.require_all_fields) return false;
    if (opts.trace_opts.max_stutters != null) return false;
    const env_keys = [_][]const u8{ "action", "args", "state", "$type" };
    for (env_keys) |k| {
        if (env.strings.lookup(k)) |sid| {
            if (env.var_index.get(sid) != null) return false;
        }
    }
    return true;
}

const EquivClass = struct {
    rep: u32,
    hash: u64,
    members: std.ArrayList(u32) = .empty,
};

pub const IndexSet = struct {
    len: u8,
    items: [trace_observe.max_add_cap]u32,
};

fn index_set_less(_: void, a: IndexSet, b: IndexSet) bool {
    assert(a.len == b.len);
    assert(a.len <= trace_observe.max_add_cap);
    for (0..a.len) |i| {
        if (a.items[i] != b.items[i]) return a.items[i] < b.items[i];
    }
    return false;
}

/// Exact minimal distinguishing subset search over precomputed consistency DAGs using:
///   1. `O(|V|+|E|)` bitmask reachability (`u64` fast path + multi-word for `> 64` cands),
///   2. Exact monotonicity pruning (drop candidates that alone reject any legal trace),
///   3. Dead-candidate pruning (drop candidates with 0 fail bits on all masquerading DAGs),
///   4. Exact duplicate fail-column equivalence class collapsing with lexicographical expansion.
pub fn search_minimal_dags(
    gpa: Allocator,
    bad_dags: []const CompactDag,
    legal_dags: []const CompactDag,
    m: usize,
    max_k: usize,
    out_sets: *std.ArrayList(IndexSet),
) Allocator.Error!void {
    assert(bad_dags.len > 0);
    assert(max_k <= trace_observe.max_add_cap);
    if (max_k == 0 or m == 0) return;
    var max_nodes: usize = 0;
    for (bad_dags) |d| max_nodes = @max(max_nodes, d.node_count());
    for (legal_dags) |d| max_nodes = @max(max_nodes, d.node_count());
    const alive = try gpa.alloc(u8, @max(max_nodes, 1));
    defer gpa.free(alive);
    const active = try gpa.alloc(bool, m);
    defer gpa.free(active);
    @memset(active, false);

    for (0..m) |cj| {
        var any_bad = false;
        for (bad_dags) |*bd| {
            if (bd.has_fail_bit(cj)) {
                any_bad = true;
                break;
            }
        }
        const single = [_]u32{@intCast(cj)};
        const leg_ok = dags_all_accept(legal_dags, &single, alive);
        active[cj] = any_bad and leg_ok;
        if (active[cj] and dags_all_reject(bad_dags, &single, alive)) {
            var set: IndexSet = .{ .len = 1, .items = undefined };
            set.items[0] = @intCast(cj);
            try out_sets.append(gpa, set);
        }
    }
    if (out_sets.items.len > 0 or max_k < 2) return;
    try search_higher_k(gpa, bad_dags, legal_dags, active, max_k, alive, out_sets);
}

fn search_higher_k(
    gpa: Allocator,
    bad_dags: []const CompactDag,
    legal_dags: []const CompactDag,
    active: []const bool,
    max_k: usize,
    alive: []u8,
    out_sets: *std.ArrayList(IndexSet),
) Allocator.Error!void {
    assert(max_k >= 2);
    assert(bad_dags.len > 0);
    var classes: std.ArrayList(EquivClass) = .empty;
    defer {
        for (classes.items) |*cl| cl.members.deinit(gpa);
        classes.deinit(gpa);
    }
    try build_equiv_classes(gpa, bad_dags, legal_dags, active, &classes);
    const nc = classes.items.len;
    const cap_k = @min(max_k, nc);
    var k: usize = 2;
    while (k <= cap_k and out_sets.items.len == 0) : (k += 1) {
        try search_classes_k(gpa, bad_dags, legal_dags, classes.items, k, alive, out_sets);
    }
    if (out_sets.items.len > 1) {
        std.mem.sort(IndexSet, out_sets.items, {}, index_set_less);
    }
}

fn build_equiv_classes(
    gpa: Allocator,
    bad_dags: []const CompactDag,
    legal_dags: []const CompactDag,
    active: []const bool,
    classes: *std.ArrayList(EquivClass),
) Allocator.Error!void {
    assert(classes.items.len == 0);
    assert(bad_dags.len > 0);
    for (active, 0..) |ok, cj| {
        if (!ok) continue;
        const h = hash_cand_column(bad_dags, legal_dags, cj);
        var matched_idx: ?usize = null;
        for (classes.items, 0..) |cl, ci| {
            if (cl.hash == h and same_cand_column(bad_dags, legal_dags, cl.rep, cj)) {
                matched_idx = ci;
                break;
            }
        }
        if (matched_idx) |ci| {
            try classes.items[ci].members.append(gpa, @intCast(cj));
        } else {
            var cl: EquivClass = .{ .rep = @intCast(cj), .hash = h };
            errdefer cl.members.deinit(gpa);
            try cl.members.append(gpa, @intCast(cj));
            try classes.append(gpa, cl);
        }
    }
}

fn hash_cand_column(
    bad_dags: []const CompactDag,
    legal_dags: []const CompactDag,
    cj: usize,
) u64 {
    assert(bad_dags.len > 0);
    assert(cj < 1024);
    var h: u64 = 0x9E37_79B9_7F4A_7C15;
    for (bad_dags) |*d| h = mix_dag_column(h, d, cj);
    h ^= 0x517C_C1B7_2722_0A95;
    for (legal_dags) |*d| h = mix_dag_column(h, d, cj);
    return h;
}

fn mix_dag_column(seed: u64, d: *const CompactDag, cj: usize) u64 {
    var h = seed;
    const n = d.node_count();
    assert(d.words >= 1);
    const w = cj >> 6;
    const bit = @as(u64, 1) << @intCast(cj & 63);
    assert(w < d.words);
    for (0..n) |v| {
        const b: u64 = @intFromBool((d.fail_bits[v * d.words + w] & bit) != 0);
        h = (h *% 0xBF58_476D_1CE4_E5B9) ^ (b +% @as(u64, @intCast(v)) +% 1);
    }
    return h;
}

fn same_cand_column(
    bad_dags: []const CompactDag,
    legal_dags: []const CompactDag,
    a: usize,
    b: usize,
) bool {
    assert(bad_dags.len > 0);
    assert(a != b);
    for (bad_dags) |*d| {
        if (!same_dag_column(d, a, b)) return false;
    }
    for (legal_dags) |*d| {
        if (!same_dag_column(d, a, b)) return false;
    }
    return true;
}

fn same_dag_column(d: *const CompactDag, a: usize, b: usize) bool {
    assert(d.words >= 1);
    const n = d.node_count();
    assert(n <= max_dag_nodes);
    for (0..n) |v| {
        if (d.node_bit_set(v, a) != d.node_bit_set(v, b)) return false;
    }
    return true;
}

fn search_classes_k(
    gpa: Allocator,
    bad_dags: []const CompactDag,
    legal_dags: []const CompactDag,
    classes: []const EquivClass,
    k: usize,
    alive: []u8,
    out_sets: *std.ArrayList(IndexSet),
) Allocator.Error!void {
    const nc = classes.len;
    assert(k >= 2);
    assert(k <= nc);
    var cidx: [trace_observe.max_add_cap]usize = undefined;
    var reps: [trace_observe.max_add_cap]u32 = undefined;
    for (0..k) |j| cidx[j] = j;
    while (out_sets.items.len < trace_observe.max_subset_evals) {
        for (0..k) |j| reps[j] = classes[cidx[j]].rep;
        if (dags_all_reject(bad_dags, reps[0..k], alive) and
            dags_all_accept(legal_dags, reps[0..k], alive))
        {
            try expand_class_product(gpa, classes, cidx[0..k], out_sets);
        }
        if (!trace_observe.next_combination(cidx[0..k], nc)) break;
    }
}

fn expand_class_product(
    gpa: Allocator,
    classes: []const EquivClass,
    cidx: []const usize,
    out_sets: *std.ArrayList(IndexSet),
) Allocator.Error!void {
    const k = cidx.len;
    assert(k >= 2);
    assert(k <= trace_observe.max_add_cap);
    var pos: [trace_observe.max_add_cap]usize = @splat(0);
    while (out_sets.items.len < trace_observe.max_subset_evals) {
        var set: IndexSet = .{ .len = @intCast(k), .items = undefined };
        for (0..k) |j| set.items[j] = classes[cidx[j]].members.items[pos[j]];
        sort_u32_small(set.items[0..k]);
        try out_sets.append(gpa, set);
        var d: usize = k;
        var advanced = false;
        while (d > 0) {
            d -= 1;
            if (pos[d] + 1 < classes[cidx[d]].members.items.len) {
                pos[d] += 1;
                for (d + 1..k) |r| pos[r] = 0;
                advanced = true;
                break;
            }
        }
        if (!advanced) break;
    }
}

fn sort_u32_small(xs: []u32) void {
    assert(xs.len >= 1);
    assert(xs.len <= trace_observe.max_add_cap);
    var i: usize = 1;
    while (i < xs.len) : (i += 1) {
        const key = xs[i];
        var j = i;
        while (j > 0 and xs[j - 1] > key) : (j -= 1) xs[j] = xs[j - 1];
        xs[j] = key;
    }
}

fn build_word_masks(
    cands: []const u32,
    buf: *[trace_observe.max_add_cap]WordMask,
) []const WordMask {
    assert(cands.len >= 1);
    assert(cands.len <= trace_observe.max_add_cap);
    var n: usize = 0;
    for (cands) |cj| {
        const w: u16 = @intCast(cj >> 6);
        const bit = @as(u64, 1) << @intCast(cj & 63);
        var found = false;
        for (buf[0..n]) |*wm| {
            if (wm.word == w) {
                wm.mask |= bit;
                found = true;
                break;
            }
        }
        if (!found) {
            buf[n] = .{ .word = w, .mask = bit };
            n += 1;
        }
    }
    return buf[0..n];
}

fn dag_accepts_cands(d: *const CompactDag, cands: []const u32, alive: []u8) bool {
    assert(cands.len >= 1);
    assert(d.words >= 1);
    if (d.words == 1) {
        var mask: u64 = 0;
        for (cands) |cj| mask |= (@as(u64, 1) << @intCast(cj));
        return d.accepts_u64(mask, alive);
    }
    var wm_buf: [trace_observe.max_add_cap]WordMask = undefined;
    const wms = build_word_masks(cands, &wm_buf);
    return d.accepts_multi(wms, alive);
}

fn dags_all_reject(dags: []const CompactDag, cands: []const u32, alive: []u8) bool {
    assert(dags.len > 0);
    assert(cands.len >= 1);
    for (dags) |*d| {
        if (dag_accepts_cands(d, cands, alive)) return false;
    }
    return true;
}

fn dags_all_accept(dags: []const CompactDag, cands: []const u32, alive: []u8) bool {
    assert(cands.len >= 1);
    assert(cands.len <= trace_observe.max_add_cap);
    for (dags) |*d| {
        if (!dag_accepts_cands(d, cands, alive)) return false;
    }
    return true;
}
