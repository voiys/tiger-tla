//! Bounded-window history, observation compaction, and `ValuePool.perm` reclamation
//! for long-running online `trace.Session` instances.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const trace_engine = @import("trace_engine.zig");
const trace_eval = @import("trace_eval.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const Engine = trace_engine.Engine;
const ModelEnv = eval.ModelEnv;
const TraceResult = trace_types.TraceResult;
const ValueId = value.ValueId;
const none_u32 = trace_types.none_u32;

pub const history_window: u32 = 512;
pub const obs_compact_min: u32 = 1024;
pub const perm_compact_delta: u32 = 2048;

pub const WindowState = struct {
    reuse_snap: ?ModelEnv.ReuseSnapshot = null,
    compact_has_pool: bool = false,
    compact_pool: value.ValuePool = undefined,
    compact_rows: std.ArrayList(ValueId) = .empty,
    clone_work: std.ArrayList(u64) = .empty,
    clone_kids: std.ArrayList(u32) = .empty,
    clone_map: std.AutoHashMapUnmanaged(ValueId, ValueId) = .empty,
    pruned_steps: u32 = 0,
    pruned_acts: std.ArrayList(u32) = .empty,
    next_perm_compact: u32 = 0,

    pub fn init(gpa: Allocator, env: *const ModelEnv) error{OutOfMemory}!WindowState {
        assert(env.frozen);
        const base = env.pool.perm_count();
        assert(base >= 4);
        const can_snap = env.compiled.parallel_safe and !env.is_worker and
            env.frames.items.len == 0;
        const snap: ?ModelEnv.ReuseSnapshot = if (can_snap)
            try env.capture_reuse_snapshot(gpa)
        else
            null;
        return .{
            .reuse_snap = snap,
            .next_perm_compact = base +| perm_compact_delta,
        };
    }

    pub fn deinit(self: *WindowState, gpa: Allocator) void {
        assert(self.compact_rows.items.len <= self.compact_rows.capacity);
        assert(self.pruned_acts.items.len <= self.pruned_acts.capacity);
        if (self.reuse_snap) |*snap| snap.deinit(gpa);
        if (self.compact_has_pool) self.compact_pool.deinit_worker();
        self.compact_rows.deinit(gpa);
        self.clone_work.deinit(gpa);
        self.clone_kids.deinit(gpa);
        self.clone_map.deinit(gpa);
        self.pruned_acts.deinit(gpa);
        self.* = .{};
    }

    pub fn reset(self: *WindowState, env: *ModelEnv) void {
        assert(env.frozen);
        const pool = &env.pool;
        const had_compaction = self.pruned_steps > 0 or pool.perm_count() >= self.next_perm_compact;
        self.pruned_steps = 0;
        self.pruned_acts.clearRetainingCapacity();
        self.compact_rows.clearRetainingCapacity();
        if (self.reuse_snap) |*snap| {
            if (had_compaction and pool.perm_count() > snap.pool.entries.len) {
                env.restore_reuse_snapshot(snap);
            }
            self.next_perm_compact = @as(u32, @intCast(snap.pool.entries.len)) +|
                perm_compact_delta;
        } else {
            self.next_perm_compact = pool.perm_count() +| perm_compact_delta;
        }
        assert(self.pruned_steps == 0);
    }

    pub fn record_pruned_act(self: *WindowState, gpa: Allocator, act: i32) void {
        assert(self.pruned_acts.items.len <= self.pruned_acts.capacity);
        if (act < 0) return;
        const ai: u32 = @intCast(act);
        assert(ai < std.math.maxInt(u32));
        for (self.pruned_acts.items) |seen| {
            if (seen == ai) return;
        }
        self.pruned_acts.append(gpa, ai) catch return;
    }

    /// Trims unambiguous ancestor chains beyond `history_window` hops while recording
    /// every pruned action id so coverage gates remain exact.
    pub fn trim_history_window(self: *WindowState, gpa: Allocator, eng: *Engine) void {
        assert(eng.rows.items.len == eng.nodes.items.len * eng.n);
        assert(eng.frontier.items.len > 0);
        if (eng.frontier.items.len != 1) return;
        var cur = eng.frontier.items[0];
        var kept: u32 = 1;
        while (kept < history_window) : (kept += 1) {
            const p = eng.nodes.items[cur].parent;
            if (p == none_u32) return;
            cur = p;
        }
        var old = eng.nodes.items[cur].parent;
        if (old == none_u32) return;
        eng.nodes.items[cur].parent = none_u32;
        var guard: usize = 0;
        while (old != none_u32) : (guard += 1) {
            assert(guard <= eng.nodes.items.len);
            const nd = eng.nodes.items[old];
            self.record_pruned_act(gpa, nd.act);
            old = nd.parent;
        }
    }

    /// Shifts out leading observations no longer referenced by any live node.
    pub fn compact_obs(self: *WindowState, eng: *Engine) void {
        assert(eng.obs_vals.items.len == eng.obs.items.len * eng.n);
        assert(eng.nodes.items.len > 0);
        const obs_len: u32 = @intCast(eng.obs.items.len);
        if (obs_len < obs_compact_min) return;
        var min_obs: u32 = obs_len;
        for (eng.nodes.items) |nd| {
            if (nd.obs_idx != none_u32 and nd.obs_idx < min_obs) min_obs = nd.obs_idx;
        }
        if (min_obs == 0 or min_obs >= obs_len) return;
        const drop: usize = min_obs;
        const rem: usize = eng.obs.items.len - drop;
        std.mem.copyForwards(
            trace_types.Observation,
            eng.obs.items[0..rem],
            eng.obs.items[drop..],
        );
        eng.obs.shrinkRetainingCapacity(rem);
        const n: usize = eng.n;
        const val_drop = drop * n;
        const val_rem = rem * n;
        if (val_rem > 0) {
            std.mem.copyForwards(
                u32,
                eng.obs_vals.items[0..val_rem],
                eng.obs_vals.items[val_drop..],
            );
        }
        eng.obs_vals.shrinkRetainingCapacity(val_rem);
        for (eng.obs.items) |*o| o.vals -= @intCast(val_drop);
        for (eng.nodes.items) |*nd| {
            if (nd.obs_idx != none_u32) nd.obs_idx -= min_obs;
        }
        self.pruned_steps += min_obs;
    }

    fn needs_clone(v: ValueId, base_perm: u32) bool {
        assert(v != value.none);
        assert(base_perm >= 4);
        return value.ValuePool.is_scratch(v) or v >= base_perm;
    }

    fn push_clone_child(
        self: *WindowState,
        gpa: Allocator,
        c: ValueId,
        base_perm: u32,
    ) error{OutOfMemory}!void {
        assert(c != value.none);
        assert(base_perm >= 4);
        if (!needs_clone(c, base_perm) or self.clone_map.contains(c)) return;
        try self.clone_work.append(gpa, @as(u64, c) << 1);
    }

    fn finish_clone_node(
        self: *WindowState,
        gpa: Allocator,
        pool: *const value.ValuePool,
        v: ValueId,
    ) value.Error!void {
        assert(v != value.none);
        assert(self.compact_pool.consistent());
        var e = pool.get(v);
        self.clone_kids.clearRetainingCapacity();
        if (value.ValuePool.has_kids(e.tag)) {
            try self.clone_kids.appendSlice(gpa, pool.kids_slice(v));
            const r = value.ValuePool.value_kid_range(e);
            for (self.clone_kids.items[r[0]..r[1]]) |*c| {
                c.* = self.clone_map.get(c.*) orelse c.*;
            }
        } else switch (e.tag) {
            .subset, .seq_set, .k_subset => e.a = self.clone_map.get(e.a) orelse e.a,
            .fcn_set, .cup, .cap, .diff => {
                e.a = self.clone_map.get(e.a) orelse e.a;
                e.b = self.clone_map.get(e.b) orelse e.b;
            },
            else => {},
        }
        if (e.tag == .set_enum and e.b != 0) {
            e.deep = false;
            e.prep = true;
        } else if (value.ValuePool.has_kids(e.tag)) {
            const r = value.ValuePool.value_kid_range(e);
            e.deep = self.compact_pool.all_deep(self.clone_kids.items[r[0]..r[1]]);
            e.prep = true;
        } else if (e.tag != .bool_v and e.tag != .int_v and e.tag != .str_v and
            e.tag != .model_v and e.tag != .interval)
        {
            e.deep = !e.fin and (e.tag == .inf_nat or e.tag == .any_set);
            e.prep = false;
        }
        const sv = try self.compact_pool.alloc(.scratch, e, self.clone_kids.items);
        try self.clone_map.put(gpa, v, sv);
    }

    fn push_node_children(
        self: *WindowState,
        gpa: Allocator,
        pool: *const value.ValuePool,
        v: ValueId,
        e: value.Entry,
        base_perm: u32,
    ) error{OutOfMemory}!void {
        assert(v != value.none);
        assert(base_perm >= 4);
        if (value.ValuePool.has_kids(e.tag)) {
            const ks = pool.kids_slice(v);
            const r = value.ValuePool.value_kid_range(e);
            for (ks[r[0]..r[1]]) |c| try self.push_clone_child(gpa, c, base_perm);
            return;
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => try self.push_clone_child(gpa, e.a, base_perm),
            .fcn_set, .cup, .cap, .diff => {
                try self.push_clone_child(gpa, e.a, base_perm);
                try self.push_clone_child(gpa, e.b, base_perm);
            },
            else => {},
        }
    }

    /// Deep-clones all live values allocated at or above `base_perm` into `compact_pool`'s
    /// scratch arena iteratively (zero recursion). Returns `false` if any lazy handle exists.
    fn clone_rows_to_scratch(
        self: *WindowState,
        gpa: Allocator,
        pool: *const value.ValuePool,
        rows: []const ValueId,
        base_perm: u32,
    ) value.Error!bool {
        assert(pool.consistent());
        assert(base_perm >= 4);
        self.compact_rows.clearRetainingCapacity();
        self.clone_work.clearRetainingCapacity();
        self.clone_map.clearRetainingCapacity();
        try self.compact_rows.ensureTotalCapacity(gpa, rows.len);
        for (rows) |root| {
            if (!needs_clone(root, base_perm) or self.clone_map.contains(root)) continue;
            try self.clone_work.append(gpa, @as(u64, root) << 1);
            var guard: usize = 0;
            while (self.clone_work.pop()) |item| : (guard += 1) {
                assert(guard < 1 << 28);
                const v: ValueId = @intCast(item >> 1);
                if (self.clone_map.contains(v)) continue;
                const e = pool.get(v);
                if (e.tag == .filter_set or e.tag == .lazy_fcn) return false;
                if ((item & 1) == 0) {
                    try self.clone_work.append(gpa, item | 1);
                    try self.push_node_children(gpa, pool, v, e, base_perm);
                } else {
                    try self.finish_clone_node(gpa, pool, v);
                }
            }
        }
        for (rows) |root| {
            const dst = if (needs_clone(root, base_perm)) self.clone_map.get(root).? else root;
            self.compact_rows.appendAssumeCapacity(dst);
        }
        return true;
    }

    /// Rewinds `env` and `env.pool.perm` back to the session's reuse snapshot and re-promotes
    /// only live window rows so long DST traces stay in O(1) permanent arena memory.
    pub fn compact_perm_pool(
        self: *WindowState,
        gpa: Allocator,
        eng: *Engine,
        vm: anytype,
        init_perm_len: *u32,
    ) error{OutOfMemory}!void {
        assert(eng.rows.items.len == eng.nodes.items.len * eng.n);
        assert(eng.env.pool.consistent());
        const snap = &(self.reuse_snap orelse return);
        const pool = &eng.env.pool;
        if (pool.perm_count() < self.next_perm_compact) return;
        const base_perm: u32 = @intCast(snap.pool.entries.len);
        if (!self.compact_has_pool) {
            try self.compact_pool.init_worker(gpa, pool);
            self.compact_has_pool = true;
        }
        try self.compact_pool.sync_worker(pool, null);
        self.compact_pool.reset_scratch();
        const cloned_ok = self.clone_rows_to_scratch(
            gpa,
            pool,
            eng.rows.items,
            base_perm,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => false,
        };
        if (!cloned_ok) {
            self.compact_pool.reset_scratch();
            self.next_perm_compact = pool.perm_count() +| perm_compact_delta;
            return;
        }
        eng.env.restore_reuse_snapshot(snap);
        defer pool.pro_map.clear();
        for (self.compact_rows.items, eng.rows.items) |sv, *dst| {
            dst.* = pool.promote_from(&self.compact_pool, sv) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => @trap(),
            };
        }
        self.compact_pool.reset_scratch();
        trace_eval.reset_vm_memos(vm);
        init_perm_len.* = std.math.maxInt(u32);
        self.next_perm_compact = pool.perm_count() +| perm_compact_delta;
    }

    pub fn apply_step_counts(self: *const WindowState, res: *TraceResult) void {
        assert(self.pruned_acts.items.len <= self.pruned_acts.capacity);
        if (self.pruned_steps == 0) return;
        assert(res.lines_processed <= std.math.maxInt(u32) - self.pruned_steps);
        if (res.lines_processed > 0) res.lines_processed += self.pruned_steps;
        if (res.status == .ok or res.status == .diverged or res.status == .coverage_failed) {
            res.states_matched += self.pruned_steps;
        }
    }

    /// Merges action names from pruned prefix steps into `res.covered_actions` and removes
    /// them from `res.missing_actions`.
    pub fn merge_pruned_actions(
        self: *const WindowState,
        gpa: Allocator,
        eng: *const Engine,
        res: *TraceResult,
    ) error{OutOfMemory}!void {
        assert(eng.env.frozen);
        if (self.pruned_acts.items.len == 0) return;
        assert(res.covered_actions.len <= std.math.maxInt(u32));
        var cov: std.ArrayList([]const u8) = .empty;
        errdefer trace_types.free_list(gpa, &cov);
        for (res.covered_actions) |s| try cov.append(gpa, try gpa.dupe(u8, s));
        for (self.pruned_acts.items) |ai| {
            const a = eng.env.actions.items[ai];
            try cov.append(gpa, try gpa.dupe(u8, eng.env.name_text(a.name)));
        }
        trace_types.sort_and_dedup_strings(gpa, &cov);

        var miss: std.ArrayList([]const u8) = .empty;
        errdefer trace_types.free_list(gpa, &miss);
        for (res.missing_actions) |s| {
            if (!trace_types.contains_sorted(cov.items, s)) {
                try miss.append(gpa, try gpa.dupe(u8, s));
            }
        }
        trace_types.free_str_slice(gpa, res.covered_actions);
        trace_types.free_str_slice(gpa, res.missing_actions);
        res.covered_actions = try cov.toOwnedSlice(gpa);
        res.missing_actions = try miss.toOwnedSlice(gpa);
    }
};
