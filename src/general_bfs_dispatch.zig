//! Packed row dispatch table, leaf-predicate truth cache, and shared row helpers.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const fpset = @import("general_bfs_fpset.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const rej_cache_mod = @import("general_bfs_rej_cache.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const none = value.none;
const BfsError = fpset.BfsError;

pub fn tally_outdegree(
    gpa: std.mem.Allocator,
    hist: *std.ArrayList(u32),
    count: *u32,
    sum: *u64,
    fresh: u32,
) BfsError!void {
    assert(count.* < std.math.maxInt(u32));
    assert(sum.* <= std.math.maxInt(u64) - @as(u64, fresh));
    if (fresh >= hist.items.len) {
        const old = hist.items.len;
        try hist.resize(gpa, @as(usize, fresh) + 1);
        @memset(hist.items[old..], 0);
    }
    hist.items[fresh] += 1;
    count.* += 1;
    sum.* += fresh;
}

pub fn materialize_row_buf(
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    pool: *value.ValuePool,
    slots: []const packed_row.LeafId,
    out: *[packed_row.max_vars]ValueId,
) value.Error![]const ValueId {
    assert(schema.active);
    assert(slots.len == schema.total_slots);
    var v: u16 = 0;
    while (v < schema.n_vars) : (v += 1) {
        const st = schema.var_slot_start[v];
        out[v] = try packed_row.materialize_node(
            schema,
            leaves,
            wbuf,
            pool,
            schema.var_roots[v],
            slots[st..],
        );
    }
    return out[0..schema.n_vars];
}

pub const PackedFpKey = struct {
    fp: value.Fp128,
    acc: value.Fp128,
};

pub const PackedDispatchEntry = struct {
    slot: u16 = packed_row.max_flat_slots,
    watch_idx: u16 = packed_row.max_flat_slots,
    allow: std.ArrayList(u8) = .empty,
};

inline fn all_action_bits(n_actions: usize) u64 {
    assert(n_actions <= 64);
    return if (n_actions == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(n_actions)) - 1;
}

/// Pre-resolved per-action guard dispatch table indexed by global `LeafId`.
/// Uses compact watched-slot `u64` bitmasks when `actions.len <= 64`.
pub const PackedDispatchTable = struct {
    entries: []PackedDispatchEntry = &.{},
    watched_slots: std.ArrayList(u16) = .empty,
    skip_masks: std.ArrayList(u64) = .empty,
    mask_stride: u32 = 0,
    synced_leaves: u32 = 0,
    use_masks: bool = false,

    pub fn deinit(self: *PackedDispatchTable, gpa: std.mem.Allocator) void {
        assert(self.entries.len <= std.math.maxInt(u32));
        for (self.entries) |*e| e.allow.deinit(gpa);
        if (self.entries.len > 0) gpa.free(self.entries);
        self.watched_slots.deinit(gpa);
        self.skip_masks.deinit(gpa);
        self.* = .{};
        assert(self.entries.len == 0);
    }

    pub fn init_slots(
        self: *PackedDispatchTable,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        pool: *const value.ValuePool,
        actions: []const general_ir.CompiledAction,
    ) error{OutOfMemory}!void {
        assert(schema.active);
        assert(self.entries.len == 0);
        if (actions.len == 0) return;
        const ents = try gpa.alloc(PackedDispatchEntry, actions.len);
        errdefer gpa.free(ents);
        for (ents, actions) |*e, ca| {
            e.* = .{};
            if (ca.index_var != general_ir.invalid_u16 and ca.index_op != .none and
                ca.index_var < schema.n_vars)
            {
                if (schema.resolve_leaf_slot(pool, ca.index_var, ca.index_key, ca.index_key2)) |s| {
                    e.slot = s;
                }
            }
        }
        if (actions.len <= 64) {
            for (ents) |*e| {
                if (e.slot >= packed_row.max_flat_slots) continue;
                var found: ?u16 = null;
                for (self.watched_slots.items, 0..) |ws, wi| {
                    if (ws == e.slot) {
                        found = @intCast(wi);
                        break;
                    }
                }
                if (found) |wi| {
                    e.watch_idx = wi;
                } else {
                    e.watch_idx = @intCast(self.watched_slots.items.len);
                    try self.watched_slots.append(gpa, e.slot);
                }
            }
            self.use_masks = self.watched_slots.items.len > 0;
        }
        self.entries = ents;
    }

    fn sync_masks(
        self: *PackedDispatchTable,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        actions: []const general_ir.CompiledAction,
    ) error{OutOfMemory}!void {
        assert(self.use_masks);
        assert(self.entries.len <= 64);
        assert(self.watched_slots.items.len > 0);
        const n_leaves: u32 = @min(leaves.count(), 32_768);
        if (n_leaves <= self.synced_leaves) return;
        const n_w = self.watched_slots.items.len;
        if (n_leaves > self.mask_stride) {
            var new_stride: u32 = @max(self.mask_stride, 256);
            while (new_stride < n_leaves) new_stride *= 2;
            var fresh: std.ArrayList(u64) = .empty;
            errdefer fresh.deinit(gpa);
            try fresh.resize(gpa, n_w * new_stride);
            @memset(fresh.items, 0);
            if (self.synced_leaves > 0) {
                for (0..n_w) |wi| {
                    const old_s: usize = self.mask_stride;
                    const src = self.skip_masks.items[wi * old_s ..][0..self.synced_leaves];
                    const dst = fresh.items[wi * new_stride ..][0..self.synced_leaves];
                    @memcpy(dst, src);
                }
            }
            self.skip_masks.deinit(gpa);
            self.skip_masks = fresh;
            self.mask_stride = new_stride;
        }
        const stride: usize = self.mask_stride;
        for (self.entries, actions, 0..) |e, ca, ai| {
            if (e.watch_idx >= n_w) continue;
            const vbit = @as(u64, 1) << @intCast(schema.slot_var_idx[e.slot]);
            const bit = @as(u64, 1) << @intCast(ai);
            const row_off = @as(usize, e.watch_idx) * stride;
            var lid: u32 = self.synced_leaves;
            while (lid < n_leaves) : (lid += 1) {
                if ((leaves.var_mask_of(lid) & vbit) == 0) continue;
                const v = leaves.val_of(@intCast(lid));
                if (try general_ir.VmExec.eval_dispatch_val_skip(ca, pool, v)) {
                    self.skip_masks.items[row_off + lid] |= bit;
                }
            }
        }
        self.synced_leaves = n_leaves;
    }

    pub fn sync(
        self: *PackedDispatchTable,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        actions: []const general_ir.CompiledAction,
    ) error{OutOfMemory}!void {
        assert(pool.shared_perm == null);
        assert(self.entries.len == 0 or self.entries.len == actions.len);
        const n_leaves: usize = @min(leaves.count(), 32_768);
        if (n_leaves == 0 or self.entries.len == 0) return;
        if (self.use_masks) return self.sync_masks(gpa, pool, schema, leaves, actions);
        for (self.entries, actions) |*e, ca| {
            if (e.slot >= packed_row.max_flat_slots) continue;
            if (e.allow.items.len >= n_leaves) continue;
            const vbit = @as(u64, 1) << @intCast(schema.slot_var_idx[e.slot]);
            const start = e.allow.items.len;
            try e.allow.ensureTotalCapacity(gpa, n_leaves);
            var lid: usize = start;
            while (lid < n_leaves) : (lid += 1) {
                if ((leaves.var_mask_of(@intCast(lid)) & vbit) == 0) {
                    e.allow.appendAssumeCapacity(1);
                    continue;
                }
                const skip = try general_ir.VmExec.eval_dispatch_val_skip(
                    ca,
                    pool,
                    leaves.val_of(@intCast(lid)),
                );
                e.allow.appendAssumeCapacity(@intFromBool(!skip));
            }
        }
    }

    pub inline fn active_mask(
        self: *const PackedDispatchTable,
        cur_slots: []const packed_row.LeafId,
        n_actions: usize,
    ) u64 {
        assert(self.use_masks);
        assert(n_actions <= 64);
        assert(self.skip_masks.items.len == self.watched_slots.items.len * self.mask_stride);
        var active = all_action_bits(n_actions);
        const synced = self.synced_leaves;
        const stride: usize = self.mask_stride;
        const masks = self.skip_masks.items;
        for (self.watched_slots.items, 0..) |slot, wi| {
            const lid = cur_slots[slot];
            if (lid < synced) active &= ~masks[wi * stride + lid];
        }
        return active;
    }

    pub inline fn compute_active_mask(
        self: *const PackedDispatchTable,
        cur_slots: []const packed_row.LeafId,
        n_actions: usize,
    ) u64 {
        assert(n_actions <= 64);
        assert(self.entries.len == 0 or self.entries.len >= n_actions);
        if (self.use_masks) return self.active_mask(cur_slots, n_actions);
        if (self.entries.len == 0) return all_action_bits(n_actions);
        var active: u64 = 0;
        for (0..n_actions) |ai| {
            if (!self.should_skip(ai, cur_slots)) active |= (@as(u64, 1) << @intCast(ai));
        }
        return active;
    }

    pub inline fn should_skip(
        self: *const PackedDispatchTable,
        ai: usize,
        cur_slots: []const packed_row.LeafId,
    ) bool {
        assert(self.entries.len == 0 or ai < self.entries.len);
        if (ai >= self.entries.len) return false;
        const e = &self.entries[ai];
        if (e.slot >= cur_slots.len) return false;
        const lid = cur_slots[e.slot];
        return lid < e.allow.items.len and e.allow.items[lid] == 0;
    }
};

pub const LeafPredEntry = struct {
    clause_idx: u32 = 0,
    var_idx: u16 = 0,
    single_slot: u16 = general_ir.invalid_u16,
    is_2d: bool = false,
    k1: ValueId = none,
    k2: ValueId = none,
    allow: std.ArrayList(u8) = .empty,
};

pub const InvNodeId = @FieldType(eval.Pred, "node");
pub const invalid_inv_node: InvNodeId = std.math.maxInt(InvNodeId);

pub const InvSlotGuard = struct {
    source_node: InvNodeId = invalid_inv_node,
    slot: u16 = general_ir.invalid_u16,
    var_idx: u16 = general_ir.invalid_u16,
    const_val: ValueId = none,
    inv_read_mask: u64 = std.math.maxInt(u64),
    skip_when_eq: bool = false,
    is_set: bool = false,
    skip_leaf: std.ArrayList(u8) = .empty,
};

/// Per-leaf truth cache for value-only `forall_fcn1` / `forall_fcn2` clauses (e.g.
/// `clock[p] <= maxClock`, `Len(network[p][q]) <= 3`), synced on master for lock-free worker reads.
pub fn node_all_direct_leaves(schema: *const packed_row.PackedSchema, ni: u16) bool {
    assert(schema.active);
    assert(ni < schema.nodes.len);
    const nd = schema.nodes[ni];
    if (nd.kind == .leaf or nd.kind == .bitset_set or nd.len == 0) return false;
    assert(nd.slot_count >= nd.len);
    if (nd.uniform) return schema.nodes[nd.child_node].kind == .leaf;
    var k: u16 = 0;
    while (k < nd.len) : (k += 1) {
        if (schema.nodes[nd.child_node + k].kind != .leaf) return false;
    }
    return true;
}

pub const LeafPredCache = struct {
    entries: []LeafPredEntry = &.{},
    clause_to_row: []u16 = &.{},
    inv_guards: []InvSlotGuard = &.{},
    unguarded_inv_read_mask: u64 = std.math.maxInt(u64),
    has_inv_guards: bool = false,
    rej_inv_cache: rej_cache_mod.RejectedInvCache = .{},
    set_grow_memo: rej_cache_mod.SetGrowElemMemo = .{},
    init_vm_steps: u64 = 0,
    jit_steps_snap: u64 = 0,
    jit_head_snap: u64 = 0,

    pub const unknown: u8 = 0;
    pub const violated: u8 = 1;
    pub const hold: u8 = 2;
    pub const fallback: u8 = 3;

    pub inline fn note_jit_compile(self: *LeafPredCache, steps: u64, head: u32) void {
        assert(self.entries.len <= std.math.maxInt(u16));
        assert(head <= std.math.maxInt(u32));
        if (self.jit_head_snap == 0 and head > 0 and steps > self.init_vm_steps) {
            self.jit_steps_snap = steps - self.init_vm_steps;
            self.jit_head_snap = head;
        }
    }

    pub inline fn steps_per_parent(self: *const LeafPredCache, steps: u64, head: u32) u64 {
        assert(self.entries.len <= std.math.maxInt(u16));
        assert(head <= std.math.maxInt(u32));
        if (self.jit_head_snap > 0) return self.jit_steps_snap / self.jit_head_snap;
        if (head == 0 or steps <= self.init_vm_steps) return 0;
        return (steps - self.init_vm_steps) / @as(u64, head);
    }

    pub fn deinit(self: *LeafPredCache, gpa: std.mem.Allocator) void {
        assert(self.entries.len <= std.math.maxInt(u16));
        for (self.entries) |*e| e.allow.deinit(gpa);
        if (self.entries.len > 0) gpa.free(self.entries);
        if (self.clause_to_row.len > 0) gpa.free(self.clause_to_row);
        for (self.inv_guards) |*g| g.skip_leaf.deinit(gpa);
        if (self.inv_guards.len > 0) gpa.free(self.inv_guards);
        self.rej_inv_cache.deinit(gpa);
        self.set_grow_memo.deinit(gpa);
        self.* = .{};
        assert(self.entries.len == 0);
    }

    /// The first slot key of node `ni`, or null when it cannot be read (not out of memory).
    fn slot_key_first(
        schema: *const packed_row.PackedSchema,
        pool: *value.ValuePool,
        ni: u16,
    ) error{OutOfMemory}!?ValueId {
        assert(schema.active);
        assert(ni < schema.nodes.len);
        return schema.slot_key_val(pool, ni, 0) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
    }

    fn schema_dom_subset(
        schema: *const packed_row.PackedSchema,
        pool: *value.ValuePool,
        ni: u16,
        dom: ValueId,
    ) error{OutOfMemory}!bool {
        assert(ni < schema.nodes.len);
        assert(dom != none);
        const nd = schema.nodes[ni];
        assert(nd.kind != .leaf);
        var i: u16 = 0;
        while (i < nd.len) : (i += 1) {
            const kv = schema.slot_key_val(pool, ni, i) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            const m = (packed_row.fast_set_mem(pool, kv, dom) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            }) orelse return false;
            if (!m) return false;
        }
        return true;
    }

    pub fn init_clauses(
        self: *LeafPredCache,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        pool: *value.ValuePool,
        clauses: []const general_ir.CompiledInvClause,
        pcode: *const general_ir.PackedCode,
    ) error{OutOfMemory}!void {
        assert(schema.active);
        assert(self.entries.len == 0);
        if (clauses.len == 0) return;
        const map = try gpa.alloc(u16, clauses.len);
        errdefer gpa.free(map);
        @memset(map, general_ir.invalid_u16);
        var list: std.ArrayList(LeafPredEntry) = .empty;
        errdefer list.deinit(gpa);
        var need_set_grow_memo = false;
        for (clauses, 0..) |cl, ci| {
            if (cl.kind == .forall_set_grow and cl.other_read_mask == 0) {
                need_set_grow_memo = true;
            }
            if (try try_add_single_slot_clause(gpa, schema, pcode, cl, ci, map, &list)) continue;
            if (!cl.value_only or cl.single_entry == general_ir.invalid_pc) continue;
            if (cl.target_var >= schema.n_vars) continue;
            const root_ni = schema.var_roots[cl.target_var];
            const nd = schema.nodes[root_ni];
            if (nd.kind == .leaf or nd.len == 0) continue;
            if (cl.kind == .forall_fcn1) {
                if (!node_all_direct_leaves(schema, root_ni)) continue;
                if (!try schema_dom_subset(schema, pool, root_ni, cl.dom1)) continue;
                const k1 = (try slot_key_first(schema, pool, root_ni)) orelse continue;
                map[ci] = @intCast(list.items.len);
                try list.append(gpa, .{
                    .clause_idx = @intCast(ci),
                    .var_idx = cl.target_var,
                    .is_2d = false,
                    .k1 = k1,
                });
            } else if (cl.kind == .forall_fcn2) {
                if (!nd.uniform or nd.kind == .bitset_set or nd.child_node >= schema.nodes.len) {
                    continue;
                }
                if (!node_all_direct_leaves(schema, nd.child_node)) continue;
                if (!try schema_dom_subset(schema, pool, root_ni, cl.dom1)) continue;
                if (!try schema_dom_subset(schema, pool, nd.child_node, cl.dom2)) continue;
                const k1 = (try slot_key_first(schema, pool, root_ni)) orelse continue;
                const k2 = (try slot_key_first(schema, pool, nd.child_node)) orelse continue;
                map[ci] = @intCast(list.items.len);
                try list.append(gpa, .{
                    .clause_idx = @intCast(ci),
                    .var_idx = cl.target_var,
                    .is_2d = true,
                    .k1 = k1,
                    .k2 = k2,
                });
            }
        }
        if (need_set_grow_memo) {
            self.set_grow_memo = try rej_cache_mod.SetGrowElemMemo.init(gpa);
        }
        if (list.items.len == 0) {
            gpa.free(map);
            return;
        }
        self.entries = try list.toOwnedSlice(gpa);
        self.clause_to_row = map;
    }

    fn try_add_single_slot_clause(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        pcode: *const general_ir.PackedCode,
        cl: general_ir.CompiledInvClause,
        ci: usize,
        map: []u16,
        list: *std.ArrayList(LeafPredEntry),
    ) error{OutOfMemory}!bool {
        assert(schema.active);
        assert(ci < map.len);
        if (cl.kind != .general or cl.entry == general_ir.invalid_pc) return false;
        if (ci >= pcode.clause_entries.len or ci >= pcode.clause_slot_masks.len) return false;
        if (pcode.clause_entries[ci] == general_ir.invalid_pc) return false;
        if (ci < pcode.clause_type_check.len and
            pcode.clause_type_check[ci] != general_ir.invalid_u16) return false;
        const slot = packed_row.slot_mask_single(pcode.clause_slot_masks[ci]) orelse return false;
        if (slot >= schema.total_slots or schema.slot_is_raw[slot]) return false;
        const vi = schema.slot_var_idx[slot];
        if (vi >= schema.n_vars) return false;
        if (cl.read_cur_mask != (@as(u64, 1) << @intCast(vi))) return false;
        map[ci] = @intCast(list.items.len);
        try list.append(gpa, .{
            .clause_idx = @intCast(ci),
            .var_idx = vi,
            .single_slot = slot,
        });
        return true;
    }

    pub fn sync(
        self: *LeafPredCache,
        gpa: std.mem.Allocator,
        vm: *general_ir.VmExec,
        env: *ModelEnv,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        pcode: *const general_ir.PackedCode,
        type_cache: *const packed_row.LeafRangeCache,
    ) error{OutOfMemory}!void {
        assert(env.pool.shared_perm == null);
        assert(schema.active);
        const n_leaves: usize = @min(leaves.count(), packed_row.max_leaf_cache_entries);
        if (n_leaves == 0 or (self.entries.len == 0 and !self.has_inv_guards)) return;
        if (self.entries.len == 0) {
            return self.sync_inv_guards(gpa, &env.pool, leaves, n_leaves);
        }
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        const saved_rec_model = vm.rec_memo_model;
        const saved_rec_probes = vm.rec_memo_probes;
        const saved_rec_hits = vm.rec_memo_hits;
        defer {
            if (vm.rec_memo_model == saved_rec_model) {
                vm.rec_memo_probes = saved_rec_probes;
                vm.rec_memo_hits = saved_rec_hits;
            } else {
                @memset(&vm.rec_memo_probes, 0);
                @memset(&vm.rec_memo_hits, 0);
            }
        }
        var dummy: [packed_row.max_flat_slots]packed_row.LeafId = @splat(0);
        const slots = dummy[0..schema.total_slots];
        for (self.entries) |*e| {
            if (e.allow.items.len >= n_leaves) continue;
            try sync_pred_entry(
                gpa,
                vm,
                env,
                schema,
                leaves,
                pcode,
                type_cache,
                slots,
                e,
                n_leaves,
            );
        }
        try self.sync_inv_guards(gpa, &env.pool, leaves, n_leaves);
    }

    pub fn init_inv_guards(
        self: *LeafPredCache,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        env: *const ModelEnv,
        pcode: *const general_ir.PackedCode,
    ) error{OutOfMemory}!void {
        assert(schema.active);
        assert(self.inv_guards.len == 0);
        const invs = env.invariants.items;
        const compiled = env.compiled.invariants;
        if (invs.len == 0 or compiled.len < invs.len) return;
        const guards = try gpa.alloc(InvSlotGuard, invs.len);
        errdefer gpa.free(guards);
        @memset(guards, .{});
        var any = false;
        var unguarded_mask: u64 = 0;
        for (invs, 0..) |inv, k| {
            const ci = compiled[k];
            const rmask: u64 = if (ci.source_node == inv.node and ci.masks_closed and
                ci.is_pure_total)
                (if (ci.all_covered) 0 else ci.read_cur_mask)
            else
                std.math.maxInt(u64);
            if (match_inv_slot_guard(schema, &env.compiled, pcode, inv.node, ci, k)) |g| {
                guards[k] = g;
                guards[k].inv_read_mask = rmask;
                any = true;
            } else {
                unguarded_mask |= rmask;
            }
        }
        if (!any) {
            gpa.free(guards);
            return;
        }
        self.inv_guards = guards;
        self.unguarded_inv_read_mask = unguarded_mask;
        self.has_inv_guards = true;
    }

    fn sync_inv_guards(
        self: *LeafPredCache,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        leaves: *const packed_row.PackedLeafPool,
        n_leaves: usize,
    ) error{OutOfMemory}!void {
        assert(pool.shared_perm == null);
        assert(n_leaves <= packed_row.max_leaf_cache_entries);
        if (!self.has_inv_guards) return;
        const err_len = pool.err_msg.items.len;
        defer pool.restore_err_len(err_len);
        for (self.inv_guards) |*g| {
            if (g.slot == general_ir.invalid_u16 or g.skip_leaf.items.len >= n_leaves) continue;
            const start = g.skip_leaf.items.len;
            try g.skip_leaf.ensureTotalCapacity(gpa, n_leaves);
            const vbit = @as(u64, 1) << @intCast(g.var_idx);
            const check_all = n_leaves <= 4096;
            var lid: usize = start;
            while (lid < n_leaves) : (lid += 1) {
                if (!check_all and (leaves.var_mask_of(@intCast(lid)) & vbit) == 0) {
                    g.skip_leaf.appendAssumeCapacity(0);
                    continue;
                }
                const skip = try eval_guard_leaf_skip(pool, g, leaves.val_of(@intCast(lid)));
                pool.restore_err_len(err_len);
                g.skip_leaf.appendAssumeCapacity(@intFromBool(skip));
            }
        }
    }

    pub inline fn can_skip_guarded_inv(
        self: *const LeafPredCache,
        inv_idx: usize,
        node: InvNodeId,
        slots: []const packed_row.LeafId,
    ) bool {
        assert(slots.len <= packed_row.max_flat_slots);
        assert(node != invalid_inv_node);
        if (!self.has_inv_guards or inv_idx >= self.inv_guards.len) return false;
        const g = &self.inv_guards[inv_idx];
        if (g.slot >= slots.len or g.source_node != node) return false;
        const lid = slots[g.slot];
        return lid < g.skip_leaf.items.len and g.skip_leaf.items[lid] != 0;
    }

    pub inline fn any_inv_may_fail(
        self: *const LeafPredCache,
        changed_mask: u64,
        inv_read_mask: u64,
        t_slots: []const packed_row.LeafId,
        n_invs: usize,
    ) bool {
        assert(t_slots.len <= packed_row.max_flat_slots);
        assert(n_invs <= std.math.maxInt(u32));
        if ((changed_mask & inv_read_mask) == 0) return false;
        if (!self.has_inv_guards or n_invs != self.inv_guards.len) return true;
        if ((changed_mask & self.unguarded_inv_read_mask) != 0) return true;
        for (self.inv_guards) |*g| {
            if (g.slot == general_ir.invalid_u16) continue;
            if (g.slot >= t_slots.len) return true;
            if ((changed_mask & g.inv_read_mask) == 0) continue;
            const lid = t_slots[g.slot];
            if (lid >= g.skip_leaf.items.len or g.skip_leaf.items[lid] == 0) return true;
        }
        return false;
    }

    fn sync_pred_entry(
        gpa: std.mem.Allocator,
        vm: *general_ir.VmExec,
        env: *ModelEnv,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        pcode: *const general_ir.PackedCode,
        type_cache: *const packed_row.LeafRangeCache,
        slots: []packed_row.LeafId,
        e: *LeafPredEntry,
        n_leaves: usize,
    ) error{OutOfMemory}!void {
        assert(schema.active);
        assert(e.allow.items.len < n_leaves);
        const err_len = env.pool.err_msg.items.len;
        const cl = env.compiled.inv_clauses[e.clause_idx];
        const is_single = e.single_slot != general_ir.invalid_u16;
        const entries = if (is_single) pcode.clause_entries else pcode.clause_single_entries;
        const use_pc = pcode.code.len > 0 and e.clause_idx < entries.len and
            entries[e.clause_idx] != general_ir.invalid_pc;
        const entry = if (use_pc)
            entries[e.clause_idx]
        else if (is_single)
            cl.entry
        else
            cl.single_entry;
        const st = if (is_single) e.single_slot else schema.var_slot_start[e.var_idx];
        const vbit = @as(u64, 1) << @intCast(e.var_idx);
        const start = e.allow.items.len;
        try e.allow.ensureTotalCapacity(gpa, n_leaves);
        var pctx: general_ir.PackedExecCtx = .{
            .schema = schema,
            .leaves = leaves,
            .cur_slots = slots,
            .code = if (use_pc) pcode.code else null,
            .spans = if (use_pc) pcode.spans else null,
            .rec_entries = if (use_pc) pcode.rec_entries else &.{},
            .bitset_descs = if (use_pc) pcode.bitset_descs else &.{},
            .bitset_masks = if (use_pc) pcode.bitset_masks else &.{},
            .pcode = if (use_pc) pcode else null,
            .type_cache = if (use_pc and pcode.type_sets.len > 0) type_cache else null,
        };
        const locals_buf = [_]ValueId{ e.k1, e.k2 };
        const locals: []const ValueId = if (e.is_2d) locals_buf[0..2] else locals_buf[0..1];
        const check_all = n_leaves <= 512;
        const smark = env.pool.push_scratch_mark();
        defer env.pool.pop_scratch_mark(smark);
        var lid: usize = start;
        while (lid < n_leaves) : (lid += 1) {
            if (!check_all and (leaves.var_mask_of(@intCast(lid)) & vbit) == 0) {
                e.allow.appendAssumeCapacity(unknown);
                continue;
            }
            slots[st] = @intCast(lid);
            pctx.state_fp_len = 0;
            const res = if (is_single)
                try vm.eval_bool_packed(&env.compiled, entry, env, &pctx)
            else
                try vm.eval_bool_with_locals(&env.compiled, entry, env, &.{}, &pctx, locals);
            env.pool.restore_err_len(err_len);
            if (env.pool.scratch_count() > smark.entries) env.pool.rewind_scratch(smark);
            const code: u8 = switch (res) {
                .ok => |b| if (b) hold else violated,
                .fallback, .eval_failed => fallback,
            };
            e.allow.appendAssumeCapacity(code);
        }
        slots[st] = 0;
    }

    pub inline fn row_of(self: *const LeafPredCache, clause_idx: u32) ?*const LeafPredEntry {
        assert(self.entries.len <= std.math.maxInt(u16));
        if (clause_idx >= self.clause_to_row.len) return null;
        const ri = self.clause_to_row[clause_idx];
        if (ri == general_ir.invalid_u16) return null;
        return &self.entries[ri];
    }

    pub inline fn query(entry: *const LeafPredEntry, lid: packed_row.LeafId) u8 {
        assert(entry.allow.items.len <= packed_row.max_global_leaves);
        if (!packed_row.is_base_leaf(lid)) return unknown;
        if (lid >= entry.allow.items.len) return unknown;
        return entry.allow.items[lid];
    }
};

fn slot_from_load_inst(schema: *const packed_row.PackedSchema, inst: general_ir.Inst) ?u16 {
    assert(schema.active);
    assert(schema.total_slots <= packed_row.max_flat_slots);
    if (inst.op == .load_cur_slot and inst.flags == 0) {
        if (inst.a < schema.total_slots and !schema.slot_is_raw[inst.a]) return inst.a;
        return null;
    }
    if (inst.op == .load_cur_var and inst.flags == 0 and inst.a < schema.n_vars) {
        if (schema.nodes[schema.var_roots[inst.a]].kind != .leaf) return null;
        const s = schema.var_slot_start[inst.a];
        if (s < schema.total_slots and !schema.slot_is_raw[s]) return s;
    }
    return null;
}

fn const_val_from_load_inst(
    model: *const general_ir.CompiledModel,
    pcode: *const general_ir.PackedCode,
    use_pc: bool,
    inst: general_ir.Inst,
) ?ValueId {
    assert(model.code.len == model.spans.len);
    assert(pcode.code.len == pcode.spans.len);
    if (inst.op == .load_const) {
        if (inst.a >= model.consts.len) return null;
        const v = model.consts[inst.a];
        return if (v == none) null else v;
    }
    if (use_pc and inst.op == .load_packed_const) {
        if (inst.a >= pcode.extra_consts.len) return null;
        const v = pcode.extra_consts[inst.a];
        return if (v == none) null else v;
    }
    return null;
}

fn match_inv_slot_guard(
    schema: *const packed_row.PackedSchema,
    model: *const general_ir.CompiledModel,
    pcode: *const general_ir.PackedCode,
    node: InvNodeId,
    ci: general_ir.CompiledPred,
    inv_idx: usize,
) ?InvSlotGuard {
    assert(schema.active);
    assert(node != invalid_inv_node);
    if (ci.source_node != node or ci.history_idx != general_ir.invalid_u16) return null;
    const use_pc = pcode.code.len > 0 and inv_idx < pcode.inv_entries.len and
        pcode.inv_entries[inv_idx] != general_ir.invalid_pc;
    const code = if (use_pc) pcode.code else model.code;
    const entry = if (use_pc) pcode.inv_entries[inv_idx] else ci.entry;
    if (entry == general_ir.invalid_pc or @as(usize, entry) + 4 >= code.len) return null;
    const op0 = code[entry];
    const op1 = code[entry + 1];
    const op2 = code[entry + 2];
    const op3 = code[entry + 3];
    if (op3.op != .imp_check and op3.op != .jmp_true_keep) return null;
    const target: usize = @as(usize, entry) + op3.a;
    if (target >= code.len or code[target].op != .ret_bool) return null;
    const is_imp = op3.op == .imp_check;
    var slot_opt: ?u16 = null;
    var cval_opt: ?ValueId = null;
    var is_set = false;
    var positive = false;
    if (op2.op == .eq or op2.op == .ne) {
        positive = op2.op == .eq;
        if (slot_from_load_inst(schema, op0)) |s| {
            if (const_val_from_load_inst(model, pcode, use_pc, op1)) |cv| {
                slot_opt = s;
                cval_opt = cv;
            }
        } else if (const_val_from_load_inst(model, pcode, use_pc, op0)) |cv| {
            if (slot_from_load_inst(schema, op1)) |s| {
                slot_opt = s;
                cval_opt = cv;
            }
        }
    } else if (op2.op == .in_set or op2.op == .not_in_set) {
        is_set = true;
        positive = op2.op == .in_set;
        if (slot_from_load_inst(schema, op0)) |s| {
            if (const_val_from_load_inst(model, pcode, use_pc, op1)) |cv| {
                slot_opt = s;
                cval_opt = cv;
            }
        }
    }
    const slot = slot_opt orelse return null;
    const cval = cval_opt orelse return null;
    return .{
        .source_node = node,
        .slot = slot,
        .var_idx = schema.slot_var_idx[slot],
        .const_val = cval,
        .skip_when_eq = if (is_imp) !positive else positive,
        .is_set = is_set,
    };
}

fn eval_guard_leaf_skip(
    pool: *value.ValuePool,
    g: *const InvSlotGuard,
    lvid: ValueId,
) error{OutOfMemory}!bool {
    assert(lvid != none);
    assert(g.const_val != none);
    const matched: bool = if (g.is_set) blk: {
        const m = (packed_row.fast_set_mem(pool, lvid, g.const_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        }) orelse return false;
        break :blk m;
    } else blk: {
        if (lvid == g.const_val) break :blk true;
        break :blk pool.value_eq(lvid, g.const_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
    };
    return matched == g.skip_when_eq;
}

test "inv_slot_guard: skips var=Const=>Body safely, catches violations and type-mismatch errors" {
    const t = std.testing;
    const th = @import("general_bfs_test_helpers.zig");
    const types = @import("types.zig");
    const Helper = struct {
        fn run(spec: []const u8, cfg_src: []const u8) !types.CheckResult {
            var m: th.Model = undefined;
            try th.open_model(&m, spec, cfg_src);
            defer m.deinit();
            return m.check(.{ .workers = 1, .check_deadlock = false });
        }
    };
    const viol_spec =
        \\---- MODULE GuardViol ----
        \\EXTENDS Naturals
        \\VARIABLES pc, x
        \\Init == pc = "a" /\ x = 0
        \\Step == /\ pc = "a"
        \\        /\ IF x < 3 THEN x' = x + 1 /\ pc' = "a"
        \\           ELSE x' = x /\ pc' = "Done"
        \\Done == pc = "Done" /\ UNCHANGED <<pc, x>>
        \\Next == Step \/ Done
        \\TypeOK == pc \in {"a", "Done"} /\ x \in 0..3
        \\Post == pc = "Done" => x = 99
        \\====
    ;
    var r1 = try Helper.run(
        viol_spec,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Post\nCHECK_DEADLOCK FALSE\n",
    );
    defer r1.deinit(t.allocator);
    try t.expectEqual(types.CheckStatus.invariant, r1.status);
    try t.expectEqualStrings("Post", r1.violated_name.?);
    try t.expectEqual(@as(u32, 5), r1.depth);

    // Type mismatch in guard (pc becomes integer 42 vs "Done") MUST raise runtime_error.
    const err_spec =
        \\---- MODULE GuardTypeErr ----
        \\EXTENDS Naturals
        \\VARIABLES pc, x
        \\Init == pc = "a" /\ x = 0
        \\Next == pc = "a" /\ pc' = 42 /\ x' = 1
        \\Post == pc = "Done" => x = 0
        \\====
    ;
    var r2 = try Helper.run(
        err_spec,
        "INIT Init\nNEXT Next\nINVARIANT Post\nCHECK_DEADLOCK FALSE\n",
    );
    defer r2.deinit(t.allocator);
    try t.expectEqual(types.CheckStatus.runtime_error, r2.status);
    try t.expectEqual(types.eval_code_invariant, r2.eval_code);
}
