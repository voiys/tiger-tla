//! Checker packed-mode setup: view vars, dense bitmap and packed symmetry.
const ast = @import("ast.zig");
const std = @import("std");
const assert = std.debug.assert;
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval_cold = @import("eval_cold.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const plan_mod = @import("plan.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const node_all_direct_leaves = dispatch_mod.node_all_direct_leaves;

const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_par_init = @import("general_bfs_ck_par_init.zig");
const gb_psym = @import("general_bfs_psym.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const PackedSymPlan = gb_psym.PackedSymPlan;

const dense_max_states = Checker.dense_max_states;
const dense_min_states = Checker.dense_min_states;
const ViewHead = Checker.ViewHead;

/// Peels labels and zero-arity definitions off a VIEW expression: stops at a state variable
/// (`var_idx` set) or at the first other node, which the caller classifies.
pub fn peel_view_node(
    self: *const Checker,
    nid0: ast.NodeId,
    env0: u32,
) BfsError!?ViewHead {
    assert(nid0 != intern.invalid_id);
    assert(env0 < self.env.cells.items.len);
    assert(self.n <= 64);
    var nid = nid0;
    var env_id = env0;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        switch (self.env.node(nid)) {
            .label => |lb| nid = lb.body,
            .ident => |id| {
                const res_r = self.env.resolve_ref(id.name, id.module_alias, env_id, &.{});
                const res = (try eval_cold.or_oom(res_r)) orelse return null;
                if (res.kind != .sym) return null;
                if (res.sym.kind == .variable) {
                    const vi = self.env.var_index.get(res.name) orelse return null;
                    if (vi >= self.n) return null;
                    return .{ .nid = nid, .env_id = env_id, .var_idx = @intCast(vi) };
                }
                if (res.sym.kind != .def) return null;
                const d = res.sym.id;
                const sc = res.scope;
                if (self.env.def_impure.items[d] or self.env.def_over.contains(d)) return null;
                const def = self.env.def_of(d);
                if (def.body == intern.invalid_id or def.is_recursive or
                    self.env.def_params(d).len != 0) return null;
                nid = def.body;
                env_id = self.env.scopes.items[sc].root;
            },
            else => return .{ .nid = nid, .env_id = env_id },
        }
    }
    return null;
}

/// A pure tuple tree is injective on its leaves, including aliases and repeats.
/// Bound both depth and DAG expansion. Uncertain references use the evaluator.
pub fn resolve_view_var_mask(self: *const Checker) BfsError!?u64 {
    assert(self.env.frozen);
    assert(self.n == self.env.var_count());
    const v = self.env.view orelse return std.math.maxInt(u64);
    if (self.n == 0 or self.n > 64) return null;
    const Frame = struct { args: []const ast.NodeId, env: u32 };
    var stack: [17]Frame = undefined;
    stack[0] = .{ .args = (&v.node)[0..1], .env = v.env };
    var depth: usize = 1;
    var budget: usize = 4096;
    var mask: u64 = 0;
    while (depth > 0) {
        const f = &stack[depth - 1];
        if (f.args.len == 0) {
            depth -= 1;
            continue;
        }
        if (budget == 0) return null;
        budget -= 1;
        const h = (try self.peel_view_node(f.args[0], f.env)) orelse return null;
        f.args = f.args[1..];
        if (h.var_idx) |vi| {
            mask |= @as(u64, 1) << vi;
            continue;
        }
        if (depth == stack.len) return null;
        const nd = self.env.node(h.nid);
        if (nd != .op or nd.op.kind != .tuple) return null;
        const args = self.env.node_ids(nd.op.args);
        if (args.len == 0) return null;
        stack[depth] = .{ .args = args, .env = h.env_id };
        depth += 1;
    }
    return if (mask != 0) mask else null;
}

pub fn can_init_packed(self: *const Checker) BfsError!bool {
    assert(self.metadata_valid());
    assert(!self.packed_active);
    if (self.packed_disabled or self.env.loaded_trace_len > 0) return false;
    if (self.frontier == null and (!self.record or !self.allow_packed_record)) return false;
    if (self.hooks) |h| {
        if (h.on_step_fn != null) return false;
        if (h.periodic_live_fn != null and h.periodic_live_packed_fn == null) return false;
    }
    const bad_view = (try self.resolve_view_var_mask()) == null or
        (self.env.view != null and
            ((self.has_symmetry() and (self.direct_sym.small_m < 2 or
                self.direct_sym.small_m > 24)) or self.record));
    const bad_sym = self.has_symmetry() and !self.direct_sym.active();
    return !(self.disk_frontier_active() or self.opts.store_dir != null or
        self.fp_spill_limit > 0 or self.opts.checkpoint_mins > 0 or
        self.opts.checkpoint_levels > 0 or bad_view or
        bad_sym or self.por_plan.active() or
        self.opts.continue_on_error or self.opts.wants_exact_graph() or
        self.exact_keys_active() or self.opts.force_zero_fp or
        !self.env.compiled.parallel_safe);
}

pub fn try_init_packed(self: *Checker) BfsError!void {
    assert(self.metadata_valid());
    assert(!self.packed_active);
    if (!try self.can_init_packed()) return;
    const n_inits = self.count();
    if (self.n == 0 or self.n > packed_row.max_vars or n_inits == 0) return;
    var schema = packed_row.PackedSchema.infer_from_inits_ext(
        self.gpa,
        &self.env.pool,
        self.states.items[0 .. n_inits * self.n],
        self.n,
        &self.env.compiled.var_subset_univ,
        &self.packed_var_max_depth,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return,
    };
    if (!schema.active) {
        if (self.packed_restarts > 0) self.packed_disabled = true;
        return;
    }
    errdefer schema.deinit(self.gpa);
    schema.view_var_mask = (try self.resolve_view_var_mask()).?;
    var leaves: packed_row.PackedLeafPool = .empty;
    errdefer leaves.deinit(self.gpa);
    const dst_list = if (self.frontier) |*front| &front.curr_packed else &self.packed_rows;
    var sym_plan: PackedSymPlan = .{};
    errdefer sym_plan.deinit(self.gpa);
    const ok = try self.pack_init_rows(&schema, &leaves, dst_list, n_inits) and
        (!self.has_symmetry() or try self.init_packed_sym_plan(&schema, &leaves, &sym_plan));
    const rows = dst_list.items;
    if (!ok or !try self.rehash_inits_packed(&schema, &leaves, &sym_plan, rows, n_inits)) {
        sym_plan.deinit(self.gpa);
        dst_list.clearRetainingCapacity();
        leaves.deinit(self.gpa);
        schema.deinit(self.gpa);
        return;
    }
    if (self.frontier == null) {
        var store = packed_row.PackedRowStore.init(schema.total_slots, schema.has_raw_slots);
        errdefer store.deinit(self.gpa);
        const stride: usize = schema.total_slots;
        var i: u32 = 0;
        while (i < n_inits) : (i += 1) {
            try store.append_row(self.gpa, dst_list.items[i * stride ..][0..stride]);
        }
        dst_list.clearRetainingCapacity();
        self.packed_all = store;
        self.states.clearAndFree(self.gpa);
    }
    self.packed_schema = schema;
    schema = .empty;
    self.packed_leaves = leaves;
    leaves = .empty;
    self.packed_sym = sym_plan;
    sym_plan = .{};
    self.packed_active = true;
    if (self.env.view != null) self.view_keys.clearAndFree(self.gpa);
    self.pure_state_constraints_only = compute_pure_state_constraints_base(self);
    try self.init_packed_tables();
    self.pure_state_constraints_only = self.compute_pure_state_constraints_only();
    self.packed_inv_read_mask = self.compute_packed_inv_read_mask();
    try self.try_init_dense_bitmap(n_inits);
}

pub fn compute_packed_inv_read_mask(self: *const Checker) u64 {
    assert(self.packed_active);
    assert(self.env.frozen);
    if (self.env.invariants.items.len == 0) return 0;
    const compiled = self.env.compiled.invariants;
    if (compiled.len < self.env.invariants.items.len) return std.math.maxInt(u64);
    var mask: u64 = 0;
    for (self.env.invariants.items, 0..) |inv, i| {
        const ci = compiled[i];
        if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) {
            return std.math.maxInt(u64);
        }
        if (ci.all_covered) continue;
        if (ci.clause_len == 0) {
            mask |= ci.read_cur_mask;
            continue;
        }
        const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
        for (clauses) |cl| {
            if (cl.kind == .subset_univ) {
                if (self.packed_schema.bitset_univ_of_var(cl.target_var)) |univ| {
                    if (univ.univ_set == cl.range_set) continue;
                }
            }
            mask |= cl.read_cur_mask;
        }
    }
    return mask;
}

pub fn find_var_dense_rc(self: *const Checker, vi: usize) ?u16 {
    assert(self.packed_active);
    assert(vi < self.packed_schema.n_vars);
    assert(self.env.frozen);
    const compiled = self.env.compiled.invariants;
    const root_idx = self.packed_schema.var_roots[vi];
    const nd = self.packed_schema.nodes[root_idx];
    for (self.env.invariants.items, 0..) |inv, i| {
        if (i >= compiled.len) break;
        const ci = compiled[i];
        if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) continue;
        if (ci.clause_len == 0) continue;
        const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
        for (clauses) |cl| {
            if (cl.target_var != vi or cl.range_cache_idx >= self.env.compiled.range_sets.len) {
                continue;
            }
            if (cl.kind == .fcn_set1 and nd.kind != .leaf and nd.kind != .bitset_set and
                node_all_direct_leaves(&self.packed_schema, root_idx))
            {
                return cl.range_cache_idx;
            }
            if (cl.kind == .fcn_set2 and nd.kind != .leaf and nd.kind != .bitset_set and
                nd.uniform and nd.child_node < self.packed_schema.nodes.len and
                node_all_direct_leaves(&self.packed_schema, nd.child_node))
            {
                return cl.range_cache_idx;
            }
        }
    }
    return null;
}

pub fn sync_dense_ords(self: *Checker) BfsError!void {
    assert(self.packed_active);
    assert(self.dense_active);
    const n_leaves: usize = self.packed_leaves.count();
    assert(n_leaves <= std.math.maxInt(u32));
    const pool = &self.env.pool;
    for (0..self.dense_rc_elems.len) |ri| {
        const elems = self.dense_rc_elems[ri];
        if (elems.len == 0) continue;
        const ord_row = &self.dense_ord_rows[ri];
        if (ord_row.items.len >= n_leaves) continue;
        try ord_row.ensureTotalCapacity(self.gpa, n_leaves);
        for (ord_row.items.len..n_leaves) |lid| {
            const lvid = self.packed_leaves.val_of(@intCast(lid));
            var found: u16 = general_ir.invalid_u16;
            for (elems, 0..) |ev, j| {
                const eq = pool.value_eq(lvid, ev) catch |e|
                    if (e == error.OutOfMemory) return error.OutOfMemory else false;
                if (!eq) continue;
                found = @intCast(j);
                break;
            }
            ord_row.appendAssumeCapacity(found);
        }
    }
    if (self.dense_flat_table.len > 0) self.rebuild_dense_flat_table();
}

pub fn rebuild_dense_flat_table(self: *Checker) void {
    assert(self.packed_active);
    assert(self.dense_active);
    const n_slots: usize = self.packed_schema.total_slots;
    assert(self.dense_flat_table.len == n_slots * 256);
    const invalid_w: u32 = 0x8000_0000;
    for (0..n_slots) |si| {
        const slot_tbl = self.dense_flat_table[si * 256 ..][0..256];
        @memset(slot_tbl, invalid_w);
        const w = self.dense_slot_weight[si];
        const rc = self.dense_slot_rc[si];
        if (rc == general_ir.invalid_u16) {
            const lim: usize = @min(@as(usize, self.dense_slot_radix[si]), 256);
            for (0..lim) |v| slot_tbl[v] = @as(u32, @intCast(v)) * w;
        } else {
            const ords = self.dense_ord_rows[rc].items;
            const lim: usize = @min(ords.len, 256);
            for (0..lim) |lid| {
                const o = ords[lid];
                if (o != general_ir.invalid_u16) slot_tbl[lid] = @as(u32, o) * w;
            }
        }
    }
}

pub inline fn encode_dense_state(
    self: *const Checker,
    t_slots: []const packed_row.LeafId,
) ?u32 {
    assert(self.dense_active);
    assert(t_slots.len == self.packed_schema.total_slots);
    assert(t_slots.len <= 64);
    if (self.dense_flat_table.len > 0) {
        var acc: u32 = 0;
        var err_bits: u32 = 0;
        for (t_slots, 0..) |lid, si| {
            if (lid >= 256) return null;
            const v = self.dense_flat_table[si * 256 + lid];
            err_bits |= v;
            acc +%= v;
        }
        if ((err_bits & 0x8000_0000) != 0) return null;
        return acc;
    }
    var idx: u64 = 0;
    for (t_slots, 0..) |lid, si| {
        const rad = self.dense_slot_radix[si];
        const rc = self.dense_slot_rc[si];
        const ord: u32 = if (rc == general_ir.invalid_u16) blk: {
            if (lid >= rad) return null;
            break :blk lid;
        } else blk: {
            const ord_row = self.dense_ord_rows[rc].items;
            if (lid >= ord_row.len) return null;
            const o = ord_row[lid];
            if (o == general_ir.invalid_u16) return null;
            break :blk o;
        };
        idx = idx * rad + ord;
    }
    return @intCast(idx);
}

pub fn init_dense_rc_elems(self: *Checker, rc: u16) BfsError!?u16 {
    assert(rc < self.env.compiled.range_sets.len);
    assert(rc < packed_row.max_range_caches);
    if (self.dense_rc_elems[rc].len > 0) return @intCast(self.dense_rc_elems[rc].len);
    const rset = self.env.compiled.range_sets[rc];
    const pool = &self.env.pool;
    if (!pool.is_set(rset)) return null;
    const saved_err = pool.err_msg.items.len;
    defer pool.restore_err_len(saved_err);
    const sz = pool.known_size(rset);
    if (sz == 0 or sz > 256) return null;
    if (sz < 0) {
        const en_chk = pool.elems(rset) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (pool.elem_count(en_chk) == 0 or pool.elem_count(en_chk) > 256) return null;
    }
    const en = pool.elems(rset) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    const kids = pool.kids_slice(en);
    if (kids.len == 0 or kids.len > 256) return null;
    const copy = try self.gpa.alloc(ValueId, kids.len);
    errdefer self.gpa.free(copy);
    for (kids, 0..) |k, j| {
        copy[j] = pool.promote(k) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                self.gpa.free(copy);
                return null;
            },
        };
    }
    self.dense_rc_elems[rc] = copy;
    return @intCast(copy.len);
}

pub fn clear_dense_plan(self: *Checker) void {
    assert(!self.dense_active);
    assert(self.dense_bits.len == 0);
    for (&self.dense_rc_elems) |*sl| {
        if (sl.len > 0) {
            self.gpa.free(sl.*);
            sl.* = &.{};
        }
    }
    for (&self.dense_ord_rows) |*r| r.clearRetainingCapacity();
}

pub fn try_init_dense_bitmap(self: *Checker, n_inits: u32) BfsError!void {
    assert(self.packed_active);
    assert(!self.dense_active);
    assert(self.env.frozen);
    if (self.opts.workers > 1 or self.record or self.packed_sym.active or
        self.env.view != null or self.fp_spill_limit > 0 or self.frontier == null or
        self.env.constraints.items.len > 0 or self.env.action_constraints.items.len > 0 or
        self.env.implied_actions.items.len > 0 or self.packed_schema.total_slots > 64)
    {
        return;
    }
    var total: u64 = 1;
    for (0..self.packed_schema.n_vars) |vi| {
        const st = self.packed_schema.var_slot_start[vi];
        const cnt = self.packed_schema.var_slot_count[vi];
        var rad: u16 = 0;
        var rc: u16 = general_ir.invalid_u16;
        if (self.packed_schema.bitset_univ_of_var(@intCast(vi))) |univ| {
            if (cnt != 1 or univ.elems.len > 15) {
                self.clear_dense_plan();
                return;
            }
            rad = @as(u16, 1) << @intCast(univ.elems.len);
        } else {
            const found_rc = self.find_var_dense_rc(vi) orelse {
                self.clear_dense_plan();
                return;
            };
            const r_opt = try self.init_dense_rc_elems(found_rc);
            rad = r_opt orelse {
                self.clear_dense_plan();
                return;
            };
            rc = found_rc;
        }
        for (st..st + cnt) |si| {
            self.dense_slot_radix[si] = rad;
            self.dense_slot_rc[si] = rc;
            const mul = @mulWithOverflow(total, @as(u64, rad));
            if (mul[1] != 0 or mul[0] > dense_max_states) {
                self.clear_dense_plan();
                return;
            }
            total = mul[0];
        }
    }
    if (total < dense_min_states) {
        self.clear_dense_plan();
        return;
    }
    const dense_bytes = plan_mod.dense_bitmap_bytes(total);
    if (!self.mem.try_reserve(.seen, dense_bytes)) {
        self.clear_dense_plan();
        return;
    }
    errdefer self.mem.release(.seen, dense_bytes);
    try self.activate_dense_bitmap(total, n_inits);
}

pub fn activate_dense_bitmap(self: *Checker, total: u64, n_inits: u32) BfsError!void {
    assert(total >= dense_min_states);
    assert(total <= dense_max_states);
    assert(self.packed_active);
    assert(!self.dense_active);
    const n_words: usize = @intCast((total + 63) / 64);
    const bits = try self.gpa.alloc(u64, n_words);
    errdefer self.gpa.free(bits);
    @memset(bits, 0);
    const stride: usize = self.packed_schema.total_slots;
    var flat_ok = stride > 0 and stride <= 64;
    var w_acc: u32 = 1;
    var si_r: usize = stride;
    while (si_r > 0) {
        si_r -= 1;
        self.dense_slot_weight[si_r] = w_acc;
        const rad = self.dense_slot_radix[si_r];
        if (rad > 256) flat_ok = false;
        w_acc *%= @as(u32, rad);
    }
    if (flat_ok) {
        const tbl = try self.gpa.alloc(u32, stride * 256);
        @memset(tbl, 0x8000_0000);
        self.dense_flat_table = tbl;
    }
    self.dense_bits = bits;
    self.dense_active = true;
    try self.sync_dense_ords();
    const front = &self.frontier.?;
    for (0..n_inits) |i| {
        const init_row = front.curr_packed.items[i * stride ..][0..stride];
        const idx = self.encode_dense_state(init_row) orelse {
            self.dense_active = false;
            self.gpa.free(self.dense_bits);
            self.dense_bits = &.{};
            if (self.dense_flat_table.len > 0) {
                self.gpa.free(self.dense_flat_table);
                self.dense_flat_table = &.{};
            }
            self.clear_dense_plan();
            self.mem.release(.seen, plan_mod.dense_bitmap_bytes(total));
            return;
        };
        self.dense_bits[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
    }
}

fn compute_pure_state_constraints_base(self: *const Checker) bool {
    assert(self.packed_active);
    assert(self.env.frozen);
    if (self.exact_keys_active()) return false;
    if (self.env.action_constraints.items.len > 0) return false;
    if (self.env.constraints.items.len == 0) return true;
    // A seen VIEW says nothing about hidden fields. Excluded successors still need
    // their invariant checks even when the projected fingerprint is already present.
    if (self.env.view != null) return false;
    if (self.env.compiled.constraints.len < self.env.constraints.items.len) return false;
    for (self.env.constraints.items, 0..) |c, i| {
        const ci = self.env.compiled.constraints[i];
        if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return false;
    }
    return true;
}

pub fn compute_pure_state_constraints_only(self: *const Checker) bool {
    assert(self.packed_active);
    assert(self.env.frozen);
    if (self.env.implied_actions.items.len > 0) return false;
    return compute_pure_state_constraints_base(self);
}

pub fn init_packed_sym_plan(
    self: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    out: *PackedSymPlan,
) BfsError!bool {
    assert(self.has_symmetry());
    assert(self.direct_sym.active());
    defer self.env.reset_scratch();
    if (self.env.view != null) {
        assert(self.direct_sym.small_m >= 2);
        assert(!self.record);
        return @import("general_bfs_psym_view.zig").init(self, schema, leaves, out);
    }
    if (self.direct_sym.small_m < 2) {
        return @import("general_bfs_psym_general.zig").init(self, schema, leaves, out);
    }
    var plan = PackedSymPlan.init(
        self.gpa,
        schema,
        &self.direct_sym,
        &self.env.pool,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    errdefer plan.deinit(self.gpa);
    if (!plan.active) return false;
    const ok = plan.sync_global_leaves(
        self.gpa,
        leaves,
        &self.direct_sym,
        &self.env.pool,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    if (!ok) {
        plan.deinit(self.gpa);
        return false;
    }
    out.* = plan;
    return true;
}

pub fn pack_init_rows(
    self: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *packed_row.PackedLeafPool,
    dst_list: *std.ArrayList(packed_row.LeafId),
    n_inits: u32,
) BfsError!bool {
    assert(schema.active);
    assert(n_inits > 0);
    if (leaves.count() == 0 and gb_ck_par_init.can_parallel_init(self, n_inits)) {
        return gb_ck_par_init.parallel_pack_init_rows(self, schema, leaves, dst_list, n_inits);
    }
    const stride: usize = schema.total_slots;
    assert(stride > 0);
    try dst_list.resize(self.gpa, n_inits * stride);
    var i: u32 = 0;
    while (i < n_inits) : (i += 1) {
        const dst = dst_list.items[i * stride ..][0..stride];
        const src = self.states.items[i * self.n ..][0..self.n];
        var vi: u16 = 0;
        while (vi < self.n) : (vi += 1) {
            const st = schema.var_slot_start[vi];
            const cnt = schema.var_slot_count[vi];
            packed_row.pack_node_master(
                schema,
                leaves,
                self.gpa,
                &self.env.pool,
                schema.var_roots[vi],
                src[vi],
                dst[st..][0..cnt],
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return false,
            };
            var s: usize = st;
            while (s < st + cnt) : (s += 1) {
                if (!schema.slot_is_raw[s]) leaves.mark_var(dst[s], vi);
            }
        }
    }
    return true;
}
