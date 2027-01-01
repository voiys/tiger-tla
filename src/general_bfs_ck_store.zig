//! Checker symmetry loading, fingerprints, state storage and run entry.
const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const is_wasm = builtin.target.cpu.arch == .wasm32;
const eval = @import("eval.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const none = value.none;
const no_parent = fpset_mod.no_parent;

const gb_checker = @import("general_bfs_checker.zig");
const gb_compact_rec = @import("general_bfs_compact_rec.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const max_sym_elems = general_bfs.max_sym_elems;
const sym_group_max = general_bfs.sym_group_max;
const SharedEval = gb_shared_eval.SharedEval;
const Failure = gb_sym_util.Failure;
const FlatPerm = gb_sym_util.FlatPerm;
const direct_sym_threshold = gb_sym_util.direct_sym_threshold;
const max_flat_sym = gb_sym_util.max_flat_sym;
const max_sym_blocks = gb_sym_util.max_sym_blocks;
const sat_factorial = gb_sym_util.sat_factorial;
const sym_order_weight = gb_sym_util.sym_order_weight;

const StateKey = Checker.StateKey;
const StateStoreError = Checker.StateStoreError;
const max_packed_restarts = Checker.max_packed_restarts;
const Succ = Checker.Succ;

pub fn try_init_direct_from_gens(self: *Checker) value.Error!bool {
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

pub fn build_direct_from_orbits(
    self: *Checker,
    moved: []const intern.StrId,
    moved_map: *const std.AutoHashMapUnmanaged(intern.StrId, u8),
    parent_uf: *const [max_sym_elems]u8,
) value.Error!bool {
    assert(moved.len >= 2);
    assert(moved.len <= max_sym_elems);
    assert(!self.direct_sym.active());
    var roots: [max_sym_blocks]u8 = undefined;
    var comp_of: [max_sym_elems]u8 = undefined;
    var comp_sz: [max_sym_blocks]u8 = @splat(0);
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
    var comp_gens: [max_sym_blocks]u64 = @splat(0);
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

fn is_singleton_perm_call(
    env: *eval.ModelEnv,
    p: Pred,
    c: ValueId,
) error{OutOfMemory}!bool {
    assert(p.node != intern.invalid_id);
    assert(c != none);
    if (env.pool.elem_count(c) > 1) return false;
    const body = env.node(p.node);
    if (body != .apply or body.apply.args.len != 1) return false;
    const res = env.resolve_ref(
        body.apply.op_name,
        body.apply.module_alias,
        p.env,
        env.node_ids(body.apply.args),
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return res.kind == .builtin and
        @import("stdlib.zig").table[res.builtin].info.id == .permutations;
}

/// SYMMETRY: closes the generator permutations under composition into the symmetry group,
/// or installs the direct-product stabilizer-chain fast path when `|G| >= 2`.
pub fn load_symmetry(
    self: *Checker,
) (value.Error || error{ InvalidSymmetryValue, InvalidSymmetryPair })!void {
    assert(self.metadata_valid());
    const p = self.env.symmetry orelse return;
    const env = self.env;
    if (try self.try_load_direct_sym_ast(p)) return env.reset_scratch();
    env.reset_scratch();
    const set = try env.eval_value(p, null, null);
    const c = try env.pool.elems(set);
    if (try is_singleton_perm_call(env, p, c)) return env.reset_scratch();
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |kp| self.gpa.free(kp.*);
        seen.deinit(self.gpa);
    }
    const body = env.node(p.node);
    const literal = body == .op and body.op.kind == .set_enum;
    var bijective = true;
    var k: u32 = 0;
    while (k < env.pool.elem_count(c)) : (k += 1) {
        // Tool.getSymmetryPerms warns and skips invalid singleton sets in a
        // literal list. MVPerms checks domain and range on evaluated sets.
        var m = Checker.load_perm(self.gpa, env, env.pool.elem_at(c, k)) catch |err| {
            if (literal and err == error.InvalidSymmetryPair) continue;
            return err;
        };
        const valid = is_permutation(self.gpa, &m) catch {
            m.deinit(self.gpa);
            return error.OutOfMemory;
        };
        if (!valid and literal) {
            m.deinit(self.gpa);
            continue;
        }
        bijective = bijective and valid;
        try self.add_unique_perm(&seen, m);
    }
    if (bijective and self.perms.items.len > 0 and try self.try_init_direct_from_gens()) {
        for (self.perms.items) |*m| m.deinit(self.gpa);
        self.perms.clearRetainingCapacity();
        env.reset_scratch();
        return;
    }
    const gen_count = self.perms.items.len;
    // Avoid allocating a large explicit prefix for a compact generating set.
    // Small groups retain their original ordering and checkpoint seed indices.
    if (bijective and gen_count > 0 and try use_chain(self)) return;
    if (gen_count > sym_group_max) return invalid_action(self);
    var i: usize = 0;
    while (i < self.perms.items.len) : (i += 1) {
        for (0..gen_count) |j| {
            const comp = try Checker.compose_perm(
                self.gpa,
                &self.perms.items[i],
                &self.perms.items[j],
            );
            try self.add_unique_perm(&seen, comp);
            if (self.perms.items.len > sym_group_max) return invalid_action(self);
        }
    }
    assert(self.perms.items.len <= sym_group_max);
    assert(i == self.perms.items.len);
    try self.build_flat_perms();
}

// TLC also accepts finite transformation semigroups. Keep them on the explicit
// path and never infer inverses or independent blocks from non-bijections.
fn is_permutation(gpa: std.mem.Allocator, gen: *const gb_sym_util.PermMap) !bool {
    if (gen.count() == 0) return true;
    var images: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer images.deinit(gpa);
    var it = gen.valueIterator();
    while (it.next()) |v| {
        if (!gen.contains(v.*) or (try images.getOrPut(gpa, v.*)).found_existing) return false;
    }
    assert(images.count() == gen.count());
    return true;
}

fn invalid_action(self: *Checker) value.Error {
    assert(self.perms.items.len > sym_group_max);
    return self.env.pool.fail("SYMMETRY maps are not bijections on model values.", .{});
}

fn use_chain(self: *Checker) value.Error!bool {
    assert(self.perms.items.len != 0);
    assert(self.bsgs == null);
    // Eight moved points generate at most 8! elements. This upper bound also
    // avoids constructing any tables for the common tiny cyclic groups.
    var support_bound: u64 = 0;
    for (self.perms.items) |m| support_bound += m.count();
    if (support_bound < 9) return false;
    const Group = @import("general_bfs_sym_bsgs.zig").BsgsGroup;
    var group = try Group.build(self.gpa, self.perms.items);
    defer if (self.bsgs == null) group.deinit();
    if (group.order_at_most(sym_group_max + 1) != null) return false;
    if (!try group.promote(self)) self.bsgs = group;
    for (self.perms.items) |*m| m.deinit(self.gpa);
    self.perms.clearAndFree(self.gpa);
    self.env.reset_scratch();
    return true;
}

pub fn build_flat_perms(self: *Checker) value.Error!void {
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

pub fn weight(self: *const Checker, v: ValueId) u64 {
    assert(self.metadata_valid());
    assert(v != none);
    return sym_order_weight(&self.env.pool, v);
}

pub fn exact_keys_active(self: *const Checker) bool {
    assert(self.metadata_valid());
    const active = self.opts.exact_keys;
    assert(!active or self.frontier == null);
    return active;
}

pub fn can_delta_fp(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    const ckpt = self.opts.store_dir != null or self.opts.recover_dir != null or
        self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0;
    return !ckpt and (self.env.view == null or self.packed_active) and !self.has_symmetry() and
        self.n <= 64;
}

pub fn state_acc(self: *const Checker, id: u32) value.Fp128 {
    assert(id < self.count());
    assert(self.can_delta_fp());
    if (self.frontier) |*front| {
        if (front.level > 1) {
            assert(id >= front.first);
            assert(id < front.end);
            return front.curr_accs.items[id - front.first];
        }
    } else if (self.packed_active) {
        assert(id >= self.record_accs_first);
        return self.record_curr_accs.items[id - self.record_accs_first];
    }
    return self.state_accs.items[id];
}

/// Full 128-bit fingerprint of a state: VIEW and SYMMETRY applied, then u128 sum of var terms.
pub inline fn fingerprint_full(
    self: *Checker,
    r: []const ValueId,
    seed_perm: u32,
) value.Error!StateKey {
    const key = try SharedEval.fingerprint_full_with(self, self, r, seed_perm);
    return if (self.env.loaded_trace_len > 0) trace_key(self, key, 1) else key;
}

pub inline fn fingerprint_succ(self: *Checker, x: Succ) value.Error!StateKey {
    const key = try SharedEval.fingerprint_succ_with(self, self, x.sid, x.s, x.t);
    return if (self.env.loaded_trace_len > 0) trace_key(self, key, x.lvl + 1) else key;
}

fn trace_view(env: *const eval.ModelEnv, level: u32) u32 {
    assert(level > 0);
    assert(env.loaded_trace_lasso <= env.loaded_trace_len);
    return if (level <= env.loaded_trace_len) level else env.loaded_trace_lasso;
}

// Keep the incremental state accumulator independent of the observation level.
fn trace_key(self: *Checker, raw: StateKey, level: u32) StateKey {
    assert(self.env.loaded_trace_len != 0);
    assert(level > 0);
    var key = raw;
    key.trace_level = trace_view(self.env, level);
    if (!self.opts.force_zero_fp) {
        key.fp.lo = value.ValuePool.mix_add(key.fp.lo, key.trace_level);
        key.fp.hi = value.ValuePool.mix_add2(key.fp.hi, key.trace_level);
    }
    return key;
}

pub fn rows_equal(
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

pub fn key_matches_stored(
    self: *Checker,
    r: []const ValueId,
    key: StateKey,
    stored_id: u32,
) value.Error!bool {
    assert(stored_id < self.count());
    assert(self.exact_keys_active());
    if (self.env.loaded_trace_len > 0 and
        trace_view(self.env, self.level.items[stored_id]) != key.trace_level) return false;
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
    if (comptime !is_wasm) {
        if (self.disk_rows) |dr| {
            assert(self.n <= packed_row.max_vars);
            var rbuf: [packed_row.max_vars]ValueId = undefined;
            dr.read_row(self.gpa, &self.env.pool, stored_id, rbuf[0..self.n]) catch |err| {
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => self.env.pool.fail(
                        "External state store read failed ({s}).",
                        .{@errorName(err)},
                    ),
                };
            };
            return rows_equal(&self.env.pool, r, rbuf[0..self.n]);
        }
    }
    return rows_equal(&self.env.pool, r, self.row(stored_id));
}

pub fn find_existing_exact(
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
    if (comptime !is_wasm) {
        if (self.disk_fp_id) |*dfpid| {
            self.exact_id_buf.clearRetainingCapacity();
            dfpid.collect_matching_ids(self.gpa, key.fp, &self.exact_id_buf) catch |err| {
                return switch (err) {
                    error.OutOfMemory => error.OutOfMemory,
                    else => self.env.pool.fail(
                        "External fingerprint store read failed ({s}).",
                        .{@errorName(err)},
                    ),
                };
            };
            for (self.exact_id_buf.items) |stored_id| {
                if (try self.key_matches_stored(r, key, stored_id)) return stored_id;
            }
        }
    }
    return null;
}

pub inline fn fingerprint_value(pool: *value.ValuePool, id: ValueId) value.Error!value.Fp128 {
    assert(id != none);
    assert(pool.empty_set != none);
    const fp = pool.fp_cached(id);
    return if (!fp.is_zero()) fp else try pool.value_fp(id);
}

// ---------------------------------------------------------------- predicates

/// The first violated predicate (index), or null; skips PINS-untouched invariants when valid.
pub fn first_false_compiled(
    self: *Checker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    which: *usize,
    s_row: ?[]const ValueId,
    pins_action: ?general_ir.CompiledAction,
) value.Error!bool {
    return SharedEval.first_false_compiled_idx(
        self,
        preds,
        compiled,
        cur,
        nxt,
        s_row,
        pins_action,
        !self.opts.continue_on_error,
        if (pins_action) |a| @import("general_bfs_smt_preserve.zig").mask(
            self,
            @intCast(a.action_id),
            s_row != null and nxt == null and !self.opts.continue_on_error,
        ) else 0,
        which,
    );
}

/// The first violated predicate (index), or null.
pub fn first_false(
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

pub fn store_exact_key(self: *Checker, key: StateKey) value.Error!void {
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

pub fn store_state(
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
                if (comptime !is_wasm) {
                    if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
                }
            }
            if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
            try front.store_row(self.env, self.env.gpa, self.gpa, r);
            if (save_acc) front.next_accs.appendAssumeCapacity(key.acc);
        }
    } else {
        try self.level.ensureUnusedCapacity(self.gpa, 1);
        try self.act.ensureUnusedCapacity(self.gpa, 1);
        if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
        if (comptime !is_wasm) {
            if (self.disk_rows) |dr| {
                const disk_id = try dr.append_row(self.gpa, &self.env.pool, r);
                assert(disk_id == id);
            } else {
                try self.store_permanent_row(r);
            }
        } else {
            try self.store_permanent_row(r);
        }
        self.level.appendAssumeCapacity(lvl);
        self.act.appendAssumeCapacity(act);
        if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
    }
    try self.append_trace_rec(parent, ordinal, act);
    if (parent == no_parent) self.init_distinct += 1;
    if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(key.best_perm);
    self.depth = @max(self.depth, lvl);
    if (comptime build_options.enable_jit) {
        if (self.live_obs) |obs| {
            if (!try obs.observe_and_store(self.env, r, id)) self.live_obs = null;
        }
    }
    assert(self.count() == id + 1);
    return id;
}

pub fn store_permanent_row(self: *Checker, r: []const ValueId) value.Error!void {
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
        // VIEW can hide an infinite function. Pin its captured environment until
        // the Init driver unwinds, then freeze all retained closures together.
        if (self.env.init_mode) {
            for (self.env.eval_marks.items) |*mark| mark.pinned = true;
        } else try self.env.end_persistent();
    }
}

pub fn run(self: *Checker) BfsError!Failure {
    assert(self.metadata_valid());
    assert(!self.need_restart_unpacked);
    while (true) {
        var f = try self.run_once();
        // Validate packed frontier traces while an ambiguous target can still trigger retry.
        if (self.packed_active and self.frontier != null and f.trace_to != no_parent and
            f.custom_trace == null and f.periodic_result == null)
        {
            assert(self.trace_log == null);
            const free_failure = @import("general_bfs_ck_relaxed_ce.zig").free_failure;
            errdefer free_failure(self.gpa, &f);
            f.custom_trace = self.trace_text(f) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => unreachable,
            };
            if (self.need_restart_unpacked) free_failure(self.gpa, &f);
        }
        if (!self.need_restart_unpacked) return f;
        assert(f.message == null);
        assert(f.periodic_result == null);
        if (self.evidence) |e| e.failed.store(true, .release);
        try self.reset_for_retry();
    }
}

pub fn compute_demoted_depths(
    self: *const Checker,
    out: *[packed_row.max_vars]u8,
) bool {
    assert(self.packed_active);
    assert(self.packed_restarts <= max_packed_restarts);
    out.* = self.packed_var_max_depth;
    if (self.packed_mismatch_mask == 0 or self.packed_restarts >= max_packed_restarts) {
        return false;
    }
    var mask = self.packed_mismatch_mask;
    var changed = false;
    while (mask != 0) {
        const vi: u16 = @intCast(@ctz(mask));
        mask &= mask - 1;
        if (vi >= self.packed_schema.n_vars) return false;
        const cur_d = self.packed_schema.var_tree_depth(vi);
        if (cur_d == 0) return false;
        const new_d: u8 = cur_d - 1;
        if (new_d < out[vi]) {
            out[vi] = new_d;
            changed = true;
        }
    }
    return changed;
}

pub fn reset_for_retry(self: *Checker) BfsError!void {
    assert(self.need_restart_unpacked);
    assert(!self.packed_disabled);
    var next_depths: [packed_row.max_vars]u8 = undefined;
    const can_demote = self.packed_active and self.compute_demoted_depths(&next_depths);
    var fresh = try Checker.init(
        self.gpa,
        self.env,
        self.opts,
        self.record,
        self.record or self.allow_packed_record,
        self.hooks,
    );
    fresh.allow_packed_record = self.allow_packed_record;
    fresh.seed_rows = self.seed_rows;
    fresh.max_distinct_cap = self.max_distinct_cap;
    fresh.parallel_min_frontier = self.parallel_min_frontier;
    fresh.parallel_disabled = self.parallel_disabled;
    fresh.content_sig = self.content_sig;
    if (can_demote) {
        fresh.packed_var_max_depth = next_depths;
        fresh.packed_restarts = self.packed_restarts + 1;
    } else {
        fresh.packed_disabled = true;
    }
    if (comptime build_options.enable_jit) {
        if (self.live_obs) |obs| obs.disable();
    }
    self.deinit();
    self.* = fresh;
    if (self.env.drivers.items.len == 0) self.env.reset_scratch();
}

pub inline fn effective_deadlock_check(self: *const Checker) bool {
    assert(self.env.frozen);
    assert(self.n == self.env.var_count());
    return self.opts.check_deadlock and self.env.check_deadlock and
        !self.opts.continue_on_error;
}

pub inline fn is_cancelled(self: *const Checker) bool {
    assert(self.env.frozen);
    assert(self.opts.workers >= 1);
    const flag = self.opts.cancel_flag orelse return false;
    return flag.load(.acquire);
}

pub fn should_stop_search(self: *Checker) bool {
    assert(self.env.frozen);
    assert(self.opts.workers >= 1);
    if (self.is_cancelled()) {
        self.cancelled = true;
        return true;
    }
    if (self.max_distinct_cap > 0 and self.count() > self.max_distinct_cap) {
        self.hit_distinct_cap = true;
        return true;
    }
    return self.env.ctx.stop_requested;
}

pub fn run_initial_phase(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.head == 0);
    if (self.is_cancelled()) {
        self.cancelled = true;
        return try self.finish_ok();
    }
    if (comptime !is_wasm) {
        if (self.opts.recover_dir) |rdir| {
            if (try self.load_checkpoint(rdir)) |f| return f;
            if (self.should_stop_search()) return try self.finish_ok();
            return check_actions_present(self);
        }
    }
    switch (try gb_compact_rec.try_run_compact_record(self)) {
        .not_applicable => {
            if (try self.initial()) |f| return f;
            if (self.env.init_preds.items.len == 0) return try self.finish_ok();
            if (self.frontier) |*front| front.end = self.count();
            if (self.hooks) |*hooks| {
                if (hooks.on_init_done_fn) |cb| cb(hooks);
            }
            try self.try_init_packed();
            if (self.packed_active and self.frontier == null) {
                gb_compact_rec.release_scratch_arena(self);
            }
        },
        .finished => |f| return f,
        .delegated => return null,
    }
    if (self.should_stop_search()) return try self.finish_ok();
    return check_actions_present(self);
}

fn check_actions_present(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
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
    return null;
}

pub inline fn checkpoint_blocked_for_graph(self: *const Checker) bool {
    assert(self.env.frozen);
    assert(self.n == self.env.var_count());
    return self.record or self.opts.record_graph or self.opts.wants_exact_graph() or
        self.env.live_props.items.len > 0 or self.hooks != null;
}

pub fn validate_checkpoint_config(self: *Checker) error{OutOfMemory}!?Failure {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    if (comptime is_wasm) return null;
    const want_save = self.opts.checkpoint_dir != null and
        (self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0);
    const want_recover = self.opts.recover_dir != null;
    if ((want_save or want_recover) and self.checkpoint_blocked_for_graph()) {
        const msg = if (want_recover)
            "Checkpoint recovery is not supported with temporal/liveness " ++
                "checking or graph recording."
        else
            "Checkpointing is not supported with temporal/liveness " ++
                "checking or graph recording.";
        return .{ .status = .config_error, .message = try self.gpa.dupe(u8, msg) };
    }
    return null;
}
