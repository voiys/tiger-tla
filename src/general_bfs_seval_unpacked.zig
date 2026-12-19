//! Shared unpacked evaluation: predicates, action expansion and permutation.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const eval_entry = @import("eval_entry.zig");
const eval_types = @import("eval_types.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const general_ir = @import("general_ir.zig");
const inc_unpacked_mod = @import("general_bfs_inc_unpacked.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Pred = eval.Pred;
const none = value.none;
const invalid = intern.invalid_id;
const var_term128 = fast_fpset_mod.var_term128;
const fp128_add = fast_fpset_mod.fp128_add;
const fp128_delta = fast_fpset_mod.fp128_delta;
const mix128 = fast_fpset_mod.mix128;
const StoredValue = frontier_mod.StoredValue;
const unpacked_dirty_mask = inc_unpacked_mod.unpacked_dirty_mask;
const eval_clauses_unpacked = inc_unpacked_mod.eval_clauses_unpacked;

const gb_checker = @import("general_bfs_checker.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const sym_group_max = general_bfs.sym_group_max;
const FlatPerm = gb_sym_util.FlatPerm;
const PermMap = gb_sym_util.PermMap;
const try_sort_model_pairs = gb_sym_util.try_sort_model_pairs;

pub inline fn perm_maps(self: anytype) []const PermMap {
    const maps = if (comptime @TypeOf(self.perms) == []const PermMap)
        self.perms
    else
        self.perms.items;
    assert(maps.len <= sym_group_max);
    assert(self.env.frozen);
    return maps;
}

pub inline fn flat_perm_list(self: anytype) []const FlatPerm {
    const list = if (comptime @TypeOf(self.flat_perms) == []const FlatPerm)
        self.flat_perms
    else
        self.flat_perms.items;
    assert(list.len <= perm_maps(self).len);
    assert(self.env.frozen);
    return list;
}

/// Incremental clause evaluation is skipped under `continue_on_error`; workers never run
/// in that mode (`parallel_ok` rejects it), so they always allow it.
pub inline fn inc_eval_allowed(self: anytype) bool {
    const Self = @typeInfo(@TypeOf(self)).pointer.child;
    assert(self.env.frozen);
    assert(self.n == self.env.var_count());
    if (comptime @hasField(Self, "opts")) return !self.opts.continue_on_error;
    return true;
}

pub fn eval_view(self: anytype, v: Pred, input: []const ValueId) value.Error!ValueId {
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
    self.eval_fallbacks += 1;
    return self.env.eval_value(v, input, null);
}

pub fn eval_compiled_pred(
    self: anytype,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
) value.Error!bool {
    assert(p.node != invalid);
    assert(cur.len == self.n);
    if (cp) |c| {
        const cm = &self.env.compiled;
        const can_memo = nxt == null and c.source_node == p.node and
            c.masks_closed and c.is_pure_total and c.read_cur_mask != 0;
        if (c.entry != general_ir.invalid_pc and c.source_node == p.node) {
            const res = if (can_memo)
                try self.vm.eval_bool_memo(cm, c.entry, self.env, cur, c.read_cur_mask)
            else
                try self.vm.eval_bool(cm, c.entry, self.env, cur, nxt);
            switch (res) {
                .ok => |b| return b,
                .fallback, .eval_failed => {},
            }
        }
        if (can_memo) {
            const pr = try self.vm.probe_ast_inv_memo(
                cm,
                p.node,
                &self.env.pool,
                cur,
                c.read_cur_mask,
            );
            if (pr.hit) |b| return b;
            self.eval_fallbacks += 1;
            const b = try self.env.eval_pred(p, cur, null);
            if (pr.active) self.vm.store_ast_inv_memo(cm, p.node, pr, b);
            return b;
        }
    }
    self.eval_fallbacks += 1;
    return self.env.eval_pred(p, cur, nxt);
}

pub fn eval_pred_unpacked_inc(
    self: anytype,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
    dirty: u64,
) value.Error!bool {
    assert(p.node != invalid);
    assert(cur.len == self.n);
    if (nxt == null and s_row != null and inc_eval_allowed(self)) {
        if (cp) |ci| {
            if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total) {
                if (ci.all_covered) return true;
                if ((dirty & ci.read_cur_mask) == 0) return true;
                if (ci.clause_len > 0) {
                    const r = try eval_clauses_unpacked(
                        &self.vm,
                        self.env,
                        ci,
                        s_row.?,
                        cur,
                        dirty,
                    );
                    if (r == .hold) return true;
                    if (r == .violated) return false;
                }
            }
        }
    }
    return self.eval_compiled_pred(p, cp, cur, nxt);
}

pub fn all_hold_compiled(
    self: anytype,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == self.n);
    const dirty: u64 = if (nxt == null and s_row != null and inc_eval_allowed(self))
        unpacked_dirty_mask(s_row.?, cur, null)
    else
        std.math.maxInt(u64);
    for (preds, 0..) |p, k| {
        const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
        if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return false;
    }
    return true;
}

pub inline fn expand_action_into(
    self: anytype,
    ai: u32,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
    count_fallback: bool,
) value.Error!void {
    assert(cur.len == self.n);
    assert(ai < self.env.actions.items.len);
    const stopped = try expand_action_into_stream(
        self,
        ai,
        cur,
        rows,
        acts,
        count_fallback,
        null,
        null,
    );
    assert(!stopped);
}

/// `expand_action_into`; an interpreted action may hand successors to `emit_fn` as it finds
/// them (`ModelEnv.eval_next_one_stream`). True when `emit_fn` asked to stop.
pub inline fn expand_action_into_stream(
    self: anytype,
    ai: u32,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
    count_fallback: bool,
    emit_ctx: ?*anyopaque,
    emit_fn: ?eval_types.EmitFn,
) value.Error!bool {
    assert(cur.len == self.n);
    assert(ai < self.env.actions.items.len);
    const env = self.env;
    const cm = &env.compiled;
    const ca = cm.actions[ai];
    if (ca.index_var != general_ir.invalid_u16) {
        if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return false;
    }
    var handled = false;
    if (ca.fast_body_entry != general_ir.invalid_pc) {
        const ar = try self.vm.exec_action(
            cm,
            ca.fast_body_entry,
            env,
            cur,
            self.n,
            rows,
            acts,
            ai,
        );
        handled = ar == .done;
    } else if (ca.guard_entry != general_ir.invalid_pc) {
        const gr = try self.vm.eval_bool(cm, ca.guard_entry, env, cur, null);
        if (gr == .ok and !gr.ok) return false;
    }
    if (handled) return false;
    if (count_fallback) self.eval_fallbacks += 1;
    return eval_entry.eval_next_one_stream(env, ai, cur, rows, acts, emit_ctx, emit_fn);
}

pub fn expand_one_action(
    self: anytype,
    ai: u32,
    cur: []const ValueId,
    record_ords: bool,
) value.Error!void {
    const before = self.acts.items.len;
    try expand_action_into(self, ai, cur, &self.rows, &self.acts, true);
    if (record_ords) {
        const added = self.acts.items.len - before;
        try self.por_ords.ensureUnusedCapacity(self.gpa, added);
        for (0..added) |ord| self.por_ords.appendAssumeCapacity(@intCast(ord));
    }
}

pub fn fingerprint_full_with(
    self: anytype,
    ck: *const Checker,
    r: []const ValueId,
    seed_perm: u32,
) value.Error!Checker.StateKey {
    assert(r.len == self.n);
    assert(r.len <= std.math.maxInt(u32));
    if (self.direct_sym.active() and !ck.exact_keys_active() and
        self.env.view == null and !ck.opts.force_zero_fp)
    {
        if (try self.direct_sym.canonical_fp(self, r)) |fp| {
            return .{ .fp = fp };
        }
    }
    var best_perm: u32 = 0;
    const input = if (self.direct_sym.active())
        try self.direct_sym.canonicalize(self, r)
    else if (perm_maps(self).len > 0)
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
        acc = fp128_add(acc, term);
    }
    const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(acc);
    return .{
        .fp = fp,
        .acc = acc,
        .best_perm = best_perm,
        .canon_row = if (ck.has_symmetry()) input else &.{},
    };
}

pub fn fingerprint_succ_with(
    self: anytype,
    ck: *const Checker,
    sid: u32,
    s: []const ValueId,
    t: []const ValueId,
) value.Error!Checker.StateKey {
    assert(s.len == self.n);
    assert(t.len == self.n);
    assert(sid < ck.count());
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
                const old_t = var_term128(i, try Checker.fingerprint_value(&self.env.pool, sv));
                const new_t = var_term128(i, try Checker.fingerprint_value(&self.env.pool, tv));
                acc = fp128_delta(acc, old_t, new_t);
            }
            return .{ .fp = mix128(acc), .acc = acc };
        }
    }
    if (self.direct_sym.small_m >= 2 and !ck.exact_keys_active() and
        self.env.view == null and !ck.opts.force_zero_fp)
    {
        if (try self.direct_sym.canonical_fp_small_delta(self, sid, s, t)) |fp| {
            return .{ .fp = fp };
        }
    }
    const seed_perm: u32 = if (ck.state_perm.items.len > 0) ck.state_perm.items[sid] else 0;
    return fingerprint_full_with(self, ck, t, seed_perm);
}

pub fn expand_actions(self: anytype, cur: []const ValueId) value.Error!void {
    assert(cur.len == self.n);
    const env = self.env;
    assert(env.compiled.actions.len == env.actions.items.len);
    for (env.actions.items, 0..) |_, ai| {
        try self.expand_one_action(@intCast(ai), cur, false);
    }
}

/// `expand_actions` with streaming (see `expand_action_into_stream`); stops at the first
/// action whose `emit_fn` asked to stop.
pub fn expand_actions_stream(
    self: anytype,
    cur: []const ValueId,
    emit_ctx: ?*anyopaque,
    emit_fn: ?eval_types.EmitFn,
) value.Error!void {
    assert(cur.len == self.n);
    const env = self.env;
    assert(env.compiled.actions.len == env.actions.items.len);
    for (env.actions.items, 0..) |_, ai| {
        const stopped = try expand_action_into_stream(
            self,
            @intCast(ai),
            cur,
            &self.rows,
            &self.acts,
            true,
            emit_ctx,
            emit_fn,
        );
        if (stopped) break;
    }
}

pub inline fn permuted(self: anytype, id: ValueId, permutation: u32) value.Error!?ValueId {
    assert(id != none);
    assert(permutation < perm_maps(self).len);
    const pool = &self.env.pool;
    const e = pool.get(id);
    return switch (e.tag) {
        .bool_v, .int_v, .str_v, .interval => id,
        .tuple, .record, .fcn, .set_enum => if (e.n == 0)
            id
        else
            self.perm_memo.get((@as(u64, permutation) << 32) | id),
        .model_v => blk: {
            if (flat_perm_list(self).len > 0 and !value.ValuePool.is_scratch(id)) {
                const fp = &flat_perm_list(self)[permutation];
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

pub noinline fn permuted_model_slow(
    self: anytype,
    id: ValueId,
    permutation: u32,
) value.Error!ValueId {
    assert(id != none);
    assert(permutation < perm_maps(self).len);
    const pool = &self.env.pool;
    return if (perm_maps(self)[permutation].get(pool.str_of(id))) |to|
        try pool.mk_model(to)
    else
        id;
}

pub fn permute(self: anytype, root: ValueId, permutation: u32) value.Error!ValueId {
    assert(root != none);
    assert(permutation < perm_maps(self).len);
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

pub inline fn perm_idx_lookup(
    self: anytype,
    _: *const value.ValuePool,
    id: ValueId,
    permutation: u32,
) value.Error!?ValueId {
    return self.permuted(id, permutation);
}

pub inline fn permute_push_kids(
    target: anytype,
    src: ValueId,
    ctx: anytype,
    arg: anytype,
    comptime lookup: anytype,
) value.Error!bool {
    const pool = &target.env.pool;
    const e = pool.get(src);
    assert(e.tag == .set_enum or pool.is_fcn_like(src));
    const kids = StoredValue.kid_count(e);
    const first = if (e.tag == .record) e.n else 0;
    assert(first <= kids);
    const before = target.perm_work.items.len;
    for (pool.kids_slice(src)[first..kids]) |child| {
        switch (pool.tag(child)) {
            .bool_v, .int_v, .str_v, .interval, .model_v => continue,
            else => {},
        }
        if (try lookup(ctx, pool, child, arg) == null) {
            try target.perm_work.append(target.gpa, .{ .id = child });
        }
    }
    return target.perm_work.items.len != before;
}

pub inline fn permute_build_with(
    target: anytype,
    src: ValueId,
    ctx: anytype,
    arg: anytype,
    comptime sort_model_sets: bool,
    comptime lookup: anytype,
) value.Error!ValueId {
    const pool = &target.env.pool;
    const e = pool.get(src);
    assert(e.tag == .set_enum or pool.is_fcn_like(src));
    var unchanged = true;
    try target.perm_values.resize(target.gpa, e.n);
    const values = target.perm_values.items;
    const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
    const src_vals = pool.kids_slice(src)[start .. start + e.n];
    for (values, src_vals) |*item, orig| {
        item.* = (try lookup(ctx, pool, orig, arg)).?;
        unchanged = unchanged and item.* == orig;
    }
    if (e.tag == .fcn) {
        try target.perm_keys.resize(target.gpa, e.n);
        var same_keys = true;
        for (target.perm_keys.items, pool.kids_slice(src)[0..e.n]) |*key, orig| {
            key.* = (try lookup(ctx, pool, orig, arg)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and unchanged) return src;
        const keys = target.perm_keys.items;
        if (same_keys or (sort_model_sets and try_sort_model_pairs(pool, keys, values))) {
            return pool.mk_fcn_sorted(.scratch, keys, values);
        }
        return pool.mk_fcn_pairs(keys, values);
    }
    if (unchanged) return src;
    return switch (e.tag) {
        .tuple => pool.mk_tuple(values),
        .set_enum => if (sort_model_sets and e.b == 0 and
            try_sort_model_pairs(pool, values, null))
            pool.mk_set_sorted(.scratch, values)
        else
            pool.mk_set(values),
        .record => blk: {
            try target.perm_keys.resize(target.gpa, e.n);
            @memcpy(target.perm_keys.items, pool.kids_slice(src)[0..e.n]);
            break :blk pool.mk_record_sorted(.scratch, target.perm_keys.items, values);
        },
        else => unreachable,
    };
}

pub fn permute_push_children(self: anytype, src: ValueId, permutation: u32) value.Error!bool {
    return permute_push_kids(self, src, self, permutation, perm_idx_lookup);
}

pub fn permute_build(self: anytype, src: ValueId, permutation: u32) value.Error!ValueId {
    assert(permutation < perm_maps(self).len);
    return permute_build_with(self, src, self, permutation, true, perm_idx_lookup);
}

pub fn permute_build_fcn(
    self: anytype,
    src: ValueId,
    permutation: u32,
    same_values: bool,
) value.Error!ValueId {
    _ = same_values;
    return permute_build(self, src, permutation);
}

pub fn try_perm_lazy(self: anytype, base: []const ValueId, perm_idx: u32) value.Error!bool {
    assert(base.len == self.n);
    assert(perm_idx < perm_maps(self).len);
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

pub fn canonical(
    self: anytype,
    base: []const ValueId,
    seed_perm: u32,
    out_perm: *u32,
) value.Error![]const ValueId {
    assert(base.len == self.n);
    assert(perm_maps(self).len > 0);
    try self.perm_best.resize(self.gpa, base.len);
    @memcpy(self.perm_best.items, base);
    try self.perm_candidate.resize(self.gpa, base.len);
    try self.perm_order.resize(self.gpa, base.len);
    for (self.perm_order.items, 0..) |*i, k| i.* = @intCast(k);
    self.canonical_order(base);
    var best_p: u32 = 0;
    if (seed_perm > 0 and seed_perm - 1 < perm_maps(self).len) {
        if (try self.try_perm_lazy(base, seed_perm - 1)) best_p = seed_perm;
    }
    for (0..perm_maps(self).len) |i| {
        if (i + 1 == seed_perm) continue;
        if (try self.try_perm_lazy(base, @intCast(i))) best_p = @intCast(i + 1);
    }
    out_perm.* = best_p;
    return self.perm_best.items;
}

pub fn canonical_order(self: anytype, base: []const ValueId) void {
    const order = self.perm_order.items;
    assert(order.len == base.len);
    assert(base.len == self.n);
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

/// Runs the compiled predicate on packed slots; null means the AST fallback must decide.
pub inline fn first_false_compiled_idx(
    self: anytype,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
    pins_action: ?general_ir.CompiledAction,
    allow_dirty_skip: bool,
    which: ?*usize,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == self.n);
    const dirty: u64 = if (nxt == null and s_row != null and allow_dirty_skip)
        unpacked_dirty_mask(s_row.?, cur, pins_action)
    else
        std.math.maxInt(u64);
    for (preds, 0..) |p, k| {
        if (which) |wp| wp.* = k;
        const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
        if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return true;
    }
    return false;
}
