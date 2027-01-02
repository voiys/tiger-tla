//! Worker lifecycle and value staging into the worker arena.
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const general_ir = @import("general_ir.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const StoredValue = frontier_mod.StoredValue;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_stage_pages = @import("general_bfs_stage_pages.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const StageFrame = gb_common.StageFrame;
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const SharedEval = gb_shared_eval.SharedEval;
const sym_order_weight = gb_sym_util.sym_order_weight;
const GeneralWorker = gb_worker.GeneralWorker;

pub fn init_in_place(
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
        .bsgs = if (ck.bsgs) |*group| group else null,
        .perms = ck.perms.items,
        .flat_perms = ck.flat_perms.items,
    };
    self.env = &self.env_storage;
    try ModelEnv.init_worker(&self.env_storage, gpa, ck.env);
    errdefer self.env_storage.deinit_worker();
    if (ck.direct_sym.active()) {
        self.direct_sym = try DirectSym.clone_config(&ck.direct_sym, gpa);
    }
    self.vm.memo_scale_shift = general_ir.VmExec.memo_shift_for_workers(
        @max(ck.opts.workers, 1),
        ck.opts.fp_mem_mib > 0,
    );
    self.initialized = true;
}

pub fn deinit(self: *GeneralWorker) void {
    if (!self.initialized) return;
    assert(self.env == &self.env_storage);
    assert(self.env_storage.is_worker);
    const gpa = self.gpa;
    if (self.dedup_scratch) |*ds| {
        ds.deinit(gpa);
        self.dedup_scratch = null;
    }
    self.kept_arena.deinit(gpa);
    self.leaf_buf.deinit(gpa);
    self.local_sym.deinit(gpa);
    self.direct_sym.deinit(gpa);
    self.vm.deinit(gpa);
    if (self.seen_fp_cache.len > 0) gpa.free(self.seen_fp_cache);
    self.seen_fp_cache = &.{};
    self.perm_memo.deinit(gpa);
    self.curr_stage_remap.deinit(gpa);
    mem_util.deinit_fields(self, gpa);
    self.env_storage.deinit_worker();
    self.initialized = false;
}

pub fn reset_temp_stage(self: *GeneralWorker) void {
    assert(self.initialized);
    assert(self.temp_epoch != 0);
    self.temp_epoch +%= 1;
    if (self.temp_epoch == 0) {
        @memset(self.temp_stage.items, .{});
        self.temp_epoch = 1;
    }
}

pub fn reserve_packed_level(
    self: *GeneralWorker,
    per_w: usize,
    total_slots: usize,
) error{OutOfMemory}!void {
    assert(self.initialized);
    assert(total_slots > 0);
    const want_p = per_w + per_w / 8 + 16;
    if (self.parents.capacity < want_p) {
        try self.parents.ensureTotalCapacityPrecise(self.gpa, want_p);
    }
}

const retain_bytes = 256 * 1024;

fn list_bytes(group: anytype) usize {
    const info = @typeInfo(@TypeOf(group.*)).@"struct";
    comptime assert(info.field_names.len > 0);
    var bytes: usize = 0;
    inline for (info.field_names, info.field_types) |name, T| {
        if (comptime mem_util.is_unmanaged_container(T) and @hasField(T, "items")) {
            const list = @field(group, name);
            assert(list.items.len <= list.capacity);
            bytes += std.mem.sliceAsBytes(list.allocatedSlice()).len;
        }
    }
    return bytes;
}

/// Called after promotion, before scatter. Staged rows still refer to the remap.
pub fn release_leaf_storage(self: *GeneralWorker) void {
    assert(self.initialized);
    assert(self.env == &self.env_storage);
    const sym = &self.local_sym;
    const buf = &self.leaf_buf;
    const kept = &self.kept_arena;
    const remap = buf.remap;
    buf.remap = .empty;
    defer buf.remap = remap;
    const buckets = std.mem.sliceAsBytes(buf.fp_table.buckets).len;
    if (list_bytes(sym) + list_bytes(buf) + buckets + list_bytes(kept) <= retain_bytes) {
        sym.reset();
        buf.reset();
        kept.reset();
        return;
    }
    sym.deinit(self.gpa);
    buf.deinit(self.gpa);
    kept.deinit(self.gpa);
    kept.* = .{};
}

pub fn reset_level(self: *GeneralWorker) void {
    assert(self.initialized);
    assert(self.env == &self.env_storage);
    release_leaf_storage(self);
    if (self.leaf_buf.remap.capacity > retain_bytes / @sizeOf(u32)) {
        self.leaf_buf.remap.clearAndFree(self.gpa);
    } else self.leaf_buf.remap.clearRetainingCapacity();
    self.packed_shape_mismatch = false;
    self.packed_mismatch_mask = 0;
    self.had_table_full = false;
    self.had_high_deg = false;
    self.has_shallow = false;
    self.local_atomic_ins = 0;
    self.local_leaf_ins = 0;
    self.had_leaf_index_full = false;
    self.outdeg_count = 0;
    self.outdeg_sum = 0;
    if (self.outdeg.items.len > 0) @memset(self.outdeg.items, 0);
    value.truncate_list(&self.staged_rows, 0);
    value.truncate_list(&self.staged_packed, 0);
    value.truncate_list(&self.packed_succs, 0);
    value.truncate_list(&self.packed_old_edges, 0);
    value.truncate_list(&self.parents, 0);
    value.truncate_list(&self.succs, 0);
    value.truncate_list(&self.por_ords, 0);
    value.truncate_list(&self.por_keys, 0);
    value.truncate_list(&self.stage_work, 0);
    self.reset_temp_stage();
    self.direct_sym.begin_level();
    self.curr_epoch +%= 1;
    if (self.curr_epoch == 0) {
        @memset(self.curr_stage.items, .{});
        self.curr_epoch = 1;
    }
    gb_stage_pages.trim_worker_remaps(self, .ok);
    self.perm_memo.clear();
    self.env.reset_scratch();
}

pub fn weight(self: *const GeneralWorker, v: ValueId) u64 {
    assert(self.initialized);
    assert(v != none);
    return sym_order_weight(&self.env.pool, v);
}

pub inline fn stage_resolved(self: *const GeneralWorker, id: ValueId) ValueId {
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
        return gb_stage_pages.resolve_paged(
            self.curr_stage.items,
            &self.curr_stage_remap,
            self.curr_epoch,
            curr_entries,
            self.worker_count,
            slot,
        );
    }
    const local = slot - curr_entries;
    if (local < self.temp_stage.items.len and
        self.temp_stage.items[local].epoch == self.temp_epoch)
    {
        return self.temp_stage.items[local].val;
    }
    return none;
}

pub fn stage_put(self: *GeneralWorker, id: ValueId, copy: ValueId) BfsError!void {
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
        try gb_stage_pages.put_paged(
            self.gpa,
            &self.curr_stage,
            &self.curr_stage_remap,
            self.curr_epoch,
            curr_entries,
            self.worker_count,
            slot,
            copy,
        );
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

pub fn stage_source(self: *GeneralWorker, id: ValueId) value.Error!ValueId {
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

pub inline fn stage_copy_kids(
    self: *const GeneralWorker,
    src_kids: []const ValueId,
    dst_kids: []ValueId,
    comptime allow_missing: bool,
) ?bool {
    const pool = &self.env.pool;
    const ar = &self.kept_arena;
    var all_deep = true;
    for (src_kids, dst_kids) |kid_id, *out| {
        const res = self.stage_resolved(kid_id);
        if (allow_missing) {
            if (res == none) return null;
        } else {
            assert(res != none);
        }
        out.* = res;
        const kdeep = if (value.ValuePool.is_scratch(res))
            ar.entries.items[res & ~value.scratch_bit].deep
        else
            pool.get(res).deep;
        all_deep = all_deep and kdeep;
    }
    return all_deep;
}

pub fn stage_try_direct(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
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
    const all_deep = self.stage_copy_kids(
        src_kids[first..count],
        dst[first..count],
        true,
    ) orelse return null;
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

pub fn stage_value(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
    assert(root != none);
    assert(self.stage_work.items.len == 0);
    if (!value.ValuePool.is_scratch(root)) return root;
    const existing = self.stage_resolved(root);
    if (existing != none) return existing;
    if (try self.stage_try_direct(root)) |direct| return direct;
    if (try self.stage_value_nested(root)) |nested| return nested;
    return self.stage_value_slow(root);
}

pub noinline fn stage_value_nested(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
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

pub inline fn stage_push_one_fixed(
    self: *const GeneralWorker,
    id: ValueId,
    work: *[16]StageFrame,
    wp: *usize,
) bool {
    if (self.stage_resolved(id) != none) return true;
    if (wp.* >= work.len) return false;
    work[wp.*] = .{ .id = id };
    wp.* += 1;
    return true;
}

pub inline fn stage_push_fixed(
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
            if (!self.stage_push_one_fixed(c, work, wp)) return null;
        }
    }
    switch (e.tag) {
        .subset, .seq_set, .k_subset => {
            if (!self.stage_push_one_fixed(e.a, work, wp)) return null;
        },
        .fcn_set, .cup, .cap, .diff => {
            if (!self.stage_push_one_fixed(e.a, work, wp)) return null;
            if (!self.stage_push_one_fixed(e.b, work, wp)) return null;
        },
        else => {},
    }
    return wp.* != before;
}

pub noinline fn stage_value_slow(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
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

pub inline fn stage_push_one_dyn(self: *GeneralWorker, id: ValueId) BfsError!void {
    if (self.stage_resolved(id) == none) try self.stage_work.append(self.gpa, .{ .id = id });
}

pub fn stage_push_children(self: *GeneralWorker, src: ValueId) BfsError!bool {
    const pool = &self.env.pool;
    assert(value.ValuePool.is_scratch(src));
    const e = pool.get(src);
    const count = StoredValue.kid_count(e);
    const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
    assert(first <= count);
    const before = self.stage_work.items.len;
    if (count > first) {
        for (pool.kids_slice(src)[first..count]) |c| try self.stage_push_one_dyn(c);
    }
    switch (e.tag) {
        .subset, .seq_set, .k_subset => try self.stage_push_one_dyn(e.a),
        .fcn_set, .cup, .cap, .diff => {
            try self.stage_push_one_dyn(e.a);
            try self.stage_push_one_dyn(e.b);
        },
        else => {},
    }
    return self.stage_work.items.len != before;
}

pub fn stage_copy_entry(self: *GeneralWorker, src: ValueId) value.Error!ValueId {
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
        all_deep = self.stage_copy_kids(src_kids[first..count], dst[first..count], false).?;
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

pub fn stage_set_flags(e: *value.Entry, all_deep: bool) void {
    assert(e.tag != .lazy_fcn);
    assert(e.tag != .filter_set);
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

pub fn stage_row(self: *GeneralWorker, r: []const ValueId) value.Error!u32 {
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

pub fn any_false_compiled(
    self: *GeneralWorker,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
    pins_action: ?general_ir.CompiledAction,
    preserve_mask: u64,
) value.Error!bool {
    return SharedEval.first_false_compiled_idx(
        self,
        preds,
        compiled,
        cur,
        nxt,
        s_row,
        pins_action,
        true,
        preserve_mask,
        null,
    );
}

pub inline fn fingerprint_full(
    self: *GeneralWorker,
    ck: *const Checker,
    r: []const ValueId,
    seed_perm: u32,
) value.Error!Checker.StateKey {
    assert(self.initialized);
    return SharedEval.fingerprint_full_with(self, ck, r, seed_perm);
}

pub inline fn fingerprint_succ(
    self: *GeneralWorker,
    ck: *const Checker,
    sid: u32,
    s: []const ValueId,
    t: []const ValueId,
    ai: i32,
) value.Error!Checker.StateKey {
    _ = ai;
    return SharedEval.fingerprint_succ_with(self, ck, sid, s, t);
}

pub fn probe_frozen(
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
