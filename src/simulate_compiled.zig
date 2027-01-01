//! Compiled General-IR & Packed-Row execution helpers for `simulate.zig`.
//!
//! Zero imports of `ast.zig`; zero recursion. Keeps `simulate.zig` focused on the simulation
//! loop while reusing the exact Mode A bytecode VM, native ARM64/x64 JIT, packed-row schema,
//! O(1) guard dispatch table, and incremental invariant caches shared with `general_bfs`.
const std = @import("std");
const assert = std.debug.assert;
const community = @import("community.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const eval = @import("eval.zig");
const eval_entry = @import("eval_entry.zig");
const general_ir = @import("general_ir.zig");
const inc_packed = @import("general_bfs_inc_packed.zig");
const inc_unpacked = @import("general_bfs_inc_unpacked.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const LeafId = packed_row.LeafId;
const invalid = intern.invalid_id;
const invalid_pc = general_ir.invalid_pc;
const invalid_u16 = general_ir.invalid_u16;
const none = value.none;

/// Low VM-step threshold so `-simulate num=200 -depth 50` tiers up to native JIT by trace 0-1
/// while tiny 1-trace unit tests skip JIT compilation overhead.
pub const jit_step_thresh: u64 = 500;

/// Certifies whether lazy single-action evaluation is 100% sound for `env`:
/// every action must be compiled, mask-closed, pure-total, and contain zero inherently
/// fallible/trap opcodes (so evaluation errors in untried actions are never masked).
pub fn can_lazy_eval_actions(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.pool.consistent());
    const cm = &env.compiled;
    if (!cm.parallel_safe) return false;
    if (env.actions.items.len == 0) return false;
    if (cm.actions.len != env.actions.items.len) return false;
    var visited_defs: [256]bool = @splat(false);
    var def_stk: [64]u16 = undefined;
    var def_sp: usize = 0;
    for (cm.actions) |ca| {
        if (!ca.masks_closed or !ca.is_pure_total) return false;
        if (ca.fast_body_entry == invalid_pc or ca.fast_body_len == 0) return false;
        if (!scan_code_total(
            cm,
            &env.pool,
            ca.fast_body_entry,
            ca.fast_body_len,
            &visited_defs,
            &def_stk,
            &def_sp,
        )) {
            return false;
        }
    }
    while (def_sp > 0) {
        def_sp -= 1;
        const did = def_stk[def_sp];
        if (did >= cm.rec_defs.len) return false;
        const def = cm.rec_defs[did];
        if (!def.is_pure or def.entry == invalid_pc or def.code_len == 0) return false;
        if (!scan_code_total(
            cm,
            &env.pool,
            def.entry,
            def.code_len,
            &visited_defs,
            &def_stk,
            &def_sp,
        )) {
            return false;
        }
    }
    return true;
}

fn is_pos_int_const(cm: *const general_ir.CompiledModel, pool: *const ValuePool, idx: u16) bool {
    assert(cm.code.len == cm.spans.len);
    assert(pool.empty_set != none);
    if (idx >= cm.consts.len) return false;
    const v = cm.consts[idx];
    if (v == none) return false;
    if (ValuePool.is_small_int(v)) return ValuePool.small_int_of(v) > 0;
    const e = pool.get(v);
    return e.tag == .int_v and e.i > 0;
}

fn builtin_is_pure_total(raw_fn: u16) bool {
    assert(stdlib.table.len > 0);
    assert(stdlib.table.len <= std.math.maxInt(u16));
    const fn_id = std.enums.fromInt(stdlib.Fn, raw_fn) orelse return false;
    const idx = stdlib.index_of(fn_id);
    if (idx >= stdlib.table.len) return false;
    const info = stdlib.table[idx].info;
    if (info.kind != .pure) return false;
    if (info.id == .assert_op or info.id == .assert_eq) return false;
    return !community.is_impure(info.id);
}

fn scan_code_total(
    cm: *const general_ir.CompiledModel,
    pool: *const ValuePool,
    entry: u32,
    len: u32,
    visited: *[256]bool,
    def_stk: *[64]u16,
    def_sp: *usize,
) bool {
    assert(entry + len <= cm.code.len);
    assert(def_sp.* <= def_stk.len);
    const body = cm.code[entry..][0..len];
    for (body, 0..) |inst, i| {
        switch (inst.op) {
            .fallback_ast,
            .case_fail,
            .assert_true,
            .choose_init,
            .choose_next,
            .pow_op,
            .eval_enabled,
            .rec_fold_rev_reduce,
            => return false,
            .div_floor, .mod_op => {
                if (i == 0 or body[i - 1].op != .load_const) return false;
                if (!is_pos_int_const(cm, pool, body[i - 1].a)) return false;
            },
            .call_builtin => {
                if (!builtin_is_pure_total(inst.a)) return false;
            },
            .call_def => {
                const did = inst.a;
                if (did >= visited.len) return false;
                if (!visited[did]) {
                    if (def_sp.* >= def_stk.len) return false;
                    visited[did] = true;
                    def_stk[def_sp.*] = did;
                    def_sp.* += 1;
                }
            },
            else => {},
        }
    }
    return true;
}

// ==================================================================== unpacked compiled helpers

pub fn expand_action_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ai: u32,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    assert(env.frozen);
    assert(ai < env.actions.items.len);
    const cm = &env.compiled;
    if (ai < cm.actions.len) {
        const ca = cm.actions[ai];
        if (ca.index_var != invalid_u16) {
            if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        if (ca.fast_body_entry != invalid_pc) {
            const ar = try vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                env.var_count(),
                rows,
                acts,
                ai,
            );
            if (ar == .done) return;
            env.pool.err_msg.clearRetainingCapacity();
        } else if (ca.guard_entry != invalid_pc) {
            const gr = try vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
            if (gr == .eval_failed) env.pool.err_msg.clearRetainingCapacity();
        }
    }
    try eval_entry.eval_next_one(env, ai, cur, rows, acts);
}

pub fn expand_all_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    cur: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    assert(env.frozen);
    assert(cur.len == env.var_count());
    for (0..env.actions.items.len) |ai| {
        try expand_action_unpacked(vm, env, @intCast(ai), cur, rows, acts);
    }
}

pub fn eval_pred_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
    dirty: u64,
) value.Error!bool {
    assert(p.node != invalid);
    assert(cur.len == env.var_count());
    const cm = &env.compiled;
    if (cp) |ci| {
        if (ci.source_node == p.node) {
            if (nxt == null and s_row != null and ci.masks_closed and ci.is_pure_total) {
                if (ci.all_covered or (dirty & ci.read_cur_mask) == 0) return true;
                if (ci.clause_len > 0) {
                    const r = try inc_unpacked.eval_clauses_unpacked(
                        vm,
                        env,
                        ci,
                        s_row.?,
                        cur,
                        dirty,
                    );
                    if (r == .hold) return true;
                    if (r == .violated) return false;
                }
            }
            if (ci.entry != invalid_pc) {
                const can_memo = nxt == null and ci.masks_closed and
                    ci.is_pure_total and ci.read_cur_mask != 0;
                const res = if (can_memo)
                    try vm.eval_bool_memo(cm, ci.entry, env, cur, ci.read_cur_mask)
                else
                    try vm.eval_bool(cm, ci.entry, env, cur, nxt);
                switch (res) {
                    .ok => |b| return b,
                    .fallback => {},
                    .eval_failed => env.pool.err_msg.clearRetainingCapacity(),
                }
            }
        }
    }
    if (nxt) |t| return vm.ast_endpoints.eval_pair(env, p, cur, t);
    return env.eval_pred(p, cur, nxt);
}

pub fn first_false_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
    pins_action: ?general_ir.CompiledAction,
    which: *usize,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == env.var_count());
    const dirty: u64 = if (nxt == null and s_row != null)
        inc_unpacked.unpacked_dirty_mask(s_row.?, cur, pins_action)
    else
        std.math.maxInt(u64);
    for (preds, 0..) |p, k| {
        which.* = k;
        const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
        if (!try eval_pred_unpacked(vm, env, p, cp, cur, nxt, s_row, dirty)) return true;
    }
    return false;
}

pub fn all_hold_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    cur: []const ValueId,
    nxt: ?[]const ValueId,
    s_row: ?[]const ValueId,
) value.Error!bool {
    assert(preds.len <= std.math.maxInt(u32));
    assert(cur.len == env.var_count());
    var dummy: usize = 0;
    return !(try first_false_unpacked(vm, env, preds, compiled, cur, nxt, s_row, null, &dummy));
}

// ==================================================================== packed simulation state

pub const PackedExpResult = union(enum) {
    ok,
    shape_mismatch: u64,
    eval_failed,
};

pub const PackedPredResult = union(enum) {
    all_hold,
    violated: usize,
    eval_failed: usize,
};

pub const PackedSim = struct {
    active: bool = false,
    schema: packed_row.PackedSchema = .empty,
    leaves: packed_row.PackedLeafPool = .empty,
    dispatch: dispatch_mod.PackedDispatchTable = .{},
    pcode: general_ir.PackedCode = .empty,
    range_cache: packed_row.LeafRangeCache = .{},
    type_cache: packed_row.LeafRangeCache = .{},
    pred_cache: dispatch_mod.LeafPredCache = .{},
    starts: std.ArrayList(LeafId) = .empty,
    leaf_synced: u32 = 0,
    inv_read_mask: u64 = std.math.maxInt(u64),

    pub const empty: PackedSim = .{};

    pub fn deinit(self: *PackedSim, gpa: std.mem.Allocator) void {
        assert(!self.active or self.schema.active);
        assert(self.leaf_synced <= self.leaves.count());
        self.starts.deinit(gpa);
        self.pred_cache.deinit(gpa);
        self.type_cache.deinit(gpa);
        self.range_cache.deinit(gpa);
        self.pcode.deinit(gpa);
        self.dispatch.deinit(gpa);
        self.leaves.deinit(gpa);
        self.schema.deinit(gpa);
        self.* = .empty;
    }

    pub fn init_from_starts(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        starts_rows: []const ValueId,
        vm: *general_ir.VmExec,
        var_max_depth: *const [packed_row.max_vars]u8,
    ) error{OutOfMemory}!PackedSim {
        assert(env.frozen);
        const n = env.var_count();
        assert(starts_rows.len % @max(n, 1) == 0);
        if (!env.compiled.parallel_safe or n == 0 or n > packed_row.max_vars) return .empty;
        if (starts_rows.len == 0) return .empty;
        var schema = packed_row.PackedSchema.infer_from_inits_ext(
            gpa,
            &env.pool,
            starts_rows,
            n,
            &env.compiled.var_subset_univ,
            var_max_depth,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .empty,
        };
        if (!schema.active) return .empty;
        errdefer schema.deinit(gpa);
        var self: PackedSim = .{ .active = true, .schema = schema };
        schema = .empty;
        errdefer self.deinit(gpa);
        if (!try self.pack_init_starts(gpa, env, starts_rows)) {
            self.deinit(gpa);
            return .empty;
        }
        try self.init_tables(gpa, env, vm);
        return self;
    }

    fn pack_init_starts(
        self: *PackedSim,
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        starts_rows: []const ValueId,
    ) error{OutOfMemory}!bool {
        assert(self.schema.active);
        const n: usize = self.schema.n_vars;
        assert(starts_rows.len % n == 0);
        const count = starts_rows.len / n;
        const stride: usize = self.schema.total_slots;
        try self.starts.resize(gpa, count * stride);
        var mctx: MasterInternCtx = .{ .gpa = gpa, .leaves = &self.leaves };
        const interner = mctx.interner();
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const row = starts_rows[i * n .. (i + 1) * n];
            const dst = self.starts.items[i * stride ..][0..stride];
            const ok = try pack_one_row(&self.schema, interner, &env.pool, row, dst, null);
            if (!ok) return false;
            self.mark_row_leaves(dst);
        }
        return true;
    }

    fn init_tables(
        self: *PackedSim,
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        vm: *general_ir.VmExec,
    ) error{OutOfMemory}!void {
        assert(self.schema.active);
        assert(env.frozen);
        try self.dispatch.init_slots(gpa, &self.schema, &env.pool, env.compiled.actions);
        self.pcode = try general_ir.PackedCode.build(
            gpa,
            &env.compiled,
            &self.schema,
            &env.pool,
            &env.def_cache,
        );
        try self.pred_cache.init_clauses(
            gpa,
            &self.schema,
            &env.pool,
            env.compiled.inv_clauses,
            &self.pcode,
        );
        self.inv_read_mask = compute_inv_read_mask(env, &self.schema);
        try self.sync_leaves(gpa, env, vm);
    }

    pub fn ensure_jit(
        self: *PackedSim,
        gpa: std.mem.Allocator,
        env: *const ModelEnv,
    ) error{OutOfMemory}!void {
        assert(self.active);
        assert(self.schema.active);
        if (self.pcode.code.len > 0) {
            try self.pcode.ensure_jit(gpa, &env.compiled, &env.pool, &self.schema);
        }
    }

    pub fn mark_row_leaves(self: *PackedSim, slots: []const LeafId) void {
        assert(self.schema.active);
        assert(slots.len == self.schema.total_slots);
        const raw = &self.schema.slot_is_raw;
        const vidx = &self.schema.slot_var_idx;
        for (slots, 0..) |lid, si| {
            if (!raw[si] and lid >= self.leaf_synced and (lid & packed_row.local_leaf_bit) == 0) {
                self.leaves.mark_var(lid, vidx[si]);
            }
        }
    }

    pub fn sync_new_rows(
        self: *PackedSim,
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        vm: *general_ir.VmExec,
        packed_rows: []const LeafId,
    ) error{OutOfMemory}!void {
        assert(self.active);
        const stride: usize = self.schema.total_slots;
        assert(packed_rows.len % stride == 0);
        if (self.leaves.count() <= self.leaf_synced) return;
        const n_rows = packed_rows.len / stride;
        var k: usize = 0;
        while (k < n_rows) : (k += 1) {
            self.mark_row_leaves(packed_rows[k * stride ..][0..stride]);
        }
        try self.sync_leaves(gpa, env, vm);
    }

    pub fn sync_leaves(
        self: *PackedSim,
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        vm: *general_ir.VmExec,
    ) error{OutOfMemory}!void {
        assert(self.active);
        const cur = self.leaves.count();
        assert(self.leaf_synced <= cur);
        if (cur == self.leaf_synced) return;
        if (env.compiled.range_sets.len > 0) {
            try self.range_cache.sync(
                gpa,
                &env.pool,
                &self.leaves,
                env.compiled.range_sets,
                &env.compiled.range_var_masks,
            );
        }
        if (self.pcode.type_sets.len > 0) {
            try self.type_cache.sync(
                gpa,
                &env.pool,
                &self.leaves,
                self.pcode.type_sets,
                &self.pcode.type_var_masks,
            );
        }
        try self.dispatch.sync(gpa, &env.pool, &self.schema, &self.leaves, env.compiled.actions);
        try self.pred_cache.sync(
            gpa,
            vm,
            env,
            &self.schema,
            &self.leaves,
            &self.pcode,
            &self.type_cache,
        );
        self.leaf_synced = cur;
    }

    pub inline fn make_pctx(
        self: *const PackedSim,
        cur_slots: []const LeafId,
        nxt_slots: ?[]const LeafId,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        op_cache: ?*packed_row.WorkerOpCache,
        interner: ?packed_row.LeafInterner,
        out_rows: ?*std.ArrayList(LeafId),
        out_gpa: ?std.mem.Allocator,
    ) general_ir.PackedExecCtx {
        assert(self.active);
        assert(cur_slots.len == self.schema.total_slots);
        const has_pc = self.pcode.code.len > 0;
        return .{
            .schema = &self.schema,
            .leaves = &self.leaves,
            .wbuf = wbuf,
            .interner = interner,
            .op_cache = op_cache,
            .cur_slots = cur_slots,
            .nxt_slots = nxt_slots,
            .out_packed_rows = out_rows,
            .out_packed_gpa = out_gpa,
            .code = if (has_pc) self.pcode.code else null,
            .spans = if (has_pc) self.pcode.spans else null,
            .rec_entries = self.pcode.rec_entries,
            .bitset_descs = self.pcode.bitset_descs,
            .bitset_masks = self.pcode.bitset_masks,
            .pcode = if (has_pc) &self.pcode else null,
            .type_cache = if (self.pcode.type_sets.len > 0) &self.type_cache else null,
        };
    }

    pub fn materialize_row(
        self: *const PackedSim,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        pool: *ValuePool,
        slots: []const LeafId,
        out: *[packed_row.max_vars]ValueId,
    ) value.Error![]const ValueId {
        assert(self.active);
        assert(slots.len == self.schema.total_slots);
        return dispatch_mod.materialize_row_buf(&self.schema, &self.leaves, wbuf, pool, slots, out);
    }
};

pub const MasterInternCtx = struct {
    gpa: std.mem.Allocator,
    leaves: *packed_row.PackedLeafPool,

    pub fn interner(self: *MasterInternCtx) packed_row.LeafInterner {
        assert(self.leaves.count() <= packed_row.max_global_leaves);
        assert(self.leaves.val_ids.items.len == self.leaves.val_fps.items.len);
        return .{
            .ctx = @ptrCast(self),
            .leaves = self.leaves,
            .intern_fn = intern_master_cb,
        };
    }

    fn intern_master_cb(
        raw: *anyopaque,
        pool: *ValuePool,
        vid: ValueId,
    ) packed_row.PackError!LeafId {
        const self: *MasterInternCtx = @ptrCast(@alignCast(raw));
        assert(vid != none);
        assert(pool.shared_perm == null);
        return self.leaves.intern_master(self.gpa, pool, vid);
    }
};

pub const WorkerInternCtx = struct {
    gpa: std.mem.Allocator,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: *packed_row.WorkerLeafBuf,

    pub fn interner(self: *WorkerInternCtx) packed_row.LeafInterner {
        assert(self.leaves.count() <= packed_row.max_global_leaves);
        assert(self.wbuf.vals.items.len == self.wbuf.fps.items.len);
        return .{
            .ctx = @ptrCast(self),
            .leaves = self.leaves,
            .intern_fn = intern_worker_cb,
        };
    }

    fn intern_worker_cb(
        raw: *anyopaque,
        pool: *ValuePool,
        vid: ValueId,
    ) packed_row.PackError!LeafId {
        const self: *WorkerInternCtx = @ptrCast(@alignCast(raw));
        assert(vid != none);
        assert(pool.shared_perm != null);
        if (!ValuePool.is_scratch(vid) and vid < self.leaves.perm_to_leaf.items.len) {
            const lid = self.leaves.perm_to_leaf.items[vid];
            if (lid != packed_row.leaf_none) return lid;
        }
        const ev = pool.get(vid);
        if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
            return error.ShapeMismatch;
        }
        const vfp = try pool.value_fp(vid);
        if (try self.leaves.lookup_frozen_fp(pool, vid, vfp)) |lid| return lid;
        if (try self.wbuf.find_local(pool, &pool.arenas[1], vid, vfp)) |lid| {
            // Keep live_vals pinned to the permanently retained scratch slot (< mark.entries).
            const idx: usize = lid & packed_row.leaf_idx_mask;
            self.wbuf.live_vals.items[idx] = self.wbuf.vals.items[idx];
            return lid;
        }
        return self.wbuf.append_local(self.gpa, vid, vid, vfp);
    }
};

fn compute_inv_read_mask(env: *const ModelEnv, schema: *const packed_row.PackedSchema) u64 {
    assert(env.frozen);
    assert(schema.active);
    if (env.invariants.items.len == 0) return 0;
    const compiled = env.compiled.invariants;
    if (compiled.len < env.invariants.items.len) return std.math.maxInt(u64);
    var mask: u64 = 0;
    for (env.invariants.items, 0..) |inv, i| {
        const ci = compiled[i];
        if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) {
            return std.math.maxInt(u64);
        }
        if (ci.all_covered) continue;
        if (ci.clause_len == 0) {
            mask |= ci.read_cur_mask;
            continue;
        }
        const clauses = env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
        for (clauses) |cl| {
            if (cl.kind == .subset_univ) {
                if (schema.bitset_univ_of_var(cl.target_var)) |univ| {
                    if (univ.univ_set == cl.range_set) continue;
                }
            }
            mask |= cl.read_cur_mask;
        }
    }
    return mask;
}

pub fn pack_one_row(
    schema: *const packed_row.PackedSchema,
    interner: packed_row.LeafInterner,
    pool: *ValuePool,
    row: []const ValueId,
    dst: []LeafId,
    mismatch_mask: ?*u64,
) error{OutOfMemory}!bool {
    assert(schema.active);
    assert(row.len == schema.n_vars);
    assert(dst.len == schema.total_slots);
    var vi: u16 = 0;
    while (vi < schema.n_vars) : (vi += 1) {
        const st = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        packed_row.pack_node(
            schema,
            interner,
            pool,
            schema.var_roots[vi],
            row[vi],
            dst[st..][0..cnt],
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.ShapeMismatch => {
                if (mismatch_mask) |mm| mm.* |= @as(u64, 1) << @intCast(vi);
                return false;
            },
            error.LeafTableFull, error.EvalFailed => return false,
        };
    }
    return true;
}

pub fn expand_action_packed(
    gpa: std.mem.Allocator,
    ps: *const PackedSim,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ai: u32,
    cur_slots: []const LeafId,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    op_cache: ?*packed_row.WorkerOpCache,
    interner: packed_row.LeafInterner,
    batch_opt: ?*general_ir.VmExec.PackedActionBatch,
    out_packed: *std.ArrayList(LeafId),
    acts: *std.ArrayList(u32),
    tmp_rows: *std.ArrayList(ValueId),
) error{OutOfMemory}!PackedExpResult {
    assert(ps.active);
    assert(ai < env.actions.items.len);
    const cm = &env.compiled;
    const p_entries = ps.pcode.action_entries;
    const use_pcode = ai < p_entries.len and p_entries[ai] != invalid_pc;
    const entry = if (use_pcode)
        p_entries[ai]
    else if (ai < cm.actions.len)
        cm.actions[ai].fast_body_entry
    else
        invalid_pc;
    if (entry != invalid_pc) {
        if (use_pcode and batch_opt != null) {
            var stutter: u32 = 0;
            const bp = batch_opt.?;
            const ar = try general_ir.VmExec.exec_action_batch_one(bp, entry, ai, &stutter);
            if (bp.rc.packed_ctx.?.shape_mismatch) {
                return .{ .shape_mismatch = bp.rc.packed_ctx.?.mismatch_var_mask };
            }
            if (ar == .done) return .ok;
            env.pool.err_msg.clearRetainingCapacity();
        } else {
            var pctx = ps.make_pctx(cur_slots, null, wbuf, op_cache, interner, out_packed, gpa);
            if (!use_pcode) {
                pctx.code = null;
                pctx.spans = null;
            }
            const ar = try vm.exec_action_packed(cm, entry, env, &pctx, env.var_count(), acts, ai);
            if (pctx.shape_mismatch) return .{ .shape_mismatch = pctx.mismatch_var_mask };
            if (ar == .done) return .ok;
            env.pool.err_msg.clearRetainingCapacity();
        }
    }
    return expand_action_packed_fallback(
        gpa,
        ps,
        env,
        ai,
        cur_slots,
        wbuf,
        interner,
        out_packed,
        acts,
        tmp_rows,
    );
}

fn expand_action_packed_fallback(
    gpa: std.mem.Allocator,
    ps: *const PackedSim,
    env: *ModelEnv,
    ai: u32,
    cur_slots: []const LeafId,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    interner: packed_row.LeafInterner,
    out_packed: *std.ArrayList(LeafId),
    acts: *std.ArrayList(u32),
    tmp_rows: *std.ArrayList(ValueId),
) error{OutOfMemory}!PackedExpResult {
    assert(ps.active);
    assert(ai < env.actions.items.len);
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    const cur_row = ps.materialize_row(wbuf, &env.pool, cur_slots, &cur_buf) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .eval_failed;
    };
    tmp_rows.clearRetainingCapacity();
    const acts_before = acts.items.len;
    eval_entry.eval_next_one(env, ai, cur_row, tmp_rows, acts) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        return .eval_failed;
    };
    const added = acts.items.len - acts_before;
    const stride: usize = ps.schema.total_slots;
    const n: usize = ps.schema.n_vars;
    var k: usize = 0;
    while (k < added) : (k += 1) {
        const dst_start = out_packed.items.len;
        try out_packed.resize(gpa, dst_start + stride);
        const dst = out_packed.items[dst_start..][0..stride];
        const row = tmp_rows.items[k * n .. (k + 1) * n];
        var mm: u64 = 0;
        if (!try pack_one_row(&ps.schema, interner, &env.pool, row, dst, &mm)) {
            out_packed.shrinkRetainingCapacity(dst_start);
            acts.shrinkRetainingCapacity(acts_before + k);
            return .{ .shape_mismatch = mm };
        }
    }
    return .ok;
}

pub fn compute_slot_diff(
    schema: *const packed_row.PackedSchema,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    changed_mask: *u64,
    dirty_mask: *packed_row.SlotMask,
) void {
    assert(schema.active);
    assert(s_slots.len == schema.total_slots);
    assert(t_slots.len == s_slots.len);
    var cm: u64 = 0;
    var dm = packed_row.slot_mask_empty;
    const vidx = &schema.slot_var_idx;
    for (s_slots, t_slots, 0..) |sv, tv, si| {
        if (sv == tv) continue;
        cm |= @as(u64, 1) << @intCast(vidx[si]);
        packed_row.slot_mask_set(&dm, si);
    }
    changed_mask.* = cm;
    dirty_mask.* = dm;
}

pub fn check_packed_preds(
    ps: *const PackedSim,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    preds: []const Pred,
    compiled: []const general_ir.CompiledPred,
    packed_entries: []const u32,
    pred_slot_masks: []const packed_row.SlotMask,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const LeafId,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) error{OutOfMemory}!PackedPredResult {
    assert(ps.active);
    assert(preds.len <= std.math.maxInt(u32));
    var cur_buf: [packed_row.max_vars]ValueId = undefined;
    var nxt_buf: [packed_row.max_vars]ValueId = undefined;
    for (preds, 0..) |p, k| {
        const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
        const pe = if (k < packed_entries.len) packed_entries[k] else invalid_pc;
        const pm: ?packed_row.SlotMask = if (k < pred_slot_masks.len) pred_slot_masks[k] else null;
        if (try try_inc_packed_pred(
            ps,
            vm,
            env,
            p,
            cp,
            pctx,
            s_slots,
            pm,
            changed_mask,
            dirty_mask,
        )) |ok| {
            if (!ok) return .{ .violated = k };
            continue;
        }
        const ok = eval_one_packed_pred(
            ps,
            vm,
            env,
            p,
            cp,
            pe,
            pctx,
            &cur_buf,
            &nxt_buf,
        ) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return .{ .eval_failed = k };
        };
        if (!ok) return .{ .violated = k };
    }
    return .all_hold;
}

fn try_inc_packed_pred(
    ps: *const PackedSim,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    pctx: *general_ir.PackedExecCtx,
    s_slots: ?[]const LeafId,
    pm: ?packed_row.SlotMask,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) error{OutOfMemory}!?bool {
    assert(ps.active);
    assert(p.node != invalid);
    const ss = s_slots orelse return null;
    const ci = cp orelse return null;
    if (ci.source_node != p.node or !ci.masks_closed or !ci.is_pure_total) return null;
    if (ci.all_covered or (changed_mask & ci.read_cur_mask) == 0) return true;
    if (pm) |psm| if (packed_row.slot_mask_disjoint(dirty_mask, psm)) return true;
    if (ci.clause_len == 0) return null;
    const r = try inc_packed.eval_clauses_packed(
        vm,
        env,
        ci,
        pctx,
        ss,
        &ps.range_cache,
        &ps.pred_cache,
        changed_mask,
        dirty_mask,
    );
    return switch (r) {
        .hold => true,
        .violated => false,
        .fallback => null,
    };
}

fn eval_one_packed_pred(
    ps: *const PackedSim,
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    p: Pred,
    cp: ?general_ir.CompiledPred,
    packed_entry: u32,
    pctx: *general_ir.PackedExecCtx,
    cur_buf: *[packed_row.max_vars]ValueId,
    nxt_buf: *[packed_row.max_vars]ValueId,
) value.Error!bool {
    assert(ps.active);
    assert(p.node != invalid);
    if (cp) |ci| {
        const use_pc = pctx.code != null and packed_entry != invalid_pc;
        const entry = if (use_pc) packed_entry else ci.entry;
        if (ci.source_node == p.node and entry != invalid_pc) {
            const saved_code = pctx.code;
            const saved_spans = pctx.spans;
            if (!use_pc) {
                pctx.code = null;
                pctx.spans = null;
            }
            defer {
                pctx.code = saved_code;
                pctx.spans = saved_spans;
            }
            const res = try vm.eval_pred_packed_auto(&env.compiled, ci, entry, env, pctx);
            switch (res) {
                .ok => |b| return b,
                .fallback => {},
                .eval_failed => env.pool.err_msg.clearRetainingCapacity(),
            }
        }
    }
    const cur_row = try ps.materialize_row(pctx.wbuf, &env.pool, pctx.cur_slots, cur_buf);
    const nxt_row: ?[]const ValueId = if (pctx.nxt_slots) |ns|
        try ps.materialize_row(pctx.wbuf, &env.pool, ns, nxt_buf)
    else
        null;
    if (nxt_row) |t| return vm.ast_endpoints.eval_pair(env, p, cur_row, t);
    return env.eval_pred(p, cur_row, nxt_row);
}

/// Computes a fast 64-bit state-row hash for O(depth) trace-liveness deduplication.
pub fn row_hash(env: *ModelEnv, row: []const ValueId) error{OutOfMemory}!u64 {
    assert(env.frozen);
    assert(row.len == env.var_count());
    var h: u64 = 0x9E37_79B9_7F4A_7C15;
    for (row) |v| {
        const fp = (env.pool.value_fp(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => value.Fp128.zero,
        }).fold64();
        h = std.hash.Wyhash.hash(h, std.mem.asBytes(&fp));
    }
    return h;
}
