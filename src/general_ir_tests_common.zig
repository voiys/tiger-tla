//! Shared oracle and JIT differential helpers for `general_ir` unit tests.

const std = @import("std");
const testing = std.testing;
const assert = std.debug.assert;
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const test_support = @import("test_support.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const none = value.none;
const TestModel = test_support.TestModel;
const PackedCode = general_ir.PackedCode;
const EvalBoolResult = general_ir.EvalBoolResult;
const PackedExecCtx = general_ir.PackedExecCtx;
const VmExec = general_ir.VmExec;
const invalid_pc = general_ir.invalid_pc;
const invalid_u16 = general_ir.invalid_u16;

fn eval_bool_or_false(res: eval.Error!bool) error{OutOfMemory}!bool {
    return res catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => false,
    };
}

pub fn check_oracle_invs(env: *ModelEnv, vm: *VmExec, s: []const ValueId) !bool {
    assert(s.len == env.var_count());
    assert(env.frozen);
    const cm = &env.compiled;
    var parent_inv_ok = true;
    for (env.invariants.items, 0..) |inv, ji| {
        const ast_b = env.eval_pred(inv, s, null);
        if (cm.invariants[ji].entry != invalid_pc) {
            const vr = try vm.eval_bool(cm, cm.invariants[ji].entry, env, s, null);
            switch (vr) {
                .ok => |vb| {
                    const ab = try ast_b;
                    try testing.expectEqual(ab, vb);
                    if (!ab) parent_inv_ok = false;
                },
                .eval_failed => {
                    try testing.expectError(error.EvalFailed, ast_b);
                    parent_inv_ok = false;
                },
                .fallback => if (!(try eval_bool_or_false(ast_b))) {
                    parent_inv_ok = false;
                },
            }
        } else if (!(try eval_bool_or_false(ast_b))) {
            parent_inv_ok = false;
        }
    }
    return parent_inv_ok;
}

pub fn check_oracle_step(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    vm: *VmExec,
    s: []const ValueId,
    next_f: *std.ArrayList(ValueId),
) !void {
    assert(s.len == env.var_count());
    assert(env.frozen);
    const cm = &env.compiled;
    const n = env.var_count();
    const parent_ok = try check_oracle_invs(env, vm, s);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    const ast_err = env.eval_next(s, &ast_rows, &ast_acts);
    const vm_err = run_vm_actions(env, vm, s, &vm_rows, &vm_acts);
    if (ast_err) |_| {
        try vm_err;
        try testing.expectEqualSlices(u32, ast_acts.items, vm_acts.items);
        try testing.expectEqual(ast_rows.items.len, vm_rows.items.len);
        for (ast_rows.items, vm_rows.items) |av, vv| {
            try testing.expect(try env.pool.value_eq(av, vv));
        }
        for (vm_acts.items, 0..) |ai, k| {
            const t = vm_rows.items[k * n .. (k + 1) * n];
            const ca = cm.actions[ai];
            if (parent_ok and ca.masks_closed) {
                for (env.invariants.items, 0..) |inv, ji| {
                    const ci = cm.invariants[ji];
                    if (ci.masks_closed and ci.is_pure_total and
                        (ca.write_mask & ci.read_cur_mask) == 0)
                    {
                        try testing.expect(try env.eval_pred(inv, t, null));
                    }
                }
            }
            if (next_f.items.len / n < 32) {
                for (t) |tv| try next_f.append(gpa, try env.pool.promote(tv));
            }
        }
    } else |ae| {
        try testing.expectError(ae, vm_err);
    }
}

pub fn run_vm_actions(
    env: *ModelEnv,
    vm: *VmExec,
    s: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    const cm = &env.compiled;
    const n = env.var_count();
    assert(s.len == n);
    assert(cm.actions.len == env.actions.items.len);
    for (env.actions.items, 0..) |_, ai| {
        const ca = cm.actions[ai];
        if (ca.index_var != invalid_u16) {
            if (try VmExec.dispatch_skip(ca, &env.pool, s)) continue;
        }
        if (ca.fast_body_entry != invalid_pc) {
            const ar = try vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                s,
                n,
                rows,
                acts,
                @intCast(ai),
            );
            if (ar == .done) continue;
        } else if (ca.guard_entry != invalid_pc) {
            const gr = try vm.eval_bool(cm, ca.guard_entry, env, s, null);
            if (gr == .ok and !gr.ok) continue;
        }
        try env.eval_next_one(@intCast(ai), s, rows, acts);
    }
}

/// `vm.eval_bool` over `row` at `entry` (no `nxt`) must equal `want`.
pub fn expect_bool(
    vm: *VmExec,
    env: *ModelEnv,
    entry: u32,
    row: []const ValueId,
    want: EvalBoolResult,
) !void {
    assert(env.frozen);
    assert(entry < env.compiled.code.len);
    try testing.expectEqual(want, try vm.eval_bool(&env.compiled, entry, env, row, null));
}

/// The model's `Init` states, flattened. Caller deinits.
pub fn load_init_rows(gpa: std.mem.Allocator, env: *ModelEnv) !std.ArrayList(ValueId) {
    assert(env.frozen);
    assert(env.frames.items.len == 0);
    var rows: std.ArrayList(ValueId) = .empty;
    errdefer rows.deinit(gpa);
    try env.eval_init(&rows);
    return rows;
}

pub fn check_oracle_model(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
    expect_compiled_actions: bool,
) !void {
    assert(tla_src.len > 0);
    assert(cfg_src.len > 0);
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla_src, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;
    if (expect_compiled_actions) {
        var any_fast = false;
        for (env.compiled.actions) |a| {
            if (a.fast_body_entry != invalid_pc or a.guard_entry != invalid_pc) any_fast = true;
        }
        try testing.expect(any_fast);
    }
    var init_rows = try load_init_rows(gpa, env);
    defer init_rows.deinit(gpa);
    const n = env.var_count();
    var frontier: std.ArrayList(ValueId) = .empty;
    defer frontier.deinit(gpa);
    for (init_rows.items) |v| try frontier.append(gpa, try env.pool.promote(v));
    env.reset_scratch();
    var vm: VmExec = .{};
    defer vm.deinit(gpa);
    var round: u32 = 0;
    while (round < 2 and frontier.items.len > 0) : (round += 1) {
        var next_f: std.ArrayList(ValueId) = .empty;
        defer next_f.deinit(gpa);
        const fcount = @min(frontier.items.len / n, 32);
        for (0..fcount) |si| {
            try check_oracle_step(gpa, env, &vm, frontier.items[si * n .. (si + 1) * n], &next_f);
            env.reset_scratch();
        }
        frontier.clearRetainingCapacity();
        try frontier.appendSlice(gpa, next_f.items);
    }
}

pub fn check_jit_vs_interp_state(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    vm_jit: *VmExec,
    vm_int: *VmExec,
    cur: []const ValueId,
    next_f: *std.ArrayList(ValueId),
) !void {
    const n = env.var_count();
    assert(cur.len == n);
    assert(!vm_jit.disable_jit);
    assert(vm_int.disable_jit);
    const cm = &env.compiled;
    for (cm.invariants) |inv| {
        if (inv.entry == invalid_pc) continue;
        const bj = try vm_jit.eval_bool(cm, inv.entry, env, cur, null);
        const bi = try vm_int.eval_bool(cm, inv.entry, env, cur, null);
        try testing.expectEqual(bi, bj);
        if (bi == .eval_failed) try testing.expectEqual(vm_int.err_node, vm_jit.err_node);
    }
    var r_jit: std.ArrayList(ValueId) = .empty;
    defer r_jit.deinit(gpa);
    var r_int: std.ArrayList(ValueId) = .empty;
    defer r_int.deinit(gpa);
    var a_jit: std.ArrayList(u32) = .empty;
    defer a_jit.deinit(gpa);
    var a_int: std.ArrayList(u32) = .empty;
    defer a_int.deinit(gpa);
    for (cm.actions, 0..) |ca, ai| {
        if (ca.fast_body_entry == invalid_pc) continue;
        r_jit.clearRetainingCapacity();
        r_int.clearRetainingCapacity();
        a_jit.clearRetainingCapacity();
        a_int.clearRetainingCapacity();
        const oj = try vm_jit.exec_action(
            cm,
            ca.fast_body_entry,
            env,
            cur,
            n,
            &r_jit,
            &a_jit,
            @intCast(ai),
        );
        const oi = try vm_int.exec_action(
            cm,
            ca.fast_body_entry,
            env,
            cur,
            n,
            &r_int,
            &a_int,
            @intCast(ai),
        );
        try testing.expectEqual(oi, oj);
        try testing.expectEqualSlices(u32, a_int.items, a_jit.items);
        try testing.expectEqual(r_int.items.len, r_jit.items.len);
        for (r_int.items, r_jit.items) |vi, vj| {
            try testing.expect(try env.pool.value_eq(vi, vj));
        }
        if (next_f.items.len / n < 24 and r_jit.items.len > 0) {
            for (r_jit.items[0..@min(r_jit.items.len, n * 4)]) |v| {
                try next_f.append(gpa, try env.pool.promote(v));
            }
        }
    }
}

pub fn check_jit_vs_interp_model(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
) !void {
    assert(tla_src.len > 0);
    assert(cfg_src.len > 0);
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla_src, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;
    var init_rows = try load_init_rows(gpa, env);
    defer init_rows.deinit(gpa);
    const n = env.var_count();
    assert(n > 0);
    var frontier: std.ArrayList(ValueId) = .empty;
    defer frontier.deinit(gpa);
    for (init_rows.items) |v| try frontier.append(gpa, try env.pool.promote(v));
    env.reset_scratch();
    try env.compiled.ensure_jit(gpa, &env.pool);
    var vm_jit: VmExec = .{ .disable_jit = false };
    defer vm_jit.deinit(gpa);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var round: u32 = 0;
    while (round < 3 and frontier.items.len > 0) : (round += 1) {
        var next_f: std.ArrayList(ValueId) = .empty;
        defer next_f.deinit(gpa);
        const fcount = @min(frontier.items.len / n, 24);
        for (0..fcount) |si| {
            const cur = frontier.items[si * n .. (si + 1) * n];
            try check_jit_vs_interp_state(gpa, env, &vm_jit, &vm_int, cur, &next_f);
            env.reset_scratch();
        }
        frontier.clearRetainingCapacity();
        try frontier.appendSlice(gpa, next_f.items);
    }
}

pub fn check_jit_vs_interp_packed_actions(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    pcode: *const PackedCode,
    pctx: *PackedExecCtx,
) !void {
    const n = env.var_count();
    assert(n > 0);
    assert(pctx.schema.active);
    var vm_jit: VmExec = .{ .disable_jit = false };
    defer vm_jit.deinit(gpa);
    var vm_int: VmExec = .{ .disable_jit = true };
    defer vm_int.deinit(gpa);
    var rj: std.ArrayList(packed_row.LeafId) = .empty;
    defer rj.deinit(gpa);
    var ri: std.ArrayList(packed_row.LeafId) = .empty;
    defer ri.deinit(gpa);
    var aj: std.ArrayList(u32) = .empty;
    defer aj.deinit(gpa);
    var ai_l: std.ArrayList(u32) = .empty;
    defer ai_l.deinit(gpa);
    for (pcode.action_entries, 0..) |entry, ai| {
        if (entry == invalid_pc) continue;
        rj.clearRetainingCapacity();
        ri.clearRetainingCapacity();
        aj.clearRetainingCapacity();
        ai_l.clearRetainingCapacity();
        pctx.out_packed_rows = &rj;
        pctx.out_packed_gpa = gpa;
        const oj = try vm_jit.exec_action_packed(
            &env.compiled,
            entry,
            env,
            pctx,
            n,
            &aj,
            @intCast(ai),
        );
        pctx.out_packed_rows = &ri;
        const oi = try vm_int.exec_action_packed(
            &env.compiled,
            entry,
            env,
            pctx,
            n,
            &ai_l,
            @intCast(ai),
        );
        try testing.expectEqual(oi, oj);
        try testing.expectEqualSlices(u32, ai_l.items, aj.items);
        try testing.expectEqualSlices(packed_row.LeafId, ri.items, rj.items);
    }
}

pub const TestLeafCtx = struct {
    leaves: *packed_row.PackedLeafPool,
    gpa: std.mem.Allocator,

    fn intern_fn(
        raw: *anyopaque,
        pool: *ValuePool,
        vid: ValueId,
    ) packed_row.PackError!packed_row.LeafId {
        assert(vid != none);
        assert(pool.empty_set != none);
        const self: *TestLeafCtx = @ptrCast(@alignCast(raw));
        return self.leaves.intern_master(self.gpa, pool, vid);
    }

    pub fn interner(self: *TestLeafCtx) packed_row.LeafInterner {
        assert(self.leaves.val_ids.items.len == self.leaves.val_fps.items.len);
        return .{ .ctx = self, .leaves = self.leaves, .intern_fn = intern_fn };
    }
};

pub fn pack_test_row(
    schema: *const packed_row.PackedSchema,
    interner: packed_row.LeafInterner,
    pool: *ValuePool,
    row: []const ValueId,
    out: []packed_row.LeafId,
) !void {
    assert(schema.active);
    assert(row.len == schema.n_vars);
    for (row, 0..) |v, vi| {
        const start = schema.var_slot_start[vi];
        const cnt = schema.var_slot_count[vi];
        try packed_row.pack_node(
            schema,
            interner,
            pool,
            schema.var_roots[vi],
            v,
            out[start..][0..cnt],
        );
    }
}

pub fn check_jit_vs_interp_packed(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
) !void {
    assert(tla_src.len > 0);
    assert(cfg_src.len > 0);
    var tm: TestModel = undefined;
    try tm.init_in_place(gpa, tla_src, cfg_src);
    defer tm.deinit(gpa);
    const env = &tm.env;
    var init_rows = try load_init_rows(gpa, env);
    defer init_rows.deinit(gpa);
    const n = env.var_count();
    assert(n > 0);
    assert(init_rows.items.len >= n);
    var schema = try packed_row.PackedSchema.infer_from_inits_with_univs(
        gpa,
        &env.pool,
        init_rows.items,
        n,
        &env.compiled.var_subset_univ,
    );
    defer schema.deinit(gpa);
    try testing.expect(schema.active);
    var leaves: packed_row.PackedLeafPool = .empty;
    defer leaves.deinit(gpa);
    var pcode = try PackedCode.build(gpa, &env.compiled, &schema, &env.pool, &env.def_cache);
    defer pcode.deinit(gpa);
    try pcode.ensure_jit(gpa, &env.compiled, &env.pool, &schema);
    const cur_slots = try gpa.alloc(packed_row.LeafId, schema.total_slots);
    defer gpa.free(cur_slots);
    var lctx: TestLeafCtx = .{ .leaves = &leaves, .gpa = gpa };
    const interner = lctx.interner();
    try pack_test_row(&schema, interner, &env.pool, init_rows.items[0..n], cur_slots);
    var pctx: PackedExecCtx = .{
        .schema = &schema,
        .leaves = &leaves,
        .interner = interner,
        .cur_slots = cur_slots,
        .code = pcode.code,
        .spans = pcode.spans,
        .rec_entries = pcode.rec_entries,
        .bitset_descs = pcode.bitset_descs,
        .bitset_masks = pcode.bitset_masks,
        .pcode = &pcode,
    };
    try check_jit_vs_interp_packed_actions(gpa, env, &pcode, &pctx);
}
