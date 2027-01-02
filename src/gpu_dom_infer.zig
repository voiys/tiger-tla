//! Extended finite-domain inference for `gpu_lower.zig`.
//!
//! Runs only when static `v \in CONST_SET` / `v \subseteq CONST_SET` scanning leaves one or
//! more state variables unresolved. Combines three general, spec-agnostic stages:
//! 1. Elementwise constraint and bound scanning (`\A k \in D : v[k] \in S`, `v[k] <= C`,
//!    `v.f <= C`, `Nat` lower bounds), including an unconfigured root `TypeOK` whose
//!    bounds are always marked speculative (never trusted without a configured invariant).
//! 2. Static Init + Next set-union and literal collection (handles union-arm tuples such as
//!    `{<<>>} \cup (N \times R)` and filtered compound bitsets such as DAG edges).
//! 3. Live observation materialization (native: fed by `live_dom_obs.zig` without any prerun)
//!    or bounded WASM-only pre-run observation (`comptime is_wasm_or_freestanding`).

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const obs_mod = @import("gpu_dom_infer_obs.zig");
const scan = @import("gpu_dom_infer_scan.zig");
const seq_infer = @import("gpu_dom_infer_seq.zig");
const unions = @import("gpu_dom_infer_union.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const Id = value.ValueId;
const none = intern.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const RecFieldDom = lower.RecFieldDom;
const VarLayoutInfo = lower.VarLayoutInfo;
pub const ObsShape = obs_mod.ObsShape;
const new_obs = obs_mod.new_obs;
const observe_val = obs_mod.observe_val;
pub const has_unresolved = scan.has_unresolved;
pub const var_needs_seq_cap = scan.var_needs_seq_cap;
pub const known_static_bits = scan.known_static_bits;
const oom_or = scan.oom_or;

pub const ExtraBounds = scan.ExtraBounds;
pub const scan_extra_constraints = scan.scan_extra_constraints;

pub const is_wasm_or_freestanding = builtin.target.cpu.arch.isWasm() or
    builtin.target.os.tag == .freestanding;

pub const InferOutcome = enum { resolved, needs_obs };
pub const ObsInput = struct { obs: []const *ObsShape, seq_lens: []const u16 };

const int_headroom: i64 = 16;
const seq_headroom: u16 = 6;
const seq_min_cap: u16 = 12;

pub fn infer_missing_domains(
    ctx: ExtCtx,
    env: *eval.ModelEnv,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    check_deadlock: bool,
) Err!void {
    const out = try infer_domains_mode(
        ctx,
        env,
        pool,
        vars,
        check_deadlock,
        is_wasm_or_freestanding,
        null,
    );
    if (out == .needs_obs) return error.Bail;
}

fn import_obs_tree(ctx: ExtCtx, src_pool: *const value.ValuePool, root: *ObsShape) Err!void {
    assert(root.* == .empty or ctx.pool.consistent());
    assert(ctx.model.var_count > 0);
    var stk: std.ArrayList(*ObsShape) = .empty;
    defer stk.deinit(ctx.gpa);
    try stk.append(ctx.gpa, root);
    while (stk.pop()) |s| {
        switch (s.*) {
            .enumeration => |*xs| for (xs.items) |*id| {
                id.* = try ctx.import_val(src_pool, id.*);
            },
            .subset => |*xs| for (xs.items) |*id| {
                id.* = try ctx.import_val(src_pool, id.*);
            },
            .record => |fs| for (fs) |f| try stk.append(ctx.gpa, f.shape),
            .function => |f| {
                for (@constCast(f.keys)) |*k| k.* = try ctx.import_val(src_pool, k.*);
                try stk.append(ctx.gpa, f.elem);
            },
            .sequence => |sq| try stk.append(ctx.gpa, sq.elem),
            .empty, .boolean, .integer => {},
        }
    }
}

pub fn infer_domains_mode(
    ctx: ExtCtx,
    env: *eval.ModelEnv,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    check_deadlock: bool,
    allow_prerun: bool,
    obs_in: ?ObsInput,
) Err!InferOutcome {
    assert(vars.len == env.var_count());
    assert(vars.len > 0);
    assert(vars.len <= 64);
    if (!has_unresolved(pool, vars)) return .resolved;

    var extra: ExtraBounds = .{};
    defer extra.deinit(ctx.gpa);
    try scan_extra_constraints(ctx, pool, vars, &extra);
    if (!has_unresolved(pool, vars)) return .resolved;

    if (known_static_bits(pool, vars) >= 512) return error.Bail;

    var raw_init_rows: std.ArrayList(Id) = .empty;
    defer raw_init_rows.deinit(env.gpa);
    if (!(env.init_probe_safe() catch |err| return lower.map_eval_err(err))) return error.Bail;
    env.eval_init(&raw_init_rows) catch |err| return lower.map_eval_err(err);
    const nvars = vars.len;
    if (raw_init_rows.items.len == 0 or raw_init_rows.items.len % nvars != 0) return error.Bail;
    const init_rows = try ctx.gpa.alloc(Id, raw_init_rows.items.len);
    for (raw_init_rows.items, init_rows) |rid, *dst| {
        dst.* = try ctx.import_val(&env.pool, rid);
    }

    try scan.materialize_record_field_doms(ctx, pool, vars, &extra, init_rows);
    try unions.infer_static_unions(ctx, pool, vars, init_rows);
    try unions.infer_static_int_mods(ctx, pool, vars, init_rows);
    try scan.materialize_bounded_ints(ctx, pool, vars, init_rows);
    try seq_infer.infer_static_seq_caps(ctx, pool, vars, init_rows);
    if (!has_unresolved(pool, vars)) return .resolved;

    const known = known_static_bits(pool, vars);
    if (known >= 512) return error.Bail;
    if (obs_in) |oi| {
        assert(oi.obs.len == nvars);
        assert(oi.seq_lens.len == nvars);
        const cloned = try obs_mod.clone_obs_slice(ctx.gpa, oi.obs);
        for (cloned) |sh| try import_obs_tree(ctx, &env.pool, sh);
        try collect_static_except_literals(ctx, vars, cloned);
        try materialize_obs_domains(ctx, pool, vars, &extra, cloned, oi.seq_lens);
        return .resolved;
    }
    if (comptime is_wasm_or_freestanding) {
        if (allow_prerun) {
            try WasmPrerun.infer_from_prerun(
                ctx,
                env,
                pool,
                vars,
                &extra,
                raw_init_rows.items,
                known,
                check_deadlock,
            );
            return .resolved;
        }
    }
    return .needs_obs;
}

// =========================================================================
// Stage C (WASM-only): Bounded Pre-Run Observer with Headroom
// =========================================================================

const WasmPrerun = if (is_wasm_or_freestanding) struct {
    const max_prerun_states: usize = 256;
    const max_prerun_settle: usize = 128;
    const max_prerun_steps: u64 = 150_000;
    const prerun_probe_steps: u64 = 50_000;
    const prerun_probe_min_states: usize = 4;

    const PrerunState = struct {
        pool: *const DomPool,
        vars: []const VarLayoutInfo,
        obs: []*ObsShape,
        seq_lens: []u16,
        known_bits: u32,
    };

    fn observe_prerun_row(
        ctx: ExtCtx,
        env_pool: *value.ValuePool,
        ps: *PrerunState,
        row: []const Id,
    ) Err!bool {
        assert(row.len == ps.vars.len);
        assert(ps.obs.len == ps.vars.len);
        var grew = false;
        var extra_bits: u32 = 0;
        for (ps.vars, 0..) |v, vi| {
            const vid = try ctx.import_val(env_pool, row[vi]);
            if (v.dom == none) {
                if (try observe_val(ctx.gpa, ctx.pool, ps.obs[vi], vid)) grew = true;
                const lb = obs_mod.obs_min_bits(ps.obs[vi]) orelse return error.Bail;
                extra_bits +|= lb;
            } else if (var_needs_seq_cap(ps.pool, v)) {
                if (try obs_mod.observe_seq_len_into(
                    ctx.pool,
                    ps.pool,
                    v.dom,
                    vid,
                    &ps.seq_lens[vi],
                )) {
                    grew = true;
                }
                if (ps.seq_lens[vi] > 0) {
                    const full = ps.pool.min_dom_bits(v.dom, ps.seq_lens[vi]);
                    const base = ps.pool.min_dom_bits(v.dom, 0);
                    extra_bits +|= full -| base;
                }
            }
        }
        if (ps.known_bits +| extra_bits >= 512) return error.Bail;
        return grew;
    }

    fn state_fp(p: *value.ValuePool, row: []const Id) Err!u128 {
        assert(row.len > 0);
        var h = std.crypto.hash.Blake3.init(.{});
        for (row) |v| {
            const fp = p.value_fp(v) catch |err| return lower.map_eval_err(err);
            var buf: [16]u8 = undefined;
            std.mem.writeInt(u64, buf[0..8], fp.lo, .little);
            std.mem.writeInt(u64, buf[8..16], fp.hi, .little);
            h.update(&buf);
        }
        var out: [16]u8 = undefined;
        h.final(&out);
        assert(row.len <= 64);
        return std.mem.readInt(u128, &out, .little);
    }

    fn check_prerun_state(env: *eval.ModelEnv, row: []const Id) Err!bool {
        assert(row.len == env.var_count());
        for (env.constraints.items) |c| {
            const ok = env.eval_pred(c, row, null) catch |err| return lower.map_eval_err(err);
            if (!ok) return false;
        }
        for (env.invariants.items) |inv| {
            const ok = env.eval_pred(inv, row, null) catch |err| return lower.map_eval_err(err);
            if (!ok) return error.Bail;
        }
        assert(row.len > 0);
        return true;
    }

    fn try_enqueue_state(
        ctx: ExtCtx,
        env: *eval.ModelEnv,
        queue: *std.ArrayList(Id),
        seen: *std.AutoHashMapUnmanaged(u128, void),
        ps: *PrerunState,
        row: []const Id,
    ) Err!bool {
        assert(row.len == ps.vars.len);
        assert(seen.count() < max_prerun_states);
        const fp = try state_fp(&env.pool, row);
        const gop = try seen.getOrPut(ctx.gpa, fp);
        if (gop.found_existing) return false;
        _ = try observe_prerun_row(ctx, &env.pool, ps, row);
        try queue.appendSlice(ctx.gpa, row);
        return seen.count() >= max_prerun_states;
    }

    fn infer_from_prerun(
        ctx: ExtCtx,
        env: *eval.ModelEnv,
        pool: *DomPool,
        vars: []VarLayoutInfo,
        extra: *const ExtraBounds,
        init_rows: []const Id,
        known_bits: u32,
        check_deadlock: bool,
    ) Err!void {
        assert(vars.len == env.var_count());
        const nvars = vars.len;
        assert(init_rows.len > 0);
        assert(init_rows.len % nvars == 0);
        const saved_budget = env.step_budget;
        env.step_budget = max_prerun_steps;
        defer env.step_budget = saved_budget;
        const obs = try ctx.gpa.alloc(*ObsShape, nvars);
        for (0..nvars) |i| obs[i] = try new_obs(ctx.gpa);
        const seq_lens = try ctx.gpa.alloc(u16, nvars);
        @memset(seq_lens, 0);
        var ps: PrerunState = .{
            .pool = pool,
            .vars = vars,
            .obs = obs,
            .seq_lens = seq_lens,
            .known_bits = known_bits,
        };
        var queue: std.ArrayList(Id) = .empty;
        defer queue.deinit(ctx.gpa);
        var seen: std.AutoHashMapUnmanaged(u128, void) = .empty;
        defer seen.deinit(ctx.gpa);
        const n_init = init_rows.len / nvars;
        for (0..n_init) |ri| {
            const row = init_rows[ri * nvars ..][0..nvars];
            if (!try check_prerun_state(env, row)) continue;
            if (try try_enqueue_state(ctx, env, &queue, &seen, &ps, row)) break;
        }
        if (seen.count() == 0) return error.Bail;
        try run_prerun_bfs(ctx, env, &queue, &seen, &ps, nvars, check_deadlock);
        try collect_static_except_literals(ctx, vars, obs);
        try materialize_obs_domains(ctx, pool, vars, extra, obs, seq_lens);
    }

    fn run_prerun_bfs(
        ctx: ExtCtx,
        env: *eval.ModelEnv,
        queue: *std.ArrayList(Id),
        seen: *std.AutoHashMapUnmanaged(u128, void),
        ps: *PrerunState,
        nvars: usize,
        check_deadlock: bool,
    ) Err!void {
        assert(nvars > 0);
        assert(nvars <= 64);
        var head: usize = 0;
        var succs: std.ArrayList(Id) = .empty;
        defer succs.deinit(env.gpa);
        var acts: std.ArrayList(u32) = .empty;
        defer acts.deinit(env.gpa);
        var cur_copy: [64]Id = undefined;
        while (head * nvars < queue.items.len and seen.count() < max_prerun_states) : (head += 1) {
            const rem = env.step_budget;
            if (rem != null and (max_prerun_steps -| rem.?) >= prerun_probe_steps and
                seen.count() < prerun_probe_min_states) return error.Bail;
            @memcpy(cur_copy[0..nvars], queue.items[head * nvars ..][0..nvars]);
            succs.clearRetainingCapacity();
            acts.clearRetainingCapacity();
            env.eval_next(cur_copy[0..nvars], &succs, &acts) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    if (env.step_budget != null and env.step_budget.? == 0 and
                        seen.count() >= max_prerun_settle)
                    {
                        env.abort();
                        break;
                    }
                    return error.Bail;
                },
            };
            if (succs.items.len == 0 and check_deadlock) return error.Bail;
            try ingest_prerun_succs(ctx, env, queue, seen, ps, succs.items, nvars);
        }
        if (head * nvars >= queue.items.len and seen.count() < max_prerun_settle) return error.Bail;
        assert(seen.count() > 0);
    }

    fn ingest_prerun_succs(
        ctx: ExtCtx,
        env: *eval.ModelEnv,
        queue: *std.ArrayList(Id),
        seen: *std.AutoHashMapUnmanaged(u128, void),
        ps: *PrerunState,
        succs: []const Id,
        nvars: usize,
    ) Err!void {
        assert(nvars > 0);
        assert(nvars <= 64);
        const n_succ = succs.len / nvars;
        for (0..n_succ) |si| {
            const row = succs[si * nvars ..][0..nvars];
            const ok = check_prerun_state(env, row) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => {
                    if (env.step_budget != null and env.step_budget.? == 0 and
                        seen.count() >= max_prerun_settle)
                    {
                        env.abort();
                        return;
                    }
                    return error.Bail;
                },
            };
            if (!ok) continue;
            if (try try_enqueue_state(ctx, env, queue, seen, ps, row)) break;
        }
        assert(seen.count() <= max_prerun_states);
    }
} else struct {};

fn push_if_or_let(
    ctx: ExtCtx,
    work: *std.ArrayList(Term),
    cur: Term,
    n: lower_types.CoreExpr,
) error{OutOfMemory}!bool {
    assert(cur.node < ctx.node_count());
    assert(cur.env < ctx.cell_count());
    switch (n) {
        .if_expr => |ie| {
            try work.append(ctx.gpa, cur.with(ie.then_br));
            try work.append(ctx.gpa, cur.with(ie.else_br));
            return true;
        },
        .let_bind => |lb| {
            const le = ctx.emit_cell(cur.env, lb.sym, .thunk, lb.val, cur.env) catch |e| {
                try oom_only(e);
                return true;
            };
            try work.append(ctx.gpa, .{ .node = lb.body, .env = le });
            return true;
        },
        else => return false,
    }
}

/// Enriches unresolved function/scalar/record observed shapes with static constant literals
/// assigned in `Next` (e.g., terminal PlusCal `pc` labels, record EXCEPT fields, primed in_set).
pub fn collect_static_except_literals(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
) Err!void {
    assert(vars.len == obs.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    for (ctx.model.groups) |g| {
        if (g.kind == .action) try work.append(ctx.gpa, .{ .node = g.root, .env = 0 });
    }
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > lower.max_work) break;
        const t = ctx.expand(raw) catch |e| {
            try oom_only(e);
            continue;
        };
        const n = ctx.expr(t);
        if (try push_if_or_let(ctx, &work, t, n)) continue;
        switch (n) {
            .op => |o| {
                if (o.kind == .and_ or o.kind == .or_) {
                    for (o.args) |a| try work.append(ctx.gpa, t.with(a));
                } else if (o.kind == .eq or o.kind == .in_set) {
                    try record_primed_rhs_consts(ctx, vars, obs, t, o.args, o.kind == .in_set);
                }
            },
            .quant => |q| if (!q.is_forall) try work.append(ctx.gpa, t.with(q.body)),
            else => {},
        }
    }
    assert(vars.len <= 64);
}

fn oom_only(err: Err) error{OutOfMemory}!void {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Bail => {},
    };
}

fn observe_rhs_const_leaves(
    ctx: ExtCtx,
    shape: *ObsShape,
    root_rhs: Term,
    as_set_elems: bool,
) Err!void {
    assert(root_rhs.node < ctx.node_count());
    assert(shape.* != .empty);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root_rhs);
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > 64) break;
        const cur = ctx.expand(raw) catch |e| {
            try oom_only(e);
            continue;
        };
        if (try push_if_or_let(ctx, &work, cur, ctx.expr(cur))) continue;
        const cv = (ctx.eval_const(cur) catch |e| blk: {
            try oom_only(e);
            break :blk null;
        }) orelse continue;
        if (as_set_elems) {
            const es = ctx.enumerate_set(cv, 64) catch |e| {
                try oom_only(e);
                continue;
            };
            for (es) |el| {
                _ = observe_val(ctx.gpa, ctx.pool, shape, el) catch |e| try oom_only(e);
            }
        } else {
            _ = observe_val(ctx.gpa, ctx.pool, shape, cv) catch |e| try oom_only(e);
        }
    }
}

fn record_primed_rhs_consts(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
    t: Term,
    xs: []const ExprId,
    is_in_set: bool,
) Err!void {
    assert(vars.len == obs.len);
    if (xs.len != 2) return;
    const lhs = ctx.expand(t.with(xs[0])) catch |e| return oom_only(e);
    const ln = ctx.expr(lhs);
    if (ln != .state_var or !ln.state_var.primed) return;
    const vi = ln.state_var.idx;
    assert(vi < vars.len);
    if (vars[vi].dom != none) return;
    if (is_in_set) {
        if (obs[vi].* == .enumeration) {
            try observe_rhs_const_leaves(ctx, obs[vi], t.with(xs[1]), true);
        }
        return;
    }
    const rhs = ctx.expand(t.with(xs[1])) catch |e| return oom_only(e);
    const rn = ctx.expr(rhs);
    if (rn == .except_one and (obs[vi].* == .function or obs[vi].* == .record)) {
        var cur_t = rhs;
        var cur_n = rn;
        var hops: u32 = 0;
        while (cur_n == .except_one and hops < 32) : (hops += 1) {
            const st = cur_n.except_one;
            if (!st.is_field and obs[vi].* == .function and obs[vi].function.elem.* != .empty) {
                try observe_rhs_const_leaves(
                    ctx,
                    obs[vi].function.elem,
                    cur_t.with(st.val_expr),
                    false,
                );
            } else if (st.is_field and obs[vi].* == .record) {
                for (obs[vi].record) |rf| {
                    if (rf.name == st.key_or_field and rf.shape.* == .enumeration) {
                        try observe_rhs_const_leaves(
                            ctx,
                            rf.shape,
                            cur_t.with(st.val_expr),
                            false,
                        );
                        break;
                    }
                }
            }
            cur_t = ctx.expand(cur_t.with(st.base)) catch |e| return oom_only(e);
            cur_n = ctx.expr(cur_t);
        }
    } else if (obs[vi].* == .enumeration) {
        try observe_rhs_const_leaves(ctx, obs[vi], rhs, false);
    }
}

fn find_matching_universe(
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    elem: *const ObsShape,
) Err!?[]const Id {
    assert(vars.len <= 64);
    var best: ?[]const Id = null;
    for (vars) |v| {
        if (v.dom == none) continue;
        const node = pool.nodes.items[v.dom];
        const cand: []const Id = switch (node.kind) {
            .subset => |xs| xs,
            .enumeration => |xs| xs,
            else => continue,
        };
        if (cand.len == 0 or cand.len > 64) continue;
        if (try obs_fits_universe(ctx, elem, cand)) {
            if (best == null or cand.len < best.?.len) best = cand;
        }
    }
    assert(best == null or best.?.len <= 64);
    return best;
}

fn obs_fits_universe(ctx: ExtCtx, elem: *const ObsShape, univ: []const Id) Err!bool {
    assert(univ.len > 0);
    assert(univ.len <= 64);
    switch (elem.*) {
        .empty => return true,
        .enumeration => |xs| {
            for (xs.items) |v| {
                const found = ctx.find_val(univ, v) catch |e| return oom_or(bool, e, false);
                if (found == null) return false;
            }
            return true;
        },
        else => return false,
    }
}

pub fn materialize_obs_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    obs: []*ObsShape,
    seq_lens: []const u16,
) Err!void {
    assert(vars.len == obs.len);
    assert(vars.len == seq_lens.len);
    var obs_seq_flag: [64]bool = @splat(false);
    var obs_seq_len: [64]u16 = @splat(0);
    for (vars, 0..) |*v, vi| {
        if (v.dom == none) {
            v.dom = try obs_to_dom(ctx, pool, vars, extra, @intCast(vi), none, obs[vi]);
            v.speculative = true;
            if (seq_infer.obs_max_seq_len(obs[vi])) |ml| {
                obs_seq_flag[vi] = true;
                obs_seq_len[vi] = ml;
            }
        } else if (var_needs_seq_cap(pool, v.*)) {
            const cap: u16 = @min(@as(u16, 64), @max(seq_lens[vi] + seq_headroom, 4));
            v.seq_cap = cap;
            v.speculative = true;
            obs_seq_flag[vi] = true;
            obs_seq_len[vi] = seq_lens[vi];
        }
    }
    try seq_infer.tighten_obs_seq_headroom(pool, vars, &obs_seq_flag, &obs_seq_len);
    assert(!has_unresolved(pool, vars));
}

fn obs_to_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    rec_field: intern.StrId,
    root: *const ObsShape,
) Err!DomId {
    assert(vi < vars.len);
    const Slot = union(enum) { root, fcn: DomId, seq: DomId, rec: struct { id: DomId, i: usize } };
    const Work = struct { slot: Slot, field: intern.StrId, shape: *const ObsShape };
    var work: std.ArrayList(Work) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .slot = .root, .field = rec_field, .shape = root });
    var root_id: DomId = none;
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > 1024) return error.Bail;
        const nid = try obs_one_to_dom(ctx, pool, vars, extra, vi, task.field, task.shape, &work);
        switch (task.slot) {
            .root => root_id = nid,
            .fcn => |fid| pool.nodes.items[fid].kind.function.elem = nid,
            .seq => |sid| pool.nodes.items[sid].kind.sequence.elem = nid,
            .rec => |rc| pool.nodes.items[rc.id].kind.record[rc.i].dom = nid,
        }
    }
    assert(root_id != none);
    return root_id;
}

fn obs_int_to_dom(
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    field: intern.StrId,
    obs_lo: i32,
    obs_hi: i32,
) Err!DomId {
    assert(vi < vars.len);
    assert(obs_lo <= obs_hi);
    var lo: i64 = @as(i64, obs_lo) - int_headroom;
    var hi: i64 = @as(i64, obs_hi) + int_headroom;
    if (field != none) {
        if (extra.lookup_field(vi, field)) |fb| {
            const pad: i64 = if (fb.exact) 0 else 4;
            if (fb.lo > std.math.minInt(i32)) lo = @max(lo, @as(i64, fb.lo) - pad);
            if (fb.hi < std.math.maxInt(i32)) hi = @min(hi, @as(i64, fb.hi) + pad);
        }
    } else {
        if (vars[vi].int_lo == 0) {
            lo = @max(lo, 0);
        } else if (vars[vi].int_lo > std.math.minInt(i32)) {
            lo = @max(lo, @as(i64, vars[vi].int_lo) - 4);
        }
        if (vars[vi].int_hi < std.math.maxInt(i32)) hi = @min(hi, @as(i64, vars[vi].int_hi) + 4);
    }
    if (lo > obs_lo) lo = obs_lo;
    if (hi < obs_hi) hi = obs_hi;
    const lo32 = std.math.cast(i32, lo) orelse return error.Bail;
    const hi32 = std.math.cast(i32, hi) orelse return error.Bail;
    return pool.add(.{ .integer = .{ .lo = lo32, .hi = hi32 } });
}

fn obs_enum_to_dom(ctx: ExtCtx, pool: *DomPool, items: []const Id) Err!DomId {
    assert(pool.nodes.items.len < lower.max_work);
    if (items.len == 0) return error.Bail;
    const p = ctx.pool;
    var n_ints: u32 = 0;
    var max_i: i64 = std.math.minInt(i64);
    for (items) |v| {
        if (p.tag(v) == .int_v) {
            n_ints += 1;
            max_i = @max(max_i, p.int_of(v));
        }
    }
    if (n_ints < 2 or n_ints == items.len or items.len >= 64) {
        assert(items.len > 0);
        return pool.add(.{ .enumeration = items });
    }
    var out: std.ArrayList(Id) = .empty;
    try out.appendSlice(ctx.gpa, items);
    var v: i64 = max_i + 1;
    const limit = max_i + int_headroom;
    while (v <= limit and out.items.len < 64) : (v += 1) {
        const vid = p.mk_int(v) catch |err| return lower.map_eval_err(err);
        if ((try ctx.find_val(out.items, vid)) == null) try out.append(ctx.gpa, vid);
    }
    assert(out.items.len >= items.len);
    return pool.add(.{ .enumeration = out.items });
}

fn obs_one_to_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    field: intern.StrId,
    shape: *const ObsShape,
    work: anytype,
) Err!DomId {
    assert(vi < vars.len);
    assert(vi < extra.seq_elem.len);
    switch (shape.*) {
        .empty => return error.Bail,
        .boolean => return pool.add(.boolean),
        .integer => |r| return obs_int_to_dom(pool, vars, extra, vi, field, r.lo, r.hi),
        .enumeration => |xs| return obs_enum_to_dom(ctx, pool, xs.items),
        .subset => |xs| {
            if (xs.items.len == 0) return error.Bail;
            return pool.add(.{ .subset = xs.items });
        },
        .record => |fields| {
            const rf = try ctx.gpa.alloc(RecFieldDom, fields.len);
            const rid = try pool.add(.{ .record = rf });
            for (fields, rf, 0..) |src, *dst, i| {
                dst.* = .{ .name = src.name, .dom = none };
                try work.append(ctx.gpa, .{
                    .slot = .{ .rec = .{ .id = rid, .i = i } },
                    .field = src.name,
                    .shape = src.shape,
                });
            }
            return rid;
        },
        .function => |f| {
            const fid = try pool.add(.{ .function = .{ .keys = f.keys, .elem = none } });
            try work.append(ctx.gpa, .{ .slot = .{ .fcn = fid }, .field = none, .shape = f.elem });
            return fid;
        },
        .sequence => |s| {
            const raw_cap: u16 = if (vars[vi].seq_cap > 0)
                @max(s.max_len, vars[vi].seq_cap)
            else
                @max(s.max_len + seq_headroom, seq_min_cap);
            const cap: u16 = @min(@as(u16, 64), raw_cap);
            if (try find_matching_universe(ctx, pool, vars, s.elem)) |univ| {
                const sid = try pool.add(.{ .sequence = .{ .elem = none, .capacity = cap } });
                const eid = try pool.add(.{ .enumeration = univ });
                pool.nodes.items[sid].kind.sequence.elem = eid;
                return sid;
            }
            if (s.elem.* == .empty) {
                return materialize_empty_seq(ctx, pool, extra.seq_elem[vi], cap);
            }
            const sid = try pool.add(.{ .sequence = .{ .elem = none, .capacity = cap } });
            try work.append(ctx.gpa, .{ .slot = .{ .seq = sid }, .field = none, .shape = s.elem });
            return sid;
        },
    }
}

fn materialize_empty_seq(ctx: ExtCtx, pool: *DomPool, hint_val: Id, cap: u16) Err!DomId {
    assert(cap > 0);
    assert(cap <= 64);
    if (hint_val == none) return error.Bail;
    const p = ctx.pool;
    const elem_dom: DomId = switch (p.tag(hint_val)) {
        .inf_nat => try pool.add(.{ .integer = .{ .lo = 0, .hi = @intCast(int_headroom) } }),
        .inf_int => try pool.add(.{ .integer = .{
            .lo = -@as(i32, @intCast(int_headroom)),
            .hi = @intCast(int_headroom),
        } }),
        else => try pool.build_from_val(ctx, hint_val),
    };
    const sid = try pool.add(.{ .sequence = .{ .elem = elem_dom, .capacity = cap } });
    assert(sid < pool.nodes.items.len);
    return sid;
}
