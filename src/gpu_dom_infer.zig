//! Extended finite-domain inference for `gpu_lower.zig`.
//!
//! Runs only when static `v \in CONST_SET` / `v \subseteq CONST_SET` scanning leaves one or
//! more state variables unresolved. Combines three general, spec-agnostic stages:
//! 1. Elementwise constraint and bound scanning (`\A k \in D : v[k] \in S`, `v[k] <= C`,
//!    `v.f <= C`, `Nat` lower bounds), including an unconfigured root `TypeOK` whose
//!    bounds are always marked speculative (never trusted without a configured invariant).
//! 2. Static Init + Next set-union and literal collection (handles union-arm tuples such as
//!    `{<<>>} \cup (N \times R)` and filtered compound bitsets such as DAG edges).
//! 3. Bounded interpreter pre-run observation with headroom (exiting early without compiling on
//!    tiny specs or early violations, and marking speculative variables so runtime bounds checks
//!    bail cleanly on any overflow).

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const lower = @import("gpu_lower.zig");
const obs_mod = @import("gpu_dom_infer_obs.zig");
const scan = @import("gpu_dom_infer_scan.zig");
const unions = @import("gpu_dom_infer_union.zig");
const value = @import("value.zig");

const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const RecFieldDom = lower.RecFieldDom;
const VarLayoutInfo = lower.VarLayoutInfo;
const ObsShape = obs_mod.ObsShape;
const new_obs = obs_mod.new_obs;
const observe_val = obs_mod.observe_val;
const has_unresolved = scan.has_unresolved;
const var_needs_seq_cap = scan.var_needs_seq_cap;
const known_static_bits = scan.known_static_bits;
const oom_or = scan.oom_or;

pub const ExtraBounds = scan.ExtraBounds;
pub const scan_extra_constraints = scan.scan_extra_constraints;

const is_wasm_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;
const max_prerun_states: usize = 256;
const max_prerun_settle: usize = 128;
const max_prerun_steps: u64 = if (is_wasm_freestanding) 150_000 else 2_000_000;
const prerun_probe_steps: u64 = if (is_wasm_freestanding) 50_000 else 1_000_000;
const prerun_probe_min_states: usize = 4;
const int_headroom: i64 = 16;
const seq_headroom: u16 = 6;
const seq_min_cap: u16 = 12;

pub fn infer_missing_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    check_deadlock: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    assert(vars.len > 0);
    assert(vars.len <= 64);
    if (!has_unresolved(pool, vars)) return;

    var extra: ExtraBounds = .{};
    try scan_extra_constraints(ctx, pool, vars, &extra);
    if (!has_unresolved(pool, vars)) return;

    if (known_static_bits(pool, vars) >= 512) return error.Bail;

    var init_rows: std.ArrayList(Id) = .empty;
    defer init_rows.deinit(ctx.env.gpa);
    ctx.env.eval_init(&init_rows) catch |err| return lower.map_eval_err(err);
    const nvars = vars.len;
    if (init_rows.items.len == 0 or init_rows.items.len % nvars != 0) return error.Bail;

    try unions.infer_static_unions(ctx, pool, vars, init_rows.items);
    try scan.materialize_bounded_ints(ctx, pool, vars, init_rows.items);
    if (!has_unresolved(pool, vars)) return;

    const known = known_static_bits(pool, vars);
    if (known >= 512) return error.Bail;
    try infer_from_prerun(ctx, pool, vars, &extra, init_rows.items, known, check_deadlock);
}

// =========================================================================
// Stage C: Bounded Pre-Run Observer with Headroom & Safety Early-Exit
// =========================================================================

const PrerunState = struct {
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
    seq_lens: []u16,
    known_bits: u32,
};

fn observe_prerun_row(ctx: ExtCtx, ps: *PrerunState, row: []const Id) Err!bool {
    assert(row.len == ps.vars.len);
    assert(ps.obs.len == ps.vars.len);
    var grew = false;
    var extra_bits: u32 = 0;
    for (ps.vars, 0..) |v, vi| {
        if (v.dom == none) {
            if (try observe_val(ctx, ps.obs[vi], row[vi])) grew = true;
            const lb = obs_mod.obs_min_bits(ps.obs[vi]) orelse return error.Bail;
            extra_bits +|= lb;
        } else if (var_needs_seq_cap(ps.pool, v)) {
            if (try obs_mod.observe_seq_len_into(ctx, ps.pool, v.dom, row[vi], &ps.seq_lens[vi])) {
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

fn infer_from_prerun(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    init_rows: []const Id,
    known_bits: u32,
    check_deadlock: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    const env = ctx.env;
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
        const fp = try state_fp(&env.pool, row);
        const gop = try seen.getOrPut(ctx.gpa, fp);
        if (!gop.found_existing) {
            _ = try observe_prerun_row(ctx, &ps, row);
            try queue.appendSlice(ctx.gpa, row);
            if (seen.count() >= max_prerun_states) break;
        }
    }
    if (seen.count() == 0) return error.Bail;

    try run_prerun_bfs(ctx, &queue, &seen, &ps, nvars, check_deadlock);
    try collect_static_except_literals(ctx, vars, obs);
    try materialize_obs_domains(ctx, pool, vars, extra, obs, seq_lens);
}

fn prerun_probe_failed(env: *const eval.ModelEnv, seen_count: usize) bool {
    assert(max_prerun_steps >= prerun_probe_steps);
    const rem = env.step_budget orelse return false;
    const spent = max_prerun_steps -| rem;
    assert(spent <= max_prerun_steps);
    return spent >= prerun_probe_steps and seen_count < prerun_probe_min_states;
}

fn run_prerun_bfs(
    ctx: ExtCtx,
    queue: *std.ArrayList(Id),
    seen: *std.AutoHashMapUnmanaged(u128, void),
    ps: *PrerunState,
    nvars: usize,
    check_deadlock: bool,
) Err!void {
    assert(nvars > 0);
    assert(nvars <= 64);
    const env = ctx.env;
    var head: usize = 0;
    var succs: std.ArrayList(Id) = .empty;
    defer succs.deinit(env.gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(env.gpa);
    var cur_copy: [64]Id = undefined;

    while (head * nvars < queue.items.len and seen.count() < max_prerun_states) : (head += 1) {
        if (prerun_probe_failed(env, seen.count())) return error.Bail;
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
        try ingest_prerun_succs(ctx, queue, seen, ps, succs.items, nvars);
    }
    // If BFS finished the entire state space within the pre-run cap, decline compiling tiny specs.
    if (head * nvars >= queue.items.len and seen.count() < max_prerun_settle) return error.Bail;
    assert(seen.count() > 0);
}

fn ingest_prerun_succs(
    ctx: ExtCtx,
    queue: *std.ArrayList(Id),
    seen: *std.AutoHashMapUnmanaged(u128, void),
    ps: *PrerunState,
    succs: []const Id,
    nvars: usize,
) Err!void {
    assert(nvars > 0);
    assert(nvars <= 64);
    const env = ctx.env;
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
        const fp = try state_fp(&env.pool, row);
        const gop = try seen.getOrPut(ctx.gpa, fp);
        if (!gop.found_existing) {
            _ = try observe_prerun_row(ctx, ps, row);
            try queue.appendSlice(ctx.gpa, row);
            if (seen.count() >= max_prerun_states) break;
        }
    }
    assert(seen.count() <= max_prerun_states);
}

/// Enriches unresolved function/scalar observed shapes with static constant literals assigned
/// via `[v EXCEPT ![...] = CONST]` in `Next` (e.g., terminal PlusCal `pc` labels like `"Done"`).
fn collect_static_except_literals(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
) Err!void {
    assert(vars.len == obs.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    for (ctx.env.actions.items) |act| {
        try work.append(ctx.gpa, .{ .node = act.node, .env = act.env });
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
        switch (n) {
            .op => |o| {
                if (o.kind == .and_op or o.kind == .conj_list or o.kind == .or_op or
                    o.kind == .disj_list)
                {
                    for (ctx.args(o.args)) |a| try work.append(ctx.gpa, t.with(a));
                } else if (o.kind == .eq) {
                    try record_except_rhs_consts(ctx, vars, obs, t, ctx.args(o.args));
                }
            },
            .if_expr => |ie| {
                try work.append(ctx.gpa, t.with(ie.then_br));
                try work.append(ctx.gpa, t.with(ie.else_br));
            },
            .case_expr => |ce| {
                const arms = ast.AstStore.get_slice(ast.CaseArm, &ctx.store.case_arms, ce.arms);
                for (arms) |arm| try work.append(ctx.gpa, t.with(arm.body));
                if (ce.other != none) try work.append(ctx.gpa, t.with(ce.other));
            },
            .let_in => |li| {
                const le = ctx.let_scope(t.env, li) catch |err| {
                    try oom_only(err);
                    continue;
                };
                try work.append(ctx.gpa, .{ .node = li.body, .env = le });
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

fn record_except_rhs_consts(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    obs: []*ObsShape,
    t: Term,
    xs: []const ast.NodeId,
) Err!void {
    assert(vars.len == obs.len);
    if (xs.len != 2) return;
    const lhs = ctx.expand(t.with(xs[0])) catch |e| return oom_only(e);
    const ln = ctx.expr(lhs);
    if (ln != .op or ln.op.kind != .prime) return;
    const px = ctx.args(ln.op.args);
    if (px.len != 1) return;
    const vn = ctx.expand(lhs.with(px[0])) catch |e| return oom_only(e);
    const vi = ctx.variable_of(vn) orelse return;
    if (vars[vi].dom != none) return;
    const rhs = ctx.expand(t.with(xs[1])) catch |e| return oom_only(e);
    const rn = ctx.expr(rhs);
    if (rn == .except and obs[vi].* == .function) {
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &ctx.store.except_updates,
            rn.except.updates,
        );
        for (upds) |u| {
            const pe = ast.AstStore.get_slice(ast.ExceptPathElem, &ctx.store.except_paths, u.path);
            if (pe.len != 1 or pe[0].is_field) continue;
            const maybe = ctx.eval_const(rhs.with(u.value)) catch |e| {
                try oom_only(e);
                continue;
            };
            const cv = maybe orelse continue;
            if (observe_val(ctx, obs[vi].function.elem, cv)) |_| {} else |e| try oom_only(e);
        }
    } else if (obs[vi].* == .enumeration) {
        const cv = (ctx.eval_const(rhs) catch |e| return oom_only(e)) orelse return;
        _ = observe_val(ctx, obs[vi], cv) catch |e| return oom_only(e);
    }
    assert(vi < vars.len);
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

fn materialize_obs_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    extra: *const ExtraBounds,
    obs: []*ObsShape,
    seq_lens: []const u16,
) Err!void {
    assert(vars.len == obs.len);
    assert(vars.len == seq_lens.len);
    for (vars, 0..) |*v, vi| {
        if (v.dom == none) {
            v.dom = try obs_to_dom(ctx, pool, vars, extra, @intCast(vi), none, obs[vi]);
            v.speculative = true;
        } else if (var_needs_seq_cap(pool, v.*)) {
            const cap: u16 = @min(@as(u16, 64), @max(seq_lens[vi] + seq_headroom, 4));
            v.seq_cap = cap;
            v.speculative = true;
        }
    }
    assert(!has_unresolved(pool, vars));
}

fn obs_to_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    extra: *const ExtraBounds,
    vi: u32,
    rec_field: ast.StrId,
    root: *const ObsShape,
) Err!DomId {
    assert(vi < vars.len);
    const Slot = union(enum) { root, fcn: DomId, seq: DomId, rec: struct { id: DomId, i: usize } };
    const Work = struct { slot: Slot, field: ast.StrId, shape: *const ObsShape };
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
    field: ast.StrId,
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
    const p = &ctx.env.pool;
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
    field: ast.StrId,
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
    const p = &ctx.env.pool;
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

test "gpu_dom_infer: early abort on non-scalar seq elem and static Cardinality bound" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    // Sequence of records cannot pack into scalar GPU sequence -> immediate state-0 abort.
    const rec_seq_tla =
        \\---- MODULE RecSeqAbort ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\Init == q = <<[a |-> 0, b |-> 1]>>
        \\Next == q' = Append(q, [a |-> Len(q), b |-> 1])
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, rec_seq_tla, "INIT Init\nNEXT Next\n");
    defer env1.deinit(gpa);
    var d1: gpu_ir.LowerDiag = .{};
    try testing.expectError(
        error.GpuUnsupported,
        lower.try_lower_extended(gpa, &env1.env, .{}, &d1),
    );
    try testing.expect(d1.reason.len > 0);

    // Variable bounded statically by `rdv = Cardinality({p \in 1..4 : ...})` skips prerun!
    const card_tla =
        \\---- MODULE CardBound ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES pc, rdv
        \\Init == pc = [p \in 1..4 |-> 0] /\ rdv = 0
        \\Next == \E p \in 1..4 :
        \\  \/ (pc[p] = 0 /\ pc' = [pc EXCEPT ![p] = 1] /\ rdv' = rdv + 1)
        \\  \/ (pc[p] = 1 /\ pc' = [pc EXCEPT ![p] = 0] /\ rdv' = rdv - 1)
        \\TypeOK == pc \in [1..4 -> 0..1] /\ rdv \in Int
        \\CardInv == rdv = Cardinality({p \in 1..4 : pc[p] = 1})
        \\====
    ;
    const card_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK CardInv\n";
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, card_tla, card_cfg);
    defer env2.deinit(gpa);
    var d2: gpu_ir.LowerDiag = .{};
    var prog2 = try lower.try_lower_extended(gpa, &env2.env, .{}, &d2);
    defer prog2.deinit(gpa);
    try testing.expect(prog2.init_states.len == 1);
    try testing.expect(prog2.action_count() > 0);
    // CardInv bound is speculative (`trusted_domains == false`) so bugs bail cleanly.
    try testing.expect(!prog2.trusted_domains);
}

test "gpu_dom_infer: mixed Int union sentinel observation and bounded UNION Seq domain" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    // `UNION { [1..k -> 0..2] : k \in 0..3 }` lowers directly to bounded sequence domain!
    const useq_tla =
        \\---- MODULE BoundedSeqUnion ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE s
        \\Init == s = <<>>
        \\Next ==
        \\  \/ (Len(s) < 3 /\ s' = Append(s, Len(s)))
        \\  \/ (Len(s) > 0 /\ s' = Tail(s))
        \\TypeOK == s \in UNION { [1..k -> 0..2] : k \in 0..3 }
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, useq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env1.deinit(gpa);
    var d1: gpu_ir.LowerDiag = .{};
    var prog1 = try lower.try_lower_extended(gpa, &env1.env, .{}, &d1);
    defer prog1.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog1.sequences.len);
    try testing.expectEqual(@as(u16, 3), prog1.sequences[0].capacity);
    try testing.expect(prog1.trusted_domains);

    // Mixed `Int \cup {NULL}` (untyped model value) promotes in either order with int headroom.
    const mix_tla =
        \\---- MODULE MixedIntSentinel ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLES x, y, c
        \\Init == x = NULL /\ y = 0 /\ c = 0
        \\Next ==
        \\  \/ (c < 200 /\ x' = c /\ y' = NULL /\ c' = c + 1)
        \\  \/ (c < 200 /\ x' = NULL /\ y' = c /\ c' = c + 1)
        \\TypeOK == c \in 0..200
        \\====
    ;
    const mix_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, mix_tla, mix_cfg);
    defer env2.deinit(gpa);
    var d2: gpu_ir.LowerDiag = .{};
    var prog2 = try lower.try_lower_extended(gpa, &env2.env, .{}, &d2);
    defer prog2.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), prog2.vars.len);
    try testing.expect(!prog2.trusted_domains);
}

test "gpu_dom_infer: infer_static_unions sets speculative=true, seq cap clamps <=64, tuple obs" {
    const testing = std.testing;
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;

    // P1 #4: infer_static_unions must mark inferred subset domains speculative (`!trusted`).
    const union_tla =
        \\---- MODULE StaticUnionSpeculative ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s = {1}
        \\Next == s' = s \cup {2}
        \\====
    ;
    var env_u: gpu_ir.LoadedEnv = undefined;
    try env_u.load_buffers(gpa, io, union_tla, "INIT Init\nNEXT Next\n");
    defer env_u.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog_u = try lower.try_lower_extended(gpa, &env_u.env, .{}, &diag);
    defer prog_u.deinit(gpa);
    try testing.expect(!prog_u.trusted_domains);
    const res_u = try gpu_sim.run_sim(gpa, &prog_u, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_u.violation);
    try testing.expectEqual(@as(u64, 2), res_u.distinct);

    // P1 #3: observed sequence of length 60 (`60 + seq_headroom = 66`) clamps cap to <= 64.
    const long_seq_tla =
        \\---- MODULE LongSeqClamp ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<>> /\ c = 0
        \\Next ==
        \\  \/ (Len(q) < 60 /\ q' = Append(q, 0) /\ UNCHANGED c)
        \\  \/ (Len(q) = 60 /\ c < 200 /\ UNCHANGED q /\ c' = c + 1)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_s: gpu_ir.LoadedEnv = undefined;
    try env_s.load_buffers(gpa, io, long_seq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_s.deinit(gpa);
    var prog_s = try lower.try_lower_extended(gpa, &env_s.env, .{}, &diag);
    defer prog_s.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_s.sequences.len);
    try testing.expect(prog_s.sequences[0].capacity <= 64);
    try testing.expect(prog_s.sequences[0].capacity >= 60);

    // P2 #2: sequence of tuples preserves initial-state tuple `<<1, 2>>` when observing `<<3, 4>>`.
    const tup_seq_tla =
        \\---- MODULE TupleSeqPreserve ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, c
        \\Init == q = <<<<1, 2>>>> /\ c = 0
        \\Next ==
        \\  \/ (c < 200 /\ c' = c + 1 /\ q' = IF c = 0 THEN <<<<3, 4>>>> ELSE q)
        \\  \/ (c = 200 /\ UNCHANGED <<q, c>>)
        \\TypeOK == c \in 0..200
        \\====
    ;
    var env_t: gpu_ir.LoadedEnv = undefined;
    try env_t.load_buffers(gpa, io, tup_seq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_t.deinit(gpa);
    var prog_t = try lower.try_lower_extended(gpa, &env_t.env, .{}, &diag);
    defer prog_t.deinit(gpa);
    const res_t = try gpu_sim.run_sim(gpa, &prog_t, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_t.violation);
    try testing.expectEqual(@as(u64, 201), res_t.distinct);
}
