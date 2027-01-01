//! Structurally verified reachability pruning for digraph-subset host regions.
//!
//! When a pure host region calls an operator `F(<<vs, es>>, seed)` whose body accesses the
//! digraph `(vs, es)` exclusively through reachability-preserving subgraph projections (such as
//! `SubDag`/`Descendants`, optional constant equality guard on `vs`, and `CHOOSE` over a
//! projected sub-DAG's vertex set), unreachable vertices and outgoing edges cannot affect the
//! result. Pruning `(vs, es)` via bitmask BFS before memo hashing collapses irrelevant upper-
//! round/unreachable state variations into cache hits with bit-exact TLC semantics.

const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const NodeId = u32;
const DefId = u32;
const StrId = intern.StrId;
const Id = value.ValueId;
const invalid = intern.invalid_id;
const WordVal = gpu_ir.WordVal;
const WordKind = gpu_ir.WordKind;
const HostRegion = gpu_ir.HostRegion;

const max_unwrap_hops: u32 = 8;
const max_mentions_steps: u32 = 2048;
const max_let_locals: usize = 32;

inline fn slice_nodes(env: *const eval.ModelEnv, r: anytype) []const NodeId {
    assert(r.start <= env.store.node_ids.items.len);
    assert(r.start + r.len <= env.store.node_ids.items.len);
    return env.store.node_ids.items[r.start..][0..r.len];
}

inline fn slice_defs(env: *const eval.ModelEnv, r: anytype) []const DefId {
    assert(r.start <= env.store.def_ids.items.len);
    assert(r.start + r.len <= env.store.def_ids.items.len);
    return env.store.def_ids.items[r.start..][0..r.len];
}

inline fn slice_strs(env: *const eval.ModelEnv, r: anytype) []const StrId {
    assert(r.start <= env.store.str_ids.items.len);
    assert(r.start + r.len <= env.store.str_ids.items.len);
    return env.store.str_ids.items[r.start..][0..r.len];
}

fn eval_const_soft(env: *eval.ModelEnv, node: NodeId, env_id: u32) Allocator.Error!?Id {
    assert(node != invalid);
    assert(env_id < env.cells.items.len);
    const lvl = env.node_level_in_env(node, env_id) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (lvl != 0) return null;
    return env.eval_value(.{ .name = invalid, .node = node, .env = env_id }, null, null) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
}

pub const AdjEdge = struct {
    edge_bit: u16,
    dst_v: u8,
};

pub const SubdagPruner = struct {
    v_off: u16,
    v_bits: u8,
    e_off: u16,
    e_bits: u16,
    seed_mask: u64,
    has_guard_eq: bool,
    guard_eq_mask: u64,
    adj_offsets: [65]u16 = @splat(0),
    adj_edges: []AdjEdge = &.{},

    pub fn deinit(self: *SubdagPruner, gpa: Allocator) void {
        assert(self.v_bits <= 64);
        assert(self.e_bits <= 512);
        if (self.adj_edges.len > 0) gpa.free(self.adj_edges);
        self.* = undefined;
    }

    fn expand_vertex(
        self: *const SubdagPruner,
        comptime wide: bool,
        kind: WordKind,
        word: WordVal,
        e_mask: u64,
        v_mask: u64,
        u: usize,
        pruned_e: *u64,
        keep_e: *[8]u64,
        desc: *u64,
        visited: *u64,
        next_f: *u64,
    ) void {
        assert(u < 64);
        assert(self.adj_offsets[u + 1] <= self.adj_edges.len);
        const edges = self.adj_edges[self.adj_offsets[u]..self.adj_offsets[u + 1]];
        for (edges) |ae| {
            if (wide) {
                const eb: u32 = ae.edge_bit;
                if (!gpu_ir.word_test_bit(kind, word, self.e_off + eb)) continue;
                keep_e[eb / 64] |= @as(u64, 1) << @truncate(eb);
            } else {
                const ebit = @as(u64, 1) << @intCast(ae.edge_bit);
                if ((e_mask & ebit) == 0) continue;
                pruned_e.* |= ebit;
            }
            const dbit = @as(u64, 1) << @intCast(ae.dst_v);
            if ((v_mask & dbit) == 0) continue;
            desc.* |= dbit;
            if ((visited.* & dbit) == 0) {
                visited.* |= dbit;
                next_f.* |= dbit;
            }
        }
    }

    fn prune_impl(
        self: *const SubdagPruner,
        comptime wide: bool,
        kind: WordKind,
        word: *WordVal,
    ) void {
        assert(self.v_bits > 0);
        assert(self.v_bits <= 64);
        const v_mask = gpu_ir.word_get_field(kind, word.*, self.v_off, self.v_bits);
        const e_mask: u64 = if (wide)
            0
        else
            gpu_ir.word_get_field(kind, word.*, self.e_off, self.e_bits);
        var pruned_e: u64 = 0;
        var keep_e: [8]u64 = @splat(0);
        var desc: u64 = 0;
        var visited: u64 = self.seed_mask;
        var frontier: u64 = self.seed_mask;
        while (frontier != 0) {
            var next_f: u64 = 0;
            var cur = frontier;
            while (cur != 0) {
                const u: usize = @intCast(@ctz(cur));
                cur &= cur - 1;
                self.expand_vertex(
                    wide,
                    kind,
                    word.*,
                    e_mask,
                    v_mask,
                    u,
                    &pruned_e,
                    &keep_e,
                    &desc,
                    &visited,
                    &next_f,
                );
            }
            frontier = next_f;
        }
        const v_pruned = v_mask & (desc | self.seed_mask);
        if (self.has_guard_eq and
            ((v_mask == self.guard_eq_mask) != (v_pruned == self.guard_eq_mask))) return;
        word.* = gpu_ir.word_set_field(kind, word.*, self.v_off, self.v_bits, v_pruned);
        if (!wide) {
            word.* = gpu_ir.word_set_field(kind, word.*, self.e_off, self.e_bits, pruned_e);
            return;
        }
        var eb: u32 = 0;
        while (eb < self.e_bits) : (eb += 1) {
            if (((keep_e[eb / 64] >> @truncate(eb)) & 1) == 0) {
                word.* = gpu_ir.word_clear_bit(kind, word.*, self.e_off + eb);
            }
        }
    }

    /// Prunes `(vs, es)` in `word` to vertices and edges reachable from `seed_mask`.
    /// Leaves `word` untouched if a base-case equality guard changes truth value.
    pub fn prune(self: *const SubdagPruner, kind: WordKind, word: *WordVal) void {
        assert(self.v_bits > 0);
        assert(self.e_bits <= 512);
        if (self.e_bits <= 64) {
            self.prune_impl(false, kind, word);
        } else {
            self.prune_impl(true, kind, word);
        }
    }
};

pub fn build_region_pruners(
    gpa: Allocator,
    env: *eval.ModelEnv,
    prog: *const gpu_ir.GpuProgram,
) Allocator.Error![]?SubdagPruner {
    assert(prog.host_regions.len > 0);
    assert(env.var_count() == prog.host_var_doms.len);
    const out = try gpa.alloc(?SubdagPruner, prog.host_regions.len);
    @memset(out, null);
    errdefer free_region_pruners(gpa, out);

    for (prog.host_regions, out) |reg, *dst| {
        if (reg.reads_primed or reg.read_vars_mask == 0) continue;
        env.cells.shrinkRetainingCapacity(env.cells_frozen);
        env.reset_scratch();
        dst.* = try analyze_region(gpa, env, prog, reg);
    }
    env.cells.shrinkRetainingCapacity(env.cells_frozen);
    env.reset_scratch();
    return out;
}

pub fn free_region_pruners(gpa: Allocator, pruners: []?SubdagPruner) void {
    assert(pruners.len <= 65536);
    for (pruners) |*p| {
        if (p.*) |*sp| sp.deinit(gpa);
    }
    if (pruners.len > 0) gpa.free(pruners);
    assert(pruners.len == 0 or pruners.len <= 65536);
}

const NodeRef = struct { node: NodeId, env: u32 };
const VarPair = struct { v_vi: u32, e_vi: u32 };
const GuardInfo = struct { has_guard: bool, mask: u64, body: NodeId };

fn analyze_region(
    gpa: Allocator,
    env: *eval.ModelEnv,
    prog: *const gpu_ir.GpuProgram,
    reg: HostRegion,
) Allocator.Error!?SubdagPruner {
    assert(reg.node != invalid);
    assert(reg.base_env < env.cells.items.len);
    var bind_env = reg.base_env;
    for (reg.bindings) |b| {
        const cid: u32 = @intCast(env.cells.items.len);
        try env.cells.append(env.gpa, .{
            .kind = .val,
            .name = b.name,
            .next = bind_env,
            .scope = env.cells.items[bind_env].scope,
            .a = b.val,
            .b = 0,
        });
        bind_env = cid;
    }
    const expr = env.store.nodes.items[reg.node];
    if (expr != .apply) return null;
    const args = slice_nodes(env, expr.apply.args);
    if (args.len != 2) return null;
    const pair = (try match_var_pair(env, args[0], bind_env)) orelse return null;
    if (pair.v_vi >= prog.host_var_doms.len or pair.e_vi >= prog.host_var_doms.len) return null;
    const v_vd = prog.host_var_doms[pair.v_vi];
    const e_vd = prog.host_var_doms[pair.e_vi];
    const v_dom = prog.host_doms[v_vd.dom];
    const e_dom = prog.host_doms[e_vd.dom];
    if (v_dom.kind != .subset or e_dom.kind != .subset) return null;
    const v_xs = v_dom.kind.subset;
    const e_xs = e_dom.kind.subset;
    if (v_xs.len == 0 or v_xs.len > 64 or e_xs.len == 0 or e_xs.len > 512) return null;

    const op = expr.apply;
    const callee = (try resolve_pure_def(env, op.op_name, op.module_alias, bind_env, args)) orelse
        return null;
    if (callee.params_len != 2) return null;
    const seed_val = (try eval_const_soft(env, args[1], bind_env)) orelse return null;

    const seed_mask = (try eval_seed_mask(env, v_xs, callee, seed_val)) orelse return null;
    const guard = (try verify_callee_body(env, v_xs, callee)) orelse return null;
    return try build_pruner(gpa, &env.pool, v_vd, e_vd, v_xs, e_xs, seed_mask, guard);
}

const ResolvedDef = struct {
    def_id: DefId,
    def_env: u32,
    body: NodeId,
    params_len: usize,
};

fn resolve_pure_def(
    env: *eval.ModelEnv,
    name: StrId,
    alias: StrId,
    env_id: u32,
    args: []const NodeId,
) Allocator.Error!?ResolvedDef {
    assert(name != invalid);
    assert(env_id < env.cells.items.len);
    const res = env.resolve_ref(name, alias, env_id, args) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (res.kind != .sym or res.sym.kind != .def or res.skip != 0) return null;
    const d: DefId = res.sym.id;
    if (env.def_over.contains(d)) return null;
    const def = env.def_of(d);
    if (def.body == invalid) return null;
    const def_env = env.scopes.items[res.scope].root;
    const mod = env.scopes.items[res.scope].module;
    const params = env.def_params(d);
    const li = env.eval_level(def.body, def_env, mod, params) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (li.level != 0 or li.impure) return null;
    return .{ .def_id = d, .def_env = def_env, .body = def.body, .params_len = params.len };
}

fn eval_seed_mask(
    env: *eval.ModelEnv,
    v_xs: []const Id,
    callee: ResolvedDef,
    seed_val: Id,
) Allocator.Error!?u64 {
    assert(v_xs.len > 0);
    assert(v_xs.len <= 64);
    if (try match_subdag_def(env, callee) or try match_descendants_def(env, callee)) {
        return try set_to_mask(&env.pool, v_xs, seed_val);
    }
    const bit = (try find_vert_bit(&env.pool, v_xs, seed_val)) orelse return null;
    return @as(u64, 1) << bit;
}

fn find_vert_bit(pool: *value.ValuePool, v_xs: []const Id, needle: Id) Allocator.Error!?u6 {
    assert(v_xs.len <= 64);
    assert(needle != invalid);
    for (v_xs, 0..) |x, i| {
        if (x == needle) return @intCast(i);
        const eq = pool.value_eq(x, needle) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (eq) return @intCast(i);
    }
    return null;
}

fn set_to_mask(pool: *value.ValuePool, v_xs: []const Id, set_val: Id) Allocator.Error!?u64 {
    assert(v_xs.len <= 64);
    assert(set_val != invalid);
    if (!pool.is_set(set_val) or !pool.enumerable(set_val)) return null;
    const elems = pool.elems(set_val) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    const cnt = pool.elem_count(elems);
    var mask: u64 = 0;
    for (0..cnt) |i| {
        const bit = (try find_vert_bit(pool, v_xs, pool.elem_at(elems, @intCast(i)))) orelse
            return null;
        mask |= @as(u64, 1) << bit;
    }
    return mask;
}

fn build_pruner(
    gpa: Allocator,
    pool: *value.ValuePool,
    v_vd: gpu_ir.HostVarDom,
    e_vd: gpu_ir.HostVarDom,
    v_xs: []const Id,
    e_xs: []const Id,
    seed_mask: u64,
    guard: GuardInfo,
) Allocator.Error!?SubdagPruner {
    assert(v_xs.len > 0);
    assert(v_xs.len <= 64);
    assert(e_xs.len <= 512);
    var counts: [64]u16 = @splat(0);
    var src_buf: [512]u8 = undefined;
    var dst_buf: [512]u8 = undefined;
    for (e_xs, 0..) |eid, bi| {
        const ee = pool.get(eid);
        if (ee.tag != .tuple or ee.n != 2) return null;
        const u = (try find_vert_bit(pool, v_xs, pool.kid(eid, 0))) orelse return null;
        const w = (try find_vert_bit(pool, v_xs, pool.kid(eid, 1))) orelse return null;
        src_buf[bi] = u;
        dst_buf[bi] = w;
        counts[u] += 1;
    }
    var pruner: SubdagPruner = .{
        .v_off = v_vd.offset,
        .v_bits = @intCast(v_xs.len),
        .e_off = e_vd.offset,
        .e_bits = @intCast(e_xs.len),
        .seed_mask = seed_mask,
        .has_guard_eq = guard.has_guard,
        .guard_eq_mask = guard.mask,
    };
    var acc: u16 = 0;
    for (0..64) |u| {
        pruner.adj_offsets[u] = acc;
        acc += counts[u];
    }
    pruner.adj_offsets[64] = acc;
    assert(acc == e_xs.len);
    const edges = try gpa.alloc(AdjEdge, e_xs.len);
    var cursors = pruner.adj_offsets;
    for (0..e_xs.len) |bi| {
        const u = src_buf[bi];
        const pos = cursors[u];
        cursors[u] = pos + 1;
        edges[pos] = .{ .edge_bit = @intCast(bi), .dst_v = dst_buf[bi] };
    }
    pruner.adj_edges = edges;
    return pruner;
}

fn unwrap_zero_arg(env: *eval.ModelEnv, node0: NodeId, env0: u32) Allocator.Error!NodeRef {
    assert(node0 != invalid);
    assert(env0 < env.cells.items.len);
    var cur: NodeRef = .{ .node = node0, .env = env0 };
    var hops: u32 = 0;
    while (hops < max_unwrap_hops) : (hops += 1) {
        const ex = env.store.nodes.items[cur.node];
        if (ex != .ident) break;
        const res = env.resolve_ref(ex.ident.name, ex.ident.module_alias, cur.env, &.{}) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => break,
            };
        if (res.kind == .expr) {
            cur = .{ .node = res.node, .env = res.env };
            continue;
        }
        if (res.kind == .sym and res.sym.kind == .def and res.skip == 0) {
            const d: DefId = res.sym.id;
            if (env.def_over.contains(d)) break;
            const def = env.def_of(d);
            if (def.body == invalid or env.def_params(d).len != 0) break;
            cur = .{ .node = def.body, .env = env.scopes.items[res.scope].root };
            continue;
        }
        break;
    }
    return cur;
}

fn match_state_var(env: *eval.ModelEnv, node: NodeId, env_id: u32) Allocator.Error!?u32 {
    assert(node != invalid);
    assert(env_id < env.cells.items.len);
    const r = try unwrap_zero_arg(env, node, env_id);
    const ex = env.store.nodes.items[r.node];
    if (ex != .ident) return null;
    const res = env.resolve_ref(ex.ident.name, ex.ident.module_alias, r.env, &.{}) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
    if (res.kind != .sym or res.sym.kind != .variable) return null;
    return env.var_index.get(res.sym.id);
}

fn match_var_pair(env: *eval.ModelEnv, node: NodeId, env_id: u32) Allocator.Error!?VarPair {
    assert(node != invalid);
    assert(env_id < env.cells.items.len);
    const r = try unwrap_zero_arg(env, node, env_id);
    const ex = env.store.nodes.items[r.node];
    if (ex != .op or ex.op.kind != .tuple) return null;
    const args = slice_nodes(env, ex.op.args);
    if (args.len != 2) return null;
    const v_vi = (try match_state_var(env, args[0], r.env)) orelse return null;
    const e_vi = (try match_state_var(env, args[1], r.env)) orelse return null;
    return .{ .v_vi = v_vi, .e_vi = e_vi };
}

fn is_ident(env: *const eval.ModelEnv, node: NodeId, target: StrId) bool {
    assert(node != invalid);
    assert(target != invalid);
    const ex = env.store.nodes.items[node];
    return ex == .ident and ex.ident.module_alias == invalid and ex.ident.name == target;
}

fn is_empty_set(env: *const eval.ModelEnv, node: NodeId) bool {
    assert(node != invalid);
    assert(node < env.store.nodes.items.len);
    const ex = env.store.nodes.items[node];
    return ex == .op and ex.op.kind == .set_enum and ex.op.args.len == 0;
}

fn is_fcn_int_proj(env: *const eval.ModelEnv, node: NodeId, target: StrId, idx: i64) bool {
    assert(node != invalid);
    assert(target != invalid);
    const ex = env.store.nodes.items[node];
    if (ex != .fcn_apply) return false;
    if (!is_ident(env, ex.fcn_apply.fcn, target)) return false;
    const args = slice_nodes(env, ex.fcn_apply.args);
    if (args.len != 1) return false;
    const arg_ex = env.store.nodes.items[args[0]];
    return arg_ex == .int_lit and arg_ex.int_lit == idx;
}

fn match_proj(
    env: *eval.ModelEnv,
    node: NodeId,
    env_id: u32,
    target: StrId,
    idx: i64,
) Allocator.Error!bool {
    assert(node != invalid);
    assert(target != invalid);
    if (is_fcn_int_proj(env, node, target, idx)) return true;
    const ex = env.store.nodes.items[node];
    if (ex != .apply) return false;
    const args = slice_nodes(env, ex.apply.args);
    if (args.len != 1 or !is_ident(env, args[0], target)) return false;
    const op = ex.apply;
    const cd = (try resolve_pure_def(env, op.op_name, op.module_alias, env_id, args)) orelse
        return false;
    if (cd.params_len != 1) return false;
    return is_fcn_int_proj(env, cd.body, env.def_params(cd.def_id)[0].name, idx);
}

fn match_cup_call2(
    env: *const eval.ModelEnv,
    node: NodeId,
    other_ident: StrId,
    arg0_name: StrId,
    arg1_name: StrId,
) ?NodeId {
    assert(node != invalid);
    assert(other_ident != invalid);
    const ex = env.store.nodes.items[node];
    if (ex != .op or ex.op.kind != .cup) return null;
    const args = slice_nodes(env, ex.op.args);
    if (args.len != 2) return null;
    const call_node = if (is_ident(env, args[0], other_ident))
        args[1]
    else if (is_ident(env, args[1], other_ident))
        args[0]
    else
        return null;
    const ce = env.store.nodes.items[call_node];
    if (ce != .apply) return null;
    const ca = slice_nodes(env, ce.apply.args);
    if (ca.len != 2 or !is_ident(env, ca[0], arg0_name) or !is_ident(env, ca[1], arg1_name)) {
        return null;
    }
    return call_node;
}

fn match_descendants_def(env: *eval.ModelEnv, d: ResolvedDef) Allocator.Error!bool {
    assert(d.body != invalid);
    if (d.params_len != 2) return false;
    const params = env.def_params(d.def_id);
    const p_dag = params[0].name;
    const p_s = params[1].name;
    const ex = env.store.nodes.items[d.body];
    if (ex != .if_expr) return false;
    const cond = env.store.nodes.items[ex.if_expr.cond];
    if (cond != .op or cond.op.kind != .eq) return false;
    const ca = slice_nodes(env, cond.op.args);
    if (ca.len != 2) return false;
    const eq_ok = (is_ident(env, ca[0], p_s) and is_empty_set(env, ca[1])) or
        (is_ident(env, ca[1], p_s) and is_empty_set(env, ca[0]));
    if (!eq_ok or !is_empty_set(env, ex.if_expr.then_br)) return false;
    const eb = env.store.nodes.items[ex.if_expr.else_br];
    if (eb != .let_in or eb.let_in.insts.len != 0 or eb.let_in.defs.len != 1) return false;
    const ch_id = slice_defs(env, eb.let_in.defs)[0];
    const ch_def = env.def_of(ch_id);
    if (ch_def.body == invalid or env.def_params(ch_id).len != 0) return false;
    if (!try match_children_filter(env, ch_def.body, d.def_env, p_dag, p_s)) return false;
    const call_node = match_cup_call2(env, eb.let_in.body, ch_def.name, p_dag, ch_def.name) orelse
        return false;
    const ce = env.store.nodes.items[call_node].apply;
    const res = env.resolve_ref(
        ce.op_name,
        ce.module_alias,
        d.def_env,
        slice_nodes(env, ce.args),
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return res.kind == .sym and res.sym.kind == .def and res.sym.id == d.def_id;
}

fn match_children_filter(
    env: *eval.ModelEnv,
    node: NodeId,
    def_env: u32,
    p_dag: StrId,
    p_s: StrId,
) Allocator.Error!bool {
    assert(node != invalid);
    assert(p_dag != invalid);
    const ex = env.store.nodes.items[node];
    if (ex != .set_filter or ex.set_filter.bound.is_tuple) return false;
    const bnames = slice_strs(env, ex.set_filter.bound.names);
    if (bnames.len != 1) return false;
    const c_name = bnames[0];
    if (!try match_proj(env, ex.set_filter.bound.set_node, def_env, p_dag, 1)) return false;
    const q = env.store.nodes.items[ex.set_filter.pred];
    if (q != .quant or q.quant.is_forall) return false;
    const bounds = env.store.bounds.items[q.quant.bounds.start..][0..q.quant.bounds.len];
    if (bounds.len != 1 or bounds[0].is_tuple) return false;
    const vnames = slice_strs(env, bounds[0].names);
    if (vnames.len != 1 or !is_ident(env, bounds[0].set_node, p_s)) return false;
    const v_name = vnames[0];
    const qb = env.store.nodes.items[q.quant.body];
    if (qb != .op or qb.op.kind != .in_set) return false;
    const in_args = slice_nodes(env, qb.op.args);
    if (in_args.len != 2) return false;
    const tup = env.store.nodes.items[in_args[0]];
    if (tup != .op or tup.op.kind != .tuple) return false;
    const ta = slice_nodes(env, tup.op.args);
    if (ta.len != 2 or !is_ident(env, ta[0], v_name) or !is_ident(env, ta[1], c_name)) {
        return false;
    }
    return try match_proj(env, in_args[1], def_env, p_dag, 2);
}

fn match_subdag_def(env: *eval.ModelEnv, d: ResolvedDef) Allocator.Error!bool {
    assert(d.body != invalid);
    if (d.params_len != 2) return false;
    const params = env.def_params(d.def_id);
    const p_dag = params[0].name;
    const p_s = params[1].name;
    const ex = env.store.nodes.items[d.body];
    if (ex != .let_in or ex.let_in.insts.len != 0 or ex.let_in.defs.len != 2) return false;
    const defs = slice_defs(env, ex.let_in.defs);
    const v2 = env.def_of(defs[0]);
    const e2 = env.def_of(defs[1]);
    if (v2.body == invalid or e2.body == invalid) return false;
    if (env.def_params(defs[0]).len != 0 or env.def_params(defs[1]).len != 0) return false;
    const call_node = match_cup_call2(env, v2.body, p_s, p_dag, p_s) orelse return false;
    const ce = env.store.nodes.items[call_node].apply;
    const desc = (try resolve_pure_def(
        env,
        ce.op_name,
        ce.module_alias,
        d.def_env,
        slice_nodes(env, ce.args),
    )) orelse return false;
    if (!try match_descendants_def(env, desc)) return false;
    if (!try match_subdag_es2(env, e2.body, d.def_env, p_dag, v2.name)) return false;
    const out = env.store.nodes.items[ex.let_in.body];
    if (out != .op or out.op.kind != .tuple) return false;
    const oa = slice_nodes(env, out.op.args);
    return oa.len == 2 and is_ident(env, oa[0], v2.name) and is_ident(env, oa[1], e2.name);
}

fn match_subdag_es2(
    env: *eval.ModelEnv,
    node: NodeId,
    def_env: u32,
    p_dag: StrId,
    v2_name: StrId,
) Allocator.Error!bool {
    assert(node != invalid);
    assert(v2_name != invalid);
    const ex = env.store.nodes.items[node];
    if (ex != .set_filter or ex.set_filter.bound.is_tuple) return false;
    const bnames = slice_strs(env, ex.set_filter.bound.names);
    if (bnames.len != 1) return false;
    if (!try match_proj(env, ex.set_filter.bound.set_node, def_env, p_dag, 2)) return false;
    const pred = env.store.nodes.items[ex.set_filter.pred];
    if (pred != .op or pred.op.kind != .in_set) return false;
    const pa = slice_nodes(env, pred.op.args);
    return pa.len == 2 and is_fcn_int_proj(env, pa[0], bnames[0], 1) and
        is_ident(env, pa[1], v2_name);
}

fn verify_callee_body(
    env: *eval.ModelEnv,
    v_xs: []const Id,
    callee: ResolvedDef,
) Allocator.Error!?GuardInfo {
    assert(callee.params_len == 2);
    assert(v_xs.len <= 64);
    if (try match_subdag_def(env, callee) or try match_descendants_def(env, callee)) {
        return .{ .has_guard = false, .mask = 0, .body = callee.body };
    }
    const params = env.def_params(callee.def_id);
    const p_dag = params[0].name;
    const p_seed = params[1].name;
    const g = (try strip_outer_guard(env, v_xs, callee.body, callee.def_env, p_dag)) orelse
        return null;
    const body_ex = env.store.nodes.items[g.body];
    if (body_ex != .let_in or body_ex.let_in.insts.len != 0) return null;
    const defs = slice_defs(env, body_ex.let_in.defs);
    if (defs.len > max_let_locals) return null;

    var subdags: [max_let_locals]StrId = undefined;
    var n_subdags: usize = 0;
    var reach_v: [max_let_locals + 1]StrId = undefined;
    reach_v[0] = p_seed;
    var n_reach: usize = 1;

    for (defs) |did| {
        const ld = env.def_of(did);
        if (ld.body == invalid or env.def_params(did).len != 0) return null;
        if (ld.name == p_dag or ld.name == p_seed) return null;
        if (try match_subdag_singleton(env, ld.body, callee.def_env, p_dag, reach_v[0..n_reach])) {
            subdags[n_subdags] = ld.name;
            n_subdags += 1;
            continue;
        }
        if (try match_choose_vert(env, ld.body, callee.def_env, subdags[0..n_subdags], p_dag)) {
            reach_v[n_reach] = ld.name;
            n_reach += 1;
            continue;
        }
        if (node_mentions_name(env, ld.body, p_dag)) return null;
    }
    if (node_mentions_name(env, body_ex.let_in.body, p_dag)) return null;
    return g;
}

fn strip_outer_guard(
    env: *eval.ModelEnv,
    v_xs: []const Id,
    body: NodeId,
    def_env: u32,
    p_dag: StrId,
) Allocator.Error!?GuardInfo {
    assert(body != invalid);
    assert(p_dag != invalid);
    const ex = env.store.nodes.items[body];
    if (ex != .if_expr) return .{ .has_guard = false, .mask = 0, .body = body };
    if (node_mentions_name(env, ex.if_expr.then_br, p_dag)) return null;
    const cond = env.store.nodes.items[ex.if_expr.cond];
    if (cond != .op or cond.op.kind != .eq) return null;
    const ca = slice_nodes(env, cond.op.args);
    if (ca.len != 2) return null;
    const rhs = if (try match_proj(env, ca[0], def_env, p_dag, 1))
        ca[1]
    else if (try match_proj(env, ca[1], def_env, p_dag, 1))
        ca[0]
    else
        return null;
    if (node_mentions_name(env, rhs, p_dag)) return null;
    const cval = (try eval_const_soft(env, rhs, def_env)) orelse return null;
    const mask = (try set_to_mask(&env.pool, v_xs, cval)) orelse return null;
    return .{ .has_guard = true, .mask = mask, .body = ex.if_expr.else_br };
}

fn match_subdag_singleton(
    env: *eval.ModelEnv,
    node: NodeId,
    def_env: u32,
    p_dag: StrId,
    reach_v: []const StrId,
) Allocator.Error!bool {
    assert(node != invalid);
    assert(reach_v.len > 0);
    const ex = env.store.nodes.items[node];
    if (ex != .apply) return false;
    const args = slice_nodes(env, ex.apply.args);
    if (args.len != 2 or !is_ident(env, args[0], p_dag)) return false;
    const s_ex = env.store.nodes.items[args[1]];
    if (s_ex != .op or s_ex.op.kind != .set_enum) return false;
    const sa = slice_nodes(env, s_ex.op.args);
    if (sa.len != 1) return false;
    var ok_v = false;
    for (reach_v) |rv| {
        if (is_ident(env, sa[0], rv)) {
            ok_v = true;
            break;
        }
    }
    if (!ok_v) return false;
    const op = ex.apply;
    const cd = (try resolve_pure_def(env, op.op_name, op.module_alias, def_env, args)) orelse
        return false;
    return try match_subdag_def(env, cd);
}

fn match_choose_vert(
    env: *eval.ModelEnv,
    node: NodeId,
    def_env: u32,
    subdags: []const StrId,
    p_dag: StrId,
) Allocator.Error!bool {
    assert(node != invalid);
    assert(p_dag != invalid);
    if (subdags.len == 0 or node_mentions_name(env, node, p_dag)) return false;
    const ex = env.store.nodes.items[node];
    if (ex == .choose) {
        for (subdags) |sd| {
            if (try match_proj(env, ex.choose.bound.set_node, def_env, sd, 1)) return true;
        }
        return false;
    }
    if (ex != .apply) return false;
    const args = slice_nodes(env, ex.apply.args);
    const op = ex.apply;
    const cd = (try resolve_pure_def(env, op.op_name, op.module_alias, def_env, args)) orelse
        return false;
    if (cd.params_len != args.len) return false;
    const cb = env.store.nodes.items[cd.body];
    if (cb != .choose) return false;
    const cparams = env.def_params(cd.def_id);
    for (args, 0..) |a, ai| {
        for (subdags) |sd| {
            if (!is_ident(env, a, sd)) continue;
            if (try match_proj(env, cb.choose.bound.set_node, cd.def_env, cparams[ai].name, 1)) {
                return true;
            }
        }
    }
    return false;
}

fn push_node(stk: *[max_mentions_steps]NodeId, sp: *usize, n: NodeId) bool {
    assert(sp.* <= stk.len);
    if (n == invalid) return true;
    if (sp.* >= stk.len) return false;
    stk[sp.*] = n;
    sp.* += 1;
    assert(sp.* <= stk.len);
    return true;
}

fn push_slice(
    env: *const eval.ModelEnv,
    stk: *[max_mentions_steps]NodeId,
    sp: *usize,
    r: anytype,
) bool {
    assert(sp.* <= stk.len);
    for (slice_nodes(env, r)) |nid| {
        if (!push_node(stk, sp, nid)) return false;
    }
    assert(sp.* <= stk.len);
    return true;
}

fn push_bounds_and_tail(
    env: *const eval.ModelEnv,
    stk: *[max_mentions_steps]NodeId,
    sp: *usize,
    bounds_r: anytype,
    tail: NodeId,
) bool {
    assert(sp.* <= stk.len);
    const bounds = env.store.bounds.items[bounds_r.start..][0..bounds_r.len];
    for (bounds) |b| {
        if (!push_node(stk, sp, b.set_node)) return false;
    }
    return push_node(stk, sp, tail);
}

fn node_mentions_name(env: *const eval.ModelEnv, root: NodeId, target: StrId) bool {
    assert(root != invalid);
    assert(target != invalid);
    var stk: [max_mentions_steps]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= max_mentions_steps) return true;
        sp -= 1;
        switch (env.store.nodes.items[stk[sp]]) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |id| if (id.name == target) return true,
            .op => |o| if (!push_slice(env, &stk, &sp, o.args)) return true,
            .apply => |ap| {
                if (ap.op_name == target) return true;
                if (!push_slice(env, &stk, &sp, ap.args)) return true;
            },
            .apply_expr => |ae| {
                if (!push_node(&stk, &sp, ae.callee)) return true;
                if (!push_slice(env, &stk, &sp, ae.args)) return true;
            },
            .fcn_apply => |fa| {
                if (!push_node(&stk, &sp, fa.fcn)) return true;
                if (!push_slice(env, &stk, &sp, fa.args)) return true;
            },
            .field_access => |fa| if (!push_node(&stk, &sp, fa.rec)) return true,
            .if_expr => |ie| {
                if (!push_node(&stk, &sp, ie.cond)) return true;
                if (!push_node(&stk, &sp, ie.then_br)) return true;
                if (!push_node(&stk, &sp, ie.else_br)) return true;
            },
            .quant => |q| if (!push_bounds_and_tail(env, &stk, &sp, q.bounds, q.body)) return true,
            .set_map => |sm| {
                if (!push_bounds_and_tail(env, &stk, &sp, sm.bounds, sm.elem)) return true;
            },
            .choose => |ch| {
                if (!push_node(&stk, &sp, ch.bound.set_node)) return true;
                if (!push_node(&stk, &sp, ch.body)) return true;
            },
            .set_filter => |sf| {
                if (!push_node(&stk, &sp, sf.bound.set_node)) return true;
                if (!push_node(&stk, &sp, sf.pred)) return true;
            },
            else => return true,
        }
    }
    return false;
}
