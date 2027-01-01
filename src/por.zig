//! Certified Mode B (`--por`) Partial-Order Reduction planner and trace verifier.
//!
//! Supports two certified reduction modes over read-only CoreIR (`core_desugar.desugar_model`):
//! 1. `.components`: static independent connected components with canonical-order sleep sets
//!    (Godefroid Thm 3.3) when all components are strictly disjoint on single-init specs.
//! 2. `.stubborn`: Valmari state-dependent stubborn sets with append-only set-union commutativity,
//!    per-conjunct inductive TypeOK pruning, value-disjoint invisibility, and 5ns read-only guards.
//!
//! Never mutates `env.cells`, `env.scopes`, or `env.pool`. Zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_desugar = @import("core_desugar.zig");
const core_ir = @import("core_ir.zig");
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const types = @import("types.zig");
const ModelEnv = eval.ModelEnv;

const mods = struct {
    const analyzer = @import("por_analyzer.zig");
    const cnst = @import("por_const.zig");
    const domains = @import("por_domains.zig");
    const domains_infer = @import("por_domains_infer.zig");
    const guards = @import("por_guards.zig");
    const inductive = @import("por_inductive.zig");
    const inductive_vis = @import("por_inductive_vis.zig");
    const stubborn = @import("por_stubborn.zig");
    const ptypes = @import("por_types.zig");
    const verify = @import("por_verify.zig");
};

const por_guards = mods.guards;
const por_inductive = mods.inductive;
const por_inductive_vis = mods.inductive_vis;
const por_stubborn = mods.stubborn;
const por_types = mods.ptypes;

pub const max_por_actions = por_types.max_por_actions;
pub const max_por_slots = por_types.max_por_slots;
pub const max_por_vars = por_types.max_por_vars;
pub const ActSet = mods.cnst.ActSet;
pub const StubbornResult = por_stubborn.StubbornResult;
pub const compute_stubborn_set = por_stubborn.compute_stubborn_set;
pub const verify_counterexample_trace = mods.verify.verify_counterexample_trace;

const ActionMask = por_types.ActionMask;
const Analyzer = mods.analyzer.Analyzer;
const CoreModel = core_ir.CoreModel;
const EvalCtx = mods.domains.EvalCtx;
const PinsGroup = core_ir.PinsGroup;
const SlotTable = por_types.SlotTable;
const VarWatch = por_inductive_vis.VarWatch;
const empty_var_domains = por_types.empty_var_domains;
const infer_var_domains = mods.domains_infer.infer_var_domains;

pub const PorMode = enum(u8) { none, components, stubborn };

pub const Component = struct {
    start: u16,
    len: u16,
    write_mask: u128,
    invisible: bool,
};

pub const PorPlan = struct {
    eligible: bool = false,
    mode: PorMode = .none,
    fallback_reason: ?[]const u8 = null,
    n_acts: u16 = 0,
    slot_count: u16 = 0,
    comp_actions: []const u16 = &.{},
    components: []const Component = &.{},
    ample_order: []const u16 = &.{},
    use_comp_sleep: bool = false,
    sleep_aborted: bool = false,
    sleep_k: std.ArrayList(u16) = .empty,
    stubborn_probes: u64 = 0,
    stubborn_hits: u64 = 0,
    dep: []const ActSet = &.{},
    read_writers: []const ActSet = &.{},
    action_invisible: []const bool = &.{},
    action_has_mono_read: []const bool = &.{},
    stubborn_seeds: []const u16 = &.{},
    guards: por_guards.GuardBuildOut = .{},

    pub const empty: PorPlan = .{};

    pub fn active(self: *const PorPlan) bool {
        assert(self.eligible == (self.mode != .none));
        assert(self.mode != .components or self.ample_order.len > 0);
        return self.eligible;
    }

    pub fn deinit(self: *PorPlan, gpa: std.mem.Allocator) void {
        assert(self.eligible == (self.mode != .none));
        assert(self.ample_order.len <= self.components.len);
        if (self.comp_actions.len > 0) gpa.free(self.comp_actions);
        if (self.components.len > 0) gpa.free(self.components);
        if (self.ample_order.len > 0) gpa.free(self.ample_order);
        self.sleep_k.deinit(gpa);
        if (self.dep.len > 0) gpa.free(self.dep);
        if (self.read_writers.len > 0) gpa.free(self.read_writers);
        if (self.action_invisible.len > 0) gpa.free(self.action_invisible);
        if (self.action_has_mono_read.len > 0) gpa.free(self.action_has_mono_read);
        if (self.stubborn_seeds.len > 0) gpa.free(self.stubborn_seeds);
        self.guards.deinit(gpa);
        self.* = .empty;
    }

    pub fn component_actions(self: *const PorPlan, comp_idx: u16) []const u16 {
        assert(self.mode == .components);
        assert(comp_idx < self.components.len);
        const c = self.components[comp_idx];
        const start: usize = c.start;
        const end: usize = start + c.len;
        assert(end <= self.comp_actions.len);
        return self.comp_actions[start..end];
    }

    pub fn sleep_k_of(self: *const PorPlan, sid: u32) u16 {
        assert(self.mode == .components);
        assert(self.ample_order.len <= max_por_actions);
        if (self.sleep_aborted or sid >= self.sleep_k.items.len) return 0;
        return self.sleep_k.items[sid];
    }

    pub fn record_sleep_k(
        self: *PorPlan,
        gpa: std.mem.Allocator,
        id: u32,
        k: u16,
        was_new: bool,
    ) error{OutOfMemory}!void {
        assert(self.mode == .components);
        assert(k <= self.ample_order.len);
        const need: usize = @as(usize, id) + 1;
        if (need > self.sleep_k.items.len) {
            try self.sleep_k.appendNTimes(gpa, 0, need - self.sleep_k.items.len);
        }
        if (was_new) {
            self.sleep_k.items[id] = k;
        } else if (k < self.sleep_k.items[id]) {
            self.sleep_k.items[id] = k;
        }
    }

    pub fn should_probe_stubborn(self: *const PorPlan) bool {
        assert(self.mode == .stubborn);
        assert(self.stubborn_hits <= self.stubborn_probes);
        if (self.stubborn_probes < 512) return true;
        if (self.stubborn_hits * 20 >= self.stubborn_probes) return true;
        return (self.stubborn_probes & 255) == 0;
    }

    pub fn stubborn_ctx(self: *const PorPlan) por_stubborn.StubbornCtx {
        assert(self.mode == .stubborn);
        assert(self.dep.len == self.n_acts);
        return .{
            .n_acts = self.n_acts,
            .dep = self.dep,
            .action_invisible = self.action_invisible,
            .consts = &self.guards.consts,
            .guard_atoms = self.guards.atoms,
            .guard_branches = self.guards.branches,
            .action_guards = self.guards.action_guards,
        };
    }

    pub fn report_components(self: *const PorPlan) u16 {
        assert(self.eligible == (self.mode != .none));
        assert(self.components.len <= max_por_actions);
        return switch (self.mode) {
            .none => 0,
            .components => @intCast(self.components.len),
            .stubborn => 1,
        };
    }

    pub fn report_invisible(self: *const PorPlan) u16 {
        assert(self.eligible == (self.mode != .none));
        assert(self.stubborn_seeds.len <= max_por_actions);
        return switch (self.mode) {
            .none => 0,
            .components => @intCast(self.ample_order.len),
            .stubborn => @intCast(self.stubborn_seeds.len),
        };
    }

    pub fn ineligible(reason: []const u8) PorPlan {
        assert(reason.len > 0);
        assert(reason.len < 256);
        return .{ .eligible = false, .mode = .none, .fallback_reason = reason };
    }

    /// Builds a certified Mode B POR plan from a frozen `ModelEnv` via read-only CoreIR
    /// desugaring, or returns an ineligible plan with a static explanation string.
    pub fn build(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!PorPlan {
        assert(env.frozen);
        assert(env.pool.consistent());
        if (precheck_ineligible(env, opts)) |reason| return ineligible(reason);
        var model = core_desugar.desugar_model(gpa, env) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return ineligible("CoreIR desugar unsupported"),
        };
        defer model.deinit(gpa);
        const pool = model.ir.const_pool orelse return ineligible("CoreIR constant pool missing");
        if (model.var_count == 0 or model.var_count > max_por_vars) {
            return ineligible("variable count outside 1..64");
        }
        var ctx = stdlib.Ctx.init(gpa, pool);
        defer ctx.deinit();
        const ec: EvalCtx = .{ .gpa = gpa, .model = &model, .pool = pool, .ctx = &ctx };
        var act_groups: [max_por_actions]PinsGroup = undefined;
        const n_acts = collect_kind(&model, .action, &act_groups);
        if (n_acts != env.actions.items.len or n_acts < 2) {
            return ineligible("CoreIR action mismatch");
        }
        var slots = SlotTable.init(model.var_count);
        if (try discover_slots(ec, &slots, act_groups[0..n_acts])) |reason| {
            return ineligible(reason);
        }
        var non_ind_inv_read: u128 = 0;
        var watch: [max_por_vars]VarWatch = @splat(.{});
        if (try analyze_invariants(
            ec,
            &slots,
            act_groups[0..n_acts],
            &non_ind_inv_read,
            &watch,
        )) |reason| {
            return ineligible(reason);
        }
        var act_masks: [max_por_actions]ActionMask = undefined;
        if (try analyze_actions(ec, env, &slots, act_groups[0..n_acts], act_masks[0..n_acts])) |r| {
            return ineligible(r);
        }
        var act_inv: [max_por_actions]bool = @splat(false);
        try por_inductive_vis.compute_action_invisibility(
            ec,
            &slots,
            act_groups[0..n_acts],
            act_masks[0..n_acts],
            non_ind_inv_read,
            &watch,
            act_inv[0..n_acts],
        );
        return build_plan(
            gpa,
            ec,
            &slots,
            act_groups[0..n_acts],
            act_masks[0..n_acts],
            act_inv[0..n_acts],
        );
    }
};

fn collect_kind(model: *const CoreModel, kind: core_ir.PinsKind, out: []PinsGroup) usize {
    assert(model.groups.len < std.math.maxInt(u16));
    assert(out.len > 0);
    var n: usize = 0;
    for (model.groups) |g| {
        if (g.kind != kind) continue;
        if (n >= out.len) return out.len + 1;
        out[n] = g;
        n += 1;
    }
    return n;
}

fn pins_covered(slots: *const SlotTable, g: PinsGroup, m: ActionMask) bool {
    assert(slots.n_vars >= 1);
    assert(slots.n_vars <= max_por_vars);
    const pins_all = g.read_cur | g.read_nxt | g.write_nxt;
    var vi: u32 = 0;
    while (vi < slots.n_vars) : (vi += 1) {
        const bit = @as(u64, 1) << @intCast(vi);
        if ((pins_all & bit) == 0) continue;
        const covered = ((m.read | m.write) & slots.var_all_mask[vi]) != 0 or
            (m.unchanged & bit) != 0;
        if (!covered) return false;
    }
    return true;
}

fn compiled_masks_covered(slots: *const SlotTable, ca: anytype, m: ActionMask) bool {
    assert(slots.n_vars >= 1);
    assert(slots.n_vars <= max_por_vars);
    var vi: u32 = 0;
    while (vi < slots.n_vars) : (vi += 1) {
        const bit = @as(u64, 1) << @intCast(vi);
        const vmask = slots.var_all_mask[vi];
        if ((ca.read_nxt_mask & bit) != 0 and (m.write & vmask) == 0) return false;
        if ((ca.write_mask & bit) != 0 and (m.write & vmask) == 0 and (m.unchanged & bit) == 0) {
            return false;
        }
        if ((ca.read_cur_mask & bit) != 0 and ((m.read | m.write) & vmask) == 0 and
            (m.unchanged & bit) == 0) return false;
    }
    return true;
}

fn precheck_ineligible(env: *const ModelEnv, opts: types.CheckOptions) ?[]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (env.loaded_trace_len > 0 or opts.load_trace_path != null) return "-loadTrace active";
    if (opts.dfid_depth > 0) return "-dfid depth bound active";
    if (env.live_props.items.len > 0) return "temporal properties present";
    if (env.implied_actions.items.len > 0) return "implied action properties present";
    if (opts.record_graph or opts.dump_path != null) return "graph recording or dump active";
    if (opts.continue_on_error) return "-continue mode active";
    if (env.symmetry != null) return "SYMMETRY active";
    if (env.view != null) return "VIEW active";
    if (env.constraints.items.len > 0) return "state CONSTRAINT present";
    if (env.action_constraints.items.len > 0) return "ACTION_CONSTRAINT present";
    if (env.postconditions.items.len > 0) return "POSTCONDITION present";
    if (env.possible.items.len > 0) return "_POSSIBLE predicate present";
    if (env.any_shadowed_ops != 0) return "shadowed operators present";
    if (!env.compiled.parallel_safe) return "model not certified pure/parallel-safe";
    if (env.var_count() == 0 or env.var_count() > max_por_vars) {
        return "variable count outside 1..64";
    }
    const n_acts = env.actions.items.len;
    if (n_acts < 2) return "fewer than 2 actions";
    if (n_acts > max_por_actions) return "more than 256 actions";
    if (env.compiled.actions.len != n_acts or
        env.compiled.invariants.len != env.invariants.items.len)
    {
        return "compiled model mismatch";
    }
    for (env.compiled.invariants) |inv| {
        if (!inv.masks_closed or !inv.is_pure_total) return "invariant masks not statically closed";
    }
    var closed_acts: usize = 0;
    for (env.compiled.actions) |ca| {
        if (ca.masks_closed) closed_acts += 1;
    }
    if (closed_acts < 2) return "fewer than 2 actions with closed masks";
    return null;
}

fn discover_slots(
    ec: EvalCtx,
    slots: *SlotTable,
    act_groups: []const PinsGroup,
) error{OutOfMemory}!?[]const u8 {
    assert(slots.n_vars == ec.model.var_count);
    assert(act_groups.len >= 2);
    const ed = &empty_var_domains;
    for (ec.model.groups) |g| {
        if (g.kind != .invariant) continue;
        const res = try Analyzer.run(ec, slots, g.root, false, true, ed);
        if (res.has_enabled) return "ENABLED operator present in invariant";
        if (!res.closed or g.impure) return "invariant masks not statically closed";
    }
    for (act_groups) |g| {
        const res = try Analyzer.run(ec, slots, g.root, true, true, ed);
        if (res.has_enabled) return "ENABLED operator present in action";
    }
    return null;
}

fn analyze_invariants(
    ec: EvalCtx,
    slots: *SlotTable,
    act_groups: []const PinsGroup,
    non_ind_inv_read: *u128,
    watch: *[max_por_vars]VarWatch,
) error{OutOfMemory}!?[]const u8 {
    assert(slots.n_vars == ec.model.var_count);
    assert(non_ind_inv_read.* == 0);
    const ed = &empty_var_domains;
    var conjs: [por_inductive.max_conjuncts]core_ir.ExprId = undefined;
    for (ec.model.groups) |g| {
        if (g.kind != .invariant) continue;
        const full_res = try Analyzer.run(ec, slots, g.root, false, false, ed);
        if (full_res.has_enabled) return "ENABLED operator present in invariant";
        if (!full_res.closed or g.impure or !pins_covered(slots, g, full_res)) {
            return "invariant masks not statically closed";
        }
        const n_conjs = por_inductive.flatten_conjuncts(ec.model, g.root, &conjs) orelse {
            non_ind_inv_read.* |= full_res.read;
            for (watch) |*w| w.all = true;
            continue;
        };
        for (conjs[0..n_conjs]) |cj| {
            if (try por_inductive.classify_typing_conjunct(ec, cj)) |spec| {
                if (try por_inductive.certify_typing_inductive(ec, act_groups, spec)) continue;
            }
            const cj_res = try Analyzer.run(ec, slots, cj, false, false, ed);
            non_ind_inv_read.* |= if (cj_res.closed) cj_res.read else full_res.read;
            try por_inductive_vis.collect_invariant_watches(ec, cj, watch);
        }
    }
    return null;
}

fn analyze_actions(
    ec: EvalCtx,
    env: *const ModelEnv,
    slots: *SlotTable,
    act_groups: []const PinsGroup,
    out: []ActionMask,
) error{OutOfMemory}!?[]const u8 {
    assert(out.len == act_groups.len);
    assert(out.len >= 2);
    assert(out.len <= max_por_actions);
    const var_domains = try infer_var_domains(ec);
    var closed_count: usize = 0;
    for (act_groups, 0..) |g, i| {
        var m = try Analyzer.run(ec, slots, g.root, true, false, &var_domains);
        if (m.has_enabled) return "ENABLED operator present in action";
        const ca = env.compiled.actions[i];
        if (!ca.masks_closed or g.impure or !pins_covered(slots, g, m) or
            !compiled_masks_covered(slots, ca, m))
        {
            m.closed = false;
            m.pure_stutter = false;
            m.append_write = 0;
            m.mono_read = 0;
        }
        if (m.closed) closed_count += 1;
        out[i] = m;
    }
    if (closed_count < 2) return "fewer than 2 actions with closed masks";
    return null;
}

// =========================================================== dependence, components & stubborn

fn actions_strict_dependent(a: ActionMask, b: ActionMask) bool {
    assert(!a.has_enabled);
    assert(!b.has_enabled);
    if (!a.closed or !b.closed) return true;
    if (a.pure_stutter or b.pure_stutter) return false;
    const a_rw = a.read | a.write;
    const b_rw = b.read | b.write;
    return ((a.write & b_rw) != 0) or ((b.write & a_rw) != 0);
}

fn actions_dependent(a: ActionMask, b: ActionMask) bool {
    assert(!a.has_enabled);
    assert(!b.has_enabled);
    if (!a.closed or !b.closed) return true;
    if (a.pure_stutter or b.pure_stutter) return false;
    const a_eff_w = a.write & ~a.append_write;
    const b_eff_w = b.write & ~b.append_write;
    const a_eff_r = a.read & ~a.mono_read & ~a.append_write;
    const b_eff_r = b.read & ~b.mono_read & ~b.append_write;
    if ((a_eff_w & (b.read | b.write)) != 0) return true;
    if ((b_eff_w & (a.read | a.write)) != 0) return true;
    if ((a.append_write & b_eff_r) != 0) return true;
    if ((b.append_write & a_eff_r) != 0) return true;
    return false;
}

fn uf_find(parent: *[max_por_actions]u16, x0: u16) u16 {
    assert(x0 < max_por_actions);
    var x = x0;
    var guard: u16 = 0;
    while (parent[x] != x) : (guard += 1) {
        assert(guard <= max_por_actions);
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

fn uf_union(parent: *[max_por_actions]u16, rank: *[max_por_actions]u8, a: u16, b: u16) void {
    assert(a < max_por_actions);
    assert(b < max_por_actions);
    const ra = uf_find(parent, a);
    const rb = uf_find(parent, b);
    if (ra == rb) return;
    if (rank[ra] < rank[rb]) {
        parent[ra] = rb;
    } else if (rank[ra] > rank[rb]) {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra] += 1;
    }
    assert(uf_find(parent, a) == uf_find(parent, b));
}

const invalid_u16: u16 = std.math.maxInt(u16);

fn build_plan(
    gpa: std.mem.Allocator,
    ec: EvalCtx,
    slots: *const SlotTable,
    act_groups: []const PinsGroup,
    masks: []const ActionMask,
    act_inv: []const bool,
) error{OutOfMemory}!PorPlan {
    const n = masks.len;
    assert(n >= 2);
    assert(n <= max_por_actions);
    if (try try_build_components(gpa, masks, act_inv, slots.total_slots)) |plan| {
        return plan;
    }
    return try build_stubborn_plan(gpa, ec, slots, act_groups, masks, act_inv);
}

fn try_build_components(
    gpa: std.mem.Allocator,
    masks: []const ActionMask,
    act_inv: []const bool,
    slot_count: u16,
) error{OutOfMemory}!?PorPlan {
    const n = masks.len;
    assert(n >= 2);
    assert(n <= max_por_actions);
    var parent: [max_por_actions]u16 = undefined;
    var rank: [max_por_actions]u8 = @splat(0);
    for (0..n) |i| parent[i] = @intCast(i);
    for (0..n) |i| {
        var j = i + 1;
        while (j < n) : (j += 1) {
            if (actions_strict_dependent(masks[i], masks[j])) {
                uf_union(&parent, &rank, @intCast(i), @intCast(j));
            }
        }
    }
    var root_to_comp: [max_por_actions]u16 = @splat(invalid_u16);
    var comp_counts: [max_por_actions]u16 = @splat(0);
    var comp_writes: [max_por_actions]u128 = @splat(0);
    var comp_inv: [max_por_actions]bool = @splat(true);
    var num_comps: u16 = 0;
    for (0..n) |i| {
        const r = uf_find(&parent, @intCast(i));
        var cid = root_to_comp[r];
        if (cid == invalid_u16) {
            cid = num_comps;
            root_to_comp[r] = cid;
            num_comps += 1;
        }
        comp_counts[cid] += 1;
        comp_writes[cid] |= masks[i].write;
        if (!masks[i].closed or (!masks[i].pure_stutter and !act_inv[i])) comp_inv[cid] = false;
    }
    if (num_comps < 2) return null;
    var inv_count: usize = 0;
    for (0..num_comps) |c| {
        const ok = comp_inv[c] and comp_writes[c] != 0 and comp_counts[c] < n;
        comp_inv[c] = ok;
        if (ok) inv_count += 1;
    }
    if (inv_count == 0) return null;
    return try finalize_components_plan(
        gpa,
        n,
        &parent,
        &root_to_comp,
        comp_counts[0..num_comps],
        comp_writes[0..num_comps],
        comp_inv[0..num_comps],
        inv_count,
        slot_count,
        true,
    );
}

fn finalize_components_plan(
    gpa: std.mem.Allocator,
    n: usize,
    parent: *[max_por_actions]u16,
    root_to_comp: *const [max_por_actions]u16,
    comp_counts: []const u16,
    comp_writes: []const u128,
    comp_inv: []const bool,
    inv_count: usize,
    slot_count: u16,
    strict_disjoint: bool,
) error{OutOfMemory}!PorPlan {
    const num_comps = comp_counts.len;
    assert(num_comps >= 2);
    assert(inv_count >= 1);
    const comp_actions = try gpa.alloc(u16, n);
    errdefer gpa.free(comp_actions);
    const components = try gpa.alloc(Component, num_comps);
    errdefer gpa.free(components);
    const ample_order = try gpa.alloc(u16, inv_count);
    errdefer gpa.free(ample_order);
    var cursors: [max_por_actions]u16 = undefined;
    var offset: u16 = 0;
    var ai_pos: usize = 0;
    for (0..num_comps) |c| {
        components[c] = .{
            .start = offset,
            .len = comp_counts[c],
            .write_mask = comp_writes[c],
            .invisible = comp_inv[c],
        };
        cursors[c] = offset;
        offset += comp_counts[c];
        if (comp_inv[c]) {
            ample_order[ai_pos] = @intCast(c);
            ai_pos += 1;
        }
    }
    assert(offset == n);
    assert(ai_pos == inv_count);
    for (0..n) |i| {
        const cid = root_to_comp[uf_find(parent, @intCast(i))];
        comp_actions[cursors[cid]] = @intCast(i);
        cursors[cid] += 1;
    }
    sort_ample_order(ample_order, components);
    return .{
        .eligible = true,
        .mode = .components,
        .n_acts = @intCast(n),
        .slot_count = slot_count,
        .comp_actions = comp_actions,
        .components = components,
        .ample_order = ample_order,
        .use_comp_sleep = strict_disjoint,
    };
}

fn sort_ample_order(order: []u16, comps: []const Component) void {
    assert(order.len >= 1);
    assert(order.len <= comps.len);
    var i: usize = 1;
    while (i < order.len) : (i += 1) {
        const key = order[i];
        const key_len = comps[key].len;
        var j = i;
        while (j > 0 and comps[order[j - 1]].len > key_len) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key;
    }
}

fn collect_writers_of_slots(
    masks: []const ActionMask,
    writers_of_slot: *[max_por_slots]ActSet,
    non_closed: *ActSet,
) void {
    assert(masks.len >= 2);
    assert(masks.len <= max_por_actions);
    for (masks, 0..) |m, i| {
        if (!m.closed) {
            non_closed.set(@intCast(i));
            continue;
        }
        var wm = m.write;
        while (wm != 0) {
            const bit: u7 = @intCast(@ctz(wm));
            wm &= wm - 1;
            writers_of_slot[bit].set(@intCast(i));
        }
    }
}

fn build_stubborn_plan(
    gpa: std.mem.Allocator,
    ec: EvalCtx,
    slots: *const SlotTable,
    act_groups: []const PinsGroup,
    masks: []const ActionMask,
    act_inv: []const bool,
) error{OutOfMemory}!PorPlan {
    const n = masks.len;
    assert(n >= 2);
    assert(n <= max_por_actions);
    var inv_any = false;
    for (act_inv) |v| if (v) {
        inv_any = true;
    };
    if (!inv_any) return PorPlan.ineligible("all action components are visible to invariants");
    var writers_of_slot: [max_por_slots]ActSet = @splat(ActSet.empty);
    var non_closed: ActSet = .empty;
    collect_writers_of_slots(masks, &writers_of_slot, &non_closed);
    const dep = try gpa.alloc(ActSet, n);
    errdefer gpa.free(dep);
    const read_writers = try gpa.alloc(ActSet, n);
    errdefer gpa.free(read_writers);
    populate_dep_and_rw(masks, &writers_of_slot, non_closed, dep, read_writers);
    var guards = try por_guards.extract_all_guards(
        gpa,
        ec,
        slots,
        act_groups,
        masks,
        &writers_of_slot,
        non_closed,
    );
    errdefer guards.deinit(gpa);
    var seed_buf: [max_por_actions]u16 = undefined;
    var n_seeds: usize = 0;
    for (0..n) |i| {
        if (!act_inv[i]) continue;
        if (seed_can_prune(@intCast(i), dep, act_inv, guards.action_guards)) {
            seed_buf[n_seeds] = @intCast(i);
            n_seeds += 1;
        }
    }
    if (n_seeds == 0) {
        guards.deinit(gpa);
        gpa.free(read_writers);
        gpa.free(dep);
        return PorPlan.ineligible("all actions belong to a single component");
    }
    sort_seeds_by_dep(seed_buf[0..n_seeds], dep);
    const seeds = try gpa.dupe(u16, seed_buf[0..n_seeds]);
    errdefer gpa.free(seeds);
    const inv_copy = try gpa.dupe(bool, act_inv);
    errdefer gpa.free(inv_copy);
    const mono_copy = try gpa.alloc(bool, n);
    for (masks, 0..) |m, i| mono_copy[i] = m.mono_read != 0;
    return .{
        .eligible = true,
        .mode = .stubborn,
        .n_acts = @intCast(n),
        .slot_count = slots.total_slots,
        .dep = dep,
        .read_writers = read_writers,
        .action_invisible = inv_copy,
        .action_has_mono_read = mono_copy,
        .stubborn_seeds = seeds,
        .guards = guards,
    };
}

fn populate_dep_and_rw(
    masks: []const ActionMask,
    writers_of_slot: *const [max_por_slots]ActSet,
    non_closed: ActSet,
    dep: []ActSet,
    read_writers: []ActSet,
) void {
    const n = masks.len;
    assert(dep.len == n);
    assert(read_writers.len == n);
    for (0..n) |i| {
        var d: ActSet = .empty;
        for (0..n) |j| {
            if (i == j) continue;
            if (actions_dependent(masks[i], masks[j])) d.set(@intCast(j));
        }
        dep[i] = d;
        var rw = non_closed;
        var rm = masks[i].read;
        while (rm != 0) {
            const bit: u7 = @intCast(@ctz(rm));
            rm &= rm - 1;
            rw.union_with(writers_of_slot[bit]);
        }
        read_writers[i] = rw;
    }
}

fn seed_can_prune(
    seed: u16,
    dep: []const ActSet,
    act_inv: []const bool,
    ags: []const por_types.ActionGuards,
) bool {
    const n = dep.len;
    assert(seed < n);
    assert(n == act_inv.len);
    assert(n == ags.len);
    var t_set: ActSet = .empty;
    var work: ActSet = .empty;
    t_set.set(seed);
    work.set(seed);
    var steps: u32 = 0;
    while (work.pop_first()) |x| : (steps += 1) {
        assert(steps < max_por_actions);
        if (x != seed and ags[x].has_guards) continue;
        if (!act_inv[x]) return false;
        const fresh = dep[x].diff(t_set);
        t_set.union_with(fresh);
        work.union_with(fresh);
    }
    return t_set.count() < n;
}

fn sort_seeds_by_dep(seeds: []u16, dep: []const ActSet) void {
    assert(seeds.len >= 1);
    assert(dep.len <= max_por_actions);
    var i: usize = 1;
    while (i < seeds.len) : (i += 1) {
        const key = seeds[i];
        const kd = dep[key].count();
        var j = i;
        while (j > 0 and dep[seeds[j - 1]].count() > kd) : (j -= 1) {
            seeds[j] = seeds[j - 1];
        }
        seeds[j] = key;
    }
}
