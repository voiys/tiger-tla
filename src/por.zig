//! Certified Mode B (`--por`) Partial-Order Reduction planner and trace verifier.
//!
//! Computes global connected components over a conservative static dependence graph refined with
//! constant-key map/record slots (`u128` bitmasks, up to 128 virtual slots). A component `C` is
//! eligible as a Peled ample set iff:
//!   - C0: at runtime, `C` produces at least one successor from `s`.
//!   - C1: `C` is a complete connected component of the dependence graph (disjoint from all other
//!         actions in read/write masks, so no action outside `C` can ever enable, disable, or
//!         fail to commute with any action in `C`).
//!   - C2: `W(C) & R(Invariants) == 0` (every action in `C` is invisible to every invariant).
//!   - C3: checked at runtime in `general_bfs.zig` via the strict BFS depth proviso (every
//!         successor of `C` is strictly absent from the frozen visited prefix `V_{<= d}`).
//!
//! Analyzes `core_ir.CoreModel` produced by read-only `core_desugar.desugar_model`; never mutates
//! `env.cells`, `env.scopes`, or `env.pool`. Zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_desugar = @import("core_desugar.zig");
const core_ir = @import("core_ir.zig");
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const types = @import("types.zig");
const ModelEnv = eval.ModelEnv;

const por_analyzer = @import("por_analyzer.zig");
const por_domains = @import("por_domains.zig");
const por_domains_infer = @import("por_domains_infer.zig");
const por_types = @import("por_types.zig");
const por_verify = @import("por_verify.zig");

pub const max_por_actions = por_types.max_por_actions;
pub const max_por_slots = por_types.max_por_slots;
pub const max_por_vars = por_types.max_por_vars;
pub const verify_counterexample_trace = por_verify.verify_counterexample_trace;

const ActionMask = por_types.ActionMask;
const Analyzer = por_analyzer.Analyzer;
const CoreModel = core_ir.CoreModel;
const EvalCtx = por_domains.EvalCtx;
const PinsGroup = core_ir.PinsGroup;
const SlotTable = por_types.SlotTable;
const empty_var_domains = por_types.empty_var_domains;
const infer_var_domains = por_domains_infer.infer_var_domains;

pub const Component = struct {
    start: u16,
    len: u16,
    write_mask: u128,
    invisible: bool,
};

pub const PorPlan = struct {
    eligible: bool = false,
    fallback_reason: ?[]const u8 = null,
    comp_actions: []const u16 = &.{},
    components: []const Component = &.{},
    ample_order: []const u16 = &.{},
    slot_count: u16 = 0,

    pub const empty: PorPlan = .{};

    pub fn active(self: *const PorPlan) bool {
        assert(!self.eligible or self.ample_order.len > 0);
        assert(!self.eligible or self.components.len >= 2);
        return self.eligible;
    }

    pub fn deinit(self: *PorPlan, gpa: std.mem.Allocator) void {
        assert(!self.eligible or self.comp_actions.len >= 2);
        assert(self.ample_order.len <= self.components.len);
        if (self.comp_actions.len > 0) gpa.free(self.comp_actions);
        if (self.components.len > 0) gpa.free(self.components);
        if (self.ample_order.len > 0) gpa.free(self.ample_order);
        self.* = .empty;
    }

    pub fn component_actions(self: *const PorPlan, comp_idx: u16) []const u16 {
        assert(self.eligible);
        assert(comp_idx < self.components.len);
        const c = self.components[comp_idx];
        const start: usize = c.start;
        const end: usize = start + c.len;
        assert(end <= self.comp_actions.len);
        return self.comp_actions[start..end];
    }

    pub fn ineligible(reason: []const u8) PorPlan {
        assert(reason.len > 0);
        assert(reason.len < 256);
        return .{ .eligible = false, .fallback_reason = reason };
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
        var inv_read_mask: u128 = 0;
        if (try analyze_invariants(ec, &slots, &inv_read_mask)) |reason| {
            return ineligible(reason);
        }
        var act_masks: [max_por_actions]ActionMask = undefined;
        if (try analyze_actions(ec, env, &slots, act_groups[0..n_acts], act_masks[0..n_acts])) |r| {
            return ineligible(r);
        }
        return build_components(gpa, act_masks[0..n_acts], inv_read_mask, slots.total_slots);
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
    inv_read_mask: *u128,
) error{OutOfMemory}!?[]const u8 {
    assert(slots.n_vars == ec.model.var_count);
    assert(inv_read_mask.* == 0);
    const ed = &empty_var_domains;
    for (ec.model.groups) |g| {
        if (g.kind != .invariant) continue;
        const res = try Analyzer.run(ec, slots, g.root, false, false, ed);
        if (res.has_enabled) return "ENABLED operator present in invariant";
        if (!res.closed or g.impure or !pins_covered(slots, g, res)) {
            return "invariant masks not statically closed";
        }
        inv_read_mask.* |= res.read;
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
        }
        if (m.closed) closed_count += 1;
        out[i] = m;
    }
    if (closed_count < 2) return "fewer than 2 actions with closed masks";
    return null;
}

// ==================================================================== dependence & components

fn actions_dependent(a: ActionMask, b: ActionMask) bool {
    assert(!a.has_enabled);
    assert(!b.has_enabled);
    if (!a.closed or !b.closed) return true;
    // A closed total pure-stuttering action (W == 0, every variable UNCHANGED on every branch,
    // no fallible ops; e.g. PlusCal Terminating) only emits self-loops s -> s and cannot fail,
    // so no shortest path to any safety violation, deadlock, or runtime error depends on it.
    if (a.pure_stutter or b.pure_stutter) return false;
    const a_rw = a.read | a.write;
    const b_rw = b.read | b.write;
    return ((a.write & b_rw) != 0) or ((b.write & a_rw) != 0);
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

fn build_components(
    gpa: std.mem.Allocator,
    masks: []const ActionMask,
    inv_read_mask: u128,
    slot_count: u16,
) error{OutOfMemory}!PorPlan {
    const n = masks.len;
    assert(n >= 2);
    assert(n <= max_por_actions);
    assert(slot_count >= 1);
    assert(slot_count <= max_por_slots);
    var parent: [max_por_actions]u16 = undefined;
    var rank: [max_por_actions]u8 = @splat(0);
    for (0..n) |i| parent[i] = @intCast(i);
    for (0..n) |i| {
        var j = i + 1;
        while (j < n) : (j += 1) {
            if (actions_dependent(masks[i], masks[j])) {
                uf_union(&parent, &rank, @intCast(i), @intCast(j));
            }
        }
    }
    var root_to_comp: [max_por_actions]u16 = @splat(invalid_u16);
    var comp_counts: [max_por_actions]u16 = @splat(0);
    var comp_writes: [max_por_actions]u128 = @splat(0);
    var comp_closed: [max_por_actions]bool = @splat(true);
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
        if (!masks[i].closed) comp_closed[cid] = false;
    }
    if (num_comps < 2) return PorPlan.ineligible("all actions belong to a single component");
    return finalize_plan(
        gpa,
        masks,
        &parent,
        &root_to_comp,
        comp_counts[0..num_comps],
        comp_writes[0..num_comps],
        comp_closed[0..num_comps],
        inv_read_mask,
        slot_count,
    );
}

const invalid_u16: u16 = std.math.maxInt(u16);

fn finalize_plan(
    gpa: std.mem.Allocator,
    masks: []const ActionMask,
    parent: *[max_por_actions]u16,
    root_to_comp: *const [max_por_actions]u16,
    comp_counts: []const u16,
    comp_writes: []const u128,
    comp_closed: []const bool,
    inv_read_mask: u128,
    slot_count: u16,
) error{OutOfMemory}!PorPlan {
    const n = masks.len;
    const num_comps = comp_counts.len;
    assert(num_comps >= 2);
    assert(num_comps <= n);
    assert(n <= max_por_actions);
    var inv_count: usize = 0;
    for (0..num_comps) |c| {
        const is_inv = comp_closed[c] and comp_writes[c] != 0 and
            (comp_writes[c] & inv_read_mask) == 0 and comp_counts[c] < n;
        if (is_inv) inv_count += 1;
    }
    if (inv_count == 0) {
        return PorPlan.ineligible("all action components are visible to invariants");
    }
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
        const is_inv = comp_closed[c] and comp_writes[c] != 0 and
            (comp_writes[c] & inv_read_mask) == 0 and comp_counts[c] < n;
        components[c] = .{
            .start = offset,
            .len = comp_counts[c],
            .write_mask = comp_writes[c],
            .invisible = is_inv,
        };
        cursors[c] = offset;
        offset += comp_counts[c];
        if (is_inv) {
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
        .fallback_reason = null,
        .comp_actions = comp_actions,
        .components = components,
        .ample_order = ample_order,
        .slot_count = slot_count,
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
