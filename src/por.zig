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
//! Zero runtime recursion: all AST walks and Union-Find operations use bounded iterative loops.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const eval = @import("eval.zig");
const types = @import("types.zig");

const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

pub const max_por_actions: usize = 256;
pub const max_por_slots: usize = 128;
pub const max_por_vars: u32 = 64;

const max_inline_depth: u8 = 8;
const max_work_items: usize = 256;
const max_bound_names: usize = 64;
const max_branch_depth: usize = 32;
const max_walk_steps: u32 = 4096;

comptime {
    assert(max_por_vars <= max_por_slots);
    assert(max_por_slots == @bitSizeOf(u128));
    assert(max_por_actions <= std.math.maxInt(u16));
}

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

    /// Builds a certified Mode B POR plan from a frozen `ModelEnv`, or returns an ineligible plan
    /// with a static explanation string so the caller falls back cleanly to Mode A.
    pub fn build(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
    ) error{OutOfMemory}!PorPlan {
        assert(env.frozen);
        assert(env.pool.consistent());
        if (precheck_ineligible(env, opts)) |reason| return ineligible(reason);
        defer env.reset_scratch();
        var slots = SlotTable.init(env.var_count());
        if (try discover_slots(env, &slots)) |reason| return ineligible(reason);
        var inv_read_mask: u128 = 0;
        if (try analyze_invariants(env, &slots, &inv_read_mask)) |reason| {
            return ineligible(reason);
        }
        var act_masks: [max_por_actions]ActionMask = undefined;
        const n_acts = env.actions.items.len;
        if (try analyze_actions(env, &slots, act_masks[0..n_acts])) |reason| {
            return ineligible(reason);
        }
        return build_components(gpa, act_masks[0..n_acts], inv_read_mask, slots.total_slots);
    }
};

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

// ==================================================================== virtual key slots

const KeySlot = struct {
    var_idx: u8,
    key: ValueId,
};

const SlotTable = struct {
    n_vars: u32,
    total_slots: u16,
    extra_count: u16 = 0,
    extra_keys: [max_por_slots]KeySlot = undefined,
    var_all_mask: [max_por_vars]u128 = @splat(0),

    fn init(n_vars: u32) SlotTable {
        assert(n_vars >= 1 and n_vars <= max_por_vars);
        var st: SlotTable = .{
            .n_vars = n_vars,
            .total_slots = @intCast(n_vars),
        };
        for (0..n_vars) |v| {
            st.var_all_mask[v] = @as(u128, 1) << @intCast(v);
        }
        assert(st.total_slots == n_vars);
        return st;
    }

    fn slot_bit(slot: u16) u128 {
        assert(slot < max_por_slots);
        const bit = @as(u128, 1) << @intCast(slot);
        assert(bit != 0);
        return bit;
    }

    fn find_slot(self: *const SlotTable, pool: *value.ValuePool, vi: u32, key: ValueId) ?u16 {
        assert(vi < self.n_vars);
        assert(key != none);
        const err_len = pool.err_msg.items.len;
        var i: u16 = 0;
        while (i < self.extra_count) : (i += 1) {
            const ks = self.extra_keys[i];
            if (ks.var_idx != vi) continue;
            const eq = pool.value_eq(ks.key, key) catch {
                pool.restore_err_len(err_len);
                continue;
            };
            if (eq) return @as(u16, @intCast(self.n_vars)) + i;
        }
        return null;
    }

    fn register_key(self: *SlotTable, pool: *value.ValuePool, vi: u32, key: ValueId) void {
        assert(vi < self.n_vars);
        assert(key != none);
        if (self.find_slot(pool, vi, key) != null) return;
        if (self.total_slots >= max_por_slots) return;
        const slot = self.total_slots;
        self.extra_keys[self.extra_count] = .{ .var_idx = @intCast(vi), .key = key };
        self.extra_count += 1;
        self.total_slots += 1;
        self.var_all_mask[vi] |= slot_bit(slot);
    }

    fn key_mask(self: *const SlotTable, pool: *value.ValuePool, vi: u32, key: ValueId) u128 {
        assert(vi < self.n_vars);
        assert(key != none);
        if (self.find_slot(pool, vi, key)) |slot| return slot_bit(slot);
        return self.var_all_mask[vi];
    }
};

// ==================================================================== iterative AST analyzer

const ActionMask = struct {
    read: u128 = 0,
    write: u128 = 0,
    closed: bool = true,
    has_enabled: bool = false,
    pure_stutter: bool = false,
};

const WorkKind = enum(u8) {
    expr,
    action,
    unchanged,
    pop_bound,
    pop_depth,
    branch_next,
    branch_end,
};

const WorkItem = struct {
    kind: WorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    count: u16 = 0,
};

const BranchFrame = struct {
    base: u64,
    merged: u64,
    unch_base: u64,
    unch_inter: u64,
    unch_first: bool,
};

const DomainKind = enum(u8) { none, fcn_set, rec_fields };

const VarDomain = struct {
    kind: DomainKind = .none,
    keys: ValueId = none,
};

const empty_var_domains: [max_por_vars]VarDomain = @splat(VarDomain{});

/// Binding-scope, variable-resolution and EXCEPT-walk primitives shared by the POR `Analyzer`
/// and `general_ir.MaskAnalyzer`. `Self` provides `env`, `work`/`wsp`, `bound`/`bound_is_thunk`/
/// `bsp`, and `mark_opaque`; a `bound_dom` field opts into per-name domain tracking
/// (`bound_dom_for_node`, `push_bound_names_doms`).
pub const ScopeOps = struct {
    pub fn bound_thunk(self: anytype, name: StrId) ?bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_is_thunk[k];
        }
        return null;
    }

    pub fn is_bound(self: anytype, name: StrId) bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        return self.bound_thunk(name) != null;
    }

    pub fn resolve_var(self: anytype, name: StrId, alias: StrId, env: u32) ?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        var cur_name = name;
        var cur_alias = alias;
        var cur_env = env;
        var hop: u32 = 0;
        while (hop < 16) : (hop += 1) {
            if (cur_alias == invalid and self.is_bound(cur_name)) return null;
            const res = self.env.resolve_ref(cur_name, cur_alias, cur_env, &.{}) catch {
                return null;
            };
            if (res.kind == .sym and res.sym.kind == .variable) {
                return self.env.var_index.get(res.name);
            }
            if (res.kind == .expr) {
                const e = self.env.node(res.node);
                if (e == .ident) {
                    cur_name = e.ident.name;
                    cur_alias = e.ident.module_alias;
                    cur_env = res.env;
                    continue;
                }
            }
            return null;
        }
        return null;
    }

    pub fn as_primed_var(self: anytype, n: NodeId, env: u32) ?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        return self.resolve_var(ie.ident.name, ie.ident.module_alias, env);
    }

    pub fn step_except(
        self: anytype,
        base: NodeId,
        updates_r: ast.RangeSlice,
        env: u32,
        primed: bool,
    ) void {
        assert(base != invalid);
        assert(env < self.env.cells.items.len);
        self.push(.{ .kind = .expr, .node = base, .env = env, .primed = primed });
        const ups_store = &self.env.store.except_updates;
        const ups = AstStore.get_slice(ast.ExceptUpdate, ups_store, updates_r);
        for (ups) |up| {
            self.push(.{ .kind = .expr, .node = up.value, .env = env, .primed = primed });
            const path = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                up.path,
            );
            for (path) |pe| {
                if (!pe.is_field) {
                    self.push(
                        .{ .kind = .expr, .node = pe.key_node, .env = env, .primed = primed },
                    );
                }
            }
        }
    }

    pub fn push_bound_names(self: anytype, names: []const StrId, is_thunk: bool) bool {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        const has_doms = @hasField(Self, "bound_dom");
        assert(self.bsp <= self.bound.len);
        assert(names.len <= std.math.maxInt(u16));
        if (self.bsp + names.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.mark_opaque();
            return false;
        }
        for (names) |nm| {
            self.bound[self.bsp] = nm;
            self.bound_is_thunk[self.bsp] = is_thunk;
            if (comptime has_doms) self.bound_dom[self.bsp] = none;
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    pub fn step_quant(
        self: anytype,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        const has_doms = @hasField(Self, "bound_dom");
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var names_buf: [32]StrId = undefined;
        var doms_buf: [32]ValueId = undefined;
        var nc: usize = 0;
        for (bs) |b| {
            const nms = self.env.str_ids(b.names);
            if (nc + nms.len > names_buf.len) {
                self.mark_opaque();
                return;
            }
            if (comptime has_doms) {
                const bdom = self.bound_dom_for_node(b, env, names_buf[0..nc]);
                @memset(doms_buf[nc .. nc + nms.len], bdom);
            }
            @memcpy(names_buf[nc .. nc + nms.len], nms);
            nc += nms.len;
        }
        const pushed = if (comptime has_doms)
            self.push_bound_names_doms(names_buf[0..nc], doms_buf[0..nc])
        else
            self.push_bound_names(names_buf[0..nc], false);
        if (pushed) {
            self.push(.{
                .kind = if (is_action) .action else .expr,
                .node = body,
                .env = env,
                .primed = primed,
            });
        }
        for (bs) |b| {
            if (b.set_node != invalid) {
                self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
            }
        }
    }

    pub fn step_single_bound(
        self: anytype,
        b: ast.Bound,
        body: NodeId,
        env: u32,
        primed: bool,
    ) void {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        const has_doms = @hasField(Self, "bound_dom");
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const nms = self.env.str_ids(b.names);
        var doms_buf: [32]ValueId = undefined;
        const pushed = if (comptime has_doms) blk: {
            if (nms.len > doms_buf.len) break :blk self.push_bound_names(nms, false);
            @memset(doms_buf[0..nms.len], self.bound_dom_for_node(b, env, &.{}));
            break :blk self.push_bound_names_doms(nms, doms_buf[0..nms.len]);
        } else self.push_bound_names(nms, false);
        if (pushed) self.push(.{ .kind = .expr, .node = body, .env = env, .primed = primed });
        if (b.set_node != invalid) {
            self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
        }
    }
};

const Analyzer = struct {
    env: *ModelEnv,
    slots: *SlotTable,
    discover_only: bool,
    var_domains: *const [max_por_vars]VarDomain = &empty_var_domains,
    work: [max_work_items]WorkItem = undefined,
    wsp: usize = 0,
    bound: [max_bound_names]StrId = undefined,
    bound_is_thunk: [max_bound_names]bool = undefined,
    bound_dom: [max_bound_names]ValueId = undefined,
    bsp: usize = 0,
    branches: [max_branch_depth]BranchFrame = undefined,
    brsp: usize = 0,
    conj_touched: u64 = 0,
    conj_unchanged: u64 = 0,
    depth: u8 = 0,
    read_cur: u128 = 0,
    read_nxt: u128 = 0,
    write: u128 = 0,
    closed: bool = true,
    has_enabled: bool = false,
    has_fallible_op: bool = false,

    const bound_thunk = ScopeOps.bound_thunk;
    const is_bound = ScopeOps.is_bound;
    const resolve_var = ScopeOps.resolve_var;
    const as_primed_var = ScopeOps.as_primed_var;
    const step_except = ScopeOps.step_except;
    const push_bound_names = ScopeOps.push_bound_names;
    const step_quant = ScopeOps.step_quant;
    const step_single_bound = ScopeOps.step_single_bound;

    fn push(self: *Analyzer, w: WorkItem) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        if (self.wsp >= self.work.len) return self.mark_opaque();
        self.work[self.wsp] = w;
        self.wsp += 1;
    }

    fn mark_opaque(self: *Analyzer) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        self.closed = false;
    }

    fn run(
        env: *ModelEnv,
        slots: *SlotTable,
        root: NodeId,
        root_env: u32,
        is_action: bool,
        discover_only: bool,
        var_domains: *const [max_por_vars]VarDomain,
    ) ActionMask {
        assert(root != invalid);
        assert(root_env < env.cells.items.len);
        var a: Analyzer = .{
            .env = env,
            .slots = slots,
            .discover_only = discover_only,
            .var_domains = var_domains,
        };
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        a.push(.{
            .kind = if (is_action) .action else .expr,
            .node = root,
            .env = root_env,
        });
        var steps: u32 = 0;
        while (a.wsp > 0 and steps < max_walk_steps) : (steps += 1) {
            a.wsp -= 1;
            const w = a.work[a.wsp];
            switch (w.kind) {
                .pop_bound => a.bsp -= w.count,
                .pop_depth => a.depth -= 1,
                .branch_next => a.step_branch_next(),
                .branch_end => a.step_branch_end(),
                .unchanged => a.step_unchanged(w.node, w.env),
                .action => a.step_action(w.node, w.env),
                .expr => a.step_expr(w.node, w.env, w.primed),
            }
        }
        if (a.wsp > 0 or a.brsp > 0) a.closed = false;
        const all_vars: u64 = if (slots.n_vars == max_por_vars)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(slots.n_vars)) - 1;
        const total_write = a.write | a.read_nxt;
        const pure_stutter = is_action and a.closed and total_write == 0 and
            !a.has_fallible_op and a.conj_unchanged == all_vars;
        return .{
            .read = a.read_cur | a.read_nxt,
            .write = total_write,
            .closed = a.closed,
            .has_enabled = a.has_enabled,
            .pure_stutter = pure_stutter,
        };
    }

    fn begin_branch(self: *Analyzer) bool {
        assert(self.brsp <= self.branches.len);
        assert(self.wsp <= self.work.len);
        if (self.brsp >= self.branches.len or self.wsp + 1 >= self.work.len) {
            self.closed = false;
            return false;
        }
        self.branches[self.brsp] = .{
            .base = self.conj_touched,
            .merged = self.conj_touched,
            .unch_base = self.conj_unchanged,
            .unch_inter = std.math.maxInt(u64),
            .unch_first = true,
        };
        self.brsp += 1;
        self.push(.{ .kind = .branch_end });
        return true;
    }

    fn step_branch_next(self: *Analyzer) void {
        assert(self.brsp > 0);
        assert(self.brsp <= self.branches.len);
        const top = &self.branches[self.brsp - 1];
        top.merged |= self.conj_touched;
        self.conj_touched = top.base;
        if (top.unch_first) {
            top.unch_inter = self.conj_unchanged;
            top.unch_first = false;
        } else {
            top.unch_inter &= self.conj_unchanged;
        }
        self.conj_unchanged = top.unch_base;
    }

    fn step_branch_end(self: *Analyzer) void {
        assert(self.brsp > 0);
        assert(self.brsp <= self.branches.len);
        self.brsp -= 1;
        const top = self.branches[self.brsp];
        self.conj_touched = top.merged | self.conj_touched;
        self.conj_unchanged = if (top.unch_first)
            self.conj_unchanged
        else
            top.unch_inter & self.conj_unchanged;
    }

    fn bound_dom_of(self: *const Analyzer, name: StrId) ValueId {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_dom[k];
        }
        return none;
    }

    fn bound_arg_domain(self: *const Analyzer, node: NodeId, env_id: u32) ValueId {
        assert(node != invalid);
        assert(env_id < self.env.cells.items.len);
        const e = self.env.node(node);
        if (e == .ident and e.ident.module_alias == invalid) {
            return self.bound_dom_of(e.ident.name);
        }
        return none;
    }

    fn push_bound_names_doms(
        self: *Analyzer,
        names: []const StrId,
        doms: []const ValueId,
    ) bool {
        assert(names.len == doms.len);
        assert(self.bsp <= self.bound.len);
        if (self.bsp + names.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.closed = false;
            return false;
        }
        for (names, doms) |nm, d| {
            self.bound[self.bsp] = nm;
            self.bound_is_thunk[self.bsp] = false;
            self.bound_dom[self.bsp] = d;
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    fn mark_var_read(self: *Analyzer, vi: u32, primed: bool) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        if (primed) self.read_nxt |= mask else self.read_cur |= mask;
    }

    fn mark_var_write(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        self.write |= self.slots.var_all_mask[vi];
    }

    fn mark_var_full_rw(self: *Analyzer, vi: u32) void {
        assert(vi < self.slots.n_vars);
        assert(self.wsp <= self.work.len);
        const mask = self.slots.var_all_mask[vi];
        self.read_cur |= mask;
        self.write |= mask;
    }

    fn touch_nxt_var(self: *Analyzer, vi: u32) bool {
        assert(vi < self.slots.n_vars);
        assert(vi < max_por_vars);
        const bit = @as(u64, 1) << @intCast(vi);
        const overlap = (self.conj_touched & bit) != 0;
        self.conj_touched |= bit;
        return overlap;
    }

    fn step_unchanged(self: *Analyzer, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e == .op and e.op.kind == .tuple) {
            const args = self.env.node_ids(e.op.args);
            var k = args.len;
            while (k > 0) {
                k -= 1;
                self.push(.{ .kind = .unchanged, .node = args[k], .env = env });
            }
            return;
        }
        if (e == .ident) {
            if (self.resolve_var(e.ident.name, e.ident.module_alias, env)) |vi| {
                if (self.touch_nxt_var(vi)) {
                    self.mark_var_full_rw(vi);
                } else {
                    self.conj_unchanged |= @as(u64, 1) << @intCast(vi);
                }
                return;
            }
        }
        if ((e == .ident or e == .apply) and self.depth < max_inline_depth and self.bsp == 0) {
            const exp = self.env.expand_goal(n, env) catch {
                self.closed = false;
                return;
            };
            if (exp) |ex| {
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .unchanged, .node = ex.node, .env = ex.env });
                return;
            }
        }
        self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
        self.push(.{ .kind = .expr, .node = n, .env = env, .primed = true });
    }

    fn step_action(self: *Analyzer, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .op => |o| self.step_action_op(n, o.kind, self.env.node_ids(o.args), env),
            .if_expr => |i| {
                if (!self.begin_branch()) return;
                self.push(.{ .kind = .action, .node = i.else_br, .env = env });
                self.push(.{ .kind = .branch_next });
                self.push(.{ .kind = .action, .node = i.then_br, .env = env });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = false });
            },
            .case_expr => |c| self.step_action_case(c, env),
            .label => |lb| self.push(.{ .kind = .action, .node = lb.body, .env = env }),
            .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, true, false),
            .quant => |q| self.step_quant(q.bounds, q.body, env, !q.is_forall, false),
            .ident, .apply => {
                if (self.try_expand_call(n, env, true)) return;
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
            else => {
                self.closed = false;
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
        }
    }

    fn step_action_case(self: *Analyzer, c: anytype, env: u32) void {
        assert(env < self.env.cells.items.len);
        const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
        assert(arms.len <= std.math.maxInt(u32));
        if (!self.begin_branch()) return;
        var has_branch = false;
        if (c.other != invalid) {
            self.push(.{ .kind = .action, .node = c.other, .env = env });
            has_branch = true;
        } else {
            self.has_fallible_op = true;
        }
        var k = arms.len;
        while (k > 0) {
            k -= 1;
            if (has_branch) self.push(.{ .kind = .branch_next });
            self.push(.{ .kind = .action, .node = arms[k].body, .env = env });
            self.push(.{ .kind = .expr, .node = arms[k].guard, .env = env, .primed = false });
            has_branch = true;
        }
    }

    fn step_action_op(
        self: *Analyzer,
        n: NodeId,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
    ) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (kind) {
            .and_op, .conj_list => {
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    self.push(.{ .kind = .action, .node = args[k], .env = env });
                }
            },
            .or_op, .disj_list => {
                if (args.len == 0) return;
                if (!self.begin_branch()) return;
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    if (k + 1 < args.len) self.push(.{ .kind = .branch_next });
                    self.push(.{ .kind = .action, .node = args[k], .env = env });
                }
            },
            .imp => {
                self.has_fallible_op = true;
                self.push(.{ .kind = .action, .node = args[1], .env = env });
                self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            },
            .unchanged => self.push(.{ .kind = .unchanged, .node = args[0], .env = env }),
            .box_act, .angle_act => {
                self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
                self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = true });
                self.push(.{ .kind = .action, .node = args[0], .env = env });
            },
            .enabled => {
                self.has_enabled = true;
                self.closed = false;
            },
            .eq => self.step_action_eq(n, args, env),
            .in_set, .subseteq => {
                if (self.as_primed_var(args[0], env)) |vi| {
                    if (self.touch_nxt_var(vi)) {
                        self.mark_var_full_rw(vi);
                    } else {
                        self.mark_var_write(vi);
                    }
                    self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
                    return;
                }
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
            else => self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false }),
        }
    }

    fn step_action_eq(self: *Analyzer, n: NodeId, args: []const NodeId, env: u32) void {
        assert(n != invalid);
        assert(args.len == 2);
        const vi = self.as_primed_var(args[0], env) orelse {
            self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            return;
        };
        const rhs = self.env.node(args[1]);
        if (rhs == .ident) {
            if (self.resolve_var(rhs.ident.name, rhs.ident.module_alias, env)) |rvi| {
                if (rvi == vi) {
                    if (self.touch_nxt_var(vi)) {
                        self.mark_var_full_rw(vi);
                    } else {
                        self.conj_unchanged |= @as(u64, 1) << @intCast(vi);
                    }
                    return;
                }
            }
        }
        const overlap = self.touch_nxt_var(vi);
        if (overlap) {
            self.mark_var_full_rw(vi);
            self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
            return;
        }
        if (rhs == .except) {
            const base = self.env.node(rhs.except.base);
            if (base == .ident) {
                if (self.resolve_var(base.ident.name, base.ident.module_alias, env)) |bvi| {
                    if (bvi == vi) {
                        self.step_var_except_write(vi, rhs.except.updates, env);
                        return;
                    }
                }
            }
        }
        self.mark_var_write(vi);
        self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
    }

    fn step_var_except_write(
        self: *Analyzer,
        vi: u32,
        updates_r: ast.RangeSlice,
        env: u32,
    ) void {
        assert(vi < self.slots.n_vars);
        assert(env < self.env.cells.items.len);
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        if (ups.len == 0) {
            self.mark_var_full_rw(vi);
            return;
        }
        for (ups) |up| {
            self.push(.{ .kind = .expr, .node = up.value, .env = env, .primed = false });
            const path = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                up.path,
            );
            if (path.len == 0) {
                self.mark_var_full_rw(vi);
                continue;
            }
            self.record_except_head(vi, path[0], env);
            for (path[1..]) |pe| {
                if (!pe.is_field) {
                    self.push(.{ .kind = .expr, .node = pe.key_node, .env = env, .primed = false });
                }
            }
        }
    }

    fn record_except_head(
        self: *Analyzer,
        vi: u32,
        pe0: ast.ExceptPathElem,
        env: u32,
    ) void {
        assert(vi < self.slots.n_vars);
        assert(env < self.env.cells.items.len);
        const kval = if (pe0.is_field)
            self.env.pool.mk_str(pe0.field_name) catch null
        else
            self.eval_const_key(pe0.key_node, env);
        if (kval) |kv| {
            if (self.discover_only) {
                self.slots.register_key(&self.env.pool, vi, kv);
            } else {
                const mask = self.slots.key_mask(&self.env.pool, vi, kv);
                self.write |= mask;
                self.read_cur |= mask;
            }
            return;
        }
        self.mark_var_full_rw(vi);
        if (!pe0.is_field) {
            self.push(.{ .kind = .expr, .node = pe0.key_node, .env = env, .primed = false });
        }
    }

    fn try_expand_call(self: *Analyzer, n: NodeId, env: u32, is_action: bool) bool {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        if (self.bsp > 0) return false;
        if (self.depth >= max_inline_depth) {
            self.closed = false;
            return true;
        }
        const name, const alias, const args_r = switch (self.env.node(n)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return false,
        };
        const args = self.env.node_ids(args_r);
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            self.closed = false;
            return true;
        };
        if (res.kind == .builtin) return false;
        if (res.kind == .sym and res.sym.kind == .def) {
            const d = res.sym.id;
            if (self.env.def_of(d).is_recursive or self.env.def_impure.items[d]) {
                self.closed = false;
                return true;
            }
        }
        const exp = self.env.expand_goal(n, env) catch {
            self.closed = false;
            return true;
        };
        if (exp) |ex| {
            if (ex.def != invalid and
                (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
            {
                self.closed = false;
                return true;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{
                .kind = if (is_action) .action else .expr,
                .node = ex.node,
                .env = ex.env,
                .primed = false,
            });
            return true;
        }
        return false;
    }

    fn step_expr(self: *Analyzer, n: NodeId, env: u32, primed: bool) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |i| {
                if (!primed and self.try_expand_call(n, env, false)) return;
                self.step_ref(i.name, i.module_alias, &.{}, env, primed);
            },
            .apply => |a| {
                if (!primed and self.try_expand_call(n, env, false)) return;
                self.step_ref(a.op_name, a.module_alias, self.env.node_ids(a.args), env, primed);
            },
            .op => |o| self.step_expr_op(o.kind, self.env.node_ids(o.args), env, primed),
            .fcn_apply => |fa| self.step_fcn_apply(fa.fcn, self.env.node_ids(fa.args), env, primed),
            .field_access => |fa| self.step_field_access(fa.rec, fa.field, env, primed),
            .if_expr => |i| {
                self.push(.{ .kind = .expr, .node = i.else_br, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = i.then_br, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = primed });
            },
            .case_expr => |c| {
                if (c.other != invalid) {
                    self.push(.{ .kind = .expr, .node = c.other, .env = env, .primed = primed });
                } else {
                    self.has_fallible_op = true;
                }
                const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
                for (arms) |arm| {
                    self.push(.{ .kind = .expr, .node = arm.body, .env = env, .primed = primed });
                    self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = primed });
                }
            },
            .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, false, primed),
            .quant => |q| self.step_quant(q.bounds, q.body, env, false, primed),
            .choose => |c| {
                self.has_fallible_op = true;
                self.step_single_bound(c.bound, c.body, env, primed);
            },
            .set_filter => |sf| self.step_single_bound(sf.bound, sf.pred, env, primed),
            .set_map => |sm| self.step_quant(sm.bounds, sm.elem, env, false, primed),
            .fcn_def => |fd| {
                if (fd.rec_name != invalid) self.closed = false;
                self.step_quant(fd.bounds, fd.body, env, false, primed);
            },
            .record, .record_set => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                for (fds) |fd| {
                    self.push(.{ .kind = .expr, .node = fd.node, .env = env, .primed = primed });
                }
            },
            .except => |ex| self.step_except(ex.base, ex.updates, env, primed),
            .label => |lb| self.push(
                .{ .kind = .expr, .node = lb.body, .env = env, .primed = primed },
            ),
            .apply_expr, .lambda, .subexpr, .temporal_quant => self.closed = false,
        }
    }

    fn is_key_in_var_domain(self: *Analyzer, arg: NodeId, env: u32, key_set: ValueId) bool {
        assert(arg != invalid);
        assert(key_set != none);
        if (self.eval_const_key(arg, env)) |kv| {
            return set_contains_val(&self.env.pool, key_set, kv);
        }
        const bdom = self.bound_arg_domain(arg, env);
        if (bdom != none) return is_set_subset(&self.env.pool, bdom, key_set);
        return false;
    }

    fn is_fcn_apply_total(
        self: *Analyzer,
        fcn: NodeId,
        args: []const NodeId,
        env: u32,
    ) bool {
        assert(fcn != invalid);
        assert(env < self.env.cells.items.len);
        if (args.len != 1) return false;
        const fn_expr = self.env.node(fcn);
        if (fn_expr == .ident) {
            if (self.resolve_var(fn_expr.ident.name, fn_expr.ident.module_alias, env)) |vi| {
                const vd = self.var_domains[vi];
                if (vd.kind != .fcn_set or vd.keys == none) return false;
                return self.is_key_in_var_domain(args[0], env, vd.keys);
            }
            if (fn_expr.ident.module_alias == invalid and self.is_bound(fn_expr.ident.name)) {
                return false;
            }
        } else if (self.expr_uses_bound(fcn)) {
            return false;
        }
        const cdom = eval_fcn_const_domain(self.env, fcn, env) orelse return false;
        if (cdom.kind != .fcn_set or cdom.keys == none) return false;
        return self.is_key_in_var_domain(args[0], env, cdom.keys);
    }

    fn is_field_access_total(
        self: *Analyzer,
        rec: NodeId,
        field: StrId,
        env: u32,
    ) bool {
        assert(rec != invalid);
        assert(field != invalid);
        const kv = self.env.pool.mk_str(field) catch return false;
        const rec_expr = self.env.node(rec);
        if (rec_expr == .ident) {
            if (self.resolve_var(rec_expr.ident.name, rec_expr.ident.module_alias, env)) |vi| {
                const vd = self.var_domains[vi];
                if (vd.kind != .rec_fields or vd.keys == none) return false;
                return set_contains_val(&self.env.pool, vd.keys, kv);
            }
            if (rec_expr.ident.module_alias == invalid and self.is_bound(rec_expr.ident.name)) {
                return false;
            }
        } else if (self.expr_uses_bound(rec)) {
            return false;
        }
        const cdom = eval_fcn_const_domain(self.env, rec, env) orelse return false;
        if (cdom.kind != .rec_fields or cdom.keys == none) return false;
        return set_contains_val(&self.env.pool, cdom.keys, kv);
    }

    fn step_fcn_apply(
        self: *Analyzer,
        fcn: NodeId,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(fcn != invalid);
        assert(env < self.env.cells.items.len);
        if (!self.is_fcn_apply_total(fcn, args, env)) {
            self.has_fallible_op = true;
        }
        if (args.len == 1) {
            const fn_expr = self.env.node(fcn);
            if (fn_expr == .ident) {
                if (self.resolve_var(fn_expr.ident.name, fn_expr.ident.module_alias, env)) |vi| {
                    if (self.eval_const_key(args[0], env)) |kv| {
                        if (self.discover_only) {
                            self.slots.register_key(&self.env.pool, vi, kv);
                        } else {
                            const mask = self.slots.key_mask(&self.env.pool, vi, kv);
                            if (primed) self.read_nxt |= mask else self.read_cur |= mask;
                        }
                        return;
                    }
                    self.mark_var_read(vi, primed);
                    self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = primed });
                    return;
                }
            }
        }
        self.push(.{ .kind = .expr, .node = fcn, .env = env, .primed = primed });
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    }

    fn step_field_access(
        self: *Analyzer,
        rec: NodeId,
        field: StrId,
        env: u32,
        primed: bool,
    ) void {
        assert(rec != invalid);
        assert(field != invalid);
        if (!self.is_field_access_total(rec, field, env)) {
            self.has_fallible_op = true;
        }
        const rec_expr = self.env.node(rec);
        if (rec_expr == .ident) {
            if (self.resolve_var(rec_expr.ident.name, rec_expr.ident.module_alias, env)) |vi| {
                const kv = self.env.pool.mk_str(field) catch {
                    self.mark_var_read(vi, primed);
                    return;
                };
                if (self.discover_only) {
                    self.slots.register_key(&self.env.pool, vi, kv);
                } else {
                    const mask = self.slots.key_mask(&self.env.pool, vi, kv);
                    if (primed) self.read_nxt |= mask else self.read_cur |= mask;
                }
                return;
            }
        }
        self.push(.{ .kind = .expr, .node = rec, .env = env, .primed = primed });
    }

    fn step_expr_op(
        self: *Analyzer,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(env < self.env.cells.items.len);
        assert(args.len <= std.math.maxInt(u32));
        if (kind == .prime) {
            if (primed) self.closed = false;
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
            return;
        }
        if (kind == .enabled) {
            self.has_enabled = true;
            self.closed = false;
            return;
        }
        if (kind == .unchanged) {
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
            return;
        }
        switch (kind) {
            .div_floor, .div_real, .mod_op, .pow_op => self.has_fallible_op = true,
            else => {},
        }
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    }

    fn step_let(
        self: *Analyzer,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        if (insts_r.len > 0) {
            self.closed = false;
            return;
        }
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        var names_buf: [32]StrId = undefined;
        if (dids.len > names_buf.len) {
            self.closed = false;
            return;
        }
        for (dids, 0..) |did, k| {
            const d = self.env.def_of(did);
            names_buf[k] = d.name;
            if (d.is_recursive or d.params.len > 0) self.closed = false;
        }
        if (!self.push_bound_names(names_buf[0..dids.len], true)) return;
        self.push(.{
            .kind = if (is_action) .action else .expr,
            .node = body,
            .env = env,
            .primed = primed,
        });
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.body != invalid) {
                self.push(.{ .kind = .expr, .node = d.body, .env = env, .primed = primed });
            }
        }
    }

    fn bound_dom_for_node(
        self: *Analyzer,
        b: ast.Bound,
        env: u32,
        prior_names: []const StrId,
    ) ValueId {
        assert(env < self.env.cells.items.len);
        assert(self.bsp <= self.bound.len);
        if (b.is_tuple or b.set_node == invalid or self.expr_uses_bound(b.set_node)) return none;
        if (node_mentions_any_name(self.env, b.set_node, prior_names)) return none;
        return eval_const_set(self.env, b.set_node, env) orelse none;
    }

    fn step_ref(
        self: *Analyzer,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
        if (alias == invalid) {
            if (self.bound_thunk(name)) |is_thunk| {
                if (primed and is_thunk) self.closed = false;
                return;
            }
        }
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            self.closed = false;
            return;
        };
        switch (res.kind) {
            .local => {
                const cell = self.env.cells.items[res.cell];
                if (cell.kind == .val) return;
                if (cell.kind == .thunk and self.depth < max_inline_depth) {
                    self.depth += 1;
                    self.push(.{ .kind = .pop_depth });
                    self.push(.{ .kind = .expr, .node = cell.a, .env = cell.b, .primed = primed });
                    return;
                }
                self.closed = false;
            },
            .value => {},
            .builtin => {
                const info = stdlib.table[res.builtin].info;
                if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
                if (info.kind != .constant) self.has_fallible_op = true;
            },
            .expr => {
                if (self.depth >= max_inline_depth) {
                    self.closed = false;
                    return;
                }
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .expr, .node = res.node, .env = res.env, .primed = primed });
            },
            .sym => self.step_sym(res, env, primed),
            else => self.closed = false,
        }
    }

    fn step_sym(self: *Analyzer, res: ModelEnv.Res, env: u32, primed: bool) void {
        assert(res.kind == .sym);
        assert(env < self.env.cells.items.len);
        switch (res.sym.kind) {
            .variable => {
                if (self.env.var_index.get(res.name)) |vi| {
                    self.mark_var_read(vi, primed);
                } else self.closed = false;
            },
            .constant => {
                if (self.env.const_vals.get(res.name)) |ov| {
                    if (ov.val != none) return;
                    if (ov.table_len > 0) {
                        self.closed = false;
                        return;
                    }
                    if (ov.builtin != invalid) {
                        const info = stdlib.table[ov.builtin].info;
                        if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
                        if (info.kind != .constant) self.has_fallible_op = true;
                        return;
                    }
                    if (ov.def != invalid) {
                        self.step_def_sym(ov.def, self.env.over_scope(ov), primed);
                        return;
                    }
                    self.closed = false;
                }
            },
            .def => self.step_def_sym(res.sym.id, res.scope, primed),
            else => self.closed = false,
        }
    }

    fn step_def_sym(self: *Analyzer, d: DefId, scope: u32, primed: bool) void {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes.items.len);
        var target_d = d;
        var target_scope = scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[target_d]) {
                self.closed = false;
                return;
            }
            const ov = self.env.def_over.get(target_d) orelse break;
            if (ov.val != none) return;
            if (ov.table_len > 0) {
                self.closed = false;
                return;
            }
            if (ov.builtin != invalid) {
                const info = stdlib.table[ov.builtin].info;
                if (info.kind == .impure or info.kind == .higher_order) self.closed = false;
                if (info.kind != .constant) self.has_fallible_op = true;
                return;
            }
            if (ov.def == invalid) {
                self.closed = false;
                return;
            }
            target_d = ov.def;
            target_scope = self.env.over_scope(ov);
        } else {
            self.closed = false;
            return;
        }
        if (self.depth >= max_inline_depth or self.env.def_of(target_d).is_recursive) {
            self.closed = false;
            return;
        }
        const def = self.env.def_of(target_d);
        if (def.body == invalid) {
            self.closed = false;
            return;
        }
        const prms = self.env.def_params(target_d);
        var pnames: [16]StrId = undefined;
        if (prms.len > pnames.len) {
            self.closed = false;
            return;
        }
        for (prms, 0..) |p, k| {
            if (p.arity != 0) {
                self.closed = false;
                return;
            }
            pnames[k] = p.name;
        }
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        if (prms.len > 0 and !self.push_bound_names(pnames[0..prms.len], true)) return;
        const denv = self.env.scopes.items[target_scope].root;
        self.push(.{ .kind = .expr, .node = def.body, .env = denv, .primed = primed });
    }

    fn eval_const_key(self: *Analyzer, root: NodeId, root_env: u32) ?ValueId {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var node = root;
        var cur_env = root_env;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            const e = self.env.node(node);
            if (e != .ident or e.ident.module_alias != invalid) break;
            if (self.is_bound(e.ident.name)) return null;
            const res = self.env.resolve_ref(e.ident.name, invalid, cur_env, &.{}) catch {
                return null;
            };
            if (res.kind == .local) {
                const cell = self.env.cells.items[res.cell];
                if (cell.kind == .val) return cell.a;
                if (cell.kind == .thunk) {
                    node = cell.a;
                    cur_env = cell.b;
                    continue;
                }
                return null;
            }
            break;
        }
        if (self.expr_uses_bound(node)) return null;
        return self.env.eval_const_simple(node, cur_env);
    }

    fn expr_uses_bound(self: *const Analyzer, root: NodeId) bool {
        assert(root != invalid);
        assert(self.bsp <= self.bound.len);
        if (self.bsp == 0) return false;
        var stack: [32]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            const e = self.env.node(stack[sp]);
            switch (e) {
                .bool_lit, .int_lit, .str_lit => {},
                .ident => |id| if (id.module_alias == invalid and self.is_bound(id.name)) {
                    return true;
                },
                .op => |o| {
                    const args = self.env.node_ids(o.args);
                    if (sp + args.len > stack.len) return true;
                    for (args) |arg| {
                        stack[sp] = arg;
                        sp += 1;
                    }
                },
                else => return true,
            }
        }
        return sp > 0;
    }
};

fn node_mentions_any_name(env: *const ModelEnv, root: NodeId, names: []const StrId) bool {
    assert(root != invalid);
    assert(names.len <= 32);
    if (names.len == 0) return false;
    var stack: [32]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        switch (env.node(stack[sp])) {
            .bool_lit, .int_lit, .str_lit => {},
            .ident => |id| {
                if (id.module_alias == invalid) {
                    for (names) |nm| if (id.name == nm) return true;
                }
            },
            .op => |o| {
                const args = env.node_ids(o.args);
                if (sp + args.len > stack.len) return true;
                for (args) |arg| {
                    stack[sp] = arg;
                    sp += 1;
                }
            },
            else => return true,
        }
    }
    return sp > 0;
}

fn interval_bounds(e: value.Entry) struct { lo: i64, hi: i64 } {
    assert(e.tag == .interval);
    assert(e.i <= std.math.maxInt(i64));
    const hb: u64 = @as(u64, e.a) | (@as(u64, e.b) << 32);
    return .{ .lo = e.i, .hi = @bitCast(hb) };
}

fn eval_const_set(env: *ModelEnv, root: NodeId, root_env: u32) ?ValueId {
    assert(root != invalid);
    assert(root_env < env.cells.items.len);
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var cur = root;
    var ce = root_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (env.eval_const_simple(cur, ce)) |v| {
            return if (env.pool.is_set(v) and env.pool.get(v).fin) v else null;
        }
        const e = env.node(cur);
        if (e == .op and e.op.kind == .set_enum) {
            const args = env.node_ids(e.op.args);
            if (args.len > 64) return null;
            var vals: [64]ValueId = undefined;
            for (args, 0..) |arg, idx| {
                vals[idx] = env.eval_const_simple(arg, ce) orelse return null;
            }
            return env.pool.mk_set(vals[0..args.len]) catch null;
        }
        const ex = (env.expand_goal(cur, ce) catch return null) orelse return null;
        cur = ex.node;
        ce = ex.env;
    }
    return null;
}

fn record_fields_domain(env: *ModelEnv, fields_r: ast.RangeSlice) ?VarDomain {
    assert(env.frozen);
    assert(env.pool.consistent());
    const fds = AstStore.get_slice(ast.FieldNode, &env.store.field_nodes, fields_r);
    if (fds.len == 0 or fds.len > 64) return null;
    var strs: [64]ValueId = undefined;
    for (fds, 0..) |fd, i| {
        strs[i] = env.pool.mk_str(fd.name) catch return null;
    }
    const set_v = env.pool.mk_set(strs[0..fds.len]) catch return null;
    return .{ .kind = .rec_fields, .keys = set_v };
}

fn eval_fcn_const_domain(env: *ModelEnv, root: NodeId, root_env: u32) ?VarDomain {
    assert(root != invalid);
    assert(root_env < env.cells.items.len);
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var cur = root;
    var ce = root_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        switch (env.node(cur)) {
            .op => |o| if (o.kind == .tuple) {
                const args = env.node_ids(o.args);
                if (args.len == 0) return .{ .kind = .fcn_set, .keys = env.pool.empty_set };
                const iv = env.pool.mk_interval(1, @intCast(args.len)) catch return null;
                return .{ .kind = .fcn_set, .keys = iv };
            },
            .fcn_def => |fd| {
                const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, fd.bounds);
                if (bs.len != 1 or bs[0].is_tuple or bs[0].set_node == invalid) return null;
                const d = eval_const_set(env, bs[0].set_node, ce) orelse return null;
                return .{ .kind = .fcn_set, .keys = d };
            },
            .record => |r| return record_fields_domain(env, r),
            .ident, .apply => {
                if (env.eval_const_simple(cur, ce)) |v| {
                    const tag = env.pool.tag(v);
                    if (tag == .tuple or tag == .fcn or tag == .record) {
                        const dv = env.pool.domain(v) catch return null;
                        return .{
                            .kind = if (tag == .record) .rec_fields else .fcn_set,
                            .keys = dv,
                        };
                    }
                    return null;
                }
                const ex = (env.expand_goal(cur, ce) catch return null) orelse return null;
                cur = ex.node;
                ce = ex.env;
                continue;
            },
            else => return null,
        }
        return null;
    }
    return null;
}

fn set_contains_val(pool: *value.ValuePool, set_v: ValueId, val: ValueId) bool {
    assert(set_v != none);
    assert(val != none);
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return pool.contains(set_v, val) catch false;
}

fn is_set_subset(pool: *value.ValuePool, sub_v: ValueId, sup_v: ValueId) bool {
    assert(sub_v != none);
    assert(sup_v != none);
    if (sub_v == sup_v) return true;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    const sub_e = pool.get(sub_v);
    const sup_e = pool.get(sup_v);
    if (sub_e.tag == .interval) {
        const sb = interval_bounds(sub_e);
        if (sb.hi < sb.lo) return true;
        if (sup_e.tag == .interval) {
            const pb = interval_bounds(sup_e);
            return sb.lo >= pb.lo and sb.hi <= pb.hi;
        }
    }
    if (!pool.is_set(sub_v) or !sub_e.fin or !pool.is_set(sup_v)) return false;
    const es = pool.elems(sub_v) catch return false;
    const cnt = pool.elem_count(es);
    if (cnt > 256) return false;
    var i: u32 = 0;
    while (i < cnt) : (i += 1) {
        const el = pool.elem_at(es, i);
        if (!(pool.contains(sup_v, el) catch return false)) return false;
    }
    return true;
}

fn domains_equal(pool: *value.ValuePool, a: VarDomain, b: VarDomain) bool {
    assert(a.kind != .none and a.keys != none);
    assert(b.kind != .none and b.keys != none);
    if (a.kind != b.kind) return false;
    const err_len = pool.err_msg.items.len;
    defer pool.restore_err_len(err_len);
    return pool.value_eq(a.keys, b.keys) catch false;
}

fn resolve_var_no_bound(env: *ModelEnv, node: NodeId, cur_env: u32) ?u32 {
    assert(node != invalid);
    assert(cur_env < env.cells.items.len);
    var cur_node = node;
    var ce = cur_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        const e = env.node(cur_node);
        if (e != .ident) return null;
        const res = env.resolve_ref(e.ident.name, e.ident.module_alias, ce, &.{}) catch
            return null;
        if (res.kind == .sym and res.sym.kind == .variable) {
            return env.var_index.get(res.name);
        }
        if (res.kind == .expr) {
            cur_node = res.node;
            ce = res.env;
            continue;
        }
        return null;
    }
    return null;
}

fn as_primed_var_no_bound(env: *ModelEnv, node: NodeId, cur_env: u32) ?u32 {
    assert(node != invalid);
    assert(cur_env < env.cells.items.len);
    const e = env.node(node);
    if (e != .op or e.op.kind != .prime) return null;
    return resolve_var_no_bound(env, env.node_ids(e.op.args)[0], cur_env);
}

fn set_expr_member_domain(env: *ModelEnv, node: NodeId, cur_env: u32) ?VarDomain {
    assert(node != invalid);
    assert(cur_env < env.cells.items.len);
    var cur = node;
    var ce = cur_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        switch (env.node(cur)) {
            .op => |o| if (o.kind == .fcn_set) {
                const args = env.node_ids(o.args);
                const d = eval_const_set(env, args[0], ce) orelse return null;
                return .{ .kind = .fcn_set, .keys = d };
            },
            .record_set => |r| return record_fields_domain(env, r),
            .ident, .apply => {
                const ex = (env.expand_goal(cur, ce) catch return null) orelse return null;
                cur = ex.node;
                ce = ex.env;
                continue;
            },
            else => return null,
        }
        return null;
    }
    return null;
}

fn merge_init_domain(
    doms: *[max_por_vars]VarDomain,
    conflicted: *[max_por_vars]bool,
    pool: *value.ValuePool,
    vi: u32,
    dom: VarDomain,
) void {
    assert(vi < max_por_vars);
    assert(dom.kind != .none and dom.keys != none);
    if (conflicted[vi]) return;
    if (doms[vi].kind == .none) {
        doms[vi] = dom;
    } else if (!domains_equal(pool, doms[vi], dom)) {
        conflicted[vi] = true;
        doms[vi] = .{};
    }
}

fn infer_init_constraint(
    env: *ModelEnv,
    kind: ast.OpKind,
    args: []const NodeId,
    cur_env: u32,
    doms: *[max_por_vars]VarDomain,
    conflicted: *[max_por_vars]bool,
) void {
    assert(cur_env < env.cells.items.len);
    assert(args.len == 2);
    if (kind == .eq) {
        if (resolve_var_no_bound(env, args[0], cur_env)) |vi| {
            if (eval_fcn_const_domain(env, args[1], cur_env)) |d| {
                merge_init_domain(doms, conflicted, &env.pool, vi, d);
            }
        } else if (resolve_var_no_bound(env, args[1], cur_env)) |vi| {
            if (eval_fcn_const_domain(env, args[0], cur_env)) |d| {
                merge_init_domain(doms, conflicted, &env.pool, vi, d);
            }
        }
    } else if (kind == .in_set) {
        if (resolve_var_no_bound(env, args[0], cur_env)) |vi| {
            if (set_expr_member_domain(env, args[1], cur_env)) |d| {
                merge_init_domain(doms, conflicted, &env.pool, vi, d);
            }
        }
    }
}

fn infer_init_domains(env: *ModelEnv) [max_por_vars]VarDomain {
    assert(env.frozen);
    assert(env.var_count() <= max_por_vars);
    var doms = empty_var_domains;
    var conflicted: [max_por_vars]bool = @splat(false);
    var work: [128]struct { node: NodeId, env: u32, depth: u8 } = undefined;
    var wsp: usize = 0;
    for (env.init_preds.items) |ip| {
        if (wsp >= work.len) return empty_var_domains;
        work[wsp] = .{ .node = ip.node, .env = ip.env, .depth = 0 };
        wsp += 1;
    }
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        wsp -= 1;
        const item = work[wsp];
        switch (env.node(item.node)) {
            .label => |lb| if (wsp < work.len) {
                work[wsp] = .{ .node = lb.body, .env = item.env, .depth = item.depth };
                wsp += 1;
            },
            .ident, .apply => if (item.depth < max_inline_depth and wsp < work.len) {
                if (env.expand_goal(item.node, item.env) catch null) |ex| {
                    work[wsp] = .{ .node = ex.node, .env = ex.env, .depth = item.depth + 1 };
                    wsp += 1;
                }
            },
            .op => |o| switch (o.kind) {
                .and_op, .conj_list => {
                    for (env.node_ids(o.args)) |arg| {
                        if (wsp >= work.len) return empty_var_domains;
                        work[wsp] = .{ .node = arg, .env = item.env, .depth = item.depth };
                        wsp += 1;
                    }
                },
                .eq, .in_set => infer_init_constraint(
                    env,
                    o.kind,
                    env.node_ids(o.args),
                    item.env,
                    &doms,
                    &conflicted,
                ),
                else => {},
            },
            else => {},
        }
    }
    return doms;
}

fn unchanged_mentions_var(env: *ModelEnv, root: NodeId, cur_env: u32, vi: u32) bool {
    assert(root != invalid);
    assert(vi < env.var_count());
    var work: [64]struct { node: NodeId, env: u32, depth: u8 } = undefined;
    var wsp: usize = 1;
    work[0] = .{ .node = root, .env = cur_env, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 128) : (steps += 1) {
        wsp -= 1;
        const it = work[wsp];
        switch (env.node(it.node)) {
            .op => |o| if (o.kind == .tuple) {
                for (env.node_ids(o.args)) |arg| {
                    if (wsp >= work.len) return false;
                    work[wsp] = .{ .node = arg, .env = it.env, .depth = it.depth };
                    wsp += 1;
                }
            },
            .ident => {
                if (resolve_var_no_bound(env, it.node, it.env)) |v| {
                    if (v == vi) return true;
                } else if (it.depth < max_inline_depth and wsp < work.len) {
                    if (env.expand_goal(it.node, it.env) catch null) |ex| {
                        work[wsp] = .{ .node = ex.node, .env = ex.env, .depth = it.depth + 1 };
                        wsp += 1;
                    }
                }
            },
            .apply => if (it.depth < max_inline_depth and wsp < work.len) {
                if (env.expand_goal(it.node, it.env) catch null) |ex| {
                    work[wsp] = .{ .node = ex.node, .env = ex.env, .depth = it.depth + 1 };
                    wsp += 1;
                }
            },
            else => {},
        }
    }
    return false;
}

fn rhs_preserves_domain(
    env: *ModelEnv,
    vi: u32,
    dom: VarDomain,
    root: NodeId,
    cur_env: u32,
) bool {
    assert(vi < env.var_count());
    assert(dom.kind != .none and dom.keys != none);
    var cur = root;
    const ce = cur_env;
    var hop: u8 = 0;
    while (hop < max_inline_depth) : (hop += 1) {
        if (resolve_var_no_bound(env, cur, ce)) |v| return v == vi;
        switch (env.node(cur)) {
            .label => |lb| {
                cur = lb.body;
                continue;
            },
            .except => |ex| {
                cur = ex.base;
                continue;
            },
            .ident, .apply => {
                if (eval_fcn_const_domain(env, cur, ce)) |d| {
                    return domains_equal(&env.pool, dom, d);
                }
                return false;
            },
            else => {
                if (eval_fcn_const_domain(env, cur, ce)) |d| {
                    return domains_equal(&env.pool, dom, d);
                }
                return false;
            },
        }
    }
    return false;
}

fn leaf_preserves_domain(
    env: *ModelEnv,
    kind: ast.OpKind,
    args: []const NodeId,
    cur_env: u32,
    vi: u32,
    dom: VarDomain,
) bool {
    assert(vi < env.var_count());
    assert(dom.kind != .none and dom.keys != none);
    switch (kind) {
        .unchanged => return unchanged_mentions_var(env, args[0], cur_env, vi),
        .eq => {
            if (as_primed_var_no_bound(env, args[0], cur_env)) |v| {
                return v == vi and rhs_preserves_domain(env, vi, dom, args[1], cur_env);
            }
            if (as_primed_var_no_bound(env, args[1], cur_env)) |v| {
                return v == vi and rhs_preserves_domain(env, vi, dom, args[0], cur_env);
            }
            return false;
        },
        .in_set => {
            if (as_primed_var_no_bound(env, args[0], cur_env)) |v| {
                if (v != vi) return false;
                const d = set_expr_member_domain(env, args[1], cur_env) orelse return false;
                return domains_equal(&env.pool, dom, d);
            }
            return false;
        },
        else => return false,
    }
}

fn bound_shadows_var(env: *const ModelEnv, bounds_r: ast.RangeSlice, var_name: StrId) bool {
    assert(var_name != invalid);
    assert(env.frozen);
    const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, bounds_r);
    for (bs) |b| {
        for (env.str_ids(b.names)) |nm| if (nm == var_name) return true;
    }
    return false;
}

const DomCheckFrame = struct {
    node: NodeId,
    env: u32,
    depth: u8,
    step: u8 = 0,
    is_and: bool = false,
    n_kids: u8 = 0,
};

fn push_dom_children(
    work: *[64]DomCheckFrame,
    wsp: *usize,
    parent: *DomCheckFrame,
    kids: []const NodeId,
    env_id: u32,
    depth: u8,
    is_and: bool,
) bool {
    assert(wsp.* > 0 and wsp.* <= work.len);
    assert(kids.len > 0);
    if (kids.len > std.math.maxInt(u8) or wsp.* + kids.len > work.len) return false;
    parent.step = 1;
    parent.is_and = is_and;
    parent.n_kids = @intCast(kids.len);
    var k = kids.len;
    while (k > 0) {
        k -= 1;
        work[wsp.*] = .{ .node = kids[k], .env = env_id, .depth = depth };
        wsp.* += 1;
    }
    return true;
}

fn step_dom_case(
    env: *ModelEnv,
    c: anytype,
    work: *[64]DomCheckFrame,
    wsp: *usize,
    f: *DomCheckFrame,
    res: *[64]bool,
    rsp: *usize,
) bool {
    assert(wsp.* > 0 and rsp.* < res.len);
    assert(f.env < env.cells.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &env.store.case_arms, c.arms);
    const total = arms.len + @intFromBool(c.other != invalid);
    if (total == 0) {
        wsp.* -= 1;
        res[rsp.*] = false;
        rsp.* += 1;
        return true;
    }
    if (total > std.math.maxInt(u8) or wsp.* + total > work.len) return false;
    f.step = 1;
    f.is_and = false;
    f.n_kids = @intCast(total);
    if (c.other != invalid) {
        work[wsp.*] = .{ .node = c.other, .env = f.env, .depth = f.depth };
        wsp.* += 1;
    }
    var k = arms.len;
    while (k > 0) {
        k -= 1;
        work[wsp.*] = .{ .node = arms[k].body, .env = f.env, .depth = f.depth };
        wsp.* += 1;
    }
    return true;
}

fn reduce_dom_frame(
    f: DomCheckFrame,
    res: *[64]bool,
    rsp: *usize,
) void {
    assert(f.n_kids > 0);
    assert(rsp.* >= f.n_kids and rsp.* <= res.len);
    var acc = !f.is_and;
    var i: u8 = 0;
    while (i < f.n_kids) : (i += 1) {
        rsp.* -= 1;
        const v = res[rsp.*];
        acc = if (f.is_and) (acc or v) else (acc and v);
    }
    res[rsp.*] = acc;
    rsp.* += 1;
}

fn step_dom_open(
    env: *ModelEnv,
    vi: u32,
    dom: VarDomain,
    work: *[64]DomCheckFrame,
    wsp: *usize,
    res: *[64]bool,
    rsp: *usize,
) bool {
    assert(wsp.* > 0 and rsp.* < res.len);
    assert(vi < env.var_count());
    const f = &work[wsp.* - 1];
    switch (env.node(f.node)) {
        .label => |lb| f.node = lb.body,
        .quant => |q| if (!q.is_forall and
            !bound_shadows_var(env, q.bounds, env.vars.items[vi]))
        {
            f.node = q.body;
        } else {
            wsp.* -= 1;
            res[rsp.*] = false;
            rsp.* += 1;
        },
        .ident, .apply => {
            const ex = if (f.depth < max_inline_depth)
                (env.expand_goal(f.node, f.env) catch null)
            else
                null;
            if (ex) |e| {
                f.node = e.node;
                f.env = e.env;
                f.depth += 1;
            } else {
                wsp.* -= 1;
                res[rsp.*] = false;
                rsp.* += 1;
            }
        },
        .if_expr => |i| {
            const br = [_]NodeId{ i.then_br, i.else_br };
            if (!push_dom_children(work, wsp, f, &br, f.env, f.depth, false)) return false;
        },
        .case_expr => |c| return step_dom_case(env, c, work, wsp, f, res, rsp),
        .op => |o| {
            const args = env.node_ids(o.args);
            const is_and = o.kind == .and_op or o.kind == .conj_list;
            const is_or = o.kind == .or_op or o.kind == .disj_list;
            if (is_and or is_or) {
                if (args.len == 0) {
                    wsp.* -= 1;
                    res[rsp.*] = false;
                    rsp.* += 1;
                } else if (!push_dom_children(work, wsp, f, args, f.env, f.depth, is_and)) {
                    return false;
                }
            } else {
                wsp.* -= 1;
                res[rsp.*] = leaf_preserves_domain(env, o.kind, args, f.env, vi, dom);
                rsp.* += 1;
            }
        },
        else => {
            wsp.* -= 1;
            res[rsp.*] = false;
            rsp.* += 1;
        },
    }
    return true;
}

fn action_preserves_domain(
    env: *ModelEnv,
    root: NodeId,
    root_env: u32,
    vi: u32,
    dom: VarDomain,
) bool {
    assert(vi < env.var_count());
    assert(dom.kind != .none and dom.keys != none);
    var work: [64]DomCheckFrame = undefined;
    var res: [64]bool = undefined;
    var wsp: usize = 1;
    var rsp: usize = 0;
    work[0] = .{ .node = root, .env = root_env, .depth = 0 };
    var steps: u32 = 0;
    while (wsp > 0 and steps < 512) : (steps += 1) {
        const f = work[wsp - 1];
        if (f.step == 1) {
            wsp -= 1;
            reduce_dom_frame(f, &res, &rsp);
            continue;
        }
        if (rsp >= res.len) return false;
        if (!step_dom_open(env, vi, dom, &work, &wsp, &res, &rsp)) return false;
    }
    return wsp == 0 and rsp == 1 and res[0];
}

fn infer_var_domains(env: *ModelEnv) [max_por_vars]VarDomain {
    assert(env.frozen);
    assert(env.var_count() <= max_por_vars);
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    var doms = infer_init_domains(env);
    var vi: u32 = 0;
    while (vi < env.var_count()) : (vi += 1) {
        if (doms[vi].kind == .none) continue;
        for (env.actions.items) |act| {
            if (!action_preserves_domain(env, act.node, act.env, vi, doms[vi])) {
                doms[vi] = .{};
                break;
            }
        }
    }
    return doms;
}

fn discover_slots(env: *ModelEnv, slots: *SlotTable) error{OutOfMemory}!?[]const u8 {
    assert(env.frozen);
    assert(slots.n_vars == env.var_count());
    for (env.invariants.items) |inv| {
        const res = Analyzer.run(env, slots, inv.node, inv.env, false, true, &empty_var_domains);
        if (res.has_enabled) return "ENABLED operator present in invariant";
        if (!res.closed) return "invariant masks not statically closed";
    }
    for (env.actions.items) |act| {
        const res = Analyzer.run(env, slots, act.node, act.env, true, true, &empty_var_domains);
        if (res.has_enabled) return "ENABLED operator present in action";
    }
    return null;
}

fn analyze_invariants(
    env: *ModelEnv,
    slots: *SlotTable,
    inv_read_mask: *u128,
) error{OutOfMemory}!?[]const u8 {
    assert(env.frozen);
    assert(inv_read_mask.* == 0);
    for (env.invariants.items) |inv| {
        const res = Analyzer.run(env, slots, inv.node, inv.env, false, false, &empty_var_domains);
        if (res.has_enabled) return "ENABLED operator present in invariant";
        if (!res.closed) return "invariant masks not statically closed";
        inv_read_mask.* |= res.read;
    }
    return null;
}

fn analyze_actions(
    env: *ModelEnv,
    slots: *SlotTable,
    out: []ActionMask,
) error{OutOfMemory}!?[]const u8 {
    assert(out.len == env.actions.items.len);
    assert(out.len >= 2 and out.len <= max_por_actions);
    const var_domains = infer_var_domains(env);
    var closed_count: usize = 0;
    for (env.actions.items, 0..) |act, i| {
        var m = Analyzer.run(env, slots, act.node, act.env, true, false, &var_domains);
        if (m.has_enabled) return "ENABLED operator present in action";
        if (!env.compiled.actions[i].masks_closed) m.closed = false;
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
    assert(a < max_por_actions and b < max_por_actions);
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
    assert(n >= 2 and n <= max_por_actions);
    assert(slot_count >= 1 and slot_count <= max_por_slots);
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
    assert(num_comps >= 2 and num_comps <= n);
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
    assert(offset == n and ai_pos == inv_count);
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

// ==================================================================== unreduced trace verifier

const ValueArena = @typeInfo(@FieldType(value.ValuePool, "arenas")).array.child;

fn release_arena(arena: *ValueArena, alloc: std.mem.Allocator) void {
    assert(arena.entries.items.len == arena.fps.items.len);
    assert(arena.entries.items.len == arena.enums.items.len);
    arena.entries.deinit(alloc);
    arena.ids.deinit(alloc);
    arena.fps.deinit(alloc);
    arena.enums.deinit(alloc);
    arena.* = .{};
}

fn rows_equal(pool: *value.ValuePool, a: []const ValueId, b: []const ValueId) value.Error!bool {
    assert(a.len == b.len);
    assert(pool.consistent());
    for (a, b) |va, vb| {
        if (va == vb and pool.get(va).deep) continue;
        if (!try pool.value_eq(va, vb)) return false;
    }
    return true;
}

fn row_in_list(
    pool: *value.ValuePool,
    needle: []const ValueId,
    rows: []const ValueId,
    n: u32,
) value.Error!bool {
    assert(needle.len == n);
    assert(rows.len % @max(n, 1) == 0);
    if (n == 0) return true;
    const count = rows.len / n;
    var k: usize = 0;
    while (k < count) : (k += 1) {
        const cand = rows[k * n .. (k + 1) * n];
        if (try rows_equal(pool, needle, cand)) return true;
    }
    return false;
}

/// Independently replays a counterexample path (permanent ValueIds, `steps * n`) through unreduced
/// `eval.ModelEnv` and hard-asserts `Init(s_0)`, every `Next(s_i, s_{i+1})`, and either
/// `!Inv(s_last)` (`.invariant`) or `Next(s_last) == empty` (`.deadlock`).
pub fn verify_counterexample_trace(
    env: *ModelEnv,
    path: []const ValueId,
    status: types.CheckStatus,
    violated_inv_idx: u32,
) error{OutOfMemory}!void {
    const n = env.var_count();
    assert(n > 0);
    assert(path.len >= n and path.len % n == 0);
    assert(!value.ValuePool.is_scratch(path[0]));
    assert(status == .invariant or status == .deadlock);
    var saved_arena: ValueArena = .{};
    std.mem.swap(ValueArena, &saved_arena, &env.pool.arenas[1]);
    defer {
        env.reset_scratch();
        std.mem.swap(ValueArena, &saved_arena, &env.pool.arenas[1]);
        release_arena(&saved_arena, env.gpa);
    }
    var tmp_rows: std.ArrayList(ValueId) = .empty;
    var tmp_acts: std.ArrayList(u32) = .empty;
    defer tmp_rows.deinit(env.gpa);
    defer tmp_acts.deinit(env.gpa);

    env.reset_scratch();
    env.eval_init(&tmp_rows) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    const init_ok = row_in_list(&env.pool, path[0..n], tmp_rows.items, n) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    assert(init_ok);
    const num_states = path.len / n;
    var step_i: usize = 0;
    while (step_i + 1 < num_states) : (step_i += 1) {
        env.reset_scratch();
        tmp_rows.clearRetainingCapacity();
        tmp_acts.clearRetainingCapacity();
        const cur = path[step_i * n .. (step_i + 1) * n];
        const nxt = path[(step_i + 1) * n .. (step_i + 2) * n];
        env.eval_next(cur, &tmp_rows, &tmp_acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const step_ok = row_in_list(&env.pool, nxt, tmp_rows.items, n) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        assert(step_ok);
    }
    const last = path[(num_states - 1) * n .. num_states * n];
    try verify_terminal_state(env, last, status, violated_inv_idx, &tmp_rows, &tmp_acts);
}

fn verify_terminal_state(
    env: *ModelEnv,
    last: []const ValueId,
    status: types.CheckStatus,
    violated_inv_idx: u32,
    tmp_rows: *std.ArrayList(ValueId),
    tmp_acts: *std.ArrayList(u32),
) error{OutOfMemory}!void {
    assert(last.len == env.var_count());
    assert(status == .invariant or status == .deadlock);
    env.reset_scratch();
    if (status == .invariant) {
        assert(violated_inv_idx < env.invariants.items.len);
        const ok = env.eval_pred(env.invariants.items[violated_inv_idx], last, null) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
        assert(!ok);
        return;
    }
    tmp_rows.clearRetainingCapacity();
    tmp_acts.clearRetainingCapacity();
    env.eval_next(last, tmp_rows, tmp_acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => unreachable,
    };
    assert(tmp_acts.items.len == 0);
}

// ==================================================================== tests

const testing = std.testing;
const pipeline = @import("pipeline.zig");

fn check_por_spec(
    tla: []const u8,
    cfg: []const u8,
    opts: types.CheckOptions,
) types.CheckResult {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    return pipeline.check_buffers(testing.allocator, testing.io, tla, cfg, opts);
}

test "por: ineligible specs fall back cleanly to Mode A with exact results" {
    const gpa = testing.allocator;
    const base_tla =
        \\---- MODULE Inelig ----
        \\EXTENDS Naturals, TLC
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A1 == x < 2 /\ x' = x + 1 /\ UNCHANGED y
        \\A2 == y < 2 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == A1 \/ A2
        \\Spec == Init /\ [][Next]_<<x, y>> /\ WF_<<x, y>>(A1)
        \\Live == <>(x = 2)
        \\Cons == x + y <= 3
        \\ActCons == x' >= x
        \\ViewExpr == <<x>>
        \\Post == TRUE
        \\HasEn == ENABLED A1
        \\ImpureInv == PrintT(x)
        \\AllVis == x >= 0 /\ y >= 0
        \\====
    ;
    const cases = [_]struct { cfg: []const u8, need_sub: []const u8 }{
        .{ .cfg = "SPECIFICATION Spec\nPROPERTY Live\n", .need_sub = "temporal" },
        .{ .cfg = "INIT Init\nNEXT Next\nVIEW ViewExpr\n", .need_sub = "VIEW" },
        .{ .cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\n", .need_sub = "CONSTRAINT" },
        .{ .cfg = "INIT Init\nNEXT Next\nACTION_CONSTRAINT ActCons\n", .need_sub = "ACTION" },
        .{ .cfg = "INIT Init\nNEXT Next\nPOSTCONDITION Post\n", .need_sub = "POSTCONDITION" },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT HasEn\n", .need_sub = "invariant" },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT ImpureInv\n", .need_sub = "pure" },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT AllVis\n", .need_sub = "visible" },
    };
    for (cases) |c| {
        var r_a = check_por_spec(base_tla, c.cfg, .{ .check_deadlock = false });
        defer r_a.deinit(gpa);
        var r_b = check_por_spec(base_tla, c.cfg, .{ .check_deadlock = false, .por = true });
        defer r_b.deinit(gpa);
        try testing.expect(!r_b.por_active);
        try testing.expect(r_b.por_fallback_reason != null);
        try testing.expect(std.mem.indexOf(u8, r_b.por_fallback_reason.?, c.need_sub) != null);
        try testing.expectEqual(r_a.status, r_b.status);
        try testing.expectEqual(r_a.distinct, r_b.distinct);
    }
    const sym_tla =
        \\---- MODULE SymInelig ----
        \\EXTENDS TLC
        \\CONSTANTS P
        \\VARIABLES x, y
        \\Sym == Permutations(P)
        \\Init == x \in P /\ y \in P
        \\Next == (x' \in P /\ UNCHANGED y) \/ (y' \in P /\ UNCHANGED x)
        \\====
    ;
    const sym_cfg = "CONSTANTS P = {p1, p2}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n";
    var rs = check_por_spec(sym_tla, sym_cfg, .{ .por = true });
    defer rs.deinit(gpa);
    try testing.expect(!rs.por_active);
    try testing.expectEqualStrings("SYMMETRY active", rs.por_fallback_reason.?);
}

test "por: diamond commutation achieves >= 2x state reduction in serial and parallel" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE Diamond ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0
        \\A == a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d>>
        \\B == b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d>>
        \\C == c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d>>
        \\D == d < 4 /\ d' = d + 1 /\ UNCHANGED <<a, b, c>>
        \\Next == A \/ B \/ C \/ D
        \\Inv == a <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var r_a = check_por_spec(tla, cfg, .{ .tier_mode = .force_general });
    defer r_a.deinit(gpa);
    var r_b1 = check_por_spec(tla, cfg, .{ .tier_mode = .auto, .por = true, .workers = 1 });
    defer r_b1.deinit(gpa);
    var r_b4 = check_por_spec(tla, cfg, .{ .tier_mode = .auto, .por = true, .workers = 4 });
    defer r_b4.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_a.status);
    try testing.expectEqual(@as(u64, 625), r_a.distinct);
    try testing.expectEqual(types.CheckStatus.ok, r_b1.status);
    try testing.expect(r_b1.por_active);
    try testing.expectEqual(@as(u16, 4), r_b1.por_components);
    try testing.expectEqual(@as(u16, 3), r_b1.por_invisible);
    try testing.expect(r_b1.por_ample_commits > 0);
    try testing.expect(r_b1.distinct * 2 <= r_a.distinct);
    try testing.expectEqual(r_b1.distinct, r_b4.distinct);
    try testing.expectEqual(r_b1.generated, r_b4.generated);
    try testing.expectEqual(r_b1.por_ample_commits, r_b4.por_ample_commits);
}

test "por: C3 cycle proviso never misses bugs or deadlocks hidden behind cycles" {
    const gpa = testing.allocator;
    const tla_bug =
        \\---- MODULE CycleBug ----
        \\EXTENDS Naturals
        \\VARIABLES cyc, target
        \\Init == cyc = 0 /\ target = 0
        \\Loop == cyc' = (cyc + 1) % 3 /\ UNCHANGED target
        \\Step == target < 3 /\ target' = target + 1 /\ UNCHANGED cyc
        \\Next == Loop \/ Step
        \\Safe == target < 3
        \\====
    ;
    const cfg_bug = "INIT Init\nNEXT Next\nINVARIANT Safe\nCHECK_DEADLOCK FALSE\n";
    var rb = check_por_spec(tla_bug, cfg_bug, .{ .por = true });
    defer rb.deinit(gpa);
    try testing.expect(rb.por_active);
    try testing.expectEqual(types.CheckStatus.invariant, rb.status);
    try testing.expectEqualStrings("Safe", rb.violated_name.?);
    try testing.expect(rb.trace_text != null and rb.trace_text.?.len > 0);

    var rb_exact = check_por_spec(tla_bug, cfg_bug, .{ .por = true, .exact_keys = true });
    defer rb_exact.deinit(gpa);
    try testing.expect(rb_exact.por_active);
    try testing.expectEqual(types.CheckStatus.invariant, rb_exact.status);

    const tla_dl =
        \\---- MODULE CycleDeadlock ----
        \\EXTENDS Naturals
        \\VARIABLES a, b
        \\Init == a = 0 /\ b = 0
        \\A_loop == a < 2 /\ a' = (a + 1) % 2 /\ UNCHANGED b
        \\A_stop == a = 1 /\ a' = 2 /\ UNCHANGED b
        \\B_step == b < 2 /\ b' = b + 1 /\ UNCHANGED a
        \\Next == A_loop \/ A_stop \/ B_step
        \\====
    ;
    const cfg_dl = "INIT Init\nNEXT Next\nCHECK_DEADLOCK TRUE\n";
    var rdl_a = check_por_spec(tla_dl, cfg_dl, .{ .tier_mode = .force_general });
    defer rdl_a.deinit(gpa);
    var rdl_b = check_por_spec(tla_dl, cfg_dl, .{ .por = true });
    defer rdl_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, rdl_a.status);
    try testing.expect(rdl_b.por_active);
    try testing.expectEqual(types.CheckStatus.deadlock, rdl_b.status);
    try testing.expect(rdl_b.trace_text != null and rdl_b.trace_text.?.len > 0);
}

test "por: constant-key map slots separate pc[1] vs pc[2] while dynamic keys stay coupled" {
    const gpa = testing.allocator;
    const tla_const =
        \\---- MODULE MapSlots ----
        \\EXTENDS Naturals
        \\VARIABLES pc
        \\Init == pc = [p \in 1..3 |-> 0]
        \\Step(p) == pc[p] < 4 /\ pc' = [pc EXCEPT ![p] = @ + 1]
        \\Next == \E p \in 1..3 : Step(p)
        \\Inv1 == pc[1] <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv1\nCHECK_DEADLOCK FALSE\n";
    var r_a = check_por_spec(tla_const, cfg, .{ .tier_mode = .force_general });
    defer r_a.deinit(gpa);
    var r_b = check_por_spec(tla_const, cfg, .{ .por = true });
    defer r_b.deinit(gpa);
    try testing.expectEqual(@as(u64, 125), r_a.distinct);
    try testing.expect(r_b.por_active);
    try testing.expectEqual(@as(u16, 3), r_b.por_components);
    try testing.expectEqual(@as(u16, 2), r_b.por_invisible);
    try testing.expect(r_b.distinct * 2 <= r_a.distinct);

    const tla_dyn =
        \\---- MODULE MapDyn ----
        \\EXTENDS Naturals
        \\VARIABLES pc, idx
        \\Init == pc = [p \in 1..2 |-> 0] /\ idx = 1
        \\A1 == pc[1] < 2 /\ pc' = [pc EXCEPT ![1] = @ + 1] /\ UNCHANGED idx
        \\Dyn == pc[idx] < 2 /\ pc' = [pc EXCEPT ![idx] = @ + 1] /\ idx' = 3 - idx
        \\Next == A1 \/ Dyn
        \\====
    ;
    const cfg_dyn = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var r_dyn_a = check_por_spec(tla_dyn, cfg_dyn, .{ .tier_mode = .force_general });
    defer r_dyn_a.deinit(gpa);
    var r_dyn = check_por_spec(tla_dyn, cfg_dyn, .{ .por = true });
    defer r_dyn.deinit(gpa);
    try testing.expect(!r_dyn.por_active);
    try testing.expectEqual(r_dyn_a.distinct, r_dyn.distinct);
}

test "por: PlusCal Terminating stuttering action does not glue independent processes" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE PCalTerm ----
        \\EXTENDS Naturals
        \\VARIABLES pc
        \\Init == pc = [p \in 1..3 |-> 0]
        \\Step(p) == pc[p] < 3 /\ pc' = [pc EXCEPT ![p] = @ + 1]
        \\Terminating == (\A p \in 1..3 : pc[p] = 3) /\ UNCHANGED pc
        \\Next == (\E p \in 1..3 : Step(p)) \/ Terminating
        \\Spec == Init /\ [][Next]_pc /\ WF_pc(Next)
        \\Inv1 == pc[1] <= 3
        \\====
    ;
    const cfg = "SPECIFICATION Spec\nINVARIANT Inv1\nCHECK_DEADLOCK TRUE\n";
    var r_a = check_por_spec(tla, cfg, .{ .tier_mode = .force_general });
    defer r_a.deinit(gpa);
    var r_b = check_por_spec(tla, cfg, .{ .por = true });
    defer r_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_a.status);
    try testing.expectEqual(@as(u64, 64), r_a.distinct);
    try testing.expectEqual(types.CheckStatus.ok, r_b.status);
    try testing.expect(r_b.por_active);
    try testing.expect(r_b.distinct * 2 <= r_a.distinct);
}

test "por: primed LET, primed op param, CONSTANT op override, and fallible stutter stay sound" {
    const gpa = testing.allocator;
    const tla_let =
        \\---- MODULE PrimedLetPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == LET v == x IN v < 2 /\ v' = v + 1 /\ UNCHANGED y
        \\B == y < 2 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == A \/ B
        \\Inv == x < 2
        \\====
    ;
    const cfg_inv = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rl_a = check_por_spec(tla_let, cfg_inv, .{ .tier_mode = .force_general });
    defer rl_a.deinit(gpa);
    var rl_b = check_por_spec(tla_let, cfg_inv, .{ .por = true });
    defer rl_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rl_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rl_b.status);

    const tla_param =
        \\---- MODULE PrimedParamPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Bump(v) == v < 2 /\ v' = v + 1
        \\A == (\E k \in {1} : Bump(x)) /\ UNCHANGED y
        \\B == y < 2 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == A \/ B
        \\Inv == x < 2
        \\====
    ;
    var rp_a = check_por_spec(tla_param, cfg_inv, .{ .tier_mode = .force_general });
    defer rp_a.deinit(gpa);
    var rp_b = check_por_spec(tla_param, cfg_inv, .{ .por = true });
    defer rp_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rp_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rp_b.status);

    const tla_const_ov =
        \\---- MODULE ConstOvPor ----
        \\EXTENDS Naturals
        \\CONSTANT C(_)
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\ReadX(z) == x = z
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Next == A \/ B
        \\Inv == ~C(1)
        \\====
    ;
    const cfg_cov =
        "CONSTANT C <- ReadX\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var rc_a = check_por_spec(tla_const_ov, cfg_cov, .{ .tier_mode = .force_general });
    defer rc_a.deinit(gpa);
    var rc_b = check_por_spec(tla_const_ov, cfg_cov, .{ .por = true });
    defer rc_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, rc_a.status);
    try testing.expectEqual(types.CheckStatus.invariant, rc_b.status);

    const tla_err_stutter =
        \\---- MODULE FallibleStutterPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Bad == x = 0 /\ (1 \div 0 = 0) /\ UNCHANGED <<x, y>>
        \\Next == A \/ B \/ Bad
        \\Inv == y <= 1
        \\====
    ;
    var re_a = check_por_spec(tla_err_stutter, cfg_inv, .{ .tier_mode = .force_general });
    defer re_a.deinit(gpa);
    var re_b = check_por_spec(tla_err_stutter, cfg_inv, .{ .por = true });
    defer re_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, re_a.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, re_b.status);

    const tla_app_stutter =
        \\---- MODULE FallibleApplyStutterPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Bad == x = 0 /\ <<1>>[x] = 1 /\ UNCHANGED <<x, y>>
        \\Next == A \/ B \/ Bad
        \\Inv == y <= 1
        \\====
    ;
    var ra_a = check_por_spec(tla_app_stutter, cfg_inv, .{ .tier_mode = .force_general });
    defer ra_a.deinit(gpa);
    var ra_b = check_por_spec(tla_app_stutter, cfg_inv, .{ .por = true });
    defer ra_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, ra_a.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, ra_b.status);

    const tla_missing =
        \\---- MODULE MissingAssignPor ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == x = 0 /\ x' = 1 /\ UNCHANGED y
        \\B == y = 0 /\ y' = 1 /\ UNCHANGED x
        \\Bad == x = 0
        \\Next == A \/ B \/ Bad
        \\Inv == y <= 1
        \\====
    ;
    var rm_a = check_por_spec(tla_missing, cfg_inv, .{ .tier_mode = .force_general });
    defer rm_a.deinit(gpa);
    var rm_b = check_por_spec(tla_missing, cfg_inv, .{ .por = true });
    defer rm_b.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, rm_a.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, rm_b.status);
}
