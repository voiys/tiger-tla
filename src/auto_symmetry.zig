//! Opt-in automatic symmetry detection (`--auto-symmetry`) and unreduced trace replay.
//!
//! Statically certifies disjoint `MODEL VALUE` constant sets that the specification treats
//! purely symmetrically (no ordering, arithmetic, sequence indexing, `CHOOSE`, explicit pinned
//! model values, or non-equivariant operators/VIEW), wires them into the existing `SYMMETRY`
//! canonicalizer via synthetic `Permutations(...)` AST nodes, and independently replays every
//! reported counterexample trace against unreduced semantics before reporting.
//!
//! Zero runtime recursion: all value walks, AST walks, and trace parsing use explicit bounded
//! worklists and stacks.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;

pub const OomError = error{OutOfMemory};

pub const max_blocks: usize = 8;
pub const max_elems: usize = 64;

const max_val_work: usize = 4096;
const max_ast_steps: u32 = 65536;
const max_ast_work: usize = 4096;
const max_bound_depth: usize = 256;
const max_parse_depth: usize = 64;
const max_parse_steps: u32 = 1 << 20;
const max_replay_states: usize = 16384;

const WalkStatus = enum(u8) { complete, budget_exceeded };

pub const Block = struct {
    elems: [max_elems]StrId = .{invalid} ** max_elems,
    len: u8 = 0,
    set_val: ValueId = none,

    pub fn slice(self: *const Block) []const StrId {
        assert(self.len <= max_elems);
        assert(self.len >= 2);
        return self.elems[0..self.len];
    }
};

pub const SymmetrySetup = struct {
    blocks: [max_blocks]Block = undefined,
    block_count: u8 = 0,
    total_elems: u16 = 0,
    group_order: u64 = 1,
    active: bool = false,
    fallback_reason: ?[]const u8 = null,
    pred: ?eval.Pred = null,
};

/// Analyzes `env` for provably symmetric `MODEL VALUE` constant sets and, when sound, installs
/// a synthetic `Permutations(...)` predicate on `env.symmetry` without touching BFS internals.
pub fn analyze_and_install(
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *AstStore,
    env: *ModelEnv,
    opts: types.CheckOptions,
) OomError!SymmetrySetup {
    assert(env.frozen);
    assert(opts.auto_symmetry);
    var setup = try analyze(gpa, env, opts);
    if (!setup.active) return setup;
    try install_synthetic_symmetry(gpa, strings, store, env, &setup);
    assert(env.symmetry != null);
    return setup;
}

/// Pure static analysis phase (does not mutate `env` or `store`).
pub fn analyze(
    gpa: Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
) OomError!SymmetrySetup {
    assert(env.frozen);
    assert(env.cells.items.len >= env.cells_frozen);
    if (check_preconditions(env, opts)) |reason| {
        return .{ .fallback_reason = reason };
    }
    var cand = try CandidateSet.discover(gpa, env);
    defer cand.deinit(gpa);
    if (cand.budget_exceeded) {
        return .{ .fallback_reason = "pinned-value traversal budget exceeded" };
    }
    if (cand.count == 0) {
        return .{ .fallback_reason = "no symmetric model-value constant set" };
    }
    var checker: AstChecker = .{ .gpa = gpa, .env = env, .cand = &cand };
    defer checker.deinit();
    if (try checker.check_model()) |reason| {
        return .{ .fallback_reason = reason };
    }
    return build_setup(&cand);
}

fn check_preconditions(env: *const ModelEnv, opts: types.CheckOptions) ?[]const u8 {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (env.symmetry != null) return "SYMMETRY already active";
    if (env.live_props.items.len > 0 or env.fairness.items.len > 0) {
        return "liveness/fairness active";
    }
    if (env.possible.items.len > 0 or env.rl_reward != null) return "POSSIBLE/RL active";
    if (env.postconditions.items.len > 0) return "POSTCONDITION active";
    if (env.alias != null or env.cfg.alias != invalid) return "ALIAS active";
    if (env.var_count() == 0) return "no state variables";
    if (opts.por) return "POR active";
    if (opts.continue_on_error) return "continue-on-error active";
    if (opts.recover_dir != null or opts.checkpoint_dir != null) {
        return "checkpoint/recover active";
    }
    return null;
}

fn sat_factorial(n: usize) u64 {
    assert(n <= max_elems);
    assert(n >= 1);
    var acc: u64 = 1;
    var k: u64 = 2;
    while (k <= n) : (k += 1) acc = acc *| k;
    return acc;
}

fn build_setup(cand: *const CandidateSet) SymmetrySetup {
    assert(cand.count <= max_blocks);
    var out: SymmetrySetup = .{};
    var total: u16 = 0;
    var order: u64 = 1;
    var i: u8 = 0;
    while (i < cand.count) : (i += 1) {
        if (!cand.ok[i]) continue;
        const blk = cand.blocks[i];
        if (total + blk.len > max_elems) continue;
        out.blocks[out.block_count] = blk;
        out.block_count += 1;
        total += blk.len;
        order = order *| sat_factorial(blk.len);
    }
    if (out.block_count == 0) {
        return .{ .fallback_reason = cand.first_reject orelse "asymmetry detected in spec" };
    }
    out.total_elems = total;
    out.group_order = order;
    out.active = true;
    assert(out.total_elems >= 2);
    return out;
}

fn install_synthetic_symmetry(
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *AstStore,
    env: *ModelEnv,
    setup: *SymmetrySetup,
) OomError!void {
    assert(setup.active and setup.block_count > 0);
    assert(!strings.read_only);
    env.reset_scratch();
    const alias_sid = try strings.intern(gpa, "__tiger_auto_sym__");
    const perm_sid = try strings.intern(gpa, "Permutations");
    const pred_sid = try strings.intern(gpa, "__AutoSymmetry");
    env.auto_sym_alias = alias_sid;
    var cur_env = env.scopes.items[env.root_scope].root;
    var apply_nodes: [max_blocks]NodeId = undefined;
    var i: u8 = 0;
    while (i < setup.block_count) : (i += 1) {
        var name_buf: [32]u8 = undefined;
        const set_name = std.fmt.bufPrint(&name_buf, "__auto_sym_set_{d}", .{i}) catch unreachable;
        const set_sid = try strings.intern(gpa, set_name);
        const promoted = env.pool.promote(setup.blocks[i].set_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        cur_env = try env.bind_frozen_val(cur_env, set_sid, promoted);
        const id_node = try store.add_node(gpa, .{ .ident = .{
            .name = set_sid,
            .module_alias = invalid,
        } }, .{});
        const arg_slice = try AstStore.add_slice(NodeId, &store.node_ids, gpa, &.{id_node});
        apply_nodes[i] = try store.add_node(gpa, .{ .apply = .{
            .op_name = perm_sid,
            .module_alias = alias_sid,
            .args = arg_slice,
        } }, .{});
    }
    var root_node = apply_nodes[0];
    var j: u8 = 1;
    while (j < setup.block_count) : (j += 1) {
        const pair = [2]NodeId{ root_node, apply_nodes[j] };
        const args = try AstStore.add_slice(NodeId, &store.node_ids, gpa, &pair);
        root_node = try store.add_node(gpa, .{ .op = .{ .kind = .cup, .args = args } }, .{});
    }
    try env.sync_node_cache();
    const pred: eval.Pred = .{ .name = pred_sid, .node = root_node, .env = cur_env };
    setup.pred = pred;
    env.symmetry = pred;
    assert(env.node_cache.items.len == store.nodes.items.len);
}

// ==================================================================== candidate discovery

const RawBlock = struct {
    const_name: StrId,
    block: Block,
};

const CandidateSet = struct {
    blocks: [max_blocks]Block = undefined,
    ok: [max_blocks]bool = .{false} ** max_blocks,
    count: u8 = 0,
    budget_exceeded: bool = false,
    first_reject: ?[]const u8 = null,
    elem_block: std.AutoHashMapUnmanaged(StrId, u8) = .empty,
    const_block: std.AutoHashMapUnmanaged(StrId, u8) = .empty,

    fn deinit(self: *CandidateSet, gpa: Allocator) void {
        assert(self.count <= max_blocks);
        assert(self.elem_block.count() <= max_elems);
        self.elem_block.deinit(gpa);
        self.const_block.deinit(gpa);
    }

    fn disqualify(self: *CandidateSet, b: u8, reason: []const u8) void {
        assert(b < self.count);
        assert(reason.len > 0);
        if (self.ok[b]) {
            self.ok[b] = false;
            if (self.first_reject == null) self.first_reject = reason;
        }
    }

    fn any_remaining(self: *const CandidateSet) bool {
        assert(self.count <= max_blocks);
        var i: u8 = 0;
        while (i < self.count) : (i += 1) {
            if (self.ok[i]) return true;
        }
        assert(i == self.count);
        return false;
    }

    fn discover(gpa: Allocator, env: *ModelEnv) OomError!CandidateSet {
        assert(env.frozen);
        assert(env.const_vals.count() < invalid);
        var pinned: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer pinned.deinit(gpa);
        var raw: std.ArrayList(RawBlock) = .empty;
        defer raw.deinit(gpa);
        if ((try collect_raw_and_pinned(gpa, env, &raw, &pinned)) != .complete) {
            return .{ .budget_exceeded = true };
        }
        try pin_overlapping(gpa, raw.items, &pinned);
        return finalize_candidates(gpa, raw.items, &pinned);
    }
};

fn collect_env_override_vals(
    gpa: Allocator,
    env: *const ModelEnv,
    out: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(env.frozen);
    assert(env.const_vals.count() < invalid);
    for (env.const_op_vals.items) |v| {
        if ((try collect_model_vals_in(gpa, &env.pool, v, out)) != .complete) {
            return .budget_exceeded;
        }
    }
    for (env.const_op_entries.items) |ent| {
        if (ent.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, ent.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    var dit = env.def_over.iterator();
    while (dit.next()) |e| {
        if (e.value_ptr.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, e.value_ptr.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    var bit = env.builtin_over.iterator();
    while (bit.next()) |e| {
        if (e.value_ptr.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, e.value_ptr.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    return .complete;
}

fn collect_raw_and_pinned(
    gpa: Allocator,
    env: *ModelEnv,
    raw: *std.ArrayList(RawBlock),
    pinned: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(env.frozen);
    assert(raw.items.len == 0);
    defer env.reset_scratch();
    var cit = env.const_vals.iterator();
    while (cit.next()) |entry| {
        const ov = entry.value_ptr.*;
        if (ov.val == none) continue;
        if (extract_model_block(env, ov.val)) |blk| {
            try raw.append(gpa, .{ .const_name = entry.key_ptr.*, .block = blk });
        } else {
            if ((try collect_model_vals_in(gpa, &env.pool, ov.val, pinned)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    if ((try collect_env_override_vals(gpa, env, pinned)) != .complete) {
        return .budget_exceeded;
    }
    for (env.cfg.constants.items) |c| {
        if (c.kind == .model_val) {
            try pinned.put(gpa, c.name, {});
            if (c.str_val != invalid) try pinned.put(gpa, c.str_val, {});
        }
    }
    return .complete;
}

fn extract_model_block(env: *ModelEnv, val: ValueId) ?Block {
    assert(val != none);
    assert(env.frozen);
    const pool = &env.pool;
    if (!pool.is_set(val) or !pool.get(val).fin) return null;
    const c = pool.elems(val) catch return null;
    const cnt = pool.elem_count(c);
    if (cnt < 2 or cnt > max_elems) return null;
    var blk: Block = .{ .len = @intCast(cnt), .set_val = val };
    const first_v = pool.elem_at(c, 0);
    var k: u32 = 0;
    while (k < cnt) : (k += 1) {
        const el = pool.elem_at(c, k);
        if (pool.tag(el) != .model_v) return null;
        if (k > 0) _ = pool.value_cmp(first_v, el) catch return null;
        blk.elems[k] = pool.str_of(el);
    }
    std.mem.sort(StrId, blk.elems[0..cnt], {}, std.sort.asc(StrId));
    return blk;
}

/// Iteratively collects every `.model_v` StrId reachable inside `root` into `out`.
fn collect_model_vals_in(
    gpa: Allocator,
    pool: *const value.ValuePool,
    root: ValueId,
    out: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(root != none);
    assert(pool.consistent());
    var stack: std.ArrayList(ValueId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    var steps: usize = 0;
    while (stack.pop()) |v| {
        if (steps >= max_val_work) return .budget_exceeded;
        steps += 1;
        const e = pool.get(v);
        if (e.tag == .model_v) {
            try out.put(gpa, e.a, {});
            continue;
        }
        if ((try push_value_children(gpa, pool, v, e, &stack)) != .complete) {
            return .budget_exceeded;
        }
    }
    return .complete;
}

fn push_value_children(
    gpa: Allocator,
    pool: *const value.ValuePool,
    v: ValueId,
    e: value.Entry,
    stack: *std.ArrayList(ValueId),
) OomError!WalkStatus {
    assert(v != none);
    assert(pool.consistent());
    if (value.ValuePool.has_kids(e.tag)) {
        const start: u32 = switch (e.tag) {
            .record, .rec_set => e.n,
            else => 0,
        };
        const end: u32 = switch (e.tag) {
            .record, .rec_set, .fcn, .lazy_fcn => e.n * 2,
            else => e.n,
        };
        const has_dom = e.tag == .lazy_fcn and e.i >= 0 and e.i != none;
        const needed: usize = @as(usize, end - start) + @intFromBool(has_dom);
        if (stack.items.len + needed > max_val_work) return .budget_exceeded;
        var k: u32 = start;
        while (k < end) : (k += 1) try stack.append(gpa, pool.kid(v, k));
        if (has_dom) try stack.append(gpa, @intCast(e.i));
        return .complete;
    }
    switch (e.tag) {
        .subset, .seq_set, .k_subset, .filter_set => {
            if (stack.items.len + 1 > max_val_work) return .budget_exceeded;
            try stack.append(gpa, e.a);
        },
        .fcn_set, .cup, .cap, .diff => {
            if (stack.items.len + 2 > max_val_work) return .budget_exceeded;
            try stack.append(gpa, e.a);
            try stack.append(gpa, e.b);
        },
        else => {},
    }
    return .complete;
}

fn blocks_equal(a: *const Block, b: *const Block) bool {
    assert(a.len >= 2 and b.len >= 2);
    assert(a.len <= max_elems and b.len <= max_elems);
    if (a.len != b.len) return false;
    return std.mem.eql(StrId, a.slice(), b.slice());
}

fn blocks_overlap(a: *const Block, b: *const Block) bool {
    assert(a.len >= 2 and b.len >= 2);
    assert(a.len <= max_elems and b.len <= max_elems);
    for (a.slice()) |sa| {
        for (b.slice()) |sb| {
            if (sa == sb) return true;
        }
    }
    return false;
}

fn pin_overlapping(
    gpa: Allocator,
    raw: []const RawBlock,
    pinned: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!void {
    assert(raw.len < invalid);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        var j: usize = i + 1;
        while (j < raw.len) : (j += 1) {
            if (blocks_equal(&raw[i].block, &raw[j].block)) continue;
            if (!blocks_overlap(&raw[i].block, &raw[j].block)) continue;
            for (raw[i].block.slice()) |s| try pinned.put(gpa, s, {});
            for (raw[j].block.slice()) |s| try pinned.put(gpa, s, {});
        }
    }
    assert(i == raw.len);
}

fn raw_block_less(_: void, a: RawBlock, b: RawBlock) bool {
    assert(a.block.len >= 2 and b.block.len >= 2);
    if (a.block.elems[0] != b.block.elems[0]) return a.block.elems[0] < b.block.elems[0];
    return a.const_name < b.const_name;
}

fn finalize_candidates(
    gpa: Allocator,
    raw_in: []RawBlock,
    pinned: *const std.AutoHashMapUnmanaged(StrId, void),
) OomError!CandidateSet {
    assert(raw_in.len < invalid);
    std.mem.sort(RawBlock, raw_in, {}, raw_block_less);
    var out: CandidateSet = .{};
    errdefer out.deinit(gpa);
    var total: usize = 0;
    for (raw_in) |rb| {
        var is_pinned = false;
        for (rb.block.slice()) |s| {
            if (pinned.contains(s)) {
                is_pinned = true;
                break;
            }
        }
        if (is_pinned) continue;
        var dup: ?u8 = null;
        var k: u8 = 0;
        while (k < out.count) : (k += 1) {
            if (blocks_equal(&out.blocks[k], &rb.block)) {
                dup = k;
                break;
            }
        }
        if (dup) |bi| {
            try out.const_block.put(gpa, rb.const_name, bi);
            continue;
        }
        if (out.count >= max_blocks or total + rb.block.len > max_elems) continue;
        const bi = out.count;
        out.blocks[bi] = rb.block;
        out.ok[bi] = true;
        out.count += 1;
        total += rb.block.len;
        for (rb.block.slice()) |s| try out.elem_block.put(gpa, s, bi);
        try out.const_block.put(gpa, rb.const_name, bi);
    }
    assert(out.count <= max_blocks);
    return out;
}

// ==================================================================== AST equivariance checker

const WorkKind = enum(u8) { expr, pop_bound };

const WorkItem = struct {
    kind: WorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    count: u16 = 0,
};

const BoundEntry = struct {
    name: StrId,
    /// Block index if this local variable ranges over a candidate symmetric set, else `0xFF`.
    sym_block: u8 = no_block,
};

const no_block: u8 = 0xFF;

const AstChecker = struct {
    gpa: Allocator,
    env: *ModelEnv,
    cand: *CandidateSet,
    work: std.ArrayList(WorkItem) = .empty,
    bounds: [max_bound_depth]BoundEntry = undefined,
    bsp: usize = 0,
    visited_defs: std.AutoHashMapUnmanaged(u64, void) = .empty,
    global_fail: ?[]const u8 = null,

    fn deinit(self: *AstChecker) void {
        assert(self.bsp <= max_bound_depth);
        assert(self.cand.count <= max_blocks);
        self.work.deinit(self.gpa);
        self.visited_defs.deinit(self.gpa);
    }

    fn check_model(self: *AstChecker) OomError!?[]const u8 {
        assert(self.env.frozen);
        assert(self.cand.count > 0);
        try self.seed_roots();
        var steps: u32 = 0;
        while (self.work.pop()) |item| : (steps += 1) {
            if (self.global_fail) |why| return why;
            if (!self.cand.any_remaining()) return self.cand.first_reject;
            if (steps >= max_ast_steps) return "AST analysis budget exceeded";
            switch (item.kind) {
                .pop_bound => {
                    assert(self.bsp >= item.count);
                    self.bsp -= item.count;
                },
                .expr => try self.visit_expr(item.node, item.env),
            }
        }
        return self.global_fail;
    }

    fn seed_roots(self: *AstChecker) OomError!void {
        assert(self.work.items.len == 0);
        assert(self.env.frozen);
        for (self.env.init_preds.items) |p| try self.push_expr(p.node, p.env);
        if (self.env.next_root) |nr| {
            try self.push_expr(nr.node, nr.env);
        } else {
            for (self.env.actions.items) |a| try self.push_expr(a.node, a.env);
        }
        for (self.env.invariants.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.constraints.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.action_constraints.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.implied_inits.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.implied_actions.items) |p| try self.push_expr(p.node, p.env);
        if (self.env.view) |vp| try self.push_expr(vp.node, vp.env);
    }

    fn push_expr(self: *AstChecker, n: NodeId, e: u32) OomError!void {
        assert(e < self.env.cells.items.len);
        assert(self.bsp <= max_bound_depth);
        if (n == invalid) return;
        if (self.work.items.len >= max_ast_work) {
            self.global_fail = "AST analysis stack overflow";
            return;
        }
        try self.work.append(self.gpa, .{ .kind = .expr, .node = n, .env = e });
    }

    fn push_bound_slice(self: *AstChecker, names: []const StrId, sym_block: u8) OomError!bool {
        assert(self.bsp <= max_bound_depth);
        assert(names.len < max_bound_depth);
        if (self.bsp + names.len > max_bound_depth or self.work.items.len >= max_ast_work) {
            self.global_fail = "binder depth exceeded";
            return false;
        }
        for (names) |nm| {
            self.bounds[self.bsp] = .{ .name = nm, .sym_block = sym_block };
            self.bsp += 1;
        }
        try self.work.append(self.gpa, .{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    fn lookup_bound(self: *const AstChecker, name: StrId) ?BoundEntry {
        assert(name != invalid);
        assert(self.bsp <= max_bound_depth);
        var i = self.bsp;
        while (i > 0) {
            i -= 1;
            if (self.bounds[i].name == name) return self.bounds[i];
        }
        return null;
    }

    fn visit_expr(self: *AstChecker, n: NodeId, cur_env: u32) OomError!void {
        assert(n != invalid);
        assert(cur_env < self.env.cells.items.len);
        const store = self.env.store;
        switch (self.env.node(n)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .choose => self.global_fail = "CHOOSE expression present",
            .temporal_quant => self.global_fail = "temporal quantifier present",
            .subexpr => self.global_fail = "subexpression selector present",
            .ident => |id| try self.visit_ref(id.name, id.module_alias, &.{}, cur_env),
            .apply => |ap| {
                const args = self.env.node_ids(ap.args);
                try self.visit_ref(ap.op_name, ap.module_alias, args, cur_env);
                for (args) |a| try self.push_expr(a, cur_env);
            },
            .apply_expr => |ae| {
                try self.push_expr(ae.callee, cur_env);
                for (self.env.node_ids(ae.args)) |a| try self.push_expr(a, cur_env);
            },
            .op => |op| try self.visit_op(op.kind, self.env.node_ids(op.args), cur_env),
            .fcn_apply => |fa| try self.visit_fcn_apply(
                fa.fcn,
                self.env.node_ids(fa.args),
                cur_env,
            ),
            .field_access => |fa| try self.push_expr(fa.rec, cur_env),
            .if_expr => |ie| {
                try self.push_expr(ie.cond, cur_env);
                try self.push_expr(ie.then_br, cur_env);
                try self.push_expr(ie.else_br, cur_env);
            },
            .case_expr => |ce| {
                for (AstStore.get_slice(ast.CaseArm, &store.case_arms, ce.arms)) |arm| {
                    try self.push_expr(arm.guard, cur_env);
                    try self.push_expr(arm.body, cur_env);
                }
                if (ce.other != invalid) try self.push_expr(ce.other, cur_env);
            },
            .let_in => |li| try self.visit_let(li.defs, li.insts, li.body, cur_env),
            .quant => |q| try self.visit_bounds_and_body(q.bounds, q.body, invalid, cur_env),
            .set_filter => |sf| try self.visit_single_bound(sf.bound, sf.pred, cur_env),
            .set_map => |sm| try self.visit_bounds_and_body(sm.bounds, sm.elem, invalid, cur_env),
            .fcn_def => |fd| try self.visit_bounds_and_body(
                fd.bounds,
                fd.body,
                fd.rec_name,
                cur_env,
            ),
            .record, .record_set => |r| {
                for (AstStore.get_slice(ast.FieldNode, &store.field_nodes, r)) |fld| {
                    try self.push_expr(fld.node, cur_env);
                }
            },
            .except => |ex| try self.visit_except(ex.base, ex.updates, cur_env),
            .lambda => |la| try self.visit_lambda(la.params, la.body, cur_env),
            .label => |lb| try self.visit_label(lb.params, lb.body, cur_env),
        }
    }

    fn visit_op(
        self: *AstChecker,
        kind: ast.OpKind,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(cur_env < self.env.cells.items.len);
        assert(args.len < 65536);
        switch (kind) {
            .always, .eventually, .leads_to, .wf, .sf, .guarantee, .cdot => {
                self.global_fail = "temporal/composition operator present";
                return;
            },
            .lt,
            .le,
            .gt,
            .ge,
            .neg,
            .add,
            .sub,
            .mul,
            .div_floor,
            .div_real,
            .mod_op,
            .pow_op,
            .dot_dot,
            => {
                for (args) |a| {
                    if (self.expr_sym_block(a, cur_env)) |b| {
                        self.cand.disqualify(b, "order/arithmetic on symmetric domain");
                    }
                }
            },
            else => {},
        }
        for (args) |a| try self.push_expr(a, cur_env);
    }

    fn visit_fcn_apply(
        self: *AstChecker,
        fcn: NodeId,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(fcn != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (self.is_seq_expr(fcn, cur_env)) {
            for (args) |a| {
                if (self.expr_sym_block(a, cur_env)) |b| {
                    self.cand.disqualify(b, "sequence indexed by symmetric element");
                }
            }
        }
        try self.push_expr(fcn, cur_env);
        for (args) |a| try self.push_expr(a, cur_env);
    }

    fn is_seq_expr(self: *AstChecker, n: NodeId, cur_env: u32) bool {
        assert(n != invalid);
        assert(cur_env < self.env.cells.items.len);
        return switch (self.env.node(n)) {
            .op => |o| o.kind == .tuple or o.kind == .seq_cat,
            .apply => |ap| blk: {
                const args = self.env.node_ids(ap.args);
                const res = self.env.resolve_ref(
                    ap.op_name,
                    ap.module_alias,
                    cur_env,
                    args,
                ) catch break :blk false;
                if (res.kind != .builtin) break :blk false;
                break :blk switch (stdlib.table[res.builtin].info.id) {
                    .append, .tail, .sub_seq, .select_seq, .cons, .front, .reverse => true,
                    else => false,
                };
            },
            else => false,
        };
    }

    fn visit_let(
        self: *AstChecker,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (insts_r.len > 0) {
            self.global_fail = "local INSTANCE in LET";
            return;
        }
        const defs = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        var names: [max_bound_depth]StrId = undefined;
        if (defs.len > max_bound_depth) {
            self.global_fail = "LET definition count exceeded";
            return;
        }
        for (defs, 0..) |d, i| names[i] = self.env.def_of(d).name;
        if (!try self.push_bound_slice(names[0..defs.len], no_block)) return;
        try self.push_expr(body, cur_env);
        for (defs) |d| {
            const def = self.env.def_of(d);
            const params = self.env.def_params(d);
            if (params.len > 0) {
                var pnames: [max_bound_depth]StrId = undefined;
                if (params.len > max_bound_depth) {
                    self.global_fail = "parameter count exceeded";
                    return;
                }
                for (params, 0..) |p, pi| pnames[pi] = p.name;
                if (!try self.push_bound_slice(pnames[0..params.len], no_block)) return;
            }
            try self.push_expr(def.body, cur_env);
        }
    }

    fn visit_single_bound(
        self: *AstChecker,
        bound: ast.Bound,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = AstStore.get_slice(StrId, &self.env.store.str_ids, bound.names);
        const taint = self.set_expr_sym_block(bound.set_node, cur_env) orelse no_block;
        if (!try self.push_bound_slice(names, taint)) return;
        try self.push_expr(body, cur_env);
        try self.push_expr(bound.set_node, cur_env);
    }

    fn visit_bounds_and_body(
        self: *AstChecker,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        rec_name: StrId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var added: u16 = 0;
        if (rec_name != invalid) {
            if (self.bsp >= max_bound_depth) {
                self.global_fail = "binder depth exceeded";
                return;
            }
            self.bounds[self.bsp] = .{ .name = rec_name, .sym_block = no_block };
            self.bsp += 1;
            added += 1;
        }
        for (bounds) |b| {
            const names = AstStore.get_slice(StrId, &self.env.store.str_ids, b.names);
            const taint = self.set_expr_sym_block(b.set_node, cur_env) orelse no_block;
            if (self.bsp + names.len > max_bound_depth) {
                self.bsp -= added;
                self.global_fail = "binder depth exceeded";
                return;
            }
            for (names) |nm| {
                self.bounds[self.bsp] = .{ .name = nm, .sym_block = taint };
                self.bsp += 1;
                added += 1;
            }
        }
        if (added > 0) {
            if (self.work.items.len >= max_ast_work) {
                self.bsp -= added;
                self.global_fail = "AST analysis stack overflow";
                return;
            }
            try self.work.append(self.gpa, .{ .kind = .pop_bound, .count = added });
        }
        try self.push_expr(body, cur_env);
        for (bounds) |b| try self.push_expr(b.set_node, cur_env);
    }

    fn visit_except(
        self: *AstChecker,
        base: NodeId,
        updates_r: ast.RangeSlice,
        cur_env: u32,
    ) OomError!void {
        assert(base != invalid);
        assert(cur_env < self.env.cells.items.len);
        const store = self.env.store;
        try self.push_expr(base, cur_env);
        for (AstStore.get_slice(ast.ExceptUpdate, &store.except_updates, updates_r)) |u| {
            for (AstStore.get_slice(ast.ExceptPathElem, &store.except_paths, u.path)) |pe| {
                if (!pe.is_field) try self.push_expr(pe.key_node, cur_env);
            }
            try self.push_expr(u.value, cur_env);
        }
    }

    fn visit_lambda(
        self: *AstChecker,
        params_r: ast.RangeSlice,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = AstStore.get_slice(StrId, &self.env.store.str_ids, params_r);
        if (!try self.push_bound_slice(names, no_block)) return;
        try self.push_expr(body, cur_env);
    }

    fn visit_label(
        self: *AstChecker,
        params_r: ast.RangeSlice,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = AstStore.get_slice(StrId, &self.env.store.str_ids, params_r);
        if (names.len > 0) {
            if (!try self.push_bound_slice(names, no_block)) return;
        }
        try self.push_expr(body, cur_env);
    }

    fn visit_ref(
        self: *AstChecker,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(name != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (alias == invalid and self.lookup_bound(name) != null) return;
        const res = self.env.resolve_ref(name, alias, cur_env, args) catch {
            self.env.pool.err_msg.clearRetainingCapacity();
            self.global_fail = "unresolved operator reference";
            return;
        };
        switch (res.kind) {
            .builtin => self.check_builtin_ref(res.builtin, args, cur_env),
            .local => try self.check_cell_value(res.cell),
            .value => try self.check_value_for_pinned(res.node),
            .expr, .lambda => try self.push_expr(res.node, res.env),
            .sym => try self.visit_sym_ref(res, args, cur_env),
            .missing => self.global_fail = "unresolved identifier",
        }
    }

    fn check_builtin_ref(
        self: *AstChecker,
        bi: u32,
        args: []const NodeId,
        cur_env: u32,
    ) void {
        assert(bi < stdlib.table.len);
        assert(cur_env < self.env.cells.items.len);
        const id = stdlib.table[bi].info.id;
        if (!is_equivariant_builtin(id)) {
            self.global_fail = "non-equivariant builtin operator";
            return;
        }
        if (is_order_or_arith_builtin(id)) {
            for (args) |a| {
                if (self.expr_sym_block(a, cur_env)) |b| {
                    self.cand.disqualify(b, "order/arithmetic builtin on symmetric domain");
                }
            }
        }
    }

    fn visit_sym_ref(
        self: *AstChecker,
        res: anytype,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(res.kind == .sym);
        assert(cur_env < self.env.cells.items.len);
        switch (res.sym.kind) {
            .variable => {},
            .constant => try self.check_constant_ref(res.name, args, cur_env),
            .def => try self.visit_def_ref(res.sym.id, res.scope),
            .inst => self.global_fail = "opaque instance reference",
            .builtin => self.check_builtin_ref(res.sym.id, args, cur_env),
        }
    }

    fn check_constant_ref(
        self: *AstChecker,
        name: StrId,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(name != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (self.cand.const_block.contains(name)) return;
        if (self.cand.elem_block.get(name)) |b| {
            self.cand.disqualify(b, "direct reference to symmetric model value");
            return;
        }
        const ov = self.env.const_vals.get(name) orelse return;
        if (ov.val != none) try self.check_value_for_pinned(ov.val);
        if (ov.def != invalid) {
            const sc = self.env.over_scope(ov);
            try self.visit_def_ref(ov.def, sc);
        }
        if (ov.builtin != invalid) self.check_builtin_ref(ov.builtin, args, cur_env);
        if (ov.table_len > 0) {
            for (args) |a| {
                if (self.expr_sym_block(a, cur_env)) |b| {
                    self.cand.disqualify(b, "constant table indexed by symmetric element");
                }
            }
        }
    }

    fn visit_def_ref(self: *AstChecker, def_id: DefId, scope_id: u32) OomError!void {
        assert(def_id < self.env.store.defs.items.len);
        assert(scope_id < self.env.scopes.items.len);
        if (self.env.def_over.get(def_id)) |ov| {
            if (ov.val != none) try self.check_value_for_pinned(ov.val);
            if (ov.def != invalid) {
                const osc = self.env.over_scope(ov);
                return self.visit_def_body(ov.def, osc);
            }
            if (ov.builtin != invalid) {
                const id = stdlib.table[ov.builtin].info.id;
                if (!is_equivariant_builtin(id)) {
                    self.global_fail = "non-equivariant overridden operator";
                }
                return;
            }
        }
        return self.visit_def_body(def_id, scope_id);
    }

    fn visit_def_body(self: *AstChecker, def_id: DefId, scope_id: u32) OomError!void {
        assert(def_id < self.env.store.defs.items.len);
        assert(scope_id < self.env.scopes.items.len);
        const key = (@as(u64, def_id) << 32) | scope_id;
        if (self.visited_defs.contains(key)) return;
        if (self.visited_defs.count() >= 4096) {
            self.global_fail = "definition walk limit exceeded";
            return;
        }
        try self.visited_defs.put(self.gpa, key, {});
        const def = self.env.def_of(def_id);
        const def_env = self.env.scopes.items[scope_id].root;
        const params = self.env.def_params(def_id);
        if (params.len > 0) {
            var pnames: [max_bound_depth]StrId = undefined;
            if (params.len > max_bound_depth) {
                self.global_fail = "parameter count exceeded";
                return;
            }
            for (params, 0..) |p, pi| pnames[pi] = p.name;
            if (!try self.push_bound_slice(pnames[0..params.len], no_block)) return;
        }
        try self.push_expr(def.body, def_env);
    }

    fn check_cell_value(self: *AstChecker, cell_idx: u32) OomError!void {
        assert(cell_idx < self.env.cells.items.len);
        assert(self.cand.count <= max_blocks);
        const c = self.env.cells.items[cell_idx];
        if (c.kind == .val and c.a != none) try self.check_value_for_pinned(c.a);
    }

    fn check_value_for_pinned(self: *AstChecker, val: ValueId) OomError!void {
        assert(val != none);
        assert(self.cand.count <= max_blocks);
        if (extract_model_block(self.env, val)) |blk| {
            var i: u8 = 0;
            while (i < self.cand.count) : (i += 1) {
                if (blocks_equal(&self.cand.blocks[i], &blk)) return;
            }
        }
        var found: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer found.deinit(self.gpa);
        if ((try collect_model_vals_in(self.gpa, &self.env.pool, val, &found)) != .complete) {
            self.global_fail = "pinned-value traversal budget exceeded";
            return;
        }
        var it = found.keyIterator();
        while (it.next()) |sp| {
            if (self.cand.elem_block.get(sp.*)) |b| {
                self.cand.disqualify(b, "constant value mentions symmetric element");
            }
        }
    }

    /// Iteratively checks if `root` denotes a candidate symmetric set (zero recursion).
    fn set_expr_sym_block(self: *AstChecker, root: NodeId, cur_env: u32) ?u8 {
        assert(root != invalid);
        assert(cur_env < self.env.cells.items.len);
        var stack: [16]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            const n = stack[sp];
            switch (self.env.node(n)) {
                .ident => |id| {
                    if (id.module_alias == invalid and self.lookup_bound(id.name) != null) continue;
                    const res = self.env.resolve_ref(id.name, id.module_alias, cur_env, &.{}) catch
                        continue;
                    if (res.kind == .sym and res.sym.kind == .constant) {
                        if (self.cand.const_block.get(res.name)) |b| return b;
                    }
                },
                .set_filter => |sf| {
                    if (sp < stack.len) {
                        stack[sp] = sf.bound.set_node;
                        sp += 1;
                    }
                },
                .op => |o| switch (o.kind) {
                    .cup, .cap, .set_diff => {
                        const args = self.env.node_ids(o.args);
                        for (args) |a| {
                            if (sp < stack.len) {
                                stack[sp] = a;
                                sp += 1;
                            }
                        }
                    },
                    else => {},
                },
                else => {},
            }
        }
        return null;
    }

    /// Returns the candidate block index if `n` directly refers to a symmetric element/bound var.
    fn expr_sym_block(self: *AstChecker, n: NodeId, cur_env: u32) ?u8 {
        assert(n != invalid);
        assert(cur_env < self.env.cells.items.len);
        return switch (self.env.node(n)) {
            .ident => |id| blk: {
                if (id.module_alias == invalid) {
                    if (self.lookup_bound(id.name)) |be| {
                        break :blk if (be.sym_block != no_block) be.sym_block else null;
                    }
                }
                const res = self.env.resolve_ref(id.name, id.module_alias, cur_env, &.{}) catch
                    break :blk null;
                if (res.kind == .sym and res.sym.kind == .constant) {
                    break :blk self.cand.const_block.get(res.name) orelse
                        self.cand.elem_block.get(res.name);
                }
                break :blk null;
            },
            else => null,
        };
    }
};

/// Explicit allowlist of provably equivariant (model-value permutation-preserving) builtins.
/// Any builtin NOT listed here (`TLCGet`, `TLCSet`, `ToString`, `Permutations`, `SortSeq`,
/// `SetToSeq`, `FoldSet`, `RandomElement`, `TLCModelValue`, `TLCFP`, `IO*`, `Json*`, `CBOR*`,
/// `Print`, `JavaTime`, etc.) causes conservative fallback.
fn is_equivariant_builtin(id: stdlib.Fn) bool {
    assert(@intFromEnum(id) < std.enums.values(stdlib.Fn).len);
    const ok = switch (id) {
        .nat, .int_set, .real_set, .boolean_set, .string_set, .empty_bag, .infinity => true,
        .plus, .minus, .times, .lt, .le, .gt, .ge, .div_floor, .div_real => true,
        .mod_op, .pow_op, .dot_dot, .uminus => true,
        .bit_and, .bit_or, .bit_xor, .bit_not, .shift_r => true,
        .sum_set, .product_set, .max, .min, .atoi, .dyadic_reduce, .choose_binom => true,
        .cup, .cap, .set_minus, .is_finite_set, .cardinality, .k_subset => true,
        .colon_gt, .at_at, .range, .is_injective, .anti_function => true,
        .restrict, .restrict_domain, .restrict_values => true,
        .concat, .seq, .len, .append, .head, .tail, .sub_seq, .select_seq => true,
        .to_set, .reverse, .cons, .front, .last, .is_prefix, .is_suffix, .contains => true,
        .remove_first, .insert_at, .remove_at, .replace_at => true,
        .select_in_seq, .select_last_in_seq, .longest_common_prefix => true,
        .bounded_seq, .seq_of, .replace_all_subseqs => true,
        .fold_seq, .fold_left, .fold_right => true,
        .is_a_bag, .bag_to_set, .set_to_bag, .bag_in, .bag_plus, .bag_minus => true,
        .bag_union, .sq_subseteq, .sub_bag, .bag_of_all, .bag_cardinality, .copies_in => true,
        .assert_op, .assert_eq, .tlc_eval, .tlc_noop, .tlc_defer, .tlc_cache, .quantify => true,
        .graph_simple_path, .graph_are_connected_in, .graph_is_strongly_connected => true,
        .ugraph_simple_path, .ugraph_are_connected_in, .ugraph_connected_components => true,
        else => false,
    };
    assert(!ok or id != .tlc_get);
    return ok;
}

fn is_order_or_arith_builtin(id: stdlib.Fn) bool {
    assert(@intFromEnum(id) < std.enums.values(stdlib.Fn).len);
    const res = switch (id) {
        .lt, .le, .gt, .ge, .plus, .minus, .times, .div_floor, .div_real => true,
        .mod_op, .pow_op, .dot_dot, .uminus, .min, .max, .sum_set, .product_set => true,
        .bit_and, .bit_or, .bit_xor, .bit_not, .shift_r => true,
        else => false,
    };
    assert(!res or is_equivariant_builtin(id));
    return res;
}

// ==================================================================== concrete trace parser

pub const ParsedTrace = struct {
    rows: std.ArrayList(ValueId) = .empty,
    state_count: u32 = 0,
    var_count: u32 = 0,

    pub fn deinit(self: *ParsedTrace, gpa: Allocator) void {
        assert(self.rows.items.len == @as(usize, self.state_count) * self.var_count);
        assert(self.state_count <= max_replay_states);
        self.rows.deinit(gpa);
        self.* = .{};
    }

    pub fn row(self: *const ParsedTrace, idx: u32) []const ValueId {
        assert(idx < self.state_count);
        assert(self.var_count > 0);
        const n: usize = self.var_count;
        return self.rows.items[@as(usize, idx) * n ..][0..n];
    }
};

fn collect_all_model_names(
    gpa: Allocator,
    env: *const ModelEnv,
    out: *std.AutoHashMapUnmanaged(StrId, void),
) OomError!WalkStatus {
    assert(env.frozen);
    assert(out.count() == 0);
    var cit = env.const_vals.iterator();
    while (cit.next()) |e| {
        if (e.value_ptr.val != none) {
            if ((try collect_model_vals_in(gpa, &env.pool, e.value_ptr.val, out)) != .complete) {
                return .budget_exceeded;
            }
        }
    }
    if ((try collect_env_override_vals(gpa, env, out)) != .complete) {
        return .budget_exceeded;
    }
    for (env.cfg.constants.items) |c| {
        if (c.kind == .model_val and c.str_val != invalid) try out.put(gpa, c.str_val, {});
    }
    return .complete;
}

/// Parses a TLC-formatted `trace_text` (including `--diff-trace` and `(unchanged)`) into
/// promoted `ValueId` state rows. Returns `null` if any value cannot be parsed cleanly.
pub fn parse_trace_states(
    gpa: Allocator,
    env: *ModelEnv,
    trace_text: []const u8,
) OomError!?ParsedTrace {
    assert(env.frozen);
    const n = env.var_count();
    if (n == 0 or trace_text.len == 0) return null;
    var model_names: std.AutoHashMapUnmanaged(StrId, void) = .empty;
    defer model_names.deinit(gpa);
    if ((try collect_all_model_names(gpa, env, &model_names)) != .complete) return null;
    var out: ParsedTrace = .{ .var_count = n };
    errdefer out.deinit(gpa);
    var pos: usize = 0;
    while (pos < trace_text.len) {
        while (pos < trace_text.len and
            (trace_text[pos] == '\n' or trace_text[pos] == '\r'))
        {
            pos += 1;
        }
        if (pos >= trace_text.len) break;
        if (!std.mem.startsWith(u8, trace_text[pos..], "State ")) return null;
        const nl = std.mem.indexOfScalarPos(u8, trace_text, pos, '\n') orelse trace_text.len;
        const body_start = if (nl < trace_text.len) nl + 1 else trace_text.len;
        const next_state = find_next_state_header(trace_text, body_start);
        if (out.state_count >= max_replay_states) return null;
        const ok = try parse_one_state(
            gpa,
            env,
            &model_names,
            trace_text[body_start..next_state],
            &out,
        );
        if (!ok) {
            out.deinit(gpa);
            return null;
        }
        pos = next_state;
    }
    if (out.state_count == 0) {
        out.deinit(gpa);
        return null;
    }
    assert(out.rows.items.len == @as(usize, out.state_count) * n);
    return out;
}

fn find_next_state_header(text: []const u8, start: usize) usize {
    assert(start <= text.len);
    var p = start;
    while (p < text.len) {
        if ((p == start or text[p - 1] == '\n') and
            std.mem.startsWith(u8, text[p..], "State "))
        {
            return p;
        }
        p = if (std.mem.indexOfScalarPos(u8, text, p, '\n')) |nl| nl + 1 else text.len;
    }
    assert(p == text.len);
    return text.len;
}

fn parse_one_state(
    gpa: Allocator,
    env: *ModelEnv,
    model_names: *const std.AutoHashMapUnmanaged(StrId, void),
    body: []const u8,
    out: *ParsedTrace,
) OomError!bool {
    assert(out.var_count == env.var_count());
    const n: usize = out.var_count;
    const base = out.rows.items.len;
    try out.rows.resize(gpa, base + n);
    var committed = false;
    defer if (!committed) out.rows.shrinkRetainingCapacity(base);
    const slot = out.rows.items[base .. base + n];
    if (out.state_count > 0) {
        @memcpy(slot, out.rows.items[base - n .. base]);
    } else {
        @memset(slot, none);
    }
    const trimmed = std.mem.trim(u8, body, " \t\r\n");
    if (std.mem.eql(u8, trimmed, "(unchanged)")) {
        if (out.state_count == 0) return false;
        out.state_count += 1;
        committed = true;
        return true;
    }
    var p: usize = 0;
    while (p < trimmed.len) {
        while (p < trimmed.len and std.ascii.isWhitespace(trimmed[p])) p += 1;
        if (p >= trimmed.len) break;
        if (std.mem.startsWith(u8, trimmed[p..], "/\\")) {
            p += 2;
            while (p < trimmed.len and
                (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
        }
        const name_start = p;
        while (p < trimmed.len and is_ident_char(trimmed[p])) p += 1;
        if (p == name_start) return false;
        const vname = trimmed[name_start..p];
        const sid = env.strings.lookup(vname) orelse return false;
        const vidx = env.var_index.get(sid) orelse return false;
        while (p < trimmed.len and
            (trimmed[p] == ' ' or trimmed[p] == '\t')) p += 1;
        if (p >= trimmed.len or trimmed[p] != '=') return false;
        p += 1;
        var vp: ValueParser = .{
            .gpa = gpa,
            .env = env,
            .model_names = model_names,
            .src = trimmed,
            .pos = p,
        };
        defer vp.deinit();
        const val = (try vp.parse_value()) orelse return false;
        const prom = env.pool.promote(val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        slot[vidx] = prom;
        p = vp.pos;
        env.reset_scratch();
    }
    for (slot) |v| if (v == none) return false;
    out.state_count += 1;
    committed = true;
    assert(out.rows.items.len == @as(usize, out.state_count) * n);
    return true;
}

fn is_ident_char(c: u8) bool {
    const ok = std.ascii.isAlphanumeric(c) or c == '_';
    assert(ok == (std.ascii.isAlphabetic(c) or std.ascii.isDigit(c) or c == '_'));
    return ok;
}

const ContainerKind = enum(u8) { tuple, set_enum, record, fcn };

const ParseFrame = struct {
    kind: ContainerKind,
    val_base: u32,
    key_base: u32,
    field_base: u32,
    expect_val: bool = false,
};

const ValueParser = struct {
    gpa: Allocator,
    env: *ModelEnv,
    model_names: *const std.AutoHashMapUnmanaged(StrId, void),
    src: []const u8,
    pos: usize,
    frames: [max_parse_depth]ParseFrame = undefined,
    fsp: usize = 0,
    vals: std.ArrayList(ValueId) = .empty,
    keys: std.ArrayList(ValueId) = .empty,
    fields: std.ArrayList(StrId) = .empty,
    str_buf: std.ArrayList(u8) = .empty,

    fn deinit(self: *ValueParser) void {
        assert(self.fsp <= max_parse_depth);
        assert(self.pos <= self.src.len);
        self.vals.deinit(self.gpa);
        self.keys.deinit(self.gpa);
        self.fields.deinit(self.gpa);
        self.str_buf.deinit(self.gpa);
    }

    fn skip_ws(self: *ValueParser) void {
        assert(self.pos <= self.src.len);
        while (self.pos < self.src.len and std.ascii.isWhitespace(self.src[self.pos])) {
            self.pos += 1;
        }
        assert(self.pos <= self.src.len);
    }

    fn parse_value(self: *ValueParser) OomError!?ValueId {
        assert(self.fsp == 0);
        assert(self.vals.items.len == 0);
        var steps: u32 = 0;
        var need_expr = true;
        while (steps < max_parse_steps) : (steps += 1) {
            self.skip_ws();
            if (need_expr) {
                const opened = (try self.parse_expr_start()) orelse return null;
                need_expr = opened;
                continue;
            }
            if (self.fsp == 0) {
                if (self.vals.items.len != 1) return null;
                return self.vals.pop().?;
            }
            const cont = (try self.advance_container()) orelse return null;
            need_expr = cont;
        }
        return null;
    }

    fn parse_expr_start(self: *ValueParser) OomError!?bool {
        assert(self.pos <= self.src.len);
        assert(self.fsp <= max_parse_depth);
        if (self.pos >= self.src.len) return null;
        if (self.starts_with("<<")) return self.open_seq();
        if (self.src[self.pos] == '{') return self.open_set();
        if (self.src[self.pos] == '[') return self.open_record();
        if (self.src[self.pos] == '(') return self.open_fcn();
        if (self.src[self.pos] == '"') {
            const v = (try self.parse_string_val()) orelse return null;
            try self.vals.append(self.gpa, v);
            return false;
        }
        if (self.src[self.pos] == '-' or std.ascii.isDigit(self.src[self.pos])) {
            const v = (try self.parse_int_or_interval()) orelse return null;
            try self.vals.append(self.gpa, v);
            return false;
        }
        if (is_ident_char(self.src[self.pos])) {
            const v = (try self.parse_ident_val()) orelse return null;
            try self.vals.append(self.gpa, v);
            return false;
        }
        return null;
    }

    fn starts_with(self: *const ValueParser, lit: []const u8) bool {
        assert(lit.len > 0);
        assert(self.pos <= self.src.len);
        return std.mem.startsWith(u8, self.src[self.pos..], lit);
    }

    fn open_seq(self: *ValueParser) OomError!?bool {
        assert(self.starts_with("<<"));
        self.pos += 2;
        self.skip_ws();
        if (self.starts_with(">>")) {
            self.pos += 2;
            const empty_t = self.env.pool.mk_tuple(&.{}) catch return null;
            try self.vals.append(self.gpa, empty_t);
            return false;
        }
        return self.push_frame(.tuple);
    }

    fn open_set(self: *ValueParser) OomError!?bool {
        assert(self.src[self.pos] == '{');
        self.pos += 1;
        self.skip_ws();
        if (self.pos < self.src.len and self.src[self.pos] == '}') {
            self.pos += 1;
            const empty_s = self.env.pool.mk_set_raw(&.{}) catch return null;
            try self.vals.append(self.gpa, empty_s);
            return false;
        }
        return self.push_frame(.set_enum);
    }

    fn open_record(self: *ValueParser) OomError!?bool {
        assert(self.src[self.pos] == '[');
        self.pos += 1;
        if ((try self.push_frame(.record)) == null) return null;
        return self.read_record_field();
    }

    fn open_fcn(self: *ValueParser) OomError!?bool {
        assert(self.src[self.pos] == '(');
        self.pos += 1;
        return self.push_frame(.fcn);
    }

    fn push_frame(self: *ValueParser, kind: ContainerKind) OomError!?bool {
        assert(self.pos <= self.src.len);
        if (self.fsp >= max_parse_depth) return null;
        self.frames[self.fsp] = .{
            .kind = kind,
            .val_base = @intCast(self.vals.items.len),
            .key_base = @intCast(self.keys.items.len),
            .field_base = @intCast(self.fields.items.len),
        };
        self.fsp += 1;
        assert(self.fsp <= max_parse_depth);
        return true;
    }

    fn read_record_field(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0 and self.frames[self.fsp - 1].kind == .record);
        self.skip_ws();
        if (self.pos >= self.src.len) return null;
        const sid: StrId = if (self.src[self.pos] == '"') blk: {
            if (!try self.read_escaped_string()) return null;
            break :blk (try self.intern_or_lookup(self.str_buf.items)) orelse return null;
        } else blk: {
            const st = self.pos;
            while (self.pos < self.src.len and is_ident_char(self.src[self.pos])) self.pos += 1;
            if (self.pos == st) return null;
            break :blk (try self.intern_or_lookup(self.src[st..self.pos])) orelse return null;
        };
        self.skip_ws();
        if (!self.starts_with("|->")) return null;
        self.pos += 3;
        try self.fields.append(self.gpa, sid);
        return true;
    }

    fn intern_or_lookup(self: *ValueParser, text: []const u8) OomError!?StrId {
        assert(text.len <= std.math.maxInt(u32));
        assert(self.env.frozen);
        if (self.env.strings.lookup(text)) |s| return s;
        if (self.env.strings.read_only) return null;
        return try self.env.strings.intern(self.gpa, text);
    }

    fn advance_container(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0);
        const top = &self.frames[self.fsp - 1];
        switch (top.kind) {
            .tuple => {
                if (self.pos < self.src.len and self.src[self.pos] == ',') {
                    self.pos += 1;
                    return true;
                }
                if (!self.starts_with(">>")) return null;
                self.pos += 2;
                const items = self.vals.items[top.val_base..];
                const tv = self.env.pool.mk_tuple(items) catch |e| return oom_or_null(bool, e);
                self.vals.shrinkRetainingCapacity(top.val_base);
                self.fsp -= 1;
                try self.vals.append(self.gpa, tv);
                return false;
            },
            .set_enum => {
                if (self.pos < self.src.len and self.src[self.pos] == ',') {
                    self.pos += 1;
                    return true;
                }
                if (self.pos >= self.src.len or self.src[self.pos] != '}') return null;
                self.pos += 1;
                const items = self.vals.items[top.val_base..];
                const sv = self.env.pool.mk_set_raw(items) catch |e| return oom_or_null(bool, e);
                self.vals.shrinkRetainingCapacity(top.val_base);
                self.fsp -= 1;
                try self.vals.append(self.gpa, sv);
                return false;
            },
            .record => return self.advance_record(),
            .fcn => return self.advance_fcn(),
        }
    }

    fn advance_record(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0 and self.frames[self.fsp - 1].kind == .record);
        const top = self.frames[self.fsp - 1];
        if (self.pos < self.src.len and self.src[self.pos] == ',') {
            self.pos += 1;
            return self.read_record_field();
        }
        if (self.pos >= self.src.len or self.src[self.pos] != ']') return null;
        self.pos += 1;
        const names = self.fields.items[top.field_base..];
        const vals = self.vals.items[top.val_base..];
        if (names.len != vals.len) return null;
        const rv = self.env.pool.mk_record(names, vals) catch |e| return oom_or_null(bool, e);
        self.fields.shrinkRetainingCapacity(top.field_base);
        self.vals.shrinkRetainingCapacity(top.val_base);
        self.fsp -= 1;
        try self.vals.append(self.gpa, rv);
        return false;
    }

    fn advance_fcn(self: *ValueParser) OomError!?bool {
        assert(self.fsp > 0 and self.frames[self.fsp - 1].kind == .fcn);
        const top = &self.frames[self.fsp - 1];
        if (!top.expect_val) {
            if (!self.starts_with(":>")) return null;
            self.pos += 2;
            const k = self.vals.pop() orelse return null;
            try self.keys.append(self.gpa, k);
            top.expect_val = true;
            return true;
        }
        if (self.starts_with("@@")) {
            self.pos += 2;
            top.expect_val = false;
            return true;
        }
        if (self.pos >= self.src.len or self.src[self.pos] != ')') return null;
        self.pos += 1;
        const ks = self.keys.items[top.key_base..];
        const vs = self.vals.items[top.val_base..];
        if (ks.len != vs.len) return null;
        const fv = self.env.pool.mk_fcn_pairs(ks, vs) catch |e| return oom_or_null(bool, e);
        self.keys.shrinkRetainingCapacity(top.key_base);
        self.vals.shrinkRetainingCapacity(top.val_base);
        self.fsp -= 1;
        try self.vals.append(self.gpa, fv);
        return false;
    }

    fn read_escaped_string(self: *ValueParser) OomError!bool {
        assert(self.pos < self.src.len and self.src[self.pos] == '"');
        self.pos += 1;
        self.str_buf.clearRetainingCapacity();
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            self.pos += 1;
            if (c == '"') return true;
            if (c != '\\') {
                try self.str_buf.append(self.gpa, c);
                continue;
            }
            if (self.pos >= self.src.len) return false;
            const esc = self.src[self.pos];
            self.pos += 1;
            const out_c: u8 = switch (esc) {
                '\\' => '\\',
                '"' => '"',
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'f' => 0x0c,
                else => esc,
            };
            try self.str_buf.append(self.gpa, out_c);
        }
        assert(self.pos == self.src.len);
        return false;
    }

    fn parse_string_val(self: *ValueParser) OomError!?ValueId {
        assert(self.src[self.pos] == '"');
        if (!try self.read_escaped_string()) return null;
        const v = self.env.pool.mk_str_text(self.str_buf.items) catch |e|
            return oom_or_null(ValueId, e);
        assert(v != none);
        return v;
    }

    fn parse_int_or_interval(self: *ValueParser) OomError!?ValueId {
        assert(self.pos < self.src.len);
        const lo = self.read_i64() orelse return null;
        if (self.starts_with("..")) {
            self.pos += 2;
            const hi = self.read_i64() orelse return null;
            return self.env.pool.mk_interval(lo, hi) catch |e| return oom_or_null(ValueId, e);
        }
        const v = self.env.pool.mk_int(lo) catch |e| return oom_or_null(ValueId, e);
        assert(v != none);
        return v;
    }

    fn read_i64(self: *ValueParser) ?i64 {
        assert(self.pos <= self.src.len);
        const st = self.pos;
        if (self.pos < self.src.len and self.src[self.pos] == '-') self.pos += 1;
        const dig_start = self.pos;
        while (self.pos < self.src.len and std.ascii.isDigit(self.src[self.pos])) self.pos += 1;
        if (self.pos == dig_start) return null;
        assert(self.pos > st);
        return std.fmt.parseInt(i64, self.src[st..self.pos], 10) catch null;
    }

    fn parse_ident_val(self: *ValueParser) OomError!?ValueId {
        assert(self.pos < self.src.len);
        const st = self.pos;
        while (self.pos < self.src.len and is_ident_char(self.src[self.pos])) self.pos += 1;
        assert(self.pos > st);
        const tok = self.src[st..self.pos];
        if (std.mem.eql(u8, tok, "TRUE")) return self.env.pool.mk_bool(true);
        if (std.mem.eql(u8, tok, "FALSE")) return self.env.pool.mk_bool(false);
        if (std.mem.eql(u8, tok, "Nat")) {
            return self.env.pool.mk_inf(.inf_nat) catch |e| return oom_or_null(ValueId, e);
        }
        if (std.mem.eql(u8, tok, "Int")) {
            return self.env.pool.mk_inf(.inf_int) catch |e| return oom_or_null(ValueId, e);
        }
        if (std.mem.eql(u8, tok, "STRING")) {
            return self.env.pool.mk_inf(.inf_string) catch |e| return oom_or_null(ValueId, e);
        }
        const sid = self.env.strings.lookup(tok) orelse return null;
        if (!self.model_names.contains(sid)) return null;
        return self.env.pool.mk_model(sid) catch |e| return oom_or_null(ValueId, e);
    }
};

fn oom_or_null(comptime T: type, err: value.Error) OomError!?T {
    assert(err == error.OutOfMemory or err == error.EvalFailed);
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => null,
    };
}

// ==================================================================== unreduced replay & refine

fn rows_equal(env: *ModelEnv, a: []const ValueId, b: []const ValueId) OomError!bool {
    assert(a.len == b.len);
    assert(a.len == env.var_count());
    for (a, b) |av, bv| {
        if (av == bv) continue;
        const eq = env.pool.value_eq(av, bv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!eq) return false;
    }
    return true;
}

fn state_in_model(
    env: *ModelEnv,
    prev: ?[]const ValueId,
    cur: []const ValueId,
) OomError!?bool {
    assert(cur.len == env.var_count());
    assert(env.frozen);
    for (env.constraints.items) |cp| {
        const ok = env.eval_pred(cp, cur, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (!ok) return false;
    }
    if (prev) |pr| {
        for (env.action_constraints.items) |acp| {
            const ok = env.eval_pred(acp, pr, cur) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            if (!ok) return false;
        }
    }
    return true;
}

/// Independently replays a counterexample trace reported under `--auto-symmetry` against
/// unreduced `ModelEnv` semantics. Returns `true` iff the trace is a genuine unreduced
/// counterexample for `res.status`; `false` triggers safe fallback to unreduced BFS.
pub fn verify_counterexample_trace(
    gpa: Allocator,
    env: *ModelEnv,
    res: *const types.CheckResult,
) OomError!bool {
    assert(env.frozen);
    assert(env.symmetry == null);
    if (res.status == .ok or res.status == .assumption) return true;
    if (res.status == .runtime_error) return false;
    const text = res.trace_text orelse return false;
    var trace = (try parse_trace_states(gpa, env, text)) orelse return false;
    defer trace.deinit(gpa);
    if (!try replay_init_and_steps(gpa, env, &trace)) return false;
    return verify_terminal_violation(gpa, env, &trace, res);
}

fn replay_init_and_steps(
    gpa: Allocator,
    env: *ModelEnv,
    trace: *const ParsedTrace,
) OomError!bool {
    assert(trace.state_count >= 1);
    assert(env.symmetry == null);
    const n = env.var_count();
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.reset_scratch();
    env.eval_init(&rows) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            env.reset_scratch();
            return false;
        },
    };
    const init_ok = try row_in_list(env, rows.items, n, trace.row(0));
    env.reset_scratch();
    if (!init_ok) return false;
    var i: u32 = 0;
    while (i + 1 < trace.state_count) : (i += 1) {
        const prev: ?[]const ValueId = if (i > 0) trace.row(i - 1) else null;
        const ok_in = (try state_in_model(env, prev, trace.row(i))) orelse {
            env.reset_scratch();
            return false;
        };
        env.reset_scratch();
        if (!ok_in) return false;
        rows.clearRetainingCapacity();
        acts.clearRetainingCapacity();
        env.eval_next(trace.row(i), &rows, &acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => {
                env.reset_scratch();
                return false;
            },
        };
        const step_ok = try row_in_list(env, rows.items, n, trace.row(i + 1));
        env.reset_scratch();
        if (!step_ok) return false;
    }
    return true;
}

fn row_in_list(
    env: *ModelEnv,
    rows: []const ValueId,
    n: u32,
    target: []const ValueId,
) OomError!bool {
    assert(n > 0 and target.len == n);
    assert(rows.len % n == 0);
    var off: usize = 0;
    while (off < rows.len) : (off += n) {
        if (try rows_equal(env, rows[off .. off + n], target)) return true;
    }
    return false;
}

fn verify_terminal_violation(
    gpa: Allocator,
    env: *ModelEnv,
    trace: *const ParsedTrace,
    res: *const types.CheckResult,
) OomError!bool {
    assert(trace.state_count >= 1);
    assert(env.symmetry == null);
    const last = trace.row(trace.state_count - 1);
    const prev: ?[]const ValueId = if (trace.state_count >= 2)
        trace.row(trace.state_count - 2)
    else
        null;
    defer env.reset_scratch();
    switch (res.status) {
        .invariant => return verify_invariant_violated(env, last, trace.state_count == 1, res),
        .deadlock => return verify_deadlock_at(gpa, env, prev, last),
        .action_property => {
            const pr = prev orelse return false;
            return verify_action_prop_violated(env, pr, last, res);
        },
        .assertion => return verify_assertion_at(env, last, trace.state_count == 1),
        else => return false,
    }
}

fn verify_invariant_violated(
    env: *ModelEnv,
    state: []const ValueId,
    is_init: bool,
    res: *const types.CheckResult,
) OomError!bool {
    assert(state.len == env.var_count());
    assert(res.status == .invariant);
    const want = res.violated_name;
    for (env.invariants.items) |inv| {
        if (want) |w| if (!std.mem.eql(u8, env.name_text(inv.name), w)) continue;
        const ok = env.eval_pred(inv, state, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) return true;
    }
    if (is_init) {
        for (env.implied_inits.items) |ii| {
            if (want) |w| if (!std.mem.eql(u8, env.name_text(ii.name), w)) continue;
            const ok = env.eval_pred(ii, state, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (!ok) return true;
        }
    }
    return false;
}

fn verify_deadlock_at(
    gpa: Allocator,
    env: *ModelEnv,
    prev: ?[]const ValueId,
    state: []const ValueId,
) OomError!bool {
    assert(state.len == env.var_count());
    assert(env.symmetry == null);
    const in_m = (try state_in_model(env, prev, state)) orelse return false;
    if (!in_m) return false;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(state, &rows, &acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    return acts.items.len == 0;
}

fn verify_action_prop_violated(
    env: *ModelEnv,
    prev: []const ValueId,
    cur: []const ValueId,
    res: *const types.CheckResult,
) OomError!bool {
    assert(prev.len == env.var_count() and cur.len == env.var_count());
    assert(res.status == .action_property);
    const want = res.violated_name;
    for (env.implied_actions.items) |ap| {
        if (want) |w| if (!std.mem.eql(u8, env.name_text(ap.name), w)) continue;
        const ok = env.eval_pred(ap, prev, cur) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) return true;
    }
    return false;
}

fn verify_assertion_at(
    env: *ModelEnv,
    state: []const ValueId,
    is_init: bool,
) OomError!bool {
    assert(state.len == env.var_count());
    assert(env.frozen);
    for (env.invariants.items) |inv| {
        env.ctx.assert_failed = false;
        _ = env.eval_pred(inv, state, null) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => if (env.ctx.assert_failed) return true,
        };
    }
    if (is_init) {
        for (env.implied_inits.items) |ii| {
            env.ctx.assert_failed = false;
            _ = env.eval_pred(ii, state, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => if (env.ctx.assert_failed) return true,
            };
        }
    }
    return false;
}

/// Refines `r.eval_nested` for non-initial invariant evaluation failures to match Java TLC's
/// `ModelChecker.java` `keepCallStack` replay semantics: an in-model state exits 76 unless
/// replaying `Next` from its predecessor hits another failing unseen successor (exit 75).
pub fn refine_invariant_eval_nested(
    gpa: Allocator,
    env: *ModelEnv,
    res: *types.CheckResult,
) OomError!void {
    assert(env.frozen);
    if (res.status != .runtime_error or res.eval_code != types.eval_code_invariant) return;
    if (!res.eval_nested or res.initial_violation) return;
    const msg = res.message orelse return;
    const is_cmp_or_eq = std.mem.indexOf(u8, msg, "Attempted to compare ") != null or
        std.mem.indexOf(u8, msg, "Attempted to check equality of ") != null;
    if (!is_cmp_or_eq) return;
    const text = res.trace_text orelse return;
    var trace = (try parse_trace_states(gpa, env, text)) orelse return;
    defer trace.deinit(gpa);
    if (trace.state_count < 2) return;
    const pred = trace.row(trace.state_count - 2);
    const fail = trace.row(trace.state_count - 1);
    defer env.reset_scratch();
    const in_m = (try state_in_model(env, pred, fail)) orelse return;
    if (!in_m) return;
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(gpa);
    env.eval_next(pred, &rows, &acts) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return,
    };
    const n = env.var_count();
    var off: usize = 0;
    while (off < rows.items.len) : (off += n) {
        const succ = rows.items[off .. off + n];
        if (try rows_equal(env, succ, fail)) continue;
        const sm = (try state_in_model(env, pred, succ)) orelse return;
        if (!sm) continue;
        for (env.invariants.items) |inv| {
            _ = env.eval_pred(inv, succ, null) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return,
            };
        }
    }
    res.eval_nested = false;
    assert(res.exit_code() == types.exit_eval_invariant);
}

// ==================================================================== unit tests

const testing = std.testing;
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");

const TestHarness = struct {
    strings: intern.StringPool,
    store: AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    env_ready: bool = false,

    fn init_in_place(h: *TestHarness, tla_src: []const u8, cfg_src: []const u8) !void {
        assert(tla_src.len > 0 and cfg_src.len > 0);
        try intern.StringPool.init_in_place(&h.strings, testing.allocator);
        errdefer h.strings.deinit(testing.allocator);
        AstStore.init_in_place(&h.store);
        errdefer h.store.deinit(testing.allocator);
        ast.CfgSpec.init_in_place(&h.cfg);
        errdefer h.cfg.deinit(testing.allocator);
        h.env_ready = false;
        const root = try parser.parse_module(
            testing.allocator,
            &h.strings,
            &h.store,
            tla_src,
        );
        try cfg_parser.parse(testing.allocator, &h.strings, cfg_src, &h.cfg);
        try ModelEnv.init_in_place(&h.env, testing.allocator, &h.strings, &h.store, root, &h.cfg);
        h.env_ready = true;
        assert(h.env.frozen);
    }

    fn deinit(self: *TestHarness) void {
        assert(!self.env_ready or self.env.frozen);
        if (self.env_ready) self.env.deinit();
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
        self.env_ready = false;
        assert(!self.env_ready);
    }
};

test "auto_symmetry detects clean model-value constant set without EXTENDS TLC" {
    const tla =
        \\---- MODULE CleanSym ----
        \\CONSTANT P
        \\VARIABLE f
        \\Init == f = [p \in P |-> "a"]
        \\Next == \E p \in P : f' = [f EXCEPT ![p] = "b"]
        \\Inv == \A p \in P : f[p] \in {"a", "b"}
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\nINVARIANT Inv\n";
    var h: TestHarness = undefined;
    try h.init_in_place(tla, cfg);
    defer h.deinit();
    const setup = try analyze_and_install(
        testing.allocator,
        &h.strings,
        &h.store,
        &h.env,
        .{ .auto_symmetry = true },
    );
    try testing.expect(setup.active);
    try testing.expectEqual(@as(u8, 1), setup.block_count);
    try testing.expectEqual(@as(u16, 3), setup.total_elems);
    try testing.expectEqual(@as(u64, 6), setup.group_order);
    try testing.expect(h.env.symmetry != null);
}

test "auto_symmetry rejects pinned model value, CHOOSE, ToString, TLCGet" {
    const pinned_tla =
        \\---- MODULE Pinned ----
        \\CONSTANTS P, Leader
        \\VARIABLE x
        \\Init == x = Leader
        \\Next == x' \in P
        \\====
    ;
    const pinned_cfg = "CONSTANTS P = {p1, p2, p3}\nLeader = p1\nINIT Init\nNEXT Next\n";
    {
        var h: TestHarness = undefined;
        try h.init_in_place(pinned_tla, pinned_cfg);
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
    const choose_tla =
        \\---- MODULE ChooseSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x = CHOOSE p \in P : TRUE
        \\Next == x' \in P
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(choose_tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
        try testing.expectEqualStrings("CHOOSE expression present", s.fallback_reason.?);
    }
    const tostr_tla =
        \\---- MODULE ToStrSym ----
        \\EXTENDS TLC
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' \in P
        \\Inv == ToString(x) # "p1"
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(
            tostr_tla,
            "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nINVARIANT Inv\n",
        );
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
    const tlcget_tla =
        \\---- MODULE TlcGetSym ----
        \\EXTENDS TLC, Naturals
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == TLCGet("level") < 2 /\ x' \in P
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(tlcget_tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
}

test "auto_symmetry rejects asymmetric VIEW and liveness" {
    const view_tla =
        \\---- MODULE AsymView ----
        \\EXTENDS TLC
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' \in P
        \\V == ToString(x)
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(
            view_tla,
            "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nVIEW V\n",
        );
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
    }
    const live_tla =
        \\---- MODULE LiveSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' \in P
        \\Spec == Init /\ [][Next]_x
        \\Prop == <>(x \in P)
        \\====
    ;
    {
        var h: TestHarness = undefined;
        try h.init_in_place(
            live_tla,
            "CONSTANT P = {p1, p2}\nSPECIFICATION Spec\nPROPERTY Prop\n",
        );
        defer h.deinit();
        const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
        try testing.expect(!s.active);
        try testing.expectEqualStrings("liveness/fairness active", s.fallback_reason.?);
    }
}

test "parse_trace_states roundtrips multi-var, diff-trace, functions, records, sets, tuples" {
    const tla =
        \\---- MODULE ParseT ----
        \\CONSTANT P
        \\VARIABLES f, s, r
        \\Init == f = [p \in P |-> 0] /\ s = {} /\ r = [k |-> <<>>]
        \\Next == UNCHANGED <<f, s, r>>
        \\====
    ;
    var h: TestHarness = undefined;
    try h.init_in_place(tla, "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\n");
    defer h.deinit();
    const trace_txt =
        \\State 1: <Initial predicate>
        \\/\ f = (p1 :> 0 @@ p2 :> 0)
        \\/\ s = {}
        \\/\ r = [k |-> <<>>]
        \\
        \\State 2: <Next line 5>
        \\/\ f = (p1 :> 1 @@ p2 :> 0)
        \\/\ s = {p1}
        \\
        \\State 3: <Next line 5>
        \\(unchanged)
        \\
    ;
    var parsed = (try parse_trace_states(testing.allocator, &h.env, trace_txt)).?;
    defer parsed.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 3), parsed.state_count);
    try testing.expect(try rows_equal(&h.env, parsed.row(1), parsed.row(2)));
    const bad_txt = "State 1: <Initial predicate>\n/\\ f = <lazy function>\n";
    const bad_parsed = try parse_trace_states(testing.allocator, &h.env, bad_txt);
    try testing.expectEqual(@as(?ParsedTrace, null), bad_parsed);
}

test "auto_symmetry fails closed when pinned-value traversal exceeds budget" {
    const tla =
        \\---- MODULE TruncSym ----
        \\CONSTANTS P, Big
        \\VARIABLE x
        \\Init == x \in P /\ Big # {}
        \\Next == x' \in P
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2}\nCONSTANT Big = 0\nINIT Init\nNEXT Next\n";
    var h: TestHarness = undefined;
    try h.init_in_place(tla, cfg);
    defer h.deinit();

    const zero_v = try h.env.pool.promote(try h.env.pool.mk_int(0));
    const p1_id = h.strings.lookup("p1").?;
    const p1_v = try h.env.pool.mk_model(p1_id);
    const pin_set = try h.env.pool.promote(try h.env.pool.mk_set(&.{p1_v}));
    const pin_holder = try h.env.pool.mk_tuple(&.{ zero_v, pin_set });

    const fillers = try testing.allocator.alloc(ValueId, 500);
    defer testing.allocator.free(fillers);
    @memset(fillers, zero_v);
    const fill_tuple = try h.env.pool.mk_tuple(fillers);

    // Push pin_holder at index 0 so LIFO traversal burns > 4,096 steps on fill_tuple first.
    const big_nested = try h.env.pool.mk_tuple(&.{
        pin_holder, fill_tuple, fill_tuple, fill_tuple, fill_tuple,
        fill_tuple, fill_tuple, fill_tuple, fill_tuple, fill_tuple,
    });
    const big_id = h.strings.lookup("Big").?;
    h.env.const_vals.getPtr(big_id).?.val = try h.env.pool.promote(big_nested);

    const s1 = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s1.active);
    try testing.expectEqualStrings("pinned-value traversal budget exceeded", s1.fallback_reason.?);

    // Also verify single-node fanout > 4,096 children with {p1} at the end fails closed.
    const wide = try testing.allocator.alloc(ValueId, max_val_work + 16);
    defer testing.allocator.free(wide);
    @memset(wide, zero_v);
    wide[wide.len - 1] = pin_set;
    const big_wide = try h.env.pool.mk_tuple(wide);
    h.env.const_vals.getPtr(big_id).?.val = try h.env.pool.promote(big_wide);

    const s2 = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s2.active);
    try testing.expectEqualStrings("pinned-value traversal budget exceeded", s2.fallback_reason.?);
}

test "auto_symmetry pins model values inside const_op_entries" {
    const tla =
        \\---- MODULE ConstOpPinSym ----
        \\CONSTANTS P, F(_)
        \\VARIABLE x
        \\Init == x \in P
        \\Next == x' = F(0)
        \\====
    ;
    const cfg = "CONSTANT P = {p1, p2}\nCONSTANT F(0) = p1\nINIT Init\nNEXT Next\n";
    var h: TestHarness = undefined;
    try h.init_in_place(tla, cfg);
    defer h.deinit();

    const s = try analyze(testing.allocator, &h.env, .{ .auto_symmetry = true });
    try testing.expect(!s.active);
}
