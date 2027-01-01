//! Row fingerprints, node storage, and observation/action matching for the engine.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const VmExec = general_ir.VmExec;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const json_match = @import("json_match.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;

const trace_engine = @import("trace_engine.zig");
const Engine = trace_engine.Engine;
const trace_eval = @import("trace_eval.zig");
const trace_types = @import("trace_types.zig");
const Observation = trace_types.Observation;
const StepNode = trace_types.StepNode;
const ParamBinding = trace_types.ParamBinding;
const none_u32 = trace_types.none_u32;

const fp_seed: u64 = 0x5452_4143_4530_3031;

pub fn row_fp(self: *Engine, r: []const ValueId) value.Error!u64 {
    assert(r.len == self.n);
    assert(self.env.pool.consistent());
    return json_match.row_fp(&self.env.pool, fp_seed, r);
}

pub fn same_row(self: *Engine, a: []const ValueId, b: []const ValueId) value.Error!bool {
    assert(a.len == self.n);
    assert(b.len == self.n);
    return json_match.same_row(&self.env.pool, a, b);
}

pub fn find_matched_key(self: *Engine, t: []const ValueId) value.Error!u64 {
    assert(t.len == self.n);
    assert(self.matched.count() <= self.next.items.len);
    return json_match.find_matched_key(
        &self.env.pool,
        fp_seed,
        &self.matched,
        self.rows.items,
        self.n,
        self.next.items,
        t,
    );
}

pub fn find_visited_key(self: *Engine, t: []const ValueId, clean: bool) value.Error!u64 {
    assert(t.len == self.n);
    assert(self.visited.count() <= self.nodes.items.len);
    var key = try self.row_fp(t);
    if (!clean) key = ValuePool.mix_finish(key ^ 0x9E37_79B9_7F4A_7C15);
    const cap = self.visited.count() + 1;
    var probe: usize = 0;
    while (probe < cap) : (probe += 1) {
        const nid = self.visited.get(key) orelse return key;
        const nid_clean = self.nodes.items[nid].violated_inv == none_u32;
        if (nid_clean == clean and try self.same_row(self.row(nid), t)) return key;
        key = ValuePool.mix_finish(key +% 1);
    }
    unreachable;
}

pub fn add_node(self: *Engine, r: []const ValueId, nd: StepNode) value.Error!u32 {
    assert(r.len == self.n);
    assert(nd.parent == none_u32 or nd.parent < self.nodes.items.len);
    const id: u32 = @intCast(self.nodes.items.len);
    const before = self.rows.items.len;
    errdefer self.rows.shrinkRetainingCapacity(before);
    for (r) |v| try self.rows.append(self.gpa, try self.env.pool.promote(v));
    try self.nodes.append(self.gpa, nd);
    return id;
}

pub fn in_model(self: *Engine, s: ?[]const ValueId, t: []const ValueId) value.Error!bool {
    assert(t.len == self.n);
    assert(self.env.frozen);
    if (!self.opts.check_constraints) return true;
    for (self.env.constraints.items) |p| {
        if (!try self.env.eval_pred(p, t, null)) return false;
    }
    if (s) |prev| {
        assert(prev.len == self.n);
        for (self.env.action_constraints.items) |p| {
            if (!try self.env.eval_pred(p, prev, t)) return false;
        }
    }
    return true;
}

pub fn in_model_vm(
    self: *Engine,
    vm: *VmExec,
    s: ?[]const ValueId,
    t: []const ValueId,
) value.Error!bool {
    assert(t.len == self.n);
    assert(self.env.frozen);
    if (!self.opts.check_constraints) return true;
    const cm = &self.env.compiled;
    const cs = self.env.constraints.items;
    if (!try trace_eval.all_preds_vm(vm, self.env, cs, cm.constraints, t, null)) return false;
    if (s) |prev| {
        assert(prev.len == self.n);
        if (!try trace_eval.all_preds_vm(
            vm,
            self.env,
            self.env.action_constraints.items,
            cm.action_constraints,
            prev,
            t,
        )) return false;
    }
    return true;
}

pub fn first_violated_inv(self: *Engine, r: []const ValueId) value.Error!u32 {
    assert(r.len == self.n);
    assert(self.env.frozen);
    if (!self.opts.check_invariants) return none_u32;
    for (self.env.invariants.items, 0..) |p, idx| {
        if (!try self.env.eval_pred(p, r, null)) return @intCast(idx);
    }
    return none_u32;
}

pub fn first_violated_inv_vm(self: *Engine, vm: *VmExec, r: []const ValueId) value.Error!u32 {
    assert(r.len == self.n);
    assert(self.env.frozen);
    if (!self.opts.check_invariants) return none_u32;
    return trace_eval.first_false_pred_vm(
        vm,
        self.env,
        self.env.invariants.items,
        self.env.compiled.invariants,
        r,
        null,
        std.math.maxInt(u64),
    );
}

pub fn first_violated_inv_vm_dirty(
    self: *Engine,
    vm: *VmExec,
    r: []const ValueId,
    ai: u32,
) value.Error!u32 {
    assert(r.len == self.n);
    assert(self.env.frozen);
    if (!self.opts.check_invariants) return none_u32;
    const dirty = trace_eval.action_dirty_mask(self.env, ai);
    return trace_eval.first_false_pred_vm(
        vm,
        self.env,
        self.env.invariants.items,
        self.env.compiled.invariants,
        r,
        null,
        dirty,
    );
}

pub fn obs_match(self: *Engine, oi: usize, r: []const ValueId) value.Error!bool {
    assert(oi < self.obs.items.len);
    assert(r.len == self.n);
    var k: usize = 0;
    while (k < self.n) : (k += 1) {
        const j = self.obs_val(oi, k);
        if (j == none_u32) continue;
        if (!try self.matcher.core.matches_inline(j, r[k], &self.matcher)) return false;
    }
    return true;
}

pub fn obs_match_plan(
    self: *Engine,
    plan: []const trace_eval.ObsItem,
    r: []const ValueId,
) value.Error!bool {
    assert(r.len == self.n);
    assert(plan.len <= self.n);
    for (plan) |item| {
        const ok = try trace_eval.match_obs_item(
            &self.matcher.core,
            item,
            r[item.var_idx],
            &self.matcher,
        );
        if (!ok) return false;
    }
    return true;
}

/// Pre-filters action indices matching observation `o`'s action name and static `args`
/// bindings once per observation. Returns `false` when no hint is present (all actions allowed).
pub fn prepare_action_filter(
    self: *Engine,
    o: Observation,
    out_acts: *std.ArrayList(u32),
    has_dynamic_args: *bool,
) value.Error!bool {
    assert(self.env.frozen);
    assert(o.line >= 1);
    has_dynamic_args.* = false;
    if (o.action == none_u32 and o.args == none_u32) return false;
    out_acts.clearRetainingCapacity();
    const want_sid: ?StrId = if (o.action != none_u32)
        self.env.strings.lookup(self.doc.str(o.action)) orelse return true
    else
        null;
    for (self.env.actions.items, 0..) |a, ai| {
        if (want_sid) |ws| {
            if (a.name != ws) continue;
        }
        if (o.args != none_u32) {
            if (action_args_are_static(self, a)) {
                if (!try self.action_args_match(a, o.args)) continue;
            } else {
                has_dynamic_args.* = true;
            }
        }
        try out_acts.append(self.gpa, @intCast(ai));
    }
    return true;
}

fn action_args_are_static(self: *const Engine, a: eval.Action) bool {
    assert(a.env < self.env.cells.items.len);
    assert(self.env.frozen);
    if (self.root_def_id(a.name)) |def_id| {
        const ps = self.env.def_params(def_id);
        if (ps.len > 0) {
            for (ps) |prm| {
                if (!cell_binding_is_static(self, a.env, prm.name)) return false;
            }
            return true;
        }
    }
    var c = a.env;
    var guard: usize = 0;
    while (c < self.env.cells.items.len) : (guard += 1) {
        assert(guard <= self.env.cells.items.len);
        const cell = self.env.cells.items[c];
        if (cell.kind == .root) break;
        if (cell.kind == .thunk) return false;
        c = cell.next;
    }
    return true;
}

fn find_cell_in_env(self: *const Engine, env_id: u32, name: StrId) ?u32 {
    assert(env_id < self.env.cells.items.len);
    assert(name != invalid);
    var c = env_id;
    var guard: usize = 0;
    while (c < self.env.cells.items.len) : (guard += 1) {
        assert(guard <= self.env.cells.items.len);
        const cell = self.env.cells.items[c];
        if (cell.kind == .root) break;
        if (cell.name == name) return c;
        c = cell.next;
    }
    return null;
}

fn cell_binding_is_static(self: *const Engine, env_id: u32, name: StrId) bool {
    assert(env_id < self.env.cells.items.len);
    assert(name != invalid);
    const c = find_cell_in_env(self, env_id, name) orelse return true;
    return self.env.cells.items[c].kind != .thunk;
}

pub fn action_matches_hint(self: *Engine, ai: u32, o: Observation) value.Error!bool {
    assert(ai < self.env.actions.items.len);
    assert(o.line >= 1);
    const a = self.env.actions.items[ai];
    if (o.action != none_u32) {
        const want = self.doc.str(o.action);
        const got = self.env.name_text(a.name);
        if (!std.mem.eql(u8, want, got)) return false;
    }
    if (o.args != none_u32) {
        return self.action_args_match(a, o.args);
    }
    return true;
}

pub fn action_args_match(self: *Engine, a: eval.Action, args_id: u32) value.Error!bool {
    assert(a.node != invalid);
    assert(args_id < self.doc.nodes.items.len);
    try self.collect_action_params(a);
    const an = self.doc.node(args_id);
    if (an.kind == .arr) {
        const xs = self.doc.items(args_id);
        if (xs.len != self.params_buf.items.len) return false;
        for (xs, 0..) |xj, k| {
            if (!try self.matcher.core.matches_inline(
                xj,
                self.params_buf.items[k].val,
                &self.matcher,
            )) return false;
        }
        return true;
    }
    assert(an.kind == .obj);
    const count = self.doc.entry_count(args_id);
    var k: u32 = 0;
    while (k < count) : (k += 1) {
        const key = self.doc.entry_key(args_id, k);
        const val_j = self.doc.entry_val(args_id, k);
        const bv = self.find_param(key) orelse return false;
        if (!try self.matcher.core.matches_inline(val_j, bv, &self.matcher)) return false;
    }
    return true;
}

pub fn collect_action_params(self: *Engine, a: eval.Action) value.Error!void {
    assert(a.env < self.env.cells.items.len);
    self.params_buf.clearRetainingCapacity();
    if (self.root_def_id(a.name)) |def_id| {
        const ps = self.env.def_params(def_id);
        if (ps.len > 0) {
            for (ps) |prm| {
                if (try self.eval_cell_binding(a.env, prm.name)) |v| {
                    try self.params_buf.append(self.gpa, .{ .name = prm.name, .val = v });
                }
            }
            return;
        }
    }
    var c = a.env;
    var guard: usize = 0;
    while (c < self.env.cells.items.len) : (guard += 1) {
        assert(guard <= self.env.cells.items.len);
        const cell = self.env.cells.items[c];
        if (cell.kind == .root) break;
        if ((cell.kind == .val or cell.kind == .thunk) and !self.has_param_id(cell.name)) {
            if (try self.eval_cell_val(cell)) |v| {
                try self.params_buf.append(self.gpa, .{ .name = cell.name, .val = v });
            }
        }
        c = cell.next;
    }
    std.mem.reverse(ParamBinding, self.params_buf.items);
}

/// Looks up a root-module operator definition without calling `begin_persistent`
/// (which would reset scratch and invalidate live `succ_rows` during expansion).
pub fn root_def_id(self: *const Engine, name: StrId) ?ast.DefId {
    assert(self.env.frozen);
    if (name == invalid) return null;
    const sym = self.env.lookup_sym_with_parent(self.env.root_module, name) orelse return null;
    if (sym.kind != .def) return null;
    if (self.env.def_of(sym.id).inst_id != invalid) return null;
    return sym.id;
}

pub fn eval_cell_binding(self: *Engine, env_id: u32, name: StrId) value.Error!?ValueId {
    assert(env_id < self.env.cells.items.len);
    assert(name != invalid);
    const c = find_cell_in_env(self, env_id, name) orelse return null;
    return self.eval_cell_val(self.env.cells.items[c]);
}

pub fn eval_cell_val(self: *Engine, cell: anytype) value.Error!?ValueId {
    assert(cell.kind != .root);
    if (cell.kind == .val) {
        assert(cell.a != value.none);
        return cell.a;
    }
    if (cell.kind == .thunk) {
        assert(cell.a != invalid);
        return try self.env.eval(cell.a, cell.b);
    }
    return null;
}

pub fn has_param_id(self: *const Engine, sid: StrId) bool {
    assert(sid != invalid);
    for (self.params_buf.items) |p| {
        if (p.name == sid) return true;
    }
    assert(self.params_buf.items.len <= self.env.cells.items.len);
    return false;
}

pub fn find_param(self: *const Engine, name: []const u8) ?ValueId {
    assert(name.len > 0);
    assert(self.env.frozen);
    for (self.params_buf.items) |p| {
        if (std.mem.eql(u8, self.env.name_text(p.name), name)) return p.val;
    }
    return null;
}
