//! Name resolution: references, instances, substitutions and their cutoffs.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const eval_levels = @import("eval_levels.zig");
const intern = @import("intern.zig");
const m_resolve_bind = @import("eval_resolve_bind.zig");
const m_setup_syms = @import("eval_setup_syms.zig");
const m_subexpr_a = @import("eval_subexpr_a.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const invalid = intern.invalid_id;
const none = value.none;
const hops_max: u32 = et.hops_max;
const Override = et.Override;
const ModelEnv = ev_core.ModelEnv;
const builtin_index = eval_levels.builtin_index;
const scope_key = m_setup_syms.scope_key;
const AliasTarget = m_resolve_bind.AliasTarget;
const no_alias = m_resolve_bind.no_alias;
const SubRes = m_subexpr_a.SubRes;

/// Drops whatever the machine was doing (after an error).
pub fn abort(self: *ModelEnv) void {
    assert(self.state_mem.items.len >= 2 * @as(usize, self.var_count()));
    for (self.hos.items) |*h| h.deinit(self.gpa);
    value.truncate_list(&self.hos, 0);
    for (self.cursors.items) |*c| c.deinit(self.gpa);
    value.truncate_list(&self.cursors, 0);
    self.unwind_eval_marks(0);
    self.truncate_cdot_bufs(0);
    value.truncate_list(&self.frames, 0);
    value.truncate_list(&self.vstack, 0);
    value.truncate_list(&self.aux, 0);
    value.truncate_list(&self.drivers, 0);
    value.truncate_list(&self.cps, 0);
    value.truncate_list(&self.trail, 0);
    value.truncate_list(&self.enabled_binds, 0);
    value.truncate_list(&self.op_memo_pending, 0);
    value.truncate_list(&self.pool.mem_stack, 0);
    value.truncate_list(&self.state_mem, 2 * @as(usize, self.var_count()));
    self.cur = 0;
    self.has_cur_state = false;
    self.init_row_scr_floor = 0;
    self.nxt = invalid;
    self.init_mode = false;
    self.prime_depth = 0;
    self.ctx.prime_depth = 0;
    self.except_miss = false;
    self.yielded = false;
    assert(self.frames.items.len == 0);
}

// ================================================================ name resolution

pub const ResKind = et.ResKind;
pub const Res = et.Res;

/// A name to resolve: `alias!name` (or a plain `name`) in `env`.
pub const RefQuery = struct { name: StrId, alias: StrId, env: u32 };

/// Frames of the resolver machine (`rm_run`): name resolution, instance arguments and
/// subexpression labels need each other, so their steps push frames on a bounded explicit
/// stack instead of calling each other.
const rm_frames_max: u32 = 64;
const rm_steps_max: u32 = 1 << 20;

/// `resolve_ref_cutoff`: `q`, then through instance substitutions (`fresh`: `q` is pending).
const RmRef = struct {
    q: RefQuery,
    args: []const NodeId,
    cutoff: u32,
    name0: StrId,
    r: Res = undefined,
    skip: u32 = 0,
    hops: u32 = 0,
    fresh: bool = true,
};

/// `alias_target`: the instance chain `it` from `env`; `inst` awaits its parameters.
pub const RmAlias = struct {
    alias: StrId,
    final_name: StrId,
    env: u32,
    args: []const NodeId,
    it: std.mem.SplitIterator(u8, .scalar),
    cur: u32,
    first: bool = true,
    skip: u32 = 0,
    sc: u32 = invalid,
    std_mask: u32 = 0,
    inst: InstId = invalid,
};

/// `alias_label`: `def_name(args)!it...!final_name` (`last`: `final_name` is pending).
pub const RmLabel = struct {
    def_name: StrId,
    it: std.mem.SplitIterator(u8, .scalar),
    final_name: StrId,
    cur_env: u32,
    caller: u32,
    args: []const NodeId,
    pos: usize,
    last: bool = false,
};

/// Selector arguments: `nodes` (else `vals`) from `pos` on, evaluated in `caller`; or,
/// when `strict` names the operator, `nodes[k]` for parameter `k`.
pub const ArgSrc = struct {
    nodes: []const NodeId,
    vals: []const ValueId,
    caller: u32,
    pos: usize,
    strict: StrId = invalid,
};

pub const ArgRef = union(enum) { node: NodeId, val: ValueId };

/// `subexpr_start_def`: definition `name` in `env`, its parameters bound from `src`.
pub const RmStartDef = struct { name: StrId, env: u32, src: ArgSrc, d: DefId = invalid };

/// `subexpr_find_name`: LET definition or label `nm` in `cur` (`body`: the definition's).
pub const RmFind = struct {
    cur: SubRes,
    nm: StrId,
    call_args: []const NodeId,
    src: ArgSrc,
    body: NodeId = invalid,
};

/// `params` bound onto `env` from `src`, one `bind_arg` each; `a` awaits its resolution.
pub const RmBinds = struct {
    params: []const ast.Param,
    env: u32,
    src: ArgSrc,
    k: u32 = 0,
    a: NodeId = invalid,
};

pub const RmFrame = union(enum) {
    ref: RmRef,
    alias: RmAlias,
    label: RmLabel,
    start_def: RmStartDef,
    find: RmFind,
    binds: RmBinds,
};

/// What a frame returns; `pos` is its next unconsumed selector argument.
pub const RmVal = union(enum) {
    res: Res,
    at: AliasTarget,
    bound: struct { env: u32, pos: usize },
    sub: struct { sr: SubRes, pos: usize },
};

/// A frame's step: return to the frame below, push `call`, or become `tail`.
pub const RmAct = union(enum) { ret: RmVal, call: RmFrame, tail: RmFrame };

/// Runs the resolver machine from `first`. The first step runs without a stack: most
/// resolutions finish there.
pub fn rm_run(self: *ModelEnv, first: RmFrame) Error!RmVal {
    assert(self.cells.items.len > 0);
    assert(self.scopes.items.len > 0);
    var bottom = first;
    const act = try self.rm_step(&bottom, null);
    if (act == .ret) return act.ret;
    return self.rm_run_stack(bottom, act);
}

/// The resolver machine below `bottom`, whose first step asked for `act0`. Frames hold no
/// pointers into each other, so they live by value on a stack of `rm_frames_max`.
pub fn rm_run_stack(self: *ModelEnv, bottom: RmFrame, act0: RmAct) Error!RmVal {
    assert(act0 != .ret);
    assert(self.cells.items.len > 0);
    var stack: [rm_frames_max]RmFrame = undefined;
    stack[0] = bottom;
    var len: u32 = 1;
    var act = act0;
    var steps: u32 = 0;
    while (steps < rm_steps_max) : (steps += 1) {
        assert(len >= 1);
        assert(len <= rm_frames_max);
        var ret: ?RmVal = null;
        switch (act) {
            .ret => |v| {
                len -= 1;
                if (len == 0) return v;
                ret = v;
            },
            .call => |c| {
                if (len == rm_frames_max) return self.fail(
                    "Name resolution nests deeper than {d} frames.",
                    .{rm_frames_max},
                );
                stack[len] = c;
                len += 1;
            },
            .tail => |c| stack[len - 1] = c,
        }
        act = try self.rm_step(&stack[len - 1], ret);
    }
    return self.fail("Name resolution takes more than {d} steps.", .{rm_steps_max});
}

/// One step of frame `f`; `ret` is what the frame it called returned.
pub fn rm_step(self: *ModelEnv, f: *RmFrame, ret: ?RmVal) Error!RmAct {
    assert(self.cells.items.len > 0);
    assert(ret == null or f.* != .ref or ret.? == .at);
    return switch (f.*) {
        .ref => |*x| self.rm_ref(x, ret),
        .alias => |*x| self.alias_target(x, ret),
        .label => |*x| self.alias_label(x, ret),
        .start_def => |*x| self.rm_start_def(x, ret),
        .find => |*x| self.rm_find_name(x, ret),
        .binds => |*x| self.rm_binds(x, ret),
    };
}

pub fn rm_ref_frame(q: RefQuery, args: []const NodeId, cutoff: u32) RmFrame {
    assert(q.name != invalid);
    assert(q.env != invalid);
    return .{ .ref = .{ .q = q, .args = args, .cutoff = cutoff, .name0 = q.name } };
}

/// `resolve_ref_cutoff` step: `resolve`, then through instance substitutions. A name with an
/// alias first calls an `alias_target` frame.
pub fn rm_ref(self: *ModelEnv, f: *RmRef, ret: ?RmVal) Error!RmAct {
    assert(f.hops <= hops_max);
    assert(f.cutoff == invalid or f.cutoff < self.drivers.items.len);
    if (ret) |v| rm_ref_take(f, try self.resolve(f.q.name, f.q.alias, f.q.env, v.at));
    var iter: u32 = 0;
    while (iter <= hops_max) : (iter += 1) {
        if (f.fresh) {
            f.fresh = false;
            if (f.q.alias != invalid and f.q.alias != self.auto_sym_alias) {
                const args: []const NodeId = if (f.hops == 0) f.args else &.{};
                return .{ .call = self.alias_frame(f.q, args) };
            }
            rm_ref_take(f, try self.resolve(f.q.name, f.q.alias, f.q.env, no_alias));
        }
        const r = f.r;
        if (r.kind != .sym or (r.sym.kind != .constant and r.sym.kind != .variable)) break;
        const sc = self.scopes.items[r.scope];
        if (sc.inst == invalid) break;
        if (f.cutoff != invalid and r.sym.kind == .variable and
            self.is_enabled_cutoff(r.scope, f.cutoff)) break;
        f.hops += 1;
        if (f.hops > hops_max) return self.fail(
            "The substitutions for {s} do not end.",
            .{self.name_text(f.name0)},
        );
        switch (self.subst_res(r, sc)) {
            .res => |x| rm_ref_take(f, x),
            .q => |q| {
                f.q = q;
                f.fresh = true;
            },
        }
    }
    assert(f.r.skip <= f.args.len);
    return .{ .ret = .{ .res = f.r } };
}

/// `r` as the current resolution of `f`: the first one fixes `skip`, the ones through
/// substitutions keep it.
fn rm_ref_take(f: *RmRef, r: Res) void {
    assert(r.name != invalid);
    assert(f.hops <= hops_max);
    f.r = r;
    if (f.hops == 0) {
        f.skip = r.skip;
        return;
    }
    f.r.skip = f.skip;
    f.r.followed = true;
}

/// `binds` step: binds `params` onto `env` from `src` (`bind_arg` each). An operator
/// argument that names an operator calls a `ref` frame for it.
pub fn rm_binds(self: *ModelEnv, f: *RmBinds, ret: ?RmVal) Error!RmAct {
    assert(f.k <= f.params.len);
    assert(f.env < self.cells.items.len);
    if (ret) |v| {
        f.env = try self.bind_op_res(f.env, f.params[f.k].name, f.a, f.src.caller, v.res);
        f.k += 1;
    }
    while (f.k < f.params.len) : (f.k += 1) {
        const prm = f.params[f.k];
        switch (try self.src_next(&f.src, prm.name, f.k)) {
            .val => |x| f.env = try self.bind_val(f.env, prm.name, x),
            .node => |a| if (prm.arity == 0) {
                f.env = try self.bind_value_arg(f.env, prm.name, a, f.src.caller);
            } else switch (try self.bind_op_pre(f.env, prm.name, a, f.src.caller)) {
                .env => |e| f.env = e,
                .ref => |q| {
                    f.a = a;
                    return .{ .call = rm_ref_frame(q.q, q.args, invalid) };
                },
            },
        }
    }
    return .{ .ret = .{ .bound = .{ .env = f.env, .pos = f.src.pos } } };
}

/// The next selector argument of `src` for parameter `name` (number `k`).
pub fn src_next(self: *ModelEnv, src: *ArgSrc, name: StrId, k: u32) Error!ArgRef {
    assert(name != invalid);
    assert(src.strict != invalid or src.pos <= @max(src.nodes.len, src.vals.len));
    if (src.strict != invalid) {
        if (k >= src.nodes.len) return self.fail(
            "Subexpression operator {s} argument count mismatch.",
            .{self.name_text(src.strict)},
        );
        return .{ .node = src.nodes[k] };
    }
    const have = if (src.nodes.len > 0) src.nodes.len else src.vals.len;
    if (src.pos >= have) return self.fail(
        "Subexpression selector missing argument for {s}.",
        .{self.name_text(name)},
    );
    src.pos += 1;
    if (src.nodes.len > 0) return .{ .node = src.nodes[src.pos - 1] };
    return .{ .val = src.vals[src.pos - 1] };
}

pub fn arg_src(nodes: []const NodeId, vals: []const ValueId, caller: u32, pos: usize) ArgSrc {
    assert(nodes.len == 0 or vals.len == 0);
    assert(pos <= @max(nodes.len, vals.len));
    return .{ .nodes = nodes, .vals = vals, .caller = caller, .pos = pos };
}

/// A frame's return of subexpression `sr`, with `pos` the next unconsumed argument.
pub fn rm_sub(sr: SubRes, pos: usize) RmAct {
    assert(sr.node != invalid);
    assert(sr.env != invalid);
    return .{ .ret = .{ .sub = .{ .sr = sr, .pos = pos } } };
}

pub fn in_instance(self: *const ModelEnv, sc: u32) bool {
    assert(sc < self.scopes.items.len);
    const base = self.scopes.items[sc].base;
    assert(base < self.scopes.items.len);
    return self.scopes.items[base].inst != invalid;
}

pub fn env_std_mask(self: *const ModelEnv, env: u32) u32 {
    assert(env < self.cells.items.len);
    const sc = self.scope_of(env);
    const mod = self.scopes.items[sc].module;
    assert(mod < self.mod_std_mask.items.len);
    var mask = self.mod_std_mask.items[mod];
    var cur = env;
    var steps: u32 = 0;
    while (cur != invalid and steps < 4096) : (steps += 1) {
        const c = self.cells.items[cur];
        if (c.kind == .root) break;
        if (c.kind == .inst_open) {
            const mn = self.store.insts.items[c.a].module_name;
            if (self.module_by_name(mn) == null) {
                mask |= stdlib.std_module_mask(self.name_text(mn));
            }
        }
        cur = c.next;
    }
    return mask;
}

/// What `alias!name` (or a plain `name`) denotes in `env`; `at` is what `alias_target` found
/// for the alias (unused without one). Parameterized instances of the alias take their
/// arguments from the front of the use's (`Res.skip`).
pub fn resolve(self: *ModelEnv, name: StrId, alias: StrId, env: u32, at: AliasTarget) Error!Res {
    assert(name != invalid);
    assert(env < self.cells.items.len);
    if (alias != invalid and alias == self.auto_sym_alias) {
        return .{
            .kind = .builtin,
            .name = name,
            .builtin = stdlib.index_of(.permutations),
        };
    }
    var r: Res = .{ .kind = .missing, .name = name };
    if (alias != invalid) {
        if (at.label_node != invalid) {
            return .{
                .kind = .expr,
                .name = name,
                .node = at.label_node,
                .env = at.label_env,
                .skip = at.skip,
            };
        }
        r.skip = at.skip;
        if (at.scope != invalid) r = try self.scope_res(r, at.scope);
    } else if (self.lookup_local(env, name)) |c| {
        const cell = self.cells.items[c];
        if (cell.kind != .inst_open) return .{ .kind = .local, .name = name, .cell = c };
        r = try self.scope_res(r, try self.inst_scope(cell.a, cell.b));
    } else {
        r = try self.scope_res(r, self.scope_of(env));
    }
    if (r.kind == .missing) {
        const b = self.builtin_names.get(name) orelse builtin_index(self.name_text(name));
        if (b) |bi| {
            const req = stdlib.builtin_std_mask(bi);
            const avail = if (alias != invalid) at.std_mask else self.env_std_mask(env);
            if (req == 0 or (avail & req) == req) {
                r.kind = .builtin;
                r.builtin = bi;
            }
        }
    }
    if (r.kind == .builtin) return self.builtin_res(r);
    return r;
}

/// `r.name` in the table of scope `sc`, walking enclosing `parent_module` scopes iteratively
/// and following unnamed instances that import it to the scope its definition is evaluated in.
pub fn scope_res(self: *ModelEnv, r0: Res, sc0: u32) Error!Res {
    assert(r0.kind == .missing);
    assert(sc0 < self.scopes.items.len);
    var r = r0;
    var sc = sc0;
    var s_opt = self.scope_sym(sc, r.name);
    if (s_opt == null or s_opt.?.hidden) {
        const enc = try self.find_enclosing_sym(sc0, r.name);
        sc = enc.sc;
        s_opt = enc.sym;
    }
    var s = s_opt orelse return r0;
    var hops: u32 = 0;
    while (s.scope != invalid) : (hops += 1) {
        if (hops >= hops_max) return self.fail(
            "The instances importing {s} do not end.",
            .{self.name_text(r.name)},
        );
        sc = try self.import_scope(s.scope, sc);
        s = self.scope_sym(sc, r.name) orelse return r;
    }
    switch (s.kind) {
        .builtin => {
            r.kind = .builtin;
            r.builtin = s.id;
            return r;
        },
        .def => sc = try self.home_scope(self.def_module.items[s.id], sc),
        .inst => sc = try self.home_scope(self.inst_module.items[s.id], sc),
        .variable, .constant => {},
    }
    r.kind = .sym;
    r.sym = s;
    r.scope = sc;
    return r;
}

pub fn enclosing_scope_for(self: *ModelEnv, sc0: u32, target_mod: ModuleId) Error!u32 {
    assert(sc0 < self.scopes.items.len);
    assert(target_mod < self.store.modules.items.len);
    var cur = sc0;
    var hops: u32 = 0;
    while (hops < hops_max) : (hops += 1) {
        const sc = self.scopes.items[cur];
        if (sc.module == target_mod) return cur;
        if (sc.inst == invalid) break;
        cur = self.scope_of(sc.subst_env);
    }
    if (target_mod == self.root_module) return self.root_scope;
    const key = scope_key(true, target_mod, self.root_scope);
    if (self.scope_find(key)) |sid| return sid;
    const sid = try self.new_scope(target_mod, invalid, invalid);
    try self.scope_keep(key, sid);
    return sid;
}

/// A builtin, or what the configuration overrides it with.
pub fn builtin_res(self: *const ModelEnv, r0: Res) Res {
    assert(r0.kind == .builtin);
    assert(r0.builtin < stdlib.table.len);
    var r = r0;
    if (self.builtin_over.count() == 0) return r;
    const ov = self.builtin_over.get(r.builtin) orelse return r;
    if (ov.val != none) {
        r.kind = .value;
        r.node = ov.val;
        return r;
    }
    if (ov.builtin != invalid) {
        r.kind = .builtin;
        r.builtin = ov.builtin;
        return r;
    }
    if (ov.table_len > 0) return r;
    r.kind = .sym;
    r.sym = .{ .kind = .def, .id = ov.def };
    r.scope = self.over_scope(ov);
    return r;
}

pub fn over_scope(self: *const ModelEnv, ov: Override) u32 {
    assert(ov.def != invalid);
    assert(self.root_scope != invalid);
    return if (ov.scope != invalid) ov.scope else self.root_scope;
}

pub fn over_env(self: *const ModelEnv, ov: Override) u32 {
    assert(ov.def != invalid);
    const r = self.scopes.items[self.over_scope(ov)].root;
    assert(self.cells.items[r].kind == .root);
    return r;
}

/// `resolve`, then through instance substitutions: a constant or variable of an instanced
/// module denotes what its substitution (explicit, or else the same name where the module is
/// instanced) denotes there.
pub fn resolve_ref(
    self: *ModelEnv,
    name: StrId,
    alias: StrId,
    env: u32,
    args: []const NodeId,
) Error!Res {
    assert(name != invalid);
    assert(env < self.cells.items.len);
    return self.resolve_ref_cutoff(name, alias, env, args, invalid);
}

/// Like `resolve_ref`, except when `cutoff_di != invalid` (primed side of `ENABLED`),
/// variable substitutions of instance scopes at or outside that `ENABLED` driver's scope are
/// not followed — `ENABLED` binds those abstract primed variables (TLC `Context.branch`).
pub fn resolve_ref_cutoff(
    self: *ModelEnv,
    name: StrId,
    alias: StrId,
    env: u32,
    args: []const NodeId,
    cutoff_di: u32,
) Error!Res {
    assert(name != invalid);
    assert(cutoff_di == invalid or cutoff_di < self.drivers.items.len);
    const q: RefQuery = .{ .name = name, .alias = alias, .env = env };
    const r = (try self.rm_run(rm_ref_frame(q, args, cutoff_di))).res;
    assert(r.skip <= args.len);
    return r;
}
