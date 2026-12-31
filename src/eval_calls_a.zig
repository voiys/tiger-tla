//! Names and calls: override caches, resolved refs and user operator memos.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const m_resolve = @import("eval_resolve.zig");
const m_resolve_bind = @import("eval_resolve_bind.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const Override = et.Override;
const Cell = et.Cell;
const NodeCache = et.NodeCache;
const Frame = et.Frame;
const op_memo_size: usize = et.op_memo_size;
const op_memo_mask: usize = et.op_memo_mask;
const OpMemoSlot = et.OpMemoSlot;
const ModelEnv = ev_core.ModelEnv;
const Res = m_resolve.Res;
const is_enabled_state = m_resolve_bind.is_enabled_state;

pub fn fill_override_cache(
    self: *const ModelEnv,
    entry: *NodeCache,
    ov: Override,
    argc: usize,
) bool {
    assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
    assert(entry.kind == .empty);
    if (ov.table_len > 0 or ov.from_def) return false;
    if (ov.val != none) {
        if (argc != 0 or ValuePool.is_scratch(ov.val)) return false;
        entry.kind = .value;
        entry.a = ov.val;
        return true;
    }
    if (ov.builtin != invalid) {
        entry.kind = .builtin;
        entry.a = ov.builtin;
        return true;
    }
    const ov_sc = self.over_scope(ov);
    if (ov_sc >= self.scopes_frozen) return false;
    if (argc == 0 and self.def_params(ov.def).len == 0) {
        const key = (@as(u64, ov.def) << 32) | ov_sc;
        if (self.def_cache.get(key)) |v| {
            entry.kind = .value;
            entry.a = v;
            return true;
        }
        if (self.is_scope_constant(ov.def, ov_sc)) return false;
    }
    entry.kind = .user_def;
    entry.a = ov.def;
    entry.b = self.scopes.items[ov_sc].root;
    return true;
}

/// Evaluates what a name resolved to, applied to `args` (evaluated lazily in `f.env`).
pub fn ev_res(
    self: *ModelEnv,
    f: Frame,
    res: Res,
    args: []const NodeId,
    qualified: bool,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(res.name != invalid);
    switch (res.kind) {
        .local => try self.ev_local(f, res.cell, args),
        .sym => switch (res.sym.kind) {
            .def => try self.ev_def_call(f, res.sym.id, res.scope, args, qualified),
            .variable => try self.ev_variable(f, res.name, args),
            .constant => try self.ev_constant(f, res.name, args),
            .inst => return self.fail(
                "The instance {s} is not a value.",
                .{self.name_text(res.name)},
            ),
            .builtin => unreachable,
        },
        .builtin => try self.ev_builtin(f, res.builtin, args),
        .expr => {
            if (args.len == 0) return self.push_body(f, res.node, res.env, 100, 0, 0);
            if (self.node(res.node) != .subexpr) return self.not_operator(res.name);
            const sr = try self.resolve_subexpr_apply(res.node, res.env, args, &.{}, f.env);
            return self.push_body(f, sr.node, sr.env, 100, 0, 0);
        },
        .lambda => try self.call_lambda(f, res.node, res.env, args),
        .value => {
            if (args.len > 0) return self.not_operator(res.name);
            try self.finish(res.node);
        },
        .missing => return self.undefined_ident(res.name),
    }
}

pub fn not_operator(self: *ModelEnv, name: StrId) Error {
    assert(name != invalid);
    assert(self.frames.items.len > 0);
    return self.fail(
        "The substitution or value of {s} is not an operator, but is applied to arguments.",
        .{self.name_text(name)},
    );
}

/// Step >= 100: the body (or argument) pushed by `ev_name` has finished.
pub fn ev_name_done(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.step >= 100);
    const v = self.take();
    if (f.step == 101) try self.store_cell_cache(f, v);
    if (f.step == 102) try self.store_def_cache(f, v);
    if (f.step == 103) try self.store_op_memo(f, v);
    if (f.step == 104) self.endpoint_cache.?.finish(self, f, v);
    try self.finish(v);
}

pub fn cache_valid(self: *const ModelEnv, c: Cell) bool {
    assert(c.scope < self.scopes.items.len);
    assert(c.kind == .thunk or c.kind == .let_val);
    return self.prime_depth == 0 and c.cache != none and c.epoch == self.epoch;
}

pub fn store_cell_cache(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.a < self.cells.items.len);
    if (f.a < self.cells_frozen) return self.store_frozen_cell_cache(f, v);
    if (self.reads_nxt != f.x) return;
    if (self.init_mode and self.reads_cur != f.y) return;
    const tag = self.pool.tag(v);
    if (tag == .lazy_fcn or tag == .filter_set) return;
    const c = &self.cells.items[f.a];
    c.cache = v;
    c.epoch = self.epoch;
    self.pin_marks_for_cache(f.a);
}

pub fn store_frozen_cell_cache(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
    assert(f.a < self.cells_frozen);
    assert(v != none);
    if (self.is_worker or !self.frozen or self.prime_depth != 0) return;
    if (self.reads_nxt != f.x or self.reads_cur != f.y) return;
    if (@as(u32, @truncate(self.nonpure_calls)) != f.c) return;
    if (self.cells.items[f.a].kind != .let_val) return;
    if (self.lazy_fns.items.len > self.lazy_frozen and
        self.pool.has_lazy_above(v, self.lazy_frozen)) return;
    const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
        error.EvalFailed => return,
        else => |e| return e,
    };
    const key = (@as(u64, 1) << 63) | f.a;
    try self.def_cache.put(self.gpa, key, kept);
    assert(!ValuePool.is_scratch(kept));
}

pub fn store_def_cache(self: *ModelEnv, f: Frame, v: ValueId) Error!void {
    assert(f.a != invalid);
    if (self.is_worker) return;
    if (@as(u32, @truncate(self.impure_calls)) != f.c) return;
    if (self.reads_nxt != f.x or self.reads_cur != f.y) return;
    if (self.lazy_fns.items.len > self.lazy_frozen and
        self.pool.has_lazy_above(v, self.lazy_frozen)) return;
    const kept = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
        error.EvalFailed => return,
        else => |e| return e,
    };
    try self.def_cache.put(self.gpa, (@as(u64, f.a) << 32) | f.b, kept);
    assert(!ValuePool.is_scratch(kept));
}

/// Pushes `n` in `env` as the body of the current frame; `mode` 100 plain, 101 cache into cell
/// `a`, 102 cache as definition `a` in scope `b`.
pub fn push_body(
    self: *ModelEnv,
    f: Frame,
    n: NodeId,
    env: u32,
    mode: u32,
    a: u32,
    b: u32,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(mode >= 100);
    assert(mode <= 104);
    const t = self.top();
    t.step = mode;
    t.a = a;
    t.b = b;
    t.c = @truncate(if (mode == 102) self.impure_calls else self.nonpure_calls);
    t.x = self.reads_nxt;
    t.y = self.reads_cur;
    try self.push_eval_mode(n, env, f.lazy, f.set_lazy);
}

pub fn ev_local(self: *ModelEnv, f: Frame, cell_id: u32, args: []const NodeId) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    const c = self.cells.items[cell_id];
    switch (c.kind) {
        .val => {
            if (args.len > 0) return self.fail(
                "The value {s} is not an operator.",
                .{self.name_text(c.name)},
            );
            try self.finish(c.a);
        },
        .thunk => {
            if (args.len > 0) return self.fail(
                "The parameter {s} is not an operator.",
                .{self.name_text(c.name)},
            );
            if (self.cache_usable(c, f.lazy)) return self.finish(c.cache);
            try self.push_body(f, c.a, c.b, 101, cell_id, 0);
        },
        .let_val => {
            if (args.len > 0) return self.fail(
                "The definition {s} takes no arguments.",
                .{self.name_text(c.name)},
            );
            if (cell_id < self.cells_frozen and self.prime_depth == 0) {
                const key = (@as(u64, 1) << 63) | cell_id;
                if (self.def_cache.get(key)) |cv| return self.finish(cv);
            }
            if (self.cache_usable(c, f.lazy)) return self.finish(c.cache);
            try self.push_body(f, self.def_of(c.a).body, c.b, 101, cell_id, 0);
        },
        .op_let, .op_def => try self.call_user_def(f, c.a, c.b, args),
        .op_lambda => try self.call_lambda(f, c.a, c.b, args),
        .op_builtin => try self.ev_builtin(f, c.a, args),
        .op_subexpr => {
            const sr = try self.resolve_subexpr_apply(c.a, c.b, args, &.{}, f.env);
            try self.push_body(f, sr.node, sr.env, 100, 0, 0);
        },
        .inst_def, .inst_open => return self.fail(
            "The instance {s} is not a value.",
            .{self.name_text(c.name)},
        ),
        .root => unreachable,
    }
}

const StrictFrame = struct {
    node: NodeId,
    env: u32,
    n_params: u8,
    pnames: [4]StrId,
    pbits: [4]u8,
    n_lets: u8,
    lnames: [6]StrId,
    lnodes: [6]NodeId,
    depth: u8,
};

fn strict_push_node(stk: *[48]StrictFrame, sp: *usize, base: StrictFrame, n: NodeId) void {
    assert(sp.* <= stk.len);
    assert(base.depth <= 6);
    if (n == invalid or sp.* >= stk.len) return;
    var item = base;
    item.node = n;
    stk[sp.*] = item;
    sp.* += 1;
}

pub fn strict_step_apply(
    self: *ModelEnv,
    stk: *[48]StrictFrame,
    sp: *usize,
    cur: StrictFrame,
    op_name: StrId,
    alias: StrId,
    args_r: RangeSlice,
) void {
    assert(sp.* <= stk.len);
    assert(op_name != invalid);
    const cargs = self.node_ids(args_r);
    if (cargs.len == 0 or cargs.len > 4 or cur.depth >= 5) return;
    const res = self.resolve_ref_cutoff(op_name, alias, cur.env, cargs, invalid) catch return;
    if (res.kind == .builtin) {
        const info = stdlib.table[res.builtin].info;
        const eager_deep = info.kind == .pure and switch (info.id) {
            .head, .tail, .len, .sub_seq, .append, .is_finite_set, .cardinality => false,
            .tlc_cache, .assert_error => false,
            else => true,
        };
        if (eager_deep) strict_push_node(stk, sp, cur, cargs[0]);
        return;
    }
    if (res.kind != .sym or res.sym.kind != .def or res.skip != 0) return;
    const cd = res.sym.id;
    if (self.def_over.contains(cd)) return;
    const cdef = self.def_of(cd);
    const cprms = self.def_params(cd);
    if (cdef.body == invalid or cprms.len != cargs.len or sp.* >= stk.len) return;
    var nf: StrictFrame = .{
        .node = cdef.body,
        .env = self.scopes.items[res.scope].root,
        .n_params = @intCast(cprms.len),
        .pnames = @splat(invalid),
        .pbits = @splat(0),
        .n_lets = 0,
        .lnames = @splat(invalid),
        .lnodes = @splat(invalid),
        .depth = cur.depth + 1,
    };
    var any: u8 = 0;
    for (cprms, cargs, 0..) |prm, ca, j| {
        nf.pnames[j] = prm.name;
        if (prm.arity != 0) continue;
        const e = self.node(ca);
        if (e != .ident or e.ident.module_alias != invalid) continue;
        for (0..cur.n_params) |p| {
            if (cur.pnames[p] == e.ident.name) {
                nf.pbits[j] = cur.pbits[p];
                any |= cur.pbits[p];
                break;
            }
        }
    }
    if (any != 0) {
        stk[sp.*] = nf;
        sp.* += 1;
    }
}

pub fn is_let_fcn_node(self: *const ModelEnv, cur: StrictFrame, n: NodeId) bool {
    assert(n != invalid);
    assert(cur.n_lets <= cur.lnames.len);
    const e = self.node(n);
    if (e != .ident or e.ident.module_alias != invalid) return false;
    for (0..cur.n_lets) |k| {
        if (cur.lnames[k] == e.ident.name) return self.node(cur.lnodes[k]) == .fcn_def;
    }
    return false;
}

pub fn strict_step_node(
    self: *ModelEnv,
    stk: *[48]StrictFrame,
    sp: *usize,
    cur: StrictFrame,
    mask: *u8,
) void {
    assert(sp.* <= stk.len);
    assert(cur.node != invalid);
    switch (self.node(cur.node)) {
        .ident => |id| if (id.module_alias == invalid) {
            for (0..cur.n_lets) |k| {
                if (cur.lnames[k] == id.name) {
                    strict_push_node(stk, sp, cur, cur.lnodes[k]);
                    return;
                }
            }
            for (0..cur.n_params) |p| {
                if (cur.pnames[p] == id.name) mask.* |= cur.pbits[p];
            }
        },
        .label => |lb| strict_push_node(stk, sp, cur, lb.body),
        .if_expr => |ie| strict_push_node(stk, sp, cur, ie.cond),
        .field_access => {},
        .fcn_apply => {},
        .op => |o| {
            const oargs = self.node_ids(o.args);
            if (oargs.len == 0 or o.kind == .domain) return;
            // Trace only the true leftmost-first eager (lazy=false, set_lazy=false) operand
            // so eager collection never violates call-by-name evaluation/error order or
            // forces a set_lazy RHS of \in / \notin.
            strict_push_node(stk, sp, cur, oargs[0]);
        },
        .quant => |q| if (q.bounds.len > 0) {
            strict_push_node(stk, sp, cur, self.bound_at(q.bounds.start).set_node);
        },
        .choose => |c| strict_push_node(stk, sp, cur, c.bound.set_node),
        .set_filter => |sf| strict_push_node(stk, sp, cur, sf.bound.set_node),
        .set_map => |sm| if (sm.bounds.len > 0) {
            strict_push_node(stk, sp, cur, self.bound_at(sm.bounds.start).set_node);
        },
        .fcn_def => |fd| if (fd.bounds.len > 0) {
            strict_push_node(stk, sp, cur, self.bound_at(fd.bounds.start).set_node);
        },
        .let_in => |l| {
            var nf = cur;
            const defs = AstStore.get_slice(ast.DefId, &self.store.def_ids, l.defs);
            for (defs) |ld| {
                const dnode = self.def_of(ld);
                if (self.def_params(ld).len == 0 and dnode.body != invalid and nf.n_lets < 6) {
                    nf.lnames[nf.n_lets] = dnode.name;
                    nf.lnodes[nf.n_lets] = dnode.body;
                    nf.n_lets += 1;
                }
            }
            strict_push_node(stk, sp, nf, l.body);
        },
        .apply => |a| self.strict_step_apply(stk, sp, cur, a.op_name, a.module_alias, a.args),
        else => {},
    }
}

pub fn get_def_strict_mask(self: *ModelEnv, d: DefId, denv: u32) Error!u16 {
    assert(d < self.store.defs.items.len);
    assert(denv < self.cells.items.len);
    if (self.def_strict_mask.items.len <= d) {
        const old_len = self.def_strict_mask.items.len;
        try self.def_strict_mask.resize(self.gpa, self.store.defs.items.len);
        @memset(self.def_strict_mask.items[old_len..], 0);
    }
    const in_inst = self.in_instance(self.scope_of(denv));
    const cur_v = self.def_strict_mask.items[d];
    if (!in_inst and (cur_v & 0x80) != 0) return cur_v;
    if ((cur_v & 0x40) != 0) return cur_v;
    const prms = self.def_params(d);
    if (prms.len == 0 or prms.len > 4) {
        if (!in_inst) self.def_strict_mask.items[d] = 0x80;
        return 0x80;
    }
    var root: StrictFrame = .{
        .node = self.def_of(d).body,
        .env = denv,
        .n_params = @intCast(prms.len),
        .pnames = @splat(invalid),
        .pbits = .{ 1, 2, 4, 8 },
        .n_lets = 0,
        .lnames = @splat(invalid),
        .lnodes = @splat(invalid),
        .depth = 0,
    };
    for (prms, 0..) |prm, j| root.pnames[j] = prm.name;
    var stk: [48]StrictFrame = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var mask: u8 = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 48) : (steps += 1) {
        sp -= 1;
        self.strict_step_node(&stk, &sp, stk[sp], &mask);
    }
    const out: u16 = 0x80 | (mask & 0x0F);
    if (!in_inst) self.def_strict_mask.items[d] = out;
    return out;
}

pub fn arg_is_eager_safe(self: *const ModelEnv, arg: NodeId, caller: u32) bool {
    assert(arg != invalid);
    assert(caller < self.cells.items.len);
    const e = self.node(arg);
    if (e == .int_lit or e == .bool_lit or e == .str_lit) return true;
    if (e != .ident or e.ident.module_alias != invalid) return false;
    if (self.cells.items[caller].kind != .root) {
        if (self.lookup_local(caller, e.ident.name)) |c| {
            const cell = self.cells.items[c];
            if (cell.kind == .val) return !self.pool.has_lazy(cell.a);
            return cell.kind == .thunk and self.cache_valid(cell) and
                !self.pool.has_lazy(cell.cache);
        }
    }
    if (arg >= self.node_cache.items.len) return false;
    const hit = self.node_cache.items[arg];
    if (hit.scope != self.cells.items[caller].scope) return false;
    if (hit.kind == .value) return !self.pool.has_lazy(hit.a);
    return hit.kind == .variable and self.cur != invalid and
        self.state_mem.items[self.cur + hit.a] != none;
}

pub fn can_memo_def_entry(
    self: *ModelEnv,
    f: Frame,
    d: DefId,
    denv: u32,
    args: []const NodeId,
) Error!bool {
    assert(d < self.store.defs.items.len);
    assert(args.len == self.def_params(d).len);
    if (!self.frozen or self.is_worker or f.lazy or self.prime_depth != 0 or
        self.step_budget != null or is_enabled_state(self.cur) or
        denv >= self.cells_frozen or args.len == 0 or args.len > 3) return false;
    if (self.def_impure.items[d]) return false;
    if (self.def_level.items[d] != 0 and !self.in_instance(self.scope_of(denv))) return false;
    const sm = try self.get_def_strict_mask(d, denv);
    if ((sm & 0x40) != 0) return false;
    for (self.def_params(d)) |prm| {
        if (prm.arity != 0) return false;
    }
    for (args, 0..) |a, i| {
        if ((sm & (@as(u8, 1) << @intCast(i))) != 0) continue;
        if (!self.arg_is_eager_safe(a, f.env)) return false;
    }
    return true;
}

const OpMemoProbe = struct {
    active: bool = false,
    hit: ValueId = none,
    slot: u16 = 0,
    key_fp: value.Fp128 = value.Fp128.zero,
};

pub fn probe_op_memo(
    self: *ModelEnv,
    d: DefId,
    denv: u32,
    av: []const ValueId,
) Error!OpMemoProbe {
    assert(av.len >= 1);
    assert(av.len <= 3);
    assert(d < self.store.defs.items.len);
    if (d < self.def_strict_mask.items.len and
        (self.def_strict_mask.items[d] & 0x40) != 0) return .{};
    for (av) |v| {
        if (self.pool.has_lazy(v)) return .{};
    }
    var key_fp: value.Fp128 = .{
        .lo = (@as(u64, d) *% 0x9E37_79B9_7F4A_7C15) ^
            (@as(u64, denv) *% 0xBF58_476D_1CE4_E5B9),
        .hi = 0x4F50_4D45_4D4F_0001 ^ (@as(u64, av.len) << 56),
    };
    for (av) |v| {
        const vf = self.pool.value_fp(v) catch |err| switch (err) {
            error.EvalFailed => return .{},
            else => |e| return e,
        };
        key_fp.lo = (key_fp.lo ^ vf.lo) *% 0x9E37_79B9_7F4A_7C15;
        key_fp.hi = (key_fp.hi ^ vf.hi) *% 0xBF58_476D_1CE4_E5B9;
    }
    if (self.op_memo.len == 0) {
        const mem = try self.gpa.alloc(OpMemoSlot, op_memo_size);
        @memset(mem, .{});
        self.op_memo = mem;
    }
    self.op_memo_probes +%= 1;
    const s0: usize = @intCast(key_fp.lo & op_memo_mask);
    const s1 = s0 ^ 1;
    for ([_]usize{ s0, s1 }) |idx| {
        const sl = &self.op_memo[idx];
        if (sl.def_id == d and sl.denv == denv and sl.key_fp.eql(key_fp)) {
            return .{ .hit = sl.res };
        }
    }
    const victim = if (self.op_memo[s0].def_id == invalid)
        s0
    else if (self.op_memo[s1].def_id == invalid)
        s1
    else if ((self.op_memo_probes & 1) == 0)
        s0
    else
        s1;
    return .{ .active = true, .slot = @intCast(victim), .key_fp = key_fp };
}

pub fn step_memo_user_def(
    self: *ModelEnv,
    f: Frame,
    d: DefId,
    denv: u32,
    args: []const NodeId,
) Error!void {
    assert(args.len >= 1);
    assert(args.len <= 3);
    assert(f.vbase <= self.vstack.items.len);
    if (!try self.collect(f, args)) return;
    const av = self.args_slice(f);
    const pr = try self.probe_op_memo(d, denv, av);
    if (pr.hit != none) return self.finish(pr.hit);
    const prms = self.def_params(d);
    var env = denv;
    for (prms, av) |prm, v| env = try self.bind_val(env, prm.name, v);
    value.truncate_list(&self.vstack, f.vbase);
    if (pr.active) {
        const pidx: u32 = @intCast(self.op_memo_pending.items.len);
        try self.op_memo_pending.append(self.gpa, .{
            .key_fp = pr.key_fp,
            .def_id = d,
            .denv = denv,
            .slot = pr.slot,
            .scratch_before = @intCast(self.pool.arenas[1].entries.items.len),
        });
        try self.push_body(f, self.def_of(d).body, env, 103, pidx, 0);
        return;
    }
    try self.push_body(f, self.def_of(d).body, env, 100, 0, 0);
}
