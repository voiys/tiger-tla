//! The explicit machine: frame push / pop, expression frames and the def cache.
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
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const RangeSlice = ast.RangeSlice;
const invalid = intern.invalid_id;
const none = value.none;
const frames_max: u32 = et.frames_max;
const at_name: StrId = et.at_name;
const NodeCache = et.NodeCache;
const Op = et.Op;
const Frame = et.Frame;
const RunResult = et.RunResult;
const ModelEnv = ev_core.ModelEnv;
const Res = m_resolve.Res;
const is_enabled_state = m_resolve_bind.is_enabled_state;

// ================================================================ the machine

pub noinline fn push_overflow(self: *ModelEnv) Error!void {
    assert(self.frames.items.len >= frames_max);
    assert(self.pool.consistent());
    errdefer self.pool.fault_origin = .overflow;
    return self.fail(
        "Stack overflow while evaluating the specification (recursion too deep).",
        .{},
    );
}

pub inline fn push(self: *ModelEnv, f: Frame) Error!void {
    if (self.frames.items.len >= frames_max) return self.push_overflow();
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase == self.aux.items.len);
    const slot = try self.frames.addOne(self.gpa);
    slot.* = f;
}

pub fn push_eval_mode(
    self: *ModelEnv,
    n: NodeId,
    env: u32,
    lazy: bool,
    set_lazy: bool,
) Error!void {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    try self.push(.{
        .op = .eval,
        .lazy = lazy,
        .set_lazy = set_lazy,
        .node = n,
        .env = env,
        .vbase = @intCast(self.vstack.items.len),
        .abase = @intCast(self.aux.items.len),
    });
}

pub fn push_eval(self: *ModelEnv, n: NodeId, env: u32, lazy: bool) Error!void {
    return self.push_eval_mode(n, env, lazy, false);
}

pub fn step_unary_lazy(self: *ModelEnv, f: Frame, arg: NodeId) Error!?ValueId {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step == 0) {
        self.top().step = 1;
        try self.push_eval(arg, f.env, f.lazy);
        return null;
    }
    if (f.step == 2) {
        try self.finish(self.take());
        return null;
    }
    return self.take();
}

pub fn push_op(self: *ModelEnv, op: Op, lazy: bool, a: u32, b: u32) Error!void {
    assert(op != .eval);
    assert(self.frames.items.len <= frames_max);
    try self.push(.{
        .op = op,
        .lazy = lazy,
        .vbase = @intCast(self.vstack.items.len),
        .abase = @intCast(self.aux.items.len),
        .a = a,
        .b = b,
    });
}

pub fn top(self: *ModelEnv) *Frame {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.frames.items.len > 0);
    return &self.frames.items[self.frames.items.len - 1];
}

/// The result of the child frame that just finished.
pub fn take(self: *ModelEnv) ValueId {
    assert(self.vstack.items.len > self.top().vbase);
    const v = self.vstack.pop().?;
    assert(v != none);
    return v;
}

/// Ends the top frame with result `v`. A lazy function that its consumer cannot use lazily
/// is forced first (the frame turns into a `force` frame).
pub fn finish(self: *ModelEnv, v: ValueId) Error!void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(v != none);
    const f = self.top();
    value.truncate_list(&self.vstack, f.vbase);
    value.truncate_list(&self.aux, f.abase);
    const keep_filter = f.set_lazy and self.pool.tag(v) == .filter_set;
    if (!f.lazy and !keep_filter and f.op != .force and
        self.pool.has_lazy(v) and !self.is_domain_apply(v))
    {
        f.* = .{ .op = .force, .vbase = f.vbase, .abase = f.abase, .a = v };
        return;
    }
    _ = self.frames.pop();
    try self.vstack.append(self.gpa, v);
}

/// TLC defers function bodies until a value is demanded. Capture the demand while the
/// evaluator still has its frames, before abort() drops the application and its argument.
fn classify_demand(self: *ModelEnv, depth: usize) void {
    assert(depth <= self.frames.items.len);
    assert(self.pool.consistent());
    if (self.init_mode and initial_format_demand(self, depth)) {
        self.pool.fault_wrapper = .format;
        return;
    }
    if (self.pool.fault_origin != .module) return;
    for (self.frames.items[depth..]) |frame| {
        // Formatting a failed lazy domain lookup can force a second function.
        if (frame.op == .apply_lazy and frame.step == 5) {
            self.pool.fault_wrapper = .fingerprint;
            return;
        }
        if (frame.op != .eval or frame.node == invalid) continue;
        switch (self.node(frame.node)) {
            .fcn_def => if (frame.step == 1 and !frame.deferred_domain) {
                self.pool.fault_wrapper = .fingerprint;
                return;
            },
            .fcn_apply => |app| {
                // A lambda checks its argument against the domain lazily. A named,
                // materialized function receives the already evaluated argument.
                if (frame.step == 101 and self.node(app.fcn) == .fcn_def) {
                    self.pool.fault_wrapper = .fingerprint;
                    return;
                }
            },
            else => {},
        }
    }
}

/// Init may eagerly force a value which TLC first enumerates during fingerprinting.
fn initial_format_demand(self: *const ModelEnv, depth: usize) bool {
    assert(self.init_mode);
    assert(depth <= self.frames.items.len);
    if (self.drivers.items.len == 0) return false;
    const d = self.drivers.items[self.drivers.items.len - 1];
    // Membership and nested subexpressions are forced during Init itself. Only a
    // value assigned to a state variable can be forced again by state formatting.
    if (d.pending != .assign or d.mode != .init) return false;
    var outer: ?ast.OpKind = null;
    for (self.frames.items[depth..]) |frame| {
        if (frame.op != .eval or frame.node == invalid) continue;
        const n = self.node(frame.node);
        if (outer) |kind| return frame.deferred_domain and switch (n) {
            .fcn_def => kind == .set_enum and frame.step == 1,
            .set_filter => kind == .big_union and frame.step == 2,
            else => false,
        };
        if (n != .op) return false;
        if (n.op.kind == .set_enum and n.op.args.len < 2) return false;
        outer = n.op.kind;
    }
    return false;
}

/// Runs until the frame stack is back to `depth` frames, or a top-level driver yields.
pub fn run(self: *ModelEnv, depth: usize) Error!RunResult {
    assert(self.frames.items.len >= depth);
    var steps: u64 = 0;
    while (self.frames.items.len > depth) : (steps += 1) {
        assert(steps < std.math.maxInt(u64));
        if (self.step_budget) |*rem| {
            if (rem.* == 0) return error.EvalFailed;
            rem.* -= 1;
        }
        const fi = self.frames.items.len - 1;
        self.step(fi) catch |err| {
            if (err == error.EvalFailed and try self.catch_assert_error(depth)) continue;
            if (self.frames.items.len > fi) self.err_node = self.frames.items[fi].node;
            self.err_nested = self.frames.items.len > depth + 1;
            if (err == error.EvalFailed) classify_demand(self, depth);
            return err;
        };
        if (self.yielded) {
            self.yielded = false;
            return .solution;
        }
    }
    return .done;
}

pub fn catch_assert_error(self: *ModelEnv, depth: usize) Error!bool {
    assert(depth <= self.frames.items.len);
    var idx = self.frames.items.len;
    while (idx > depth) {
        idx -= 1;
        if (self.frames.items[idx].op != .assert_error) continue;
        const af = self.frames.items[idx];
        while (self.hos.items.len > af.b) {
            var h = self.hos.pop().?;
            h.deinit(self.gpa);
        }
        // Drivers first: their CPs own `.exists_cursor` slots and eval marks, and
        // `pop_cp` requires strict LIFO, so the bulk truncation must come after.
        while (self.drivers.items.len > af.c) {
            self.drv_cleanup(@intCast(self.drivers.items.len - 1));
        }
        const cursor_base: usize = @intCast((af.y >> 1) & 0x7FFF_FFFF);
        while (self.cursors.items.len > cursor_base) {
            var cur = self.cursors.pop().?;
            cur.deinit(self.gpa);
        }
        self.unwind_eval_marks(idx + 1);
        self.pool.mem_stack.shrinkRetainingCapacity(af.d);
        self.frames.shrinkRetainingCapacity(idx + 1);
        self.vstack.shrinkRetainingCapacity(af.vbase);
        self.aux.shrinkRetainingCapacity(af.abase);
        self.cur = @truncate(af.x);
        self.nxt = @truncate(af.x >> 32);
        self.init_mode = (af.y & 1) != 0;
        self.prime_depth = @truncate(af.y >> 32);
        self.ctx.prime_depth = self.prime_depth;
        self.ctx.assert_failed = false;
        self.except_miss = false;
        const expected = self.strings.get(self.pool.get(af.a).a);
        const actual = self.pool.error_text();
        const ok = assert_error_matches(expected, actual);
        try self.finish(self.pool.mk_bool(ok));
        return true;
    }
    return false;
}

fn assert_error_matches(expected: []const u8, actual: []const u8) bool {
    assert(expected.len <= std.math.maxInt(u32));
    assert(actual.len <= std.math.maxInt(u32));
    if (std.mem.eql(u8, expected, actual)) return true;
    const marker = "but it produced the following error:\n";
    const core = if (std.mem.indexOf(u8, expected, marker)) |pos|
        expected[pos + marker.len ..]
    else
        expected;
    if (std.mem.eql(u8, core, actual)) return true;
    if (std.mem.indexOf(u8, core, "\nline ")) |lpos| {
        if (std.mem.eql(u8, core[0..lpos], actual)) return true;
    }
    return false;
}

pub fn step(self: *ModelEnv, fi: usize) Error!void {
    assert(self.cells.items.len >= self.cells_frozen);
    const f = self.frames.items[fi];
    assert(fi == self.frames.items.len - 1);
    switch (f.op) {
        .eval => try self.step_eval(f),
        .force => try self.step_force(f),
        .apply_lazy => try self.step_apply_lazy(f),
        .call_op => try self.step_call_op(f),
        .ho => try self.step_ho(f),
        .driver => try self.step_driver(f),
        .unch => try self.step_unch(f),
        .mem => try self.step_mem(f),
        .assert_error => try self.finish(self.pool.mk_bool(false)),
        .set_filter_bin => try self.step_set_filter_bin(f),
        .cdot_eval => try self.step_cdot_eval(f),
        .memo_call => try self.step_memo_call(f),
    }
}

/// Evaluates `n` in `env` to completion.
pub fn eval(self: *ModelEnv, n: NodeId, env: u32) Error!ValueId {
    const depth = self.frames.items.len;
    const vlen = self.vstack.items.len;
    try self.push_eval(n, env, false);
    const r = try self.run(depth);
    assert(r == .done);
    assert(self.vstack.items.len == vlen + 1);
    return self.vstack.pop().?;
}

// ================================================================ expression frames

pub fn step_eval(self: *ModelEnv, f: Frame) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.op == .eval);
    switch (self.node(f.node)) {
        .bool_lit => |b| try self.finish(self.pool.mk_bool(b)),
        .int_lit => |x| try self.finish(try self.mk_int_lit(x)),
        .str_lit => |s| try self.finish(try self.pool.mk_str(s)),
        .ident => |i| try self.ev_name(f, i.name, i.module_alias, .{}),
        .apply => |a| try self.ev_name(f, a.op_name, a.module_alias, a.args),
        .at_val => {
            const c = self.lookup_local(f.env, at_name) orelse return self.fail(
                "@ used outside an EXCEPT.",
                .{},
            );
            try self.finish(self.cells.items[c].a);
        },
        .op => |o| try self.ev_op(f, o.kind, o.args),
        .apply_expr => |a| try self.ev_apply_expr(f, a.callee, a.args),
        .fcn_apply => |a| try self.ev_fcn_apply(f, a.fcn, self.node_ids(a.args)),
        .field_access => |fa| try self.ev_field(f, fa.rec, fa.field),
        .if_expr => |i| try self.ev_if(f, i.cond, i.then_br, i.else_br),
        .case_expr => |c| try self.ev_case(f, c.arms, c.other),
        .let_in => |l| {
            if (f.step == 1) return self.finish(self.take());
            self.top().step = 1;
            try self.push_eval_mode(
                l.body,
                try self.bind_let(l.defs, l.insts, f.env),
                f.lazy,
                f.set_lazy,
            );
        },
        .quant => |q| try self.ev_quant(f, q.is_forall, q.bounds, q.body),
        .choose => |c| try self.ev_choose(f, c.bound, c.body),
        .set_filter => |sf| try self.ev_set_filter(f, sf.bound, sf.pred),
        .set_map => |sm| try self.ev_set_map(f, sm.elem, sm.bounds),
        .fcn_def => |fd| try self.ev_fcn_def(f, fd.bounds, fd.body, fd.rec_name),
        .record => |r| try self.ev_record(f, r),
        .record_set => |r| try self.ev_record_set(f, r),
        .except => |x| try self.ev_except(f, x.base, x.updates),
        .lambda => return self.fail(
            "A LAMBDA expression can only be an argument of an operator.",
            .{},
        ),
        .temporal_quant => return self.temporal_error(),
        .label => |lb| {
            if (f.step == 1) return self.finish(self.take());
            self.top().step = 1;
            try self.push_eval_mode(lb.body, f.env, f.lazy, f.set_lazy);
        },
        .subexpr => {
            if (f.step == 1) return self.finish(self.take());
            const sub = try self.resolve_subexpr(f.node, f.env);
            if (sub.lit_str != invalid) return self.finish(try self.pool.mk_str(sub.lit_str));
            self.top().step = 1;
            try self.push_eval_mode(sub.node, sub.env, f.lazy, f.set_lazy);
        },
    }
}

pub fn temporal_error(self: *ModelEnv) Error {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.frames.items.len > 0);
    return self.fail(
        "TLC attempted to evaluate a temporal formula where a state or action-lev" ++
            "el expression was expected.",
        .{},
    );
}

/// Evaluates child `k` of a frame that collects its children's values (all on the stack).
pub fn collect(self: *ModelEnv, f: Frame, kids: []const NodeId) Error!bool {
    assert(f.step <= kids.len);
    assert(f.vbase <= self.vstack.items.len);
    return self.collect_lazy(f, kids, false);
}

pub const CollectForce = enum { deep, top_fcn };

/// Collects child expressions propagating `f.lazy` (matching TLC's `EvalControl.KeepLazy`),
/// then forces any result that still holds a lazy function when required by the consumer.
pub fn collect_lazy_force(
    self: *ModelEnv,
    f: Frame,
    kids: []const NodeId,
    mode: CollectForce,
) Error!bool {
    assert(f.vbase <= self.vstack.items.len);
    assert(kids.len < 96);
    if (f.step < kids.len) {
        self.top().step = f.step + 1;
        try self.push_eval(kids[f.step], f.env, f.lazy);
        return false;
    }
    var start_k: usize = 0;
    if (f.step > kids.len) {
        self.vstack.items[f.vbase + f.c] = self.take();
        start_k = f.c + 1;
    }
    assert(self.vstack.items.len == f.vbase + kids.len);
    var k: usize = start_k;
    while (k < kids.len) : (k += 1) {
        const v = self.vstack.items[f.vbase + k];
        const need = switch (mode) {
            .deep => self.pool.has_lazy(v),
            .top_fcn => self.pool.tag(v) == .lazy_fcn,
        };
        if (need) {
            const t = self.top();
            t.c = @intCast(k);
            t.step = @intCast(kids.len + 1);
            try self.push_op(.force, false, v, 0);
            return false;
        }
    }
    return true;
}

pub fn collect_lazy(self: *ModelEnv, f: Frame, kids: []const NodeId, lazy: bool) Error!bool {
    assert(f.step <= kids.len);
    if (f.step < kids.len) {
        self.top().step = f.step + 1;
        try self.push_eval(kids[f.step], f.env, lazy);
        return false;
    }
    assert(self.vstack.items.len == f.vbase + kids.len);
    return true;
}

pub fn args_slice(self: *ModelEnv, f: Frame) []const ValueId {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    return self.vstack.items[f.vbase..];
}

// ---------------------------------------------------------------- names and calls

/// An identifier or an operator application.
pub fn ev_name(
    self: *ModelEnv,
    f: Frame,
    name: StrId,
    alias: StrId,
    args_r: RangeSlice,
) Error!void {
    assert(f.vbase <= self.vstack.items.len);
    assert(f.abase <= self.aux.items.len);
    if (f.step >= 100) return self.ev_name_done(f);
    const args = self.node_ids(args_r);
    var has_inst_open = false;
    if (alias == invalid and self.cells.items[f.env].kind != .root) {
        if (self.lookup_local(f.env, name)) |c| {
            if (self.cells.items[c].kind != .inst_open) return self.ev_local(f, c, args);
            has_inst_open = true;
        }
    }
    const sc = self.cells.items[f.env].scope;
    const can_cache = self.frozen and !has_inst_open and sc < self.scopes_frozen and
        !is_enabled_state(self.cur) and f.node < self.node_cache.items.len;
    if (can_cache) {
        const hit = self.node_cache.items[f.node];
        if (hit.kind != .empty and hit.scope == sc) {
            const shadowed = alias != invalid and self.cells.items[f.env].kind != .root and
                self.lookup_local(f.env, hit.alias_head) != null;
            if (!shadowed) return self.ev_cached_node(f, hit, args);
        }
    }
    const res = try self.resolve_ref_cutoff(
        name,
        alias,
        f.env,
        args,
        self.enabled_cutoff_driver(),
    );
    if (can_cache and res.skip == 0) {
        self.cache_node_res(f.node, sc, f.env, alias, res, args.len);
    }
    try self.ev_res(f, res, args[res.skip..], alias != invalid);
}

pub fn alias_head_id(self: *const ModelEnv, alias: StrId) StrId {
    assert(alias != invalid);
    assert(self.frozen);
    const text = self.name_text(alias);
    const bang = std.mem.indexOfScalar(u8, text, '!') orelse return alias;
    return self.strings.lookup(text[0..bang]) orelse invalid;
}

pub fn ev_cached_node(
    self: *ModelEnv,
    f: Frame,
    hit: NodeCache,
    args: []const NodeId,
) Error!void {
    assert(hit.kind != .empty);
    assert(f.vbase <= self.vstack.items.len);
    switch (hit.kind) {
        .value => {
            assert(args.len == 0);
            return self.finish(hit.a);
        },
        .variable => {
            assert(args.len == 0);
            if (self.cur == invalid) return self.fail(
                "Attempted to read the variable {s} where no state is available.",
                .{self.name_text(hit.b)},
            );
            const v = self.state_mem.items[self.cur + hit.a];
            if (v == none) return self.undefined_ident(hit.b);
            if (self.prime_depth > 0) self.reads_nxt += 1 else self.reads_cur += 1;
            return self.finish(v);
        },
        .user_def => return self.call_user_def(f, hit.a, hit.b, args),
        .builtin => return self.ev_builtin(f, hit.a, args),
        .expr => {
            assert(args.len == 0);
            return self.push_body(f, hit.a, hit.b, 100, 0, 0);
        },
        .lambda => return self.call_lambda(f, hit.a, hit.b, args),
        .empty => unreachable,
    }
}

pub fn cache_node_res(
    self: *ModelEnv,
    nid: NodeId,
    sc: u32,
    env: u32,
    alias: StrId,
    res: Res,
    argc: usize,
) void {
    assert(nid < self.node_cache.items.len);
    assert(sc < self.scopes_frozen);
    var ah: StrId = invalid;
    if (alias != invalid) {
        ah = self.alias_head_id(alias);
        if (ah == invalid) return;
        if (self.cells.items[env].kind != .root and self.lookup_local(env, ah) != null) return;
    }
    var entry: NodeCache = .{ .scope = sc, .alias_head = ah };
    switch (res.kind) {
        .sym => switch (res.sym.kind) {
            .variable => {
                if (argc != 0) return;
                const idx = self.var_index.get(res.name) orelse return;
                entry.kind = .variable;
                entry.a = idx;
                entry.b = res.name;
            },
            .constant => {
                const ov = self.const_vals.get(res.name) orelse return;
                if (!self.fill_override_cache(&entry, ov, argc)) return;
            },
            .def => if (!self.fill_def_cache(
                &entry,
                res.sym.id,
                res.scope,
                sc,
                alias != invalid,
                argc,
            )) return,
            .inst, .builtin => return,
        },
        .builtin => {
            entry.kind = .builtin;
            entry.a = res.builtin;
        },
        .value => {
            if (argc != 0 or ValuePool.is_scratch(res.node)) return;
            entry.kind = .value;
            entry.a = res.node;
        },
        .expr => {
            if (argc != 0 or res.env >= self.cells_frozen) return;
            entry.kind = .expr;
            entry.a = res.node;
            entry.b = res.env;
        },
        .lambda => {
            if (res.env >= self.cells_frozen) return;
            entry.kind = .lambda;
            entry.a = res.node;
            entry.b = res.env;
        },
        .local, .missing => return,
    }
    self.node_cache.items[nid] = entry;
}

pub fn fill_def_cache(
    self: *const ModelEnv,
    entry: *NodeCache,
    d: DefId,
    scope: u32,
    caller_scope: u32,
    qualified: bool,
    argc: usize,
) bool {
    assert(entry.kind == .empty);
    assert(d < self.store.defs.items.len);
    if (scope >= self.scopes_frozen) return false;
    if (self.def_over.get(d)) |ov| {
        if (self.override_applies(ov, caller_scope, qualified)) {
            return self.fill_override_cache(entry, ov, argc);
        }
    }
    const def = self.def_of(d);
    if (def.inst_id != invalid or def.body == invalid) return false;
    if (argc == 0 and self.def_params(d).len == 0) {
        const key = (@as(u64, d) << 32) | scope;
        if (self.def_cache.get(key)) |v| {
            entry.kind = .value;
            entry.a = v;
            return true;
        }
        if (self.is_scope_constant(d, scope)) return false;
    }
    entry.kind = .user_def;
    entry.a = d;
    entry.b = self.scopes.items[scope].root;
    return true;
}
