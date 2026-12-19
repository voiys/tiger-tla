//! Constant-value domain scanner (`ConstValWalk`) for `SchemaInfer` in `symbolic.zig`.
//!
//! Cold iterative AST analysis helper with zero runtime recursion and zero dependency on
//! `pipeline.zig` or `symbolic.zig` (calls `SchemaInfer`'s `pub` hooks via `anytype`).
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const collect_small_set = schema_mod.collect_small_set;

pub const ConstValMode = enum(u8) { val_expr, set_elems, domain_of };

pub const ConstValItem = struct {
    node: NodeId,
    env: u32,
    bind: u32,
    mode: ConstValMode,
    depth: u16 = 0,

    /// A sibling item at `node` sharing this item's env, bind and depth.
    pub fn sub(it: ConstValItem, node: NodeId, mode: ConstValMode) ConstValItem {
        assert(node != invalid);
        assert(it.depth <= max_call_depth);
        return .{
            .node = node,
            .env = it.env,
            .bind = it.bind,
            .mode = mode,
            .depth = it.depth,
        };
    }
};

pub const ConstValCkpt = struct {
    sp: usize,
    out_len: usize,
    alt: ConstValItem,
};

/// Explicit walk state of `collect_possible_const_values`: item stack, `cap` checkpoints
/// and the output list.
pub const ConstValWalk = struct {
    stack: [64]ConstValItem = undefined,
    sp: usize = 0,
    ckpts: [8]ConstValCkpt = undefined,
    csp: usize = 0,
    out: *std.ArrayList(ValueId),

    pub fn push(w: *ConstValWalk, it: ConstValItem) bool {
        assert(it.node != invalid);
        assert(it.depth <= max_call_depth);
        assert(w.sp <= w.stack.len);
        if (w.sp >= w.stack.len) return false;
        w.stack[w.sp] = it;
        w.sp += 1;
        return true;
    }

    pub fn push_sub(w: *ConstValWalk, it: ConstValItem, node: NodeId, mode: ConstValMode) bool {
        assert(node != invalid);
        assert(w.sp <= w.stack.len);
        return w.push(it.sub(node, mode));
    }

    /// Pushes `node` in `env`/`bind` as a call of `it`: same mode, `depth_add` deeper.
    pub fn push_scoped(
        w: *ConstValWalk,
        it: ConstValItem,
        node: NodeId,
        env: u32,
        bind: u32,
        depth_add: u16,
    ) bool {
        assert(node != invalid);
        assert(it.depth + depth_add <= max_call_depth);
        var next = it.sub(node, it.mode);
        next.env = env;
        next.bind = bind;
        next.depth = it.depth + depth_add;
        return w.push(next);
    }

    /// Checkpoints the `rhs` alternative of a `cap`, then pushes `lhs`.
    pub fn push_cap(w: *ConstValWalk, it: ConstValItem, rhs: NodeId, lhs: NodeId) bool {
        assert(lhs != invalid);
        assert(rhs != invalid);
        assert(w.csp <= w.ckpts.len);
        assert(w.sp < w.stack.len);
        if (w.csp >= w.ckpts.len) return false;
        w.ckpts[w.csp] = .{
            .sp = w.sp,
            .out_len = w.out.items.len,
            .alt = it.sub(rhs, .set_elems),
        };
        w.csp += 1;
        return w.push_sub(it, lhs, .set_elems);
    }

    /// Restores the newest checkpoint, retrying its alternative; false if none is left.
    pub fn backtrack(w: *ConstValWalk) bool {
        assert(w.csp <= w.ckpts.len);
        if (w.csp == 0) return false;
        w.csp -= 1;
        assert(w.ckpts[w.csp].sp < w.stack.len);
        assert(w.ckpts[w.csp].out_len <= w.out.items.len);
        w.sp = w.ckpts[w.csp].sp;
        w.out.items.len = w.ckpts[w.csp].out_len;
        w.stack[w.sp] = w.ckpts[w.csp].alt;
        w.sp += 1;
        return true;
    }
};

pub fn infer_possible_values_set(
    self: anytype,
    set_node: NodeId,
    env_id: u32,
    bind_id: u32,
) SymError!u32 {
    assert(set_node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.env.frozen);
    var raw: std.ArrayList(ValueId) = .empty;
    defer raw.deinit(self.gpa);
    const ok = try collect_possible_const_values(
        self,
        set_node,
        env_id,
        bind_id,
        .set_elems,
        &raw,
    );
    if (!ok) return invalid;
    if (raw.items.len == 0) return try self.schemas.add_fin_set(self.gpa, &.{});
    const sv = self.env.pool.mk_set(raw.items) catch return error.EvalFailed;
    var dedup: std.ArrayList(ValueId) = .empty;
    defer dedup.deinit(self.gpa);
    if (!try collect_small_set(self.gpa, self.env, sv, max_fcn_dom, &dedup)) return invalid;
    for (dedup.items) |dv| try self.collect_value_enums(dv);
    return try self.schemas.add_fin_set(self.gpa, dedup.items);
}

pub fn collect_possible_const_values(
    self: anytype,
    root: NodeId,
    env0: u32,
    bind0: u32,
    mode0: ConstValMode,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(self.env.frozen);
    var w: ConstValWalk = .{ .out = out };
    w.stack[0] = .{ .node = root, .env = env0, .bind = bind0, .mode = mode0 };
    w.sp = 1;
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        if (steps >= 512) return false;
        w.sp -= 1;
        const ok = try step_const_val_item(self, w.stack[w.sp], &w);
        if (!ok and !w.backtrack()) return false;
        if (out.items.len > max_fcn_dom * 4) return false;
    }
    return true;
}

fn step_const_val_item(self: anytype, it: ConstValItem, w: *ConstValWalk) SymError!bool {
    assert(it.node != invalid);
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    if (it.mode != .domain_of) {
        if (try self.eval_const_if_level0_bound(it.node, it.env, it.bind)) |cv| {
            if (it.mode == .val_expr) {
                try w.out.append(self.gpa, cv);
                return true;
            }
            return collect_small_set(self.gpa, self.env, cv, max_fcn_dom, w.out);
        }
    }
    switch (self.env.node(it.node)) {
        .label => |lb| return w.push_sub(it, lb.body, it.mode),
        .if_expr => |ie| return w.push_sub(it, ie.then_br, it.mode) and
            w.push_sub(it, ie.else_br, it.mode),
        .case_expr => |ce| return push_const_case(self, ce, it, w),
        .let_in => |li| return push_const_let(self, li, it, w),
        .ident => |id| return step_const_val_ident(self, id, it, w),
        .apply => |ap| return step_const_val_apply(self, ap, it, w),
        .op => |o| return step_const_val_op(self, o, it, w),
        .record => |rs| return step_const_val_record(self, rs, it.mode, w.out),
        .fcn_def => |fd| return step_const_val_fcn_def(self, fd, it, w),
        .set_filter => |sf| return it.mode == .set_elems and sf.bound.set_node != invalid and
            w.push_sub(it, sf.bound.set_node, .set_elems),
        else => return false,
    }
}

fn push_const_case(self: anytype, ce: anytype, it: ConstValItem, w: *ConstValWalk) bool {
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
    if (arms.len == 0) return false;
    for (arms) |a| {
        if (!w.push_sub(it, a.body, it.mode)) return false;
    }
    return ce.other == invalid or w.push_sub(it, ce.other, it.mode);
}

fn push_const_let(
    self: anytype,
    li: anytype,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    const bh = (try self.push_infer_let_binds(li, it.env, it.bind)) orelse return false;
    return w.push_scoped(it, li.body, it.env, bh, 0);
}

fn append_str_val(self: anytype, name: intern.StrId, out: *std.ArrayList(ValueId)) SymError!void {
    assert(name != invalid);
    assert(self.env.frozen);
    try self.intern_str_id(name);
    const sv = self.env.pool.mk_str(name) catch return error.EvalFailed;
    try out.append(self.gpa, sv);
}

fn step_const_val_record(
    self: anytype,
    rs: ast.RangeSlice,
    mode: ConstValMode,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(self.env.frozen);
    assert(rs.start <= self.env.store.field_nodes.items.len);
    if (mode != .domain_of) return false;
    const fs = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
    assert(fs.len < invalid);
    for (fs) |f| try append_str_val(self, f.name, out);
    return true;
}

fn step_const_val_fcn_def(self: anytype, fd: anytype, it: ConstValItem, w: *ConstValWalk) bool {
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    if (it.mode != .domain_of or fd.rec_name != invalid) return false;
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return false;
    return bs[0].set_node != invalid and w.push_sub(it, bs[0].set_node, .set_elems);
}

fn append_int_range(self: anytype, len: usize, out: *std.ArrayList(ValueId)) SymError!void {
    assert(len <= max_fcn_dom);
    assert(self.env.frozen);
    for (1..len + 1) |idx| {
        const iv = self.env.pool.mk_int(@intCast(idx)) catch return error.EvalFailed;
        try out.append(self.gpa, iv);
    }
}

fn append_schema_domain(self: anytype, sid: u32, out: *std.ArrayList(ValueId)) SymError!bool {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.env.frozen);
    const nd = self.schemas.nodes.items[sid];
    switch (nd.kind) {
        .record => {
            for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
                try append_str_val(self, f.name, out);
            }
            return true;
        },
        .fcn => {
            try out.appendSlice(self.gpa, self.schemas.keys.items[nd.start..][0..nd.len]);
            return true;
        },
        .tuple => {
            try append_int_range(self, nd.len, out);
            return true;
        },
        else => return false,
    }
}

fn step_const_val_ident(
    self: anytype,
    id: anytype,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(id.name != invalid);
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    if (id.module_alias == invalid and it.bind != invalid) {
        if (self.lookup_bind(it.bind, id.name)) |lb| {
            if (lb.kind == .val) {
                const sid = if (it.mode == .val_expr) lb.b else lb.a;
                if (sid == invalid) return false;
                return append_schema_keys_for(self, sid, it.mode, w.out);
            }
            if (it.depth >= max_call_depth) return false;
            if (lb.kind == .thunk) return w.push_scoped(it, lb.a, lb.b, lb.c, 1);
            const d = self.env.def_of(lb.a);
            if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                return false;
            }
            return w.push_scoped(it, d.body, lb.b, lb.c, 1);
        }
    }
    if (it.mode != .val_expr) {
        if (try self.state_var_of(it.node, it.env, it.bind)) |sr| {
            const sid = self.var_schemas[sr.vi];
            if (sid == invalid) return false;
            return append_schema_keys_for(self, sid, it.mode, w.out);
        }
    }
    const nxt = (try self.unwrap_zero_arg_def(id.name, id.module_alias, it.env)) orelse
        return false;
    if (it.depth >= max_call_depth) return false;
    return w.push_scoped(it, nxt.node, nxt.env, invalid, 1);
}

/// Appends the domain (`domain_of`) or the finite keys of schema `sid` to `out`.
fn append_schema_keys_for(
    self: anytype,
    sid: u32,
    mode: ConstValMode,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.env.frozen);
    if (mode == .domain_of) return append_schema_domain(self, sid, out);
    return self.append_schema_fin_keys(sid, out);
}

fn step_const_val_apply(
    self: anytype,
    ap: anytype,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    return switch (try self.resolve_apply_target(ap, it.env, it.bind, it.depth)) {
        .ok => |t| w.push_scoped(it, t.body, t.env, t.bind, 1),
        .skip, .unsupported => false,
    };
}

fn step_const_val_domain_op(
    self: anytype,
    kind: ast.OpKind,
    args: []const NodeId,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    if (kind == .prime and args.len == 1) return w.push_sub(it, args[0], .domain_of);
    if (kind == .fcn_single and args.len == 2) return w.push_sub(it, args[0], .val_expr);
    if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
        try append_int_range(self, args.len, w.out);
        return true;
    }
    return false;
}

fn push_const_set_list(
    nodes: []const NodeId,
    mode: ConstValMode,
    it: ConstValItem,
    w: *ConstValWalk,
) bool {
    assert(nodes.len <= max_fcn_dom);
    assert(w.sp <= w.stack.len);
    for (nodes) |n| {
        if (!w.push_sub(it, n, mode)) return false;
    }
    return true;
}

fn step_const_val_op(
    self: anytype,
    o: anytype,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(it.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    const args = self.env.node_ids(o.args);
    if (it.mode == .domain_of) return step_const_val_domain_op(self, o.kind, args, it, w);
    if (it.mode == .val_expr) return false;
    return switch (o.kind) {
        .set_enum => args.len <= max_fcn_dom and
            push_const_set_list(args, .val_expr, it, w),
        .cup => args.len == 2 and push_const_set_list(args, .set_elems, it, w),
        .set_diff => args.len == 2 and push_const_set_list(args[0..1], .set_elems, it, w),
        .cap => args.len == 2 and w.push_cap(it, args[1], args[0]),
        .domain => args.len == 1 and push_const_set_list(args[0..1], .domain_of, it, w),
        else => false,
    };
}
