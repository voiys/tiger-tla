//! Schema inference: closure-mask verification of inferred schemas.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const schema_mod = @import("symbolic_schema.zig");

const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const NodeId = ast.NodeId;
const invalid = schema_mod.invalid;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const BoundedStack = schema_mod.BoundedStack;
const ClosureFrame = SchemaInfer.ClosureFrame;
const ClosureWalk = SchemaInfer.ClosureWalk;
const invalid_parent = SchemaInfer.invalid_parent;

pub fn mask_set(m: *[2]u64, vi: u32) void {
    assert(vi < 128);
    m[vi >> 6] |= @as(u64, 1) << @intCast(vi & 63);
    assert(mask_has(m.*, vi));
}

pub fn mask_has(m: [2]u64, vi: u32) bool {
    assert(vi < 128);
    assert((vi >> 6) < m.len);
    return (m[vi >> 6] & (@as(u64, 1) << @intCast(vi & 63))) != 0;
}

pub fn mask_merge_child(parent: *ClosureFrame, child_m: [2]u64, contribute: bool) void {
    assert(parent.op == .and_comb or parent.op == .or_comb);
    assert(parent.stage == 1);
    if (!contribute) return;
    if (parent.op == .and_comb) {
        parent.mask[0] |= child_m[0];
        parent.mask[1] |= child_m[1];
        return;
    }
    if (!parent.has_child) {
        parent.mask = child_m;
        parent.has_child = true;
        return;
    }
    parent.mask[0] &= child_m[0];
    parent.mask[1] &= child_m[1];
}

pub fn verify_all_closure(self: *SchemaInfer) SymError!void {
    assert(self.var_schemas.len == self.env.var_count());
    assert(!self.enums.frozen);
    const nvars = self.env.var_count();
    if (nvars > 128) return error.Unsupported;
    var init_m: [2]u64 = .{ 0, 0 };
    for (self.env.init_preds.items) |p| {
        const pm = try self.eval_closure_mask(p.node, p.env, false);
        init_m[0] |= pm[0];
        init_m[1] |= pm[1];
    }
    for (0..nvars) |vi| {
        if (self.schemas.schema_is_bounded(self.var_schemas[vi]) and
            !mask_has(init_m, @intCast(vi)))
        {
            return error.Unsupported;
        }
    }
    for (self.env.actions.items) |a| {
        const am = try self.eval_closure_mask(a.node, a.env, true);
        for (0..nvars) |vi| {
            if (self.schemas.schema_is_bounded(self.var_schemas[vi]) and
                !mask_has(am, @intCast(vi)))
            {
                return error.Unsupported;
            }
        }
    }
    for (self.env.constraints.items) |p| _ = try self.eval_closure_mask(p.node, p.env, false);
    for (self.env.action_constraints.items) |p| {
        _ = try self.eval_closure_mask(p.node, p.env, true);
    }
}

pub fn eval_closure_mask(
    self: *SchemaInfer,
    root: NodeId,
    env0: u32,
    is_next: bool,
) SymError![2]u64 {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(self.env.frozen);
    var w: ClosureWalk = .{};
    try w.push(.{ .node = root, .env = env0 });
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        if (steps >= 4096) return error.Unsupported;
        const top = &w.stack[w.sp - 1];
        if (top.stage == 1) {
            const m = top.mask;
            const contrib = top.contribute;
            const pidx = top.parent_idx;
            w.sp -= 1;
            if (pidx == invalid_parent) return m;
            mask_merge_child(&w.stack[pidx], m, contrib);
            continue;
        }
        const leaf = try self.step_closure_open(top, &w, is_next);
        if (leaf) |m| {
            const contrib = top.contribute;
            const pidx = top.parent_idx;
            w.sp -= 1;
            if (pidx == invalid_parent) return m;
            mask_merge_child(&w.stack[pidx], m, contrib);
        }
    }
    unreachable;
}

pub fn step_closure_open(
    self: *SchemaInfer,
    top: *ClosureFrame,
    w: *ClosureWalk,
    is_next: bool,
) SymError!?[2]u64 {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.node != invalid);
    switch (self.env.node(top.node)) {
        .label => |lb| {
            top.node = lb.body;
            return null;
        },
        .let_in => |li| {
            top.bind = (try self.push_infer_let_binds(li, top.env, top.bind)) orelse
                return error.Unsupported;
            top.node = li.body;
            return null;
        },
        .ident => |id| return self.step_closure_ident(id, top),
        .apply => |ap| return self.step_closure_apply(ap, top),
        .if_expr => |ie| {
            const pidx: u16 = @intCast(w.sp - 1);
            top.op = .or_comb;
            top.stage = 1;
            top.has_child = false;
            try w.push(top.child(pidx, ie.cond, false));
            try w.push(top.child(pidx, ie.else_br, true));
            try w.push(top.child(pidx, ie.then_br, true));
            return null;
        },
        .case_expr => |ce| return self.step_closure_case(ce, top, w),
        .quant => |q| return self.step_closure_quant(q, top, w),
        .op => |o| return self.step_closure_op(o, top, w, is_next),
        else => return .{ 0, 0 },
    }
}

pub fn step_closure_ident(self: *SchemaInfer, id: anytype, top: *ClosureFrame) SymError!?[2]u64 {
    assert(id.name != invalid);
    assert(top.env < self.env.cells.items.len);
    if (id.module_alias == invalid and top.bind != invalid) {
        if (self.lookup_bind(top.bind, id.name)) |lb| {
            if (lb.kind == .val) return .{ 0, 0 };
            if (top.depth >= max_call_depth) return error.Unsupported;
            top.depth += 1;
            if (lb.kind == .thunk) {
                top.node = lb.a;
                top.env = lb.b;
                top.bind = lb.c;
                return null;
            }
            const d = self.env.def_of(lb.a);
            if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                return .{ 0, 0 };
            }
            top.node = d.body;
            top.env = lb.b;
            top.bind = lb.c;
            return null;
        }
    }
    const nxt = (try self.unwrap_zero_arg_def(id.name, id.module_alias, top.env)) orelse
        return .{ 0, 0 };
    if (top.depth >= max_call_depth) return error.Unsupported;
    top.depth += 1;
    top.node = nxt.node;
    top.env = nxt.env;
    top.bind = invalid;
    return null;
}

pub fn step_closure_apply(self: *SchemaInfer, ap: anytype, top: *ClosureFrame) SymError!?[2]u64 {
    assert(top.env < self.env.cells.items.len);
    assert(self.env.frozen);
    return switch (try self.resolve_apply_target(ap, top.env, top.bind, top.depth)) {
        .ok => |t| blk: {
            top.depth += 1;
            top.node = t.body;
            top.env = t.env;
            top.bind = t.bind;
            break :blk null;
        },
        .skip => .{ 0, 0 },
        .unsupported => error.Unsupported,
    };
}

pub fn step_closure_case(
    self: *SchemaInfer,
    ce: anytype,
    top: *ClosureFrame,
    w: *ClosureWalk,
) SymError!?[2]u64 {
    assert(top.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
    if (arms.len == 0) return .{ 0, 0 };
    const pidx: u16 = @intCast(w.sp - 1);
    const has_other = ce.other != invalid;
    top.op = if (has_other) .or_comb else .and_comb;
    top.stage = 1;
    top.has_child = false;
    if (has_other) {
        try w.push(top.child(pidx, ce.other, true));
    }
    var k: usize = arms.len;
    while (k > 0) {
        k -= 1;
        try w.push(top.child(pidx, arms[k].guard, false));
        try w.push(top.child(pidx, arms[k].body, has_other));
    }
    return null;
}

pub fn step_closure_quant(
    self: *SchemaInfer,
    q: anytype,
    top: *ClosureFrame,
    w: *ClosureWalk,
) SymError!?[2]u64 {
    assert(top.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    var bh = top.bind;
    for (ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)) |b| {
        bh = try self.bind_ast_bound(b, top.env, bh);
    }
    const pidx: u16 = @intCast(w.sp - 1);
    top.op = .and_comb;
    top.stage = 1;
    top.mask = .{ 0, 0 };
    var body = top.child(pidx, q.body, !q.is_forall);
    body.bind = bh;
    try w.push(body);
    return null;
}

pub fn step_closure_op(
    self: *SchemaInfer,
    o: anytype,
    top: *ClosureFrame,
    w: *ClosureWalk,
    is_next: bool,
) SymError!?[2]u64 {
    assert(top.env < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    const args = self.env.node_ids(o.args);
    const pidx: u16 = @intCast(w.sp - 1);
    switch (o.kind) {
        .and_op, .conj_list => {
            if (args.len == 0) return .{ 0, 0 };
            top.op = .and_comb;
            top.stage = 1;
            top.mask = .{ 0, 0 };
            var k: usize = args.len;
            while (k > 0) {
                k -= 1;
                try w.push(top.child(pidx, args[k], true));
            }
            return null;
        },
        .or_op, .disj_list => {
            if (args.len == 0) return .{ 0, 0 };
            top.op = .or_comb;
            top.stage = 1;
            top.has_child = false;
            var k: usize = args.len;
            while (k > 0) {
                k -= 1;
                try w.push(top.child(pidx, args[k], true));
            }
            return null;
        },
        .imp, .not_op, .eqv => {
            if (args.len == 0) return .{ 0, 0 };
            top.op = .and_comb;
            top.stage = 1;
            top.mask = .{ 0, 0 };
            for (args) |a| {
                try w.push(top.child(pidx, a, false));
            }
            return null;
        },
        else => return try self.check_closure_atomic(o.kind, args, top.*, is_next),
    }
}

pub fn check_closure_atomic(
    self: *SchemaInfer,
    kind: ast.OpKind,
    args: []const NodeId,
    fr: ClosureFrame,
    is_next: bool,
) SymError![2]u64 {
    assert(fr.env < self.env.cells.items.len);
    assert(args.len < invalid);
    var m: [2]u64 = .{ 0, 0 };
    if (kind == .eq and args.len == 2) {
        try self.check_closure_eq_side(args[0], args[1], fr, is_next, &m);
        try self.check_closure_eq_side(args[1], args[0], fr, is_next, &m);
    } else if (kind == .in_set and args.len == 2) {
        if (try self.state_var_of(args[0], fr.env, fr.bind)) |sr| {
            if (sr.primed == is_next) {
                const e_opt = try self.infer_set_elem_schema_bound(args[1], fr.env, fr.bind);
                const esid = e_opt orelse return error.Unsupported;
                const v_sid = self.var_schemas[sr.vi];
                if (!try self.schemas.schema_contained_in(self.env, esid, v_sid)) {
                    return error.Unsupported;
                }
                mask_set(&m, sr.vi);
            }
        }
    } else if (kind == .subseteq and args.len == 2) {
        if (try self.state_var_of(args[0], fr.env, fr.bind)) |sr| {
            if (sr.primed == is_next and
                self.schemas.nodes.items[self.var_schemas[sr.vi]].kind == .fin_set)
            {
                const rsid = (try self.infer_expr_schema_bound(args[1], fr.env, fr.bind)) orelse
                    return error.Unsupported;
                if (self.schemas.nodes.items[rsid].kind != .fin_set or
                    !try self.schemas.schema_contained_in(
                        self.env,
                        rsid,
                        self.var_schemas[sr.vi],
                    ))
                {
                    return error.Unsupported;
                }
                mask_set(&m, sr.vi);
            }
        }
    } else if (kind == .unchanged and args.len == 1 and is_next) {
        try self.mark_unchanged_mask(args[0], fr.env, fr.bind, &m);
    } else if (kind == .seq_cat) {
        return error.Unsupported;
    }
    return m;
}

pub fn check_closure_eq_side(
    self: *SchemaInfer,
    lhs: NodeId,
    rhs: NodeId,
    fr: ClosureFrame,
    is_next: bool,
    m: *[2]u64,
) SymError!void {
    assert(lhs != invalid);
    assert(rhs != invalid);
    assert(fr.env < self.env.cells.items.len);
    const sr = (try self.state_var_of(lhs, fr.env, fr.bind)) orelse return;
    if (sr.primed != is_next) return;
    const rsid = (try self.infer_expr_schema_bound(rhs, fr.env, fr.bind)) orelse
        return error.Unsupported;
    if (!try self.schemas.schema_contained_in(self.env, rsid, self.var_schemas[sr.vi])) {
        return error.Unsupported;
    }
    mask_set(m, sr.vi);
}

pub fn mark_unchanged_mask(
    self: *SchemaInfer,
    root: NodeId,
    env0: u32,
    bind0: u32,
    m: *[2]u64,
) SymError!void {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(self.env.frozen);
    const Item = struct { n: NodeId, e: u32, b: u32, d: u16 };
    var st: BoundedStack(Item, 64) = .{};
    _ = st.push(.{ .n = root, .e = env0, .b = bind0, .d = 0 });
    var steps: u32 = 0;
    while (st.len > 0) : (steps += 1) {
        if (steps >= 256) break;
        const it = st.pop();
        if (try self.state_var_of(it.n, it.e, it.b)) |sr| {
            if (!sr.primed) mask_set(m, sr.vi);
            continue;
        }
        switch (self.env.node(it.n)) {
            .op => |o| if (o.kind == .tuple) {
                for (self.env.node_ids(o.args)) |a| {
                    _ = st.push(.{ .n = a, .e = it.e, .b = it.b, .d = it.d });
                }
            },
            .ident => |id| {
                if (id.module_alias == invalid and it.b != invalid) {
                    if (self.lookup_bind(it.b, id.name)) |lb| {
                        if (lb.kind == .thunk and it.d < max_call_depth and
                            st.push(.{ .n = lb.a, .e = lb.b, .b = lb.c, .d = it.d + 1 }))
                        {
                            continue;
                        }
                    }
                }
                if (try self.unwrap_zero_arg_def(id.name, id.module_alias, it.e)) |nxt| {
                    if (it.d < max_call_depth) {
                        _ = st.push(.{
                            .n = nxt.node,
                            .e = nxt.env,
                            .b = invalid,
                            .d = it.d + 1,
                        });
                    }
                }
            },
            else => {},
        }
    }
}
