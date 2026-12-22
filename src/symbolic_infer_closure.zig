//! Schema inference: closure-mask verification of inferred schemas over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");

const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const invalid = schema_mod.invalid;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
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
    assert(self.var_schemas.len == self.model.var_count);
    assert(!self.enums.frozen);
    const nvars = self.model.var_count;
    if (nvars > 128) return error.Unsupported;
    var init_m: [2]u64 = .{ 0, 0 };
    for (self.groups.init) |p| {
        const pm = try self.eval_closure_mask(p.root, false);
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
    for (self.groups.actions) |a| {
        const am = try self.eval_closure_mask(a.root, true);
        for (0..nvars) |vi| {
            if (self.schemas.schema_is_bounded(self.var_schemas[vi]) and
                !mask_has(am, @intCast(vi)))
            {
                return error.Unsupported;
            }
        }
    }
    for (self.groups.constraints) |p| _ = try self.eval_closure_mask(p.root, false);
    for (self.groups.action_constraints) |p| _ = try self.eval_closure_mask(p.root, true);
}

pub fn eval_closure_mask(self: *SchemaInfer, root: ExprId, is_next: bool) SymError![2]u64 {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    var w: ClosureWalk = .{};
    try w.push(.{ .node = root });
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
    const ir = &self.model.ir;
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.node < ir.tags.len);
    return switch (ir.tags[top.node]) {
        .let_bind => blk: {
            const sym = ir.a[top.node];
            if (ir.syms[sym].nxt_phase_lost or ir.syms[sym].is_rec) return error.Unsupported;
            top.bind = try self.push_bind(.{
                .kind = .thunk,
                .sym = sym,
                .next = top.bind,
                .a = ir.b[top.node],
                .b = top.bind,
            });
            top.node = ir.c[top.node];
            break :blk null;
        },
        .local_ref => self.step_closure_local(ir.a[top.node], top),
        .op_call => self.step_closure_apply(top.node, top),
        .if_expr => blk: {
            const pidx: u16 = @intCast(w.sp - 1);
            const cond = ir.a[top.node];
            const tb = ir.b[top.node];
            const eb = ir.c[top.node];
            const no_other = ir.tags[eb] == .trap;
            top.op = if (no_other) .and_comb else .or_comb;
            top.stage = 1;
            top.has_child = false;
            top.mask = .{ 0, 0 };
            try w.push(top.child(pidx, cond, false));
            if (!no_other) try w.push(top.child(pidx, eb, true));
            if (ir.tags[tb] != .trap) try w.push(top.child(pidx, tb, !no_other));
            break :blk null;
        },
        .quant_all, .quant_ex => blk: {
            const is_forall = ir.tags[top.node] == .quant_all;
            const bh = try self.bind_sym_bound(ir.a[top.node], ir.b[top.node], top.bind);
            const pidx: u16 = @intCast(w.sp - 1);
            top.op = .and_comb;
            top.stage = 1;
            top.mask = .{ 0, 0 };
            var body = top.child(pidx, ir.c[top.node], !is_forall);
            body.bind = bh;
            try w.push(body);
            break :blk null;
        },
        .op => self.step_closure_op(
            ir.op_of(top.node),
            ir.ids_slice(ir.b[top.node], ir.c[top.node]),
            top,
            w,
            is_next,
        ),
        else => .{ 0, 0 },
    };
}

pub fn step_closure_local(self: *SchemaInfer, sym: SymId, top: *ClosureFrame) SymError!?[2]u64 {
    assert(sym < self.model.ir.syms.len);
    if (self.model.ir.syms[sym].nxt_phase_lost) return error.Unsupported;
    const lb = self.lookup_bind(top.bind, sym) orelse return .{ 0, 0 };
    if (lb.kind == .val) return .{ 0, 0 };
    if (top.depth >= max_call_depth) return error.Unsupported;
    top.depth += 1;
    top.node = lb.a;
    top.bind = lb.b;
    return null;
}

pub fn step_closure_apply(self: *SchemaInfer, nid: ExprId, top: *ClosureFrame) SymError!?[2]u64 {
    assert(nid < self.model.ir.tags.len);
    assert(self.pool.consistent());
    return switch (try self.resolve_apply_target(nid, top.bind, top.depth)) {
        .ok => |t| blk: {
            top.depth += 1;
            top.node = t.body;
            top.bind = t.bind;
            break :blk null;
        },
        .skip => .{ 0, 0 },
        .unsupported => error.Unsupported,
    };
}

pub fn step_closure_op(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    top: *ClosureFrame,
    w: *ClosureWalk,
    is_next: bool,
) SymError!?[2]u64 {
    assert(self.pool.consistent());
    assert(w.sp <= w.stack.len);
    const pidx: u16 = @intCast(w.sp - 1);
    switch (kind) {
        .and_ => {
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
        .or_ => {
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
            for (args) |a| try w.push(top.child(pidx, a, false));
            return null;
        },
        else => return try self.check_closure_atomic(kind, args, top.*, is_next),
    }
}

pub fn check_closure_atomic(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    fr: ClosureFrame,
    is_next: bool,
) SymError![2]u64 {
    assert(self.pool.consistent());
    assert(args.len < invalid);
    var m: [2]u64 = .{ 0, 0 };
    if (kind == .eq and args.len == 2) {
        try self.check_closure_eq_side(args[0], args[1], fr, is_next, &m);
        try self.check_closure_eq_side(args[1], args[0], fr, is_next, &m);
    } else if (kind == .in_set and args.len == 2) {
        if (try self.state_var_of(args[0], fr.bind)) |sr| {
            if (sr.primed == is_next) {
                const e_opt = try self.infer_set_elem_schema_bound(args[1], fr.bind);
                const esid = e_opt orelse return error.Unsupported;
                const v_sid = self.var_schemas[sr.vi];
                if (!try self.schemas.schema_contained_in(self.pool, esid, v_sid)) {
                    return error.Unsupported;
                }
                mask_set(&m, sr.vi);
            }
        }
    } else if (kind == .subseteq and args.len == 2) {
        if (try self.state_var_of(args[0], fr.bind)) |sr| {
            if (sr.primed == is_next and
                self.schemas.nodes.items[self.var_schemas[sr.vi]].kind == .fin_set)
            {
                const rsid = (try self.infer_expr_schema_bound(args[1], fr.bind)) orelse
                    return error.Unsupported;
                if (self.schemas.nodes.items[rsid].kind != .fin_set or
                    !try self.schemas.schema_contained_in(
                        self.pool,
                        rsid,
                        self.var_schemas[sr.vi],
                    ))
                {
                    return error.Unsupported;
                }
                mask_set(&m, sr.vi);
            }
        }
    } else if (kind == .seq_cat) {
        return error.Unsupported;
    }
    return m;
}

pub fn check_closure_eq_side(
    self: *SchemaInfer,
    lhs: ExprId,
    rhs: ExprId,
    fr: ClosureFrame,
    is_next: bool,
    m: *[2]u64,
) SymError!void {
    assert(lhs < self.model.ir.tags.len);
    assert(rhs < self.model.ir.tags.len);
    const sr = (try self.state_var_of(lhs, fr.bind)) orelse return;
    if (sr.primed != is_next) return;
    const rsid = (try self.infer_expr_schema_bound(rhs, fr.bind)) orelse
        return error.Unsupported;
    if (!try self.schemas.schema_contained_in(self.pool, rsid, self.var_schemas[sr.vi])) {
        return error.Unsupported;
    }
    mask_set(m, sr.vi);
}
