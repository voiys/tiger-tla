//! Constant-value domain scanner (`ConstValWalk`) for `SchemaInfer` over CoreIR.
//!
//! Cold iterative CoreIR analysis helper with zero runtime recursion and zero dependency on
//! `ast.zig` or `eval.zig` (calls `SchemaInfer`'s `pub` hooks via `anytype`).

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const collect_small_set = schema_mod.collect_small_set;

pub const ConstValMode = enum(u8) { val_expr, set_elems, domain_of };

pub const ConstValItem = struct {
    node: ExprId,
    bind: u32,
    mode: ConstValMode,
    depth: u16 = 0,

    pub fn sub(it: ConstValItem, node: ExprId, mode: ConstValMode) ConstValItem {
        assert(node != invalid);
        assert(it.depth <= max_call_depth);
        return .{
            .node = node,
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

    pub fn push_sub(w: *ConstValWalk, it: ConstValItem, node: ExprId, mode: ConstValMode) bool {
        assert(node != invalid);
        assert(w.sp <= w.stack.len);
        return w.push(it.sub(node, mode));
    }

    pub fn push_scoped(
        w: *ConstValWalk,
        it: ConstValItem,
        node: ExprId,
        bind: u32,
        depth_add: u16,
    ) bool {
        assert(node != invalid);
        assert(it.depth + depth_add <= max_call_depth);
        var next = it.sub(node, it.mode);
        next.bind = bind;
        next.depth = it.depth + depth_add;
        return w.push(next);
    }

    pub fn push_cap(w: *ConstValWalk, it: ConstValItem, rhs: ExprId, lhs: ExprId) bool {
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
    set_node: ExprId,
    bind_id: u32,
) SymError!u32 {
    assert(set_node < self.model.ir.tags.len);
    assert(self.pool.consistent());
    var raw: std.ArrayList(ValueId) = .empty;
    defer raw.deinit(self.gpa);
    const ok = try collect_possible_const_values(self, set_node, bind_id, .set_elems, &raw);
    if (!ok) return invalid;
    if (raw.items.len == 0) return try self.schemas.add_fin_set(self.gpa, &.{});
    const sv = self.pool.mk_set(raw.items) catch return error.EvalFailed;
    var dedup: std.ArrayList(ValueId) = .empty;
    defer dedup.deinit(self.gpa);
    if (!try collect_small_set(self.gpa, self.pool, sv, max_fcn_dom, &dedup)) return invalid;
    for (dedup.items) |dv| try self.collect_value_enums(dv);
    return try self.schemas.add_fin_set(self.gpa, dedup.items);
}

pub fn collect_possible_const_values(
    self: anytype,
    root: ExprId,
    bind0: u32,
    mode0: ConstValMode,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    var w: ConstValWalk = .{ .out = out };
    w.stack[0] = .{ .node = root, .bind = bind0, .mode = mode0 };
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
    const ir = &self.model.ir;
    assert(it.node < ir.tags.len);
    assert(w.sp <= w.stack.len);
    if (it.mode != .domain_of) {
        if (try self.eval_const_if_level0(it.node)) |cv| {
            if (it.mode == .val_expr) {
                try w.out.append(self.gpa, cv);
                return true;
            }
            return collect_small_set(self.gpa, self.pool, cv, max_fcn_dom, w.out);
        }
    }
    return switch (ir.tags[it.node]) {
        .trap => true,
        .if_expr => blk: {
            const tb = ir.b[it.node];
            const eb = ir.c[it.node];
            const ok_t = ir.tags[tb] == .trap or w.push_sub(it, tb, it.mode);
            const ok_e = ir.tags[eb] == .trap or w.push_sub(it, eb, it.mode);
            break :blk ok_t and ok_e;
        },
        .let_bind => blk: {
            const sym = ir.a[it.node];
            if (ir.syms[sym].nxt_phase_lost or ir.syms[sym].is_rec) break :blk false;
            const bh = try self.push_bind(.{
                .kind = .thunk,
                .sym = sym,
                .next = it.bind,
                .a = ir.b[it.node],
                .b = it.bind,
            });
            break :blk w.push_scoped(it, ir.c[it.node], bh, 0);
        },
        .local_ref => step_const_val_local(self, ir.a[it.node], it, w),
        .state_var => blk: {
            if (it.mode == .val_expr) break :blk false;
            const sid = self.var_schemas[ir.a[it.node]];
            if (sid == invalid) break :blk false;
            break :blk append_schema_keys_for(self, sid, it.mode, w.out);
        },
        .op_call => step_const_val_call(self, it.node, it, w),
        .op => step_const_val_op(
            self,
            ir.op_of(it.node),
            ir.ids_slice(ir.b[it.node], ir.c[it.node]),
            it,
            w,
        ),
        .record => step_const_val_record(self, ir.a[it.node], ir.b[it.node], it.mode, w.out),
        .fcn_def => blk: {
            if (it.mode != .domain_of) break :blk false;
            const fd = ir.fcn_defs[ir.a[it.node]];
            if (fd.rec_sym != invalid) break :blk false;
            break :blk w.push_sub(it, fd.set_expr, .set_elems);
        },
        .set_filter => it.mode == .set_elems and w.push_sub(it, ir.b[it.node], .set_elems),
        else => false,
    };
}

fn append_str_val(self: anytype, name: intern.StrId, out: *std.ArrayList(ValueId)) SymError!void {
    assert(name != invalid);
    assert(self.pool.consistent());
    try self.intern_str_id(name);
    const sv = self.pool.mk_str(name) catch return error.EvalFailed;
    const perm = self.pool.promote(sv) catch return error.EvalFailed;
    try out.append(self.gpa, perm);
}

fn step_const_val_record(
    self: anytype,
    start: u32,
    len: u32,
    mode: ConstValMode,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(self.pool.consistent());
    assert(@as(usize, start) + len <= self.model.ir.fields.len);
    if (mode != .domain_of) return false;
    const fs = self.model.ir.fields_slice(start, len);
    for (fs) |f| try append_str_val(self, f.name, out);
    return true;
}

fn append_int_range(self: anytype, len: usize, out: *std.ArrayList(ValueId)) SymError!void {
    assert(len <= max_fcn_dom);
    assert(self.pool.consistent());
    for (1..len + 1) |idx| {
        const iv = self.pool.mk_int_in(.perm, @intCast(idx)) catch return error.EvalFailed;
        try out.append(self.gpa, iv);
    }
}

fn append_schema_domain(self: anytype, sid: u32, out: *std.ArrayList(ValueId)) SymError!bool {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.pool.consistent());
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

fn step_const_val_local(
    self: anytype,
    sym: SymId,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(sym < self.model.ir.syms.len);
    assert(w.sp <= w.stack.len);
    if (self.model.ir.syms[sym].nxt_phase_lost) return false;
    const lb = self.lookup_bind(it.bind, sym) orelse return false;
    if (lb.kind == .val) {
        const sid = if (it.mode == .val_expr) lb.b else lb.a;
        if (sid == invalid) return false;
        return append_schema_keys_for(self, sid, it.mode, w.out);
    }
    if (it.depth >= max_call_depth) return false;
    return w.push_scoped(it, lb.a, lb.b, 1);
}

fn append_schema_keys_for(
    self: anytype,
    sid: u32,
    mode: ConstValMode,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.pool.consistent());
    if (mode == .domain_of) return append_schema_domain(self, sid, out);
    return self.append_schema_fin_keys(sid, out);
}

fn step_const_val_call(
    self: anytype,
    nid: ExprId,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    const ir = &self.model.ir;
    assert(nid < ir.tags.len);
    assert(w.sp <= w.stack.len);
    return switch (try self.resolve_apply_target(nid, it.bind, it.depth)) {
        .ok => |t| w.push_scoped(it, t.body, t.bind, 1),
        .skip, .unsupported => false,
    };
}

fn step_const_val_domain_op(
    self: anytype,
    kind: core_ir.CoreOp,
    args: []const ExprId,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(self.pool.consistent());
    assert(w.sp <= w.stack.len);
    if (kind == .fcn_single and args.len == 2) return w.push_sub(it, args[0], .val_expr);
    if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
        try append_int_range(self, args.len, w.out);
        return true;
    }
    return false;
}

fn push_const_set_list(
    nodes: []const ExprId,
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
    kind: core_ir.CoreOp,
    args: []const ExprId,
    it: ConstValItem,
    w: *ConstValWalk,
) SymError!bool {
    assert(self.pool.consistent());
    assert(w.sp <= w.stack.len);
    if (it.mode == .domain_of) return step_const_val_domain_op(self, kind, args, it, w);
    if (it.mode == .val_expr) return false;
    return switch (kind) {
        .set_enum => args.len <= max_fcn_dom and
            push_const_set_list(args, .val_expr, it, w),
        .cup => args.len == 2 and push_const_set_list(args, .set_elems, it, w),
        .set_diff => args.len == 2 and push_const_set_list(args[0..1], .set_elems, it, w),
        .cap => args.len == 2 and w.push_cap(it, args[1], args[0]),
        .domain => args.len == 1 and push_const_set_list(args[0..1], .domain_of, it, w),
        else => false,
    };
}
