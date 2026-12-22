//! Schema inference: CoreIR scan pass, bound binding and operator/ident schema hints.

const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const const_scan = @import("symbolic_const_scan.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const max_schema_steps = schema_mod.max_schema_steps;
const const_eval_budget = schema_mod.const_eval_budget;
const SymError = schema_mod.SymError;
const SchemaKind = schema_mod.SchemaKind;
const ApplyTarget = SchemaInfer.ApplyTarget;
const ScanAt = SchemaInfer.ScanAt;
const ScanItem = SchemaInfer.ScanItem;

pub fn scan_ast(self: *SchemaInfer, root: ExprId) SymError!void {
    assert(root < self.model.ir.tags.len);
    assert(self.var_schemas.len == self.model.var_count);
    var stack: std.ArrayList(ScanItem) = .empty;
    defer stack.deinit(self.gpa);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = root, .bind = invalid, .depth = 0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (steps >= max_schema_steps) return error.Unsupported;
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.asBytes(&it.node));
        h.update(std.mem.asBytes(&it.bind));
        if ((try seen.getOrPut(self.gpa, h.final())).found_existing) continue;
        const at: ScanAt = .{ .bind = it.bind, .depth = it.depth, .stack = &stack };
        try self.scan_one(it.node, at);
    }
}

pub fn push_here(self: *SchemaInfer, at: ScanAt, nid: ExprId) SymError!void {
    assert(nid < self.model.ir.tags.len);
    assert(self.pool.consistent());
    try self.scan_push(at.stack, nid, at.bind, at.depth);
}

pub fn push_bound(self: *SchemaInfer, at: ScanAt, nid: ExprId, bind: u32) SymError!void {
    assert(nid < self.model.ir.tags.len);
    assert(self.pool.consistent());
    try self.scan_push(at.stack, nid, bind, at.depth);
}

pub fn scan_push(
    self: *SchemaInfer,
    stack: *std.ArrayList(ScanItem),
    nid: ExprId,
    bind_id: u32,
    d: u16,
) SymError!void {
    assert(nid < self.model.ir.tags.len);
    assert(d <= max_call_depth);
    try stack.append(self.gpa, .{ .node = nid, .bind = bind_id, .depth = d });
}

pub fn scan_one(self: *SchemaInfer, n: ExprId, at: ScanAt) SymError!void {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(at.depth <= max_call_depth);
    switch (ir.tags[n]) {
        .str_lit => try self.intern_str_id(ir.a[n]),
        .const_val => try self.collect_value_enums(try self.resolve_const(ir.a[n])),
        .local_ref => {
            const sym = ir.a[n];
            if (ir.syms[sym].nxt_phase_lost) return error.Unsupported;
            if (at.depth < max_call_depth) {
                if (self.lookup_bind(at.bind, sym)) |lb| {
                    if (lb.kind == .thunk) try self.scan_push(at.stack, lb.a, lb.b, at.depth + 1);
                }
            }
        },
        .op_call => {
            const args = ir.ids_slice(ir.b[n], ir.c[n]);
            for (args) |a| try self.push_here(at, a);
            switch (try self.resolve_apply_target(n, at.bind, at.depth)) {
                .ok => |t| try self.scan_push(at.stack, t.body, t.bind, at.depth + 1),
                .skip => {},
                .unsupported => return error.Unsupported,
            }
        },
        .builtin_call => {
            for (ir.ids_slice(ir.b[n], ir.c[n])) |a| try self.push_here(at, a);
        },
        .op => try self.scan_op(ir.op_of(n), ir.ids_slice(ir.b[n], ir.c[n]), at),
        .if_expr => {
            const cond = ir.a[n];
            if (try self.state_var_of(cond, at.bind)) |sv_ref| {
                const bs = try self.schemas.add_prim(self.gpa, .bool_t);
                try self.record_var_schema(sv_ref.vi, bs, true);
            }
            try self.push_here(at, cond);
            if (ir.tags[ir.b[n]] != .trap) try self.push_here(at, ir.b[n]);
            if (ir.tags[ir.c[n]] != .trap) try self.push_here(at, ir.c[n]);
        },
        else => try self.scan_one_compound(n, at),
    }
}

pub fn scan_one_compound(self: *SchemaInfer, n: ExprId, at: ScanAt) SymError!void {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(at.depth <= max_call_depth);
    switch (ir.tags[n]) {
        .let_bind => {
            const sym = ir.a[n];
            if (ir.syms[sym].nxt_phase_lost or ir.syms[sym].is_rec) return error.Unsupported;
            const bh = try self.push_bind(.{
                .kind = .thunk,
                .sym = sym,
                .next = at.bind,
                .a = ir.b[n],
                .b = at.bind,
            });
            try self.push_here(at, ir.b[n]);
            try self.push_bound(at, ir.c[n], bh);
        },
        .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            try self.push_here(at, ir.b[n]);
            const bh = try self.bind_sym_bound(ir.a[n], ir.b[n], at.bind);
            try self.push_bound(at, ir.c[n], bh);
        },
        .fcn_def => {
            const fd = ir.fcn_defs[ir.a[n]];
            try self.push_here(at, fd.set_expr);
            const bh = try self.bind_sym_bound(fd.sym, fd.set_expr, at.bind);
            try self.push_bound(at, fd.body, bh);
        },
        .record, .record_set => {
            for (ir.fields_slice(ir.a[n], ir.b[n])) |f| {
                try self.intern_str_id(f.name);
                try self.push_here(at, f.expr);
            }
        },
        .fcn_apply => {
            try self.push_here(at, ir.a[n]);
            for (ir.ids_slice(ir.b[n], ir.c[n])) |a| try self.push_here(at, a);
        },
        .field_get => {
            try self.intern_str_id(ir.b[n]);
            try self.push_here(at, ir.a[n]);
        },
        .tuple_proj => try self.push_here(at, ir.a[n]),
        .except_one => {
            const es = ir.except_steps[ir.a[n]];
            try self.push_here(at, es.base);
            if (es.is_field) {
                try self.intern_str_id(es.key_or_field);
            } else {
                try self.push_here(at, es.key_or_field);
            }
            const base_sid = (try self.infer_expr_schema_bound(es.base, at.bind)) orelse invalid;
            const leaf_sid = if (base_sid != invalid)
                (try self.step_except_schema(base_sid, es, at.bind)) orelse invalid
            else
                invalid;
            const bh = try self.push_bind(.{
                .kind = .val,
                .sym = es.val_sym,
                .next = at.bind,
                .a = leaf_sid,
            });
            try self.push_bound(at, es.val_expr, bh);
        },
        else => {},
    }
}

pub fn bind_sym_bound(
    self: *SchemaInfer,
    sym: SymId,
    set_node: ExprId,
    prev_bind: u32,
) SymError!u32 {
    assert(sym < self.model.ir.syms.len);
    assert(set_node < self.model.ir.tags.len);
    const esid = (try self.infer_set_elem_schema_bound(set_node, prev_bind)) orelse invalid;
    const fdom = try self.infer_possible_values_set(set_node, prev_bind);
    return self.push_bind(.{
        .kind = .val,
        .sym = sym,
        .next = prev_bind,
        .a = esid,
        .b = fdom,
    });
}

pub fn scan_op(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    at: ScanAt,
) SymError!void {
    assert(args.len < invalid);
    assert(at.depth <= max_call_depth);
    for (args) |a| try self.push_here(at, a);
    if ((kind == .eq or kind == .ne) and args.len == 2) {
        const allow_conf = kind == .eq;
        if (try self.state_var_of(args[0], at.bind)) |sr| {
            if (try self.infer_expr_schema_bound(args[1], at.bind)) |sid| {
                try self.record_var_schema(sr.vi, sid, allow_conf);
            }
        }
        if (try self.state_var_of(args[1], at.bind)) |sr| {
            if (try self.infer_expr_schema_bound(args[0], at.bind)) |sid| {
                try self.record_var_schema(sr.vi, sid, allow_conf);
            }
        }
    } else if ((kind == .in_set or kind == .not_in_set) and args.len == 2) {
        if (try self.state_var_of(args[0], at.bind)) |sr| {
            if (try self.infer_set_elem_schema_bound(args[1], at.bind)) |sid| {
                try self.record_var_schema(sr.vi, sid, kind == .in_set);
            }
        }
    } else if (kind == .subseteq and args.len == 2) {
        if (try self.state_var_of(args[0], at.bind)) |sr| {
            if (try self.infer_expr_schema_bound(args[1], at.bind)) |sid| {
                if (self.schemas.nodes.items[sid].kind == .fin_set) {
                    try self.record_var_schema(sr.vi, sid, true);
                }
            }
        }
    } else if (kind == .lt or kind == .le or kind == .gt or kind == .ge or
        kind == .add or kind == .sub or kind == .mul or kind == .div_floor or
        kind == .mod_op or kind == .neg or kind == .dot_dot or
        kind == .not_op or kind == .and_ or kind == .or_ or kind == .imp or kind == .eqv)
    {
        const pkind: SchemaKind = if (kind == .not_op or kind == .and_ or kind == .or_ or
            kind == .imp or kind == .eqv) .bool_t else .int;
        for (args) |a| {
            if (try self.state_var_of(a, at.bind)) |sr| {
                const ps = try self.schemas.add_prim(self.gpa, pkind);
                try self.record_var_schema(sr.vi, ps, true);
            }
        }
    }
}

pub fn infer_scalar_op_schema(self: *SchemaInfer, kind: CoreOp) SymError!?u32 {
    assert(self.schemas.nodes.items.len < invalid);
    return switch (kind) {
        .neg, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => try self.schemas.add_prim(
            self.gpa,
            .int,
        ),
        .not_op,
        .and_,
        .or_,
        .imp,
        .eqv,
        .eq,
        .ne,
        .lt,
        .le,
        .gt,
        .ge,
        .in_set,
        .not_in_set,
        .subseteq,
        .tuple_check_len,
        => try self.schemas.add_prim(self.gpa, .bool_t),
        else => null,
    };
}

pub fn eval_const_if_level0(self: *SchemaInfer, n: ExprId) SymError!?ValueId {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(self.pool.consistent());
    const fl = ir.meta[n].flags;
    if (fl.level != 0 or !fl.closed) return null;
    const val = core_eval.eval_const_bounded(
        self.gpa,
        self.model,
        self.pool,
        self.std_ctx,
        n,
        const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => return null,
    };
    const v = val orelse return null;
    return self.pool.promote_keep_lazy(v) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
}

pub fn eval_const_int(self: *SchemaInfer, n: ExprId) SymError!?i64 {
    assert(n < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const v = (try self.eval_const_if_level0(n)) orelse return null;
    const e = self.pool.get(v);
    if (e.tag != .int_v) return null;
    return self.pool.int_of(v);
}

pub fn append_schema_fin_keys(
    self: *SchemaInfer,
    sid: u32,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.pool.consistent());
    const nd = self.schemas.nodes.items[sid];
    if (nd.kind != .fin_set) return false;
    if (out.items.len + nd.len > max_fcn_dom) return false;
    try out.appendSlice(self.gpa, self.schemas.keys.items[nd.start..][0..nd.len]);
    return true;
}

pub fn infer_possible_values_set(
    self: *SchemaInfer,
    set_node: ExprId,
    bind_id: u32,
) SymError!u32 {
    return const_scan.infer_possible_values_set(self, set_node, bind_id);
}

pub fn resolve_apply_target(
    self: *SchemaInfer,
    nid: ExprId,
    bind_id: u32,
    depth: u16,
) SymError!ApplyTarget {
    const ir = &self.model.ir;
    assert(nid < ir.tags.len);
    assert(ir.tags[nid] == .op_call);
    if (depth >= max_call_depth) return .unsupported;
    const sym = ir.a[nid];
    const si = ir.syms[sym];
    if (si.nxt_phase_lost) return .unsupported;
    if (si.def_idx == invalid or si.def_idx >= self.model.defs.len) return .skip;
    const def = self.model.defs[si.def_idx];
    const params = ir.syms_slice(def.params.start, def.params.len);
    const args = ir.ids_slice(ir.b[nid], ir.c[nid]);
    if (def.is_recursive or params.len != args.len) return .unsupported;
    const bh = (try self.push_thunk_binds(params, args, invalid, bind_id)) orelse
        return .unsupported;
    return .{ .ok = .{ .body = def.body, .bind = bh } };
}
