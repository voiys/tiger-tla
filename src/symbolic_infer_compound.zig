//! Schema inference: records, function defs, set shapes and EXCEPT schemas over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const stdlib = @import("stdlib.zig");

const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const InferMergeMode = SchemaInfer.InferMergeMode;
const InferStepRes = SchemaInfer.InferStepRes;
const InferTask = SchemaInfer.InferTask;
const InferTaskKind = SchemaInfer.InferTaskKind;
const InferWalk = SchemaInfer.InferWalk;

pub fn open_infer_op_expr(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (try self.infer_scalar_op_schema(kind)) |s| return w.emit(s);
    if (kind == .tuple or kind == .fcn_single or kind == .fcn_combine) {
        return self.open_infer_op_compound(kind, args, top, w);
    }
    if (kind == .set_enum or kind == .domain) {
        const fsid = try self.infer_possible_values_set(top.node, top.bind);
        if (fsid == invalid) return .fail;
        return w.emit(fsid);
    }
    if (kind == .cup and args.len == 2) return self.push_pair_merge(args[0], args[1], top, w);
    if (kind == .set_diff and args.len == 2) {
        top.node = args[0];
        return .pushed;
    }
    if (kind == .cap and args.len == 2 and w.sp + 1 <= w.stack.len) {
        return w.open_cap(top, .expr, args[0]);
    }
    if (kind == .big_union and args.len == 1) {
        const cv = (try self.eval_const_if_level0(top.node)) orelse return .fail;
        const sid = (try self.schema_from_value(cv)) orelse return .fail;
        return w.emit(sid);
    }
    return .fail;
}

pub fn open_infer_record(
    self: *SchemaInfer,
    start: u32,
    len: u32,
    is_set: bool,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const fns = self.model.ir.fields_slice(start, len);
    if (fns.len == 0 or fns.len > max_fcn_dom or w.sp + fns.len > w.stack.len) return .fail;
    w.open_phase(top, .none);
    var k: usize = fns.len;
    while (k > 0) {
        k -= 1;
        w.push_child(top, if (is_set) .set_elem else .expr, fns[k].expr);
    }
    return .pushed;
}

pub fn append_infer_dom(
    self: *SchemaInfer,
    w: *InferWalk,
    top: *const InferTask,
    set_node: ExprId,
) SymError!?u32 {
    assert(set_node < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const dstart = w.dom_buf.items.len;
    const fdom = try self.infer_possible_values_set(set_node, top.bind);
    const ok = fdom != invalid and try self.append_schema_fin_keys(fdom, &w.dom_buf);
    if (!ok or w.dom_buf.items.len == dstart) {
        w.dom_buf.items.len = dstart;
        return null;
    }
    return fdom;
}

pub fn open_infer_fcn_def(
    self: *SchemaInfer,
    fd: core_ir.FcnDefInfo,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (fd.rec_sym != invalid or w.sp + 1 > w.stack.len) return .fail;
    const dstart: u32 = @intCast(w.dom_buf.items.len);
    const fdom = (try self.append_infer_dom(w, top, fd.set_expr)) orelse return .fail;
    const dlen: u32 = @intCast(w.dom_buf.items.len - dstart);
    const esid = (try self.elem_schema_of_fin_set(fdom)) orelse {
        w.dom_buf.items.len = dstart;
        return .fail;
    };
    const benv_b = try self.push_bind(.{
        .kind = .val,
        .sym = fd.sym,
        .next = top.bind,
        .a = esid,
        .b = fdom,
    });
    w.open_phase(top, .none);
    top.dom_start = dstart;
    top.dom_len = dlen;
    w.push_bound(top, .expr, fd.body, benv_b);
    return .pushed;
}

pub fn elem_schema_of_fin_set(self: *SchemaInfer, fsid: u32) SymError!?u32 {
    assert(fsid < self.schemas.nodes.items.len);
    assert(self.pool.consistent());
    const nd = self.schemas.nodes.items[fsid];
    if (nd.kind != .fin_set or nd.len == 0) return null;
    var acc: u32 = invalid;
    for (self.schemas.keys.items[nd.start..][0..nd.len]) |kv| {
        const ks = (try self.schema_from_value(kv)) orelse return null;
        if (acc == invalid) {
            acc = ks;
        } else {
            const ms = try self.schemas.merge_schemas(self.gpa, self.pool, acc, ks);
            acc = ms orelse return null;
        }
    }
    return if (acc == invalid) null else acc;
}

pub fn is_empty_set_enum(self: *const SchemaInfer, n: ExprId) bool {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(self.pool.consistent());
    return ir.tags[n] == .op and ir.op_of(n) == .set_enum and ir.c[n] == 0;
}

pub fn step_infer_set_open(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    const ir = &self.model.ir;
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (try self.eval_const_if_level0(top.node)) |sv| {
        const sid = (try self.schema_from_set_value(sv)) orelse return .fail;
        return w.emit(sid);
    }
    return switch (ir.tags[top.node]) {
        .const_val => blk: {
            const sv = try self.resolve_const(ir.a[top.node]);
            const sid = (try self.schema_from_set_value(sv)) orelse break :blk .fail;
            break :blk try w.emit(sid);
        },
        .op => self.open_infer_set_op(
            ir.op_of(top.node),
            ir.ids_slice(ir.b[top.node], ir.c[top.node]),
            top,
            w,
        ),
        .record_set => self.open_infer_record(ir.a[top.node], ir.b[top.node], true, top, w),
        .if_expr => open_infer_set_if(self, top, w),
        .let_bind => open_infer_set_let(self, top),
        .set_filter => blk: {
            top.node = ir.b[top.node];
            break :blk .pushed;
        },
        .set_map => self.open_infer_set_map(top.node, top, w),
        .local_ref => self.open_infer_set_local(ir.a[top.node], top, w),
        .state_var => blk: {
            const existing = self.var_schemas[ir.a[top.node]];
            if (existing != invalid) {
                if (try self.elem_schema_of_fin_set(existing)) |es| break :blk try w.emit(es);
            }
            break :blk .fail;
        },
        .builtin_call => self.open_infer_set_builtin(ir.a[top.node], w),
        .op_call => self.open_infer_set_apply(top.node, top),
        else => .fail,
    };
}

fn open_infer_set_if(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    const ir = &self.model.ir;
    assert(top.node < ir.tags.len);
    assert(ir.tags[top.node] == .if_expr);
    const tb = ir.b[top.node];
    const eb = ir.c[top.node];
    if (ir.tags[tb] == .trap or self.is_empty_set_enum(tb)) {
        if (ir.tags[eb] == .trap) return .fail;
        top.node = eb;
        return .pushed;
    }
    if (ir.tags[eb] == .trap or self.is_empty_set_enum(eb)) {
        top.node = tb;
        return .pushed;
    }
    return self.push_pair_merge(tb, eb, top, w);
}

fn open_infer_set_let(self: *SchemaInfer, top: *InferTask) SymError!InferStepRes {
    const ir = &self.model.ir;
    assert(top.node < ir.tags.len);
    assert(ir.tags[top.node] == .let_bind);
    const sym = ir.a[top.node];
    if (ir.syms[sym].nxt_phase_lost or ir.syms[sym].is_rec) return .fail;
    top.bind = try self.push_bind(.{
        .kind = .thunk,
        .sym = sym,
        .next = top.bind,
        .a = ir.b[top.node],
        .b = top.bind,
    });
    top.node = ir.c[top.node];
    return .pushed;
}

pub fn open_infer_set_local(
    self: *SchemaInfer,
    sym: core_ir.SymId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(sym < self.model.ir.syms.len);
    if (self.model.ir.syms[sym].nxt_phase_lost) return .fail;
    const lb = self.lookup_bind(top.bind, sym) orelse return .fail;
    if (lb.kind == .val) {
        if (lb.a == invalid) return .fail;
        const es = (try self.elem_schema_of_fin_set(lb.a)) orelse return .fail;
        return w.emit(es);
    }
    if (top.depth >= max_call_depth) return .fail;
    top.depth += 1;
    top.node = lb.a;
    top.bind = lb.b;
    return .pushed;
}

pub fn open_infer_set_builtin(
    self: *SchemaInfer,
    bi: u32,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(bi < stdlib.table.len);
    assert(w.sp <= w.stack.len);
    const bid = stdlib.table[bi].info.id;
    if (bid == .boolean_set) return w.emit(try self.schemas.add_prim(self.gpa, .bool_t));
    if (bid == .nat or bid == .int_set) return w.emit(try self.schemas.add_prim(self.gpa, .int));
    return .fail;
}

pub fn open_infer_set_apply(
    self: *SchemaInfer,
    nid: ExprId,
    top: *InferTask,
) SymError!InferStepRes {
    assert(nid < self.model.ir.tags.len);
    return switch (try self.resolve_apply_target(nid, top.bind, top.depth)) {
        .ok => |t| blk: {
            top.depth += 1;
            top.node = t.body;
            top.bind = t.bind;
            break :blk .pushed;
        },
        .skip, .unsupported => .fail,
    };
}

pub fn open_infer_set_map(
    self: *SchemaInfer,
    nid: ExprId,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    const ir = &self.model.ir;
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (w.sp + 1 > w.stack.len) return .fail;
    w.open_phase(top, .set_map_dom);
    w.push_child(top, .set_elem, ir.b[nid]);
    return .pushed;
}

pub fn open_infer_set_list(
    args: []const ExprId,
    elem_kind: InferTaskKind,
    merge_mode: InferMergeMode,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(args.len > 0);
    assert(args.len <= max_fcn_dom);
    if (w.sp + args.len > w.stack.len) return .fail;
    w.open_phase(top, merge_mode);
    var k: usize = args.len;
    while (k > 0) {
        k -= 1;
        w.push_child(top, elem_kind, args[k]);
    }
    return .pushed;
}

pub fn open_infer_set_compound(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (kind == .set_enum and args.len > 0 and args.len <= max_fcn_dom) {
        return open_infer_set_list(args, .expr, .merge_all, top, w);
    }
    if (kind == .cross and args.len > 0 and args.len <= max_fcn_dom) {
        return open_infer_set_list(args, .set_elem, .none, top, w);
    }
    if (kind == .fcn_set and args.len == 2 and w.sp + 1 <= w.stack.len) {
        const dstart: u32 = @intCast(w.dom_buf.items.len);
        _ = (try self.append_infer_dom(w, top, args[0])) orelse return .fail;
        const dlen: u32 = @intCast(w.dom_buf.items.len - dstart);
        w.open_phase(top, .none);
        top.dom_start = dstart;
        top.dom_len = dlen;
        w.push_child(top, .set_elem, args[1]);
        return .pushed;
    }
    return .fail;
}

pub fn open_infer_set_op(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (kind == .dot_dot) return w.emit(try self.schemas.add_prim(self.gpa, .int));
    if (kind == .powerset and args.len == 1) {
        const sid = try self.infer_possible_values_set(args[0], top.bind);
        if (sid == invalid) return .fail;
        return w.emit(sid);
    }
    if (kind == .domain and args.len == 1) {
        const fsid = try self.infer_possible_values_set(top.node, top.bind);
        if (fsid == invalid) return .fail;
        const es = (try self.elem_schema_of_fin_set(fsid)) orelse return .fail;
        return w.emit(es);
    }
    if (kind == .set_enum or kind == .fcn_set or kind == .cross) {
        return self.open_infer_set_compound(kind, args, top, w);
    }
    if (kind == .cup and args.len == 2) {
        if (self.is_empty_set_enum(args[0])) {
            top.node = args[1];
            return .pushed;
        }
        if (self.is_empty_set_enum(args[1])) {
            top.node = args[0];
            return .pushed;
        }
        return self.push_pair_merge(args[0], args[1], top, w);
    }
    if (kind == .set_diff and args.len == 2) {
        top.node = args[0];
        return .pushed;
    }
    if (kind == .cap and args.len == 2 and w.sp + 1 <= w.stack.len) {
        return w.open_cap(top, .set_elem, args[0]);
    }
    return .fail;
}

pub fn continue_infer_set_map(self: *SchemaInfer, top: *InferTask, w: *InferWalk) SymError!bool {
    const ir = &self.model.ir;
    assert(top.merge_mode == .set_map_dom);
    assert(top.base <= w.res.items.len);
    const kids = w.res.items[top.base..];
    if (kids.len != 1) return false;
    const fdom = try self.infer_possible_values_set(ir.b[top.node], top.bind);
    const bh = try self.push_bind(.{
        .kind = .val,
        .sym = ir.a[top.node],
        .next = top.bind,
        .a = kids[0],
        .b = fdom,
    });
    w.res.items.len = top.base;
    top.* = .{
        .kind = .expr,
        .node = ir.c[top.node],
        .bind = bh,
        .depth = top.depth,
    };
    return true;
}

pub fn continue_infer_phase(self: *SchemaInfer, top: *InferTask, w: *InferWalk) SymError!bool {
    const ir = &self.model.ir;
    assert(top.stage == 1);
    assert(w.sp > 0);
    if (top.merge_mode == .set_map_dom) return self.continue_infer_set_map(top, w);
    const es = ir.except_steps[ir.a[top.node]];
    if (w.res.items.len != top.base + 1 or w.sp + 1 > w.stack.len) return false;
    const base_sid = w.res.items[top.base];
    top.merge_mode = .except_upd;
    const leaf = (try self.step_except_schema(base_sid, es, top.bind)) orelse return false;
    const ub = try self.push_bind(.{
        .kind = .val,
        .sym = es.val_sym,
        .next = top.bind,
        .a = leaf,
    });
    w.push_bound(top, .expr, es.val_expr, ub);
    return true;
}

pub fn step_except_schema(
    self: *SchemaInfer,
    cur: u32,
    es: core_ir.ExceptStep,
    bind_id: u32,
) SymError!?u32 {
    _ = bind_id;
    const nd = self.schemas.nodes.items[cur];
    if (es.is_field) {
        if (nd.kind != .record) return null;
        for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
            if (f.name == es.key_or_field) return f.schema;
        }
        return null;
    }
    if (nd.kind == .fcn) return nd.elem;
    if (nd.kind != .tuple) return null;
    if (try self.eval_const_int(es.key_or_field)) |iv| {
        if (iv < 1 or iv > nd.len) return null;
        return self.schemas.elems.items[nd.start + @as(usize, @intCast(iv - 1))];
    }
    var acc = self.schemas.elems.items[nd.start];
    for (1..nd.len) |i| {
        acc = (try self.schemas.merge_schemas(
            self.gpa,
            self.pool,
            acc,
            self.schemas.elems.items[nd.start + i],
        )) orelse return null;
    }
    return acc;
}
