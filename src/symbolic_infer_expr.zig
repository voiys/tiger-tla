//! Schema inference: explicit-stack expression walk over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const stdlib = @import("stdlib.zig");

const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const InferMergeMode = SchemaInfer.InferMergeMode;
const InferStepRes = SchemaInfer.InferStepRes;
const InferTask = SchemaInfer.InferTask;
const InferWalk = SchemaInfer.InferWalk;
const TaskWalk = SchemaInfer.TaskWalk;
const open_infer_set_list = SchemaInfer.open_infer_set_list;

pub fn infer_expr_schema_bound(
    self: *SchemaInfer,
    root: ExprId,
    bind0: u32,
) SymError!?u32 {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    return self.run_infer_stack(.{ .kind = .expr, .node = root, .bind = bind0 });
}

pub fn infer_set_elem_schema_bound(
    self: *SchemaInfer,
    root: ExprId,
    bind0: u32,
) SymError!?u32 {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    return self.run_infer_stack(.{ .kind = .set_elem, .node = root, .bind = bind0 });
}

pub fn unwind_cap_fail(self: *SchemaInfer, w: *InferWalk) bool {
    const ir = &self.model.ir;
    assert(w.sp <= w.stack.len);
    assert(self.pool.consistent());
    while (w.sp > 0 and w.stack[w.sp - 1].merge_mode != .cap_either) w.sp -= 1;
    if (w.sp == 0) return false;
    const cap_t = &w.stack[w.sp - 1];
    w.res.items.len = cap_t.base;
    w.dom_buf.items.len = cap_t.dom_start;
    cap_t.merge_mode = .none;
    const args = ir.ids_slice(ir.b[cap_t.node], ir.c[cap_t.node]);
    cap_t.node = args[1];
    cap_t.stage = 0;
    return true;
}

pub fn finish_walk_step(
    self: *SchemaInfer,
    Task: type,
    w: *TaskWalk(Task),
    top: Task,
    built: u32,
) SymError!void {
    assert(w.sp > 0);
    assert(top.base <= w.res.items.len);
    w.res.items.len = top.base;
    try w.res.append(self.gpa, built);
    if (top.dom_len > 0) w.dom_buf.items.len = top.dom_start;
    w.sp -= 1;
}

pub fn run_infer_stack(self: *SchemaInfer, first: InferTask) SymError!?u32 {
    assert(first.node < self.model.ir.tags.len);
    assert(self.pool.consistent());
    var w: InferWalk = .{ .gpa = self.gpa };
    defer w.deinit();
    w.push(first);
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        if (steps >= 1024) return null;
        const top = &w.stack[w.sp - 1];
        if (top.stage == 0) {
            const st = if (top.kind == .expr)
                try self.step_infer_expr_open(top, &w)
            else
                try self.step_infer_set_open(top, &w);
            if (st == .done) w.sp -= 1;
            if (st == .fail and !self.unwind_cap_fail(&w)) return null;
            continue;
        }
        if (top.merge_mode == .except_base or top.merge_mode == .set_map_dom) {
            const cont = try self.continue_infer_phase(top, &w);
            if (!cont and !self.unwind_cap_fail(&w)) return null;
            continue;
        }
        const kids = w.res.items[top.base..];
        const built = (try self.step_infer_close(top.*, kids, &w.dom_buf)) orelse {
            if (!self.unwind_cap_fail(&w)) return null;
            continue;
        };
        try self.finish_walk_step(InferTask, &w, top.*, built);
    }
    assert(w.res.items.len == 1);
    return w.res.items[0];
}

pub fn step_infer_expr_open(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    const ir = &self.model.ir;
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    var cur_n = top.node;
    var cur_b = top.bind;
    var cur_d = top.depth;
    var unwraps: u32 = 0;
    while (unwraps < 16) : (unwraps += 1) {
        switch (ir.tags[cur_n]) {
            .int_lit => return w.emit(try self.schemas.add_prim(self.gpa, .int)),
            .bool_lit => return w.emit(try self.schemas.add_prim(self.gpa, .bool_t)),
            .str_lit => {
                try self.intern_str_id(ir.a[cur_n]);
                return w.emit(try self.schemas.add_prim(self.gpa, .enum_t));
            },
            .const_val => {
                const cv = try self.resolve_const(ir.a[cur_n]);
                const sid = (try self.schema_from_value(cv)) orelse return .fail;
                return w.emit(sid);
            },
            .let_bind => {
                const sym = ir.a[cur_n];
                if (ir.syms[sym].nxt_phase_lost or ir.syms[sym].is_rec) return .fail;
                cur_b = try self.push_bind(.{
                    .kind = .thunk,
                    .sym = sym,
                    .next = cur_b,
                    .a = ir.b[cur_n],
                    .b = cur_b,
                });
                cur_n = ir.c[cur_n];
            },
            .local_ref => {
                if (try self.resolve_infer_local(ir.a[cur_n], &cur_n, &cur_b, &cur_d, w)) |st| {
                    return st;
                }
            },
            .op_call => {
                if (try self.open_infer_apply(cur_n, &cur_n, &cur_b, &cur_d)) |st| return st;
            },
            else => {
                top.node = cur_n;
                top.bind = cur_b;
                top.depth = cur_d;
                return self.open_infer_expr_compound(top, w);
            },
        }
    }
    return .fail;
}

pub fn open_infer_expr_compound(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    const ir = &self.model.ir;
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.node < ir.tags.len);
    return switch (ir.tags[top.node]) {
        .state_var => blk: {
            const existing = self.var_schemas[ir.a[top.node]];
            if (existing == invalid) break :blk .fail;
            break :blk try w.emit(existing);
        },
        .if_expr => open_infer_if(self, top, w),
        .field_get => blk: {
            top.field = ir.b[top.node];
            break :blk open_infer_single(.field_get, ir.a[top.node], top, w);
        },
        .tuple_proj => blk: {
            top.field = ir.b[top.node];
            break :blk open_infer_single(.tuple_proj, ir.a[top.node], top, w);
        },
        .fcn_apply => open_infer_single(.fcn_idx, ir.a[top.node], top, w),
        .except_one => open_infer_single(
            .except_base,
            ir.except_steps[ir.a[top.node]].base,
            top,
            w,
        ),
        .set_filter => blk: {
            const fdom = try self.infer_possible_values_set(ir.b[top.node], top.bind);
            if (fdom == invalid) break :blk .fail;
            break :blk try w.emit(fdom);
        },
        .quant_all, .quant_ex => w.emit(try self.schemas.add_prim(self.gpa, .bool_t)),
        .choose => blk: {
            top.kind = .set_elem;
            top.node = ir.b[top.node];
            break :blk .pushed;
        },
        .builtin_call => self.open_infer_builtin(
            ir.a[top.node],
            ir.ids_slice(ir.b[top.node], ir.c[top.node]),
            top,
            w,
        ),
        .op => self.open_infer_op_expr(
            ir.op_of(top.node),
            ir.ids_slice(ir.b[top.node], ir.c[top.node]),
            top,
            w,
        ),
        .record => self.open_infer_record(ir.a[top.node], ir.b[top.node], false, top, w),
        .fcn_def => self.open_infer_fcn_def(ir.fcn_defs[ir.a[top.node]], top, w),
        else => self.resolve_infer_const(top.node, w),
    };
}

fn open_infer_if(self: *SchemaInfer, top: *InferTask, w: *InferWalk) InferStepRes {
    const ir = &self.model.ir;
    assert(top.node < ir.tags.len);
    assert(ir.tags[top.node] == .if_expr);
    const tb = ir.b[top.node];
    const eb = ir.c[top.node];
    const t_trap = ir.tags[tb] == .trap;
    const e_trap = ir.tags[eb] == .trap;
    if (t_trap and e_trap) return .fail;
    if (e_trap or t_trap) {
        top.node = if (e_trap) tb else eb;
        return .pushed;
    }
    return self.push_pair_merge(tb, eb, top, w);
}

pub fn push_pair_merge(
    _: *SchemaInfer,
    a: ExprId,
    b: ExprId,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (w.sp + 2 > w.stack.len) return .fail;
    w.open_phase(top, .merge_all);
    w.push_child(top, top.kind, b);
    w.push_child(top, top.kind, a);
    return .pushed;
}

pub fn resolve_infer_local(
    self: *SchemaInfer,
    sym: SymId,
    cur_n: *ExprId,
    cur_b: *u32,
    cur_d: *u16,
    w: *InferWalk,
) SymError!?InferStepRes {
    const ir = &self.model.ir;
    assert(sym < ir.syms.len);
    if (ir.syms[sym].nxt_phase_lost) return .fail;
    if (cur_b.* != invalid) {
        if (self.lookup_bind(cur_b.*, sym)) |lb| {
            if (lb.kind == .val) {
                if (lb.a == invalid) return .fail;
                return try w.emit(lb.a);
            }
            if (cur_d.* >= max_call_depth) return .fail;
            cur_d.* += 1;
            cur_n.* = lb.a;
            cur_b.* = lb.b;
            return null;
        }
    }
    if (self.is_sym_int_const_sym(sym)) {
        return try w.emit(try self.schemas.add_prim(self.gpa, .int));
    }
    return .fail;
}

pub fn open_infer_apply(
    self: *SchemaInfer,
    nid: ExprId,
    cur_n: *ExprId,
    cur_b: *u32,
    cur_d: *u16,
) SymError!?InferStepRes {
    assert(nid < self.model.ir.tags.len);
    return switch (try self.resolve_apply_target(nid, cur_b.*, cur_d.*)) {
        .ok => |t| blk: {
            cur_d.* += 1;
            cur_n.* = t.body;
            cur_b.* = t.bind;
            break :blk null;
        },
        .skip, .unsupported => .fail,
    };
}

pub fn open_infer_builtin(
    self: *SchemaInfer,
    bi: u32,
    args: []const ExprId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(bi < stdlib.table.len);
    assert(w.sp <= w.stack.len);
    const bid = stdlib.table[bi].info.id;
    return switch (bid) {
        .len, .cardinality => w.emit(try self.schemas.add_prim(self.gpa, .int)),
        .head => blk: {
            if (args.len != 1 or w.sp + 1 > w.stack.len) break :blk .fail;
            w.open_phase(top, .head_elem);
            w.push_child(top, .expr, args[0]);
            break :blk .pushed;
        },
        else => self.resolve_infer_const(top.node, w),
    };
}

pub fn resolve_infer_const(
    self: *SchemaInfer,
    node: ExprId,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(node < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const cv = (try self.eval_const_if_level0(node)) orelse return .fail;
    const sid = (try self.schema_from_value(cv)) orelse return .fail;
    return w.emit(sid);
}

pub fn open_infer_single(
    mode: InferMergeMode,
    child: ExprId,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (w.sp + 1 > w.stack.len) return .fail;
    w.open_phase(top, mode);
    w.push_child(top, .expr, child);
    return .pushed;
}

pub fn open_infer_op_compound(
    self: *SchemaInfer,
    kind: CoreOp,
    args: []const ExprId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
        return open_infer_set_list(args, .expr, .none, top, w);
    }
    if (kind == .fcn_single and args.len == 2 and w.sp + 1 <= w.stack.len) {
        const kv = (try self.eval_const_if_level0(args[0])) orelse return .fail;
        try self.collect_value_enums(kv);
        top.dom_start = @intCast(w.dom_buf.items.len);
        top.dom_len = 1;
        try w.dom_buf.append(self.gpa, kv);
        w.open_phase(top, .none);
        w.push_child(top, .expr, args[1]);
        return .pushed;
    }
    if (kind == .fcn_combine and args.len == 2 and w.sp + 2 <= w.stack.len) {
        const r = self.push_pair_merge(args[0], args[1], top, w);
        if (r == .pushed) top.merge_mode = .fcn_comb;
        return r;
    }
    return .fail;
}
