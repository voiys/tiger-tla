//! Schema/enum inference over the model (`SchemaInfer`) and its entry point.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const lookup_bind_entry = @import("symbolic_types.zig").lookup_bind_entry;
const push_bind_entry = @import("symbolic_types.zig").push_bind_entry;
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_call_depth = schema_mod.max_call_depth;
const max_schema_steps = schema_mod.max_schema_steps;
const SymError = schema_mod.SymError;
const EnumTable = schema_mod.EnumTable;
const SchemaPool = schema_mod.SchemaPool;

const infer_close = @import("symbolic_infer_close.zig");
const infer_closure = @import("symbolic_infer_closure.zig");
const infer_compound = @import("symbolic_infer_compound.zig");
const infer_expr = @import("symbolic_infer_expr.zig");
const infer_scan = @import("symbolic_infer_scan.zig");

pub const max_schema_rounds: u32 = 64;

pub const InferBindKind = enum(u8) { val, thunk, let_def };

pub const InferBind = struct {
    kind: InferBindKind,
    name: StrId,
    next: u32,
    a: u32 = invalid,
    b: u32 = invalid,
    c: u32 = invalid,
};

pub const SchemaInfer = struct {
    gpa: Allocator,
    env: *ModelEnv,
    enums: *EnumTable,
    schemas: *SchemaPool,
    var_schemas: []u32,
    sym_int_consts: []const StrId = &.{},
    binds: std.ArrayList(InferBind) = .empty,
    changed: bool = false,
    in_invariant: bool = false,
    hint_conflict: bool = false,

    pub fn deinit(self: *SchemaInfer) void {
        assert(self.var_schemas.len == self.env.var_count());
        assert(self.binds.items.len < invalid);
        mem_util.deinit_fields(self, self.gpa);
    }

    /// Binds each of `params` as a thunk of the matching `args` node (scoped in `env`/`bind`)
    /// on top of `head`. Null when a parameter takes arguments itself.
    pub fn push_thunk_binds(
        self: *SchemaInfer,
        params: []const ast.Param,
        args: []const NodeId,
        head: u32,
        env: u32,
        bind: u32,
    ) SymError!?u32 {
        assert(params.len == args.len);
        var bh = head;
        for (params, args) |prm, a| {
            if (prm.arity != 0) return null;
            bh = try self.push_bind(.{
                .kind = .thunk,
                .name = prm.name,
                .next = bh,
                .a = a,
                .b = env,
                .c = bind,
            });
        }
        return bh;
    }

    pub fn push_bind(self: *SchemaInfer, b: InferBind) SymError!u32 {
        return push_bind_entry(InferBind, self.gpa, &self.binds, b);
    }

    pub fn lookup_bind(self: *const SchemaInfer, head: u32, name: StrId) ?InferBind {
        return lookup_bind_entry(InferBind, self.binds.items, head, name);
    }

    pub fn is_sym_int_const(self: *const SchemaInfer, name: StrId) bool {
        assert(name != invalid);
        assert(self.var_schemas.len == self.env.var_count());
        for (self.sym_int_consts) |c| {
            if (c == name) return true;
        }
        return false;
    }

    pub fn run(self: *SchemaInfer) SymError!void {
        assert(self.var_schemas.len == self.env.var_count());
        assert(!self.enums.frozen);
        try self.scan_constants();
        try self.scan_module_assumes();
        var round: u32 = 0;
        while (round < max_schema_rounds) : (round += 1) {
            self.changed = false;
            self.binds.clearRetainingCapacity();
            self.in_invariant = false;
            try self.scan_pred_list(self.env.init_preds.items);
            for (self.env.actions.items) |a| try self.scan_ast(a.node, a.env);
            try self.scan_pred_list(self.env.constraints.items);
            try self.scan_pred_list(self.env.action_constraints.items);
            self.in_invariant = true;
            try self.scan_pred_list(self.env.invariants.items);
            self.in_invariant = false;
            if (self.hint_conflict) return error.Unsupported;
            if (!self.changed) break;
        }
        if (self.changed or self.hint_conflict or !self.all_inferred()) return error.Unsupported;
        try self.verify_all_closure();
        self.enums.freeze();
    }

    fn scan_module_assumes(self: *SchemaInfer) SymError!void {
        assert(self.env.frozen);
        assert(self.env.root_module < self.env.store.modules.items.len);
        const root_env = self.env.scopes.items[self.env.root_scope].root;
        const m = self.env.store.modules.items[self.env.root_module];
        const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &self.env.store.assumes, m.assumes);
        for (assumes) |a| {
            if (!a.is_axiom and a.body != invalid) try self.scan_ast(a.body, root_env);
        }
    }

    fn all_inferred(self: *const SchemaInfer) bool {
        assert(self.var_schemas.len == self.env.var_count());
        assert(self.schemas.nodes.items.len < invalid);
        for (self.var_schemas) |s| {
            if (s == invalid) return false;
        }
        return true;
    }

    fn scan_pred_list(self: *SchemaInfer, preds: []const eval.Pred) SymError!void {
        assert(preds.len < invalid);
        for (preds) |p| try self.scan_ast(p.node, p.env);
        assert(self.var_schemas.len == self.env.var_count());
    }

    fn scan_constants(self: *SchemaInfer) SymError!void {
        assert(self.env.frozen);
        var it = self.env.const_vals.iterator();
        while (it.next()) |entry| {
            if (self.is_sym_int_const(entry.key_ptr.*)) continue;
            const ov = entry.value_ptr.*;
            if (ov.val != none_val) try self.collect_value_enums(ov.val);
        }
        var dit = self.env.def_over.iterator();
        while (dit.next()) |entry| {
            const ov = entry.value_ptr.*;
            if (ov.val != none_val) try self.collect_value_enums(ov.val);
        }
        for (self.env.const_op_entries.items) |ent| {
            if (ent.val != none_val) try self.collect_value_enums(ent.val);
            const args = self.env.const_op_vals.items[ent.args_start..][0..ent.arity];
            for (args) |av| {
                if (av != none_val) try self.collect_value_enums(av);
            }
        }
        assert(self.enums.vals.items.len == self.enums.map.count());
    }

    /// Iterative walk over a `ValueId` tree to intern every string/model constant into `enums`.
    pub fn collect_value_enums(self: *SchemaInfer, root: ValueId) SymError!void {
        assert(root != none_val);
        assert(self.env.frozen);
        var stack: std.ArrayList(ValueId) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, root);
        var steps: u32 = 0;
        while (stack.pop()) |v| : (steps += 1) {
            if (steps >= max_schema_steps) break;
            const e = self.env.pool.get(v);
            switch (e.tag) {
                .str_v, .model_v => _ = try self.enums.intern_val(self.gpa, self.env, v),
                .tuple, .set_enum, .cross => {
                    for (0..e.n) |i| try stack.append(
                        self.gpa,
                        self.env.pool.kid(v, @intCast(i)),
                    );
                },
                .record, .rec_set => {
                    for (0..e.n) |i| {
                        const fld_str = self.env.pool.kid(v, @intCast(i));
                        const sv = self.env.pool.mk_str(fld_str) catch return error.EvalFailed;
                        _ = try self.enums.intern_val(self.gpa, self.env, sv);
                        try stack.append(
                            self.gpa,
                            self.env.pool.kid(v, e.n + @as(u32, @intCast(i))),
                        );
                    }
                },
                .fcn => {
                    for (0..2 * e.n) |i| try stack.append(
                        self.gpa,
                        self.env.pool.kid(v, @intCast(i)),
                    );
                },
                .fcn_set, .cup, .cap, .diff => {
                    try stack.append(self.gpa, e.a);
                    try stack.append(self.gpa, e.b);
                },
                .subset => try stack.append(self.gpa, e.a),
                else => {},
            }
        }
    }

    pub fn record_var_schema(
        self: *SchemaInfer,
        vi: u32,
        sid: u32,
        allow_conflict: bool,
    ) SymError!void {
        assert(vi < self.var_schemas.len);
        assert(sid < self.schemas.nodes.items.len);
        const cur = self.var_schemas[vi];
        if (cur == invalid) {
            self.var_schemas[vi] = sid;
            self.changed = true;
            return;
        }
        if (try self.schemas.eql(self.env, cur, sid)) return;
        const merged = try self.schemas.merge_schemas(self.gpa, self.env, cur, sid);
        if (merged) |ms| {
            if (!try self.schemas.eql(self.env, cur, ms)) {
                self.var_schemas[vi] = ms;
                self.changed = true;
            }
            return;
        }
        if (allow_conflict and !self.in_invariant) self.hint_conflict = true;
    }

    pub fn state_var_of(
        self: *SchemaInfer,
        n: NodeId,
        env_id: u32,
        bind_id: u32,
    ) SymError!?struct { vi: u32, primed: bool } {
        assert(n != invalid);
        assert(env_id < self.env.cells.items.len);
        assert(self.var_schemas.len == self.env.var_count());
        var cur = n;
        var cur_env = env_id;
        var cur_bind = bind_id;
        var primed = false;
        var unwraps: u32 = 0;
        while (unwraps < 16) : (unwraps += 1) {
            const e = self.env.node(cur);
            if (e == .op and e.op.kind == .prime) {
                if (primed) return null;
                primed = true;
                cur = self.env.node_ids(e.op.args)[0];
                continue;
            }
            if (e == .ident and e.ident.module_alias == invalid and cur_bind != invalid) {
                if (self.lookup_bind(cur_bind, e.ident.name)) |lb| {
                    if (lb.kind == .thunk) {
                        cur = lb.a;
                        cur_env = lb.b;
                        cur_bind = lb.c;
                        continue;
                    }
                    return null;
                }
            }
            break;
        }
        const e2 = self.env.node(cur);
        if (e2 != .ident) return null;
        const res = self.env.resolve_ref(
            e2.ident.name,
            e2.ident.module_alias,
            cur_env,
            &.{},
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (res.kind == .sym and res.sym.kind == .variable) {
            const vi = self.env.var_index.get(res.name) orelse return null;
            return .{ .vi = vi, .primed = primed };
        }
        return null;
    }

    pub fn intern_str_id(self: *SchemaInfer, sid: StrId) SymError!void {
        assert(sid != invalid);
        assert(self.var_schemas.len == self.env.var_count());
        const sv = self.env.pool.mk_str(sid) catch return error.EvalFailed;
        _ = try self.enums.intern_val(self.gpa, self.env, sv);
    }

    pub const ScanItem = struct { node: NodeId, env: u32, bind: u32, depth: u16 };

    /// The location being scanned (env, bind, call depth) and the walk's shared work stack.
    pub const ScanAt = struct {
        env: u32,
        bind: u32,
        depth: u16,
        stack: *std.ArrayList(ScanItem),
    };

    pub const ApplyTarget = union(enum) {
        ok: struct { body: NodeId, env: u32, bind: u32 },
        skip,
        unsupported,
    };

    pub const InferTaskKind = enum(u8) { expr, set_elem };

    pub const InferMergeMode = enum(u8) {
        none,
        merge_all,
        cap_either,
        field_get,
        fcn_idx,
        fcn_comb,
        except_base,
        except_upd,
        head_elem,
        set_map_dom,
    };

    pub const InferTask = struct {
        kind: InferTaskKind,
        node: NodeId,
        env: u32,
        bind: u32 = invalid,
        stage: u8 = 0,
        base: u32 = 0,
        dom_start: u32 = 0,
        dom_len: u32 = 0,
        depth: u16 = 0,
        merge_mode: InferMergeMode = .none,
        field: StrId = invalid,
    };

    /// Explicit walk state shared by the schema walks: task stack, result stack, domain keys.
    pub fn TaskWalk(Task: type) type {
        return struct {
            const Self = @This();

            gpa: Allocator,
            stack: [64]Task = undefined,
            sp: usize = 0,
            res: std.ArrayList(u32) = .empty,
            dom_buf: std.ArrayList(ValueId) = .empty,

            pub fn deinit(w: *Self) void {
                assert(w.sp <= w.stack.len);
                assert(w.res.items.len < invalid);
                mem_util.deinit_fields(w, w.gpa);
            }

            pub fn push(w: *Self, t: Task) void {
                assert(w.sp < w.stack.len);
                w.stack[w.sp] = t;
                w.sp += 1;
            }

            /// Records `sid` as the result of the open task.
            pub fn emit(w: *Self, sid: u32) SymError!InferStepRes {
                assert(sid != invalid);
                assert(w.sp > 0);
                try w.res.append(w.gpa, sid);
                return .done;
            }

            /// Closes `top` over the children pushed after the current results.
            pub fn open_stage(w: *const Self, top: *Task) void {
                assert(top.stage == 0);
                assert(w.sp > 0);
                assert(w.sp <= w.stack.len);
                top.stage = 1;
                top.base = @intCast(w.res.items.len);
            }

            pub fn open_phase(w: *const Self, top: *Task, mode: InferMergeMode) void {
                assert(top.stage == 0);
                assert(top.merge_mode == .none);
                w.open_stage(top);
                top.merge_mode = mode;
            }

            /// Pushes a child of `top` sharing its env and depth, with its own `bind`.
            pub fn push_bound(
                w: *Self,
                top: *const Task,
                kind: InferTaskKind,
                node: NodeId,
                bind: u32,
            ) void {
                assert(node != invalid);
                assert(top.depth <= max_call_depth);
                w.push(.{
                    .kind = kind,
                    .node = node,
                    .env = top.env,
                    .bind = bind,
                    .depth = top.depth,
                });
            }

            /// Pushes a child of `top` sharing its env, bind and depth.
            pub fn push_child(w: *Self, top: *const Task, kind: InferTaskKind, node: NodeId) void {
                w.push_bound(top, kind, node, top.bind);
            }

            /// Opens `top` as a `cap` of two sets: tries `arg` first, the other side on failure.
            pub fn open_cap(w: *Self, top: *Task, kind: InferTaskKind, arg: NodeId) InferStepRes {
                assert(arg != invalid);
                assert(top.stage == 0);
                assert(w.sp < w.stack.len);
                w.open_phase(top, .cap_either);
                top.dom_start = @intCast(w.dom_buf.items.len);
                w.push_child(top, kind, arg);
                return .pushed;
            }
        };
    }

    pub const InferWalk = TaskWalk(InferTask);

    pub const InferStepRes = enum(u8) { done, pushed, fail };

    pub const ValWalk = TaskWalk(ValSchemaTask);

    pub const ValSchemaTask = struct {
        is_set: bool,
        val: ValueId,
        stage: u8 = 0,
        base: u32 = 0,
        dom_start: u32 = 0,
        dom_len: u32 = 0,
    };

    pub const ClosureOp = enum(u8) { eval, and_comb, or_comb };

    pub const invalid_parent: u16 = std.math.maxInt(u16);

    pub const ClosureFrame = struct {
        op: ClosureOp = .eval,
        stage: u8 = 0,
        contribute: bool = true,
        has_child: bool = false,
        parent_idx: u16 = invalid_parent,
        node: NodeId,
        env: u32,
        bind: u32 = invalid,
        depth: u16 = 0,
        mask: [2]u64 = .{ 0, 0 },

        /// A frame for `node` under `parent`, sharing this frame's env, bind and depth.
        pub fn child(
            top: *const ClosureFrame,
            parent: u16,
            node: NodeId,
            contribute: bool,
        ) ClosureFrame {
            assert(node != invalid);
            assert(parent < 128);
            return .{
                .parent_idx = parent,
                .node = node,
                .env = top.env,
                .bind = top.bind,
                .depth = top.depth,
                .contribute = contribute,
            };
        }
    };

    pub const ClosureWalk = struct {
        stack: [128]ClosureFrame = undefined,
        sp: usize = 0,

        pub fn push(w: *ClosureWalk, fr: ClosureFrame) SymError!void {
            assert(fr.node != invalid);
            assert(w.sp <= w.stack.len);
            assert(fr.depth <= max_call_depth);
            if (w.sp >= w.stack.len) return error.Unsupported;
            w.stack[w.sp] = fr;
            w.sp += 1;
        }
    };

    pub const scan_ast = infer_scan.scan_ast;
    pub const push_here = infer_scan.push_here;
    pub const push_bound = infer_scan.push_bound;
    pub const scan_push = infer_scan.scan_push;
    pub const scan_one = infer_scan.scan_one;
    pub const scan_one_compound = infer_scan.scan_one_compound;
    pub const scan_let = infer_scan.scan_let;
    pub const scan_case = infer_scan.scan_case;
    pub const bind_ast_bound = infer_scan.bind_ast_bound;
    pub const scan_single_bound = infer_scan.scan_single_bound;
    pub const scan_bound_body = infer_scan.scan_bound_body;
    pub const scan_except = infer_scan.scan_except;
    pub const scan_ident = infer_scan.scan_ident;
    pub const scan_sym = infer_scan.scan_sym;
    pub const scan_inline_def = infer_scan.scan_inline_def;
    pub const scan_op = infer_scan.scan_op;
    pub const unwrap_zero_arg_def = infer_scan.unwrap_zero_arg_def;
    pub const infer_scalar_op_schema = infer_scan.infer_scalar_op_schema;
    pub const eval_const_if_level0_bound = infer_scan.eval_const_if_level0_bound;
    pub const eval_const_int_bound = infer_scan.eval_const_int_bound;
    pub const append_schema_fin_keys = infer_scan.append_schema_fin_keys;
    pub const infer_possible_values_set = infer_scan.infer_possible_values_set;
    pub const resolve_apply_target = infer_scan.resolve_apply_target;

    pub const infer_expr_schema_bound = infer_expr.infer_expr_schema_bound;
    pub const infer_set_elem_schema_bound = infer_expr.infer_set_elem_schema_bound;
    pub const unwind_cap_fail = infer_expr.unwind_cap_fail;
    pub const finish_walk_step = infer_expr.finish_walk_step;
    pub const run_infer_stack = infer_expr.run_infer_stack;
    pub const step_infer_expr_open = infer_expr.step_infer_expr_open;
    pub const open_infer_expr_compound = infer_expr.open_infer_expr_compound;
    pub const push_infer_let_binds = infer_expr.push_infer_let_binds;
    pub const push_pair_merge = infer_expr.push_pair_merge;
    pub const resolve_infer_ident = infer_expr.resolve_infer_ident;
    pub const push_infer_def_call = infer_expr.push_infer_def_call;
    pub const open_infer_apply = infer_expr.open_infer_apply;
    pub const apply_infer_override = infer_expr.apply_infer_override;
    pub const open_infer_builtin = infer_expr.open_infer_builtin;
    pub const infer_const_op_table_schema = infer_expr.infer_const_op_table_schema;
    pub const resolve_infer_const = infer_expr.resolve_infer_const;
    pub const open_infer_case = infer_expr.open_infer_case;
    pub const open_infer_single = infer_expr.open_infer_single;
    pub const open_infer_field_get = infer_expr.open_infer_field_get;
    pub const open_infer_fcn_apply = infer_expr.open_infer_fcn_apply;
    pub const open_infer_except = infer_expr.open_infer_except;
    pub const open_infer_op_compound = infer_expr.open_infer_op_compound;

    pub const open_infer_op_expr = infer_compound.open_infer_op_expr;
    pub const open_infer_record = infer_compound.open_infer_record;
    pub const append_infer_dom = infer_compound.append_infer_dom;
    pub const open_infer_fcn_def = infer_compound.open_infer_fcn_def;
    pub const elem_schema_of_fin_set = infer_compound.elem_schema_of_fin_set;
    pub const is_empty_set_enum = infer_compound.is_empty_set_enum;
    pub const step_infer_set_open = infer_compound.step_infer_set_open;
    pub const open_infer_set_ident = infer_compound.open_infer_set_ident;
    pub const open_infer_set_apply = infer_compound.open_infer_set_apply;
    pub const open_infer_set_map = infer_compound.open_infer_set_map;
    pub const open_infer_set_list = infer_compound.open_infer_set_list;
    pub const open_infer_set_compound = infer_compound.open_infer_set_compound;
    pub const open_infer_set_op = infer_compound.open_infer_set_op;
    pub const continue_infer_set_map = infer_compound.continue_infer_set_map;
    pub const continue_infer_phase = infer_compound.continue_infer_phase;
    pub const step_except_schema = infer_compound.step_except_schema;
    pub const except_leaf_schema = infer_compound.except_leaf_schema;
    pub const fold_except_schema = infer_compound.fold_except_schema;

    pub const rebuild_except_node = infer_close.rebuild_except_node;
    pub const close_infer_merge_all = infer_close.close_infer_merge_all;
    pub const close_infer_fcn_comb = infer_close.close_infer_fcn_comb;
    pub const step_infer_close = infer_close.step_infer_close;
    pub const step_infer_close_ctor = infer_close.step_infer_close_ctor;
    pub const node_uses_sym_const = infer_close.node_uses_sym_const;
    pub const eval_const_if_level0 = infer_close.eval_const_if_level0;
    pub const schema_from_value = infer_close.schema_from_value;
    pub const schema_from_set_value = infer_close.schema_from_set_value;
    pub const run_val_schema_stack = infer_close.run_val_schema_stack;
    pub const push_val_kids = infer_close.push_val_kids;
    pub const open_val_schema = infer_close.open_val_schema;
    pub const open_set_val_cup = infer_close.open_set_val_cup;
    pub const open_set_val_schema = infer_close.open_set_val_schema;
    pub const close_val_schema = infer_close.close_val_schema;

    pub const mask_set = infer_closure.mask_set;
    pub const mask_has = infer_closure.mask_has;
    pub const mask_merge_child = infer_closure.mask_merge_child;
    pub const verify_all_closure = infer_closure.verify_all_closure;
    pub const eval_closure_mask = infer_closure.eval_closure_mask;
    pub const step_closure_open = infer_closure.step_closure_open;
    pub const step_closure_ident = infer_closure.step_closure_ident;
    pub const step_closure_apply = infer_closure.step_closure_apply;
    pub const step_closure_case = infer_closure.step_closure_case;
    pub const step_closure_quant = infer_closure.step_closure_quant;
    pub const step_closure_op = infer_closure.step_closure_op;
    pub const check_closure_atomic = infer_closure.check_closure_atomic;
    pub const check_closure_eq_side = infer_closure.check_closure_eq_side;
    pub const mark_unchanged_mask = infer_closure.mark_unchanged_mask;
};

pub fn infer_var_schemas(
    gpa: Allocator,
    env: *ModelEnv,
    enums: *EnumTable,
    schemas: *SchemaPool,
    sym_int_consts: []const StrId,
) SymError![]u32 {
    assert(env.frozen);
    const var_schemas = try gpa.alloc(u32, env.var_count());
    errdefer gpa.free(var_schemas);
    @memset(var_schemas, invalid);
    var inf: SchemaInfer = .{
        .gpa = gpa,
        .env = env,
        .enums = enums,
        .schemas = schemas,
        .var_schemas = var_schemas,
        .sym_int_consts = sym_int_consts,
    };
    defer inf.deinit();
    try inf.run();
    return var_schemas;
}
