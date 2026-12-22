//! Schema/enum inference over immutable CoreIR (`SchemaInfer`) and its entry point.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const schema_mod = @import("symbolic_schema.zig");
const stdlib = @import("stdlib.zig");
const typecheck = @import("typecheck.zig");
const value = @import("value.zig");

const lookup_bind_entry = @import("symbolic_types.zig").lookup_bind_entry;
const push_bind_entry = @import("symbolic_types.zig").push_bind_entry;
const push_param_thunk_binds = @import("symbolic_types.zig").push_param_thunk_binds;
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreModel = core_ir.CoreModel;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_call_depth = schema_mod.max_call_depth;
const max_schema_steps = schema_mod.max_schema_steps;
const SymError = schema_mod.SymError;
const EnumTable = schema_mod.EnumTable;
const SchemaPool = schema_mod.SchemaPool;
const CoreGroups = schema_mod.CoreGroups;

const infer_close = @import("symbolic_infer_close.zig");
const infer_closure = @import("symbolic_infer_closure.zig");
const infer_compound = @import("symbolic_infer_compound.zig");
const infer_expr = @import("symbolic_infer_expr.zig");
const infer_scan = @import("symbolic_infer_scan.zig");

pub const max_schema_rounds: u32 = 64;

pub const InferBindKind = enum(u8) { val, thunk };

pub const InferBind = struct {
    kind: InferBindKind,
    sym: SymId,
    next: u32,
    a: u32 = invalid,
    b: u32 = invalid,
};

pub const SchemaInfer = struct {
    gpa: Allocator,
    model: *const CoreModel,
    groups: *const CoreGroups,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    const_cache: []ValueId,
    enums: *EnumTable,
    schemas: *SchemaPool,
    var_schemas: []u32,
    sym_int_consts: []const StrId = &.{},
    type_hints: ?*const typecheck.TypedHints = null,
    binds: std.ArrayList(InferBind) = .empty,
    changed: bool = false,
    in_invariant: bool = false,
    hint_conflict: bool = false,

    pub fn deinit(self: *SchemaInfer) void {
        assert(self.var_schemas.len == self.model.var_count);
        assert(self.binds.items.len < invalid);
        self.binds.deinit(self.gpa);
    }

    pub fn resolve_const(self: *SchemaInfer, ci: u32) SymError!ValueId {
        return schema_mod.resolve_const_cached(
            self.gpa,
            &self.model.ir,
            self.pool,
            self.const_cache,
            ci,
        );
    }

    pub fn push_thunk_binds(
        self: *SchemaInfer,
        params: []const SymId,
        args: []const ExprId,
        head: u32,
        caller_bind: u32,
    ) SymError!?u32 {
        return push_param_thunk_binds(
            InferBind,
            self.gpa,
            &self.model.ir,
            &self.binds,
            params,
            args,
            head,
            caller_bind,
        );
    }

    pub fn push_bind(self: *SchemaInfer, b: InferBind) SymError!u32 {
        return push_bind_entry(InferBind, self.gpa, &self.binds, b);
    }

    pub fn lookup_bind(self: *const SchemaInfer, head: u32, sym: SymId) ?InferBind {
        return lookup_bind_entry(InferBind, self.binds.items, head, sym);
    }

    pub fn is_sym_int_const(self: *const SchemaInfer, name: StrId) bool {
        assert(name != invalid);
        assert(self.var_schemas.len == self.model.var_count);
        for (self.sym_int_consts) |c| {
            if (c == name) return true;
        }
        return false;
    }

    pub fn is_sym_int_const_sym(self: *const SchemaInfer, sym: SymId) bool {
        const si = self.model.ir.syms[sym];
        return si.kind == .param_val and self.is_sym_int_const(si.name);
    }

    pub fn run(self: *SchemaInfer) SymError!void {
        assert(self.var_schemas.len == self.model.var_count);
        assert(!self.enums.frozen);
        try self.scan_constants();
        try self.scan_group_list(self.groups.assumes);
        var round: u32 = 0;
        while (round < max_schema_rounds) : (round += 1) {
            self.changed = false;
            self.binds.clearRetainingCapacity();
            self.in_invariant = false;
            try self.scan_group_list(self.groups.init);
            try self.scan_group_list(self.groups.actions);
            try self.scan_group_list(self.groups.constraints);
            try self.scan_group_list(self.groups.action_constraints);
            self.in_invariant = true;
            try self.scan_group_list(self.groups.invariants);
            self.in_invariant = false;
            if (self.hint_conflict) return error.Unsupported;
            if (!self.changed) break;
        }
        if (self.changed or self.hint_conflict or !self.all_inferred()) return error.Unsupported;
        try self.validate_type_hints();
        try self.verify_all_closure();
        self.enums.freeze();
    }

    fn hint_schema_id(
        self: *SchemaInfer,
        hints: *const typecheck.TypedHints,
        tid: typecheck.TypeId,
    ) SymError!?u32 {
        assert(tid != typecheck.none_type);
        assert(!self.enums.frozen);
        switch (hints.node_at(tid)) {
            .bool_t => return try self.schemas.add_prim(self.gpa, .bool_t),
            .record => |rec| {
                if (rec.row_tail != typecheck.none_type) return null;
                const fields = hints.ts.get_fields(rec.fields);
                if (fields.len == 0 or fields.len > schema_mod.max_fcn_dom) return null;
                var sfields: [schema_mod.max_fcn_dom]schema_mod.SchemaField = undefined;
                for (fields, 0..) |f, fi| {
                    const pk: schema_mod.SchemaKind = switch (hints.node_at(f.ty)) {
                        .bool_t => .bool_t,
                        .int => .int,
                        .str => .enum_t,
                        else => return null,
                    };
                    sfields[fi] = .{
                        .name = f.name,
                        .schema = try self.schemas.add_prim(self.gpa, pk),
                    };
                }
                return try self.schemas.add_record(self.gpa, sfields[0..fields.len]);
            },
            else => return null,
        }
    }

    fn validate_type_hints(self: *SchemaInfer) SymError!void {
        assert(self.var_schemas.len == self.model.var_count);
        assert(!self.enums.frozen);
        const hints = self.type_hints orelse return;
        for (self.model.var_names, 0..) |vname, vi| {
            const tid = hints.var_type_of(vname) orelse continue;
            const hsid = (try self.hint_schema_id(hints, tid)) orelse continue;
            const cur = self.var_schemas[vi];
            assert(cur != invalid);
            if (try self.schemas.eql(self.pool, cur, hsid)) continue;
            const merged = (try self.schemas.merge_schemas(self.gpa, self.pool, cur, hsid)) orelse
                return error.Unsupported;
            self.var_schemas[vi] = merged;
        }
    }

    fn all_inferred(self: *const SchemaInfer) bool {
        assert(self.var_schemas.len == self.model.var_count);
        assert(self.schemas.nodes.items.len < invalid);
        for (self.var_schemas) |s| {
            if (s == invalid) return false;
        }
        return true;
    }

    fn scan_group_list(self: *SchemaInfer, groups: []const core_ir.PinsGroup) SymError!void {
        assert(groups.len < invalid);
        for (groups) |g| try self.scan_ast(g.root);
        assert(self.var_schemas.len == self.model.var_count);
    }

    fn scan_constants(self: *SchemaInfer) SymError!void {
        assert(self.pool.consistent());
        const n: u32 = @intCast(self.model.ir.consts.len);
        for (0..n) |ci| {
            const cv = try self.resolve_const(@intCast(ci));
            try self.collect_value_enums(cv);
        }
        assert(self.enums.vals.items.len == self.enums.map.count());
    }

    pub fn collect_value_enums(self: *SchemaInfer, root: ValueId) SymError!void {
        assert(root != none_val);
        assert(self.pool.consistent());
        var stack: std.ArrayList(ValueId) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, root);
        var steps: u32 = 0;
        while (stack.pop()) |v| : (steps += 1) {
            if (steps >= max_schema_steps) break;
            const e = self.pool.get(v);
            switch (e.tag) {
                .str_v, .model_v => _ = try self.enums.intern_val(self.gpa, self.pool, v),
                .tuple, .set_enum, .cross => {
                    for (0..e.n) |i| try stack.append(self.gpa, self.pool.kid(v, @intCast(i)));
                },
                .record, .rec_set => {
                    for (0..e.n) |i| {
                        const fld_str = self.pool.kid(v, @intCast(i));
                        const sv = self.pool.mk_str(fld_str) catch return error.EvalFailed;
                        _ = try self.enums.intern_val(self.gpa, self.pool, sv);
                        try stack.append(
                            self.gpa,
                            self.pool.kid(v, e.n + @as(u32, @intCast(i))),
                        );
                    }
                },
                .fcn => {
                    for (0..2 * e.n) |i| try stack.append(self.gpa, self.pool.kid(v, @intCast(i)));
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
        if (try self.schemas.eql(self.pool, cur, sid)) return;
        const merged = try self.schemas.merge_schemas(self.gpa, self.pool, cur, sid);
        if (merged) |ms| {
            if (!try self.schemas.eql(self.pool, cur, ms)) {
                self.var_schemas[vi] = ms;
                self.changed = true;
            }
            return;
        }
        if (allow_conflict and !self.in_invariant) self.hint_conflict = true;
    }

    pub fn state_var_of(
        self: *SchemaInfer,
        n: ExprId,
        bind_id: u32,
    ) SymError!?struct { vi: u32, primed: bool } {
        const ir = &self.model.ir;
        assert(n < ir.tags.len);
        assert(self.var_schemas.len == self.model.var_count);
        var cur = n;
        var cur_bind = bind_id;
        var unwraps: u32 = 0;
        while (unwraps < 16) : (unwraps += 1) {
            if (ir.tags[cur] == .state_var) {
                return .{ .vi = ir.a[cur], .primed = ir.b[cur] == 1 };
            }
            if (ir.tags[cur] == .local_ref and cur_bind != invalid) {
                const sym = ir.a[cur];
                if (ir.syms[sym].nxt_phase_lost) return error.Unsupported;
                if (self.lookup_bind(cur_bind, sym)) |lb| {
                    if (lb.kind == .thunk) {
                        cur = lb.a;
                        cur_bind = lb.b;
                        continue;
                    }
                }
            }
            break;
        }
        return null;
    }

    pub fn intern_str_id(self: *SchemaInfer, sid: StrId) SymError!void {
        assert(sid != invalid);
        assert(self.var_schemas.len == self.model.var_count);
        const sv = self.pool.mk_str(sid) catch return error.EvalFailed;
        _ = try self.enums.intern_val(self.gpa, self.pool, sv);
    }

    pub const ScanItem = struct { node: ExprId, bind: u32, depth: u16 };

    pub const ScanAt = struct {
        bind: u32,
        depth: u16,
        stack: *std.ArrayList(ScanItem),
    };

    pub const ApplyTarget = union(enum) {
        ok: struct { body: ExprId, bind: u32 },
        skip,
        unsupported,
    };

    pub const InferTaskKind = enum(u8) { expr, set_elem };

    pub const InferMergeMode = enum(u8) {
        none,
        merge_all,
        cap_either,
        field_get,
        tuple_proj,
        fcn_idx,
        fcn_comb,
        except_base,
        except_upd,
        head_elem,
        set_map_dom,
    };

    pub const InferTask = struct {
        kind: InferTaskKind,
        node: ExprId,
        bind: u32 = invalid,
        stage: u8 = 0,
        base: u32 = 0,
        dom_start: u32 = 0,
        dom_len: u32 = 0,
        depth: u16 = 0,
        merge_mode: InferMergeMode = .none,
        field: StrId = invalid,
    };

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

            pub fn emit(w: *Self, sid: u32) SymError!InferStepRes {
                assert(sid != invalid);
                assert(w.sp > 0);
                try w.res.append(w.gpa, sid);
                return .done;
            }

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

            pub fn push_bound(
                w: *Self,
                top: *const Task,
                kind: InferTaskKind,
                node: ExprId,
                bind: u32,
            ) void {
                assert(node != invalid);
                assert(top.depth <= max_call_depth);
                w.push(.{
                    .kind = kind,
                    .node = node,
                    .bind = bind,
                    .depth = top.depth,
                });
            }

            pub fn push_child(w: *Self, top: *const Task, kind: InferTaskKind, node: ExprId) void {
                w.push_bound(top, kind, node, top.bind);
            }

            pub fn open_cap(w: *Self, top: *Task, kind: InferTaskKind, arg: ExprId) InferStepRes {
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
        node: ExprId,
        bind: u32 = invalid,
        depth: u16 = 0,
        mask: [2]u64 = .{ 0, 0 },

        pub fn child(
            top: *const ClosureFrame,
            parent: u16,
            node: ExprId,
            contribute: bool,
        ) ClosureFrame {
            assert(node != invalid);
            assert(parent < 128);
            return .{
                .parent_idx = parent,
                .node = node,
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
    pub const scan_op = infer_scan.scan_op;
    pub const infer_scalar_op_schema = infer_scan.infer_scalar_op_schema;
    pub const eval_const_if_level0 = infer_scan.eval_const_if_level0;
    pub const eval_const_int = infer_scan.eval_const_int;
    pub const append_schema_fin_keys = infer_scan.append_schema_fin_keys;
    pub const infer_possible_values_set = infer_scan.infer_possible_values_set;
    pub const resolve_apply_target = infer_scan.resolve_apply_target;
    pub const bind_sym_bound = infer_scan.bind_sym_bound;

    pub const infer_expr_schema_bound = infer_expr.infer_expr_schema_bound;
    pub const infer_set_elem_schema_bound = infer_expr.infer_set_elem_schema_bound;
    pub const unwind_cap_fail = infer_expr.unwind_cap_fail;
    pub const finish_walk_step = infer_expr.finish_walk_step;
    pub const run_infer_stack = infer_expr.run_infer_stack;
    pub const step_infer_expr_open = infer_expr.step_infer_expr_open;
    pub const open_infer_expr_compound = infer_expr.open_infer_expr_compound;
    pub const push_pair_merge = infer_expr.push_pair_merge;
    pub const resolve_infer_local = infer_expr.resolve_infer_local;
    pub const open_infer_apply = infer_expr.open_infer_apply;
    pub const open_infer_builtin = infer_expr.open_infer_builtin;
    pub const resolve_infer_const = infer_expr.resolve_infer_const;
    pub const open_infer_single = infer_expr.open_infer_single;
    pub const open_infer_op_compound = infer_expr.open_infer_op_compound;

    pub const open_infer_op_expr = infer_compound.open_infer_op_expr;
    pub const open_infer_record = infer_compound.open_infer_record;
    pub const append_infer_dom = infer_compound.append_infer_dom;
    pub const open_infer_fcn_def = infer_compound.open_infer_fcn_def;
    pub const elem_schema_of_fin_set = infer_compound.elem_schema_of_fin_set;
    pub const is_empty_set_enum = infer_compound.is_empty_set_enum;
    pub const step_infer_set_open = infer_compound.step_infer_set_open;
    pub const open_infer_set_local = infer_compound.open_infer_set_local;
    pub const open_infer_set_builtin = infer_compound.open_infer_set_builtin;
    pub const open_infer_set_apply = infer_compound.open_infer_set_apply;
    pub const open_infer_set_map = infer_compound.open_infer_set_map;
    pub const open_infer_set_list = infer_compound.open_infer_set_list;
    pub const open_infer_set_compound = infer_compound.open_infer_set_compound;
    pub const open_infer_set_op = infer_compound.open_infer_set_op;
    pub const continue_infer_set_map = infer_compound.continue_infer_set_map;
    pub const continue_infer_phase = infer_compound.continue_infer_phase;
    pub const step_except_schema = infer_compound.step_except_schema;

    pub const rebuild_except_node = infer_close.rebuild_except_node;
    pub const close_infer_merge_all = infer_close.close_infer_merge_all;
    pub const close_infer_fcn_comb = infer_close.close_infer_fcn_comb;
    pub const step_infer_close = infer_close.step_infer_close;
    pub const step_infer_close_ctor = infer_close.step_infer_close_ctor;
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
    pub const step_closure_local = infer_closure.step_closure_local;
    pub const step_closure_apply = infer_closure.step_closure_apply;
    pub const step_closure_op = infer_closure.step_closure_op;
    pub const check_closure_atomic = infer_closure.check_closure_atomic;
    pub const check_closure_eq_side = infer_closure.check_closure_eq_side;
};

pub fn infer_var_schemas(
    gpa: Allocator,
    model: *const CoreModel,
    groups: *const CoreGroups,
    pool: *ValuePool,
    std_ctx: *stdlib.Ctx,
    enums: *EnumTable,
    schemas: *SchemaPool,
    sym_int_consts: []const StrId,
    type_hints: ?*const typecheck.TypedHints,
) SymError![]u32 {
    assert(pool.consistent());
    const var_schemas = try gpa.alloc(u32, model.var_count);
    errdefer gpa.free(var_schemas);
    @memset(var_schemas, invalid);
    const const_cache = try gpa.alloc(ValueId, model.ir.consts.len);
    defer gpa.free(const_cache);
    @memset(const_cache, none_val);
    var inf: SchemaInfer = .{
        .gpa = gpa,
        .model = model,
        .groups = groups,
        .pool = pool,
        .std_ctx = std_ctx,
        .const_cache = const_cache,
        .enums = enums,
        .schemas = schemas,
        .var_schemas = var_schemas,
        .sym_int_consts = sym_int_consts,
        .type_hints = type_hints,
    };
    defer inf.deinit();
    try inf.run();
    return var_schemas;
}
