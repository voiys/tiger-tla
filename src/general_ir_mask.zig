//! Static read/write mask analysis: `MaskAnalyzer` state, scope helpers, and worklist types.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_mask_refs = @import("general_ir_mask_refs.zig");
const ir_mask_step = @import("general_ir_mask_step.zig");

// ==================================================================== static mask analyzer

pub const MaskInfo = struct {
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write: u64 = 0,
    closed: bool = true,
    pure_total: bool = true,
    parallel_safe: bool = true,
    has_partial: bool = false,
    has_arith: bool = false,
    /// An evaluator call hit `error.OutOfMemory`; the other fields are only conservative.
    oom: bool = false,
};

const MaskWorkKind = enum(u8) {
    expr,
    action,
    unchanged,
    let_def,
    pop_bound,
    pop_depth,
    pop_enabled,
};

pub const MaskWork = struct {
    kind: MaskWorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    count: u16 = 0,
};

pub const MaskAnalyzer = struct {
    env: *ModelEnv,
    work: [512]MaskWork = undefined,
    wsp: usize = 0,
    bound: [128]StrId = undefined,
    bound_is_thunk: [128]bool = undefined,
    bsp: usize = 0,
    depth: u8 = 0,
    in_enabled: u8 = 0,
    visited_rec: [32]u64 = undefined,
    visited_rec_len: usize = 0,
    info: MaskInfo = .{},

    pub const analyze = ir_mask_step.analyze;
    pub const analyze_with_bound = ir_mask_step.analyze_with_bound;
    pub const analyze_with_bounds = ir_mask_step.analyze_with_bounds;
    pub const analyze_inner = ir_mask_step.analyze_inner;
    pub const run_analyze = ir_mask_step.run_analyze;

    pub fn bound_thunk(self: *const MaskAnalyzer, name: StrId) ?bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_is_thunk[k];
        }
        return null;
    }

    pub fn is_bound(self: *const MaskAnalyzer, name: StrId) bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        return self.bound_thunk(name) != null;
    }

    pub fn resolve_var(
        self: *MaskAnalyzer,
        name: StrId,
        alias: StrId,
        env: u32,
    ) error{OutOfMemory}!?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        var cur_name = name;
        var cur_alias = alias;
        var cur_env = env;
        var hop: u32 = 0;
        while (hop < 16) : (hop += 1) {
            if (cur_alias == invalid and self.is_bound(cur_name)) return null;
            const res = self.env.resolve_ref(cur_name, cur_alias, cur_env, &.{}) catch |err|
                switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return null,
                };
            if (res.kind == .sym and res.sym.kind == .variable) {
                return self.env.var_index.get(res.name);
            }
            if (res.kind == .expr) {
                const e = self.env.node(res.node);
                if (e == .ident) {
                    cur_name = e.ident.name;
                    cur_alias = e.ident.module_alias;
                    cur_env = res.env;
                    continue;
                }
            }
            return null;
        }
        return null;
    }

    pub fn as_primed_var(
        self: *MaskAnalyzer,
        n: NodeId,
        env: u32,
    ) error{OutOfMemory}!?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        return try self.resolve_var(ie.ident.name, ie.ident.module_alias, env);
    }

    pub fn step_except(
        self: *MaskAnalyzer,
        base: NodeId,
        updates_r: ast.RangeSlice,
        env: u32,
        primed: bool,
    ) void {
        assert(base != invalid);
        assert(env < self.env.cells.items.len);
        self.push(.{ .kind = .expr, .node = base, .env = env, .primed = primed });
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        for (ups) |up| {
            self.push(.{ .kind = .expr, .node = up.value, .env = env, .primed = primed });
            const path = AstStore.get_slice(
                ast.ExceptPathElem,
                &self.env.store.except_paths,
                up.path,
            );
            for (path) |pe| {
                if (!pe.is_field) {
                    self.push(.{
                        .kind = .expr,
                        .node = pe.key_node,
                        .env = env,
                        .primed = primed,
                    });
                }
            }
        }
    }

    pub fn push_bound_names(self: *MaskAnalyzer, names: []const StrId, is_thunk: bool) bool {
        assert(self.bsp <= self.bound.len);
        assert(names.len <= std.math.maxInt(u16));
        if (self.bsp + names.len > self.bound.len or self.wsp + 1 >= self.work.len) {
            self.mark_opaque();
            return false;
        }
        for (names) |nm| {
            self.bound[self.bsp] = nm;
            self.bound_is_thunk[self.bsp] = is_thunk;
            self.bsp += 1;
        }
        self.push(.{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    pub fn step_quant(
        self: *MaskAnalyzer,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var names_buf: [32]StrId = undefined;
        var nc: usize = 0;
        for (bs) |b| {
            const nms = self.env.str_ids(b.names);
            if (nc + nms.len > names_buf.len) {
                self.mark_opaque();
                return;
            }
            @memcpy(names_buf[nc .. nc + nms.len], nms);
            nc += nms.len;
        }
        if (self.push_bound_names(names_buf[0..nc], false)) {
            self.push(.{
                .kind = if (is_action) .action else .expr,
                .node = body,
                .env = env,
                .primed = primed,
            });
        }
        for (bs) |b| {
            if (b.set_node != invalid) {
                self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
            }
        }
    }

    pub fn step_single_bound(
        self: *MaskAnalyzer,
        b: ast.Bound,
        body: NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        const nms = self.env.str_ids(b.names);
        if (self.push_bound_names(nms, false)) {
            self.push(.{ .kind = .expr, .node = body, .env = env, .primed = primed });
        }
        if (b.set_node != invalid) {
            self.push(.{ .kind = .expr, .node = b.set_node, .env = env, .primed = primed });
        }
    }
    pub const push = ir_mask_step.push;
    pub const mark_opaque = ir_mask_step.mark_opaque;
    pub const note_oom = ir_mask_step.note_oom;
    pub const step_unchanged = ir_mask_step.step_unchanged;
    pub const step_action = ir_mask_step.step_action;
    pub const push_expr = ir_mask_step.push_expr;
    pub const push_act = ir_mask_step.push_act;
    pub const is_pure_bin_builtin_id = ir_mask_step.is_pure_bin_builtin_id;
    pub const mod_binds_const_or_var = ir_mask_step.mod_binds_const_or_var;
    pub const step_action_op = ir_mask_step.step_action_op;
    pub const try_expand_action_call = ir_mask_step.try_expand_action_call;
    pub const step_expr = ir_mask_step.step_expr;
    pub const step_case = ir_mask_step.step_case;
    pub const step_expr_op = ir_mask_step.step_expr_op;
    pub const is_overflow_arith_op = ir_mask_step.is_overflow_arith_op;
    pub const is_partial_op = ir_mask_step.is_partial_op;
    pub const bind_mask_let_insts = ir_mask_step.bind_mask_let_insts;
    pub const step_let = ir_mask_refs.step_let;
    pub const step_let_def = ir_mask_refs.step_let_def;
    pub const step_ref = ir_mask_refs.step_ref;
    pub const try_step_ho_fold = ir_mask_refs.try_step_ho_fold;
    pub const step_local_ref = ir_mask_refs.step_local_ref;
    pub const step_lambda = ir_mask_refs.step_lambda;
    pub const push_args = ir_mask_refs.push_args;
    pub const step_local_let = ir_mask_refs.step_local_let;
    pub const note_builtin_override = ir_mask_refs.note_builtin_override;
    pub const step_sym = ir_mask_refs.step_sym;
    pub const note_rec_def_visit = ir_mask_refs.note_rec_def_visit;
    pub const step_def_sym = ir_mask_refs.step_def_sym;
    pub const push_def_body = ir_mask_refs.push_def_body;
    pub const record_read = ir_mask_refs.record_read;
    pub const record_write = ir_mask_refs.record_write;
};
