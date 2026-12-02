//! Immutable resolved slot-bytecode IR, static read/write mask analyzer, action guard index,
//! and stack-allocated VM for General-Tier Mode A (100% TLC-exact) execution.
//!
//! Built once iteratively at `eval.ModelEnv.freeze()` and shared read-only thereafter. Any AST
//! construct outside the certified pure fast path (`CHOOSE`, `ENABLED`, higher-order ops,
//! recursive defs, lazy functions, shadowed ops, impure ops) falls back cleanly to
//! `eval.ModelEnv` with zero double side effects.
//!
//! Zero runtime recursion: both compilation and static analysis use explicit bounded worklists.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const eval = @import("eval.zig");

const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const ModelEnv = eval.ModelEnv;
const invalid = intern.invalid_id;
const none = value.none;

pub const invalid_pc: u32 = std.math.maxInt(u32);
pub const invalid_u16: u16 = std.math.maxInt(u16);

const max_code_per_unit: usize = 4096;
const max_compile_tasks: usize = 256;
const max_inline_depth: u8 = 8;
const max_vm_stack: usize = 256;
const max_vm_locals: usize = 64;
const max_vm_loops: usize = 16;
const max_vm_steps: u64 = 10_000_000;
const max_mask_vars: u32 = 64;

pub const Op = enum(u8) {
    load_const,
    load_cur_var,
    load_nxt_var,
    load_local,
    store_local,
    pop,
    dup,
    eq,
    ne,
    eqv,
    lt,
    le,
    gt,
    ge,
    add,
    sub,
    mul,
    div_floor,
    mod_op,
    pow_op,
    neg,
    dot_dot,
    not_op,
    to_bool,
    jmp,
    jmp_false,
    jmp_true,
    jmp_false_keep,
    jmp_true_keep,
    imp_check,
    in_set,
    not_in_set,
    subseteq,
    set_cup,
    set_cap,
    set_diff,
    powerset,
    big_union,
    domain,
    seq_cat,
    fcn_single,
    fcn_combine,
    call_builtin,
    fcn_apply,
    field_access,
    except_begin,
    except_end,
    mk_tuple,
    mk_record,
    mk_set,
    quant_init,
    quant_next,
    guard_check,
    assign_nxt,
    unchanged_var,
    emit_action,
    fallback_ast,
    ret_val,
    ret_bool,
};

pub const Inst = packed struct(u64) {
    op: Op,
    flags: u8 = 0,
    a: u16 = 0,
    b: u16 = 0,
    c: u16 = 0,
};

comptime {
    assert(@sizeOf(Inst) == 8);
    assert(@typeInfo(Op).@"enum".fields.len <= 255);
}

pub const CompiledPred = struct {
    entry: u32 = invalid_pc,
    source_node: NodeId = invalid,
    read_cur_mask: u64 = 0,
    read_nxt_mask: u64 = 0,
    masks_closed: bool = false,
    is_pure_total: bool = false,
};

pub const CompiledAction = struct {
    action_id: u32 = 0,
    guard_entry: u32 = invalid_pc,
    fast_body_entry: u32 = invalid_pc,
    read_cur_mask: u64 = 0,
    read_nxt_mask: u64 = 0,
    write_mask: u64 = 0,
    masks_closed: bool = false,
    is_pure_total: bool = false,
    /// Optional exact dispatch filter: `cur[index_var] = index_val` (if `index_key == none`) or
    /// `cur[index_var][index_key] = index_val`.
    index_var: u16 = invalid_u16,
    index_key: ValueId = none,
    index_val: ValueId = none,
};

pub const CompiledModel = struct {
    code: []const Inst = &.{},
    spans: []const NodeId = &.{},
    consts: []const ValueId = &.{},
    field_names: []const StrId = &.{},
    invariants: []const CompiledPred = &.{},
    constraints: []const CompiledPred = &.{},
    action_constraints: []const CompiledPred = &.{},
    implied_actions: []const CompiledPred = &.{},
    view: ?CompiledPred = null,
    actions: []const CompiledAction = &.{},
    var_read_inv_mask: [64]u64 = .{0} ** 64,
    inv_always_check_mask: u64 = 0,
    parallel_safe: bool = false,

    pub const empty: CompiledModel = .{};

    pub fn deinit(self: *CompiledModel, gpa: std.mem.Allocator) void {
        assert(self.code.len == self.spans.len);
        assert(self.var_read_inv_mask.len == 64);
        if (self.code.len > 0) gpa.free(self.code);
        if (self.spans.len > 0) gpa.free(self.spans);
        if (self.consts.len > 0) gpa.free(self.consts);
        if (self.field_names.len > 0) gpa.free(self.field_names);
        if (self.invariants.len > 0) gpa.free(self.invariants);
        if (self.constraints.len > 0) gpa.free(self.constraints);
        if (self.action_constraints.len > 0) gpa.free(self.action_constraints);
        if (self.implied_actions.len > 0) gpa.free(self.implied_actions);
        if (self.actions.len > 0) gpa.free(self.actions);
        self.* = .empty;
    }

    pub fn build(gpa: std.mem.Allocator, env: *ModelEnv) error{OutOfMemory}!CompiledModel {
        assert(env.frozen);
        assert(env.pool.consistent());
        var c = Compiler.init(gpa, env);
        defer c.deinit();
        return c.compile_model();
    }
};

// ==================================================================== purity helpers

fn is_vm_pure_builtin(info: stdlib.Info) bool {
    assert(info.arity <= 5);
    assert(@intFromEnum(info.id) < std.enums.values(stdlib.Fn).len);
    if (info.kind != .pure or info.ops != 0) return false;
    return switch (info.id) {
        .tlc_get_and_set,
        .tlc_cache,
        .tlc_eval_definition,
        .pick_successor,
        .counter_example,
        .to_trace,
        .tlc_trace,
        .assert_error,
        .io_env,
        .tlc_defer,
        .tlc_model_value,
        => false,
        else => true,
    };
}

fn is_parallel_unsafe_builtin(info: stdlib.Info) bool {
    assert(info.arity <= 5);
    assert(@intFromEnum(info.id) < std.enums.values(stdlib.Fn).len);
    if (info.kind == .impure) return true;
    return switch (info.id) {
        .tlc_get_and_set,
        .tlc_cache,
        .tlc_eval_definition,
        .pick_successor,
        .counter_example,
        .to_trace,
        .tlc_trace,
        .io_env,
        => true,
        else => false,
    };
}

// ==================================================================== static mask analyzer

const MaskInfo = struct {
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write: u64 = 0,
    closed: bool = true,
    pure_total: bool = true,
    parallel_safe: bool = true,
};

const MaskWorkKind = enum(u8) { expr, action, unchanged, pop_bound, pop_depth };

const MaskWork = struct {
    kind: MaskWorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    count: u16 = 0,
};

const MaskAnalyzer = struct {
    env: *ModelEnv,
    work: [256]MaskWork = undefined,
    wsp: usize = 0,
    bound: [64]StrId = undefined,
    bound_is_thunk: [64]bool = undefined,
    bsp: usize = 0,
    depth: u8 = 0,
    info: MaskInfo = .{},

    fn analyze(
        env: *ModelEnv,
        root: NodeId,
        root_env: u32,
        is_action: bool,
    ) MaskInfo {
        assert(root != invalid);
        assert(root_env < env.cells.items.len);
        var a: MaskAnalyzer = .{ .env = env };
        if (env.any_shadowed_ops != 0 or env.var_count() > max_mask_vars) {
            a.info.closed = false;
            a.info.pure_total = false;
        }
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.err_msg.shrinkRetainingCapacity(err_len);
        a.push(.{
            .kind = if (is_action) .action else .expr,
            .node = root,
            .env = root_env,
            .primed = false,
        });
        var steps: u32 = 0;
        while (a.wsp > 0 and steps < 2048) : (steps += 1) {
            a.wsp -= 1;
            const w = a.work[a.wsp];
            switch (w.kind) {
                .pop_bound => a.bsp -= w.count,
                .pop_depth => a.depth -= 1,
                .unchanged => a.step_unchanged(w.node, w.env),
                .action => a.step_action(w.node, w.env),
                .expr => a.step_expr(w.node, w.env, w.primed),
            }
        }
        if (a.wsp > 0) a.mark_opaque();
        return a.info;
    }

    fn mark_opaque(self: *MaskAnalyzer) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        self.info.closed = false;
        self.info.pure_total = false;
    }

    fn push(self: *MaskAnalyzer, w: MaskWork) void {
        assert(self.wsp <= self.work.len);
        assert(self.bsp <= self.bound.len);
        if (self.wsp >= self.work.len) {
            self.mark_opaque();
            return;
        }
        self.work[self.wsp] = w;
        self.wsp += 1;
    }

    fn bound_thunk(self: *const MaskAnalyzer, name: StrId) ?bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return self.bound_is_thunk[k];
        }
        return null;
    }

    fn is_bound(self: *const MaskAnalyzer, name: StrId) bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        return self.bound_thunk(name) != null;
    }

    fn push_bound_names(self: *MaskAnalyzer, names: []const StrId, is_thunk: bool) bool {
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

    fn step_unchanged(self: *MaskAnalyzer, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e == .op and e.op.kind == .tuple) {
            for (self.env.node_ids(e.op.args)) |arg| {
                self.push(.{ .kind = .unchanged, .node = arg, .env = env });
            }
            return;
        }
        if (e == .ident) {
            if (self.resolve_var(e.ident.name, e.ident.module_alias, env)) |vi| {
                self.record_read(vi, false);
                return;
            }
        }
        if ((e == .ident or e == .apply) and self.depth < max_inline_depth and self.bsp == 0) {
            const exp = self.env.expand_goal(n, env) catch {
                self.mark_opaque();
                return;
            };
            if (exp) |ex| {
                if (ex.def != invalid and
                    (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
                {
                    if (self.env.def_impure.items[ex.def]) self.info.parallel_safe = false;
                    self.mark_opaque();
                    return;
                }
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .unchanged, .node = ex.node, .env = ex.env });
                return;
            }
        }
        self.mark_opaque();
        self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
    }

    fn step_action(self: *MaskAnalyzer, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .op => |o| self.step_action_op(n, o.kind, self.env.node_ids(o.args), env),
            .if_expr => |i| {
                self.push(.{ .kind = .action, .node = i.else_br, .env = env });
                self.push(.{ .kind = .action, .node = i.then_br, .env = env });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = false });
            },
            .case_expr => |c| {
                if (c.other != invalid) {
                    self.push(.{ .kind = .action, .node = c.other, .env = env });
                }
                const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
                for (arms) |arm| {
                    self.push(.{ .kind = .action, .node = arm.body, .env = env });
                    self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = false });
                }
            },
            .label => |lb| self.push(.{ .kind = .action, .node = lb.body, .env = env }),
            .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, true, false),
            .quant => |q| self.step_quant(q.bounds, q.body, env, true, false),
            .ident, .apply => {
                if (self.try_expand_action_call(n, env)) return;
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
            else => {
                self.mark_opaque();
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
        }
    }

    fn step_action_op(
        self: *MaskAnalyzer,
        n: NodeId,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
    ) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (kind) {
            .and_op, .conj_list, .or_op, .disj_list => {
                for (args) |arg| self.push(.{ .kind = .action, .node = arg, .env = env });
            },
            .imp => {
                self.push(.{ .kind = .action, .node = args[1], .env = env });
                self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            },
            .unchanged => self.push(.{ .kind = .unchanged, .node = args[0], .env = env }),
            .box_act, .angle_act => {
                self.push(.{ .kind = .unchanged, .node = args[1], .env = env });
                self.push(.{ .kind = .action, .node = args[0], .env = env });
            },
            .eq, .in_set, .subseteq => {
                if (self.as_primed_var(args[0], env)) |vi| {
                    self.record_write(vi);
                    self.push(.{ .kind = .expr, .node = args[1], .env = env, .primed = false });
                    return;
                }
                self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false });
            },
            else => self.push(.{ .kind = .expr, .node = n, .env = env, .primed = false }),
        }
    }

    fn try_expand_action_call(self: *MaskAnalyzer, n: NodeId, env: u32) bool {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        if (self.depth >= max_inline_depth) {
            self.mark_opaque();
            return true;
        }
        const name, const alias, const args_r = switch (self.env.node(n)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return false,
        };
        if (alias == invalid and self.is_bound(name)) return false;
        const args = self.env.node_ids(args_r);
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            self.mark_opaque();
            return true;
        };
        if (res.kind == .builtin) {
            const info = stdlib.table[res.builtin].info;
            if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
            return false;
        }
        if (res.kind == .sym and res.sym.kind == .def) {
            const d = res.sym.id;
            if (self.env.def_of(d).is_recursive or self.env.def_impure.items[d]) {
                self.mark_opaque();
                if (self.env.def_impure.items[d]) self.info.parallel_safe = false;
                return true;
            }
        }
        const exp = self.env.expand_goal(n, env) catch {
            self.mark_opaque();
            return true;
        };
        if (exp) |ex| {
            if (ex.def != invalid and
                (self.env.def_of(ex.def).is_recursive or self.env.def_impure.items[ex.def]))
            {
                if (self.env.def_impure.items[ex.def]) self.info.parallel_safe = false;
                self.mark_opaque();
                return true;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .action, .node = ex.node, .env = ex.env });
            return true;
        }
        return false;
    }

    fn step_expr(self: *MaskAnalyzer, n: NodeId, env: u32, primed: bool) void {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        switch (self.env.node(n)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |i| self.step_ref(i.name, i.module_alias, &.{}, env, primed),
            .apply => |a| self.step_ref(
                a.op_name,
                a.module_alias,
                self.env.node_ids(a.args),
                env,
                primed,
            ),
            .op => |o| self.step_expr_op(o.kind, self.env.node_ids(o.args), env, primed),
            .fcn_apply => |fa| {
                self.push(.{ .kind = .expr, .node = fa.fcn, .env = env, .primed = primed });
                for (self.env.node_ids(fa.args)) |a| {
                    self.push(.{ .kind = .expr, .node = a, .env = env, .primed = primed });
                }
            },
            .field_access => |fa| self.push(
                .{ .kind = .expr, .node = fa.rec, .env = env, .primed = primed },
            ),
            .if_expr => |i| {
                self.push(.{ .kind = .expr, .node = i.else_br, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = i.then_br, .env = env, .primed = primed });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env, .primed = primed });
            },
            .case_expr => |c| {
                if (c.other != invalid) {
                    self.push(.{ .kind = .expr, .node = c.other, .env = env, .primed = primed });
                }
                const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, c.arms);
                for (arms) |arm| {
                    self.push(.{ .kind = .expr, .node = arm.body, .env = env, .primed = primed });
                    self.push(.{ .kind = .expr, .node = arm.guard, .env = env, .primed = primed });
                }
            },
            .let_in => |l| self.step_let(l.defs, l.insts, l.body, env, false, primed),
            .quant => |q| self.step_quant(q.bounds, q.body, env, false, primed),
            .choose => |c| self.step_single_bound(c.bound, c.body, env, primed),
            .set_filter => |sf| self.step_single_bound(sf.bound, sf.pred, env, primed),
            .set_map => |sm| self.step_quant(sm.bounds, sm.elem, env, false, primed),
            .fcn_def => |fd| {
                if (fd.rec_name != invalid) self.mark_opaque();
                self.step_quant(fd.bounds, fd.body, env, false, primed);
            },
            .record, .record_set => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                for (fds) |fd| {
                    self.push(.{ .kind = .expr, .node = fd.node, .env = env, .primed = primed });
                }
            },
            .except => |ex| self.step_except(ex.base, ex.updates, env, primed),
            .label => |lb| self.push(
                .{ .kind = .expr, .node = lb.body, .env = env, .primed = primed },
            ),
            .apply_expr, .lambda, .subexpr, .temporal_quant => {
                self.mark_opaque();
                self.info.parallel_safe = false;
            },
        }
    }

    fn step_expr_op(
        self: *MaskAnalyzer,
        kind: ast.OpKind,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(env < self.env.cells.items.len);
        assert(args.len <= std.math.maxInt(u32));
        if (kind == .prime) {
            if (primed) self.mark_opaque();
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
            return;
        }
        if (kind == .enabled) {
            self.mark_opaque();
            return;
        }
        if (kind == .unchanged) {
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = false });
            self.push(.{ .kind = .expr, .node = args[0], .env = env, .primed = true });
            return;
        }
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
    }

    fn step_except(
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
                    self.push(
                        .{ .kind = .expr, .node = pe.key_node, .env = env, .primed = primed },
                    );
                }
            }
        }
    }

    fn step_let(
        self: *MaskAnalyzer,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        env: u32,
        is_action: bool,
        primed: bool,
    ) void {
        assert(body != invalid);
        assert(env < self.env.cells.items.len);
        if (insts_r.len > 0) {
            self.mark_opaque();
            self.info.parallel_safe = false;
            return;
        }
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        var names_buf: [32]StrId = undefined;
        if (dids.len > names_buf.len) {
            self.mark_opaque();
            return;
        }
        for (dids, 0..) |did, k| {
            const d = self.env.def_of(did);
            names_buf[k] = d.name;
            if (d.is_recursive or d.params.len > 0) self.mark_opaque();
        }
        if (!self.push_bound_names(names_buf[0..dids.len], true)) return;
        self.push(.{
            .kind = if (is_action) .action else .expr,
            .node = body,
            .env = env,
            .primed = primed,
        });
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.body != invalid) {
                self.push(.{ .kind = .expr, .node = d.body, .env = env, .primed = primed });
            }
        }
    }

    fn step_quant(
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

    fn step_single_bound(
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

    fn step_ref(
        self: *MaskAnalyzer,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        env: u32,
        primed: bool,
    ) void {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        for (args) |arg| self.push(.{ .kind = .expr, .node = arg, .env = env, .primed = primed });
        if (alias == invalid) {
            if (self.bound_thunk(name)) |is_thunk| {
                if (primed and is_thunk) self.mark_opaque();
                return;
            }
        }
        const res = self.env.resolve_ref(name, alias, env, args) catch {
            self.mark_opaque();
            return;
        };
        switch (res.kind) {
            .local => {
                const cell = self.env.cells.items[res.cell];
                if (cell.kind == .val) return;
                if (cell.kind == .thunk and self.depth < max_inline_depth) {
                    self.depth += 1;
                    self.push(.{ .kind = .pop_depth });
                    self.push(.{ .kind = .expr, .node = cell.a, .env = cell.b, .primed = primed });
                    return;
                }
                self.mark_opaque();
            },
            .value => {},
            .builtin => {
                const info = stdlib.table[res.builtin].info;
                if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
                if (info.kind == .impure or info.kind == .higher_order) self.mark_opaque();
                if (!is_vm_pure_builtin(info) and info.kind != .constant) self.mark_opaque();
            },
            .expr => {
                if (self.depth >= max_inline_depth) {
                    self.mark_opaque();
                    return;
                }
                self.depth += 1;
                self.push(.{ .kind = .pop_depth });
                self.push(.{ .kind = .expr, .node = res.node, .env = res.env, .primed = primed });
            },
            .sym => self.step_sym(res, env, primed),
            else => self.mark_opaque(),
        }
    }

    fn step_sym(self: *MaskAnalyzer, res: ModelEnv.Res, env: u32, primed: bool) void {
        assert(res.kind == .sym);
        assert(env < self.env.cells.items.len);
        switch (res.sym.kind) {
            .variable => {
                if (self.env.var_index.get(res.name)) |vi| {
                    self.record_read(vi, primed);
                } else self.mark_opaque();
            },
            .constant => {
                if (self.env.const_vals.get(res.name)) |ov| {
                    if (ov.val != none) return;
                    if (ov.table_len > 0) {
                        self.mark_opaque();
                        return;
                    }
                    if (ov.builtin != invalid) {
                        const info = stdlib.table[ov.builtin].info;
                        if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
                        if (info.kind == .impure or info.kind == .higher_order or
                            (!is_vm_pure_builtin(info) and info.kind != .constant))
                        {
                            self.mark_opaque();
                        }
                        return;
                    }
                    if (ov.def != invalid) {
                        self.step_def_sym(ov.def, self.env.over_scope(ov), primed);
                        return;
                    }
                    self.mark_opaque();
                }
            },
            .def => self.step_def_sym(res.sym.id, res.scope, primed),
            else => self.mark_opaque(),
        }
    }

    fn step_def_sym(self: *MaskAnalyzer, d: DefId, scope: u32, primed: bool) void {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes.items.len);
        var target_d = d;
        var target_scope = scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[target_d]) {
                self.info.parallel_safe = false;
                self.mark_opaque();
                return;
            }
            const ov = self.env.def_over.get(target_d) orelse break;
            if (ov.val != none) return;
            if (ov.table_len > 0) {
                self.mark_opaque();
                return;
            }
            if (ov.builtin != invalid) {
                const info = stdlib.table[ov.builtin].info;
                if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
                if (info.kind == .impure or info.kind == .higher_order or
                    (!is_vm_pure_builtin(info) and info.kind != .constant))
                {
                    self.mark_opaque();
                }
                return;
            }
            if (ov.def == invalid) {
                self.mark_opaque();
                return;
            }
            target_d = ov.def;
            target_scope = self.env.over_scope(ov);
        } else {
            self.mark_opaque();
            return;
        }
        if (self.depth >= max_inline_depth or self.env.def_of(target_d).is_recursive) {
            self.mark_opaque();
            return;
        }
        self.push_def_body(target_d, target_scope, primed);
    }

    fn push_def_body(self: *MaskAnalyzer, d: DefId, scope: u32, primed: bool) void {
        assert(d < self.env.store.defs.items.len);
        assert(scope < self.env.scopes.items.len);
        const def = self.env.def_of(d);
        if (def.body == invalid) {
            self.mark_opaque();
            return;
        }
        const prms = self.env.def_params(d);
        var pnames: [16]StrId = undefined;
        if (prms.len > pnames.len) {
            self.mark_opaque();
            return;
        }
        for (prms, 0..) |p, k| {
            if (p.arity != 0) {
                self.mark_opaque();
                return;
            }
            pnames[k] = p.name;
        }
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        if (prms.len > 0) {
            if (!self.push_bound_names(pnames[0..prms.len], true)) return;
        }
        const denv = self.env.scopes.items[scope].root;
        self.push(.{ .kind = .expr, .node = def.body, .env = denv, .primed = primed });
    }

    fn resolve_var(self: *MaskAnalyzer, name: StrId, alias: StrId, env: u32) ?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        var cur_name = name;
        var cur_alias = alias;
        var cur_env = env;
        var hop: u32 = 0;
        while (hop < 16) : (hop += 1) {
            if (cur_alias == invalid and self.is_bound(cur_name)) return null;
            const res = self.env.resolve_ref(cur_name, cur_alias, cur_env, &.{}) catch return null;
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

    fn as_primed_var(self: *MaskAnalyzer, n: NodeId, env: u32) ?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        return self.resolve_var(ie.ident.name, ie.ident.module_alias, env);
    }

    fn record_read(self: *MaskAnalyzer, vi: u32, primed: bool) void {
        assert(vi < self.env.var_count());
        assert(self.wsp <= self.work.len);
        if (vi >= max_mask_vars) {
            self.info.closed = false;
            return;
        }
        const bit = @as(u64, 1) << @intCast(vi);
        if (primed) {
            self.info.read_nxt |= bit;
        } else {
            self.info.read_cur |= bit;
        }
    }

    fn record_write(self: *MaskAnalyzer, vi: u32) void {
        assert(vi < self.env.var_count());
        assert(self.wsp <= self.work.len);
        if (vi >= max_mask_vars) {
            self.info.closed = false;
            return;
        }
        self.info.write |= @as(u64, 1) << @intCast(vi);
    }
};

// ==================================================================== bytecode compiler

const LexBindKind = enum(u8) { slot, const_val, thunk };

const LexBind = struct {
    name: StrId,
    kind: LexBindKind,
    slot: u16 = 0,
    val: ValueId = none,
    node: NodeId = invalid,
    env: u32 = invalid,
    bind_base: u16 = 0,
};

const TaskKind = enum(u8) { expr, action, pop_binds, pop_local, pop_depth };

const Task = struct {
    kind: TaskKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    primed: bool = false,
    step: u16 = 0,
    aux1: u32 = 0,
    aux2: u32 = 0,
    slot: u16 = 0,
    bind_limit: u16 = 0,
};

const Compiler = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    code: std.ArrayList(Inst) = .empty,
    spans: std.ArrayList(NodeId) = .empty,
    consts: std.ArrayList(ValueId) = .empty,
    field_names: std.ArrayList(StrId) = .empty,
    tasks: std.ArrayList(Task) = .empty,
    binds: std.ArrayList(LexBind) = .empty,
    patches: std.ArrayList(u32) = .empty,
    next_local: u16 = 0,
    inline_depth: u8 = 0,
    aborted: bool = false,
    assigned_mask: u64 = 0,
    all_assigned: bool = true,
    allow_nxt_reads: bool = false,
    unit_code_start: usize = 0,

    fn init(gpa: std.mem.Allocator, env: *ModelEnv) Compiler {
        assert(env.frozen);
        assert(env.pool.consistent());
        return .{ .gpa = gpa, .env = env };
    }

    fn deinit(self: *Compiler) void {
        assert(self.code.items.len == self.spans.items.len);
        assert(self.next_local <= max_vm_locals);
        inline for (.{
            &self.code,  &self.spans, &self.consts,  &self.field_names,
            &self.tasks, &self.binds, &self.patches,
        }) |list| list.deinit(self.gpa);
    }

    fn compile_model(self: *Compiler) error{OutOfMemory}!CompiledModel {
        assert(self.env.frozen);
        assert(self.code.items.len == 0);
        const env = self.env;
        var parallel_safe = env.any_shadowed_ops == 0 and
            env.possible.items.len == 0 and
            env.postconditions.items.len == 0;
        const invs = try self.compile_preds(env.invariants.items, false, &parallel_safe);
        errdefer self.gpa.free(invs);
        const cons = try self.compile_preds(env.constraints.items, false, &parallel_safe);
        errdefer self.gpa.free(cons);
        const acons = try self.compile_preds(env.action_constraints.items, true, &parallel_safe);
        errdefer self.gpa.free(acons);
        const imps = try self.compile_preds(env.implied_actions.items, true, &parallel_safe);
        errdefer self.gpa.free(imps);
        var view_c: ?CompiledPred = null;
        if (env.view) |vp| {
            view_c = try self.compile_one_pred(vp, false, false, &parallel_safe);
        }
        const acts = try self.compile_actions(&parallel_safe);
        errdefer self.gpa.free(acts);
        if (env.symmetry) |sp| {
            const mi = MaskAnalyzer.analyze(env, sp.node, sp.env, false);
            if (!mi.parallel_safe) parallel_safe = false;
        }
        for (env.init_preds.items) |ip| {
            const mi = MaskAnalyzer.analyze(env, ip.node, ip.env, true);
            if (!mi.parallel_safe) parallel_safe = false;
        }
        var var_inv: [64]u64 = .{0} ** 64;
        var always_mask: u64 = 0;
        for (invs, 0..) |inv, j| {
            if (j >= 64) break;
            const jbit = @as(u64, 1) << @intCast(j);
            if (!inv.masks_closed or !inv.is_pure_total) {
                always_mask |= jbit;
            } else {
                var m = inv.read_cur_mask;
                while (m != 0) {
                    const v: u6 = @intCast(@ctz(m));
                    var_inv[v] |= jbit;
                    m &= m - 1;
                }
            }
        }
        return .{
            .code = try self.code.toOwnedSlice(self.gpa),
            .spans = try self.spans.toOwnedSlice(self.gpa),
            .consts = try self.consts.toOwnedSlice(self.gpa),
            .field_names = try self.field_names.toOwnedSlice(self.gpa),
            .invariants = invs,
            .constraints = cons,
            .action_constraints = acons,
            .implied_actions = imps,
            .view = view_c,
            .actions = acts,
            .var_read_inv_mask = var_inv,
            .inv_always_check_mask = always_mask,
            .parallel_safe = parallel_safe,
        };
    }

    fn compile_preds(
        self: *Compiler,
        preds: []const eval.Pred,
        allow_nxt: bool,
        parallel_safe: *bool,
    ) error{OutOfMemory}![]CompiledPred {
        assert(self.code.items.len == self.spans.items.len);
        assert(preds.len <= std.math.maxInt(u32));
        const out = try self.gpa.alloc(CompiledPred, preds.len);
        for (preds, 0..) |p, k| {
            out[k] = try self.compile_one_pred(p, allow_nxt, true, parallel_safe);
        }
        return out;
    }

    fn compile_one_pred(
        self: *Compiler,
        p: eval.Pred,
        allow_nxt: bool,
        want_bool: bool,
        parallel_safe: *bool,
    ) error{OutOfMemory}!CompiledPred {
        assert(p.node != invalid);
        assert(p.env < self.env.cells.items.len);
        const mi = MaskAnalyzer.analyze(self.env, p.node, p.env, false);
        if (!mi.parallel_safe) parallel_safe.* = false;
        var cp: CompiledPred = .{
            .source_node = p.node,
            .read_cur_mask = mi.read_cur,
            .read_nxt_mask = mi.read_nxt,
            .masks_closed = mi.closed,
            .is_pure_total = mi.pure_total,
        };
        if (self.env.any_shadowed_ops != 0 or !mi.parallel_safe) return cp;
        cp.entry = try self.compile_unit_expr(p.node, p.env, allow_nxt, want_bool);
        return cp;
    }

    fn compile_actions(
        self: *Compiler,
        parallel_safe: *bool,
    ) error{OutOfMemory}![]CompiledAction {
        assert(self.code.items.len == self.spans.items.len);
        const acts = self.env.actions.items;
        assert(acts.len <= std.math.maxInt(u32));
        const out = try self.gpa.alloc(CompiledAction, acts.len);
        for (acts, 0..) |a, ai| {
            const mi = MaskAnalyzer.analyze(self.env, a.node, a.env, true);
            if (!mi.parallel_safe) parallel_safe.* = false;
            var ca: CompiledAction = .{
                .action_id = @intCast(ai),
                .read_cur_mask = mi.read_cur,
                .read_nxt_mask = mi.read_nxt,
                .write_mask = mi.write,
                .masks_closed = mi.closed,
                .is_pure_total = mi.pure_total,
            };
            if (self.env.any_shadowed_ops == 0 and mi.parallel_safe) {
                self.extract_dispatch_index(&ca, a.node, a.env);
                if (self.env.var_count() <= max_mask_vars) {
                    ca.fast_body_entry = try self.compile_unit_action(a.node, a.env);
                }
                if (ca.fast_body_entry == invalid_pc) {
                    ca.guard_entry = try self.compile_guard_prefix(a.node, a.env);
                }
            }
            out[ai] = ca;
        }
        return out;
    }

    fn extract_dispatch_index(
        self: *Compiler,
        ca: *CompiledAction,
        root: NodeId,
        root_env: u32,
    ) void {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var n = root;
        var env = root_env;
        var hops: u32 = 0;
        while (hops < 16) : (hops += 1) {
            switch (self.env.node(n)) {
                .op => |o| {
                    if (o.kind == .and_op or o.kind == .conj_list) {
                        const args = self.env.node_ids(o.args);
                        if (args.len == 0) return;
                        n = args[0];
                        continue;
                    }
                    if (o.kind == .eq) {
                        const args = self.env.node_ids(o.args);
                        if (args.len == 2) self.match_index_eq(ca, args[0], args[1], env);
                    }
                    return;
                },
                .label => |lb| n = lb.body,
                .ident, .apply => {
                    const exp = self.env.expand_goal(n, env) catch return;
                    if (exp) |ex| {
                        n = ex.node;
                        env = ex.env;
                        continue;
                    }
                    return;
                },
                else => return,
            }
        }
    }

    fn match_index_eq(
        self: *Compiler,
        ca: *CompiledAction,
        lhs: NodeId,
        rhs: NodeId,
        env: u32,
    ) void {
        assert(lhs != invalid and rhs != invalid);
        assert(env < self.env.cells.items.len);
        if (self.match_index_side(ca, lhs, rhs, env)) return;
        _ = self.match_index_side(ca, rhs, lhs, env);
    }

    fn match_index_side(
        self: *Compiler,
        ca: *CompiledAction,
        var_side: NodeId,
        val_side: NodeId,
        env: u32,
    ) bool {
        assert(var_side != invalid and val_side != invalid);
        assert(env < self.env.cells.items.len);
        const raw_val = self.env.eval_const_simple(val_side, env) orelse return false;
        const pval = self.env.pool.promote(raw_val) catch return false;
        switch (self.env.node(var_side)) {
            .ident => |id| {
                const vi = self.resolve_var_id(id.name, id.module_alias, env) orelse return false;
                if (vi >= invalid_u16) return false;
                ca.index_var = @intCast(vi);
                ca.index_key = none;
                ca.index_val = pval;
                return true;
            },
            .fcn_apply => |fa| {
                const args = self.env.node_ids(fa.args);
                if (args.len != 1) return false;
                const fnode = self.env.node(fa.fcn);
                if (fnode != .ident) return false;
                const vi = self.resolve_var_id(
                    fnode.ident.name,
                    fnode.ident.module_alias,
                    env,
                ) orelse return false;
                if (vi >= invalid_u16) return false;
                const raw_key = self.env.eval_const_simple(args[0], env) orelse return false;
                const pkey = self.env.pool.promote(raw_key) catch return false;
                ca.index_var = @intCast(vi);
                ca.index_key = pkey;
                ca.index_val = pval;
                return true;
            },
            .field_access => |fa| {
                const rnode = self.env.node(fa.rec);
                if (rnode != .ident) return false;
                const vi = self.resolve_var_id(
                    rnode.ident.name,
                    rnode.ident.module_alias,
                    env,
                ) orelse return false;
                if (vi >= invalid_u16) return false;
                const s_val = self.env.pool.mk_str(fa.field) catch return false;
                const pkey = self.env.pool.promote(s_val) catch return false;
                ca.index_var = @intCast(vi);
                ca.index_key = pkey;
                ca.index_val = pval;
                return true;
            },
            else => return false,
        }
    }

    fn resolve_var_id(self: *Compiler, name: StrId, alias: StrId, env: u32) ?u32 {
        assert(name != invalid);
        assert(env < self.env.cells.items.len);
        const res = self.env.resolve_ref(name, alias, env, &.{}) catch return null;
        if (res.kind == .sym and res.sym.kind == .variable) return self.env.var_index.get(res.name);
        if (res.kind == .expr) {
            const e = self.env.node(res.node);
            if (e == .ident) {
                const res2 = self.env.resolve_ref(
                    e.ident.name,
                    e.ident.module_alias,
                    res.env,
                    &.{},
                ) catch return null;
                if (res2.kind == .sym and res2.sym.kind == .variable) {
                    return self.env.var_index.get(res2.name);
                }
            }
        }
        return null;
    }

    fn compile_guard_prefix(self: *Compiler, root: NodeId, root_env: u32) error{OutOfMemory}!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        const GuardItem = struct { node: NodeId, env: u32 };
        var guards: [16]GuardItem = undefined;
        var gcount: usize = 0;
        var stack: [32]GuardItem = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = root_env };
        var hops: u32 = 0;
        while (sp > 0 and gcount < guards.len and hops < 64) : (hops += 1) {
            sp -= 1;
            const cur = stack[sp];
            const e = self.env.node(cur.node);
            if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
                const args = self.env.node_ids(e.op.args);
                if (sp + args.len > stack.len) break;
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp] = .{ .node = args[k], .env = cur.env };
                    sp += 1;
                }
                continue;
            }
            if (e == .label) {
                stack[sp] = .{ .node = e.label.body, .env = cur.env };
                sp += 1;
                continue;
            }
            if (e == .ident or e == .apply) {
                const exp = self.env.expand_goal(cur.node, cur.env) catch break;
                if (exp) |ex| {
                    stack[sp] = .{ .node = ex.node, .env = ex.env };
                    sp += 1;
                    continue;
                }
            }
            // Stop as soon as a conjunct touches next-state or action operators.
            const mi = MaskAnalyzer.analyze(self.env, cur.node, cur.env, true);
            if (!mi.closed or !mi.parallel_safe or mi.write != 0 or mi.read_nxt != 0) break;
            if (e == .op and (e.op.kind == .unchanged or e.op.kind == .or_op or
                e.op.kind == .disj_list or e.op.kind == .box_act or e.op.kind == .angle_act))
            {
                break;
            }
            guards[gcount] = cur;
            gcount += 1;
        }
        if (gcount == 0) return invalid_pc;
        self.reset_unit(false);
        const entry: u32 = @intCast(self.code.items.len);
        const pbase = self.patches.items.len;
        for (guards[0..gcount], 0..) |g, i| {
            try self.compile_subexpr(g.node, g.env, false);
            if (self.aborted) return self.rollback_unit();
            if (i + 1 < gcount) {
                const jpc = try self.emit(.{ .op = .jmp_false_keep }, g.node);
                try self.patches.append(self.gpa, jpc);
            }
        }
        const end_pc: u32 = @intCast(self.code.items.len);
        if (end_pc > std.math.maxInt(u16)) return self.rollback_unit();
        for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = @intCast(end_pc);
        self.patches.shrinkRetainingCapacity(pbase);
        _ = try self.emit(.{ .op = .ret_bool }, guards[gcount - 1].node);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn reset_unit(self: *Compiler, allow_nxt: bool) void {
        assert(self.code.items.len == self.spans.items.len);
        self.tasks.clearRetainingCapacity();
        self.binds.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.next_local = 0;
        self.inline_depth = 0;
        self.aborted = false;
        self.assigned_mask = 0;
        self.all_assigned = true;
        self.allow_nxt_reads = allow_nxt;
        self.unit_code_start = self.code.items.len;
        assert(self.tasks.items.len == 0);
    }

    fn rollback_unit(self: *Compiler) u32 {
        assert(self.unit_code_start <= self.code.items.len);
        self.code.shrinkRetainingCapacity(self.unit_code_start);
        self.spans.shrinkRetainingCapacity(self.unit_code_start);
        self.tasks.clearRetainingCapacity();
        self.binds.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.next_local = 0;
        self.inline_depth = 0;
        assert(self.code.items.len == self.spans.items.len);
        return invalid_pc;
    }

    fn emit(self: *Compiler, inst: Inst, span: NodeId) error{OutOfMemory}!u32 {
        assert(self.code.items.len == self.spans.items.len);
        assert(span != invalid);
        if (self.code.items.len >= std.math.maxInt(u16) - 2 or
            self.code.items.len - self.unit_code_start >= max_code_per_unit)
        {
            self.aborted = true;
            return 0;
        }
        const pc: u32 = @intCast(self.code.items.len);
        try self.code.append(self.gpa, inst);
        try self.spans.append(self.gpa, span);
        return pc;
    }

    fn intern_const(self: *Compiler, v: ValueId) error{OutOfMemory}!?u16 {
        assert(v != none);
        assert(self.env.pool.consistent());
        const p = self.env.pool.promote(v) catch {
            self.aborted = true;
            return null;
        };
        for (self.consts.items, 0..) |c, k| {
            if (c == p) return @intCast(k);
        }
        if (self.consts.items.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return null;
        }
        const idx: u16 = @intCast(self.consts.items.len);
        try self.consts.append(self.gpa, p);
        return idx;
    }

    fn intern_field(self: *Compiler, s: StrId) error{OutOfMemory}!?u16 {
        assert(s != invalid);
        assert(self.field_names.items.len <= std.math.maxInt(u16));
        for (self.field_names.items, 0..) |f, k| {
            if (f == s) return @intCast(k);
        }
        if (self.field_names.items.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return null;
        }
        const idx: u16 = @intCast(self.field_names.items.len);
        try self.field_names.append(self.gpa, s);
        return idx;
    }

    fn push_task(self: *Compiler, t: Task) error{OutOfMemory}!void {
        assert(self.code.items.len == self.spans.items.len);
        if (self.tasks.items.len >= max_compile_tasks) {
            self.aborted = true;
            return;
        }
        try self.tasks.append(self.gpa, t);
        assert(self.tasks.items.len <= max_compile_tasks);
    }

    fn compile_unit_expr(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        allow_nxt: bool,
        want_bool: bool,
    ) error{OutOfMemory}!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        self.reset_unit(allow_nxt);
        const entry: u32 = @intCast(self.code.items.len);
        try self.compile_subexpr(root, root_env, false);
        if (self.aborted) return self.rollback_unit();
        _ = try self.emit(.{ .op = if (want_bool) .ret_bool else .ret_val }, root);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn compile_unit_action(self: *Compiler, root: NodeId, root_env: u32) error{OutOfMemory}!u32 {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        self.reset_unit(true);
        const entry: u32 = @intCast(self.code.items.len);
        try self.push_task(.{
            .kind = .action,
            .node = root,
            .env = root_env,
            .bind_limit = 0,
        });
        try self.run_tasks();
        if (self.aborted) return self.rollback_unit();
        _ = try self.emit(.{ .op = .emit_action }, root);
        return if (self.aborted) self.rollback_unit() else entry;
    }

    fn compile_subexpr(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        primed: bool,
    ) error{OutOfMemory}!void {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        try self.push_task(.{
            .kind = .expr,
            .node = root,
            .env = root_env,
            .primed = primed,
            .bind_limit = @intCast(self.binds.items.len),
        });
        try self.run_tasks();
    }

    fn run_tasks(self: *Compiler) error{OutOfMemory}!void {
        assert(self.code.items.len == self.spans.items.len);
        var steps: u32 = 0;
        while (self.tasks.items.len > 0 and !self.aborted) : (steps += 1) {
            if (steps >= 8192) {
                self.aborted = true;
                return;
            }
            const ti = self.tasks.items.len - 1;
            const t = self.tasks.items[ti];
            switch (t.kind) {
                .pop_binds => {
                    self.binds.shrinkRetainingCapacity(t.aux1);
                    _ = self.tasks.pop();
                },
                .pop_local => {
                    self.next_local = t.slot;
                    _ = self.tasks.pop();
                },
                .pop_depth => {
                    self.inline_depth -= 1;
                    _ = self.tasks.pop();
                },
                .action => try self.step_compile_action(ti),
                .expr => try self.step_compile_expr(ti),
            }
        }
        assert(self.aborted or self.tasks.items.len == 0);
    }

    fn step_compile_action(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .action);
        switch (self.env.node(t.node)) {
            .op => |o| try self.compile_action_op(ti, o.kind, self.env.node_ids(o.args)),
            .if_expr => |i| try self.compile_action_if(ti, i.cond, i.then_br, i.else_br),
            .label => |lb| {
                self.tasks.items[ti].node = lb.body;
            },
            .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, true),
            .ident, .apply => {
                if (t.step == 0 and try self.try_inline_call(ti, true)) return;
                try self.compile_action_guard(ti);
            },
            else => try self.compile_action_guard(ti),
        }
    }

    fn compile_action_guard(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = t.node,
                .env = t.env,
                .primed = false,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .guard_check }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_action_if(
        self: *Compiler,
        ti: usize,
        cond: NodeId,
        then_br: NodeId,
        else_br: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(cond != invalid);
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = cond,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .action,
                    .node = then_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            2 => {
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                self.code.items[t.aux1].a = @intCast(self.code.items.len);
                self.tasks.items[ti].aux2 = jend;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .action,
                    .node = else_br,
                    .env = t.env,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                self.code.items[t.aux2].a = @intCast(self.code.items.len);
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_action_op(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .action);
        switch (kind) {
            .and_op, .conj_list => {
                _ = self.tasks.pop();
                var k = args.len;
                while (k > 0) {
                    k -= 1;
                    try self.push_task(.{
                        .kind = .action,
                        .node = args[k],
                        .env = t.env,
                        .bind_limit = t.bind_limit,
                    });
                }
            },
            .unchanged => {
                _ = self.tasks.pop();
                try self.emit_unchanged(args[0], t.env, t.bind_limit);
            },
            .eq => {
                if (t.step == 0) {
                    if (self.as_primed_var_id(args[0], t.env, t.bind_limit)) |vi| {
                        self.tasks.items[ti].step = 2;
                        self.tasks.items[ti].aux1 = vi;
                        try self.push_task(.{
                            .kind = .expr,
                            .node = args[1],
                            .env = t.env,
                            .bind_limit = t.bind_limit,
                        });
                        return;
                    }
                    try self.compile_action_guard(ti);
                    return;
                }
                if (t.step == 1) {
                    try self.compile_action_guard(ti);
                    return;
                }
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .assign_nxt, .a = @intCast(t.aux1) }, t.node);
            },
            .or_op, .disj_list, .in_set, .subseteq, .box_act, .angle_act => {
                if (kind == .in_set or kind == .subseteq) {
                    if (self.as_primed_var_id(args[0], t.env, t.bind_limit) == null) {
                        try self.compile_action_guard(ti);
                        return;
                    }
                }
                self.aborted = true;
            },
            else => try self.compile_action_guard(ti),
        }
    }

    fn emit_unchanged(
        self: *Compiler,
        root: NodeId,
        root_env: u32,
        bind_limit: u16,
    ) error{OutOfMemory}!void {
        assert(root != invalid);
        assert(root_env < self.env.cells.items.len);
        var stack: [64]struct { node: NodeId, env: u32 } = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root, .env = root_env };
        var steps: u32 = 0;
        while (sp > 0 and steps < 128) : (steps += 1) {
            sp -= 1;
            const cur = stack[sp];
            const e = self.env.node(cur.node);
            if (e == .op and e.op.kind == .tuple) {
                const items = self.env.node_ids(e.op.args);
                if (sp + items.len > stack.len) {
                    self.aborted = true;
                    return;
                }
                var k = items.len;
                while (k > 0) {
                    k -= 1;
                    stack[sp] = .{ .node = items[k], .env = cur.env };
                    sp += 1;
                }
                continue;
            }
            if (e == .ident) {
                if (self.lookup_bind(e.ident.name, bind_limit) == null) {
                    if (self.resolve_var_id(e.ident.name, e.ident.module_alias, cur.env)) |vi| {
                        _ = try self.emit(.{ .op = .unchanged_var, .a = @intCast(vi) }, cur.node);
                        continue;
                    }
                }
            }
            if (e == .ident or e == .apply) {
                const exp = self.env.expand_goal(cur.node, cur.env) catch {
                    self.aborted = true;
                    return;
                };
                if (exp) |ex| {
                    stack[sp] = .{ .node = ex.node, .env = ex.env };
                    sp += 1;
                    continue;
                }
            }
            self.aborted = true;
            return;
        }
        if (sp > 0) self.aborted = true;
    }

    fn as_primed_var_id(self: *Compiler, n: NodeId, env: u32, bind_limit: u16) ?u32 {
        assert(n != invalid);
        assert(env < self.env.cells.items.len);
        const e = self.env.node(n);
        if (e != .op or e.op.kind != .prime) return null;
        const inner = self.env.node_ids(e.op.args)[0];
        const ie = self.env.node(inner);
        if (ie != .ident) return null;
        if (ie.ident.module_alias == invalid and
            self.lookup_bind(ie.ident.name, bind_limit) != null)
        {
            return null;
        }
        return self.resolve_var_id(ie.ident.name, ie.ident.module_alias, env);
    }

    fn lookup_bind(self: *const Compiler, name: StrId, limit: u16) ?LexBind {
        assert(name != invalid);
        assert(limit <= self.binds.items.len);
        var k: usize = limit;
        while (k > 0) {
            k -= 1;
            if (self.binds.items[k].name == name) return self.binds.items[k];
        }
        return null;
    }

    fn step_compile_expr(self: *Compiler, ti: usize) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(t.kind == .expr);
        switch (self.env.node(t.node)) {
            .bool_lit => |b| try self.emit_const_and_pop(self.env.pool.mk_bool(b), t.node),
            .int_lit => |x| {
                const v = self.env.pool.mk_int(x) catch {
                    self.aborted = true;
                    return;
                };
                try self.emit_const_and_pop(v, t.node);
            },
            .str_lit => |s| {
                const v = self.env.pool.mk_str(s) catch {
                    self.aborted = true;
                    return;
                };
                try self.emit_const_and_pop(v, t.node);
            },
            .at_val => {
                const lb = self.lookup_bind(eval.at_name, t.bind_limit) orelse {
                    self.aborted = true;
                    return;
                };
                assert(lb.kind == .slot);
                _ = self.tasks.pop();
                _ = try self.emit(.{ .op = .load_local, .a = lb.slot }, t.node);
            },
            .ident => |i| try self.compile_ref(ti, i.name, i.module_alias, &.{}),
            .apply => |a| try self.compile_ref(
                ti,
                a.op_name,
                a.module_alias,
                self.env.node_ids(a.args),
            ),
            .op => |o| try self.compile_expr_op(ti, o.kind, self.env.node_ids(o.args)),
            .fcn_apply => |fa| try self.compile_fcn_apply(ti, fa.fcn, self.env.node_ids(fa.args)),
            .field_access => |fa| try self.compile_field_access(ti, fa.rec, fa.field),
            .if_expr => |i| try self.compile_expr_if(ti, i.cond, i.then_br, i.else_br),
            .record => |r| try self.compile_record(ti, r),
            .except => |ex| try self.compile_except(ti, ex.base, ex.updates),
            .quant => |q| try self.compile_quant(ti, q.is_forall, q.bounds, q.body),
            .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
            .label => |lb| {
                self.tasks.items[ti].node = lb.body;
            },
            else => self.aborted = true,
        }
    }

    fn emit_const_and_pop(self: *Compiler, v: ValueId, span: NodeId) error{OutOfMemory}!void {
        assert(v != none);
        assert(self.tasks.items.len > 0);
        _ = self.tasks.pop();
        const ci = (try self.intern_const(v)) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = ci }, span);
    }

    fn compile_bind(self: *Compiler, lb: LexBind, t: Task) error{OutOfMemory}!void {
        assert(lb.name != invalid);
        assert(self.tasks.items.len > 0);
        _ = self.tasks.pop();
        switch (lb.kind) {
            .slot => _ = try self.emit(.{ .op = .load_local, .a = lb.slot }, t.node),
            .const_val => {
                const ci = (try self.intern_const(lb.val)) orelse return;
                _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
            },
            .thunk => {
                if (self.inline_depth >= max_inline_depth) {
                    self.aborted = true;
                    return;
                }
                self.inline_depth += 1;
                try self.push_task(.{ .kind = .pop_depth });
                try self.push_task(.{
                    .kind = .expr,
                    .node = lb.node,
                    .env = lb.env,
                    .primed = t.primed,
                    .bind_limit = lb.bind_base,
                });
            },
        }
    }

    fn compile_ref(
        self: *Compiler,
        ti: usize,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(name != invalid);
        if (alias == invalid and args.len == 0) {
            if (self.lookup_bind(name, t.bind_limit)) |lb| {
                return self.compile_bind(lb, t);
            }
        }
        if (try self.try_inline_call(ti, false)) return;
        const res = self.env.resolve_ref(name, alias, t.env, args) catch {
            self.aborted = true;
            return;
        };
        const eff_args = args[res.skip..];
        switch (res.kind) {
            .local => {
                const cell = self.env.cells.items[res.cell];
                if (cell.kind == .val and eff_args.len == 0) {
                    try self.emit_const_and_pop(cell.a, t.node);
                    return;
                }
                self.aborted = true;
            },
            .value => if (eff_args.len == 0) {
                try self.emit_const_and_pop(res.node, t.node);
            } else {
                self.aborted = true;
            },
            .sym => try self.compile_sym_ref(ti, res, eff_args),
            .builtin => try self.compile_builtin(ti, res.builtin, eff_args),
            .expr => if (eff_args.len == 0 and self.inline_depth < max_inline_depth) {
                self.inline_depth += 1;
                _ = self.tasks.pop();
                try self.push_task(.{ .kind = .pop_depth });
                try self.push_task(.{
                    .kind = .expr,
                    .node = res.node,
                    .env = res.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            } else {
                self.aborted = true;
            },
            else => self.aborted = true,
        }
    }

    fn compile_sym_ref(
        self: *Compiler,
        ti: usize,
        res: ModelEnv.Res,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(res.kind == .sym);
        switch (res.sym.kind) {
            .variable => {
                if (args.len != 0) {
                    self.aborted = true;
                    return;
                }
                const vi = self.env.var_index.get(res.name) orelse {
                    self.aborted = true;
                    return;
                };
                if (t.primed and !self.allow_nxt_reads) {
                    self.aborted = true;
                    return;
                }
                _ = self.tasks.pop();
                const op: Op = if (t.primed) .load_nxt_var else .load_cur_var;
                _ = try self.emit(.{ .op = op, .a = @intCast(vi) }, t.node);
            },
            .constant => {
                if (args.len != 0) {
                    self.aborted = true;
                    return;
                }
                const ov = self.env.const_vals.get(res.name) orelse {
                    self.aborted = true;
                    return;
                };
                var cval = ov.val;
                if (cval == none and ov.def != invalid and
                    self.env.def_params(ov.def).len == 0 and !self.env.def_impure.items[ov.def])
                {
                    const key = (@as(u64, ov.def) << 32) | self.env.over_scope(ov);
                    cval = self.env.def_cache.get(key) orelse none;
                }
                if (cval == none) {
                    self.aborted = true;
                    return;
                }
                try self.emit_const_and_pop(cval, t.node);
            },
            else => self.aborted = true,
        }
    }

    fn try_inline_call(self: *Compiler, ti: usize, is_action: bool) error{OutOfMemory}!bool {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const name, const alias, const args_r = switch (self.env.node(t.node)) {
            .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
            .apply => |a| .{ a.op_name, a.module_alias, a.args },
            else => return false,
        };
        if (alias == invalid and self.lookup_bind(name, t.bind_limit) != null) return false;
        const all_args = self.env.node_ids(args_r);
        const res = self.env.resolve_ref(name, alias, t.env, all_args) catch return false;
        if (res.kind != .sym or res.sym.kind != .def) return false;
        const args = all_args[res.skip..];
        var d = res.sym.id;
        var scope = res.scope;
        var hops: u8 = 0;
        while (hops < 16) : (hops += 1) {
            if (self.env.def_impure.items[d]) return false;
            const ov = self.env.def_over.get(d) orelse break;
            if (ov.val != none) {
                if (!is_action and args.len == 0) {
                    try self.emit_const_and_pop(ov.val, t.node);
                    return true;
                }
                return false;
            }
            if (ov.def == invalid or ov.table_len > 0 or ov.builtin != invalid) return false;
            d = ov.def;
            scope = self.env.over_scope(ov);
        } else return false;
        const def = self.env.def_of(d);
        if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return false;
        if (!is_action and args.len == 0 and self.env.def_params(d).len == 0) {
            const key = (@as(u64, d) << 32) | scope;
            if (self.env.def_cache.get(key)) |cv| {
                try self.emit_const_and_pop(cv, t.node);
                return true;
            }
        }
        const prms = self.env.def_params(d);
        if (prms.len != args.len or self.inline_depth >= max_inline_depth) return false;
        for (prms) |p| if (p.arity != 0) return false;
        const bbase: u32 = @intCast(self.binds.items.len);
        for (prms, args) |p, a| {
            try self.binds.append(self.gpa, .{
                .name = p.name,
                .kind = .thunk,
                .node = a,
                .env = t.env,
                .bind_base = t.bind_limit,
            });
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = if (is_action) .action else .expr,
            .node = def.body,
            .env = self.env.scopes.items[scope].root,
            .primed = t.primed,
            .bind_limit = @intCast(self.binds.items.len),
        });
        return true;
    }

    fn compile_builtin(
        self: *Compiler,
        ti: usize,
        bi: u32,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const info = stdlib.table[bi].info;
        assert(bi < stdlib.table.len);
        if (args.len != info.arity) {
            self.aborted = true;
            return;
        }
        if (info.kind == .constant) {
            const cv = stdlib.call(&self.env.ctx, info.id, &.{}) catch {
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(cv, t.node);
            return;
        }
        if (!is_vm_pure_builtin(info)) {
            self.aborted = true;
            return;
        }
        if (t.step == 0) {
            self.tasks.items[ti].step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[k],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{
            .op = .call_builtin,
            .a = @intFromEnum(info.id),
            .b = info.arity,
        }, t.node);
    }

    fn compile_expr_op(
        self: *Compiler,
        ti: usize,
        kind: ast.OpKind,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        switch (kind) {
            .and_op, .conj_list => return self.compile_short_circuit(ti, args, true),
            .or_op, .disj_list => return self.compile_short_circuit(ti, args, false),
            .imp => return self.compile_implies(ti, args),
            .prime => {
                if (t.primed or !self.allow_nxt_reads) {
                    self.aborted = true;
                    return;
                }
                self.tasks.items[ti].node = args[0];
                self.tasks.items[ti].primed = true;
                return;
            },
            .eqv => return self.compile_simple_op(ti, .eqv, args),
            else => {},
        }
        const vm_op: Op = switch (kind) {
            .eq => .eq,
            .ne => .ne,
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            .add => .add,
            .sub => .sub,
            .mul => .mul,
            .div_floor => .div_floor,
            .mod_op => .mod_op,
            .pow_op => .pow_op,
            .neg => .neg,
            .dot_dot => .dot_dot,
            .not_op => .not_op,
            .in_set => .in_set,
            .not_in_set => .not_in_set,
            .subseteq => .subseteq,
            .cup => .set_cup,
            .cap => .set_cap,
            .set_diff => .set_diff,
            .powerset => .powerset,
            .big_union => .big_union,
            .domain => .domain,
            .seq_cat => .seq_cat,
            .fcn_single => .fcn_single,
            .fcn_combine => .fcn_combine,
            .tuple => .mk_tuple,
            .set_enum => .mk_set,
            else => {
                self.aborted = true;
                return;
            },
        };
        try self.compile_simple_op(ti, vm_op, args);
    }

    fn compile_simple_op(
        self: *Compiler,
        ti: usize,
        vm_op: Op,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            if (args.len > 64) {
                self.aborted = true;
                return;
            }
            self.tasks.items[ti].step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[k],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = vm_op, .a = @intCast(args.len) }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_short_circuit(
        self: *Compiler,
        ti: usize,
        args: []const NodeId,
        is_and: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (args.len == 0) {
            try self.emit_const_and_pop(self.env.pool.mk_bool(is_and), t.node);
            return;
        }
        if (t.step == 0) {
            self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[0],
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.step < args.len) {
            const jop: Op = if (is_and) .jmp_false_keep else .jmp_true_keep;
            const jpc = try self.emit(.{ .op = jop }, t.node);
            try self.patches.append(self.gpa, jpc);
            const next_idx = t.step;
            self.tasks.items[ti].step = next_idx + 1;
            try self.push_task(.{
                .kind = .expr,
                .node = args[next_idx],
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = try self.emit(.{ .op = .to_bool }, t.node);
        const end_pc: u32 = @intCast(self.code.items.len);
        for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = @intCast(end_pc);
        self.patches.shrinkRetainingCapacity(t.aux1);
        _ = self.tasks.pop();
    }

    fn compile_implies(self: *Compiler, ti: usize, args: []const NodeId) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(args.len == 2);
        const t = self.tasks.items[ti];
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[0],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .imp_check }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[1],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                _ = try self.emit(.{ .op = .to_bool }, t.node);
                self.code.items[t.aux1].a = @intCast(self.code.items.len);
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_expr_if(
        self: *Compiler,
        ti: usize,
        cond: NodeId,
        then_br: NodeId,
        else_br: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        assert(cond != invalid);
        switch (t.step) {
            0 => {
                self.tasks.items[ti].step = 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = cond,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            1 => {
                const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
                self.tasks.items[ti].aux1 = jpc;
                self.tasks.items[ti].step = 2;
                try self.push_task(.{
                    .kind = .expr,
                    .node = then_br,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            2 => {
                const jend = try self.emit(.{ .op = .jmp }, t.node);
                self.code.items[t.aux1].a = @intCast(self.code.items.len);
                self.tasks.items[ti].aux2 = jend;
                self.tasks.items[ti].step = 3;
                try self.push_task(.{
                    .kind = .expr,
                    .node = else_br,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            },
            else => {
                self.code.items[t.aux2].a = @intCast(self.code.items.len);
                _ = self.tasks.pop();
            },
        }
    }

    fn compile_fcn_apply(
        self: *Compiler,
        ti: usize,
        fcn: NodeId,
        args: []const NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            if (args.len == 0 or args.len > 16) {
                self.aborted = true;
                return;
            }
            self.tasks.items[ti].step = 1;
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = args[k],
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            try self.push_task(.{
                .kind = .expr,
                .node = fcn,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .fcn_apply, .a = @intCast(args.len) }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_field_access(
        self: *Compiler,
        ti: usize,
        rec: NodeId,
        field: StrId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (t.step == 0) {
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = rec,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        _ = self.tasks.pop();
        const fi = (try self.intern_field(field)) orelse return;
        _ = try self.emit(.{ .op = .field_access, .a = fi }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_record(
        self: *Compiler,
        ti: usize,
        fields_r: ast.RangeSlice,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const fields = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, fields_r);
        if (t.step == 0) {
            if (fields.len == 0 or fields.len > 32) {
                self.aborted = true;
                return;
            }
            const fbase: u16 = @intCast(self.field_names.items.len);
            if (self.field_names.items.len + fields.len >= std.math.maxInt(u16)) {
                self.aborted = true;
                return;
            }
            for (fields) |fd| try self.field_names.append(self.gpa, fd.name);
            self.tasks.items[ti].aux1 = fbase;
            self.tasks.items[ti].step = 1;
            var k = fields.len;
            while (k > 0) {
                k -= 1;
                try self.push_task(.{
                    .kind = .expr,
                    .node = fields[k].node,
                    .env = t.env,
                    .primed = t.primed,
                    .bind_limit = t.bind_limit,
                });
            }
            return;
        }
        _ = self.tasks.pop();
        _ = try self.emit(.{
            .op = .mk_record,
            .a = @intCast(fields.len),
            .b = @intCast(t.aux1),
        }, t.node);
        assert(self.code.items.len == self.spans.items.len);
    }

    fn compile_except(
        self: *Compiler,
        ti: usize,
        base: NodeId,
        updates_r: ast.RangeSlice,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, updates_r);
        if (t.step == 0) return self.compile_except_start(ti, base, ups);
        const phase = t.step - 1;
        const u_idx = phase / 2;
        if (u_idx >= ups.len) {
            self.next_local = t.slot;
            _ = self.tasks.pop();
            return;
        }
        try self.compile_except_update(ti, ups[u_idx], (phase % 2) == 0);
    }

    fn compile_except_start(
        self: *Compiler,
        ti: usize,
        base: NodeId,
        ups: []const ast.ExceptUpdate,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(base != invalid);
        const t = self.tasks.items[ti];
        if (ups.len == 0 or self.next_local >= max_vm_locals) {
            self.aborted = true;
            return;
        }
        for (ups) |up| {
            if (up.path.len != 1) {
                self.aborted = true;
                return;
            }
        }
        self.tasks.items[ti].slot = self.next_local;
        self.next_local += 1;
        self.tasks.items[ti].step = 1;
        try self.push_task(.{
            .kind = .expr,
            .node = base,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
        });
    }

    fn compile_except_update(
        self: *Compiler,
        ti: usize,
        up: ast.ExceptUpdate,
        emit_key: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(up.path.len == 1);
        const t = self.tasks.items[ti];
        const pe = AstStore.get_slice(ast.ExceptPathElem, &self.env.store.except_paths, up.path)[0];
        if (emit_key) {
            self.tasks.items[ti].step = t.step + 1;
            if (pe.is_field) {
                const sv = self.env.pool.mk_str(pe.field_name) catch {
                    self.aborted = true;
                    return;
                };
                const ci = (try self.intern_const(sv)) orelse return;
                _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
                return;
            }
            try self.push_task(.{
                .kind = .expr,
                .node = pe.key_node,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.aux2 == 0) {
            const bpc = try self.emit(.{ .op = .except_begin, .a = t.slot }, t.node);
            self.tasks.items[ti].aux1 = bpc;
            self.tasks.items[ti].aux2 = 1;
            const bbase: u32 = @intCast(self.binds.items.len);
            try self.binds.append(self.gpa, .{
                .name = eval.at_name,
                .kind = .slot,
                .slot = t.slot,
            });
            try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
            try self.push_task(.{
                .kind = .expr,
                .node = up.value,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = @intCast(self.binds.items.len),
            });
            return;
        }
        _ = try self.emit(.{ .op = .except_end }, t.node);
        self.code.items[t.aux1].b = @intCast(self.code.items.len);
        self.tasks.items[ti].aux2 = 0;
        self.tasks.items[ti].step = t.step + 1;
    }

    fn compile_quant(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        bounds_r: ast.RangeSlice,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (bounds_r.len != 1) {
            self.aborted = true;
            return;
        }
        const b = self.env.bound_at(bounds_r.start);
        if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) {
            self.aborted = true;
            return;
        }
        if (t.step == 0) {
            if (self.next_local >= max_vm_locals) {
                self.aborted = true;
                return;
            }
            self.tasks.items[ti].slot = self.next_local;
            self.next_local += 1;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .expr,
                .node = b.set_node,
                .env = t.env,
                .primed = t.primed,
                .bind_limit = t.bind_limit,
            });
            return;
        }
        if (t.step == 1) {
            try self.compile_quant_body(ti, is_forall, self.env.str_ids(b.names)[0], body);
            return;
        }
        const next_pc = try self.emit(.{
            .op = .quant_next,
            .flags = @intFromBool(is_forall),
            .b = @intCast(t.aux2),
        }, t.node);
        const end_pc: u16 = @intCast(self.code.items.len);
        self.code.items[t.aux1].b = end_pc;
        self.code.items[next_pc].a = end_pc;
        self.next_local = t.slot;
        _ = self.tasks.pop();
    }

    fn compile_quant_body(
        self: *Compiler,
        ti: usize,
        is_forall: bool,
        var_name: StrId,
        body: NodeId,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        assert(var_name != invalid);
        const t = self.tasks.items[ti];
        const init_pc = try self.emit(.{
            .op = .quant_init,
            .flags = @intFromBool(is_forall),
            .a = t.slot,
        }, t.node);
        self.tasks.items[ti].aux1 = init_pc;
        self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
        self.tasks.items[ti].step = 2;
        const bbase: u32 = @intCast(self.binds.items.len);
        try self.binds.append(self.gpa, .{ .name = var_name, .kind = .slot, .slot = t.slot });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = .expr,
            .node = body,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = @intCast(self.binds.items.len),
        });
    }

    fn compile_let(
        self: *Compiler,
        ti: usize,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        is_action: bool,
    ) error{OutOfMemory}!void {
        assert(ti < self.tasks.items.len);
        const t = self.tasks.items[ti];
        if (insts_r.len > 0 or self.inline_depth >= max_inline_depth) {
            self.aborted = true;
            return;
        }
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        const bbase: u32 = @intCast(self.binds.items.len);
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.params.len != 0 or d.is_recursive or d.body == invalid) {
                self.aborted = true;
                return;
            }
            try self.binds.append(self.gpa, .{
                .name = d.name,
                .kind = .thunk,
                .node = d.body,
                .env = t.env,
                .bind_base = 0,
            });
        }
        const new_limit: u16 = @intCast(self.binds.items.len);
        for (self.binds.items[bbase..]) |*b| b.bind_base = new_limit;
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = if (is_action) .action else .expr,
            .node = body,
            .env = t.env,
            .primed = t.primed,
            .bind_limit = @intCast(self.binds.items.len),
        });
    }
};

// ==================================================================== stack-allocated VM

pub const EvalBoolResult = union(enum) { ok: bool, fallback, eval_failed };
pub const EvalValResult = union(enum) { ok: ValueId, fallback, eval_failed };
pub const ActionResult = enum(u8) { done, fallback, eval_failed };

const LoopFrame = struct {
    is_intv: bool,
    is_forall: bool,
    slot: u16,
    cur_i: i64 = 0,
    hi_i: i64 = 0,
    set_c: ValueId = none,
    idx: u32 = 0,
    len: u32 = 0,
};

const RunOutcome = union(enum) {
    val: ValueId,
    bool_v: bool,
    action_done,
    fallback,
    eval_failed,
};

pub const VmExec = struct {
    stack: [max_vm_stack]ValueId = undefined,
    locals: [max_vm_locals]ValueId = undefined,
    loops: [max_vm_loops]LoopFrame = undefined,
    nxt_buf: [max_mask_vars]ValueId = undefined,
    except_pos: [32]u32 = undefined,
    err_node: NodeId = invalid,

    const RunCtx = struct {
        model: *const CompiledModel,
        pool: *ValuePool,
        ctx: *stdlib.Ctx,
        cur: []const ValueId,
        nxt: ?[]const ValueId = null,
        n_vars: u32 = 0,
        rows: ?*std.ArrayList(ValueId) = null,
        acts: ?*std.ArrayList(u32) = null,
        action_id: u32 = 0,
    };

    pub fn eval_bool(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        pool: *ValuePool,
        ctx: *stdlib.Ctx,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) error{OutOfMemory}!EvalBoolResult {
        assert(entry < model.code.len);
        assert(pool.consistent());
        const rc: RunCtx = .{ .model = model, .pool = pool, .ctx = ctx, .cur = cur, .nxt = nxt };
        return switch (try self.run(rc, entry)) {
            .bool_v => |b| .{ .ok = b },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn eval_val(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        pool: *ValuePool,
        ctx: *stdlib.Ctx,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) error{OutOfMemory}!EvalValResult {
        assert(entry < model.code.len);
        assert(pool.consistent());
        const rc: RunCtx = .{ .model = model, .pool = pool, .ctx = ctx, .cur = cur, .nxt = nxt };
        return switch (try self.run(rc, entry)) {
            .val => |v| .{ .ok = v },
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    pub fn exec_action(
        self: *VmExec,
        model: *const CompiledModel,
        entry: u32,
        pool: *ValuePool,
        ctx: *stdlib.Ctx,
        cur: []const ValueId,
        n_vars: u32,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
        action_id: u32,
    ) error{OutOfMemory}!ActionResult {
        assert(entry < model.code.len);
        assert(n_vars <= max_mask_vars and cur.len == n_vars);
        @memset(self.nxt_buf[0..n_vars], none);
        const rc: RunCtx = .{
            .model = model,
            .pool = pool,
            .ctx = ctx,
            .cur = cur,
            .n_vars = n_vars,
            .rows = rows,
            .acts = acts,
            .action_id = action_id,
        };
        return switch (try self.run(rc, entry)) {
            .action_done => .done,
            .fallback => .fallback,
            .eval_failed => .eval_failed,
            else => unreachable,
        };
    }

    /// Returns `true` iff `cur` provably fails the action's leading dispatch equality filter.
    pub fn dispatch_skip(
        ca: CompiledAction,
        pool: *ValuePool,
        cur: []const ValueId,
    ) error{OutOfMemory}!bool {
        assert(ca.index_var != invalid_u16);
        assert(ca.index_var < cur.len);
        const base = cur[ca.index_var];
        const err_len = pool.err_msg.items.len;
        defer pool.err_msg.shrinkRetainingCapacity(err_len);
        const actual = if (ca.index_key == none) base else blk: {
            if (!pool.is_fcn_like(base)) return false;
            const pos = pool.fcn_find(base, ca.index_key) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            const p = pos orelse return false;
            break :blk pool.fcn_val_at(base, p);
        };
        const eq = pool.value_eq(actual, ca.index_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        return !eq;
    }

    fn run(self: *VmExec, rc: RunCtx, entry: u32) error{OutOfMemory}!RunOutcome {
        assert(entry < rc.model.code.len);
        assert(rc.model.code.len == rc.model.spans.len);
        self.err_node = invalid;
        var st: VmState = .{ .pc = entry };
        var steps: u64 = 0;
        while (steps < max_vm_steps) : (steps += 1) {
            const inst = rc.model.code[st.pc];
            const span = rc.model.spans[st.pc];
            st.pc += 1;
            switch (inst.op) {
                .load_const,
                .load_cur_var,
                .load_nxt_var,
                .load_local,
                .store_local,
                .pop,
                .dup,
                => {
                    if (!self.exec_stack_op(rc.model, inst, rc.cur, rc.nxt, &st.sp)) {
                        return .fallback;
                    }
                },
                .jmp => st.pc = inst.a,
                .jmp_false,
                .jmp_true,
                .jmp_false_keep,
                .jmp_true_keep,
                .imp_check,
                .not_op,
                .to_bool,
                => if (!self.exec_bool_op(inst, rc.pool, &st.pc, &st.sp)) {
                    self.err_node = span;
                    return .eval_failed;
                },
                .guard_check, .assign_nxt, .unchanged_var, .emit_action => {
                    if (try self.exec_action_op(rc, inst, span, &st)) |out| return out;
                },
                .ret_val => return .{ .val = self.stack[st.sp - 1] },
                .ret_bool => {
                    const v = self.stack[st.sp - 1];
                    if (rc.pool.tag(v) != .bool_v) {
                        self.err_node = span;
                        return .eval_failed;
                    }
                    return .{ .bool_v = rc.pool.bool_of(v) };
                },
                .fallback_ast => return .fallback,
                .quant_init, .quant_next => {
                    const qs = if (inst.op == .quant_init)
                        try self.exec_quant_init(inst, rc.pool, &st.pc, &st.sp, &st.lp)
                    else
                        try self.exec_quant_next(inst, rc.pool, &st.pc, &st.sp, &st.lp);
                    if (qs != .ok) return self.fail_outcome(qs, span);
                },
                else => {
                    const vs = try self.exec_val_op(rc, inst, &st);
                    if (vs != .ok) return self.fail_outcome(vs, span);
                },
            }
        }
        return .fallback;
    }

    const VmState = struct {
        pc: usize = 0,
        sp: usize = 0,
        lp: usize = 0,
        ep: usize = 0,
        n_assigned: u32 = 0,
    };

    fn fail_outcome(self: *VmExec, st: StepStatus, span: NodeId) RunOutcome {
        assert(st != .ok);
        assert(span != invalid);
        if (st == .eval_failed) {
            self.err_node = span;
            return .eval_failed;
        }
        return .fallback;
    }

    fn exec_stack_op(
        self: *VmExec,
        model: *const CompiledModel,
        inst: Inst,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        sp: *usize,
    ) bool {
        assert(sp.* <= max_vm_stack);
        assert(model.code.len == model.spans.len);
        switch (inst.op) {
            .load_const => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = model.consts[inst.a];
                sp.* += 1;
            },
            .load_cur_var => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = cur[inst.a];
                sp.* += 1;
            },
            .load_nxt_var => {
                if (sp.* >= max_vm_stack) return false;
                const v = if (nxt) |nr| nr[inst.a] else self.nxt_buf[inst.a];
                if (v == none) return false;
                self.stack[sp.*] = v;
                sp.* += 1;
            },
            .load_local => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = self.locals[inst.a];
                sp.* += 1;
            },
            .store_local => {
                sp.* -= 1;
                self.locals[inst.a] = self.stack[sp.*];
            },
            .pop => sp.* -= 1,
            .dup => {
                if (sp.* >= max_vm_stack) return false;
                self.stack[sp.*] = self.stack[sp.* - 1];
                sp.* += 1;
            },
            else => unreachable,
        }
        return true;
    }

    fn exec_action_op(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        span: NodeId,
        st: *VmState,
    ) error{OutOfMemory}!?RunOutcome {
        assert(span != invalid);
        assert(st.sp <= max_vm_stack);
        switch (inst.op) {
            .guard_check => {
                st.sp -= 1;
                const v = self.stack[st.sp];
                if (rc.pool.tag(v) != .bool_v) {
                    self.err_node = span;
                    return .eval_failed;
                }
                if (!rc.pool.bool_of(v)) return .action_done;
            },
            .assign_nxt => {
                st.sp -= 1;
                const val = self.stack[st.sp];
                const res = try self.exec_assign_nxt(rc.pool, inst.a, val, &st.n_assigned);
                if (res == .eval_failed) {
                    self.err_node = span;
                    return .eval_failed;
                }
                if (res == .action_done) return .action_done;
            },
            .unchanged_var => {
                const cur_v = rc.cur[inst.a];
                const res = try self.exec_assign_nxt(rc.pool, inst.a, cur_v, &st.n_assigned);
                if (res == .eval_failed) {
                    self.err_node = span;
                    return .eval_failed;
                }
                if (res == .action_done) return .action_done;
            },
            .emit_action => {
                if (st.n_assigned != rc.n_vars) return .fallback;
                try rc.rows.?.appendSlice(rc.pool.gpa, self.nxt_buf[0..rc.n_vars]);
                try rc.acts.?.append(rc.pool.gpa, rc.action_id);
                return .action_done;
            },
            else => unreachable,
        }
        return null;
    }

    const StepStatus = enum(u8) { ok, fallback, eval_failed };

    fn exec_bool_op(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pc: *usize,
        sp: *usize,
    ) bool {
        assert(sp.* > 0);
        assert(sp.* <= max_vm_stack);
        const v = self.stack[sp.* - 1];
        if (pool.tag(v) != .bool_v) return false;
        const b = pool.bool_of(v);
        switch (inst.op) {
            .not_op => self.stack[sp.* - 1] = pool.mk_bool(!b),
            .to_bool => {},
            .jmp_false => {
                sp.* -= 1;
                if (!b) pc.* = inst.a;
            },
            .jmp_true => {
                sp.* -= 1;
                if (b) pc.* = inst.a;
            },
            .jmp_false_keep => {
                if (!b) {
                    pc.* = inst.a;
                } else sp.* -= 1;
            },
            .jmp_true_keep => {
                if (b) {
                    pc.* = inst.a;
                } else sp.* -= 1;
            },
            .imp_check => {
                sp.* -= 1;
                if (!b) {
                    self.stack[sp.*] = pool.mk_bool(true);
                    sp.* += 1;
                    pc.* = inst.a;
                }
            },
            else => unreachable,
        }
        return true;
    }

    fn exec_assign_nxt(
        self: *VmExec,
        pool: *ValuePool,
        var_idx: u16,
        val: ValueId,
        n_assigned: *u32,
    ) error{OutOfMemory}!RunOutcome {
        assert(var_idx < max_mask_vars);
        assert(val != none);
        const prev = self.nxt_buf[var_idx];
        if (prev == none) {
            self.nxt_buf[var_idx] = val;
            n_assigned.* += 1;
            return .{ .val = val };
        }
        const eq = pool.value_eq(prev, val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .eval_failed,
        };
        return if (eq) .{ .val = val } else .action_done;
    }

    fn exec_quant_init(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pc: *usize,
        sp: *usize,
        lp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* > 0);
        assert(lp.* <= max_vm_loops);
        sp.* -= 1;
        const s = self.stack[sp.*];
        const is_forall = (inst.flags & 1) != 0;
        if (!pool.is_set(s)) return .eval_failed;
        if (lp.* >= max_vm_loops) return .fallback;
        if (pool.tag(s) == .interval) {
            const lo = pool.get(s).i;
            const hi = pool.interval_hi(s);
            if (hi < lo) {
                self.stack[sp.*] = pool.mk_bool(is_forall);
                sp.* += 1;
                pc.* = inst.b;
                return .ok;
            }
            const first = pool.mk_int(lo) catch |err| return map_err(err);
            self.loops[lp.*] = .{
                .is_intv = true,
                .is_forall = is_forall,
                .slot = inst.a,
                .cur_i = lo,
                .hi_i = hi,
            };
            lp.* += 1;
            self.locals[inst.a] = first;
            return .ok;
        }
        if (!pool.enumerable(s)) return .fallback;
        const c = pool.elems(s) catch |err| return map_err(err);
        const n = pool.elem_count(c);
        if (n == 0) {
            self.stack[sp.*] = pool.mk_bool(is_forall);
            sp.* += 1;
            pc.* = inst.b;
            return .ok;
        }
        self.loops[lp.*] = .{
            .is_intv = false,
            .is_forall = is_forall,
            .slot = inst.a,
            .set_c = c,
            .idx = 0,
            .len = n,
        };
        lp.* += 1;
        self.locals[inst.a] = pool.elem_at(c, 0);
        return .ok;
    }

    fn exec_quant_next(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pc: *usize,
        sp: *usize,
        lp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* > 0 and lp.* > 0);
        assert(lp.* <= max_vm_loops);
        sp.* -= 1;
        const bv = self.stack[sp.*];
        if (pool.tag(bv) != .bool_v) return .eval_failed;
        const b = pool.bool_of(bv);
        const lf = &self.loops[lp.* - 1];
        if (b != lf.is_forall) {
            lp.* -= 1;
            self.stack[sp.*] = bv;
            sp.* += 1;
            pc.* = inst.a;
            return .ok;
        }
        if (lf.is_intv) {
            if (lf.cur_i < lf.hi_i) {
                lf.cur_i += 1;
                self.locals[lf.slot] = pool.mk_int(lf.cur_i) catch |err| return map_err(err);
                pc.* = inst.b;
                return .ok;
            }
        } else {
            lf.idx += 1;
            if (lf.idx < lf.len) {
                self.locals[lf.slot] = pool.elem_at(lf.set_c, lf.idx);
                pc.* = inst.b;
                return .ok;
            }
        }
        lp.* -= 1;
        self.stack[sp.*] = pool.mk_bool(lf.is_forall);
        sp.* += 1;
        return .ok;
    }

    fn exec_val_op(
        self: *VmExec,
        rc: RunCtx,
        inst: Inst,
        st: *VmState,
    ) error{OutOfMemory}!StepStatus {
        const pool = rc.pool;
        const sp = &st.sp;
        assert(sp.* <= max_vm_stack);
        assert(st.ep <= self.except_pos.len);
        switch (inst.op) {
            .eq, .ne => {
                const b = self.stack[sp.* - 1];
                const a = self.stack[sp.* - 2];
                const eq = pool.value_eq(a, b) catch |err| return map_err(err);
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(if (inst.op == .eq) eq else !eq);
            },
            .eqv => {
                const b = self.stack[sp.* - 1];
                const a = self.stack[sp.* - 2];
                if (pool.tag(a) != .bool_v or pool.tag(b) != .bool_v) return .eval_failed;
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(pool.bool_of(a) == pool.bool_of(b));
            },
            .lt, .le, .gt, .ge, .add, .sub, .mul, .div_floor, .mod_op, .pow_op, .dot_dot => {
                return self.exec_arith_op(inst.op, pool, sp);
            },
            .neg => {
                self.stack[sp.* - 1] = stdlib.negate(pool, self.stack[sp.* - 1]) catch |err| {
                    return map_err(err);
                };
            },
            .in_set, .not_in_set => return self.exec_membership(inst.op == .in_set, pool, sp),
            .subseteq => {
                const b = self.stack[sp.* - 1];
                const a = self.stack[sp.* - 2];
                if (pool.tag(b) == .filter_set or pool.tag(a) == .filter_set) return .fallback;
                const r = stdlib.subseteq(pool, a, b) catch |err| return map_err(err);
                sp.* -= 1;
                self.stack[sp.* - 1] = r;
            },
            .set_cup, .set_cap, .set_diff, .seq_cat, .fcn_single, .fcn_combine => {
                return self.exec_binary_stdlib(inst.op, pool, sp);
            },
            .powerset, .big_union, .domain => return self.exec_unary_val(inst.op, pool, sp),
            .call_builtin => {
                const argc = inst.b;
                const args = self.stack[sp.* - argc .. sp.*];
                const r = stdlib.call(rc.ctx, @enumFromInt(inst.a), args) catch |err| {
                    return map_err(err);
                };
                sp.* -= argc;
                self.stack[sp.*] = r;
                sp.* += 1;
            },
            else => return self.exec_compound_op(rc.model, inst, pool, &st.pc, sp, &st.ep),
        }
        return .ok;
    }

    fn exec_arith_op(
        self: *VmExec,
        op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.consistent());
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        const fn_id: stdlib.Fn = switch (op) {
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            .add => .plus,
            .sub => .minus,
            .mul => .times,
            .div_floor => .div_floor,
            .mod_op => .mod_op,
            .pow_op => .pow_op,
            .dot_dot => .dot_dot,
            else => unreachable,
        };
        const r = stdlib.arith(pool, fn_id, a, b) catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    fn exec_membership(
        self: *VmExec,
        want_in: bool,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.consistent());
        const s = self.stack[sp.* - 1];
        const x = self.stack[sp.* - 2];
        if (pool.tag(s) == .lazy_fcn) return .fallback;
        const base = pool.mem_begin(s, x) catch |err| return map_err(err);
        const step = pool.mem_step(base, null) catch |err| return map_err(err);
        switch (step) {
            .done => |yes| {
                sp.* -= 1;
                self.stack[sp.* - 1] = pool.mk_bool(yes == want_in);
                return .ok;
            },
            .filter => {
                pool.mem_stack.shrinkRetainingCapacity(base);
                return .fallback;
            },
        }
    }

    fn exec_binary_stdlib(
        self: *VmExec,
        op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(pool.consistent());
        const b = self.stack[sp.* - 1];
        const a = self.stack[sp.* - 2];
        const r = switch (op) {
            .set_cup => stdlib.set_union(pool, a, b),
            .set_cap => stdlib.set_intersect(pool, a, b),
            .set_diff => stdlib.set_difference(pool, a, b),
            .seq_cat => stdlib.seq_concat(pool, a, b),
            .fcn_single => stdlib.colon_gt(pool, a, b),
            .fcn_combine => stdlib.at_at(pool, a, b),
            else => unreachable,
        } catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    fn exec_unary_val(
        self: *VmExec,
        op: Op,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 1);
        assert(pool.consistent());
        const v = self.stack[sp.* - 1];
        const r = switch (op) {
            .powerset => blk: {
                if (!pool.is_set(v)) return .eval_failed;
                break :blk pool.mk_subset(v);
            },
            .big_union => stdlib.big_union(pool, v),
            .domain => blk: {
                if (pool.tag(v) == .lazy_fcn) return .fallback;
                break :blk pool.domain(v);
            },
            else => unreachable,
        } catch |err| return map_err(err);
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    fn exec_compound_op(
        self: *VmExec,
        model: *const CompiledModel,
        inst: Inst,
        pool: *ValuePool,
        pc: *usize,
        sp: *usize,
        ep: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* <= max_vm_stack);
        assert(ep.* <= self.except_pos.len);
        switch (inst.op) {
            .fcn_apply => {
                const argc = inst.a;
                const f = self.stack[sp.* - argc - 1];
                if (pool.tag(f) == .lazy_fcn) return .fallback;
                const arg = if (argc == 1)
                    self.stack[sp.* - 1]
                else
                    pool.mk_tuple(self.stack[sp.* - argc .. sp.*]) catch |err| return map_err(err);
                const r = pool.fcn_apply(f, arg) catch |err| return map_err(err);
                sp.* -= argc;
                self.stack[sp.* - 1] = r;
            },
            .field_access => {
                const rec = self.stack[sp.* - 1];
                if (pool.tag(rec) == .lazy_fcn) return .fallback;
                const key = pool.mk_str(model.field_names[inst.a]) catch |err| return map_err(err);
                self.stack[sp.* - 1] = pool.fcn_apply(rec, key) catch |err| return map_err(err);
            },
            .except_begin, .except_end => return self.exec_except_op(inst, pool, pc, sp, ep),
            .mk_tuple, .mk_set, .mk_record => return self.exec_ctor_op(model, inst, pool, sp),
            else => return .fallback,
        }
        return .ok;
    }

    fn exec_except_op(
        self: *VmExec,
        inst: Inst,
        pool: *ValuePool,
        pc: *usize,
        sp: *usize,
        ep: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= 2);
        assert(ep.* <= self.except_pos.len);
        if (inst.op == .except_begin) {
            const key = self.stack[sp.* - 1];
            const base = self.stack[sp.* - 2];
            if (pool.tag(base) == .lazy_fcn) return .fallback;
            if (!pool.is_fcn_like(base)) return .eval_failed;
            if (ep.* >= self.except_pos.len) return .fallback;
            const pos = (pool.fcn_find(base, key) catch |err| return map_err(err)) orelse {
                sp.* -= 1;
                pc.* = inst.b;
                return .ok;
            };
            self.locals[inst.a] = pool.fcn_val_at(base, pos);
            self.except_pos[ep.*] = pos;
            ep.* += 1;
            sp.* -= 1;
            return .ok;
        }
        const new_v = self.stack[sp.* - 1];
        const base = self.stack[sp.* - 2];
        ep.* -= 1;
        const pos = self.except_pos[ep.*];
        const r = pool.fcn_replace(base, pos, new_v) catch |err| return map_err(err);
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }

    fn exec_ctor_op(
        self: *VmExec,
        model: *const CompiledModel,
        inst: Inst,
        pool: *ValuePool,
        sp: *usize,
    ) error{OutOfMemory}!StepStatus {
        assert(sp.* >= inst.a);
        assert(pool.consistent());
        const n = inst.a;
        const slice = self.stack[sp.* - n .. sp.*];
        const r = switch (inst.op) {
            .mk_tuple => pool.mk_tuple(slice),
            .mk_set => pool.mk_set_raw(slice),
            .mk_record => pool.mk_record(model.field_names[inst.b .. inst.b + n], slice),
            else => unreachable,
        } catch |err| return map_err(err);
        sp.* -= n;
        self.stack[sp.*] = r;
        sp.* += 1;
        return .ok;
    }

    fn map_err(err: value.Error) error{OutOfMemory}!StepStatus {
        assert(err == error.EvalFailed or err == error.OutOfMemory);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        assert(err == error.EvalFailed);
        return .eval_failed;
    }
};

// ==================================================================== Ordered Emission Oracle

const testing = std.testing;
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");

fn check_oracle_invs(env: *ModelEnv, vm: *VmExec, s: []const ValueId) !bool {
    assert(s.len == env.var_count());
    assert(env.frozen);
    const cm = &env.compiled;
    var parent_inv_ok = true;
    for (env.invariants.items, 0..) |inv, ji| {
        const ast_b = env.eval_pred(inv, s, null);
        if (cm.invariants[ji].entry != invalid_pc) {
            const vr = try vm.eval_bool(
                cm,
                cm.invariants[ji].entry,
                &env.pool,
                &env.ctx,
                s,
                null,
            );
            switch (vr) {
                .ok => |vb| {
                    const ab = try ast_b;
                    try testing.expectEqual(ab, vb);
                    if (!ab) parent_inv_ok = false;
                },
                .eval_failed => {
                    try testing.expectError(error.EvalFailed, ast_b);
                    parent_inv_ok = false;
                },
                .fallback => if (!(ast_b catch false)) {
                    parent_inv_ok = false;
                },
            }
        } else if (!(ast_b catch false)) {
            parent_inv_ok = false;
        }
    }
    return parent_inv_ok;
}

fn check_oracle_step(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    vm: *VmExec,
    s: []const ValueId,
    next_f: *std.ArrayList(ValueId),
) !void {
    assert(s.len == env.var_count());
    assert(env.frozen);
    const cm = &env.compiled;
    const n = env.var_count();
    const parent_ok = try check_oracle_invs(env, vm, s);
    var ast_rows: std.ArrayList(ValueId) = .empty;
    defer ast_rows.deinit(gpa);
    var ast_acts: std.ArrayList(u32) = .empty;
    defer ast_acts.deinit(gpa);
    var vm_rows: std.ArrayList(ValueId) = .empty;
    defer vm_rows.deinit(gpa);
    var vm_acts: std.ArrayList(u32) = .empty;
    defer vm_acts.deinit(gpa);
    const ast_err = env.eval_next(s, &ast_rows, &ast_acts);
    const vm_err = run_vm_actions(env, vm, s, &vm_rows, &vm_acts);
    if (ast_err) |_| {
        try vm_err;
        try testing.expectEqualSlices(u32, ast_acts.items, vm_acts.items);
        try testing.expectEqual(ast_rows.items.len, vm_rows.items.len);
        for (ast_rows.items, vm_rows.items) |av, vv| {
            try testing.expect(try env.pool.value_eq(av, vv));
        }
        for (vm_acts.items, 0..) |ai, k| {
            const t = vm_rows.items[k * n .. (k + 1) * n];
            const ca = cm.actions[ai];
            if (parent_ok and ca.masks_closed) {
                for (env.invariants.items, 0..) |inv, ji| {
                    const ci = cm.invariants[ji];
                    if (ci.masks_closed and ci.is_pure_total and
                        (ca.write_mask & ci.read_cur_mask) == 0)
                    {
                        try testing.expect(try env.eval_pred(inv, t, null));
                    }
                }
            }
            if (next_f.items.len / n < 32) {
                for (t) |tv| try next_f.append(gpa, try env.pool.promote(tv));
            }
        }
    } else |ae| {
        try testing.expectError(ae, vm_err);
    }
}

fn run_vm_actions(
    env: *ModelEnv,
    vm: *VmExec,
    s: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) value.Error!void {
    const cm = &env.compiled;
    const n = env.var_count();
    assert(s.len == n);
    assert(cm.actions.len == env.actions.items.len);
    for (env.actions.items, 0..) |_, ai| {
        const ca = cm.actions[ai];
        if (ca.index_var != invalid_u16) {
            if (try VmExec.dispatch_skip(ca, &env.pool, s)) continue;
        }
        if (ca.fast_body_entry != invalid_pc) {
            const ar = try vm.exec_action(
                cm,
                ca.fast_body_entry,
                &env.pool,
                &env.ctx,
                s,
                n,
                rows,
                acts,
                @intCast(ai),
            );
            if (ar == .done) continue;
        } else if (ca.guard_entry != invalid_pc) {
            const gr = try vm.eval_bool(cm, ca.guard_entry, &env.pool, &env.ctx, s, null);
            if (gr == .ok and !gr.ok) continue;
        }
        try env.eval_next_one(@intCast(ai), s, rows, acts);
    }
}

fn check_oracle_model(
    gpa: std.mem.Allocator,
    tla_src: []const u8,
    cfg_src: []const u8,
    expect_compiled_actions: bool,
) !void {
    assert(tla_src.len > 0);
    assert(cfg_src.len > 0);
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: AstStore = undefined;
    AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    const root_mod = try parser.parse_module_diagnostic(gpa, &strings, &store, tla_src, &diag);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: ModelEnv = undefined;
    try ModelEnv.init_in_place(&env, gpa, &strings, &store, root_mod, &cfg);
    defer env.deinit();
    if (expect_compiled_actions) {
        var any_fast = false;
        for (env.compiled.actions) |a| {
            if (a.fast_body_entry != invalid_pc or a.guard_entry != invalid_pc) any_fast = true;
        }
        try testing.expect(any_fast);
    }
    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    try env.eval_init(&init_rows);
    const n = env.var_count();
    var frontier: std.ArrayList(ValueId) = .empty;
    defer frontier.deinit(gpa);
    for (init_rows.items) |v| try frontier.append(gpa, try env.pool.promote(v));
    env.reset_scratch();
    var vm: VmExec = .{};
    var round: u32 = 0;
    while (round < 2 and frontier.items.len > 0) : (round += 1) {
        var next_f: std.ArrayList(ValueId) = .empty;
        defer next_f.deinit(gpa);
        const fcount = @min(frontier.items.len / n, 32);
        for (0..fcount) |si| {
            try check_oracle_step(gpa, &env, &vm, frontier.items[si * n .. (si + 1) * n], &next_f);
            env.reset_scratch();
        }
        frontier.clearRetainingCapacity();
        try frontier.appendSlice(gpa, next_f.items);
    }
}

test "general_ir Ordered Emission Oracle: PlusCal pc index, EXCEPT @, LET, quantifiers, PINS" {
    const tla =
        \\---- MODULE OraclePlusCal ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES pc, x, y, bag
        \\vars == <<pc, x, y, bag>>
        \\Init == pc = [p \in 1..2 |-> "a"] /\ x = 0 /\ y = [k \in 1..2 |-> 0] /\ bag = {}
        \\StepA(p) ==
        \\  /\ pc[p] = "a"
        \\  /\ x < 3
        \\  /\ LET d == x + 1 IN
        \\     /\ x' = d
        \\     /\ pc' = [pc EXCEPT ![p] = "b"]
        \\     /\ y' = [y EXCEPT ![p] = @ + p]
        \\     /\ UNCHANGED bag
        \\StepB(p) ==
        \\  /\ pc[p] = "b"
        \\  /\ IF y[p] > 1 THEN bag' = bag \cup {p} ELSE UNCHANGED bag
        \\  /\ pc' = [pc EXCEPT ![p] = "a"]
        \\  /\ UNCHANGED <<x, y>>
        \\Nondet ==
        \\  /\ x = 3
        \\  /\ \E v \in 1..2 : x' = v /\ UNCHANGED <<pc, y, bag>>
        \\Next == (\E p \in 1..2 : StepA(p) \/ StepB(p)) \/ Nondet
        \\InvX == x >= 0 /\ x <= 3
        \\InvBag == \A e \in bag : e \in 1..2
        \\InvY == \A k \in 1..2 : y[k] >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS InvX InvBag InvY\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "general_ir Ordered Emission Oracle: short-circuiting call-by-name errors and EXCEPT miss" {
    const tla =
        \\---- MODULE OracleErrors ----
        \\EXTENDS Integers
        \\VARIABLES x, f
        \\SafeDiv(g, d) == g /\ (1 \div d = 1)
        \\Init == x \in 0..2 /\ f = [k \in 1..2 |-> k]
        \\Act1 ==
        \\  /\ SafeDiv(x > 0, x)
        \\  /\ x' = x - 1
        \\  /\ f' = [f EXCEPT ![99] = 1 \div 0, ![1] = @ + 1]
        \\Act2 ==
        \\  /\ x = 0
        \\  /\ x' = 2
        \\  /\ UNCHANGED f
        \\Next == Act1 \/ Act2
        \\Inv == (x = 0) \/ (1 \div x >= 0)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try check_oracle_model(testing.allocator, tla, cfg, true);
}

test "general_ir Ordered Emission Oracle: randomized multi-action state machines" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x11B_04AC1E);
    const rnd = prng.random();
    var case_idx: u32 = 0;
    while (case_idx < 25) : (case_idx += 1) {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(gpa);
        const bound_hi = rnd.intRangeAtMost(u32, 2, 4);
        const p1 = rnd.intRangeAtMost(u32, 0, bound_hi);
        const p2 = rnd.intRangeAtMost(u32, 0, bound_hi);
        try buf.print(gpa,
            \\---- MODULE Rnd{d} ----
            \\EXTENDS Integers, FiniteSets
            \\VARIABLES a, b, s
            \\Init == a \in 0..{d} /\ b \in 0..1 /\ s = {{}}
            \\A1 == /\ a = {d} /\ a' = (a + 1) % {d} /\ UNCHANGED <<b, s>>
            \\A2 == /\ a # {d}
            \\      /\ IF b = 0 THEN (b' = 1 /\ s' = s \cup {{a}})
            \\         ELSE (b' = 0 /\ s' = s \ {{a}})
            \\      /\ UNCHANGED a
            \\A3 == /\ a = {d} /\ \E k \in 0..1 : b' = k /\ UNCHANGED <<a, s>>
            \\Next == A1 \/ A2 \/ A3
            \\InvA == a >= 0 /\ a <= {d}
            \\InvB == b \in {{0, 1}}
            \\InvS == \A e \in s : e >= 0 /\ e <= {d}
            \\====
            \\
        , .{ case_idx, bound_hi, p1, bound_hi + 1, p2, p2, bound_hi, bound_hi });
        try check_oracle_model(
            gpa,
            buf.items,
            "INIT Init\nNEXT Next\nINVARIANTS InvA InvB InvS\n",
            true,
        );
    }
}

test "general_ir: primed LET marks action mask opaque and forward-ref LET matches AST" {
    const gpa = testing.allocator;
    const tla_let =
        \\---- MODULE ForwardLet ----
        \\EXTENDS Integers
        \\VARIABLES x, b
        \\Init == x = 0 /\ b = 10
        \\Next ==
        \\  /\ x' = (LET a == b + 1  b == 2 IN a)
        \\  /\ b' = b
        \\Inv == x <= 3
        \\====
    ;
    try check_oracle_model(gpa, tla_let, "INIT Init\nNEXT Next\nINVARIANT Inv\n", true);

    const tla_primed_let =
        \\---- MODULE PrimedLetMask ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\A == LET v == x IN v' = 1 /\ UNCHANGED y
        \\Next == A
        \\Inv == x = 0
        \\====
    ;
    try check_oracle_model(gpa, tla_primed_let, "INIT Init\nNEXT Next\nINVARIANT Inv\n", false);
}
