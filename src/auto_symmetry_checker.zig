//! AST equivariance checker for `--auto-symmetry` (see `auto_symmetry.zig`).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;

const builtins = @import("auto_symmetry_builtins.zig");
const cand_mod = @import("auto_symmetry_cand.zig");
const OomError = cand_mod.OomError;
const CandidateSet = cand_mod.CandidateSet;
const max_blocks = cand_mod.max_blocks;
const extract_model_block = cand_mod.extract_model_block;
const blocks_equal = cand_mod.blocks_equal;
const collect_model_vals_in = cand_mod.collect_model_vals_in;
const is_equivariant_builtin = builtins.is_equivariant_builtin;
const is_order_or_arith_builtin = builtins.is_order_or_arith_builtin;

const max_ast_steps: u32 = 65536;
const max_ast_work: usize = 4096;
const max_bound_depth: usize = 256;

const WorkKind = enum(u8) { expr, pop_bound };

const WorkItem = struct {
    kind: WorkKind,
    node: NodeId = invalid,
    env: u32 = invalid,
    count: u16 = 0,
};

const BoundEntry = struct {
    name: StrId,
    /// Block index if this local variable ranges over a candidate symmetric set, else `0xFF`.
    sym_block: u8 = no_block,
};

const no_block: u8 = 0xFF;

pub const AstChecker = struct {
    gpa: Allocator,
    env: *ModelEnv,
    cand: *CandidateSet,
    work: std.ArrayList(WorkItem) = .empty,
    bounds: [max_bound_depth]BoundEntry = undefined,
    bsp: usize = 0,
    visited_defs: std.AutoHashMapUnmanaged(u64, void) = .empty,
    global_fail: ?[]const u8 = null,

    pub fn deinit(self: *AstChecker) void {
        assert(self.bsp <= max_bound_depth);
        assert(self.cand.count <= max_blocks);
        self.work.deinit(self.gpa);
        self.visited_defs.deinit(self.gpa);
    }

    pub fn check_model(self: *AstChecker) OomError!?[]const u8 {
        assert(self.env.frozen);
        assert(self.cand.count > 0);
        try self.seed_roots();
        var steps: u32 = 0;
        while (self.work.pop()) |item| : (steps += 1) {
            if (self.global_fail) |why| return why;
            if (!self.cand.any_remaining()) return self.cand.first_reject;
            if (steps >= max_ast_steps) return "AST analysis budget exceeded";
            switch (item.kind) {
                .pop_bound => {
                    assert(self.bsp >= item.count);
                    self.bsp -= item.count;
                },
                .expr => try self.visit_expr(item.node, item.env),
            }
        }
        return self.global_fail;
    }

    fn seed_roots(self: *AstChecker) OomError!void {
        assert(self.work.items.len == 0);
        assert(self.env.frozen);
        for (self.env.init_preds.items) |p| try self.push_expr(p.node, p.env);
        if (self.env.next_root) |nr| {
            try self.push_expr(nr.node, nr.env);
        } else {
            for (self.env.actions.items) |a| try self.push_expr(a.node, a.env);
        }
        for (self.env.invariants.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.constraints.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.action_constraints.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.implied_inits.items) |p| try self.push_expr(p.node, p.env);
        for (self.env.implied_actions.items) |p| try self.push_expr(p.node, p.env);
        if (self.env.view) |vp| try self.push_expr(vp.node, vp.env);
    }

    fn push_expr(self: *AstChecker, n: NodeId, e: u32) OomError!void {
        assert(e < self.env.cells.items.len);
        assert(self.bsp <= max_bound_depth);
        if (n == invalid) return;
        if (self.work.items.len >= max_ast_work) {
            self.global_fail = "AST analysis stack overflow";
            return;
        }
        try self.work.append(self.gpa, .{ .kind = .expr, .node = n, .env = e });
    }

    fn push_bound_slice(self: *AstChecker, names: []const StrId, sym_block: u8) OomError!bool {
        assert(self.bsp <= max_bound_depth);
        assert(names.len < max_bound_depth);
        if (self.bsp + names.len > max_bound_depth or self.work.items.len >= max_ast_work) {
            self.global_fail = "binder depth exceeded";
            return false;
        }
        for (names) |nm| {
            self.bounds[self.bsp] = .{ .name = nm, .sym_block = sym_block };
            self.bsp += 1;
        }
        try self.work.append(self.gpa, .{ .kind = .pop_bound, .count = @intCast(names.len) });
        return true;
    }

    fn lookup_bound(self: *const AstChecker, name: StrId) ?BoundEntry {
        assert(name != invalid);
        assert(self.bsp <= max_bound_depth);
        var i = self.bsp;
        while (i > 0) {
            i -= 1;
            if (self.bounds[i].name == name) return self.bounds[i];
        }
        return null;
    }

    fn visit_expr(self: *AstChecker, n: NodeId, cur_env: u32) OomError!void {
        assert(n != invalid);
        assert(cur_env < self.env.cells.items.len);
        const store = self.env.store;
        switch (self.env.node(n)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .choose => self.global_fail = "CHOOSE expression present",
            .temporal_quant => self.global_fail = "temporal quantifier present",
            .subexpr => self.global_fail = "subexpression selector present",
            .ident => |id| try self.visit_ref(id.name, id.module_alias, &.{}, cur_env),
            .apply => |ap| {
                const args = self.env.node_ids(ap.args);
                try self.visit_ref(ap.op_name, ap.module_alias, args, cur_env);
                for (args) |a| try self.push_expr(a, cur_env);
            },
            .apply_expr => |ae| {
                try self.push_expr(ae.callee, cur_env);
                for (self.env.node_ids(ae.args)) |a| try self.push_expr(a, cur_env);
            },
            .op => |op| try self.visit_op(op.kind, self.env.node_ids(op.args), cur_env),
            .fcn_apply => |fa| try self.visit_fcn_apply(
                fa.fcn,
                self.env.node_ids(fa.args),
                cur_env,
            ),
            .field_access => |fa| try self.push_expr(fa.rec, cur_env),
            .if_expr => |ie| {
                try self.push_expr(ie.cond, cur_env);
                try self.push_expr(ie.then_br, cur_env);
                try self.push_expr(ie.else_br, cur_env);
            },
            .case_expr => |ce| {
                for (AstStore.get_slice(ast.CaseArm, &store.case_arms, ce.arms)) |arm| {
                    try self.push_expr(arm.guard, cur_env);
                    try self.push_expr(arm.body, cur_env);
                }
                if (ce.other != invalid) try self.push_expr(ce.other, cur_env);
            },
            .let_in => |li| try self.visit_let(li.defs, li.insts, li.body, cur_env),
            .quant => |q| try self.visit_bounds_and_body(q.bounds, q.body, invalid, cur_env),
            .set_filter => |sf| try self.visit_single_bound(sf.bound, sf.pred, cur_env),
            .set_map => |sm| try self.visit_bounds_and_body(sm.bounds, sm.elem, invalid, cur_env),
            .fcn_def => |fd| try self.visit_bounds_and_body(
                fd.bounds,
                fd.body,
                fd.rec_name,
                cur_env,
            ),
            .record, .record_set => |r| {
                for (AstStore.get_slice(ast.FieldNode, &store.field_nodes, r)) |fld| {
                    try self.push_expr(fld.node, cur_env);
                }
            },
            .except => |ex| try self.visit_except(ex.base, ex.updates, cur_env),
            .lambda => |la| try self.visit_lambda(la.params, la.body, cur_env),
            .label => |lb| try self.visit_label(lb.params, lb.body, cur_env),
        }
    }

    fn visit_op(
        self: *AstChecker,
        kind: ast.OpKind,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(cur_env < self.env.cells.items.len);
        assert(args.len < 65536);
        switch (kind) {
            .always, .eventually, .leads_to, .wf, .sf, .guarantee, .cdot => {
                self.global_fail = "temporal/composition operator present";
                return;
            },
            .lt,
            .le,
            .gt,
            .ge,
            .neg,
            .add,
            .sub,
            .mul,
            .div_floor,
            .div_real,
            .mod_op,
            .pow_op,
            .dot_dot,
            => {
                for (args) |a| {
                    if (try self.expr_sym_block(a, cur_env)) |b| {
                        self.cand.disqualify(b, "order/arithmetic on symmetric domain");
                    }
                }
            },
            else => {},
        }
        for (args) |a| try self.push_expr(a, cur_env);
    }

    fn visit_fcn_apply(
        self: *AstChecker,
        fcn: NodeId,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(fcn != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (try self.is_seq_expr(fcn, cur_env)) {
            for (args) |a| {
                if (try self.expr_sym_block(a, cur_env)) |b| {
                    self.cand.disqualify(b, "sequence indexed by symmetric element");
                }
            }
        }
        try self.push_expr(fcn, cur_env);
        for (args) |a| try self.push_expr(a, cur_env);
    }

    fn is_seq_expr(self: *AstChecker, n: NodeId, cur_env: u32) OomError!bool {
        assert(n != invalid);
        assert(cur_env < self.env.cells.items.len);
        return switch (self.env.node(n)) {
            .op => |o| o.kind == .tuple or o.kind == .seq_cat,
            .apply => |ap| blk: {
                const args = self.env.node_ids(ap.args);
                const res = self.env.resolve_ref(
                    ap.op_name,
                    ap.module_alias,
                    cur_env,
                    args,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break :blk false,
                };
                if (res.kind != .builtin) break :blk false;
                break :blk switch (stdlib.table[res.builtin].info.id) {
                    .append, .tail, .sub_seq, .select_seq, .cons, .front, .reverse => true,
                    else => false,
                };
            },
            else => false,
        };
    }

    fn visit_let(
        self: *AstChecker,
        defs_r: ast.RangeSlice,
        insts_r: ast.RangeSlice,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (insts_r.len > 0) {
            self.global_fail = "local INSTANCE in LET";
            return;
        }
        const defs = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
        var names: [max_bound_depth]StrId = undefined;
        if (defs.len > max_bound_depth) {
            self.global_fail = "LET definition count exceeded";
            return;
        }
        for (defs, 0..) |d, i| names[i] = self.env.def_of(d).name;
        if (!try self.push_bound_slice(names[0..defs.len], no_block)) return;
        try self.push_expr(body, cur_env);
        for (defs) |d| {
            const def = self.env.def_of(d);
            const params = self.env.def_params(d);
            if (params.len > 0) {
                var pnames: [max_bound_depth]StrId = undefined;
                if (params.len > max_bound_depth) {
                    self.global_fail = "parameter count exceeded";
                    return;
                }
                for (params, 0..) |p, pi| pnames[pi] = p.name;
                if (!try self.push_bound_slice(pnames[0..params.len], no_block)) return;
            }
            try self.push_expr(def.body, cur_env);
        }
    }

    fn visit_single_bound(
        self: *AstChecker,
        bound: ast.Bound,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = AstStore.get_slice(StrId, &self.env.store.str_ids, bound.names);
        const taint = (try self.set_expr_sym_block(bound.set_node, cur_env)) orelse no_block;
        if (!try self.push_bound_slice(names, taint)) return;
        try self.push_expr(body, cur_env);
        try self.push_expr(bound.set_node, cur_env);
    }

    fn visit_bounds_and_body(
        self: *AstChecker,
        bounds_r: ast.RangeSlice,
        body: NodeId,
        rec_name: StrId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
        var added: u16 = 0;
        if (rec_name != invalid) {
            if (self.bsp >= max_bound_depth) {
                self.global_fail = "binder depth exceeded";
                return;
            }
            self.bounds[self.bsp] = .{ .name = rec_name, .sym_block = no_block };
            self.bsp += 1;
            added += 1;
        }
        for (bounds) |b| {
            const names = AstStore.get_slice(StrId, &self.env.store.str_ids, b.names);
            const taint = (try self.set_expr_sym_block(b.set_node, cur_env)) orelse no_block;
            if (self.bsp + names.len > max_bound_depth) {
                self.bsp -= added;
                self.global_fail = "binder depth exceeded";
                return;
            }
            for (names) |nm| {
                self.bounds[self.bsp] = .{ .name = nm, .sym_block = taint };
                self.bsp += 1;
                added += 1;
            }
        }
        if (added > 0) {
            if (self.work.items.len >= max_ast_work) {
                self.bsp -= added;
                self.global_fail = "AST analysis stack overflow";
                return;
            }
            try self.work.append(self.gpa, .{ .kind = .pop_bound, .count = added });
        }
        try self.push_expr(body, cur_env);
        for (bounds) |b| try self.push_expr(b.set_node, cur_env);
    }

    fn visit_except(
        self: *AstChecker,
        base: NodeId,
        updates_r: ast.RangeSlice,
        cur_env: u32,
    ) OomError!void {
        assert(base != invalid);
        assert(cur_env < self.env.cells.items.len);
        const store = self.env.store;
        try self.push_expr(base, cur_env);
        for (AstStore.get_slice(ast.ExceptUpdate, &store.except_updates, updates_r)) |u| {
            for (AstStore.get_slice(ast.ExceptPathElem, &store.except_paths, u.path)) |pe| {
                if (!pe.is_field) try self.push_expr(pe.key_node, cur_env);
            }
            try self.push_expr(u.value, cur_env);
        }
    }

    fn visit_lambda(
        self: *AstChecker,
        params_r: ast.RangeSlice,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = AstStore.get_slice(StrId, &self.env.store.str_ids, params_r);
        if (!try self.push_bound_slice(names, no_block)) return;
        try self.push_expr(body, cur_env);
    }

    fn visit_label(
        self: *AstChecker,
        params_r: ast.RangeSlice,
        body: NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(body != invalid);
        assert(cur_env < self.env.cells.items.len);
        const names = AstStore.get_slice(StrId, &self.env.store.str_ids, params_r);
        if (names.len > 0) {
            if (!try self.push_bound_slice(names, no_block)) return;
        }
        try self.push_expr(body, cur_env);
    }

    fn visit_ref(
        self: *AstChecker,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(name != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (alias == invalid and self.lookup_bound(name) != null) return;
        const res = self.env.resolve_ref(name, alias, cur_env, args) catch {
            self.env.pool.err_msg.clearRetainingCapacity();
            self.global_fail = "unresolved operator reference";
            return;
        };
        switch (res.kind) {
            .builtin => try self.check_builtin_ref(res.builtin, args, cur_env),
            .local => try self.check_cell_value(res.cell),
            .value => try self.check_value_for_pinned(res.node),
            .expr, .lambda => try self.push_expr(res.node, res.env),
            .sym => try self.visit_sym_ref(res, args, cur_env),
            .missing => self.global_fail = "unresolved identifier",
        }
    }

    fn check_builtin_ref(
        self: *AstChecker,
        bi: u32,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(bi < stdlib.table.len);
        assert(cur_env < self.env.cells.items.len);
        const id = stdlib.table[bi].info.id;
        if (!is_equivariant_builtin(id)) {
            self.global_fail = "non-equivariant builtin operator";
            return;
        }
        if (is_order_or_arith_builtin(id)) {
            for (args) |a| {
                if (try self.expr_sym_block(a, cur_env)) |b| {
                    self.cand.disqualify(b, "order/arithmetic builtin on symmetric domain");
                }
            }
        }
    }

    fn visit_sym_ref(
        self: *AstChecker,
        res: anytype,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(res.kind == .sym);
        assert(cur_env < self.env.cells.items.len);
        switch (res.sym.kind) {
            .variable => {},
            .constant => try self.check_constant_ref(res.name, args, cur_env),
            .def => try self.visit_def_ref(res.sym.id, res.scope),
            .inst => self.global_fail = "opaque instance reference",
            .builtin => try self.check_builtin_ref(res.sym.id, args, cur_env),
        }
    }

    fn check_constant_ref(
        self: *AstChecker,
        name: StrId,
        args: []const NodeId,
        cur_env: u32,
    ) OomError!void {
        assert(name != invalid);
        assert(cur_env < self.env.cells.items.len);
        if (self.cand.const_block.contains(name)) return;
        if (self.cand.elem_block.get(name)) |b| {
            self.cand.disqualify(b, "direct reference to symmetric model value");
            return;
        }
        const ov = self.env.const_vals.get(name) orelse return;
        if (ov.val != none) try self.check_value_for_pinned(ov.val);
        if (ov.def != invalid) {
            const sc = self.env.over_scope(ov);
            try self.visit_def_ref(ov.def, sc);
        }
        if (ov.builtin != invalid) try self.check_builtin_ref(ov.builtin, args, cur_env);
        if (ov.table_len > 0) {
            for (args) |a| {
                if (try self.expr_sym_block(a, cur_env)) |b| {
                    self.cand.disqualify(b, "constant table indexed by symmetric element");
                }
            }
        }
    }

    fn visit_def_ref(self: *AstChecker, def_id: DefId, scope_id: u32) OomError!void {
        assert(def_id < self.env.store.defs.items.len);
        assert(scope_id < self.env.scopes.items.len);
        if (self.env.def_over.get(def_id)) |ov| {
            if (ov.val != none) try self.check_value_for_pinned(ov.val);
            if (ov.def != invalid) {
                const osc = self.env.over_scope(ov);
                return self.visit_def_body(ov.def, osc);
            }
            if (ov.builtin != invalid) {
                const id = stdlib.table[ov.builtin].info.id;
                if (!is_equivariant_builtin(id)) {
                    self.global_fail = "non-equivariant overridden operator";
                }
                return;
            }
        }
        return self.visit_def_body(def_id, scope_id);
    }

    fn visit_def_body(self: *AstChecker, def_id: DefId, scope_id: u32) OomError!void {
        assert(def_id < self.env.store.defs.items.len);
        assert(scope_id < self.env.scopes.items.len);
        const key = (@as(u64, def_id) << 32) | scope_id;
        if (self.visited_defs.contains(key)) return;
        if (self.visited_defs.count() >= 4096) {
            self.global_fail = "definition walk limit exceeded";
            return;
        }
        try self.visited_defs.put(self.gpa, key, {});
        const def = self.env.def_of(def_id);
        const def_env = self.env.scopes.items[scope_id].root;
        const params = self.env.def_params(def_id);
        if (params.len > 0) {
            var pnames: [max_bound_depth]StrId = undefined;
            if (params.len > max_bound_depth) {
                self.global_fail = "parameter count exceeded";
                return;
            }
            for (params, 0..) |p, pi| pnames[pi] = p.name;
            if (!try self.push_bound_slice(pnames[0..params.len], no_block)) return;
        }
        try self.push_expr(def.body, def_env);
    }

    fn check_cell_value(self: *AstChecker, cell_idx: u32) OomError!void {
        assert(cell_idx < self.env.cells.items.len);
        assert(self.cand.count <= max_blocks);
        const c = self.env.cells.items[cell_idx];
        if (c.kind == .val and c.a != none) try self.check_value_for_pinned(c.a);
    }

    fn check_value_for_pinned(self: *AstChecker, val: ValueId) OomError!void {
        assert(val != none);
        assert(self.cand.count <= max_blocks);
        if (try extract_model_block(self.env, val)) |blk| {
            var i: u8 = 0;
            while (i < self.cand.count) : (i += 1) {
                if (blocks_equal(&self.cand.blocks[i], &blk)) return;
            }
        }
        var found: std.AutoHashMapUnmanaged(StrId, void) = .empty;
        defer found.deinit(self.gpa);
        if ((try collect_model_vals_in(self.gpa, &self.env.pool, val, &found)) != .complete) {
            self.global_fail = "pinned-value traversal budget exceeded";
            return;
        }
        var it = found.keyIterator();
        while (it.next()) |sp| {
            if (self.cand.elem_block.get(sp.*)) |b| {
                self.cand.disqualify(b, "constant value mentions symmetric element");
            }
        }
    }

    /// Iteratively checks if `root` denotes a candidate symmetric set (zero recursion).
    fn set_expr_sym_block(self: *AstChecker, root: NodeId, cur_env: u32) OomError!?u8 {
        assert(root != invalid);
        assert(cur_env < self.env.cells.items.len);
        var stack: [16]NodeId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) : (steps += 1) {
            sp -= 1;
            const n = stack[sp];
            switch (self.env.node(n)) {
                .ident => |id| {
                    if (id.module_alias == invalid and self.lookup_bound(id.name) != null) continue;
                    const rr = self.env.resolve_ref(id.name, id.module_alias, cur_env, &.{});
                    const res = rr catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => continue,
                    };
                    if (res.kind == .sym and res.sym.kind == .constant) {
                        if (self.cand.const_block.get(res.name)) |b| return b;
                    }
                },
                .set_filter => |sf| {
                    if (sp < stack.len) {
                        stack[sp] = sf.bound.set_node;
                        sp += 1;
                    }
                },
                .op => |o| switch (o.kind) {
                    .cup, .cap, .set_diff => {
                        const args = self.env.node_ids(o.args);
                        for (args) |a| {
                            if (sp < stack.len) {
                                stack[sp] = a;
                                sp += 1;
                            }
                        }
                    },
                    else => {},
                },
                else => {},
            }
        }
        return null;
    }

    /// Returns the candidate block index if `n` directly refers to a symmetric element/bound var.
    fn expr_sym_block(self: *AstChecker, n: NodeId, cur_env: u32) OomError!?u8 {
        assert(n != invalid);
        assert(cur_env < self.env.cells.items.len);
        return switch (self.env.node(n)) {
            .ident => |id| blk: {
                if (id.module_alias == invalid) {
                    if (self.lookup_bound(id.name)) |be| {
                        break :blk if (be.sym_block != no_block) be.sym_block else null;
                    }
                }
                const rr = self.env.resolve_ref(id.name, id.module_alias, cur_env, &.{});
                const res = rr catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => break :blk null,
                };
                if (res.kind == .sym and res.sym.kind == .constant) {
                    break :blk self.cand.const_block.get(res.name) orelse
                        self.cand.elem_block.get(res.name);
                }
                break :blk null;
            },
            else => null,
        };
    }
};
