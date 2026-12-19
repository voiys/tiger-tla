//! Compiler action units and indexed dispatch-target walking.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const ir_match = @import("general_ir_match.zig");
const push_bounds_and_body = ir_match.push_bounds_and_body;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const DispatchOp = ir_types.DispatchOp;
const CompiledAction = ir_types.CompiledAction;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_model = @import("general_ir_comp_model.zig");
const ir_comp_tasks = @import("general_ir_comp_tasks.zig");
const rollback_checked = ir_comp_tasks.rollback_checked;
const ClauseItem = ir_comp_model.ClauseItem;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const is_shadowed = Compiler.is_shadowed;

pub fn compile_unit_expr_with_locals(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    names: []const StrId,
) error{OutOfMemory}!u32 {
    assert(root != invalid);
    assert(names.len >= 1);
    assert(names.len <= 2);
    assert(root_env < self.env.cells.items.len);
    const mark = if (self.env.frozen) self.env.mark_scratch() else null;
    defer if (mark) |m| self.env.restore_scratch_env(m);
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    const has_hdr = try self.begin_unit_top_cache(root_env, root);
    var head: u16 = 0;
    for (names, 0..) |nm, k| {
        head = (try self.bind_slot(nm, head, @intCast(k))) orelse return rollback_checked(self);
    }
    self.next_local = @intCast(names.len);
    self.max_unit_local = self.next_local;
    try self.push_at(.expr, root, root_env, false, head);
    try self.run_tasks();
    if (self.aborted) return rollback_checked(self);
    try self.finish_unit_top_cache(entry, has_hdr, root);
    if (self.aborted) return rollback_checked(self);
    _ = try self.emit(.{ .op = .ret_bool }, root);
    return if (self.aborted) try rollback_checked(self) else entry;
}

const IndexedTarget = struct {
    var_idx: u16,
    target_mask: u64 = 0,
    target_mask2: u64 = 0,
    is_pair: bool = false,
    swapped: bool = false,
    value_only: bool = false,
};
const IdxWork = struct {
    kind: enum(u8) { expr, pop_shadow, pop_depth },
    node: NodeId = invalid,
    env: u32 = 0,
    count: u16 = 0,
};

const IdxWalker = struct {
    c: *Compiler,
    root_env: u32,
    arity: u8,
    names: [2]StrId,
    work: [128]IdxWork = undefined,
    wsp: usize = 0,
    shadow: [64]StrId = undefined,
    ssp: usize = 0,
    depth: u8 = 0,
    indexed_mask: u64 = 0,
    swapped_mask: u64 = 0,
    idx1_mask: u64 = 0,
    idx2_mask: u64 = 0,
    unindexed_mask: u64 = 0,
    uses_key_directly: bool = false,
    /// Set when a resolution ran out of memory; `find_indexed_target` forwards it.
    oom: bool = false,

    pub fn is_shadowed(self: *const IdxWalker, nm: StrId) bool {
        assert(nm != invalid);
        assert(self.ssp <= self.shadow.len);
        for (self.shadow[0..self.ssp]) |s| {
            if (s == nm) return true;
        }
        return false;
    }

    pub fn push(self: *IdxWalker, w: IdxWork) void {
        assert(self.wsp <= self.work.len);
        if (self.wsp >= self.work.len) {
            self.unindexed_mask = std.math.maxInt(u64);
            return;
        }
        self.work[self.wsp] = w;
        self.wsp += 1;
    }

    fn matches_arg(self: *IdxWalker, arg: NodeId, env: u32, idx: u8) bool {
        assert(arg != invalid);
        assert(idx < self.arity);
        const target = self.names[idx];
        if (self.is_shadowed(target)) return false;
        const e = self.c.env.node(arg);
        if (e != .ident or e.ident.module_alias != invalid) return false;
        if (e.ident.name == target) return true;
        if (env != self.root_env) {
            const res = self.c.env.resolve_ref(
                e.ident.name,
                invalid,
                env,
                &.{},
            ) catch |err| {
                if (err == error.OutOfMemory) self.oom = true;
                return false;
            };
            if (res.kind == .expr and res.env == self.root_env) {
                const re = self.c.env.node(res.node);
                return re == .ident and re.ident.module_alias == invalid and
                    re.ident.name == target;
            }
        }
        return false;
    }

    /// `resolve_var_id` with the walker's sticky `oom` flag: OOM is recorded, never lost.
    fn var_id(self: *IdxWalker, name: StrId, alias: StrId, env: u32) ?u32 {
        assert(name != invalid);
        assert(env < self.c.env.cells.items.len);
        return self.c.resolve_var_id(name, alias, env) catch {
            self.oom = true;
            return null;
        };
    }

    fn try_match_fcn_apply(self: *IdxWalker, fa: anytype, env: u32) bool {
        assert(fa.fcn != invalid);
        assert(self.arity == 1 or self.arity == 2);
        const args = self.c.env.node_ids(fa.args);
        if (args.len != 1) return false;
        if (self.arity == 1) {
            const fe = self.c.env.node(fa.fcn);
            if (fe != .ident) return false;
            if (fe.ident.module_alias == invalid and
                (fe.ident.name == self.names[0] or self.is_shadowed(fe.ident.name)))
            {
                return false;
            }
            const vi = self.var_id(fe.ident.name, fe.ident.module_alias, env) orelse
                return false;
            if (vi >= max_mask_vars or !self.matches_arg(args[0], env, 0)) return false;
            self.indexed_mask |= @as(u64, 1) << @intCast(vi);
            return true;
        }
        const fe = self.c.env.node(fa.fcn);
        if (fe == .ident) {
            if (fe.ident.module_alias == invalid and
                (fe.ident.name == self.names[0] or fe.ident.name == self.names[1] or
                    self.is_shadowed(fe.ident.name)))
            {
                return false;
            }
            const vi = self.var_id(fe.ident.name, fe.ident.module_alias, env) orelse
                return false;
            if (vi >= max_mask_vars) return false;
            const bit = @as(u64, 1) << @intCast(vi);
            if (self.matches_arg(args[0], env, 0)) {
                self.idx1_mask |= bit;
                return true;
            }
            if (self.matches_arg(args[0], env, 1)) {
                self.idx2_mask |= bit;
                return true;
            }
            return false;
        }
        if (fe != .fcn_apply) return false;
        const args1 = self.c.env.node_ids(fe.fcn_apply.args);
        if (args1.len != 1) return false;
        const be = self.c.env.node(fe.fcn_apply.fcn);
        if (be != .ident) return false;
        const vi = self.var_id(be.ident.name, be.ident.module_alias, env) orelse return false;
        if (vi >= max_mask_vars) return false;
        if (self.matches_arg(args1[0], env, 0) and self.matches_arg(args[0], env, 1)) {
            self.indexed_mask |= @as(u64, 1) << @intCast(vi);
            return true;
        }
        if (self.matches_arg(args1[0], env, 1) and self.matches_arg(args[0], env, 0)) {
            self.swapped_mask |= @as(u64, 1) << @intCast(vi);
            return true;
        }
        return false;
    }

    fn push_bounds_and_body(
        self: *IdxWalker,
        bs: []const ast.Bound,
        body: NodeId,
        env: u32,
    ) void {
        assert(body != invalid);
        var added: u16 = 0;
        for (bs) |b| {
            const nms = self.c.env.str_ids(b.names);
            if (self.ssp + added + nms.len > self.shadow.len) {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
            @memcpy(self.shadow[self.ssp + added ..][0..nms.len], nms);
            added += @intCast(nms.len);
        }
        self.ssp += added;
        self.push(.{ .kind = .pop_shadow, .count = added });
        self.push(.{ .kind = .expr, .node = body, .env = env });
        for (bs) |b| {
            if (b.set_node != invalid) {
                self.push(.{ .kind = .expr, .node = b.set_node, .env = env });
            }
        }
    }

    pub fn step_expr(self: *IdxWalker, n: NodeId, env: u32) void {
        assert(n != invalid);
        assert(env < self.c.env.cells.items.len);
        switch (self.c.env.node(n)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |id| self.step_ident(n, id.name, id.module_alias, env),
            .apply => |a| self.expand_ref(n, env, self.c.env.node_ids(a.args)),
            .op => |o| for (self.c.env.node_ids(o.args)) |arg| {
                self.push(.{ .kind = .expr, .node = arg, .env = env });
            },
            .fcn_apply => |fa| {
                if (self.try_match_fcn_apply(fa, env)) return;
                self.push(.{ .kind = .expr, .node = fa.fcn, .env = env });
                for (self.c.env.node_ids(fa.args)) |a| {
                    self.push(.{ .kind = .expr, .node = a, .env = env });
                }
            },
            .field_access => |fa| self.push(.{ .kind = .expr, .node = fa.rec, .env = env }),
            .if_expr => |i| {
                self.push(.{ .kind = .expr, .node = i.else_br, .env = env });
                self.push(.{ .kind = .expr, .node = i.then_br, .env = env });
                self.push(.{ .kind = .expr, .node = i.cond, .env = env });
            },
            .case_expr => |c| {
                if (c.other != invalid) {
                    self.push(.{ .kind = .expr, .node = c.other, .env = env });
                }
                const arms = AstStore.get_slice(
                    ast.CaseArm,
                    &self.c.env.store.case_arms,
                    c.arms,
                );
                for (arms) |arm| {
                    self.push(.{ .kind = .expr, .node = arm.body, .env = env });
                    self.push(.{ .kind = .expr, .node = arm.guard, .env = env });
                }
            },
            .quant => |q| self.push_bounds_and_body(
                AstStore.get_slice(ast.Bound, &self.c.env.store.bounds, q.bounds),
                q.body,
                env,
            ),
            .choose => |c| self.push_bounds_and_body(&.{c.bound}, c.body, env),
            .set_filter => |sf| self.push_bounds_and_body(&.{sf.bound}, sf.pred, env),
            .set_map => |sm| self.push_bounds_and_body(
                AstStore.get_slice(ast.Bound, &self.c.env.store.bounds, sm.bounds),
                sm.elem,
                env,
            ),
            .record, .record_set => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.c.env.store.field_nodes, r);
                for (fds) |fd| self.push(.{ .kind = .expr, .node = fd.node, .env = env });
            },
            .let_in => |l| self.step_let(l, env),
            .label => |lb| self.push(.{ .kind = .expr, .node = lb.body, .env = env }),
            else => self.unindexed_mask = std.math.maxInt(u64),
        }
    }

    pub fn step_let(self: *IdxWalker, l: anytype, env: u32) void {
        assert(l.body != invalid);
        assert(env < self.c.env.cells.items.len);
        if (l.insts.len != 0) {
            self.unindexed_mask = std.math.maxInt(u64);
            return;
        }
        const dids = AstStore.get_slice(DefId, &self.c.env.store.def_ids, l.defs);
        if (self.ssp + dids.len > self.shadow.len) {
            self.unindexed_mask = std.math.maxInt(u64);
            return;
        }
        for (dids) |did| {
            const d = self.c.env.def_of(did);
            if (d.is_recursive or d.body == invalid or self.c.env.def_params(did).len != 0) {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
        }
        var added: u16 = 0;
        for (dids) |did| {
            self.shadow[self.ssp + added] = self.c.env.def_of(did).name;
            added += 1;
        }
        self.ssp += added;
        self.push(.{ .kind = .pop_shadow, .count = added });
        self.push(.{ .kind = .expr, .node = l.body, .env = env });
        for (dids) |did| {
            self.push(.{ .kind = .expr, .node = self.c.env.def_of(did).body, .env = env });
        }
    }

    fn step_ident(self: *IdxWalker, n: NodeId, name: StrId, alias: StrId, env: u32) void {
        assert(n != invalid);
        assert(name != invalid);
        if (alias == invalid) {
            if (self.is_shadowed(name)) return;
            if (name == self.names[0] or (self.arity == 2 and name == self.names[1])) {
                self.uses_key_directly = true;
                return;
            }
        }
        if (self.var_id(name, alias, env)) |vi| {
            if (vi < max_mask_vars) {
                self.unindexed_mask |= @as(u64, 1) << @intCast(vi);
            } else {
                self.unindexed_mask = std.math.maxInt(u64);
            }
            return;
        }
        self.expand_ref(n, env, &.{});
    }

    fn expand_ref(self: *IdxWalker, n: NodeId, env: u32, args: []const NodeId) void {
        assert(n != invalid);
        assert(self.depth <= max_inline_depth);
        for (args) |a| self.push(.{ .kind = .expr, .node = a, .env = env });
        if (self.depth >= 6) {
            self.unindexed_mask = std.math.maxInt(u64);
            return;
        }
        const exp = self.c.env.expand_goal(n, env) catch |err| {
            if (err == error.OutOfMemory) self.oom = true;
            self.unindexed_mask = std.math.maxInt(u64);
            return;
        };
        if (exp) |ex| {
            if (ex.def != invalid and
                (self.c.env.def_of(ex.def).is_recursive or self.c.env.def_impure.items[ex.def]))
            {
                self.unindexed_mask = std.math.maxInt(u64);
                return;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .expr, .node = ex.node, .env = ex.env });
        }
    }
};

pub fn find_indexed_target(
    self: *Compiler,
    body: ClauseItem,
    arity: u8,
    names: [2]StrId,
) error{OutOfMemory}!?IndexedTarget {
    assert(body.node != invalid);
    assert((arity == 1 or arity == 2));
    assert(body.env < self.env.cells.items.len);
    var w: IdxWalker = .{ .c = self, .root_env = body.env, .arity = arity, .names = names };
    w.push(.{ .kind = .expr, .node = body.node, .env = body.env });
    var steps: u32 = 0;
    const all_bad = std.math.maxInt(u64);
    while (w.wsp > 0 and steps < 512 and w.unindexed_mask != all_bad) : (steps += 1) {
        w.wsp -= 1;
        const cur = w.work[w.wsp];
        switch (cur.kind) {
            .expr => w.step_expr(cur.node, cur.env),
            .pop_shadow => w.ssp -= cur.count,
            .pop_depth => w.depth -= 1,
        }
    }
    if (w.oom) return error.OutOfMemory;
    if (w.wsp > 0 or w.unindexed_mask == std.math.maxInt(u64)) return null;
    const bad2 = w.unindexed_mask | w.idx1_mask | w.idx2_mask;
    if (arity == 1) {
        const good = w.indexed_mask & ~w.unindexed_mask;
        if (good != 0) {
            return .{
                .var_idx = @intCast(@ctz(good)),
                .target_mask = good,
                .value_only = !w.uses_key_directly,
            };
        }
        return null;
    }
    const good = w.indexed_mask & ~bad2;
    if (good != 0) {
        return .{
            .var_idx = @intCast(@ctz(good)),
            .target_mask = @as(u64, 1) << @intCast(@ctz(good)),
            .swapped = false,
            .value_only = !w.uses_key_directly,
        };
    }
    const good_sw = w.swapped_mask & ~bad2;
    if (good_sw != 0) {
        return .{
            .var_idx = @intCast(@ctz(good_sw)),
            .target_mask = @as(u64, 1) << @intCast(@ctz(good_sw)),
            .swapped = true,
            .value_only = !w.uses_key_directly,
        };
    }
    const bad1 = w.unindexed_mask | w.indexed_mask | w.swapped_mask;
    const g1 = w.idx1_mask & ~bad1;
    const g2 = w.idx2_mask & ~bad1;
    if ((g1 | g2) != 0) {
        return .{
            .var_idx = @intCast(@ctz(g1 | g2)),
            .target_mask = g1,
            .target_mask2 = g2,
            .is_pair = true,
        };
    }
    return null;
}

pub fn compile_actions(self: *Compiler, parallel_safe: *bool) error{OutOfMemory}![]CompiledAction {
    assert(self.code.items.len == self.spans.items.len);
    const acts = self.env.actions.items;
    assert(acts.len <= std.math.maxInt(u32));
    const out = try self.gpa.alloc(CompiledAction, acts.len);
    errdefer self.gpa.free(out);
    for (acts, 0..) |a, ai| {
        const mi = self.note_mask(MaskAnalyzer.analyze(self.env, a.node, a.env, true));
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
            try self.extract_dispatch_index(&ca, a.node, a.env);
            self.env.reset_scratch();
            if (self.env.var_count() <= max_mask_vars) {
                const c_start = self.code.items.len;
                ca.fast_body_entry = try self.compile_unit_action(a.node, a.env);
                if (ca.fast_body_entry != invalid_pc) {
                    ca.fast_body_len = @intCast(self.code.items.len - c_start);
                }
            }
            if (ca.fast_body_entry == invalid_pc) {
                const g_start = self.code.items.len;
                ca.guard_entry = try self.compile_guard_prefix(a.node, a.env);
                if (ca.guard_entry != invalid_pc) {
                    ca.guard_len = @intCast(self.code.items.len - g_start);
                }
            }
        }
        self.env.reset_scratch();
        out[ai] = ca;
    }
    return out;
}

const VarPath = struct {
    var_idx: u16,
    key1: ValueId = none,
    key2: ValueId = none,
};

pub fn match_var_path(self: *Compiler, node: NodeId, env: u32) error{OutOfMemory}!?VarPath {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(node)) {
        .ident => |id| {
            const vi = (try self.resolve_var_id(id.name, id.module_alias, env)) orelse return null;
            if (vi >= invalid_u16) return null;
            return .{ .var_idx = @intCast(vi) };
        },
        .fcn_apply => |fa| {
            const args = self.env.node_ids(fa.args);
            if (args.len != 1) return null;
            const pkey = (try self.eval_promoted_const(args[0], env)) orelse return null;
            switch (self.env.node(fa.fcn)) {
                .ident => |id| {
                    const vi = (try self.resolve_var_id(id.name, id.module_alias, env)) orelse
                        return null;
                    if (vi >= invalid_u16) return null;
                    return .{ .var_idx = @intCast(vi), .key1 = pkey };
                },
                .fcn_apply => |fa1| {
                    const a1 = self.env.node_ids(fa1.args);
                    if (a1.len != 1) return null;
                    const fn1 = self.env.node(fa1.fcn);
                    if (fn1 != .ident) return null;
                    const vi = (try self.resolve_var_id(
                        fn1.ident.name,
                        fn1.ident.module_alias,
                        env,
                    )) orelse return null;
                    if (vi >= invalid_u16) return null;
                    const pk1 = (try self.eval_promoted_const(a1[0], env)) orelse return null;
                    return .{ .var_idx = @intCast(vi), .key1 = pk1, .key2 = pkey };
                },
                else => return null,
            }
        },
        .field_access => |fa| {
            const rnode = self.env.node(fa.rec);
            if (rnode != .ident) return null;
            const vi = (try self.resolve_var_id(
                rnode.ident.name,
                rnode.ident.module_alias,
                env,
            )) orelse return null;
            if (vi >= invalid_u16) return null;
            const s_val = self.env.pool.mk_str(fa.field) catch |err| {
                return ir_common.null_unless_oom(VarPath, err);
            };
            const pkey = self.env.pool.promote(s_val) catch |err| {
                return ir_common.null_unless_oom(VarPath, err);
            };
            return .{ .var_idx = @intCast(vi), .key1 = pkey };
        },
        else => return null,
    }
}

pub fn extract_dispatch_index(
    self: *Compiler,
    ca: *CompiledAction,
    root: NodeId,
    root_env: u32,
) error{OutOfMemory}!void {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var n = root;
    var env = root_env;
    var second: NodeId = invalid;
    var second_env: u32 = 0;
    var hops: u32 = 0;
    while (hops < 16) : (hops += 1) {
        switch (self.env.node(n)) {
            .op => |o| {
                if (o.kind == .and_op or o.kind == .conj_list) {
                    const args = self.env.node_ids(o.args);
                    if (args.len == 0) return;
                    if (args.len >= 2 and second == invalid) {
                        second = args[1];
                        second_env = env;
                    }
                    n = args[0];
                    continue;
                }
                const args = self.env.node_ids(o.args);
                if (args.len != 2) return;
                if (o.kind == .eq or o.kind == .ne) {
                    const dop: DispatchOp = if (o.kind == .eq) .eq else .ne;
                    if (try self.match_index_cmp(ca, dop, args[0], args[1], env) and
                        dop == .ne and ca.index_val == self.env.pool.empty_tuple and
                        second != invalid)
                    {
                        try self.try_refine_head_field(ca, second, second_env);
                    }
                } else if (o.kind == .in_set) {
                    try self.match_index_in_set(ca, args[0], args[1], env);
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

pub fn match_index_cmp(
    self: *Compiler,
    ca: *CompiledAction,
    dop: DispatchOp,
    lhs: NodeId,
    rhs: NodeId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(lhs != invalid);
    assert(rhs != invalid);
    assert(dop == .eq or dop == .ne);
    if (try self.match_index_side(ca, dop, lhs, rhs, env)) return true;
    return self.match_index_side(ca, dop, rhs, lhs, env);
}

pub fn match_index_side(
    self: *Compiler,
    ca: *CompiledAction,
    dop: DispatchOp,
    var_side: NodeId,
    val_side: NodeId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(var_side != invalid);
    assert(val_side != invalid);
    assert(env < self.env.cells.items.len);
    const vp = (try self.match_var_path(var_side, env)) orelse return false;
    const pval = (try self.eval_promoted_const(val_side, env)) orelse return false;
    ca.index_var = vp.var_idx;
    ca.index_op = dop;
    ca.index_key = vp.key1;
    ca.index_key2 = vp.key2;
    ca.index_val = pval;
    return true;
}
