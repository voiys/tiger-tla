//! Compiler bitset quantifier unrolling and CHOOSE.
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
const expr_mentions_any = ir_match.expr_mentions_any;
const is_plain_ident = ir_match.is_plain_ident;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const UnrollQuantCtx = ir_comp_ctx.UnrollQuantCtx;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;
const bounded_set_upper = Compiler.bounded_set_upper;

pub fn is_bitset_var_node(
    self: *const Compiler,
    node: NodeId,
    env_id: u32,
    bind: u16,
) error{OutOfMemory}!bool {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    const id = switch (self.env.node(node)) {
        .ident => |i| i,
        else => return false,
    };
    if (id.module_alias == invalid and self.lookup_bind(id.name, bind) != null) return false;
    const res = self.env.resolve_ref(id.name, id.module_alias, env_id, &.{}) catch |err|
        return false_unless_oom(err);
    if (res.kind != .sym or res.sym.kind != .variable) return false;
    const vi = self.env.var_index.get(res.name) orelse return false;
    return vi < max_mask_vars and self.var_subset_univ[vi] != none;
}

pub fn resolve_small_const_set(
    self: *Compiler,
    set_node: NodeId,
    env_id: u32,
    bind: u16,
    max_elems: u16,
) error{OutOfMemory}!?ValueId {
    assert(set_node != invalid);
    assert(max_elems > 0);
    assert(max_elems <= 32);
    switch (self.env.node(set_node)) {
        .ident => |id| {
            if (id.module_alias == invalid) {
                if (self.lookup_bind(id.name, bind)) |lb| {
                    if (lb.kind != .const_val) return null;
                    const pool = &self.env.pool;
                    if (!pool.is_set(lb.val) or !pool.enumerable(lb.val)) return null;
                    if ((bounded_set_upper(pool, lb.val, max_elems) orelse return null) == 0) {
                        return null;
                    }
                    const en = pool.elems(lb.val) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => {
                            pool.err_msg.clearRetainingCapacity();
                            return null;
                        },
                    };
                    const cnt = pool.elem_count(en);
                    if (cnt == 0 or cnt > max_elems) return null;
                    return pool.promote(en) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => {
                            pool.err_msg.clearRetainingCapacity();
                            return null;
                        },
                    };
                }
            }
        },
        else => {},
    }
    return self.eval_promoted_const_set(set_node, env_id, max_elems);
}

pub fn let_has_bitset_filter(
    self: *const Compiler,
    defs_r: ast.RangeSlice,
    env_id: u32,
    bind: u16,
) error{OutOfMemory}!bool {
    assert(env_id < self.env.cells.items.len);
    assert(self.var_subset_univ.len == max_mask_vars);
    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
    for (dids) |did| {
        const d = self.env.def_of(did);
        if (d.body == invalid or self.env.node(d.body) != .set_filter) continue;
        const sf = self.env.node(d.body).set_filter;
        if (sf.bound.set_node != invalid and
            try self.is_bitset_var_node(sf.bound.set_node, env_id, bind))
        {
            return true;
        }
    }
    return false;
}

pub fn is_bitset_unroll_body(
    self: *const Compiler,
    root: NodeId,
    root_env: u32,
    root_bind: u16,
    allow_filter: bool,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const Item = struct { node: NodeId, env: u32, bind: u16, depth: u8 };
    var work: [16]Item = undefined;
    var sp: usize = 1;
    work[0] = .{ .node = root, .env = root_env, .bind = root_bind, .depth = 0 };
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const c = work[sp];
        switch (self.env.node(c.node)) {
            .label => |lb| if (sp < work.len) {
                work[sp] = .{ .node = lb.body, .env = c.env, .bind = c.bind, .depth = c.depth };
                sp += 1;
            },
            .quant => |q| if (sp < work.len) {
                work[sp] = .{ .node = q.body, .env = c.env, .bind = c.bind, .depth = c.depth };
                sp += 1;
            },
            .let_in => |l| {
                if (allow_filter and try self.let_has_bitset_filter(l.defs, c.env, c.bind)) {
                    return true;
                }
            },
            .op => |o| {
                const args = self.env.node_ids(o.args);
                if ((o.kind == .in_set or o.kind == .not_in_set) and args.len == 2 and
                    try self.is_bitset_var_node(args[1], c.env, c.bind)) return true;
                if (o.kind == .and_op or o.kind == .or_op or o.kind == .not_op) {
                    for (args) |a| if (sp < work.len) {
                        work[sp] = .{
                            .node = a,
                            .env = c.env,
                            .bind = c.bind,
                            .depth = c.depth,
                        };
                        sp += 1;
                    };
                }
            },
            .apply => |a| if (c.depth < 4 and a.module_alias == invalid) {
                if (self.lookup_bind(a.op_name, c.bind)) |lb| {
                    if (lb.kind == .let_def and sp < work.len) {
                        work[sp] = .{
                            .node = lb.node,
                            .env = lb.env,
                            .bind = lb.bind_base,
                            .depth = c.depth + 1,
                        };
                        sp += 1;
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

/// Registers an unroll context and replaces the quantifier task `t` with its unroll task.
pub fn start_unroll(self: *Compiler, t: Task, ctx: UnrollQuantCtx) error{OutOfMemory}!void {
    assert(self.unroll_ctxs.items.len < 4);
    assert(self.tasks.items.len > 0);
    const ci: u32 = @intCast(self.unroll_ctxs.items.len);
    try self.unroll_ctxs.append(self.gpa, ctx);
    _ = self.tasks.pop();
    try self.push_child(t, .{ .kind = .unroll_quant, .node = t.node, .aux1 = ci });
}

pub fn can_start_unroll(self: *const Compiler, t: Task) bool {
    assert(self.code.items.len >= self.unit_code_start);
    assert(self.unroll_ctxs.items.len <= 4);
    if (t.primed or self.unroll_ctxs.items.len >= 4) return false;
    return self.code.items.len - self.unit_code_start <= 1500;
}

pub fn init_unroll_ctx(
    self: *const Compiler,
    t: Task,
    is_forall: bool,
    is_action: bool,
    n_vars: u8,
    names: [2]StrId,
    sets: [2]ValueId,
    lens: [2]u16,
    total: u16,
    body: NodeId,
) UnrollQuantCtx {
    assert(n_vars >= 1);
    assert(n_vars <= 2);
    assert(body != invalid);
    assert(total > 0);
    return .{
        .is_forall = is_forall,
        .is_action = is_action,
        .n_vars = n_vars,
        .names = names,
        .sets = sets,
        .lens = lens,
        .total = total,
        .body = body,
        .env = t.env,
        .bind_limit = t.bind_limit,
        .patch_base = @intCast(self.patches.items.len),
    };
}

pub fn try_unroll_const_dep_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (!self.can_start_unroll(t)) return false;
    if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].names.len != 1 or
        bounds[0].set_node == invalid) return false;
    const iq = switch (self.env.node(body)) {
        .quant => |q| q,
        else => return false,
    };
    if (iq.is_forall != is_forall) return false;
    const ibs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, iq.bounds);
    if (ibs.len != 1 or ibs[0].set_node == invalid) return false;
    const bname = self.env.str_ids(bounds[0].names)[0];
    if (!self.expr_refs_any_name(ibs[0].set_node, t.env, &.{bname})) return false;
    const dmi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
        self.env,
        ibs[0].set_node,
        t.env,
        false,
        &.{bname},
    ));
    if (!dmi.parallel_safe or !dmi.closed or !dmi.pure_total or
        dmi.read_cur != 0 or dmi.read_nxt != 0) return false;
    const s = (try self.resolve_small_const_set(
        bounds[0].set_node,
        t.env,
        t.bind_limit,
        6,
    )) orelse return false;
    assert(s != none);
    const slen: u16 = @intCast(self.env.pool.elem_count(s));
    if (slen == 0 or slen > 6) return false;
    try self.start_unroll(t, self.init_unroll_ctx(
        t,
        is_forall,
        is_action,
        1,
        .{ bname, invalid },
        .{ s, none },
        .{ slen, 1 },
        slen,
        body,
    ));
    return true;
}

pub fn try_unroll_bitset_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (!self.has_bitset_var() or !self.can_start_unroll(t)) return false;
    if (bounds.len == 0 or bounds.len > 2) return false;
    var names: [2]StrId = .{ invalid, invalid };
    var sets: [2]ValueId = .{ none, none };
    var lens: [2]u16 = .{ 1, 1 };
    var n_vars: u8 = 0;
    const max_total: u16 = if (is_action) 8 else 12;
    var total: u32 = 1;
    for (bounds) |b| {
        if (b.is_tuple or b.set_node == invalid or b.names.len == 0) return false;
        const bnames = self.env.str_ids(b.names);
        if (n_vars + bnames.len > (if (is_action) @as(usize, 1) else 2)) return false;
        const s = (try self.resolve_small_const_set(b.set_node, t.env, t.bind_limit, 8)) orelse
            return false;
        const slen: u16 = @intCast(self.env.pool.elem_count(s));
        for (bnames) |nm| {
            names[n_vars] = nm;
            sets[n_vars] = s;
            lens[n_vars] = slen;
            n_vars += 1;
            total *= slen;
            if (total > max_total) return false;
        }
    }
    if (n_vars == 0 or !try self.is_bitset_unroll_body(body, t.env, t.bind_limit, is_action)) {
        return false;
    }
    try self.start_unroll(t, self.init_unroll_ctx(
        t,
        is_forall,
        is_action,
        n_vars,
        names,
        sets,
        lens,
        @intCast(total),
        body,
    ));
    return true;
}

pub fn step_unroll_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = t.aux1;
    assert(ci < self.unroll_ctxs.items.len);
    const ctx = self.unroll_ctxs.items[ci];
    if (ctx.idx >= ctx.total) {
        if (!ctx.is_action) _ = try self.emit(.{ .op = .to_bool }, t.node);
        const end_rel = self.rel_pc();
        for (self.patches.items[ctx.patch_base..]) |jpc| self.code.items[jpc].a = end_rel;
        self.patches.shrinkRetainingCapacity(ctx.patch_base);
        assert(ci + 1 == self.unroll_ctxs.items.len);
        _ = self.unroll_ctxs.pop();
        _ = self.tasks.pop();
        return;
    }
    if (ctx.is_action) {
        if (ctx.idx > 0) {
            const jend = try self.emit(.{ .op = .jmp }, t.node);
            try self.patches.append(self.gpa, jend);
            self.code.items[ctx.choice_pc].a = self.rel_pc();
        }
        if (ctx.idx + 1 < ctx.total) {
            const cpc = try self.emit(.{ .op = .choice_disj }, t.node);
            self.unroll_ctxs.items[ci].choice_pc = cpc;
        }
    } else if (ctx.idx > 0) {
        const jop: Op = if (ctx.is_forall) .jmp_false_keep else .jmp_true_keep;
        const jpc = try self.emit(.{ .op = jop }, t.node);
        try self.patches.append(self.gpa, jpc);
    }
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = ctx.bind_limit;
    const idx0: u32 = if (ctx.n_vars == 1) ctx.idx else ctx.idx / ctx.lens[1];
    head = (try self.push_bind(.{
        .name = ctx.names[0],
        .kind = .const_val,
        .prev = head,
        .val = self.env.pool.elem_at(ctx.sets[0], idx0),
    })) orelse return;
    if (ctx.n_vars == 2) {
        const idx1: u32 = ctx.idx % ctx.lens[1];
        head = (try self.push_bind(.{
            .name = ctx.names[1],
            .kind = .const_val,
            .prev = head,
            .val = self.env.pool.elem_at(ctx.sets[1], idx1),
        })) orelse return;
    }
    self.unroll_ctxs.items[ci].idx = ctx.idx + 1;
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    try self.push_task(.{
        .kind = if (ctx.is_action) .action else .expr,
        .node = ctx.body,
        .env = ctx.env,
        .primed = false,
        .bind_limit = head,
    });
}

pub fn emit_flat_loop_inits(
    self: *Compiler,
    t: Task,
    is_quant: bool,
    is_forall: bool,
    direct: bool,
) error{OutOfMemory}!u32 {
    assert(t.aux1 + t.aux2 <= self.flat_bounds.items.len);
    assert(self.code.items.len == self.spans.items.len);
    const pbase: u32 = @intCast(self.patches.items.len);
    const fbs = self.flat_bounds.items[t.aux1..][0..t.aux2];
    for (fbs) |fb| {
        if (!direct) _ = try self.emit_loc(.load_local, fb.set_slot, t.node);
        const dflag: u8 = if (fb.is_domain) domain_loop_flag else 0;
        const flags: u8 = if (is_quant)
            (fb.arity << 1) | @intFromBool(is_forall) | dflag
        else
            fb.arity | dflag;
        const ipc = try self.emit(.{
            .op = if (is_quant) .quant_init else .iter_push,
            .flags = flags,
            .a = fb.val_slot,
        }, t.node);
        try self.patches.append(self.gpa, ipc);
        try self.patches.append(self.gpa, self.rel_pc());
    }
    return pbase;
}

pub fn compile_quant_body(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    body: NodeId,
    direct: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    const pbase = try self.emit_flat_loop_inits(t, true, is_forall, direct);
    const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
    self.tasks.items[ti].aux3 = br.base;
    self.tasks.items[ti].aux4 = pbase;
    self.tasks.items[ti].step = t.step + 1;
    try self.push_child(t, .{
        .kind = if (t.kind == .enabled_guard) .enabled_guard else .expr,
        .node = body,
        .bind_limit = br.head,
    });
}

pub fn match_choose_extrema(self: *const Compiler, b: ast.Bound, body0: NodeId) ?bool {
    assert(body0 != invalid);
    assert(self.env.frozen);
    if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return null;
    const x_name = self.env.str_ids(b.names)[0];
    var body = body0;
    while (self.env.node(body) == .label) body = self.env.node(body).label.body;
    const q = switch (self.env.node(body)) {
        .quant => |qn| qn,
        else => return null,
    };
    if (!q.is_forall or q.bounds.len != 1) return null;
    const qb = AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds)[0];
    if (qb.is_tuple or qb.names.len != 1 or qb.set_node == invalid) return null;
    const y_name = self.env.str_ids(qb.names)[0];
    if (y_name == x_name) return null;
    if (b.set_node != qb.set_node) {
        const s1 = self.env.node(b.set_node);
        const s2 = self.env.node(qb.set_node);
        if (s1 != .ident or s2 != .ident) return null;
        if (s1.ident.name != s2.ident.name or s1.ident.module_alias != s2.ident.module_alias) {
            return null;
        }
    }
    if (expr_mentions_any(self.env, qb.set_node, &.{x_name})) return null;
    var cmp_n = q.body;
    while (self.env.node(cmp_n) == .label) cmp_n = self.env.node(cmp_n).label.body;
    const o = switch (self.env.node(cmp_n)) {
        .op => |op| op,
        else => return null,
    };
    if (o.args.len != 2) return null;
    const a = self.env.node_ids(o.args);
    if (is_plain_ident(self.env, a[0], x_name) and is_plain_ident(self.env, a[1], y_name)) {
        if (o.kind == .ge) return true;
        if (o.kind == .le) return false;
    } else if (is_plain_ident(self.env, a[0], y_name) and
        is_plain_ident(self.env, a[1], x_name))
    {
        if (o.kind == .le) return true;
        if (o.kind == .ge) return false;
    }
    return null;
}

pub fn try_compile_choose_extrema(
    self: *Compiler,
    ti: usize,
    b: ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const want_max = self.match_choose_extrema(b, body) orelse return false;
    const t = self.tasks.items[ti];
    const dom_e = self.unwrap_domain_arg_env(b.set_node, t.env, t.bind_limit);
    const fl: u8 = @as(u8, @intFromBool(want_max)) |
        (if (dom_e != null) domain_loop_flag else 0);
    self.tasks.items[ti].aux1 = fl;
    self.tasks.items[ti].step = 9;
    try self.push_expr_lazy(
        if (dom_e) |d| d.node else b.set_node,
        if (dom_e) |d| d.env else t.env,
        t.primed,
        dom_e != null,
        if (dom_e) |d| d.bl else t.bind_limit,
    );
    return true;
}

pub fn start_single_bound_task(
    self: *Compiler,
    ti: usize,
    t: Task,
    arity: u8,
    set_node: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(set_node != invalid);
    const saved = self.next_local;
    const vslot = self.alloc_locals(1 + arity) orelse return;
    self.tasks.items[ti].slot = saved;
    self.tasks.items[ti].aux1 = vslot;
    try self.push_task_set_arg(ti, 1, t, set_node, false);
}

pub fn compile_choose(
    self: *Compiler,
    ti: usize,
    b: ast.Bound,
    body: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (b.set_node == invalid or b.names.len == 0 or
        (b.is_tuple and b.names.len > 16) or (!b.is_tuple and b.names.len != 1))
    {
        self.aborted = true;
        return;
    }
    if (t.step == 9) {
        _ = self.tasks.pop();
        const fl: u8 = 0x40 | @as(u8, @intCast(t.aux1));
        _ = try self.emit(.{ .op = .choose_init, .flags = fl }, t.node);
        return;
    }
    const arity: u8 = if (b.is_tuple) @intCast(b.names.len) else 0;
    if (t.step == 0) {
        if (try self.try_compile_choose_extrema(ti, b, body)) return;
        return self.start_single_bound_task(ti, t, arity, b.set_node);
    }
    const vslot: u16 = @intCast(t.aux1);
    if (t.step == 1) return self.step_choose_init(ti, b, body, arity, vslot);
    if (t.step == 2) return self.step_choose_finish(ti, vslot);
    _ = try self.emit_op(.dup, t.node);
    _ = try self.emit_loc(.store_local, vslot, t.node);
    _ = try self.emit_op(.ret_thunk, t.node);
    self.patch_a(t.aux2);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

pub fn step_choose_finish(self: *Compiler, ti: usize, vslot: u16) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.step == 2);
    assert(t.kind == .expr);
    assert(t.aux3 <= self.binds.items.len);
    self.binds.shrinkRetainingCapacity(t.aux3);
    const npc = try self.emit(.{
        .op = .choose_next,
        .b = @intCast(t.aux2),
        .c = vslot,
    }, t.node);
    if (t.aux4 != invalid) {
        const hpc = self.choose_hoist_pc;
        const hslot = self.choose_hoist_slot;
        self.choose_hoist_node = invalid;
        self.choose_hoist_slot = invalid_u16;
        self.choose_hoist_pc = invalid_pc;
        if (hpc != invalid_pc) {
            const jpc_rel = self.rel_pc();
            const jpc = try self.emit(.{ .op = .jmp }, t.node);
            self.code.items[npc].a = jpc_rel;
            self.code.items[hpc].b = self.rel_pc();
            self.tasks.items[ti].aux1 = hslot;
            self.tasks.items[ti].aux2 = jpc;
            try self.step_push(ti, 3, t, .{ .kind = .expr, .node = t.aux4 });
            return;
        }
    }
    self.code.items[npc].a = self.rel_pc();
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

pub fn step_choose_init(
    self: *Compiler,
    ti: usize,
    b: ast.Bound,
    body: NodeId,
    arity: u8,
    vslot: u16,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    var hoist: NodeId = invalid;
    if (arity == 0 and !t.primed and self.choose_hoist_node == invalid) {
        const nm = self.env.str_ids(b.names)[0];
        const cand = try self.find_choose_hoist(body, nm, t.env, t.bind_limit);
        if (cand != invalid) {
            if (self.alloc_locals(1)) |hslot| {
                _ = try self.emit(.{ .op = .clear_locals, .a = hslot, .b = 1 }, t.node);
                self.choose_hoist_node = cand;
                self.choose_hoist_slot = hslot;
                self.choose_hoist_pc = invalid_pc;
                hoist = cand;
            }
        }
    }
    const dflag: u8 = if (self.unwrap_domain_arg(b.set_node) != null)
        domain_loop_flag
    else
        0;
    _ = try self.emit(.{ .op = .choose_init, .flags = arity | dflag, .a = vslot }, t.node);
    self.tasks.items[ti].aux2 = self.rel_pc();
    const br = (try self.bind_single_bound(b, vslot, arity, t.bind_limit)) orelse return;
    self.tasks.items[ti].aux3 = br.base;
    self.tasks.items[ti].aux4 = hoist;
    try self.step_push(ti, 2, t, .{ .kind = .expr, .node = body, .bind_limit = br.head });
}
