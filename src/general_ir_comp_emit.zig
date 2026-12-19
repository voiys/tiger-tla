//! Compiler unit scratch, local slot allocation and instruction emission.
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
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const CompiledAction = ir_types.CompiledAction;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const max_code_per_unit = ir_common.max_code_per_unit;
const max_env_thunks = ir_common.max_env_thunks;
const max_inline_depth = ir_common.max_inline_depth;
const max_inst_cache = ir_common.max_inst_cache;
const max_unit_locals = ir_common.max_unit_locals;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const rollback_checked = @import("general_ir_comp_tasks.zig").rollback_checked;
const MaskInfo = ir_mask.MaskInfo;

pub fn match_index_in_set(
    self: *Compiler,
    ca: *CompiledAction,
    elem_node: NodeId,
    set_node: NodeId,
    env: u32,
) error{OutOfMemory}!void {
    assert(elem_node != invalid);
    assert(set_node != invalid);
    assert(env < self.env.cells.items.len);
    const vp = (try self.match_var_path(set_node, env)) orelse return;
    const pelem = (try self.eval_promoted_const(elem_node, env)) orelse return;
    ca.index_var = vp.var_idx;
    ca.index_op = .elem_in_var;
    ca.index_key = vp.key1;
    ca.index_key2 = vp.key2;
    ca.index_val = pelem;
}

pub fn is_head_of_path(
    self: *Compiler,
    ca: *const CompiledAction,
    n: NodeId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(n != invalid);
    assert(ca.index_var != invalid_u16);
    const e = self.env.node(n);
    if (e != .apply) return false;
    const args = self.env.node_ids(e.apply.args);
    if (args.len != 1) return false;
    const res = self.env.resolve_ref(
        e.apply.op_name,
        e.apply.module_alias,
        env,
        args,
    ) catch |err| return false_unless_oom(err);
    if (res.kind != .builtin or stdlib.table[res.builtin].info.id != .head) return false;
    const vp = (try self.match_var_path(args[0], env)) orelse return false;
    return vp.var_idx == ca.index_var and vp.key1 == ca.index_key and vp.key2 == ca.index_key2;
}

pub fn try_refine_head_field(
    self: *Compiler,
    ca: *CompiledAction,
    node: NodeId,
    env: u32,
) error{OutOfMemory}!void {
    assert(node != invalid);
    assert(ca.index_op == .ne);
    assert(ca.index_var != invalid_u16);
    var head_alias: StrId = invalid;
    var cur = node;
    const e0 = self.env.node(cur);
    if (e0 == .let_in and e0.let_in.insts.len == 0) {
        const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, e0.let_in.defs);
        for (dids) |did| {
            const d = self.env.def_of(did);
            if (d.params.len == 0 and !d.is_recursive and d.body != invalid and
                try self.is_head_of_path(ca, d.body, env))
            {
                head_alias = d.name;
                break;
            }
        }
        cur = e0.let_in.body;
    }
    var hops: u32 = 0;
    while (hops < 8) : (hops += 1) {
        const e = self.env.node(cur);
        if (e == .label) {
            cur = e.label.body;
            continue;
        }
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            const args = self.env.node_ids(e.op.args);
            if (args.len == 0) return;
            cur = args[0];
            continue;
        }
        if (e != .op or e.op.kind != .eq) return;
        const args = self.env.node_ids(e.op.args);
        if (args.len != 2) return;
        if (try self.match_head_field_eq(ca, args[0], args[1], head_alias, env)) return;
        _ = try self.match_head_field_eq(ca, args[1], args[0], head_alias, env);
        return;
    }
}

pub fn match_head_field_eq(
    self: *Compiler,
    ca: *CompiledAction,
    field_side: NodeId,
    val_side: NodeId,
    head_alias: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(field_side != invalid);
    assert(val_side != invalid);
    assert(env < self.env.cells.items.len);
    const fe = self.env.node(field_side);
    if (fe != .field_access) return false;
    const rec = self.env.node(fe.field_access.rec);
    const rec_ok = if (head_alias != invalid and rec == .ident and
        rec.ident.module_alias == invalid and rec.ident.name == head_alias)
        true
    else
        try self.is_head_of_path(ca, fe.field_access.rec, env);
    if (!rec_ok) return false;
    const pval = (try self.eval_promoted_const(val_side, env)) orelse return false;
    ca.index_op = .head_field_eq;
    ca.index_head_field = fe.field_access.field;
    ca.index_head_val = pval;
    return true;
}

pub fn resolve_var_id(
    self: *Compiler,
    name: StrId,
    alias: StrId,
    env: u32,
) error{OutOfMemory}!?u32 {
    assert(name != invalid);
    assert(env < self.env.cells.items.len);
    const res = (try ir_common.resolve_ref_soft(self.env, name, alias, env, &.{})) orelse
        return null;
    if (res.kind == .sym and res.sym.kind == .variable) return self.env.var_index.get(res.name);
    if (res.kind == .expr) {
        const e = self.env.node(res.node);
        if (e == .ident) {
            const res2 = (try ir_common.resolve_ref_soft(
                self.env,
                e.ident.name,
                e.ident.module_alias,
                res.env,
                &.{},
            )) orelse return null;
            if (res2.kind == .sym and res2.sym.kind == .variable) {
                return self.env.var_index.get(res2.name);
            }
        }
    }
    return null;
}

/// `resolve_ref` for helpers that cannot widen: an evaluation failure is `null`; OOM is
/// recorded in `oom` (raised by the next `emit`), never lost.
pub fn resolve_ref_or_flag(
    self: *Compiler,
    name: StrId,
    alias: StrId,
    env: u32,
    args: []const NodeId,
) ?ModelEnv.Res {
    assert(name != invalid);
    assert(env < self.env.cells.items.len);
    return self.env.resolve_ref(name, alias, env, args) catch |err| {
        if (err == error.OutOfMemory) self.oom = true;
        return null;
    };
}

/// Passes a mask analysis through; its sticky OOM is recorded in `oom` for the next `emit`.
pub fn note_mask(self: *Compiler, mi: MaskInfo) MaskInfo {
    assert(self.env.frozen);
    assert(self.code.items.len == self.spans.items.len);
    if (mi.oom) self.oom = true;
    return mi;
}

pub fn expand_frozen_goal(
    self: *Compiler,
    node: NodeId,
    env: u32,
) error{OutOfMemory}!?ModelEnv.Expansion {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    const mark = self.env.mark_scratch();
    const exp = self.env.expand_goal(node, env) catch |err| {
        self.env.restore_scratch_env(mark);
        return ir_common.null_unless_oom(ModelEnv.Expansion, err);
    };
    if (exp) |ex| {
        if (ex.env < self.env.cells_frozen) return ex;
    }
    self.env.restore_scratch_env(mark);
    return null;
}

pub fn compile_guard_prefix(self: *Compiler, root: NodeId, root_env: u32) error{OutOfMemory}!u32 {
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
            while (k > 0) : (sp += 1) {
                k -= 1;
                stack[sp] = .{ .node = args[k], .env = cur.env };
            }
            continue;
        }
        if (e == .label) {
            stack[sp] = .{ .node = e.label.body, .env = cur.env };
            sp += 1;
            continue;
        }
        if (e == .ident or e == .apply) {
            if (try self.expand_frozen_goal(cur.node, cur.env)) |ex| {
                stack[sp] = .{ .node = ex.node, .env = ex.env };
                sp += 1;
                continue;
            }
        }
        const mi = self.note_mask(MaskAnalyzer.analyze(self.env, cur.node, cur.env, true));
        if (!mi.closed or !mi.parallel_safe or mi.write != 0 or mi.read_nxt != 0) break;
        if (e == .op) switch (e.op.kind) {
            .unchanged, .or_op, .disj_list, .box_act, .angle_act => break,
            else => {},
        };
        guards[gcount] = cur;
        gcount += 1;
    }
    if (gcount == 0) return invalid_pc;
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    var need_lt = self.has_local_thunks(root_env);
    for (guards[0..gcount]) |g| {
        if (self.has_local_thunks(g.env)) need_lt = true;
    }
    const has_hdr = try self.begin_unit_top_cache_flags(false, need_lt, guards[0].node);
    const pbase = self.patches.items.len;
    for (guards[0..gcount], 0..) |g, i| {
        try self.compile_subexpr(g.node, g.env, false);
        if (self.aborted) return rollback_checked(self);
        if (i + 1 < gcount) {
            const jpc = try self.emit(.{ .op = .jmp_false_keep }, g.node);
            try self.patches.append(self.gpa, jpc);
        }
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(pbase);
    try self.finish_unit_top_cache(entry, has_hdr, guards[gcount - 1].node);
    if (self.aborted) return rollback_checked(self);
    _ = try self.emit(.{ .op = .ret_bool }, guards[gcount - 1].node);
    return if (self.aborted) try rollback_checked(self) else entry;
}

/// Clears every per-unit scratch list and cursor shared by `reset_unit` and `rollback_unit`.
pub fn clear_unit_scratch(self: *Compiler) void {
    assert(self.code.items.len == self.spans.items.len);
    inline for (.{
        &self.tasks,       &self.binds,           &self.patches,           &self.thunk_patches,
        &self.flat_bounds, &self.qf_ctxs,         &self.ff_ctxs,           &self.sfp_ctxs,
        &self.unroll_ctxs, &self.beta_ctxs,       &self.ho_ctxs,           &self.hf_ctxs,
        &self.rf_ctxs,     &self.qh_ctxs,         &self.op_ctxs,           &self.mf_ctxs,
        &self.cf_ctxs,     &self.flat_except_ups, &self.flat_except_paths, &self.ev_ctxs,
    }) |list| list.clearRetainingCapacity();
    self.next_local = 0;
    self.max_unit_local = 0;
    self.inst_cache_len = 0;
    self.inst_cache_enabled = false;
    self.env_thunk_len = 0;
    self.choose_hoist_node = invalid;
    self.choose_hoist_slot = invalid_u16;
    self.choose_hoist_pc = invalid_pc;
    self.env_thunk_enabled = false;
    self.inline_depth = 0;
    assert(self.tasks.items.len == 0);
}

pub fn reset_unit(self: *Compiler, allow_nxt: bool, is_action: bool) void {
    assert(self.code.items.len == self.spans.items.len);
    self.clear_unit_scratch();
    self.aborted = false;
    self.assigned_mask = 0;
    self.all_assigned = true;
    self.allow_nxt_reads = allow_nxt;
    self.is_action_unit = is_action;
    self.unit_code_start = self.code.items.len;
    self.unit_dead_start = self.dead_ranges.items.len;
    assert(self.tasks.items.len == 0);
}

pub fn rollback_unit(self: *Compiler) u32 {
    assert(self.unit_code_start <= self.code.items.len);
    self.code.shrinkRetainingCapacity(self.unit_code_start);
    self.spans.shrinkRetainingCapacity(self.unit_code_start);
    self.dead_ranges.shrinkRetainingCapacity(self.unit_dead_start);
    self.clear_unit_scratch();
    self.is_action_unit = false;
    assert(self.code.items.len == self.spans.items.len);
    return invalid_pc;
}

pub fn top_local_len(self: *const Compiler) usize {
    assert(self.inst_cache_len <= max_inst_cache);
    assert(self.env_thunk_len <= max_env_thunks);
    return @as(usize, self.inst_cache_len) + self.env_thunk_len;
}

pub fn has_local_thunks(self: *const Compiler, env0: u32) bool {
    assert(env0 < self.env.cells.items.len);
    assert(self.env.frozen);
    var cur = env0;
    var hops: u32 = 0;
    while (cur != invalid and hops < 64) : (hops += 1) {
        const c = self.env.cells.items[cur];
        if (c.kind == .let_val or c.kind == .thunk) return true;
        if (c.kind == .root) return false;
        cur = c.next;
    }
    return false;
}

pub fn begin_unit_top_cache(self: *Compiler, root_env: u32, span: NodeId) error{OutOfMemory}!bool {
    assert(root_env < self.env.cells.items.len);
    assert(span != invalid);
    var is_inst = self.env.scopes.items[self.env.scope_of(root_env)].inst != invalid;
    if (!is_inst and !self.is_action_unit) {
        for (self.env.scopes.items) |sc| {
            if (sc.inst != invalid) {
                is_inst = true;
                break;
            }
        }
    }
    const has_lt = self.has_local_thunks(root_env) or
        (self.is_action_unit and self.has_set_def_thunks);
    return self.begin_unit_top_cache_flags(is_inst, has_lt, span);
}

pub fn begin_unit_top_cache_flags(
    self: *Compiler,
    is_inst: bool,
    has_lt: bool,
    span: NodeId,
) error{OutOfMemory}!bool {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    if (!is_inst and !has_lt) return false;
    _ = try self.emit(.{ .op = .clear_locals, .a = 0, .b = 0 }, span);
    self.inst_cache_enabled = is_inst;
    self.env_thunk_enabled = has_lt;
    return true;
}

pub fn finish_unit_top_cache(
    self: *Compiler,
    entry: u32,
    has_hdr: bool,
    span: NodeId,
) error{OutOfMemory}!void {
    assert(entry <= self.code.items.len);
    assert(span != invalid);
    if (self.env_thunk_len > 0) {
        const jpc = try self.emit(.{ .op = .jmp }, span);
        var idx: usize = 0;
        while (idx < self.env_thunk_len and !self.aborted) : (idx += 1) {
            const next_l = @max(self.next_local, self.max_unit_local);
            if (@as(usize, next_l) + self.top_local_len() > max_unit_locals) {
                self.aborted = true;
                return;
            }
            self.next_local = next_l;
            self.env_thunks[idx].pc = self.rel_pc();
            const et = self.env_thunks[idx];
            try self.push_task(.{ .kind = .finish_thunk_ret, .node = span, .slot = et.slot });
            try self.push_expr_lazy(et.node, et.env, false, false, 0);
            try self.run_tasks();
        }
        if (self.aborted) return;
        self.code.items[jpc].a = self.rel_pc();
        for (self.thunk_patches.items) |p| {
            for (self.env_thunks[0..self.env_thunk_len]) |et| {
                if (et.slot == p.slot) {
                    assert(et.pc != none);
                    self.code.items[p.pc].b = @intCast(et.pc);
                    break;
                }
            }
        }
        self.thunk_patches.clearRetainingCapacity();
    }
    if (has_hdr) {
        const top_len: u16 = @intCast(self.top_local_len());
        if (top_len > 0) {
            self.code.items[entry].a = @intCast(max_unit_locals - top_len);
            self.code.items[entry].b = top_len;
        }
    }
}

pub fn rel_pc(self: *const Compiler) u16 {
    assert(self.code.items.len >= self.unit_code_start);
    const off = self.code.items.len - self.unit_code_start;
    assert(off <= max_code_per_unit);
    return @intCast(off);
}

pub fn alloc_locals(self: *Compiler, count: u16) ?u16 {
    assert(count > 0);
    assert(self.next_local <= max_unit_locals);
    if (@as(usize, self.next_local) + count + self.top_local_len() > max_unit_locals) {
        self.aborted = true;
        return null;
    }
    const base = self.next_local;
    self.next_local += count;
    self.max_unit_local = @max(self.max_unit_local, self.next_local);
    return base;
}

pub fn alloc_top_local_slot(self: *Compiler) ?u16 {
    assert(self.next_local <= max_unit_locals);
    assert(self.max_unit_local <= max_unit_locals);
    const used = @as(usize, @max(self.next_local, self.max_unit_local));
    const top = self.top_local_len();
    if (used + top + 1 > max_unit_locals) return null;
    return @intCast(max_unit_locals - 1 - top);
}

pub fn alloc_inst_cache_slot(self: *Compiler, node: NodeId, env_id: u32, primed: bool) ?u16 {
    assert(node != invalid);
    assert(self.inst_cache_len <= max_inst_cache);
    for (self.inst_cache[0..self.inst_cache_len]) |e| {
        if (e.node == node and e.env == env_id and e.primed == primed) return e.slot;
    }
    if (self.inst_cache_len >= max_inst_cache) return null;
    const slot = self.alloc_top_local_slot() orelse return null;
    self.inst_cache[self.inst_cache_len] = .{
        .node = node,
        .env = env_id,
        .primed = primed,
        .slot = slot,
    };
    self.inst_cache_len += 1;
    return slot;
}

pub fn alloc_env_thunk_slot(self: *Compiler, cell: u32, node: NodeId, env_id: u32) ?u16 {
    assert(node != invalid);
    assert(self.env_thunk_len <= max_env_thunks);
    for (self.env_thunks[0..self.env_thunk_len]) |e| {
        if (e.cell == cell) return e.slot;
    }
    if (self.env_thunk_len >= max_env_thunks) return null;
    const slot = self.alloc_top_local_slot() orelse return null;
    self.env_thunks[self.env_thunk_len] = .{
        .cell = cell,
        .node = node,
        .env = env_id,
        .slot = slot,
    };
    self.env_thunk_len += 1;
    return slot;
}

pub fn release_locals(self: *Compiler, saved: u16) void {
    assert(saved <= self.next_local);
    assert(self.next_local <= max_unit_locals);
    self.next_local = saved;
}

pub fn emit(self: *Compiler, inst: Inst, span: NodeId) error{OutOfMemory}!u32 {
    assert(self.code.items.len == self.spans.items.len);
    assert(span != invalid);
    if (self.oom) return error.OutOfMemory;
    if (self.code.items.len >= invalid_pc - 2 or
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

pub fn intern_u16_key(
    self: *Compiler,
    T: type,
    list: *std.ArrayList(T),
    val: T,
) error{OutOfMemory}!?u16 {
    assert(self.code.items.len == self.spans.items.len);
    assert(list.items.len <= std.math.maxInt(u16));
    for (list.items, 0..) |cur, idx| {
        if (cur == val) return @intCast(idx);
    }
    if (list.items.len >= std.math.maxInt(u16)) {
        self.aborted = true;
        return null;
    }
    const idx: u16 = @intCast(list.items.len);
    try list.append(self.gpa, val);
    return idx;
}

pub fn intern_const(self: *Compiler, v: ValueId) error{OutOfMemory}!?u16 {
    assert(v != none);
    assert(self.env.pool.consistent());
    const p = self.env.pool.promote(v) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.aborted = true;
            return null;
        },
    };
    return self.intern_u16_key(ValueId, &self.consts, p);
}

pub fn intern_def_key(self: *Compiler, key: u64) error{OutOfMemory}!?u16 {
    return self.intern_u16_key(u64, &self.def_keys, key);
}

pub fn intern_field(self: *Compiler, s: StrId) error{OutOfMemory}!?u16 {
    assert(s != invalid);
    return self.intern_u16_key(StrId, &self.field_names, s);
}

pub inline fn emit_op(self: *Compiler, op: Op, span: NodeId) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op }, span);
}

pub inline fn emit_loc(self: *Compiler, op: Op, a: u16, span: NodeId) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op, .a = a }, span);
}

pub inline fn emit_fa(
    self: *Compiler,
    op: Op,
    flags: u8,
    a: u16,
    span: NodeId,
) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op, .flags = flags, .a = a }, span);
}

pub inline fn emit_ab(
    self: *Compiler,
    op: Op,
    a: u16,
    b: u16,
    span: NodeId,
) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op, .a = a, .b = b }, span);
}

pub inline fn slice_exc_ups(self: *const Compiler, r: ast.RangeSlice) []const ast.ExceptUpdate {
    assert(self.env.frozen);
    return AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, r);
}

pub inline fn slice_exc_paths(self: *const Compiler, r: ast.RangeSlice) []const ast.ExceptPathElem {
    assert(self.env.frozen);
    return AstStore.get_slice(ast.ExceptPathElem, &self.env.store.except_paths, r);
}

pub inline fn emit_seq(self: *Compiler, insts: []const Inst, span: NodeId) error{OutOfMemory}!void {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    for (insts) |inst| _ = try self.emit(inst, span);
}

pub inline fn patch_a(self: *Compiler, pc: u32) void {
    assert(pc < self.code.items.len);
    assert(self.code.items.len >= self.unit_code_start);
    self.code.items[pc].a = self.rel_pc();
}

pub inline fn patch_b(self: *Compiler, pc: u32) void {
    assert(pc < self.code.items.len);
    assert(self.code.items.len >= self.unit_code_start);
    self.code.items[pc].b = self.rel_pc();
}

pub fn push_apply_cleanup(self: *Compiler, bbase: u32) error{OutOfMemory}!void {
    assert(bbase <= self.binds.items.len);
    assert(self.inline_depth < max_inline_depth);
    self.inline_depth += 1;
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
}

pub fn pop_ctx_task(self: *Compiler, list: anytype, ci: usize, saved: ?u16) void {
    assert(ci + 1 == list.items.len);
    assert(self.tasks.items.len > 0);
    if (saved) |s| self.release_locals(s);
    _ = list.pop();
    _ = self.tasks.pop();
}

pub fn push_task_set_arg(
    self: *Compiler,
    ti: usize,
    next_step: u16,
    t: Task,
    set_node: NodeId,
    enum_const: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(set_node != invalid);
    self.tasks.items[ti].step = next_step;
    const dom = self.unwrap_domain_arg(set_node);
    try self.push_child(t, .{
        .kind = .expr,
        .node = dom orelse set_node,
        .lazy = dom != null,
        .enum_const_set = enum_const and dom == null,
    });
}
