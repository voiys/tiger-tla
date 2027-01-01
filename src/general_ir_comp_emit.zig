//! CoreIR accessors, unit scratch management, local slot allocation and instruction emission.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const intern = @import("intern.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const ExprTag = core_ir.ExprTag;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const Inst = ir_types.Inst;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;
const none = value.none;
const max_code_per_unit = ir_common.max_code_per_unit;
const max_inline_depth = ir_common.max_inline_depth;
const max_unit_locals = ir_common.max_unit_locals;

pub inline fn ir(self: *const Compiler) *const core_ir.CoreIr {
    assert(self.model.var_names.len == self.model.var_count);
    assert(self.model.ir.tags.len == self.model.ir.meta.len);
    return &self.model.ir;
}

pub inline fn tag_of(self: *const Compiler, e: ExprId) ExprTag {
    const ci = self.ir();
    assert(e < ci.tags.len);
    return ci.tags[e];
}

pub inline fn op_of(self: *const Compiler, e: ExprId) CoreOp {
    const ci = self.ir();
    assert(e < ci.tags.len);
    return ci.op_of(e);
}

pub inline fn ids_of(self: *const Compiler, e: ExprId) []const ExprId {
    const ci = self.ir();
    assert(e < ci.tags.len);
    return ci.ids_slice(ci.b[e], ci.c[e]);
}

pub inline fn fields_of(self: *const Compiler, e: ExprId) []const core_ir.CoreField {
    const ci = self.ir();
    assert(e < ci.tags.len);
    return ci.fields_slice(ci.a[e], ci.b[e]);
}

pub inline fn syms_of(self: *const Compiler, start: u32, len: u32) []const SymId {
    const ci = self.ir();
    assert(@as(usize, start) + len <= ci.extra_syms.len);
    return ci.syms_slice(start, len);
}

pub inline fn sym_info(self: *const Compiler, s: SymId) core_ir.SymInfo {
    const ci = self.ir();
    assert(s < ci.syms.len);
    return ci.syms[s];
}

pub inline fn def_of(self: *const Compiler, def_idx: u32) core_ir.CoreDef {
    assert(def_idx < self.model.defs.len);
    assert(self.model.ir.tags.len == self.model.ir.meta.len);
    return self.model.defs[def_idx];
}

pub inline fn def_params(self: *const Compiler, def_idx: u32) []const SymId {
    const d = self.def_of(def_idx);
    assert(@as(usize, d.params.start) + d.params.len <= self.model.ir.extra_syms.len);
    return self.syms_of(d.params.start, d.params.len);
}

pub fn resolve_const_val(self: *Compiler, ci_idx: u32) error{OutOfMemory}!?ValueId {
    const c_ir = self.ir();
    assert(ci_idx < c_ir.consts.len);
    assert(self.pool.consistent());
    if (self.const_cache.len > 0 and self.const_cache[ci_idx] != none) {
        return self.const_cache[ci_idx];
    }
    const cp = c_ir.const_pool orelse return c_ir.consts[ci_idx];
    if (cp == self.pool) return c_ir.consts[ci_idx];
    const copied = core_ir_const.copy_value_into(
        self.gpa,
        self.pool,
        cp,
        c_ir.consts[ci_idx],
    ) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Unsupported, error.EvalFailed => null,
    };
    const prom = self.pool.promote(copied) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.pool.err_msg.clearRetainingCapacity();
            return null;
        },
    };
    if (self.const_cache.len > 0) self.const_cache[ci_idx] = prom;
    return prom;
}

pub fn clear_unit_scratch(self: *Compiler) void {
    assert(self.code.items.len == self.spans.items.len);
    inline for (.{
        &self.tasks,   &self.binds,       &self.patches,     &self.thunk_patches,
        &self.qf_ctxs, &self.ff_ctxs,     &self.unroll_ctxs, &self.beta_ctxs,
        &self.ho_ctxs, &self.hf_ctxs,     &self.rf_ctxs,     &self.qh_ctxs,
        &self.op_ctxs, &self.mf_ctxs,     &self.sfp_ctxs,    &self.cf_ctxs,
        &self.uc_ctxs, &self.flat_except, &self.ev_ctxs,
    }) |list| list.clearRetainingCapacity();
    self.next_local = 0;
    self.max_unit_local = 0;
    self.def_thunk_len = 0;
    self.def_thunk_enabled = false;
    self.choose_hoist_expr = invalid;
    self.choose_hoist_slot = ir_types.invalid_u16;
    self.choose_hoist_pc = invalid_pc;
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

pub fn rollback_checked(self: *Compiler) error{OutOfMemory}!u32 {
    assert(self.unit_code_start <= self.code.items.len);
    assert(self.code.items.len == self.spans.items.len);
    if (self.oom) return error.OutOfMemory;
    return self.rollback_unit();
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
    if (@as(usize, self.next_local) + count + self.def_thunk_len > max_unit_locals) {
        self.aborted = true;
        return null;
    }
    const base = self.next_local;
    self.next_local += count;
    self.max_unit_local = @max(self.max_unit_local, self.next_local);
    return base;
}

pub fn alloc_def_thunk_slot(self: *Compiler, def_idx: u32, expr: ExprId) ?u16 {
    assert(def_idx < self.model.defs.len);
    assert(expr < self.ir().tags.len);
    for (self.def_thunks[0..self.def_thunk_len]) |dt| {
        if (dt.def_idx == def_idx) return dt.slot;
    }
    if (self.def_thunk_len >= ir_common.max_env_thunks) return null;
    const used = @as(usize, @max(self.next_local, self.max_unit_local));
    if (used + self.def_thunk_len + 1 > max_unit_locals) return null;
    const slot: u16 = @intCast(max_unit_locals - 1 - self.def_thunk_len);
    self.def_thunks[self.def_thunk_len] = .{
        .def_idx = def_idx,
        .expr = expr,
        .slot = slot,
    };
    self.def_thunk_len += 1;
    return slot;
}

pub fn begin_unit_top_cache(self: *Compiler, span: ExprId) error{OutOfMemory}!bool {
    assert(span < self.ir().tags.len);
    if (!self.is_action_unit or !self.has_set_def_thunks) return false;
    _ = try self.emit(.{ .op = .clear_locals, .a = 0, .b = 0 }, span);
    self.def_thunk_enabled = true;
    return true;
}

pub fn finish_unit_top_cache(
    self: *Compiler,
    entry: u32,
    has_hdr: bool,
    span: ExprId,
) error{OutOfMemory}!void {
    assert(entry <= self.code.items.len);
    assert(span < self.ir().tags.len);
    if (self.def_thunk_len > 0) {
        const jpc = try self.emit(.{ .op = .jmp }, span);
        var idx: usize = 0;
        while (idx < self.def_thunk_len and !self.aborted) : (idx += 1) {
            const next_l = @max(self.next_local, self.max_unit_local);
            if (@as(usize, next_l) + self.def_thunk_len > max_unit_locals) {
                self.aborted = true;
                return;
            }
            self.next_local = next_l;
            self.def_thunks[idx].pc = self.rel_pc();
            const dt = self.def_thunks[idx];
            try self.push_task(.{ .kind = .finish_thunk_ret, .expr = span, .slot = dt.slot });
            try self.push_expr_lazy(dt.expr, false, false, 0);
            try self.run_tasks();
        }
        if (self.aborted) return;
        self.code.items[jpc].a = self.rel_pc();
        for (self.thunk_patches.items) |p| {
            for (self.def_thunks[0..self.def_thunk_len]) |dt| {
                if (dt.slot == p.slot) {
                    assert(dt.pc != invalid_pc);
                    self.code.items[p.pc].b = @intCast(dt.pc);
                    break;
                }
            }
        }
        self.thunk_patches.clearRetainingCapacity();
    }
    if (has_hdr and self.def_thunk_len > 0) {
        const top_len: u16 = self.def_thunk_len;
        self.code.items[entry].a = @intCast(max_unit_locals - top_len);
        self.code.items[entry].b = top_len;
    }
}

pub fn release_locals(self: *Compiler, saved: u16) void {
    assert(saved <= self.next_local);
    assert(self.next_local <= max_unit_locals);
    self.next_local = saved;
}

pub fn ast_span_of(self: *const Compiler, expr: u32) u32 {
    if (self.origins.len == 0) return expr;
    if (expr < self.origins.len) {
        const n = self.origins[expr].node;
        if (n != invalid) return n;
    }
    return 0;
}

pub fn emit(self: *Compiler, inst: Inst, span: u32) error{OutOfMemory}!u32 {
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
    try self.spans.append(self.gpa, ast_span_of(self, span));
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
    assert(self.pool.consistent());
    const p = self.pool.promote(v) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.pool.err_msg.clearRetainingCapacity();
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

pub inline fn emit_op(self: *Compiler, op: Op, span: u32) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op }, span);
}

pub inline fn emit_loc(self: *Compiler, op: Op, a: u16, span: u32) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op, .a = a }, span);
}

pub inline fn emit_fa(
    self: *Compiler,
    op: Op,
    flags: u8,
    a: u16,
    span: u32,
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
    span: u32,
) error{OutOfMemory}!u32 {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    return self.emit(.{ .op = op, .a = a, .b = b }, span);
}

pub inline fn emit_seq(self: *Compiler, insts: []const Inst, span: u32) error{OutOfMemory}!void {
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

pub fn compile_guard_prefix(self: *Compiler, root: ExprId) error{OutOfMemory}!u32 {
    assert(root < self.ir().tags.len);
    assert(self.code.items.len == self.spans.items.len);
    var guards: [16]ExprId = undefined;
    var gcount: usize = 0;
    var stack: [32]ExprId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var hops: u32 = 0;
    while (sp > 0 and gcount < guards.len and hops < 64) : (hops += 1) {
        sp -= 1;
        const cur = stack[sp];
        if (self.tag_of(cur) == .op and self.op_of(cur) == .and_) {
            const args = self.ids_of(cur);
            if (sp + args.len > stack.len) break;
            var k = args.len;
            while (k > 0) : (sp += 1) {
                k -= 1;
                stack[sp] = args[k];
            }
            continue;
        }
        const mi = self.analyze_mask(cur, true);
        if (!mi.closed or !mi.parallel_safe or mi.write != 0 or mi.read_nxt != 0) break;
        if (self.tag_of(cur) == .op) switch (self.op_of(cur)) {
            .or_, .box_act, .angle_act => break,
            else => {},
        };
        guards[gcount] = cur;
        gcount += 1;
    }
    if (gcount == 0) return invalid_pc;
    self.reset_unit(false, false);
    const entry: u32 = @intCast(self.code.items.len);
    const has_hdr = try self.begin_unit_top_cache(guards[0]);
    const pbase = self.patches.items.len;
    for (guards[0..gcount], 0..) |g, i| {
        try self.compile_subexpr(g, false);
        if (self.aborted) return rollback_checked(self);
        if (i + 1 < gcount) {
            const jpc = try self.emit(.{ .op = .jmp_false_keep }, g);
            try self.patches.append(self.gpa, jpc);
        }
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(pbase);
    try self.finish_unit_top_cache(entry, has_hdr, guards[gcount - 1]);
    if (self.aborted) return rollback_checked(self);
    _ = try self.emit(.{ .op = .ret_bool }, guards[gcount - 1]);
    return if (self.aborted) try rollback_checked(self) else entry;
}

pub fn push_task_set_arg(
    self: *Compiler,
    ti: usize,
    next_step: u16,
    t: ir_comp_ctx.Task,
    set_expr: ExprId,
    enum_const: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(set_expr < self.ir().tags.len);
    self.tasks.items[ti].step = next_step;
    const is_dom = self.tag_of(set_expr) == .op and self.op_of(set_expr) == .domain and
        self.ids_of(set_expr).len == 1;
    try self.push_child(t, .{
        .kind = .expr,
        .expr = if (is_dom) self.ids_of(set_expr)[0] else set_expr,
        .lazy = is_dom,
        .enum_const_set = enum_const and !is_dom,
    });
}
