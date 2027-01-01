//! Pure left-to-right CoreIR guard extractor and read-only runtime NES evaluator for POR.
//!
//! Extracts primitive guard prefixes from each closed action (inlining constant-arg `op_call`s
//! and unrolling small constant `\A` guards) and precomputes exact `nes_writers: ActSet` per
//! guard atom. Runtime evaluation is allocation-free, pool-read-only, and thread-safe.
//! Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const por_const = @import("por_const.zig");
const por_domains = @import("por_domains.zig");
const por_inductive_vis = @import("por_inductive_vis.zig");
const por_types = @import("por_types.zig");

const Allocator = std.mem.Allocator;
const Oom = error{OutOfMemory};
const max_unroll_forall: usize = 16;
const max_or_branches: usize = 8;

const ActSet = por_const.ActSet;
const ActionGuards = por_types.ActionGuards;
const ActionMask = por_types.ActionMask;
const ConstArena = por_const.ConstArena;
const ConstBind = por_inductive_vis.ConstBind;
const CoreOp = core_ir.CoreOp;
const EvalCtx = por_domains.EvalCtx;
const ExprId = core_ir.ExprId;
const GuardBranch = por_types.GuardBranch;
const GuardOp = por_types.GuardOp;
const PinsGroup = core_ir.PinsGroup;
const PorGuardAtom = por_types.PorGuardAtom;
const SlotTable = por_types.SlotTable;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const eval_const_set = por_domains.eval_const_set;
const eval_with_binds = por_inductive_vis.eval_with_binds;
const invalid = core_ir.invalid_id;
const max_inline_depth = por_types.max_inline_depth;
const max_por_slots = por_types.max_por_slots;
const none = value.none;
const state_var_with_phase = por_domains.state_var_with_phase;

pub const GuardBuildOut = struct {
    consts: ConstArena = .empty,
    atoms: []const PorGuardAtom = &.{},
    branches: []const GuardBranch = &.{},
    action_guards: []const ActionGuards = &.{},

    pub fn deinit(self: *GuardBuildOut, gpa: Allocator) void {
        assert(self.branches.len <= self.atoms.len + 256);
        assert(self.action_guards.len <= por_types.max_por_actions);
        self.consts.deinit(gpa);
        if (self.atoms.len > 0) gpa.free(self.atoms);
        if (self.branches.len > 0) gpa.free(self.branches);
        if (self.action_guards.len > 0) gpa.free(self.action_guards);
        self.* = .{};
    }
};

const Extractor = struct {
    gpa: Allocator,
    ec: EvalCtx,
    slots: *const SlotTable,
    masks: []const ActionMask,
    writers_of_slot: *const [max_por_slots]ActSet,
    non_closed: ActSet,
    consts: ConstArena = .empty,
    atoms: std.ArrayList(PorGuardAtom) = .empty,
    branches: std.ArrayList(GuardBranch) = .empty,

    fn deinit(self: *Extractor) void {
        assert(self.masks.len <= por_types.max_por_actions);
        assert(self.slots.total_slots <= max_por_slots);
        self.consts.deinit(self.gpa);
        self.atoms.deinit(self.gpa);
        self.branches.deinit(self.gpa);
    }

    fn writers_for_mask(self: *const Extractor, mask: u128) ActSet {
        assert(self.slots.total_slots <= max_por_slots);
        assert(mask != 0);
        var out = self.non_closed;
        var m = mask;
        while (m != 0) {
            const bit: u7 = @intCast(@ctz(m));
            m &= m - 1;
            out.union_with(self.writers_of_slot[bit]);
        }
        return out;
    }

    /// Computes exact NES writers for `C \in v`: all non-append writers of `v`, plus any
    /// append-writer of `v` whose constant appended set can contain `C` (or overflowed).
    fn writers_for_const_in_var(self: *const Extractor, vi: u32, elem_v: ValueId) Oom!ActSet {
        assert(vi < self.slots.n_vars);
        assert(elem_v != none);
        var out = self.non_closed;
        const vmask = self.slots.var_all_mask[vi];
        const vbit = @as(u64, 1) << @intCast(vi);
        const err_len = self.ec.pool.err_msg.items.len;
        defer self.ec.pool.restore_err_len(err_len);
        for (self.masks, 0..) |m, ai| {
            if ((m.write & vmask) == 0) continue;
            if ((m.append_write & vmask) == 0 or (m.append_const_overflow & vbit) != 0) {
                out.set(@intCast(ai));
                continue;
            }
            var found_entry = false;
            var may_contain = false;
            for (0..m.append_const_count) |k| {
                const ac = m.append_consts[k];
                if (ac.var_idx != vi) continue;
                found_entry = true;
                const hit = self.ec.pool.contains(ac.elem_set, elem_v) catch |err|
                    return if (err == error.OutOfMemory) error.OutOfMemory else {
                        may_contain = true;
                        break;
                    };
                if (hit) {
                    may_contain = true;
                    break;
                }
            }
            if (!found_entry or may_contain) out.set(@intCast(ai));
        }
        return out;
    }

    fn eval_bound_leaf(self: *const Extractor, id: ExprId, binds: []const ConstBind) Oom!?ValueId {
        const ir = &self.ec.model.ir;
        assert(id < ir.tags.len);
        assert(binds.len <= 16);
        if (ir.tags[id] == .local_ref) {
            const sym = ir.a[id];
            var k = binds.len;
            while (k > 0) {
                k -= 1;
                if (binds[k].sym == sym) return binds[k].val;
            }
            return null;
        }
        if (ir.tags[id] == .record) {
            const fds = ir.fields_slice(ir.a[id], ir.b[id]);
            if (fds.len > 16) return null;
            var names: [16]StrId = undefined;
            var vs: [16]ValueId = undefined;
            for (fds, 0..) |fd, i| {
                names[i] = fd.name;
                vs[i] = (try eval_with_binds(self.ec, fd.expr, binds)) orelse return null;
            }
            return try por_domains.soft_val(
                self.ec.pool,
                self.ec.pool.mk_record(names[0..fds.len], vs[0..fds.len]),
            );
        }
        return try eval_with_binds(self.ec, id, binds);
    }

    fn extract_action(self: *Extractor, root: ExprId) Oom!ActionGuards {
        const ir = &self.ec.model.ir;
        assert(root < ir.tags.len);
        assert(self.ec.pool.consistent());
        var binds: [16]ConstBind = undefined;
        var nb: usize = 0;
        var cur = root;
        var depth: u8 = 0;
        while (ir.tags[cur] == .op_call and depth < max_inline_depth) : (depth += 1) {
            const next = (try self.inline_call_binds(cur, &binds, &nb)) orelse break;
            cur = next;
        }
        const bstart: u32 = @intCast(self.branches.items.len);
        if (ir.tags[cur] == .op and ir.op_of(cur) == .or_) {
            const bargs = ir.ids_slice(ir.b[cur], ir.c[cur]);
            if (bargs.len == 0 or bargs.len > max_or_branches) return .{};
            for (bargs) |ba| {
                const astart: u32 = @intCast(self.atoms.items.len);
                try self.extract_conj_prefix(ba, binds[0..nb], depth);
                const alen = self.atoms.items.len - astart;
                if (alen == 0) {
                    self.branches.shrinkRetainingCapacity(bstart);
                    return .{};
                }
                try self.branches.append(self.gpa, .{
                    .atom_start = astart,
                    .atom_len = @intCast(alen),
                });
            }
            return .{
                .branch_start = bstart,
                .branch_len = @intCast(self.branches.items.len - bstart),
                .has_guards = true,
            };
        }
        const astart: u32 = @intCast(self.atoms.items.len);
        try self.extract_conj_prefix(cur, binds[0..nb], depth);
        const alen = self.atoms.items.len - astart;
        if (alen == 0) return .{};
        try self.branches.append(self.gpa, .{
            .atom_start = astart,
            .atom_len = @intCast(alen),
        });
        return .{ .branch_start = bstart, .branch_len = 1, .has_guards = true };
    }

    fn inline_call_binds(
        self: *const Extractor,
        call_id: ExprId,
        binds: *[16]ConstBind,
        nb: *usize,
    ) Oom!?ExprId {
        const ir = &self.ec.model.ir;
        assert(ir.tags[call_id] == .op_call);
        assert(nb.* <= binds.len);
        const sinfo = ir.syms[ir.a[call_id]];
        if (sinfo.def_idx == invalid or sinfo.def_idx >= self.ec.model.defs.len) return null;
        const def = self.ec.model.defs[sinfo.def_idx];
        const prms = ir.syms_slice(def.params.start, def.params.len);
        const args = ir.ids_slice(ir.b[call_id], ir.c[call_id]);
        if (def.is_recursive or def.impure or prms.len != args.len or nb.* + prms.len > binds.len) {
            return null;
        }
        const saved = nb.*;
        for (prms, args) |prm, arg| {
            const cv = (try self.eval_bound_leaf(arg, binds[0..saved])) orelse {
                nb.* = saved;
                return null;
            };
            binds[nb.*] = .{ .sym = prm, .val = cv };
            nb.* += 1;
        }
        return def.body;
    }

    fn extract_conj_prefix(
        self: *Extractor,
        root: ExprId,
        init_binds: []const ConstBind,
        init_depth: u8,
    ) Oom!void {
        const ir = &self.ec.model.ir;
        assert(root < ir.tags.len);
        assert(init_binds.len <= 16);
        const Item = union(enum) {
            expr: struct { id: ExprId, depth: u8 },
            pop_binds: usize,
        };
        var binds: [16]ConstBind = undefined;
        @memcpy(binds[0..init_binds.len], init_binds);
        var nb: usize = init_binds.len;
        var work: [64]Item = undefined;
        var wsp: usize = 1;
        work[0] = .{ .expr = .{ .id = root, .depth = init_depth } };
        var steps: u32 = 0;
        while (wsp > 0 and steps < 128) : (steps += 1) {
            wsp -= 1;
            switch (work[wsp]) {
                .pop_binds => |saved| nb = saved,
                .expr => |ex| {
                    const cont = try self.step_conj_item(ex.id, ex.depth, &binds, &nb, &work, &wsp);
                    if (!cont) return;
                },
            }
        }
    }

    fn step_conj_item(
        self: *Extractor,
        id: ExprId,
        depth: u8,
        binds: *[16]ConstBind,
        nb: *usize,
        work: anytype,
        wsp: *usize,
    ) Oom!bool {
        const ir = &self.ec.model.ir;
        assert(id < ir.tags.len);
        assert(wsp.* <= work.len);
        switch (ir.tags[id]) {
            .bool_lit => return ir.a[id] != 0,
            .op_call => {
                if (depth >= max_inline_depth or wsp.* + 2 > work.len) return false;
                const saved = nb.*;
                const body = (try self.inline_call_binds(id, binds, nb)) orelse return false;
                work[wsp.*] = .{ .pop_binds = saved };
                work[wsp.* + 1] = .{ .expr = .{ .id = body, .depth = depth + 1 } };
                wsp.* += 2;
                return true;
            },
            .quant_all => return try self.unroll_forall_guard(id, depth, binds, nb, work, wsp),
            .op => {
                const op = ir.op_of(id);
                const args = ir.ids_slice(ir.b[id], ir.c[id]);
                if (op == .and_) {
                    if (wsp.* + args.len > work.len) return false;
                    var k = args.len;
                    while (k > 0) {
                        k -= 1;
                        work[wsp.*] = .{ .expr = .{ .id = args[k], .depth = depth } };
                        wsp.* += 1;
                    }
                    return true;
                }
                return try self.try_extract_atom(op, args, binds[0..nb.*]);
            },
            else => return false,
        }
    }

    fn unroll_forall_guard(
        self: *Extractor,
        id: ExprId,
        depth: u8,
        binds: *[16]ConstBind,
        nb: *usize,
        work: anytype,
        wsp: *usize,
    ) Oom!bool {
        const ir = &self.ec.model.ir;
        assert(ir.tags[id] == .quant_all);
        assert(wsp.* <= work.len);
        if (depth >= max_inline_depth or nb.* >= binds.len) return false;
        const dom = (try eval_const_set(self.ec, ir.b[id])) orelse return false;
        const dt = self.ec.pool.tag(dom);
        if (dt == .fcn_set or dt == .subset or dt == .rec_set or dt == .cross) return false;
        const err_len = self.ec.pool.err_msg.items.len;
        defer self.ec.pool.restore_err_len(err_len);
        const es = self.ec.pool.elems(dom) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        const cnt = self.ec.pool.elem_count(es);
        if (cnt == 0 or cnt > max_unroll_forall) return false;
        const sym = ir.a[id];
        const body = ir.c[id];
        const saved = nb.*;
        for (0..cnt) |i| {
            binds[saved] = .{ .sym = sym, .val = self.ec.pool.elem_at(es, @intCast(i)) };
            nb.* = saved + 1;
            if (ir.tags[body] != .op) {
                nb.* = saved;
                return false;
            }
            const op = ir.op_of(body);
            const args = ir.ids_slice(ir.b[body], ir.c[body]);
            if (!try self.try_extract_atom(op, args, binds[0..nb.*])) {
                nb.* = saved;
                return false;
            }
        }
        nb.* = saved;
        return true;
    }

    fn try_extract_atom(
        self: *Extractor,
        op: CoreOp,
        args: []const ExprId,
        binds: []const ConstBind,
    ) Oom!bool {
        assert(binds.len <= 16);
        assert(self.ec.pool.consistent());
        if (args.len != 2) return false;
        if (op == .eq or op == .ne) {
            if (try self.match_eq_atom(op == .eq, args[0], args[1], binds)) return true;
            return try self.match_eq_atom(op == .eq, args[1], args[0], binds);
        }
        if (op == .in_set) return try self.match_in_atom(args[0], args[1], binds);
        if (op == .lt or op == .le or op == .gt or op == .ge) {
            if (try self.match_cmp_atom(op, args[0], args[1], binds)) return true;
            return try self.match_cmp_atom(flip_cmp(op), args[1], args[0], binds);
        }
        return false;
    }

    fn match_eq_atom(
        self: *Extractor,
        is_eq: bool,
        lhs: ExprId,
        rhs: ExprId,
        binds: []const ConstBind,
    ) Oom!bool {
        assert(lhs < self.ec.model.ir.tags.len);
        assert(rhs < self.ec.model.ir.tags.len);
        const cv = (try self.eval_bound_leaf(rhs, binds)) orelse return false;
        const target = (try self.match_lhs_target(lhs, binds)) orelse return false;
        const vcid = (try self.consts.intern(self.gpa, self.ec.pool, cv)) orelse return false;
        const gop: GuardOp = switch (target.kind) {
            .scalar => if (is_eq) .var_eq else .var_ne,
            .key1 => if (is_eq) .key_eq else .key_ne,
            .key2 => if (is_eq) .key2_eq else .key2_ne,
        };
        try self.atoms.append(self.gpa, .{
            .op = gop,
            .var_idx = @intCast(target.vi),
            .key1_cid = target.key1_cid,
            .key2_cid = target.key2_cid,
            .val_cid = vcid,
            .nes_writers = self.writers_for_mask(target.slot_mask),
        });
        return true;
    }

    fn match_in_atom(
        self: *Extractor,
        lhs: ExprId,
        rhs: ExprId,
        binds: []const ConstBind,
    ) Oom!bool {
        const ir = &self.ec.model.ir;
        assert(lhs < ir.tags.len);
        assert(rhs < ir.tags.len);
        if (state_var_with_phase(ir, rhs, .cur)) |vi| {
            const elem_v = (try self.eval_bound_leaf(lhs, binds)) orelse return false;
            const ecid = (try self.consts.intern(self.gpa, self.ec.pool, elem_v)) orelse {
                return false;
            };
            const nes = try self.writers_for_const_in_var(vi, elem_v);
            try self.atoms.append(self.gpa, .{
                .op = .const_in_var,
                .var_idx = @intCast(vi),
                .val_cid = ecid,
                .nes_writers = nes,
            });
            return true;
        }
        const sv = (try eval_const_set(self.ec, rhs)) orelse return false;
        const target = (try self.match_lhs_target(lhs, binds)) orelse return false;
        if (target.kind == .key2) return false;
        const scid = (try self.consts.intern(self.gpa, self.ec.pool, sv)) orelse return false;
        try self.atoms.append(self.gpa, .{
            .op = if (target.kind == .scalar) .var_in else .key_in,
            .var_idx = @intCast(target.vi),
            .key1_cid = target.key1_cid,
            .val_cid = scid,
            .nes_writers = self.writers_for_mask(target.slot_mask),
        });
        return true;
    }

    fn match_cmp_atom(
        self: *Extractor,
        op: CoreOp,
        lhs: ExprId,
        rhs: ExprId,
        binds: []const ConstBind,
    ) Oom!bool {
        assert(lhs < self.ec.model.ir.tags.len);
        assert(rhs < self.ec.model.ir.tags.len);
        const cv = (try self.eval_bound_leaf(rhs, binds)) orelse return false;
        if (self.ec.pool.tag(cv) != .int_v) return false;
        const target = (try self.match_lhs_target(lhs, binds)) orelse return false;
        if (target.kind == .key2) return false;
        const gop: GuardOp = switch (op) {
            .lt => if (target.kind == .scalar) .var_lt else .key_lt,
            .le => if (target.kind == .scalar) .var_le else .key_le,
            .gt => if (target.kind == .scalar) .var_gt else .key_gt,
            .ge => if (target.kind == .scalar) .var_ge else .key_ge,
            else => unreachable,
        };
        try self.atoms.append(self.gpa, .{
            .op = gop,
            .var_idx = @intCast(target.vi),
            .key1_cid = target.key1_cid,
            .cmp_val = self.ec.pool.int_of(cv),
            .nes_writers = self.writers_for_mask(target.slot_mask),
        });
        return true;
    }

    const LhsTarget = struct {
        kind: enum { scalar, key1, key2 },
        vi: u32,
        slot_mask: u128,
        key1_cid: u32 = invalid,
        key2_cid: u32 = invalid,
    };

    fn match_lhs_target(
        self: *Extractor,
        id: ExprId,
        binds: []const ConstBind,
    ) Oom!?LhsTarget {
        const ir = &self.ec.model.ir;
        assert(id < ir.tags.len);
        assert(binds.len <= 16);
        if (state_var_with_phase(ir, id, .cur)) |vi| {
            return .{ .kind = .scalar, .vi = vi, .slot_mask = self.slots.var_all_mask[vi] };
        }
        if (ir.tags[id] == .field_get) {
            const vi = state_var_with_phase(ir, ir.a[id], .cur) orelse return null;
            const kv = (try por_domains.soft_val(
                self.ec.pool,
                self.ec.pool.mk_str(ir.b[id]),
            )) orelse return null;
            const kcid = (try self.consts.intern(self.gpa, self.ec.pool, kv)) orelse return null;
            return .{
                .kind = .key1,
                .vi = vi,
                .slot_mask = self.slots.key_mask(self.ec.pool, vi, kv),
                .key1_cid = kcid,
            };
        }
        if (ir.tags[id] != .fcn_apply or ir.c[id] != 1) return null;
        const inner = ir.a[id];
        const arg1 = ir.ids_slice(ir.b[id], ir.c[id])[0];
        if (state_var_with_phase(ir, inner, .cur)) |vi| {
            const kv = (try self.eval_bound_leaf(arg1, binds)) orelse return null;
            const kcid = (try self.consts.intern(self.gpa, self.ec.pool, kv)) orelse return null;
            return .{
                .kind = .key1,
                .vi = vi,
                .slot_mask = self.slots.key_mask(self.ec.pool, vi, kv),
                .key1_cid = kcid,
            };
        }
        if (ir.tags[inner] == .fcn_apply and ir.c[inner] == 1) {
            const vi = state_var_with_phase(ir, ir.a[inner], .cur) orelse return null;
            const arg0 = ir.ids_slice(ir.b[inner], ir.c[inner])[0];
            const k1v = (try self.eval_bound_leaf(arg0, binds)) orelse return null;
            const k2v = (try self.eval_bound_leaf(arg1, binds)) orelse return null;
            const k1cid = (try self.consts.intern(self.gpa, self.ec.pool, k1v)) orelse return null;
            const k2cid = (try self.consts.intern(self.gpa, self.ec.pool, k2v)) orelse return null;
            return .{
                .kind = .key2,
                .vi = vi,
                .slot_mask = self.slots.key_mask(self.ec.pool, vi, k1v),
                .key1_cid = k1cid,
                .key2_cid = k2cid,
            };
        }
        return null;
    }
};

fn flip_cmp(op: CoreOp) CoreOp {
    assert(op == .lt or op == .le or op == .gt or op == .ge);
    const out: CoreOp = switch (op) {
        .lt => .gt,
        .le => .ge,
        .gt => .lt,
        .ge => .le,
        else => unreachable,
    };
    assert(out != op);
    return out;
}

pub fn extract_all_guards(
    gpa: Allocator,
    ec: EvalCtx,
    slots: *const SlotTable,
    act_groups: []const PinsGroup,
    masks: []const ActionMask,
    writers_of_slot: *const [max_por_slots]ActSet,
    non_closed: ActSet,
) Oom!GuardBuildOut {
    const n = act_groups.len;
    assert(n == masks.len);
    assert(n <= por_types.max_por_actions);
    var ex: Extractor = .{
        .gpa = gpa,
        .ec = ec,
        .slots = slots,
        .masks = masks,
        .writers_of_slot = writers_of_slot,
        .non_closed = non_closed,
    };
    errdefer ex.deinit();
    const ag_slice = try gpa.alloc(ActionGuards, n);
    errdefer gpa.free(ag_slice);
    for (act_groups, masks, 0..) |ag, m, i| {
        ag_slice[i] = if (m.closed) try ex.extract_action(ag.root) else .{};
    }
    const atoms = try ex.atoms.toOwnedSlice(gpa);
    errdefer gpa.free(atoms);
    const branches = try ex.branches.toOwnedSlice(gpa);
    return .{
        .consts = ex.consts,
        .atoms = atoms,
        .branches = branches,
        .action_guards = ag_slice,
    };
}

// =========================================================== read-only 5ns runtime evaluator

const AtomVal = enum(u8) { is_true, is_false, unknown };

fn eval_cmp_val(pool: *const ValuePool, val: ValueId, op: GuardOp, rhs: i64) AtomVal {
    assert(val != none);
    assert(pool.consistent());
    const e = pool.get(val);
    if (e.tag != .int_v) return .unknown;
    const ok = switch (op) {
        .var_lt, .key_lt => e.i < rhs,
        .var_le, .key_le => e.i <= rhs,
        .var_gt, .key_gt => e.i > rhs,
        .var_ge, .key_ge => e.i >= rhs,
        else => unreachable,
    };
    return if (ok) .is_true else .is_false;
}

fn eval_atom(
    consts: *const ConstArena,
    pool: *const ValuePool,
    cur: []const ValueId,
    a: PorGuardAtom,
) AtomVal {
    assert(a.var_idx < cur.len);
    assert(pool.consistent());
    const v = cur[a.var_idx];
    switch (a.op) {
        .var_eq, .var_ne => {
            const m = consts.matches_val(pool, v, a.val_cid) orelse return .unknown;
            const ok = if (a.op == .var_eq) m else !m;
            return if (ok) .is_true else .is_false;
        },
        .var_in => {
            const m = consts.val_in_const_set(pool, v, a.val_cid) orelse return .unknown;
            return if (m) .is_true else .is_false;
        },
        .const_in_var => {
            const m = consts.const_in_val_set(pool, a.val_cid, v) orelse return .unknown;
            return if (m) .is_true else .is_false;
        },
        .var_lt, .var_le, .var_gt, .var_ge => return eval_cmp_val(pool, v, a.op, a.cmp_val),
        .key_eq, .key_ne, .key_in, .key_lt, .key_le, .key_gt, .key_ge => {
            const kv = consts.lookup_key(pool, v, a.key1_cid) orelse return .unknown;
            return switch (a.op) {
                .key_eq, .key_ne => blk: {
                    const m = consts.matches_val(pool, kv, a.val_cid) orelse break :blk .unknown;
                    const ok = if (a.op == .key_eq) m else !m;
                    break :blk if (ok) .is_true else .is_false;
                },
                .key_in => blk: {
                    const m = consts.val_in_const_set(pool, kv, a.val_cid) orelse
                        break :blk .unknown;
                    break :blk if (m) .is_true else .is_false;
                },
                else => eval_cmp_val(pool, kv, a.op, a.cmp_val),
            };
        },
        .key2_eq, .key2_ne => {
            const kv1 = consts.lookup_key(pool, v, a.key1_cid) orelse return .unknown;
            const kv2 = consts.lookup_key(pool, kv1, a.key2_cid) orelse return .unknown;
            const m = consts.matches_val(pool, kv2, a.val_cid) orelse return .unknown;
            const ok = if (a.op == .key2_eq) m else !m;
            return if (ok) .is_true else .is_false;
        },
    }
}

/// Evaluates an action's extracted guard prefix read-only. Returns `nes_writers` if the action
/// is provably disabled (every disjunction branch has a false pure guard atom with no prior
/// unknown/error atom), or `null` otherwise.
pub fn eval_action_disabled(
    consts: *const ConstArena,
    atoms: []const PorGuardAtom,
    branches: []const GuardBranch,
    ag: ActionGuards,
    pool: *const ValuePool,
    cur: []const ValueId,
    cur_t: ActSet,
) ?ActSet {
    assert(pool.consistent());
    assert(cur.len > 0);
    if (!ag.has_guards or ag.branch_len == 0) return null;
    var total_nes: ActSet = .empty;
    const bslice = branches[ag.branch_start..][0..ag.branch_len];
    for (bslice) |br| {
        var found_false = false;
        var best_nes: ActSet = .empty;
        var best_add: u16 = std.math.maxInt(u16);
        const aslice = atoms[br.atom_start..][0..br.atom_len];
        for (aslice) |a| {
            switch (eval_atom(consts, pool, cur, a)) {
                .is_true => {},
                .is_false => {
                    const add = a.nes_writers.diff(cur_t).count();
                    if (!found_false or add < best_add) {
                        found_false = true;
                        best_add = add;
                        best_nes = a.nes_writers;
                    }
                    if (best_add == 0) break;
                },
                .unknown => break,
            }
        }
        if (!found_false) return null;
        total_nes.union_with(best_nes);
    }
    return total_nes;
}
