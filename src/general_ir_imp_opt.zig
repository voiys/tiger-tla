//! Certified implied-action static analyzer & `eq_cur_nxt_var` (`UNCHANGED`) hoister.
//! Zero recursion; conservative abstract certification ensures zero masked evaluation errors.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const ir_types = @import("general_ir_types.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const CompiledModel = general_ir.CompiledModel;
const CompiledPred = ir_types.CompiledPred;
const DefCache = std.AutoHashMapUnmanaged(u64, ValueId);
const Inst = ir_types.Inst;
const PackedSchema = packed_row.PackedSchema;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid_u16 = ir_types.invalid_u16;

pub const safe_int_abs_max: i64 = 1 << 20;
pub const max_unit_len: usize = 2048;
pub const max_call0_obligs: usize = 8;
pub const max_field_obligs: usize = 8;
pub const max_abs_locals: usize = 64;
const max_abs_stack: usize = 64;
const max_arith_depth: u8 = 4;

pub const ScalarKind = enum(u8) { none, bool_v, small_int, str_v };

pub const FieldOblig = struct {
    name: intern.StrId = intern.invalid_id,
    kind: ScalarKind = .none,
};

pub const Call0Kind = enum(u8) { none, small_int, bool_v, str_v, record, fcn_int };

pub const Call0Oblig = struct {
    def_id: u16 = invalid_u16,
    kind: Call0Kind = .none,
    need_eq_self: bool = false,
    dom_lo: i32 = 0,
    dom_hi: i32 = -1,
    n_fields: u8 = 0,
    fields: [max_field_obligs]FieldOblig = @splat(.{}),
};

pub const ImpOptPlan = struct {
    certified: bool = false,
    is_box_stutter: bool = false,
    opt_rel: u32 = 0,
    need_bool_mask: u64 = 0,
    need_small_int_mask: u64 = 0,
    need_str_mask: u64 = 0,
    need_rec_fcn_mask: u64 = 0,
    rec_fcn_key: ValueId = value.none,
    need_call0_mask: u64 = 0,
    n_call0: u8 = 0,
    call0: [max_call0_obligs]Call0Oblig = @splat(.{}),
};

const AbsTag = enum(u8) {
    unknown,
    bool_v,
    small_int,
    int_range,
    str_v,
    const_set_int,
    const_record,
    var_leaf,
    call0_val,
    call0_field,
    record_val,
    fcn_int_val,
};

const AbsVal = struct {
    tag: AbsTag = .unknown,
    vi: u16 = invalid_u16,
    aux: u32 = 0,
    lo: i32 = 0,
    hi: i32 = -1,
    depth: u8 = 0,
    contig: bool = false,
    from_local: u16 = invalid_u16,
};

const InDomGuard = struct {
    vi: u16 = invalid_u16,
    idx_local: u16 = invalid_u16,
    key_vid: ValueId = value.none,
    until_pc: u16 = 0,
};

const CertState = struct {
    model: *const CompiledModel,
    schema: *const PackedSchema,
    pool: *const ValuePool,
    def_cache: *const DefCache,
    extra_consts: []const ValueId,
    plan: ImpOptPlan = .{},
    sp: usize = 0,
    stk: [max_abs_stack]AbsVal = @splat(.{}),
    locals: [max_abs_locals]AbsVal = @splat(.{}),
    thunk_vals: [max_abs_locals]AbsVal = @splat(.{}),
    in_dom_guard: InDomGuard = .{},

    fn push(self: *CertState, v: AbsVal) bool {
        assert(self.sp <= max_abs_stack);
        assert(self.schema.active);
        if (self.sp >= max_abs_stack) return false;
        self.stk[self.sp] = v;
        self.sp += 1;
        return true;
    }

    fn pop(self: *CertState) ?AbsVal {
        assert(self.sp <= max_abs_stack);
        assert(self.schema.active);
        if (self.sp == 0) return null;
        self.sp -= 1;
        return self.stk[self.sp];
    }

    fn ensure_call0(self: *CertState, def_id: u16) ?*Call0Oblig {
        assert(def_id < self.model.rec_defs.len);
        assert(self.plan.n_call0 <= max_call0_obligs);
        for (self.plan.call0[0..self.plan.n_call0]) |*c| {
            if (c.def_id == def_id) return c;
        }
        if (self.plan.n_call0 >= max_call0_obligs) return null;
        const idx = self.plan.n_call0;
        self.plan.n_call0 += 1;
        self.plan.call0[idx] = .{ .def_id = def_id };
        if (def_id < 64) self.plan.need_call0_mask |= @as(u64, 1) << @intCast(def_id);
        return &self.plan.call0[idx];
    }

    fn require_call0_field(
        self: *CertState,
        def_id: u16,
        fname: intern.StrId,
        kind: ScalarKind,
    ) bool {
        assert(fname != intern.invalid_id);
        assert(def_id < self.model.rec_defs.len);
        const co = self.ensure_call0(def_id) orelse return false;
        if (co.kind != .none and co.kind != .record) return false;
        co.kind = .record;
        for (co.fields[0..co.n_fields]) |*f| {
            if (f.name != fname) continue;
            if (f.kind == .none) {
                f.kind = kind;
                return true;
            }
            return kind == .none or f.kind == kind;
        }
        if (co.n_fields >= max_field_obligs) return false;
        co.fields[co.n_fields] = .{ .name = fname, .kind = kind };
        co.n_fields += 1;
        return true;
    }

    fn require_call0_fcn(self: *CertState, def_id: u16, lo: i32, hi: i32) bool {
        assert(lo <= hi);
        assert(def_id < self.model.rec_defs.len);
        const co = self.ensure_call0(def_id) orelse return false;
        if (co.kind == .none) {
            co.kind = .fcn_int;
            co.dom_lo = lo;
            co.dom_hi = hi;
            return true;
        }
        if (co.kind != .fcn_int) return false;
        co.dom_lo = @min(co.dom_lo, lo);
        co.dom_hi = @max(co.dom_hi, hi);
        return true;
    }

    fn require_scalar(self: *CertState, v: AbsVal, want: ScalarKind) bool {
        assert(want != .none);
        assert(self.schema.active);
        return switch (v.tag) {
            .bool_v => want == .bool_v,
            .small_int, .int_range => want == .small_int and v.depth <= max_arith_depth,
            .str_v => want == .str_v,
            .var_leaf => blk: {
                if (v.vi >= 64) break :blk false;
                const bit = @as(u64, 1) << @intCast(v.vi);
                switch (want) {
                    .bool_v => self.plan.need_bool_mask |= bit,
                    .small_int => self.plan.need_small_int_mask |= bit,
                    .str_v => self.plan.need_str_mask |= bit,
                    .none => unreachable,
                }
                break :blk true;
            },
            .call0_val => blk: {
                const co = self.ensure_call0(v.vi) orelse break :blk false;
                const ck: Call0Kind = switch (want) {
                    .bool_v => .bool_v,
                    .small_int => .small_int,
                    .str_v => .str_v,
                    .none => unreachable,
                };
                if (co.kind != .none and co.kind != ck) break :blk false;
                co.kind = ck;
                break :blk true;
            },
            .call0_field => self.require_call0_field(v.vi, v.aux, want),
            else => false,
        };
    }

    fn check_var_int_dom(self: *const CertState, vi: u16, idx: AbsVal) bool {
        assert(self.schema.active);
        assert(vi < self.schema.n_vars);
        const nd = self.schema.nodes[self.schema.var_roots[vi]];
        if (nd.kind != .fixed_fcn or nd.dom_kind != .int_range or nd.len == 0) return false;
        const dlo = nd.int_lo;
        const dhi = nd.int_lo + @as(i64, nd.len) - 1;
        return idx.tag == .int_range and idx.lo >= dlo and idx.hi <= dhi;
    }

    fn check_const_record_eq(self: *CertState, call0_vi: u16, rec_vid: ValueId) bool {
        assert(call0_vi < self.model.rec_defs.len);
        assert(rec_vid != value.none);
        const e = self.pool.get(rec_vid);
        if (e.tag != .record or e.n == 0 or e.n > max_field_obligs) return false;
        const kids = self.pool.kids_slice(rec_vid);
        for (0..e.n) |i| {
            const fname: intern.StrId = kids[i];
            const fval = classify_const_val(self.pool, kids[e.n + i]);
            const sk: ScalarKind = switch (fval.tag) {
                .bool_v => .bool_v,
                .int_range, .small_int => .small_int,
                .str_v => .str_v,
                else => return false,
            };
            if (!self.require_call0_field(call0_vi, fname, sk)) return false;
        }
        return true;
    }

    fn check_eq_compat(self: *CertState, a: AbsVal, b: AbsVal) bool {
        assert(self.schema.active);
        assert(self.sp <= max_abs_stack);
        if (a.tag == .bool_v or b.tag == .bool_v) {
            return self.require_scalar(a, .bool_v) and self.require_scalar(b, .bool_v);
        }
        if (a.tag == .str_v or b.tag == .str_v) {
            return self.require_scalar(a, .str_v) and self.require_scalar(b, .str_v);
        }
        if (a.tag == .small_int or a.tag == .int_range or
            b.tag == .small_int or b.tag == .int_range)
        {
            return self.require_scalar(a, .small_int) and self.require_scalar(b, .small_int);
        }
        if (a.tag == .call0_val and b.tag == .call0_val and a.vi == b.vi) {
            const co = self.ensure_call0(a.vi) orelse return false;
            co.need_eq_self = true;
            return true;
        }
        if (a.tag == .call0_val and b.tag == .const_record) {
            return self.check_const_record_eq(a.vi, b.aux);
        }
        if (b.tag == .call0_val and a.tag == .const_record) {
            return self.check_const_record_eq(b.vi, a.aux);
        }
        if ((a.tag == .call0_val and b.tag == .fcn_int_val) or
            (b.tag == .call0_val and a.tag == .fcn_int_val))
        {
            const c = if (a.tag == .call0_val) a else b;
            const f = if (a.tag == .fcn_int_val) a else b;
            return self.require_call0_fcn(c.vi, f.lo, f.hi);
        }
        return false;
    }

    fn join_val(self: *CertState, a: AbsVal, b: AbsVal) ?AbsVal {
        assert(self.schema.active);
        assert(self.sp <= max_abs_stack);
        if (a.tag == .unknown) return b;
        if (b.tag == .unknown) return a;
        if (a.tag == .bool_v or b.tag == .bool_v) {
            if (!self.require_scalar(a, .bool_v) or !self.require_scalar(b, .bool_v)) return null;
            return .{ .tag = .bool_v };
        }
        if (a.tag == .str_v or b.tag == .str_v) {
            if (!self.require_scalar(a, .str_v) or !self.require_scalar(b, .str_v)) return null;
            return .{ .tag = .str_v };
        }
        if (a.tag == .small_int or a.tag == .int_range or
            b.tag == .small_int or b.tag == .int_range)
        {
            if (!self.require_scalar(a, .small_int) or !self.require_scalar(b, .small_int)) {
                return null;
            }
            if (a.tag == .int_range and b.tag == .int_range) {
                return .{
                    .tag = .int_range,
                    .lo = @min(a.lo, b.lo),
                    .hi = @max(a.hi, b.hi),
                    .depth = @max(a.depth, b.depth),
                };
            }
            return .{ .tag = .small_int, .depth = @max(a.depth, b.depth) };
        }
        if (a.tag == b.tag and a.vi == b.vi and a.aux == b.aux) return a;
        return null;
    }
};

fn classify_const_val(pool: *const ValuePool, v: ValueId) AbsVal {
    assert(v != value.none);
    assert(pool.consistent());
    if (ValuePool.is_bool(v)) return .{ .tag = .bool_v };
    if (ValuePool.is_small_int(v)) {
        const iv = ValuePool.small_int_of(v);
        if (iv < -safe_int_abs_max or iv > safe_int_abs_max) return .{};
        return .{ .tag = .int_range, .lo = @intCast(iv), .hi = @intCast(iv) };
    }
    const e = pool.get(v);
    if (e.tag == .int_v) {
        if (e.i < -safe_int_abs_max or e.i > safe_int_abs_max) return .{};
        return .{ .tag = .int_range, .lo = @intCast(e.i), .hi = @intCast(e.i) };
    }
    if (e.tag == .str_v) return .{ .tag = .str_v };
    if (e.tag == .record and e.n > 0 and e.n <= max_field_obligs and !pool.has_lazy(v)) {
        return .{ .tag = .const_record, .aux = v };
    }
    if (e.tag == .interval) {
        const lo = e.i;
        const hi = pool.interval_hi(v);
        if (lo < -safe_int_abs_max or hi > safe_int_abs_max or hi < lo) return .{};
        if (hi - lo > 1024) return .{};
        return .{ .tag = .const_set_int, .lo = @intCast(lo), .hi = @intCast(hi), .contig = true };
    }
    if (e.tag == .set_enum and e.fin and e.n > 0 and e.n <= 256) {
        var lo: i64 = std.math.maxInt(i64);
        var hi: i64 = std.math.minInt(i64);
        for (pool.kids_slice(v)) |k| {
            const iv: i64 = if (ValuePool.is_small_int(k))
                ValuePool.small_int_of(k)
            else if (pool.tag(k) == .int_v)
                pool.get(k).i
            else
                return .{};
            if (iv < -safe_int_abs_max or iv > safe_int_abs_max) return .{};
            lo = @min(lo, iv);
            hi = @max(hi, iv);
        }
        const contig = (hi - lo + 1) == @as(i64, e.n);
        return .{
            .tag = .const_set_int,
            .lo = @intCast(lo),
            .hi = @intCast(hi),
            .contig = contig,
        };
    }
    return .{};
}

fn step_cert_var_load(st: *CertState, inst: Inst) bool {
    assert(st.schema.active);
    assert(st.sp <= max_abs_stack);
    return switch (inst.op) {
        .load_cur_slot => blk: {
            if (inst.a >= st.schema.total_slots or st.schema.slot_is_raw[inst.a]) break :blk false;
            break :blk st.push(.{ .tag = .var_leaf, .vi = st.schema.slot_var_idx[inst.a] });
        },
        .load_cur_var, .load_nxt_var => blk: {
            if (inst.a >= st.schema.n_vars) break :blk false;
            const root = st.schema.var_roots[inst.a];
            const slot = st.schema.var_slot_start[inst.a];
            if (st.schema.nodes[root].kind != .leaf or st.schema.slot_is_raw[slot]) {
                break :blk false;
            }
            break :blk st.push(.{ .tag = .var_leaf, .vi = inst.a });
        },
        .load_cur_var_field => blk: {
            if (inst.a >= st.schema.n_vars or inst.b >= st.model.field_names.len) break :blk false;
            const root = st.schema.var_roots[inst.a];
            if (st.schema.nodes[root].kind != .fixed_record) break :blk false;
            const d = st.schema.lookup_field(root, st.model.field_names[inst.b]) orelse
                break :blk false;
            if (st.schema.nodes[st.schema.child_at(root, d).child_node].kind != .leaf) {
                break :blk false;
            }
            break :blk st.push(.{ .tag = .var_leaf, .vi = inst.a });
        },
        .load_cur_var_idx1 => blk: {
            if (inst.a >= st.schema.n_vars) break :blk false;
            const idx = st.pop() orelse break :blk false;
            if (!st.check_var_int_dom(inst.a, idx)) break :blk false;
            const nd = st.schema.nodes[st.schema.var_roots[inst.a]];
            if (!nd.uniform or st.schema.nodes[nd.child_node].kind != .leaf) break :blk false;
            break :blk st.push(.{
                .tag = .var_leaf,
                .vi = inst.a,
                .from_local = idx.from_local,
            });
        },
        .load_cur_var_idx2 => blk: {
            if (inst.a >= st.schema.n_vars or inst.a >= 64) break :blk false;
            const k2 = st.pop() orelse break :blk false;
            const idx1 = st.pop() orelse break :blk false;
            if (!st.check_var_int_dom(inst.a, idx1)) break :blk false;
            const g = st.in_dom_guard;
            if (g.vi != inst.a or g.idx_local == invalid_u16 or idx1.from_local != g.idx_local) {
                break :blk false;
            }
            if (k2.tag != .const_record or k2.aux != g.key_vid) break :blk false;
            break :blk st.push(.{ .tag = .small_int });
        },
        else => false,
    };
}

fn step_cert_load(st: *CertState, inst: Inst) bool {
    assert(st.schema.active);
    assert(st.sp <= max_abs_stack);
    switch (inst.op) {
        .load_const => {
            if (inst.a >= st.model.consts.len) return false;
            return st.push(classify_const_val(st.pool, st.model.consts[inst.a]));
        },
        .load_packed_const => {
            if (inst.a >= st.extra_consts.len) return false;
            return st.push(classify_const_val(st.pool, st.extra_consts[inst.a]));
        },
        .load_def_cache => {
            if (inst.a >= st.model.def_keys.len) return false;
            const v = st.def_cache.get(st.model.def_keys[inst.a]) orelse return false;
            return st.push(classify_const_val(st.pool, v));
        },
        .load_local => {
            if (inst.a >= max_abs_locals) return false;
            var v = st.locals[inst.a];
            v.from_local = inst.a;
            return st.push(v);
        },
        .load_or_call_thunk => {
            if (inst.a >= max_abs_locals) return false;
            const tv = st.thunk_vals[inst.a];
            if (tv.tag == .unknown) return false;
            return st.push(tv);
        },
        .store_local => {
            const v = st.pop() orelse return false;
            if (inst.a >= max_abs_locals) return false;
            st.locals[inst.a] = v;
            if (st.in_dom_guard.idx_local == inst.a) st.in_dom_guard = .{};
            return true;
        },
        .load_cur_slot,
        .load_cur_var,
        .load_nxt_var,
        .load_cur_var_field,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        => return step_cert_var_load(st, inst),
        .eq_cur_nxt_var => {
            if (inst.a >= st.schema.n_vars or inst.a >= 64) return false;
            return st.push(.{ .tag = .bool_v });
        },
        .call_def => {
            if ((inst.flags & ~@as(u8, 1)) != 0 or inst.a >= st.model.rec_defs.len) return false;
            const def = st.model.rec_defs[inst.a];
            if (!def.is_pure or def.arity != 0 or inst.a >= 64) return false;
            if (st.ensure_call0(inst.a) == null) return false;
            return st.push(.{ .tag = .call0_val, .vi = inst.a });
        },
        else => return false,
    }
}

fn step_cert_eq_record(st: *CertState, inst: Inst) bool {
    assert((inst.flags & 3) == 1);
    assert(st.schema.active);
    const n: usize = inst.a;
    if (n == 0 or n > max_field_obligs or st.sp < n + 1) return false;
    if (@as(usize, inst.b) + n > st.model.field_names.len) return false;
    const lit_first = (inst.flags & 4) != 0;
    const base = st.sp - (n + 1);
    const other = if (lit_first) st.stk[st.sp - 1] else st.stk[base];
    if (other.tag != .call0_val) return false;
    const lvals = st.stk[base + @intFromBool(!lit_first) ..][0..n];
    const fnames = st.model.field_names[inst.b..][0..n];
    for (0..n) |i| {
        const sk: ScalarKind = switch (lvals[i].tag) {
            .bool_v => .bool_v,
            .small_int, .int_range => .small_int,
            .str_v => .str_v,
            else => return false,
        };
        if (!st.require_call0_field(other.vi, fnames[i], sk)) return false;
    }
    st.sp = base;
    return st.push(.{ .tag = .bool_v });
}

fn step_cert_arith_or_cmp(st: *CertState, inst: Inst) bool {
    assert(st.schema.active);
    assert(st.sp <= max_abs_stack);
    if ((inst.op == .eq or inst.op == .ne) and inst.flags != 0) {
        if ((inst.flags & 3) == 1) return step_cert_eq_record(st, inst);
        return false;
    }
    const rhs = st.pop() orelse return false;
    const lhs = st.pop() orelse return false;
    switch (inst.op) {
        .add, .sub => {
            if (!st.require_scalar(lhs, .small_int) or !st.require_scalar(rhs, .small_int)) {
                return false;
            }
            const nd = @max(lhs.depth, rhs.depth) + 1;
            if (nd > max_arith_depth) return false;
            return st.push(.{ .tag = .small_int, .depth = nd });
        },
        .mod_op => {
            if (!st.require_scalar(lhs, .small_int)) return false;
            if (rhs.tag != .int_range or rhs.lo <= 0) return false;
            return st.push(.{ .tag = .small_int, .depth = lhs.depth });
        },
        .lt, .le, .gt, .ge => {
            if (!st.require_scalar(lhs, .small_int) or !st.require_scalar(rhs, .small_int)) {
                return false;
            }
            return st.push(.{ .tag = .bool_v });
        },
        .eq, .ne => {
            if (!st.check_eq_compat(lhs, rhs)) return false;
            return st.push(.{ .tag = .bool_v });
        },
        .eqv => {
            if (!st.require_scalar(lhs, .bool_v) or !st.require_scalar(rhs, .bool_v)) return false;
            return st.push(.{ .tag = .bool_v });
        },
        else => return false,
    }
}

fn step_cert_except(st: *CertState, inst: Inst) bool {
    assert(st.schema.active);
    assert(st.sp <= max_abs_stack);
    if (inst.op == .eq_nxt_var_except1) {
        if (inst.a >= st.schema.n_vars or inst.flags > 2) return false;
        const rhs = st.pop() orelse return false;
        const key = st.pop() orelse return false;
        if (!st.check_var_int_dom(inst.a, key)) return false;
        const nd = st.schema.nodes[st.schema.var_roots[inst.a]];
        if (!nd.uniform or st.schema.nodes[nd.child_node].kind != .leaf) return false;
        if (inst.flags == 1 or inst.flags == 2) {
            if (!st.require_scalar(.{ .tag = .var_leaf, .vi = inst.a }, .small_int)) return false;
            if (!st.require_scalar(rhs, .small_int)) return false;
        } else if (!st.check_eq_compat(.{ .tag = .var_leaf, .vi = inst.a }, rhs)) {
            return false;
        }
        return st.push(.{ .tag = .bool_v });
    }
    if (inst.flags > 2) return false;
    const rhs = st.pop() orelse return false;
    const key = st.pop() orelse return false;
    const base = st.pop() orelse return false;
    const tgt = st.pop() orelse return false;
    if (base.tag != .call0_val or tgt.tag != .call0_val or base.vi != tgt.vi) return false;
    if (key.tag != .int_range) return false;
    if (!st.require_call0_fcn(base.vi, key.lo, key.hi)) return false;
    const co = st.ensure_call0(base.vi) orelse return false;
    co.need_eq_self = true;
    if (!st.require_scalar(rhs, .small_int)) return false;
    return st.push(.{ .tag = .bool_v });
}

fn step_cert_set_or_dom(st: *CertState, inst: Inst) bool {
    assert(st.schema.active);
    assert(st.sp <= max_abs_stack);
    switch (inst.op) {
        .set_diff => {
            const b = st.pop() orelse return false;
            const a = st.pop() orelse return false;
            if (a.tag != .const_set_int or b.tag != .const_set_int) return false;
            return st.push(.{ .tag = .const_set_int, .lo = a.lo, .hi = a.hi, .contig = false });
        },
        .check_set => {
            if (st.sp == 0 or (inst.flags != 0 and inst.flags != 3)) return false;
            return st.stk[st.sp - 1].tag == .const_set_int;
        },
        .check_in_set => {
            const setv = st.pop() orelse return false;
            const elem = st.pop() orelse return false;
            if (setv.tag != .const_set_int or !setv.contig) return false;
            return elem.tag == .int_range and elem.lo >= setv.lo and elem.hi <= setv.hi;
        },
        .in_domain => {
            if (inst.flags != 0) return false;
            const obj = st.pop() orelse return false;
            const key = st.pop() orelse return false;
            if (obj.tag != .var_leaf or obj.vi >= 64 or key.tag != .const_record) return false;
            if (st.plan.rec_fcn_key != value.none and st.plan.rec_fcn_key != key.aux) return false;
            st.plan.rec_fcn_key = key.aux;
            st.plan.need_rec_fcn_mask |= @as(u64, 1) << @intCast(obj.vi);
            return st.push(.{
                .tag = .bool_v,
                .vi = obj.vi,
                .aux = key.aux,
                .from_local = obj.from_local,
            });
        },
        else => return false,
    }
}

fn step_cert_compound(st: *CertState, inst: Inst) bool {
    assert(st.schema.active);
    assert(st.sp <= max_abs_stack);
    switch (inst.op) {
        .field_access => {
            const base = st.pop() orelse return false;
            if (base.tag != .call0_val or inst.a >= st.model.field_names.len) return false;
            const fname = st.model.field_names[inst.a];
            if (!st.require_call0_field(base.vi, fname, .none)) return false;
            return st.push(.{ .tag = .call0_field, .vi = base.vi, .aux = fname });
        },
        .fcn_apply => {
            if (inst.a != 1) return false;
            const key = st.pop() orelse return false;
            const base = st.pop() orelse return false;
            if (base.tag != .call0_val or key.tag != .int_range) return false;
            if (!st.require_call0_fcn(base.vi, key.lo, key.hi)) return false;
            return st.push(.{ .tag = .small_int });
        },
        .eq_nxt_var_except1, .eq_fcn_except1 => return step_cert_except(st, inst),
        .mk_record => {
            const n: usize = inst.b;
            if (st.sp < n) return false;
            for (0..n) |_| {
                const fv = st.pop() orelse return false;
                if (fv.tag == .unknown) return false;
            }
            return st.push(.{ .tag = .record_val });
        },
        .mk_set => {
            const n: usize = inst.a;
            if (n == 0 or st.sp < n) return false;
            var lo: i32 = std.math.maxInt(i32);
            var hi: i32 = std.math.minInt(i32);
            for (0..n) |_| {
                const ev = st.pop() orelse return false;
                if (ev.tag != .int_range) return false;
                lo = @min(lo, ev.lo);
                hi = @max(hi, ev.hi);
            }
            return st.push(.{ .tag = .const_set_int, .lo = lo, .hi = hi });
        },
        .set_diff, .check_set, .check_in_set, .in_domain => return step_cert_set_or_dom(st, inst),
        else => return false,
    }
}

fn record_edge(
    st: *CertState,
    sp_at: []u16,
    tos_at: []AbsVal,
    tgt: u16,
    sp: usize,
    tos: AbsVal,
) bool {
    assert(sp <= max_abs_stack);
    assert(sp_at.len == tos_at.len);
    if (tgt >= sp_at.len) return false;
    const enc: u16 = @intCast(sp);
    if (sp_at[tgt] == invalid_u16) {
        sp_at[tgt] = enc;
        tos_at[tgt] = tos;
        return true;
    }
    if (sp_at[tgt] != enc) return false;
    if (sp == 0) return true;
    tos_at[tgt] = st.join_val(tos_at[tgt], tos) orelse return false;
    return true;
}

fn step_cert_quant(
    st: *CertState,
    inst: Inst,
    sp_at: []u16,
    tos_at: []AbsVal,
    rel: usize,
    len: usize,
) bool {
    assert(rel < len);
    assert(sp_at.len == len);
    if (inst.op == .quant_init) {
        if (inst.flags > 1 or inst.a >= max_abs_locals) return false;
        const setv = st.pop() orelse return false;
        if (setv.tag != .const_set_int or setv.lo > setv.hi) return false;
        st.locals[inst.a] = .{ .tag = .int_range, .lo = setv.lo, .hi = setv.hi };
        if (!record_edge(st, sp_at, tos_at, inst.b, st.sp + 1, .{ .tag = .bool_v })) return false;
        if (rel + 1 < len) {
            const top: AbsVal = if (st.sp > 0) st.stk[st.sp - 1] else .{};
            return record_edge(st, sp_at, tos_at, @intCast(rel + 1), st.sp, top);
        }
        return true;
    }
    const v = st.pop() orelse return false;
    if (!st.require_scalar(v, .bool_v)) return false;
    if (!record_edge(st, sp_at, tos_at, inst.a, st.sp + 1, .{ .tag = .bool_v })) return false;
    if (inst.b < len and sp_at[inst.b] != invalid_u16 and sp_at[inst.b] != st.sp) return false;
    return st.push(.{ .tag = .bool_v });
}

fn step_cert_control(
    st: *CertState,
    inst: Inst,
    sp_at: []u16,
    tos_at: []AbsVal,
    rel: usize,
    len: usize,
) bool {
    assert(rel < len);
    assert(sp_at.len == len);
    switch (inst.op) {
        .not_op, .to_bool => {
            const v = st.pop() orelse return false;
            if (!st.require_scalar(v, .bool_v)) return false;
            return st.push(.{ .tag = .bool_v });
        },
        .pop => return st.pop() != null,
        .dup => {
            if (st.sp == 0) return false;
            return st.push(st.stk[st.sp - 1]);
        },
        .clear_locals => return true,
        .jmp => {
            const top: AbsVal = if (st.sp > 0) st.stk[st.sp - 1] else .{};
            return record_edge(st, sp_at, tos_at, inst.a, st.sp, top);
        },
        .jmp_false, .jmp_true => {
            const v = st.pop() orelse return false;
            if (!st.require_scalar(v, .bool_v)) return false;
            if (inst.op == .jmp_false and v.vi != invalid_u16 and
                v.from_local != invalid_u16 and v.aux != value.none and inst.a > rel)
            {
                st.in_dom_guard = .{
                    .vi = v.vi,
                    .idx_local = v.from_local,
                    .key_vid = v.aux,
                    .until_pc = inst.a,
                };
            }
            const top: AbsVal = if (st.sp > 0) st.stk[st.sp - 1] else .{};
            return record_edge(st, sp_at, tos_at, inst.a, st.sp, top);
        },
        .jmp_false_keep, .jmp_true_keep, .imp_check => {
            const v = st.pop() orelse return false;
            if (!st.require_scalar(v, .bool_v)) return false;
            return record_edge(st, sp_at, tos_at, inst.a, st.sp + 1, .{ .tag = .bool_v });
        },
        .quant_init, .quant_next => return step_cert_quant(st, inst, sp_at, tos_at, rel, len),
        .ret_bool => {
            const v = st.pop() orelse return false;
            return st.require_scalar(v, .bool_v) and st.sp == 0;
        },
        else => return false,
    }
}

fn step_cert_inst(
    st: *CertState,
    inst: Inst,
    sp_at: []u16,
    tos_at: []AbsVal,
    rel: usize,
    len: usize,
) bool {
    assert(rel < len);
    assert(sp_at.len == len);
    return switch (inst.op) {
        .load_const,
        .load_packed_const,
        .load_def_cache,
        .load_local,
        .load_or_call_thunk,
        .store_local,
        .load_cur_slot,
        .load_cur_var,
        .load_nxt_var,
        .load_cur_var_field,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        .eq_cur_nxt_var,
        .call_def,
        => step_cert_load(st, inst),
        .add, .sub, .mod_op, .lt, .le, .gt, .ge, .eq, .ne, .eqv => step_cert_arith_or_cmp(st, inst),
        .field_access,
        .fcn_apply,
        .eq_nxt_var_except1,
        .eq_fcn_except1,
        .mk_record,
        .mk_set,
        .set_diff,
        .check_set,
        .check_in_set,
        .in_domain,
        => step_cert_compound(st, inst),
        .not_op,
        .to_bool,
        .pop,
        .dup,
        .clear_locals,
        .jmp,
        .jmp_false,
        .jmp_true,
        .jmp_false_keep,
        .jmp_true_keep,
        .imp_check,
        .quant_init,
        .quant_next,
        .ret_bool,
        => step_cert_control(st, inst, sp_at, tos_at, rel, len),
        else => false,
    };
}

/// Finds the trailing thunk pool `[thunk_jmp + 1 .. ret_bool)` emitted by `finish_unit_top_cache`.
pub fn find_body_end(code: []const Inst) usize {
    assert(code.len >= 2);
    assert(code[code.len - 1].op == .ret_bool);
    const ret_pc = code.len - 1;
    if (ret_pc < 4 or code[ret_pc - 1].op != .ret_thunk) return ret_pc;
    var i: usize = ret_pc - 1;
    while (i > 0) : (i -= 1) {
        if (code[i].op == .jmp and code[i].a == ret_pc) return i;
    }
    return ret_pc;
}

/// Pre-certifies trailing thunks inside `[body_end + 1 .. ret_pc)`.
fn certify_trailing_thunks(st: *CertState, code: []const Inst, body_end: usize) bool {
    assert(body_end < code.len);
    assert(code[code.len - 1].op == .ret_bool);
    const ret_pc = code.len - 1;
    if (body_end == ret_pc) return true;
    var sp_at: [max_unit_len]u16 = @splat(invalid_u16);
    var tos_at: [max_unit_len]AbsVal = @splat(.{});
    var p = body_end + 1;
    while (p < ret_pc) {
        st.sp = 0;
        var end = p;
        while (end < ret_pc and code[end].op != .ret_thunk) : (end += 1) {}
        if (end >= ret_pc or end < p + 2) return false;
        if (code[end - 2].op != .dup or code[end - 1].op != .store_local) return false;
        const slot = code[end - 1].a;
        if (slot >= max_abs_locals) return false;
        var q = p;
        while (q < end - 2) : (q += 1) {
            if (!join_at_pc(st, code, sp_at[0..code.len], tos_at[0..code.len], q)) return false;
            if (!step_cert_inst(
                st,
                code[q],
                sp_at[0..code.len],
                tos_at[0..code.len],
                q,
                code.len,
            )) {
                return false;
            }
        }
        if (st.sp != 1 or st.stk[0].tag == .unknown) return false;
        st.thunk_vals[slot] = st.stk[0];
        p = end + 1;
    }
    st.sp = 0;
    return true;
}

fn call0_obligs_closed(plan: *const ImpOptPlan) bool {
    assert(plan.n_call0 <= max_call0_obligs);
    assert(!plan.certified);
    for (plan.call0[0..plan.n_call0]) |co| {
        if (!co.need_eq_self) continue;
        switch (co.kind) {
            .none => return false,
            .bool_v, .small_int, .str_v => {},
            .record => {
                if (co.n_fields == 0) return false;
                for (co.fields[0..co.n_fields]) |f| {
                    if (f.kind == .none) return false;
                }
            },
            .fcn_int => if (co.dom_lo > co.dom_hi) return false,
        }
    }
    return true;
}

fn join_at_pc(
    st: *CertState,
    code: []const Inst,
    sp_at: []const u16,
    tos_at: []const AbsVal,
    rel: usize,
) bool {
    assert(rel < code.len);
    assert(sp_at.len == code.len);
    if (sp_at[rel] == invalid_u16) return true;
    const from_jmp = rel > 0 and (code[rel - 1].op == .jmp or code[rel - 1].op == .ret_bool);
    if (from_jmp) {
        st.sp = sp_at[rel];
        if (st.sp > 0) st.stk[st.sp - 1] = tos_at[rel];
        return true;
    }
    if (st.sp != sp_at[rel]) return false;
    if (st.sp > 0) {
        st.stk[st.sp - 1] = st.join_val(st.stk[st.sp - 1], tos_at[rel]) orelse return false;
    }
    return true;
}

/// Statically certifies an implied-action bytecode slice, collecting leaf-type and
/// 0-arg `call_def` runtime obligations. Conservative: any uncertified op returns `.{}`.
pub fn certify_imp_unit(
    model: *const CompiledModel,
    schema: *const PackedSchema,
    pool: *const ValuePool,
    def_cache: *const DefCache,
    extra_consts: []const ValueId,
    cp: CompiledPred,
    code: []const Inst,
) ImpOptPlan {
    assert(schema.active);
    assert(pool.consistent());
    if (!cp.masks_closed or !cp.is_pure_total or code.len < 2 or code.len > max_unit_len) {
        return .{};
    }
    const ret_pc = code.len - 1;
    if (code[ret_pc].op != .ret_bool) return .{};
    const body_end = find_body_end(code);
    var st: CertState = .{
        .model = model,
        .schema = schema,
        .pool = pool,
        .def_cache = def_cache,
        .extra_consts = extra_consts,
    };
    if (!certify_trailing_thunks(&st, code, body_end)) return .{};
    var sp_at: [max_unit_len]u16 = @splat(invalid_u16);
    var tos_at: [max_unit_len]AbsVal = @splat(.{});
    sp_at[0] = 0;
    var rel: usize = 0;
    while (rel < code.len) : (rel += 1) {
        if (rel >= st.in_dom_guard.until_pc) st.in_dom_guard = .{};
        if (rel == body_end and body_end < ret_pc) {
            if (!join_at_pc(&st, code, sp_at[0..code.len], tos_at[0..code.len], rel)) return .{};
            if (!step_cert_control(
                &st,
                code[rel],
                sp_at[0..code.len],
                tos_at[0..code.len],
                rel,
                code.len,
            )) return .{};
            rel = ret_pc - 1;
            continue;
        }
        if (!join_at_pc(&st, code, sp_at[0..code.len], tos_at[0..code.len], rel)) return .{};
        if (!step_cert_inst(
            &st,
            code[rel],
            sp_at[0..code.len],
            tos_at[0..code.len],
            rel,
            code.len,
        )) return .{};
    }
    if (!call0_obligs_closed(&st.plan)) return .{};
    st.plan.certified = true;
    return st.plan;
}
