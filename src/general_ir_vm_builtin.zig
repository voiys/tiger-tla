//! VmExec arithmetic, dyadic and builtin fast paths, inline contains.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const max_vm_stack = general_ir.max_vm_stack;
const ir_vm = @import("general_ir_vm.zig");
const VmExec = ir_vm.VmExec;
const FastDyadic = VmExec.FastDyadic;
const JitStatus = VmExec.JitStatus;
const RunCtx = VmExec.RunCtx;
const StepStatus = VmExec.StepStatus;
const SubSeqJit = VmExec.SubSeqJit;
const cached_append = VmExec.cached_append;
const cached_tail = VmExec.cached_tail;
const from_jit_status = VmExec.from_jit_status;
const map_err = VmExec.map_err;
const to_jit_status = VmExec.to_jit_status;
const try_int_of = VmExec.try_int_of;

pub inline fn exec_arith_fast(
    self: *VmExec,
    comptime op: Op,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const b = self.stack[sp.* - 1];
    const a = self.stack[sp.* - 2];
    if (ValuePool.is_small_int(a) and ValuePool.is_small_int(b)) {
        const r: ValueId = switch (op) {
            .lt => @intFromBool(a < b),
            .le => @intFromBool(a <= b),
            .gt => @intFromBool(a > b),
            .ge => @intFromBool(a >= b),
            .add => blk: {
                const sum = ValuePool.small_int_of(a) + ValuePool.small_int_of(b);
                break :blk pool.mk_int(sum) catch |err| return map_err(err);
            },
            .sub => blk: {
                const diff = ValuePool.small_int_of(a) - ValuePool.small_int_of(b);
                break :blk pool.mk_int(diff) catch |err| return map_err(err);
            },
            .dot_dot => pool.mk_interval(
                ValuePool.small_int_of(a),
                ValuePool.small_int_of(b),
            ) catch |err| return map_err(err),
            else => unreachable,
        };
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }
    const ea = pool.get(a);
    const eb = pool.get(b);
    if (ea.tag == .int_v and eb.tag == .int_v) {
        const r: ValueId = switch (op) {
            .lt => pool.mk_bool(ea.i < eb.i),
            .le => pool.mk_bool(ea.i <= eb.i),
            .gt => pool.mk_bool(ea.i > eb.i),
            .ge => pool.mk_bool(ea.i >= eb.i),
            .add => blk: {
                const sum = std.math.add(i64, ea.i, eb.i) catch {
                    return self.exec_arith_slow(op, pool, sp);
                };
                if (sum < value.tlc_int_min or sum > value.tlc_int_max) {
                    return self.exec_arith_slow(op, pool, sp);
                }
                break :blk pool.mk_int(sum) catch |err| return map_err(err);
            },
            .sub => blk: {
                const diff = std.math.sub(i64, ea.i, eb.i) catch {
                    return self.exec_arith_slow(op, pool, sp);
                };
                if (diff < value.tlc_int_min or diff > value.tlc_int_max) {
                    return self.exec_arith_slow(op, pool, sp);
                }
                break :blk pool.mk_int(diff) catch |err| return map_err(err);
            },
            .dot_dot => pool.mk_interval(ea.i, eb.i) catch |err| return map_err(err),
            else => unreachable,
        };
        sp.* -= 1;
        self.stack[sp.* - 1] = r;
        return .ok;
    }
    return self.exec_arith_slow(op, pool, sp);
}

pub noinline fn exec_arith_slow(
    self: *VmExec,
    op: Op,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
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

pub inline fn map_err_jit(err: value.Error) JitStatus {
    assert(err == error.OutOfMemory or err == error.EvalFailed);
    return if (err == error.OutOfMemory) .oom else .eval_failed;
}

pub inline fn exec_builtin_fast_jit(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    sp: *usize,
) JitStatus {
    const argc = inst.b;
    assert(sp.* >= argc);
    assert(rc.pool.empty_set != none);
    const pool = rc.pool;
    const fn_id: stdlib.Fn = @fromBackingInt(@intCast(inst.a));
    const base = sp.* - argc;
    switch (fn_id) {
        .len => {
            const s = self.stack[base];
            if (pool.tag(s) == .tuple) {
                self.stack[base] = pool.mk_int(pool.fcn_len(s)) catch |err|
                    return map_err_jit(err);
                sp.* = base + 1;
                return .ok;
            }
        },
        .head => {
            const s = self.stack[base];
            if (pool.tag(s) == .tuple and pool.fcn_len(s) > 0) {
                self.stack[base] = pool.kid(s, 0);
                sp.* = base + 1;
                return .ok;
            }
        },
        .tail => {
            const s = self.stack[base];
            if (pool.tag(s) == .tuple and pool.fcn_len(s) > 0) {
                const hit = cached_tail(rc, pool, s) catch return .oom;
                self.stack[base] = hit orelse
                    (pool.mk_tuple_tail(s) catch |err| return map_err_jit(err));
                sp.* = base + 1;
                return .ok;
            }
        },
        .append => {
            const s = self.stack[base];
            if (pool.tag(s) == .tuple) {
                const x = self.stack[base + 1];
                const hit = cached_append(rc, pool, s, x) catch return .oom;
                self.stack[base] = hit orelse
                    (pool.mk_tuple_append(s, x) catch |err| return map_err_jit(err));
                sp.* = base + 1;
                return .ok;
            }
        },
        .cardinality => {
            const s = self.stack[base];
            if (pool.is_sorted_set(s)) {
                self.stack[base] = pool.mk_int(pool.elem_count(s)) catch |err|
                    return map_err_jit(err);
                sp.* = base + 1;
                return .ok;
            }
        },
        .sub_seq, .dyadic_add, .dyadic_half, .dyadic_is_dyadic => {
            const st = self.exec_ext_builtin_fast_jit(fn_id, pool, base, sp);
            if (st != .miss) return @fromBackingInt(@intCast(@backingInt(st)));
        },
        else => {},
    }
    return to_jit_status(self.exec_builtin_slow(rc, inst, sp));
}

pub inline fn exec_ext_builtin_fast_jit(
    self: *VmExec,
    fn_id: stdlib.Fn,
    pool: *ValuePool,
    base: usize,
    sp: *usize,
) SubSeqJit {
    assert(base < sp.*);
    assert(pool.empty_set != none);
    return switch (fn_id) {
        .sub_seq => self.exec_sub_seq_fast_jit(pool, base, sp),
        .dyadic_add => self.exec_dyadic_add_fast(pool, base, sp),
        .dyadic_half => self.exec_dyadic_half_fast(pool, base, sp),
        .dyadic_is_dyadic => self.exec_dyadic_is_fast(pool, base, sp),
        else => unreachable,
    };
}

pub inline fn read_dyadic_cached(self: *VmExec, pool: *const ValuePool, r: ValueId) ?FastDyadic {
    assert(r != none);
    assert(pool.empty_set != none);
    const e = pool.get(r);
    if (e.tag != .record or e.n != 2) return null;
    if (self.dyadic_strings != pool.strings or self.dyadic_den_str == intern.invalid_id or
        self.dyadic_num_str == intern.invalid_id)
    {
        self.dyadic_strings = pool.strings;
        self.dyadic_den_str = pool.strings.lookup("den") orelse intern.invalid_id;
        self.dyadic_num_str = pool.strings.lookup("num") orelse intern.invalid_id;
        if (self.dyadic_den_str == intern.invalid_id or
            self.dyadic_num_str == intern.invalid_id) return null;
    }
    const kids = pool.kids_slice(r)[0..4];
    const v0 = try_int_of(pool, kids[2]) orelse return null;
    const v1 = try_int_of(pool, kids[3]) orelse return null;
    if (kids[0] == self.dyadic_den_str and kids[1] == self.dyadic_num_str) {
        return .{ .num = v1, .den = v0, .fnames = .{ kids[0], kids[1] }, .den_first = true };
    }
    if (kids[0] == self.dyadic_num_str and kids[1] == self.dyadic_den_str) {
        return .{ .num = v0, .den = v1, .fnames = .{ kids[0], kids[1] }, .den_first = false };
    }
    return null;
}

pub inline fn mk_dyadic_fast(
    pool: *ValuePool,
    num: i64,
    den: i64,
    fnames: [2]StrId,
    den_first: bool,
) value.Error!ValueId {
    assert(fnames[0] != fnames[1]);
    assert(pool.empty_set != none);
    const v_den = try pool.mk_int(den);
    const v_num = try pool.mk_int(num);
    const vals = if (den_first) [_]ValueId{ v_den, v_num } else [_]ValueId{ v_num, v_den };
    if (!ValuePool.is_scratch(vals[0]) and !ValuePool.is_scratch(vals[1])) {
        if (pool.find_perm_record2(fnames[0], fnames[1], vals[0], vals[1])) |hit| return hit;
    }
    return pool.mk_record_sorted(.scratch, &fnames, &vals);
}

pub inline fn reduce_dyadic(
    pool: *ValuePool,
    num: i64,
    den: i64,
    fnames: [2]StrId,
    den_first: bool,
) value.Error!ValueId {
    assert(den > 0);
    assert(pool.empty_set != none);
    var r_num: i64 = 0;
    var r_den: i64 = 1;
    if (num != 0) {
        const tz = @min(@ctz(@abs(num)), @ctz(@as(u64, @intCast(den))));
        r_num = num >> @intCast(tz);
        r_den = den >> @intCast(tz);
    }
    return mk_dyadic_fast(pool, r_num, r_den, fnames, den_first);
}

pub fn exec_dyadic_add_fast(self: *VmExec, pool: *ValuePool, base: usize, sp: *usize) SubSeqJit {
    assert(base + 2 <= sp.*);
    assert(pool.empty_set != none);
    const a = self.stack[base];
    const b = self.stack[base + 1];
    const pa = self.read_dyadic_cached(pool, a) orelse return .miss;
    if (pa.num == 0 and pa.den == 1) {
        self.stack[base] = b;
        sp.* = base + 1;
        return .ok;
    }
    const pb = self.read_dyadic_cached(pool, b) orelse return .miss;
    const max_den: i64 = @as(i64, 1) << 30;
    if (pa.den <= 0 or pb.den <= 0 or pa.den > max_den or pb.den > max_den) return .miss;
    if ((pa.den & (pa.den - 1)) != 0 or (pb.den & (pb.den - 1)) != 0) return .miss;
    const upa: u64 = @bitCast(pa.num -% value.tlc_int_min);
    const upb: u64 = @bitCast(pb.num -% value.tlc_int_min);
    if ((upa | upb) > 0xffff_ffff) return .miss;
    if (pb.num == 0 and pb.den == 1 and (pa.den == 1 or (pa.num & 1) != 0)) {
        self.stack[base] = a;
        sp.* = base + 1;
        return .ok;
    }
    const ta: u6 = @intCast(@ctz(@as(u64, @intCast(pa.den))));
    const tb: u6 = @intCast(@ctz(@as(u64, @intCast(pb.den))));
    const scale: u6 = @max(ta, tb);
    const qn = pb.num << (scale - tb);
    const pn = pa.num << (scale - ta);
    const sum = qn + pn;
    const uq: u64 = @bitCast(qn -% value.tlc_int_min);
    const up: u64 = @bitCast(pn -% value.tlc_int_min);
    const us: u64 = @bitCast(sum -% value.tlc_int_min);
    if ((uq | up | us) > 0xffff_ffff) return .miss;
    const d = @as(i64, 1) << scale;
    self.stack[base] = reduce_dyadic(pool, sum, d, pa.fnames, pa.den_first) catch |err| {
        return if (err == error.OutOfMemory) .oom else .eval_failed;
    };
    sp.* = base + 1;
    return .ok;
}

pub fn exec_dyadic_half_fast(self: *VmExec, pool: *ValuePool, base: usize, sp: *usize) SubSeqJit {
    assert(base + 1 <= sp.*);
    assert(pool.empty_set != none);
    const dp = self.read_dyadic_cached(pool, self.stack[base]) orelse return .miss;
    if (dp.den <= 0 or (dp.den & (dp.den - 1)) != 0) return .miss;
    const den2 = std.math.mul(i64, dp.den, 2) catch return .miss;
    if (den2 > value.tlc_int_max) return .miss;
    self.stack[base] = reduce_dyadic(pool, dp.num, den2, dp.fnames, dp.den_first) catch |err| {
        return if (err == error.OutOfMemory) .oom else .eval_failed;
    };
    sp.* = base + 1;
    return .ok;
}

pub fn exec_dyadic_is_fast(self: *VmExec, pool: *ValuePool, base: usize, sp: *usize) SubSeqJit {
    assert(base + 1 <= sp.*);
    assert(pool.empty_set != none);
    const dp = self.read_dyadic_cached(pool, self.stack[base]) orelse return .miss;
    const ok = if (dp.den <= 0)
        false
    else if ((dp.den & (dp.den - 1)) == 0 and dp.den <= (@as(i64, 1) << 30))
        true
    else if (dp.den <= 30)
        false
    else
        return .miss;
    self.stack[base] = @intFromBool(ok);
    sp.* = base + 1;
    return .ok;
}

pub inline fn exec_builtin_fast(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* <= max_vm_stack);
    assert(rc.pool.empty_set != none);
    return from_jit_status(self.exec_builtin_fast_jit(rc, inst, sp));
}

pub inline fn exec_sub_seq_fast_jit(
    self: *VmExec,
    pool: *ValuePool,
    base: usize,
    sp: *usize,
) SubSeqJit {
    assert(base + 3 <= sp.*);
    assert(pool.empty_tuple != none);
    const s = self.stack[base];
    const mv = self.stack[base + 1];
    const nv = self.stack[base + 2];
    if (pool.tag(s) != .tuple or pool.tag(mv) != .int_v or pool.tag(nv) != .int_v) return .miss;
    const m_i = pool.int_of(mv);
    const n_i = pool.int_of(nv);
    const slen: i64 = @intCast(pool.get(s).n);
    if (m_i > n_i) {
        self.stack[base] = pool.empty_tuple;
        sp.* = base + 1;
        return .ok;
    }
    if (m_i >= 1 and n_i <= slen) {
        const lo: usize = @intCast(m_i - 1);
        const hi: usize = @intCast(n_i);
        self.stack[base] = pool.mk_sub_tuple(s, lo, hi) catch |err| {
            return if (err == error.OutOfMemory) .oom else .eval_failed;
        };
        sp.* = base + 1;
        return .ok;
    }
    return .miss;
}

pub noinline fn exec_builtin_slow(
    self: *VmExec,
    rc: *const RunCtx,
    inst: Inst,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    const argc = inst.b;
    assert(sp.* >= argc);
    assert(rc.pool.empty_set != none);
    const args = self.stack[sp.* - argc .. sp.*];
    const r = stdlib.call(rc.ctx, @fromBackingInt(@intCast(inst.a)), args) catch |err| {
        return map_err(err);
    };
    sp.* -= argc;
    self.stack[sp.*] = r;
    sp.* += 1;
    return .ok;
}

pub inline fn exec_in_domain(
    self: *VmExec,
    want_in: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const obj = self.stack[sp.* - 1];
    const key = self.stack[sp.* - 2];
    const eo = pool.get(obj);
    if (eo.tag == .record) {
        const ek = pool.get(key);
        if (ek.tag == .str_v) {
            const hit = pool.record_field_fast(obj, ek.a) != null;
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
            return .ok;
        }
        if (eo.n == 0 and ek.deep) {
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(!want_in);
            return .ok;
        }
    } else if (eo.tag == .tuple) {
        const ek = pool.get(key);
        if (ek.tag == .int_v) {
            const hit = ek.i >= 1 and ek.i <= eo.n;
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
            return .ok;
        }
    } else if (eo.tag == .fcn and eo.deep) {
        if (pool.fcn_dom_contains_fast(obj, key)) |hit| {
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
            return .ok;
        }
    }
    return self.exec_in_domain_slow(want_in, pool, sp);
}

pub noinline fn exec_in_domain_slow(
    self: *VmExec,
    want_in: bool,
    pool: *ValuePool,
    sp: *usize,
) error{OutOfMemory}!StepStatus {
    assert(sp.* >= 2);
    assert(pool.empty_set != none);
    const obj = self.stack[sp.* - 1];
    const key = self.stack[sp.* - 2];
    const eo = pool.get(obj);
    if (eo.tag == .fcn and eo.deep) {
        if (eo.n == 0) {
            if (!pool.get(key).deep) pool.ensure(.deep, key) catch |err| return map_err(err);
            sp.* -= 1;
            self.stack[sp.* - 1] = pool.mk_bool(!want_in);
            return .ok;
        }
        const hit = (pool.fcn_find(obj, key) catch |err| return map_err(err)) != null;
        sp.* -= 1;
        self.stack[sp.* - 1] = pool.mk_bool(hit == want_in);
        return .ok;
    }
    const dom = pool.domain(obj) catch |err| return map_err(err);
    self.stack[sp.* - 1] = dom;
    return self.exec_membership(want_in, pool, sp);
}

pub fn try_inline_contains_leaf(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
    assert(s != none);
    assert(v != none);
    const es0 = pool.get(s);
    switch (es0.tag) {
        .interval => {
            const ev = pool.get(v);
            if (ev.tag == .int_v) return ev.i >= es0.i and ev.i <= pool.interval_hi(s);
            return null;
        },
        .inf_nat => {
            const ev = pool.get(v);
            if (ev.tag == .int_v) return ev.i >= 0;
            return null;
        },
        .inf_int, .inf_real => {
            if (pool.get(v).tag == .int_v) return true;
            return null;
        },
        .inf_string => {
            if (pool.get(v).tag == .str_v) return true;
            return null;
        },
        .any_set => return true,
        .set_enum => {
            const set_id = if (es0.b == 0) s else blk: {
                const c = pool.enum_slot(s);
                break :blk if (c != none) c else s;
            };
            const es = pool.get(set_id);
            if (es.n == 0 and es.b == 0 and es.deep and pool.get(v).deep) return false;
            if (es.n <= 8) {
                var all_known = es.b == 0 and es.deep;
                for (pool.kids_slice(set_id)[0..es.n]) |k| {
                    if (k == v) return true;
                    if (pool.try_cmp_scalar(k, v)) |ord| {
                        if (ord == .eq) return true;
                    } else {
                        if (es.b != 0) return null;
                        all_known = false;
                    }
                }
                if (all_known) return false;
            }
        },
        else => {},
    }
    return null;
}

pub fn try_inline_contains_scalar(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
    assert(s != none);
    assert(v != none);
    if (try_inline_contains_leaf(pool, s, v)) |hit| return hit;
    const es = pool.get(s);
    return switch (es.tag) {
        .cup => blk: {
            const a_hit = try_inline_contains_leaf(pool, es.a, v) orelse break :blk null;
            if (a_hit) break :blk true;
            break :blk try_inline_contains_leaf(pool, es.b, v);
        },
        .cap => blk: {
            const a_hit = try_inline_contains_leaf(pool, es.a, v) orelse break :blk null;
            if (!a_hit) break :blk false;
            break :blk try_inline_contains_leaf(pool, es.b, v);
        },
        .diff => blk: {
            const b_hit = try_inline_contains_leaf(pool, es.b, v) orelse break :blk null;
            if (b_hit) break :blk false;
            break :blk try_inline_contains_leaf(pool, es.a, v);
        },
        else => null,
    };
}

pub fn try_inline_contains_mid(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
    assert(s != none);
    assert(v != none);
    if (try_inline_contains_scalar(pool, s, v)) |hit| return hit;
    const es = pool.get(s);
    if (es.tag == .subset) {
        const ev = pool.get(v);
        if (ev.tag != .set_enum or ev.b != 0 or !ev.deep) return null;
        for (pool.kids_slice(v)[0..ev.n]) |elem| {
            const ok = try_inline_contains_scalar(pool, es.a, elem) orelse return null;
            if (!ok) return false;
        }
        return true;
    }
    if (es.tag == .seq_set) {
        const ev = pool.get(v);
        if (ev.tag != .tuple or !ev.deep) return null;
        for (pool.kids_slice(v)[0..ev.n]) |elem| {
            const ok = try_inline_contains_scalar(pool, es.a, elem) orelse return null;
            if (!ok) return false;
        }
        return true;
    }
    if (es.tag == .rec_set and es.n <= 4) {
        const ev = pool.get(v);
        if (ev.tag != .record) {
            if (ev.tag == .model_v and ev.b == 0) return false;
            if (ev.tag == .tuple and ev.n == 0) return false;
            return null;
        }
        if (ev.n != es.n) return false;
        const sk = pool.kids_slice(s);
        const vk = pool.kids_slice(v);
        if (!std.mem.eql(u32, sk[0..es.n], vk[0..ev.n])) return false;
        for (sk[es.n .. es.n * 2], vk[ev.n .. ev.n * 2]) |fs, fv| {
            const ok = try_inline_contains_scalar(pool, fs, fv) orelse return null;
            if (!ok) return false;
        }
        return true;
    }
    return null;
}

pub fn try_inline_fcn_dom_match(pool: *const ValuePool, dom: ValueId, v: ValueId) ?bool {
    assert(dom != none);
    assert(v != none);
    const ev = pool.get(v);
    if (!ev.deep) return null;
    if (ev.tag == .fcn) {
        const ed = pool.get(dom);
        if (ed.tag == .set_enum and ed.b == 0 and ed.deep) {
            if (ev.n != ed.n) return false;
            if (std.mem.eql(u32, pool.kids_slice(dom)[0..ed.n], pool.kids_slice(v)[0..ev.n])) {
                return true;
            }
        }
        return null;
    }
    if (ev.tag == .tuple) {
        const ed = pool.get(dom);
        if (ed.tag == .interval) {
            const hi = pool.interval_hi(dom);
            if (ev.n == 0) return hi < ed.i;
            return ed.i == 1 and hi == @as(i64, ev.n);
        }
        return null;
    }
    return null;
}

pub inline fn try_inline_fcn_vals(
    pool: *const ValuePool,
    dom: ValueId,
    v: ValueId,
) union(enum) { unknown, no_match, vals: []const ValueId } {
    assert(dom != none);
    assert(v != none);
    const ev = pool.get(v);
    if (!ev.deep or !pool.is_fcn_like(v)) return .unknown;
    if (!(try_inline_fcn_dom_match(pool, dom, v) orelse return .unknown)) return .no_match;
    return .{ .vals = if (ev.tag == .tuple)
        pool.kids_slice(v)[0..ev.n]
    else
        pool.kids_slice(v)[ev.n .. ev.n * 2] };
}

pub fn try_inline_contains_compound(pool: *const ValuePool, s: ValueId, v: ValueId) ?bool {
    assert(s != none);
    assert(v != none);
    if (try_inline_contains_mid(pool, s, v)) |hit| return hit;
    const es = pool.get(s);
    if (es.tag != .fcn_set) return null;
    const vals = switch (try_inline_fcn_vals(pool, es.a, v)) {
        .unknown => return null,
        .no_match => return false,
        .vals => |vs| vs,
    };
    const ec = pool.get(es.b);
    if (ec.tag == .fcn_set) {
        for (vals) |fv| {
            const inner = switch (try_inline_fcn_vals(pool, ec.a, fv)) {
                .unknown => return null,
                .no_match => return false,
                .vals => |vs| vs,
            };
            for (inner) |iv| {
                if (!(try_inline_contains_mid(pool, ec.b, iv) orelse return null)) return false;
            }
        }
        return true;
    }
    for (vals) |fv| {
        if (!(try_inline_contains_mid(pool, es.b, fv) orelse return null)) return false;
    }
    return true;
}
