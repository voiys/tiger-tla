//! Lowerer: relational (`=`, `\subseteq`, `\in`) encodings over symbolic sets.

const std = @import("std");
const assert = std.debug.assert;
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Range = @import("symbolic_types.zig").Range;
const SymVal = @import("symbolic_types.zig").SymVal;
const SymValId = @import("symbolic_types.zig").SymValId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const SymError = schema_mod.SymError;
const collect_small_set = schema_mod.collect_small_set;
const RelComb = Lowerer.RelComb;
const RelKind = Lowerer.RelKind;
const RelStepRes = Lowerer.RelStepRes;
const RelTask = Lowerer.RelTask;
const RelWalk = Lowerer.RelWalk;
const composite_len = Lowerer.composite_len;
const is_set_sym = Lowerer.is_set_sym;

pub fn eval_rel(self: *Lowerer, kind0: RelKind, a0: SymValId, b0: SymValId) SymError!smt.Lit {
    assert(a0 < self.vals.items.len);
    assert(b0 < self.vals.items.len);
    assert(kind0 != .imp_in);
    var w: RelWalk = .{ .gpa = self.gpa };
    defer w.deinit();
    w.push_rel(kind0, a0, b0);
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        if (steps >= 16384) return error.Unsupported;
        const top = &w.stack[w.sp - 1];
        if (top.stage == 0) {
            const st = switch (top.kind) {
                .eq => try self.open_rel_eq(top, &w),
                .subseteq => try self.open_rel_subseteq(top, &w),
                .in_set => try self.open_rel_in_set(top, &w),
                .imp_in => self.open_rel_imp_in(top, &w),
            };
            if (st == .resolved) {
                try self.apply_rel_guard(top.*, &w);
                w.sp -= 1;
            }
            continue;
        }
        const lit = try self.combine_rel_slice(top.comb, w.res.items[top.base..]);
        w.res.items.len = top.base;
        try w.res.append(self.gpa, lit);
        try self.apply_rel_guard(top.*, &w);
        w.sp -= 1;
    }
    assert(w.res.items.len == 1);
    return w.res.items[0];
}

pub fn apply_rel_guard(self: *Lowerer, t: RelTask, w: *RelWalk) SymError!void {
    assert(w.res.items.len > 0);
    assert(t.guard < (1 << 31));
    if (t.guard == smt.lit_true) return;
    const last = w.res.items.len - 1;
    w.res.items[last] = if (t.guard_is_imp)
        try self.solver.mk_imp(t.guard, w.res.items[last])
    else
        try self.solver.mk_and(&.{ w.res.items[last], t.guard });
}

pub fn combine_rel_slice(self: *Lowerer, comb: RelComb, slice: []const smt.Lit) SymError!smt.Lit {
    assert(comb != .none);
    assert(slice.len < invalid);
    return switch (comb) {
        .and_all => self.solver.mk_and(slice),
        .or_all => self.solver.mk_or(slice),
        .diff_pair => blk: {
            assert(slice.len == 2);
            break :blk self.solver.mk_and(&.{ slice[0], smt.neg(slice[1]) });
        },
        .imp_pair => blk: {
            assert(slice.len == 2);
            break :blk self.solver.mk_imp(slice[0], slice[1]);
        },
        .none => unreachable,
    };
}

pub fn open_rel_imp_in(_: *Lowerer, top: *RelTask, w: *RelWalk) RelStepRes {
    assert(w.sp + 2 <= w.stack.len);
    assert(top.alt_set != invalid);
    w.open(top, .imp_pair);
    w.push(.{ .kind = .in_set, .a = top.a, .b = top.alt_set });
    w.push(.{ .kind = .in_set, .a = top.a, .b = top.b });
    return .pushed;
}

pub fn open_rel_eq(self: *Lowerer, top: *RelTask, w: *RelWalk) SymError!RelStepRes {
    assert(top.a < self.vals.items.len);
    assert(top.b < self.vals.items.len);
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    if (top.a == top.b) return w.resolve(smt.lit_true);
    const va = self.vals.items[top.a];
    const vb = self.vals.items[top.b];
    if (is_set_sym(va) and is_set_sym(vb)) return self.open_rel_set_eq(top, w);
    if (std.meta.activeTag(va) != std.meta.activeTag(vb)) return w.resolve(smt.lit_false);
    switch (va) {
        .bool_v => |la| {
            return w.resolve(try self.solver.mk_iff(la, vb.bool_v));
        },
        .int_v => |la| {
            try w.res.append(self.gpa, try self.solver.mk_eq(
                self.lin_slice(la),
                la.offset,
                self.lin_slice(vb.int_v),
                vb.int_v.offset,
            ));
            return .resolved;
        },
        .enum_v => |ea| {
            return w.resolve(try self.encode_enum_eq(ea, vb.enum_v));
        },
        .tuple_v, .record_v, .fcn_v => return self.push_rel_eq_children(va, vb, top, w),
        else => return error.Unsupported,
    }
}

pub fn open_rel_set_eq(self: *Lowerer, top: *RelTask, w: *RelWalk) SymError!RelStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.a < self.vals.items.len);
    assert(top.b < self.vals.items.len);
    const va = self.vals.items[top.a];
    const vb = self.vals.items[top.b];
    if (va == .set_const and vb == .set_const) {
        const ta = self.env.pool.get(va.set_const).tag;
        const tb = self.env.pool.get(vb.set_const).tag;
        if ((ta == .inf_nat or ta == .inf_int) and (tb == .inf_nat or tb == .inf_int)) {
            return w.resolve(if (ta == tb) smt.lit_true else smt.lit_false);
        }
    }
    if (try self.try_encode_concrete_set_eq(top.a, top.b)) |lit| {
        return w.resolve(lit);
    }
    if (w.sp + 2 > w.stack.len) return error.Unsupported;
    w.open(top, .and_all);
    w.push(.{ .kind = .subseteq, .a = top.b, .b = top.a });
    w.push(.{ .kind = .subseteq, .a = top.a, .b = top.b });
    return .pushed;
}

pub fn rel_eq_match_len(self: *const Lowerer, va: SymVal, vb: SymVal) SymError!?usize {
    assert(std.meta.activeTag(va) == std.meta.activeTag(vb));
    assert(self.env.frozen);
    switch (va) {
        .tuple_v => |ta| return if (ta.len == vb.tuple_v.len) ta.len else null,
        .record_v => |ra| {
            if (ra.len != vb.record_v.len) return null;
            for (0..ra.len) |i| {
                if (self.fields.items[ra.start + i].name !=
                    self.fields.items[vb.record_v.start + i].name) return null;
            }
            return ra.len;
        },
        .fcn_v => |fa| {
            if (fa.len != vb.fcn_v.len) return null;
            for (0..fa.len) |i| {
                const ea = self.fcn_entries.items[fa.start + i];
                const eb = self.fcn_entries.items[vb.fcn_v.start + i];
                const same = self.env.pool.value_eq(ea.key, eb.key) catch
                    return error.EvalFailed;
                if (!same) return null;
            }
            return fa.len;
        },
        else => unreachable,
    }
}

pub fn push_rel_eq_children(
    self: *Lowerer,
    va: SymVal,
    vb: SymVal,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(std.meta.activeTag(va) == std.meta.activeTag(vb));
    assert(w.sp <= w.stack.len);
    const n = (try self.rel_eq_match_len(va, vb)) orelse return w.resolve(smt.lit_false);
    if (n == 0) return w.resolve(smt.lit_true);
    if (w.sp + n > w.stack.len) return error.Unsupported;
    w.open(top, .and_all);
    for (0..n) |i| {
        const pa: [2]SymValId = switch (va) {
            .tuple_v => |ta| .{
                self.val_ids.items[ta.start + i],
                self.val_ids.items[vb.tuple_v.start + i],
            },
            .record_v => |ra| .{
                self.fields.items[ra.start + i].val,
                self.fields.items[vb.record_v.start + i].val,
            },
            .fcn_v => |fa| .{
                self.fcn_entries.items[fa.start + i].val,
                self.fcn_entries.items[vb.fcn_v.start + i].val,
            },
            else => unreachable,
        };
        w.push(.{ .kind = .eq, .a = pa[0], .b = pa[1] });
    }
    return .pushed;
}

pub fn open_rel_subseteq(self: *Lowerer, top: *RelTask, w: *RelWalk) SymError!RelStepRes {
    assert(top.a < self.vals.items.len);
    assert(top.b < self.vals.items.len);
    assert(w.sp <= w.stack.len);
    if (top.a == top.b) return w.resolve(smt.lit_true);
    const va = self.vals.items[top.a];
    if (!is_set_sym(va)) return w.resolve(smt.lit_false);
    if (!is_set_sym(self.vals.items[top.b])) return error.Unsupported;
    switch (va) {
        .fin_set_v => |r| {
            if (r.len == 0) return w.resolve(smt.lit_true);
            if (w.sp + r.len > w.stack.len) return error.Unsupported;
            w.open(top, .and_all);
            for (0..r.len) |i| {
                const el = self.set_elems.items[r.start + i];
                const ks = try self.sym_from_const_value(el.key);
                w.push(.{
                    .kind = .in_set,
                    .a = ks,
                    .b = top.b,
                    .guard = el.lit,
                    .guard_is_imp = true,
                });
            }
            return .pushed;
        },
        .set_enum => |r| {
            if (r.len == 0) return w.resolve(smt.lit_true);
            if (w.sp + r.len > w.stack.len) return error.Unsupported;
            w.open(top, .and_all);
            for (0..r.len) |i| {
                w.push(.{
                    .kind = .in_set,
                    .a = self.val_ids.items[r.start + i],
                    .b = top.b,
                });
            }
            return .pushed;
        },
        .set_const, .set_interval => return self.open_rel_subset_const(top, w),
        .set_bin => |sb| return self.open_rel_subset_bin(sb, top, w),
        else => return error.Unsupported,
    }
}

pub fn open_rel_subset_const(self: *Lowerer, top: *RelTask, w: *RelWalk) SymError!RelStepRes {
    assert(top.a < self.vals.items.len);
    assert(w.sp <= w.stack.len);
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(self.gpa);
    if (!try self.extract_const_domain(top.a, &elems)) return error.Unsupported;
    if (elems.items.len == 0) return w.resolve(smt.lit_true);
    if (w.sp + elems.items.len > w.stack.len) return error.Unsupported;
    w.open(top, .and_all);
    for (elems.items) |kv| {
        w.push(.{
            .kind = .in_set,
            .a = try self.sym_from_const_value(kv),
            .b = top.b,
        });
    }
    return .pushed;
}

pub fn open_rel_subset_bin(
    self: *Lowerer,
    sb: anytype,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(top.a < self.vals.items.len);
    assert(w.sp <= w.stack.len);
    if (sb.kind == .cup) {
        if (w.sp + 2 > w.stack.len) return error.Unsupported;
        w.open(top, .and_all);
        w.push(.{ .kind = .subseteq, .a = sb.b, .b = top.b });
        w.push(.{ .kind = .subseteq, .a = sb.a, .b = top.b });
        return .pushed;
    }
    var cands: std.ArrayList(SymValId) = .empty;
    defer cands.deinit(self.gpa);
    if (!try self.collect_cand_sym_elems(top.a, &cands)) return error.Unsupported;
    if (cands.items.len == 0) return w.resolve(smt.lit_true);
    if (w.sp + cands.items.len + 2 > w.stack.len) return error.Unsupported;
    w.open(top, .and_all);
    for (cands.items) |cid| {
        w.push(.{ .kind = .imp_in, .a = cid, .b = top.a, .alt_set = top.b });
    }
    return .pushed;
}

pub fn open_rel_in_set(self: *Lowerer, top: *RelTask, w: *RelWalk) SymError!RelStepRes {
    assert(top.a < self.vals.items.len);
    assert(top.b < self.vals.items.len);
    assert(w.sp <= w.stack.len);
    const x = top.a;
    switch (self.vals.items[top.b]) {
        .set_const => |sv| return self.open_rel_in_const(x, sv, top, w),
        .set_interval => |iv| {
            return w.resolve(try self.encode_in_sym_interval(x, iv.lo, iv.hi));
        },
        .set_enum => |r| {
            if (r.len == 0) return w.resolve(smt.lit_false);
            if (w.sp + r.len > w.stack.len) return error.Unsupported;
            w.open(top, .or_all);
            for (0..r.len) |i| {
                w.push(.{ .kind = .eq, .a = x, .b = self.val_ids.items[r.start + i] });
            }
            return .pushed;
        },
        .fin_set_v => |r| return self.open_rel_in_fin_set(x, r, top, w),
        .set_powerset => |base_s| {
            if (w.sp + 1 > w.stack.len) return error.Unsupported;
            w.open(top, .and_all);
            w.push(.{ .kind = .subseteq, .a = x, .b = base_s });
            return .pushed;
        },
        .set_bin => |sb| {
            if (w.sp + 2 > w.stack.len) return error.Unsupported;
            w.open(top, switch (sb.kind) {
                .cup => .or_all,
                .cap => .and_all,
                .diff => .diff_pair,
            });
            w.push(.{ .kind = .in_set, .a = x, .b = sb.b });
            w.push(.{ .kind = .in_set, .a = x, .b = sb.a });
            return .pushed;
        },
        .set_rec => |rs| return self.push_in_sym_compound(x, rs, true, top, w),
        .set_fcn => |sf| return self.push_in_sym_fcn_set(x, sf.dom, sf.range, top, w),
        .set_cross => |cr| return self.push_in_sym_compound(x, cr, false, top, w),
        else => return error.Unsupported,
    }
}

pub fn open_rel_in_fin_set(
    self: *Lowerer,
    x: SymValId,
    r: Range,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(x < self.vals.items.len);
    assert(@as(usize, r.start) + r.len <= self.set_elems.items.len);
    var live: usize = 0;
    for (0..r.len) |i| {
        if (self.set_elems.items[r.start + i].lit != smt.lit_false) live += 1;
    }
    if (live == 0) return w.resolve(smt.lit_false);
    if (w.sp + live > w.stack.len) return error.Unsupported;
    w.open(top, .or_all);
    for (0..r.len) |i| {
        const el = self.set_elems.items[r.start + i];
        if (el.lit == smt.lit_false) continue;
        const ks = try self.sym_from_const_value(el.key);
        w.push(.{ .kind = .eq, .a = x, .b = ks, .guard = el.lit });
    }
    return .pushed;
}

pub fn open_rel_in_const_compound(
    self: *Lowerer,
    x: SymValId,
    e: anytype,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(w.sp > 0);
    assert(x < self.vals.items.len);
    if (e.tag == .fcn_set) {
        var dom: std.ArrayList(ValueId) = .empty;
        defer dom.deinit(self.gpa);
        if (!try collect_small_set(self.gpa, self.env, e.a, max_fcn_dom, &dom)) {
            return error.Unsupported;
        }
        const rng_sym = try self.add_val(.{ .set_const = e.b });
        return self.push_in_fcn_members(x, dom.items, rng_sym, top, w);
    }
    if (w.sp + 2 > w.stack.len) return error.Unsupported;
    const sa = try self.add_val(.{ .set_const = e.a });
    const sb = try self.add_val(.{ .set_const = e.b });
    w.open(top, switch (e.tag) {
        .cup => .or_all,
        .cap => .and_all,
        .diff => .diff_pair,
        else => unreachable,
    });
    w.push(.{ .kind = .in_set, .a = x, .b = sb });
    w.push(.{ .kind = .in_set, .a = x, .b = sa });
    return .pushed;
}

pub fn open_rel_in_const(
    self: *Lowerer,
    x: SymValId,
    sv: ValueId,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(w.sp > 0);
    assert(sv != none_val);
    assert(x < self.vals.items.len);
    const e = self.env.pool.get(sv);
    switch (e.tag) {
        .inf_nat, .inf_int, .interval => {
            return w.resolve(try self.encode_in_const_scalar(x, sv));
        },
        .set_enum => {
            if (e.n == 0) return w.resolve(smt.lit_false);
            if (w.sp + e.n > w.stack.len) return error.Unsupported;
            w.open(top, .or_all);
            for (0..e.n) |i| {
                const kv = self.env.pool.kid(sv, @intCast(i));
                w.push(.{
                    .kind = .eq,
                    .a = x,
                    .b = try self.sym_from_const_value(kv),
                });
            }
            return .pushed;
        },
        .subset => {
            if (w.sp + 1 > w.stack.len) return error.Unsupported;
            const base_sym = try self.add_val(.{ .set_const = e.a });
            w.open(top, .and_all);
            w.push(.{ .kind = .subseteq, .a = x, .b = base_sym });
            return .pushed;
        },
        .rec_set => return self.push_in_const_compound(x, sv, e.n, true, top, w),
        .cross => return self.push_in_const_compound(x, sv, e.n, false, top, w),
        .fcn_set, .cup, .cap, .diff => {
            return self.open_rel_in_const_compound(x, e, top, w);
        },
        else => return error.Unsupported,
    }
}

pub fn encode_in_sym_interval(
    self: *Lowerer,
    x: SymValId,
    lo_id: SymValId,
    hi_id: SymValId,
) SymError!smt.Lit {
    assert(x < self.vals.items.len);
    assert(lo_id < self.vals.items.len);
    assert(hi_id < self.vals.items.len);
    if (self.vals.items[x] != .int_v) return smt.lit_false;
    if (self.vals.items[lo_id] != .int_v or self.vals.items[hi_id] != .int_v) {
        return error.Unsupported;
    }
    const vx = self.vals.items[x].int_v;
    const vlo = self.vals.items[lo_id].int_v;
    const vhi = self.vals.items[hi_id].int_v;
    const ge = try self.solver.mk_ge(
        self.lin_slice(vx),
        vx.offset,
        self.lin_slice(vlo),
        vlo.offset,
    );
    const le = try self.solver.mk_le(
        self.lin_slice(vx),
        vx.offset,
        self.lin_slice(vhi),
        vhi.offset,
    );
    return self.solver.mk_and(&.{ ge, le });
}

pub fn push_in_sym_compound(
    self: *Lowerer,
    x: SymValId,
    rng: Range,
    is_rec: bool,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(x < self.vals.items.len);
    assert(w.sp <= w.stack.len);
    const xv = self.vals.items[x];
    const expected: std.meta.Tag(SymVal) = if (is_rec) .record_v else .tuple_v;
    if (xv != expected or composite_len(xv) != rng.len) return w.resolve(smt.lit_false);
    if (w.sp + rng.len > w.stack.len) return error.Unsupported;
    if (is_rec) {
        const xr = xv.record_v;
        for (0..rng.len) |i| {
            if (self.fields.items[xr.start + i].name != self.fields.items[rng.start + i].name) {
                return w.resolve(smt.lit_false);
            }
        }
    }
    w.open(top, .and_all);
    for (0..rng.len) |i| {
        const b = if (is_rec)
            self.fields.items[rng.start + i].val
        else
            self.val_ids.items[rng.start + i];
        w.push(.{ .kind = .in_set, .a = self.composite_child(xv, i), .b = b });
    }
    return .pushed;
}

pub fn push_in_sym_fcn_set(
    self: *Lowerer,
    x: SymValId,
    dom_id: SymValId,
    rng_id: SymValId,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(x < self.vals.items.len);
    assert(dom_id < self.vals.items.len);
    var dom_elems: std.ArrayList(ValueId) = .empty;
    defer dom_elems.deinit(self.gpa);
    if (!try self.extract_const_domain(dom_id, &dom_elems)) return error.Unsupported;
    return self.push_in_fcn_members(x, dom_elems.items, rng_id, top, w);
}

pub fn push_in_fcn_members(
    self: *Lowerer,
    x: SymValId,
    dom: []const ValueId,
    rng_id: SymValId,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(x < self.vals.items.len);
    assert(w.sp <= w.stack.len);
    if (w.sp + dom.len > w.stack.len) return error.Unsupported;
    if (!try self.fcn_dom_matches(x, dom)) return w.resolve(smt.lit_false);
    w.open(top, .and_all);
    const xv = self.vals.items[x];
    for (0..composite_len(xv)) |i| {
        w.push(.{ .kind = .in_set, .a = self.composite_child(xv, i), .b = rng_id });
    }
    return .pushed;
}

pub fn fcn_dom_matches(self: *const Lowerer, x: SymValId, dom: []const ValueId) SymError!bool {
    assert(x < self.vals.items.len);
    assert(dom.len <= max_fcn_dom);
    switch (self.vals.items[x]) {
        .tuple_v => |t| return t.len == dom.len and
            (dom.len == 0 or self.env.pool.is_one_to_n(dom)),
        .record_v => |r| {
            if (r.len != dom.len) return false;
            for (0..r.len) |i| {
                if (self.env.pool.tag(dom[i]) != .str_v or
                    self.env.pool.str_of(dom[i]) != self.fields.items[r.start + i].name)
                {
                    return false;
                }
            }
            return true;
        },
        .fcn_v => |f| {
            if (f.len != dom.len) return false;
            for (0..f.len) |i| {
                const fe = self.fcn_entries.items[f.start + i];
                const same = self.env.pool.value_eq(fe.key, dom[i]) catch
                    return error.EvalFailed;
                if (!same) return false;
            }
            return true;
        },
        else => return false,
    }
}

pub fn push_in_const_compound(
    self: *Lowerer,
    x: SymValId,
    sv: ValueId,
    n: u32,
    is_rec: bool,
    top: *RelTask,
    w: *RelWalk,
) SymError!RelStepRes {
    assert(x < self.vals.items.len);
    assert(sv != none_val);
    const xv = self.vals.items[x];
    const expected: std.meta.Tag(SymVal) = if (is_rec) .record_v else .tuple_v;
    if (xv != expected or composite_len(xv) != n) return w.resolve(smt.lit_false);
    if (w.sp + n > w.stack.len) return error.Unsupported;
    if (is_rec) {
        const xr = xv.record_v;
        for (0..n) |i| {
            if (self.fields.items[xr.start + i].name != self.env.pool.kid(sv, @intCast(i))) {
                return w.resolve(smt.lit_false);
            }
        }
    }
    w.open(top, .and_all);
    const set_off: u32 = if (is_rec) n else 0;
    for (0..n) |i| {
        const fset = self.env.pool.kid(sv, set_off + @as(u32, @intCast(i)));
        const fsym = try self.add_val(.{ .set_const = fset });
        w.push(.{ .kind = .in_set, .a = self.composite_child(xv, i), .b = fsym });
    }
    return .pushed;
}
