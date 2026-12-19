//! Lowerer: fresh-like value copies, finite-set universes and set materialization.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const smt = @import("smt.zig");
const schema_mod = @import("symbolic_schema.zig");

const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Range = @import("symbolic_types.zig").Range;
const SetBinKind = @import("symbolic_types.zig").SetBinKind;
const SymVal = @import("symbolic_types.zig").SymVal;
const SymValId = @import("symbolic_types.zig").SymValId;
const ValueId = value.ValueId;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const SymError = schema_mod.SymError;
const collect_small_set = schema_mod.collect_small_set;
const CandCkpt = Lowerer.CandCkpt;
const FreshItem = Lowerer.FreshItem;
const FreshWalk = Lowerer.FreshWalk;
const MatFrame = Lowerer.MatFrame;
const composite_len = Lowerer.composite_len;

pub fn open_fresh_item(self: *Lowerer, top: *FreshItem, w: *FreshWalk) SymError!bool {
    assert(top.tmpl < self.vals.items.len);
    assert(w.sp > 0);
    return self.open_fresh_like(self.vals.items[top.tmpl], top, w);
}

pub fn close_fresh_item(
    self: *Lowerer,
    top: FreshItem,
    kids: []const SymValId,
) SymError!SymValId {
    assert(top.stage == 1);
    assert(top.tmpl < self.vals.items.len);
    return self.finish_ite_composite(self.vals.items[top.tmpl], kids);
}

/// Fresh unconstrained symbolic value matching the shape of `tmpl` (arbitrary nesting).
pub fn alloc_fresh_like(self: *Lowerer, root: SymValId) SymError!SymValId {
    assert(root < self.vals.items.len);
    assert(self.env.frozen);
    return self.run_sym_walk(FreshItem, .{ .tmpl = root }, open_fresh_item, close_fresh_item);
}

pub fn open_fresh_like(self: *Lowerer, sv: SymVal, top: *FreshItem, w: *FreshWalk) SymError!bool {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    switch (sv) {
        .bool_v => try w.res.append(self.gpa, try self.mk_bool_val(try self.solver.new_bool())),
        .int_v => try w.res.append(self.gpa, try self.mk_int_var(try self.solver.new_int())),
        .enum_v => try w.res.append(self.gpa, try self.mk_enum_sym()),
        .fin_set_v => |r| {
            const start: u32 = @intCast(self.set_elems.items.len);
            try self.set_elems.ensureUnusedCapacity(self.gpa, r.len);
            for (0..r.len) |i| {
                self.set_elems.appendAssumeCapacity(.{
                    .key = self.set_elems.items[r.start + i].key,
                    .lit = try self.solver.new_bool(),
                });
            }
            const fv = try self.add_val(.{ .fin_set_v = .{ .start = start, .len = r.len } });
            try w.res.append(self.gpa, fv);
        },
        .tuple_v, .record_v, .fcn_v => {
            try self.push_fresh_children(sv, top, w);
            return false;
        },
        else => return error.Unsupported,
    }
    return true;
}

pub fn push_fresh_children(
    self: *Lowerer,
    sv: SymVal,
    top: *FreshItem,
    w: *FreshWalk,
) SymError!void {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const n = composite_len(sv);
    if (n > max_fcn_dom or w.sp + n > w.stack.len) return error.Unsupported;
    w.open_stage(top);
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        w.push(.{ .tmpl = self.composite_child(sv, k) });
    }
}

// ---------------------------------------------------------------- Finite-domain set encoding

pub fn is_set_sym(v: SymVal) bool {
    comptime assert(@typeInfo(SymVal).@"union".field_names.len >= 13);
    return switch (v) {
        .set_const,
        .set_interval,
        .set_enum,
        .set_bin,
        .set_rec,
        .set_fcn,
        .set_cross,
        .fin_set_v,
        .set_powerset,
        => true,
        else => false,
    };
}

/// Collects candidate universe elements for any finite set expression (iterative).
pub fn collect_fin_universe(
    self: *Lowerer,
    root: SymValId,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(root < self.vals.items.len);
    assert(self.env.frozen);
    var stack: [64]SymValId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 512) return false;
        sp -= 1;
        const id = stack[sp];
        switch (self.vals.items[id]) {
            .fin_set_v => |r| {
                for (0..r.len) |i| {
                    try out.append(self.gpa, self.set_elems.items[r.start + i].key);
                }
            },
            .set_const, .set_interval => {
                if (!try self.extract_const_leaf(id, out)) return false;
            },
            .set_enum => |r| {
                if (!try self.collect_enum_set_universe(r, out)) return false;
            },
            .set_bin => |sb| {
                if (sp + 2 > stack.len) return false;
                stack[sp] = sb.a;
                stack[sp + 1] = sb.b;
                sp += 2;
            },
            else => return false,
        }
        if (out.items.len > max_fcn_dom * 4) return false;
    }
    return true;
}

pub fn collect_enum_set_universe(
    self: *Lowerer,
    r: Range,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(@as(usize, r.start) + r.len <= self.val_ids.items.len);
    assert(self.env.frozen);
    for (0..r.len) |i| {
        const eid = self.val_ids.items[r.start + i];
        if (self.try_const_value_of(eid)) |cv| {
            try out.append(self.gpa, cv);
            continue;
        }
        switch (self.vals.items[eid]) {
            .enum_v => {
                if (self.enums.vals.items.len > max_fcn_dom) return false;
                try out.appendSlice(self.gpa, self.enums.vals.items);
            },
            .bool_v => {
                try out.append(self.gpa, self.env.pool.mk_bool(false));
                try out.append(self.gpa, self.env.pool.mk_bool(true));
            },
            else => return false,
        }
    }
    return true;
}

pub fn canonicalize_universe(
    self: *Lowerer,
    raw: []const ValueId,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(raw.len <= max_fcn_dom * 8);
    assert(self.env.frozen);
    if (raw.len == 0) return true;
    const sv = self.env.pool.mk_set(raw) catch return error.EvalFailed;
    return collect_small_set(self.gpa, self.env, sv, max_fcn_dom, out);
}

pub fn find_in_sorted_keys(
    self: *Lowerer,
    keys: []const ValueId,
    target: ValueId,
) error{OutOfMemory}!?usize {
    assert(target != none_val);
    assert(keys.len <= max_fcn_dom * 4);
    for (keys, 0..) |k, i| {
        if (k == target) return i;
        const eq = self.env.pool.value_eq(k, target) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => false,
        };
        if (eq) return i;
    }
    return null;
}

/// Materializes a finite set expression over sorted `univ`: fills `bits_out[0..univ.len]`
/// and returns a literal that holds iff the set contains NO element outside `univ`.
pub fn materialize_over_universe(
    self: *Lowerer,
    root: SymValId,
    univ: []const ValueId,
    bits_out: []smt.Lit,
) SymError!smt.Lit {
    assert(root < self.vals.items.len);
    assert(univ.len == bits_out.len);
    assert(univ.len <= max_fcn_dom);
    var stack: [64]MatFrame = undefined;
    var sp: usize = 1;
    stack[0] = .{ .id = root, .stage = 0 };
    var bit_stack: std.ArrayList(smt.Lit) = .empty;
    defer bit_stack.deinit(self.gpa);
    var out_stack: std.ArrayList(smt.Lit) = .empty;
    defer out_stack.deinit(self.gpa);
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 512) return error.Unsupported;
        const top = &stack[sp - 1];
        if (top.stage == 0) {
            switch (self.vals.items[top.id]) {
                .set_bin => |sb| {
                    if (sp + 2 > stack.len) return error.Unsupported;
                    top.stage = 1;
                    top.kind = sb.kind;
                    stack[sp] = .{ .id = sb.b, .stage = 0 };
                    stack[sp + 1] = .{ .id = sb.a, .stage = 0 };
                    sp += 2;
                },
                else => {
                    const base = bit_stack.items.len;
                    try bit_stack.resize(self.gpa, base + univ.len);
                    const out_lit = try self.materialize_leaf(
                        top.id,
                        univ,
                        bit_stack.items[base..][0..univ.len],
                    );
                    try out_stack.append(self.gpa, out_lit);
                    sp -= 1;
                },
            }
            continue;
        }
        try self.combine_materialized_bin(top.kind, univ.len, &bit_stack, &out_stack);
        sp -= 1;
    }
    assert(out_stack.items.len == 1);
    assert(bit_stack.items.len == univ.len);
    @memcpy(bits_out, bit_stack.items);
    return out_stack.items[0];
}

pub fn combine_materialized_bin(
    self: *Lowerer,
    kind: SetBinKind,
    n: usize,
    bit_stack: *std.ArrayList(smt.Lit),
    out_stack: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(out_stack.items.len >= 2);
    assert(bit_stack.items.len >= 2 * n);
    assert(n <= max_fcn_dom);
    const ob = out_stack.pop().?;
    const oa = out_stack.pop().?;
    const b_start = bit_stack.items.len - n;
    const a_start = b_start - n;
    for (0..n) |i| {
        const ba = bit_stack.items[a_start + i];
        const bb = bit_stack.items[b_start + i];
        bit_stack.items[a_start + i] = switch (kind) {
            .cup => try self.solver.mk_or(&.{ ba, bb }),
            .cap => try self.solver.mk_and(&.{ ba, bb }),
            .diff => try self.solver.mk_and(&.{ ba, smt.neg(bb) }),
        };
    }
    bit_stack.items.len = b_start;
    const combined_out = switch (kind) {
        .cup => try self.solver.mk_and(&.{ oa, ob }),
        .cap => try self.solver.mk_or(&.{ oa, ob }),
        .diff => oa,
    };
    try out_stack.append(self.gpa, combined_out);
}

pub fn materialize_leaf(
    self: *Lowerer,
    id: SymValId,
    univ: []const ValueId,
    bits_out: []smt.Lit,
) SymError!smt.Lit {
    assert(id < self.vals.items.len);
    assert(univ.len == bits_out.len);
    @memset(bits_out, smt.lit_false);
    switch (self.vals.items[id]) {
        .fin_set_v => |r| {
            var extra: std.ArrayList(smt.Lit) = .empty;
            defer extra.deinit(self.gpa);
            for (0..r.len) |i| {
                const el = self.set_elems.items[r.start + i];
                if (try self.find_in_sorted_keys(univ, el.key)) |idx| {
                    bits_out[idx] = el.lit;
                } else {
                    try extra.append(self.gpa, smt.neg(el.lit));
                }
            }
            return self.solver.mk_and(extra.items);
        },
        .set_const, .set_interval => {
            var elems: std.ArrayList(ValueId) = .empty;
            defer elems.deinit(self.gpa);
            if (!try self.extract_const_leaf(id, &elems)) return error.Unsupported;
            for (elems.items) |kv| {
                if (try self.find_in_sorted_keys(univ, kv)) |idx| {
                    bits_out[idx] = smt.lit_true;
                } else return smt.lit_false;
            }
            return smt.lit_true;
        },
        .set_enum => |r| return self.materialize_enum_set(r, univ, bits_out),
        else => return error.Unsupported,
    }
}

pub fn encode_scalar_const_eq(
    self: *Lowerer,
    elem: SymValId,
    uk: ValueId,
    usym: SymValId,
) SymError!smt.Lit {
    assert(elem < self.vals.items.len);
    assert(usym < self.vals.items.len);
    assert(uk != none_val);
    if (self.try_const_value_of(elem)) |cv| {
        const same = self.env.pool.value_eq(cv, uk) catch return error.EvalFailed;
        return if (same) smt.lit_true else smt.lit_false;
    }
    const ve = self.vals.items[elem];
    const vu = self.vals.items[usym];
    if (std.meta.activeTag(ve) != std.meta.activeTag(vu)) return smt.lit_false;
    return switch (ve) {
        .enum_v => |ea| self.encode_enum_eq(ea, vu.enum_v),
        .bool_v => |la| self.solver.mk_iff(la, vu.bool_v),
        else => error.Unsupported,
    };
}

pub fn materialize_enum_set(
    self: *Lowerer,
    r: Range,
    univ: []const ValueId,
    bits_out: []smt.Lit,
) SymError!smt.Lit {
    assert(@as(usize, r.start) + r.len <= self.val_ids.items.len);
    assert(univ.len == bits_out.len);
    var in_univ_all: std.ArrayList(smt.Lit) = .empty;
    defer in_univ_all.deinit(self.gpa);
    for (0..r.len) |ei| {
        const elem = self.val_ids.items[r.start + ei];
        var matched_any: std.ArrayList(smt.Lit) = .empty;
        defer matched_any.deinit(self.gpa);
        for (univ, 0..) |uk, ui| {
            const usym = try self.sym_from_const_value(uk);
            const eq_u = try self.encode_scalar_const_eq(elem, uk, usym);
            bits_out[ui] = try self.solver.mk_or(&.{ bits_out[ui], eq_u });
            try matched_any.append(self.gpa, eq_u);
        }
        try in_univ_all.append(self.gpa, try self.solver.mk_or(matched_any.items));
    }
    return self.solver.mk_and(in_univ_all.items);
}

pub fn materialize_set_bits(
    self: *Lowerer,
    set_id: SymValId,
    univ: *std.ArrayList(ValueId),
    bits: *[max_fcn_dom]smt.Lit,
) SymError!bool {
    var raw: std.ArrayList(ValueId) = .empty;
    defer raw.deinit(self.gpa);
    if (!try self.collect_fin_universe(set_id, &raw)) return false;
    if (!try self.canonicalize_universe(raw.items, univ)) return false;
    const ok = try self.materialize_over_universe(set_id, univ.items, bits[0..univ.items.len]);
    return ok == smt.lit_true;
}

pub fn materialize_pair_bits(
    self: *Lowerer,
    a: SymValId,
    b: SymValId,
    univ: *std.ArrayList(ValueId),
    ba: *[max_fcn_dom]smt.Lit,
    bb: *[max_fcn_dom]smt.Lit,
) SymError!bool {
    var raw: std.ArrayList(ValueId) = .empty;
    defer raw.deinit(self.gpa);
    if (!try self.collect_fin_universe(a, &raw)) return false;
    if (!try self.collect_fin_universe(b, &raw)) return false;
    if (!try self.canonicalize_universe(raw.items, univ)) return false;
    const oa = try self.materialize_over_universe(a, univ.items, ba[0..univ.items.len]);
    const ob = try self.materialize_over_universe(b, univ.items, bb[0..univ.items.len]);
    return oa == smt.lit_true and ob == smt.lit_true;
}

pub fn try_encode_concrete_set_eq(self: *Lowerer, a: SymValId, b: SymValId) SymError!?smt.Lit {
    assert(a < self.vals.items.len);
    assert(b < self.vals.items.len);
    assert(is_set_sym(self.vals.items[a]));
    assert(is_set_sym(self.vals.items[b]));
    var univ: std.ArrayList(ValueId) = .empty;
    defer univ.deinit(self.gpa);
    var ba: [max_fcn_dom]smt.Lit = undefined;
    var bb: [max_fcn_dom]smt.Lit = undefined;
    if (!try self.materialize_pair_bits(a, b, &univ, &ba, &bb)) return null;
    var conj: std.ArrayList(smt.Lit) = .empty;
    defer conj.deinit(self.gpa);
    for (0..univ.items.len) |i| {
        try conj.append(self.gpa, try self.solver.mk_iff(ba[i], bb[i]));
    }
    return try self.solver.mk_and(conj.items);
}

pub fn encode_ite_fin_set(
    self: *Lowerer,
    cond: smt.Lit,
    t: SymValId,
    e: SymValId,
) SymError!SymValId {
    assert(t < self.vals.items.len);
    assert(e < self.vals.items.len);
    assert(is_set_sym(self.vals.items[t]));
    assert(is_set_sym(self.vals.items[e]));
    var univ: std.ArrayList(ValueId) = .empty;
    defer univ.deinit(self.gpa);
    var bt: [max_fcn_dom]smt.Lit = undefined;
    var be: [max_fcn_dom]smt.Lit = undefined;
    if (!try self.materialize_pair_bits(t, e, &univ, &bt, &be)) return error.Unsupported;
    const start: u32 = @intCast(self.set_elems.items.len);
    try self.set_elems.ensureUnusedCapacity(self.gpa, univ.items.len);
    for (univ.items, 0..) |uk, i| {
        const bit = try self.solver.mk_ite_bool(cond, bt[i], be[i]);
        self.set_elems.appendAssumeCapacity(.{ .key = uk, .lit = bit });
    }
    return self.add_val(.{
        .fin_set_v = .{ .start = start, .len = @intCast(univ.items.len) },
    });
}

pub fn collect_cand_sym_elems(
    self: *Lowerer,
    root: SymValId,
    out: *std.ArrayList(SymValId),
) SymError!bool {
    assert(root < self.vals.items.len);
    assert(self.env.frozen);
    var stack: [64]SymValId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var ckpts: [8]CandCkpt = undefined;
    var csp: usize = 0;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 512) return false;
        sp -= 1;
        const ok = try self.step_cand_item(stack[sp], &stack, &sp, &ckpts, &csp, out);
        if (!ok) {
            if (csp == 0) return false;
            csp -= 1;
            sp = ckpts[csp].sp;
            out.items.len = ckpts[csp].out_len;
            stack[sp] = ckpts[csp].alt;
            sp += 1;
        }
        if (out.items.len > max_fcn_dom) return false;
    }
    return true;
}

pub fn step_cand_item(
    self: *Lowerer,
    id: SymValId,
    stack: *[64]SymValId,
    sp: *usize,
    ckpts: *[8]CandCkpt,
    csp: *usize,
    out: *std.ArrayList(SymValId),
) SymError!bool {
    assert(id < self.vals.items.len);
    assert(sp.* <= stack.len);
    switch (self.vals.items[id]) {
        .fin_set_v => |r| {
            for (0..r.len) |i| {
                const el = self.set_elems.items[r.start + i];
                if (el.lit != smt.lit_false) {
                    try out.append(self.gpa, try self.sym_from_const_value(el.key));
                }
            }
            return true;
        },
        .set_enum => |r| {
            for (0..r.len) |i| try out.append(self.gpa, self.val_ids.items[r.start + i]);
            return true;
        },
        .set_const, .set_interval => return self.step_cand_const(id, out),
        .set_bin => |sb| return self.step_cand_bin(sb, out.items.len, stack, sp, ckpts, csp),
        else => return false,
    }
}

pub fn step_cand_const(self: *Lowerer, id: SymValId, out: *std.ArrayList(SymValId)) SymError!bool {
    assert(id < self.vals.items.len);
    assert(self.env.frozen);
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(self.gpa);
    if (!try self.extract_const_domain(id, &elems)) return false;
    for (elems.items) |kv| {
        try out.append(self.gpa, try self.sym_from_const_value(kv));
    }
    return true;
}

pub fn step_cand_bin(
    _: *Lowerer,
    sb: anytype,
    out_len: usize,
    stack: *[64]SymValId,
    sp: *usize,
    ckpts: *[8]CandCkpt,
    csp: *usize,
) bool {
    assert(sp.* <= stack.len);
    assert(csp.* <= ckpts.len);
    switch (sb.kind) {
        .cup => {
            if (sp.* + 2 > stack.len) return false;
            stack[sp.*] = sb.b;
            stack[sp.* + 1] = sb.a;
            sp.* += 2;
            return true;
        },
        .diff => {
            if (sp.* + 1 > stack.len) return false;
            stack[sp.*] = sb.a;
            sp.* += 1;
            return true;
        },
        .cap => {
            if (sp.* + 1 > stack.len or csp.* >= ckpts.len) return false;
            ckpts[csp.*] = .{ .sp = sp.*, .out_len = out_len, .alt = sb.b };
            csp.* += 1;
            stack[sp.*] = sb.a;
            sp.* += 1;
            return true;
        },
    }
}
