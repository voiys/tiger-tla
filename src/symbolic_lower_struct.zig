//! Lowerer: conditional, tuple, record and set-constructor frame steps.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const Frame = @import("symbolic_types.zig").Frame;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Range = @import("symbolic_types.zig").Range;
const SetBinKind = @import("symbolic_types.zig").SetBinKind;
const SymField = @import("symbolic_types.zig").SymField;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const SymError = schema_mod.SymError;
const collect_small_set = schema_mod.collect_small_set;

pub fn step_if(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .if_step);
    assert(f.env < self.env.cells.items.len);
    assert(f.step <= 3);
    const ie = self.env.node(f.node).if_expr;
    if (f.step == 0) {
        const cv = self.vstack.pop().?;
        if (self.vals.items[cv] != .bool_v) return error.Unsupported;
        const clit = self.vals.items[cv].bool_v;
        const cdef = self.get_val_def(cv);
        if (clit == smt.lit_true or clit == smt.lit_false) {
            const br = if (clit == smt.lit_true) ie.then_br else ie.else_br;
            if (cdef == smt.lit_true) {
                const fc = f.*;
                _ = self.frames.pop();
                try self.push_eval(br, fc.env, fc.bind, fc.pol, fc.primed);
                return;
            }
            f.def_lit = cdef;
            f.step = 3;
            try self.push_eval(br, f.env, f.bind, f.pol, f.primed);
            return;
        }
        f.lit = clit;
        f.def_lit = cdef;
        f.step = 1;
        try self.push_eval(ie.then_br, f.env, f.bind, f.pol, f.primed);
        return;
    }
    if (f.step == 1) {
        f.step = 2;
        try self.push_eval(ie.else_br, f.env, f.bind, f.pol, f.primed);
        return;
    }
    if (f.step == 3) {
        const cdef = f.def_lit;
        _ = self.frames.pop();
        const bv = self.vstack.pop().?;
        try self.vstack.append(self.gpa, try self.with_extra_def(bv, cdef));
        return;
    }
    const clit = f.lit;
    const cdef = f.def_lit;
    _ = self.frames.pop();
    const ev = self.vstack.pop().?;
    const tv = self.vstack.pop().?;
    const out = try self.encode_ite(clit, tv, ev);
    const br_def = try self.solver.mk_ite_bool(
        clit,
        self.get_val_def(tv),
        self.get_val_def(ev),
    );
    self.set_val_def(out, try self.solver.mk_and(&.{ cdef, br_def }));
    try self.vstack.append(self.gpa, out);
}

pub fn step_case(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(self.env.node(f.node) == .case_expr);
    const ce = self.env.node(f.node).case_expr;
    const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
    const total = arms.len * 2 + @as(usize, if (ce.other != invalid) 1 else 0);
    if (f.step < total) {
        const idx = f.step;
        const nid = if (idx < arms.len * 2)
            (if (idx % 2 == 0) arms[idx / 2].guard else arms[idx / 2].body)
        else
            ce.other;
        try self.eval_next(f, nid, .both);
        return;
    }
    const base = f.a;
    _ = self.frames.pop();
    const items = self.vstack.items[base..];
    assert(items.len == total);
    assert(arms.len >= 1);
    var acc: SymValId = if (ce.other != invalid)
        items[total - 1]
    else
        try self.alloc_fresh_like(items[1]);
    var acc_def: smt.Lit = if (ce.other != invalid)
        self.get_val_def(items[total - 1])
    else
        smt.lit_false;
    var k: usize = arms.len;
    while (k > 0) {
        k -= 1;
        const gv = items[k * 2];
        const bv = items[k * 2 + 1];
        if (self.vals.items[gv] != .bool_v) return error.Unsupported;
        const g_lit = self.vals.items[gv].bool_v;
        acc = try self.encode_ite(g_lit, bv, acc);
        const g_def = self.get_val_def(gv);
        const b_def = self.get_val_def(bv);
        acc_def = try self.solver.mk_and(&.{
            g_def,
            try self.solver.mk_ite_bool(g_lit, b_def, acc_def),
        });
    }
    const res_sv = try self.add_val(self.vals.items[acc]);
    self.set_val_def(res_sv, acc_def);
    self.vstack.items.len = base;
    try self.vstack.append(self.gpa, res_sv);
}

pub fn step_list_build(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .tuple_step or f.kind == .set_enum_step or f.kind == .cross_step);
    assert(f.env < self.env.cells.items.len);
    assert(f.c <= self.vstack.items.len);
    if (f.step < f.b) {
        const nid = self.env.store.node_ids.items[f.a + f.step];
        try self.eval_next(f, nid, .both);
        return;
    }
    const kind = f.kind;
    const base = f.c;
    const len = f.b;
    _ = self.frames.pop();
    const def_l = try self.combine_defs(self.vstack.items[base..]);
    const start: u32 = @intCast(self.val_ids.items.len);
    try self.val_ids.appendSlice(self.gpa, self.vstack.items[base..]);
    self.vstack.items.len = base;
    const r: Range = .{ .start = start, .len = len };
    const sv = switch (kind) {
        .tuple_step => try self.add_val(.{ .tuple_v = r }),
        .set_enum_step => try self.add_val(.{ .set_enum = r }),
        .cross_step => try self.add_val(.{ .set_cross = r }),
        else => unreachable,
    };
    self.set_val_def(sv, def_l);
    try self.vstack.append(self.gpa, sv);
}

pub fn step_record_build(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .record_step or f.kind == .rec_set_step);
    assert(f.env < self.env.cells.items.len);
    assert(f.c <= self.vstack.items.len);
    if (f.step < f.b) {
        const fn_node = self.env.store.field_nodes.items[f.a + f.step];
        try self.eval_next(f, fn_node.node, .both);
        return;
    }
    const is_set = f.kind == .rec_set_step;
    const base = f.c;
    const rstart = f.a;
    const rlen = f.b;
    _ = self.frames.pop();
    if (rlen == 0 or rlen > max_fcn_dom) return error.Unsupported;
    const def_l = try self.combine_defs(self.vstack.items[base..]);
    var tmp: [max_fcn_dom]SymField = undefined;
    for (0..rlen) |i| {
        tmp[i] = .{
            .name = self.env.store.field_nodes.items[rstart + i].name,
            .val = self.vstack.items[base + i],
        };
    }
    std.mem.sort(SymField, tmp[0..rlen], {}, struct {
        fn lt(_: void, a: SymField, b: SymField) bool {
            return a.name < b.name;
        }
    }.lt);
    const start: u32 = @intCast(self.fields.items.len);
    try self.fields.appendSlice(self.gpa, tmp[0..rlen]);
    self.vstack.items.len = base;
    const rg: Range = .{ .start = start, .len = rlen };
    const sv = try self.add_val(if (is_set) .{ .set_rec = rg } else .{ .record_v = rg });
    self.set_val_def(sv, def_l);
    try self.vstack.append(self.gpa, sv);
}

pub fn step_set_bin(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .set_bin_step);
    assert(f.env < self.env.cells.items.len);
    assert(f.step <= 1);
    if (try self.begin_operand(f, false)) return;
    const sbk: SetBinKind = @fromBackingInt(@intCast(f.a));
    _ = self.frames.pop();
    const b = self.vstack.pop().?;
    const a = self.vstack.pop().?;
    const sv = try self.add_val(.{ .set_bin = .{ .kind = sbk, .a = a, .b = b } });
    self.set_val_def(sv, try self.combine_defs(&.{ a, b }));
    try self.vstack.append(self.gpa, sv);
}

pub fn step_fcn_set(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .fcn_set_step);
    assert(f.env < self.env.cells.items.len);
    assert(f.step <= 1);
    if (try self.begin_operand(f, false)) return;
    _ = self.frames.pop();
    const rng = self.vstack.pop().?;
    const dom = self.vstack.pop().?;
    const sv = try self.add_val(.{ .set_fcn = .{ .dom = dom, .range = rng } });
    self.set_val_def(sv, try self.combine_defs(&.{ dom, rng }));
    try self.vstack.append(self.gpa, sv);
}

pub fn step_powerset(self: *Lowerer) SymError!void {
    assert(self.frames.items.len > 0);
    _ = self.frames.pop();
    const base_s = self.vstack.pop().?;
    assert(base_s < self.vals.items.len);
    const sv = try self.add_val(.{ .set_powerset = base_s });
    self.set_val_def(sv, self.get_val_def(base_s));
    try self.vstack.append(self.gpa, sv);
}

pub fn step_big_union(self: *Lowerer) SymError!void {
    assert(self.frames.items.len > 0);
    _ = self.frames.pop();
    const outer = self.vstack.pop().?;
    assert(outer < self.vals.items.len);
    var parts: std.ArrayList(SymValId) = .empty;
    defer parts.deinit(self.gpa);
    switch (self.vals.items[outer]) {
        .set_enum => |r| {
            for (0..r.len) |i| try parts.append(self.gpa, self.val_ids.items[r.start + i]);
        },
        .set_const => |sv| {
            var elems: std.ArrayList(ValueId) = .empty;
            defer elems.deinit(self.gpa);
            if (!try collect_small_set(self.gpa, self.env, sv, max_fcn_dom, &elems)) {
                return error.Unsupported;
            }
            for (elems.items) |ev| {
                try parts.append(self.gpa, try self.sym_from_const_value(ev));
            }
        },
        else => return error.Unsupported,
    }
    var raw: std.ArrayList(ValueId) = .empty;
    defer raw.deinit(self.gpa);
    for (parts.items) |ps| {
        if (!try self.collect_fin_universe(ps, &raw)) return error.Unsupported;
    }
    var univ: std.ArrayList(ValueId) = .empty;
    defer univ.deinit(self.gpa);
    if (!try self.canonicalize_universe(raw.items, &univ)) return error.Unsupported;
    var acc: [max_fcn_dom]smt.Lit = undefined;
    @memset(acc[0..univ.items.len], smt.lit_false);
    var cur: [max_fcn_dom]smt.Lit = undefined;
    for (parts.items) |ps| {
        const ok = try self.materialize_over_universe(ps, univ.items, cur[0..univ.items.len]);
        if (ok != smt.lit_true) return error.Unsupported;
        for (0..univ.items.len) |i| {
            acc[i] = try self.solver.mk_or(&.{ acc[i], cur[i] });
        }
    }
    const start: u32 = @intCast(self.set_elems.items.len);
    try self.set_elems.ensureUnusedCapacity(self.gpa, univ.items.len);
    for (univ.items, 0..) |uk, i| {
        self.set_elems.appendAssumeCapacity(.{ .key = uk, .lit = acc[i] });
    }
    const ulen: u32 = @intCast(univ.items.len);
    const fsv = try self.add_val(.{ .fin_set_v = .{ .start = start, .len = ulen } });
    self.set_val_def(fsv, self.get_val_def(outer));
    try self.vstack.append(self.gpa, fsv);
}

pub fn extract_fin_domain(
    self: *Lowerer,
    set_id: SymValId,
    vals_out: *std.ArrayList(ValueId),
    bits_out: *std.ArrayList(smt.Lit),
) SymError!bool {
    assert(set_id < self.vals.items.len);
    assert(vals_out.items.len == bits_out.items.len);
    const start = vals_out.items.len;
    switch (self.vals.items[set_id]) {
        .fin_set_v => |r| {
            try vals_out.ensureUnusedCapacity(self.gpa, r.len);
            try bits_out.ensureUnusedCapacity(self.gpa, r.len);
            for (0..r.len) |i| {
                const el = self.set_elems.items[r.start + i];
                vals_out.appendAssumeCapacity(el.key);
                bits_out.appendAssumeCapacity(el.lit);
            }
            return true;
        },
        .set_const, .set_interval, .set_enum => {
            if (!try self.extract_const_domain(set_id, vals_out)) return false;
            const added = vals_out.items.len - start;
            try bits_out.ensureUnusedCapacity(self.gpa, added);
            for (0..added) |_| bits_out.appendAssumeCapacity(smt.lit_true);
            return true;
        },
        .set_bin => {
            var univ: std.ArrayList(ValueId) = .empty;
            defer univ.deinit(self.gpa);
            var bits: [max_fcn_dom]smt.Lit = undefined;
            if (!try self.materialize_set_bits(set_id, &univ, &bits)) return false;
            try vals_out.appendSlice(self.gpa, univ.items);
            try bits_out.appendSlice(self.gpa, bits[0..univ.items.len]);
            return true;
        },
        else => return false,
    }
}

/// Starts iterating a quantifier domain of `qlen` values stored from `qstart` in `quant_vals`.
pub fn enter_domain_frame(self: *Lowerer, f: *Frame, qstart: u32, qlen: u32) void {
    assert(f.step == 0);
    assert(qstart + qlen <= self.quant_vals.items.len);
    f.a = qstart;
    f.b = qlen;
    f.step = 1;
    f.c = @intCast(self.vstack.items.len);
}

/// Binds `vname` to the next domain value of `f` and schedules `body` under that binding.
/// Returns false once every domain value has been visited (results are on `vstack`).
pub fn push_next_domain_bind(self: *Lowerer, f: *Frame, vname: StrId, body: NodeId) SymError!bool {
    assert(f.step >= 1);
    const idx = f.step - 1;
    if (idx >= f.b) return false;
    const kv = self.quant_vals.items[f.a + idx];
    const ksym = try self.sym_from_const_value(kv);
    const bhead = try self.push_bind(.{
        .kind = .val,
        .name = vname,
        .next = f.bind,
        .a = ksym,
    });
    f.step += 1;
    try self.push_eval(body, f.env, bhead, .both, f.primed);
    return true;
}

pub fn begin_domain_step(
    self: *Lowerer,
    f: *Frame,
    is_const: bool,
    require_nonempty: bool,
) SymError!void {
    if (f.step != 0) return;
    const set_id = self.vstack.pop().?;
    f.def_lit = self.get_val_def(set_id);
    const qstart: u32 = if (is_const)
        (try self.push_const_quant_domain(set_id)) orelse return error.Unsupported
    else blk: {
        const qs: u32 = @intCast(self.quant_vals.items.len);
        if (!try self.extract_fin_domain(set_id, &self.quant_vals, &self.quant_bits)) {
            return error.Unsupported;
        }
        break :blk qs;
    };
    const qlen: u32 = @intCast(self.quant_vals.items.len - qstart);
    if (require_nonempty and qlen == 0) return error.Unsupported;
    self.enter_domain_frame(f, qstart, qlen);
}

pub fn step_set_filter(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .set_filter_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .set_filter);
    const sf = self.env.node(f.node).set_filter;
    const vname = self.env.str_ids(sf.bound.names)[0];
    try self.begin_domain_step(f, false, false);
    if (try self.push_next_domain_bind(f, vname, sf.pred)) return;
    const qstart = f.a;
    const qlen = f.b;
    const base = f.c;
    const set_def = f.def_lit;
    _ = self.frames.pop();
    var acc_def = set_def;
    const start: u32 = @intCast(self.set_elems.items.len);
    try self.set_elems.ensureUnusedCapacity(self.gpa, qlen);
    for (0..qlen) |i| {
        const pv = self.vstack.items[base + i];
        if (self.vals.items[pv] != .bool_v) return error.Unsupported;
        const qbit = self.quant_bits.items[qstart + i];
        const pd = self.get_val_def(pv);
        if (pd != smt.lit_true) {
            acc_def = try self.solver.mk_and(&.{ acc_def, try self.solver.mk_imp(qbit, pd) });
        }
        const bit = try self.solver.mk_and(&.{ qbit, self.vals.items[pv].bool_v });
        self.set_elems.appendAssumeCapacity(.{
            .key = self.quant_vals.items[qstart + i],
            .lit = bit,
        });
    }
    self.pop_quant_domain(qstart);
    self.vstack.items.len = base;
    const sv = try self.add_val(.{ .fin_set_v = .{ .start = start, .len = qlen } });
    self.set_val_def(sv, acc_def);
    try self.vstack.append(self.gpa, sv);
}

pub fn step_set_map(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .set_map_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .set_map);
    const sm = self.env.node(f.node).set_map;
    const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds)[0];
    const vname = self.env.str_ids(b0.names)[0];
    try self.begin_domain_step(f, true, false);
    if (try self.push_next_domain_bind(f, vname, sm.elem)) return;
    const qstart = f.a;
    const qlen = f.b;
    const base = f.c;
    const set_def = f.def_lit;
    _ = self.frames.pop();
    const kids_def = try self.combine_defs(self.vstack.items[base..][0..qlen]);
    const full_def = try self.solver.mk_and(&.{ set_def, kids_def });
    const start: u32 = @intCast(self.val_ids.items.len);
    try self.val_ids.appendSlice(self.gpa, self.vstack.items[base..][0..qlen]);
    self.pop_quant_domain(qstart);
    self.vstack.items.len = base;
    const sv = try self.add_val(.{ .set_enum = .{ .start = start, .len = qlen } });
    self.set_val_def(sv, full_def);
    try self.vstack.append(self.gpa, sv);
}

pub fn step_choose(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .choose_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .choose);
    const ch = self.env.node(f.node).choose;
    const vname = self.env.str_ids(ch.bound.names)[0];
    try self.begin_domain_step(f, false, true);
    if (try self.push_next_domain_bind(f, vname, ch.body)) return;
    try self.finish_choose(f.*);
}

pub fn finish_choose(self: *Lowerer, fc: Frame) SymError!void {
    assert(fc.b > 0);
    assert(fc.c + fc.b <= self.vstack.items.len);
    assert(fc.a + fc.b <= self.quant_vals.items.len);
    _ = self.frames.pop();
    const first_sym = try self.sym_from_const_value(self.quant_vals.items[fc.a]);
    var acc = try self.alloc_fresh_like(first_sym);
    var acc_def: smt.Lit = smt.lit_false;
    var k: usize = fc.b;
    while (k > 0) {
        k -= 1;
        const pv = self.vstack.items[fc.c + k];
        if (self.vals.items[pv] != .bool_v) return error.Unsupported;
        const in_dom = self.quant_bits.items[fc.a + k];
        const cond = try self.solver.mk_and(&.{ in_dom, self.vals.items[pv].bool_v });
        const ksym = try self.sym_from_const_value(self.quant_vals.items[fc.a + k]);
        acc = try self.encode_ite(cond, ksym, acc);
        const pv_def = try self.solver.mk_imp(in_dom, self.get_val_def(pv));
        const disj = try self.solver.mk_or(&.{ cond, acc_def });
        acc_def = try self.solver.mk_and(&.{ pv_def, disj });
    }
    const out_sv = try self.add_val(self.vals.items[acc]);
    self.set_val_def(out_sv, try self.solver.mk_and(&.{ fc.def_lit, acc_def }));
    self.pop_quant_domain(fc.a);
    self.vstack.items.len = fc.c;
    try self.vstack.append(self.gpa, out_sv);
}

pub fn step_fcn_single(self: *Lowerer) SymError!void {
    assert(self.frames.items.len > 0);
    assert(self.vstack.items.len >= 1);
    const f = self.top_frame();
    if (try self.begin_operand(f, false)) return;
    _ = self.frames.pop();
    const val_id = self.vstack.pop().?;
    const key_id = self.vstack.pop().?;
    const kv = (try self.try_const_value_of(key_id)) orelse return error.Unsupported;
    const built = try self.mk_fcn_canon(&.{kv}, &.{val_id});
    self.set_val_def(built, try self.combine_defs(&.{ key_id, val_id }));
    try self.vstack.append(self.gpa, built);
}

pub fn step_fcn_combine(self: *Lowerer) SymError!void {
    assert(self.frames.items.len > 0);
    assert(self.vstack.items.len >= 1);
    const f = self.top_frame();
    if (try self.begin_operand(f, false)) return;
    _ = self.frames.pop();
    const rhs = self.vstack.pop().?;
    const lhs = self.vstack.pop().?;
    const comb_def = try self.combine_defs(&.{ lhs, rhs });
    var keys: std.ArrayList(ValueId) = .empty;
    defer keys.deinit(self.gpa);
    var vals: std.ArrayList(SymValId) = .empty;
    defer vals.deinit(self.gpa);
    try self.append_fcn_entries(lhs, &keys, &vals);
    var rkeys: std.ArrayList(ValueId) = .empty;
    defer rkeys.deinit(self.gpa);
    var rvals: std.ArrayList(SymValId) = .empty;
    defer rvals.deinit(self.gpa);
    try self.append_fcn_entries(rhs, &rkeys, &rvals);
    for (rkeys.items, rvals.items) |rk, rv| {
        if ((try self.find_in_sorted_keys(keys.items, rk)) == null) {
            try keys.append(self.gpa, rk);
            try vals.append(self.gpa, rv);
        }
    }
    const sorted_set = self.env.pool.mk_set(keys.items) catch return error.EvalFailed;
    var skeys: std.ArrayList(ValueId) = .empty;
    defer skeys.deinit(self.gpa);
    if (!try collect_small_set(self.gpa, self.env, sorted_set, max_fcn_dom, &skeys)) {
        return error.Unsupported;
    }
    var svals: [max_fcn_dom]SymValId = undefined;
    for (skeys.items, 0..) |sk, i| {
        const idx = (try self.find_in_sorted_keys(keys.items, sk)) orelse
            return error.Unsupported;
        svals[i] = vals.items[idx];
    }
    const combined = try self.mk_fcn_canon(skeys.items, svals[0..skeys.items.len]);
    self.set_val_def(combined, comb_def);
    try self.vstack.append(self.gpa, combined);
}

pub fn append_fcn_entries(
    self: *Lowerer,
    fid: SymValId,
    keys: *std.ArrayList(ValueId),
    vals: *std.ArrayList(SymValId),
) SymError!void {
    assert(fid < self.vals.items.len);
    assert(keys.items.len == vals.items.len);
    assert(self.env.frozen);
    switch (self.vals.items[fid]) {
        .tuple_v => |t| for (0..t.len) |i| {
            const kv = self.env.pool.mk_int_in(.perm, @intCast(i + 1)) catch
                return error.EvalFailed;
            try keys.append(self.gpa, kv);
            try vals.append(self.gpa, self.val_ids.items[t.start + i]);
        },
        .record_v => |r| for (0..r.len) |i| {
            const fl = self.fields.items[r.start + i];
            const sv = self.env.pool.mk_str(fl.name) catch return error.EvalFailed;
            const perm = self.env.pool.promote(sv) catch return error.EvalFailed;
            try keys.append(self.gpa, perm);
            try vals.append(self.gpa, fl.val);
        },
        .fcn_v => |fc| for (0..fc.len) |i| {
            const ent = self.fcn_entries.items[fc.start + i];
            try keys.append(self.gpa, ent.key);
            try vals.append(self.gpa, ent.val);
        },
        else => return error.Unsupported,
    }
}
