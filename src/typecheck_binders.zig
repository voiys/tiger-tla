//! Snowcat checker binder rules: `IF` / `CASE`, records, bounded quantifiers, function
//! definitions, `LAMBDA`, `LET`, `EXCEPT` and temporal quantifiers for `Checker`.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const AstStore = ast.AstStore;
const SrcLoc = ast.SrcLoc;
const RangeSlice = ast.RangeSlice;

const typecheck = @import("typecheck.zig");
const typecheck_checker = @import("typecheck_checker.zig");
const typecheck_store = @import("typecheck_store.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;
const invalid_str = typecheck_store.invalid_str;
const TypeField = typecheck_store.TypeField;
const Checker = typecheck_checker.Checker;
const BoundDone = Checker.BoundDone;
const BoundKind = Checker.BoundKind;

pub fn step_if(self: *Checker, idx: usize, cond: NodeId, then_br: NodeId, else_br: NodeId) !void {
    assert(idx < self.frames.items.len);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = else_br });
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = then_br });
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = cond });
        return;
    }
    const sp = self.frame_span(idx, 3);
    const c_ty = self.vals.items[sp.base];
    const t_ty = self.vals.items[sp.base + 1];
    const e_ty = self.vals.items[sp.base + 2];
    self.pop_val_frame(sp.base);
    try self.unify(c_ty, try self.ts.add(self.gpa, .bool_t), sp.loc, "IF condition");
    try self.unify(t_ty, e_ty, sp.loc, "IF branches");
    try self.vals.append(self.gpa, t_ty);
}

pub fn step_case(self: *Checker, idx: usize, arms_r: RangeSlice, other: NodeId) !void {
    assert(idx < self.frames.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, arms_r);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
        if (other != ast.invalid_id) {
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = other });
        }
        var i: usize = arms.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = arms[i].body });
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = arms[i].guard });
        }
        return;
    }
    const has_other: usize = if (other != ast.invalid_id) 1 else 0;
    const sp = self.frame_span(idx, arms.len * 2 + has_other);
    const bool_t = try self.ts.add(self.gpa, .bool_t);
    const res = try self.ts.fresh_meta(self.gpa);
    var k: usize = 0;
    while (k < arms.len) : (k += 1) {
        try self.unify(self.vals.items[sp.base + 2 * k], bool_t, sp.loc, "CASE guard");
        try self.unify(self.vals.items[sp.base + 2 * k + 1], res, sp.loc, "CASE arm");
    }
    if (has_other == 1) {
        try self.unify(self.vals.items[sp.base + arms.len * 2], res, sp.loc, "CASE OTHER");
    }
    self.pop_val_frame(sp.base);
    try self.vals.append(self.gpa, res);
}

pub fn step_record(self: *Checker, idx: usize, r: RangeSlice, is_set: bool) !void {
    assert(idx < self.frames.items.len);
    const fields = AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, r);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
        var i: usize = fields.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = fields[i].node });
        }
        return;
    }
    const sp = self.frame_span(idx, fields.len);
    const fbuf = try self.gpa.alloc(TypeField, fields.len);
    defer self.gpa.free(fbuf);
    for (fields, 0..) |fn_node, k| {
        const vty = self.vals.items[sp.base + k];
        if (is_set) {
            const elem = try self.ts.fresh_meta(self.gpa);
            const set_t = try self.ts.add(self.gpa, .{ .set = elem });
            try self.unify(vty, set_t, sp.loc, "record set");
            fbuf[k] = .{ .name = fn_node.name, .ty = elem };
        } else {
            fbuf[k] = .{ .name = fn_node.name, .ty = vty };
        }
    }
    self.pop_val_frame(sp.base);
    const rec_t = try self.ts.add(self.gpa, .{
        .record = .{ .fields = try self.ts.add_fields(self.gpa, fbuf), .row_tail = none_type },
    });
    const out = if (is_set) try self.ts.add(self.gpa, .{ .set = rec_t }) else rec_t;
    try self.vals.append(self.gpa, out);
}

pub fn step_single_bound(
    self: *Checker,
    idx: usize,
    b: ast.Bound,
    body: NodeId,
    kind: BoundKind,
) !void {
    assert(idx < self.frames.items.len);
    assert(body < self.store.nodes.items.len);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
        if (b.set_node != ast.invalid_id) {
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = b.set_node });
        } else {
            try self.vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .set = try self.ts.fresh_meta(self.gpa),
            }));
        }
        return;
    }
    if (self.frames.items[idx].phase == 1) {
        const loc = self.store.locs.items[self.frames.items[idx].node];
        const set_ty = self.vals.pop().?;
        const elem_ty = try self.bind_one_bound(b, set_ty, loc);
        return self.finish_bound_phase1(idx, @intCast(self.vals.items.len), elem_ty, body);
    }
    const done = self.finish_bound_phase2(idx);
    try self.unify(done.body_ty, try self.ts.add(self.gpa, .bool_t), done.loc, @tagName(kind));
    const res = if (kind == .set_filter)
        try self.ts.add(self.gpa, .{ .set = done.aux_type })
    else
        done.aux_type;
    try self.vals.append(self.gpa, res);
}

pub fn finish_bound_phase1(
    self: *Checker,
    idx: usize,
    base: u32,
    aux_type: TypeId,
    body: NodeId,
) !void {
    assert(idx < self.frames.items.len);
    assert(base <= self.vals.items.len);
    self.vals.shrinkRetainingCapacity(base);
    if (aux_type != none_type) self.frames.items[idx].aux_type = aux_type;
    self.frames.items[idx].phase = 2;
    try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
}

pub fn finish_bound_phase2(self: *Checker, idx: usize) BoundDone {
    assert(idx < self.frames.items.len);
    assert(self.vals.items.len > 0);
    const f = self.frames.items[idx];
    const body_ty = self.vals.pop().?;
    self.scope.shrinkRetainingCapacity(f.scope_mark);
    _ = self.frames.pop();
    return .{
        .loc = self.store.locs.items[f.node],
        .body_ty = body_ty,
        .aux_type = f.aux_type,
    };
}

/// Phase 0 of a bound form: marks the frame, then schedules the bound domains (last first).
/// A bound without a domain (`\E x : P`) gets a fresh set type instead.
pub fn begin_bound_frame(self: *Checker, idx: usize, bounds: []const ast.Bound) !void {
    assert(idx < self.frames.items.len);
    assert(self.frames.items[idx].phase == 0);
    self.frames.items[idx].phase = 1;
    self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
    self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
    var i: usize = bounds.len;
    while (i > 0) {
        i -= 1;
        if (bounds[i].set_node != ast.invalid_id) {
            const bn = bounds[i].set_node;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = bn });
        } else {
            try self.vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .set = try self.ts.fresh_meta(self.gpa),
            }));
        }
    }
}

pub fn step_bound_form(
    self: *Checker,
    idx: usize,
    bounds_r: RangeSlice,
    body: NodeId,
    kind: BoundKind,
) !void {
    assert(idx < self.frames.items.len);
    assert(body < self.store.nodes.items.len);
    const bounds = AstStore.get_slice(ast.Bound, &self.store.bounds, bounds_r);
    if (self.frames.items[idx].phase == 0) return self.begin_bound_frame(idx, bounds);
    if (self.frames.items[idx].phase == 1) {
        const sp = self.frame_span(idx, bounds.len);
        for (bounds, 0..) |b, k| {
            _ = try self.bind_one_bound(b, self.vals.items[sp.base + k], sp.loc);
        }
        return self.finish_bound_phase1(idx, sp.base, none_type, body);
    }
    const done = self.finish_bound_phase2(idx);
    if (kind == .quant) {
        const bool_t = try self.ts.add(self.gpa, .bool_t);
        try self.unify(done.body_ty, bool_t, done.loc, "quantifier body");
        try self.vals.append(self.gpa, bool_t);
    } else {
        try self.vals.append(self.gpa, try self.ts.add(self.gpa, .{ .set = done.body_ty }));
    }
}

pub fn step_fcn_def(
    self: *Checker,
    idx: usize,
    bounds_r: RangeSlice,
    body: NodeId,
    rec_name: StrId,
) !void {
    assert(idx < self.frames.items.len);
    assert(body < self.store.nodes.items.len);
    const bounds = AstStore.get_slice(ast.Bound, &self.store.bounds, bounds_r);
    if (self.frames.items[idx].phase == 0) return self.begin_bound_frame(idx, bounds);
    if (self.frames.items[idx].phase == 1) {
        const sp = self.frame_span(idx, bounds.len);
        var dom_elems: std.ArrayList(TypeId) = .empty;
        defer dom_elems.deinit(self.gpa);
        for (bounds, 0..) |b, k| {
            const et = try self.bind_one_bound(b, self.vals.items[sp.base + k], sp.loc);
            const names = AstStore.get_slice(StrId, &self.store.str_ids, b.names);
            if (b.is_tuple) {
                try dom_elems.append(self.gpa, et);
            } else {
                for (names) |_| try dom_elems.append(self.gpa, et);
            }
        }
        const dom_ty = if (dom_elems.items.len == 1)
            dom_elems.items[0]
        else
            try self.ts.add(self.gpa, .{
                .tuple = try self.ts.add_ids(self.gpa, dom_elems.items),
            });
        const cod_ty = try self.ts.fresh_meta(self.gpa);
        const fcn_ty = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom_ty, .cod = cod_ty } });
        if (rec_name != invalid_str) {
            try self.scope.append(self.gpa, .{ .name = rec_name, .ty = fcn_ty });
        }
        return self.finish_bound_phase1(idx, sp.base, fcn_ty, body);
    }
    const done = self.finish_bound_phase2(idx);
    const cod = self.ts.nodes.items[done.aux_type].fun.cod;
    try self.unify(done.body_ty, cod, done.loc, "function body");
    try self.vals.append(self.gpa, done.aux_type);
}

pub fn bind_one_bound(self: *Checker, b: ast.Bound, set_ty: TypeId, loc: SrcLoc) !TypeId {
    const names = AstStore.get_slice(StrId, &self.store.str_ids, b.names);
    assert(names.len > 0);
    if (b.is_tuple) {
        const etys = try self.gpa.alloc(TypeId, names.len);
        defer self.gpa.free(etys);
        for (names, 0..) |nm, k| {
            etys[k] = try self.ts.fresh_meta(self.gpa);
            try self.scope.append(self.gpa, .{ .name = nm, .ty = etys[k] });
        }
        const t_ids = try self.ts.add_ids(self.gpa, etys);
        const tup = try self.ts.add(self.gpa, .{ .tuple = t_ids });
        try self.unify(set_ty, try self.ts.add(self.gpa, .{ .set = tup }), loc, "tuple bound");
        return tup;
    }
    const elem = try self.ts.fresh_meta(self.gpa);
    try self.unify(set_ty, try self.ts.add(self.gpa, .{ .set = elem }), loc, "bound domain");
    for (names) |nm| {
        try self.scope.append(self.gpa, .{ .name = nm, .ty = elem });
    }
    assert(elem < self.ts.nodes.items.len);
    return elem;
}

pub fn step_lambda(self: *Checker, idx: usize, params_r: RangeSlice, body: NodeId) !void {
    assert(idx < self.frames.items.len);
    assert(body < self.store.nodes.items.len);
    const names = AstStore.get_slice(StrId, &self.store.str_ids, params_r);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
        const ptypes = try self.gpa.alloc(TypeId, names.len);
        defer self.gpa.free(ptypes);
        for (names, 0..) |nm, k| {
            ptypes[k] = try self.ts.fresh_meta(self.gpa);
            try self.scope.append(self.gpa, .{ .name = nm, .ty = ptypes[k] });
        }
        const ret = try self.ts.fresh_meta(self.gpa);
        self.frames.items[idx].aux_type = try self.ts.add(self.gpa, .{
            .oper = .{ .params = try self.ts.add_ids(self.gpa, ptypes), .ret = ret },
        });
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
        return;
    }
    const loc = self.store.locs.items[self.frames.items[idx].node];
    const body_ty = self.vals.pop().?;
    const op_ty = self.frames.items[idx].aux_type;
    self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
    _ = self.frames.pop();
    try self.unify(body_ty, self.ts.nodes.items[op_ty].oper.ret, loc, "LAMBDA");
    try self.vals.append(self.gpa, op_ty);
}

pub fn step_let(self: *Checker, idx: usize, defs_r: RangeSlice, body: NodeId) !void {
    assert(idx < self.frames.items.len);
    assert(body < self.store.nodes.items.len);
    const defs = AstStore.get_slice(DefId, &self.store.def_ids, defs_r);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
        const sigs = try self.gpa.alloc(TypeId, defs.len);
        defer self.gpa.free(sigs);
        for (defs, 0..) |did, k| {
            const def = self.store.defs.items[did];
            sigs[k] = try self.def_signature(def);
            try self.scope.append(self.gpa, .{
                .name = def.name,
                .ty = sigs[k],
                .is_scheme = true,
            });
        }
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
        var i: usize = defs.len;
        while (i > 0) {
            i -= 1;
            const def = self.store.defs.items[defs[i]];
            if (def.body != ast.invalid_id) {
                try self.frames.append(self.gpa, .{
                    .kind = .def_check,
                    .def_id = defs[i],
                    .aux_type = sigs[i],
                });
            }
        }
        return;
    }
    self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
    _ = self.frames.pop();
}

pub fn step_except(self: *Checker, idx: usize, base: NodeId, updates_r: RangeSlice) !void {
    assert(idx < self.frames.items.len);
    assert(base < self.store.nodes.items.len);
    const updates = AstStore.get_slice(
        ast.ExceptUpdate,
        &self.store.except_updates,
        updates_r,
    );
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = base });
        return;
    }
    if (self.frames.items[idx].phase == 1) {
        const base_ty = self.vals.pop().?;
        self.frames.items[idx].aux_type = base_ty;
        self.frames.items[idx].phase = 2;
        var i: usize = updates.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.gpa, .{
                .kind = .except_update,
                .node = self.frames.items[idx].node,
                .aux_type = base_ty,
                .idx = @intCast(i),
                .at_type = self.cur_at,
            });
        }
        return;
    }
    const base_ty = self.frames.items[idx].aux_type;
    _ = self.frames.pop();
    try self.vals.append(self.gpa, base_ty);
}

pub fn step_except_update(self: *Checker, idx: usize) !void {
    assert(idx < self.frames.items.len);
    const f = self.frames.items[idx];
    assert(f.kind == .except_update);
    const ex = self.store.nodes.items[f.node].except;
    const updates = AstStore.get_slice(
        ast.ExceptUpdate,
        &self.store.except_updates,
        ex.updates,
    );
    const upd = updates[f.idx];
    const path = AstStore.get_slice(ast.ExceptPathElem, &self.store.except_paths, upd.path);
    const loc = self.store.locs.items[f.node];
    if (f.phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
        var i: usize = path.len;
        while (i > 0) {
            i -= 1;
            if (!path[i].is_field and path[i].key_node != ast.invalid_id) {
                try self.frames.append(self.gpa, .{ .kind = .expr, .node = path[i].key_node });
            }
        }
        return;
    }
    if (f.phase == 1) {
        const base_v = self.frames.items[idx].val_mark;
        var cur_ty = self.ts.find(f.aux_type);
        var vi: usize = base_v;
        for (path) |pe| {
            cur_ty = try self.walk_except_elem(cur_ty, pe, &vi, loc);
        }
        self.vals.shrinkRetainingCapacity(base_v);
        self.frames.items[idx].aux_type = cur_ty;
        self.frames.items[idx].at_type = self.cur_at;
        self.cur_at = cur_ty;
        self.frames.items[idx].phase = 2;
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = upd.value });
        return;
    }
    const val_ty = self.vals.pop().?;
    const slot_ty = self.frames.items[idx].aux_type;
    self.cur_at = self.frames.items[idx].at_type;
    _ = self.frames.pop();
    try self.unify(val_ty, slot_ty, loc, "EXCEPT value");
}

pub fn walk_except_elem(
    self: *Checker,
    cur_ty0: TypeId,
    pe: ast.ExceptPathElem,
    vi: *usize,
    loc: SrcLoc,
) !TypeId {
    const cur_ty = self.ts.find(cur_ty0);
    assert(cur_ty < self.ts.nodes.items.len);
    if (pe.is_field) {
        const fty = try self.ts.fresh_meta(self.gpa);
        const tail = try self.ts.fresh_meta(self.gpa);
        const fs = try self.ts.add_fields(self.gpa, &.{.{ .name = pe.field_name, .ty = fty }});
        const open_rec = try self.ts.add(self.gpa, .{
            .record = .{ .fields = fs, .row_tail = tail },
        });
        try self.unify(cur_ty, open_rec, loc, "EXCEPT field");
        return fty;
    }
    const key_ty = if (pe.key_node != ast.invalid_id) blk: {
        const kt = self.vals.items[vi.*];
        vi.* += 1;
        break :blk kt;
    } else try self.ts.fresh_meta(self.gpa);
    const nodes = if (pe.key_node != ast.invalid_id)
        &[_]NodeId{pe.key_node}
    else
        &[_]NodeId{};
    return self.index_type(cur_ty, key_ty, nodes, loc);
}

pub fn step_temporal_quant(self: *Checker, idx: usize, names_r: RangeSlice, body: NodeId) !void {
    assert(idx < self.frames.items.len);
    assert(body < self.store.nodes.items.len);
    const names = AstStore.get_slice(StrId, &self.store.str_ids, names_r);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].scope_mark = @intCast(self.scope.items.len);
        for (names) |nm| {
            try self.scope.append(self.gpa, .{
                .name = nm,
                .ty = try self.ts.fresh_meta(self.gpa),
            });
        }
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = body });
        return;
    }
    const loc = self.store.locs.items[self.frames.items[idx].node];
    const body_ty = self.vals.pop().?;
    self.scope.shrinkRetainingCapacity(self.frames.items[idx].scope_mark);
    _ = self.frames.pop();
    const bool_t = try self.ts.add(self.gpa, .bool_t);
    try self.unify(body_ty, bool_t, loc, "temporal quantifier");
    try self.vals.append(self.gpa, bool_t);
}
