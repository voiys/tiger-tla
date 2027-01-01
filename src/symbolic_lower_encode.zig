//! Lowerer: symbolic value allocation, linear arithmetic and equality/ITE encodings.

const std = @import("std");
const assert = std.debug.assert;
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const sym_types = @import("symbolic_types.zig");
const value = @import("value.zig");

const Lowerer = @import("symbolic_lower.zig").Lowerer;
const EnumVal = sym_types.EnumVal;
const LinExpr = sym_types.LinExpr;
const SymVal = sym_types.SymVal;
const SymValId = sym_types.SymValId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const SymError = schema_mod.SymError;
const Walk = schema_mod.Walk;
const SchemaNode = schema_mod.SchemaNode;
const AllocItem = Lowerer.AllocItem;
const AllocWalk = Lowerer.AllocWalk;
const CompositeMeta = Lowerer.CompositeMeta;
const ConstItem = Lowerer.ConstItem;
const ConstWalk = Lowerer.ConstWalk;
const IteWalk = Lowerer.IteWalk;
const is_set_sym = Lowerer.is_set_sym;

pub fn run_sym_walk(
    self: *Lowerer,
    Item: type,
    init_item: Item,
    comptime open_fn: fn (*Lowerer, *Item, *Walk(Item, 128, SymValId)) SymError!bool,
    comptime close_fn: fn (*Lowerer, Item, []const SymValId) SymError!SymValId,
) SymError!SymValId {
    assert(self.vals.items.len < invalid);
    assert(self.pool.consistent());
    var w: Walk(Item, 128, SymValId) = .{ .gpa = self.gpa };
    defer w.deinit();
    w.push(init_item);
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        assert(steps < 4096);
        const top = &w.stack[w.sp - 1];
        if (top.stage == 0) {
            if (try open_fn(self, top, &w)) w.sp -= 1;
            continue;
        }
        const built = try close_fn(self, top.*, w.res.items[top.base..]);
        try w.close_with(top.base, built);
    }
    assert(w.res.items.len == 1);
    return w.res.items[0];
}

pub fn open_schema_item(self: *Lowerer, top: *AllocItem, w: *AllocWalk) SymError!bool {
    assert(top.sid < self.schemas.nodes.items.len);
    assert(w.sp > 0);
    return self.alloc_schema_open(self.schemas.nodes.items[top.sid], top, w);
}

pub fn close_schema_item(
    self: *Lowerer,
    top: AllocItem,
    kids: []const SymValId,
) SymError!SymValId {
    assert(top.stage == 1);
    assert(top.sid < self.schemas.nodes.items.len);
    return self.alloc_schema_close(self.schemas.nodes.items[top.sid], kids);
}

/// Allocates one fresh symbolic value for schema `sid` (iterative over composite schemas).
pub fn alloc_for_schema(self: *Lowerer, sid: u32) SymError!SymValId {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.pool.consistent());
    return self.run_sym_walk(AllocItem, .{ .sid = sid }, open_schema_item, close_schema_item);
}

pub fn alloc_fresh_fin_set(self: *Lowerer, keys: []const ValueId) SymError!SymValId {
    const start: u32 = @intCast(self.set_elems.items.len);
    try self.set_elems.ensureUnusedCapacity(self.gpa, keys.len);
    for (keys) |key| {
        self.set_elems.appendAssumeCapacity(.{ .key = key, .lit = try self.solver.new_bool() });
    }
    return self.add_val(.{ .fin_set_v = .{ .start = start, .len = @intCast(keys.len) } });
}

pub fn alloc_schema_open(
    self: *Lowerer,
    sn: SchemaNode,
    top: *AllocItem,
    w: *AllocWalk,
) SymError!bool {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    switch (sn.kind) {
        .int => try w.res.append(self.gpa, try self.mk_int_var(try self.solver.new_int())),
        .bool_t => try w.res.append(self.gpa, try self.mk_bool_val(try self.solver.new_bool())),
        .enum_t => try w.res.append(self.gpa, try self.mk_enum_sym()),
        .fin_set => try w.res.append(
            self.gpa,
            try self.alloc_fresh_fin_set(self.schemas.keys.items[sn.start..][0..sn.len]),
        ),
        .tuple, .record, .fcn => {
            w.open_stage(top);
            if (w.sp + sn.len > w.stack.len) return error.Unsupported;
            var k: usize = sn.len;
            while (k > 0) {
                k -= 1;
                const csid = switch (sn.kind) {
                    .tuple => self.schemas.elems.items[sn.start + k],
                    .record => self.schemas.fields.items[sn.start + k].schema,
                    .fcn => sn.elem,
                    else => unreachable,
                };
                w.push(.{ .sid = csid });
            }
            return false;
        },
    }
    return true;
}

pub fn append_composite(
    self: *Lowerer,
    kind: enum { tuple, record, fcn },
    meta: CompositeMeta,
    kids: []const SymValId,
) SymError!SymValId {
    assert(kids.len <= max_fcn_dom);
    const n: u32 = @intCast(kids.len);
    return switch (kind) {
        .tuple => blk: {
            const start: u32 = @intCast(self.val_ids.items.len);
            try self.val_ids.appendSlice(self.gpa, kids);
            break :blk try self.add_val(.{ .tuple_v = .{ .start = start, .len = n } });
        },
        .record => blk: {
            try self.fields.ensureUnusedCapacity(self.gpa, n);
            const start: u32 = @intCast(self.fields.items.len);
            for (0..n) |i| {
                const name = switch (meta) {
                    .schema => |sn| self.schemas.fields.items[sn.start + i].name,
                    .const_val => |v| self.pool.kid(v, @intCast(i)),
                    .sym => |sv| self.fields.items[sv.record_v.start + i].name,
                };
                self.fields.appendAssumeCapacity(.{ .name = name, .val = kids[i] });
            }
            break :blk try self.add_val(.{ .record_v = .{ .start = start, .len = n } });
        },
        .fcn => blk: {
            try self.fcn_entries.ensureUnusedCapacity(self.gpa, n);
            const start: u32 = @intCast(self.fcn_entries.items.len);
            for (0..n) |i| {
                const key = switch (meta) {
                    .schema => |sn| self.schemas.keys.items[sn.start + i],
                    .const_val => |v| self.pool.kid(v, @intCast(i)),
                    .sym => |sv| self.fcn_entries.items[sv.fcn_v.start + i].key,
                };
                self.fcn_entries.appendAssumeCapacity(.{ .key = key, .val = kids[i] });
            }
            break :blk try self.add_val(.{ .fcn_v = .{ .start = start, .len = n } });
        },
    };
}

pub fn alloc_schema_close(
    self: *Lowerer,
    sn: SchemaNode,
    items: []const SymValId,
) SymError!SymValId {
    assert(items.len == sn.len);
    assert(sn.len <= max_fcn_dom);
    return self.append_composite(
        switch (sn.kind) {
            .tuple => .tuple,
            .record => .record,
            .fcn => .fcn,
            else => unreachable,
        },
        .{ .schema = sn },
        items,
    );
}

pub fn alloc_state(self: *Lowerer, var_schemas: []const u32) SymError![]SymValId {
    assert(var_schemas.len == self.model.var_count);
    const st = try self.gpa.alloc(SymValId, var_schemas.len);
    errdefer self.gpa.free(st);
    for (var_schemas, 0..) |sid, i| {
        st[i] = try self.alloc_for_schema(sid);
    }
    assert(st.len == var_schemas.len);
    return st;
}

pub fn close_const_item(
    self: *Lowerer,
    top: ConstItem,
    kids: []const SymValId,
) SymError!SymValId {
    assert(top.stage == 1);
    assert(top.val != none_val);
    return self.close_const_val(top.val, kids);
}

/// Iterative conversion from a constant `ValueId` to a `SymValId` (supports arbitrary nesting).
pub fn sym_from_const_value(self: *Lowerer, root: ValueId) SymError!SymValId {
    assert(root != none_val);
    assert(self.pool.consistent());
    return self.run_sym_walk(ConstItem, .{ .val = root }, open_const_val, close_const_item);
}

pub fn open_const_val(self: *Lowerer, top: *ConstItem, w: *ConstWalk) SymError!bool {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.val != none_val);
    const v = top.val;
    const e = self.pool.get(v);
    switch (e.tag) {
        .bool_v => {
            const l = if (e.i != 0) smt.lit_true else smt.lit_false;
            try w.res.append(self.gpa, try self.mk_bool_val(l));
            return true;
        },
        .int_v => {
            try w.res.append(self.gpa, try self.mk_int_const(e.i));
            return true;
        },
        .str_v, .model_v => {
            const code = try self.enums.intern_val(self.gpa, self.pool, v);
            try w.res.append(self.gpa, try self.add_val(.{ .enum_v = .{ .constant = code } }));
            return true;
        },
        .tuple, .record, .fcn => {
            if (e.n > max_fcn_dom or w.sp + e.n > w.stack.len) return error.Unsupported;
            if (e.n == 0 and e.tag != .tuple) return error.Unsupported;
            w.open_stage(top);
            const off: u32 = if (e.tag == .tuple) 0 else e.n;
            var k: usize = e.n;
            while (k > 0) {
                k -= 1;
                const kv = self.pool.kid(v, off + @as(u32, @intCast(k)));
                w.push(.{ .val = kv });
            }
            return false;
        },
        else => {
            if (!self.pool.is_set(v)) return error.Unsupported;
            const perm = self.pool.promote_keep_lazy(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return error.EvalFailed,
            };
            try w.res.append(self.gpa, try self.add_val(.{ .set_const = perm }));
            return true;
        },
    }
}

pub fn close_const_val(self: *Lowerer, v: ValueId, kids: []const SymValId) SymError!SymValId {
    assert(v != none_val);
    const e = self.pool.get(v);
    assert(kids.len == e.n);
    return self.append_composite(
        switch (e.tag) {
            .tuple => .tuple,
            .record => .record,
            .fcn => .fcn,
            else => unreachable,
        },
        .{ .const_val = v },
        kids,
    );
}

// ---------------------------------------------------------------- Linear arithmetic & ITE/Eq

pub fn lin_add_sub(self: *Lowerer, a: LinExpr, b: LinExpr, sub: bool) SymError!SymValId {
    assert(@as(usize, a.start) + a.len <= self.lin_terms.items.len);
    assert(@as(usize, b.start) + b.len <= self.lin_terms.items.len);
    const off = if (sub)
        try smt.checked_sub(a.offset, b.offset)
    else
        try smt.checked_add(a.offset, b.offset);
    try self.lin_terms.ensureUnusedCapacity(self.gpa, @as(usize, a.len) + b.len);
    const sa = self.lin_slice(a);
    const sb = self.lin_slice(b);
    const start: u32 = @intCast(self.lin_terms.items.len);
    var ia: usize = 0;
    var ib: usize = 0;
    while (ia < sa.len or ib < sb.len) {
        if (ia < sa.len and (ib >= sb.len or sa[ia].var_id < sb[ib].var_id)) {
            self.lin_terms.appendAssumeCapacity(sa[ia]);
            ia += 1;
        } else if (ib < sb.len and (ia >= sa.len or sb[ib].var_id < sa[ia].var_id)) {
            const c = if (sub) try smt.checked_neg(sb[ib].coeff) else sb[ib].coeff;
            self.lin_terms.appendAssumeCapacity(.{ .var_id = sb[ib].var_id, .coeff = c });
            ib += 1;
        } else {
            const bc = if (sub) try smt.checked_neg(sb[ib].coeff) else sb[ib].coeff;
            const sum = try smt.checked_add(sa[ia].coeff, bc);
            if (sum != 0) {
                self.lin_terms.appendAssumeCapacity(.{ .var_id = sa[ia].var_id, .coeff = sum });
            }
            ia += 1;
            ib += 1;
        }
    }
    const len: u32 = @intCast(self.lin_terms.items.len - start);
    return self.add_val(.{ .int_v = .{ .offset = off, .start = start, .len = len } });
}

pub fn lin_scale(self: *Lowerer, a: LinExpr, factor: i128) SymError!SymValId {
    assert(@as(usize, a.start) + a.len <= self.lin_terms.items.len);
    if (factor == 0) return self.mk_int_const(0);
    const off = try smt.checked_mul(a.offset, factor);
    try self.lin_terms.ensureUnusedCapacity(self.gpa, a.len);
    const sa = self.lin_slice(a);
    const start: u32 = @intCast(self.lin_terms.items.len);
    for (sa) |t| {
        self.lin_terms.appendAssumeCapacity(.{
            .var_id = t.var_id,
            .coeff = try smt.checked_mul(t.coeff, factor),
        });
    }
    return self.add_val(.{
        .int_v = .{ .offset = off, .start = start, .len = @intCast(sa.len) },
    });
}

pub fn lin_expr_eql(self: *const Lowerer, a: LinExpr, b: LinExpr) bool {
    assert(@as(usize, a.start) + a.len <= self.lin_terms.items.len);
    assert(@as(usize, b.start) + b.len <= self.lin_terms.items.len);
    if (a.offset != b.offset or a.len != b.len) return false;
    const sa = self.lin_slice(a);
    const sb = self.lin_slice(b);
    for (sa, sb) |ta, tb| {
        if (ta.var_id != tb.var_id or ta.coeff != tb.coeff) return false;
    }
    return true;
}

fn encode_bounded_div_mod(
    self: *Lowerer,
    a: LinExpr,
    c: i128,
    q_lo: i128,
    q_hi: i128,
    is_mod: bool,
) SymError!SymValId {
    assert(c > 0);
    assert(q_lo <= q_hi);
    if (q_lo == q_hi) {
        if (!is_mod) return self.mk_int_const(q_lo);
        const shift = try smt.checked_mul(q_lo, c);
        const rem_off = try smt.checked_sub(a.offset, shift);
        return self.add_val(.{ .int_v = .{ .offset = rem_off, .start = a.start, .len = a.len } });
    }
    const q = try self.solver.new_int();
    const r = try self.solver.new_int();
    const q_term = [1]smt.LinTerm{.{ .var_id = q, .coeff = 1 }};
    const r_term = [1]smt.LinTerm{.{ .var_id = r, .coeff = 1 }};
    try self.solver.assert_lit(try self.solver.mk_ge(&q_term, 0, &.{}, q_lo));
    try self.solver.assert_lit(try self.solver.mk_le(&q_term, 0, &.{}, q_hi));
    try self.solver.assert_lit(try self.solver.mk_ge(&r_term, 0, &.{}, 0));
    try self.solver.assert_lit(try self.solver.mk_le(&r_term, 0, &.{}, try smt.checked_sub(c, 1)));
    const sa = self.lin_slice(a);
    var cases: [10]smt.Lit = undefined;
    var n_cases: usize = 0;
    var k: i128 = q_lo;
    while (k <= q_hi) : (k += 1) {
        const kc = try smt.checked_mul(k, c);
        const hi_k = try smt.checked_sub(try smt.checked_add(kc, c), 1);
        const ge_k = try self.solver.mk_ge(sa, a.offset, &.{}, kc);
        const le_k = try self.solver.mk_le(sa, a.offset, &.{}, hi_k);
        const in_k = try self.solver.mk_and(&.{ ge_k, le_k });
        const eq_q = try self.solver.mk_eq(&q_term, 0, &.{}, k);
        const eq_r = try self.solver.mk_eq(&r_term, 0, sa, try smt.checked_sub(a.offset, kc));
        try self.solver.add_clause(&.{ smt.neg(in_k), eq_q });
        try self.solver.add_clause(&.{ smt.neg(in_k), eq_r });
        cases[n_cases] = in_k;
        n_cases += 1;
    }
    try self.solver.assert_lit(try self.solver.mk_or(cases[0..n_cases]));
    try self.div_mod_cache.append(self.gpa, .{ .a = a, .divisor = c, .q = q, .r = r });
    return self.mk_int_var(if (is_mod) r else q);
}

/// Encodes `a \div c` or `a % c` for positive constant `c > 0`: `a = c*q + r /\ 0 <= r < c`.
/// Deduplicates `(a, c)` pairs and uses bounded case-split lowering when `a` has tight bounds.
pub fn lin_div_mod(self: *Lowerer, a: LinExpr, c: i128, is_mod: bool) SymError!SymValId {
    assert(a.start + a.len <= self.lin_terms.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    if (c <= 0) return error.Unsupported;
    if (a.len == 0) {
        return self.mk_int_const(if (is_mod) @mod(a.offset, c) else @divFloor(a.offset, c));
    }
    for (self.div_mod_cache.items) |ent| {
        if (ent.divisor == c and self.lin_expr_eql(ent.a, a)) {
            return self.mk_int_var(if (is_mod) ent.r else ent.q);
        }
    }
    const sa = self.lin_slice(a);
    const bounds = try self.solver.lin_expr_level0_bounds(sa, a.offset);
    if (bounds.lo != null and bounds.hi != null) {
        const q_lo = @divFloor(bounds.lo.?, c);
        const q_hi = @divFloor(bounds.hi.?, c);
        if (q_lo <= q_hi and q_hi - q_lo <= 8) {
            return encode_bounded_div_mod(self, a, c, q_lo, q_hi, is_mod);
        }
    }
    const q = try self.solver.new_int();
    const r = try self.solver.new_int();
    const r_term = [1]smt.LinTerm{.{ .var_id = r, .coeff = 1 }};
    try self.solver.assert_lit(try self.solver.mk_ge(&r_term, 0, &.{}, 0));
    const cm1 = try smt.checked_sub(c, 1);
    try self.solver.assert_lit(try self.solver.mk_le(&r_term, 0, &.{}, cm1));
    const rhs = [2]smt.LinTerm{ .{ .var_id = q, .coeff = c }, .{ .var_id = r, .coeff = 1 } };
    try self.solver.assert_lit(try self.solver.mk_eq(sa, a.offset, &rhs, 0));
    try self.div_mod_cache.append(self.gpa, .{ .a = a, .divisor = c, .q = q, .r = r });
    return self.mk_int_var(if (is_mod) r else q);
}

pub fn encode_enum_eq(self: *Lowerer, a: EnumVal, b: EnumVal) SymError!smt.Lit {
    assert(self.enums.vals.items.len <= invalid);
    assert(self.val_defs.items.len == self.vals.items.len);
    return switch (a) {
        .constant => |ca| switch (b) {
            .constant => |cb| if (ca == cb) smt.lit_true else smt.lit_false,
            .sym => |vb| self.solver.mk_eq(&.{.{ .var_id = vb, .coeff = 1 }}, 0, &.{}, ca),
        },
        .sym => |va| switch (b) {
            .constant => |cb| self.solver.mk_eq(&.{.{ .var_id = va, .coeff = 1 }}, 0, &.{}, cb),
            .sym => |vb| if (va == vb)
                smt.lit_true
            else
                self.solver.mk_eq(
                    &.{.{ .var_id = va, .coeff = 1 }},
                    0,
                    &.{.{ .var_id = vb, .coeff = 1 }},
                    0,
                ),
        },
    };
}

/// Iterative structural equality between any two `SymValId`s.
pub fn encode_eq(self: *Lowerer, a0: SymValId, b0: SymValId) SymError!smt.Lit {
    assert(a0 < self.vals.items.len);
    assert(b0 < self.vals.items.len);
    return self.eval_rel(.eq, a0, b0);
}

pub fn encode_subseteq(self: *Lowerer, a0: SymValId, b0: SymValId) SymError!smt.Lit {
    assert(a0 < self.vals.items.len);
    assert(b0 < self.vals.items.len);
    return self.eval_rel(.subseteq, a0, b0);
}

/// Iterative set membership `x \in S` (supports arbitrary nesting, never enumerates huge sets).
pub fn encode_in_set(self: *Lowerer, x0: SymValId, set0: SymValId) SymError!smt.Lit {
    assert(x0 < self.vals.items.len);
    assert(set0 < self.vals.items.len);
    return self.eval_rel(.in_set, x0, set0);
}

pub fn encode_state_eq(self: *Lowerer, a: []const SymValId, b: []const SymValId) SymError!smt.Lit {
    assert(a.len == b.len);
    assert(a.len == self.model.var_count);
    var parts: std.ArrayList(smt.Lit) = .empty;
    defer parts.deinit(self.gpa);
    try parts.ensureTotalCapacity(self.gpa, a.len);
    for (a, b) |va, vb| {
        parts.appendAssumeCapacity(try self.encode_eq(va, vb));
    }
    return self.solver.mk_and(parts.items);
}

/// Iterative ITE (`IF cond THEN t ELSE e`) over any matching `SymVal` shapes.
pub fn encode_ite(self: *Lowerer, cond: smt.Lit, t0: SymValId, e0: SymValId) SymError!SymValId {
    assert(t0 < self.vals.items.len);
    assert(e0 < self.vals.items.len);
    if (cond == smt.lit_true or t0 == e0) return t0;
    if (cond == smt.lit_false) return e0;
    if (is_set_sym(self.vals.items[t0]) and is_set_sym(self.vals.items[e0])) {
        return self.encode_ite_fin_set(cond, t0, e0);
    }
    var w: IteWalk = .{ .gpa = self.gpa };
    defer w.deinit();
    w.push(.{ .t = t0, .e = e0 });
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        assert(steps < 4096);
        const top = &w.stack[w.sp - 1];
        const vt = self.vals.items[top.t];
        const ve = self.vals.items[top.e];
        if (std.meta.activeTag(vt) != std.meta.activeTag(ve)) return error.Unsupported;
        if (top.stage == 0) {
            if (try self.step_ite_leaf(cond, top.t, top.e, &w)) {
                w.sp -= 1;
                continue;
            }
            w.open_stage(top);
            try self.push_ite_children(vt, ve, &w);
            continue;
        }
        const built = try self.finish_ite_composite(vt, w.res.items[top.base..]);
        try w.close_with(top.base, built);
    }
    assert(w.res.items.len == 1);
    return w.res.items[0];
}

pub fn step_ite_leaf(
    self: *Lowerer,
    cond: smt.Lit,
    top_t: SymValId,
    top_e: SymValId,
    w: *IteWalk,
) SymError!bool {
    const vt = self.vals.items[top_t];
    const ve = self.vals.items[top_e];
    assert(std.meta.activeTag(vt) == std.meta.activeTag(ve));
    assert(cond != smt.lit_true);
    assert(cond != smt.lit_false);
    switch (vt) {
        .bool_v => |lt| {
            const out = try self.solver.mk_ite_bool(cond, lt, ve.bool_v);
            try w.res.append(self.gpa, try self.mk_bool_val(out));
            return true;
        },
        .int_v => |lt| {
            try w.res.append(self.gpa, try self.encode_ite_int(cond, lt, ve.int_v));
            return true;
        },
        .enum_v => |et| {
            try w.res.append(self.gpa, try self.encode_ite_enum(cond, et, ve.enum_v));
            return true;
        },
        .fin_set_v => {
            const sv = try self.encode_ite_fin_set(cond, top_t, top_e);
            try w.res.append(self.gpa, sv);
            return true;
        },
        .tuple_v, .record_v, .fcn_v => return false,
        else => return error.Unsupported,
    }
}

pub fn push_ite_children(self: *Lowerer, vt: SymVal, ve: SymVal, w: *IteWalk) SymError!void {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(std.meta.activeTag(vt) == std.meta.activeTag(ve));
    switch (vt) {
        .tuple_v => |tt| {
            const te = ve.tuple_v;
            if (tt.len != te.len or w.sp + tt.len > w.stack.len) return error.Unsupported;
            var k: usize = tt.len;
            while (k > 0) {
                k -= 1;
                w.push(.{
                    .t = self.val_ids.items[tt.start + k],
                    .e = self.val_ids.items[te.start + k],
                });
            }
        },
        .record_v => |rt| {
            const re = ve.record_v;
            if (rt.len != re.len or w.sp + rt.len > w.stack.len) return error.Unsupported;
            var k: usize = rt.len;
            while (k > 0) {
                k -= 1;
                const ft = self.fields.items[rt.start + k];
                const fe = self.fields.items[re.start + k];
                if (ft.name != fe.name) return error.Unsupported;
                w.push(.{ .t = ft.val, .e = fe.val });
            }
        },
        .fcn_v => |ft| {
            const fe = ve.fcn_v;
            if (ft.len != fe.len or w.sp + ft.len > w.stack.len) return error.Unsupported;
            var k: usize = ft.len;
            while (k > 0) {
                k -= 1;
                const et = self.fcn_entries.items[ft.start + k];
                const ee = self.fcn_entries.items[fe.start + k];
                const same = self.pool.value_eq(et.key, ee.key) catch
                    return error.EvalFailed;
                if (!same) return error.Unsupported;
                w.push(.{ .t = et.val, .e = ee.val });
            }
        },
        else => unreachable,
    }
}

pub fn composite_len(sv: SymVal) u32 {
    return switch (sv) {
        .tuple_v, .record_v, .fcn_v => |r| r.len,
        else => unreachable,
    };
}

pub fn composite_child(self: *const Lowerer, sv: SymVal, i: usize) SymValId {
    return switch (sv) {
        .tuple_v => |t| self.val_ids.items[t.start + i],
        .record_v => |r| self.fields.items[r.start + i].val,
        .fcn_v => |f| self.fcn_entries.items[f.start + i].val,
        else => unreachable,
    };
}

pub fn composite_key_cond(
    self: *Lowerer,
    sv: SymVal,
    i: usize,
    key_id: SymValId,
) SymError!smt.Lit {
    return switch (sv) {
        .tuple_v => blk: {
            const k = self.vals.items[key_id].int_v;
            break :blk try self.solver.mk_eq(
                self.lin_slice(k),
                k.offset,
                &.{},
                @intCast(i + 1),
            );
        },
        .record_v => |r| blk: {
            const name = self.fields.items[r.start + i].name;
            const s = self.pool.mk_str(name) catch return error.EvalFailed;
            const code = try self.enums.intern_val(self.gpa, self.pool, s);
            break :blk try self.encode_enum_eq(
                self.vals.items[key_id].enum_v,
                .{ .constant = code },
            );
        },
        .fcn_v => |f| blk: {
            const ksym = try self.sym_from_const_value(self.fcn_entries.items[f.start + i].key);
            break :blk try self.encode_eq(key_id, ksym);
        },
        else => unreachable,
    };
}

pub fn finish_ite_composite(
    self: *Lowerer,
    tmpl: SymVal,
    kids: []const SymValId,
) SymError!SymValId {
    return self.append_composite(
        switch (tmpl) {
            .tuple_v => .tuple,
            .record_v => .record,
            .fcn_v => .fcn,
            else => unreachable,
        },
        .{ .sym = tmpl },
        kids,
    );
}

pub fn bind_ite_clauses(
    self: *Lowerer,
    cond: smt.Lit,
    eq_t: smt.Lit,
    eq_e: smt.Lit,
) SymError!void {
    try self.solver.add_clause(&.{ smt.neg(cond), eq_t });
    try self.solver.add_clause(&.{ cond, eq_e });
}

pub fn encode_ite_int(self: *Lowerer, cond: smt.Lit, t: LinExpr, e: LinExpr) SymError!SymValId {
    assert(@as(usize, t.start) + t.len <= self.lin_terms.items.len);
    assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
    const av = try self.solver.new_int();
    const lhs: smt.LinTerm = .{ .var_id = av, .coeff = 1 };
    const eq_t = try self.solver.mk_eq(&.{lhs}, 0, self.lin_slice(t), t.offset);
    const eq_e = try self.solver.mk_eq(&.{lhs}, 0, self.lin_slice(e), e.offset);
    try self.bind_ite_clauses(cond, eq_t, eq_e);
    return self.mk_int_var(av);
}

pub fn encode_ite_enum(self: *Lowerer, cond: smt.Lit, t: EnumVal, e: EnumVal) SymError!SymValId {
    assert(self.enums.vals.items.len > 0);
    const sv = try self.mk_enum_sym();
    const ev = self.vals.items[sv].enum_v;
    try self.bind_ite_clauses(
        cond,
        try self.encode_enum_eq(ev, t),
        try self.encode_enum_eq(ev, e),
    );
    return sv;
}
