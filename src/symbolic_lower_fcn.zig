//! Lowerer: function definition, application, tuple projection and EXCEPT over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Range = @import("symbolic_types.zig").Range;
const SymField = @import("symbolic_types.zig").SymField;
const SymVal = @import("symbolic_types.zig").SymVal;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const max_fcn_dom = schema_mod.max_fcn_dom;
const SymError = schema_mod.SymError;
const composite_len = Lowerer.composite_len;

pub fn step_fcn_def(self: *Lowerer) SymError!void {
    const ir = &self.model.ir;
    const f = self.top_frame();
    assert(f.kind == .fcn_def_step);
    assert(ir.tags[f.node] == .fcn_def);
    const fd = ir.fcn_defs[ir.a[f.node]];
    if (f.step == 0) {
        const dom_id = self.vstack.pop().?;
        f.def_lit = self.get_val_def(dom_id);
        const qstart = (try self.push_const_quant_domain(dom_id)) orelse
            return error.Unsupported;
        self.enter_domain_frame(f, qstart, @intCast(self.quant_vals.items.len - qstart));
    }
    if (try self.push_next_domain_bind(f, fd.sym, fd.body)) return;
    const qstart = f.a;
    const qlen = f.b;
    const base = f.c;
    const dom_def = f.def_lit;
    _ = self.frames.pop();
    const dom = self.quant_vals.items[qstart..][0..qlen];
    const vals_slice = self.vstack.items[base..];
    assert(vals_slice.len == qlen);
    const vals_def = try self.combine_defs(vals_slice);
    const built = try self.mk_fcn_canon(dom, vals_slice);
    self.set_val_def(built, try self.solver.mk_and(&.{ dom_def, vals_def }));
    self.pop_quant_domain(qstart);
    self.vstack.items.len = base;
    try self.vstack.append(self.gpa, built);
}

pub fn mk_fcn_canon(self: *Lowerer, dom: []const ValueId, vs: []const SymValId) SymError!SymValId {
    assert(dom.len == vs.len);
    if (dom.len == 0) return self.add_val(.{ .tuple_v = .{} });
    if (self.pool.is_one_to_n(dom)) {
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, vs);
        return self.add_val(.{ .tuple_v = .{ .start = start, .len = @intCast(dom.len) } });
    }
    var all_str = true;
    for (dom) |k| {
        if (self.pool.tag(k) != .str_v) {
            all_str = false;
            break;
        }
    }
    if (all_str) {
        var tmp: [max_fcn_dom]SymField = undefined;
        if (dom.len > max_fcn_dom) return error.Unsupported;
        for (dom, vs, 0..) |k, v, i| tmp[i] = .{ .name = self.pool.str_of(k), .val = v };
        std.mem.sort(SymField, tmp[0..dom.len], {}, struct {
            fn lt(_: void, a: SymField, b: SymField) bool {
                return a.name < b.name;
            }
        }.lt);
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(self.gpa, tmp[0..dom.len]);
        return self.add_val(.{ .record_v = .{ .start = start, .len = @intCast(dom.len) } });
    }
    const start: u32 = @intCast(self.fcn_entries.items.len);
    for (dom, vs) |k, v| try self.fcn_entries.append(self.gpa, .{ .key = k, .val = v });
    return self.add_val(.{ .fcn_v = .{ .start = start, .len = @intCast(dom.len) } });
}

pub fn step_field_access(self: *Lowerer) SymError!void {
    const f = self.frames.pop().?;
    const rec_id = self.vstack.pop().?;
    assert(rec_id < self.vals.items.len);
    const val = self.lookup_record_field(rec_id, f.a) orelse return error.Unsupported;
    try self.vstack.append(self.gpa, try self.with_extra_def(val, self.get_val_def(rec_id)));
}

pub fn step_tuple_proj(self: *Lowerer) SymError!void {
    const f = self.frames.pop().?;
    const tup_id = self.vstack.pop().?;
    assert(tup_id < self.vals.items.len);
    if (self.vals.items[tup_id] != .tuple_v) return error.Unsupported;
    const t = self.vals.items[tup_id].tuple_v;
    if (f.a >= t.len) return error.Unsupported;
    const elem = self.val_ids.items[t.start + f.a];
    try self.vstack.append(self.gpa, try self.with_extra_def(elem, self.get_val_def(tup_id)));
}

pub fn step_fcn_apply(self: *Lowerer) SymError!void {
    const ir = &self.model.ir;
    const f = self.top_frame();
    assert(f.kind == .fcn_apply_step);
    assert(ir.tags[f.node] == .fcn_apply);
    const args = ir.ids_slice(ir.b[f.node], ir.c[f.node]);
    if (f.step < args.len) {
        try self.eval_next(f, args[f.step], .both);
        return;
    }
    const base = f.a;
    _ = self.frames.pop();
    const fcn_id = self.vstack.items[base];
    const key_id = if (args.len == 1)
        self.vstack.items[base + 1]
    else blk: {
        const kdef = try self.combine_defs(self.vstack.items[base + 1 ..]);
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, self.vstack.items[base + 1 ..]);
        const range: Range = .{ .start = start, .len = @intCast(args.len) };
        const kv = try self.add_val(.{ .tuple_v = range });
        self.set_val_def(kv, kdef);
        break :blk kv;
    };
    self.vstack.items.len = base;
    try self.vstack.append(self.gpa, try self.encode_fcn_apply(fcn_id, key_id));
}

const ConstKeyHit = union(enum) { dynamic, found: usize, missing };

fn resolve_const_key(self: *Lowerer, sv: SymVal, key_id: SymValId) SymError!ConstKeyHit {
    assert(key_id < self.vals.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    const kv = self.vals.items[key_id];
    switch (sv) {
        .tuple_v => |t| {
            const b = try self.solver.lin_expr_level0_bounds(
                self.lin_slice(kv.int_v),
                kv.int_v.offset,
            );
            if (b.lo == null or b.hi == null or b.lo.? != b.hi.?) return .dynamic;
            const off = b.lo.?;
            if (off < 1 or off > t.len) return .missing;
            return .{ .found = @intCast(off - 1) };
        },
        .record_v => |r| {
            const code = switch (kv.enum_v) {
                .constant => |c| c,
                .sym => return .dynamic,
            };
            const val = self.enums.vals.items[code];
            if (self.pool.tag(val) != .str_v) return .missing;
            const name = self.pool.str_of(val);
            for (0..r.len) |i| {
                if (self.fields.items[r.start + i].name == name) return .{ .found = i };
            }
            return .missing;
        },
        .fcn_v => |fc| {
            const ck = (try self.try_const_value_of(key_id)) orelse blk: {
                if (kv == .int_v) {
                    const b = try self.solver.lin_expr_level0_bounds(
                        self.lin_slice(kv.int_v),
                        kv.int_v.offset,
                    );
                    if (b.lo != null and b.hi != null and b.lo.? == b.hi.? and
                        b.lo.? >= std.math.minInt(i64) and b.lo.? <= std.math.maxInt(i64))
                    {
                        break :blk self.pool.mk_int_in(.perm, @intCast(b.lo.?)) catch
                            return error.EvalFailed;
                    }
                }
                return .dynamic;
            };
            for (0..fc.len) |i| {
                const same = self.pool.value_eq(self.fcn_entries.items[fc.start + i].key, ck) catch
                    return error.EvalFailed;
                if (same) return .{ .found = i };
            }
            return .missing;
        },
        else => return .dynamic,
    }
}

pub fn encode_fcn_apply(self: *Lowerer, fcn_id: SymValId, key_id: SymValId) SymError!SymValId {
    assert(fcn_id < self.vals.items.len);
    assert(key_id < self.vals.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    const sv = self.vals.items[fcn_id];
    const kv = self.vals.items[key_id];
    const n = switch (sv) {
        .tuple_v => |t| blk: {
            if (t.len == 0 or kv != .int_v) return error.Unsupported;
            break :blk t.len;
        },
        .record_v => |r| blk: {
            if (r.len == 0 or kv != .enum_v) return error.Unsupported;
            break :blk r.len;
        },
        .fcn_v => |fc| blk: {
            if (fc.len == 0) return error.Unsupported;
            break :blk fc.len;
        },
        else => return error.Unsupported,
    };
    const base_def = try self.combine_defs(&.{ fcn_id, key_id });
    const first = self.composite_child(sv, 0);
    switch (try resolve_const_key(self, sv, key_id)) {
        .found => |idx| return self.with_extra_def(self.composite_child(sv, idx), base_def),
        .missing => {
            const dummy = try self.alloc_fresh_like(first);
            self.set_val_def(dummy, smt.lit_false);
            return dummy;
        },
        .dynamic => {},
    }
    var i: usize = n - 1;
    var acc = self.composite_child(sv, i);
    const last_cond = try self.composite_key_cond(sv, i, key_id);
    var acc_def = try self.solver.mk_and(&.{ last_cond, self.get_val_def(acc) });
    while (i > 0) {
        i -= 1;
        const elem = self.composite_child(sv, i);
        const cond = try self.composite_key_cond(sv, i, key_id);
        acc = try self.encode_ite(cond, elem, acc);
        acc_def = try self.solver.mk_ite_bool(cond, self.get_val_def(elem), acc_def);
    }
    const out = try self.add_val(self.vals.items[acc]);
    self.set_val_def(out, try self.solver.mk_and(&.{ base_def, acc_def }));
    return out;
}

fn push_node_id(stack: *[256]core_ir.ExprId, sp: *usize, id: core_ir.ExprId) bool {
    assert(sp.* <= stack.len);
    assert(stack.len == 256);
    if (sp.* >= stack.len) return false;
    stack[sp.*] = id;
    sp.* += 1;
    return true;
}

fn expr_uses_sym(ir: *const core_ir.CoreIr, root: core_ir.ExprId, target: core_ir.SymId) bool {
    assert(root < ir.tags.len);
    assert(target < ir.syms.len);
    var stack: [256]core_ir.ExprId = undefined;
    var sp: usize = 0;
    stack[0] = root;
    sp = 1;
    while (sp > 0) {
        sp -= 1;
        const id = stack[sp];
        switch (ir.tags[id]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .trap => {},
            .local_ref => if (ir.a[id] == target) return true,
            .op, .builtin_call, .op_call => {
                if (ir.tags[id] == .op_call and ir.a[id] == target) return true;
                for (ir.ids_slice(ir.b[id], ir.c[id])) |c| {
                    if (!push_node_id(&stack, &sp, c)) return true;
                }
            },
            .apply_expr, .fcn_apply => {
                if (!push_node_id(&stack, &sp, ir.a[id])) return true;
                for (ir.ids_slice(ir.b[id], ir.c[id])) |c| {
                    if (!push_node_id(&stack, &sp, c)) return true;
                }
            },
            .field_get, .tuple_proj => if (!push_node_id(&stack, &sp, ir.a[id])) return true,
            .if_expr => {
                if (!push_node_id(&stack, &sp, ir.a[id])) return true;
                if (!push_node_id(&stack, &sp, ir.b[id])) return true;
                if (!push_node_id(&stack, &sp, ir.c[id])) return true;
            },
            .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
                if (!push_node_id(&stack, &sp, ir.b[id])) return true;
                if (!push_node_id(&stack, &sp, ir.c[id])) return true;
            },
            .fcn_def => {
                const fd = ir.fcn_defs[ir.a[id]];
                if (!push_node_id(&stack, &sp, fd.set_expr)) return true;
                if (!push_node_id(&stack, &sp, fd.body)) return true;
            },
            .record, .record_set => {
                for (ir.fields_slice(ir.a[id], ir.b[id])) |fld| {
                    if (!push_node_id(&stack, &sp, fld.expr)) return true;
                }
            },
            .except_one => {
                const es = ir.except_steps[ir.a[id]];
                if (!push_node_id(&stack, &sp, es.base)) return true;
                if (!push_node_id(&stack, &sp, es.val_expr)) return true;
                if (!es.is_field and !push_node_id(&stack, &sp, es.key_or_field)) return true;
            },
            .lambda => if (!push_node_id(&stack, &sp, ir.c[id])) return true,
            .temporal_quant => if (!push_node_id(&stack, &sp, ir.b[id])) return true,
        }
    }
    return false;
}

pub fn step_except(self: *Lowerer) SymError!void {
    const ir = &self.model.ir;
    const f = self.top_frame();
    assert(f.kind == .except_step);
    assert(ir.tags[f.node] == .except_one);
    const es = ir.except_steps[ir.a[f.node]];
    if (f.step == 0) {
        if (!es.is_field) {
            f.step = 1;
            try self.push_eval(es.key_or_field, f.bind, .both);
            return;
        }
        const base_id = self.vstack.items[self.vstack.items.len - 1];
        if (self.vals.items[base_id] != .record_v) return error.Unsupported;
        const old_at = self.lookup_record_field(base_id, es.key_or_field) orelse {
            _ = self.frames.pop();
            return;
        };
        const bh = try self.push_bind(.{
            .kind = .val,
            .sym = es.val_sym,
            .next = f.bind,
            .a = old_at,
        });
        f.step = 2;
        try self.push_eval(es.val_expr, bh, .both);
        return;
    }
    if (f.step == 1) {
        const key_id = self.vstack.pop().?;
        const base_id = self.vstack.items[self.vstack.items.len - 1];
        f.a = key_id;
        f.step = 2;
        if (!expr_uses_sym(ir, es.val_expr, es.val_sym)) {
            try self.push_eval(es.val_expr, f.bind, .both);
            return;
        }
        const old_at = try self.encode_fcn_apply(base_id, key_id);
        const bh = try self.push_bind(.{
            .kind = .val,
            .sym = es.val_sym,
            .next = f.bind,
            .a = old_at,
        });
        try self.push_eval(es.val_expr, bh, .both);
        return;
    }
    const key_id = f.a;
    _ = self.frames.pop();
    const new_val = self.vstack.pop().?;
    const base_id = self.vstack.pop().?;
    const out = if (es.is_field)
        try self.update_record_field(base_id, es.key_or_field, new_val)
    else
        try self.update_fcn_key(base_id, key_id, new_val);
    try self.vstack.append(self.gpa, out);
}

pub fn lookup_record_field(self: *const Lowerer, rec_id: SymValId, name: StrId) ?SymValId {
    assert(rec_id < self.vals.items.len);
    if (self.vals.items[rec_id] != .record_v) return null;
    const r = self.vals.items[rec_id].record_v;
    for (0..r.len) |i| {
        const fld = self.fields.items[r.start + i];
        if (fld.name == name) return fld.val;
    }
    return null;
}

pub fn update_record_field(
    self: *Lowerer,
    rec_id: SymValId,
    name: StrId,
    new_val: SymValId,
) SymError!SymValId {
    assert(rec_id < self.vals.items.len);
    assert(new_val < self.vals.items.len);
    if (self.vals.items[rec_id] != .record_v) return error.Unsupported;
    const r = self.vals.items[rec_id].record_v;
    const start: u32 = @intCast(self.fields.items.len);
    try self.fields.ensureUnusedCapacity(self.gpa, r.len);
    var has_fld = false;
    for (0..r.len) |i| {
        const fld = self.fields.items[r.start + i];
        const hit = fld.name == name;
        if (hit) has_fld = true;
        self.fields.appendAssumeCapacity(.{
            .name = fld.name,
            .val = if (hit) new_val else fld.val,
        });
    }
    const out = try self.add_val(.{ .record_v = .{ .start = start, .len = r.len } });
    const d = if (has_fld)
        try self.combine_defs(&.{ rec_id, new_val })
    else
        self.get_val_def(rec_id);
    self.set_val_def(out, d);
    return out;
}

pub fn update_fcn_key(
    self: *Lowerer,
    base_id: SymValId,
    key_id: SymValId,
    new_val: SymValId,
) SymError!SymValId {
    assert(base_id < self.vals.items.len);
    assert(key_id < self.vals.items.len);
    assert(new_val < self.vals.items.len);
    const bv = self.vals.items[base_id];
    if (bv != .tuple_v and bv != .record_v and bv != .fcn_v) return error.Unsupported;
    const n = composite_len(bv);
    if (n == 0) return self.with_extra_def(base_id, self.get_val_def(key_id));
    if (n > max_fcn_dom) return error.Unsupported;
    const key_matches = switch (bv) {
        .tuple_v => self.vals.items[key_id] == .int_v,
        .record_v => self.vals.items[key_id] == .enum_v,
        .fcn_v => true,
        else => unreachable,
    };
    var kids: [max_fcn_dom]SymValId = undefined;
    var slots_def = try self.combine_defs(&.{ base_id, key_id });
    const new_def = self.get_val_def(new_val);
    if (key_matches) {
        switch (try resolve_const_key(self, bv, key_id)) {
            .found => |hit| {
                for (0..n) |i| {
                    kids[i] = if (i == hit) new_val else self.composite_child(bv, i);
                }
                const out = try self.finish_ite_composite(bv, kids[0..n]);
                self.set_val_def(out, try self.solver.mk_and(&.{ slots_def, new_def }));
                return out;
            },
            .missing => return self.with_extra_def(base_id, self.get_val_def(key_id)),
            .dynamic => {},
        }
    }
    for (0..n) |i| {
        const old = self.composite_child(bv, i);
        if (!key_matches) {
            kids[i] = old;
            continue;
        }
        const cond = try self.composite_key_cond(bv, i, key_id);
        kids[i] = try self.encode_ite(cond, new_val, old);
        const sd = try self.solver.mk_ite_bool(cond, new_def, self.get_val_def(old));
        slots_def = try self.solver.mk_and(&.{ slots_def, sd });
    }
    const out = try self.finish_ite_composite(bv, kids[0..n]);
    self.set_val_def(out, slots_def);
    return out;
}

pub fn mk_const_set_sym(self: *Lowerer, raw: ValueId) SymError!SymValId {
    const perm = self.pool.promote_keep_lazy(raw) catch return error.EvalFailed;
    return self.add_val(.{ .set_const = perm });
}

pub fn step_domain(self: *Lowerer) SymError!void {
    _ = self.frames.pop();
    const v = self.vstack.pop().?;
    assert(v < self.vals.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    const vdef = self.get_val_def(v);
    const out = switch (self.vals.items[v]) {
        .tuple_v => |t| try self.mk_const_set_sym(
            self.pool.mk_interval(1, t.len) catch return error.EvalFailed,
        ),
        .record_v, .fcn_v => |r| blk: {
            if (r.len > max_fcn_dom) return error.Unsupported;
            var ks: [max_fcn_dom]ValueId = undefined;
            for (0..r.len) |i| {
                ks[i] = if (self.vals.items[v] == .record_v)
                    self.pool.mk_str(self.fields.items[r.start + i].name) catch
                        return error.EvalFailed
                else
                    self.fcn_entries.items[r.start + i].key;
            }
            const sv = self.pool.mk_set(ks[0..r.len]) catch return error.EvalFailed;
            break :blk try self.mk_const_set_sym(sv);
        },
        else => return error.Unsupported,
    };
    self.set_val_def(out, vdef);
    try self.vstack.append(self.gpa, out);
}
