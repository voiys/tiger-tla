//! Lowerer: function definition, application and EXCEPT frame steps.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const Frame = @import("symbolic_types.zig").Frame;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const Range = @import("symbolic_types.zig").Range;
const SymField = @import("symbolic_types.zig").SymField;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_except_path = schema_mod.max_except_path;
const SymError = schema_mod.SymError;
const composite_len = Lowerer.composite_len;

// ---------------------------------------------------------------- Functions, Records, EXCEPT

pub fn eval_fcn_def(self: *Lowerer, fd: anytype, f: Frame) SymError!void {
    assert(f.env < self.env.cells.items.len);
    if (fd.rec_name != invalid) return error.Unsupported;
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return error.Unsupported;
    try self.push_frame(.{
        .kind = .fcn_def_step,
        .node = f.node,
        .env = f.env,
        .bind = f.bind,
        .pol = .both,
        .primed = f.primed,
        .step = 0,
        .c = @intCast(self.vstack.items.len),
    });
    try self.push_eval(bs[0].set_node, f.env, f.bind, .both, f.primed);
}

pub fn step_fcn_def(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .fcn_def_step);
    assert(f.env < self.env.cells.items.len);
    const fd = self.env.node(f.node).fcn_def;
    const b0 = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
    const vname = self.env.str_ids(b0.names)[0];
    if (f.step == 0) {
        const dom_id = self.vstack.pop().?;
        f.def_lit = self.get_val_def(dom_id);
        const qstart = (try self.push_const_quant_domain(dom_id)) orelse
            return error.Unsupported;
        self.enter_domain_frame(f, qstart, @intCast(self.quant_vals.items.len - qstart));
    }
    if (try self.push_next_domain_bind(f, vname, fd.body)) return;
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
    if (self.env.pool.is_one_to_n(dom)) {
        const start: u32 = @intCast(self.val_ids.items.len);
        try self.val_ids.appendSlice(self.gpa, vs);
        return self.add_val(.{ .tuple_v = .{ .start = start, .len = @intCast(dom.len) } });
    }
    var all_str = true;
    for (dom) |k| {
        if (self.env.pool.tag(k) != .str_v) {
            all_str = false;
            break;
        }
    }
    if (all_str) {
        var tmp: [max_fcn_dom]SymField = undefined;
        if (dom.len > max_fcn_dom) return error.Unsupported;
        for (dom, vs, 0..) |k, v, i| tmp[i] = .{ .name = self.env.pool.str_of(k), .val = v };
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
    assert(self.val_defs.items.len == self.vals.items.len);
    if (self.vals.items[rec_id] != .record_v) return error.Unsupported;
    const r = self.vals.items[rec_id].record_v;
    for (0..r.len) |i| {
        const fld = self.fields.items[r.start + i];
        if (fld.name == f.a) {
            const out = try self.with_extra_def(fld.val, self.get_val_def(rec_id));
            try self.vstack.append(self.gpa, out);
            return;
        }
    }
    return error.Unsupported;
}

pub fn step_fcn_apply(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .fcn_apply_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .fcn_apply);
    const fa = self.env.node(f.node).fcn_apply;
    const args = self.env.node_ids(fa.args);
    if (f.step < args.len) {
        const nid = args[f.step];
        try self.eval_next(f, nid, .both);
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
        .fcn_v => |f| blk: {
            if (f.len == 0) return error.Unsupported;
            break :blk f.len;
        },
        else => return error.Unsupported,
    };
    const base_def = try self.combine_defs(&.{ fcn_id, key_id });
    const first = self.composite_child(sv, 0);
    if (sv == .tuple_v and kv.int_v.len == 0) {
        const off = kv.int_v.offset;
        if (off < 1 or off > n) {
            const dummy = try self.alloc_fresh_like(first);
            self.set_val_def(dummy, smt.lit_false);
            return dummy;
        }
        return self.with_extra_def(self.composite_child(sv, @intCast(off - 1)), base_def);
    }
    var acc = try self.alloc_fresh_like(first);
    var acc_def: smt.Lit = smt.lit_false;
    var i: usize = n;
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

pub fn step_except(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .except_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .except);
    const ex = self.env.node(f.node).except;
    const upds = ast.AstStore.get_slice(
        ast.ExceptUpdate,
        &self.env.store.except_updates,
        ex.updates,
    );
    if (f.a >= upds.len) {
        _ = self.frames.pop();
        return;
    }
    const upd = upds[f.a];
    const path = ast.AstStore.get_slice(
        ast.ExceptPathElem,
        &self.env.store.except_paths,
        upd.path,
    );
    if (path.len == 0 or path.len > max_except_path) return error.Unsupported;
    if (f.step == 0) return self.step_except_keys(f, path, upd.value);
    try self.step_except_apply(f, path);
}

pub fn step_except_keys(
    self: *Lowerer,
    f: *Frame,
    path: []const ast.ExceptPathElem,
    val_node: NodeId,
) SymError!void {
    assert(f.step == 0);
    assert(path.len >= 1);
    assert(path.len <= max_except_path);
    assert(f.kind == .except_step);
    if (f.c == 0) {
        f.b = @intCast(self.except_keys.items.len);
    } else if (!path[f.c - 1].is_field) {
        try self.except_keys.append(self.gpa, self.vstack.pop().?);
    }
    while (f.c < path.len) {
        const pe = path[f.c];
        f.c += 1;
        if (pe.is_field) {
            try self.except_keys.append(self.gpa, invalid);
        } else {
            try self.push_eval(pe.key_node, f.env, f.bind, .both, f.primed);
            return;
        }
    }
    const keys = self.except_keys.items[f.b..][0..path.len];
    const base_id = self.vstack.items[self.vstack.items.len - 1];
    const old_at = (try self.read_except_path_leaf(base_id, path, keys)) orelse {
        self.except_keys.items.len = f.b;
        f.a += 1;
        f.c = 0;
        return;
    };
    const bhead = try self.push_bind(.{
        .kind = .val,
        .name = eval.at_name,
        .next = f.bind,
        .a = old_at,
    });
    f.step = 1;
    try self.push_eval(val_node, f.env, bhead, .both, f.primed);
}

pub fn read_except_path_leaf(
    self: *Lowerer,
    base_id: SymValId,
    path: []const ast.ExceptPathElem,
    keys: []const SymValId,
) SymError!?SymValId {
    assert(path.len == keys.len);
    assert(path.len >= 1);
    assert(base_id < self.vals.items.len);
    var cur = base_id;
    for (path, keys) |pe, key_id| {
        if (pe.is_field) {
            cur = self.lookup_record_field(cur, pe.field_name) orelse return null;
        } else {
            cur = try self.encode_fcn_apply(cur, key_id);
        }
    }
    return cur;
}

pub fn step_except_apply(
    self: *Lowerer,
    f: *Frame,
    path: []const ast.ExceptPathElem,
) SymError!void {
    assert(f.step == 1);
    assert(path.len >= 1);
    assert(path.len <= max_except_path);
    const new_val = self.vstack.pop().?;
    const base_id = self.vstack.pop().?;
    const keys = self.except_keys.items[f.b..][0..path.len];
    var subs: [max_except_path]SymValId = undefined;
    subs[0] = base_id;
    for (0..path.len - 1) |i| {
        const pe = path[i];
        if (pe.is_field) {
            subs[i + 1] = self.lookup_record_field(subs[i], pe.field_name) orelse {
                self.except_keys.items.len = f.b;
                try self.vstack.append(self.gpa, base_id);
                f.a += 1;
                f.c = 0;
                f.step = 0;
                return;
            };
        } else {
            subs[i + 1] = try self.encode_fcn_apply(subs[i], keys[i]);
        }
    }
    var acc = new_val;
    var d: usize = path.len;
    while (d > 0) {
        d -= 1;
        const pe = path[d];
        acc = if (pe.is_field)
            try self.update_record_field(subs[d], pe.field_name, acc)
        else
            try self.update_fcn_key(subs[d], keys[d], acc);
    }
    self.except_keys.items.len = f.b;
    try self.vstack.append(self.gpa, acc);
    f.a += 1;
    f.c = 0;
    f.step = 0;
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
    const perm = self.env.pool.promote_keep_lazy(raw) catch return error.EvalFailed;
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
            self.env.pool.mk_interval(1, t.len) catch return error.EvalFailed,
        ),
        .record_v, .fcn_v => |r| blk: {
            if (r.len > max_fcn_dom) return error.Unsupported;
            var ks: [max_fcn_dom]ValueId = undefined;
            for (0..r.len) |i| {
                ks[i] = if (self.vals.items[v] == .record_v)
                    self.env.pool.mk_str(self.fields.items[r.start + i].name) catch
                        return error.EvalFailed
                else
                    self.fcn_entries.items[r.start + i].key;
            }
            const sv = self.env.pool.mk_set(ks[0..r.len]) catch return error.EvalFailed;
            break :blk try self.mk_const_set_sym(sv);
        },
        else => return error.Unsupported,
    };
    self.set_val_def(out, vdef);
    try self.vstack.append(self.gpa, out);
}
