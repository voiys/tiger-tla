//! Schema inference: merge/close steps and value-derived schemas over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const ValueId = value.ValueId;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const SymError = schema_mod.SymError;
const collect_small_set = schema_mod.collect_small_set;
const SchemaField = schema_mod.SchemaField;
const InferStepRes = SchemaInfer.InferStepRes;
const InferTask = SchemaInfer.InferTask;
const ValSchemaTask = SchemaInfer.ValSchemaTask;
const ValWalk = SchemaInfer.ValWalk;

pub fn rebuild_except_node(
    self: *SchemaInfer,
    sid: u32,
    es: core_ir.ExceptStep,
    new_child: u32,
) SymError!?u32 {
    assert(sid < self.schemas.nodes.items.len);
    assert(new_child < self.schemas.nodes.items.len);
    const nd = self.schemas.nodes.items[sid];
    if (es.is_field) {
        if (nd.kind != .record or nd.len > max_fcn_dom) return null;
        var flds: [max_fcn_dom]SchemaField = undefined;
        for (0..nd.len) |j| {
            const f = self.schemas.fields.items[nd.start + j];
            const fsid = if (f.name == es.key_or_field) new_child else f.schema;
            flds[j] = .{ .name = f.name, .schema = fsid };
        }
        return try self.schemas.add_record(self.gpa, flds[0..nd.len]);
    }
    if (nd.kind == .fcn) {
        return try self.schemas.add(self.gpa, .{
            .kind = .fcn,
            .start = nd.start,
            .len = nd.len,
            .elem = new_child,
        });
    }
    if (nd.kind != .tuple or nd.len > max_fcn_dom) return null;
    var elems: [max_fcn_dom]u32 = undefined;
    const idx = try self.eval_const_int(es.key_or_field);
    for (0..nd.len) |j| {
        const orig = self.schemas.elems.items[nd.start + j];
        if (idx) |iv| {
            if (iv < 1 or iv > nd.len) return null;
            elems[j] = if (@as(usize, @intCast(iv - 1)) == j) new_child else orig;
        } else {
            const ms = try self.schemas.merge_schemas(self.gpa, self.pool, orig, new_child);
            elems[j] = ms orelse return null;
        }
    }
    return try self.schemas.add_tuple(self.gpa, elems[0..nd.len]);
}

pub fn close_infer_merge_all(self: *SchemaInfer, kids: []const u32) SymError!?u32 {
    assert(kids.len > 0);
    assert(self.pool.consistent());
    var acc = kids[0];
    for (kids[1..]) |ks| {
        const ms = try self.schemas.merge_schemas(self.gpa, self.pool, acc, ks);
        acc = ms orelse return null;
    }
    return acc;
}

pub fn close_infer_fcn_comb(self: *SchemaInfer, kids: []const u32) SymError!?u32 {
    assert(kids.len == 2);
    assert(self.pool.consistent());
    const na = self.schemas.nodes.items[kids[0]];
    const nb = self.schemas.nodes.items[kids[1]];
    if (na.kind != .fcn or nb.kind != .fcn) return null;
    var raw: [max_fcn_dom * 2]ValueId = undefined;
    if (na.len + nb.len > raw.len) return null;
    @memcpy(raw[0..na.len], self.schemas.keys.items[na.start..][0..na.len]);
    @memcpy(raw[na.len..][0..nb.len], self.schemas.keys.items[nb.start..][0..nb.len]);
    const sv = self.pool.mk_set(raw[0 .. na.len + nb.len]) catch return error.EvalFailed;
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(self.gpa);
    const ok = try collect_small_set(self.gpa, self.pool, sv, max_fcn_dom, &dom);
    if (!ok or dom.items.len == 0) return null;
    const em = try self.schemas.merge_schemas(self.gpa, self.pool, na.elem, nb.elem);
    const elem = em orelse return null;
    return try self.schemas.add_fcn_canon(self.gpa, self.pool, dom.items, elem);
}

pub fn step_infer_close(
    self: *SchemaInfer,
    top: InferTask,
    kids: []const u32,
    dom_buf: *const std.ArrayList(ValueId),
) SymError!?u32 {
    const ir = &self.model.ir;
    assert(top.stage == 1);
    assert(top.node < ir.tags.len);
    switch (top.merge_mode) {
        .merge_all => return self.close_infer_merge_all(kids),
        .cap_either => return if (kids.len == 1) kids[0] else null,
        .fcn_comb => return self.close_infer_fcn_comb(kids),
        .field_get => {
            if (kids.len != 1) return null;
            const nd = self.schemas.nodes.items[kids[0]];
            if (nd.kind != .record) return null;
            for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
                if (f.name == top.field) return f.schema;
            }
            return null;
        },
        .tuple_proj => {
            if (kids.len != 1) return null;
            const nd = self.schemas.nodes.items[kids[0]];
            if (nd.kind != .tuple or top.field >= nd.len) return null;
            return self.schemas.elems.items[nd.start + top.field];
        },
        .head_elem => {
            if (kids.len != 1) return null;
            const nd = self.schemas.nodes.items[kids[0]];
            if (nd.kind != .tuple or nd.len == 0) return null;
            return self.schemas.elems.items[nd.start];
        },
        .fcn_idx => {
            if (kids.len != 1) return null;
            const nd = self.schemas.nodes.items[kids[0]];
            if (nd.kind == .fcn) return nd.elem;
            if (nd.kind != .tuple or nd.len == 0) return null;
            const args = ir.ids_slice(ir.b[top.node], ir.c[top.node]);
            if (args.len == 1) {
                if (try self.eval_const_int(args[0])) |iv| {
                    if (iv >= 1 and iv <= nd.len) {
                        const off = nd.start + @as(usize, @intCast(iv - 1));
                        return self.schemas.elems.items[off];
                    }
                    return null;
                }
            }
            return self.close_infer_merge_all(self.schemas.elems.items[nd.start..][0..nd.len]);
        },
        .except_upd => {
            if (kids.len != 2) return null;
            const es = ir.except_steps[ir.a[top.node]];
            const leaf = (try self.step_except_schema(kids[0], es, top.bind)) orelse return null;
            const merged = (try self.schemas.merge_schemas(
                self.gpa,
                self.pool,
                leaf,
                kids[1],
            )) orelse return null;
            return self.rebuild_except_node(kids[0], es, merged);
        },
        else => return self.step_infer_close_ctor(top, kids, dom_buf),
    }
}

pub fn step_infer_close_ctor(
    self: *SchemaInfer,
    top: InferTask,
    kids: []const u32,
    dom_buf: *const std.ArrayList(ValueId),
) SymError!?u32 {
    const ir = &self.model.ir;
    assert(top.stage == 1);
    assert(top.node < ir.tags.len);
    return switch (ir.tags[top.node]) {
        .record, .record_set => blk: {
            const fns = ir.fields_slice(ir.a[top.node], ir.b[top.node]);
            if (fns.len != kids.len or fns.len > max_fcn_dom) break :blk null;
            var flds: [max_fcn_dom]SchemaField = undefined;
            for (fns, kids, 0..) |f, sid, i| flds[i] = .{ .name = f.name, .schema = sid };
            break :blk try self.schemas.add_record(self.gpa, flds[0..fns.len]);
        },
        .fcn_def => blk: {
            if (kids.len != 1) break :blk null;
            const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
            break :blk try self.schemas.add_fcn_canon(self.gpa, self.pool, dom, kids[0]);
        },
        .op => switch (ir.op_of(top.node)) {
            .tuple, .cross => try self.schemas.add_tuple(self.gpa, kids),
            .fcn_set, .fcn_single => blk: {
                if (kids.len != 1) break :blk null;
                const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
                break :blk try self.schemas.add_fcn_canon(self.gpa, self.pool, dom, kids[0]);
            },
            else => null,
        },
        else => null,
    };
}

pub fn schema_from_value(self: *SchemaInfer, root: ValueId) SymError!?u32 {
    assert(root != none_val);
    assert(self.pool.consistent());
    return self.run_val_schema_stack(.{ .is_set = false, .val = root });
}

pub fn schema_from_set_value(self: *SchemaInfer, sv: ValueId) SymError!?u32 {
    assert(sv != none_val);
    assert(self.pool.consistent());
    return self.run_val_schema_stack(.{ .is_set = true, .val = sv });
}

pub fn run_val_schema_stack(self: *SchemaInfer, first: ValSchemaTask) SymError!?u32 {
    assert(first.val != none_val);
    var w: ValWalk = .{ .gpa = self.gpa };
    defer w.deinit();
    w.push(first);
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        if (steps >= 1024) return null;
        const top = &w.stack[w.sp - 1];
        if (top.stage == 0) {
            const st = if (!top.is_set)
                try self.open_val_schema(top, &w)
            else
                try self.open_set_val_schema(top, &w);
            switch (st) {
                .done => w.sp -= 1,
                .pushed => {},
                .fail => return null,
            }
            continue;
        }
        const kids = w.res.items[top.base..];
        const built = (try self.close_val_schema(top.*, kids, &w.dom_buf)) orelse return null;
        try self.finish_walk_step(ValSchemaTask, &w, top.*, built);
    }
    assert(w.res.items.len == 1);
    return w.res.items[0];
}

pub fn push_val_kids(
    self: *SchemaInfer,
    top: *ValSchemaTask,
    n: u32,
    off: u32,
    as_set: bool,
    w: *ValWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.val != none_val);
    if (n == 0 or n > max_fcn_dom or w.sp + n > w.stack.len) return .fail;
    w.open_stage(top);
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        const kid = self.pool.kid(top.val, off + @as(u32, @intCast(k)));
        w.push(.{ .is_set = as_set, .val = kid });
    }
    return .pushed;
}

pub fn open_val_schema(self: *SchemaInfer, top: *ValSchemaTask, w: *ValWalk) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const e = self.pool.get(top.val);
    switch (e.tag) {
        .int_v => return w.emit(try self.schemas.add_prim(self.gpa, .int)),
        .bool_v => return w.emit(try self.schemas.add_prim(self.gpa, .bool_t)),
        .str_v, .model_v => {
            _ = try self.enums.intern_val(self.gpa, self.pool, top.val);
            return w.emit(try self.schemas.add_prim(self.gpa, .enum_t));
        },
        .set_enum => {
            if (e.n > max_fcn_dom) return .fail;
            if (e.n == 0) return w.emit(try self.schemas.add_fin_set(self.gpa, &.{}));
            var dom: std.ArrayList(ValueId) = .empty;
            defer dom.deinit(self.gpa);
            if (!try collect_small_set(self.gpa, self.pool, top.val, max_fcn_dom, &dom)) {
                return .fail;
            }
            return w.emit(try self.schemas.add_fin_set(self.gpa, dom.items));
        },
        .tuple, .record => {
            const off: u32 = if (e.tag == .record) e.n else 0;
            return self.push_val_kids(top, e.n, off, false, w);
        },
        .fcn => {
            if (e.n == 0 or e.n > max_fcn_dom or w.sp + e.n > w.stack.len) return .fail;
            top.dom_start = @intCast(w.dom_buf.items.len);
            top.dom_len = e.n;
            for (0..e.n) |i| try w.dom_buf.append(self.gpa, self.pool.kid(top.val, @intCast(i)));
            return self.push_val_kids(top, e.n, e.n, false, w);
        },
        else => return .fail,
    }
}

pub fn open_set_val_cup(
    self: *SchemaInfer,
    a: ValueId,
    b: ValueId,
    top: *ValSchemaTask,
    w: *ValWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const ea = self.pool.get(a);
    const eb = self.pool.get(b);
    if (ea.tag == .set_enum and ea.n == 0) {
        top.val = b;
        return .pushed;
    }
    if (eb.tag == .set_enum and eb.n == 0) {
        top.val = a;
        return .pushed;
    }
    if (w.sp + 2 > w.stack.len) return .fail;
    w.open_stage(top);
    w.push(.{ .is_set = true, .val = b });
    w.push(.{ .is_set = true, .val = a });
    return .pushed;
}

pub fn open_set_val_schema(
    self: *SchemaInfer,
    top: *ValSchemaTask,
    w: *ValWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const e = self.pool.get(top.val);
    switch (e.tag) {
        .inf_nat, .inf_int, .interval => return w.emit(try self.schemas.add_prim(self.gpa, .int)),
        .subset => {
            var dom: std.ArrayList(ValueId) = .empty;
            defer dom.deinit(self.gpa);
            if (!try collect_small_set(self.gpa, self.pool, e.a, max_fcn_dom, &dom)) {
                return .fail;
            }
            return w.emit(try self.schemas.add_fin_set(self.gpa, dom.items));
        },
        .set_enum => return self.push_val_kids(top, e.n, 0, false, w),
        .rec_set, .cross => {
            const off: u32 = if (e.tag == .rec_set) e.n else 0;
            return self.push_val_kids(top, e.n, off, true, w);
        },
        .fcn_set => {
            if (w.sp + 1 > w.stack.len) return .fail;
            const dstart: u32 = @intCast(w.dom_buf.items.len);
            if (!try collect_small_set(self.gpa, self.pool, e.a, max_fcn_dom, &w.dom_buf)) {
                w.dom_buf.items.len = dstart;
                return .fail;
            }
            const dlen: u32 = @intCast(w.dom_buf.items.len - dstart);
            if (dlen == 0) {
                w.dom_buf.items.len = dstart;
                return .fail;
            }
            w.open_stage(top);
            top.dom_start = dstart;
            top.dom_len = dlen;
            w.push(.{ .is_set = true, .val = e.b });
            return .pushed;
        },
        .cup => return self.open_set_val_cup(e.a, e.b, top, w),
        .cap, .diff => {
            top.val = e.a;
            return .pushed;
        },
        else => return .fail,
    }
}

pub fn close_val_schema(
    self: *SchemaInfer,
    top: ValSchemaTask,
    kids: []const u32,
    dom_buf: *const std.ArrayList(ValueId),
) SymError!?u32 {
    assert(top.stage == 1);
    assert(top.val != none_val);
    const e = self.pool.get(top.val);
    switch (e.tag) {
        .tuple, .cross => return try self.schemas.add_tuple(self.gpa, kids),
        .record, .rec_set => {
            if (kids.len != e.n or e.n > max_fcn_dom) return null;
            var flds: [max_fcn_dom]SchemaField = undefined;
            for (0..e.n) |i| {
                flds[i] = .{ .name = self.pool.kid(top.val, @intCast(i)), .schema = kids[i] };
            }
            return try self.schemas.add_record(self.gpa, flds[0..e.n]);
        },
        .fcn => {
            if (kids.len != top.dom_len or kids.len == 0) return null;
            for (kids[1..]) |ks| {
                if (!try self.schemas.eql(self.pool, kids[0], ks)) return null;
            }
            const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
            return try self.schemas.add_fcn_canon(self.gpa, self.pool, dom, kids[0]);
        },
        .fcn_set => {
            if (kids.len != 1) return null;
            const dom = dom_buf.items[top.dom_start..][0..top.dom_len];
            return try self.schemas.add_fcn_canon(self.gpa, self.pool, dom, kids[0]);
        },
        .set_enum, .cup => {
            if (kids.len == 0) return null;
            var acc = kids[0];
            for (kids[1..]) |ks| {
                acc = (try self.schemas.merge_schemas(self.gpa, self.pool, acc, ks)) orelse
                    return null;
            }
            return acc;
        },
        else => return null,
    }
}
