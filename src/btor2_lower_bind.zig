//! `ExprLowerer` quantifiers, CHOOSE, set filter/map, operator calls and sequences.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");

const Binder = btor2_types.Binder;
const BtorError = btor2_types.BtorError;
const BtorOp = btor2_types.BtorOp;
const Bv256 = btor2_types.Bv256;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const LowerFrame = btor2_types.LowerFrame;
const NodeId = ast.NodeId;
const StrId = intern.StrId;
const SymVal = btor2_types.SymVal;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const max_bv_bits = btor2_types.max_bv_bits;
const max_call_depth = btor2_limits.max_call_depth;

/// Concrete elements of a bound set outside the frame machine (model compiler only):
/// lowered symbolically when that yields a constant set, else evaluated concretely.
pub fn eval_bound_set(
    self: *ExprLowerer,
    set_node: NodeId,
    cur_env: u32,
) BtorError![]const ValueId {
    assert(set_node != invalid);
    assert(cur_env < self.env.cells.items.len);
    const sv = self.lower(set_node, cur_env) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    if (sv) |s| {
        if (try self.const_set_elems(s)) |out| return out;
    }
    return self.bound_fallback(set_node, cur_env);
}

/// The promoted elements of `sv` when it is a constant set, else null.
pub fn const_set_elems(self: *ExprLowerer, sv: SymVal) BtorError!?[]const ValueId {
    assert(self.env.pool.consistent());
    assert(self.max_quant >= 1);
    if (sv != .const_val or !self.env.pool.is_set(sv.const_val)) return null;
    const en = self.env.pool.elems(sv.const_val) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.EvalFailed,
    };
    const cnt = self.env.pool.elem_count(en);
    if (cnt > self.max_quant) return error.Unsupported;
    const out = try self.arena.alloc(ValueId, cnt);
    for (0..cnt) |k| {
        out[k] = self.env.pool.promote(self.env.pool.elem_at(en, @intCast(k))) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return error.EvalFailed,
            };
    }
    return out;
}

pub fn bound_fallback(
    self: *ExprLowerer,
    set_node: NodeId,
    cur_env: u32,
) BtorError![]const ValueId {
    assert(set_node != invalid);
    assert(cur_env < self.env.cells.items.len);
    var elems: std.ArrayList(ValueId) = .empty;
    defer elems.deinit(self.env.gpa);
    self.env.eval_set_elements(set_node, cur_env, &elems) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.env.reset_scratch();
            return error.Unsupported;
        },
    };
    if (elems.items.len > self.max_quant) return error.Unsupported;
    return self.arena.dupe(ValueId, elems.items);
}

pub fn expand_quant_tuples(
    self: *ExprLowerer,
    bounds: ast.RangeSlice,
    cur_env: u32,
    out_names: *std.ArrayList(StrId),
) BtorError![]const ValueId {
    assert(bounds.len > 0);
    assert(cur_env < self.env.cells.items.len);
    var flat_sets: std.ArrayList([]const ValueId) = .empty;
    var b_i: u32 = 0;
    while (b_i < bounds.len) : (b_i += 1) {
        const bnd = self.env.bound_at(bounds.start + b_i);
        const names = self.env.str_ids(bnd.names);
        const set_vals = try self.eval_bound_set(bnd.set_node, cur_env);
        if (bnd.is_tuple) return error.Unsupported;
        for (names) |nm| {
            try out_names.append(self.arena, nm);
            try flat_sets.append(self.arena, set_vals);
        }
    }
    return self.quant_rows(flat_sets.items);
}

/// Row-major cartesian product of `sets` (last column fastest), capped at `max_quant` rows.
pub fn quant_rows(self: *ExprLowerer, sets: []const []const ValueId) BtorError![]const ValueId {
    assert(sets.len > 0);
    assert(self.max_quant >= 1);
    var total: usize = 1;
    for (sets) |fs| {
        total = std.math.mul(usize, total, fs.len) catch return error.Unsupported;
        if (total > self.max_quant) return error.Unsupported;
    }
    const arity = sets.len;
    const rows = try self.arena.alloc(ValueId, total * arity);
    for (0..total) |row_idx| {
        var rem = row_idx;
        var col = arity;
        while (col > 0) {
            col -= 1;
            const fs = sets[col];
            rows[row_idx * arity + col] = fs[rem % fs.len];
            rem /= fs.len;
        }
    }
    return rows;
}

/// Opens a `bound_set` frame for `set_node` with its `CatchMark`, then lowers the set
/// expression above it; `step_bound_set` or `recover_bound` resumes the binder.
pub fn push_bound(self: *ExprLowerer, proto: LowerFrame, set_node: NodeId) BtorError!void {
    assert(proto.kind == .bound_set);
    assert(set_node != invalid);
    var fr = proto;
    fr.extra_a = set_node;
    const frame_idx: u32 = @intCast(self.frames.items.len);
    try self.frames.append(self.arena, fr);
    errdefer _ = self.frames.pop();
    try self.catch_marks.append(self.arena, .{
        .frame = frame_idx,
        .vstack = @intCast(self.vstack.items.len),
        .locals = @intCast(self.locals.items.len),
        .at_stack = @intCast(self.at_stack.items.len),
        .call_depth = self.call_depth,
        .prime_active = self.prime_active,
    });
    errdefer _ = self.catch_marks.pop();
    try self.push_expr(.expr, set_node, fr.env);
}

pub fn step_bound_set(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    const mark = self.catch_marks.pop().?;
    assert(mark.frame == self.frames.items.len);
    assert(self.vstack.items.len == mark.vstack + 1);
    const sv = self.vstack.pop().?;
    const elems = (try self.const_set_elems(sv)) orelse
        try self.bound_fallback(fr.extra_a, fr.env);
    try self.finish_bound(fr, elems);
}

pub fn finish_bound(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    assert(fr.kind == .bound_set);
    assert(elems.len <= self.max_quant);
    const binder: Binder = @fromBackingInt(@intCast(fr.extra_b));
    switch (binder) {
        .quant => try self.quant_bound_done(fr, elems),
        .fcn_def => try self.fcn_def_body(fr, elems),
        .choose => try self.choose_body(fr, elems),
        .set_filter => try self.set_filter_body(fr, elems),
        .set_map => try self.set_map_body(fr, elems),
    }
}

pub fn start_quant(self: *ExprLowerer, nid: NodeId, q: anytype, cur_env: u32) BtorError!void {
    assert(q.bounds.len > 0);
    assert(nid != invalid);
    try self.push_bound(.{
        .kind = .bound_set,
        .node = nid,
        .env = cur_env,
        .extra_b = @backingInt(Binder.quant),
    }, self.env.bound_at(q.bounds.start).set_node);
}

/// Records bound `fr.idx`'s set once per bound name, then opens the next bound or, after
/// the last one, expands the rows and starts the body loop.
pub fn quant_bound_done(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const q = self.env.node(fr.node).quant;
    assert(fr.idx < q.bounds.len);
    const bnd = self.env.bound_at(q.bounds.start + fr.idx);
    if (bnd.is_tuple) return error.Unsupported;
    const names = self.env.str_ids(bnd.names);
    const sets = try self.arena.alloc([]const ValueId, fr.sets.len + names.len);
    @memcpy(sets[0..fr.sets.len], fr.sets);
    @memset(sets[fr.sets.len..], elems);
    if (fr.idx + 1 < q.bounds.len) {
        var next = fr;
        next.idx = fr.idx + 1;
        next.sets = sets;
        return self.push_bound(next, self.env.bound_at(q.bounds.start + next.idx).set_node);
    }
    var all_names: std.ArrayList(StrId) = .empty;
    var b_i: u32 = 0;
    while (b_i < q.bounds.len) : (b_i += 1) {
        const nms = self.env.str_ids(self.env.bound_at(q.bounds.start + b_i).names);
        try all_names.appendSlice(self.arena, nms);
    }
    assert(all_names.items.len == sets.len);
    try self.quant_begin(fr, q, all_names.items, try self.quant_rows(sets));
}

pub fn quant_begin(
    self: *ExprLowerer,
    fr: LowerFrame,
    q: anytype,
    names: []const StrId,
    rows: []const ValueId,
) BtorError!void {
    const arity: u32 = @intCast(names.len);
    assert(arity > 0);
    assert(rows.len % arity == 0);
    const count: u32 = @intCast(rows.len / arity);
    const init_nid = if (q.is_forall) self.b.one1 else self.b.zero1;
    if (count == 0) {
        try self.vstack.append(self.arena, .{ .bv_bool = init_nid });
        return;
    }
    const lmark: u32 = @intCast(self.locals.items.len);
    try self.frames.append(self.arena, .{
        .kind = .quant_step,
        .node = fr.node,
        .env = fr.env,
        .idx = 0,
        .total = count,
        .extra_a = lmark,
        .extra_b = arity,
        .flag = q.is_forall,
        .vals_ptr = rows,
        .sym_acc = .{ .bv_bool = init_nid },
    });
    try self.bind_quant_row(names, rows[0..arity], fr.env);
    try self.push_expr(.expr, q.body, fr.env);
}

pub fn bind_quant_row(
    self: *ExprLowerer,
    names: []const StrId,
    row: []const ValueId,
    cur_env: u32,
) BtorError!void {
    assert(names.len == row.len);
    assert(names.len > 0);
    for (names, row) |nm, v| {
        try self.locals.append(self.arena, .{
            .name = nm,
            .val = try self.sym_from_const(v),
            .env = cur_env,
        });
    }
}

pub fn quant_names(
    self: *ExprLowerer,
    bounds: ast.RangeSlice,
    out: *[16]StrId,
) BtorError![]const StrId {
    assert(bounds.len > 0);
    var len: usize = 0;
    var b_i: u32 = 0;
    while (b_i < bounds.len) : (b_i += 1) {
        const bnd = self.env.bound_at(bounds.start + b_i);
        for (self.env.str_ids(bnd.names)) |nm| {
            if (len >= out.len) return error.Unsupported;
            out[len] = nm;
            len += 1;
        }
    }
    assert(len > 0);
    return out[0..len];
}

pub fn step_quant(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.sym_acc != null);
    const body_b = try self.as_bool(self.vstack.pop().?);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const op: BtorOp = if (fr.flag) .and_op else .or_op;
    const acc = try self.b.bin_same(op, fr.sym_acc.?.bv_bool, body_b);
    const next_idx = fr.idx + 1;
    if (next_idx >= fr.total or (fr.flag and acc == self.b.zero1) or
        (!fr.flag and acc == self.b.one1))
    {
        try self.vstack.append(self.arena, .{ .bv_bool = acc });
        return;
    }
    const q = self.env.node(fr.node).quant;
    var nbuf: [16]StrId = undefined;
    const names = try self.quant_names(q.bounds, &nbuf);
    assert(names.len == fr.extra_b);
    try self.frames.append(self.arena, .{
        .kind = .quant_step,
        .node = fr.node,
        .env = fr.env,
        .idx = next_idx,
        .total = fr.total,
        .extra_a = fr.extra_a,
        .extra_b = fr.extra_b,
        .flag = fr.flag,
        .vals_ptr = fr.vals_ptr,
        .sym_acc = .{ .bv_bool = acc },
    });
    const start = @as(usize, next_idx) * fr.extra_b;
    try self.bind_quant_row(names, fr.vals_ptr[start .. start + fr.extra_b], fr.env);
    try self.push_expr(.expr, q.body, fr.env);
}

pub fn start_choose(self: *ExprLowerer, nid: NodeId, ch: anytype, cur_env: u32) BtorError!void {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    const names = self.env.str_ids(ch.bound.names);
    if (names.len != 1 or ch.bound.is_tuple) return error.Unsupported;
    try self.push_bound(.{
        .kind = .bound_set,
        .node = nid,
        .env = cur_env,
        .extra_b = @backingInt(Binder.choose),
    }, ch.bound.set_node);
}

pub fn choose_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const ch = self.env.node(fr.node).choose;
    assert(ch.body != invalid);
    if (elems.len == 0) return error.Unsupported;
    assert(elems.len <= self.max_quant);
    const last = elems.len - 1;
    const acc = try self.sym_from_const(elems[last]);
    if (last == 0) {
        try self.vstack.append(self.arena, acc);
        return;
    }
    try self.begin_elem_iter(.{
        .kind = .choose_step,
        .node = fr.node,
        .env = fr.env,
        .extra_b = self.env.str_ids(ch.bound.names)[0],
        .vals_ptr = elems,
        .sym_acc = acc,
    }, @intCast(last - 1), ch.body);
}

pub fn step_choose(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.vals_ptr.len);
    assert(fr.sym_acc != null);
    const cond = try self.as_bool(self.vstack.pop().?);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const cand = try self.sym_from_const(fr.vals_ptr[fr.idx]);
    const acc = try self.sym_ite(cond, cand, fr.sym_acc.?);
    if (fr.idx == 0) {
        try self.vstack.append(self.arena, acc);
        return;
    }
    const ch = self.env.node(fr.node).choose;
    try self.step_elem_iter(fr, fr.idx - 1, acc, ch.body);
}

pub fn start_set_filter(self: *ExprLowerer, nid: NodeId, sf: anytype, cur_env: u32) BtorError!void {
    assert(nid != invalid);
    assert(cur_env < self.env.cells.items.len);
    const names = self.env.str_ids(sf.bound.names);
    if (names.len != 1 or sf.bound.is_tuple) return error.Unsupported;
    try self.push_bound(.{
        .kind = .bound_set,
        .node = nid,
        .env = cur_env,
        .extra_b = @backingInt(Binder.set_filter),
    }, sf.bound.set_node);
}

pub fn set_filter_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const sf = self.env.node(fr.node).set_filter;
    assert(sf.pred != invalid);
    assert(fr.env < self.env.cells.items.len);
    if (elems.len > max_bv_bits) return error.Unsupported;
    const w: u32 = @max(@as(u32, 1), @as(u32, @intCast(elems.len)));
    if (elems.len == 0) {
        try self.vstack.append(self.arena, .{
            .bv_set = .{ .nid = try self.b.zero(w), .vals = elems },
        });
        return;
    }
    try self.begin_elem_iter(.{
        .kind = .set_filter_step,
        .node = fr.node,
        .env = fr.env,
        .total = @intCast(elems.len),
        .extra_b = self.env.str_ids(sf.bound.names)[0],
        .vals_ptr = elems,
        .sym_acc = .{ .bv_set = .{ .nid = try self.b.zero(w), .vals = elems } },
    }, 0, sf.pred);
}

pub fn step_set_filter(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.sym_acc != null);
    const keep = try self.as_bool(self.vstack.pop().?);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const w: u32 = @max(@as(u32, 1), fr.total);
    var bv_one: Bv256 = .{};
    bv_one.set_bit(fr.idx);
    const bit_mask = try self.b.const_bv256(w, bv_one);
    const cur_mask = fr.sym_acc.?.bv_set.nid;
    const next_mask = try self.b.ite(
        keep,
        try self.b.bin_same(.or_op, cur_mask, bit_mask),
        cur_mask,
    );
    const next_idx = fr.idx + 1;
    if (next_idx >= fr.total) {
        try self.vstack.append(self.arena, .{
            .bv_set = .{ .nid = next_mask, .vals = fr.vals_ptr },
        });
        return;
    }
    const sf = self.env.node(fr.node).set_filter;
    const acc: SymVal = .{ .bv_set = .{ .nid = next_mask, .vals = fr.vals_ptr } };
    try self.step_elem_iter(fr, next_idx, acc, sf.pred);
}

pub fn start_set_map(self: *ExprLowerer, nid: NodeId, sm: anytype, cur_env: u32) BtorError!void {
    assert(nid != invalid);
    assert(sm.bounds.len > 0);
    if (sm.bounds.len != 1) return self.lower_const_fallback(nid, cur_env);
    const bnd = self.env.bound_at(sm.bounds.start);
    const names = self.env.str_ids(bnd.names);
    if (names.len != 1 or bnd.is_tuple) return self.lower_const_fallback(nid, cur_env);
    try self.push_bound(.{
        .kind = .bound_set,
        .node = nid,
        .env = cur_env,
        .extra_b = @backingInt(Binder.set_map),
    }, bnd.set_node);
}

pub fn set_map_body(self: *ExprLowerer, fr: LowerFrame, elems: []const ValueId) BtorError!void {
    const sm = self.env.node(fr.node).set_map;
    assert(sm.bounds.len == 1);
    assert(sm.elem != invalid);
    if (elems.len == 0 or elems.len > 64) return self.lower_const_fallback(fr.node, fr.env);
    try self.begin_elem_iter(.{
        .kind = .set_map_step,
        .node = fr.node,
        .env = fr.env,
        .total = @intCast(elems.len),
        .extra_b = self.env.str_ids(self.env.bound_at(sm.bounds.start).names)[0],
        .vals_ptr = elems,
    }, 0, sm.elem);
}

pub fn step_set_map(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(fr.idx < fr.total);
    assert(fr.vals_ptr.len == fr.total);
    self.locals.shrinkRetainingCapacity(fr.extra_a);
    const next_idx = fr.idx + 1;
    if (next_idx < fr.total) {
        const sm = self.env.node(fr.node).set_map;
        return self.step_elem_iter(fr, next_idx, null, sm.elem);
    }
    const base = self.vstack.items.len - fr.total;
    const res = try self.eval_set_enum(self.vstack.items[base..], fr.node, fr.env);
    self.vstack.shrinkRetainingCapacity(base);
    try self.vstack.append(self.arena, res);
}

pub fn start_apply(
    self: *ExprLowerer,
    nid: NodeId,
    op_name: StrId,
    alias: StrId,
    args_range: ast.RangeSlice,
    cur_env: u32,
) BtorError!void {
    const args = self.env.node_ids(args_range);
    assert(op_name != invalid);
    assert(args.len <= 32);
    try self.frames.append(self.arena, .{
        .kind = .call_arg,
        .node = nid,
        .env = cur_env,
        .total = @intCast(args.len),
        .extra_a = op_name,
        .extra_b = alias,
    });
    var i = args.len;
    while (i > 0) {
        i -= 1;
        try self.push_expr(.expr, args[i], cur_env);
    }
}

pub fn step_call_arg(self: *ExprLowerer, fr: LowerFrame) BtorError!void {
    assert(self.vstack.items.len >= fr.total);
    assert(fr.extra_a != invalid);
    const base = self.vstack.items.len - fr.total;
    const args = self.vstack.items[base..];
    const op_name: StrId = fr.extra_a;
    const alias: StrId = fr.extra_b;
    if (alias == invalid) {
        if (try self.try_builtin_apply(op_name, args)) |res| {
            self.vstack.shrinkRetainingCapacity(base);
            try self.vstack.append(self.arena, res);
            return;
        }
    }
    const found = self.env.resolve_def_in_env(fr.env, alias, op_name) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => null,
    };
    const rd = found orelse {
        self.vstack.shrinkRetainingCapacity(base);
        return self.lower_const_fallback(fr.node, fr.env);
    };
    const def = self.env.def_of(rd.def);
    const params = self.env.def_params(rd.def);
    if (def.body == invalid or params.len != args.len) return error.Unsupported;
    if (self.call_depth >= max_call_depth) return error.Unsupported;
    self.call_depth += 1;
    const lmark: u32 = @intCast(self.locals.items.len);
    for (params, args) |p, arg_v| {
        try self.locals.append(self.arena, .{ .name = p.name, .val = arg_v, .env = rd.env });
    }
    self.vstack.shrinkRetainingCapacity(base);
    try self.frames.append(self.arena, .{
        .kind = .call_pop,
        .node = fr.node,
        .env = fr.env,
        .extra_a = lmark,
    });
    try self.push_expr(.expr, def.body, rd.env);
}

pub fn try_builtin_apply(
    self: *ExprLowerer,
    op_name: StrId,
    args: []const SymVal,
) BtorError!?SymVal {
    assert(op_name != invalid);
    const txt = self.env.name_text(op_name);
    if (std.mem.eql(u8, txt, "Cardinality") and args.len == 1) {
        return try self.eval_cardinality(args[0]);
    }
    if (std.mem.eql(u8, txt, "Len") and args.len == 1) {
        if (args[0] == .seq) {
            return .{ .bv_int = try self.b.resize_u(args[0].seq.len_nid, self.int_width) };
        }
        if (args[0] == .const_val and self.env.pool.tag(args[0].const_val) == .tuple) {
            const n = self.env.pool.get(args[0].const_val).n;
            return .{ .bv_int = try self.b.const_i64(self.int_width, n) };
        }
    }
    if (std.mem.eql(u8, txt, "Head") and args.len == 1 and args[0] == .seq) {
        if (args[0].seq.vals.len == 0) return error.Unsupported;
        return args[0].seq.vals[0];
    }
    if (std.mem.eql(u8, txt, "Tail") and args.len == 1 and args[0] == .seq) {
        return try self.eval_seq_tail(args[0]);
    }
    if (std.mem.eql(u8, txt, "Append") and args.len == 2 and args[0] == .seq) {
        return try self.eval_seq_append(args[0], args[1]);
    }
    return null;
}

pub fn eval_cardinality(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
    assert(self.int_width >= 16);
    assert(self.b.bv1 == 1);
    if (sv == .bv_set) {
        var sum = try self.b.zero(self.int_width);
        for (0..sv.bv_set.vals.len) |i| {
            const bit = try self.b.slice(sv.bv_set.nid, @intCast(i), @intCast(i));
            const ext = try self.b.resize_u(bit, self.int_width);
            sum = try self.b.bin_same(.add, sum, ext);
        }
        return .{ .bv_int = sum };
    }
    if (sv == .const_val and self.env.pool.is_set(sv.const_val)) {
        const en = self.env.pool.elems(sv.const_val) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
        const n = self.env.pool.elem_count(en);
        return .{ .bv_int = try self.b.const_i64(self.int_width, n) };
    }
    return error.Unsupported;
}

pub fn eval_seq_tail(self: *ExprLowerer, sv: SymVal) BtorError!SymVal {
    assert(sv == .seq);
    assert(self.b.bv1 == 1);
    const cap = sv.seq.vals.len;
    if (cap == 0) return error.Unsupported;
    const lw = self.b.width_of(sv.seq.len_nid);
    const z = try self.b.zero(lw);
    const o = try self.b.one(lw);
    const gt0 = try self.b.cmp_op(.ugt, sv.seq.len_nid, z);
    const dec = try self.b.bin_same(.sub, sv.seq.len_nid, o);
    const new_len = try self.b.ite(gt0, dec, z);
    const out = try self.arena.alloc(SymVal, cap);
    for (0..cap) |i| {
        out[i] = if (i + 1 < cap) sv.seq.vals[i + 1] else sv.seq.vals[cap - 1];
    }
    return .{ .seq = .{ .len_nid = new_len, .vals = out } };
}

pub fn eval_seq_append(self: *ExprLowerer, sv: SymVal, elem: SymVal) BtorError!SymVal {
    assert(sv == .seq);
    assert(self.b.bv1 == 1);
    const cap = sv.seq.vals.len;
    if (cap == 0) return error.Unsupported;
    const lw = self.b.width_of(sv.seq.len_nid);
    const out = try self.arena.alloc(SymVal, cap);
    for (0..cap) |i| {
        const ic = try self.b.const_u64(lw, i);
        const eq = try self.b.cmp_op(.eq, sv.seq.len_nid, ic);
        out[i] = try self.sym_ite(eq, elem, sv.seq.vals[i]);
    }
    const new_len = try self.b.bin_same(.add, sv.seq.len_nid, try self.b.one(lw));
    return .{ .seq = .{ .len_nid = new_len, .vals = out } };
}
