//! Snowcat checker operator rules: builtin operators, application, function
//! indexing, variants and record field access for `Checker`.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const AstStore = ast.AstStore;
const SrcLoc = ast.SrcLoc;
const RangeSlice = ast.RangeSlice;

const typecheck = @import("typecheck.zig");
const typecheck_checker = @import("typecheck_checker.zig");
const typecheck_store = @import("typecheck_store.zig");
const typecheck_unify = @import("typecheck_unify.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;
const invalid_str = typecheck_store.invalid_str;
const TypeNode = typecheck_store.TypeNode;
const find_field = typecheck_unify.find_field;
const report_arity = typecheck_unify.report_arity;
const add_diag = typecheck_unify.add_diag;
const loc_line = typecheck_unify.loc_line;
const loc_col = typecheck_unify.loc_col;
const Checker = typecheck_checker.Checker;

pub fn check_op_kind(self: *Checker, kind: ast.OpKind, args: []const TypeId, loc: SrcLoc) !TypeId {
    assert(args.len <= 1 << 16);
    assert(self.ts.nodes.items.len < none_type);
    const int_t = try self.ts.add(self.gpa, .int);
    const bool_t = try self.ts.add(self.gpa, .bool_t);
    switch (kind) {
        .not_op,
        .and_op,
        .or_op,
        .imp,
        .eqv,
        .conj_list,
        .disj_list,
        .always,
        .eventually,
        .leads_to,
        .enabled,
        .guarantee,
        .cdot,
        => {
            for (args) |a| try self.unify(a, bool_t, loc, @tagName(kind));
            return bool_t;
        },
        .unchanged => return bool_t,
        .box_act, .angle_act => {
            if (args.len >= 1) try self.unify(args[0], bool_t, loc, @tagName(kind));
            return bool_t;
        },
        .wf, .sf => {
            if (args.len >= 2) try self.unify(args[1], bool_t, loc, @tagName(kind));
            return bool_t;
        },
        .eq, .ne => {
            if (args.len == 2) try self.unify(args[0], args[1], loc, "equality");
            return bool_t;
        },
        .lt, .le, .gt, .ge => {
            for (args) |a| try self.unify(a, int_t, loc, "comparison");
            return bool_t;
        },
        .neg, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => {
            for (args) |a| try self.unify(a, int_t, loc, "arithmetic");
            return int_t;
        },
        .div_real => return self.ts.add(self.gpa, .real),
        .dot_dot => {
            for (args) |a| try self.unify(a, int_t, loc, "..");
            return self.ts.add(self.gpa, .{ .set = int_t });
        },
        .prime => return if (args.len == 1) args[0] else self.ts.fresh_meta(self.gpa),
        else => return self.check_set_seq_op(kind, args, loc, bool_t),
    }
}

pub fn check_set_seq_op(
    self: *Checker,
    kind: ast.OpKind,
    args: []const TypeId,
    loc: SrcLoc,
    bool_t: TypeId,
) !TypeId {
    assert(args.len <= 1 << 16);
    assert(bool_t < self.ts.nodes.items.len);
    switch (kind) {
        .in_set, .not_in_set => {
            if (args.len == 2) {
                const st = try self.ts.add(self.gpa, .{ .set = args[0] });
                try self.unify(st, args[1], loc, "set membership");
            }
            return bool_t;
        },
        .subseteq => {
            if (args.len == 2) {
                const elem = try self.ts.fresh_meta(self.gpa);
                const st = try self.ts.add(self.gpa, .{ .set = elem });
                try self.unify(args[0], st, loc, "\\subseteq");
                try self.unify(args[1], st, loc, "\\subseteq");
            }
            return bool_t;
        },
        .cup, .cap, .set_diff => {
            const elem = try self.ts.fresh_meta(self.gpa);
            const st = try self.ts.add(self.gpa, .{ .set = elem });
            for (args) |a| try self.unify(a, st, loc, @tagName(kind));
            return st;
        },
        .powerset => {
            const elem = try self.ts.fresh_meta(self.gpa);
            const st = try self.ts.add(self.gpa, .{ .set = elem });
            if (args.len == 1) try self.unify(args[0], st, loc, "SUBSET");
            return self.ts.add(self.gpa, .{ .set = st });
        },
        .big_union => {
            const elem = try self.ts.fresh_meta(self.gpa);
            const inner = try self.ts.add(self.gpa, .{ .set = elem });
            const outer = try self.ts.add(self.gpa, .{ .set = inner });
            if (args.len == 1) try self.unify(args[0], outer, loc, "UNION");
            return inner;
        },
        .set_enum => {
            const elem = try self.ts.fresh_meta(self.gpa);
            for (args) |a| try self.unify(a, elem, loc, "set literal");
            return self.ts.add(self.gpa, .{ .set = elem });
        },
        else => return self.check_fcn_seq_op(kind, args, loc),
    }
}

pub fn check_fcn_seq_op(
    self: *Checker,
    kind: ast.OpKind,
    args: []const TypeId,
    loc: SrcLoc,
) !TypeId {
    assert(args.len <= 1 << 16);
    assert(self.ts.nodes.items.len < none_type);
    switch (kind) {
        .cross => {
            const elems = try self.gpa.alloc(TypeId, args.len);
            defer self.gpa.free(elems);
            for (args, 0..) |a, k| {
                elems[k] = try self.ts.fresh_meta(self.gpa);
                const st = try self.ts.add(self.gpa, .{ .set = elems[k] });
                try self.unify(a, st, loc, "Cartesian product");
            }
            const tup = try self.ts.add(self.gpa, .{
                .tuple = try self.ts.add_ids(self.gpa, elems),
            });
            return self.ts.add(self.gpa, .{ .set = tup });
        },
        .tuple => {
            if (args.len == 0) {
                return self.ts.add(self.gpa, .{ .seq = try self.ts.fresh_meta(self.gpa) });
            }
            return self.ts.add(self.gpa, .{ .tuple = try self.ts.add_ids(self.gpa, args) });
        },
        .seq_cat => {
            const elem = try self.ts.fresh_meta(self.gpa);
            const sq = try self.ts.add(self.gpa, .{ .seq = elem });
            for (args) |a| try self.unify(a, sq, loc, "\\o");
            return sq;
        },
        .fcn_set => {
            const dom_e = try self.ts.fresh_meta(self.gpa);
            const cod_e = try self.ts.fresh_meta(self.gpa);
            if (args.len == 2) {
                const ds = try self.ts.add(self.gpa, .{ .set = dom_e });
                const cs = try self.ts.add(self.gpa, .{ .set = cod_e });
                try self.unify(args[0], ds, loc, "[S -> T]");
                try self.unify(args[1], cs, loc, "[S -> T]");
            }
            const ft = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom_e, .cod = cod_e } });
            return self.ts.add(self.gpa, .{ .set = ft });
        },
        .fcn_single => {
            const k = if (args.len >= 1) args[0] else try self.ts.fresh_meta(self.gpa);
            const v = if (args.len >= 2) args[1] else try self.ts.fresh_meta(self.gpa);
            return self.ts.add(self.gpa, .{ .fun = .{ .dom = k, .cod = v } });
        },
        .fcn_combine => {
            const dom = try self.ts.fresh_meta(self.gpa);
            const cod = try self.ts.fresh_meta(self.gpa);
            const ft = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom, .cod = cod } });
            for (args) |a| try self.unify(a, ft, loc, "@@");
            return ft;
        },
        .domain => return self.check_domain_op(args, loc),
        else => return self.ts.fresh_meta(self.gpa),
    }
}

pub fn check_domain_op(self: *Checker, args: []const TypeId, loc: SrcLoc) !TypeId {
    assert(args.len <= 16);
    assert(self.ts.nodes.items.len < none_type);
    if (args.len != 1) return self.ts.fresh_meta(self.gpa);
    const ft = self.ts.find(args[0]);
    return switch (self.ts.nodes.items[ft]) {
        .fun => |f| self.ts.add(self.gpa, .{ .set = f.dom }),
        .seq, .tuple => self.ts.add(self.gpa, .{ .set = try self.ts.add(self.gpa, .int) }),
        .record => self.ts.add(self.gpa, .{ .set = try self.ts.add(self.gpa, .str) }),
        .meta_var => blk: {
            const dom = try self.ts.fresh_meta(self.gpa);
            const cod = try self.ts.fresh_meta(self.gpa);
            const fun_t = try self.ts.add(self.gpa, .{ .fun = .{ .dom = dom, .cod = cod } });
            try self.unify(ft, fun_t, loc, "DOMAIN");
            break :blk self.ts.add(self.gpa, .{ .set = dom });
        },
        else => blk: {
            try add_diag(
                self.gpa,
                self.diags,
                .type_mismatch,
                loc_line(loc),
                loc_col(loc),
                "DOMAIN expects a function, sequence, tuple, or record.",
                .{},
            );
            break :blk self.ts.add(self.gpa, .any);
        },
    };
}

pub fn step_apply(self: *Checker, idx: usize, op_name: StrId, args_r: RangeSlice) !void {
    assert(idx < self.frames.items.len);
    const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
    if (self.frames.items[idx].phase == 0) return self.begin_list_frame(idx, kids, null);
    const sp = self.frame_span(idx, kids.len);
    const arg_tys = try self.gpa.dupe(TypeId, self.vals.items[sp.base..]);
    defer self.gpa.free(arg_tys);
    self.pop_val_frame(sp.base);

    const name_txt = self.strings.get(op_name);
    if (try self.check_variant_builtin(name_txt, kids, arg_tys, sp.loc)) |vty| {
        try self.vals.append(self.gpa, vty);
        return;
    }
    const callee = (try self.lookup_var(op_name)) orelse {
        try self.vals.append(self.gpa, try self.ts.fresh_meta(self.gpa));
        return;
    };
    const res = try self.apply_callee_type(callee, arg_tys, sp.loc, name_txt);
    try self.vals.append(self.gpa, res);
}

pub fn check_variant_builtin(
    self: *Checker,
    name: []const u8,
    arg_nodes: []const NodeId,
    arg_tys: []const TypeId,
    loc: SrcLoc,
) !?TypeId {
    assert(name.len > 0);
    assert(arg_nodes.len == arg_tys.len);
    const str_t = try self.ts.add(self.gpa, .str);
    if (std.mem.eql(u8, name, "Variant")) {
        if (arg_tys.len != 2) {
            try report_arity(self.gpa, self.diags, loc, "Variant", 2, arg_tys.len);
            return try self.ts.add(self.gpa, .any);
        }
        try self.unify(arg_tys[0], str_t, loc, "Variant tag");
        const tail = try self.ts.fresh_meta(self.gpa);
        if (self.store.nodes.items[arg_nodes[0]] == .str_lit) {
            const tag_sid = self.store.nodes.items[arg_nodes[0]].str_lit;
            const cs = try self.ts.add_fields(self.gpa, &.{
                .{ .name = tag_sid, .ty = arg_tys[1] },
            });
            const vt: TypeNode = .{ .variant = .{ .cases = cs, .row_tail = tail } };
            return try self.ts.add(self.gpa, vt);
        }
        const empty = try self.ts.add_fields(self.gpa, &.{});
        return try self.ts.add(self.gpa, .{ .variant = .{ .cases = empty, .row_tail = tail } });
    }
    if (std.mem.eql(u8, name, "VariantTag")) {
        if (arg_tys.len != 1) {
            try report_arity(self.gpa, self.diags, loc, "VariantTag", 1, arg_tys.len);
            return str_t;
        }
        const v_t = try self.mk_open_variant(invalid_str, none_type);
        try self.unify(arg_tys[0], v_t, loc, "VariantTag");
        return str_t;
    }
    if (std.mem.eql(u8, name, "VariantGetUnsafe") or
        std.mem.eql(u8, name, "VariantGetOrElse") or
        std.mem.eql(u8, name, "VariantFilter"))
    {
        return try self.check_variant_extract(name, arg_nodes, arg_tys, loc, str_t);
    }
    return null;
}

pub fn check_variant_extract(
    self: *Checker,
    name: []const u8,
    arg_nodes: []const NodeId,
    arg_tys: []const TypeId,
    loc: SrcLoc,
    str_t: TypeId,
) !TypeId {
    assert(arg_nodes.len == arg_tys.len);
    const expected: usize = if (std.mem.eql(u8, name, "VariantGetOrElse")) 3 else 2;
    if (arg_tys.len != expected) {
        try report_arity(self.gpa, self.diags, loc, name, expected, arg_tys.len);
        return self.ts.add(self.gpa, .any);
    }
    try self.unify(arg_tys[0], str_t, loc, name);
    const payload = if (expected == 3) arg_tys[2] else try self.ts.fresh_meta(self.gpa);
    const tag_sid = if (self.store.nodes.items[arg_nodes[0]] == .str_lit)
        self.store.nodes.items[arg_nodes[0]].str_lit
    else
        invalid_str;
    const v_t = try self.mk_open_variant(tag_sid, payload);
    if (std.mem.eql(u8, name, "VariantFilter")) {
        try self.unify(arg_tys[1], try self.ts.add(self.gpa, .{ .set = v_t }), loc, name);
        return self.ts.add(self.gpa, .{ .set = payload });
    }
    try self.unify(arg_tys[1], v_t, loc, name);
    assert(payload < self.ts.nodes.items.len);
    return payload;
}

pub fn mk_open_variant(self: *Checker, tag_sid: StrId, payload: TypeId) !TypeId {
    assert(tag_sid == invalid_str or payload != none_type);
    const tail = try self.ts.fresh_meta(self.gpa);
    const cs = if (tag_sid != invalid_str)
        try self.ts.add_fields(self.gpa, &.{.{ .name = tag_sid, .ty = payload }})
    else
        try self.ts.add_fields(self.gpa, &.{});
    const out = try self.ts.add(self.gpa, .{ .variant = .{ .cases = cs, .row_tail = tail } });
    assert(out < self.ts.nodes.items.len);
    return out;
}

pub fn apply_callee_type(
    self: *Checker,
    callee0: TypeId,
    arg_tys: []const TypeId,
    loc: SrcLoc,
    name: []const u8,
) !TypeId {
    assert(name.len > 0);
    const callee = self.ts.find(callee0);
    assert(callee < self.ts.nodes.items.len);
    switch (self.ts.nodes.items[callee]) {
        .any => return self.ts.add(self.gpa, .any),
        .oper => |o| {
            const ps = self.ts.get_ids(o.params);
            if (ps.len != arg_tys.len) {
                try report_arity(self.gpa, self.diags, loc, name, ps.len, arg_tys.len);
                return o.ret;
            }
            for (ps, arg_tys) |p, a| try self.unify(a, p, loc, name);
            return o.ret;
        },
        .meta_var => {
            const ret = try self.ts.fresh_meta(self.gpa);
            const op_t = try self.ts.add(self.gpa, .{ .oper = .{
                .params = try self.ts.add_ids(self.gpa, arg_tys),
                .ret = ret,
            } });
            try self.unify(callee, op_t, loc, name);
            return ret;
        },
        else => {
            try add_diag(
                self.gpa,
                self.diags,
                .type_mismatch,
                loc_line(loc),
                loc_col(loc),
                "Cannot call non-operator '{s}'.",
                .{name},
            );
            return self.ts.add(self.gpa, .any);
        },
    }
}

pub fn step_apply_expr(self: *Checker, idx: usize, callee: NodeId, args_r: RangeSlice) !void {
    assert(idx < self.frames.items.len);
    const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
    if (self.frames.items[idx].phase == 0) return self.begin_list_frame(idx, kids, callee);
    const sp = self.frame_span(idx, 1 + kids.len);
    const callee_ty = self.vals.items[sp.base];
    const arg_tys = try self.gpa.dupe(TypeId, self.vals.items[sp.base + 1 ..]);
    defer self.gpa.free(arg_tys);
    self.pop_val_frame(sp.base);
    const res = try self.apply_callee_type(callee_ty, arg_tys, sp.loc, "operator call");
    try self.vals.append(self.gpa, res);
}

pub fn step_fcn_apply(self: *Checker, idx: usize, fcn: NodeId, args_r: RangeSlice) !void {
    assert(idx < self.frames.items.len);
    const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
    if (self.frames.items[idx].phase == 0) return self.begin_list_frame(idx, kids, fcn);
    const sp = self.frame_span(idx, 1 + kids.len);
    const fcn_ty = self.ts.find(self.vals.items[sp.base]);
    const key_ty = if (kids.len == 1)
        self.vals.items[sp.base + 1]
    else
        try self.ts.add(self.gpa, .{
            .tuple = try self.ts.add_ids(self.gpa, self.vals.items[sp.base + 1 ..]),
        });
    self.pop_val_frame(sp.base);
    const res = try self.index_type(fcn_ty, key_ty, kids, sp.loc);
    try self.vals.append(self.gpa, res);
}

pub fn index_type(
    self: *Checker,
    fcn_ty: TypeId,
    key_ty: TypeId,
    arg_nodes: []const NodeId,
    loc: SrcLoc,
) !TypeId {
    assert(fcn_ty < self.ts.nodes.items.len);
    assert(key_ty < self.ts.nodes.items.len);
    const int_t = try self.ts.add(self.gpa, .int);
    switch (self.ts.nodes.items[fcn_ty]) {
        .any => return self.ts.add(self.gpa, .any),
        .fun => |f| {
            try self.unify(key_ty, f.dom, loc, "function application");
            return f.cod;
        },
        .seq => |elem| {
            try self.unify(key_ty, int_t, loc, "sequence index");
            return elem;
        },
        .tuple => |r| {
            try self.unify(key_ty, int_t, loc, "tuple index");
            const elems = self.ts.get_ids(r);
            if (arg_nodes.len == 1 and self.store.nodes.items[arg_nodes[0]] == .int_lit) {
                const k = self.store.nodes.items[arg_nodes[0]].int_lit;
                if (k < 1 or k > @as(i64, @intCast(elems.len))) {
                    try add_diag(
                        self.gpa,
                        self.diags,
                        .index_out_of_bounds,
                        loc_line(loc),
                        loc_col(loc),
                        "Tuple index {d} out of bounds (1..{d}).",
                        .{ k, elems.len },
                    );
                    return self.ts.add(self.gpa, .any);
                }
                return elems[@intCast(k - 1)];
            }
            return if (elems.len > 0) elems[0] else self.ts.fresh_meta(self.gpa);
        },
        .record => |rec| {
            try self.unify(key_ty, try self.ts.add(self.gpa, .str), loc, "record index");
            if (arg_nodes.len == 1 and self.store.nodes.items[arg_nodes[0]] == .str_lit) {
                const fsid = self.store.nodes.items[arg_nodes[0]].str_lit;
                return self.lookup_record_field(fcn_ty, rec.fields, rec.row_tail, fsid, loc);
            }
            return self.ts.fresh_meta(self.gpa);
        },
        .meta_var => {
            const cod = try self.ts.fresh_meta(self.gpa);
            const ft = try self.ts.add(self.gpa, .{ .fun = .{ .dom = key_ty, .cod = cod } });
            try self.unify(fcn_ty, ft, loc, "function application");
            return cod;
        },
        else => {
            try add_diag(
                self.gpa,
                self.diags,
                .type_mismatch,
                loc_line(loc),
                loc_col(loc),
                "Cannot index into non-function/sequence/record value.",
                .{},
            );
            return self.ts.add(self.gpa, .any);
        },
    }
}

pub fn lookup_record_field(
    self: *Checker,
    rec_ty: TypeId,
    fields_r: RangeSlice,
    row_tail: TypeId,
    field: StrId,
    loc: SrcLoc,
) !TypeId {
    assert(rec_ty < self.ts.nodes.items.len);
    assert(field != invalid_str);
    if (find_field(self.ts.get_fields(fields_r), field)) |ft| return ft;
    if (row_tail == none_type) {
        try add_diag(
            self.gpa,
            self.diags,
            .missing_field,
            loc_line(loc),
            loc_col(loc),
            "Record has no field '{s}'.",
            .{self.strings.get(field)},
        );
        return self.ts.add(self.gpa, .any);
    }
    const fty = try self.ts.fresh_meta(self.gpa);
    const new_tail = try self.ts.fresh_meta(self.gpa);
    const fs = try self.ts.add_fields(self.gpa, &.{.{ .name = field, .ty = fty }});
    const open_rec = try self.ts.add(self.gpa, .{
        .record = .{ .fields = fs, .row_tail = new_tail },
    });
    try self.unify(rec_ty, open_rec, loc, "field access");
    return fty;
}

pub fn step_field_access(self: *Checker, idx: usize, rec: NodeId, field: StrId) !void {
    assert(idx < self.frames.items.len);
    assert(field != invalid_str);
    if (self.frames.items[idx].phase == 0) {
        self.frames.items[idx].phase = 1;
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = rec });
        return;
    }
    const loc = self.store.locs.items[self.frames.items[idx].node];
    const rec_ty = self.vals.pop().?;
    _ = self.frames.pop();
    const fty = try self.ts.fresh_meta(self.gpa);
    const tail = try self.ts.fresh_meta(self.gpa);
    const fs = try self.ts.add_fields(self.gpa, &.{.{ .name = field, .ty = fty }});
    const open_rec = try self.ts.add(self.gpa, .{
        .record = .{ .fields = fs, .row_tail = tail },
    });
    try self.unify(rec_ty, open_rec, loc, "field access");
    try self.vals.append(self.gpa, fty);
}
