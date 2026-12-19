//! Snowcat checker core: scopes, definition signatures and the explicit frame loop
//! (`Checker`). Operator rules live in `typecheck_ops.zig`, binders in
//! `typecheck_binders.zig`.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const SrcLoc = ast.SrcLoc;
const RangeSlice = ast.RangeSlice;

const typecheck = @import("typecheck.zig");
const typecheck_annot = @import("typecheck_annot.zig");
const typecheck_binders = @import("typecheck_binders.zig");
const typecheck_lexer = @import("typecheck_lexer.zig");
const typecheck_ops = @import("typecheck_ops.zig");
const typecheck_parser = @import("typecheck_parser.zig");
const typecheck_store = @import("typecheck_store.zig");
const typecheck_unify = @import("typecheck_unify.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;
const invalid_str = typecheck_store.invalid_str;
const steps_max = typecheck_store.steps_max;
const Diagnostic = typecheck.Diagnostic;
const TypeStore = typecheck_store.TypeStore;
const RawAnnotation = typecheck_annot.RawAnnotation;
const AliasEntry = typecheck_parser.AliasEntry;
const parse_type_expr = typecheck_lexer.parse_type_expr;
const unify_types = typecheck_unify.unify_types;
const report_arity = typecheck_unify.report_arity;
const add_diag = typecheck_unify.add_diag;
const loc_line = typecheck_unify.loc_line;
const loc_col = typecheck_unify.loc_col;
const lookup_builtin_scheme = typecheck_unify.lookup_builtin_scheme;

// ============================================================ Iterative Expression Checker

pub const ScopeBinding = struct {
    name: StrId,
    ty: TypeId,
    is_scheme: bool = false,
};

const CheckFrameKind = enum(u8) {
    expr,
    def_check,
    except_update,
};

const CheckFrame = struct {
    kind: CheckFrameKind = .expr,
    node: NodeId = 0,
    def_id: DefId = 0,
    phase: u8 = 0,
    scope_mark: u32 = 0,
    val_mark: u32 = 0,
    aux_type: TypeId = none_type,
    idx: u32 = 0,
    at_type: TypeId = none_type,
};

pub const Checker = struct {
    gpa: Allocator,
    strings: *intern.StringPool,
    store: *const AstStore,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    annots: []const RawAnnotation,
    diags: *std.ArrayList(Diagnostic),
    globals: std.AutoHashMapUnmanaged(StrId, ScopeBinding) = .empty,
    scope: std.ArrayList(ScopeBinding) = .empty,
    frames: std.ArrayList(CheckFrame) = .empty,
    vals: std.ArrayList(TypeId) = .empty,
    cur_at: TypeId = none_type,

    pub const check_op_kind = typecheck_ops.check_op_kind;
    pub const check_set_seq_op = typecheck_ops.check_set_seq_op;
    pub const check_fcn_seq_op = typecheck_ops.check_fcn_seq_op;
    pub const check_domain_op = typecheck_ops.check_domain_op;
    pub const step_apply = typecheck_ops.step_apply;
    pub const check_variant_builtin = typecheck_ops.check_variant_builtin;
    pub const check_variant_extract = typecheck_ops.check_variant_extract;
    pub const mk_open_variant = typecheck_ops.mk_open_variant;
    pub const apply_callee_type = typecheck_ops.apply_callee_type;
    pub const step_apply_expr = typecheck_ops.step_apply_expr;
    pub const step_fcn_apply = typecheck_ops.step_fcn_apply;
    pub const index_type = typecheck_ops.index_type;
    pub const lookup_record_field = typecheck_ops.lookup_record_field;
    pub const step_field_access = typecheck_ops.step_field_access;
    pub const step_if = typecheck_binders.step_if;
    pub const step_case = typecheck_binders.step_case;
    pub const step_record = typecheck_binders.step_record;
    pub const step_single_bound = typecheck_binders.step_single_bound;
    pub const finish_bound_phase1 = typecheck_binders.finish_bound_phase1;
    pub const finish_bound_phase2 = typecheck_binders.finish_bound_phase2;
    pub const begin_bound_frame = typecheck_binders.begin_bound_frame;
    pub const step_bound_form = typecheck_binders.step_bound_form;
    pub const step_fcn_def = typecheck_binders.step_fcn_def;
    pub const bind_one_bound = typecheck_binders.bind_one_bound;
    pub const step_lambda = typecheck_binders.step_lambda;
    pub const step_let = typecheck_binders.step_let;
    pub const step_except = typecheck_binders.step_except;
    pub const step_except_update = typecheck_binders.step_except_update;
    pub const walk_except_elem = typecheck_binders.walk_except_elem;
    pub const step_temporal_quant = typecheck_binders.step_temporal_quant;

    pub fn deinit(self: *Checker) void {
        assert(self.frames.items.len <= steps_max);
        assert(self.scope.items.len <= steps_max);
        mem_util.deinit_fields(self, self.gpa);
    }

    pub fn lookup_var(self: *Checker, name: StrId) !?TypeId {
        assert(name != invalid_str);
        assert(self.scope.items.len <= steps_max);
        var i: usize = self.scope.items.len;
        while (i > 0) {
            i -= 1;
            const b = self.scope.items[i];
            if (b.name == name) {
                return if (b.is_scheme) try self.ts.instantiate(self.gpa, b.ty) else b.ty;
            }
        }
        if (self.globals.get(name)) |g| {
            return if (g.is_scheme) try self.ts.instantiate(self.gpa, g.ty) else g.ty;
        }
        return lookup_builtin_scheme(self.gpa, self.strings, self.ts, self.strings.get(name));
    }

    fn find_annot_for(self: *const Checker, name: []const u8, line: u32) ?*const RawAnnotation {
        assert(name.len > 0);
        assert(self.annots.len <= 1 << 16);
        var best: ?*const RawAnnotation = null;
        for (self.annots) |*a| {
            if (a.kind != .type_annot) continue;
            if (!std.mem.eql(u8, a.target_name, name)) continue;
            if (line > 0 and a.target_line == line) return a;
            if (best == null) best = a;
        }
        return best;
    }

    pub fn declare_module(self: *Checker, mod_id: ModuleId) !void {
        const mod = self.store.modules.items[mod_id];
        assert(mod_id < self.store.modules.items.len);
        for (AstStore.get_slice(StrId, &self.store.str_ids, mod.variables)) |vid| {
            const vname = self.strings.get(vid);
            const ty = try self.annotated_or_fresh(vname, 0);
            try self.globals.put(self.gpa, vid, .{ .name = vid, .ty = ty });
        }
        for (AstStore.get_slice(ast.Param, &self.store.params, mod.constants)) |c| {
            const cname = self.strings.get(c.name);
            const ty = try self.annotated_or_fresh(cname, 0);
            try self.globals.put(self.gpa, c.name, .{
                .name = c.name,
                .ty = ty,
                .is_scheme = true,
            });
        }
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |did| {
            const def = self.store.defs.items[did];
            if (def.inst_id != ast.invalid_id) continue;
            const ty = try self.def_signature(def);
            try self.globals.put(self.gpa, def.name, .{
                .name = def.name,
                .ty = ty,
                .is_scheme = true,
            });
        }
        assert(self.globals.count() <= 1 << 16);
    }

    fn annotated_or_fresh(self: *Checker, name: []const u8, line: u32) !TypeId {
        assert(name.len > 0);
        assert(self.ts.nodes.items.len < none_type);
        if (self.find_annot_for(name, line)) |a| {
            return parse_type_expr(
                self.gpa,
                self.strings,
                self.ts,
                self.aliases,
                self.diags,
                a.type_text,
                a.line,
                a.col,
            );
        }
        return self.ts.fresh_meta(self.gpa);
    }

    pub fn def_signature(self: *Checker, def: ast.DefNode) !TypeId {
        const dname = self.strings.get(def.name);
        const params = AstStore.get_slice(ast.Param, &self.store.params, def.params);
        assert(dname.len > 0);
        assert(params.len <= 128);
        if (self.find_annot_for(dname, def.loc.line_start)) |a| {
            const ty = try parse_type_expr(
                self.gpa,
                self.strings,
                self.ts,
                self.aliases,
                self.diags,
                a.type_text,
                a.line,
                a.col,
            );
            const resolved = self.ts.find(ty);
            if (params.len > 0) {
                switch (self.ts.nodes.items[resolved]) {
                    .oper => |o| {
                        const ap = self.ts.get_ids(o.params);
                        if (ap.len != params.len) {
                            try report_arity(
                                self.gpa,
                                self.diags,
                                def.loc,
                                dname,
                                ap.len,
                                params.len,
                            );
                        }
                    },
                    .any => {},
                    else => {
                        try add_diag(
                            self.gpa,
                            self.diags,
                            .arity_mismatch,
                            loc_line(def.loc),
                            loc_col(def.loc),
                            "Operator '{s}' ({d} params) needs an operator type annotation.",
                            .{ dname, params.len },
                        );
                    },
                }
            }
            return ty;
        }
        if (params.len == 0) return self.ts.fresh_meta(self.gpa);
        const ptypes = try self.gpa.alloc(TypeId, params.len);
        defer self.gpa.free(ptypes);
        for (ptypes) |*pt| pt.* = try self.ts.fresh_meta(self.gpa);
        const ret = try self.ts.fresh_meta(self.gpa);
        return self.ts.add(self.gpa, .{ .oper = .{
            .params = try self.ts.add_ids(self.gpa, ptypes),
            .ret = ret,
        } });
    }

    pub fn check_module_defs(self: *Checker, mod_id: ModuleId) !u32 {
        const mod = self.store.modules.items[mod_id];
        assert(mod_id < self.store.modules.items.len);
        var checked: u32 = 0;
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |did| {
            const def = self.store.defs.items[did];
            if (def.inst_id != ast.invalid_id or def.body == ast.invalid_id) continue;
            const sig = if (self.globals.get(def.name)) |g|
                g.ty
            else
                try self.ts.fresh_meta(self.gpa);
            try self.run_def_check(did, sig);
            checked += 1;
        }
        for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |as| {
            if (as.body == ast.invalid_id) continue;
            const ty = try self.eval_expr_type(as.body);
            const bool_t = try self.ts.add(self.gpa, .bool_t);
            try self.unify(ty, bool_t, as.loc, "ASSUME");
        }
        assert(self.frames.items.len == 0);
        return checked;
    }

    fn run_def_check(self: *Checker, did: DefId, sig_ty: TypeId) !void {
        assert(did < self.store.defs.items.len);
        assert(self.frames.items.len == 0);
        self.vals.clearRetainingCapacity();
        self.scope.clearRetainingCapacity();
        try self.frames.append(self.gpa, .{
            .kind = .def_check,
            .def_id = did,
            .aux_type = sig_ty,
        });
        try self.drive_frames();
        self.vals.clearRetainingCapacity();
        self.scope.clearRetainingCapacity();
    }

    fn eval_expr_type(self: *Checker, root: NodeId) !TypeId {
        assert(root < self.store.nodes.items.len);
        assert(self.frames.items.len == 0);
        self.vals.clearRetainingCapacity();
        try self.frames.append(self.gpa, .{ .kind = .expr, .node = root });
        try self.drive_frames();
        assert(self.vals.items.len == 1);
        return self.vals.pop().?;
    }

    fn drive_frames(self: *Checker) !void {
        assert(self.frames.items.len > 0);
        var steps: u32 = 0;
        while (self.frames.items.len > 0) : (steps += 1) {
            if (steps >= steps_max) break;
            const idx = self.frames.items.len - 1;
            switch (self.frames.items[idx].kind) {
                .def_check => try self.step_def_check(idx),
                .except_update => try self.step_except_update(idx),
                .expr => try self.step_expr(idx),
            }
        }
        assert(steps <= steps_max);
    }

    fn step_def_check(self: *Checker, idx: usize) !void {
        assert(idx < self.frames.items.len);
        const f = &self.frames.items[idx];
        const def = self.store.defs.items[f.def_id];
        assert(f.kind == .def_check);
        if (f.phase == 0) {
            f.scope_mark = @intCast(self.scope.items.len);
            const params = AstStore.get_slice(ast.Param, &self.store.params, def.params);
            const sig = self.ts.find(try self.ts.instantiate(self.gpa, f.aux_type));
            var ret_ty: TypeId = sig;
            if (self.ts.nodes.items[sig] == .oper) {
                const op_t = self.ts.nodes.items[sig].oper;
                const pt = self.ts.get_ids(op_t.params);
                ret_ty = op_t.ret;
                for (params, 0..) |prm, k| {
                    const p_ty = if (k < pt.len) pt[k] else try self.ts.fresh_meta(self.gpa);
                    try self.scope.append(self.gpa, .{ .name = prm.name, .ty = p_ty });
                }
            } else {
                for (params) |prm| {
                    const p_ty = try self.ts.fresh_meta(self.gpa);
                    try self.scope.append(self.gpa, .{ .name = prm.name, .ty = p_ty });
                }
            }
            f.aux_type = ret_ty;
            f.phase = 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = def.body });
            return;
        }
        const body_ty = self.vals.pop().?;
        const expected = f.aux_type;
        const smark = f.scope_mark;
        self.scope.shrinkRetainingCapacity(smark);
        _ = self.frames.pop();
        try unify_types(
            self.gpa,
            self.ts,
            self.strings,
            self.diags,
            body_ty,
            expected,
            def.loc,
            self.strings.get(def.name),
        );
    }

    fn step_expr(self: *Checker, idx: usize) !void {
        assert(idx < self.frames.items.len);
        const f = self.frames.items[idx];
        assert(f.node < self.store.nodes.items.len);
        const expr = self.store.nodes.items[f.node];
        switch (expr) {
            .bool_lit, .int_lit, .str_lit, .ident, .at_val => try self.step_leaf(expr),
            .op => |o| try self.step_op(idx, o.kind, o.args),
            .apply => |a| try self.step_apply(idx, a.op_name, a.args),
            .apply_expr => |ae| try self.step_apply_expr(idx, ae.callee, ae.args),
            .fcn_apply => |fa| try self.step_fcn_apply(idx, fa.fcn, fa.args),
            .field_access => |fa| try self.step_field_access(idx, fa.rec, fa.field),
            .if_expr => |ie| try self.step_if(idx, ie.cond, ie.then_br, ie.else_br),
            .case_expr => |ce| try self.step_case(idx, ce.arms, ce.other),
            .record => |r| try self.step_record(idx, r, false),
            .record_set => |r| try self.step_record(idx, r, true),
            .quant => |q| try self.step_bound_form(idx, q.bounds, q.body, .quant),
            .choose => |ch| try self.step_single_bound(idx, ch.bound, ch.body, .choose),
            .set_filter => |sf| try self.step_single_bound(idx, sf.bound, sf.pred, .set_filter),
            .set_map => |sm| try self.step_bound_form(idx, sm.bounds, sm.elem, .set_map),
            .fcn_def => |fd| try self.step_fcn_def(idx, fd.bounds, fd.body, fd.rec_name),
            .lambda => |lm| try self.step_lambda(idx, lm.params, lm.body),
            .let_in => |li| try self.step_let(idx, li.defs, li.body),
            .except => |ex| try self.step_except(idx, ex.base, ex.updates),
            .temporal_quant => |tq| try self.step_temporal_quant(idx, tq.names, tq.body),
            .label => |lb| {
                self.frames.items[idx].node = lb.body;
            },
            .subexpr => {
                _ = self.frames.pop();
                try self.vals.append(self.gpa, try self.ts.fresh_meta(self.gpa));
            },
        }
    }

    fn step_leaf(self: *Checker, expr: ast.Expr) !void {
        assert(self.frames.items.len > 0);
        _ = self.frames.pop();
        const ty: TypeId = switch (expr) {
            .bool_lit => try self.ts.add(self.gpa, .bool_t),
            .int_lit => try self.ts.add(self.gpa, .int),
            .str_lit => try self.ts.add(self.gpa, .str),
            .at_val => if (self.cur_at != none_type)
                self.cur_at
            else
                try self.ts.fresh_meta(self.gpa),
            .ident => |id| blk: {
                if (try self.lookup_var(id.name)) |t| {
                    const rt = self.ts.find(t);
                    // Nullary operator `() => T` used as identifier yields `T`.
                    if (self.ts.nodes.items[rt] == .oper) {
                        const o = self.ts.nodes.items[rt].oper;
                        if (o.params.len == 0) break :blk o.ret;
                    }
                    break :blk t;
                }
                break :blk try self.ts.fresh_meta(self.gpa);
            },
            else => unreachable,
        };
        assert(ty < self.ts.nodes.items.len);
        try self.vals.append(self.gpa, ty);
    }

    const FrameSpan = struct { loc: SrcLoc, base: u32 };

    pub fn begin_list_frame(
        self: *Checker,
        idx: usize,
        kids: []const NodeId,
        head: ?NodeId,
    ) !void {
        assert(idx < self.frames.items.len);
        assert(self.frames.items[idx].phase == 0);
        self.frames.items[idx].phase = 1;
        self.frames.items[idx].val_mark = @intCast(self.vals.items.len);
        try self.push_children_rev(kids);
        if (head) |h| try self.frames.append(self.gpa, .{ .kind = .expr, .node = h });
    }

    pub fn frame_span(self: *const Checker, idx: usize, expected_len: usize) FrameSpan {
        assert(idx < self.frames.items.len);
        const base = self.frames.items[idx].val_mark;
        assert(self.vals.items.len == base + expected_len);
        return .{ .loc = self.store.locs.items[self.frames.items[idx].node], .base = base };
    }

    pub fn pop_val_frame(self: *Checker, base: u32) void {
        assert(base <= self.vals.items.len);
        assert(self.frames.items.len > 0);
        self.vals.shrinkRetainingCapacity(base);
        _ = self.frames.pop();
    }

    fn step_op(self: *Checker, idx: usize, kind: ast.OpKind, args_r: RangeSlice) !void {
        assert(idx < self.frames.items.len);
        const kids = AstStore.get_slice(NodeId, &self.store.node_ids, args_r);
        if (self.frames.items[idx].phase == 0) return self.begin_list_frame(idx, kids, null);
        const sp = self.frame_span(idx, kids.len);
        const arg_tys = try self.gpa.dupe(TypeId, self.vals.items[sp.base..]);
        defer self.gpa.free(arg_tys);
        self.pop_val_frame(sp.base);
        const res = try self.check_op_kind(kind, arg_tys, sp.loc);
        try self.vals.append(self.gpa, res);
    }

    pub const BoundKind = enum(u8) { quant, set_map, choose, set_filter };

    pub const BoundDone = struct { loc: SrcLoc, body_ty: TypeId, aux_type: TypeId };

    fn push_children_rev(self: *Checker, kids: []const NodeId) !void {
        assert(kids.len <= 1 << 16);
        var i: usize = kids.len;
        while (i > 0) {
            i -= 1;
            try self.frames.append(self.gpa, .{ .kind = .expr, .node = kids[i] });
        }
        assert(self.frames.items.len <= steps_max);
    }

    pub fn unify(self: *Checker, a: TypeId, b: TypeId, loc: SrcLoc, ctx: []const u8) !void {
        assert(a < self.ts.nodes.items.len);
        assert(b < self.ts.nodes.items.len);
        assert(ctx.len > 0);
        return unify_types(self.gpa, self.ts, self.strings, self.diags, a, b, loc, ctx);
    }
};
