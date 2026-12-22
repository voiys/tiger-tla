//! Direct PlusCal-to-`AstStore` elaborator with mapped PlusCal `SrcLoc` provenance.
//!
//! Builds `ModuleAst`, `VARIABLE`, `CONSTANT`, `define` defs, `vars`, `ProcSet`, `Init`,
//! action defs, owner step defs, `Terminating`, `Next`, `Spec`, and `Termination` directly
//! from `trans.Graph` + `model.Model` without importing `../ast.zig` (generic over `store`
//! and `strings` so `xfile_layers` stays clean). Zero recursion.

const action = @import("action.zig");
const emit = @import("emit.zig");
const expand = @import("expand.zig");
const expr = @import("expr.zig");
const gen = @import("gen.zig");
const lx = @import("lexer.zig");
const model = @import("model.zig");
const parser = @import("parser.zig");
const std = @import("std");
const trans = @import("trans.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const p_ast = @import("ast.zig");

const invalid: u32 = std.math.maxInt(u32);

pub const Options = gen.Options;

/// Host parser hooks for embedded TLA+ expression fragments inside PlusCal.
pub const ParseHooks = struct {
    ctx: *anyopaque,
    parse_expr: *const fn (ctx: *anyopaque, text: []const u8, loc: emit.SrcLoc) anyerror!u32,
    parse_defs: *const fn (ctx: *anyopaque, text: []const u8, loc: emit.SrcLoc) anyerror![]u32,
};

pub const ElabResult = struct {
    module_id: u32,
    src_map: []emit.SrcMapEntry,
    base_line: u32,
    base_col: u32,
    has_default_init: bool,

    pub fn deinit(r: *ElabResult, gpa: Allocator) void {
        assert(r.base_line >= 1);
        assert(r.base_col >= 1);
        if (r.src_map.len > 0) gpa.free(r.src_map);
        r.* = undefined;
    }
};

const base_pos = emit.comment_base_pos;

fn to_ast_loc(Loc: type, l: emit.SrcLoc, mod_name: u32) Loc {
    assert(l.line_start <= l.line_end or l.line_end == 0);
    assert(mod_name == invalid or mod_name < invalid);
    return .{
        .line_start = l.line_start,
        .col_start = l.col_start,
        .line_end = l.line_end,
        .col_end = l.col_end,
        .module_name = mod_name,
    };
}

fn Elab(Strings: type, Store: type) type {
    const Elem = std.meta.Elem(@FieldType(@FieldType(Store, "locs"), "items"));
    const ExprT = std.meta.Elem(@FieldType(@FieldType(Store, "nodes"), "items"));
    const OpKindT = @FieldType(@FieldType(ExprT, "op"), "kind");
    const NodeId = u32;
    const DefId = u32;
    const StrId = u32;
    const ModElem = std.meta.Elem(@FieldType(@FieldType(Store, "modules"), "items"));
    const Range = @FieldType(ModElem, "defs");

    return struct {
        const Self = @This();

        gpa: Allocator,
        arena: Allocator,
        strings: *Strings,
        store: *Store,
        hooks: ParseHooks,
        m: model.Model,
        base: emit.BasePos,
        mod_name_id: StrId,
        vars_ids: std.ArrayList(StrId) = .empty,
        const_ids: std.ArrayList(StrId) = .empty,
        def_ids: std.ArrayList(DefId) = .empty,
        src_map: std.ArrayList(emit.SrcMapEntry) = .empty,
        alg_loc: emit.SrcLoc,

        fn intern_str(self: *Self, text: []const u8) !StrId {
            assert(text.len <= lx.source_max);
            assert(self.base.line >= 1);
            return self.strings.intern(self.gpa, text);
        }

        fn add_node(self: *Self, expr_val: ExprT, loc: emit.SrcLoc) !NodeId {
            assert(self.store.nodes.items.len == self.store.locs.items.len);
            assert(loc.line_start >= 1);
            return self.store.add_node(self.gpa, expr_val, to_ast_loc(Elem, loc, self.mod_name_id));
        }

        fn add_node_ids(self: *Self, ids: []const NodeId) !Range {
            assert(ids.len <= std.math.maxInt(u32));
            return Store.add_slice(NodeId, &self.store.node_ids, self.gpa, ids);
        }
        fn add_str_ids(self: *Self, ids: []const StrId) !Range {
            assert(ids.len <= std.math.maxInt(u32));
            return Store.add_slice(StrId, &self.store.str_ids, self.gpa, ids);
        }
        fn add_ident(self: *Self, name: []const u8, loc: emit.SrcLoc) !NodeId {
            return self.add_node(.{ .ident = .{
                .name = try self.intern_str(name),
                .module_alias = invalid,
            } }, loc);
        }
        fn add_str_lit(self: *Self, text: []const u8, loc: emit.SrcLoc) !NodeId {
            return self.add_node(.{ .str_lit = try self.intern_str(text) }, loc);
        }
        fn add_op(self: *Self, kind: OpKindT, args: []const NodeId, loc: emit.SrcLoc) !NodeId {
            return self.add_node(.{ .op = .{
                .kind = kind,
                .args = try self.add_node_ids(args),
            } }, loc);
        }

        fn add_apply(
            self: *Self,
            name: []const u8,
            args: []const NodeId,
            loc: emit.SrcLoc,
        ) !NodeId {
            assert(name.len > 0);
            const sid = try self.intern_str(name);
            const r = try self.add_node_ids(args);
            return self.add_node(.{
                .apply = .{ .op_name = sid, .module_alias = invalid, .args = r },
            }, loc);
        }

        fn add_def(
            self: *Self,
            name: []const u8,
            params: []const []const u8,
            body: NodeId,
            loc: emit.SrcLoc,
            label_id: usize,
        ) !void {
            assert(name.len > 0);
            assert(body != invalid);
            const sid = try self.intern_str(name);
            const Param = std.meta.Elem(@FieldType(@FieldType(Store, "params"), "items"));
            var prms: std.ArrayList(Param) = .empty;
            defer prms.deinit(self.gpa);
            for (params) |p| {
                const pid = try self.intern_str(p);
                try prms.append(self.gpa, .{ .name = pid, .arity = 0 });
            }
            const pr = try Store.add_slice(Param, &self.store.params, self.gpa, prms.items);
            const did = try self.store.add_def(self.gpa, .{
                .name = sid,
                .params = pr,
                .body = body,
                .is_local = false,
                .is_recursive = false,
                .inst_id = invalid,
                .loc = to_ast_loc(Elem, loc, self.mod_name_id),
            });
            try self.def_ids.append(self.gpa, did);
            const idx: u32 = @intCast(self.def_ids.items.len);
            try self.src_map.append(self.gpa, .{
                .gen_line_start = idx,
                .gen_line_end = idx,
                .label_id = label_id,
                .pcal_loc = loc,
            });
        }

        fn owner_loc(self: *const Self, o: p_ast.Owner) emit.SrcLoc {
            assert(self.alg_loc.line_start >= 1);
            assert(o.body == p_ast.none or o.body < self.m.g.m.blocks.items.len);
            return if (o.line != 0)
                emit.map_pcal_loc(self.base, o.line, o.col)
            else
                self.alg_loc;
        }

        fn add_bound(
            self: *Self,
            name: []const u8,
            set_node: NodeId,
            loc: emit.SrcLoc,
        ) !Range {
            assert(name.len > 0);
            assert(set_node != invalid);
            const Bound = std.meta.Elem(@FieldType(@FieldType(Store, "bounds"), "items"));
            const nid = try self.intern_str(name);
            const names_r = try self.add_str_ids(&.{nid});
            _ = loc;
            const b: Bound = .{ .names = names_r, .is_tuple = false, .set_node = set_node };
            return Store.add_slice(Bound, &self.store.bounds, self.gpa, &.{b});
        }

        fn parse_frag(self: *Self, text: []const u8, loc: emit.SrcLoc) !NodeId {
            assert(text.len > 0);
            assert(loc.line_start >= 1);
            return self.hooks.parse_expr(self.hooks.ctx, text, loc);
        }

        fn build_all(self: *Self, opts: Options) !u32 {
            assert(self.m.g.owners.len > 0);
            assert(self.m.g.ordered.items.len > 0);
            try self.build_vars_and_consts();
            try self.build_define_block();
            try self.build_vars_tuple();
            if (self.m.multiple()) try self.build_proc_set();
            try self.build_init();
            for (self.m.g.ordered.items) |id| try self.build_action(id);
            try self.build_next();
            try self.build_spec(opts);
            try self.build_termination();
            return self.finish_module();
        }

        fn build_vars_and_consts(self: *Self) !void {
            assert(self.vars_ids.items.len == 0);
            assert(self.const_ids.items.len == 0);
            if (self.m.default) {
                try self.const_ids.append(self.gpa, try self.intern_str("defaultInitValue"));
            }
            try self.vars_ids.append(self.gpa, try self.intern_str("pc"));
            for (self.m.vars.items) |v| {
                try self.vars_ids.append(self.gpa, try self.intern_str(v.storage));
            }
        }

        fn build_define_block(self: *Self) !void {
            assert(self.alg_loc.line_start >= 1);
            if (self.m.g.m.definitions.len == 0) return;
            var out: emit.Text = .{ .a = self.arena };
            try expr.write(&out, self.m.g.m.definitions, &.{}, false);
            assert(out.bytes.items.len > 0);
            const first_tok = self.m.g.m.definitions[0];
            const dloc = emit.map_pcal_loc(self.base, first_tok.line, first_tok.col);
            const added = try self.hooks.parse_defs(self.hooks.ctx, out.bytes.items, dloc);
            for (added) |did| {
                try self.def_ids.append(self.gpa, did);
                const idx: u32 = @intCast(self.def_ids.items.len);
                try self.src_map.append(self.gpa, .{
                    .gen_line_start = idx,
                    .gen_line_end = idx,
                    .label_id = p_ast.none,
                    .pcal_loc = dloc,
                });
            }
        }

        fn build_vars_tuple(self: *Self) !void {
            assert(self.vars_ids.items.len >= 1);
            assert(self.alg_loc.line_start >= 1);
            var elems: std.ArrayList(NodeId) = .empty;
            defer elems.deinit(self.gpa);
            for (self.m.vars.items) |v| {
                try elems.append(self.gpa, try self.add_ident(v.storage, self.alg_loc));
            }
            try elems.append(self.gpa, try self.add_ident("pc", self.alg_loc));
            const tup = try self.add_op(.tuple, elems.items, self.alg_loc);
            try self.add_def("vars", &.{}, tup, self.alg_loc, p_ast.none);
        }

        fn build_proc_set(self: *Self) !void {
            assert(self.m.multiple());
            assert(self.m.g.m.processes.items.len > 0);
            var acc: NodeId = invalid;
            for (self.m.g.m.processes.items) |p| {
                const ploc = emit.map_pcal_loc(self.base, p.line, p.col);
                var out: emit.Text = .{ .a = self.arena };
                if (!p.member) try out.put("{");
                try expr.write(&out, p.domain, &.{}, p.member);
                if (!p.member) try out.put("}");
                const term = try self.parse_frag(out.bytes.items, ploc);
                acc = if (acc == invalid) term else try self.add_op(.cup, &.{ acc, term }, ploc);
            }
            assert(acc != invalid);
            try self.add_def("ProcSet", &.{}, acc, self.alg_loc, p_ast.none);
        }

        fn build_init(self: *Self) !void {
            assert(self.m.g.ordered.items.len > 0);
            assert(self.alg_loc.line_start >= 1);
            var conj: std.ArrayList(NodeId) = .empty;
            defer conj.deinit(self.gpa);
            for (self.m.vars.items, 0..) |v, j| {
                const vloc = if (v.decl.line != 0)
                    emit.map_pcal_loc(self.base, v.decl.line, v.decl.col)
                else
                    self.alg_loc;
                if (j == self.m.stack) {
                    const rhs_txt = if (self.m.multiple())
                        "[self \\in ProcSet |-> <<>>]"
                    else
                        "<<>>";
                    const lhs = try self.add_ident("stack", vloc);
                    const rhs = try self.parse_frag(rhs_txt, vloc);
                    try conj.append(self.gpa, try self.add_op(.eq, &.{ lhs, rhs }, vloc));
                } else {
                    try conj.append(self.gpa, try self.build_init_var(v, vloc));
                }
            }
            const pc_rhs = if (self.m.multiple())
                try self.build_init_pc()
            else
                try self.add_str_lit(
                    self.m.label(self.m.g.entry(self.m.g.m.main, p_ast.none)),
                    self.alg_loc,
                );
            const pc_lhs = try self.add_ident("pc", self.alg_loc);
            try conj.append(self.gpa, try self.add_op(.eq, &.{ pc_lhs, pc_rhs }, self.alg_loc));
            const body = try self.add_op(.conj_list, conj.items, self.alg_loc);
            try self.add_def("Init", &.{}, body, self.alg_loc, p_ast.none);
        }

        fn build_init_var(self: *Self, v: model.Variable, loc: emit.SrcLoc) !NodeId {
            assert(v.storage.len > 0);
            assert(loc.line_start >= 1);
            const self_txt = if (v.owner == p_ast.none) "" else try self.m.self_value(v.owner);
            const names = try self.m.names(v.owner, self_txt, &.{});
            const val = try expr.format(self.m.a, v.decl.expr, names.items);
            const lhs = try self.add_ident(v.storage, loc);
            if (!v.indexed) {
                const rhs = try self.parse_frag(val, loc);
                const kind: OpKindT = if (v.decl.member) .in_set else .eq;
                return self.add_op(kind, &.{ lhs, rhs }, loc);
            }
            const owner = self.m.g.owners[v.owner];
            const domain = if (owner.kind == .procedure)
                "ProcSet"
            else
                try expr.format(self.m.a, owner.body.domain, &.{});
            if (v.decl.member) {
                const chosen = try std.fmt.allocPrint(
                    self.m.a,
                    "(CHOOSE self \\in {s}: TRUE)",
                    .{domain},
                );
                const lookup = try self.m.names(v.owner, chosen, &.{});
                const set_txt = try expr.format(self.m.a, v.decl.expr, lookup.items);
                const rhs_txt = try std.fmt.allocPrint(
                    self.m.a,
                    "[{s} -> {s}]",
                    .{ domain, set_txt },
                );
                const rhs = try self.parse_frag(rhs_txt, loc);
                return self.add_op(.in_set, &.{ lhs, rhs }, loc);
            }
            const rhs_txt = try std.fmt.allocPrint(
                self.m.a,
                "[self \\in {s} |-> {s}]",
                .{ domain, val },
            );
            const rhs = try self.parse_frag(rhs_txt, loc);
            return self.add_op(.eq, &.{ lhs, rhs }, loc);
        }

        fn build_init_pc(self: *Self) !NodeId {
            assert(self.m.multiple());
            assert(self.m.g.m.processes.items.len > 0);
            const procs = self.m.g.m.processes.items;
            const proc_set = try self.add_ident("ProcSet", self.alg_loc);
            const br = try self.add_bound("self", proc_set, self.alg_loc);
            var i = procs.len;
            const last = procs[i - 1];
            var cur = try self.add_str_lit(
                self.m.label(self.m.g.entry(last.body, p_ast.none)),
                self.alg_loc,
            );
            i -= 1;
            while (i > 0) {
                i -= 1;
                const p = procs[i];
                const ploc = emit.map_pcal_loc(self.base, p.line, p.col);
                const dom_txt = try expr.format(self.m.a, p.domain, &.{});
                const dom = try self.parse_frag(dom_txt, ploc);
                const self_id = try self.add_ident("self", ploc);
                const cond = try self.add_op(
                    if (p.member) .in_set else .eq,
                    &.{ self_id, dom },
                    ploc,
                );
                const then_n = try self.add_str_lit(
                    self.m.label(self.m.g.entry(p.body, p_ast.none)),
                    ploc,
                );
                cur = try self.add_node(.{
                    .if_expr = .{ .cond = cond, .then_br = then_n, .else_br = cur },
                }, ploc);
            }
            return self.add_node(.{
                .fcn_def = .{ .bounds = br, .body = cur, .rec_name = invalid },
            }, self.alg_loc);
        }

        fn build_action(self: *Self, id: p_ast.Id) !void {
            assert(id < self.m.g.nodes.len);
            const stmt = self.m.g.m.statements.items[id];
            const sl = if (stmt.label.line != 0) stmt.label.line else stmt.line;
            const sc = if (stmt.label.line != 0) stmt.label.col else stmt.col;
            const loc = emit.map_pcal_loc(self.base, sl, sc);
            var out: emit.Text = .{ .a = self.arena };
            try action.generate(&self.m, &out, id);
            const eq_pos = std.mem.indexOf(u8, out.bytes.items, " == ") orelse
                return error.InvalidExpression;
            const rhs_txt = std.mem.trim(u8, out.bytes.items[eq_pos + 4 ..], " \t\r\n");
            const body = try self.parse_frag(rhs_txt, loc);
            const owner = self.m.g.nodes[id].owner;
            const prms: []const []const u8 = if (self.m.parameterized(owner)) &.{"self"} else &.{};
            try self.add_def(self.m.actions[id], prms, body, loc, id);
        }

        fn build_done(self: *Self, loc: emit.SrcLoc) !NodeId {
            assert(self.m.g.owners.len > 0);
            assert(loc.line_start >= 1);
            const done_str = try self.add_str_lit("Done", loc);
            if (!self.m.multiple()) {
                const pc = try self.add_ident("pc", loc);
                return self.add_op(.eq, &.{ pc, done_str }, loc);
            }
            const ps = try self.add_ident("ProcSet", loc);
            const br = try self.add_bound("self", ps, loc);
            const pc = try self.add_ident("pc", loc);
            const self_id = try self.add_ident("self", loc);
            const arg_r = try self.add_node_ids(&.{self_id});
            const pc_at = try self.add_node(.{ .fcn_apply = .{ .fcn = pc, .args = arg_r } }, loc);
            const eq_n = try self.add_op(.eq, &.{ pc_at, done_str }, loc);
            return self.add_node(.{
                .quant = .{ .is_forall = true, .bounds = br, .body = eq_n },
            }, loc);
        }

        fn build_call_ref(
            self: *Self,
            name: []const u8,
            parameterized: bool,
            loc: emit.SrcLoc,
        ) !NodeId {
            assert(name.len > 0);
            if (!parameterized) return self.add_ident(name, loc);
            const self_id = try self.add_ident("self", loc);
            return self.add_apply(name, &.{self_id}, loc);
        }

        fn build_owner_step(self: *Self, id: p_ast.Id) !void {
            assert(id < self.m.g.owners.len);
            const o = self.m.g.owners[id];
            assert(o.kind != .main);
            const loc = self.owner_loc(o.body);
            const parameterized = self.m.parameterized(id);
            var disj: std.ArrayList(NodeId) = .empty;
            defer disj.deinit(self.gpa);
            for (self.m.g.ordered.items) |label| {
                if (self.m.g.nodes[label].owner != id) continue;
                try disj.append(
                    self.gpa,
                    try self.build_call_ref(self.m.actions[label], parameterized, loc),
                );
            }
            assert(disj.items.len > 0);
            const body = try self.add_op(.disj_list, disj.items, loc);
            const prms: []const []const u8 = if (parameterized) &.{"self"} else &.{};
            try self.add_def(self.m.operators[id], prms, body, loc, p_ast.none);
        }

        fn build_next(self: *Self) !void {
            assert(self.m.g.owners.len > 0);
            assert(self.m.g.ordered.items.len > 0);
            for (self.m.g.owners, 0..) |o, i| {
                if (o.kind != .main) try self.build_owner_step(i);
            }
            const done_n = try self.build_done(self.alg_loc);
            const vars_n = try self.add_ident("vars", self.alg_loc);
            const unch = try self.add_op(.unchanged, &.{vars_n}, self.alg_loc);
            const term_body = try self.add_op(.and_op, &.{ done_n, unch }, self.alg_loc);
            try self.add_def("Terminating", &.{}, term_body, self.alg_loc, p_ast.none);

            var disj: std.ArrayList(NodeId) = .empty;
            defer disj.deinit(self.gpa);
            for (self.m.g.owners, 0..) |o, i| {
                switch (o.kind) {
                    .main => for (self.m.g.ordered.items) |label| {
                        if (self.m.g.nodes[label].owner != i) continue;
                        try disj.append(
                            self.gpa,
                            try self.add_ident(self.m.actions[label], self.alg_loc),
                        );
                    },
                    .process, .procedure => {
                        const oloc = self.owner_loc(o.body);
                        if (self.m.parameterized(i)) {
                            const dom_txt = if (o.kind == .procedure)
                                "ProcSet"
                            else
                                try expr.format(self.m.a, o.body.domain, &.{});
                            const dom = try self.parse_frag(dom_txt, oloc);
                            const br = try self.add_bound("self", dom, oloc);
                            const call = try self.build_call_ref(self.m.operators[i], true, oloc);
                            try disj.append(self.gpa, try self.add_node(.{
                                .quant = .{ .is_forall = false, .bounds = br, .body = call },
                            }, oloc));
                        } else {
                            try disj.append(
                                self.gpa,
                                try self.add_ident(self.m.operators[i], oloc),
                            );
                        }
                    },
                }
            }
            try disj.append(self.gpa, try self.add_ident("Terminating", self.alg_loc));
            const next_body = try self.add_op(.disj_list, disj.items, self.alg_loc);
            try self.add_def("Next", &.{}, next_body, self.alg_loc, p_ast.none);
        }

        fn build_spec(self: *Self, opts: Options) !void {
            assert(self.m.g.owners.len > 0);
            assert(self.alg_loc.line_start >= 1);
            var conj: std.ArrayList(NodeId) = .empty;
            defer conj.deinit(self.gpa);
            try conj.append(self.gpa, try self.add_ident("Init", self.alg_loc));
            const next_n = try self.add_ident("Next", self.alg_loc);
            const vars_n = try self.add_ident("vars", self.alg_loc);
            const box = try self.add_op(.box_act, &.{ next_n, vars_n }, self.alg_loc);
            try conj.append(self.gpa, try self.add_op(.always, &.{box}, self.alg_loc));
            if (!opts.no_fair) {
                if (opts.fair or self.m.g.m.fair) {
                    const wf = try self.add_op(.wf, &.{
                        try self.add_ident("vars", self.alg_loc),
                        try self.add_ident("Next", self.alg_loc),
                    }, self.alg_loc);
                    try conj.append(self.gpa, wf);
                }
                for (self.m.g.owners, 0..) |o, i| {
                    if (o.kind == .procedure) continue;
                    if (o.body.fair != .none or try self.has_strong_labels(i)) {
                        try conj.append(self.gpa, try self.build_fairness(i, o.body.fair));
                    }
                }
            }
            const body = try self.add_op(.conj_list, conj.items, self.alg_loc);
            try self.add_def("Spec", &.{}, body, self.alg_loc, p_ast.none);
        }

        fn build_fairness(self: *Self, owner: p_ast.Id, fair: p_ast.Fair) !NodeId {
            assert(owner < self.m.g.owners.len);
            const o = self.m.g.owners[owner];
            assert(o.kind != .procedure);
            const loc = self.owner_loc(o.body);
            const self_txt = try self.m.self_value(owner);
            var out: emit.Text = .{ .a = self.arena };
            const has_params = self.m.parameterized(owner);
            if (has_params) {
                const domain = try expr.format(self.m.a, o.body.domain, &.{});
                try out.print("\\A self \\in {s}: ", .{domain});
            }
            var emitted = false;
            try self.emit_fair_owner(&out, owner, fair, self_txt, &emitted);
            const called = try self.reachable(owner);
            for (called, 0..) |found, i| {
                if (found and i != owner) {
                    try self.emit_fair_owner(&out, i, fair, self_txt, &emitted);
                }
            }
            assert(emitted);
            return self.parse_frag(out.bytes.items, loc);
        }

        fn emit_fair_owner(
            self: *Self,
            out: *emit.Text,
            owner: p_ast.Id,
            fair: p_ast.Fair,
            self_txt: []const u8,
            emitted: *bool,
        ) !void {
            assert(owner < self.m.g.owners.len);
            assert(self_txt.len > 0);
            const op_arg = if (self.m.parameterized(owner))
                try std.fmt.allocPrint(self.m.a, "({s})", .{self_txt})
            else
                "";
            if (fair != .none) {
                if (emitted.*) try out.put(" /\\ ");
                emitted.* = true;
                try out.put(if (fair == .strong) "SF_vars(" else "WF_vars(");
                for (self.m.g.ordered.items) |label| {
                    if (self.m.g.nodes[label].owner != owner) continue;
                    if (self.m.g.m.statements.items[label].label.modifier != .minus) continue;
                    if (self.m.multiple()) {
                        try out.print("(pc[{s}] # \"{s}\") /\\ ", .{
                            self_txt, self.m.label(label),
                        });
                    } else {
                        try out.print("(pc # \"{s}\") /\\ ", .{self.m.label(label)});
                    }
                }
                try out.print("{s}{s})", .{ self.m.operators[owner], op_arg });
            }
            if (fair != .strong) {
                for (self.m.g.ordered.items) |label| {
                    if (self.m.g.nodes[label].owner != owner) continue;
                    if (self.m.g.m.statements.items[label].label.modifier != .plus) continue;
                    if (emitted.*) try out.put(" /\\ ");
                    emitted.* = true;
                    try out.print("SF_vars({s}{s})", .{ self.m.actions[label], op_arg });
                }
            }
        }

        fn has_strong_labels(self: *Self, owner: p_ast.Id) !bool {
            assert(owner < self.m.g.owners.len);
            assert(self.m.g.ordered.items.len > 0);
            const called = try self.reachable(owner);
            for (self.m.g.ordered.items) |label| {
                const lo = self.m.g.nodes[label].owner;
                if (!called[lo]) continue;
                if (self.m.g.m.statements.items[label].label.modifier == .plus) return true;
            }
            return false;
        }

        fn reachable(self: *Self, start: p_ast.Id) ![]bool {
            assert(start < self.m.g.owners.len);
            assert(self.m.g.nodes.len == self.m.g.m.statements.items.len);
            const seen = try self.arena.alloc(bool, self.m.g.owners.len);
            @memset(seen, false);
            var pending: std.ArrayList(p_ast.Id) = .empty;
            try pending.append(self.arena, start);
            seen[start] = true;
            while (pending.pop()) |owner| {
                for (self.m.g.nodes, self.m.g.m.statements.items) |node, stmt| {
                    if (node.owner != owner or stmt.op != .call) continue;
                    const id = action.procedure(&self.m, stmt.op.call.name) orelse {
                        return error.UnknownProcedure;
                    };
                    if (seen[id]) continue;
                    seen[id] = true;
                    try pending.append(self.arena, id);
                }
            }
            return seen;
        }

        fn build_termination(self: *Self) !void {
            assert(self.alg_loc.line_start >= 1);
            const done_n = try self.build_done(self.alg_loc);
            const ev = try self.add_op(.eventually, &.{done_n}, self.alg_loc);
            try self.add_def("Termination", &.{}, ev, self.alg_loc, p_ast.none);
        }

        fn finish_module(self: *Self) !u32 {
            assert(self.vars_ids.items.len >= 1);
            assert(self.def_ids.items.len >= 5);
            const Param = std.meta.Elem(@FieldType(@FieldType(Store, "params"), "items"));
            var c_prms: std.ArrayList(Param) = .empty;
            defer c_prms.deinit(self.gpa);
            for (self.const_ids.items) |cid| {
                try c_prms.append(self.gpa, .{ .name = cid, .arity = 0 });
            }
            const vars_r = try self.add_str_ids(self.vars_ids.items);
            const consts_r = try Store.add_slice(
                Param,
                &self.store.params,
                self.gpa,
                c_prms.items,
            );
            const defs_r = try Store.add_slice(
                DefId,
                &self.store.def_ids,
                self.gpa,
                self.def_ids.items,
            );
            const empty_r: Range = .{};
            return self.store.add_module(self.gpa, .{
                .name = self.mod_name_id,
                .extends = empty_r,
                .variables = vars_r,
                .constants = consts_r,
                .defs = defs_r,
                .insts = empty_r,
                .assumes = empty_r,
                .submodules = empty_r,
            });
        }

        fn deinit_lists(self: *Self) void {
            assert(self.base.line >= 1);
            assert(self.base.col >= 1);
            self.vars_ids.deinit(self.gpa);
            self.const_ids.deinit(self.gpa);
            self.def_ids.deinit(self.gpa);
            self.src_map.deinit(self.gpa);
        }
    };
}

/// Elaborates the PlusCal algorithm inside `source` directly into `store`.
/// Returns `null` when `source` contains no PlusCal algorithm block.
pub fn elaborate_source(
    gpa: Allocator,
    source: []const u8,
    module_name: []const u8,
    opts: Options,
    strings: anytype,
    store: anytype,
    hooks: ParseHooks,
) !?ElabResult {
    assert(source.len <= lx.source_max);
    assert(module_name.len > 0);
    const comment = try lx.find(source) orelse return null;
    const base = base_pos(source, comment);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var algorithm = try parser.parse(a, try lx.tokenize(a, comment.content));
    try expand.expand(&algorithm);
    const graph = try trans.lower(&algorithm);
    const prefix = try emit.unique_prefix(a, source, "");
    const m = try model.create(&graph, prefix);
    const Strings = @TypeOf(strings.*);
    const Store = @TypeOf(store.*);
    const mod_name_id = try strings.intern(gpa, module_name);
    var el: Elab(Strings, Store) = .{
        .gpa = gpa,
        .arena = a,
        .strings = strings,
        .store = store,
        .hooks = hooks,
        .m = m,
        .base = base,
        .mod_name_id = mod_name_id,
        .alg_loc = emit.map_pcal_loc(base, algorithm.line, algorithm.col),
    };
    defer el.deinit_lists();
    const mid = try el.build_all(opts);
    return .{
        .module_id = mid,
        .src_map = try el.src_map.toOwnedSlice(gpa),
        .base_line = base.line,
        .base_col = base.col,
        .has_default_init = el.m.default,
    };
}
