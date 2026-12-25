//! Read-only pure-continuation AST -> CoreIR desugarer.
//!
//! Takes `*const eval.ModelEnv`: ZERO writes to `env.cells`, `env.scopes`, `env.pool`,
//! `env.lazy_fns`, or `env.node_cache` (enforced by Zig `const`).
//! Zero recursion and zero call cycles: every compound form pushes continuation frames onto
//! one explicit `work` stack.

const std = @import("std");
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const eval_types = @import("eval_types.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const ana = @import("core_desugar_ana.zig");
const forms = @import("core_desugar_forms.zig");
const rec_mod = @import("core_desugar_rec.zig");
const res_mod = @import("core_desugar_res.zig");
const assert = std.debug.assert;

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const AstStore = ast.AstStore;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const Phase = core_ir.Phase;
const SrcLoc = core_ir.SrcLoc;
const invalid = core_ir.invalid_id;
const Work = ana.Work;
const LowerReq = ana.LowerReq;

pub const DesugarError = res_mod.ResError;

pub const ExtraExpr = forms.ExtraExpr;

pub const DesugarOpts = struct {
    sym_int_consts: []const StrId = &.{},
    include_assumes: bool = false,
    use_next_root: bool = false,
    include_type_ok: bool = false,
    extra: []const ExtraExpr = &.{},
    origins: ?*std.ArrayList(ana.AstOrigin) = null,
};

const DefTask = struct {
    def_id: DefId,
    scope: u32,
    sym: SymId,
    def_idx: u32,
    env: u32,
    phase: Phase,
    lifted_idx: u32 = invalid,
};

const DefKey = struct {
    def_id: DefId,
    scope: u32,
    phase: Phase,
};

const max_frozen_lets: usize = 1 << 16;

const FrozenLet = struct {
    cell_id: u32,
    def_id: DefId,
    env_ref: u32,
    sym: SymId,
    val_expr: ExprId = invalid,
};

const Desugar = struct {
    gpa: std.mem.Allocator,
    env: *const eval.ModelEnv,
    res: res_mod.ResCtx,
    ir: core_ir.CoreIrBuilder,
    work: std.ArrayList(Work) = .empty,
    work_origins: std.ArrayList(ana.AstOrigin) = .empty,
    cur_origin: ana.AstOrigin = .{},
    out: std.ArrayList(ExprId) = .empty,
    tmp_syms: std.ArrayList(SymId) = .empty,
    tmp_names: std.ArrayList(StrId) = .empty,
    defs: std.ArrayList(core_ir.CoreDef) = .empty,
    def_queue: std.ArrayList(DefTask) = .empty,
    def_map: std.AutoHashMapUnmanaged(DefKey, SymId) = .empty,
    lifted_recs: std.ArrayList(rec_mod.LiftedRecDef) = .empty,
    cur_lifted_min_sym: SymId = invalid,
    case_trap_id: StrId = invalid,
    groups: std.ArrayList(core_ir.PinsGroup) = .empty,
    opts: DesugarOpts = .{},
    sym_consts: std.AutoHashMapUnmanaged(StrId, SymId) = .empty,
    frozen_lets_active: bool = false,
    frozen_let_map: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    frozen_lets: std.ArrayList(FrozenLet) = .empty,
    frozen_let_cur_deps: ?*std.ArrayList(u32) = null,

    fn deinit(self: *Desugar) void {
        assert(self.env.frozen);
        self.ir.deinit(self.gpa);
        self.res.deinit();
        inline for (.{
            "work",       "work_origins", "out",            "tmp_syms",    "tmp_names",
            "defs",       "def_queue",    "def_map",        "lifted_recs", "groups",
            "sym_consts", "frozen_lets",  "frozen_let_map",
        }) |nm| @field(self, nm).deinit(self.gpa);
    }

    fn sym_int_const_id(self: *Desugar, name: StrId) DesugarError!?SymId {
        assert(name != invalid);
        assert(self.env.frozen);
        const ci = std.mem.indexOfScalar(StrId, self.opts.sym_int_consts, name) orelse return null;
        const gop = try self.sym_consts.getOrPut(self.gpa, name);
        if (!gop.found_existing) {
            gop.value_ptr.* = try self.ir.add_sym(self.gpa, .{
                .name = name,
                .kind = .param_val,
                .def_idx = @intCast(ci),
            });
        }
        return gop.value_ptr.*;
    }

    pub fn add_env_const(self: *Desugar, v: value.ValueId) DesugarError!core_ir.ConstIdx {
        const cp = self.ir.const_pool orelse return error.Unsupported;
        const cv = core_ir_const.copy_value_into(self.gpa, cp, &self.env.pool, v) catch |e| {
            return if (e == error.OutOfMemory) error.OutOfMemory else error.Unsupported;
        };
        return self.ir.add_const(self.gpa, cv);
    }

    fn loc_of(self: *const Desugar, n: NodeId) SrcLoc {
        return ana.loc_of(self.env, n);
    }

    fn ids_of(self: *const Desugar, r: ast.RangeSlice) []const NodeId {
        assert(@as(usize, r.start) + r.len <= self.env.store.node_ids.items.len);
        return AstStore.get_slice(NodeId, &self.env.store.node_ids, r);
    }

    pub fn strs_of(self: *const Desugar, r: ast.RangeSlice) []const StrId {
        assert(@as(usize, r.start) + r.len <= self.env.store.str_ids.items.len);
        return AstStore.get_slice(StrId, &self.env.store.str_ids, r);
    }

    pub fn push_w(self: *Desugar, w: Work) !void {
        assert(self.work.items.len < (1 << 22));
        try self.work.append(self.gpa, w);
        errdefer _ = self.work.pop();
        try ana.push_work_origin(self, self.cur_origin);
    }

    pub fn push_lowers(self: *Desugar, nodes: []const NodeId, env_ref: u32, phase: Phase) !void {
        assert(env_ref != invalid);
        var k = nodes.len;
        while (k > 0) {
            k -= 1;
            try self.push_w(.{ .lower = .{ .node = nodes[k], .env = env_ref, .phase = phase } });
        }
        assert(self.work.items.len >= nodes.len);
    }

    pub fn pop_out(self: *Desugar, count: u32) []const ExprId {
        assert(self.out.items.len >= count);
        const start = self.out.items.len - count;
        const slice = self.out.items[start..];
        self.out.items.len = start;
        return slice;
    }

    pub fn emit_push(
        self: *Desugar,
        tag: core_ir.ExprTag,
        av: u32,
        bv: u32,
        cv: u32,
        loc: SrcLoc,
    ) !void {
        const id = try self.ir.emit(self.gpa, tag, av, bv, cv, loc);
        try ana.record_origin(self, id, self.cur_origin);
        try self.out.append(self.gpa, id);
    }

    fn run_expr(self: *Desugar, n: NodeId, env_ref: u32, phase: Phase) DesugarError!ExprId {
        assert(n != invalid);
        assert(env_ref != invalid);
        assert(self.work.items.len == 0);
        const base = self.out.items.len;
        self.cur_origin = ana.frozen_origin(&self.res, n, env_ref, phase);
        try self.push_w(.{ .lower = .{ .node = n, .env = env_ref, .phase = phase } });
        var steps: u32 = 0;
        while (self.work.pop()) |w| : (steps += 1) {
            if (steps > 1 << 22) return error.Cycle;
            const prev = ana.pop_work_origin(self);
            self.cur_origin = if (w == .lower)
                ana.frozen_origin(&self.res, w.lower.node, w.lower.env, w.lower.phase)
            else
                prev;
            if (w == .lower) try self.lower_node(w.lower) else try ana.dispatch_finish(self, w);
        }
        assert(self.out.items.len == base + 1);
        return self.out.pop().?;
    }

    fn lookup_def_sym(self: *const Desugar, def_id: DefId, scope: u32, phase: Phase) ?SymId {
        assert(def_id < self.env.store.defs.items.len);
        assert(def_id < self.env.def_level.items.len);
        assert(def_id < self.env.def_impure.items.len);
        return self.def_map.get(.{ .def_id = def_id, .scope = scope, .phase = phase });
    }

    fn ensure_def_one(
        self: *Desugar,
        def_id: DefId,
        scope: u32,
        env_ref: u32,
        phase: Phase,
        cur_peer: u32,
    ) DesugarError!SymId {
        if (self.lookup_def_sym(def_id, scope, phase)) |sym| return sym;
        const d = self.env.store.defs.items[def_id];
        const params = AstStore.get_slice(ast.Param, &self.env.store.params, d.params);
        if (params.len > std.math.maxInt(u8)) return error.Unsupported;
        const def_idx: u32 = @intCast(self.defs.items.len);
        const sym = try self.ir.add_sym(self.gpa, .{
            .name = d.name,
            .kind = .user_def,
            .arity = @intCast(params.len),
            .is_rec = d.is_recursive,
            .def_idx = def_idx,
        });
        try self.defs.append(self.gpa, .{
            .sym = sym,
            .name = d.name,
            .body = 0,
            .cur_peer = cur_peer,
            .is_recursive = d.is_recursive,
            .level = @intCast(@min(self.env.def_level.items[def_id], 3)),
            .impure = self.env.def_impure.items[def_id],
        });
        try self.def_map.put(self.gpa, .{ .def_id = def_id, .scope = scope, .phase = phase }, sym);
        try self.def_queue.append(self.gpa, .{
            .def_id = def_id,
            .scope = scope,
            .sym = sym,
            .def_idx = def_idx,
            .env = env_ref,
            .phase = phase,
        });
        return sym;
    }

    pub fn ensure_def(
        self: *Desugar,
        def_id: DefId,
        scope: u32,
        env_ref: u32,
        phase: Phase,
    ) DesugarError!SymId {
        if (self.lookup_def_sym(def_id, scope, phase)) |sym| return sym;
        const d = self.env.store.defs.items[def_id];
        const params = AstStore.get_slice(ast.Param, &self.env.store.params, d.params);
        var cur_peer: u32 = invalid;
        if (phase == .nxt and params.len == 0 and !d.is_recursive and
            !self.env.def_impure.items[def_id] and self.env.def_level.items[def_id] == 1)
        {
            const cur_sym = try self.ensure_def_one(def_id, scope, env_ref, .cur, invalid);
            cur_peer = self.ir.syms.items[cur_sym].def_idx;
        }
        return self.ensure_def_one(def_id, scope, env_ref, phase, cur_peer);
    }

    fn lower_node(self: *Desugar, req: LowerReq) DesugarError!void {
        assert(req.node != invalid);
        assert(req.env != invalid);
        const loc = self.loc_of(req.node);
        const e = self.env.store.node(req.node);
        switch (e) {
            .bool_lit => |v| try self.emit_push(.bool_lit, @intFromBool(v), 0, 0, loc),
            .int_lit => |v| try ana.emit_int_push(self, v, loc),
            .str_lit => |s| try self.emit_push(.str_lit, s, 0, 0, loc),
            .at_val => {
                const c = self.res.lookup_cell(req.env, invalid, true) orelse {
                    return error.Unresolved;
                };
                const sym_id = self.res.cell_view(c).a;
                const si = &self.ir.syms.items[sym_id];
                if (req.phase == .nxt and !si.def_in_nxt) si.nxt_phase_lost = true;
                try self.emit_push(.local_ref, sym_id, 0, 0, loc);
            },
            .ident => |i| try self.lower_name(
                i.name,
                i.module_alias,
                &.{},
                req.env,
                req.phase,
                loc,
            ),
            .apply => |a| try self.lower_name(
                a.op_name,
                a.module_alias,
                self.ids_of(a.args),
                req.env,
                req.phase,
                loc,
            ),
            .apply_expr => |ae| {
                const args = self.ids_of(ae.args);
                try self.push_w(.{ .finish_apply_expr = .{
                    .count = @intCast(args.len),
                    .loc = loc,
                } });
                try self.push_lowers(args, req.env, req.phase);
                try self.push_lowers(&.{ae.callee}, req.env, req.phase);
            },
            .fcn_apply => |fa| {
                const args = self.ids_of(fa.args);
                try self.push_w(.{ .finish_fcn_apply = .{
                    .count = @intCast(args.len),
                    .loc = loc,
                } });
                try self.push_lowers(args, req.env, req.phase);
                try self.push_lowers(&.{fa.fcn}, req.env, req.phase);
            },
            .field_access => |fa| {
                try self.push_w(.{ .finish_field = .{ .field = fa.field, .loc = loc } });
                try self.push_lowers(&.{fa.rec}, req.env, req.phase);
            },
            .label => |lb| try self.push_lowers(&.{lb.body}, req.env, req.phase),
            .subexpr => {
                const sr = try self.res.resolve_subexpr_simple(req.node, req.env);
                try self.push_lowers(&.{sr.node}, sr.env, req.phase);
            },
            else => try self.lower_compound(e, req, loc),
        }
    }

    fn lower_compound(self: *Desugar, e: ast.Expr, req: LowerReq, loc: SrcLoc) DesugarError!void {
        assert(req.env != invalid);
        assert(self.ir.tags.items.len == self.ir.locs.items.len);
        switch (e) {
            .op => |o| try self.lower_op(o.kind, self.ids_of(o.args), req.env, req.phase, loc),
            .if_expr => |ie| {
                try self.push_w(.{ .finish_if = loc });
                try self.push_lowers(&.{ ie.cond, ie.then_br, ie.else_br }, req.env, req.phase);
            },
            .case_expr => |c| try forms.lower_case(self, c.arms, c.other, req.env, req.phase, loc),
            .let_in => |l| {
                try forms.lower_let(self, l.defs, l.insts, l.body, req.env, req.phase, loc);
            },
            .quant => |q| {
                const t: core_ir.ExprTag = if (q.is_forall) .quant_all else .quant_ex;
                try forms.lower_bounds(self, t, q.bounds, q.body, false, req, loc);
            },
            .set_map => |m| {
                try forms.lower_bounds(self, .set_map, m.bounds, m.elem, true, req, loc);
            },
            .choose => |c| try forms.lower_one_b(self, .choose, c.bound, c.body, req, loc),
            .set_filter => |s| try forms.lower_one_b(self, .set_filter, s.bound, s.pred, req, loc),
            .fcn_def => |f| try forms.lower_fcn_def(self, f.bounds, f.body, f.rec_name, req, loc),
            .record, .record_set => |r| try forms.lower_record(self, r, e == .record_set, req, loc),
            .except => |x| try forms.lower_except(self, x.base, x.updates, req, loc),
            .lambda => |l| try forms.lower_lambda(self, l.params, l.body, req, loc),
            .temporal_quant => |t| {
                try forms.lower_tquant(self, t.is_forall, t.names, t.body, req, loc);
            },
            else => unreachable,
        }
    }

    fn lower_op(
        self: *Desugar,
        kind: ast.OpKind,
        args: []const NodeId,
        env_ref: u32,
        phase: Phase,
        loc: SrcLoc,
    ) DesugarError!void {
        assert(env_ref != invalid);
        if (try self.res.find_shadowed_op(kind, env_ref)) |sid| {
            return self.lower_name(sid, invalid, args, env_ref, phase, loc);
        }
        switch (kind) {
            .prime => {
                assert(args.len == 1);
                if (phase == .nxt) return error.Unsupported;
                try self.push_lowers(args, env_ref, .nxt);
            },
            .unchanged => {
                if (phase == .nxt) return error.Unsupported;
                try self.lower_unch(args[0], env_ref, loc);
            },
            .box_act, .angle_act => {
                assert(args.len == 2);
                if (phase == .nxt) return error.Unsupported;
                const ck: CoreOp = if (kind == .box_act) .box_act else .angle_act;
                try self.push_w(.{ .finish_op = .{ .kind = ck, .count = 2, .loc = loc } });
                try self.lower_unch(args[1], env_ref, loc);
                try self.push_lowers(&.{args[0]}, env_ref, phase);
            },
            .conj_list, .disj_list => {
                const is_and = kind == .conj_list;
                if (args.len == 0) {
                    return self.emit_push(.bool_lit, @intFromBool(is_and), 0, 0, loc);
                }
                const ck: CoreOp = if (is_and) .and_ else .or_;
                try self.push_w(.{
                    .finish_op = .{ .kind = ck, .count = @intCast(args.len), .loc = loc },
                });
                try self.push_lowers(args, env_ref, phase);
            },
            else => {
                const ck = forms.map_op(kind) orelse return error.Unsupported;
                try self.push_w(.{ .finish_op = .{
                    .kind = ck,
                    .count = @intCast(args.len),
                    .loc = loc,
                } });
                try self.push_lowers(args, env_ref, phase);
            },
        }
    }

    fn lower_unch(self: *Desugar, arg: NodeId, env_ref: u32, loc: SrcLoc) DesugarError!void {
        assert(arg != invalid);
        assert(env_ref != invalid);
        const e = self.env.store.node(arg);
        const kids: []const NodeId = if (e == .op and e.op.kind == .tuple)
            self.ids_of(e.op.args)
        else
            &.{arg};
        if (kids.len == 0) {
            const lit = try self.ir.emit(self.gpa, .bool_lit, 1, 0, 0, loc);
            try ana.record_origin(self, lit, self.cur_origin);
            return self.push_w(.{ .push_expr = lit });
        }
        if (kids.len > 1) {
            try self.push_w(.{
                .finish_op = .{ .kind = .and_, .count = @intCast(kids.len), .loc = loc },
            });
        }
        var k = kids.len;
        while (k > 0) {
            k -= 1;
            try self.push_w(.{ .finish_eq_swap = loc });
            try self.push_lowers(&.{kids[k]}, env_ref, .nxt);
            try self.push_lowers(&.{kids[k]}, env_ref, .cur);
        }
    }

    fn lower_name(
        self: *Desugar,
        name: StrId,
        alias: StrId,
        args: []const NodeId,
        env_ref: u32,
        phase: Phase,
        loc: SrcLoc,
    ) DesugarError!void {
        assert(name != invalid);
        assert(env_ref != invalid);
        const r = try self.res.resolve_ref(name, alias, env_ref, args);
        const ua = args[r.skip..];
        switch (r.kind) {
            .sym_val => {
                if (self.cur_lifted_min_sym != invalid and r.sym_id < self.cur_lifted_min_sym) {
                    return error.Unsupported;
                }
                const si = &self.ir.syms.items[r.sym_id];
                if (phase == .nxt and si.kind != .binder and !si.def_in_nxt) {
                    si.nxt_phase_lost = true;
                }
                if (ua.len == 0) {
                    try self.emit_push(.local_ref, r.sym_id, 0, 0, loc);
                } else {
                    try self.push_w(.{ .finish_op_call = .{
                        .sym = r.sym_id,
                        .count = @intCast(ua.len),
                        .loc = loc,
                    } });
                    try self.push_lowers(ua, env_ref, phase);
                }
            },
            .frozen_val, .value => {
                try self.emit_push(.const_val, try self.add_env_const(r.val), 0, 0, loc);
            },
            .at_val => {
                if (phase == .nxt and !self.ir.syms.items[r.sym_id].def_in_nxt) {
                    self.ir.syms.items[r.sym_id].nxt_phase_lost = true;
                }
                try self.emit_push(.local_ref, r.sym_id, 0, 0, loc);
            },
            .thunk, .expr => try self.push_lowers(&.{r.node}, r.env, phase),
            .subexpr => {
                const sr = try self.res.resolve_subexpr_simple(r.node, r.env);
                try self.push_lowers(&.{sr.node}, sr.env, phase);
            },
            .lambda => {
                try self.push_w(.{ .finish_apply_expr = .{
                    .count = @intCast(ua.len),
                    .loc = loc,
                } });
                try self.push_lowers(ua, env_ref, phase);
                try self.push_lowers(&.{r.node}, r.env, phase);
            },
            .builtin => try forms.lower_builtin_call(self, r.builtin, ua, env_ref, phase, loc),
            .lifted_rec => try self.lower_lifted_rec(r.sym_id, ua, env_ref, phase, loc),
            .sym => try self.lower_sym(r, alias != invalid or r.skip > 0, ua, env_ref, phase, loc),
            .missing => return error.Unresolved,
        }
    }

    fn lower_lifted_rec(
        self: *Desugar,
        li: u32,
        ua: []const NodeId,
        env_ref: u32,
        phase: Phase,
        loc: SrcLoc,
    ) DesugarError!void {
        assert(li < self.lifted_recs.items.len);
        const lr = self.lifted_recs.items[li];
        if (phase != lr.phase) return error.Unsupported;
        if (ua.len != lr.explicit_arity) return error.Unresolved;
        try self.push_w(.{ .finish_op_call = .{
            .sym = lr.sym,
            .count = @intCast(ua.len + lr.cap_count),
            .loc = loc,
        } });
        var k: usize = lr.cap_count;
        while (k > 0) {
            k -= 1;
            const cs = lr.cap_syms[k];
            if (self.cur_lifted_min_sym != invalid and cs < self.cur_lifted_min_sym) {
                return error.Unsupported;
            }
            const si = &self.ir.syms.items[cs];
            if (phase == .nxt and si.kind != .binder and !si.def_in_nxt) si.nxt_phase_lost = true;
            const ref = try self.ir.emit(self.gpa, .local_ref, cs, 0, 0, loc);
            try ana.record_origin(self, ref, self.cur_origin);
            try self.push_w(.{ .push_expr = ref });
        }
        try self.push_lowers(ua, env_ref, phase);
    }

    fn lower_sym(
        self: *Desugar,
        r: res_mod.Res,
        qualified: bool,
        ua: []const NodeId,
        env_ref: u32,
        phase: Phase,
        loc: SrcLoc,
    ) DesugarError!void {
        assert(r.kind == .sym);
        assert(env_ref != invalid);
        if (r.sym.kind == .constant and self.opts.sym_int_consts.len > 0 and ua.len == 0) {
            if (try self.sym_int_const_id(r.name)) |sid| {
                return self.emit_push(.local_ref, sid, 0, 0, loc);
            }
        }
        if (r.scope != invalid) {
            if (self.res.res_override_in(r, self.res.scope_of(env_ref), qualified)) |ov| {
                return self.lower_ov(ov, ua, env_ref, phase, loc);
            }
        }
        switch (r.sym.kind) {
            .variable => {
                const vi = self.env.var_index.get(r.name) orelse return error.Unresolved;
                try self.emit_push(.state_var, vi, @backingInt(phase), 0, loc);
            },
            .def => {
                if (r.scope == invalid) {
                    if (try self.try_lower_frozen_let(r, ua, phase, loc)) return;
                    return self.lower_local_call(r.sym.id, r.env, ua, env_ref, phase);
                }
                const root = self.res.scope_view(r.scope).root;
                if ((r.scope & res_mod.local_bit) != 0) {
                    if (!self.env.store.defs.items[r.sym.id].is_recursive) {
                        return self.lower_local_call(r.sym.id, root, ua, env_ref, phase);
                    }
                    if (self.scope_captures_local(r.scope)) return error.Unsupported;
                } else if (ua.len == 0 and self.env.store.defs.items[r.sym.id].params.len == 0) {
                    const key = (@as(u64, r.sym.id) << 32) | r.scope;
                    if (self.env.def_cache.get(key)) |cv| {
                        if (self.add_env_const(cv)) |ci| {
                            return self.emit_push(.const_val, ci, 0, 0, loc);
                        } else |err| {
                            if (err == error.OutOfMemory) return error.OutOfMemory;
                        }
                    }
                }
                const sym = try self.ensure_def(r.sym.id, r.scope, root, phase);
                const d = self.env.store.defs.items[r.sym.id];
                const prms = AstStore.get_slice(ast.Param, &self.env.store.params, d.params);
                try self.push_w(.{ .finish_op_call = .{
                    .sym = sym,
                    .count = @intCast(ua.len),
                    .loc = loc,
                } });
                try forms.push_call_args_ho(self, prms, ua, env_ref, phase, loc);
            },
            .constant => {
                const ov = self.env.const_vals.get(r.name) orelse return error.Unresolved;
                if (ov.val == value.none) return error.Unresolved;
                const ci = try self.add_env_const(ov.val);
                try self.emit_push(.const_val, ci, 0, 0, loc);
            },
            else => return error.Unsupported,
        }
    }

    pub fn scope_captures_local(self: *const Desugar, sc: u32) bool {
        assert(sc != invalid);
        assert((sc & res_mod.local_bit) != 0);
        var sc_stk: [64]u32 = undefined;
        var env_stk: [64]u32 = undefined;
        var sc_n: usize = 1;
        var env_n: usize = 0;
        sc_stk[0] = sc;
        var steps: u32 = 0;
        while (sc_n > 0 or env_n > 0) {
            if (steps >= 4096) return true;
            steps += 1;
            if (sc_n > 0) {
                sc_n -= 1;
                const s = sc_stk[sc_n];
                if (s == invalid or (s & res_mod.local_bit) == 0) continue;
                const sv = self.res.scope_view(s);
                if (sv.subst_env != invalid) {
                    if (env_n >= env_stk.len) return true;
                    env_stk[env_n] = sv.subst_env;
                    env_n += 1;
                }
            } else {
                env_n -= 1;
                var cur = env_stk[env_n];
                var walk: u32 = 0;
                while (cur != invalid and (cur & res_mod.local_bit) != 0) : (walk += 1) {
                    if (walk >= 4096) return true;
                    const cv = self.res.cell_view(cur);
                    if (cv.kind == .sym_val or cv.kind == .at_val) return true;
                    const has_env = cv.kind == .thunk or cv.kind == .op_def or
                        cv.kind == .inst_def or cv.kind == .inst_open;
                    if (has_env and cv.b != invalid) {
                        if (env_n >= env_stk.len) return true;
                        env_stk[env_n] = cv.b;
                        env_n += 1;
                    }
                    if (cv.kind == .root) {
                        if (sc_n >= sc_stk.len) return true;
                        sc_stk[sc_n] = cv.scope;
                        sc_n += 1;
                        break;
                    }
                    cur = cv.next;
                }
            }
        }
        return false;
    }

    fn lower_ov(
        self: *Desugar,
        ov: eval_types.Override,
        ua: []const NodeId,
        env_ref: u32,
        phase: Phase,
        loc: SrcLoc,
    ) DesugarError!void {
        assert(env_ref != invalid);
        if (ov.val != value.none) {
            const ci = try self.add_env_const(ov.val);
            return self.emit_push(.const_val, ci, 0, 0, loc);
        }
        if (ov.table_len > 0 and ua.len > 0) {
            try self.push_w(.{ .finish_ov_table = .{
                .table_start = ov.table_start,
                .table_len = ov.table_len,
                .count = @intCast(ua.len),
                .loc = loc,
            } });
            return self.push_lowers(ua, env_ref, phase);
        }
        if (ov.builtin != invalid) {
            try self.push_w(.{ .finish_builtin = .{
                .bi = ov.builtin,
                .count = @intCast(ua.len),
                .loc = loc,
            } });
            return self.push_lowers(ua, env_ref, phase);
        }
        if (ov.def != invalid) {
            const osc = if (ov.scope != invalid) ov.scope else self.env.root_scope;
            if (ua.len == 0) {
                const key = (@as(u64, ov.def) << 32) | osc;
                if (self.env.def_cache.get(key)) |cv| {
                    if (self.add_env_const(cv)) |ci| {
                        return self.emit_push(.const_val, ci, 0, 0, loc);
                    } else |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => {},
                    }
                }
            }
            const sym = try self.ensure_def(ov.def, osc, self.res.scope_view(osc).root, phase);
            try self.push_w(.{ .finish_op_call = .{
                .sym = sym,
                .count = @intCast(ua.len),
                .loc = loc,
            } });
            return self.push_lowers(ua, env_ref, phase);
        }
        return error.Unsupported;
    }

    fn lower_local_call(
        self: *Desugar,
        def_id: DefId,
        denv: u32,
        args: []const NodeId,
        caller_env: u32,
        phase: Phase,
    ) DesugarError!void {
        assert(def_id < self.env.store.defs.items.len);
        const d = self.env.store.defs.items[def_id];
        if (d.is_recursive) return error.Unsupported;
        const params = AstStore.get_slice(ast.Param, &self.env.store.params, d.params);
        if (params.len != args.len) return error.Unresolved;
        var benv = denv;
        for (params, args) |prm, a| {
            if (prm.arity > 0) return error.Unsupported;
            benv = try self.res.bind(benv, .thunk, prm.name, a, caller_env);
        }
        if (args.len > 0) try self.push_w(.finish_non_assign_var);
        try self.push_lowers(&.{d.body}, benv, phase);
    }

    fn drain_defs(self: *Desugar) DesugarError!void {
        var i: usize = 0;
        while (i < self.def_queue.items.len) : (i += 1) {
            const dt = self.def_queue.items[i];
            const d = self.env.store.defs.items[dt.def_id];
            const params = AstStore.get_slice(ast.Param, &self.env.store.params, d.params);
            var penv = dt.env;
            var ps: std.ArrayList(SymId) = .empty;
            defer ps.deinit(self.gpa);
            const prev_min_sym = self.cur_lifted_min_sym;
            if (dt.lifted_idx != invalid) {
                self.cur_lifted_min_sym = @intCast(self.ir.syms.items.len);
            }
            defer self.cur_lifted_min_sym = prev_min_sym;
            for (params) |p| {
                const psym = try self.ir.add_sym(self.gpa, .{
                    .name = p.name,
                    .kind = .param_val,
                    .arity = p.arity,
                    .def_in_nxt = dt.phase == .nxt,
                });
                try ps.append(self.gpa, psym);
                penv = try self.res.bind(penv, .sym_val, p.name, psym, p.arity);
            }
            if (dt.lifted_idx != invalid) {
                var inner = self.lifted_recs.items[dt.lifted_idx];
                for (0..inner.cap_count) |ci| {
                    const cn = inner.cap_names[ci];
                    const csym = try self.ir.add_sym(self.gpa, .{
                        .name = cn,
                        .kind = .param_val,
                        .def_in_nxt = dt.phase == .nxt,
                    });
                    try ps.append(self.gpa, csym);
                    inner.cap_syms[ci] = csym;
                    penv = try self.res.bind(penv, .sym_val, cn, csym, 0);
                }
                const ili: u32 = @intCast(self.lifted_recs.items.len);
                try self.lifted_recs.append(self.gpa, inner);
                penv = try self.res.bind(penv, .lifted_rec, d.name, ili, 0);
            }
            const body_e = try self.run_expr(d.body, penv, dt.phase);
            self.defs.items[dt.def_idx].params = try self.ir.add_syms(self.gpa, ps.items);
            self.defs.items[dt.def_idx].body = body_e;
        }
    }

    fn collect_assumes(self: *Desugar) DesugarError!void {
        assert(self.env.root_module < self.env.store.modules.items.len);
        const root_env = self.env.scopes.items[self.env.root_scope].root;
        const m = self.env.store.modules.items[self.env.root_module];
        const assumes = AstStore.get_slice(ast.AssumeDecl, &self.env.store.assumes, m.assumes);
        for (assumes) |a| {
            if (!a.is_axiom and a.body != invalid) {
                try self.add_group(.assume, a.name, a.body, root_env);
            }
        }
    }

    fn try_lower_frozen_let(
        self: *Desugar,
        r: res_mod.Res,
        ua: []const NodeId,
        phase: Phase,
        loc: SrcLoc,
    ) DesugarError!bool {
        assert(r.kind == .sym);
        assert(r.scope == invalid);
        if (r.frozen_cell == invalid or !self.frozen_lets_active) return false;
        assert(r.frozen_cell < self.env.cells_frozen);
        if (phase != .cur or ua.len != 0) return false;
        const d = self.env.store.defs.items[r.sym.id];
        if (d.is_recursive or d.params.len != 0 or d.body == invalid) return false;
        if (self.env.def_impure.items[r.sym.id] or self.env.def_level.items[r.sym.id] > 1) {
            return false;
        }
        const idx: u32 = if (self.frozen_let_map.get(r.frozen_cell)) |existing|
            existing
        else blk: {
            if (self.frozen_lets.items.len >= max_frozen_lets) return error.Unsupported;
            const sym = try self.ir.add_sym(self.gpa, .{ .name = d.name, .kind = .let_val });
            const ni: u32 = @intCast(self.frozen_lets.items.len);
            try self.frozen_lets.append(self.gpa, .{
                .cell_id = r.frozen_cell,
                .def_id = r.sym.id,
                .env_ref = r.env,
                .sym = sym,
            });
            errdefer _ = self.frozen_lets.pop();
            try self.frozen_let_map.put(self.gpa, r.frozen_cell, ni);
            break :blk ni;
        };
        if (self.frozen_let_cur_deps) |cur_deps| {
            if (std.mem.indexOfScalar(u32, cur_deps.items, idx) == null) {
                try cur_deps.append(self.gpa, idx);
            }
        }
        try self.emit_push(.local_ref, self.frozen_lets.items[idx].sym, 0, 0, loc);
        return true;
    }

    fn wrap_frozen_lets(
        self: *Desugar,
        root: ExprId,
        node: NodeId,
        env_ref: u32,
    ) DesugarError!ExprId {
        assert(root < self.ir.tags.items.len);
        assert(self.frozen_lets.items.len > 0);
        var spans: std.ArrayList(res_mod.DepSpan) = .empty;
        defer spans.deinit(self.gpa);
        var deps: std.ArrayList(u32) = .empty;
        defer deps.deinit(self.gpa);
        var item_deps: std.ArrayList(u32) = .empty;
        defer item_deps.deinit(self.gpa);
        self.frozen_let_cur_deps = &item_deps;
        defer self.frozen_let_cur_deps = null;
        var i: usize = 0;
        while (i < self.frozen_lets.items.len) : (i += 1) {
            if (i >= max_frozen_lets) return error.Unsupported;
            item_deps.clearRetainingCapacity();
            const item = self.frozen_lets.items[i];
            const d = self.env.store.defs.items[item.def_id];
            const val_expr = try self.run_expr(d.body, item.env_ref, .cur);
            const ds: u32 = @intCast(deps.items.len);
            try deps.appendSlice(self.gpa, item_deps.items);
            try spans.append(self.gpa, .{ .start = ds, .len = @intCast(item_deps.items.len) });
            self.frozen_lets.items[i].val_expr = val_expr;
        }
        const order = try self.gpa.alloc(u32, self.frozen_lets.items.len);
        defer self.gpa.free(order);
        try res_mod.kahn_topo_order(self.gpa, spans.items, deps.items, order);
        const root_loc = self.loc_of(node);
        const root_orig = ana.frozen_origin(&self.res, node, env_ref, .cur);
        var acc = root;
        var k = order.len;
        while (k > 0) {
            k -= 1;
            const it = self.frozen_lets.items[order[k]];
            assert(it.val_expr != invalid);
            acc = try self.ir.emit(self.gpa, .let_bind, it.sym, it.val_expr, acc, root_loc);
            try ana.record_origin(self, acc, root_orig);
        }
        return acc;
    }

    pub fn add_group(
        self: *Desugar,
        kind: core_ir.PinsKind,
        name: StrId,
        node: NodeId,
        env_ref: u32,
    ) DesugarError!void {
        assert(node != invalid);
        assert(env_ref != invalid);
        assert(!self.frozen_lets_active);
        self.frozen_lets_active = true;
        defer {
            self.frozen_lets_active = false;
            self.frozen_let_map.clearRetainingCapacity();
            self.frozen_lets.clearRetainingCapacity();
        }
        const raw = try self.run_expr(node, env_ref, .cur);
        const root = if (self.frozen_lets.items.len > 0)
            try self.wrap_frozen_lets(raw, node, env_ref)
        else
            raw;
        const gid: core_ir.GroupId = @intCast(self.groups.items.len);
        try self.groups.append(self.gpa, .{
            .id = gid,
            .kind = kind,
            .name = name,
            .root = root,
        });
    }
};

pub fn desugar_model(
    gpa: std.mem.Allocator,
    env: *const eval.ModelEnv,
) DesugarError!core_ir.CoreModel {
    return desugar_model_opts(gpa, env, .{});
}

pub fn desugar_exprs(
    gpa: std.mem.Allocator,
    env: *const eval.ModelEnv,
    extra: []const ExtraExpr,
) DesugarError!core_ir.CoreModel {
    assert(env.frozen);
    assert(extra.len > 0);
    return desugar_model_opts(gpa, env, .{ .extra = extra });
}

pub fn desugar_model_opts(
    gpa: std.mem.Allocator,
    env: *const eval.ModelEnv,
    opts: DesugarOpts,
) DesugarError!core_ir.CoreModel {
    assert(env.frozen);
    assert(env.cells.items.len >= env.cells_frozen);
    var d: Desugar = .{
        .gpa = gpa,
        .env = env,
        .res = res_mod.ResCtx.init(gpa, env),
        .ir = try core_ir.CoreIrBuilder.init(gpa),
        .opts = opts,
    };
    defer d.deinit();
    d.ir.const_pool = core_ir_const.init_const_pool(gpa, env.strings) catch |e| {
        return if (e == error.OutOfMemory) error.OutOfMemory else error.Unsupported;
    };
    if (opts.extra.len > 0) {
        try forms.collect_extra(&d, opts.extra);
    } else {
        try ana.collect_groups(&d, env);
        if (opts.include_assumes) try d.collect_assumes();
    }
    try d.drain_defs();
    try ana.pad_origins(&d);
    const vc: u16 = @intCast(env.vars.items.len);
    var model: core_ir.CoreModel = .{
        .any_shadowed_ops = env.any_shadowed_ops,
        .check_deadlock = env.check_deadlock,
        .has_next = env.has_next,
        .var_count = vc,
    };
    errdefer model.deinit(gpa);
    model.var_names = try gpa.dupe(StrId, env.vars.items);
    model.var_doms = try gpa.alloc(core_ir.DomId, vc);
    @memset(model.var_doms, core_ir.DomStore.top_id);
    const n_acts = if (opts.use_next_root and env.next_root != null) 1 else env.actions.items.len;
    model.action_dirty_inv = try gpa.alloc(u64, n_acts);
    @memset(model.action_dirty_inv, 0);
    model.groups = try d.groups.toOwnedSlice(gpa);
    model.defs = try d.defs.toOwnedSlice(gpa);
    try ana.pad_origins(&d);
    model.ir = try d.ir.finalize(gpa);
    try ana.analyze_model(gpa, &model);
    model.verify_invariants();
    return model;
}
