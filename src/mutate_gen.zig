//! Mutant site generation: walks Next/actions/fairness and emits exact-span mutants.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const mem_util = @import("mem_util.zig");
const mt = @import("mutate_types.zig");
const source = @import("mutate_source.zig");
const spec_mod = @import("mutate_spec.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const invalid_id = ast.invalid_id;
const mutants_hard_cap = mt.mutants_hard_cap;
const walk_steps_max = mt.walk_steps_max;
const walk_opts = mt.walk_opts;
const MutationKind = mt.MutationKind;
const MutantSite = mt.MutantSite;
const ByteSpan = source.ByteSpan;
const find_op_token_between = source.find_op_token_between;
const splice_source = source.splice_source;
const wrap_expr_preserving_cols = source.wrap_expr_preserving_cols;
const compact_snippet = source.compact_snippet;
const LoadedSpec = spec_mod.LoadedSpec;
const SpecRoles = spec_mod.SpecRoles;
const expr_is_action = spec_mod.expr_is_action;

const GenCtx = struct {
    gpa: Allocator,
    spec: *const LoadedSpec,
    roles: *const SpecRoles,
    sites: *std.ArrayList(MutantSite),
    seen: std.StringHashMapUnmanaged(void) = .empty,
    scratch_work: std.ArrayList(NodeId) = .empty,

    fn deinit(self: *GenCtx) void {
        assert(self.sites.items.len <= mutants_hard_cap);
        assert(self.seen.count() <= mutants_hard_cap);
        var it = self.seen.keyIterator();
        while (it.next()) |k| self.gpa.free(k.*);
        mem_util.deinit_fields(self, self.gpa);
    }

    /// Whether the expression at `nid` mentions an action operator or primed variable.
    fn is_action(self: *GenCtx, nid: NodeId) !bool {
        assert(nid < self.spec.store.nodes.items.len);
        assert(self.scratch_work.items.len <= walk_steps_max);
        const store = &self.spec.store;
        return expr_is_action(self.gpa, store, nid, &self.roles.action_ops, &self.scratch_work);
    }

    /// Adds a site that replaces all of node `nid`'s source with `repl` (also the mutated text).
    fn add_node_site(
        self: *GenCtx,
        kind: MutationKind,
        nid: NodeId,
        mod_idx: u32,
        def_name: []const u8,
        repl: []const u8,
    ) !void {
        assert(nid < self.spec.store.nodes.items.len);
        assert(mod_idx < self.spec.sources.items.len);
        const loc = self.spec.store.loc_of(nid);
        const span = self.spec.indices.items[mod_idx].span_of(loc) orelse return;
        const raw = self.spec.sources.items[mod_idx].bytes[span.start..span.end];
        const col = loc.col_start;
        try self.add_site(kind, mod_idx, def_name, loc.line_start, col, span, repl, raw, repl);
    }

    fn add_site(
        self: *GenCtx,
        kind: MutationKind,
        mod_idx: u32,
        def_name: []const u8,
        line: u32,
        col: u32,
        span: ByteSpan,
        repl: []const u8,
        before_raw: []const u8,
        after_raw: []const u8,
    ) !void {
        assert(mod_idx < self.spec.sources.items.len);
        assert(span.start <= span.end);
        if (self.sites.items.len >= mutants_hard_cap) return;
        if (repl.len == 0) return;
        const src = self.spec.sources.items[mod_idx].bytes;
        if (span.end > src.len) return;
        if (std.mem.eql(u8, src[span.start..span.end], repl)) return;
        const key = try std.fmt.allocPrint(
            self.gpa,
            "{d}:{d}:{d}:{s}",
            .{ mod_idx, span.start, span.end, repl },
        );
        if (self.seen.contains(key)) {
            self.gpa.free(key);
            return;
        }
        try self.seen.put(self.gpa, key, {});
        const site = try make_site(
            self.gpa,
            @intCast(self.sites.items.len),
            kind,
            mod_idx,
            self.spec.sources.items[mod_idx].name,
            def_name,
            line,
            col,
            span,
            repl,
            before_raw,
            after_raw,
        );
        errdefer {
            var tmp = site;
            tmp.deinit(self.gpa);
        }
        try self.sites.append(self.gpa, site);
    }
};

fn make_site(
    gpa: Allocator,
    id: u32,
    kind: MutationKind,
    mod_idx: u32,
    file_name: []const u8,
    def_name: []const u8,
    line: u32,
    col: u32,
    span: ByteSpan,
    repl: []const u8,
    before_raw: []const u8,
    after_raw: []const u8,
) !MutantSite {
    assert(span.start <= span.end);
    assert(repl.len > 0);
    const fn_copy = try gpa.dupe(u8, file_name);
    errdefer gpa.free(fn_copy);
    const dn_copy = try gpa.dupe(u8, def_name);
    errdefer gpa.free(dn_copy);
    const rp_copy = try gpa.dupe(u8, repl);
    errdefer gpa.free(rp_copy);
    const bef = try compact_snippet(gpa, before_raw);
    errdefer gpa.free(bef);
    const aft = try compact_snippet(gpa, after_raw);
    errdefer gpa.free(aft);
    return .{
        .id = id,
        .kind = kind,
        .module_index = mod_idx,
        .file_name = fn_copy,
        .def_name = dn_copy,
        .line = line,
        .col = col,
        .byte_start = span.start,
        .byte_end = span.end,
        .replacement = rp_copy,
        .before_snippet = bef,
        .after_snippet = aft,
    };
}

/// Generates all syntactically valid AST/source-span mutants for `spec` (zero recursion).
pub fn generate_mutants(
    gpa: Allocator,
    spec: *const LoadedSpec,
    roles: *const SpecRoles,
) !std.ArrayList(MutantSite) {
    assert(spec.root < spec.store.modules.items.len);
    assert(spec.sources.items.len >= 1);
    var sites: std.ArrayList(MutantSite) = .empty;
    errdefer {
        for (sites.items) |*s| s.deinit(gpa);
        sites.deinit(gpa);
    }
    var ctx: GenCtx = .{ .gpa = gpa, .spec = spec, .roles = roles, .sites = &sites };
    defer ctx.deinit();

    if (roles.next_disjuncts.items.len >= 2) {
        try emit_disjunct_drops(&ctx, roles.next_disjuncts.items);
    }
    var visited_nodes: std.AutoHashMapUnmanaged(NodeId, void) = .empty;
    defer visited_nodes.deinit(gpa);
    for (roles.action_defs.items) |did| {
        const def = spec.store.defs.items[did];
        if (def.body == invalid_id) continue;
        const dname = spec.strings.get(def.name);
        try walk_action_expr(&ctx, def.body, dname, &visited_nodes);
    }
    if (roles.next_node != invalid_id and !visited_nodes.contains(roles.next_node)) {
        try walk_action_expr(&ctx, roles.next_node, "Next", &visited_nodes);
    }
    if (spec.cfg.properties.items.len > 0) {
        try emit_fairness_mutants(&ctx, roles.fairness_nodes.items);
    }
    return sites;
}

fn emit_disjunct_drops(ctx: *GenCtx, disjuncts: []const NodeId) !void {
    assert(disjuncts.len >= 2);
    assert(ctx.spec.sources.items.len >= 1);
    for (disjuncts) |nid| {
        const expr = ctx.spec.store.node(nid);
        if (expr == .bool_lit) continue;
        if (expr == .op and expr.op.kind == .unchanged) continue;
        const mod_idx = ctx.spec.module_index_for_loc(ctx.spec.store.loc_of(nid)) orelse continue;
        try ctx.add_node_site(.action_drop, nid, mod_idx, "Next", "FALSE");
    }
}

fn emit_fairness_mutants(ctx: *GenCtx, fairness_nodes: []const NodeId) !void {
    assert(ctx.spec.cfg.properties.items.len > 0);
    assert(ctx.spec.sources.items.len >= 1);
    for (fairness_nodes) |nid| {
        const expr = ctx.spec.store.node(nid);
        if (expr != .op) continue;
        const loc = ctx.spec.store.loc_of(nid);
        const mod_idx = ctx.spec.module_index_for_loc(loc) orelse continue;
        const idx = &ctx.spec.indices.items[mod_idx];
        const span = idx.span_of(loc) orelse continue;
        const src = ctx.spec.sources.items[mod_idx].bytes;
        const raw = src[span.start..span.end];
        if (expr.op.kind == .sf and std.mem.startsWith(u8, raw, "SF_")) {
            const after = try std.mem.concat(ctx.gpa, u8, &.{ "WF_", raw[3..] });
            defer ctx.gpa.free(after);
            try ctx.add_site(
                .fairness_weaken,
                mod_idx,
                "Spec",
                loc.line_start,
                loc.col_start,
                .{ .start = span.start, .end = span.start + 3 },
                "WF_",
                raw,
                after,
            );
        } else if (expr.op.kind == .wf) {
            try ctx.add_node_site(.fairness_weaken, nid, mod_idx, "Spec", "TRUE");
        }
    }
}

fn walk_action_expr(
    ctx: *GenCtx,
    root: NodeId,
    def_name: []const u8,
    visited: *std.AutoHashMapUnmanaged(NodeId, void),
) !void {
    assert(root < ctx.spec.store.nodes.items.len);
    assert(def_name.len > 0);
    var stack: std.ArrayList(NodeId) = .empty;
    defer stack.deinit(ctx.gpa);
    try stack.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (stack.pop()) |nid| {
        if (steps >= walk_steps_max or ctx.sites.items.len >= mutants_hard_cap) break;
        steps += 1;
        if (visited.contains(nid)) continue;
        try visited.put(ctx.gpa, nid, {});
        try emit_node_mutants(ctx, nid, def_name);
        try ast_kids.push_children_list(&ctx.spec.store, ctx.gpa, &stack, nid, walk_opts);
    }
}

fn emit_node_mutants(ctx: *GenCtx, nid: NodeId, def_name: []const u8) !void {
    assert(nid < ctx.spec.store.nodes.items.len);
    assert(def_name.len > 0);
    const expr = ctx.spec.store.node(nid);
    const loc = ctx.spec.store.loc_of(nid);
    const mod_idx = ctx.spec.module_index_for_loc(loc) orelse return;
    switch (expr) {
        .op => |op| switch (op.kind) {
            .lt, .le, .gt, .ge, .eq, .ne => try emit_rel_or_update(ctx, nid, op, mod_idx, def_name),
            .in_set => try emit_primed_in_set(ctx, nid, op.args, mod_idx, def_name),
            .and_op, .or_op => try emit_bool_binary(ctx, op, mod_idx, def_name),
            .conj_list => try emit_conj_list_guards(ctx, op.args, mod_idx, def_name),
            .add, .sub => try emit_arith_mutants(ctx, nid, op, mod_idx, def_name),
            else => {},
        },
        .if_expr => |ie| try emit_guard_negation(ctx, ie.cond, mod_idx, def_name),
        else => {},
    }
}

fn primed_var_name(spec: *const LoadedSpec, roles: *const SpecRoles, nid: NodeId) ?[]const u8 {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.root < spec.store.modules.items.len);
    const expr = spec.store.node(nid);
    if (expr != .op or expr.op.kind != .prime) return null;
    const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, expr.op.args);
    if (args.len != 1) return null;
    const inner = spec.store.node(args[0]);
    if (inner != .ident or inner.ident.module_alias != invalid_id) return null;
    if (!roles.mod_vars.contains(inner.ident.name)) return null;
    return spec.strings.get(inner.ident.name);
}

fn is_same_var_ident(spec: *const LoadedSpec, nid: NodeId, var_name: []const u8) bool {
    assert(nid < spec.store.nodes.items.len);
    assert(var_name.len > 0);
    const e = spec.store.node(nid);
    if (e != .ident or e.ident.module_alias != invalid_id) return false;
    return std.mem.eql(u8, spec.strings.get(e.ident.name), var_name);
}

fn emit_rel_or_update(
    ctx: *GenCtx,
    nid: NodeId,
    op: anytype,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(def_name.len > 0);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, op.args);
    if (args.len != 2) return;
    if (op.kind == .eq) {
        const pv = primed_var_name(ctx.spec, ctx.roles, args[0]) orelse
            primed_var_name(ctx.spec, ctx.roles, args[1]);
        if (pv) |vname| {
            const other = if (primed_var_name(ctx.spec, ctx.roles, args[0]) != null)
                args[1]
            else
                args[0];
            if (!is_same_var_ident(ctx.spec, other, vname)) {
                try emit_unchanged_repl(ctx, nid, vname, mod_idx, def_name);
            }
            return;
        }
    }
    const lhs_act = try ctx.is_action(args[0]);
    const rhs_act = try ctx.is_action(args[1]);
    if ((op.kind == .eq or op.kind == .ne) and (lhs_act or rhs_act)) return;
    const pair: [2][]const u8 = switch (op.kind) {
        .lt => .{ "<", "<=" },
        .le => .{ "<=", "<" },
        .gt => .{ ">", ">=" },
        .ge => .{ ">=", ">" },
        .eq => .{ "=", "/=" },
        .ne => .{ "/=", "=" },
        else => return,
    };
    try emit_binary_op_swap(ctx, nid, args[0], args[1], mod_idx, def_name, .relational_flip, pair);
}

fn emit_primed_in_set(
    ctx: *GenCtx,
    nid: NodeId,
    args_range: ast.RangeSlice,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(def_name.len > 0);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, args_range);
    if (args.len != 2) return;
    const vname = primed_var_name(ctx.spec, ctx.roles, args[0]) orelse return;
    try emit_unchanged_repl(ctx, nid, vname, mod_idx, def_name);
}

fn emit_unchanged_repl(
    ctx: *GenCtx,
    nid: NodeId,
    var_name: []const u8,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(var_name.len > 0);
    assert(mod_idx < ctx.spec.sources.items.len);
    const repl = try std.mem.concat(ctx.gpa, u8, &.{ "(UNCHANGED ", var_name, ")" });
    defer ctx.gpa.free(repl);
    try ctx.add_node_site(.update_omit, nid, mod_idx, def_name, repl);
}

fn emit_binary_op_swap(
    ctx: *GenCtx,
    nid: NodeId,
    lhs: NodeId,
    rhs: NodeId,
    mod_idx: u32,
    def_name: []const u8,
    kind: MutationKind,
    pair: [2][]const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(pair[0].len > 0);
    assert(pair[1].len > 0);
    const idx = &ctx.spec.indices.items[mod_idx];
    const toks = ctx.spec.token_lists.items[mod_idx];
    const op_span = find_op_token_between(
        toks,
        idx,
        ctx.spec.store.loc_of(lhs),
        ctx.spec.store.loc_of(rhs),
        pair[0],
    ) orelse return;
    const expr_loc = ctx.spec.store.loc_of(nid);
    const expr_span = idx.span_of(expr_loc) orelse return;
    const src = ctx.spec.sources.items[mod_idx].bytes;
    if (op_span.start < expr_span.start or op_span.end > expr_span.end) return;
    const before_raw = src[expr_span.start..expr_span.end];
    const rel_s = op_span.start - expr_span.start;
    const rel_e = op_span.end - expr_span.start;
    const after_raw = try splice_source(ctx.gpa, before_raw, rel_s, rel_e, pair[1]);
    defer ctx.gpa.free(after_raw);
    const pos = idx.line_col_of(op_span.start);
    try ctx.add_site(
        kind,
        mod_idx,
        def_name,
        pos.line,
        pos.col,
        op_span,
        pair[1],
        before_raw,
        after_raw,
    );
}

fn emit_bool_binary(ctx: *GenCtx, op: anytype, mod_idx: u32, def_name: []const u8) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(op.kind == .and_op or op.kind == .or_op);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, op.args);
    if (args.len != 2) return;
    const l_act = try ctx.is_action(args[0]);
    const r_act = try ctx.is_action(args[1]);
    if (!l_act and !r_act) {
        const pair: [2][]const u8 = if (op.kind == .and_op)
            .{ "/\\", "\\/" }
        else
            .{ "\\/", "/\\" };
        const idx = &ctx.spec.indices.items[mod_idx];
        const op_span = find_op_token_between(
            ctx.spec.token_lists.items[mod_idx],
            idx,
            ctx.spec.store.loc_of(args[0]),
            ctx.spec.store.loc_of(args[1]),
            pair[0],
        );
        if (op_span) |sp| {
            const pos = idx.line_col_of(sp.start);
            try ctx.add_site(
                .boolean_flip,
                mod_idx,
                def_name,
                pos.line,
                pos.col,
                sp,
                pair[1],
                pair[0],
                pair[1],
            );
        }
    }
    if (op.kind == .and_op) {
        if (!l_act) try emit_guard_drop_and_neg(ctx, args[0], mod_idx, def_name);
        if (!r_act) try emit_guard_drop_and_neg(ctx, args[1], mod_idx, def_name);
    }
}

fn emit_conj_list_guards(
    ctx: *GenCtx,
    args_range: ast.RangeSlice,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(def_name.len > 0);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, args_range);
    for (args) |arg| {
        const act = try ctx.is_action(arg);
        if (!act) try emit_guard_drop_and_neg(ctx, arg, mod_idx, def_name);
    }
}

fn emit_guard_drop_and_neg(ctx: *GenCtx, nid: NodeId, mod_idx: u32, def_name: []const u8) !void {
    assert(nid < ctx.spec.store.nodes.items.len);
    assert(mod_idx < ctx.spec.sources.items.len);
    const expr = ctx.spec.store.node(nid);
    if (expr == .bool_lit) return;
    try ctx.add_node_site(.guard_drop, nid, mod_idx, def_name, "TRUE");
    try emit_guard_negation(ctx, nid, mod_idx, def_name);
}

fn emit_guard_negation(ctx: *GenCtx, nid: NodeId, mod_idx: u32, def_name: []const u8) !void {
    assert(nid < ctx.spec.store.nodes.items.len);
    assert(mod_idx < ctx.spec.sources.items.len);
    const expr = ctx.spec.store.node(nid);
    if (expr == .bool_lit) return;
    if (try ctx.is_action(nid)) return;
    const loc = ctx.spec.store.loc_of(nid);
    const span = ctx.spec.indices.items[mod_idx].span_of(loc) orelse return;
    const raw = ctx.spec.sources.items[mod_idx].bytes[span.start..span.end];
    const repl = try wrap_expr_preserving_cols(ctx.gpa, "~(", raw, ")", loc);
    defer ctx.gpa.free(repl);
    try ctx.add_site(
        .guard_negate,
        mod_idx,
        def_name,
        loc.line_start,
        loc.col_start,
        span,
        repl,
        raw,
        repl,
    );
}

fn emit_arith_mutants(
    ctx: *GenCtx,
    nid: NodeId,
    op: anytype,
    mod_idx: u32,
    def_name: []const u8,
) !void {
    assert(mod_idx < ctx.spec.sources.items.len);
    assert(op.kind == .add or op.kind == .sub);
    const args = ast.AstStore.get_slice(NodeId, &ctx.spec.store.node_ids, op.args);
    if (args.len != 2) return;
    const pair: [2][]const u8 = if (op.kind == .add) .{ "+", "-" } else .{ "-", "+" };
    try emit_binary_op_swap(ctx, nid, args[0], args[1], mod_idx, def_name, .arith_flip, pair);
    const lit_node: ?NodeId = switch (ctx.spec.store.node(args[1])) {
        .int_lit => |v| if (v != 0) args[1] else null,
        else => switch (ctx.spec.store.node(args[0])) {
            .int_lit => |v| if (v != 0) args[0] else null,
            else => null,
        },
    };
    const target = lit_node orelse return;
    const idx = &ctx.spec.indices.items[mod_idx];
    const lit_loc = ctx.spec.store.loc_of(target);
    const lit_span = idx.span_of(lit_loc) orelse return;
    const expr_span = idx.span_of(ctx.spec.store.loc_of(nid)) orelse return;
    const src = ctx.spec.sources.items[mod_idx].bytes;
    if (lit_span.start < expr_span.start or lit_span.end > expr_span.end) return;
    const before_raw = src[expr_span.start..expr_span.end];
    const after_raw = try splice_source(
        ctx.gpa,
        before_raw,
        lit_span.start - expr_span.start,
        lit_span.end - expr_span.start,
        "0",
    );
    defer ctx.gpa.free(after_raw);
    try ctx.add_site(
        .arith_zero,
        mod_idx,
        def_name,
        lit_loc.line_start,
        lit_loc.col_start,
        lit_span,
        "0",
        before_raw,
        after_raw,
    );
}
