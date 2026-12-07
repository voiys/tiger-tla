//! Iterative (zero-recursion) AST semantic analysis for tiger-tla LSP:
//! arity checking, action missing-prime/UNCHANGED detection, and bound-variable scope extraction.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lsp_catalog = @import("lsp_catalog.zig");
const lsp_text = @import("lsp_text.zig");

const none = ast.invalid_id;
const ByteSpan = lsp_text.ByteSpan;
const max_stack: usize = 4096;
const max_vars_tracked: usize = 64;

pub const AstDiagKind = enum(u8) {
    arity_mismatch,
    missing_unchanged,
};

pub const AstDiag = struct {
    kind: AstDiagKind,
    span: ByteSpan,
    def_idx: u32,
    message: []const u8,
    fix_data: []const u8,
};

pub const BoundSpan = struct {
    name: []const u8,
    span: ByteSpan,
    def_idx: u32,
};

pub const DefMeta = struct {
    name: []const u8,
    name_span: ByteSpan,
    full_span: ByteSpan,
    arity: u8,
};

pub const CheckInput = struct {
    source: []const u8,
    line_index: *const lsp_text.LineIndex,
    pool: *const intern.StringPool,
    store: *const ast.AstStore,
    mod_id: ast.ModuleId,
    extends: []const []const u8,
    var_names: []const []const u8,
    const_names: []const []const u8,
    const_arities: []const u8,
    def_metas: []const DefMeta,
    line_offset: u32 = 0,
    catalog: *lsp_catalog.ModuleCatalog,
    skip_unchanged: bool = false,
};

pub fn run_ast_checks(
    a: std.mem.Allocator,
    input: *const CheckInput,
    diags: *std.ArrayList(AstDiag),
    bounds: *std.ArrayList(BoundSpan),
) !void {
    assert(input.mod_id < input.store.modules.items.len);
    assert(input.const_names.len == input.const_arities.len);
    try check_arities_and_bounds(a, input, diags, bounds);
    if (!input.skip_unchanged and input.var_names.len >= 2) {
        try check_missing_unchanged(a, input, diags);
    }
}

fn loc_to_span(
    input: *const CheckInput,
    loc: ast.SrcLoc,
) ByteSpan {
    assert(input.line_index.starts.items.len >= 1);
    assert(input.source.len <= lsp_text.max_doc_bytes);
    if (loc.line_start == 0) return .{ .start = 0, .end = 0 };
    const l1 = if (loc.line_start > 1 and input.line_offset > 0)
        loc.line_start - 1 + input.line_offset
    else
        loc.line_start + input.line_offset;
    const l2 = if (loc.line_end > 1 and input.line_offset > 0)
        loc.line_end - 1 + input.line_offset
    else
        loc.line_end + input.line_offset;
    const s = input.line_index.tlc_to_byte(input.source, l1, loc.col_start);
    const e_col = if (loc.col_end >= loc.col_start) loc.col_end + 1 else loc.col_start + 1;
    const e = input.line_index.tlc_to_byte(input.source, l2, e_col);
    return lsp_text.clamp_span(.{ .start = s, .end = @max(s, e) }, @intCast(input.source.len));
}

fn find_def_meta(metas: []const DefMeta, name: []const u8) ?u32 {
    assert(name.len > 0);
    assert(metas.len <= 100_000);
    for (metas, 0..) |m, idx| {
        if (std.mem.eql(u8, m.name, name)) return @intCast(idx);
    }
    return null;
}

fn is_ident_name(name: []const u8) bool {
    assert(name.len <= lsp_text.max_doc_bytes);
    if (name.len == 0) return false;
    assert(name.len > 0);
    return std.ascii.isAlphabetic(name[0]) or name[0] == '_';
}

const ArityLookup = struct {
    found: bool = false,
    expected: u8 = 0,
    is_param_unknown: bool = false,
};

fn lookup_arity(
    input: *const CheckInput,
    def_node: ast.DefNode,
    name: []const u8,
) !ArityLookup {
    assert(name.len > 0);
    assert(input.const_names.len == input.const_arities.len);
    const pslice = ast.AstStore.get_slice(ast.Param, &input.store.params, def_node.params);
    for (pslice) |p| {
        if (std.mem.eql(u8, input.pool.get(p.name), name)) {
            if (p.arity > 0) return .{ .found = true, .expected = p.arity };
            return .{ .is_param_unknown = true };
        }
    }
    for (input.def_metas) |m| {
        if (std.mem.eql(u8, m.name, name)) return .{ .found = true, .expected = m.arity };
    }
    for (input.const_names, input.const_arities) |cname, carity| {
        if (std.mem.eql(u8, cname, name)) return .{ .found = true, .expected = carity };
    }
    if (try input.catalog.lookup_in_extends(input.extends, name)) |ext_op| {
        return .{ .found = true, .expected = ext_op.arity };
    }
    return .{};
}

fn check_arities_and_bounds(
    a: std.mem.Allocator,
    input: *const CheckInput,
    diags: *std.ArrayList(AstDiag),
    bounds: *std.ArrayList(BoundSpan),
) !void {
    const mod = input.store.modules.items[input.mod_id];
    const def_ids = ast.AstStore.get_slice(ast.DefId, &input.store.def_ids, mod.defs);
    assert(input.mod_id < input.store.modules.items.len);
    assert(def_ids.len <= input.store.defs.items.len);
    var work: std.ArrayList(ast.NodeId) = .empty;
    defer work.deinit(a);
    var let_names: std.ArrayList([]const u8) = .empty;
    defer let_names.deinit(a);
    for (def_ids) |did| {
        const d = input.store.defs.items[did];
        if (d.body == none) continue;
        const dname = input.pool.get(d.name);
        const meta_idx = find_def_meta(input.def_metas, dname) orelse 0;
        work.clearRetainingCapacity();
        let_names.clearRetainingCapacity();
        try work.append(a, d.body);
        try walk_def_exprs(a, input, d, meta_idx, &work, &let_names, diags, bounds);
    }
}

fn walk_def_exprs(
    a: std.mem.Allocator,
    input: *const CheckInput,
    d: ast.DefNode,
    meta_idx: u32,
    work: *std.ArrayList(ast.NodeId),
    let_names: *std.ArrayList([]const u8),
    diags: *std.ArrayList(AstDiag),
    bounds: *std.ArrayList(BoundSpan),
) !void {
    assert(work.items.len == 1);
    assert(input.store.nodes.items.len == input.store.locs.items.len);
    var steps: usize = 0;
    while (work.pop()) |nid| {
        if (nid == none or nid >= input.store.nodes.items.len) continue;
        steps += 1;
        if (steps > max_stack * 4) break;
        const expr = input.store.node(nid);
        switch (expr) {
            .apply => |ap| {
                try check_apply_arity(a, input, d, meta_idx, nid, ap, let_names.items, diags);
                try push_slice_nodes(a, work, input.store, ap.args);
            },
            .let_in => |li| try push_let_children(a, input, li, work, let_names),
            .quant, .choose, .set_filter, .set_map, .fcn_def => {
                try walk_bound_expr(a, input, nid, meta_idx, expr, work, bounds);
            },
            else => try push_other_children(a, input.store, expr, work),
        }
    }
}

fn check_apply_arity(
    a: std.mem.Allocator,
    input: *const CheckInput,
    d: ast.DefNode,
    meta_idx: u32,
    nid: ast.NodeId,
    ap: anytype,
    let_names: []const []const u8,
    diags: *std.ArrayList(AstDiag),
) !void {
    assert(nid < input.store.nodes.items.len);
    assert(ap.op_name != none);
    if (ap.module_alias != none) return;
    const op_name = input.pool.get(ap.op_name);
    if (!is_ident_name(op_name)) return;
    for (let_names) |ln| {
        if (std.mem.eql(u8, ln, op_name)) return;
    }
    const res = try lookup_arity(input, d, op_name);
    if (!res.found or res.is_param_unknown) return;
    if (res.expected == ap.args.len) return;
    const msg = try std.fmt.allocPrint(
        a,
        "Operator '{s}' expects {d} argument(s), got {d}",
        .{ op_name, res.expected, ap.args.len },
    );
    const fix = try std.fmt.allocPrint(a, "{d}:{d}", .{ res.expected, ap.args.len });
    try diags.append(a, .{
        .kind = .arity_mismatch,
        .span = loc_to_span(input, input.store.loc_of(nid)),
        .def_idx = meta_idx,
        .message = msg,
        .fix_data = fix,
    });
}

fn push_slice_nodes(
    a: std.mem.Allocator,
    work: *std.ArrayList(ast.NodeId),
    store: *const ast.AstStore,
    range: ast.RangeSlice,
) !void {
    assert(work.items.len <= max_stack * 4);
    assert(range.start <= store.node_ids.items.len);
    const ids = ast.AstStore.get_slice(ast.NodeId, &store.node_ids, range);
    if (work.items.len + ids.len > max_stack) return;
    try work.appendSlice(a, ids);
}

fn push_let_children(
    a: std.mem.Allocator,
    input: *const CheckInput,
    li: anytype,
    work: *std.ArrayList(ast.NodeId),
    let_names: *std.ArrayList([]const u8),
) !void {
    assert(work.items.len <= max_stack * 4);
    assert(li.defs.start <= input.store.def_ids.items.len);
    const ldefs = ast.AstStore.get_slice(ast.DefId, &input.store.def_ids, li.defs);
    for (ldefs) |ldid| {
        const ld = input.store.defs.items[ldid];
        try let_names.append(a, input.pool.get(ld.name));
        if (ld.body != none and work.items.len < max_stack) try work.append(a, ld.body);
    }
    if (li.body != none and work.items.len < max_stack) try work.append(a, li.body);
}

fn record_bound(
    a: std.mem.Allocator,
    input: *const CheckInput,
    nid: ast.NodeId,
    meta_idx: u32,
    b: ast.Bound,
    bounds: *std.ArrayList(BoundSpan),
) !void {
    assert(nid < input.store.nodes.items.len);
    assert(b.names.start <= input.store.str_ids.items.len);
    const span = loc_to_span(input, input.store.loc_of(nid));
    const names = ast.AstStore.get_slice(ast.StrId, &input.store.str_ids, b.names);
    for (names) |sid| {
        const nm = try a.dupe(u8, input.pool.get(sid));
        try bounds.append(a, .{ .name = nm, .span = span, .def_idx = meta_idx });
    }
}

fn walk_bound_expr(
    a: std.mem.Allocator,
    input: *const CheckInput,
    nid: ast.NodeId,
    meta_idx: u32,
    expr: ast.Expr,
    work: *std.ArrayList(ast.NodeId),
    bounds: *std.ArrayList(BoundSpan),
) !void {
    assert(nid < input.store.nodes.items.len);
    assert(work.items.len <= max_stack * 4);
    switch (expr) {
        .quant => |q| try push_bound_expr(a, input, nid, meta_idx, q.bounds, q.body, work, bounds),
        .choose => |c| try push_single_bound(
            a,
            input,
            nid,
            meta_idx,
            c.bound,
            c.body,
            work,
            bounds,
        ),
        .set_filter => |s| try push_single_bound(
            a,
            input,
            nid,
            meta_idx,
            s.bound,
            s.pred,
            work,
            bounds,
        ),
        .set_map => |m| try push_bound_expr(
            a,
            input,
            nid,
            meta_idx,
            m.bounds,
            m.elem,
            work,
            bounds,
        ),
        .fcn_def => |f| try push_bound_expr(
            a,
            input,
            nid,
            meta_idx,
            f.bounds,
            f.body,
            work,
            bounds,
        ),
        else => {},
    }
}

fn push_single_bound(
    a: std.mem.Allocator,
    input: *const CheckInput,
    nid: ast.NodeId,
    meta_idx: u32,
    b: ast.Bound,
    body: ast.NodeId,
    work: *std.ArrayList(ast.NodeId),
    bounds: *std.ArrayList(BoundSpan),
) !void {
    assert(nid < input.store.nodes.items.len);
    assert(work.items.len <= max_stack * 4);
    try record_bound(a, input, nid, meta_idx, b, bounds);
    if (b.set_node != none and work.items.len < max_stack) try work.append(a, b.set_node);
    if (body != none and work.items.len < max_stack) try work.append(a, body);
}

fn push_bound_expr(
    a: std.mem.Allocator,
    input: *const CheckInput,
    nid: ast.NodeId,
    meta_idx: u32,
    brange: ast.RangeSlice,
    body: ast.NodeId,
    work: *std.ArrayList(ast.NodeId),
    bounds: *std.ArrayList(BoundSpan),
) !void {
    assert(nid < input.store.nodes.items.len);
    assert(brange.start <= input.store.bounds.items.len);
    const bs = ast.AstStore.get_slice(ast.Bound, &input.store.bounds, brange);
    for (bs) |b| {
        try record_bound(a, input, nid, meta_idx, b, bounds);
        if (b.set_node != none and work.items.len < max_stack) try work.append(a, b.set_node);
    }
    if (body != none and work.items.len < max_stack) try work.append(a, body);
}

fn push_other_children(
    a: std.mem.Allocator,
    store: *const ast.AstStore,
    expr: ast.Expr,
    work: *std.ArrayList(ast.NodeId),
) !void {
    assert(work.items.len <= max_stack * 4);
    assert(store.nodes.items.len == store.locs.items.len);
    switch (expr) {
        .op => |o| try push_slice_nodes(a, work, store, o.args),
        .apply_expr => |ae| {
            if (work.items.len < max_stack) try work.append(a, ae.callee);
            try push_slice_nodes(a, work, store, ae.args);
        },
        .fcn_apply => |fa| {
            if (work.items.len < max_stack) try work.append(a, fa.fcn);
            try push_slice_nodes(a, work, store, fa.args);
        },
        .field_access => |fa| if (work.items.len < max_stack) try work.append(a, fa.rec),
        .if_expr => |ie| {
            if (work.items.len + 3 <= max_stack) {
                try work.appendSlice(a, &.{ ie.cond, ie.then_br, ie.else_br });
            }
        },
        .case_expr => |ce| {
            const arms = ast.AstStore.get_slice(ast.CaseArm, &store.case_arms, ce.arms);
            for (arms) |arm| {
                if (work.items.len + 2 <= max_stack) {
                    try work.appendSlice(a, &.{ arm.guard, arm.body });
                }
            }
            if (ce.other != none and work.items.len < max_stack) try work.append(a, ce.other);
        },
        .record, .record_set => |r| {
            const fields = ast.AstStore.get_slice(ast.FieldNode, &store.field_nodes, r);
            for (fields) |f| {
                if (work.items.len < max_stack) try work.append(a, f.node);
            }
        },
        .except => |ex| {
            if (work.items.len < max_stack) try work.append(a, ex.base);
            const ups = ast.AstStore.get_slice(
                ast.ExceptUpdate,
                &store.except_updates,
                ex.updates,
            );
            for (ups) |u| {
                if (work.items.len < max_stack) try work.append(a, u.value);
                const elems = ast.AstStore.get_slice(
                    ast.ExceptPathElem,
                    &store.except_paths,
                    u.path,
                );
                for (elems) |el| {
                    if (!el.is_field and el.key_node != none and work.items.len < max_stack) {
                        try work.append(a, el.key_node);
                    }
                }
            }
        },
        .lambda => |l| if (work.items.len < max_stack) try work.append(a, l.body),
        .temporal_quant => |tq| if (work.items.len < max_stack) try work.append(a, tq.body),
        .label => |lb| if (work.items.len < max_stack) try work.append(a, lb.body),
        .subexpr => |se| if (work.items.len < max_stack) try work.append(a, se.base),
        else => {},
    }
}

// ---- Action missing primed / UNCHANGED analysis (iterative fixpoint) ----

const ActionInfo = struct {
    has_action: bool = false,
    is_temporal: bool = false,
    covered: u64 = 0,
    is_subaction: bool = false,
    is_disj_wrapper: bool = false,
    tuple_mask: u64 = 0,
};

fn var_bit(var_names: []const []const u8, name: []const u8) u64 {
    assert(name.len > 0);
    assert(var_names.len <= max_vars_tracked);
    for (var_names, 0..) |v, idx| {
        if (std.mem.eql(u8, v, name)) return @as(u64, 1) << @intCast(idx);
    }
    return 0;
}

fn collect_var_tuple_mask(
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    root: ast.NodeId,
    var_names: []const []const u8,
    def_names: []const []const u8,
    infos: []const ActionInfo,
) u64 {
    assert(root < store.nodes.items.len);
    assert(def_names.len == infos.len);
    var stack: [128]ast.NodeId = undefined;
    var top: usize = 0;
    stack[top] = root;
    top += 1;
    var mask: u64 = 0;
    while (top > 0) {
        top -= 1;
        const nid = stack[top];
        if (nid == none or nid >= store.nodes.items.len) continue;
        switch (store.node(nid)) {
            .ident => |id| {
                const nm = pool.get(id.name);
                const bit = var_bit(var_names, nm);
                if (bit != 0) {
                    mask |= bit;
                } else {
                    for (def_names, 0..) |dn, idx| {
                        if (std.mem.eql(u8, dn, nm)) mask |= infos[idx].tuple_mask;
                    }
                }
            },
            .op => |o| {
                if (o.kind != .tuple) return 0;
                const args = ast.AstStore.get_slice(ast.NodeId, &store.node_ids, o.args);
                for (args) |arg| {
                    if (top < stack.len) {
                        stack[top] = arg;
                        top += 1;
                    }
                }
            },
            else => return 0,
        }
    }
    return mask;
}

fn extract_primed_var_bit(
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    root: ast.NodeId,
    var_names: []const []const u8,
) u64 {
    assert(root < store.nodes.items.len);
    assert(var_names.len <= max_vars_tracked);
    var cur = root;
    var depth: u32 = 0;
    while (cur != none and cur < store.nodes.items.len and depth < 64) : (depth += 1) {
        switch (store.node(cur)) {
            .ident => |id| return var_bit(var_names, pool.get(id.name)),
            .fcn_apply => |fa| cur = fa.fcn,
            .field_access => |fa| cur = fa.rec,
            else => return 0,
        }
    }
    return 0;
}

const EvalResult = struct {
    has_action: bool = false,
    is_temporal: bool = false,
    covered: u64 = 0,
    is_false_lit: bool = false,
};

const EvalFrame = struct {
    nid: ast.NodeId,
    expanded: bool = false,
    child_count: u32 = 0,
    mode: enum(u8) { conj, disj, if_branch, case_branch, other } = .other,
};

fn eval_action_body(
    a: std.mem.Allocator,
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    root: ast.NodeId,
    var_names: []const []const u8,
    def_names: []const []const u8,
    infos: []ActionInfo,
    all_mask: u64,
) !EvalResult {
    assert(root < store.nodes.items.len);
    assert(def_names.len == infos.len);
    var frames: std.ArrayList(EvalFrame) = .empty;
    defer frames.deinit(a);
    var vals: std.ArrayList(EvalResult) = .empty;
    defer vals.deinit(a);
    try frames.append(a, .{ .nid = root });
    var steps: usize = 0;
    while (frames.pop()) |fr| {
        steps += 1;
        if (steps > max_stack * 4) return .{ .covered = all_mask };
        if (fr.expanded) {
            try reduce_eval_frame(a, store, pool, fr, &vals, def_names, infos, all_mask);
            continue;
        }
        try expand_eval_frame(a, store, pool, fr.nid, var_names, def_names, infos, &frames, &vals);
    }
    return if (vals.items.len > 0) vals.items[vals.items.len - 1] else .{};
}

fn expand_eval_frame(
    a: std.mem.Allocator,
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    nid: ast.NodeId,
    var_names: []const []const u8,
    def_names: []const []const u8,
    infos: []const ActionInfo,
    frames: *std.ArrayList(EvalFrame),
    vals: *std.ArrayList(EvalResult),
) !void {
    assert(nid < store.nodes.items.len);
    assert(def_names.len == infos.len);
    const expr = store.node(nid);
    switch (expr) {
        .bool_lit => |b| try vals.append(a, .{ .is_false_lit = !b }),
        .int_lit, .str_lit, .at_val => try vals.append(a, .{}),
        .ident => |id| try vals.append(a, lookup_def_eval(pool.get(id.name), def_names, infos)),
        .apply => |ap| {
            if (ap.module_alias == none) {
                if (find_def_eval(pool.get(ap.op_name), def_names, infos)) |ev| {
                    try vals.append(a, ev);
                    return;
                }
            }
            const args = ast.AstStore.get_slice(ast.NodeId, &store.node_ids, ap.args);
            try push_eval_children(a, frames, nid, .other, args);
        },
        .op => |o| try expand_op_eval(
            a,
            store,
            pool,
            nid,
            o,
            var_names,
            def_names,
            infos,
            frames,
            vals,
        ),
        .if_expr => |ie| try push_eval_children(
            a,
            frames,
            nid,
            .if_branch,
            &.{ ie.then_br, ie.else_br },
        ),
        .case_expr => |ce| try push_case_eval(a, store, nid, ce, frames),
        .quant => |q| try push_eval_children(a, frames, nid, .other, &.{q.body}),
        .let_in => |li| try push_eval_children(a, frames, nid, .other, &.{li.body}),
        .label => |lb| try push_eval_children(a, frames, nid, .other, &.{lb.body}),
        else => try vals.append(a, .{}),
    }
}

fn find_def_eval(
    name: []const u8,
    def_names: []const []const u8,
    infos: []const ActionInfo,
) ?EvalResult {
    assert(name.len > 0);
    assert(def_names.len == infos.len);
    for (def_names, 0..) |dn, idx| {
        if (std.mem.eql(u8, dn, name)) {
            return .{
                .has_action = infos[idx].has_action,
                .is_temporal = infos[idx].is_temporal,
                .covered = infos[idx].covered,
            };
        }
    }
    return null;
}

fn lookup_def_eval(
    name: []const u8,
    def_names: []const []const u8,
    infos: []const ActionInfo,
) EvalResult {
    assert(name.len > 0);
    assert(def_names.len == infos.len);
    return find_def_eval(name, def_names, infos) orelse .{};
}

fn push_case_eval(
    a: std.mem.Allocator,
    store: *const ast.AstStore,
    nid: ast.NodeId,
    ce: anytype,
    frames: *std.ArrayList(EvalFrame),
) !void {
    assert(nid < store.nodes.items.len);
    assert(ce.arms.start <= store.case_arms.items.len);
    var tmp: [32]ast.NodeId = undefined;
    var n: usize = 0;
    const arms = ast.AstStore.get_slice(ast.CaseArm, &store.case_arms, ce.arms);
    for (arms) |arm| {
        if (n < tmp.len) {
            tmp[n] = arm.body;
            n += 1;
        }
    }
    if (ce.other != none and n < tmp.len) {
        tmp[n] = ce.other;
        n += 1;
    }
    try push_eval_children(a, frames, nid, .case_branch, tmp[0..n]);
}

fn expand_op_eval(
    a: std.mem.Allocator,
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    nid: ast.NodeId,
    o: anytype,
    var_names: []const []const u8,
    def_names: []const []const u8,
    infos: []const ActionInfo,
    frames: *std.ArrayList(EvalFrame),
    vals: *std.ArrayList(EvalResult),
) !void {
    assert(nid < store.nodes.items.len);
    assert(o.args.start <= store.node_ids.items.len);
    const args = ast.AstStore.get_slice(ast.NodeId, &store.node_ids, o.args);
    switch (o.kind) {
        .prime => {
            const bit = if (args.len > 0)
                extract_primed_var_bit(store, pool, args[0], var_names)
            else
                0;
            try vals.append(a, .{ .has_action = bit != 0, .covered = bit });
        },
        .unchanged => {
            const mask = if (args.len > 0)
                collect_var_tuple_mask(store, pool, args[0], var_names, def_names, infos)
            else
                0;
            try vals.append(a, .{ .has_action = mask != 0, .covered = mask });
        },
        .always, .eventually, .leads_to, .wf, .sf, .box_act, .angle_act => {
            try vals.append(a, .{ .is_temporal = true });
        },
        .and_op, .conj_list => try push_eval_children(a, frames, nid, .conj, args),
        .or_op, .disj_list => try push_eval_children(a, frames, nid, .disj, args),
        else => try push_eval_children(a, frames, nid, .other, args),
    }
}

fn push_eval_children(
    a: std.mem.Allocator,
    frames: *std.ArrayList(EvalFrame),
    nid: ast.NodeId,
    mode: anytype,
    children: []const ast.NodeId,
) !void {
    assert(frames.items.len <= max_stack * 4);
    assert(children.len <= 1024);
    try frames.append(a, .{
        .nid = nid,
        .expanded = true,
        .child_count = @intCast(children.len),
        .mode = mode,
    });
    var i = children.len;
    while (i > 0) {
        i -= 1;
        try frames.append(a, .{ .nid = children[i] });
    }
}

fn reduce_eval_frame(
    a: std.mem.Allocator,
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    fr: EvalFrame,
    vals: *std.ArrayList(EvalResult),
    def_names: []const []const u8,
    infos: []ActionInfo,
    all_mask: u64,
) !void {
    assert(vals.items.len >= fr.child_count);
    assert(def_names.len == infos.len);
    const start = vals.items.len - fr.child_count;
    const kids = vals.items[start..];
    var out: EvalResult = .{};
    switch (fr.mode) {
        .conj, .other => {
            var action_kids: u32 = 0;
            for (kids) |k| {
                if (k.has_action) action_kids += 1;
                out.has_action = out.has_action or k.has_action;
                out.is_temporal = out.is_temporal or k.is_temporal;
                out.covered |= k.covered;
            }
            if (fr.mode == .conj and action_kids >= 2) {
                mark_conj_callees_subaction(store, pool, fr.nid, def_names, infos);
            }
        },
        .disj, .if_branch, .case_branch => {
            var inter: u64 = all_mask;
            var any_branch = false;
            for (kids) |k| {
                out.has_action = out.has_action or k.has_action;
                out.is_temporal = out.is_temporal or k.is_temporal;
                if (k.is_false_lit) continue;
                any_branch = true;
                inter &= k.covered;
            }
            out.covered = if (any_branch and out.has_action) inter else 0;
        },
    }
    vals.shrinkRetainingCapacity(start);
    try vals.append(a, out);
}

fn mark_conj_callees_subaction(
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    nid: ast.NodeId,
    def_names: []const []const u8,
    infos: []ActionInfo,
) void {
    assert(nid < store.nodes.items.len);
    assert(def_names.len == infos.len);
    const o = switch (store.node(nid)) {
        .op => |op| op,
        else => return,
    };
    const args = ast.AstStore.get_slice(ast.NodeId, &store.node_ids, o.args);
    for (args) |arg| {
        const nm: ?[]const u8 = switch (store.node(arg)) {
            .ident => |id| pool.get(id.name),
            .apply => |ap| if (ap.module_alias == none) pool.get(ap.op_name) else null,
            else => null,
        };
        if (nm) |callee| {
            for (def_names, 0..) |dn, idx| {
                if (std.mem.eql(u8, dn, callee)) infos[idx].is_subaction = true;
            }
        }
    }
}

fn check_missing_unchanged(
    a: std.mem.Allocator,
    input: *const CheckInput,
    diags: *std.ArrayList(AstDiag),
) !void {
    const var_count = @min(input.var_names.len, max_vars_tracked);
    assert(var_count >= 2);
    const mod = input.store.modules.items[input.mod_id];
    const def_ids = ast.AstStore.get_slice(ast.DefId, &input.store.def_ids, mod.defs);
    assert(def_ids.len <= input.store.defs.items.len);
    if (def_ids.len == 0) return;

    const all_mask: u64 = if (var_count == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(var_count)) - 1;
    const tracked_vars = input.var_names[0..var_count];
    const def_names = try a.alloc([]const u8, def_ids.len);
    const infos = try a.alloc(ActionInfo, def_ids.len);
    for (def_ids, 0..) |did, idx| {
        def_names[idx] = input.pool.get(input.store.defs.items[did].name);
        infos[idx] = .{};
    }
    resolve_tuple_aliases(input, def_ids, tracked_vars, def_names, infos);
    try compute_action_fixpoint(a, input, def_ids, tracked_vars, def_names, infos, all_mask);
    try emit_missing_unchanged_diags(a, input, def_names, infos, tracked_vars, all_mask, diags);
}

fn resolve_tuple_aliases(
    input: *const CheckInput,
    def_ids: []const ast.DefId,
    tracked_vars: []const []const u8,
    def_names: []const []const u8,
    infos: []ActionInfo,
) void {
    assert(def_ids.len == infos.len);
    assert(tracked_vars.len >= 2);
    for (0..4) |_| {
        for (def_ids, 0..) |did, idx| {
            const d = input.store.defs.items[did];
            if (d.body == none or d.params.len != 0) continue;
            infos[idx].tuple_mask = collect_var_tuple_mask(
                input.store,
                input.pool,
                d.body,
                tracked_vars,
                def_names,
                infos,
            );
        }
    }
}

fn compute_action_fixpoint(
    a: std.mem.Allocator,
    input: *const CheckInput,
    def_ids: []const ast.DefId,
    tracked_vars: []const []const u8,
    def_names: []const []const u8,
    infos: []ActionInfo,
    all_mask: u64,
) !void {
    assert(def_ids.len == infos.len);
    assert(all_mask != 0);
    for (0..6) |_| {
        var changed = false;
        for (def_ids, 0..) |did, idx| {
            const d = input.store.defs.items[did];
            if (d.body == none) continue;
            const r = try eval_action_body(
                a,
                input.store,
                input.pool,
                d.body,
                tracked_vars,
                def_names,
                infos,
                all_mask,
            );
            const is_disj = switch (input.store.node(d.body)) {
                .op => |o| o.kind == .or_op or o.kind == .disj_list,
                else => false,
            };
            if (infos[idx].has_action != r.has_action or
                infos[idx].is_temporal != r.is_temporal or
                infos[idx].covered != r.covered)
            {
                infos[idx].has_action = r.has_action;
                infos[idx].is_temporal = r.is_temporal;
                infos[idx].covered = r.covered;
                infos[idx].is_disj_wrapper = is_disj;
                changed = true;
            }
        }
        if (!changed) break;
    }
}

fn emit_missing_unchanged_diags(
    a: std.mem.Allocator,
    input: *const CheckInput,
    def_names: []const []const u8,
    infos: []const ActionInfo,
    tracked_vars: []const []const u8,
    all_mask: u64,
    diags: *std.ArrayList(AstDiag),
) !void {
    assert(def_names.len == infos.len);
    assert(tracked_vars.len >= 2);
    var leaf_flagged = false;
    for (infos) |info| {
        if (info.has_action and !info.is_temporal and !info.is_subaction and
            !info.is_disj_wrapper and (all_mask & ~info.covered) != 0)
        {
            leaf_flagged = true;
        }
    }
    for (def_names, 0..) |dname, idx| {
        const info = infos[idx];
        if (!info.has_action or info.is_temporal or info.is_subaction) continue;
        if (info.is_disj_wrapper and leaf_flagged) continue;
        const missing = all_mask & ~info.covered;
        if (missing == 0) continue;
        const meta_idx = find_def_meta(input.def_metas, dname) orelse continue;
        const meta = input.def_metas[meta_idx];
        const names_csv = try format_missing_vars(a, tracked_vars, missing);
        const msg = try std.fmt.allocPrint(
            a,
            "Action '{s}' does not specify next-state value for: {s}",
            .{ dname, names_csv },
        );
        try diags.append(a, .{
            .kind = .missing_unchanged,
            .span = meta.name_span,
            .def_idx = meta_idx,
            .message = msg,
            .fix_data = names_csv,
        });
    }
}

fn format_missing_vars(
    a: std.mem.Allocator,
    tracked_vars: []const []const u8,
    missing_mask: u64,
) ![]const u8 {
    assert(missing_mask != 0);
    assert(tracked_vars.len <= max_vars_tracked);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    var count: u32 = 0;
    for (tracked_vars, 0..) |v, idx| {
        if (missing_mask & (@as(u64, 1) << @intCast(idx)) == 0) continue;
        if (count > 0) try buf.appendSlice(a, ", ");
        try buf.appendSlice(a, v);
        count += 1;
    }
    return buf.toOwnedSlice(a);
}
