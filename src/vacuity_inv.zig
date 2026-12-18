//! Invariant vacuity obligation extraction and report formatting for `vacuity.zig`.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const json_doc = @import("json_doc.zig");
const mutate = @import("mutate.zig");
const trf = @import("tool_report_fmt.zig");

const Allocator = std.mem.Allocator;
const NodeId = ast.NodeId;
const StrId = ast.StrId;
const invalid_id = ast.invalid_id;

pub const observations_cap: usize = 64;
pub const obligations_per_inv_max: usize = 32;
pub const inv_walk_steps_max: u32 = 8192;

pub const ObligationKind = enum(u8) {
    tautology,
    antecedent,
    quant_domain,
};

pub const InvObligation = struct {
    kind: ObligationKind,
    file: []u8,
    line: u32,
    col: u32,
    clause: []u8,
    probe_pred: ?[]u8,

    pub fn deinit(self: *InvObligation, gpa: Allocator) void {
        assert(self.clause.len > 0);
        assert(@backingInt(self.kind) <= @backingInt(ObligationKind.quant_domain));
        gpa.free(self.file);
        gpa.free(self.clause);
        if (self.probe_pred) |p| gpa.free(p);
    }
};

const InvFrame = union(enum) {
    visit: struct { node: NodeId, depth: u8 },
    pop_quant: void,
};

pub fn loc_file_name(spec: *const mutate.LoadedSpec, loc: ast.SrcLoc) []const u8 {
    assert(spec.sources.items.len >= 1);
    assert(spec.root < spec.store.modules.items.len);
    if (loc.module_name != invalid_id) return spec.strings.get(loc.module_name);
    return spec.sources.items[0].name;
}

pub fn collect_inv_obligations(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    root: NodeId,
    out: *std.ArrayList(InvObligation),
) !void {
    assert(root < spec.store.nodes.items.len);
    assert(out.items.len == 0);
    var stack: std.ArrayList(InvFrame) = .empty;
    defer stack.deinit(gpa);
    var quants: std.ArrayList([]const u8) = .empty;
    defer quants.deinit(gpa);
    var seen_defs: std.AutoHashMapUnmanaged(ast.DefId, void) = .empty;
    defer seen_defs.deinit(gpa);
    try stack.append(gpa, .{ .visit = .{ .node = root, .depth = 0 } });
    var steps: u32 = 0;
    while (stack.pop()) |frame| {
        if (steps >= inv_walk_steps_max or out.items.len >= obligations_per_inv_max) break;
        steps += 1;
        switch (frame) {
            .pop_quant => {
                assert(quants.items.len > 0);
                _ = quants.pop();
            },
            .visit => |v| try visit_inv_node(
                gpa,
                spec,
                v.node,
                v.depth,
                &stack,
                &quants,
                &seen_defs,
                out,
            ),
        }
    }
}

fn visit_inv_node(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    nid: NodeId,
    depth: u8,
    stack: *std.ArrayList(InvFrame),
    quants: *std.ArrayList([]const u8),
    seen_defs: *std.AutoHashMapUnmanaged(ast.DefId, void),
    out: *std.ArrayList(InvObligation),
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(depth <= 8);
    if (is_syntactic_tautology(spec, nid)) {
        try push_tautology_obl(gpa, spec, nid, out);
        return;
    }
    switch (spec.store.node(nid)) {
        .op => |op| switch (op.kind) {
            .and_op, .conj_list => {
                const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
                var i: usize = args.len;
                while (i > 0) {
                    i -= 1;
                    try stack.append(gpa, .{ .visit = .{ .node = args[i], .depth = depth } });
                }
            },
            .imp => try push_imp_obligation(gpa, spec, nid, op.args, quants.items, out),
            else => {},
        },
        .quant => |q| if (q.is_forall) {
            try visit_forall_inv(gpa, spec, nid, q.body, depth, stack, quants, out);
        },
        .ident => |id| {
            if (depth >= 4 or id.module_alias != invalid_id) return;
            const did = spec.find_def_by_name(id.name) orelse return;
            const d = spec.store.defs.items[did];
            if (d.params.len != 0 or d.body == invalid_id or seen_defs.contains(did)) return;
            try seen_defs.put(gpa, did, {});
            try stack.append(gpa, .{ .visit = .{ .node = d.body, .depth = depth + 1 } });
        },
        else => {},
    }
}

fn visit_forall_inv(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    quant_nid: NodeId,
    body_nid: NodeId,
    depth: u8,
    stack: *std.ArrayList(InvFrame),
    quants: *std.ArrayList([]const u8),
    out: *std.ArrayList(InvObligation),
) !void {
    assert(quant_nid < spec.store.nodes.items.len);
    assert(body_nid < spec.store.nodes.items.len);
    const header = extract_quant_header(spec, quant_nid, body_nid) orelse return;
    try quants.append(gpa, header);
    const body = spec.store.node(body_nid);
    const has_deeper = body == .quant or (body == .op and
        (body.op.kind == .imp or body.op.kind == .and_op or body.op.kind == .conj_list));
    if (!has_deeper) {
        const probe = try build_existential_probe(gpa, quants.items, "TRUE");
        errdefer gpa.free(probe);
        const loc = spec.store.loc_of(quant_nid);
        try out.append(gpa, .{
            .kind = .quant_domain,
            .file = try gpa.dupe(u8, loc_file_name(spec, loc)),
            .line = loc.line_start,
            .col = loc.col_start,
            .clause = try mutate.compact_snippet(gpa, header),
            .probe_pred = probe,
        });
        _ = quants.pop();
        return;
    }
    try stack.append(gpa, .pop_quant);
    try stack.append(gpa, .{ .visit = .{ .node = body_nid, .depth = depth } });
}

fn push_tautology_obl(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    nid: NodeId,
    out: *std.ArrayList(InvObligation),
) !void {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    const loc = spec.store.loc_of(nid);
    const raw = slice_node_text(spec, nid) orelse "TRUE";
    const fname = try gpa.dupe(u8, loc_file_name(spec, loc));
    errdefer gpa.free(fname);
    const clause = try mutate.compact_snippet(gpa, raw);
    errdefer gpa.free(clause);
    try out.append(gpa, .{
        .kind = .tautology,
        .file = fname,
        .line = loc.line_start,
        .col = loc.col_start,
        .clause = clause,
        .probe_pred = null,
    });
}

fn push_imp_obligation(
    gpa: Allocator,
    spec: *const mutate.LoadedSpec,
    imp_nid: NodeId,
    args_range: ast.RangeSlice,
    quants: []const []const u8,
    out: *std.ArrayList(InvObligation),
) !void {
    assert(imp_nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, args_range);
    if (args.len != 2) return;
    const ant = args[0];
    const con = args[1];
    if (is_bool_lit(spec, ant, false) or is_bool_lit(spec, con, true)) {
        try push_tautology_obl(gpa, spec, imp_nid, out);
        return;
    }
    const raw_ant = slice_node_text(spec, ant) orelse return;
    const ant_loc = spec.store.loc_of(ant);
    const wrapped = try mutate.wrap_expr_preserving_cols(gpa, "(", raw_ant, ")", ant_loc);
    defer gpa.free(wrapped);
    const probe = try build_existential_probe(gpa, quants, wrapped);
    errdefer gpa.free(probe);
    const fname = try gpa.dupe(u8, loc_file_name(spec, ant_loc));
    errdefer gpa.free(fname);
    const clause = try mutate.compact_snippet(gpa, raw_ant);
    errdefer gpa.free(clause);
    try out.append(gpa, .{
        .kind = .antecedent,
        .file = fname,
        .line = ant_loc.line_start,
        .col = ant_loc.col_start,
        .clause = clause,
        .probe_pred = probe,
    });
}

fn build_existential_probe(
    gpa: Allocator,
    quants: []const []const u8,
    body_expr: []const u8,
) ![]u8 {
    assert(body_expr.len > 0);
    assert(quants.len <= 64);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (quants) |hdr| {
        try out.appendSlice(gpa, "\\E ");
        try out.appendSlice(gpa, hdr);
        try out.appendSlice(gpa, " : (");
    }
    try out.appendSlice(gpa, body_expr);
    try out.appendNTimes(gpa, ')', quants.len);
    return out.toOwnedSlice(gpa);
}

fn extract_quant_header(
    spec: *const mutate.LoadedSpec,
    quant_nid: NodeId,
    body_nid: NodeId,
) ?[]const u8 {
    assert(quant_nid < spec.store.nodes.items.len);
    assert(body_nid < spec.store.nodes.items.len);
    const q_loc = spec.store.loc_of(quant_nid);
    const b_loc = spec.store.loc_of(body_nid);
    const mod_idx = spec.module_index_for_loc(q_loc) orelse return null;
    const idx = &spec.indices.items[mod_idx];
    const q_start = idx.byte_start(q_loc.line_start, q_loc.col_start) orelse return null;
    const b_start = idx.byte_start(b_loc.line_start, b_loc.col_start) orelse return null;
    if (q_start >= b_start) return null;
    var hdr_start: ?u32 = null;
    var colon_pos: ?u32 = null;
    var depth: u32 = 0;
    for (spec.token_lists.items[mod_idx]) |tok| {
        if (tok.kind == .eof) break;
        const ts = idx.byte_start(tok.line, tok.col) orelse continue;
        if (ts < q_start) continue;
        if (ts >= b_start) break;
        if (hdr_start == null) {
            if (tok.is("\\A")) hdr_start = idx.byte_end(tok.line, tok.col_end);
            continue;
        }
        if (tok.is("(") or tok.is("[") or tok.is("{") or tok.is("<<")) {
            depth += 1;
        } else if (depth > 0 and (tok.is(")") or tok.is("]") or tok.is("}") or tok.is(">>"))) {
            depth -= 1;
        } else if (depth == 0 and tok.is(":")) {
            colon_pos = ts;
            break;
        }
    }
    const s = hdr_start orelse return null;
    const e = colon_pos orelse return null;
    if (s >= e) return null;
    return std.mem.trim(u8, spec.sources.items[mod_idx].bytes[s..e], " \t\r\n");
}

fn slice_node_text(spec: *const mutate.LoadedSpec, nid: NodeId) ?[]const u8 {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    const loc = spec.store.loc_of(nid);
    const mod_idx = spec.module_index_for_loc(loc) orelse return null;
    const span = spec.indices.items[mod_idx].span_of(loc) orelse return null;
    return spec.sources.items[mod_idx].bytes[span.start..span.end];
}

fn is_bool_lit(spec: *const mutate.LoadedSpec, nid: NodeId, val: bool) bool {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.store.nodes.items.len == spec.store.locs.items.len);
    return switch (spec.store.node(nid)) {
        .bool_lit => |b| b == val,
        else => false,
    };
}

fn is_syntactic_tautology(spec: *const mutate.LoadedSpec, nid: NodeId) bool {
    assert(nid < spec.store.nodes.items.len);
    assert(spec.sources.items.len >= 1);
    switch (spec.store.node(nid)) {
        .bool_lit => |b| return b,
        .op => |op| {
            const args = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, op.args);
            if (op.kind == .not_op and args.len == 1) return is_bool_lit(spec, args[0], false);
            if (op.kind == .or_op or op.kind == .disj_list) {
                for (args) |a| if (is_bool_lit(spec, a, true)) return true;
                if (args.len == 2 and is_complementary_pair(spec, args[0], args[1])) return true;
            }
            if ((op.kind == .eq or op.kind == .le or op.kind == .ge or op.kind == .imp or
                op.kind == .eqv) and args.len == 2)
            {
                if (op.kind == .imp and
                    (is_bool_lit(spec, args[0], false) or is_bool_lit(spec, args[1], true)))
                {
                    return true;
                }
                const l = slice_node_text(spec, args[0]) orelse return false;
                const r = slice_node_text(spec, args[1]) orelse return false;
                return std.mem.eql(u8, std.mem.trim(u8, l, " \t"), std.mem.trim(u8, r, " \t"));
            }
            return false;
        },
        else => return false,
    }
}

fn is_neg_of(spec: *const mutate.LoadedSpec, neg_nid: NodeId, other: NodeId) bool {
    assert(neg_nid < spec.store.nodes.items.len);
    assert(other < spec.store.nodes.items.len);
    const expr = spec.store.node(neg_nid);
    if (expr != .op or expr.op.kind != .not_op) return false;
    const inner = ast.AstStore.get_slice(NodeId, &spec.store.node_ids, expr.op.args);
    if (inner.len != 1) return false;
    const t1 = slice_node_text(spec, inner[0]) orelse return false;
    const t2 = slice_node_text(spec, other) orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, t1, " \t"), std.mem.trim(u8, t2, " \t"));
}

fn is_complementary_pair(spec: *const mutate.LoadedSpec, a: NodeId, b: NodeId) bool {
    assert(a < spec.store.nodes.items.len);
    assert(b < spec.store.nodes.items.len);
    return is_neg_of(spec, a, b) or is_neg_of(spec, b, a);
}

pub fn build_non_stutter_expr(gpa: Allocator, spec: *const mutate.LoadedSpec) !?[]u8 {
    assert(spec.root < spec.store.modules.items.len);
    assert(spec.sources.items.len >= 1);
    const root_mod = spec.store.modules.items[spec.root];
    const vars = ast.AstStore.get_slice(StrId, &spec.store.str_ids, root_mod.variables);
    if (vars.len == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.append(gpa, '(');
    for (vars, 0..) |vid, i| {
        if (i > 0) try out.appendSlice(gpa, " \\/ ");
        const vname = spec.strings.get(vid);
        try out.appendSlice(gpa, vname);
        try out.appendSlice(gpa, "' /= ");
        try out.appendSlice(gpa, vname);
    }
    try out.append(gpa, ')');
    return try out.toOwnedSlice(gpa);
}

// ==================================================================== formatting

pub fn write_text(w: *std.Io.Writer, res: anytype) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.observations.items.len <= observations_cap);
    if (res.status == .baseline_failed or res.status == .spec_error) {
        try w.print("Quality check aborted ({s}): {s}\n", .{
            res.status.label(),
            res.message orelse "unknown error",
        });
        return;
    }
    try w.print(
        "Baseline OK: {d} distinct states ({d} generated, {d} initial) in {d}ms.\n",
        .{
            res.baseline_distinct,
            res.baseline_generated,
            res.baseline_init_distinct,
            res.elapsed_ms,
        },
    );
    if (res.dead_init) {
        try w.writeAll("FAIL [dead_init]: Init produces 0 reachable initial states.\n");
    }
    try write_text_invariants(w, res.invariants.items);
    try write_text_actions(w, res.actions.items);
    try write_text_observations(w, res.observations.items);
    const issues = res.issue_count();
    if (res.status == .ok and issues == 0) {
        try w.writeAll("Quality summary: PASS (0 vacuity/observation issues).\n");
    } else if (res.status == .inconclusive) {
        try w.print(
            "Quality summary: INCONCLUSIVE ({d} unverified/issue item(s)).\n",
            .{issues},
        );
    } else {
        try w.print("Quality summary: FAIL ({d} issue(s) found).\n", .{issues});
    }
}

fn write_text_invariants(w: *std.Io.Writer, invs: anytype) std.Io.Writer.Error!void {
    assert(invs.len < std.math.maxInt(u32));
    assert(invs.len == 0 or invs[0].name.len > 0);
    if (invs.len == 0) return;
    try w.writeAll("Invariants:\n");
    for (invs) |*inv| {
        const tag = if (inv.status.is_issue()) "WARN" else "OK  ";
        try w.print("  {s} {s} ({s}:{d}:{d}) [{s}]: {s}", .{
            tag, inv.name, inv.file, inv.line, inv.col, inv.status.label(), inv.clause,
        });
        if (inv.detail) |d| try w.print(" -- {s}", .{d});
        try w.writeByte('\n');
    }
}

fn write_text_actions(w: *std.Io.Writer, acts: anytype) std.Io.Writer.Error!void {
    assert(acts.len < std.math.maxInt(u32));
    assert(acts.len == 0 or acts[0].snippet.len > 0);
    if (acts.len == 0) return;
    try w.writeAll("Next actions:\n");
    for (acts) |*act| {
        const tag = if (act.status.is_issue()) "WARN" else "OK  ";
        try w.print("  {s} {s}:{d}:{d} [{s}]: {s}", .{
            tag, act.file, act.line, act.col, act.status.label(), act.snippet,
        });
        if (act.detail) |d| try w.print(" -- {s}", .{d});
        try w.writeByte('\n');
    }
}

fn write_text_observations(w: *std.Io.Writer, obs_list: anytype) std.Io.Writer.Error!void {
    assert(obs_list.len <= observations_cap);
    assert(obs_list.len == 0 or obs_list[0].predicate.len > 0);
    if (obs_list.len == 0) return;
    try w.writeAll("Observations:\n");
    for (obs_list) |*obs| {
        if (obs.status == .reached) {
            try w.print(
                "  PASS {s}: reachable witness found at depth {d} ({d} states explored)\n",
                .{ obs.predicate, obs.witness_depth, obs.states_explored },
            );
        } else {
            try w.print("  FAIL {s} [{s}]: {s}\n", .{
                obs.predicate, obs.status.label(), obs.detail orelse "unreachable",
            });
        }
    }
}

pub fn write_json(w: *std.Io.Writer, res: anytype) std.Io.Writer.Error!void {
    assert(res.elapsed_ms < 1 << 50);
    assert(res.observations.items.len <= observations_cap);
    try trf.write_status_header_json(w, res.status.label(), res.message);
    try w.print(
        ",\"baseline\":{{\"status\":\"{s}\",\"distinct\":{d},\"generated\":{d}," ++
            "\"init_distinct\":{d}}},\"dead_init\":{s},\"issue_count\":{d},\"elapsed_ms\":{d}",
        .{
            res.baseline_status.label(),
            res.baseline_distinct,
            res.baseline_generated,
            res.baseline_init_distinct,
            if (res.dead_init) "true" else "false",
            res.issue_count(),
            res.elapsed_ms,
        },
    );
    try write_json_invariants(w, res.invariants.items);
    try write_json_actions(w, res.actions.items);
    try write_json_observations(w, res.observations.items);
    try w.writeAll("}\n");
}

fn write_json_invariants(w: *std.Io.Writer, invs: anytype) std.Io.Writer.Error!void {
    assert(invs.len < std.math.maxInt(u32));
    assert(invs.len == 0 or invs[0].name.len > 0);
    try w.writeAll(",\"invariants\":[");
    for (invs, 0..) |*inv, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try json_doc.write_json_string(w, inv.name);
        try w.print(",\"status\":\"{s}\",\"file\":", .{inv.status.label()});
        try json_doc.write_json_string(w, inv.file);
        try w.print(",\"line\":{d},\"col\":{d},\"clause\":", .{ inv.line, inv.col });
        try json_doc.write_json_string(w, inv.clause);
        try trf.write_opt_json_field(w, "detail", inv.detail);
        try w.print(",\"witness_depth\":{d}}}", .{inv.witness_depth});
    }
    try w.writeByte(']');
}

fn write_json_actions(w: *std.Io.Writer, acts: anytype) std.Io.Writer.Error!void {
    assert(acts.len < std.math.maxInt(u32));
    assert(acts.len == 0 or acts[0].snippet.len > 0);
    try w.writeAll(",\"actions\":[");
    for (acts, 0..) |*act, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"snippet\":");
        try json_doc.write_json_string(w, act.snippet);
        try w.print(",\"status\":\"{s}\",\"file\":", .{act.status.label()});
        try json_doc.write_json_string(w, act.file);
        try w.print(
            ",\"line\":{d},\"col\":{d},\"disabled_distinct\":{d},\"disabled_generated\":{d}",
            .{ act.line, act.col, act.disabled_distinct, act.disabled_generated },
        );
        try trf.write_opt_json_field(w, "detail", act.detail);
        try w.writeByte('}');
    }
    try w.writeByte(']');
}

fn write_json_observations(w: *std.Io.Writer, obs_list: anytype) std.Io.Writer.Error!void {
    assert(obs_list.len <= observations_cap);
    assert(obs_list.len == 0 or obs_list[0].predicate.len > 0);
    try w.writeAll(",\"observations\":[");
    for (obs_list, 0..) |*obs, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"predicate\":");
        try json_doc.write_json_string(w, obs.predicate);
        try w.print(",\"status\":\"{s}\",\"witness_depth\":{d},\"states_explored\":{d}", .{
            obs.status.label(), obs.witness_depth, obs.states_explored,
        });
        try trf.write_opt_json_field(w, "detail", obs.detail);
        try trf.write_opt_json_field(w, "witness_trace", obs.witness_trace);
        try w.writeByte('}');
    }
    try w.writeByte(']');
}
