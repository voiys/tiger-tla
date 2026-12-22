//! Emits the complete TLA+ translation and optional model configuration.
const action = @import("action.zig");
const ast = @import("ast.zig");
const expr = @import("expr.zig");
const lx = @import("lexer.zig");
const model = @import("model.zig");
const std = @import("std");
const emit = @import("emit.zig");
const Text = emit.Text;
const trans = @import("trans.zig");
const assert = std.debug.assert;
const Error = lx.Error;

pub const Options = struct {
    /// Adds weak fairness for Next, as with a fair algorithm.
    fair: bool = false,
    /// Suppresses generated fairness, including process and label annotations.
    no_fair: bool = false,
    /// Leaves the optional configuration buffer unset.
    nocfg: bool = false,
};
pub const Output = struct { tla: []const u8, cfg: ?[]const u8 };

const Generator = struct {
    out: Text,
    m: model.Model,
    base: emit.BasePos = .{},
    src_map: ?*std.ArrayList(emit.SrcMapEntry) = null,
    cur_line: u32 = 1,
    counted_len: usize = 0,

    fn line_now(g: *Generator) u32 {
        assert(g.counted_len <= g.out.bytes.items.len);
        const added = std.mem.count(u8, g.out.bytes.items[g.counted_len..], "\n");
        g.cur_line += @intCast(added);
        g.counted_len = g.out.bytes.items.len;
        return g.cur_line;
    }

    fn record(
        g: *Generator,
        start_line: u32,
        start_off: usize,
        label_id: usize,
        rel_line: usize,
        rel_col: usize,
    ) Error!void {
        const list = g.src_map orelse return;
        assert(start_off <= g.out.bytes.items.len);
        const bytes = g.out.bytes.items;
        var last = bytes.len;
        while (last > start_off and bytes[last - 1] == '\n') : (last -= 1) {}
        const end_line: u32 = start_line + @as(u32, @intCast(
            std.mem.count(u8, bytes[start_off..last], "\n"),
        ));
        _ = g.line_now();
        try list.append(g.m.a, .{
            .gen_line_start = start_line,
            .gen_line_end = @max(start_line, end_line),
            .label_id = label_id,
            .pcal_loc = emit.map_pcal_loc(g.base, rel_line, rel_col),
        });
    }

    fn write(g: *Generator, opts: Options) Error!void {
        assert(g.m.g.owners.len > 0);
        assert(g.m.g.ordered.items.len > 0);
        const alg = g.m.g.m;
        var s_line = g.line_now();
        var s_off = g.out.bytes.items.len;
        try g.variables();
        try g.record(s_line, s_off, ast.none, alg.line, alg.col);
        if (g.m.multiple()) {
            s_line = g.line_now();
            s_off = g.out.bytes.items.len;
            try g.proc_set();
            try g.record(s_line, s_off, ast.none, alg.line, alg.col);
        }
        s_line = g.line_now();
        s_off = g.out.bytes.items.len;
        try g.init();
        try g.record(s_line, s_off, ast.none, alg.line, alg.col);
        for (g.m.g.ordered.items) |id| {
            const stmt = alg.statements.items[id];
            const sl = if (stmt.label.line != 0) stmt.label.line else stmt.line;
            const sc = if (stmt.label.line != 0) stmt.label.col else stmt.col;
            s_line = g.line_now();
            s_off = g.out.bytes.items.len;
            try action.generate(&g.m, &g.out, id);
            try g.record(s_line, s_off, id, sl, sc);
        }
        s_line = g.line_now();
        s_off = g.out.bytes.items.len;
        try g.next();
        try g.record(s_line, s_off, ast.none, alg.line, alg.col);
        s_line = g.line_now();
        s_off = g.out.bytes.items.len;
        try g.spec(opts);
        try g.record(s_line, s_off, ast.none, alg.line, alg.col);
        s_line = g.line_now();
        s_off = g.out.bytes.items.len;
        try g.out.print("Termination == <>({s})\n", .{g.done()});
        try g.record(s_line, s_off, ast.none, alg.line, alg.col);
    }

    fn variables(g: *Generator) Error!void {
        assert(g.out.bytes.items.len == 0);
        assert(g.m.g.m.name.len > 0);
        if (g.m.default) try g.out.put("CONSTANT defaultInitValue\n");
        try g.out.put("VARIABLES pc");
        for (g.m.vars.items) |v| try g.out.print(", {s}", .{v.storage});
        try g.out.put("\n\n");
        if (g.m.g.m.definitions.len > 0) {
            try expr.write(&g.out, g.m.g.m.definitions, &.{}, false);
            try g.out.put("\n\n");
        }
        try g.out.put("vars == <<");
        for (g.m.vars.items) |v| try g.out.print("{s}, ", .{v.storage});
        try g.out.put("pc>>\n\n");
    }

    fn proc_set(g: *Generator) Error!void {
        assert(g.m.multiple());
        assert(g.out.bytes.items.len > 0);
        try g.out.put("ProcSet == ");
        for (g.m.g.m.processes.items, 0..) |p, i| {
            if (i > 0) try g.out.put(" \\cup ");
            if (!p.member) try g.out.put("{");
            try expr.write(&g.out, p.domain, &.{}, p.member);
            if (!p.member) try g.out.put("}");
        }
        try g.out.put("\n\n");
    }

    fn init(g: *Generator) Error!void {
        assert(g.out.bytes.items.len > 0);
        assert(g.m.g.ordered.items.len > 0);
        try g.out.put("Init ==\n");
        for (g.m.vars.items, 0..) |v, j| {
            if (j == g.m.stack) {
                const val = if (g.m.multiple()) "[self \\in ProcSet |-> <<>>]" else "<<>>";
                try g.out.print("    /\\ stack = {s}\n", .{val});
            } else {
                try g.init_var(v);
            }
        }
        try g.out.put("    /\\ pc = ");
        if (g.m.multiple()) {
            try g.init_pc();
        } else {
            try g.out.print("\"{s}\"", .{g.m.label(g.m.g.entry(g.m.g.m.main, ast.none))});
        }
        try g.out.put("\n\n");
    }

    fn init_pc(g: *Generator) Error!void {
        assert(g.m.multiple());
        assert(g.m.g.owners.len > 0);
        try g.out.put("[self \\in ProcSet |-> ");
        for (g.m.g.m.processes.items, 0..) |p, i| {
            const label = g.m.label(g.m.g.entry(p.body, ast.none));
            if (i + 1 == g.m.g.m.processes.items.len) {
                try g.out.print("\"{s}\"]", .{label});
                break;
            }
            const domain = try expr.format(g.m.a, p.domain, &.{});
            try g.out.print("IF self {s} {s} THEN \"{s}\" ELSE ", .{
                if (p.member) "\\in" else "=", domain, label,
            });
        }
    }

    fn init_var(g: *Generator, v: model.Variable) Error!void {
        assert(v.storage.len > 0);
        assert(v.owner == ast.none or v.owner < g.m.g.owners.len);
        const self = if (v.owner == ast.none) "" else try g.m.self_value(v.owner);
        const names = try g.m.names(v.owner, self, &.{});
        const value = try expr.format(g.m.a, v.decl.expr, names.items);
        if (!v.indexed) {
            try g.out.print("    /\\ {s} {s} {s}\n", .{
                v.storage, if (v.decl.member) "\\in" else "=", value,
            });
            return;
        }
        const owner = g.m.g.owners[v.owner];
        const domain = if (owner.kind == .procedure)
            "ProcSet"
        else
            try expr.format(g.m.a, owner.body.domain, &.{});
        if (v.decl.member) {
            const chosen = try std.fmt.allocPrint(g.m.a, "(CHOOSE self \\in {s}: TRUE)", .{domain});
            const lookup = try g.m.names(v.owner, chosen, &.{});
            const set = try expr.format(g.m.a, v.decl.expr, lookup.items);
            try g.out.print("    /\\ {s} \\in [{s} -> {s}]\n", .{ v.storage, domain, set });
        } else {
            try g.out.print("    /\\ {s} = [self \\in {s} |-> {s}]\n", .{
                v.storage, domain, value,
            });
        }
    }

    fn done(g: *const Generator) []const u8 {
        assert(g.m.g.owners.len > 0);
        assert(g.m.g.ordered.items.len > 0);
        if (g.m.multiple()) return "\\A self \\in ProcSet: pc[self] = \"Done\"";
        return "pc = \"Done\"";
    }

    fn owner_steps(g: *Generator, id: ast.Id) Error!void {
        assert(id < g.m.g.owners.len);
        assert(g.m.g.owners[id].kind != .main);
        const arg = if (g.m.parameterized(id)) "(self)" else "";
        try g.out.print("{s}{s} ==\n", .{ g.m.operators[id], arg });
        for (g.m.g.ordered.items) |label| {
            if (g.m.g.nodes[label].owner != id) continue;
            try g.out.print("    \\/ {s}{s}\n", .{ g.m.actions[label], arg });
        }
        try g.out.put("\n");
    }

    fn next(g: *Generator) Error!void {
        assert(g.m.g.owners.len > 0);
        assert(g.m.g.ordered.items.len > 0);
        for (g.m.g.owners, 0..) |o, i| if (o.kind != .main) try g.owner_steps(i);
        try g.out.print("Terminating == ({s}) /\\ UNCHANGED vars\n\nNext ==\n", .{g.done()});
        for (g.m.g.owners, 0..) |o, i| {
            switch (o.kind) {
                .main => for (g.m.g.ordered.items) |label| {
                    if (g.m.g.nodes[label].owner == i) {
                        try g.out.print("    \\/ {s}\n", .{g.m.actions[label]});
                    }
                },
                .process, .procedure => {
                    if (g.m.parameterized(i)) {
                        const domain = if (o.kind == .procedure)
                            "ProcSet"
                        else
                            try expr.format(g.m.a, o.body.domain, &.{});
                        try g.out.print("    \\/ (\\E self \\in {s}: {s}(self))\n", .{
                            domain, g.m.operators[i],
                        });
                    } else {
                        try g.out.print("    \\/ {s}\n", .{g.m.operators[i]});
                    }
                },
            }
        }
        try g.out.put("    \\/ Terminating\n\n");
    }

    fn spec(g: *Generator, opts: Options) Error!void {
        assert(g.m.g.owners.len > 0);
        assert(g.out.bytes.items.len > 0);
        try g.out.put("Spec ==\n    /\\ Init\n    /\\ [][Next]_vars\n");
        if (!opts.no_fair) {
            if (opts.fair or g.m.g.m.fair) try g.out.put("    /\\ WF_vars(Next)\n");
            for (g.m.g.owners, 0..) |o, i| {
                if (o.kind == .procedure) continue;
                if (o.body.fair != .none or try g.has_strong_labels(i)) {
                    try g.fairness(i, o.body.fair);
                }
            }
        }
        try g.out.put("\n");
    }

    fn has_strong_labels(g: *Generator, owner: ast.Id) Error!bool {
        assert(owner < g.m.g.owners.len);
        assert(g.m.g.ordered.items.len > 0);
        const called = try g.reachable(owner);
        for (g.m.g.ordered.items) |label| {
            const lo = g.m.g.nodes[label].owner;
            if (!called[lo]) continue;
            if (g.m.g.m.statements.items[label].label.modifier == .plus) return true;
        }
        return false;
    }

    fn fairness(g: *Generator, owner: ast.Id, fair: ast.Fair) Error!void {
        assert(owner < g.m.g.owners.len);
        const o = g.m.g.owners[owner];
        assert(o.kind != .procedure);
        const self = try g.m.self_value(owner);
        const has_params = g.m.parameterized(owner);
        try g.out.put("    /\\ (");
        if (has_params) {
            const domain = try expr.format(g.m.a, o.body.domain, &.{});
            try g.out.print("\\A self \\in {s}: ", .{domain});
        }
        var emitted = false;
        try g.fair_owner(owner, fair, self, &emitted);
        const called = try g.reachable(owner);
        for (called, 0..) |found, i| {
            if (found and i != owner) try g.fair_owner(i, fair, self, &emitted);
        }
        assert(emitted);
        try g.out.put(")\n");
    }

    fn fair_owner(
        g: *Generator,
        owner: ast.Id,
        fair: ast.Fair,
        self: []const u8,
        emitted: *bool,
    ) Error!void {
        assert(owner < g.m.g.owners.len);
        assert(self.len > 0);
        const op_arg = if (g.m.parameterized(owner))
            try std.fmt.allocPrint(g.m.a, "({s})", .{self})
        else
            "";
        if (fair != .none) {
            if (emitted.*) try g.out.put(" /\\ ");
            emitted.* = true;
            try g.out.put(if (fair == .strong) "SF_vars(" else "WF_vars(");
            for (g.m.g.ordered.items) |label| {
                if (g.m.g.nodes[label].owner != owner) continue;
                if (g.m.g.m.statements.items[label].label.modifier != .minus) continue;
                if (g.m.multiple()) try g.out.print("(pc[{s}] # \"{s}\") /\\ ", .{
                    self, g.m.label(label),
                }) else try g.out.print("(pc # \"{s}\") /\\ ", .{g.m.label(label)});
            }
            try g.out.print("{s}{s})", .{ g.m.operators[owner], op_arg });
        }
        if (fair != .strong) {
            for (g.m.g.ordered.items) |label| {
                if (g.m.g.nodes[label].owner != owner) continue;
                if (g.m.g.m.statements.items[label].label.modifier != .plus) continue;
                if (emitted.*) try g.out.put(" /\\ ");
                emitted.* = true;
                try g.out.print("SF_vars({s}{s})", .{ g.m.actions[label], op_arg });
            }
        }
    }

    fn reachable(g: *Generator, start: ast.Id) Error![]bool {
        assert(start < g.m.g.owners.len);
        assert(g.m.g.nodes.len == g.m.g.m.statements.items.len);
        const seen = try g.m.a.alloc(bool, g.m.g.owners.len);
        @memset(seen, false);
        var pending: std.ArrayList(ast.Id) = .empty;
        try pending.append(g.m.a, start);
        seen[start] = true;
        while (pending.pop()) |owner| {
            for (g.m.g.nodes, g.m.g.m.statements.items) |node, stmt| {
                if (node.owner != owner or stmt.op != .call) continue;
                const id = action.procedure(&g.m, stmt.op.call.name) orelse {
                    return error.UnknownProcedure;
                };
                if (seen[id]) continue;
                seen[id] = true;
                try pending.append(g.m.a, id);
            }
        }
        return seen;
    }
};

pub fn generate(graph: *const trans.Graph, prefix: []const u8, opts: Options) Error!Output {
    return generate_with_map(graph, prefix, opts, .{}, null);
}

pub fn generate_with_map(
    graph: *const trans.Graph,
    prefix: []const u8,
    opts: Options,
    base: emit.BasePos,
    src_map: ?*std.ArrayList(emit.SrcMapEntry),
) Error!Output {
    assert(graph.owners.len > 0);
    assert(graph.ordered.items.len > 0);
    var g: Generator = .{
        .out = .{ .a = graph.m.a },
        .m = try model.create(graph, prefix),
        .base = base,
        .src_map = src_map,
    };
    try g.write(opts);
    const cfg = if (opts.nocfg) null else if (g.m.default)
        "SPECIFICATION Spec\nCONSTANT defaultInitValue = defaultInitValue\n"
    else
        "SPECIFICATION Spec\n";
    return .{ .tla = g.out.bytes.items, .cfg = cfg };
}
