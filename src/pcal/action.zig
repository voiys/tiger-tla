//! Emits one TLA+ action for each atomic PlusCal step.
const std = @import("std");
const ast = @import("ast.zig");
const lx = @import("lexer.zig");
const expr = @import("expr.zig");
const syntax = @import("parser.zig");
const Model = @import("model.zig").Model;
const Text = @import("emit.zig").Text;
const assert = std.debug.assert;
const eq = std.mem.eql;
const Error = lx.Error;
const procedure_fallthrough = @import("trans.zig").procedure_fallthrough;
const walk_max = 1 << 20;

const Prefix = struct {
    previous: ast.Id,
    part: union(enum) {
        guard: []const u8,
        negated: []const u8,
        let: expr.Name,
        exists: expr.Name,
    },
};
const Path = struct {
    at: ast.Id,
    changed: []?[]const u8,
    local: []const expr.Name = &.{},
    prefix: ast.Id = ast.none,
    pc_override: ?[]const u8 = null,
};
const Write = struct { id: ast.Id, indexes: ast.Expr, value: []const u8 };

const Action = struct {
    m: *Model,
    out: *Text,
    owner: ast.Id,
    self: []const u8,
    paths: std.ArrayList(Path) = .empty,
    prefixes: std.ArrayList(Prefix) = .empty,
    reversed: std.ArrayList(ast.Id) = .empty,
    count: usize = 0,
    start: ast.Id,

    fn write(a: *Action) Error!void {
        assert(a.start < a.m.g.nodes.len);
        assert(a.paths.items.len == 0);
        const changed = try a.m.a.alloc(?[]const u8, a.m.vars.items.len);
        @memset(changed, null);
        const pc = if (a.m.multiple()) try a.fmt("pc[{s}]", .{a.self}) else "pc";
        const parameter = if (a.m.parameterized(a.owner)) "(self)" else "";
        try a.out.print("{s}{s} == ({s} = \"{s}\") /\\ (\n", .{
            a.m.actions[a.start], parameter, pc, a.m.label(a.start),
        });
        var path: Path = .{ .at = a.start, .changed = changed };
        try a.step(&path);
        var steps: usize = 1;
        while (true) : (steps += 1) {
            if (steps >= walk_max) return error.TranslationLimit;
            const unlabeled = path.at < a.m.g.nodes.len and
                a.m.g.m.statements.items[path.at].label.name.len == 0;
            if (unlabeled) {
                try a.step(&path);
            } else if (path.at < procedure_fallthrough and path.at >= a.m.g.nodes.len) {
                a.leave(&path);
            } else {
                try a.finish(path, path.pc_override orelse try a.pc_text(path.at));
                path = a.paths.pop() orelse break;
            }
        }
        assert(a.count > 0);
        try a.out.put("\n)\n\n");
    }

    fn step(a: *Action, p: *Path) Error!void {
        assert(p.at < a.m.g.nodes.len);
        assert(a.m.g.nodes[p.at].owner == a.owner);
        const id = p.at;
        const op = a.m.g.m.statements.items[id].op;
        const next = a.m.g.nodes[id].next;
        p.at = next;
        switch (op) {
            .skip => {},
            .guard => |x| try a.add(p, .{ .guard = try a.expression(p.*, x) }),
            .assertion => |x| try a.add(p, .{ .guard = try a.fmt(
                "Assert({s}, \"PlusCal assertion failed\")",
                .{try a.expression(p.*, x)},
            ) }),
            .print => |x| try a.add(p, .{ .guard = try a.fmt("PrintT({s})", .{
                try a.expression(p.*, x),
            }) }),
            .assign => |xs| try a.assign(p, xs),
            .branch => |b| try a.branch(p, b.items),
            .loop => |b| try a.loop(p, b, id),
            .with => |w| try a.enter(p, w.bindings, w.body, id),
            .jump => |label| p.at = try a.m.g.destination(label, a.owner),
            .call => |invocation| try a.call(p, invocation),
            .ret => {
                p.pc_override = try a.ret(p);
                p.at = ast.none;
            },
            .group, .invoke => unreachable,
        }
    }

    fn leave(a: *Action, p: *Path) void {
        assert(p.at >= a.m.g.nodes.len);
        assert(p.at != ast.none);
        const id = p.at - a.m.g.nodes.len;
        const w = a.m.g.m.statements.items[id].op.with;
        p.local = p.local[0 .. p.local.len - w.bindings.len];
        p.at = a.m.g.nodes[id].next;
    }

    fn fmt(a: *const Action, comptime format: []const u8, args: anytype) Error![]const u8 {
        comptime assert(format.len > 0);
        assert(a.owner < a.m.g.owners.len);
        if (std.fmt.count(format, args) > @import("emit.zig").output_max) {
            return error.TranslationLimit;
        }
        return std.fmt.allocPrint(a.m.a, format, args);
    }

    fn pc_text(a: *const Action, id: ast.Id) Error![]const u8 {
        assert(id >= procedure_fallthrough or id < a.m.g.nodes.len);
        assert(a.self.len > 0);
        if (id == procedure_fallthrough) return "\"Error\"";
        return a.fmt("\"{s}\"", .{a.m.label(id)});
    }

    fn expression(a: *const Action, p: Path, x: ast.Expr) Error![]const u8 {
        assert(x.len > 0);
        assert(p.changed.len == a.m.vars.items.len);
        var names = try a.m.names(a.owner, a.self, p.changed);
        try names.appendSlice(a.m.a, p.local);
        return expr.format(a.m.a, x, names.items);
    }

    fn add(a: *Action, p: *Path, part: @FieldType(Prefix, "part")) Error!void {
        const idx = a.prefixes.items.len;
        assert(p.prefix == ast.none or p.prefix < idx);
        assert(p.changed.len == a.m.vars.items.len);
        if (idx >= walk_max) return error.TranslationLimit;
        try a.prefixes.append(a.m.a, .{ .previous = p.prefix, .part = part });
        p.prefix = idx;
    }

    fn push(a: *Action, p: Path) Error!void {
        assert(p.at >= procedure_fallthrough or p.at < a.m.g.nodes.len * 2);
        assert(p.changed.len == a.m.vars.items.len);
        if (a.paths.items.len >= walk_max) return error.TranslationLimit;
        var copy = p;
        copy.changed = try a.m.a.dupe(?[]const u8, p.changed);
        try a.paths.append(a.m.a, copy);
    }

    fn loop(a: *Action, p: *Path, b: ast.Branch, back: ast.Id) Error!void {
        assert(back < a.m.g.nodes.len);
        assert(b.test_expr.len != 0);
        const next = a.m.g.entry(b.body, back);
        if (b.test_expr.len == 1 and b.test_expr[0].is("TRUE")) {
            p.at = next;
            return;
        }
        const cond = try a.expression(p.*, b.test_expr);
        var exit = p.*;
        try a.add(&exit, .{ .negated = cond });
        try a.push(exit);
        try a.add(p, .{ .guard = cond });
        p.at = next;
    }

    fn branch(a: *Action, p: *Path, bs: []const ast.Branch) Error!void {
        assert(bs.len != 0);
        assert(p.changed.len == a.m.vars.items.len);
        var remaining = p.*;
        for (bs, 0..) |b, i| {
            var arm = remaining;
            arm.at = a.m.g.entry(b.body, remaining.at);
            if (b.test_expr.len != 0) {
                const cond = try a.expression(arm, b.test_expr);
                try a.add(&arm, .{ .guard = cond });
                try a.add(&remaining, .{ .negated = cond });
            }
            if (i == 0) p.* = arm else try a.push(arm);
        }
        if (bs[bs.len - 1].test_expr.len != 0) try a.push(remaining);
    }

    fn enter(a: *Action, p: *Path, bs: []const ast.Binding, body: ast.Id, id: ast.Id) Error!void {
        assert(id < a.m.g.nodes.len);
        assert(bs.len > 0);
        const locals = try a.m.a.alloc(expr.Name, p.local.len + bs.len);
        @memcpy(locals[0..p.local.len], p.local);
        for (bs, p.local.len..) |b, i| {
            const value = try a.expression(p.*, b.expr);
            const symbol = try a.m.fresh();
            const binding: expr.Name = .{ .name = symbol, .value = value };
            try a.add(p, if (b.member) .{ .exists = binding } else .{ .let = binding });
            locals[i] = .{ .name = b.name, .value = symbol };
            p.local = locals[0 .. i + 1];
        }
        p.at = a.m.g.entry(body, a.m.g.nodes.len + id);
    }

    fn assign(a: *Action, p: *Path, xs: []const ast.Assignment) Error!void {
        assert(xs.len != 0);
        assert(p.changed.len == a.m.vars.items.len);
        const writes = try a.m.a.alloc(Write, xs.len);
        for (xs, writes) |x, *w| {
            for (p.local) |local| if (x.lhs[0].is(local.name)) return error.InvalidControlFlow;
            const id = a.m.variable(a.owner, x.lhs[0].text) orelse return error.UnknownVariable;
            if (id == a.m.stack) return error.InvalidControlFlow;
            w.* = .{ .id = id, .indexes = x.lhs[1..], .value = try a.expression(p.*, x.rhs) };
        }
        const snapshot = try a.m.a.dupe(?[]const u8, p.changed);
        var old = p.*;
        old.changed = snapshot;
        for (writes, 0..) |w, i| {
            if (earlier_write(writes[0..i], w.id)) continue;
            const value = try a.update(old, w, writes[i + 1 ..]);
            try a.set(p, w.id, value);
        }
    }

    fn update(a: *Action, p: Path, w: Write, later: []const Write) Error![]const u8 {
        assert(w.id < p.changed.len);
        assert(w.value.len > 0);
        if (w.indexes.len == 0) {
            if (earlier_write(later, w.id)) return error.InvalidControlFlow;
            return w.value;
        }
        const base = p.changed[w.id] orelse try a.m.read(w.id, a.self);
        var out: Text = .{ .a = a.m.a };
        try out.print("[{s} EXCEPT !", .{base});
        try a.subscripts(&out, p, w.indexes);
        try out.print(" = {s}", .{w.value});
        for (later) |item| {
            if (item.id != w.id) continue;
            if (item.indexes.len == 0) return error.InvalidControlFlow;
            try out.put(", !");
            try a.subscripts(&out, p, item.indexes);
            try out.print(" = {s}", .{item.value});
        }
        try out.put("]");
        return out.bytes.items;
    }

    fn subscripts(a: *Action, out: *Text, p: Path, path: ast.Expr) Error!void {
        assert(path.len > 0);
        assert(p.changed.len == a.m.vars.items.len);
        var i: usize = 0;
        while (i < path.len) {
            if (path[i].is(".") and i + 1 < path.len and path[i + 1].identifier()) {
                try out.print(".{s}", .{path[i + 1].text});
                i += 2;
                continue;
            }
            if (!path[i].is("[")) return error.InvalidMacroArgument;
            const first = i + 1;
            var depth: usize = 1;
            i += 1;
            while (i < path.len) : (i += 1) {
                if (syntax.opener(path[i]) != null) depth += 1;
                if (syntax.closer(path[i]) != null) depth -= 1;
                if (depth == 0) break;
            }
            if (i == first or i == path.len) return error.InvalidExpression;
            var names = try a.m.names(a.owner, a.self, p.changed);
            try names.appendSlice(a.m.a, p.local);
            try out.put("[");
            try expr.write(out, path[first..i], names.items, false);
            try out.put("]");
            i += 1;
        }
    }

    fn set(a: *Action, p: *Path, id: ast.Id, value: []const u8) Error!void {
        assert(id < p.changed.len);
        assert(value.len != 0);
        if (value.len > 1024) {
            const name = try a.m.fresh();
            try a.add(p, .{ .let = .{ .name = name, .value = value } });
            p.changed[id] = name;
        } else {
            p.changed[id] = value;
        }
    }

    fn call(a: *Action, p: *Path, invocation: ast.Invoke) Error!void {
        assert(a.m.stack != ast.none or a.m.g.m.procedures.items.len == 0);
        assert(invocation.name.len != 0);
        const id = procedure(a.m, invocation.name) orelse return error.UnknownProcedure;
        const target = a.m.g.owners[id].body;
        if (invocation.args.len != target.params.len) return error.WrongArgumentCount;
        const old = try a.m.a.dupe(?[]const u8, p.changed);
        var snapshot = p.*;
        snapshot.changed = old;
        const stack = old[a.m.stack] orelse try a.m.read(a.m.stack, a.self);
        try a.call_stack(p, snapshot, id, invocation, stack);
        var arg: usize = 0;
        for (a.m.vars.items, 0..) |v, j| {
            if (v.owner != id) continue;
            if (v.parameter) {
                try a.set(p, j, try a.expression(snapshot, invocation.args[arg]));
                arg += 1;
            } else if (v.decl.member) {
                const name = try a.m.fresh();
                const names = try a.m.names(id, a.self, p.changed);
                const val = try expr.format(a.m.a, v.decl.expr, names.items);
                try a.add(p, .{ .exists = .{ .name = name, .value = val } });
                try a.set(p, j, name);
            } else {
                const names = try a.m.names(id, a.self, p.changed);
                try a.set(p, j, try expr.format(a.m.a, v.decl.expr, names.items));
            }
        }
        p.at = a.m.g.entry(target.body, ast.none);
    }

    fn call_stack(
        a: *Action,
        p: *Path,
        old: Path,
        id: ast.Id,
        invocation: ast.Invoke,
        stack: []const u8,
    ) Error!void {
        assert(id < a.m.g.owners.len);
        assert(a.m.stack < a.m.vars.items.len);
        if (invocation.continuation == .ret and id == a.owner) return;
        const next_pc = switch (invocation.continuation) {
            .next => try a.pc_text(a.after_with(p.at)),
            .jump => |label| try a.pc_text(try a.m.g.destination(label, a.owner)),
            .ret => try a.ret(p),
        };
        const saved = try a.frame(old, id, next_pc);
        const rest = p.changed[a.m.stack] orelse stack;
        try a.set(p, a.m.stack, try a.fmt("(<<{s}>> \\o {s})", .{ saved, rest }));
    }

    fn after_with(a: *const Action, next: ast.Id) ast.Id {
        const size = a.m.g.nodes.len;
        assert(size > 0);
        assert(next >= procedure_fallthrough or next < size * 2);
        var id = next;
        while (id >= size and id < procedure_fallthrough) {
            id = a.m.g.nodes[id - size].next;
        }
        return id;
    }

    fn frame(a: *Action, p: Path, target: ast.Id, next_pc: []const u8) Error![]const u8 {
        assert(target < a.m.g.owners.len);
        assert(next_pc.len > 0);
        var out: Text = .{ .a = a.m.a };
        try out.print("[procedure |-> \"{s}\", pc |-> {s}", .{
            a.m.operators[target], next_pc,
        });
        for (a.m.vars.items, 0..) |v, j| {
            if (v.owner != target) continue;
            const current = p.changed[j] orelse try a.m.read(j, a.self);
            try out.print(", {s} |-> {s}", .{ v.storage, current });
        }
        try out.put("]");
        return out.bytes.items;
    }

    fn ret(a: *Action, p: *Path) Error![]const u8 {
        assert(a.m.stack < a.m.vars.items.len);
        assert(a.m.g.owners[a.owner].kind == .procedure);
        const stack = p.changed[a.m.stack] orelse try a.m.read(a.m.stack, a.self);
        for (a.m.vars.items, 0..) |v, j| {
            if (v.owner != a.owner) continue;
            try a.set(p, j, try a.fmt("Head({s}).{s}", .{ stack, v.storage }));
        }
        try a.set(p, a.m.stack, try a.fmt("Tail({s})", .{stack}));
        return a.fmt("Head({s}).pc", .{stack});
    }

    fn finish(a: *Action, p: Path, pc: []const u8) Error!void {
        assert(pc.len != 0);
        assert(p.changed.len == a.m.vars.items.len);
        if (a.count != 0) try a.out.put("\n  \\/ ");
        a.count += 1;
        a.reversed.clearRetainingCapacity();
        var previous = p.prefix;
        while (previous != ast.none) {
            try a.reversed.append(a.m.a, previous);
            previous = a.prefixes.items[previous].previous;
        }
        var i = a.reversed.items.len;
        while (i > 0) {
            i -= 1;
            try a.open(a.prefixes.items[a.reversed.items[i]]);
        }
        try a.out.put("(");
        if (a.m.multiple()) {
            try a.out.print("pc' = [pc EXCEPT ![{s}] = {s}]", .{ a.self, pc });
        } else {
            try a.out.print("pc' = {s}", .{pc});
        }
        for (a.m.vars.items, p.changed) |v, changed| {
            const val = changed orelse continue;
            if (v.indexed) {
                try a.out.print(" /\\ {s}' = [{s} EXCEPT ![{s}] = {s}]", .{
                    v.storage, v.storage, a.self, val,
                });
            } else try a.out.print(" /\\ {s}' = {s}", .{ v.storage, val });
        }
        try a.unchanged(p);
        for (0..a.reversed.items.len + 1) |_| try a.out.put(")");
    }

    fn unchanged(a: *Action, p: Path) Error!void {
        assert(a.count > 0);
        assert(p.changed.len == a.m.vars.items.len);
        var first = true;
        for (a.m.vars.items, p.changed) |v, changed| {
            if (changed != null) continue;
            try a.out.put(if (first) " /\\ UNCHANGED <<" else ", ");
            try a.out.put(v.storage);
            first = false;
        }
        if (!first) try a.out.put(">>");
    }

    fn open(a: *Action, prefix: Prefix) Error!void {
        assert(a.count > 0);
        assert(prefix.previous == ast.none or prefix.previous < a.prefixes.items.len);
        switch (prefix.part) {
            .guard => |g| try a.out.print("(({s}) /\\ ", .{g}),
            .negated => |g| try a.out.print("(~({s}) /\\ ", .{g}),
            .let => |b| try a.out.print("(LET {s} == {s} IN ", .{ b.name, b.value }),
            .exists => |b| try a.out.print("(\\E {s} \\in {s}: ", .{ b.name, b.value }),
        }
    }
};

fn earlier_write(writes: []const Write, key: ast.Id) bool {
    assert(key != ast.none);
    assert(writes.len <= lx.source_max);
    for (writes) |w| if (w.id == key) return true;
    return false;
}

pub fn procedure(m: *const Model, name: []const u8) ?ast.Id {
    assert(name.len != 0);
    assert(m.g.owners.len != 0);
    for (m.g.owners, 0..) |o, i| {
        if (o.kind == .procedure and eq(u8, o.body.name, name)) return i;
    }
    return null;
}

pub fn generate(m: *Model, out: *Text, id: ast.Id) Error!void {
    assert(id < m.g.nodes.len);
    const owner = m.g.nodes[id].owner;
    assert(owner < m.g.owners.len);
    var a: Action = .{
        .m = m,
        .out = out,
        .owner = owner,
        .self = try m.self_value(owner),
        .start = id,
    };
    try a.write();
}
