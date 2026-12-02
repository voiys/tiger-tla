//! Resolves scoped PlusCal variables into TLA+ state variables and operator names.
const std = @import("std");
const ast = @import("ast.zig");
const lx = @import("lexer.zig");
const trans = @import("trans.zig");
const expr = @import("expr.zig");
const assert = std.debug.assert;
const eq = std.mem.eql;
const Error = lx.Error;

pub const Variable = struct {
    decl: ast.Binding,
    storage: []const u8,
    owner: ast.Id = ast.none,
    indexed: bool = false,
    parameter: bool = false,
};

pub const Model = struct {
    g: *const trans.Graph,
    a: lx.Allocator,
    prefix: []const u8,
    vars: std.ArrayList(Variable) = .empty,
    symbols: std.StringHashMapUnmanaged(void) = .empty,
    actions: [][]const u8,
    operators: [][]const u8,
    stack: ast.Id = ast.none,
    default: bool = false,
    serial: usize = 0,

    pub fn multiple(m: *const Model) bool {
        assert(m.g.owners.len != 0);
        assert(m.g.m.main != ast.none or m.g.m.processes.items.len != 0);
        return m.g.m.processes.items.len != 0;
    }

    pub fn parameterized(m: *const Model, owner: ast.Id) bool {
        assert(owner < m.g.owners.len);
        const o = m.g.owners[owner];
        assert(o.body.name.len > 0);
        return m.multiple() and (o.kind == .procedure or o.body.member);
    }

    pub fn self_value(m: *const Model, owner: ast.Id) Error![]const u8 {
        assert(owner < m.g.owners.len);
        assert(m.g.owners[owner].kind != .main or !m.multiple());
        if (m.parameterized(owner) or !m.multiple()) return "self";
        return expr.format(m.a, m.g.owners[owner].body.domain, &.{});
    }

    pub fn fresh(m: *Model) Error![]const u8 {
        assert(m.prefix.len > 0);
        assert(m.serial < std.math.maxInt(usize));
        m.serial += 1;
        return std.fmt.allocPrint(m.a, "{s}{d}", .{ m.prefix, m.serial });
    }

    pub fn variable(m: *const Model, owner: ast.Id, name: []const u8) ?ast.Id {
        assert(owner < m.g.owners.len);
        assert(name.len > 0);
        var global: ?ast.Id = null;
        for (m.vars.items, 0..) |v, i| {
            if (!eq(u8, v.decl.name, name)) continue;
            if (v.owner == owner) return i;
            if (v.owner == ast.none) global = i;
        }
        return global;
    }

    pub fn names(
        m: *const Model,
        owner: ast.Id,
        self: []const u8,
        changes: []const ?[]const u8,
    ) Error!std.ArrayList(expr.Name) {
        assert(owner == ast.none or owner < m.g.owners.len);
        assert(changes.len == 0 or changes.len == m.vars.items.len);
        var out: std.ArrayList(expr.Name) = .empty;
        if (self.len > 0) try out.append(m.a, .{ .name = "self", .value = self });
        for (m.vars.items, 0..) |v, i| {
            if (v.owner != ast.none and v.owner != owner) continue;
            const changed = if (changes.len == 0) null else changes[i];
            const val = changed orelse try m.read(i, self);
            try out.append(m.a, .{ .name = v.decl.name, .value = val });
        }
        return out;
    }

    pub fn read(m: *const Model, id: ast.Id, self: []const u8) Error![]const u8 {
        assert(id < m.vars.items.len);
        const v = m.vars.items[id];
        assert(v.storage.len > 0);
        if (!v.indexed or self.len == 0) return v.storage;
        return std.fmt.allocPrint(m.a, "{s}[{s}]", .{ v.storage, self });
    }

    pub fn label(m: *const Model, id: ast.Id) []const u8 {
        assert(id == ast.none or id < m.g.nodes.len);
        if (id == ast.none) return "Done";
        const name = m.actions[id];
        assert(name.len > 0);
        return name;
    }

    fn register(m: *Model, name: []const u8, can_rename: bool) Error![]const u8 {
        assert(name.len > 0);
        assert(!std.mem.startsWith(u8, name, m.prefix));
        const slot = try m.symbols.getOrPut(m.a, name);
        if (!slot.found_existing) return name;
        if (!can_rename) return error.DuplicateName;
        const suffix = try std.fmt.allocPrint(m.a, "{s}_", .{name});
        if (!m.g.labels.contains(suffix)) {
            const alternate = try m.symbols.getOrPut(m.a, suffix);
            if (!alternate.found_existing) return suffix;
        }
        return m.fresh();
    }

    fn add_var(m: *Model, decl: ast.Binding, owner: ast.Id, parameter: bool) Error!void {
        assert(owner == ast.none or owner < m.g.owners.len);
        assert(decl.name.len > 0);
        for (m.vars.items) |old| {
            if (old.owner == owner and eq(u8, old.decl.name, decl.name)) {
                return error.DuplicateName;
            }
        }
        const storage = try m.register(decl.name, owner != ast.none);
        const indexed = owner != ast.none and m.parameterized(owner);
        m.default = m.default or decl.expr.len == 0;
        try m.vars.append(m.a, .{
            .decl = decl,
            .owner = owner,
            .storage = storage,
            .indexed = indexed,
            .parameter = parameter,
        });
    }
};

pub fn create(g: *const trans.Graph, prefix: []const u8) Error!Model {
    assert(g.nodes.len > 0);
    assert(prefix.len > 0);
    const a = g.m.a;
    var m: Model = .{
        .g = g,
        .a = a,
        .prefix = prefix,
        .actions = try a.alloc([]const u8, g.nodes.len),
        .operators = try a.alloc([]const u8, g.owners.len),
    };
    const reserved = [_][]const u8{
        "Init",        "Next",        "vars", "pc",               "Spec", "ProcSet",
        "Termination", "Terminating", "self", "defaultInitValue",
    };
    for (reserved) |name| {
        _ = try m.register(name, false);
    }
    for (g.m.variables) |v| try m.add_var(v, ast.none, false);
    if (g.m.procedures.items.len != 0) {
        m.stack = m.vars.items.len;
        const stack = try m.register("stack", false);
        try m.vars.append(a, .{
            .decl = .{ .name = "stack" },
            .storage = stack,
            .indexed = m.multiple(),
        });
    }
    for (g.owners, 0..) |o, id| {
        for (o.body.params, 0..) |name, j| {
            const init = if (j < o.body.param_values.len) o.body.param_values[j] else &.{};
            try m.add_var(.{ .name = name, .expr = init }, id, true);
        }
        for (o.body.vars) |v| try m.add_var(v, id, false);
        m.operators[id] = if (o.kind == .main) "Next" else try m.register(o.body.name, true);
    }
    var i = g.ordered.items.len;
    while (i > 0) {
        i -= 1;
        const id = g.ordered.items[i];
        m.actions[id] = try m.register(g.m.statements.items[id].label.name, true);
    }
    return m;
}
