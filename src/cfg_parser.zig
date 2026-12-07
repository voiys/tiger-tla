const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");

pub const Diagnostic = struct {
    line: u32 = 0,
    column: u32 = 0,
};

/// Initializes target on success. The caller owns its allocations.
pub fn parse(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    source: []const u8,
    target: *ast.CfgSpec,
) !void {
    assert(!pool.read_only);
    assert(source.len <= lexer.source_size_max);
    var diag: Diagnostic = .{};
    return parse_diagnostic(gpa, pool, source, target, &diag);
}

/// Initializes target on success and records line/column on failure.
pub fn parse_diagnostic(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    source: []const u8,
    target: *ast.CfgSpec,
    diagnostic: *Diagnostic,
) !void {
    assert(!pool.read_only);
    diagnostic.* = .{};
    ast.CfgSpec.init_in_place(target);
    errdefer {
        target.deinit(gpa);
        ast.CfgSpec.init_in_place(target);
    }
    const tokens = try lexer.lex(gpa, source, .config);
    defer gpa.free(tokens);
    var parser: Parser = .{ .gpa = gpa, .pool = pool, .tokens = tokens };
    errdefer {
        const tok = parser.peek();
        diagnostic.* = .{ .line = tok.line, .column = tok.col };
    }
    while (parser.peek().kind != .eof) {
        const section = parser.section() orelse return error.ExpectedConfigSection;
        parser.pos += 1;
        switch (section) {
            .constants => try parser.constants(target),
            .invariants => try parser.names(&target.invariants),
            .properties => try parser.names(&target.properties),
            .constraints => try parser.names(&target.constraints),
            .action_constraints => try parser.names(&target.action_constraints),
            .specification => target.spec_name = try parser.name(false),
            .init => target.init_name = try parser.name(false),
            .next => target.next_name = try parser.name(false),
            .symmetry => target.symmetry = try parser.name(false),
            .view => target.view = try parser.name(false),
            .alias => target.alias = try parser.name(false),
            .postcondition => {
                try target.postconditions.append(gpa, try parser.name(false));
                try parser.names(&target.postconditions);
            },
            .possible => try parser.names(&target.possible),
            .rl_reward => target.rl_reward = try parser.name(false),
            .check_deadlock => {
                const value = parser.peek();
                if (!value.is("TRUE") and !value.is("FALSE")) return error.ExpectedBoolean;
                target.check_deadlock = value.is("TRUE");
                parser.pos += 1;
            },
        }
    }
    assert(parser.peek().kind == .eof);
}

const Section = enum {
    constants,
    invariants,
    properties,
    constraints,
    action_constraints,
    specification,
    init,
    next,
    symmetry,
    view,
    alias,
    postcondition,
    possible,
    rl_reward,
    check_deadlock,
};

const sections = std.StaticStringMap(Section).initComptime(.{
    .{ "CONSTANT", .constants },
    .{ "CONSTANTS", .constants },
    .{ "INVARIANT", .invariants },
    .{ "INVARIANTS", .invariants },
    .{ "PROPERTY", .properties },
    .{ "PROPERTIES", .properties },
    .{ "CONSTRAINT", .constraints },
    .{ "CONSTRAINTS", .constraints },
    .{ "ACTION_CONSTRAINT", .action_constraints },
    .{ "ACTION_CONSTRAINTS", .action_constraints },
    .{ "SPECIFICATION", .specification },
    .{ "INIT", .init },
    .{ "NEXT", .next },
    .{ "SYMMETRY", .symmetry },
    .{ "VIEW", .view },
    .{ "ALIAS", .alias },
    .{ "POSTCONDITION", .postcondition },
    .{ "POSTCONDITIONS", .postcondition },
    .{ "_POSSIBLE", .possible },
    .{ "_RL_REWARD", .rl_reward },
    .{ "CHECK_DEADLOCK", .check_deadlock },
});

const Parser = struct {
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    tokens: []const lexer.Token,
    pos: u32 = 0,

    fn peek(self: *const Parser) lexer.Token {
        assert(self.pos < self.tokens.len);
        assert(self.tokens[self.tokens.len - 1].kind == .eof);
        return self.tokens[self.pos];
    }

    fn eat(self: *Parser, text: []const u8) bool {
        assert(text.len > 0);
        const token = self.peek();
        if (!token.is(text)) return false;
        assert(token.kind != .eof);
        self.pos += 1;
        return true;
    }

    fn section(self: *const Parser) ?Section {
        const token = self.peek();
        assert(token.line > 0);
        assert(token.col > 0);
        return switch (token.kind) {
            .ident, .keyword => sections.get(token.text),
            else => null,
        };
    }

    fn name(self: *Parser, allow_op: bool) !ast.StrId {
        assert(!self.pool.read_only);
        const first = self.peek();
        if (self.section() != null) return error.ExpectedConfigName;
        switch (first.kind) {
            .ident, .keyword => {},
            .op => if (!allow_op or !is_operator(first.text)) return error.ExpectedConfigName,
            else => return error.ExpectedConfigName,
        }
        self.pos += 1;
        if (!self.eat("!")) return self.pool.intern(self.gpa, first.text);
        var path: std.ArrayList(u8) = .empty;
        defer path.deinit(self.gpa);
        try path.appendSlice(self.gpa, first.text);
        while (true) {
            const part = self.peek();
            if (part.kind != .ident and part.kind != .keyword and
                !(part.kind == .op and is_operator(part.text))) return error.ExpectedConfigName;
            try path.append(self.gpa, '!');
            try path.appendSlice(self.gpa, part.text);
            self.pos += 1;
            if (!self.eat("!")) break;
        }
        assert(path.items.len > first.text.len);
        return self.pool.intern(self.gpa, path.items);
    }

    /// Java TLC accepts list sections with zero entries, e.g. a bare `PROPERTIES` header.
    fn names(self: *Parser, list: *std.ArrayList(ast.StrId)) !void {
        const start = self.pos;
        const count_start = list.items.len;
        assert(start < self.tokens.len);
        while (self.peek().kind != .eof and self.section() == null) {
            try list.append(self.gpa, try self.name(false));
        }
        assert(self.pos >= start);
        assert((self.pos == start) == (list.items.len == count_start));
    }

    /// Zero entries are accepted, matching TLC's tolerance for an empty `CONSTANTS` header.
    fn constants(self: *Parser, target: *ast.CfgSpec) !void {
        const start = self.pos;
        assert(start < self.tokens.len);
        while (self.peek().kind != .eof and self.section() == null) {
            const name_id = try self.name(true);
            if (self.eat("(")) {
                try self.const_op_entry(target, name_id);
                continue;
            }
            const override = self.eat("<-");
            if (!override and !self.eat("=")) return error.ExpectedConstantAssignment;
            const module = if (self.eat("[")) blk: {
                const id = try self.name(false);
                if (!self.eat("]")) return error.ExpectedModuleClose;
                break :blk id;
            } else ast.invalid_id;
            var constant: ast.CfgConst = .{
                .name = name_id,
                .module_name = module,
                .kind = .override_op,
            };
            if (override) {
                constant.override_name = try self.name(true);
            } else switch (try self.value(target)) {
                .int_val => |value_int| {
                    constant.kind = .int_val;
                    constant.int_val = value_int;
                },
                .bool_val => |value_bool| {
                    constant.kind = .bool_val;
                    constant.bool_val = value_bool;
                },
                .str_val, .model_val => |value_str, tag| {
                    constant.kind = if (tag == .str_val) .str_val else .model_val;
                    constant.str_val = value_str;
                },
                .set_vals => |items| {
                    constant.kind = .set_vals;
                    constant.items = items;
                },
            }
            assert(constant.name != ast.invalid_id);
            try target.constants.append(self.gpa, constant);
        }
        assert(self.pos >= start);
        assert(self.peek().kind == .eof or self.section() != null);
    }

    fn const_op_entry(self: *Parser, target: *ast.CfgSpec, name_id: ast.StrId) !void {
        assert(name_id != ast.invalid_id);
        assert(self.pos < self.tokens.len);
        var vals: std.ArrayList(ast.CfgConstVal) = .empty;
        defer vals.deinit(self.gpa);
        while (true) {
            try vals.append(self.gpa, try self.value(target));
            if (self.eat(")")) break;
            if (!self.eat(",")) return error.ExpectedConstantAssignment;
        }
        if (!self.eat("=")) return error.ExpectedConstantAssignment;
        try vals.append(self.gpa, try self.value(target));
        assert(vals.items.len >= 2);
        const range = try ast.AstStore.add_slice(
            ast.CfgConstVal,
            &target.const_items,
            self.gpa,
            vals.items,
        );
        try target.constants.append(self.gpa, .{
            .name = name_id,
            .module_name = ast.invalid_id,
            .kind = .op_table,
            .items = range,
        });
    }

    /// TLC's configuration grammar (`tlc2.tool.impl.ModelConfig.parseValue`) accepts only
    /// unsigned integer tokens, strings, booleans, model values, and sets thereof.
    fn scalar(self: *Parser) !ast.CfgConstVal {
        const token = self.peek();
        assert(token.line > 0);
        assert(token.col > 0);
        if (token.kind == .integer) {
            self.pos += 1;
            return .{ .int_val = try lexer.signed_integer(token, false) };
        }
        if (token.kind == .string) {
            self.pos += 1;
            return .{ .str_val = try lexer.decode_string(self.gpa, self.pool, token) };
        }
        if (token.is("TRUE") or token.is("FALSE")) {
            self.pos += 1;
            return .{ .bool_val = token.is("TRUE") };
        }
        return .{ .model_val = try self.name(false) };
    }

    fn value(self: *Parser, target: *ast.CfgSpec) !ast.CfgConstVal {
        if (!self.eat("{")) return self.scalar();
        var marks: std.ArrayList(u32) = .empty;
        defer marks.deinit(self.gpa);
        var items: std.ArrayList(ast.CfgConstVal) = .empty;
        defer items.deinit(self.gpa);
        try marks.append(self.gpa, 0);
        var empty_allowed = true;
        while (marks.items.len > 0) {
            if (self.eat("{")) {
                try marks.append(self.gpa, @intCast(items.items.len));
                empty_allowed = true;
                continue;
            }
            if (!(empty_allowed and self.peek().is("}"))) {
                try items.append(self.gpa, try self.scalar());
            }
            while (self.eat("}")) {
                const start = marks.pop().?;
                assert(start <= items.items.len);
                const range = try ast.AstStore.add_slice(
                    ast.CfgConstVal,
                    &target.const_items,
                    self.gpa,
                    items.items[start..],
                );
                items.shrinkRetainingCapacity(start);
                if (marks.items.len == 0) {
                    assert(items.items.len == 0);
                    return .{ .set_vals = range };
                }
                try items.append(self.gpa, .{ .set_vals = range });
            }
            if (!self.eat(",")) return error.ExpectedSetSeparator;
            empty_allowed = false;
        }
        unreachable;
    }
};

fn is_operator(text: []const u8) bool {
    assert(text.len > 0);
    assert(text.len <= lexer.source_size_max);
    return std.mem.indexOfScalar(u8, "[]{}(),;", text[0]) == null or
        std.mem.eql(u8, text, "[]");
}

test "parse all official and adversarial configurations" {
    const gpa = std.testing.allocator;
    const probe = lexer.fixtures[0] ++ ".cfg";
    std.Io.Dir.cwd().access(std.testing.io, probe, .{}) catch return error.SkipZigTest;
    inline for (lexer.fixtures) |base| {
        const source = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            base ++ ".cfg",
            gpa,
            .limited(lexer.source_size_max),
        );
        defer gpa.free(source);
        var pool: intern.StringPool = undefined;
        try pool.init_in_place(gpa);
        defer pool.deinit(gpa);
        var cfg: ast.CfgSpec = undefined;
        parse(gpa, &pool, source, &cfg) catch |err| {
            std.debug.print("{s}: {s}\n", .{ base, @errorName(err) });
            return err;
        };
        defer cfg.deinit(gpa);
        try std.testing.expect(cfg.spec_name != ast.invalid_id or
            (cfg.init_name != ast.invalid_id and cfg.next_name != ast.invalid_id));
        try std.testing.expect(cfg.invariants.items.len + cfg.properties.items.len > 0);
    }
}

test "qualified overrides, nested values, and strict booleans" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    try parse(gpa, &pool,
        \\CONSTANTS C <- [Inner] Alias!Op D = {{"a\n"}, 2147483647, TRUE, mv}
        \\CHECK_DEADLOCK FALSE
        \\ACTION_CONSTRAINT Act WF_Act
        \\POSTCONDITION Finish
    , &cfg);
    defer cfg.deinit(gpa);
    const constants = cfg.constants.items;
    try std.testing.expectEqualStrings("Inner", pool.get(constants[0].module_name));
    try std.testing.expectEqualStrings("Alias!Op", pool.get(constants[0].override_name));
    const set = ast.AstStore.get_slice(ast.CfgConstVal, &cfg.const_items, constants[1].items);
    const nested = ast.AstStore.get_slice(ast.CfgConstVal, &cfg.const_items, set[0].set_vals);
    try std.testing.expectEqualStrings("a\n", pool.get(nested[0].str_val));
    try std.testing.expectEqual(@as(i64, std.math.maxInt(i32)), set[1].int_val);
    try std.testing.expect(set[2].bool_val);
    try std.testing.expectEqualStrings("mv", pool.get(set[3].model_val));
    try std.testing.expectEqual(false, cfg.check_deadlock.?);
    try std.testing.expectEqualStrings("WF_Act", pool.get(cfg.action_constraints.items[1]));
    var invalid: ast.CfgSpec = undefined;
    try std.testing.expectError(
        error.ExpectedBoolean,
        parse(gpa, &pool, "CHECK_DEADLOCK Maybe", &invalid),
    );
    try std.testing.expectError(
        error.ExpectedConfigName,
        parse(gpa, &pool, "CONSTANTS NULL = -1", &invalid),
    );
    try std.testing.expectError(
        error.ExpectedConfigName,
        parse(gpa, &pool, "CONSTANTS S = {-1, 1}", &invalid),
    );
}

test "empty list sections parse and single-value sections stay strict" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    try parse(gpa, &pool,
        \\CONSTANTS
        \\INVARIANTS
        \\CONSTRAINTS
        \\ACTION_CONSTRAINTS
        \\SPECIFICATION Spec
        \\PROPERTIES
    , &cfg);
    defer cfg.deinit(gpa);
    try std.testing.expectEqualStrings("Spec", pool.get(cfg.spec_name));
    try std.testing.expectEqual(@as(usize, 0), cfg.constants.items.len);
    try std.testing.expectEqual(@as(usize, 0), cfg.invariants.items.len);
    try std.testing.expectEqual(@as(usize, 0), cfg.properties.items.len);
    try std.testing.expectEqual(@as(usize, 0), cfg.constraints.items.len);
    try std.testing.expectEqual(@as(usize, 0), cfg.action_constraints.items.len);
    var mixed: ast.CfgSpec = undefined;
    try parse(gpa, &pool, "PROPERTIES\nINVARIANT Inv\nCONSTANT N = 3", &mixed);
    defer mixed.deinit(gpa);
    try std.testing.expectEqualStrings("Inv", pool.get(mixed.invariants.items[0]));
    try std.testing.expectEqual(@as(i64, 3), mixed.constants.items[0].int_val);
    const strict = [_][]const u8{
        "INIT",             "NEXT\nINVARIANT I", "SPECIFICATION", "SYMMETRY",
        "VIEW\nPROPERTY P", "ALIAS",             "POSTCONDITION",
    };
    for (strict) |source| {
        var invalid: ast.CfgSpec = undefined;
        try std.testing.expectError(
            error.ExpectedConfigName,
            parse(gpa, &pool, source, &invalid),
        );
    }
    var invalid: ast.CfgSpec = undefined;
    try std.testing.expectError(
        error.ExpectedBoolean,
        parse(gpa, &pool, "CHECK_DEADLOCK\nINVARIANT I", &invalid),
    );
}
