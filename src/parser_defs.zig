const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const Parser = @import("parser.zig").Parser;
const parser_types = @import("parser_types.zig");

const none = ast.invalid_id;
const Range = ast.RangeSlice;

const binary_ops = parser_types.binary_ops;
const postfix_ops = parser_types.postfix_ops;
const Definition = parser_types.Definition;
const Instance = parser_types.Instance;
const Let = parser_types.Let;
const Result = parser_types.Result;
const is_prefix_definition = parser_types.is_prefix_definition;
const is_operator = parser_types.is_operator;
const operand_context = parser_types.operand_context;

pub fn name_list(self: *Parser, multiple: bool) !Range {
    assert(self.pos < self.tokens.len);
    var names: std.ArrayList(ast.StrId) = .empty;
    defer names.deinit(self.scratch);
    try self.collect_names(&names, multiple);
    assert(names.items.len > 0);
    return self.slice(ast.StrId, &self.store.str_ids, names.items);
}

pub fn collect_names(self: *Parser, names: *std.ArrayList(ast.StrId), multiple: bool) !void {
    assert(self.pos < self.tokens.len);
    assert(!self.pool.read_only);
    while (true) {
        try names.append(self.scratch, try self.name(false));
        if (!multiple or !self.eat(",")) break;
    }
}

pub fn collect_var_names(
    self: *Parser,
    names: *std.ArrayList(ast.StrId),
    positions: *std.ArrayList(u64),
) !void {
    assert(self.pos < self.tokens.len);
    assert(names.items.len == positions.items.len);
    while (true) {
        const tok = self.peek(0);
        try names.append(self.scratch, try self.name(false));
        try positions.append(self.scratch, (@as(u64, tok.line) << 32) | tok.col);
        if (!self.eat(",")) break;
    }
}

pub fn let(self: *Parser, input: Let) !void {
    var frame = input;
    assert(self.tokens[frame.start].is("LET"));
    assert(frame.start < self.pos);
    switch (frame.state) {
        .unit => {},
        .definition => try self.add_unit(&frame.defs, &frame.insts, self.result),
        .body => {
            defer frame.defs.deinit(self.scratch);
            defer frame.insts.deinit(self.scratch);
            defer frame.recursive.deinit(self.scratch);
            self.mark_recursive(frame.defs.items, frame.recursive.items);
            self.result = .{ .node = try self.node(frame.start, .{ .let_in = .{
                .defs = try self.slice(ast.DefId, &self.store.def_ids, frame.defs.items),
                .insts = try self.slice(ast.InstId, &self.store.inst_ids, frame.insts.items),
                .body = self.result.node,
            } }) };
            return;
        },
    }
    while (self.eat("RECURSIVE")) try self.declarations(&frame.recursive);
    if (self.eat("IN")) {
        if (frame.defs.items.len == 0 and frame.insts.items.len == 0) {
            return error.ExpectedDefinition;
        }
        frame.state = .body;
        return self.call(.{ .let = frame }, .{ .expr = operand_context(frame.context) });
    }
    frame.state = .definition;
    try self.call(.{ .let = frame }, .{ .definition_start = {} });
}

pub fn definition_start(self: *Parser) !void {
    const start = self.pos;
    const is_local = self.eat("LOCAL");
    assert(self.module_name != none);
    if (self.peek(0).is("INSTANCE")) {
        return self.start_instance(start, none, .{}, is_local);
    }
    assert(start <= self.pos);
    const first = self.peek(0);
    const next_token = self.peek(1);
    var params: std.ArrayList(ast.Param) = .empty;
    defer params.deinit(self.scratch);
    var name_id: ast.StrId = undefined;
    if (first.kind == .op and is_prefix_definition(first) and next_token.kind == .ident) {
        _ = self.next();
        name_id = try self.intern_name(if (first.is("-")) "-." else first.text);
        try params.append(self.scratch, .{ .name = try self.name(false), .arity = 0 });
    } else {
        if (first.kind != .ident) return error.ExpectedDefinition;
        const first_name = try self.name(false);
        name_id = first_name;
        if (self.eat("(")) {
            if (!self.eat(")")) {
                while (true) {
                    if (params.items.len >= std.math.maxInt(u8)) {
                        return error.OperatorArityOverflow;
                    }
                    try params.append(self.scratch, try self.parameter(false));
                    if (!self.eat(",")) break;
                }
                try self.expect(")");
            }
        } else if (self.eat("[")) {
            return self.call(.{ .definition_bounds = .{
                .start = start,
                .name = name_id,
                .params = .{},
                .is_local = is_local,
            } }, .{ .bounds = .{ .require_set = true } });
        } else if (next_token.kind == .op and (postfix_ops.has(next_token.text) or
            (binary_ops.has(next_token.text) and self.peek(1).kind == .ident)))
        {
            _ = self.next();
            name_id = try self.intern_name(next_token.text);
            try params.append(self.scratch, .{ .name = first_name, .arity = 0 });
            if (!postfix_ops.has(next_token.text)) {
                try params.append(self.scratch, .{ .name = try self.name(false), .arity = 0 });
            }
        }
    }
    try self.definition_rhs(.{
        .start = start,
        .name = name_id,
        .params = try self.slice(ast.Param, &self.store.params, params.items),
        .is_local = is_local,
    });
}

pub fn parameter(self: *Parser, recursive: bool) !ast.Param {
    const token = self.peek(0);
    assert(token.line > 0);
    assert(token.col > 0);
    if (token.kind == .ident) {
        const name_id = try self.name(false);
        var arity: u8 = 0;
        if (self.eat("(")) {
            while (true) {
                if (!self.eat("_")) {
                    if (!recursive) return error.ExpectedOperatorParameter;
                    _ = try self.name(false);
                }
                if (arity == std.math.maxInt(u8)) return error.OperatorArityOverflow;
                arity += 1;
                if (!self.eat(",")) break;
            }
            try self.expect(")");
        }
        return .{ .name = name_id, .arity = arity };
    }
    if (self.eat("_")) {
        const operator = self.peek(0);
        if (operator.kind != .op or !is_operator(operator)) return error.ExpectedOperator;
        _ = self.next();
        return .{
            .name = try self.intern_name(operator.text),
            .arity = if (self.eat("_")) 2 else 1,
        };
    }
    if (token.kind == .op and is_prefix_definition(token)) {
        _ = self.next();
        try self.expect("_");
        const operator = if (token.is("-")) "-." else token.text;
        return .{ .name = try self.intern_name(operator), .arity = 1 };
    }
    return error.ExpectedOperatorParameter;
}

pub fn definition_bounds(self: *Parser, input: Definition) !void {
    var frame = input;
    assert(frame.bounds == null);
    assert(frame.start < self.pos);
    frame.bounds = self.result.range;
    try self.expect("]");
    try self.definition_rhs(frame);
}

pub fn definition_rhs(self: *Parser, frame: Definition) !void {
    assert(frame.start < self.pos);
    assert(frame.name != none);
    try self.expect("==");
    if (self.peek(0).is("INSTANCE")) {
        if (frame.bounds != null) return error.UnexpectedInstance;
        return self.start_instance(frame.start, frame.name, frame.params, frame.is_local);
    }
    try self.call(.{ .definition_body = frame }, .{ .expr = .{} });
}

pub fn definition_body(self: *Parser, frame: Definition) !void {
    var body = self.result.node;
    assert(body < self.store.nodes.items.len);
    assert(frame.name != none);
    if (frame.bounds) |range| {
        body = try self.node(frame.start, .{ .fcn_def = .{
            .bounds = range,
            .body = body,
            .rec_name = frame.name,
        } });
    }
    self.result = .{ .definition = try self.store.add_def(self.gpa, .{
        .name = frame.name,
        .params = frame.params,
        .body = body,
        .is_local = frame.is_local,
        .is_recursive = false,
        .inst_id = none,
        .loc = self.loc(frame.start),
    }) };
}

pub fn start_instance(
    self: *Parser,
    start: u32,
    alias: ast.StrId,
    params: Range,
    is_local: bool,
) !void {
    assert(start <= self.pos);
    assert(self.peek(0).is("INSTANCE"));
    try self.expect("INSTANCE");
    const frame: Instance = .{
        .start = start,
        .value = .{
            .alias = alias,
            .module_name = try self.name(false),
            .params = params,
            .substs = .{},
            .is_local = is_local,
            .loc = undefined,
        },
    };
    if (self.eat("WITH")) return self.instance(frame);
    try self.finish_instance(frame);
}

pub fn instance(self: *Parser, input: Instance) !void {
    var frame = input;
    assert(frame.start < self.pos);
    assert(frame.value.module_name != none);
    if (frame.pending != none) {
        try frame.items.append(self.scratch, .{
            .target = frame.pending,
            .expr = self.result.node,
        });
        if (!self.eat(",")) return self.finish_instance(frame);
    }
    const target = self.peek(0);
    if (target.kind != .ident and !is_operator(target)) return error.ExpectedSubstitutionTarget;
    _ = self.next();
    frame.pending = try self.intern_name(target.text);
    try self.expect("<-");
    try self.call(.{ .instance = frame }, .{ .expr = .{ .allow_bare_op = true } });
}

pub fn finish_instance(self: *Parser, input: Instance) !void {
    var frame = input;
    assert(frame.start < self.pos);
    assert(frame.value.module_name != none);
    defer frame.items.deinit(self.scratch);
    frame.value.loc = self.loc(frame.start);
    frame.value.substs = try self.slice(ast.Subst, &self.store.substs, frame.items.items);
    self.result = .{ .instance = try self.store.add_inst(self.gpa, frame.value) };
}

pub fn looks_like_definition(self: *const Parser) bool {
    assert(self.pos < self.tokens.len);
    assert(self.tokens.len == self.pairs.len);
    const first = self.peek(0);
    const second = self.peek(1);
    if (first.kind == .ident) {
        if (second.is("==")) return true;
        if (second.is("(") or second.is("[")) {
            const end = self.pairs[self.pos + 1];
            return end != none and self.tokens[end + 1].is("==");
        }
        if (second.kind == .op and postfix_ops.has(second.text)) return self.peek(2).is("==");
        return second.kind == .op and binary_ops.has(second.text) and
            self.peek(2).kind == .ident and self.peek(3).is("==");
    }
    return first.kind == .op and is_prefix_definition(first) and second.kind == .ident and
        self.peek(2).is("==");
}

pub fn declarations(self: *Parser, into: *std.ArrayList(ast.StrId)) !void {
    assert(self.pos < self.tokens.len);
    assert(!self.pool.read_only);
    while (true) {
        const param = try self.parameter(true);
        try into.append(self.scratch, param.name);
        if (!self.eat(",")) break;
    }
}

pub fn constant_declarations(self: *Parser, into: *std.ArrayList(ast.Param)) !void {
    assert(self.pos < self.tokens.len);
    assert(!self.pool.read_only);
    while (true) {
        const param = try self.parameter(true);
        try into.append(self.scratch, param);
        if (!self.eat(",")) break;
    }
}

pub fn add_unit(
    self: *Parser,
    defs: *std.ArrayList(ast.DefId),
    insts: *std.ArrayList(ast.InstId),
    result: Result,
) !void {
    switch (result) {
        .definition => |id| {
            assert(id < self.store.defs.items.len);
            try defs.append(self.scratch, id);
        },
        .instance => |id| {
            assert(id < self.store.insts.items.len);
            try insts.append(self.scratch, id);
            const inst = self.store.insts.items[id];
            if (inst.alias == none) return;
            assert(self.pool.get(inst.alias).len > 0);
            // A named instance is also a definition so `I!Op` resolves through scope.
            const def_id = try self.store.add_def(self.gpa, .{
                .name = inst.alias,
                .params = inst.params,
                .body = none,
                .is_local = inst.is_local,
                .is_recursive = false,
                .inst_id = id,
                .loc = inst.loc,
            });
            try defs.append(self.scratch, def_id);
        },
        else => unreachable,
    }
}

pub fn mark_recursive(self: *Parser, defs: []const ast.DefId, recursive: []const ast.StrId) void {
    assert(defs.len <= self.store.defs.items.len);
    assert(recursive.len <= self.tokens.len);
    if (recursive.len == 0) return;
    for (defs) |id| {
        const def = &self.store.defs.items[id];
        def.is_recursive = std.mem.indexOfScalar(ast.StrId, recursive, def.name) != null;
    }
}
