const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");
const Parser = @import("parser.zig").Parser;
const parser_types = @import("parser_types.zig");

const none = ast.invalid_id;
const NodeId = ast.NodeId;
const Range = ast.RangeSlice;
const brace_open = "{";
const brace_close = "}";

const Operator = parser_types.Operator;
const binary_ops = parser_types.binary_ops;
const prefix_ops = parser_types.prefix_ops;
const postfix_ops = parser_types.postfix_ops;
const Context = parser_types.Context;
const ExprTail = parser_types.ExprTail;
const Binary = parser_types.Binary;
const Sequence = parser_types.Sequence;
const Frame = parser_types.Frame;
const unit_keywords = parser_types.unit_keywords;
const is_operator = parser_types.is_operator;
const is_bang_part = parser_types.is_bang_part;
const operand_context = parser_types.operand_context;
const subscript_context = parser_types.subscript_context;

pub fn expression(self: *Parser, context: Context) !void {
    const start = self.pos;
    const token = self.peek(0);
    assert(start < self.tokens.len);
    if (token.kind == .eof or token.col <= context.bullet_col) {
        return error.ExpectedExpression;
    }
    try self.push(.{ .tail = .{ .context = context, .start = start } });
    _ = self.next();
    if (try self.literal(start, token)) |value| {
        self.result = .{ .node = value };
        return;
    }
    assert(self.pos == start + 1);
    switch (token.kind) {
        .ident => self.result = .{ .node = try self.identifier(start, token.text) },
        .op, .keyword => try self.special(start, context, token),
        else => return error.ExpectedExpression,
    }
}

/// Interns string literals after all identifiers in the module (matching SANY's pass-2
/// `StringNode` interning order so record field order matches Java TLC).
pub fn intern_pending_strings(self: *Parser) !void {
    assert(!self.pool.read_only);
    assert(self.pending_strs.items.len <= self.tokens.len);
    for (self.pending_strs.items) |ps| {
        assert(ps.node < self.store.nodes.items.len);
        assert(ps.token < self.tokens.len);
        self.pos = ps.token;
        const sid = try lexer.decode_string(self.gpa, self.pool, self.tokens[ps.token]);
        self.store.nodes.items[ps.node] = .{ .str_lit = sid };
    }
}

pub fn literal(self: *Parser, start: u32, token: lexer.Token) !?NodeId {
    assert(self.pos == start + 1);
    assert(self.tokens[start].kind == token.kind);
    const value: ast.Expr = switch (token.kind) {
        .integer => .{ .int_lit = lexer.literal_integer(token, false) },
        .string => .{ .str_lit = none },
        else => if (token.is("TRUE") or token.is("FALSE"))
            .{ .bool_lit = token.is("TRUE") }
        else if (token.is("@"))
            .{ .at_val = {} }
        else
            return null,
    };
    const id = try self.node(start, value);
    if (token.kind == .string) {
        try self.pending_strs.append(self.scratch, .{ .node = id, .token = start });
    }
    return id;
}

pub fn identifier(self: *Parser, start: u32, text: []const u8) !NodeId {
    assert(start < self.pos);
    assert(text.len > 0);
    return self.node(start, .{ .ident = .{
        .name = try self.intern_name(text),
        .module_alias = none,
    } });
}

pub fn special(self: *Parser, start: u32, context: Context, token: lexer.Token) !void {
    assert(token.kind == .op or token.kind == .keyword);
    assert(self.pos == start + 1);
    if (context.allow_bare_op and is_operator(token) and self.ends_operator_arg()) {
        self.result = .{ .node = try self.operator_reference(start, token) };
    } else if (prefix_ops.get(token.text)) |op_info| {
        try self.start_prefix(start, context, op_info);
    } else if (token.is("(")) {
        try self.call(.{ .close = ")" }, .{ .expr = .{} });
    } else if (token.is("/\\") or token.is("\\/")) {
        self.pos = start;
        try self.junction(.{ .start = start });
    } else if (token.is("<<")) {
        try self.sequence(.{ .kind = .tuple, .start = start, .context = context });
    } else if (token.is(brace_open)) {
        try self.set_start(start);
    } else if (token.is("[")) {
        try self.bracket_start(start, context);
    } else if (token.is("\\A") or token.is("\\E") or token.is("CHOOSE")) {
        try self.start_bounds(.{
            .kind = if (token.is("CHOOSE"))
                .choose
            else if (token.is("\\A"))
                .forall
            else
                .exists,
            .start = start,
            .context = context,
        });
    } else if (token.is("IF")) {
        try self.call(
            .{ .branch = .{ .start = start, .context = context } },
            .{ .expr = operand_context(context) },
        );
    } else if (token.is("CASE")) {
        try self.cases(.{ .start = start, .context = context });
    } else if (token.is("LET")) {
        try self.let(.{ .start = start, .context = context });
    } else if (token.is("WF_") or token.is("SF_")) {
        const kind: ast.OpKind = if (token.is("WF_")) .wf else .sf;
        try self.call(
            .{ .fairness = .{ .start = start, .kind = kind } },
            .{ .expr = subscript_context(context) },
        );
    } else if (token.is("LAMBDA") or token.is("\\AA") or token.is("\\EE")) {
        try self.start_named_body(start, context, token);
    } else if (token.is("BOOLEAN") or token.is("STRING") or is_operator(token)) {
        if (is_operator(token) and !self.peek(0).is("(")) return error.ExpectedExpression;
        self.result = .{ .node = try self.identifier(start, token.text) };
    } else {
        return error.ExpectedExpression;
    }
}

pub fn start_prefix(self: *Parser, start: u32, context: Context, info: Operator) !void {
    assert(info.kind != null);
    assert(start < self.pos);
    if (info.kind.? == .neg and self.peek(0).kind == .integer and
        self.peek(0).magnitude == @as(u64, std.math.maxInt(i64)) + 1)
    {
        const token = self.next();
        self.result = .{ .node = try self.node(start, .{
            .int_lit = lexer.literal_integer(token, true),
        }) };
        return;
    }
    try self.call(
        .{ .prefix = .{ .start = start, .op = info, .context = context } },
        .{ .expr = .{ .min = info.hi + 1, .bullet_col = context.bullet_col } },
    );
}

pub fn finish_prefix(self: *Parser, start: u32, info: Operator, context: Context) !void {
    const token = self.peek(0);
    assert(info.kind != null);
    assert(start < self.pos);
    if (token.col > context.bullet_col and token.kind == .op) {
        if (binary_ops.get(token.text)) |next_op| {
            if (next_op.lo <= info.hi and next_op.hi >= info.lo) {
                return error.PrecedenceConflict;
            }
        }
    }
    self.result = .{ .node = try self.op(start, info.kind.?, &.{self.result.node}) };
}

pub fn expression_tail(self: *Parser, input: ExprTail) !void {
    var tail = input;
    if (tail.left == none) tail.left = self.result.node;
    assert(tail.left < self.store.nodes.items.len);
    assert(tail.start < self.pos);
    while (self.peek(0).col > tail.context.bullet_col) {
        const token = self.peek(0);
        if (token.kind != .op) break;
        if (token.is("!") and is_bang_part(self.peek(1))) {
            if (try self.parse_bang(&tail)) return;
        } else if (self.eat(".")) {
            const field = try self.name(true);
            tail.left = try self.node(tail.start, .{
                .field_access = .{ .rec = tail.left, .field = field },
            });
        } else if (token.is("[") or (token.is("(") and !tail.context.subscript)) {
            const indices = token.is("[");
            _ = self.next();
            const continuation = Frame{ .call = .{
                .start = tail.start,
                .callee = tail.left,
                .indices = indices,
            } };
            tail.left = none;
            try self.push(.{ .tail = tail });
            return self.call(continuation, .{ .sequence = .{
                .start = self.pos - 1,
                .kind = if (indices) .indices else .arguments,
            } });
        } else if (tail.context.subscript) {
            break;
        } else if (postfix_ops.has(token.text)) {
            _ = self.next();
            tail.left = if (token.is("'"))
                try self.op(tail.start, .prime, &.{tail.left})
            else
                try self.operator_application(tail.start, token, &.{tail.left});
        } else if (self.eat("::")) {
            return self.start_label(tail);
        } else {
            const info = binary_ops.get(token.text) orelse break;
            if (info.lo < tail.context.min) break;
            const operator = self.pos;
            _ = self.next();
            try self.binary_operand(.{ .tail = tail, .token = operator, .op = info });
            return;
        }
    }
    self.result = .{ .node = tail.left };
}

pub fn binary_operand(self: *Parser, frame: Binary) !void {
    assert(frame.token < self.pos);
    assert(frame.tail.left != none);
    if (frame.op.lo > 12 and self.peek(0).is("-")) return error.PrecedenceConflict;
    try self.call(.{ .binary = frame }, .{ .expr = .{
        .min = frame.op.hi + 1,
        .bullet_col = frame.tail.context.bullet_col,
    } });
}

pub fn binary(self: *Parser, input: Binary) !void {
    var frame = input;
    const right = self.result.node;
    const start = frame.tail.start;
    assert(right < self.store.nodes.items.len);
    assert(frame.tail.left < self.store.nodes.items.len);
    if (frame.op.kind == .cross) {
        if (frame.cross.items.len == 0) try frame.cross.append(self.scratch, frame.tail.left);
        try frame.cross.append(self.scratch, right);
        if (self.peek(0).col > frame.tail.context.bullet_col and self.eat("\\X")) {
            return self.binary_operand(frame);
        }
        frame.tail.left = try self.op(start, .cross, frame.cross.items);
        frame.cross.deinit(self.scratch);
    } else if (frame.op.kind) |kind| {
        frame.tail.left = try self.op(start, kind, &.{ frame.tail.left, right });
    } else {
        frame.tail.left = try self.operator_application(
            start,
            self.tokens[frame.token],
            &.{ frame.tail.left, right },
        );
    }
    try self.push(.{ .tail = frame.tail });
}

pub fn operator_application(
    self: *Parser,
    start: u32,
    token: lexer.Token,
    items: []const NodeId,
) !NodeId {
    assert(start < self.pos);
    assert(token.kind == .op);
    const args = try self.slice(NodeId, &self.store.node_ids, items);
    return self.node(start, .{ .apply = .{
        .op_name = try self.intern_name(token.text),
        .module_alias = none,
        .args = args,
    } });
}

pub fn ends_operator_arg(self: *const Parser) bool {
    const token = self.peek(0);
    assert(token.line > 0);
    assert(token.col > 0);
    return token.is(",") or token.is(")") or token.kind == .end or
        token.kind == .eof or token.kind == .sep or token.is("IN") or
        (token.kind == .keyword and unit_keywords.has(token.text)) or
        self.looks_like_definition();
}

pub fn operator_reference(self: *Parser, start: u32, token: lexer.Token) !NodeId {
    assert(start + 1 == self.pos);
    assert(is_operator(token));
    const is_neg_sym = token.is("-.");
    const binary_op = if (is_neg_sym) null else binary_ops.get(token.text);
    const prefix = if (is_neg_sym or binary_op != null) null else prefix_ops.get(token.text);
    const kind: ast.OpKind = if (is_neg_sym)
        .neg
    else if (binary_op) |found|
        found.kind orelse return self.identifier(start, token.text)
    else if (prefix) |found|
        found.kind.?
    else if (token.is("'"))
        .prime
    else
        return self.identifier(start, token.text);
    const arity: u8 = if (binary_op != null) 2 else 1;
    var params: [2]ast.Param = undefined;
    var args: [2]NodeId = undefined;
    for (([_][]const u8{ "_a", "_b" })[0..arity], 0..) |name_text, index| {
        params[index] = .{ .name = try self.intern_name(name_text), .arity = 0 };
        args[index] = try self.identifier(start, name_text);
    }
    return self.node(start, .{ .lambda = .{
        .params = try self.slice(ast.Param, &self.store.params, params[0..arity]),
        .body = try self.op(start, kind, args[0..arity]),
    } });
}

pub fn parse_bang(self: *Parser, tail: *ExprTail) !bool {
    assert(self.peek(0).is("!"));
    assert(tail.left < self.store.nodes.items.len);
    const p1 = self.peek(1);
    if (p1.is("(")) {
        _ = self.next();
        _ = self.next();
        const base = tail.left;
        tail.left = none;
        try self.push(.{ .tail = tail.* });
        try self.call(
            .{ .subexpr_args = .{ .start = tail.start, .base = base } },
            .{ .sequence = .{ .start = self.pos - 1, .kind = .arguments } },
        );
        return true;
    }
    const part: ?ast.SubexprPart = if (p1.kind == .integer) blk: {
        if (p1.magnitude == 0 or p1.magnitude > std.math.maxInt(u32)) {
            return error.InvalidSubexprIndex;
        }
        break :blk .{ .index = @intCast(p1.magnitude) };
    } else if (p1.is("<<"))
        .left
    else if (p1.is(">>"))
        .right
    else if (p1.is(":"))
        .body
    else if (p1.is("@"))
        .at
    else
        null;
    if (part) |sp| {
        _ = self.next();
        _ = self.next();
        tail.left = try self.node(tail.start, .{ .subexpr = .{
            .base = tail.left,
            .part = sp,
        } });
        return false;
    }
    const prev = self.store.node(tail.left);
    if (prev == .ident or prev == .apply) {
        tail.left = try self.qualify(tail.start, tail.left);
    } else {
        _ = self.next();
        const member = try self.intern_name(self.next().text);
        tail.left = try self.node(tail.start, .{ .subexpr = .{
            .base = tail.left,
            .part = .{ .name = member },
        } });
    }
    return false;
}

pub fn start_label(self: *Parser, tail: ExprTail) !void {
    assert(tail.left < self.store.nodes.items.len);
    assert(tail.start < self.pos);
    var lab_name: ast.StrId = none;
    var lab_params: Range = .{};
    switch (self.store.node(tail.left)) {
        .ident => |id| if (id.module_alias == none) {
            lab_name = id.name;
        },
        .apply => |ap| if (ap.module_alias == none) {
            lab_name = ap.op_name;
            const args = ast.AstStore.get_slice(NodeId, &self.store.node_ids, ap.args);
            var names: std.ArrayList(ast.StrId) = .empty;
            defer names.deinit(self.scratch);
            var all_ident = true;
            for (args) |arg| {
                switch (self.store.node(arg)) {
                    .ident => |ai| if (ai.module_alias == none) {
                        try names.append(self.scratch, ai.name);
                    } else {
                        all_ident = false;
                    },
                    else => all_ident = false,
                }
            }
            if (all_ident and names.items.len > 0) {
                lab_params = try self.slice(ast.StrId, &self.store.str_ids, names.items);
            }
        },
        else => {},
    }
    if (lab_name != none) {
        return self.call(
            .{ .label = .{ .start = tail.start, .name = lab_name, .params = lab_params } },
            .{ .expr = operand_context(tail.context) },
        );
    }
    return self.push(.{ .expr = operand_context(tail.context) });
}

pub fn qualify(self: *Parser, start: u32, left: NodeId) !NodeId {
    assert(self.peek(0).is("!"));
    assert(left < self.store.nodes.items.len);
    const previous = self.store.node(left);
    const name_id = switch (previous) {
        .ident => |ident| ident.name,
        .apply => |apply| apply.op_name,
        else => return error.InvalidInstanceSelector,
    };
    const module_alias = switch (previous) {
        .ident => |ident| ident.module_alias,
        .apply => |apply| apply.module_alias,
        else => unreachable,
    };
    _ = self.next();
    const member = try self.intern_name(self.next().text);
    const alias = try self.join_alias(module_alias, name_id);
    switch (previous) {
        .apply => |apply| return self.node(start, .{ .apply = .{
            .op_name = member,
            .module_alias = alias,
            .args = apply.args,
        } }),
        else => return self.node(start, .{
            .ident = .{ .name = member, .module_alias = alias },
        }),
    }
}

pub fn join_alias(self: *Parser, alias: ast.StrId, name_id: ast.StrId) !ast.StrId {
    assert(name_id < self.pool.count());
    assert(alias == none or alias < self.pool.count());
    if (alias == none) return name_id;
    const text = try std.fmt.allocPrint(
        self.scratch,
        "{s}!{s}",
        .{ self.pool.get(alias), self.pool.get(name_id) },
    );
    defer self.scratch.free(text);
    return self.intern_name(text);
}

pub fn sequence(self: *Parser, input: Sequence) !void {
    var seq = input;
    assert(seq.start < self.pos);
    assert(seq.values.items.len < self.tokens.len);
    const close: []const u8 = switch (seq.kind) {
        .tuple => ">>",
        .set => brace_close,
        .arguments => ")",
        .indices, .except_key => "]",
    };
    const token = self.peek(0);
    const at_close = token.is(close) or (seq.kind == .tuple and token.is(">>_"));
    if (seq.waiting) {
        try seq.values.append(self.scratch, self.result.node);
        if (!at_close) try self.expect(",");
    }
    if (!at_close) {
        seq.waiting = true;
        return self.call(.{ .sequence = seq }, .{
            .expr = .{ .allow_bare_op = seq.kind == .arguments },
        });
    }
    _ = self.next();
    defer seq.values.deinit(self.scratch);
    if (token.is(">>_")) {
        if (seq.values.items.len != 1) return error.ExpectedSingleAction;
        return self.call(.{ .action = .{
            .start = seq.start,
            .kind = .angle_act,
            .action = seq.values.items[0],
        } }, .{ .expr = subscript_context(seq.context) });
    }
    switch (seq.kind) {
        .tuple, .set => self.result = .{ .node = try self.op(
            seq.start,
            if (seq.kind == .tuple) .tuple else .set_enum,
            seq.values.items,
        ) },
        .arguments, .indices => {
            if (seq.kind == .indices and seq.values.items.len == 0) {
                return error.ExpectedExpression;
            }
            self.result = .{ .range = try self.slice(
                NodeId,
                &self.store.node_ids,
                seq.values.items,
            ) };
        },
        .except_key => self.result = .{ .node = switch (seq.values.items.len) {
            0 => return error.ExpectedExpression,
            1 => seq.values.items[0],
            else => try self.op(seq.start, .tuple, seq.values.items),
        } },
    }
}

pub fn finish_call(self: *Parser, start: u32, callee: NodeId, indices: bool) !void {
    assert(start < self.pos);
    assert(callee < self.store.nodes.items.len);
    var args = self.result.range;
    const value = self.store.node(callee);
    const expr: ast.Expr = blk: {
        if (indices) break :blk .{ .fcn_apply = .{ .fcn = callee, .args = args } };
        switch (value) {
            .ident => |id| {
                const op_text = self.pool.get(id.name);
                if (id.module_alias == none) {
                    if (binary_ops.get(op_text)) |info| {
                        if (args.len != 2) return error.InvalidOperatorArity;
                        if (info.kind) |kind| {
                            break :blk .{ .op = .{ .kind = kind, .args = args } };
                        }
                    }
                    if (postfix_ops.has(op_text) or std.mem.eql(u8, op_text, "-.")) {
                        if (args.len != 1) return error.InvalidOperatorArity;
                        if (std.mem.eql(u8, op_text, "'")) {
                            break :blk .{ .op = .{ .kind = .prime, .args = args } };
                        }
                        if (std.mem.eql(u8, op_text, "-.")) {
                            break :blk .{ .op = .{ .kind = .neg, .args = args } };
                        }
                    }
                }
                break :blk .{ .apply = .{
                    .op_name = id.name,
                    .module_alias = id.module_alias,
                    .args = args,
                } };
            },
            .apply => |apply| if (apply.module_alias != none) {
                args = try self.join_args(apply.args, args);
                break :blk .{ .apply = .{
                    .op_name = apply.op_name,
                    .module_alias = apply.module_alias,
                    .args = args,
                } };
            },
            else => {},
        }
        break :blk .{ .apply_expr = .{ .callee = callee, .args = args } };
    };
    self.result = .{ .node = try self.node(start, expr) };
}

pub fn join_args(self: *Parser, first: Range, second: Range) !Range {
    assert(first.start + first.len <= self.store.node_ids.items.len);
    assert(second.start + second.len <= self.store.node_ids.items.len);
    const list = &self.store.node_ids;
    try list.ensureUnusedCapacity(self.gpa, first.len + second.len);
    const start: u32 = @intCast(list.items.len);
    list.appendSliceAssumeCapacity(ast.AstStore.get_slice(NodeId, list, first));
    list.appendSliceAssumeCapacity(ast.AstStore.get_slice(NodeId, list, second));
    return .{ .start = start, .len = first.len + second.len };
}
