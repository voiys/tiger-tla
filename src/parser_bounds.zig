const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");
const Parser = @import("parser.zig").Parser;
const parser_types = @import("parser_types.zig");

const none = ast.invalid_id;
const NodeId = ast.NodeId;
const brace_open = "{";
const brace_close = "}";

const Context = parser_types.Context;
const Bounds = parser_types.Bounds;
const BoundExpr = parser_types.BoundExpr;
const Record = parser_types.Record;
const Except = parser_types.Except;
const If = parser_types.If;
const Case = parser_types.Case;
const Junction = parser_types.Junction;
const Frame = parser_types.Frame;
const introduces_bound_header = parser_types.introduces_bound_header;
const operand_context = parser_types.operand_context;
const subscript_context = parser_types.subscript_context;

pub fn bounds(self: *Parser, input: Bounds) !void {
    var frame = input;
    assert(frame.values.items.len < self.tokens.len);
    if (frame.waiting) {
        assert(frame.names.len > 0);
        try frame.values.append(self.scratch, .{
            .names = frame.names,
            .is_tuple = frame.tuple,
            .set_node = self.result.node,
        });
        if (frame.single or !self.eat(",")) return self.finish_bounds(frame);
    }
    frame.tuple = self.eat("<<");
    frame.names = try self.name_list(!frame.single or frame.tuple);
    if (frame.tuple) try self.expect(">>");
    if (self.eat("\\in")) {
        frame.waiting = true;
        return self.call(.{ .bounds = frame }, .{ .expr = .{} });
    }
    if (frame.require_set or frame.tuple or frame.values.items.len != 0) {
        return error.ExpectedBoundSet;
    }
    try frame.values.append(self.scratch, .{
        .names = frame.names,
        .is_tuple = false,
        .set_node = none,
    });
    try self.finish_bounds(frame);
}

pub fn finish_bounds(self: *Parser, frame: Bounds) !void {
    assert(frame.values.items.len > 0);
    assert(!frame.single or frame.values.items.len == 1);
    var values = frame.values;
    defer values.deinit(self.scratch);
    self.result = .{ .range = try self.slice(ast.Bound, &self.store.bounds, values.items) };
}

pub fn start_bounds(self: *Parser, bound: BoundExpr) !void {
    assert(bound.range == null);
    assert(bound.start < self.pos);
    try self.call(.{ .bound_expr = bound }, .{ .bounds = .{
        .require_set = switch (bound.kind) {
            .forall, .exists, .choose => false,
            .set_map, .set_filter, .function => true,
        },
        .single = bound.kind == .choose or bound.kind == .set_filter,
    } });
}

pub fn bound_expr(self: *Parser, input: BoundExpr) !void {
    var bound = input;
    assert(bound.start < self.pos);
    assert(self.pos < self.tokens.len);
    if (bound.range == null) {
        bound.range = self.result.range;
        if (bound.kind == .set_map) {
            try self.expect(brace_close);
            self.result = .{ .node = try self.node(bound.start, .{ .set_map = .{
                .elem = bound.element,
                .bounds = bound.range.?,
            } }) };
            return;
        }
        try self.expect(if (bound.kind == .function) "|->" else ":");
        return self.call(.{ .bound_expr = bound }, .{ .expr = operand_context(bound.context) });
    }
    const body = self.result.node;
    const range = bound.range.?;
    const expr: ast.Expr = switch (bound.kind) {
        .forall, .exists => .{ .quant = .{
            .is_forall = bound.kind == .forall,
            .bounds = range,
            .body = body,
        } },
        .choose => .{ .choose = .{
            .bound = self.store.bounds.items[range.start],
            .body = body,
        } },
        .set_filter => blk: {
            try self.expect(brace_close);
            break :blk .{ .set_filter = .{
                .bound = self.store.bounds.items[range.start],
                .pred = body,
            } };
        },
        .function => blk: {
            try self.expect("]");
            break :blk .{ .fcn_def = .{ .bounds = range, .body = body, .rec_name = none } };
        },
        .set_map => unreachable,
    };
    self.result = .{ .node = try self.node(bound.start, expr) };
}

pub fn set_start(self: *Parser, start: u32) !void {
    assert(self.tokens[start].is(brace_open));
    assert(self.pos == start + 1);
    if (self.peek(0).is(brace_close)) return self.sequence(.{ .kind = .set, .start = start });
    if (self.bound_head(start + 1, false) and self.top_marker(start, ":", ",")) {
        return self.start_bounds(.{ .kind = .set_filter, .start = start, .context = .{} });
    }
    try self.call(.{ .set = start }, .{ .expr = .{} });
}

pub fn set_tail(self: *Parser, start: u32) !void {
    const first = self.result.node;
    assert(first < self.store.nodes.items.len);
    assert(self.tokens[start].is(brace_open));
    if (self.eat(":")) {
        return self.start_bounds(.{
            .kind = .set_map,
            .start = start,
            .context = .{},
            .element = first,
        });
    }
    var values: std.ArrayList(NodeId) = .empty;
    try values.append(self.scratch, first);
    if (self.eat(brace_close)) {
        defer values.deinit(self.scratch);
        self.result = .{ .node = try self.op(start, .set_enum, values.items) };
        return;
    }
    try self.expect(",");
    try self.call(.{ .sequence = .{
        .kind = .set,
        .start = start,
        .values = values,
        .waiting = true,
    } }, .{ .expr = .{} });
}

pub fn bracket_start(self: *Parser, start: u32, context: Context) !void {
    assert(self.tokens[start].is("["));
    assert(self.pos == start + 1);
    const first = self.peek(0);
    const second = self.peek(1);
    if ((first.kind == .ident or first.kind == .keyword) and
        (second.is("|->") or second.is(":")))
    {
        return self.record(.{ .start = start, .is_record = second.is("|->") });
    }
    if (self.bound_head(start + 1, true) and self.top_marker(start, "|->", "->")) {
        return self.start_bounds(.{ .kind = .function, .start = start, .context = .{} });
    }
    try self.call(.{ .bracket = .{ .start = start, .context = context } }, .{ .expr = .{} });
}

pub fn bracket_tail(self: *Parser, start: u32, context: Context) !void {
    const value = self.result.node;
    assert(self.tokens[start].is("["));
    assert(value < self.store.nodes.items.len);
    if (self.eat("EXCEPT")) {
        try self.except(.{ .start = start, .base = value });
    } else if (self.eat("->")) {
        try self.call(.{ .fn_set = .{ .start = start, .domain = value } }, .{ .expr = .{} });
    } else if (self.eat("]_")) {
        try self.call(
            .{ .action = .{ .start = start, .kind = .box_act, .action = value } },
            .{ .expr = subscript_context(context) },
        );
    } else {
        return error.ExpectedBracketForm;
    }
}

pub fn bound_head(self: *const Parser, start: u32, multiple: bool) bool {
    assert(start < self.tokens.len);
    assert(start == self.pos);
    var index = start;
    if (self.tokens[index].is("<<")) {
        const close = self.pairs[index];
        assert(close != none);
        index += 1;
        while (index < close) {
            if (self.tokens[index].kind != .ident) return false;
            index += 1;
            if (index == close) break;
            if (!self.tokens[index].is(",")) return false;
            index += 1;
            if (index == close) return false;
        }
        if (close == start + 1 or !self.tokens[close].is(">>")) return false;
        index = close + 1;
    } else {
        while (self.tokens[index].kind == .ident) {
            index += 1;
            if (!multiple or !self.tokens[index].is(",")) break;
            index += 1;
        }
    }
    return index > start and self.tokens[index].is("\\in");
}

pub fn top_marker(self: *const Parser, open: u32, want: []const u8, stop: []const u8) bool {
    const close = self.pairs[open];
    assert(close != none);
    assert(close > open);
    var index = open + 1;
    var bound_headers: u32 = 0;
    // `->` tokens still owed to CASE arms (`CASE p -> e [] q -> f`), not to the bracket.
    var case_arrows: u32 = 0;
    var in_case = false;
    while (index < close) {
        const token = self.tokens[index];
        if (want[0] == ':') {
            if (introduces_bound_header(token)) bound_headers += 1;
            if (token.is(":") and bound_headers > 0) {
                bound_headers -= 1;
                index += 1;
                continue;
            }
        }
        if (token.is("CASE") or (in_case and token.is("[]"))) {
            in_case = true;
            case_arrows += 1;
        } else if (case_arrows > 0 and token.is("->")) {
            case_arrows -= 1;
            index += 1;
            continue;
        }
        if (bound_headers == 0) {
            if (token.is(want)) return true;
            if (token.is(stop)) return false;
        }
        const pair = self.pairs[index];
        index = if (pair != none) pair + 1 else index + 1;
    }
    return false;
}

pub fn record(self: *Parser, input: Record) !void {
    var frame = input;
    assert(self.tokens[frame.start].is("["));
    assert(frame.fields.items.len < self.tokens.len);
    if (frame.pending != none) {
        for (frame.fields.items) |field| {
            if (field.name == frame.pending) return error.DuplicateRecordField;
        }
        try frame.fields.append(self.scratch, .{
            .name = frame.pending,
            .node = self.result.node,
        });
        if (self.eat("]")) {
            defer frame.fields.deinit(self.scratch);
            const range = try self.slice(
                ast.FieldNode,
                &self.store.field_nodes,
                frame.fields.items,
            );
            self.result = .{ .node = try self.node(frame.start, if (frame.is_record)
                .{ .record = range }
            else
                .{ .record_set = range }) };
            return;
        }
        try self.expect(",");
    }
    frame.pending = try self.name(true);
    try self.expect(if (frame.is_record) "|->" else ":");
    try self.call(.{ .record = frame }, .{ .expr = .{} });
}

pub fn except(self: *Parser, input: Except) !void {
    var frame = input;
    assert(self.tokens[frame.start].is("["));
    assert(frame.base < self.store.nodes.items.len);
    switch (frame.state) {
        .update => try self.expect("!"),
        .key => try frame.path.append(self.scratch, .{
            .is_field = false,
            .key_node = self.result.node,
            .field_name = none,
        }),
        .value => {
            const path = try self.slice(
                ast.ExceptPathElem,
                &self.store.except_paths,
                frame.path.items,
            );
            try frame.updates.append(self.scratch, .{
                .path = path,
                .value = self.result.node,
            });
            if (self.eat("]")) {
                defer frame.updates.deinit(self.scratch);
                defer frame.path.deinit(self.scratch);
                self.result = .{ .node = try self.node(frame.start, .{ .except = .{
                    .base = frame.base,
                    .updates = try self.slice(
                        ast.ExceptUpdate,
                        &self.store.except_updates,
                        frame.updates.items,
                    ),
                } }) };
                return;
            }
            try self.expect(",");
            try self.expect("!");
            frame.path.clearRetainingCapacity();
        },
    }
    while (self.eat(".")) {
        try frame.path.append(self.scratch, .{
            .is_field = true,
            .field_name = try self.name(true),
            .key_node = none,
        });
    }
    if (self.eat("[")) {
        frame.state = .key;
        return self.call(.{ .except = frame }, .{ .sequence = .{
            .kind = .except_key,
            .start = self.pos - 1,
        } });
    }
    if (frame.path.items.len == 0) return error.ExpectedExceptPath;
    try self.expect("=");
    frame.state = .value;
    try self.call(.{ .except = frame }, .{ .expr = .{} });
}

pub fn branch(self: *Parser, input: If) !void {
    var frame = input;
    const value = self.result.node;
    assert(value < self.store.nodes.items.len);
    assert(self.tokens[frame.start].is("IF"));
    if (frame.cond == none) {
        frame.cond = value;
        try self.expect("THEN");
    } else if (frame.then_br == none) {
        frame.then_br = value;
        try self.expect("ELSE");
    } else {
        self.result = .{ .node = try self.node(frame.start, .{ .if_expr = .{
            .cond = frame.cond,
            .then_br = frame.then_br,
            .else_br = value,
        } }) };
        return;
    }
    try self.call(.{ .branch = frame }, .{ .expr = operand_context(frame.context) });
}

pub fn cases(self: *Parser, input: Case) !void {
    var frame = input;
    assert(self.tokens[frame.start].is("CASE"));
    assert(frame.arms.items.len < self.tokens.len);
    const context = operand_context(frame.context);
    switch (frame.state) {
        .arm => {},
        .guard => {
            frame.guard = self.result.node;
            try self.expect("->");
            frame.state = .body;
            return self.call(.{ .cases = frame }, .{ .expr = context });
        },
        .body => {
            try frame.arms.append(self.scratch, .{
                .guard = frame.guard,
                .body = self.result.node,
            });
            if (!self.eat("[]")) return self.finish_case(frame, none);
        },
        .other => return self.finish_case(frame, self.result.node),
    }
    const other = self.eat("OTHER");
    if (other) try self.expect("->");
    frame.state = if (other) .other else .guard;
    try self.call(.{ .cases = frame }, .{ .expr = context });
}

pub fn finish_case(self: *Parser, input: Case, other: NodeId) !void {
    var frame = input;
    assert(other != none or frame.arms.items.len > 0);
    assert(frame.start < self.pos);
    defer frame.arms.deinit(self.scratch);
    self.result = .{ .node = try self.node(frame.start, .{ .case_expr = .{
        .arms = try self.slice(ast.CaseArm, &self.store.case_arms, frame.arms.items),
        .other = other,
    } }) };
}

pub fn fairness(self: *Parser, start: u32, kind: ast.OpKind, subscript: NodeId) !void {
    assert(kind == .wf or kind == .sf);
    assert(start < self.pos);
    if (subscript == none) {
        const vars = self.result.node;
        try self.expect("(");
        try self.push(.{ .fairness = .{ .start = start, .kind = kind, .subscript = vars } });
        return self.call(.{ .close = ")" }, .{ .expr = .{} });
    }
    self.result = .{ .node = try self.op(start, kind, &.{ subscript, self.result.node }) };
}

pub fn junction(self: *Parser, input: Junction) !void {
    var frame = input;
    const bullet = self.tokens[frame.start];
    assert(bullet.is("/\\") or bullet.is("\\/"));
    assert(frame.start <= self.pos);
    if (self.pos > frame.start) try frame.items.append(self.scratch, self.result.node);
    const token = self.peek(0);
    if (token.col == bullet.col and self.eat(bullet.text)) {
        return self.call(.{ .junction = frame }, .{ .expr = .{ .bullet_col = bullet.col } });
    }
    assert(frame.items.items.len > 0);
    defer frame.items.deinit(self.scratch);
    const kind: ast.OpKind = if (bullet.is("/\\")) .conj_list else .disj_list;
    self.result = .{ .node = try self.op(frame.start, kind, frame.items.items) };
}

pub fn start_named_body(self: *Parser, start: u32, context: Context, token: lexer.Token) !void {
    assert(start < self.pos);
    assert(token.is("LAMBDA") or token.is("\\AA") or token.is("\\EE"));
    var continuation: Frame = undefined;
    if (token.is("LAMBDA")) {
        var params: std.ArrayList(ast.Param) = .empty;
        defer params.deinit(self.scratch);
        while (true) {
            try params.append(self.scratch, .{ .name = try self.name(false), .arity = 0 });
            if (!self.eat(",")) break;
        }
        continuation = .{ .lambda = .{
            .start = start,
            .params = try self.slice(ast.Param, &self.store.params, params.items),
        } };
    } else {
        continuation = .{ .temporal = .{
            .start = start,
            .is_forall = token.is("\\AA"),
            .names = try self.name_list(true),
        } };
    }
    try self.expect(":");
    try self.call(continuation, .{ .expr = operand_context(context) });
}
