//! Snowcat type-expression parser: explicit-stack, frame-driven `TypeParser`.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;

const typecheck = @import("typecheck.zig");
const typecheck_lexer = @import("typecheck_lexer.zig");
const typecheck_store = @import("typecheck_store.zig");
const typecheck_unify = @import("typecheck_unify.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;
const invalid_str = typecheck_store.invalid_str;
const steps_max = typecheck_store.steps_max;
const depth_max = typecheck_store.depth_max;
const Diagnostic = typecheck.Diagnostic;
const TypeField = typecheck_store.TypeField;
const TypeNode = typecheck_store.TypeNode;
const TypeStore = typecheck_store.TypeStore;
const TypeTokKind = typecheck_lexer.TypeTokKind;
const TypeTok = typecheck_lexer.TypeTok;
const is_all_upper_ident = typecheck_lexer.is_all_upper_ident;
const add_diag = typecheck_unify.add_diag;

const TypeParseError = error{ OutOfMemory, BadTypeSyntax };

const TFrameKind = enum(u8) {
    oper_rhs,
    fun_rhs,
    variant_rhs,
    set_arg,
    seq_arg,
    tuple_elems,
    paren_list,
    record_fields,
    variant_case_payload,
};

const TFrame = struct {
    kind: TFrameKind,
    start: u32 = 0,
    aux_str: StrId = invalid_str,
    close_tok: TypeTokKind = .rparen,
    row_tail: TypeId = none_type,
};

pub const AliasEntry = struct {
    raw: []const u8,
    line: u32,
    col: u32,
    resolved: TypeId = none_type,
    state: enum(u8) { unvisited, visiting, done } = .unvisited,
};

pub const TypeParser = struct {
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
    base_line: u32,
    base_col: u32,
    toks: []const TypeTok,
    idx: usize = 0,

    fn peek(self: *const TypeParser) TypeTok {
        assert(self.idx < self.toks.len);
        assert(self.toks[self.toks.len - 1].kind == .eof);
        return self.toks[self.idx];
    }

    fn bump(self: *TypeParser) TypeTok {
        const t = self.peek();
        if (self.idx + 1 < self.toks.len) self.idx += 1;
        assert(self.idx < self.toks.len);
        return t;
    }

    pub fn parse_root(self: *TypeParser) TypeParseError!TypeId {
        assert(self.toks.len > 0);
        assert(self.idx == 0);
        var frames: std.ArrayList(TFrame) = .empty;
        defer frames.deinit(self.gpa);
        var vals: std.ArrayList(TypeId) = .empty;
        defer vals.deinit(self.gpa);
        var field_buf: std.ArrayList(TypeField) = .empty;
        defer field_buf.deinit(self.gpa);

        var expect_primary = true;
        var steps: u32 = 0;
        while (steps < steps_max) : (steps += 1) {
            if (expect_primary) {
                try self.step_primary(&frames, &vals, &field_buf, &expect_primary);
            } else {
                const done = try self.step_reduce(&frames, &vals, &field_buf, &expect_primary);
                if (done) break;
            }
        }
        if (self.peek().kind != .eof or vals.items.len != 1) return error.BadTypeSyntax;
        return vals.items[0];
    }

    fn step_primary(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(expect_primary.*);
        assert(self.idx < self.toks.len);
        if (frames.items.len >= depth_max) return error.BadTypeSyntax;
        const tok = self.peek();
        switch (tok.kind) {
            .ident => try self.parse_ident_primary(frames, vals, expect_primary),
            .alias_ref => {
                _ = self.bump();
                const ty = try self.resolve_alias(tok.text);
                try vals.append(self.gpa, ty);
                expect_primary.* = false;
            },
            .l_tup => {
                _ = self.bump();
                if (self.peek().kind == .r_tup) {
                    _ = self.bump();
                    const empty = try self.ts.add_ids(self.gpa, &.{});
                    try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .tuple = empty }));
                    expect_primary.* = false;
                } else {
                    try frames.append(self.gpa, .{
                        .kind = .tuple_elems,
                        .start = @intCast(vals.items.len),
                    });
                }
            },
            .lparen => try self.parse_lparen_primary(frames, vals, expect_primary),
            .lbrack, .lbrace, .l_row => try self.parse_record_start(
                frames,
                vals,
                field_buf,
                expect_primary,
            ),
            else => return error.BadTypeSyntax,
        }
    }

    fn parse_ident_primary(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        const tok = self.bump();
        assert(tok.kind == .ident);
        assert(tok.text.len > 0);
        if (try self.parse_primitive_ident(tok.text)) |prim_id| {
            try vals.append(self.gpa, prim_id);
            expect_primary.* = false;
            return;
        }
        if (self.peek().kind == .lparen) {
            return self.parse_ident_call_primary(tok.text, frames, vals, expect_primary);
        }
        if (is_all_upper_ident(tok.text)) {
            if (self.aliases.contains(tok.text)) {
                try vals.append(self.gpa, try self.resolve_alias(tok.text));
            } else {
                const sid = try self.strings.intern(self.gpa, tok.text);
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .const_type = sid }));
            }
        } else {
            const sid = try self.strings.intern(self.gpa, tok.text);
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .type_var = sid }));
        }
        expect_primary.* = false;
    }

    fn parse_primitive_ident(self: *TypeParser, text: []const u8) TypeParseError!?TypeId {
        assert(text.len > 0);
        assert(self.ts.nodes.items.len < none_type);
        if (std.mem.eql(u8, text, "Int")) return try self.ts.add(self.gpa, .int);
        if (std.mem.eql(u8, text, "Bool")) return try self.ts.add(self.gpa, .bool_t);
        if (std.mem.eql(u8, text, "Str")) return try self.ts.add(self.gpa, .str);
        if (std.mem.eql(u8, text, "Real")) return try self.ts.add(self.gpa, .real);
        return null;
    }

    fn parse_ident_call_primary(
        self: *TypeParser,
        name: []const u8,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(name.len > 0);
        assert(self.peek().kind == .lparen);
        _ = self.bump();
        if (std.mem.eql(u8, name, "Set")) {
            try frames.append(self.gpa, .{ .kind = .set_arg });
            return;
        }
        if (std.mem.eql(u8, name, "Seq")) {
            try frames.append(self.gpa, .{ .kind = .seq_arg });
            return;
        }
        if (std.mem.eql(u8, name, "Variant")) {
            const vtok = self.bump();
            if (vtok.kind != .ident or self.bump().kind != .rparen) return error.BadTypeSyntax;
            const sid = try self.strings.intern(self.gpa, vtok.text);
            const row = try self.ts.add(self.gpa, .{ .type_var = sid });
            const empty = try self.ts.add_fields(self.gpa, &.{});
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .variant = .{ .cases = empty, .row_tail = row },
            }));
            expect_primary.* = false;
            return;
        }
        const tag_sid = try self.strings.intern(self.gpa, name);
        try frames.append(self.gpa, .{ .kind = .variant_case_payload, .aux_str = tag_sid });
    }

    fn parse_lparen_primary(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        const lp = self.bump();
        assert(lp.kind == .lparen);
        if (self.peek().kind == .rparen) {
            _ = self.bump();
            if (self.peek().kind != .fat_arrow) return error.BadTypeSyntax;
            _ = self.bump();
            try frames.append(self.gpa, .{
                .kind = .oper_rhs,
                .start = @intCast(vals.items.len),
            });
            assert(expect_primary.*);
            return;
        }
        try frames.append(self.gpa, .{
            .kind = .paren_list,
            .start = @intCast(vals.items.len),
        });
    }

    fn parse_record_start(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        const open = self.bump();
        const close_tok: TypeTokKind = switch (open.kind) {
            .lbrack => .rbrack,
            .lbrace => .rbrace,
            .l_row => .r_row,
            else => unreachable,
        };
        assert(close_tok != open.kind);
        if (self.peek().kind == close_tok) {
            _ = self.bump();
            const empty = try self.ts.add_fields(self.gpa, &.{});
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .record = .{ .fields = empty, .row_tail = none_type },
            }));
            expect_primary.* = false;
            return;
        }
        try frames.append(self.gpa, .{
            .kind = .record_fields,
            .start = @intCast(field_buf.items.len),
            .close_tok = close_tok,
        });
        try self.parse_next_record_entry(frames, vals, field_buf, expect_primary);
    }

    fn parse_next_record_entry(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = &frames.items[frames.items.len - 1];
        assert(top.kind == .record_fields);
        const name_tok = self.bump();
        if (name_tok.kind != .ident) return error.BadTypeSyntax;
        if (self.peek().kind == .colon) {
            _ = self.bump();
            top.aux_str = try self.strings.intern(self.gpa, name_tok.text);
            expect_primary.* = true;
            return;
        }
        // Trailing row variable `{ a: Int, b }` or `(| a: Int | b |)`.
        if (self.peek().kind != top.close_tok) return error.BadTypeSyntax;
        _ = self.bump();
        const sid = try self.strings.intern(self.gpa, name_tok.text);
        const tail = try self.ts.add(self.gpa, .{ .type_var = sid });
        try self.finish_record(frames, vals, field_buf, top.start, tail);
        expect_primary.* = false;
    }

    fn finish_record(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        start: u32,
        row_tail: TypeId,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        assert(start <= field_buf.items.len);
        const fs = try self.ts.add_fields(self.gpa, field_buf.items[start..]);
        field_buf.shrinkRetainingCapacity(start);
        _ = frames.pop();
        try vals.append(self.gpa, try self.ts.add(self.gpa, .{
            .record = .{ .fields = fs, .row_tail = row_tail },
        }));
    }

    fn step_reduce(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!bool {
        assert(!expect_primary.*);
        assert(vals.items.len > 0);
        const next_tok = self.peek();
        // Variant union `|` binds tighter than `->` and `=>` (skip if inside `(| ... |)` row).
        if (next_tok.kind == .pipe and !in_row_record(frames)) {
            return self.handle_pipe(frames, vals, field_buf, expect_primary);
        }
        if (frames.items.len > 0 and frames.items[frames.items.len - 1].kind == .variant_rhs) {
            try self.finish_variant_union(frames, vals, field_buf);
            return false;
        }
        // Function arrow `->` (right-associative, tighter than `=>`).
        if (next_tok.kind == .arrow) {
            _ = self.bump();
            try frames.append(self.gpa, .{
                .kind = .fun_rhs,
                .start = @intCast(vals.items.len - 1),
            });
            expect_primary.* = true;
            return false;
        }
        if (frames.items.len > 0 and frames.items[frames.items.len - 1].kind == .fun_rhs) {
            const cod = vals.pop().?;
            const dom = vals.pop().?;
            _ = frames.pop();
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .fun = .{ .dom = dom, .cod = cod },
            }));
            return false;
        }
        // Operator arrow `=>` (single-arg `a => b`, right-associative).
        if (next_tok.kind == .fat_arrow) {
            _ = self.bump();
            try frames.append(self.gpa, .{
                .kind = .oper_rhs,
                .start = @intCast(vals.items.len - 1),
            });
            expect_primary.* = true;
            return false;
        }
        if (frames.items.len > 0 and frames.items[frames.items.len - 1].kind == .oper_rhs) {
            const ret = vals.pop().?;
            const f = frames.pop().?;
            const ps = try self.ts.add_ids(self.gpa, vals.items[f.start..]);
            vals.shrinkRetainingCapacity(f.start);
            try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                .oper = .{ .params = ps, .ret = ret },
            }));
            return false;
        }
        if (frames.items.len == 0) return true;
        try self.close_container_frame(frames, vals, field_buf, expect_primary);
        return false;
    }

    fn handle_pipe(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!bool {
        assert(self.peek().kind == .pipe);
        assert(vals.items.len > 0);
        const top_is_v = frames.items.len > 0 and
            frames.items[frames.items.len - 1].kind == .variant_rhs;
        if (!top_is_v) {
            const lhs = vals.pop().?;
            const node = self.ts.nodes.items[lhs];
            if (node != .variant or node.variant.row_tail != none_type) {
                return error.BadTypeSyntax;
            }
            const fstart: u32 = @intCast(field_buf.items.len);
            try field_buf.appendSlice(self.gpa, self.ts.get_fields(node.variant.cases));
            try frames.append(self.gpa, .{ .kind = .variant_rhs, .start = fstart });
        } else {
            const rhs = vals.pop().?;
            try self.append_variant_piece(frames, rhs, field_buf);
        }
        _ = self.bump();
        expect_primary.* = true;
        return false;
    }

    fn append_variant_piece(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        piece: TypeId,
        field_buf: *std.ArrayList(TypeField),
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = &frames.items[frames.items.len - 1];
        assert(top.kind == .variant_rhs);
        switch (self.ts.nodes.items[piece]) {
            .variant => |vr| {
                try field_buf.appendSlice(self.gpa, self.ts.get_fields(vr.cases));
                if (vr.row_tail != none_type) top.row_tail = vr.row_tail;
            },
            .type_var => {
                if (top.row_tail != none_type) return error.BadTypeSyntax;
                top.row_tail = piece;
            },
            else => return error.BadTypeSyntax,
        }
    }

    fn finish_variant_union(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
    ) TypeParseError!void {
        assert(vals.items.len > 0);
        const rhs = vals.pop().?;
        try self.append_variant_piece(frames, rhs, field_buf);
        const f = frames.pop().?;
        assert(f.kind == .variant_rhs);
        const cases = try self.ts.add_fields(self.gpa, field_buf.items[f.start..]);
        field_buf.shrinkRetainingCapacity(f.start);
        try vals.append(self.gpa, try self.ts.add(self.gpa, .{
            .variant = .{ .cases = cases, .row_tail = f.row_tail },
        }));
    }

    fn close_container_frame(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        assert(vals.items.len > 0);
        const top = frames.items[frames.items.len - 1];
        switch (top.kind) {
            .set_arg, .seq_arg => {
                if (self.bump().kind != .rparen) return error.BadTypeSyntax;
                const inner = vals.pop().?;
                _ = frames.pop();
                const node: TypeNode = if (top.kind == .set_arg)
                    .{ .set = inner }
                else
                    .{ .seq = inner };
                try vals.append(self.gpa, try self.ts.add(self.gpa, node));
            },
            .variant_case_payload => {
                if (self.bump().kind != .rparen) return error.BadTypeSyntax;
                const payload = vals.pop().?;
                _ = frames.pop();
                const cs = try self.ts.add_fields(self.gpa, &.{
                    .{ .name = top.aux_str, .ty = payload },
                });
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{
                    .variant = .{ .cases = cs, .row_tail = none_type },
                }));
            },
            .tuple_elems => {
                if (self.peek().kind == .comma) {
                    _ = self.bump();
                    expect_primary.* = true;
                    return;
                }
                if (self.bump().kind != .r_tup) return error.BadTypeSyntax;
                _ = frames.pop();
                const elems = try self.ts.add_ids(self.gpa, vals.items[top.start..]);
                vals.shrinkRetainingCapacity(top.start);
                try vals.append(self.gpa, try self.ts.add(self.gpa, .{ .tuple = elems }));
            },
            .paren_list => try self.close_paren_list(frames, vals, expect_primary),
            .record_fields => try self.close_record_field(frames, vals, field_buf, expect_primary),
            else => return error.BadTypeSyntax,
        }
    }

    fn close_paren_list(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = frames.items[frames.items.len - 1];
        assert(top.kind == .paren_list);
        if (self.peek().kind == .comma) {
            _ = self.bump();
            expect_primary.* = true;
            return;
        }
        if (self.bump().kind != .rparen) return error.BadTypeSyntax;
        _ = frames.pop();
        if (self.peek().kind == .fat_arrow) {
            _ = self.bump();
            try frames.append(self.gpa, .{ .kind = .oper_rhs, .start = top.start });
            expect_primary.* = true;
            return;
        }
        if (vals.items.len != top.start + 1) return error.BadTypeSyntax;
    }

    fn close_record_field(
        self: *TypeParser,
        frames: *std.ArrayList(TFrame),
        vals: *std.ArrayList(TypeId),
        field_buf: *std.ArrayList(TypeField),
        expect_primary: *bool,
    ) TypeParseError!void {
        assert(frames.items.len > 0);
        const top = frames.items[frames.items.len - 1];
        assert(top.kind == .record_fields);
        const fty = vals.pop().?;
        try field_buf.append(self.gpa, .{ .name = top.aux_str, .ty = fty });
        const sep: TypeTokKind = if (top.close_tok == .r_row) .pipe else .comma;
        if (self.peek().kind == sep) {
            _ = self.bump();
            if (self.peek().kind == top.close_tok) {
                _ = self.bump();
                try self.finish_record(frames, vals, field_buf, top.start, none_type);
                return;
            }
            try self.parse_next_record_entry(frames, vals, field_buf, expect_primary);
            return;
        }
        if (self.bump().kind != top.close_tok) return error.BadTypeSyntax;
        try self.finish_record(frames, vals, field_buf, top.start, none_type);
    }

    fn resolve_alias(self: *TypeParser, name: []const u8) TypeParseError!TypeId {
        assert(name.len > 0);
        const entry = self.aliases.getPtr(name) orelse {
            try add_diag(
                self.gpa,
                self.diags,
                .undeclared_alias,
                self.base_line,
                self.base_col,
                "Undeclared type alias '${s}'.",
                .{name},
            );
            return self.ts.add(self.gpa, .any);
        };
        if (entry.state == .done) {
            assert(entry.resolved != none_type);
            return entry.resolved;
        }
        if (entry.state == .visiting) {
            try add_diag(
                self.gpa,
                self.diags,
                .cyclic_alias,
                entry.line,
                entry.col,
                "Cyclic type alias definition for '{s}'.",
                .{name},
            );
            return self.ts.add(self.gpa, .any);
        }
        return self.ts.add(self.gpa, .any);
    }
};

fn in_row_record(frames: *const std.ArrayList(TFrame)) bool {
    assert(frames.items.len <= depth_max + 4);
    if (frames.items.len == 0) return false;
    const top = frames.items[frames.items.len - 1];
    assert(@backingInt(top.kind) < 16);
    return top.kind == .record_fields and top.close_tok == .r_row;
}
