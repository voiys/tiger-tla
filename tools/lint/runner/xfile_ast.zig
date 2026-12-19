//! Pure-Zig iterative AST child traversal helpers for `xfile_recursion.zig`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Ast = std.zig.Ast;
const NodeList = std.ArrayList(Ast.Node.Index);

pub fn isContainer(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .container_decl,
        .container_decl_trailing,
        .container_decl_two,
        .container_decl_two_trailing,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => true,
        else => false,
    };
}

pub fn isImportTag(tag: Ast.Node.Tag) bool {
    return tag == .builtin_call_two or tag == .builtin_call_two_comma or
        tag == .builtin_call or tag == .builtin_call_comma;
}

fn pushOpt(a: Allocator, out: *NodeList, n: Ast.Node.OptionalIndex) !void {
    assert(n == .none or @backingInt(n) < std.math.maxInt(u32));
    assert(out.items.len < std.math.maxInt(u32));
    if (n.unwrap()) |idx| {
        if (idx != .root) try out.append(a, idx);
    }
}

fn pushArr(a: Allocator, out: *NodeList, items: []const Ast.Node.Index) !void {
    assert(items.len <= 16);
    assert(out.items.len < std.math.maxInt(u32));
    for (items) |idx| {
        if (idx != .root) try out.append(a, idx);
    }
}

fn pushSub(a: Allocator, tree: Ast, out: *NodeList, r: Ast.Node.SubRange) !void {
    const items = tree.extraDataSlice(r, Ast.Node.Index);
    assert(items.len <= tree.nodes.len);
    assert(out.items.len < std.math.maxInt(u32));
    for (items) |idx| {
        if (idx != .root) try out.append(a, idx);
    }
}

fn pushAsm(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !void {
    assert(tree.nodeTag(n) == .@"asm");
    const tmpl, const ei = tree.nodeData(n).node_and_extra;
    const ex = tree.extraData(ei, Ast.Node.Asm);
    if (tmpl != .root) try out.append(a, tmpl);
    const items = tree.extraDataSlice(
        .{ .start = ex.items_start, .end = ex.items_end },
        Ast.Node.Index,
    );
    assert(items.len <= tree.nodes.len);
    for (items) |it| {
        if (tree.nodeTag(it) == .asm_input) {
            const expr = tree.nodeData(it).node_and_token[0];
            if (expr != .root) try out.append(a, expr);
        } else if (tree.nodeTag(it) == .asm_output) {
            const mt = tree.nodeMainToken(it);
            if (tree.tokenTag(mt + 4) == .arrow) {
                try pushOpt(a, out, tree.nodeData(it).opt_node_and_token[0]);
            }
        }
    }
    try pushOpt(a, out, ex.clobbers);
}

fn pushDeclOrSlice(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !bool {
    const tag = tree.nodeTag(n);
    assert(tag != .root);
    switch (tag) {
        .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
            const v = tree.fullVarDecl(n).?.ast;
            try pushOpt(a, out, v.type_node);
            try pushOpt(a, out, v.align_node);
            try pushOpt(a, out, v.addrspace_node);
            try pushOpt(a, out, v.section_node);
            try pushOpt(a, out, v.init_node);
        },
        .assign_destructure => {
            const ei, const val = tree.nodeData(n).extra_and_node;
            const cnt = tree.extra_data[@backingInt(ei)];
            const s: Ast.ExtraIndex = @fromBackingInt(@intCast(@backingInt(ei) + 1));
            const e: Ast.ExtraIndex = @fromBackingInt(@intCast(@backingInt(s) + cnt));
            try pushSub(a, tree, out, .{ .start = s, .end = e });
            if (val != .root) try out.append(a, val);
        },
        .array_type_sentinel => {
            const v = tree.arrayTypeSentinel(n).ast;
            try pushArr(a, out, &.{ v.elem_count, v.elem_type });
            try pushOpt(a, out, v.sentinel);
        },
        .ptr_type_aligned, .ptr_type_sentinel, .ptr_type => {
            const v = tree.fullPtrType(n).?.ast;
            try pushOpt(a, out, v.sentinel);
            try pushOpt(a, out, v.align_node);
            try pushOpt(a, out, v.addrspace_node);
            if (v.child_type != .root) try out.append(a, v.child_type);
        },
        .ptr_type_bit_range => {
            const v = tree.ptrTypeBitRange(n).ast;
            try pushOpt(a, out, v.align_node);
            try pushOpt(a, out, v.bit_range_start);
            try pushOpt(a, out, v.bit_range_end);
            try pushOpt(a, out, v.addrspace_node);
            if (v.child_type != .root) try out.append(a, v.child_type);
        },
        .slice_open, .slice, .slice_sentinel => {
            const v = tree.fullSlice(n).?.ast;
            try pushArr(a, out, &.{ v.sliced, v.start });
            try pushOpt(a, out, v.end);
            try pushOpt(a, out, v.sentinel);
        },
        else => return false,
    }
    return true;
}

fn pushControlOrField(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !void {
    const tag = tree.nodeTag(n);
    assert(tag != .root);
    switch (tag) {
        .while_simple, .while_cont, .@"while" => {
            const v = tree.fullWhile(n).?.ast;
            try pushArr(a, out, &.{ v.cond_expr, v.then_expr });
            try pushOpt(a, out, v.cont_expr);
            try pushOpt(a, out, v.else_expr);
        },
        .@"for" => {
            const ei, const ex = tree.nodeData(n).@"for";
            const base = @backingInt(ei);
            const end_ei: Ast.ExtraIndex = @fromBackingInt(@intCast(base + ex.inputs));
            try pushSub(a, tree, out, .{ .start = ei, .end = end_ei });
            const raw_then = tree.extra_data[base + ex.inputs];
            const then_n: Ast.Node.Index = @fromBackingInt(@intCast(raw_then));
            if (then_n != .root) try out.append(a, then_n);
            if (ex.has_else) {
                const raw_e = tree.extra_data[base + ex.inputs + 1];
                try pushOpt(a, out, @fromBackingInt(@intCast(raw_e)));
            }
        },
        .@"if", .if_simple => {
            const v = tree.fullIf(n).?.ast;
            try pushArr(a, out, &.{ v.cond_expr, v.then_expr });
            try pushOpt(a, out, v.else_expr);
        },
        .container_field => {
            const v = tree.containerField(n).ast;
            try pushOpt(a, out, v.type_expr);
            try pushOpt(a, out, v.align_expr);
            try pushOpt(a, out, v.value_expr);
        },
        .@"asm" => try pushAsm(a, tree, n, out),
        else => {},
    }
}

fn pushUnaryOrPair(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !bool {
    const tag = tree.nodeTag(n);
    assert(out.items.len < std.math.maxInt(u32));
    switch (tag) {
        .bool_not,
        .negation,
        .bit_not,
        .negation_wrap,
        .address_of,
        .@"try",
        .optional_type,
        .deref,
        .@"suspend",
        .@"resume",
        .@"comptime",
        .@"nosuspend",
        .@"defer",
        .@"errdefer",
        => {
            const c = tree.nodeData(n).node;
            if (c != .root) try out.append(a, c);
        },
        .@"return" => try pushOpt(a, out, tree.nodeData(n).opt_node),
        .call_one,
        .call_one_comma,
        .struct_init_one,
        .struct_init_one_comma,
        .container_field_init,
        .for_range,
        => {
            const lhs, const rhs = tree.nodeData(n).node_and_opt_node;
            if (lhs != .root) try out.append(a, lhs);
            try pushOpt(a, out, rhs);
        },
        .array_init_dot_two,
        .array_init_dot_two_comma,
        .struct_init_dot_two,
        .struct_init_dot_two_comma,
        .block_two,
        .block_two_semicolon,
        .builtin_call_two,
        .builtin_call_two_comma,
        .container_decl_two,
        .container_decl_two_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        => {
            const lhs, const rhs = tree.nodeData(n).opt_node_and_opt_node;
            try pushOpt(a, out, lhs);
            try pushOpt(a, out, rhs);
        },
        .field_access, .unwrap_optional, .grouped_expression, .asm_simple => {
            const c = tree.nodeData(n).node_and_token[0];
            if (c != .root) try out.append(a, c);
        },
        .anyframe_type => {
            const c = tree.nodeData(n).token_and_node[1];
            if (c != .root) try out.append(a, c);
        },
        .@"break", .@"continue" => try pushOpt(a, out, tree.nodeData(n).opt_token_and_opt_node[1]),
        else => return false,
    }
    return true;
}

fn pushBinary(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !bool {
    const tag = tree.nodeTag(n);
    assert(out.items.len < std.math.maxInt(u32));
    switch (tag) {
        .@"catch",
        .equal_equal,
        .bang_equal,
        .less_than,
        .greater_than,
        .less_or_equal,
        .greater_or_equal,
        .assign_mul,
        .assign_div,
        .assign_mod,
        .assign_add,
        .assign_sub,
        .assign_shl,
        .assign_shl_sat,
        .assign_shr,
        .assign_bit_and,
        .assign_bit_xor,
        .assign_bit_or,
        .assign_mul_wrap,
        .assign_add_wrap,
        .assign_sub_wrap,
        .assign_mul_sat,
        .assign_add_sat,
        .assign_sub_sat,
        .assign,
        .merge_error_sets,
        .mul,
        .div,
        .mod,
        .mul_wrap,
        .mul_sat,
        .add,
        .sub,
        .array_cat,
        .add_wrap,
        .sub_wrap,
        .add_sat,
        .sub_sat,
        .shl,
        .shl_sat,
        .shr,
        .bit_and,
        .bit_xor,
        .bit_or,
        .@"orelse",
        .bool_and,
        .bool_or,
        .array_type,
        .array_access,
        .array_init_one,
        .array_init_one_comma,
        .switch_range,
        .fn_decl,
        .container_field_align,
        .error_union,
        .for_simple,
        => {
            const lhs, const rhs = tree.nodeData(n).node_and_node;
            try pushArr(a, out, &.{ lhs, rhs });
            return true;
        },
        else => return false,
    }
}

fn pushRangeOrSwitch(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !bool {
    const tag = tree.nodeTag(n);
    assert(out.items.len < std.math.maxInt(u32));
    switch (tag) {
        .root => if (tree.mode == .zig) try pushSub(a, tree, out, tree.nodeData(.root).extra_range),
        .array_init_dot,
        .array_init_dot_comma,
        .struct_init_dot,
        .struct_init_dot_comma,
        .builtin_call,
        .builtin_call_comma,
        .container_decl,
        .container_decl_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .block,
        .block_semicolon,
        => try pushSub(a, tree, out, tree.nodeData(n).extra_range),
        .array_init,
        .array_init_comma,
        .struct_init,
        .struct_init_comma,
        .call,
        .call_comma,
        .@"switch",
        .switch_comma,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => {
            const prefix, const ei = tree.nodeData(n).node_and_extra;
            if (prefix != .root) try out.append(a, prefix);
            try pushSub(a, tree, out, tree.extraData(ei, Ast.Node.SubRange));
        },
        .switch_case_one, .switch_case_inline_one => {
            const v, const t = tree.nodeData(n).opt_node_and_node;
            try pushOpt(a, out, v);
            if (t != .root) try out.append(a, t);
        },
        .switch_case, .switch_case_inline => {
            const ei, const t = tree.nodeData(n).extra_and_node;
            try pushSub(a, tree, out, tree.extraData(ei, Ast.Node.SubRange));
            if (t != .root) try out.append(a, t);
        },
        else => return false,
    }
    return true;
}

pub fn pushChildren(a: Allocator, tree: Ast, n: Ast.Node.Index, out: *NodeList) !void {
    const start_len = out.items.len;
    assert(start_len < std.math.maxInt(u32));
    if (try pushRangeOrSwitch(a, tree, n, out)) return;
    if (try pushUnaryOrPair(a, tree, n, out)) return;
    if (try pushBinary(a, tree, n, out)) return;
    if (try pushDeclOrSlice(a, tree, n, out)) return;
    try pushControlOrField(a, tree, n, out);
    assert(out.items.len >= start_len);
}
