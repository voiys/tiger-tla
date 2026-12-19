//! Snowcat typechecker type store: hash-consed `TypeNode`s, fresh type variables and
//! iterative `format_type` rendering.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const RangeSlice = ast.RangeSlice;

const typecheck = @import("typecheck.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;

pub const invalid_str: StrId = intern.invalid_id;

pub const steps_max: u32 = 1 << 20;

pub const depth_max: u32 = 256;

comptime {
    assert(none_type == 0xFFFF_FFFF);
    assert(depth_max >= 64);
}

// ============================================================ Type Arena

pub const TypeField = struct {
    name: StrId,
    ty: TypeId,
};

pub const TypeNode = union(enum) {
    any,
    int,
    bool_t,
    str,
    real,
    const_type: StrId,
    type_var: StrId,
    meta_var: u32,
    set: TypeId,
    seq: TypeId,
    tuple: RangeSlice,
    fun: struct { dom: TypeId, cod: TypeId },
    oper: struct { params: RangeSlice, ret: TypeId },
    record: struct { fields: RangeSlice, row_tail: TypeId },
    variant: struct { cases: RangeSlice, row_tail: TypeId },
};

pub const TypeStore = struct {
    nodes: std.ArrayList(TypeNode) = .empty,
    uf: std.ArrayList(TypeId) = .empty,
    type_ids: std.ArrayList(TypeId) = .empty,
    fields: std.ArrayList(TypeField) = .empty,
    next_meta: u32 = 0,

    pub fn deinit(self: *TypeStore, gpa: Allocator) void {
        assert(self.nodes.items.len == self.uf.items.len);
        assert(self.nodes.items.len <= 1 << 22);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn add(self: *TypeStore, gpa: Allocator, n: TypeNode) Allocator.Error!TypeId {
        assert(self.nodes.items.len == self.uf.items.len);
        const id: TypeId = @intCast(self.nodes.items.len);
        assert(id < none_type);
        try self.nodes.append(gpa, n);
        try self.uf.append(gpa, id);
        return id;
    }

    pub fn fresh_meta(self: *TypeStore, gpa: Allocator) Allocator.Error!TypeId {
        assert(self.nodes.items.len == self.uf.items.len);
        const m = self.next_meta;
        self.next_meta += 1;
        const id = try self.add(gpa, .{ .meta_var = m });
        assert(self.uf.items[id] == id);
        return id;
    }

    pub fn add_ids(
        self: *TypeStore,
        gpa: Allocator,
        xs: []const TypeId,
    ) Allocator.Error!RangeSlice {
        assert(xs.len <= 1 << 16);
        const start: u32 = @intCast(self.type_ids.items.len);
        try self.type_ids.appendSlice(gpa, xs);
        assert(self.type_ids.items.len == start + xs.len);
        return .{ .start = start, .len = @intCast(xs.len) };
    }

    pub fn add_fields(
        self: *TypeStore,
        gpa: Allocator,
        fs: []const TypeField,
    ) Allocator.Error!RangeSlice {
        assert(fs.len <= 1 << 16);
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(gpa, fs);
        assert(self.fields.items.len == start + fs.len);
        return .{ .start = start, .len = @intCast(fs.len) };
    }

    pub fn get_ids(self: *const TypeStore, r: RangeSlice) []const TypeId {
        assert(@as(usize, r.start) + @as(usize, r.len) <= self.type_ids.items.len);
        assert(r.len <= 1 << 16);
        return self.type_ids.items[r.start .. r.start + r.len];
    }

    pub fn get_fields(self: *const TypeStore, r: RangeSlice) []const TypeField {
        assert(@as(usize, r.start) + @as(usize, r.len) <= self.fields.items.len);
        assert(r.len <= 1 << 16);
        return self.fields.items[r.start .. r.start + r.len];
    }

    /// Iterative Union-Find root lookup with path halving.
    pub fn find(self: *TypeStore, id0: TypeId) TypeId {
        assert(id0 < self.uf.items.len);
        var id = id0;
        var guard: u32 = 0;
        while (self.uf.items[id] != id) : (guard += 1) {
            assert(guard < steps_max);
            const p = self.uf.items[id];
            self.uf.items[id] = self.uf.items[p];
            id = self.uf.items[id];
        }
        assert(self.uf.items[id] == id);
        return id;
    }

    /// Iterative read-only Union-Find root lookup.
    pub fn find_const(self: *const TypeStore, id0: TypeId) TypeId {
        assert(id0 < self.uf.items.len);
        var id = id0;
        var guard: u32 = 0;
        while (self.uf.items[id] != id) : (guard += 1) {
            assert(guard < steps_max);
            id = self.uf.items[id];
        }
        assert(self.uf.items[id] == id);
        return id;
    }

    /// Iterative occurs check: true if `meta_root` appears anywhere inside `target`.
    pub fn occurs(self: *TypeStore, gpa: Allocator, meta_root: TypeId, target: TypeId) !bool {
        assert(meta_root < self.nodes.items.len);
        assert(target < self.nodes.items.len);
        var stack: std.ArrayList(TypeId) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, target);
        var steps: u32 = 0;
        while (stack.items.len > 0) : (steps += 1) {
            assert(steps < steps_max);
            const cur = self.find(stack.pop().?);
            if (cur == meta_root) return true;
            switch (self.nodes.items[cur]) {
                .set => |e| try stack.append(gpa, e),
                .seq => |e| try stack.append(gpa, e),
                .tuple => |r| try stack.appendSlice(gpa, self.get_ids(r)),
                .fun => |f| {
                    try stack.append(gpa, f.dom);
                    try stack.append(gpa, f.cod);
                },
                .oper => |o| {
                    try stack.appendSlice(gpa, self.get_ids(o.params));
                    try stack.append(gpa, o.ret);
                },
                .record => |rec| {
                    for (self.get_fields(rec.fields)) |f| try stack.append(gpa, f.ty);
                    if (rec.row_tail != none_type) try stack.append(gpa, rec.row_tail);
                },
                .variant => |vr| {
                    for (self.get_fields(vr.cases)) |c| try stack.append(gpa, c.ty);
                    if (vr.row_tail != none_type) try stack.append(gpa, vr.row_tail);
                },
                else => {},
            }
        }
        return false;
    }

    /// Iterative instantiation: replaces every `.type_var(s)` with a fresh `.meta_var`
    /// consistently across the type term (zero recursion).
    pub fn instantiate(self: *TypeStore, gpa: Allocator, root: TypeId) !TypeId {
        assert(root < self.nodes.items.len);
        var var_map: std.AutoHashMapUnmanaged(StrId, TypeId) = .empty;
        defer var_map.deinit(gpa);
        var memo: std.AutoHashMapUnmanaged(TypeId, TypeId) = .empty;
        defer memo.deinit(gpa);
        var stack: std.ArrayList(TypeId) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, root);

        var steps: u32 = 0;
        while (stack.items.len > 0) : (steps += 1) {
            assert(steps < steps_max);
            const top = self.find(stack.items[stack.items.len - 1]);
            if (memo.contains(top)) {
                _ = stack.pop();
                continue;
            }
            const before = stack.items.len;
            try self.push_unvisited_kids(gpa, top, &memo, &stack);
            if (stack.items.len > before) continue;
            const built = try self.clone_inst_node(gpa, top, &var_map, &memo);
            try memo.put(gpa, top, built);
            _ = stack.pop();
        }
        const out = memo.get(self.find(root)).?;
        assert(out < self.nodes.items.len);
        return out;
    }

    fn push_unvisited_kids(
        self: *TypeStore,
        gpa: Allocator,
        id: TypeId,
        memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
        stack: *std.ArrayList(TypeId),
    ) !void {
        assert(id < self.nodes.items.len);
        assert(stack.items.len > 0);
        switch (self.nodes.items[id]) {
            .set => |e| try push_if_missing(gpa, self.find(e), memo, stack),
            .seq => |e| try push_if_missing(gpa, self.find(e), memo, stack),
            .tuple => |r| for (self.get_ids(r)) |e| {
                try push_if_missing(gpa, self.find(e), memo, stack);
            },
            .fun => |f| {
                try push_if_missing(gpa, self.find(f.dom), memo, stack);
                try push_if_missing(gpa, self.find(f.cod), memo, stack);
            },
            .oper => |o| {
                for (self.get_ids(o.params)) |e| {
                    try push_if_missing(gpa, self.find(e), memo, stack);
                }
                try push_if_missing(gpa, self.find(o.ret), memo, stack);
            },
            .record => |rec| {
                for (self.get_fields(rec.fields)) |f| {
                    try push_if_missing(gpa, self.find(f.ty), memo, stack);
                }
                if (rec.row_tail != none_type) {
                    try push_if_missing(gpa, self.find(rec.row_tail), memo, stack);
                }
            },
            .variant => |vr| {
                for (self.get_fields(vr.cases)) |c| {
                    try push_if_missing(gpa, self.find(c.ty), memo, stack);
                }
                if (vr.row_tail != none_type) {
                    try push_if_missing(gpa, self.find(vr.row_tail), memo, stack);
                }
            },
            else => {},
        }
    }

    fn clone_inst_node(
        self: *TypeStore,
        gpa: Allocator,
        id: TypeId,
        var_map: *std.AutoHashMapUnmanaged(StrId, TypeId),
        memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
    ) !TypeId {
        assert(id < self.nodes.items.len);
        assert(self.uf.items[id] == id);
        return switch (self.nodes.items[id]) {
            .type_var => |sv| blk: {
                if (var_map.get(sv)) |existing| break :blk existing;
                const m = try self.fresh_meta(gpa);
                try var_map.put(gpa, sv, m);
                break :blk m;
            },
            .set => |e| self.add(gpa, .{ .set = memo.get(self.find(e)).? }),
            .seq => |e| self.add(gpa, .{ .seq = memo.get(self.find(e)).? }),
            .tuple => |r| blk: {
                const orig = self.get_ids(r);
                const buf = try gpa.alloc(TypeId, orig.len);
                defer gpa.free(buf);
                for (orig, 0..) |e, k| buf[k] = memo.get(self.find(e)).?;
                break :blk self.add(gpa, .{ .tuple = try self.add_ids(gpa, buf) });
            },
            .fun => |f| self.add(gpa, .{ .fun = .{
                .dom = memo.get(self.find(f.dom)).?,
                .cod = memo.get(self.find(f.cod)).?,
            } }),
            .oper => |o| blk: {
                const orig = self.get_ids(o.params);
                const buf = try gpa.alloc(TypeId, orig.len);
                defer gpa.free(buf);
                for (orig, 0..) |e, k| buf[k] = memo.get(self.find(e)).?;
                const ret = memo.get(self.find(o.ret)).?;
                break :blk self.add(gpa, .{ .oper = .{
                    .params = try self.add_ids(gpa, buf),
                    .ret = ret,
                } });
            },
            .record => |rec| blk: {
                const fs = try self.clone_fields(gpa, rec.fields, memo);
                const tail = if (rec.row_tail != none_type)
                    memo.get(self.find(rec.row_tail)).?
                else
                    none_type;
                break :blk self.add(gpa, .{ .record = .{ .fields = fs, .row_tail = tail } });
            },
            .variant => |vr| blk: {
                const cs = try self.clone_fields(gpa, vr.cases, memo);
                const tail = if (vr.row_tail != none_type)
                    memo.get(self.find(vr.row_tail)).?
                else
                    none_type;
                break :blk self.add(gpa, .{ .variant = .{ .cases = cs, .row_tail = tail } });
            },
            else => id,
        };
    }

    fn clone_fields(
        self: *TypeStore,
        gpa: Allocator,
        r: RangeSlice,
        memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
    ) !RangeSlice {
        const orig = self.get_fields(r);
        assert(orig.len <= 1 << 16);
        const buf = try gpa.alloc(TypeField, orig.len);
        defer gpa.free(buf);
        for (orig, 0..) |f, k| {
            buf[k] = .{ .name = f.name, .ty = memo.get(self.find(f.ty)).? };
        }
        assert(buf.len == orig.len);
        return self.add_fields(gpa, buf);
    }
};

fn push_if_missing(
    gpa: Allocator,
    id: TypeId,
    memo: *const std.AutoHashMapUnmanaged(TypeId, TypeId),
    stack: *std.ArrayList(TypeId),
) !void {
    assert(id != none_type);
    assert(stack.items.len < steps_max);
    if (!memo.contains(id)) try stack.append(gpa, id);
}

// ============================================================ Iterative Type Formatter

const FmtFrame = union(enum) {
    ty: TypeId,
    text: []const u8,
};

/// Formats a type in canonical Snowcat TS 1.2 syntax (zero recursion).
pub fn format_type(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    root: TypeId,
) ![]u8 {
    assert(root < ts.nodes.items.len);
    assert(strings.count() < intern.invalid_id);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var stack: std.ArrayList(FmtFrame) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .ty = root });

    var steps: u32 = 0;
    while (stack.items.len > 0) : (steps += 1) {
        if (steps >= 4096) {
            try out.appendSlice(gpa, "...");
            break;
        }
        const item = stack.pop().?;
        switch (item) {
            .text => |t| try out.appendSlice(gpa, t),
            .ty => |raw_id| try fmt_push_node(
                gpa,
                ts,
                strings,
                ts.find_const(raw_id),
                &out,
                &stack,
            ),
        }
    }
    return out.toOwnedSlice(gpa);
}

fn fmt_push_node(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    id: TypeId,
    out: *std.ArrayList(u8),
    stack: *std.ArrayList(FmtFrame),
) !void {
    assert(id < ts.nodes.items.len);
    assert(ts.uf.items[id] == id);
    switch (ts.nodes.items[id]) {
        .any => try out.appendSlice(gpa, "Any"),
        .int => try out.appendSlice(gpa, "Int"),
        .bool_t => try out.appendSlice(gpa, "Bool"),
        .str => try out.appendSlice(gpa, "Str"),
        .real => try out.appendSlice(gpa, "Real"),
        .const_type => |s| try out.appendSlice(gpa, strings.get(s)),
        .type_var => |s| try out.appendSlice(gpa, strings.get(s)),
        .meta_var => |m| {
            var buf: [16]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "t{d}", .{m}) catch unreachable;
            try out.appendSlice(gpa, s);
        },
        .set => |e| {
            try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = e });
            try stack.append(gpa, .{ .text = "Set(" });
        },
        .seq => |e| {
            try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = e });
            try stack.append(gpa, .{ .text = "Seq(" });
        },
        .tuple => |r| try fmt_push_seq(gpa, ts.get_ids(r), "<<", ">>", stack),
        .fun => |f| {
            try stack.append(gpa, .{ .ty = f.cod });
            try stack.append(gpa, .{ .text = " -> " });
            const dom_r = ts.find_const(f.dom);
            const need_p = ts.nodes.items[dom_r] == .fun or ts.nodes.items[dom_r] == .oper;
            if (need_p) try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = f.dom });
            if (need_p) try stack.append(gpa, .{ .text = "(" });
        },
        .oper => |o| {
            try stack.append(gpa, .{ .ty = o.ret });
            try stack.append(gpa, .{ .text = " => " });
            try fmt_push_seq(gpa, ts.get_ids(o.params), "(", ")", stack);
        },
        .record => |rec| try fmt_push_record(gpa, ts, strings, rec.fields, rec.row_tail, stack),
        .variant => |vr| try fmt_push_variant(gpa, ts, strings, vr.cases, vr.row_tail, stack),
    }
}

fn fmt_push_seq(
    gpa: Allocator,
    ids: []const TypeId,
    open: []const u8,
    close: []const u8,
    stack: *std.ArrayList(FmtFrame),
) !void {
    assert(open.len > 0);
    assert(close.len > 0);
    assert(ids.len <= 1 << 16);
    try stack.append(gpa, .{ .text = close });
    var i: usize = ids.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .ty = ids[i] });
        if (i > 0) try stack.append(gpa, .{ .text = ", " });
    }
    try stack.append(gpa, .{ .text = open });
}

fn fmt_push_record(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    fields_r: RangeSlice,
    tail: TypeId,
    stack: *std.ArrayList(FmtFrame),
) !void {
    const fs = ts.get_fields(fields_r);
    assert(fs.len <= 1 << 16);
    assert(tail == none_type or tail < ts.nodes.items.len);
    try stack.append(gpa, .{ .text = " }" });
    if (tail != none_type) {
        try stack.append(gpa, .{ .ty = tail });
        if (fs.len > 0) try stack.append(gpa, .{ .text = ", " });
    }
    var i: usize = fs.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .ty = fs[i].ty });
        try stack.append(gpa, .{ .text = ": " });
        try stack.append(gpa, .{ .text = strings.get(fs[i].name) });
        if (i > 0) try stack.append(gpa, .{ .text = ", " });
    }
    try stack.append(gpa, .{ .text = "{ " });
}

fn fmt_push_variant(
    gpa: Allocator,
    ts: *const TypeStore,
    strings: *const intern.StringPool,
    cases_r: RangeSlice,
    tail: TypeId,
    stack: *std.ArrayList(FmtFrame),
) !void {
    const cs = ts.get_fields(cases_r);
    assert(cs.len <= 1 << 16);
    assert(tail == none_type or tail < ts.nodes.items.len);
    if (cs.len == 0) {
        if (tail != none_type) {
            try stack.append(gpa, .{ .text = ")" });
            try stack.append(gpa, .{ .ty = tail });
            try stack.append(gpa, .{ .text = "Variant(" });
        } else {
            try stack.append(gpa, .{ .text = "Variant()" });
        }
        return;
    }
    if (tail != none_type) {
        try stack.append(gpa, .{ .ty = tail });
        try stack.append(gpa, .{ .text = " | " });
    }
    var i: usize = cs.len;
    while (i > 0) {
        i -= 1;
        try stack.append(gpa, .{ .text = ")" });
        try stack.append(gpa, .{ .ty = cs[i].ty });
        try stack.append(gpa, .{ .text = "(" });
        try stack.append(gpa, .{ .text = strings.get(cs[i].name) });
        if (i > 0) try stack.append(gpa, .{ .text = " | " });
    }
}
