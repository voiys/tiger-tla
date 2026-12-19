//! Typed JSON <-> TLA+ value matcher (`$set`, `$model`, `$fcn`, `$type`).

const std = @import("std");
const assert = std.debug.assert;
const json_doc = @import("json_doc.zig");
const json_match = @import("json_match.zig");
const trace_types = @import("trace_types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const JsonDoc = json_doc.JsonDoc;
const none_u32 = trace_types.none_u32;

pub const Matcher = struct {
    core: json_match.Core,

    pub fn init(gpa: Allocator, doc: *const JsonDoc, pool: *ValuePool) Matcher {
        assert(pool.consistent());
        assert(doc.nodes.items.len < none_u32);
        return .{ .core = json_match.Core.init(gpa, doc, pool) };
    }

    pub fn deinit(self: *Matcher) void {
        assert(self.core.stack.items.len == 0);
        assert(self.core.pool.consistent());
        self.core.deinit();
    }

    pub fn matches(self: *Matcher, j: u32, v: ValueId) value.Error!bool {
        assert(self.core.stack.items.len == 0);
        assert(j < self.core.doc.nodes.items.len);
        return self.core.matches(j, v, self);
    }

    pub fn step_obj(_: *Matcher, core: *json_match.Core, j: u32, v: ValueId) value.Error!?bool {
        assert(core.doc.node(j).kind == .obj);
        assert(v != value.none);
        const count = core.doc.entry_count(j);
        if (count == 1) {
            if (core.doc.get(j, "$set")) |arr_id| {
                if (core.doc.node(arr_id).kind != .arr or !core.pool.is_set(v)) return false;
                return core.set_items_step(core.doc.items(arr_id), v);
            }
            if (core.doc.get(j, "$model")) |m_id| {
                if (core.doc.node(m_id).kind != .str or core.pool.tag(v) != .model_v) return false;
                return std.mem.eql(u8, core.pool.text_of(v), core.doc.str(m_id));
            }
            if (core.doc.get(j, "$fcn")) |f_id| return fcn_pairs_step(core, f_id, v);
        }
        if (core.doc.get(j, "$type")) |t_id| {
            if (core.doc.node(t_id).kind == .str and (count == 2 or count == 1)) {
                return typed_obj_step(core, j, core.doc.str(t_id), v);
            }
        }
        return switch (core.pool.tag(v)) {
            .record => kv_obj_step(core, j, v, .record),
            .fcn => kv_obj_step(core, j, v, .fcn),
            .tuple => kv_obj_step(core, j, v, .tuple),
            else => false,
        };
    }

    fn typed_obj_step(
        core: *json_match.Core,
        j: u32,
        ty: []const u8,
        v: ValueId,
    ) value.Error!?bool {
        assert(ty.len > 0);
        assert(core.doc.node(j).kind == .obj);
        const val_id = core.doc.get(j, "value") orelse
            core.doc.get(j, "values") orelse
            core.doc.get(j, "elements") orelse return false;
        const vn = core.doc.node(val_id);
        const p = core.pool;
        const t = p.tag(v);
        if (std.mem.eql(u8, ty, "set")) {
            if (vn.kind != .arr or !p.is_set(v)) return false;
            return core.set_items_step(core.doc.items(val_id), v);
        }
        if (std.mem.eql(u8, ty, "seq") or std.mem.eql(u8, ty, "tuple")) {
            if (vn.kind != .arr or t != .tuple) return false;
            return core.tuple_step(val_id, v);
        }
        if (std.mem.eql(u8, ty, "model")) {
            if (vn.kind != .str or t != .model_v) return false;
            return std.mem.eql(u8, p.text_of(v), core.doc.str(val_id));
        }
        if (std.mem.eql(u8, ty, "int")) {
            return vn.kind == .int and t == .int_v and p.int_of(v) == vn.int;
        }
        if (std.mem.eql(u8, ty, "bool")) {
            return vn.kind == .bool and t == .bool_v and p.bool_of(v) == (vn.int != 0);
        }
        if (std.mem.eql(u8, ty, "str") or std.mem.eql(u8, ty, "string")) {
            return vn.kind == .str and t == .str_v and
                std.mem.eql(u8, p.text_of(v), core.doc.str(val_id));
        }
        if (std.mem.eql(u8, ty, "record")) {
            if (vn.kind != .obj or t != .record) return false;
            return kv_obj_step(core, val_id, v, .record);
        }
        if (std.mem.eql(u8, ty, "fcn") or std.mem.eql(u8, ty, "function")) {
            return fcn_pairs_step(core, val_id, v);
        }
        return false;
    }

    const KvKind = enum { record, fcn, tuple };

    fn kv_obj_step(
        core: *json_match.Core,
        j: u32,
        v: ValueId,
        kind: KvKind,
    ) value.Error!?bool {
        const p = core.pool;
        assert(switch (kind) {
            .record => p.tag(v) == .record,
            .fcn => p.tag(v) == .fcn,
            .tuple => p.tag(v) == .tuple,
        });
        const total = p.fcn_len(v);
        const count = core.step_kv_open(j, total) orelse return false;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, json_match.rest_key)) continue;
            const slot = (try find_kv_slot(p, v, key, total, kind)) orelse return false;
            const got = try core.child(core.doc.entry_val(j, k), p.fcn_val_at(v, slot));
            if (got == false) return false;
        }
        return if (core.missing) null else true;
    }

    fn find_kv_slot(
        p: *ValuePool,
        v: ValueId,
        key: []const u8,
        total: u32,
        kind: KvKind,
    ) value.Error!?u32 {
        assert(key.len <= std.math.maxInt(u32));
        assert(total == p.fcn_len(v));
        switch (kind) {
            .record => {
                var i: u32 = 0;
                while (i < total) : (i += 1) {
                    if (std.mem.eql(u8, p.strings.get(p.kid(v, i)), key)) return i;
                }
                return null;
            },
            .fcn => {
                var i: u32 = 0;
                while (i < total) : (i += 1) {
                    const dk = try p.fcn_dom_at(v, i);
                    if (fcn_key_matches_str(p, dk, key)) return i;
                }
                return null;
            },
            .tuple => {
                const idx1 = std.fmt.parseInt(u32, key, 10) catch return null;
                if (idx1 == 0 or idx1 > total) return null;
                return idx1 - 1;
            },
        }
    }

    fn fcn_pairs_step(
        core: *json_match.Core,
        arr_id: u32,
        v: ValueId,
    ) value.Error!?bool {
        assert(arr_id < core.doc.nodes.items.len);
        if (core.doc.node(arr_id).kind != .arr) return false;
        const p = core.pool;
        const t = p.tag(v);
        if (t != .fcn and t != .record and t != .tuple) return false;
        const pairs = core.doc.items(arr_id);
        const total = p.fcn_len(v);
        if (pairs.len != total) return false;
        if (total == 0) return true;
        const area = std.math.mul(usize, pairs.len, total) catch return error.OutOfMemory;
        core.adj.clearRetainingCapacity();
        try core.adj.appendNTimes(core.gpa, false, area);
        var i: usize = 0;
        while (i < pairs.len) : (i += 1) {
            if (core.doc.node(pairs[i]).kind != .arr) return false;
            const kv = core.doc.items(pairs[i]);
            if (kv.len != 2) return false;
            var possible = false;
            var col: u32 = 0;
            while (col < total) : (col += 1) {
                const ok_k = try fcn_domain_matches(core, kv[0], v, col);
                if (ok_k == false) continue;
                const ok_v = try core.child(kv[1], p.fcn_val_at(v, col));
                if (ok_v == false) continue;
                possible = true;
                if (ok_k == true and ok_v == true) core.adj.items[i * total + col] = true;
            }
            if (!possible) return false;
        }
        if (core.missing) return null;
        assert(core.adj.items.len == area);
        return try core.has_perfect_matching(total);
    }

    fn fcn_domain_matches(
        core: *json_match.Core,
        kj: u32,
        v: ValueId,
        col: u32,
    ) value.Error!?bool {
        const p = core.pool;
        assert(col < p.fcn_len(v));
        const t = p.tag(v);
        assert(t == .fcn or t == .record or t == .tuple);
        if (t == .fcn) return core.child(kj, try p.fcn_dom_at(v, col));
        if (t == .record) {
            const kn = core.doc.node(kj);
            return kn.kind == .str and
                std.mem.eql(u8, core.doc.str(kj), p.strings.get(p.kid(v, col)));
        }
        const kn = core.doc.node(kj);
        return kn.kind == .int and kn.int == @as(i64, @intCast(col)) + 1;
    }
};

fn fcn_key_matches_str(p: *const ValuePool, dk: ValueId, key: []const u8) bool {
    assert(dk != value.none);
    assert(key.len <= std.math.maxInt(u32));
    return switch (p.tag(dk)) {
        .str_v, .model_v => std.mem.eql(u8, p.text_of(dk), key),
        .int_v => blk: {
            const iv = std.fmt.parseInt(i64, key, 10) catch break :blk false;
            break :blk iv == p.int_of(dk);
        },
        .bool_v => if (p.bool_of(dk))
            std.mem.eql(u8, key, "TRUE") or std.mem.eql(u8, key, "true")
        else
            std.mem.eql(u8, key, "FALSE") or std.mem.eql(u8, key, "false"),
        else => false,
    };
}
