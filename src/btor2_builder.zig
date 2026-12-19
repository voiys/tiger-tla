//! BTOR2 DAG builder (hash-consed node emitter) and text serializer.
const std = @import("std");
const assert = std.debug.assert;
const btor2_types = @import("btor2_types.zig");

const Allocator = std.mem.Allocator;
const BadKind = btor2_types.BadKind;
const BadProp = btor2_types.BadProp;
const BtorError = btor2_types.BtorError;
const BtorNode = btor2_types.BtorNode;
const BtorOp = btor2_types.BtorOp;
const Bv256 = btor2_types.Bv256;
const InputMeta = btor2_types.InputMeta;
const StateFieldMeta = btor2_types.StateFieldMeta;
const mask_bits64 = btor2_types.mask_bits64;
const max_bv_bits = btor2_types.max_bv_bits;

// ==================================================================== BTOR2 DAG & serializer

const CacheKey = struct {
    op: BtorOp,
    sid: u32,
    a: u32,
    b: u32,
    c: u32,
    val: u64,
};

pub const BtorBuilder = struct {
    arena: Allocator,
    max_nodes: u32,
    nodes: std.ArrayList(BtorNode) = .empty,
    sorts: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    cache: std.AutoHashMapUnmanaged(CacheKey, u32) = .empty,
    states: std.ArrayList(StateFieldMeta) = .empty,
    inputs: std.ArrayList(InputMeta) = .empty,
    bads: std.ArrayList(BadProp) = .empty,
    constraint_count: u32 = 0,
    bv1: u32 = 0,
    zero1: u32 = 0,
    one1: u32 = 0,

    pub fn init(arena: Allocator, max_nodes: u32) BtorError!BtorBuilder {
        assert(max_nodes >= 64);
        var b: BtorBuilder = .{ .arena = arena, .max_nodes = max_nodes };
        b.bv1 = try b.sort(1);
        b.zero1 = try b.zero(1);
        b.one1 = try b.one(1);
        assert(b.bv1 == 1);
        return b;
    }

    fn emit_raw(self: *BtorBuilder, node: BtorNode) BtorError!u32 {
        assert(self.nodes.items.len <= self.max_nodes);
        if (self.nodes.items.len >= self.max_nodes) return error.Unsupported;
        const nid: u32 = @intCast(self.nodes.items.len + 1);
        var copy = node;
        copy.nid = nid;
        if (copy.sid != 0) assert(copy.sid < nid);
        if (copy.op != .slice and copy.op != .uext and copy.op != .sext) {
            if (copy.a != 0) assert(copy.a < nid);
            if (copy.b != 0) assert(copy.b < nid);
            if (copy.c != 0) assert(copy.c < nid);
        }
        try self.nodes.append(self.arena, copy);
        return nid;
    }

    fn emit_cached(self: *BtorBuilder, node: BtorNode) BtorError!u32 {
        assert(node.op != .state);
        assert(node.op != .input);
        assert(node.op != .init);
        assert(node.op != .next);
        const key: CacheKey = .{
            .op = node.op,
            .sid = node.sid,
            .a = node.a,
            .b = node.b,
            .c = node.c,
            .val = node.val,
        };
        if (self.cache.get(key)) |hit| return hit;
        const nid = try self.emit_raw(node);
        try self.cache.put(self.arena, key, nid);
        return nid;
    }

    pub fn width_of(self: *const BtorBuilder, nid: u32) u32 {
        assert(nid >= 1);
        assert(nid <= self.nodes.items.len);
        const w = self.nodes.items[nid - 1].width;
        assert(w >= 1);
        return w;
    }

    fn sort(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        if (self.sorts.get(width)) |sid| return sid;
        const sid = try self.emit_raw(.{
            .nid = 0,
            .op = .sort_bitvec,
            .width = width,
            .val = width,
        });
        try self.sorts.put(self.arena, width, sid);
        assert(sid >= 1);
        return sid;
    }

    pub fn zero(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const sid = try self.sort(width);
        return self.emit_cached(.{ .nid = 0, .op = .zero, .sid = sid, .width = width });
    }

    pub fn one(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const sid = try self.sort(width);
        return self.emit_cached(.{ .nid = 0, .op = .one, .sid = sid, .width = width });
    }

    pub fn ones(self: *BtorBuilder, width: u32) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const sid = try self.sort(width);
        return self.emit_cached(.{ .nid = 0, .op = .ones, .sid = sid, .width = width });
    }

    pub fn const_u64(self: *BtorBuilder, width: u32, raw_val: u64) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        const masked = if (width >= 64) raw_val else raw_val & mask_bits64(width);
        if (masked == 0) return self.zero(width);
        if (masked == 1) return self.one(width);
        if (width <= 64 and masked == mask_bits64(width)) return self.ones(width);
        const sid = try self.sort(width);
        if (width <= 64) {
            return self.emit_cached(.{
                .nid = 0,
                .op = .constd,
                .sid = sid,
                .width = width,
                .val = masked,
            });
        }
        const buf = try self.arena.alloc(u8, width);
        for (0..width) |pos| {
            const bit_idx = width - 1 - pos;
            const on = bit_idx < 64 and ((masked >> @intCast(bit_idx)) & 1) != 0;
            buf[pos] = if (on) '1' else '0';
        }
        assert(buf.len == width);
        return self.emit_raw(.{
            .nid = 0,
            .op = .const_bin,
            .sid = sid,
            .width = width,
            .bits = buf,
        });
    }

    pub fn const_i64(self: *BtorBuilder, width: u32, v: i64) BtorError!u32 {
        assert(width >= 1);
        assert(width <= 64);
        const u: u64 = @bitCast(v);
        const masked = if (width == 64) u else u & mask_bits64(width);
        assert(width == 64 or masked <= mask_bits64(width));
        return self.const_u64(width, masked);
    }

    pub fn const_bv256(self: *BtorBuilder, width: u32, bv: Bv256) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        if (width <= 64) return self.const_u64(width, bv.words[0]);
        const masked = bv.mask(width);
        if (masked.is_zero()) return self.zero(width);
        const sid = try self.sort(width);
        const buf = try self.arena.alloc(u8, width);
        for (0..width) |pos| {
            const bit_idx: u32 = @intCast(width - 1 - pos);
            buf[pos] = if (masked.get_bit(bit_idx)) '1' else '0';
        }
        assert(buf.len == width);
        return self.emit_raw(.{
            .nid = 0,
            .op = .const_bin,
            .sid = sid,
            .width = width,
            .bits = buf,
        });
    }

    const NamedNode = struct { nid: u32, sym: []u8 };

    /// Emits a `state` or `input` node of `width` bits named after the sanitized `sym`.
    fn emit_named(self: *BtorBuilder, op: BtorOp, width: u32, sym: []const u8) BtorError!NamedNode {
        assert(op == .state or op == .input);
        assert(width >= 1);
        assert(width <= max_bv_bits);
        assert(sym.len > 0);
        const sid = try self.sort(width);
        const clean = try sanitize_sym(self.arena, sym);
        const nid = try self.emit_raw(.{
            .nid = 0,
            .op = op,
            .sid = sid,
            .width = width,
            .sym = clean,
        });
        return .{ .nid = nid, .sym = clean };
    }

    pub fn add_state(self: *BtorBuilder, width: u32, max_code: u64, sym: []const u8) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        assert(sym.len > 0);
        const named = try self.emit_named(.state, width, sym);
        const idx: u32 = @intCast(self.states.items.len);
        try self.states.append(self.arena, .{
            .state_idx = idx,
            .nid = named.nid,
            .width = width,
            .max_code = max_code,
            .sym = named.sym,
        });
        return idx;
    }

    pub fn add_input(self: *BtorBuilder, width: u32, sym: []const u8) BtorError!u32 {
        assert(width >= 1);
        assert(width <= max_bv_bits);
        assert(sym.len > 0);
        const named = try self.emit_named(.input, width, sym);
        const idx: u32 = @intCast(self.inputs.items.len);
        try self.inputs.append(self.arena, .{
            .input_idx = idx,
            .nid = named.nid,
            .width = width,
            .sym = named.sym,
        });
        return idx;
    }

    pub fn add_init(self: *BtorBuilder, state_nid: u32, expr_nid: u32) BtorError!void {
        const w = self.width_of(state_nid);
        assert(self.width_of(expr_nid) == w);
        assert(expr_nid < state_nid);
        const sid = try self.sort(w);
        _ = try self.emit_raw(.{
            .nid = 0,
            .op = .init,
            .sid = sid,
            .width = w,
            .a = state_nid,
            .b = expr_nid,
        });
    }

    pub fn add_next(self: *BtorBuilder, state_nid: u32, expr_nid: u32) BtorError!void {
        const w = self.width_of(state_nid);
        assert(self.width_of(expr_nid) == w);
        const sid = try self.sort(w);
        _ = try self.emit_raw(.{
            .nid = 0,
            .op = .next,
            .sid = sid,
            .width = w,
            .a = state_nid,
            .b = expr_nid,
        });
    }

    pub fn add_constraint(self: *BtorBuilder, pred_nid: u32) BtorError!void {
        assert(self.width_of(pred_nid) == 1);
        if (pred_nid == self.one1) return;
        _ = try self.emit_raw(.{ .nid = 0, .op = .constraint, .a = pred_nid });
        self.constraint_count += 1;
        assert(self.constraint_count > 0);
    }

    pub fn add_bad(
        self: *BtorBuilder,
        cond_nid: u32,
        kind: BadKind,
        inv_idx: u32,
        name: []const u8,
    ) BtorError!void {
        assert(self.width_of(cond_nid) == 1);
        assert(name.len > 0);
        const prefix = if (kind == .invariant) "inv_" else "deadlock_";
        const raw_sym = try std.mem.concat(self.arena, u8, &.{ prefix, name });
        const sym = try sanitize_sym(self.arena, raw_sym);
        const nid = try self.emit_raw(.{ .nid = 0, .op = .bad, .a = cond_nid, .sym = sym });
        const bidx: u32 = @intCast(self.bads.items.len);
        try self.bads.append(self.arena, .{
            .bad_idx = bidx,
            .nid = nid,
            .kind = kind,
            .inv_idx = inv_idx,
            .name = try self.arena.dupe(u8, name),
        });
    }

    pub fn un_op(self: *BtorBuilder, op: BtorOp, a: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(op == .not_op or op == .neg);
        if (op == .not_op and w == 1) {
            if (a == self.zero1) return self.one1;
            if (a == self.one1) return self.zero1;
        }
        const sid = try self.sort(w);
        return self.emit_cached(.{ .nid = 0, .op = op, .sid = sid, .width = w, .a = a });
    }

    pub fn bin_same(self: *BtorBuilder, op: BtorOp, a: u32, b: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(self.width_of(b) == w);
        if (w == 1) {
            if (op == .and_op) {
                if (a == self.zero1 or b == self.zero1) return self.zero1;
                if (a == self.one1) return b;
                if (b == self.one1) return a;
                if (a == b) return a;
            } else if (op == .or_op) {
                if (a == self.one1 or b == self.one1) return self.one1;
                if (a == self.zero1) return b;
                if (b == self.zero1) return a;
                if (a == b) return a;
            }
        }
        const sid = try self.sort(w);
        return self.emit_cached(.{
            .nid = 0,
            .op = op,
            .sid = sid,
            .width = w,
            .a = a,
            .b = b,
        });
    }

    pub fn cmp_op(self: *BtorBuilder, op: BtorOp, a: u32, b: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(self.width_of(b) == w);
        if (a == b) {
            return switch (op) {
                .eq, .ulte, .ugte, .slte, .sgte, .iff, .implies => self.one1,
                .neq, .ult, .ugt, .slt, .sgt => self.zero1,
                else => unreachable,
            };
        }
        return self.emit_cached(.{
            .nid = 0,
            .op = op,
            .sid = self.bv1,
            .width = 1,
            .a = a,
            .b = b,
        });
    }

    pub fn ite(self: *BtorBuilder, cond: u32, yes: u32, no: u32) BtorError!u32 {
        assert(self.width_of(cond) == 1);
        const w = self.width_of(yes);
        assert(self.width_of(no) == w);
        if (cond == self.one1) return yes;
        if (cond == self.zero1) return no;
        if (yes == no) return yes;
        const sid = try self.sort(w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .ite,
            .sid = sid,
            .width = w,
            .a = cond,
            .b = yes,
            .c = no,
        });
    }

    pub fn slice(self: *BtorBuilder, a: u32, hi: u32, lo: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(lo <= hi);
        assert(hi < w);
        const out_w = hi - lo + 1;
        if (lo == 0 and out_w == w) return a;
        const sid = try self.sort(out_w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .slice,
            .sid = sid,
            .width = out_w,
            .a = a,
            .b = hi,
            .c = lo,
        });
    }

    pub fn resize_u(self: *BtorBuilder, a: u32, target_w: u32) BtorError!u32 {
        const w = self.width_of(a);
        assert(target_w >= 1);
        assert(target_w <= max_bv_bits);
        if (w == target_w) return a;
        if (target_w < w) return self.slice(a, target_w - 1, 0);
        const sid = try self.sort(target_w);
        return self.emit_cached(.{
            .nid = 0,
            .op = .uext,
            .sid = sid,
            .width = target_w,
            .a = a,
            .b = target_w - w,
        });
    }

    pub fn format_btor2(
        self: *const BtorBuilder,
        gpa: Allocator,
        mod_name: []const u8,
        action_count: u32,
    ) BtorError![]u8 {
        assert(self.nodes.items.len > 0);
        assert(mod_name.len > 0);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.print(gpa, "; Exported by ttla (tiger-tla) --export-btor2\n", .{});
        try out.print(
            gpa,
            "; Module: {s} | States: {d} | Inputs: {d} | Actions: {d} | Bad: {d}\n",
            .{
                mod_name,
                self.states.items.len,
                self.inputs.items.len,
                action_count,
                self.bads.items.len,
            },
        );
        for (self.nodes.items) |n| {
            try format_btor_line(gpa, &out, n);
        }
        return out.toOwnedSlice(gpa);
    }
};

fn format_btor_line(gpa: Allocator, out: *std.ArrayList(u8), n: BtorNode) BtorError!void {
    assert(n.nid >= 1);
    assert(n.op.mnemonic().len > 0);
    const m = n.op.mnemonic();
    switch (n.op) {
        .sort_bitvec => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.val }),
        .zero, .one, .ones => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.sid }),
        .constd => try out.print(gpa, "{d} {s} {d} {d}", .{ n.nid, m, n.sid, n.val }),
        .const_bin => try out.print(gpa, "{d} {s} {d} {s}", .{ n.nid, m, n.sid, n.bits }),
        .input, .state => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.sid }),
        .bad, .constraint => try out.print(gpa, "{d} {s} {d}", .{ n.nid, m, n.a }),
        .not_op, .neg => try out.print(gpa, "{d} {s} {d} {d}", .{ n.nid, m, n.sid, n.a }),
        .uext, .sext => try out.print(gpa, "{d} {s} {d} {d} {d}", .{
            n.nid, m, n.sid, n.a, n.b,
        }),
        .slice => try out.print(gpa, "{d} {s} {d} {d} {d} {d}", .{
            n.nid, m, n.sid, n.a, n.b, n.c,
        }),
        .ite => try out.print(gpa, "{d} {s} {d} {d} {d} {d}", .{
            n.nid, m, n.sid, n.a, n.b, n.c,
        }),
        else => try out.print(gpa, "{d} {s} {d} {d} {d}", .{ n.nid, m, n.sid, n.a, n.b }),
    }
    if (n.sym.len > 0) {
        try out.print(gpa, " {s}", .{n.sym});
    }
    try out.append(gpa, '\n');
}

fn sanitize_sym(arena: Allocator, raw: []const u8) BtorError![]u8 {
    assert(raw.len > 0);
    assert(raw.len < 4096);
    const out = try arena.alloc(u8, raw.len);
    for (raw, 0..) |ch, i| {
        const ok = (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
            (ch >= '0' and ch <= '9') or ch == '_' or ch == '.' or ch == '[' or ch == ']';
        out[i] = if (ok) ch else '_';
    }
    return out;
}

pub fn bit_width_u64(max_val: u64) u32 {
    if (max_val == 0) return 1;
    const w: u32 = @intCast(64 - @clz(max_val));
    assert(w >= 1);
    assert(w <= 64);
    assert(w == 64 or max_val <= mask_bits64(w));
    return w;
}
