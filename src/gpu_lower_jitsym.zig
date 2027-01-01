//! JIT symmetry permutation compilation for the extended GPU lowerer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const dompool_mod = @import("gpu_lower_dompool.zig");
const DomPool = dompool_mod.DomPool;
const gpu_ir = @import("gpu_ir.zig");
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const jrt = @import("gpu_jit_rt.zig");
const lower = @import("gpu_lower.zig");
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const DomId = lower_types.DomId;
const DomKind = lower_types.DomKind;
const DomNode = lower_types.DomNode;
const Err = lower_types.Err;
const SymBitRange = lower_types.SymBitRange;
const SymWorkItem = lower_types.SymWorkItem;
const VarLayoutInfo = lower_types.VarLayoutInfo;
const max_work = lower_types.max_work;
const rules = @import("gpu_lower_rules.zig");
const SymPerm = rules.SymPerm;
const value = @import("value.zig");
const Id = value.ValueId;

pub const sym_group_reason = "SYMMETRY group exceeds |G| <= 24 small-group JIT limit";

const SymPermBuilder = struct {
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    perm: SymPerm,
    instrs: *std.ArrayList(jrt.SymInstr),
    seq_body: *std.ArrayList(jrt.SymInstr),
    maps: *std.ArrayList(u16),

    fn build_map(self: *SymPermBuilder, items: []const Id) Err!struct {
        vals: []u16,
        changed: bool,
    } {
        assert(items.len > 0);
        assert(items.len <= max_items);
        const out = try self.ctx.gpa.alloc(u16, items.len);
        var seen: [max_items]bool = @splat(false);
        var changed = false;
        for (items, 0..) |id, i| {
            const img = try rules.permute_sym_value(self.ctx, self.perm, id);
            const dst = (try self.ctx.find_val(items, img)) orelse return error.Bail;
            if (seen[dst]) return error.Bail;
            seen[dst] = true;
            if (dst != i) changed = true;
            out[i] = @intCast(dst);
        }
        assert(out.len == items.len);
        return .{ .vals = out, .changed = changed };
    }

    fn emit_copy_chunks(
        self: *SymPermBuilder,
        out: *std.ArrayList(jrt.SymInstr),
        src_off: u16,
        dst_off: u16,
        bits: u16,
    ) Err!void {
        assert(bits > 0);
        assert(bits < 512);
        var pos: u16 = 0;
        while (pos < bits) {
            const cur_dst: u16 = dst_off + pos;
            const lane_rem: u16 = 64 - (cur_dst & 63);
            const w: u8 = @intCast(@min(lane_rem, bits - pos));
            try out.append(self.gpa, .{ .copy_field = .{
                .src_off = src_off + pos,
                .dst_off = cur_dst,
                .width = w,
            } });
            pos += w;
        }
        assert(pos == bits);
    }

    /// Walks the domain tree of one state variable on an explicit stack (`max_work` steps).
    /// Sequences hand their element tree to `lower_seq_elem_tree`, which cannot nest further.
    fn lower_domain_tree(
        self: *SymPermBuilder,
        root_dom: DomId,
        src: u16,
        dst: u16,
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(root_dom < self.pool.nodes.items.len);
        var work: std.ArrayList(SymWorkItem) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .dom = root_dom, .src_off = src, .dst_off = dst });
        var any_changed = false;
        var steps: u32 = 0;
        while (try self.next_live_item(&work, &steps)) |it| {
            const node = self.pool.nodes.items[it.dom];
            const changed = switch (node.kind) {
                .sequence => |s| try self.step_seq_item(it, node, s, out, bits_track),
                else => try self.step_dom_item(it, node, false, &work, out, bits_track),
            };
            if (changed) any_changed = true;
        }
        assert(steps > 0);
        return any_changed;
    }

    /// Element tree of one sequence into `seq_body`; a sequence nested in it bails.
    fn lower_seq_elem_tree(self: *SymPermBuilder, root_dom: DomId, src: u16, dst: u16) Err!bool {
        assert(root_dom < self.pool.nodes.items.len);
        var work: std.ArrayList(SymWorkItem) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .dom = root_dom, .src_off = src, .dst_off = dst });
        var any_changed = false;
        var steps: u32 = 0;
        while (try self.next_live_item(&work, &steps)) |it| {
            const node = self.pool.nodes.items[it.dom];
            if (node.kind == .sequence) return error.Bail;
            const changed = try self.step_dom_item(it, node, true, &work, self.seq_body, null);
            if (changed) any_changed = true;
        }
        assert(steps > 0);
        return any_changed;
    }

    /// Pops the next item whose domain has bits, bailing past `max_work` steps in total.
    fn next_live_item(
        self: *SymPermBuilder,
        work: *std.ArrayList(SymWorkItem),
        steps: *u32,
    ) Err!?SymWorkItem {
        assert(steps.* <= max_work);
        assert(self.pool.nodes.items.len > 0);
        while (work.pop()) |it| {
            steps.* += 1;
            if (steps.* > max_work) return error.Bail;
            if (self.pool.nodes.items[it.dom].bits != 0) return it;
        }
        return null;
    }

    fn step_dom_item(
        self: *SymPermBuilder,
        it: SymWorkItem,
        node: DomNode,
        in_seq: bool,
        work: *std.ArrayList(SymWorkItem),
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(node.bits > 0);
        assert(node.bits < 512);
        assert(it.src_off + node.bits < 512);
        assert(it.dst_off + node.bits < 512);
        switch (node.kind) {
            .boolean, .integer => {
                if (it.src_off == it.dst_off and !in_seq) return false;
                try self.emit_copy_chunks(out, it.src_off, it.dst_off, node.bits);
                if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
                return it.src_off != it.dst_off;
            },
            .enumeration => |xs| {
                const m = try self.build_map(xs);
                if (!m.changed and it.src_off == it.dst_off and !in_seq) return false;
                if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
                if (!m.changed) {
                    try self.emit_copy_chunks(out, it.src_off, it.dst_off, node.bits);
                    return it.src_off != it.dst_off;
                }
                if (node.bits > 64) return error.Bail;
                const tstart: u32 = @intCast(self.maps.items.len);
                try self.maps.appendSlice(self.gpa, m.vals);
                try out.append(self.gpa, .{
                    .map_enum = .{
                        .src_off = it.src_off,
                        .dst_off = it.dst_off,
                        .width = @intCast(node.bits),
                        .table_start = tstart,
                        .domain_len = @intCast(xs.len),
                    },
                });
                return true;
            },
            .subset => |xs| return self.step_subset_item(it, node, xs, in_seq, out, bits_track),
            .record => |fields| return self.push_rec_items(it, fields, work),
            .function => |f| return self.push_fcn_items(it, f, work),
            .sequence => unreachable, // Both walkers route sequences away from here.
        }
    }

    fn push_rec_items(
        self: *SymPermBuilder,
        it: SymWorkItem,
        fields: anytype,
        work: *std.ArrayList(SymWorkItem),
    ) Err!bool {
        assert(fields.len > 0);
        assert(it.src_off < 512);
        var i = fields.len;
        while (i > 0) : (i -= 1) {
            const rf = fields[i - 1];
            try work.append(self.ctx.gpa, .{
                .dom = rf.dom,
                .src_off = it.src_off + rf.rel_off,
                .dst_off = it.dst_off + rf.rel_off,
            });
        }
        return false;
    }

    fn push_fcn_items(
        self: *SymPermBuilder,
        it: SymWorkItem,
        f: anytype,
        work: *std.ArrayList(SymWorkItem),
    ) Err!bool {
        assert(f.keys.len > 0);
        assert(it.dst_off < 512);
        const km = try self.build_map(f.keys);
        var k = f.keys.len;
        while (k > 0) : (k -= 1) {
            const dk: u16 = km.vals[k - 1];
            try work.append(self.ctx.gpa, .{
                .dom = f.elem,
                .src_off = it.src_off + @as(u16, @intCast(k - 1)) * f.elem_bits,
                .dst_off = it.dst_off + dk * f.elem_bits,
            });
        }
        return km.changed;
    }

    fn step_subset_item(
        self: *SymPermBuilder,
        it: SymWorkItem,
        node: DomNode,
        xs: []const Id,
        in_seq: bool,
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(xs.len == node.bits);
        const m = try self.build_map(xs);
        if (!m.changed and it.src_off == it.dst_off and !in_seq) return false;
        if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
        if (!m.changed) {
            try self.emit_copy_chunks(out, it.src_off, it.dst_off, node.bits);
            return it.src_off != it.dst_off;
        }
        const mstart: u32 = @intCast(self.maps.items.len);
        for (m.vals) |db| try self.maps.append(self.gpa, it.dst_off + db);
        if (xs.len <= 64) {
            try out.append(self.gpa, .{ .map_subset = .{
                .src_off = it.src_off,
                .len = @intCast(xs.len),
                .map_start = mstart,
            } });
        } else {
            if (in_seq) return error.Bail;
            try out.append(self.gpa, .{ .map_wide_subset = .{
                .src_off = it.src_off,
                .len = @intCast(xs.len),
                .map_start = mstart,
            } });
        }
        assert(self.maps.items.len == mstart + xs.len);
        return true;
    }

    fn step_seq_item(
        self: *SymPermBuilder,
        it: SymWorkItem,
        node: DomNode,
        s: @FieldType(DomKind, "sequence"),
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(node.bits > 0);
        assert(s.capacity > 0);
        const bstart: u32 = @intCast(self.seq_body.items.len);
        const msave = self.maps.items.len;
        const changed = try self.lower_seq_elem_tree(
            s.elem,
            it.src_off + s.len_bits,
            it.dst_off + s.len_bits,
        );
        if (!changed and it.src_off == it.dst_off) {
            self.seq_body.shrinkRetainingCapacity(bstart);
            self.maps.shrinkRetainingCapacity(msave);
            return false;
        }
        coalesce_sym_copies(self.seq_body, bstart, false);
        const blen: u16 = @intCast(self.seq_body.items.len - bstart);
        assert(blen > 0 or s.elem_bits == 0);
        if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
        try out.append(self.gpa, .{ .map_seq = .{
            .src_len_off = it.src_off,
            .dst_len_off = it.dst_off,
            .len_width = s.len_bits,
            .capacity = s.capacity,
            .stride = s.elem_bits,
            .body_start = bstart,
            .body_len = blen,
        } });
        return true;
    }
};

fn sym_instr_sort_key(instr: jrt.SymInstr) u32 {
    return switch (instr) {
        .copy_field => |cf| (@as(u32, 0) << 16) | cf.dst_off,
        .map_enum => |me| (@as(u32, 1) << 16) | me.dst_off,
        .map_subset => |ms| (@as(u32, 2) << 16) | ms.src_off,
        .map_wide_subset => |mw| (@as(u32, 3) << 16) | mw.src_off,
        .map_seq => |sq| (@as(u32, 4) << 16) | sq.dst_len_off,
    };
}

fn sym_instr_less(_: void, a: jrt.SymInstr, b: jrt.SymInstr) bool {
    return sym_instr_sort_key(a) < sym_instr_sort_key(b);
}

fn coalesce_sym_copies(
    instrs: *std.ArrayList(jrt.SymInstr),
    start: usize,
    keep_lane_aligned: bool,
) void {
    assert(start <= instrs.items.len);
    if (instrs.items.len <= start + 1) return;
    std.mem.sort(jrt.SymInstr, instrs.items[start..], {}, sym_instr_less);
    var w: usize = start;
    for (instrs.items[start..]) |cur| {
        if (w > start and cur == .copy_field and instrs.items[w - 1] == .copy_field) {
            const prev = &instrs.items[w - 1].copy_field;
            const cf = cur.copy_field;
            const same_lane = !keep_lane_aligned or
                (prev.dst_off >> 6) == ((cf.dst_off + cf.width - 1) >> 6);
            if (cf.src_off == prev.src_off + prev.width and
                cf.dst_off == prev.dst_off + prev.width and
                same_lane and
                @as(u16, prev.width) + cf.width <= 64)
            {
                prev.width += cf.width;
                continue;
            }
        }
        instrs.items[w] = cur;
        w += 1;
    }
    instrs.shrinkRetainingCapacity(w);
    assert(instrs.items.len >= start);
}

fn compile_jit_sym_one(
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    word_kind: WordKind,
    state_mask: WordVal,
    perm: SymPerm,
    instrs: *std.ArrayList(jrt.SymInstr),
    seq_body: *std.ArrayList(jrt.SymInstr),
    maps: *std.ArrayList(u16),
    out_inv: *[8]u64,
) Err!jrt.SymPermRange {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    const start: usize = instrs.items.len;
    var bits_track: SymBitRange = .{ .inv = state_mask, .kind = word_kind };
    var b: SymPermBuilder = .{
        .gpa = gpa,
        .ctx = ctx,
        .pool = pool,
        .perm = perm,
        .instrs = instrs,
        .seq_body = seq_body,
        .maps = maps,
    };
    for (vars) |v| {
        _ = try b.lower_domain_tree(v.dom, v.offset, v.offset, instrs, &bits_track);
    }
    coalesce_sym_copies(instrs, start, true);
    assert(gpu_ir.word_eql(
        word_kind,
        gpu_ir.word_and(word_kind, bits_track.written, bits_track.inv),
        gpu_ir.word_zero,
    ));
    assert(gpu_ir.word_eql(
        word_kind,
        gpu_ir.word_or(word_kind, bits_track.written, bits_track.inv),
        state_mask,
    ));
    out_inv.* = bits_track.inv;
    return .{ .start = @intCast(start), .len = @intCast(instrs.items.len - start) };
}

pub fn compile_jit_sym(
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    word_kind: WordKind,
    state_mask: WordVal,
    perms: []const SymPerm,
) Err!?jrt.JitSym {
    assert(perms.len >= 1);
    assert(perms.len <= jrt.max_sym_perms);
    assert(vars.len > 0);
    assert(vars.len <= 64);
    var instrs: std.ArrayList(jrt.SymInstr) = .empty;
    errdefer instrs.deinit(gpa);
    var seq_body: std.ArrayList(jrt.SymInstr) = .empty;
    errdefer seq_body.deinit(gpa);
    var maps: std.ArrayList(u16) = .empty;
    errdefer maps.deinit(gpa);
    var perm_inv: [jrt.max_sym_perms][8]u64 = @splat(@splat(0));
    var perm_ranges: [jrt.max_sym_perms]jrt.SymPermRange = @splat(.{});
    var active: u8 = 0;
    for (perms) |perm| {
        const range = try compile_jit_sym_one(
            gpa,
            ctx,
            pool,
            vars,
            word_kind,
            state_mask,
            perm,
            &instrs,
            &seq_body,
            &maps,
            &perm_inv[active],
        );
        if (range.len == 0) continue;
        perm_ranges[active] = range;
        active += 1;
    }
    if (active == 0) {
        instrs.deinit(gpa);
        seq_body.deinit(gpa);
        maps.deinit(gpa);
        return null;
    }
    const owned_instrs = try instrs.toOwnedSlice(gpa);
    errdefer gpa.free(owned_instrs);
    const owned_seq = try seq_body.toOwnedSlice(gpa);
    errdefer gpa.free(owned_seq);
    const owned_maps = try maps.toOwnedSlice(gpa);
    return .{
        .perm_count = active,
        .perm_inv = perm_inv,
        .perm_ranges = perm_ranges,
        .instrs = owned_instrs,
        .seq_body = owned_seq,
        .maps = owned_maps,
    };
}
