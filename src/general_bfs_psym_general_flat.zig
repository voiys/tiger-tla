//! Packed-row flattening into `DirectSym`'s flat DAG for `direct_general` (`|G| > 48`).
const std = @import("std");
const assert = std.debug.assert;
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const value_fp = @import("value_fp.zig");

const gb_checker = @import("general_bfs_checker.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_dsym_cert = @import("general_bfs_dsym_cert.zig");
const gb_dsym_search = @import("general_bfs_dsym_search.zig");
const gb_psym_general = @import("general_bfs_psym_general.zig");
const gb_psym_lazy = @import("general_bfs_psym_lazy.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");

const Checker = gb_checker.Checker;
const DirectSym = gb_dsym.DirectSym;
const Plan = gb_psym_general.Plan;
const FlatEntry = gb_psym_general.FlatEntry;
const BfsError = general_bfs.BfsError;
const Source = gb_psym_lazy.Source;
const LeafId = packed_row.LeafId;
const Fp128 = value.Fp128;
const max_flat_nodes = gb_sym_util.max_flat_nodes;

const FpAcc = struct {
    lo: u64,
    hi: u64,

    inline fn init(tag_word: u64, n: u64) FpAcc {
        assert(tag_word >= 5);
        assert(tag_word <= 8);
        return .{
            .lo = value_fp.mix_add(value_fp.hash_seed, tag_word ^ (n << 4)),
            .hi = value_fp.mix_add2(value_fp.hash_seed2, (tag_word +% 17) ^ (n << 5)),
        };
    }

    inline fn add(self: *FpAcc, f: Fp128) void {
        self.lo = value_fp.mix_add(self.lo, f.lo);
        self.hi = value_fp.mix_add2(self.hi, f.hi);
    }

    inline fn finish(self: FpAcc) Fp128 {
        return .{
            .lo = value_fp.mix_finish(self.lo) | 1,
            .hi = value_fp.mix_finish2(self.hi) | 1,
        };
    }
};

const EmitOut = struct {
    nid: u32,
    has_sym: bool,
};

fn emit_template(
    plan: *const Plan,
    dsym: *DirectSym,
    gpa: std.mem.Allocator,
    ent: FlatEntry,
    used_mask: *u64,
) BfsError!?EmitOut {
    assert(ent.kind == .compound_sym);
    assert(ent.node_len > 0);
    const n_off: u32 = @intCast(dsym.flat_nodes.items.len);
    if (@as(usize, n_off) + ent.node_len > max_flat_nodes) return null;
    const c_off: u32 = @intCast(dsym.flat_children.items.len);
    const m_off: u32 = @intCast(dsym.flat_meta.items.len);
    if (ent.meta_len > 0) {
        const meta = plan.tmpl_meta.items[ent.meta_start..][0..ent.meta_len];
        try dsym.flat_meta.appendSlice(gpa, meta);
    }
    if (ent.child_len > 0) {
        try dsym.flat_children.ensureUnusedCapacity(gpa, ent.child_len);
        for (plan.tmpl_children.items[ent.child_start..][0..ent.child_len]) |c| {
            dsym.flat_children.appendAssumeCapacity(c + n_off);
        }
    }
    try dsym.flat_nodes.ensureUnusedCapacity(gpa, ent.node_len);
    for (plan.tmpl_nodes.items[ent.node_start..][0..ent.node_len]) |nd0| {
        var nd = nd0;
        switch (nd.kind) {
            .const_val, .sym_elem => {},
            .tuple, .set_enum, .fcn => nd.child_start += c_off,
            .record => {
                nd.child_start += c_off;
                nd.meta_start += m_off;
            },
        }
        dsym.flat_nodes.appendAssumeCapacity(nd);
    }
    used_mask.* |= ent.used_mask;
    return .{ .nid = n_off + ent.node_len - 1, .has_sym = true };
}

inline fn emit_flat_entry(
    plan: *const Plan,
    dsym: *DirectSym,
    gpa: std.mem.Allocator,
    ent: FlatEntry,
    const_key: u32,
    const_tag: u32,
    used_mask: *u64,
) BfsError!?EmitOut {
    assert(dsym.active());
    assert(dsym.flat_nodes.items.len <= max_flat_nodes);
    switch (ent.kind) {
        .const_val => {
            if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
            const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
                .kind = .const_val,
                .child_start = const_key,
                .meta_start = const_tag,
                .fp = ent.fp,
            });
            return .{ .nid = nid, .has_sym = false };
        },
        .sym_elem => {
            if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
            used_mask.* |= ent.used_mask;
            const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
                .kind = .sym_elem,
                .elem_idx = ent.elem_idx,
            });
            return .{ .nid = nid, .has_sym = true };
        },
        .compound_sym => return emit_template(plan, dsym, gpa, ent, used_mask),
        .unsupported => return null,
    }
}

fn emit_leaf_slot(
    plan: *const Plan,
    dsym: *DirectSym,
    src: *const Source,
    lid: LeafId,
    used_mask: *u64,
) value.Error!?EmitOut {
    assert(lid != packed_row.leaf_none);
    assert(dsym.active());
    if (packed_row.is_base_leaf(lid) and lid < plan.leaf_entries.items.len) {
        const ent = plan.leaf_entries.items[lid];
        return emit_flat_entry(
            plan,
            dsym,
            src.gpa,
            ent,
            lid,
            gb_dsym_cert.const_key_base_leaf,
            used_mask,
        );
    }
    const vid = packed_row.WorkerLeafBuf.val_of_opt(src.leaves, src.worker, lid) orelse return null;
    const e = src.pool.get(vid);
    if (e.tag == .bool_v or e.tag == .int_v or e.tag == .str_v or
        e.tag == .interval or e.tag == .model_v)
    {
        if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
        if (e.tag == .model_v) {
            if (dsym.lookup_sym(e.a)) |idx| {
                used_mask.* |= @as(u64, 1) << @intCast(idx);
                const nid = try gb_dsym_search.emit_flat_node(dsym, src.gpa, .{
                    .kind = .sym_elem,
                    .elem_idx = idx,
                });
                return .{ .nid = nid, .has_sym = true };
            }
        }
        const nid = try gb_dsym_search.emit_flat_node(dsym, src.gpa, .{
            .kind = .const_val,
            .child_start = vid,
            .meta_start = gb_dsym_cert.const_key_vid,
            .fp = try Checker.fingerprint_value(src.pool, vid),
        });
        return .{ .nid = nid, .has_sym = false };
    }
    value.truncate_list(&dsym.build_stack, 0);
    value.truncate_list(&dsym.build_out, 0);
    value.truncate_list(&dsym.build_has_sym, 0);
    const flat_ok = try gb_dsym_search.flatten_value_pool(
        dsym,
        src.gpa,
        src.pool,
        vid,
        used_mask,
    );
    if (!flat_ok) return null;
    return .{ .nid = dsym.build_out.items[0], .has_sym = dsym.build_has_sym.items[0] };
}

fn emit_bitset_const(
    plan: *const Plan,
    dsym: *DirectSym,
    gpa: std.mem.Allocator,
    node_idx: u16,
    slot_base: u16,
    words: []const LeafId,
    uo: u32,
) BfsError!?EmitOut {
    assert(words.len > 0);
    assert(dsym.active());
    var cnt: u64 = 0;
    for (words) |w| cnt += @popCount(w);
    var acc = FpAcc.init(7, cnt);
    for (words, 0..) |w0, wi| {
        var w = w0;
        while (w != 0) : (w &= w - 1) {
            const bit: usize = wi * 32 + @as(usize, @ctz(w));
            acc.add(plan.univ_elems[uo + bit].fp);
        }
    }
    if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
    const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
        .kind = .const_val,
        .child_start = slot_base,
        .child_len = @intCast(words.len),
        .meta_start = gb_dsym_cert.const_key_packed_bit | @as(u32, node_idx),
        .fp = acc.finish(),
    });
    return .{ .nid = nid, .has_sym = false };
}

fn emit_bitset_node(
    plan: *const Plan,
    dsym: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    node_idx: u16,
    slot_base: u16,
    slots: []const LeafId,
    used_mask: *u64,
) BfsError!?EmitOut {
    const nd = schema.nodes[node_idx];
    assert(nd.kind == .bitset_set);
    assert(slot_base + nd.slot_count <= slots.len);
    const words = slots[slot_base..][0..nd.slot_count];
    var any_bit: u32 = 0;
    var sym_hit: u32 = 0;
    const sw = &plan.univ_sym_words[nd.key_start];
    for (words, 0..) |w, wi| {
        any_bit |= w;
        sym_hit |= w & sw[wi];
    }
    const uo = plan.univ_off[nd.key_start];
    if (any_bit == 0) {
        if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
        const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
            .kind = .const_val,
            .child_start = slot_base,
            .child_len = nd.slot_count,
            .meta_start = gb_dsym_cert.const_key_packed_bit | @as(u32, node_idx),
            .fp = plan.empty_set_fp,
        });
        return .{ .nid = nid, .has_sym = false };
    }
    if (sym_hit == 0) {
        return emit_bitset_const(plan, dsym, gpa, node_idx, slot_base, words, uo);
    }
    var elem_nids: [packed_row.max_bitset_elems]u32 = undefined;
    var cnt: usize = 0;
    for (words, 0..) |w0, wi| {
        var w = w0;
        while (w != 0) : (w &= w - 1) {
            const bit: usize = wi * 32 + @as(usize, @ctz(w));
            const ent = plan.univ_elems[uo + bit];
            const res = (try emit_flat_entry(
                plan,
                dsym,
                gpa,
                ent,
                ent.val_id,
                gb_dsym_cert.const_key_vid,
                used_mask,
            )) orelse return null;
            elem_nids[cnt] = res.nid;
            cnt += 1;
        }
    }
    if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
    const cstart: u32 = @intCast(dsym.flat_children.items.len);
    try dsym.flat_children.appendSlice(gpa, elem_nids[0..cnt]);
    const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
        .kind = .set_enum,
        .child_start = cstart,
        .child_len = @intCast(cnt),
    });
    return .{ .nid = nid, .has_sym = true };
}

fn emit_sym_fcn_node(
    plan: *const Plan,
    dsym: *DirectSym,
    gpa: std.mem.Allocator,
    node_idx: u16,
    kid_nids: []const u32,
    used_mask: *u64,
) BfsError!?EmitOut {
    const len = kid_nids.len;
    assert(len > 0);
    assert(len <= packed_row.max_flat_slots);
    const ko = plan.fcn_key_off[node_idx];
    var k_nids: [packed_row.max_flat_slots]u32 = undefined;
    for (plan.fcn_keys[ko..][0..len], 0..) |ke, c| {
        const kr = (try emit_flat_entry(
            plan,
            dsym,
            gpa,
            ke,
            ke.val_id,
            gb_dsym_cert.const_key_vid,
            used_mask,
        )) orelse return null;
        k_nids[c] = kr.nid;
    }
    if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
    const cstart: u32 = @intCast(dsym.flat_children.items.len);
    try dsym.flat_children.ensureUnusedCapacity(gpa, len * 2);
    dsym.flat_children.appendSliceAssumeCapacity(k_nids[0..len]);
    dsym.flat_children.appendSliceAssumeCapacity(kid_nids);
    const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
        .kind = .fcn,
        .child_start = cstart,
        .child_len = @intCast(len * 2),
    });
    return .{ .nid = nid, .has_sym = true };
}

fn emit_uniform_leaf_fcn(
    plan: *const Plan,
    dsym: *DirectSym,
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    node_idx: u16,
    slot_base: u16,
    slots: []const LeafId,
    used_mask: *u64,
) value.Error!?EmitOut {
    const nd = schema.nodes[node_idx];
    assert(nd.kind == .fixed_fcn);
    assert(nd.uniform);
    const len: usize = nd.len;
    assert(len <= packed_row.max_flat_slots);
    const n_base = dsym.flat_nodes.items.len;
    const c_base = dsym.flat_children.items.len;
    const m_base = dsym.flat_meta.items.len;
    var any_sym = plan.fcn_key_has_sym[node_idx];
    var v_nids: [packed_row.max_flat_slots]u32 = undefined;
    for (slots[slot_base..][0..len], 0..) |lid, c| {
        const res = (try emit_leaf_slot(plan, dsym, src, lid, used_mask)) orelse return null;
        v_nids[c] = res.nid;
        if (res.has_sym) any_sym = true;
    }
    if (!any_sym) {
        const fp = collapse_compound_fp(plan, dsym, schema, node_idx, v_nids[0..len]);
        value.truncate_list(&dsym.flat_nodes, n_base);
        value.truncate_list(&dsym.flat_children, c_base);
        value.truncate_list(&dsym.flat_meta, m_base);
        const nid = try gb_dsym_search.emit_flat_node(dsym, src.gpa, .{
            .kind = .const_val,
            .child_start = slot_base,
            .child_len = nd.slot_count,
            .meta_start = gb_dsym_cert.const_key_packed_bit | @as(u32, node_idx),
            .fp = fp,
        });
        return .{ .nid = nid, .has_sym = false };
    }
    return emit_sym_fcn_node(plan, dsym, src.gpa, node_idx, v_nids[0..len], used_mask);
}

const ShapeFrame = struct {
    node_idx: u16,
    slot_base: u16,
    next_child: u16 = 0,
    out_base: u16,
    node_base: u32,
    child_base: u32,
    meta_base: u32,
};

fn collapse_compound_fp(
    plan: *const Plan,
    dsym: *const DirectSym,
    schema: *const packed_row.PackedSchema,
    node_idx: u16,
    kid_nids: []const u32,
) Fp128 {
    const nd = schema.nodes[node_idx];
    assert(kid_nids.len == nd.len);
    assert(nd.kind != .leaf);
    const nodes = dsym.flat_nodes.items;
    if (nd.kind == .fixed_tuple) {
        var acc = FpAcc.init(5, nd.len);
        for (kid_nids) |kn| acc.add(nodes[kn].fp);
        return acc.finish();
    }
    if (nd.kind == .fixed_record) {
        var acc = FpAcc.init(6, nd.len);
        const ffps = plan.field_name_fps[nd.key_start..][0..nd.len];
        for (ffps, kid_nids) |ffp, kn| {
            acc.add(ffp);
            acc.add(nodes[kn].fp);
        }
        return acc.finish();
    }
    assert(nd.kind == .fixed_fcn);
    const ko = plan.fcn_key_off[node_idx];
    var acc = FpAcc.init(8, nd.len);
    for (plan.fcn_keys[ko..][0..nd.len], kid_nids) |ke, kn| {
        acc.add(ke.fp);
        acc.add(nodes[kn].fp);
    }
    return acc.finish();
}

fn finish_shape_compound(
    plan: *const Plan,
    dsym: *DirectSym,
    gpa: std.mem.Allocator,
    schema: *const packed_row.PackedSchema,
    fr: ShapeFrame,
    kid_nids: []const u32,
    kid_sym: []const bool,
    used_mask: *u64,
) BfsError!?EmitOut {
    const nd = schema.nodes[fr.node_idx];
    assert(kid_nids.len == nd.len);
    assert(kid_sym.len == nd.len);
    var any_sym = nd.kind == .fixed_fcn and plan.fcn_key_has_sym[fr.node_idx];
    if (!any_sym) {
        for (kid_sym) |hs| if (hs) {
            any_sym = true;
            break;
        };
    }
    if (!any_sym) {
        const fp = collapse_compound_fp(plan, dsym, schema, fr.node_idx, kid_nids);
        value.truncate_list(&dsym.flat_nodes, fr.node_base);
        value.truncate_list(&dsym.flat_children, fr.child_base);
        value.truncate_list(&dsym.flat_meta, fr.meta_base);
        const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
            .kind = .const_val,
            .child_start = fr.slot_base,
            .child_len = nd.slot_count,
            .meta_start = gb_dsym_cert.const_key_packed_bit | @as(u32, fr.node_idx),
            .fp = fp,
        });
        return .{ .nid = nid, .has_sym = false };
    }
    if (nd.kind == .fixed_fcn) {
        return emit_sym_fcn_node(plan, dsym, gpa, fr.node_idx, kid_nids, used_mask);
    }
    if (dsym.flat_nodes.items.len >= max_flat_nodes) return null;
    const cstart: u32 = @intCast(dsym.flat_children.items.len);
    try dsym.flat_children.appendSlice(gpa, kid_nids);
    const mstart: u32 = @intCast(dsym.flat_meta.items.len);
    if (nd.kind == .fixed_record) {
        try dsym.flat_meta.appendSlice(gpa, schema.field_names[nd.key_start..][0..nd.len]);
    }
    const kind: gb_sym_util.FlatKind = if (nd.kind == .fixed_tuple) .tuple else .record;
    const nid = try gb_dsym_search.emit_flat_node(dsym, gpa, .{
        .kind = kind,
        .child_start = cstart,
        .child_len = nd.len,
        .meta_start = mstart,
    });
    return .{ .nid = nid, .has_sym = true };
}

fn step_shape_child(
    plan: *const Plan,
    dsym: *DirectSym,
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    slots: []const LeafId,
    used_mask: *u64,
    stack: *[packed_row.max_shape_depth + 2]ShapeFrame,
    sp: *usize,
    out_nids: *[512]u32,
    out_sym: *[512]bool,
    out_len: *usize,
) value.Error!bool {
    assert(sp.* > 0);
    assert(sp.* <= stack.len);
    const fr = &stack[sp.* - 1];
    const step = schema.child_at(fr.node_idx, fr.next_child);
    fr.next_child += 1;
    const cslot = fr.slot_base + step.rel_slot;
    const cnd = schema.nodes[step.child_node];
    if (cnd.kind == .leaf or cnd.kind == .bitset_set) {
        if (out_len.* >= out_nids.len) return false;
        const r = if (cnd.kind == .leaf)
            (try emit_leaf_slot(plan, dsym, src, slots[cslot], used_mask)) orelse return false
        else
            (try emit_bitset_node(
                plan,
                dsym,
                src.gpa,
                schema,
                step.child_node,
                cslot,
                slots,
                used_mask,
            )) orelse return false;
        out_nids[out_len.*] = r.nid;
        out_sym[out_len.*] = r.has_sym;
        out_len.* += 1;
        return true;
    }
    if (sp.* >= stack.len) return false;
    stack[sp.*] = .{
        .node_idx = step.child_node,
        .slot_base = cslot,
        .out_base = @intCast(out_len.*),
        .node_base = @intCast(dsym.flat_nodes.items.len),
        .child_base = @intCast(dsym.flat_children.items.len),
        .meta_base = @intCast(dsym.flat_meta.items.len),
    };
    sp.* += 1;
    return true;
}

fn emit_shape_walk(
    plan: *const Plan,
    dsym: *DirectSym,
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    root_idx: u16,
    slot_base: u16,
    slots: []const LeafId,
    used_mask: *u64,
) value.Error!?EmitOut {
    assert(schema.active);
    assert(slot_base < slots.len);
    var stack: [packed_row.max_shape_depth + 2]ShapeFrame = undefined;
    var out_nids: [512]u32 = undefined;
    var out_sym: [512]bool = undefined;
    var sp: usize = 1;
    var out_len: usize = 0;
    stack[0] = .{
        .node_idx = root_idx,
        .slot_base = slot_base,
        .out_base = 0,
        .node_base = @intCast(dsym.flat_nodes.items.len),
        .child_base = @intCast(dsym.flat_children.items.len),
        .meta_base = @intCast(dsym.flat_meta.items.len),
    };
    while (sp > 0) {
        const fr = &stack[sp - 1];
        if (fr.next_child < schema.nodes[fr.node_idx].len) {
            if (!try step_shape_child(
                plan,
                dsym,
                src,
                schema,
                slots,
                used_mask,
                &stack,
                &sp,
                &out_nids,
                &out_sym,
                &out_len,
            )) return null;
            continue;
        }
        const done = stack[sp - 1];
        sp -= 1;
        const res = (try finish_shape_compound(
            plan,
            dsym,
            src.gpa,
            schema,
            done,
            out_nids[done.out_base..out_len],
            out_sym[done.out_base..out_len],
            used_mask,
        )) orelse return null;
        out_len = done.out_base;
        if (sp == 0) return res;
        if (out_len >= out_nids.len) return null;
        out_nids[out_len] = res.nid;
        out_sym[out_len] = res.has_sym;
        out_len += 1;
    }
    unreachable;
}

fn emit_shape_node(
    plan: *const Plan,
    dsym: *DirectSym,
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    root_idx: u16,
    slot_base: u16,
    slots: []const LeafId,
    used_mask: *u64,
) value.Error!?EmitOut {
    const nd0 = schema.nodes[root_idx];
    assert(schema.active);
    assert(slot_base < slots.len);
    if (nd0.kind == .leaf) return emit_leaf_slot(plan, dsym, src, slots[slot_base], used_mask);
    if (nd0.kind == .bitset_set) {
        return emit_bitset_node(plan, dsym, src.gpa, schema, root_idx, slot_base, slots, used_mask);
    }
    if (nd0.kind == .fixed_fcn and nd0.uniform and schema.nodes[nd0.child_node].kind == .leaf) {
        return emit_uniform_leaf_fcn(
            plan,
            dsym,
            src,
            schema,
            root_idx,
            slot_base,
            slots,
            used_mask,
        );
    }
    return emit_shape_walk(plan, dsym, src, schema, root_idx, slot_base, slots, used_mask);
}

pub fn flatten_packed_row(
    plan: *const Plan,
    dsym: *DirectSym,
    src: *const Source,
    schema: *const packed_row.PackedSchema,
    slots: []const LeafId,
) value.Error!?u64 {
    assert(schema.active);
    assert(slots.len == schema.total_slots);
    dsym.clear_flat_bufs();
    try gb_dsym_search.ensure_flat_const_cache(dsym, src.gpa);
    try dsym.flat_roots.ensureTotalCapacity(src.gpa, schema.n_vars);
    var used_mask: u64 = 0;
    var vi: u16 = 0;
    while (vi < schema.n_vars) : (vi += 1) {
        const res = (try emit_shape_node(
            plan,
            dsym,
            src,
            schema,
            schema.var_roots[vi],
            schema.var_slot_start[vi],
            slots,
            &used_mask,
        )) orelse return null;
        dsym.flat_roots.appendAssumeCapacity(res.nid);
    }
    assert(dsym.flat_roots.items.len == schema.n_vars);
    return used_mask;
}
