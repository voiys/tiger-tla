//! PackedCode build, unit entry tables and per-unit slot masks.
const std = @import("std");
const assert = std.debug.assert;
const build_options = @import("build_options");
const builtin = @import("builtin");
const intern = @import("intern.zig");
const StrId = intern.StrId;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const packed_row = @import("packed_row.zig");
const jit_backend = if (builtin.target.cpu.arch == .aarch64)
    @import("jit_a64.zig")
else
    @import("jit_x64.zig");
const packed_dom = @import("general_ir_packed_dom.zig");
const try_lift_forall_type_check = packed_dom.try_lift_forall_type_check;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Inst = ir_types.Inst;
const CompiledPred = ir_types.CompiledPred;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const ir_common = @import("general_ir_common.zig");
const free_slice_fields = ir_common.free_slice_fields;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const BuildOut = PackedCode.BuildOut;
const ImpProjHit = PackedCode.ImpProjHit;
const SlotFrame = PackedCode.SlotFrame;
const SlotWalkCtx = PackedCode.SlotWalkCtx;
const UnitEntries = PackedCode.UnitEntries;
const build_imp_proj_masks = PackedCode.build_imp_proj_masks;
const push_imp_proj_call = PackedCode.push_imp_proj_call;
const specialize_unit = PackedCode.specialize_unit;

pub fn deinit(self: *PackedCode, gpa: std.mem.Allocator) void {
    assert(self.code.len <= std.math.maxInt(u32));
    assert(self.spans.len <= std.math.maxInt(u32));
    assert(self.type_sets.len <= packed_row.max_range_caches);
    free_slice_fields(self, gpa);
    self.jit.deinit(gpa);
    self.* = .empty;
}

pub fn build(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
) error{OutOfMemory}!PackedCode {
    assert(schema.active);
    assert(model.code.len == model.spans.len);
    var out: BuildOut = .{ .gpa = gpa, .def_cache = def_cache };
    errdefer out.deinit();
    var res: PackedCode = .empty;
    errdefer res.deinit(gpa);
    res.action_entries = try build_action_entries(model, schema, pool, &out);
    const rec_info = try build_unit_entries(model, schema, pool, model.rec_defs, &out);
    defer gpa.free(rec_info.lens);
    res.rec_entries = rec_info.entries;
    const inv_info = try build_unit_entries(model, schema, pool, model.invariants, &out);
    defer gpa.free(inv_info.lens);
    res.inv_entries = inv_info.entries;
    const con_info = try build_unit_entries(model, schema, pool, model.constraints, &out);
    defer gpa.free(con_info.lens);
    res.con_entries = con_info.entries;
    out.allow_nxt_bitset = true;
    res.acon_entries = try build_pred_entries(
        model,
        schema,
        pool,
        model.action_constraints,
        &out,
    );
    const imp_info = try build_unit_entries(model, schema, pool, model.implied_actions, &out);
    defer gpa.free(imp_info.lens);
    res.imp_entries = imp_info.entries;
    out.allow_nxt_bitset = false;
    const sw: SlotWalkCtx = .{
        .model = model,
        .schema = schema,
        .out = &out,
        .rec_entries = res.rec_entries,
        .rec_lens = rec_info.lens,
    };
    try build_clause_entries(&sw, pool, &out, &res);
    try @import("general_ir_packed_clauses.zig").build(gpa, model, schema.total_slots, &res);
    try attach_pred_slot_masks(gpa, &sw, &res, inv_info.lens, con_info.lens);
    try build_imp_proj_masks(gpa, &sw, &res, imp_info.lens);
    if (out.code.items.len == 0) {
        res.deinit(gpa);
        out.deinit();
        return .empty;
    }
    res.code = try out.code.toOwnedSlice(gpa);
    res.spans = try out.spans.toOwnedSlice(gpa);
    res.bitset_descs = try out.descs.toOwnedSlice(gpa);
    res.bitset_masks = try out.masks.toOwnedSlice(gpa);
    res.type_checks = try out.type_checks.toOwnedSlice(gpa);
    res.type_slots = try out.type_slots.toOwnedSlice(gpa);
    res.type_sets = try out.type_sets.toOwnedSlice(gpa);
    res.type_var_masks = out.type_var_masks;
    res.extra_consts = try out.extra_consts.toOwnedSlice(gpa);
    return res;
}

pub fn ensure_jit(
    self: *PackedCode,
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    pool: *const ValuePool,
    schema: *const packed_row.PackedSchema,
) error{OutOfMemory}!void {
    assert(schema.active);
    assert(self.code.len == self.spans.len);
    assert(pool.empty_set != none);
    if (comptime !build_options.enable_jit) return;
    if (self.jit_tried or self.jit.buf.code_ptr != null or self.code.len == 0) return;
    self.jit_tried = true;
    self.jit = try jit_backend.NativeJit.build_packed(gpa, model, pool, self, schema);
}

pub inline fn find_imp_proj(self: *const PackedCode, entry: u32) ?ImpProjHit {
    assert(entry != invalid_pc);
    assert(self.imp_proj_masks.len == 0 or self.imp_proj_masks.len == self.imp_entries.len);
    if (self.imp_proj_masks.len == 0) return null;
    for (self.imp_entries, 0..) |e, k| {
        if (e == entry) {
            const proj = self.imp_proj_masks[k];
            if (!proj.active) return null;
            return .{ .idx = @intCast(k), .proj = proj };
        }
    }
    return null;
}

pub fn build_action_entries(
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    out: *BuildOut,
) error{OutOfMemory}![]u32 {
    assert(schema.active);
    assert(out.code.items.len == out.spans.items.len);
    if (model.actions.len == 0) return &.{};
    const entries = try out.gpa.alloc(u32, model.actions.len);
    errdefer out.gpa.free(entries);
    @memset(entries, invalid_pc);
    for (model.actions, 0..) |ca, ai| {
        if (ca.fast_body_entry == invalid_pc or ca.fast_body_len == 0) continue;
        entries[ai] = try specialize_unit(
            model,
            schema,
            pool,
            ca.fast_body_entry,
            ca.fast_body_len,
            out,
        );
    }
    return entries;
}

pub fn build_unit_entries(
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    items: anytype,
    out: *BuildOut,
) error{OutOfMemory}!UnitEntries {
    assert(schema.active);
    assert(out.code.items.len == out.spans.items.len);
    if (items.len == 0) return .{ .entries = &.{}, .lens = &.{} };
    const entries = try out.gpa.alloc(u32, items.len);
    errdefer out.gpa.free(entries);
    const lens = try out.gpa.alloc(u32, items.len);
    errdefer out.gpa.free(lens);
    @memset(entries, invalid_pc);
    @memset(lens, 0);
    for (items, 0..) |it, idx| {
        if (it.entry == invalid_pc or it.code_len == 0) continue;
        const pe = try specialize_unit(model, schema, pool, it.entry, it.code_len, out);
        entries[idx] = pe;
        lens[idx] = @as(u32, @intCast(out.code.items.len)) - pe;
    }
    return .{ .entries = entries, .lens = lens };
}

pub fn build_pred_entries(
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    preds: []const CompiledPred,
    out: *BuildOut,
) error{OutOfMemory}![]u32 {
    assert(schema.active);
    assert(out.code.items.len == out.spans.items.len);
    const info = try build_unit_entries(model, schema, pool, preds, out);
    if (info.lens.len > 0) out.gpa.free(info.lens);
    return info.entries;
}

pub fn is_cheap_jit_clause(slice: []const Inst) bool {
    return packed_dom.is_cheap_jit_clause(Inst, slice);
}

pub fn is_subvar_narrow(
    schema: *const packed_row.PackedSchema,
    read_cur_mask: u64,
    smask: packed_row.SlotMask,
) bool {
    assert(schema.active);
    assert(schema.total_slots <= packed_row.max_flat_slots);
    if (schema.total_slots <= schema.n_vars or packed_row.slot_mask_is_all(smask)) return false;
    var si: usize = 0;
    while (si < schema.total_slots) : (si += 1) {
        const vi = schema.slot_var_idx[si];
        if (vi < 64 and (read_cur_mask & (@as(u64, 1) << @intCast(vi))) != 0 and
            !packed_row.slot_mask_has(smask, si)) return true;
    }
    return false;
}

fn build_clause_entries(
    sw: *const SlotWalkCtx,
    pool: *ValuePool,
    out: *BuildOut,
    res: *PackedCode,
) error{OutOfMemory}!void {
    const model = sw.model;
    const schema = sw.schema;
    assert(schema.active);
    assert(out.code.items.len == out.spans.items.len);
    const n = model.inv_clauses.len;
    if (n == 0) return;
    res.clause_entries = try out.gpa.alloc(u32, n);
    @memset(res.clause_entries, invalid_pc);
    res.clause_single_entries = try out.gpa.alloc(u32, n);
    @memset(res.clause_single_entries, invalid_pc);
    res.clause_type_check = try out.gpa.alloc(u16, n);
    @memset(res.clause_type_check, invalid_u16);
    res.clause_cheap_jit = try out.gpa.alloc(bool, n);
    @memset(res.clause_cheap_jit, false);
    res.clause_slot_masks = try out.gpa.alloc(packed_row.SlotMask, n);
    for (model.inv_clauses, 0..) |cl, ci| {
        var pe: u32 = invalid_pc;
        var plen: u32 = 0;
        if (cl.entry != invalid_pc and cl.code_len > 0) {
            pe = try specialize_unit(model, schema, pool, cl.entry, cl.code_len, out);
            plen = @as(u32, @intCast(out.code.items.len)) - pe;
            res.clause_entries[ci] = pe;
            const slice = out.code.items[pe..][0..plen];
            res.clause_cheap_jit[ci] = is_cheap_jit_clause(slice);
            if (slice.len == 2 and slice[0].op == .check_packed_type and
                slice[0].flags == 0 and slice[1].op == .ret_bool)
            {
                res.clause_type_check[ci] = slice[0].a;
            }
        }
        if (cl.single_entry != invalid_pc and cl.single_len > 0) {
            const se = try specialize_unit(
                model,
                schema,
                pool,
                cl.single_entry,
                cl.single_len,
                out,
            );
            res.clause_single_entries[ci] = se;
            if (cl.kind == .forall_fcn1 and res.clause_type_check[ci] == invalid_u16) {
                const s_sl = out.code.items[se..];
                if (try try_lift_forall_type_check(schema, pool, cl, s_sl, out)) |tc| {
                    res.clause_type_check[ci] = tc;
                }
            }
        }
        const smask = compute_unit_slot_mask(sw, pe, plen, cl.read_cur_mask);
        res.clause_slot_masks[ci] = smask;
        if (is_subvar_narrow(schema, cl.read_cur_mask, smask)) {
            res.has_narrow_clause_slots = true;
        }
    }
}

pub fn add_field_depth2_slots(
    schema: *const packed_row.PackedSchema,
    node1: u16,
    base1: usize,
    fname: StrId,
    m: *packed_row.SlotMask,
) bool {
    assert(schema.active);
    assert(node1 < schema.nodes.len);
    const nd1 = schema.nodes[node1];
    if (nd1.kind == .leaf or nd1.kind == .bitset_set) return false;
    var k2: u16 = 0;
    while (k2 < nd1.len) : (k2 += 1) {
        const s2 = schema.child_at(node1, k2);
        const nd2 = schema.nodes[s2.child_node];
        if (nd2.kind != .fixed_record) return false;
        const d3 = schema.lookup_field(s2.child_node, fname) orelse return false;
        const s3 = schema.child_at(s2.child_node, d3);
        packed_row.slot_mask_add_range(
            m,
            base1 + s2.rel_slot + s3.rel_slot,
            schema.nodes[s3.child_node].slot_count,
        );
    }
    return true;
}

pub fn add_var_field_slots(
    schema: *const packed_row.PackedSchema,
    model: *const CompiledModel,
    vi: u16,
    fi: u16,
    depth: u8,
    m: *packed_row.SlotMask,
) void {
    assert(schema.active);
    assert(depth <= 2);
    assert(m.len == 4);
    if (vi >= schema.n_vars or fi >= model.field_names.len) return;
    const fname = model.field_names[fi];
    const root = schema.var_roots[vi];
    const start = schema.var_slot_start[vi];
    const cnt = schema.var_slot_count[vi];
    if (depth == 0) {
        if (schema.nodes[root].kind == .fixed_record) {
            if (schema.lookup_field(root, fname)) |d1| {
                const s1 = schema.child_at(root, d1);
                packed_row.slot_mask_add_range(
                    m,
                    start + s1.rel_slot,
                    schema.nodes[s1.child_node].slot_count,
                );
                return;
            }
        }
        packed_row.slot_mask_add_range(m, start, cnt);
        return;
    }
    const nd0 = schema.nodes[root];
    if (nd0.kind == .leaf or nd0.kind == .bitset_set) {
        packed_row.slot_mask_add_range(m, start, cnt);
        return;
    }
    var ok_all = true;
    var k1: u16 = 0;
    while (k1 < nd0.len) : (k1 += 1) {
        const s1 = schema.child_at(root, k1);
        if (depth == 1) {
            const nd1 = schema.nodes[s1.child_node];
            if (nd1.kind == .fixed_record) {
                if (schema.lookup_field(s1.child_node, fname)) |d2| {
                    const s2 = schema.child_at(s1.child_node, d2);
                    packed_row.slot_mask_add_range(
                        m,
                        start + s1.rel_slot + s2.rel_slot,
                        schema.nodes[s2.child_node].slot_count,
                    );
                    continue;
                }
            }
            ok_all = false;
            break;
        }
        if (!add_field_depth2_slots(schema, s1.child_node, start + s1.rel_slot, fname, m)) {
            ok_all = false;
            break;
        }
    }
    if (!ok_all) packed_row.slot_mask_add_range(m, start, cnt);
}

pub fn add_var_slots(
    schema: *const packed_row.PackedSchema,
    vi: u16,
    m: *packed_row.SlotMask,
) bool {
    assert(schema.active);
    assert(schema.n_vars <= packed_row.max_vars);
    if (vi >= schema.n_vars) return false;
    packed_row.slot_mask_add_range(m, schema.var_slot_start[vi], schema.var_slot_count[vi]);
    return true;
}

pub fn step_slot_mask_inst(
    sw: *const SlotWalkCtx,
    inst: Inst,
    m: *packed_row.SlotMask,
    stk: *[16]SlotFrame,
    sp: *usize,
    visited: *u64,
) bool {
    const schema = sw.schema;
    const out = sw.out;
    assert(schema.active);
    assert(sp.* <= stk.len);
    assert(sw.rec_entries.len == sw.rec_lens.len);
    switch (inst.op) {
        .load_cur_slot => packed_row.slot_mask_set(m, inst.a),
        .bit_test_slot => if (inst.b != invalid_u16) packed_row.slot_mask_set(m, inst.a),
        .load_cur_var_field, .load_cur_var_idx1_field, .load_cur_var_idx2_field => {
            if (inst.flags != 0) return false;
            const d: u8 = if (inst.op == .load_cur_var_field)
                0
            else if (inst.op == .load_cur_var_idx1_field) 1 else 2;
            add_var_field_slots(schema, sw.model, inst.a, inst.b, d, m);
        },
        .load_cur_var, .load_cur_var_idx1 => return inst.flags == 0 and
            add_var_slots(schema, inst.a, m),
        .load_cur_var_idx2 => return (inst.flags & 1) == 0 and
            add_var_slots(schema, inst.a, m),
        .in_cur_bitset => return (inst.flags & 2) == 0 and add_var_slots(schema, inst.a, m),
        .check_cur_fcn, .eq_cur_bitset_const => return add_var_slots(schema, inst.a, m),
        .check_packed_type => {
            if (inst.flags != 0 or inst.a >= out.type_checks.items.len) return false;
            const tc = out.type_checks.items[inst.a];
            const base = schema.var_slot_start[tc.var_idx];
            for (out.type_slots.items[tc.slot_start..][0..tc.slot_len]) |ts| {
                packed_row.slot_mask_set(m, base + ts.rel_slot);
            }
        },
        .check_packed_type_idx1 => {
            if (inst.flags != 0 or inst.a >= out.type_checks.items.len) return false;
            return add_var_slots(schema, out.type_checks.items[inst.a].var_idx, m);
        },
        .choice_iter_bitset => {
            if (inst.b >= out.descs.items.len) return false;
            return add_var_slots(schema, out.descs.items[inst.b].vi, m);
        },
        .quant_init_bitset, .iter_push_bitset => {
            if (inst.c >= out.descs.items.len) return false;
            if (out.descs.items[inst.c].is_nxt) return false;
            return add_var_slots(schema, out.descs.items[inst.c].vi, m);
        },
        .call_def => return inst.flags == 0 and push_imp_proj_call(sw, inst, stk, sp, visited),
        .load_nxt_var, .eq_cur_nxt_var, .eq_nxt_var_except1, .eq_fcn_except1 => return false,
        .eval_enabled, .fallback_ast => return false,
        else => {},
    }
    return true;
}

pub fn compute_unit_slot_mask(
    sw: *const SlotWalkCtx,
    entry: u32,
    len: u32,
    fallback_vars: u64,
) packed_row.SlotMask {
    assert(sw.schema.active);
    assert(sw.rec_entries.len == sw.rec_lens.len);
    const fb = packed_row.slot_mask_from_var_mask(sw.schema, fallback_vars);
    if (entry == invalid_pc or len == 0) return fb;
    var stk: [16]SlotFrame = undefined;
    var sp: usize = 1;
    stk[0] = .{ .s = entry, .n = len };
    var visited: u64 = 0;
    var m = packed_row.slot_mask_empty;
    while (sp > 0) {
        sp -= 1;
        const fr = stk[sp];
        for (sw.out.code.items[fr.s..][0..fr.n]) |inst| {
            if (!step_slot_mask_inst(sw, inst, &m, &stk, &sp, &visited)) return fb;
        }
    }
    return m;
}

pub fn attach_pred_slot_masks(
    gpa: std.mem.Allocator,
    sw: *const SlotWalkCtx,
    res: *PackedCode,
    inv_lens: []const u32,
    con_lens: []const u32,
) error{OutOfMemory}!void {
    assert(sw.schema.active);
    assert(res.rec_entries.len == sw.rec_lens.len);
    res.inv_slot_masks = try build_pred_slot_masks(
        gpa,
        sw,
        sw.model.invariants,
        res.inv_entries,
        inv_lens,
    );
    res.con_slot_masks = try build_pred_slot_masks(
        gpa,
        sw,
        sw.model.constraints,
        res.con_entries,
        con_lens,
    );
    mark_narrow_pred_masks(sw.schema, sw.model.invariants, res.inv_slot_masks, res);
    mark_narrow_pred_masks(sw.schema, sw.model.constraints, res.con_slot_masks, res);
}

fn mark_narrow_pred_masks(
    schema: *const packed_row.PackedSchema,
    preds: []const CompiledPred,
    masks: []const packed_row.SlotMask,
    res: *PackedCode,
) void {
    assert(schema.active);
    assert(preds.len == masks.len);
    if (res.has_narrow_clause_slots) return;
    for (preds, masks) |cp, smask| {
        if (cp.masks_closed and cp.is_pure_total and
            is_subvar_narrow(schema, cp.read_cur_mask, smask))
        {
            res.has_narrow_clause_slots = true;
            return;
        }
    }
}

pub fn build_pred_slot_masks(
    gpa: std.mem.Allocator,
    sw: *const SlotWalkCtx,
    preds: []const CompiledPred,
    entries: []const u32,
    lens: []const u32,
) error{OutOfMemory}![]packed_row.SlotMask {
    assert(sw.schema.active);
    assert(preds.len == entries.len);
    assert(preds.len == lens.len);
    if (preds.len == 0) return &.{};
    const masks = try gpa.alloc(packed_row.SlotMask, preds.len);
    for (preds, 0..) |cp, pi| {
        masks[pi] = if (cp.masks_closed and cp.is_pure_total)
            compute_unit_slot_mask(sw, entries[pi], lens[pi], cp.read_cur_mask)
        else
            packed_row.slot_mask_all;
    }
    return masks;
}

pub fn mark_var_full_words(
    schema: *const packed_row.PackedSchema,
    vi: u16,
    wm: *[packed_row.max_flat_slots]packed_row.LeafId,
) bool {
    assert(schema.active);
    assert(schema.total_slots <= packed_row.max_flat_slots);
    if (vi >= schema.n_vars) return false;
    const st: usize = schema.var_slot_start[vi];
    const cnt: usize = schema.var_slot_count[vi];
    for (st..st + cnt) |si| wm[si] = std.math.maxInt(packed_row.LeafId);
    return true;
}

pub fn mark_slot_mask_full_words(
    sm: packed_row.SlotMask,
    total_slots: usize,
    wm: *[packed_row.max_flat_slots]packed_row.LeafId,
) void {
    assert(total_slots <= packed_row.max_flat_slots);
    assert(sm.len == 4);
    for (0..4) |wi| {
        var w = sm[wi];
        while (w != 0) {
            const si = wi * 64 + @as(usize, @ctz(w));
            w &= w - 1;
            if (si < total_slots) wm[si] = std.math.maxInt(packed_row.LeafId);
        }
    }
}

pub fn mark_bitset_desc_words(
    schema: *const packed_row.PackedSchema,
    out: *const BuildOut,
    desc_idx: u16,
    wm: *[packed_row.max_flat_slots]packed_row.LeafId,
) bool {
    assert(schema.active);
    assert(schema.total_slots <= packed_row.max_flat_slots);
    if (desc_idx >= out.descs.items.len) return false;
    const desc = out.descs.items[desc_idx];
    if (desc.vi >= schema.n_vars) return false;
    const st: usize = schema.var_slot_start[desc.vi];
    const cnt: usize = schema.var_slot_count[desc.vi];
    if (desc.mask_off == invalid_u16) {
        for (st..st + cnt) |si| wm[si] = std.math.maxInt(packed_row.LeafId);
        return true;
    }
    const moff: usize = desc.mask_off;
    if (moff + cnt > out.masks.items.len) return false;
    for (0..cnt) |w| wm[st + w] |= out.masks.items[moff + w];
    return true;
}
