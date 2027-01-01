//! Cross-ISA lowering of the cur/nxt variable load family (`v`, `v'`, `v[k]`, `v[a][b]`, `.field`).
//! Free functions over `self: anytype` (a backend `JitCompiler`); the ISA-specific selection sits
//! behind the compiler's `emit_*` hooks and `C.R`/`C.mac`, so each backend's bytes are unchanged.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const packed_row = @import("packed_row.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const invalid_u16: u16 = general_ir.invalid_u16;

/// Drops everything emitted since `saved`/`saved_c` and falls back to the generic load stub.
fn emit_load_rollback(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    saved: u32,
    saved_c: usize,
) error{OutOfMemory}!void {
    assert(saved <= self.a.pos());
    assert(saved_c <= self.colds.items.len);
    assert(abs_pc < self.code.len);
    self.a.buf.items.len = saved;
    self.colds.items.len = saved_c;
    return self.emit_tier_a_load_var_inline(inst, abs_pc);
}

/// Common tail of the one-level `f[k]` loads: w0 = function ValueId, key on top of stack.
fn emit_apply1_tail(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
    saved_c: usize,
    with_field: bool,
    j_none: ?@TypeOf(self.*).Miss,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(saved_c <= self.colds.items.len);
    assert(rel < self.unit_len);
    assert(!with_field or inst.b < self.model.field_names.len);
    const tos_in = self.tos_depth;
    try self.tos_load_1(C.reg_w1);
    var m1: [5]C.Miss = undefined;
    try self.emit_inline_apply1_w0_w1(&m1);
    var m2: [4]C.Miss = undefined;
    if (with_field) try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &m2);
    try self.tos_replace_1(C.reg_w0);
    const res_pos = self.a.pos();
    if (j_none) |jn| try self.push_load_colds(&.{jn}, inst, abs_pc, rel, res_pos);
    try self.push_load_colds(&m1, inst, abs_pc, rel, res_pos);
    if (with_field) try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
    self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
}

/// `v[k]` / `v'[k]` (optionally `.field`) without a packed schema.
fn emit_load_idx1_unpacked(
    self: anytype,
    inst: Inst,
    with_field: bool,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.schema == null);
    const is_nxt = inst.flags != 0;
    if (is_nxt and (with_field or inst.a >= general_ir.max_mask_vars)) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    if (is_nxt) try self.flush_tos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.emit_load_w0_slot(base, inst.a);
    var j_none: ?C.Miss = null;
    if (is_nxt) j_none = try self.emit_jump_if_w0_none();
    try emit_apply1_tail(self, inst, abs_pc, rel, saved_c, with_field, j_none);
}

/// `v[k]` with `v` a packed leaf variable: load, resolve, apply (optionally `.field`).
fn emit_load_idx1_packed_leaf(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    with_field: bool,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    assert(abs_pc < self.code.len);
    assert(inst.a < sc.n_vars);
    assert(rel < self.unit_len);
    const is_nxt = inst.flags != 0;
    if (is_nxt) try self.flush_tos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.emit_load_w0_slot(base, sc.var_slot_start[inst.a]);
    try self.emit_leaf_resolve_w0(abs_pc, rel);
    try emit_apply1_tail(self, inst, abs_pc, rel, saved_c, with_field, null);
}

pub fn emit_load_idx1(self: anytype, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const sc = self.schema orelse return emit_load_idx1_unpacked(self, inst, false, abs_pc, rel);
    const is_nxt = inst.flags != 0;
    if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    if (is_nxt) try self.flush_tos();
    const root = sc.var_roots[inst.a];
    const nd = sc.nodes[root];
    if (nd.kind == .leaf) return emit_load_idx1_packed_leaf(self, sc, inst, false, abs_pc, rel);
    if (!nd.uniform or sc.nodes[nd.child_node].kind != .leaf) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const tos_in = self.tos_depth;
    const saved = self.a.pos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.tos_load_1(C.reg_w0);
    if (!try self.emit_dom_idx(sc, root, C.reg_w0, C.reg_w2, abs_pc, rel)) {
        return emit_load_rollback(self, inst, abs_pc, saved, saved_c);
    }
    try self.emit_load_w0_indexed(base, sc.var_slot_start[inst.a]);
    try self.emit_leaf_resolve_w0(abs_pc, rel);
    try self.tos_replace_1(C.reg_w0);
    self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
}

pub fn emit_load_idx1_field(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.code.len > 0);
    const sc = self.schema orelse return emit_load_idx1_unpacked(self, inst, true, abs_pc, rel);
    const is_nxt = inst.flags != 0;
    if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const root = sc.var_roots[inst.a];
    const nd = sc.nodes[root];
    if (nd.kind == .leaf) return emit_load_idx1_packed_leaf(self, sc, inst, true, abs_pc, rel);
    if (!nd.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const cnd = sc.nodes[nd.child_node];
    const rel_slot = resolve_field_rel_slot(self, sc, nd.child_node, inst.b) orelse {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    };
    if (is_nxt) try self.flush_tos();
    const tos_in = self.tos_depth;
    const saved = self.a.pos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.tos_load_1(C.reg_w0);
    if (!try self.emit_dom_idx(sc, root, C.reg_w0, C.reg_w2, abs_pc, rel)) {
        return emit_load_rollback(self, inst, abs_pc, saved, saved_c);
    }
    try self.emit_scale_reg(C.reg_w2, cnd.slot_count);
    try self.emit_load_w0_indexed(base, @as(u32, sc.var_slot_start[inst.a]) + rel_slot);
    try self.emit_leaf_resolve_w0(abs_pc, rel);
    var m2: [4]C.Miss = undefined;
    const tail_field = cnd.kind == .leaf;
    if (tail_field) try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &m2);
    try self.tos_replace_1(C.reg_w0);
    const res_pos = self.a.pos();
    if (tail_field) try self.push_load_colds(&m2, inst, abs_pc, rel, res_pos);
    self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
}

/// Relative slot of field `field_idx` below a uniform child node: 0 for a plain leaf child, the
/// field's slot for a fixed record of leaves, null when the shape is not inlinable.
fn resolve_field_rel_slot(
    self: anytype,
    sc: *const PackedSchema,
    child_node: u16,
    field_idx: u16,
) ?u16 {
    assert(child_node < sc.nodes.len);
    assert(field_idx < self.model.field_names.len);
    const cnd = sc.nodes[child_node];
    if (cnd.kind == .leaf) return 0;
    if (cnd.kind != .fixed_record) return null;
    const d = sc.lookup_field(child_node, self.model.field_names[field_idx]) orelse return null;
    const step = sc.child_at(child_node, d);
    if (sc.nodes[step.child_node].kind != .leaf) return null;
    return step.rel_slot;
}

/// Common tail of the two-level `f[a][b]` loads: w0 = first-level function ValueId.
fn emit_idx2_apply_tail(
    self: anytype,
    inst: Inst,
    with_field: bool,
    need_k1: bool,
    abs_pc: u32,
    rel: u32,
    saved_c: usize,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.code.len > 0);
    const tos_in = self.tos_depth;
    if (need_k1) {
        try self.tos_load_at(C.reg_w1, 1);
        var m1: [5]C.Miss = undefined;
        try self.emit_inline_apply1_w0_w1(&m1);
        try self.push_load_colds(&m1, inst, abs_pc, rel, 0);
    }
    try self.tos_load_at(C.reg_w1, 0);
    var m2: [5]C.Miss = undefined;
    try self.emit_inline_apply1_w0_w1(&m2);
    try self.push_load_colds(&m2, inst, abs_pc, rel, 0);
    if (with_field) {
        var mf: [4]C.Miss = undefined;
        try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &mf);
        try self.push_load_colds(&mf, inst, abs_pc, rel, 0);
    }
    try self.tos_replace_2_with_1(C.reg_w0);
    self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
}

fn emit_load_idx2_unpacked(
    self: anytype,
    inst: Inst,
    with_field: bool,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    assert(abs_pc < self.code.len);
    assert(self.schema == null);
    assert(rel < self.unit_len);
    if ((inst.flags & ~@as(u8, 1)) != 0) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const is_nxt = (inst.flags & 1) != 0;
    if (is_nxt and inst.a >= general_ir.max_mask_vars) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    if (is_nxt) try self.flush_tos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.emit_load_w0_slot(base, inst.a);
    if (is_nxt) {
        const jn = try self.emit_jump_if_w0_none();
        try self.push_load_colds(&.{jn}, inst, abs_pc, rel, 0);
    }
    try emit_idx2_apply_tail(self, inst, with_field, true, abs_pc, rel, saved_c);
}

fn emit_load_idx2_mid_leaf(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    with_field: bool,
    is_nxt: bool,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(inst.a < sc.n_vars);
    assert(rel < self.unit_len);
    if (is_nxt) try self.flush_tos();
    const root = sc.var_roots[inst.a];
    const saved = self.a.pos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.tos_load_at(C.reg_w0, 1);
    if (!try self.emit_dom_idx(sc, root, C.reg_w0, C.reg_w2, abs_pc, rel)) {
        return emit_load_rollback(self, inst, abs_pc, saved, saved_c);
    }
    try self.emit_load_w0_indexed(base, sc.var_slot_start[inst.a]);
    try self.emit_leaf_resolve_w0(abs_pc, rel);
    try emit_idx2_apply_tail(self, inst, with_field, false, abs_pc, rel, saved_c);
}

fn emit_load_idx2_packed_2d(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    is_nxt: bool,
    rel_slot: u16,
    tail_rec_field: bool,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(inst.a < sc.n_vars);
    assert(rel < self.unit_len);
    const root = sc.var_roots[inst.a];
    const nd1 = sc.nodes[root];
    const nd2 = sc.nodes[nd1.child_node];
    const cnd = sc.nodes[nd2.child_node];
    if (is_nxt) try self.flush_tos();
    const tos_in = self.tos_depth;
    const saved = self.a.pos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.tos_load_2(C.reg_w0, C.reg_w1);
    const ok1 = try self.emit_dom_idx(sc, root, C.reg_w0, C.reg_w2, abs_pc, rel);
    const ok2 = ok1 and
        try self.emit_dom_idx(sc, nd1.child_node, C.reg_w1, C.reg_w3, abs_pc, rel);
    if (!ok2) return emit_load_rollback(self, inst, abs_pc, saved, saved_c);
    try self.emit_scale_reg(C.reg_w2, nd2.slot_count);
    try self.emit_scale_reg(C.reg_w3, cnd.slot_count);
    try self.emit_add_regs(C.reg_w2, C.reg_w3);
    try self.emit_load_w0_indexed(base, @as(u32, sc.var_slot_start[inst.a]) + rel_slot);
    try self.emit_leaf_resolve_w0(abs_pc, rel);
    if (tail_rec_field) {
        var mf: [4]C.Miss = undefined;
        try self.emit_inline_rec_field_w0(self.model.field_names[inst.b], &mf);
        try self.push_load_colds(&mf, inst, abs_pc, rel, 0);
    }
    try self.tos_replace_2_with_1(C.reg_w0);
    self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
}

/// `v[a][b]` (with_field: `v[a][b].f`) over cur/nxt variable `v`.
pub fn emit_load_idx2(
    self: anytype,
    inst: Inst,
    with_field: bool,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    const sc = self.schema orelse {
        return emit_load_idx2_unpacked(self, inst, with_field, abs_pc, rel);
    };
    if (!with_field and (inst.flags & 2) != 0) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const is_nxt = if (with_field) inst.flags != 0 else (inst.flags & 1) != 0;
    if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const root = sc.var_roots[inst.a];
    const nd1 = sc.nodes[root];
    if (nd1.kind == .leaf) {
        if (is_nxt) try self.flush_tos();
        const saved_c = self.colds.items.len;
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.emit_load_w0_slot(base, sc.var_slot_start[inst.a]);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        return emit_idx2_apply_tail(self, inst, with_field, true, abs_pc, rel, saved_c);
    }
    if (!nd1.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const nd2 = sc.nodes[nd1.child_node];
    if (nd2.kind == .leaf) {
        return emit_load_idx2_mid_leaf(self, sc, inst, with_field, is_nxt, abs_pc, rel);
    }
    if (!nd2.uniform) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const cnd = sc.nodes[nd2.child_node];
    const rel_slot = if (with_field)
        resolve_field_rel_slot(self, sc, nd2.child_node, inst.b)
    else if (cnd.kind == .leaf) @as(?u16, 0) else null;
    return emit_load_idx2_packed_2d(
        self,
        sc,
        inst,
        is_nxt,
        rel_slot orelse return self.emit_tier_a_load_var_inline(inst, abs_pc),
        with_field and cnd.kind == .leaf,
        abs_pc,
        rel,
    );
}

pub fn emit_load_schema_dom_idx1(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const pc = self.pcode orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    if (inst.a >= sc.n_vars or inst.b >= pc.extra_consts.len) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const tos_in = self.tos_depth;
    const saved = self.a.pos();
    const saved_c = self.colds.items.len;
    try self.tos_load_1(C.reg_w0);
    if (!try self.emit_dom_idx(sc, sc.var_roots[inst.a], C.reg_w0, C.reg_w2, abs_pc, rel)) {
        return emit_load_rollback(self, inst, abs_pc, saved, saved_c);
    }
    try self.tos_replace_1_imm(pc.extra_consts[inst.b]);
    self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
}

pub fn emit_load_var_field(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(inst.b < self.model.field_names.len);
    const fname = self.model.field_names[inst.b];
    const is_nxt = inst.flags != 0;
    if (is_nxt) try self.flush_tos() else try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    var misses: [4]C.Miss = undefined;
    if (self.schema) |sc| {
        if (inst.a >= sc.n_vars or (is_nxt and inst.a >= 64)) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const root = sc.var_roots[inst.a];
        const nd = sc.nodes[root];
        const saved_c = self.colds.items.len;
        var slot: u32 = sc.var_slot_start[inst.a];
        var rec_field = false;
        if (nd.kind == .fixed_record) {
            const d = sc.lookup_field(root, fname) orelse {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            };
            const step = sc.child_at(root, d);
            if (sc.nodes[step.child_node].kind != .leaf) {
                return self.emit_tier_a_load_var_inline(inst, abs_pc);
            }
            slot += step.rel_slot;
        } else if (nd.kind == .leaf) {
            rec_field = true;
        } else {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
        try self.emit_load_w0_slot(base, slot);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        if (rec_field) try self.emit_inline_rec_field_w0(fname, &misses);
        try self.tos_push_reg(C.reg_w0);
        if (rec_field) try self.push_load_colds(&misses, inst, abs_pc, rel, self.a.pos());
        return self.patch_load_colds(saved_c, self.a.pos(), tos_in, self.tos_depth);
    }
    if (is_nxt and inst.a >= general_ir.max_mask_vars) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, is_nxt, inst, abs_pc, rel);
    try self.emit_load_w0_slot(base, inst.a);
    const j_none: ?C.Miss = if (is_nxt) try self.emit_jump_if_w0_none() else null;
    try self.emit_inline_rec_field_w0(fname, &misses);
    try self.tos_push_reg(C.reg_w0);
    const res_pos = self.a.pos();
    if (j_none) |jn| try self.push_load_colds(&.{jn}, inst, abs_pc, rel, res_pos);
    try self.push_load_colds(&misses, inst, abs_pc, rel, res_pos);
    self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
}

/// Inline hit path for non-leaf packed `load_cur_var` / `load_nxt_var` (`vi < 64`):
/// loads `vm.mat_cur[vi]` / `vm.mat_nxt[vi]` directly when armed and cached, falling back to
/// `jit_op_load_var` on miss.
fn emit_load_mat_cached(
    self: anytype,
    comptime is_nxt: bool,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.a < 64);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    const saved_c = self.colds.items.len;
    const off_armed = jc.ctx_off(if (is_nxt) "mat_nxt_armed" else "mat_cur_armed");
    const off_mask = jc.ctx_off(if (is_nxt) "mat_nxt_mask" else "mat_cur_mask");
    const off_ptr = jc.ctx_off(if (is_nxt) "mat_nxt_ptr" else "mat_cur_ptr");
    const bit: u64 = @as(u64, 1) << @intCast(inst.a);
    const j_unarmed = try m.jz_mem8(a, w.ctx, off_armed);
    const j_miss = try m.jtest_mem64(a, .eq, w.ctx, off_mask, bit, w.w0, w.w1);
    try m.ld64(a, w.w1, w.ctx, off_ptr);
    try m.ld32(a, w.w0, w.w1, @as(i32, @intCast(inst.a)) * 4);
    try self.tos_push_reg(w.w0);
    const res_pos = a.pos();
    try self.push_load_colds(&.{ j_unarmed, j_miss }, inst, abs_pc, rel, res_pos);
    self.patch_load_colds(saved_c, res_pos, tos_in, self.tos_depth);
}

pub fn emit_load_nxt_var(self: anytype, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.code.len > 0);
    const sc_opt = self.schema;
    if (sc_opt) |sc| {
        if (inst.a >= sc.n_vars or inst.a >= 64) {
            return self.emit_tier_a_load_var_inline(inst, abs_pc);
        }
        if (sc.nodes[sc.var_roots[inst.a]].kind != .leaf) {
            return emit_load_mat_cached(self, true, inst, abs_pc, rel);
        }
    } else if (inst.a >= general_ir.max_mask_vars) {
        return self.emit_tier_a_load_var_inline(inst, abs_pc);
    }
    try self.flush_tos();
    const saved_c = self.colds.items.len;
    const base = try self.emit_load_base_reg(inst.a, true, inst, abs_pc, rel);
    if (sc_opt) |sc| {
        try self.emit_load_w0_slot(base, sc.var_slot_start[inst.a]);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.emit_stack_push_w0();
        return self.patch_load_colds(saved_c, self.a.pos(), 0, 0);
    }
    try self.emit_load_w0_slot(base, inst.a);
    const j_none: C.Miss = try self.emit_jump_if_w0_none();
    try self.emit_stack_push_w0();
    try self.push_load_colds(&.{j_none}, inst, abs_pc, rel, self.a.pos());
    self.patch_load_colds(saved_c, self.a.pos(), 0, 0);
}

/// `v = v'` over a packed variable with `1..4` flat slots: compares `cur_slots` vs `nxt_slots`
/// inline, pushing `1` on all-equal and `0` on any raw or shared-permanent mismatch; falls back
/// to `jit_op_load_var` only when `nxt_slots == null` or a mismatched non-raw slot has bit 31 set.
pub fn emit_eq_cur_nxt_var(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .eq_cur_nxt_var);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const sc = self.schema orelse return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const vi = inst.a;
    if (vi >= sc.n_vars) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    const start: usize = sc.var_slot_start[vi];
    const cnt: usize = sc.var_slot_count[vi];
    if (cnt == 0 or cnt > 4) return self.emit_tier_a_load_var_inline(inst, abs_pc);
    assert(start + cnt <= sc.total_slots);
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    try m.ld64(a, w.entry, w.ctx, jc.off_nxts);
    var colds: [2]arch.Miss = undefined;
    var n_cold: usize = 0;
    colds[n_cold] = try m.jz64(a, w.entry);
    n_cold += 1;

    var j_diff: [4]arch.Miss = undefined;
    var n_diff: usize = 0;
    var j_false: [4]arch.Miss = undefined;
    var n_false: usize = 0;
    for (0..cnt) |k| {
        const si = start + k;
        const off: i32 = @as(i32, @intCast(si)) * 4;
        try m.ld32(a, w.w0, w.cur, off);
        try m.ld32(a, w.w1, w.entry, off);
        try m.cmp32(a, w.w0, w.w1);
        if (sc.slot_is_raw[si]) {
            j_false[n_false] = try m.jcc(a, .ne);
            n_false += 1;
        } else {
            j_diff[n_diff] = try m.jcc(a, .ne);
            n_diff += 1;
        }
    }
    try m.movi32(a, w.w0, 1);
    const j_done = try m.jmp(a);
    if (n_diff > 0) {
        for (j_diff[0..n_diff]) |jp| m.bind(a, jp);
        try m.or32(a, w.w0, w.w1);
        colds[n_cold] = try m.jneg32(a, w.w0);
        n_cold += 1;
    }
    for (j_false[0..n_false]) |jp| m.bind(a, jp);
    try m.movi32(a, w.w0, 0);
    m.bind(a, j_done);
    try self.tos_push_reg(w.w0);
    const res_pos = a.pos();
    for (colds[0..n_cold]) |jp| {
        try self.cold(.tier_a_load_var, jp, abs_pc, rel, .{
            .resume_pos = res_pos,
            .aux = @bitCast(inst),
            .tos_in = tos_in,
            .tos_out = self.tos_depth,
        });
    }
}

/// Cur/nxt variable load family (one dispatch for slot, var, bit-test, idx and packed-type ops).
pub fn emit_var_load_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) error{OutOfMemory}!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    switch (inst.op) {
        .load_cur_slot => {
            if (self.schema == null) return self.emit_tier_a_load_var_inline(inst, abs_pc);
            try self.flush_to_max(1);
            try self.emit_load_w0_slot(C.R.cur, inst.a);
            try self.emit_leaf_resolve_w0(abs_pc, rel);
            try self.tos_push_reg(C.reg_w0);
        },
        .load_cur_var => {
            if (self.schema) |sc| {
                if (inst.a >= sc.n_vars) {
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                }
                if (sc.nodes[sc.var_roots[inst.a]].kind != .leaf) {
                    if (inst.a < 64) return emit_load_mat_cached(self, false, inst, abs_pc, rel);
                    return self.emit_tier_a_load_var_inline(inst, abs_pc);
                }
                try self.flush_to_max(1);
                try self.emit_load_w0_slot(C.R.cur, sc.var_slot_start[inst.a]);
                try self.emit_leaf_resolve_w0(abs_pc, rel);
                return self.tos_push_reg(C.reg_w0);
            }
            try self.flush_to_max(1);
            try self.emit_load_cur_tos_slot(inst.a);
        },
        .load_nxt_var => try emit_load_nxt_var(self, inst, abs_pc, rel),
        .bit_test_slot => {
            if (self.schema == null) return self.emit_tier_a_load_var_inline(inst, abs_pc);
            if (inst.b == invalid_u16) {
                return self.tos_push_imm(@intFromBool(inst.flags != 0));
            }
            try self.flush_to_max(1);
            try self.emit_bit_test_slot(inst);
            try self.tos_push_reg(C.reg_w0);
        },
        .eq_cur_bitset_const => try self.emit_eq_cur_bitset_const(inst, abs_pc),
        .in_cur_bitset => try self.emit_in_cur_bitset(inst, abs_pc, rel),
        .load_cur_var_idx1 => try emit_load_idx1(self, inst, abs_pc, rel),
        .load_cur_var_idx1_field => try emit_load_idx1_field(self, inst, abs_pc, rel),
        .load_cur_var_idx2 => try emit_load_idx2(self, inst, false, abs_pc, rel),
        .load_cur_var_idx2_field => try emit_load_idx2(self, inst, true, abs_pc, rel),
        .load_cur_var_field => try emit_load_var_field(self, inst, abs_pc, rel),
        .load_schema_dom_idx1 => try emit_load_schema_dom_idx1(self, inst, abs_pc, rel),
        .check_packed_type => try self.emit_check_packed_type(inst, abs_pc, rel),
        .check_packed_type_idx1 => try self.emit_check_packed_type_idx1(inst, abs_pc, rel),
        else => unreachable,
    }
}
