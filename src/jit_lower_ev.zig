//! Cross-ISA lowering of inline `except_var_*` operations (`begin`, `slot`, `step`, `write`,
//! `write_compound`, `end`) and the shared `emit_intern_rec_leaves` helper used by both
//! `except_var_write` and `assign_nxt_rec`. Free functions over `self: anytype` using `C.mac` /
//! `C.R`; x64-only `emit_ev_begin_dom` and lazy-direct `ev_dirty` materialisation are gated by
//! `@hasDecl` / `caps.dirty_flags`.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const la = @import("jit_lower_assign.zig");
const ld = @import("jit_lower_dom.zig");
const lpk = @import("jit_lower_fused_packed.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");

const PackedSchema = packed_row.PackedSchema;
const Inst = general_ir.Inst;
const ColdKind = arch.ColdKind;
const Miss = arch.Miss;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;

const EvOff = struct {
    packed_: i32,
    direct: i32,
    var_: i32,
    ldepth: i32,
    nodes: i32,
    slots: i32,
};

const ev_off_rel: EvOff = .{
    .packed_ = jc.ev_rel_packed,
    .direct = jc.ev_rel_direct,
    .var_ = jc.ev_rel_var,
    .ldepth = jc.ev_rel_ldepth,
    .nodes = jc.ev_rel_nodes,
    .slots = jc.ev_rel_slots,
};

const ev_off_abs: EvOff = .{
    .packed_ = jc.vm_off_ev_packed,
    .direct = jc.vm_off_ev_direct,
    .var_ = jc.vm_off_ev_var,
    .ldepth = jc.vm_off_ev_ldepth,
    .nodes = jc.vm_off_ev_nodes,
    .slots = jc.vm_off_ev_slots,
};

fn ev_offs(C: type) EvOff {
    return if (comptime C.mac.caps.ev_meta_rel) ev_off_rel else ev_off_abs;
}

/// Loads `vm_ptr` (plus `jc.vm_ev_meta_base` when `caps.ev_meta_rel`) into `tos[0]`.
fn load_ev_meta(self: anytype) Err!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    const evr = C.R.tos[0];
    assert(self.code.len > 0);
    assert(self.tos_depth == 0);
    assert(self.a.pos() > 0);
    try C.mac.ld64(&self.a, evr, C.R.ctx, jc.off_vm);
    if (comptime C.mac.caps.ev_meta_rel) try C.mac.addi64(&self.a, evr, jc.vm_ev_meta_base);
    return evr;
}

/// Emits the lazy-direct EXCEPT materialisation call when `caps.dirty_flags` is true.
fn emit_ev_materialize_if_needed(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    assert(comptime C.mac.caps.dirty_flags);
    assert(self.shared_ev_mat_pos > 0);
    assert(self.tos_depth == 0);
    const j_mat = try m.jnz_mem32(&self.a, C.R.ctx, jc.off_ev_dirty);
    try m.call_to(&self.a, self.shared_ev_mat_pos);
    m.bind(&self.a, j_mat);
}

pub fn emit_except_var_op(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const sc = self.schema orelse {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    };
    if (inst.op != .except_var_write or inst.flags != 0) try self.flush_tos();
    switch (inst.op) {
        .except_var_begin => if (inst.flags != 0) {
            if (comptime @hasDecl(C, "emit_ev_begin_dom")) {
                return self.emit_ev_begin_dom(sc, inst, abs_pc, rel);
            }
            self.cur_ev = invalid_u16;
            self.cur_ev_child = invalid_u16;
            self.cur_ev_nodes = @splat(invalid_u16);
            try self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
        } else try emit_ev_begin(self, sc, inst.a, abs_pc, rel),
        .except_var_slot => try emit_ev_slot(self, inst, abs_pc, rel),
        .except_var_step => try emit_ev_step(self, sc, inst, abs_pc, rel),
        .except_var_write => if (inst.flags != 0)
            try emit_ev_write_compound(self, sc, inst, abs_pc, rel)
        else
            try emit_ev_write(self, inst, abs_pc, rel),
        .except_var_end => try emit_ev_end(self, sc, inst.a, abs_pc, rel),
        else => unreachable,
    }
}

pub fn emit_ev_begin(
    self: anytype,
    sc: *const PackedSchema,
    vi: u16,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    self.cur_ev_child = invalid_u16;
    self.cur_ev_nodes = @splat(invalid_u16);
    if (vi >= sc.n_vars or vi >= 64) {
        self.cur_ev = invalid_u16;
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    try m.st16_imm(a, evr, ev.var_, vi, w.w0);
    try m.st16_imm(a, evr, ev.ldepth, 0, w.w0);
    try m.st32_imm(a, w.ctx, jc.off_ev_touched, 1, w.w0);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
        self.cur_ev = invalid_u16;
        try m.st8_imm(a, evr, ev.direct, 0, w.w0);
        try m.st8_imm(a, evr, ev.packed_, 0, w.w0);
        try m.ld32(a, w.w0, w.cur, @as(i32, sc.var_slot_start[vi]) * 4);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try self.emit_stack_push_w0();
        return;
    }
    self.cur_ev = vi;
    const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
    const cnt: u32 = sc.var_slot_count[vi];
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    try m.st8_imm(a, evr, ev.packed_, 1, w.w0);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_ev_dirty, 0, w.w0);
    var j_buf1: ?Miss = null;
    if (comptime !C.mac.caps.dirty_flags) j_buf1 = try m.jnz_mem32(a, w.ctx, jc.off_cp);
    const j_buf2 = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);

    try m.st8_imm(a, evr, ev.direct, 1, w.w0);
    if (comptime C.mac.caps.dirty_flags) {
        try m.lea64(a, w.ids, w.cur, start_b);
        try m.st64(a, w.ids, w.ctx, jc.off_ev_dst);
    } else {
        try self.emit_ensure_nxt_copied();
        try m.lea64(a, w.entry, try self.pin_reg(.nxtp, w.entry), start_b);
        try m.st64(a, w.entry, w.ctx, jc.off_ev_dst);
    }
    const j_done = try m.jmp(a);
    if (j_buf1) |jb| m.bind(a, jb);
    m.bind(a, j_buf2);
    try m.st8_imm(a, evr, ev.direct, 0, w.w0);
    try m.ld64(a, w.w4, w.ctx, jc.off_vm);
    try m.addi64(a, w.w4, jc.vm_off_ev_buf);
    try m.st64(a, w.w4, w.ctx, jc.off_ev_dst);
    try m.lea64(a, w.w3, w.cur, start_b);
    try self.emit_copy_slots(w.w4, w.w3, cnt);
    m.bind(a, j_done);
}

fn emit_ev_slot(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    self.cur_ev_child = invalid_u16;
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    const j1 = try m.jz_mem8(a, evr, ev.packed_);
    try m.st16_imm(a, evr, ev.ldepth, 0, w.w0);
    try m.st16_imm(a, evr, ev.nodes + @as(i32, inst.c) * 2, invalid_u16, w.w0);
    try m.st16_imm(a, evr, ev.slots + @as(i32, inst.c) * 2, inst.b, w.w0);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 1, w.w0);
    if (inst.flags == 1) {
        try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
        try m.ld32(a, w.w0, w.entry, @as(i32, inst.b) * 4);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try m.st32(a, w.w0, w.loc, @as(i32, inst.a) * 4);
    }
    try self.push_cold_at(.tier_b_except, j1, abs_pc, rel);
}

fn emit_ev_step(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    if (inst.c >= 1 and inst.c < 4) return emit_ev_step_nested(self, sc, inst, abs_pc, rel);
    self.cur_ev_child = invalid_u16;
    self.cur_ev_nodes = @splat(invalid_u16);
    if (inst.c != 0 or self.cur_ev == invalid_u16) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const root = sc.var_roots[self.cur_ev];
    const nd = sc.nodes[root];
    if (nd.kind == .leaf or !nd.uniform) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const cnd = sc.nodes[nd.child_node];
    if (inst.flags == 1 and cnd.kind != .leaf) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const saved = a.pos();
    const saved_c = self.colds.items.len;
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    const j_nd = try m.jz_mem8(a, evr, ev.packed_);
    try m.ld16(a, w.w0, evr, ev.var_);
    try m.cmpi32(a, w.w0, self.cur_ev);
    const j_ev_mm = try m.jcc(a, .ne);
    try m.ld32(a, w.w0, w.sp, -4);
    if (!try ld.emit_key_to_dom_idx(self, sc, root, w.w0, w.w2, .tier_b_except, abs_pc, rel)) {
        a.buf.items.len = saved;
        self.colds.items.len = saved_c;
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    self.cur_ev_child = nd.child_node;
    self.cur_ev_nodes = .{ nd.child_node, invalid_u16, invalid_u16, invalid_u16 };
    try m.subi64(a, w.sp, 4);
    if (cnd.slot_count != 1) try m.muli32(a, w.w2, cnd.slot_count);
    try m.st16_imm(a, evr, ev.ldepth, 0, w.w0);
    try m.st16_imm(a, evr, ev.nodes, nd.child_node, w.w0);
    try m.st16(a, w.w2, evr, ev.slots);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, @intFromBool(cnd.kind == .leaf), w.w0);
    if (inst.flags == 1) {
        try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
        try m.ld32_idx(a, w.w0, w.entry, w.w2, 0);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try m.st32(a, w.w0, w.loc, @as(i32, inst.a) * 4);
    }
    try self.push_cold_at(.tier_b_except, j_nd, abs_pc, rel);
    try self.push_cold_at(.tier_b_except, j_ev_mm, abs_pc, rel);
}

fn clear_ev_nodes_from(self: anytype, c: u16) void {
    assert(c <= 4);
    assert(self.cur_ev_nodes.len == 4);
    for (c..4) |ci| self.cur_ev_nodes[ci] = invalid_u16;
}

/// Resolves a preceding `load_const` key against container node `cni` when control can only fall
/// through into `rel` (so the constant key sits on top of the stack at `[sp - 4]`).
fn const_step_target(
    self: anytype,
    sc: *const PackedSchema,
    cni: u16,
    abs_pc: u32,
    rel: u32,
) ?packed_row.ChildStep {
    assert(cni < sc.nodes.len);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.unit_base + rel == abs_pc);
    const cnd = sc.nodes[cni];
    if (cnd.kind == .leaf or cnd.kind == .bitset_set) return null;
    if (rel == 0 or self.is_target.items[rel]) return null;
    const prev = self.code[abs_pc - 1];
    if (prev.op != .load_const) return null;
    assert(prev.a < self.model.consts.len);
    const kv = self.model.consts[prev.a];
    const d = sc.lookup_key(cni, self.pool, kv) orelse return null;
    return sc.child_at(cni, d);
}

fn emit_ev_nested_guards(
    self: anytype,
    evr: @TypeOf(self.*).mac.Reg,
    cni: u16,
    prev_off: i32,
) Err![3]Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(prev_off >= 0);
    assert(prev_off <= 4);
    assert(self.tos_depth == 0);
    const ev = ev_offs(C);
    const j1 = try m.jz_mem8(a, evr, ev.packed_);
    try m.ld16(a, w.w0, evr, ev.ldepth);
    const j2 = try m.jnz32(a, w.w0);
    try m.ld16(a, w.w0, evr, ev.nodes + prev_off);
    try m.cmpi32(a, w.w0, cni);
    const j3 = try m.jcc(a, .ne);
    return .{ j1, j2, j3 };
}

fn emit_ev_nested_commit(
    self: anytype,
    evr: @TypeOf(self.*).mac.Reg,
    inst: Inst,
    next_node: u16,
    is_leaf: bool,
    guards: [3]Miss,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.c >= 1);
    assert(inst.c < 4);
    assert(abs_pc < self.code.len);
    assert(self.tos_depth == 0);
    const c = inst.c;
    const cur_off: i32 = @as(i32, c) * 2;
    const ev = ev_offs(C);
    self.cur_ev_nodes[c] = next_node;
    clear_ev_nodes_from(self, c + 1);
    try m.st16_imm(a, evr, ev.nodes + cur_off, next_node, w.w0);
    try m.st16(a, w.w2, evr, ev.slots + cur_off);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, @intFromBool(is_leaf), w.w0);
    if (inst.flags == 1) {
        try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
        try m.ld32_idx(a, w.w0, w.entry, w.w2, 0);
        try self.emit_leaf_resolve_w0(abs_pc, rel);
        try m.st32(a, w.w0, w.loc, @as(i32, inst.a) * 4);
    }
    for (guards) |jp| try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
}

fn emit_ev_step_nested_const(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    cni: u16,
    step: packed_row.ChildStep,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.c >= 1);
    assert(inst.c < 4);
    assert(step.child_node < sc.nodes.len);
    assert(self.tos_depth == 0);
    const c = inst.c;
    const gnd = sc.nodes[step.child_node];
    if (inst.flags == 1 and gnd.kind != .leaf) {
        clear_ev_nodes_from(self, c);
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const prev_off: i32 = @as(i32, c - 1) * 2;
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    const guards = try emit_ev_nested_guards(self, evr, cni, prev_off);
    try m.subi64(a, w.sp, 4);
    try m.ld16(a, w.w2, evr, ev.slots + prev_off);
    if (step.rel_slot != 0) try m.addi32(a, w.w2, step.rel_slot);
    try emit_ev_nested_commit(
        self,
        evr,
        inst,
        step.child_node,
        gnd.kind == .leaf,
        guards,
        abs_pc,
        rel,
    );
}

fn emit_ev_step_nested(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.c >= 1);
    assert(inst.c < 4);
    assert(self.tos_depth == 0);
    const c = inst.c;
    const cni = self.cur_ev_nodes[c - 1];
    clear_ev_nodes_from(self, c);
    if (cni == invalid_u16) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const cnd = sc.nodes[cni];
    if (cnd.kind == .leaf or cnd.kind == .bitset_set) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    if (const_step_target(self, sc, cni, abs_pc, rel)) |step| {
        return emit_ev_step_nested_const(self, sc, inst, cni, step, abs_pc, rel);
    }
    if (!cnd.uniform) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const gnd = sc.nodes[cnd.child_node];
    if (inst.flags == 1 and gnd.kind != .leaf) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const saved = a.pos();
    const saved_c = self.colds.items.len;
    const prev_off: i32 = @as(i32, c - 1) * 2;
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    const guards = try emit_ev_nested_guards(self, evr, cni, prev_off);
    try m.ld32(a, w.w0, w.sp, -4);
    if (!try ld.emit_key_to_dom_idx(self, sc, cni, w.w0, w.w2, .tier_b_except, abs_pc, rel)) {
        a.buf.items.len = saved;
        self.colds.items.len = saved_c;
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    try m.subi64(a, w.sp, 4);
    if (gnd.slot_count != 1) try m.muli32(a, w.w2, gnd.slot_count);
    try m.ld16(a, w.w3, evr, ev.slots + prev_off);
    try m.add32(a, w.w2, w.w3);
    try emit_ev_nested_commit(
        self,
        evr,
        inst,
        cnd.child_node,
        gnd.kind == .leaf,
        guards,
        abs_pc,
        rel,
    );
}

/// Interns `rel_slots.len` ValueIds from the stack top into `[entry + rel_slots[k] * 4]`.
/// Cold-stub ABI returns `w1` = leaf_id and `entry` = base slot pointer.
pub fn emit_intern_rec_leaves(
    self: anytype,
    rel_slots: []const u16,
    kind: ColdKind,
    abs_pc: u32,
    rel: u32,
    aux2: u32,
    aux3: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(rel_slots.len >= 1);
    assert(rel_slots.len <= 16);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    const n = rel_slots.len;
    for (0..n) |k| {
        const stk_off: i32 = -@as(i32, @intCast((n - k) * 4));
        try m.ld32(a, w.w0, w.sp, stk_off);
        try m.cmp_mem32(a, w.w0, w.ctx, jc.off_p2l_len);
        const jc1 = try m.jcc(a, .hs);
        try m.ld64(a, w.w4, w.ctx, jc.off_p2l_ptr);
        try m.ld32_idx(a, w.w1, w.w4, w.w0, 0);
        const jc2 = try m.jnone32(a, w.w1);
        const st_pos = a.pos();
        try m.st32(a, w.w1, w.entry, @as(i32, rel_slots[k]) * 4);
        for ([_]Miss{ jc1, jc2 }) |jp| {
            try self.cold(kind, jp, abs_pc, rel, .{
                .resume_pos = st_pos,
                .aux = @as(u64, @as(u32, @bitCast(stk_off))),
                .aux2 = aux2,
                .aux3 = aux3,
            });
        }
    }
}

fn emit_ev_write_compound(
    self: anytype,
    sc: *const PackedSchema,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert((inst.flags == 1 or inst.flags == 2));
    assert(self.tos_depth == 0);
    const depth = inst.a;
    const n: usize = inst.c;
    if (depth < 1 or depth > 4 or n < 1 or n > 16) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const tnode = self.cur_ev_nodes[depth - 1];
    if (tnode == invalid_u16) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    var rel_slots: [16]u16 = undefined;
    if (!jc.resolve_compound_leaf_slots(self, sc, tnode, inst.flags == 1, inst.b, n, &rel_slots)) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    const j1 = try m.jz_mem8(a, evr, ev.packed_);
    try m.ld16(a, w.w0, evr, ev.ldepth);
    const j2 = try m.jnz32(a, w.w0);
    try m.ld16(a, w.w0, evr, ev.nodes + @as(i32, depth - 1) * 2);
    try m.cmpi32(a, w.w0, tnode);
    const j3 = try m.jcc(a, .ne);
    for ([_]Miss{ j1, j2, j3 }) |jp| try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);

    if (comptime C.mac.caps.dirty_flags) try emit_ev_materialize_if_needed(self);
    try m.ld16(a, w.w2, evr, ev.slots + @as(i32, depth - 1) * 2);
    try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
    try m.lea_idx64(a, w.entry, w.entry, w.w2, 2);
    try emit_intern_rec_leaves(
        self,
        rel_slots[0..n],
        .tier_a_intern_ev_rec,
        abs_pc,
        rel,
        depth - 1,
        0,
    );
    try m.subi64(a, w.sp, @intCast(n * 4));
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_ev_dirty, 1, w.w0);
}

fn emit_ev_write(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(inst.a >= 1);
    assert(inst.a <= 16);
    assert(rel < self.unit_len);
    try self.flush_to_max(1);
    const tos_in = self.tos_depth;
    const j1 = try m.jz_mem32(a, w.ctx, jc.off_ev_leaf);
    try self.tos_load_1(w.w0);
    try m.cmp_mem32(a, w.w0, w.ctx, jc.off_p2l_len);
    const j2 = try m.jcc(a, .hs);
    try m.ld64(a, w.w4, w.ctx, jc.off_p2l_ptr);
    try m.ld32_idx(a, w.w1, w.w4, w.w0, 0);
    const j3 = try m.jnone32(a, w.w1);
    const store_pos = a.pos();
    try self.tos_pop_1_commit();
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    try m.ld16(a, w.w2, evr, ev.slots + @as(i32, inst.a - 1) * 2);
    try m.ld64(a, w.ids, w.ctx, jc.off_ev_dst);
    if (comptime C.mac.caps.dirty_flags) {
        try m.cmp_mem32_idx(a, w.w1, w.ids, w.w2);
        const j_same = try m.jcc(a, .eq);
        try m.mov32(a, w.w3, w.w1); // `shared_ev_mat_pos` preserves `w3`, returns `ids` = ev_dst
        try emit_ev_materialize_if_needed(self);
        try m.st32_idx(a, w.w3, w.ids, w.w2);
        m.bind(a, j_same);
    } else {
        try m.st32_idx(a, w.w1, w.ids, w.w2);
    }
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    try self.cold(.tier_b_except, j1, abs_pc, rel, .{ .tos_in = tos_in });
    for ([_]Miss{ j2, j3 }) |jp| {
        try self.cold(.tier_a_intern_ev, jp, abs_pc, rel, .{
            .resume_pos = store_pos,
            .tos_in = tos_in,
        });
    }
}

fn emit_ev_end(self: anytype, sc: *const PackedSchema, vi: u16, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    assert(self.tos_depth == 0);
    self.cur_ev = invalid_u16;
    self.cur_ev_child = invalid_u16;
    self.cur_ev_nodes = @splat(invalid_u16);
    if (vi >= 64 or vi >= sc.n_vars) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const ev = ev_offs(C);
    const evr = try load_ev_meta(self);
    if (sc.nodes[sc.var_roots[vi]].kind == .leaf) {
        try self.push_cold_at(.tier_b_except, try m.jnz_mem8(a, evr, ev.packed_), abs_pc, rel);
        try m.st32_imm(a, w.ctx, jc.off_ev_touched, 0, w.w0);
        try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
        return la.emit_assign_nxt_leaf(self, sc, vi, .tier_b_except, abs_pc, rel);
    }
    const bit: u64 = @as(u64, 1) << @intCast(vi);
    const start_b: u32 = @as(u32, sc.var_slot_start[vi]) * 4;
    const cnt: u32 = sc.var_slot_count[vi];
    const j1 = try m.jz_mem8(a, evr, ev.packed_);
    const j_dir = try m.jnz_mem8(a, evr, ev.direct);
    const j2 = try m.jtest_mem64(a, .ne, w.ctx, jc.off_nmask, bit, w.w0, w.w1);
    var j_clean_buf: ?Miss = null;
    if (comptime C.mac.caps.dirty_flags) {
        j_clean_buf = try m.jz_mem32(a, w.ctx, jc.off_ev_dirty);
    }
    try self.emit_ensure_nxt_copied();
    try m.lea64(a, w.w4, try self.pin_reg(.nxtp, w.w4), start_b);
    try m.ld64(a, w.w3, w.ctx, jc.off_vm);
    try m.addi64(a, w.w3, jc.vm_off_ev_buf);
    try self.emit_copy_slots(w.w4, w.w3, cnt);

    m.bind(a, j_dir);
    if (j_clean_buf) |jc_| m.bind(a, jc_);
    if (comptime C.mac.caps.dirty_flags) {
        const j_no_dirty = try m.jz_mem32(a, w.ctx, jc.off_ev_dirty);
        try m.st32_imm(a, w.ctx, jc.off_nxt_dirty, 1, w.w0);
        m.bind(a, j_no_dirty);
    }
    try m.st8_imm(a, evr, ev.packed_, 0, w.w0);
    try m.st8_imm(a, evr, ev.direct, 0, w.w0);
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    try m.st32_imm(a, w.ctx, jc.off_ev_touched, 0, w.w0);
    try lpk.emit_mark_var_assigned(self, vi);
    try self.push_cold_at(.tier_b_except, j1, abs_pc, rel);
    try self.push_cold_at(.tier_b_except, j2, abs_pc, rel);
}
