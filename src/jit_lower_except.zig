//! Cross-ISA inline lowering of value-level EXCEPT chains (`except_step`, `except_unwind`),
//! packed `except_var_begin` with domain check (`emit_ev_begin_dom`), and packed non-leaf
//! `except_var_step` (`flags == 1`) / `except_var_write` (`flags == 0`) fast paths.
const std = @import("std");
const assert = std.debug.assert;
const arch = @import("jit_arch.zig");
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lcl = @import("jit_lower_call.zig");
const ld = @import("jit_lower_dom.zig");
const le = @import("jit_lower_ev.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const Inst = general_ir.Inst;
const Miss = arch.Miss;
const PackedSchema = packed_row.PackedSchema;
const Vm = general_ir.VmExec;
const Err = error{OutOfMemory};
const invalid_u16 = general_ir.invalid_u16;
const except_pos_off: u32 = @intCast(@offsetOf(Vm, "except_pos"));
const except_pos_len: u32 = @intCast(@typeInfo(@FieldType(Vm, "except_pos")).array.len);

/// Small fixed-capacity patch buffer shared by `jit_lower_except` and `jit_lower_indom`.
pub fn MissList(comptime cap: usize) type {
    return struct {
        const Self = @This();
        items: [cap]Miss = undefined,
        len: usize = 0,

        pub fn add(self: *Self, jp: Miss) void {
            assert(self.len < cap);
            assert(jp.pos > 0);
            self.items[self.len] = jp;
            self.len += 1;
        }

        pub fn bind_all(self: *const Self, M: type, a: anytype) void {
            assert(self.len <= cap);
            assert(a.pos() > 0);
            for (self.items[0..self.len]) |jp| M.bind(a, jp);
        }
    };
}

/// Linear scan of `ids[0..n_reg]` comparing each 32-bit element against `key_reg`.
/// Returns the `.eq` hit branch with matching index in `idx_reg`.
pub fn emit_scan_ids_eq(
    self: anytype,
    key_reg: anytype,
    n_reg: anytype,
    idx_reg: anytype,
) Err!Miss {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const a = &self.a;
    assert(idx_reg != n_reg);
    assert(idx_reg != key_reg);
    try m.movi32(a, idx_reg, 0);
    const lp = a.pos();
    try m.cmp_mem32_idx(a, key_reg, C.R.ids, idx_reg);
    const j_hit = try m.jcc(a, .eq);
    try m.addi32(a, idx_reg, 1);
    try m.cmp32(a, idx_reg, n_reg);
    try m.jcc_to(a, .lo, lp);
    return j_hit;
}

pub const EvField = enum { packed_, direct, var_, ldepth, nodes, slots };

pub fn ev_off(C: type, comptime field: EvField) i32 {
    const rel = comptime C.mac.caps.ev_meta_rel;
    return switch (field) {
        .packed_ => if (rel) jc.ev_rel_packed else jc.vm_off_ev_packed,
        .direct => if (rel) jc.ev_rel_direct else jc.vm_off_ev_direct,
        .var_ => if (rel) jc.ev_rel_var else jc.vm_off_ev_var,
        .ldepth => if (rel) jc.ev_rel_ldepth else jc.vm_off_ev_ldepth,
        .nodes => if (rel) jc.ev_rel_nodes else jc.vm_off_ev_nodes,
        .slots => if (rel) jc.ev_rel_slots else jc.vm_off_ev_slots,
    };
}

/// Loads `vm_ptr` (+ `jc.vm_ev_meta_base` when `caps.ev_meta_rel`) into `tos[0]`.
pub fn emit_ev_load_meta(self: anytype) Err!@TypeOf(self.*).mac.Reg {
    const C = @TypeOf(self.*);
    const evr = C.R.tos[0];
    assert(self.tos_depth == 0);
    assert(self.code.len > 0);
    try C.mac.ld64(&self.a, evr, C.R.ctx, jc.off_vm);
    if (comptime C.mac.caps.ev_meta_rel) try C.mac.addi64(&self.a, evr, jc.vm_ev_meta_base);
    return evr;
}

/// Calls x64's lazy-direct EXCEPT materialiser when `caps.dirty_flags` is true.
pub fn emit_ev_mat_if_needed(self: anytype) Err!void {
    const C = @TypeOf(self.*);
    assert(self.tos_depth == 0);
    assert(self.code.len > 0);
    if (comptime C.mac.caps.dirty_flags) {
        assert(self.shared_ev_mat_pos > 0);
        const j_mat = try C.mac.jnz_mem32(&self.a, C.R.ctx, jc.off_ev_dirty);
        try C.mac.call_to(&self.a, self.shared_ev_mat_pos);
        C.mac.bind(&self.a, j_mat);
    }
}

pub fn nodes_structurally_equal(sc: *const PackedSchema, a0: u16, b0: u16) bool {
    assert(a0 < sc.nodes.len);
    assert(b0 < sc.nodes.len);
    assert(sc.active);
    var stk: [32]struct { a: u16, b: u16 } = undefined;
    var sp: usize = 1;
    stk[0] = .{ .a = a0, .b = b0 };
    while (sp > 0) {
        sp -= 1;
        const pair = stk[sp];
        if (pair.a == pair.b) continue;
        const na = sc.nodes[pair.a];
        const nb = sc.nodes[pair.b];
        if (na.kind != nb.kind or na.len != nb.len or na.dom_kind != nb.dom_kind or
            na.slot_count != nb.slot_count) return false;
        switch (na.kind) {
            .leaf => continue,
            .bitset_set => if (na.key_start != nb.key_start) return false else continue,
            .fixed_record => {
                const fa = sc.field_names[na.key_start..][0..na.len];
                const fb = sc.field_names[nb.key_start..][0..nb.len];
                if (!std.mem.eql(value.StrId, fa, fb)) return false;
            },
            .fixed_fcn => switch (na.dom_kind) {
                .int_range => if (na.int_lo != nb.int_lo) return false,
                .perm_keys => {
                    const ka = sc.dom_keys[na.key_start..][0..na.len];
                    const kb = sc.dom_keys[nb.key_start..][0..nb.len];
                    if (!std.mem.eql(value.ValueId, ka, kb)) return false;
                },
                else => return false,
            },
            .fixed_tuple => {},
        }
        if (na.uniform and nb.uniform) {
            if (sp >= stk.len) return false;
            stk[sp] = .{ .a = na.child_node, .b = nb.child_node };
            sp += 1;
        } else {
            for (0..na.len) |k| {
                const sa = sc.child_at(pair.a, @intCast(k));
                const sb = sc.child_at(pair.b, @intCast(k));
                if (sa.rel_slot != sb.rel_slot or sp >= stk.len) return false;
                stk[sp] = .{ .a = sa.child_node, .b = sb.child_node };
                sp += 1;
            }
        }
    }
    return true;
}

fn emit_step_record_fcn(self: anytype, slows: *MissList(16)) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.tos_depth == 0);
    assert(slows.len + 9 <= 16);
    try m.cmpi32(a, w.w2, jc.tag_record);
    const j_not_rec = try m.jcc(a, .ne);
    slows.add(try m.jneg32(a, w.w1));
    try m.entry_addr(a, w.w0, w.w1);
    try m.ld8(a, w.w2, w.w0, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_str_v);
    slows.add(try m.jcc(a, .ne));
    try m.ld32(a, w.w0, w.w0, jc.entry_off_a);
    const j_rec_ok = try m.jmp(a);

    m.bind(a, j_not_rec);
    try m.cmpi32(a, w.w2, jc.tag_fcn);
    slows.add(try m.jcc(a, .ne));
    try m.mov32(a, w.w0, w.w1);

    m.bind(a, j_rec_ok);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    slows.add(try m.jz32(a, w.w2));
    try m.cmpi32(a, w.w2, 8);
    slows.add(try m.jcc(a, .hi));
    try m.ld32(a, w.w4, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w4, 2);
    const j_hit = try emit_scan_ids_eq(self, w.w0, w.w2, w.w4);
    slows.add(try m.jmp(a));
    m.bind(a, j_hit);
    try m.add32(a, w.w2, w.w4);
    try m.ld32_idx(a, w.w0, w.ids, w.w2, 0);
}

/// Lowers value-level `except_step` inline for tuple/record/small-fcn hits and via zero-sync
/// Tier-A `rt.jit_op_except_step` (with direct JIT branch on OOB miss) otherwise.
pub fn emit_except_step(self: anytype, inst: Inst, abs_pc: u32, rel: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .except_step);
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    try self.flush_tos();
    if (inst.b >= self.unit_len) {
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    var slows: MissList(16) = .{};
    try m.ld32(a, w.w3, w.ctx, jc.off_ep);
    try m.cmpi32(a, w.w3, except_pos_len);
    slows.add(try m.jcc(a, .hs));
    try m.ld32(a, w.w0, w.sp, -8);
    try m.ld32(a, w.w1, w.sp, -4);
    try self.emit_resolve_entry();

    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_tuple);
    const j_not_tup = try m.jcc(a, .ne);
    try m.lea32(a, w.w4, w.w1, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w4, jc.small_int_count);
    slows.add(try m.jcc(a, .hs));
    try m.lea32(a, w.w4, w.w1, -@as(i32, jc.small_int_zero + 1));
    try m.cmp_mem32(a, w.w4, w.entry, jc.entry_off_n);
    slows.add(try m.jcc(a, .hs));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.add32(a, w.w2, w.w4);
    try m.ld32_idx(a, w.w0, w.ids, w.w2, 0);
    const j_tup_ok = try m.jmp(a);

    m.bind(a, j_not_tup);
    try emit_step_record_fcn(self, &slows);
    m.bind(a, j_tup_ok);

    try m.ld64(a, w.w2, w.ctx, jc.off_vm);
    try m.lea64(a, w.w2, w.w2, except_pos_off);
    try m.st32_idx(a, w.w4, w.w2, w.w3);
    try m.addi32(a, w.w3, 1);
    try m.st32(a, w.w3, w.ctx, jc.off_ep);
    if (inst.flags != 0) {
        try m.subi64(a, w.sp, 4);
        try m.st32(a, w.w0, w.loc, @as(i32, inst.a) * 4);
    } else {
        try m.st32(a, w.w0, w.sp, -4);
    }
    const j_done = try m.jmp(a);

    slows.bind_all(m, a);
    try m.st64(a, w.sp, w.ctx, jc.off_sp);
    try m.mov64(a, w.arg[0], w.ctx);
    try m.movi64(a, w.arg[1], @bitCast(inst));
    try m.call_abs(a, @intFromPtr(&rt.jit_op_except_step));
    try m.ld64(a, w.sp, w.ctx, jc.off_sp);
    try self.emit_reload_perm();
    try m.cmpi32(a, w.ret, 1);
    try self.push_cold_at(.err_ret, try m.jcc(a, .hi), abs_pc, rel);
    try self.emit_cond_jump_to_rel(.eq, rel, inst.b);
    m.bind(a, j_done);
}

/// Lowers `except_unwind` via zero-sync Tier-A `rt.jit_op_except_unwind`.
pub fn emit_except_unwind(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    assert(inst.op == .except_unwind);
    assert(abs_pc < self.code.len);
    return lcl.emit_tier_a_u32_stack(
        self,
        @intFromPtr(&rt.jit_op_except_unwind),
        inst.a,
        abs_pc,
    );
}

/// Cross-ISA `except_var_begin` with `flags == 1` (domain check against fixed_fcn perm_keys).
pub fn emit_ev_begin_dom(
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
    assert(inst.flags != 0);
    assert(self.tos_depth == 0);
    const vi = inst.a;
    const ok = inst.flags == 1 and vi < sc.n_vars and vi < 64 and blk: {
        const nd = sc.nodes[sc.var_roots[vi]];
        break :blk nd.kind == .fixed_fcn and nd.dom_kind == .perm_keys and
            nd.len > 0 and nd.len <= 8;
    };
    if (!ok) {
        self.cur_ev = invalid_u16;
        self.cur_ev_child = invalid_u16;
        self.cur_ev_nodes = @splat(invalid_u16);
        return self.emit_tier_b_direct(@intFromPtr(&rt.jit_op_except), abs_pc);
    }
    const nd = sc.nodes[sc.var_roots[vi]];
    const keys = sc.dom_keys[nd.key_start..][0..nd.len];
    var slows: MissList(12) = .{};
    try m.ld32(a, w.w0, w.sp, -4);
    slows.add(try m.jneg32(a, w.w0));
    try m.entry_addr(a, w.entry, w.w0);
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_set_enum);
    slows.add(try m.jcc(a, .ne));
    slows.add(try m.jnz_mem32(a, w.entry, jc.entry_off_b));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w2, nd.len);
    slows.add(try m.jcc(a, .ne));
    const pids = try self.pin_reg(.pids, w.ids);
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, pids, w.w2, 2);
    for (keys, 0..) |kv, k| {
        try m.ld32(a, w.w0, w.ids, @as(i32, @intCast(k)) * 4);
        try m.cmpi32(a, w.w0, kv);
        slows.add(try m.jcc(a, .ne));
    }
    try le.emit_ev_begin(self, sc, vi, abs_pc, rel);
    for (slows.items[0..slows.len]) |jp| {
        try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
    }
}

/// Lowers `except_var_step` (`flags == 1`, `c == 0`) over uniform non-leaf children (e.g.
/// `fixed_record` in `Huang`) using inline domain lookup + zero-sync Tier-A `jit_op_ev_mat_at`.
pub fn try_emit_ev_step_nonleaf_at(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .except_var_step);
    assert(abs_pc < self.code.len);
    const sc = self.schema orelse return false;
    if (inst.flags != 1 or inst.c != 0 or self.cur_ev == invalid_u16) return false;
    const root = sc.var_roots[self.cur_ev];
    const nd = sc.nodes[root];
    if (nd.kind == .leaf or !nd.uniform or sc.nodes[nd.child_node].kind == .leaf) return false;
    const cnd = sc.nodes[nd.child_node];
    try self.flush_tos();
    const mark_pos = a.pos();
    const mark_cold = self.colds.items.len;
    const evr = try emit_ev_load_meta(self);
    var guards: MissList(2) = .{};
    guards.add(try m.jz_mem8(a, evr, ev_off(C, .packed_)));
    try m.ld16(a, w.w0, evr, ev_off(C, .var_));
    try m.cmpi32(a, w.w0, self.cur_ev);
    guards.add(try m.jcc(a, .ne));
    try m.ld32(a, w.w0, w.sp, -4);
    const dom_ok = try ld.emit_key_to_dom_idx(
        self,
        sc,
        root,
        w.w0,
        w.w2,
        .tier_b_except,
        abs_pc,
        rel,
    );
    if (!dom_ok) {
        a.buf.items.len = mark_pos;
        self.colds.items.len = mark_cold;
        return false;
    }
    try m.subi64(a, w.sp, 4);
    if (cnd.slot_count != 1) try m.muli32(a, w.w2, cnd.slot_count);
    try m.st16_imm(a, evr, ev_off(C, .ldepth), 0, w.w0);
    try m.st16_imm(a, evr, ev_off(C, .nodes), nd.child_node, w.w0);
    try m.st16(a, w.w2, evr, ev_off(C, .slots));
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    comptime assert(w.arg[2] == w.w2);
    const node_local: u32 = @as(u32, nd.child_node) | (@as(u32, inst.a) << 16);
    try m.mov64(a, w.arg[0], w.ctx);
    try m.movi32(a, w.arg[1], node_local);
    try m.call_abs(a, @intFromPtr(&rt.jit_op_ev_mat_at));
    try self.emit_reload_perm();
    try self.push_cold_at(.err_ret, try m.jnz32(a, w.ret), abs_pc, rel);
    for (guards.items[0..guards.len]) |jp| {
        try self.push_cold_at(.tier_b_except, jp, abs_pc, rel);
    }
    self.cur_ev_child = nd.child_node;
    self.cur_ev_nodes = .{ nd.child_node, invalid_u16, invalid_u16, invalid_u16 };
    return true;
}

fn is_all_leaf_record(sc: *const PackedSchema, tnode: u16) bool {
    assert(tnode < sc.nodes.len);
    assert(sc.active);
    const tnd = sc.nodes[tnode];
    if (tnd.kind != .fixed_record or tnd.len == 0 or tnd.len > 8) return false;
    for (0..tnd.len) |k| {
        const ch = sc.child_at(tnode, @intCast(k));
        if (sc.nodes[ch.child_node].kind != .leaf) return false;
    }
    return true;
}

fn emit_ev_write_rec_fast(
    self: anytype,
    sc: *const PackedSchema,
    tnode: u16,
    depth_off: i32,
    slows: *MissList(32),
) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    const tnd = sc.nodes[tnode];
    assert(tnd.kind == .fixed_record);
    assert(tnd.len >= 1);
    assert(tnd.len <= 8);
    const evr = try emit_ev_load_meta(self);
    slows.add(try m.jz_mem8(a, evr, ev_off(C, .packed_)));
    try m.ld16(a, w.w0, evr, ev_off(C, .ldepth));
    slows.add(try m.jnz32(a, w.w0));
    try m.ld16(a, w.w0, evr, ev_off(C, .nodes) + depth_off);
    try m.cmpi32(a, w.w0, tnode);
    slows.add(try m.jcc(a, .ne));
    try m.ld32(a, w.w0, w.sp, -4);
    try self.emit_resolve_entry();
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_record);
    slows.add(try m.jcc(a, .ne));
    slows.add(try m.jz_mem8(a, w.entry, jc.entry_off_deep));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    try m.cmpi32(a, w.w2, tnd.len);
    slows.add(try m.jcc(a, .ne));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.w3, w.ids, w.w2, 2);
    const fnames = sc.field_names[tnd.key_start..][0..tnd.len];
    for (fnames, 0..) |fnm, k| {
        try m.ld32(a, w.w0, w.w3, @as(i32, @intCast(k)) * 4);
        try m.cmpi32(a, w.w0, fnm);
        slows.add(try m.jcc(a, .ne));
    }
    try m.ld64(a, w.w4, w.ctx, jc.off_p2l_ptr);
    try m.ld32(a, w.w1, w.ctx, jc.off_p2l_len);
    for (0..tnd.len) |k| {
        try m.ld32(a, w.w0, w.w3, @as(i32, @intCast(tnd.len + k)) * 4);
        try m.cmp32(a, w.w0, w.w1);
        slows.add(try m.jcc(a, .hs));
        try m.ld32_idx(a, w.w2, w.w4, w.w0, 0);
        slows.add(try m.jnone32(a, w.w2));
    }
    try emit_ev_mat_if_needed(self);
    try m.ld64(a, w.w4, w.ctx, jc.off_p2l_ptr);
    try m.ld16(a, w.w2, evr, ev_off(C, .slots) + depth_off);
    try m.ld64(a, w.entry, w.ctx, jc.off_ev_dst);
    try m.lea_idx64(a, w.entry, w.entry, w.w2, 2);
    for (0..tnd.len) |k| {
        const ch = sc.child_at(tnode, @intCast(k));
        try m.ld32(a, w.w0, w.w3, @as(i32, @intCast(tnd.len + k)) * 4);
        try m.ld32_idx(a, w.w1, w.w4, w.w0, 0);
        try m.st32(a, w.w1, w.entry, @as(i32, ch.rel_slot) * 4);
    }
    try m.st32_imm(a, w.ctx, jc.off_ev_leaf, 0, w.w0);
    if (comptime C.mac.caps.dirty_flags) try m.st32_imm(a, w.ctx, jc.off_ev_dirty, 1, w.w0);
    try m.subi64(a, w.sp, 4);
}

/// Lowers `except_var_write` (`flags == 0`) targeting a known non-leaf packed node: inline fast
/// path for all-leaf `fixed_record`, falling back to zero-sync Tier-A `jit_op_ev_write_nonleaf`.
pub fn try_emit_ev_write_nonleaf(
    self: anytype,
    inst: Inst,
    abs_pc: u32,
    rel: u32,
) Err!bool {
    assert(inst.op == .except_var_write);
    assert(abs_pc < self.code.len);
    const sc = self.schema orelse return false;
    if (inst.flags != 0 or inst.a < 1 or inst.a > 4) return false;
    const tnode = self.cur_ev_nodes[inst.a - 1];
    if (tnode == invalid_u16 or sc.nodes[tnode].kind == .leaf) return false;
    try self.flush_tos();
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    var j_done: ?Miss = null;
    if (is_all_leaf_record(sc, tnode)) {
        var slows: MissList(32) = .{};
        try emit_ev_write_rec_fast(self, sc, tnode, @as(i32, inst.a - 1) * 2, &slows);
        j_done = try m.jmp(a);
        slows.bind_all(m, a);
    }
    try m.st64(a, w.sp, w.ctx, jc.off_sp);
    try m.mov64(a, w.arg[0], w.ctx);
    try m.movi32(a, w.arg[1], inst.a);
    try m.call_abs(a, @intFromPtr(&rt.jit_op_ev_write_nonleaf));
    try m.ld64(a, w.sp, w.ctx, jc.off_sp);
    try m.ld64(a, w.gleaf, w.ctx, jc.off_gleaf);
    try self.emit_reload_perm();
    try m.cmpi32(a, w.ret, 1);
    try self.push_cold_at(.err_ret, try m.jcc(a, .eq), abs_pc, rel);
    try self.push_cold_at(.tier_b_except, try m.jcc(a, .hi), abs_pc, rel);
    if (j_done) |jd| m.bind(a, jd);
    return true;
}
