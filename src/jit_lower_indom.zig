//! Cross-ISA inline lowering of `in_domain` (standalone and fused `load_cur_var + in_domain`).
//! Fast-paths tuples, records, small functions (both scratch small-int-domain functions and deep
//! functions including empty bags & distinct-arity deep perm records), and static packed-schema
//! domains. Non-function, lazy, or potentially incomparable keys fall back to `jit_op_in_domain`.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const jc = @import("jit_common.zig");
const lcl = @import("jit_lower_call.zig");
const lex = @import("jit_lower_except.zig");
const lt = @import("jit_lower_tos.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const Inst = general_ir.Inst;
const Err = error{OutOfMemory};

const IndomJumps = struct {
    slows: lex.MissList(24) = .{},
    hits: lex.MissList(8) = .{},
    misses: lex.MissList(8) = .{},
};

fn emit_indom_slow(
    self: anytype,
    want_in: bool,
    abs_pc: u32,
    tos_in: u8,
    tos_out: u8,
) Err!void {
    assert(tos_in <= 2);
    assert(tos_out <= 2);
    assert(abs_pc < self.code.len);
    try lt.emit_flush_tos_exact(self, tos_in);
    self.tos_depth = 0;
    try lcl.emit_tier_a_u32_stack(
        self,
        @intFromPtr(&rt.jit_op_in_domain),
        @intFromBool(want_in),
        abs_pc,
    );
    try lt.emit_reload_tos_exact(self, tos_out);
}

fn emit_fused_indom_slow(
    self: anytype,
    load_inst: Inst,
    want_in: bool,
    abs_pc: u32,
    tos_in: u8,
    tos_out: u8,
) Err!void {
    assert(tos_in <= 2);
    assert(tos_out <= 2);
    assert(abs_pc + 1 < self.code.len);
    try lt.emit_flush_tos_exact(self, tos_in);
    self.tos_depth = 0;
    try self.emit_tier_a_load_var_inline(load_inst, abs_pc);
    try lcl.emit_tier_a_u32_stack(
        self,
        @intFromPtr(&rt.jit_op_in_domain),
        @intFromBool(want_in),
        abs_pc + 1,
    );
    try lt.emit_reload_tos_exact(self, tos_out);
}

fn emit_fused_int_range_indom(
    self: anytype,
    load_inst: Inst,
    lo: i64,
    len: u32,
    want_in: bool,
    abs_pc: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(abs_pc + 1 < self.code.len);
    assert(len > 0);
    if (lo < -1024 or lo > 1024) return false;
    const tos_in = self.tos_depth;
    try self.tos_load_1(w.w0);
    try m.lea32(a, w.w2, w.w0, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w2, jc.small_int_count);
    const miss = try m.jcc(a, .hs);
    const base_bias: i32 = @as(i32, jc.small_int_zero) + @as(i32, @intCast(lo));
    try m.lea32(a, w.w2, w.w0, -base_bias);
    try m.cmpi32(a, w.w2, len);
    try m.setcc(a, if (want_in) .lo else .hs, w.w0);
    try self.tos_replace_1(w.w0);
    const tos_out = self.tos_depth;
    const done = try m.jmp(a);
    m.bind(a, miss);
    try emit_fused_indom_slow(self, load_inst, want_in, abs_pc, tos_in, tos_out);
    m.bind(a, done);
    self.tos_depth = tos_out;
    return true;
}

const PermKeyKind = enum { none, small_int, str_v, model_v };

fn classify_perm_keys(
    pool: *const value.ValuePool,
    keys: []const value.ValueId,
    model_grp: *u32,
) PermKeyKind {
    assert(keys.len > 0);
    assert(keys.len <= 8);
    var all_small = true;
    var all_str = true;
    var all_model = true;
    for (keys, 0..) |kv, k| {
        if (!value.ValuePool.is_small_int(kv)) all_small = false;
        if (value.ValuePool.is_scratch(kv)) {
            all_str = false;
            all_model = false;
            continue;
        }
        const ek = pool.get(kv);
        if (ek.tag != .str_v) all_str = false;
        if (ek.tag != .model_v) {
            all_model = false;
        } else if (k == 0) {
            model_grp.* = ek.b;
        } else if (ek.b != model_grp.*) {
            all_model = false;
        }
    }
    if (all_small) return .small_int;
    if (all_str) return .str_v;
    if (all_model) return .model_v;
    return .none;
}

fn emit_fused_perm_keys_indom(
    self: anytype,
    load_inst: Inst,
    keys: []const value.ValueId,
    want_in: bool,
    abs_pc: u32,
) Err!bool {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(keys.len > 0);
    assert(keys.len <= 8);
    var model_grp: u32 = 0;
    const kind = classify_perm_keys(self.pool, keys, &model_grp);
    if (kind == .none) return false;
    const tos_in = self.tos_depth;
    try self.tos_load_1(w.w0);
    var misses: lex.MissList(4) = .{};
    if (kind == .small_int) {
        try m.lea32(a, w.w2, w.w0, -@as(i32, jc.small_int_base));
        try m.cmpi32(a, w.w2, jc.small_int_count);
        misses.add(try m.jcc(a, .hs));
        try m.mov32(a, w.w1, w.w0);
    } else {
        misses.add(try m.jneg32(a, w.w0));
        try m.entry_addr(a, w.entry, w.w0);
        try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
        try m.cmpi32(a, w.w2, if (kind == .str_v) jc.tag_str_v else jc.tag_model_v);
        misses.add(try m.jcc(a, .ne));
        if (kind == .model_v) {
            try m.ld32(a, w.w2, w.entry, jc.entry_off_b);
            try m.cmpi32(a, w.w2, model_grp);
            misses.add(try m.jcc(a, .ne));
        }
        try m.ld32(a, w.w1, w.entry, jc.entry_off_a);
    }
    var hits: lex.MissList(8) = .{};
    for (keys) |kv| {
        const cmp_v: u32 = if (kind == .small_int) kv else self.pool.get(kv).a;
        try m.cmpi32(a, w.w1, cmp_v);
        hits.add(try m.jcc(a, .eq));
    }
    try m.movi32(a, w.w0, @intFromBool(!want_in));
    const j_res = try m.jmp(a);
    hits.bind_all(m, a);
    try m.movi32(a, w.w0, @intFromBool(want_in));
    m.bind(a, j_res);
    try self.tos_replace_1(w.w0);
    const tos_out = self.tos_depth;
    const done = try m.jmp(a);
    misses.bind_all(m, a);
    try emit_fused_indom_slow(self, load_inst, want_in, abs_pc, tos_in, tos_out);
    m.bind(a, done);
    self.tos_depth = tos_out;
    return true;
}

/// Fuses `load_cur_var vi; in_domain` against a static packed-schema domain without materializing
/// variable `vi`. Returns `true` if both instructions were lowered.
pub fn try_emit_fused_load_in_domain(self: anytype, abs_pc: u32, rel: u32) Err!bool {
    assert(abs_pc < self.code.len);
    assert(rel < self.unit_len);
    if (rel + 1 >= self.unit_len or self.is_target.items[rel + 1]) return false;
    const op0 = self.code[abs_pc];
    const op1 = self.code[abs_pc + 1];
    if (op0.op != .load_cur_var or op1.op != .in_domain) return false;
    const sc = self.schema orelse return false;
    if (op0.a >= sc.n_vars) return false;
    const nd = sc.nodes[sc.var_roots[op0.a]];
    const want_in = op1.flags == 0;
    if (nd.len == 0) return false;
    switch (nd.kind) {
        .fixed_tuple => return emit_fused_int_range_indom(self, op0, 1, nd.len, want_in, abs_pc),
        .fixed_fcn => switch (nd.dom_kind) {
            .int_range => {
                return emit_fused_int_range_indom(self, op0, nd.int_lo, nd.len, want_in, abs_pc);
            },
            .perm_keys => {
                if (nd.len > 8) return false;
                const keys = sc.dom_keys[nd.key_start..][0..nd.len];
                return emit_fused_perm_keys_indom(self, op0, keys, want_in, abs_pc);
            },
            else => return false,
        },
        else => return false,
    }
}

fn emit_record_indom_branch(self: anytype, j: *IndomJumps) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(j.slows.len + 3 <= 24);
    j.slows.add(try m.jneg32(a, w.w1));
    try m.entry_addr(a, w.w4, w.w1);
    try m.ld8(a, w.w3, w.w4, jc.entry_off_tag);
    try m.cmpi32(a, w.w3, jc.tag_str_v);
    j.slows.add(try m.jcc(a, .ne));
    try m.ld32(a, w.w4, w.w4, jc.entry_off_a);
    try m.ld32(a, w.w3, w.entry, jc.entry_off_n);
    j.misses.add(try m.jz32(a, w.w3));
    try m.cmpi32(a, w.w3, 8);
    j.slows.add(try m.jcc(a, .hi));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    j.hits.add(try lex.emit_scan_ids_eq(self, w.w4, w.w3, w.w2));
    j.misses.add(try m.jmp(a));
}

/// Handles `key \in DOMAIN f` for small-int keys against ANY `.fcn` (including scratch functions
/// whose `entry.deep == false`), avoiding `pool.domain()` allocation on `EWD998PCal`'s `pending`.
fn emit_fcn_small_int_branch(self: anytype, j: *IndomJumps) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(j.slows.len + 4 <= 24);
    try m.ld32(a, w.w4, w.entry, jc.entry_off_n);
    j.misses.add(try m.jz32(a, w.w4));
    try m.cmpi32(a, w.w4, 8);
    j.slows.add(try m.jcc(a, .hi));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    j.hits.add(try lex.emit_scan_ids_eq(self, w.w1, w.w4, w.w3));
    // Miss: verify every domain key is also a small int so comparability is guaranteed.
    try m.movi32(a, w.w3, 0);
    const lp_si = a.pos();
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
    try m.lea32(a, w.w2, w.w0, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w2, jc.small_int_count);
    j.slows.add(try m.jcc(a, .hs));
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w4);
    try m.jcc_to(a, .lo, lp_si);
    j.misses.add(try m.jmp(a));
}

/// Handles non-small-int keys against deep `.fcn` (empty bag & distinct-arity perm records).
fn emit_fcn_deep_branch(self: anytype, j: *IndomJumps) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(self.code.len > 0);
    assert(j.slows.len + 10 <= 24);
    j.slows.add(try m.jz_mem8(a, w.entry, jc.entry_off_deep));
    try m.ld32(a, w.w4, w.entry, jc.entry_off_n);
    const j_nonempty = try m.jnz32(a, w.w4);
    j.slows.add(try m.jneg32(a, w.w1));
    try m.entry_addr(a, w.w2, w.w1);
    j.slows.add(try m.jz_mem8(a, w.w2, jc.entry_off_deep));
    j.misses.add(try m.jmp(a));

    m.bind(a, j_nonempty);
    try m.cmpi32(a, w.w4, 8);
    j.slows.add(try m.jcc(a, .hi));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_a);
    try m.lea_idx64(a, w.ids, w.ids, w.w2, 2);
    j.hits.add(try lex.emit_scan_ids_eq(self, w.w1, w.w4, w.w3));
    // Deep permanent record key vs deep permanent records with different field count.
    j.slows.add(try m.jneg32(a, w.w1));
    try m.entry_addr(a, w.entry, w.w1);
    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_record);
    j.slows.add(try m.jcc(a, .ne));
    j.slows.add(try m.jz_mem8(a, w.entry, jc.entry_off_deep));
    try m.ld32(a, w.w2, w.entry, jc.entry_off_n);
    try m.movi32(a, w.w3, 0);
    const lp_rec = a.pos();
    try m.ld32_idx(a, w.w0, w.ids, w.w3, 0);
    j.slows.add(try m.jneg32(a, w.w0));
    try m.entry_addr(a, w.entry, w.w0);
    try m.ld8(a, w.w0, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w0, jc.tag_record);
    j.slows.add(try m.jcc(a, .ne));
    j.slows.add(try m.jz_mem8(a, w.entry, jc.entry_off_deep));
    try m.cmp_mem32(a, w.w2, w.entry, jc.entry_off_n);
    j.slows.add(try m.jcc(a, .eq));
    try m.addi32(a, w.w3, 1);
    try m.cmp32(a, w.w3, w.w4);
    try m.jcc_to(a, .lo, lp_rec);
    j.misses.add(try m.jmp(a));
}

/// Emits standalone `in_domain` (`[key, obj] -> bool`) with inline fast paths for tuple,
/// record, and small functions, falling back to `rt.jit_op_in_domain` on everything else.
pub fn emit_in_domain(self: anytype, inst: Inst, abs_pc: u32) Err!void {
    const C = @TypeOf(self.*);
    const m = C.mac;
    const w = C.R;
    const a = &self.a;
    assert(inst.op == .in_domain);
    assert(abs_pc < self.code.len);
    const want_in = inst.flags == 0;
    const tos_in = self.tos_depth;
    try self.tos_load_2(w.w1, w.w0);
    try self.emit_resolve_entry();
    var j: IndomJumps = .{};

    try m.ld8(a, w.w2, w.entry, jc.entry_off_tag);
    try m.cmpi32(a, w.w2, jc.tag_tuple);
    const j_not_tup = try m.jcc(a, .ne);
    try m.lea32(a, w.w3, w.w1, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w3, jc.small_int_count);
    j.slows.add(try m.jcc(a, .hs));
    try m.lea32(a, w.w3, w.w1, -@as(i32, jc.small_int_zero + 1));
    try m.cmp_mem32(a, w.w3, w.entry, jc.entry_off_n);
    j.hits.add(try m.jcc(a, .lo));
    j.misses.add(try m.jmp(a));

    m.bind(a, j_not_tup);
    try m.cmpi32(a, w.w2, jc.tag_record);
    const j_not_rec = try m.jcc(a, .ne);
    try emit_record_indom_branch(self, &j);

    m.bind(a, j_not_rec);
    try m.cmpi32(a, w.w2, jc.tag_fcn);
    j.slows.add(try m.jcc(a, .ne));
    try m.lea32(a, w.w2, w.w1, -@as(i32, jc.small_int_base));
    try m.cmpi32(a, w.w2, jc.small_int_count);
    const j_not_si = try m.jcc(a, .hs);
    try emit_fcn_small_int_branch(self, &j);
    m.bind(a, j_not_si);
    try emit_fcn_deep_branch(self, &j);

    j.hits.bind_all(m, a);
    try m.movi32(a, w.w0, @intFromBool(want_in));
    const j_commit = try m.jmp(a);
    j.misses.bind_all(m, a);
    try m.movi32(a, w.w0, @intFromBool(!want_in));
    m.bind(a, j_commit);
    try self.tos_replace_2_with_1(w.w0);
    const tos_out = self.tos_depth;
    const done = try m.jmp(a);
    j.slows.bind_all(m, a);
    try emit_indom_slow(self, want_in, abs_pc, tos_in, tos_out);
    m.bind(a, done);
    self.tos_depth = tos_out;
}
