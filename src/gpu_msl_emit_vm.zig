//! Fast-predicate, bytecode-VM, invariant, and implied-action emission for the
//! MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const Allocator = std.mem.Allocator;
const GpuFastPred = gpu_ir.GpuFastPred;
const GpuPredTest = gpu_ir.GpuPredTest;

const src_act = @import("gpu_msl_src_act.zig");
const src_core = @import("gpu_msl_src_core.zig");
const src_helpers = @import("gpu_msl_src_helpers.zig");
const types = @import("gpu_msl_types.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const cmp_str = types.cmp_str;

pub fn emit_pred_test_expr(self: *Emitter, pt: GpuPredTest, svar: []const u8) Allocator.Error!void {
    assert(svar.len > 0);
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    switch (pt) {
        .mask => |m| {
            if (m.negate) try self.str("(!");
            try self.fmt("word_eql(word_and({s}, ", .{svar});
            try self.emit_word_lit(m.mask);
            try self.str("), ");
            try self.emit_word_lit(m.value);
            try self.str(if (m.negate) "))" else ")");
        },
        .limit => |lim| {
            const op = if (lim.lower) "<" else ">=";
            try self.fmt("(get_field({s}, {d}u, {d}u) {s} {d}ULL)", .{
                svar, lim.field.offset, lim.field.width, op, lim.cutoff,
            });
        },
        .relation => |rel| {
            const op = cmp_str(rel.cmp);
            if (rel.lhs.int_base) |ba| {
                try self.fmt(
                    "(((i64)get_field({s}, {d}u, {d}u) + ({d}LL)) {s} " ++
                        "((i64)get_field({s}, {d}u, {d}u) + ({d}LL)))",
                    .{
                        svar, rel.lhs.offset, rel.lhs.width, ba,                 op,
                        svar, rel.rhs.offset, rel.rhs.width, rel.rhs.int_base.?,
                    },
                );
            } else {
                try self.fmt(
                    "(get_field({s}, {d}u, {d}u) {s} get_field({s}, {d}u, {d}u))",
                    .{
                        svar, rel.lhs.offset, rel.lhs.width, op,
                        svar, rel.rhs.offset, rel.rhs.width,
                    },
                );
            }
        },
        .membership => |mem| {
            const cmp = if (mem.negate) "==" else "!=";
            try self.fmt(
                "(((0x{x:0>16}ULL >> (u32)get_field({s}, {d}u, {d}u)) & 1ULL) {s} 0ULL)",
                .{ mem.codes, svar, mem.field.offset, mem.field.width, cmp },
            );
        },
    }
}

pub fn emit_fast_pred_fn(
    self: *Emitter,
    fn_name: []const u8,
    fp: GpuFastPred,
) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(fn_name.len > 0);
    assert(fq.len > 0);
    try self.fmt("{s} bool {s}(StateWord s) {{\n", .{ fq, fn_name });
    switch (fp) {
        .constant => |c| try self.fmt(
            "    (void)s; return {s};\n",
            .{if (c) "true" else "false"},
        ),
        .test_ => |t| {
            try self.str("    return ");
            try self.emit_pred_test_expr(t, "s");
            try self.str(";\n");
        },
        .program => |r| {
            try self.str("    u64 st = 0ULL;\n");
            for (self.prog.pred_ops[r.start..][0..r.len]) |op| {
                switch (op) {
                    .test_ => |t| {
                        try self.str("    st = (st << 1u) | (u64)(");
                        try self.emit_pred_test_expr(t, "s");
                        try self.str(");\n");
                    },
                    .constant => |c| try self.fmt(
                        "    st = (st << 1u) | {d}ULL;\n",
                        .{@intFromBool(c)},
                    ),
                    .not => try self.str("    st ^= 1ULL;\n"),
                    .and_ => try self.str("    st = (st >> 1u) & (st | ~1ULL);\n"),
                    .or_ => try self.str("    st = (st >> 1u) | (st & 1ULL);\n"),
                    .implies => try self.str("    st = ((st >> 1u) ^ 1ULL) | (st & 1ULL);\n"),
                }
            }
            try self.str("    return st != 0ULL;\n");
        },
        .reject_patterns => |r| try self.emit_reject_patterns_body(r),
        .reject_table => |tbl| try self.fmt(
            "    u64 raw = get_field(s, {d}u, {d}u);\n" ++
                "    u64 bit = 1ULL << (u32)(raw & 63ULL);\n" ++
                "    return (K_REJECT_BITS[{d}u + (u32)(raw >> 6u)] & bit) == 0ULL;\n",
            .{ tbl.offset, tbl.width, tbl.rejects.start },
        ),
    }
    try self.str("}\n\n");
}

pub fn emit_vm_helpers(self: *Emitter) Allocator.Error!void {
    if (!self.usage.needs_vm_helpers) return;
    assert(self.usage.needs_vm_helpers);
    assert(self.buf.items.len > 0);
    try self.emit_tpl_table(&src_helpers.k_vm_core_helpers, 0);
    try self.emit_tpl_table(&src_helpers.k_vm_int_helpers, 0);
    try self.emit_tpl_table(&src_helpers.k_vm_write_helpers, 0);
    if (self.usage.needs_k_seqs) {
        assert(self.prog.sequences.len > 0);
        try self.emit_tpl_table(&src_helpers.k_vm_seq_read_helper, 0);
        try self.emit_seq_write_helper();
    }
    if (self.usage.needs_vm_eval) try self.emit_vm_eval_fn();
}

pub fn emit_seq_write_helper(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    const tr = self.thr_ref();
    assert(fq.len > 0);
    assert(self.prog.sequences.len > 0);
    try self.fmt(
        "{s} bool vm_seq_write(\n" ++
            "    u8 mode, u8 flags, u32 src_id, u32 dst_id, u64 app_val, StateWord cur,\n" ++
            "    {s}StateWord& st, {s}StateWord& asgn, {s}u64& logical\n) {{\n" ++
            "    SeqSpec src = K_SEQUENCES[src_id]; SeqSpec dst = K_SEQUENCES[dst_id];\n" ++
            "    bool from_nxt = (flags & 1u) != 0u; bool patch = (flags & 2u) != 0u;\n" ++
            "    StateWord sw = from_nxt ? st : cur; StateWord sa = asgn;\n" ++
            "    if (from_nxt && src.len_w > 0u &&\n" ++
            "        get_field(sa, src.len_off, src.len_w) != mask64(src.len_w))\n" ++
            "        return false;\n" ++
            "    u64 l64 = get_field(sw, src.len_off, src.len_w);\n" ++
            "    if (l64 > (u64)src.len_max) return false;\n" ++
            "    u32 l = (u32)l64; u32 nl = l; u64 app_enc = 0ULL;\n" ++
            "    if (mode == 0u) {{ if (l == 0u) return false; nl = l - 1u; }}\n" ++
            "    else if (mode == 1u) {{\n" ++
            "        if (!vm_encode_field(app_val, dst.elem_w, dst.max_code,\n" ++
            "                dst.has_base != 0u, dst.int_base, app_enc)) return false;\n" ++
            "        if (l >= (u32)dst.len_max) return false;\n" ++
            "        nl = l + 1u;\n" ++
            "    }}\n" ++
            "    if (nl > (u32)dst.len_max) return false;\n" ++
            "    u32 kept = (mode == 0u) ? nl : l;\n" ++
            "    u32 tot_w = (u32)dst.len_w + (u32)dst.cap * (u32)dst.elem_w;\n" ++
            "    bool dense_ok = (src.stride == src.elem_w) && (dst.stride == dst.elem_w)\n" ++
            "        && (src.elem_w == dst.elem_w) && (src.has_base == dst.has_base) &&\n" ++
            "        (src.int_base == dst.int_base) && (src.max_code <= dst.max_code) &&\n" ++
            "        (K_TRUSTED_DOMAINS || src.max_code == mask64(src.elem_w)) &&\n" ++
            "        (tot_w <= 64u) &&\n" ++
            "        ((u32)dst.first_off == (u32)dst.len_off + (u32)dst.len_w);\n" ++
            "    if (dense_ok) {{\n" ++
            "        u32 kbits = kept * (u32)src.elem_w;\n" ++
            "        u32 s0 = (u32)src.first_off + ((mode == 0u) ? (u32)src.elem_w : 0u);\n" ++
            "        if (from_nxt && kbits > 0u &&\n" ++
            "            get_field(sa, s0, kbits) != mask64(kbits)) return false;\n" ++
            "        u64 pl = (kbits > 0u) ? get_field(sw, s0, kbits) : 0ULL;\n" ++
            "        if (mode == 1u && dst.elem_w > 0u) pl |= (app_enc << kbits);\n" ++
            "        u64 pk = (u64)nl | ((dst.len_w < 64u) ? (pl << dst.len_w) : 0ULL);\n" ++
            "        if (!vm_write_range(st, asgn, dst.len_off, tot_w, pk, patch))\n" ++
            "            return false;\n" ++
            "        logical |= dst.assign_mask; return true;\n" ++
            "    }}\n" ++
            "    if (!vm_write_range(st, asgn, dst.len_off, dst.len_w, (u64)nl, patch))\n" ++
            "        return false;\n" ++
            "    for (u32 i = 0u; i < (u32)dst.cap; ++i) {{\n" ++
            "        u32 doff = (u32)dst.first_off + i * (u32)dst.stride; u64 ev = 0ULL;\n" ++
            "        if (i < kept) {{\n" ++
            "            u32 si = (mode == 0u) ? (i + 1u) : i;\n" ++
            "            u32 soff = (u32)src.first_off + si * (u32)src.stride;\n" ++
            "            if (from_nxt && src.elem_w > 0u &&\n" ++
            "                get_field(sa, soff, src.elem_w) != mask64(src.elem_w))\n" ++
            "                return false;\n" ++
            "            u64 raw = get_field(sw, soff, src.elem_w); u64 dec = 0ULL;\n" ++
            "            if (!vm_decode_field(raw, src.max_code, src.has_base != 0u,\n" ++
            "                    src.int_base, dec)) return false;\n" ++
            "            if (!vm_encode_field(dec, dst.elem_w, dst.max_code,\n" ++
            "                    dst.has_base != 0u, dst.int_base, ev)) return false;\n" ++
            "        }} else if (mode == 1u && i == l) {{ ev = app_enc; }}\n" ++
            "        if (!vm_write_range(st, asgn, doff, dst.elem_w, ev, patch))\n" ++
            "            return false;\n" ++
            "    }}\n" ++
            "    logical |= dst.assign_mask; return true;\n" ++
            "}}\n\n",
        .{ fq, tr, tr, tr },
    );
}

/// Emits the opcode cases shared by `vm_eval_value` and `vm_exec_action`, with `VM_FAIL()`
/// bound to the interpreter's own bail statement and `VM_SEQ_CTX` to its `vm_seq_read`
/// state arguments.
pub fn emit_vm_shared_cases(
    self: *Emitter,
    comptime fail: []const u8,
    comptime seq_ctx: []const u8,
) Allocator.Error!void {
    assert(fail.len > 0);
    assert(seq_ctx.len > 0);
    assert(self.buf.items.len > 0);
    try self.str("#define VM_FAIL() " ++ fail ++ "\n#define VM_SEQ_CTX " ++ seq_ctx ++ "\n");
    try self.str(src_core.k_vm_cases_common);
    if (self.usage.needs_k_values) try self.str(src_act.k_vm_cases_values);
    if (self.usage.needs_k_seqs) try self.str(src_core.k_vm_cases_seqs);
    try self.str("#undef VM_FAIL\n#undef VM_SEQ_CTX\n");
}

pub fn emit_vm_eval_fn(self: *Emitter) Allocator.Error!void {
    const fq = self.noinline_qual();
    const tr = self.thr_ref();
    assert(fq.len > 0);
    assert(self.prog.ops.len > 0);
    try self.fmt(
        "struct VmLoopFrame {{\n" ++
            "    u8 mode; u8 slot; u8 kind; u8 prev_had;\n" ++
            "    u32 body; u32 end_pc; u32 stack_len; u32 stack_floor;\n" ++
            "    i32 int_last; u32 idx_pos; u32 idx_end; u32 _p0;\n" ++
            "    i64 int_next; u64 set_bits; u64 prev_local;\n" ++
            "}};\n\n" ++
            "{s} bool vm_eval_value(\n" ++
            "    u32 op_start, u32 op_len, StateWord cur, StateWord nxt,\n" ++
            "    bool has_nxt, {s}u64& out_val\n" ++
            ") {{\n",
        .{ fq, tr },
    );
    try self.str(src_core.k_vm_eval_body_a);
    try self.emit_vm_shared_cases("return false", "cur, nxt, word_zero(), has_nxt, false");
    if (self.usage.needs_k_values) try self.str(src_core.k_vm_eval_vals);
    if (self.usage.needs_k_fcns) {
        try self.str(
            if (self.usage.needs_k_values)
                src_core.k_vm_eval_fcns_keys
            else
                src_core.k_vm_eval_fcns_nokeys,
        );
    }
    try self.str(src_core.k_vm_eval_loops_head);
    if (self.usage.needs_k_values) try self.str(src_core.k_vm_eval_loops_idx_step);
    try self.str(src_core.k_vm_eval_loops_tail);
}

/// `vm_exec_action` is the general bytecode interpreter invoked once per VM action; forcing
/// it out of line keeps one copy instead of one inlined copy per action call site, which
/// otherwise exhausts the Metal backend compiler's memory on specs with many VM actions.
pub fn noinline_qual(self: *const Emitter) []const u8 {
    assert(@backingInt(self.target) <= 1);
    const q = if (self.target == .msl)
        "__attribute__((noinline)) static"
    else
        "__device__ __noinline__";
    assert(q.len > 0);
    return q;
}

pub fn emit_vm_action_sig(self: *Emitter, has_loops: bool) Allocator.Error!void {
    const fq = self.noinline_qual();
    const tr = self.thr_ref();
    const vp = self.vis_param_type();
    assert(fq.len > 0);
    assert(vp.len > 0);
    if (has_loops) {
        try self.str(
            "struct VmActLoopFrame {\n" ++
                "    u8 mode; u8 slot; u8 kind; u8 prev_had;\n" ++
                "    u8 saved_has_at; u8 _p0; u16 _p1;\n" ++
                "    u32 body; u32 end_pc; u32 stack_len; u32 stack_floor;\n" ++
                "    i32 int_last; u32 idx_pos; u32 idx_end; u32 _p2;\n" ++
                "    i64 int_next; u64 set_bits; u64 prev_local; u64 saved_at;\n" ++
                "    u64 saved_logical; StateWord saved_st; StateWord saved_asgn;\n" ++
                "};\n\n",
        );
    }
    if (self.target == .msl) {
        try self.fmt(
            "{s} void vm_exec_action(\n" ++
                "    u32 op_start, u32 op_len, u32 entry, StateWord cur, u64 inv_mask,\n" ++
                "    constant BfsParams& params, device StateWord* frontier_out,\n" ++
                "    device atomic_uint* out_count, device atomic_uint* violation_flag,\n" ++
                "    device ViolationRecord* violation_out, {s} visited_primary,\n" ++
                "    const device StateWord* visited_slots,\n" ++
                "    threadgroup StateWord* tg_stage,\n" ++
                "    threadgroup atomic_uint* tg_count, {s}u32& local_gen,\n" ++
                "    {s}u32& local_emitted\n) {{\n",
            .{ fq, vp, tr, tr },
        );
    } else {
        try self.fmt(
            "{s} void vm_exec_action(\n" ++
                "    u32 op_start, u32 op_len, u32 entry, StateWord cur, u64 inv_mask,\n" ++
                "    BfsParams params, StateWord* frontier_out, u32* out_count,\n" ++
                "    u32* violation_flag, ViolationRecord* violation_out,\n" ++
                "    {s} visited_primary, StateWord* visited_slots,\n" ++
                "    StateWord* tg_stage, u32* tg_count,\n" ++
                "    u32& local_gen, u32& local_emitted\n) {{\n",
            .{ fq, vp },
        );
    }
}

pub fn emit_vm_action_fn(self: *Emitter) Allocator.Error!void {
    assert(self.direct_plans.len == self.prog.actions.len);
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    for (self.prog.actions, 0..) |act, idx| {
        if (self.direct_plans[idx]) |*plan| {
            try self.emit_direct_action_fn(act, idx, plan);
        }
    }
    if (!self.usage.needs_vm_act) return;
    const has_loops = self.usage.vm_act_has_loops;
    try self.emit_vm_action_sig(has_loops);
    if (has_loops) try self.str(src_act.k_vm_act_loops_decl);
    try self.str(src_act.k_vm_act_body_a);
    try self.emit_vm_shared_cases("TTLA_VM_BAIL()", "cur, st, asgn, true, true");
    if (self.usage.needs_k_seqs) try self.str(src_act.k_vm_act_seqs);
    if (self.usage.needs_k_fcns) {
        try self.str(
            if (self.usage.needs_k_values)
                src_act.k_vm_act_fcns_keys
            else
                src_act.k_vm_act_fcns_nokeys,
        );
    }
    if (self.prog.pop_grid_cells.len > 0) try self.str(src_act.k_vm_act_popgrid);
    if (has_loops) {
        if (self.usage.needs_k_values) try self.str(src_act.k_vm_act_loops_idx);
        try self.str(src_act.k_vm_act_loops_core);
        if (self.usage.needs_k_values) try self.str(src_core.k_vm_eval_loops_idx_step);
        try self.str(src_act.k_vm_act_loops_end);
    } else {
        try self.str(src_act.k_vm_act_end_noloop);
    }
}

fn has_any_direct_value(self: *const Emitter) bool {
    assert(self.inv_plans.len == self.prog.invariants.len);
    assert(self.implied_plans.len == self.prog.implied_actions.len);
    if (self.constraint_plan != null) return true;
    for (self.inv_plans) |p| if (p != null) return true;
    for (self.implied_plans) |p| if (p != null) return true;
    return false;
}

fn emit_direct_value_fns(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    assert(self.inv_plans.len == p.invariants.len);
    assert(self.implied_plans.len == p.implied_actions.len);
    if (!has_any_direct_value(self)) return;
    try self.str("#undef TTLA_VM_BAIL\n#define TTLA_VM_BAIL() return -1\n\n");
    if (self.constraint_plan) |*cp| {
        try self.emit_direct_value_fn("check_constraint_direct", p.constraints.?, cp);
    }
    for (p.invariants, 0..) |inv, idx| {
        if (self.inv_plans[idx]) |*ip| {
            var nbuf: [48]u8 = undefined;
            const name = std.fmt.bufPrint(&nbuf, "inv_direct_{d}", .{idx}) catch unreachable;
            try self.emit_direct_value_fn(name, inv.ops, ip);
        }
    }
    for (p.implied_actions, 0..) |r, idx| {
        if (self.implied_plans[idx]) |*ip| {
            var nbuf: [48]u8 = undefined;
            const name = std.fmt.bufPrint(
                &nbuf,
                "implied_act_direct_{d}",
                .{idx},
            ) catch unreachable;
            try self.emit_direct_value_fn(name, r, ip);
        }
    }
    try self.str(
        "#undef TTLA_VM_BAIL\n" ++
            "#define TTLA_VM_BAIL() do { \\\n" ++
            "    record_violation(violation_flag, violation_out, TTLA_VIOL_BAIL, " ++
            "cur, cur, 0xFFFFFFFFu); \\\n" ++
            "    return; \\\n" ++
            "} while (0)\n\n",
    );
}

pub fn emit_invariants_and_constraints(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    const fq = self.fn_qual();
    assert(fq.len > 0);
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));

    try emit_direct_value_fns(self);
    if (p.constraints_fast) |cf| try self.emit_fast_pred_fn("check_constraint_fast", cf);
    try self.fmt("{s} int check_constraints(StateWord s) {{\n", .{fq});
    if (p.constraints_fast != null) {
        try self.str("    return check_constraint_fast(s) ? 1 : 0;\n");
    } else if (self.constraint_plan != null) {
        try self.str("    return check_constraint_direct(s);\n");
    } else if (p.constraints) |cr| {
        try self.fmt(
            "    u64 r = 0ULL;\n" ++
                "    if (!vm_eval_value({d}u, {d}u, s, word_zero(), false, r) || r > 1ULL)\n" ++
                "        return -1;\n" ++
                "    return (r != 0ULL) ? 1 : 0;\n",
            .{ cr.start, cr.len },
        );
    } else {
        try self.str("    (void)s; return 1;\n");
    }
    try self.str("}\n\n");

    for (p.invariants, 0..) |inv, idx| {
        if (inv.fast) |fp| {
            var nbuf: [48]u8 = undefined;
            const name = std.fmt.bufPrint(&nbuf, "inv_fast_{d}", .{idx}) catch unreachable;
            try self.emit_fast_pred_fn(name, fp);
        }
    }
    try self.fmt("{s} int eval_invariant(StateWord s, u32 idx) {{\n", .{fq});
    if (p.invariants.len == 0) {
        try self.str("    (void)s; (void)idx; return 1;\n}\n\n");
    } else {
        try self.str("    switch (idx) {\n");
        for (p.invariants, 0..) |inv, idx| {
            if (inv.fast != null) {
                try self.fmt(
                    "        case {d}u: return inv_fast_{d}(s) ? 1 : 0;\n",
                    .{ idx, idx },
                );
            } else if (self.inv_plans[idx] != null) {
                try self.fmt(
                    "        case {d}u: return inv_direct_{d}(s);\n",
                    .{ idx, idx },
                );
            } else {
                try self.fmt(
                    "        case {d}u: {{\n" ++
                        "            u64 r = 0ULL;\n" ++
                        "            if (!vm_eval_value({d}u, {d}u, s, word_zero(),\n" ++
                        "                    false, r) || r > 1ULL) return -1;\n" ++
                        "            return (r != 0ULL) ? 1 : 0;\n" ++
                        "        }}\n",
                    .{ idx, inv.ops.start, inv.ops.len },
                );
            }
        }
        try self.str("        default: return 1;\n    }\n}\n\n");
    }
    try self.emit_check_all_invariants();
    try self.emit_implied_actions_and_key();
}

pub fn emit_check_all_invariants(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    const fq = self.fn_qual();
    const tr = self.thr_ref();
    assert(fq.len > 0);
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
    if (p.invariants.len == 0) {
        try self.fmt(
            "{s} int check_all_invariants(\n" ++
                "    StateWord s, u64 inv_mask, {s}u32& failed_idx\n) {{\n" ++
                "    (void)s; (void)inv_mask; (void)failed_idx; return 1;\n}}\n\n",
            .{ fq, tr },
        );
        return;
    }
    try self.fmt(
        "{s} int check_all_invariants(\n" ++
            "    StateWord s, u64 inv_mask, {s}u32& failed_idx\n) {{\n" ++
            "    if (inv_mask == 0ULL) return 1;\n" ++
            "    for (u32 i = 0u; i < K_NUM_INVARIANTS; ++i) {{\n" ++
            "        if (inv_mask != ~0ULL && i < 64u &&\n" ++
            "            ((inv_mask >> i) & 1ULL) == 0ULL)\n" ++
            "            continue;\n" ++
            "        int rc = eval_invariant(s, i);\n" ++
            "        if (rc < 0) return -1;\n" ++
            "        if (rc == 0) {{ failed_idx = i; return 0; }}\n" ++
            "    }}\n    return 1;\n}}\n\n",
        .{ fq, tr },
    );
}

pub fn emit_implied_actions_and_key(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    const fq = self.fn_qual();
    assert(fq.len > 0);
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
    try self.fmt("{s} int check_implied_actions(StateWord cur, StateWord nxt) {{\n", .{fq});
    if (p.implied_actions.len == 0) {
        try self.str("    (void)cur; (void)nxt; return 1;\n}\n\n");
    } else {
        for (p.implied_actions, 0..) |r, idx| {
            if (self.implied_plans[idx] != null) {
                try self.fmt(
                    "    {{ int rc = implied_act_direct_{d}(cur, nxt);\n" ++
                        "      if (rc < 0) return -1; if (rc == 0) return 0; }}\n",
                    .{idx},
                );
            } else {
                try self.fmt(
                    "    {{ u64 ok = 0ULL;\n" ++
                        "      if (!vm_eval_value({d}u, {d}u, cur, nxt, true, ok) ||\n" ++
                        "          ok > 1ULL) return -1;\n" ++
                        "      if (ok == 0ULL) return 0; }}\n",
                    .{ r.start, r.len },
                );
            }
        }
        try self.str("    return 1;\n}\n\n");
    }
    try self.fmt("{s} StateWord canonicalize_key(StateWord s) {{\n", .{fq});
    if (p.view) |vw| {
        switch (vw) {
            .mask => |m| {
                try self.str("    return word_and(s, ");
                try self.emit_word_lit(m);
                try self.str(");\n");
            },
            .parts => try self.str("    return s;\n"),
        }
    } else {
        try self.str("    return s;\n");
    }
    try self.str("}\n\n");
}
