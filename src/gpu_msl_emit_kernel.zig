//! Candidate-helper, kernel-entry, and expand-body emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const Allocator = std.mem.Allocator;

const src_act = @import("gpu_msl_src_act.zig");
const src_cuda = @import("gpu_msl_src_cuda.zig");
const src_helpers = @import("gpu_msl_src_helpers.zig");
const src_wide = @import("gpu_msl_src_wide.zig");
const Emitter = @import("gpu_msl_emitter.zig").Emitter;

// Out-of-line `emit_candidate` pays off strongly for high-site kernels (`MCBoulanger` 49,
// `MCLamportMutex` 27, `MCBakery` 23: -56% to -66% cold PSO compile, faster or flat warm
// `bfs_gpu_ms`), while keeping compact kernels (`Commit 10P`, `Grid4D`, `Philosophers N=7`
// <= 16 sites) inlined so hot-loop throughput never regresses.
const emit_cand_noinline_min_sites: usize = 20;

fn emit_candidate_site_count(self: *const Emitter) usize {
    const p = self.prog;
    assert(self.direct_plans.len == p.actions.len);
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
    var sites: usize = @intFromBool(p.bit_rules.len > 0);
    sites += p.delta_rules.len;
    for (p.actions, 0..) |act, idx| {
        if (act.pop_grid != null) {
            sites += 1;
        } else if (self.direct_plans[idx] != null) {
            for (p.ops[act.ops.start..][0..act.ops.len]) |op| {
                if (op == .emit_state or op == .emit_state_mult) sites += 1;
            }
        }
    }
    if (self.usage.needs_vm_act) sites += 2;
    return sites;
}

pub fn emit_candidate_helper(self: *Emitter) Allocator.Error!void {
    const fq = if (emit_candidate_site_count(self) >= emit_cand_noinline_min_sites)
        self.noinline_qual()
    else
        self.fn_qual();
    const tr = self.thr_ref();
    const vp = self.vis_param_type();
    assert(fq.len > 0);
    assert(vp.len > 0);
    if (self.target == .msl) {
        try self.fmt(
            "{s} void emit_candidate(\n" ++
                "    StateWord cur, StateWord nxt, u64 inv_mask, u32 mult,\n" ++
                "    constant BfsParams& params,\n" ++
                "    device StateWord* frontier_out,\n" ++
                "    device atomic_uint* out_count,\n" ++
                "    device atomic_uint* violation_flag,\n" ++
                "    device ViolationRecord* violation_out,\n" ++
                "    {s} visited_primary,\n" ++
                "    const device StateWord* visited_slots,\n" ++
                "    threadgroup StateWord* tg_stage,\n" ++
                "    threadgroup atomic_uint* tg_count,\n" ++
                "    {s}u32& local_gen, {s}u32& local_emitted\n" ++
                ") {{\n",
            .{ fq, vp, tr, tr },
        );
        try self.str(src_act.k_cand_body_prefix);
        try self.str(if (self.trace_parents)
            src_act.k_cand_stage_msl_trace
        else
            src_act.k_cand_stage_msl);
    } else {
        try self.fmt(
            "{s} void emit_candidate(\n" ++
                "    StateWord cur, StateWord nxt, u64 inv_mask, u32 mult,\n" ++
                "    BfsParams params,\n" ++
                "    StateWord* frontier_out,\n" ++
                "    u32* out_count,\n" ++
                "    u32* violation_flag,\n" ++
                "    ViolationRecord* violation_out,\n" ++
                "    {s} visited_primary,\n" ++
                "    StateWord* visited_slots,\n" ++
                "    StateWord* tg_stage,\n" ++
                "    u32* tg_count,\n" ++
                "    u32& local_gen, u32& local_emitted\n" ++
                ") {{\n",
            .{ fq, vp },
        );
        try self.str(src_act.k_cand_body_prefix);
        try self.str(if (self.trace_parents)
            src_cuda.k_cand_stage_cuda_trace
        else
            src_act.k_cand_stage_cuda);
    }
}

pub fn emit_kernel_entry(self: *Emitter) Allocator.Error!void {
    const vp = self.vis_param_type();
    assert(vp.len > 0);
    assert(@backingInt(self.target) <= 1);
    if (self.target == .msl) {
        try self.emit_kernel_entry_msl(vp);
    } else {
        try self.emit_kernel_entry_cuda(vp);
    }
}

pub fn emit_kernel_entry_msl(self: *Emitter, vp: []const u8) Allocator.Error!void {
    assert(self.target == .msl);
    assert(vp.len > 0);
    try self.fmt(
        "static inline void bfs_step_impl(\n" ++
            "    u32 frontier_in_len,\n" ++
            "    constant BfsParams& params,\n" ++
            "    const device StateWord* frontier_in,\n" ++
            "    device StateWord* frontier_out,\n" ++
            "    device atomic_uint* out_count,\n" ++
            "    device atomic_uint* generated_count,\n" ++
            "    device atomic_uint* violation_flag,\n" ++
            "    device ViolationRecord* violation_out,\n" ++
            "    {s} visited_primary,\n" ++
            "    const device StateWord* visited_slots,\n" ++
            "    threadgroup StateWord* tg_stage,\n" ++
            "    threadgroup atomic_uint& tg_count,\n" ++
            "    threadgroup atomic_uint& tg_gen,\n" ++
            "    threadgroup u32& tg_base,\n" ++
            "    uint gid, uint lid, uint tg_size\n" ++
            ") {{\n" ++
            "    if (lid == 0u) {{\n" ++
            "        atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);\n" ++
            "        atomic_store_explicit(&tg_gen, 0u, memory_order_relaxed);\n" ++
            "    }}\n" ++
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" ++
            "    u32 local_gen = 0u; u32 local_emitted = 0u;\n" ++
            "    if (gid < frontier_in_len &&\n" ++
            "        atomic_load_explicit(violation_flag,\n" ++
            "            memory_order_relaxed) == 0u) {{\n" ++
            "        StateWord cur = frontier_in[gid];\n",
        .{vp},
    );
    try self.emit_kernel_expand_body();
    try self.str(if (self.trace_parents) src_act.k_flush_msl_trace else src_act.k_flush_msl);
    const stage_decl = if (self.trace_parents)
        "    threadgroup StateWord tg_stage[2u * TTLA_TG_STAGE_CAP];\n"
    else
        "    threadgroup StateWord tg_stage[TTLA_TG_STAGE_CAP];\n";
    try self.fmt(
        "kernel void bfs_step(\n" ++
            "    constant BfsParams& params [[buffer(0)]],\n" ++
            "    const device StateWord* frontier_in [[buffer(1)]],\n" ++
            "    device StateWord* frontier_out [[buffer(2)]],\n" ++
            "    device atomic_uint* out_count [[buffer(3)]],\n" ++
            "    device atomic_uint* generated_count [[buffer(4)]],\n" ++
            "    device atomic_uint* violation_flag [[buffer(5)]],\n" ++
            "    device ViolationRecord* violation_out [[buffer(6)]],\n" ++
            "    {s} visited_primary [[buffer(7)]],\n" ++
            "    const device StateWord* visited_slots [[buffer(8)]],\n" ++
            "    uint gid [[thread_position_in_grid]],\n" ++
            "    uint lid [[thread_position_in_threadgroup]],\n" ++
            "    uint tg_size [[threads_per_threadgroup]]\n" ++
            ") {{\n" ++
            "{s}" ++
            "    threadgroup atomic_uint tg_count;\n" ++
            "    threadgroup atomic_uint tg_gen;\n" ++
            "    threadgroup u32 tg_base;\n" ++
            "    bfs_step_impl(params.frontier_in_len, params, frontier_in,\n" ++
            "        frontier_out, out_count, generated_count, violation_flag,\n" ++
            "        violation_out, visited_primary, visited_slots,\n" ++
            "        tg_stage, tg_count, tg_gen, tg_base, gid, lid, tg_size);\n" ++
            "}}\n\n",
        .{ vp, stage_decl },
    );
    try self.emit_msl_aux_kernels();
}

pub fn emit_kernel_entry_cuda(self: *Emitter, vp: []const u8) Allocator.Error!void {
    assert(self.target == .cuda);
    assert(vp.len > 0);
    try self.str(src_helpers.k_bfs_step_entry_cuda_head);
    try self.str(vp);
    try self.str(src_helpers.k_bfs_step_entry_cuda_mid);
    try self.str(if (self.trace_parents)
        "    __shared__ StateWord tg_stage[2u * TTLA_TG_STAGE_CAP];\n"
    else
        "    __shared__ StateWord tg_stage[TTLA_TG_STAGE_CAP];\n");
    try self.str(src_helpers.k_bfs_step_entry_cuda_tail);
    try self.emit_kernel_expand_body();
    try self.str(if (self.trace_parents) src_act.k_flush_cuda_trace else src_act.k_flush_cuda);
    try emit_cuda_aux_kernels(self, vp);
}

fn emit_cuda_rehash_exact(self: *Emitter, is_u32: bool) Allocator.Error!void {
    assert(self.target == .cuda);
    assert(is_u32 == (self.prog.word_kind == .w32));
    const pty = if (is_u32) "u32" else "unsigned long long";
    const emp = if (is_u32) "0xFFFFFFFFu" else "0xFFFFFFFFFFFFFFFFULL";
    try self.fmt(
        "extern \"C\" __global__ void rehash_table(\n" ++
            "    RehashParams params,\n" ++
            "    const {s}* __restrict__ old_primary,\n" ++
            "    const StateWord* __restrict__ old_slots,\n" ++
            "    {s}* __restrict__ new_primary,\n" ++
            "    StateWord* __restrict__ new_slots,\n" ++
            "    u32* __restrict__ counters\n" ++
            ") {{\n    (void)old_slots; (void)new_slots;\n",
        .{ pty, pty },
    );
    try self.str(src_cuda.k_cuda_rehash_prolog);
    try self.fmt(
        "    if (gid < params.old_cap) {{\n" ++
            "        {s} k = old_primary[gid];\n" ++
            "        if (k != {s}) {{\n" ++
            "            u32 slot = hash_word((StateWord)k) & params.new_mask;\n" ++
            "            u32 limit = (params.max_probe <= params.new_mask)\n" ++
            "                ? params.max_probe : (params.new_mask + 1u);\n" ++
            "            for (u32 p = 0u; p < limit; ++p) {{\n" ++
            "                if (atomicCAS(&new_primary[slot], ({s}){s}, k) == ({s}){s}) {{\n" ++
            "                    moved = 1u; break;\n" ++
            "                }}\n" ++
            "                slot = (slot + 1u) & params.new_mask;\n" ++
            "            }}\n" ++
            "            if (moved == 0u) failed = 1u;\n" ++
            "        }}\n    }}\n",
        .{ pty, emp, pty, emp, pty, emp },
    );
    try self.str(src_cuda.k_cuda_rehash_counters);
}

fn emit_cuda_aux_kernels(self: *Emitter, vp: []const u8) Allocator.Error!void {
    assert(self.target == .cuda);
    assert(vp.len > 0);
    try self.str(src_cuda.k_cuda_seed_head);
    try self.str(vp);
    try self.str(src_cuda.k_cuda_seed_tail);
    if (self.visited_mode == .dense_bitmap) return;
    try self.str(src_cuda.k_cuda_rehash_params);
    if (self.visited_mode == .quotient_u32) {
        try self.str(src_cuda.k_cuda_rehash_quotient);
        return;
    }
    switch (self.prog.hash_layout.strategy) {
        .exact_u32 => try emit_cuda_rehash_exact(self, true),
        .exact_u64 => try emit_cuda_rehash_exact(self, false),
        .fp64_verify_slot => try self.str(src_cuda.k_cuda_rehash_wide),
    }
}

/// MSL-only auxiliary kernels: indirect BFS batch, wide commit, and parallel rehash.
pub fn emit_msl_aux_kernels(self: *Emitter) Allocator.Error!void {
    assert(@backingInt(self.target) <= 1);
    assert(self.buf.items.len > 0);
    if (self.target != .msl) return;
    const exact = self.prog.hash_layout.strategy == .exact_u32;
    const is_quot = self.visited_mode == .quotient_u32;
    if (exact or is_quot or self.visited_mode == .dense_bitmap) {
        if (!self.trace_parents) try self.str(src_wide.k_msl_bfs_indirect);
    } else {
        if (self.trace_parents) try self.str("#define TTLA_TRACE_PARENTS 1\n");
        try self.str(src_wide.k_msl_wide_commit);
        if (!self.trace_parents) {
            try self.str(src_wide.k_msl_bfs_step_indirect);
            try self.str(src_wide.k_msl_wide_batch);
        }
    }
    if (self.visited_mode == .hash or is_quot) {
        try self.str(src_wide.k_msl_rehash_params);
        if (is_quot) {
            try self.str(src_wide.k_msl_rehash_quotient);
        } else {
            try self.str(if (exact) src_wide.k_msl_rehash_exact else src_wide.k_msl_rehash_wide);
        }
    }
}

pub fn emit_kernel_expand_body(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
    assert(self.buf.items.len <= self.buf.capacity);
    const tail_args =
        "params, frontier_out, out_count, violation_flag, violation_out,\n" ++
        "                    visited_primary, visited_slots, tg_stage, &tg_count,\n" ++
        "                    local_gen, local_emitted);";

    if (p.bit_rules.len > 0) {
        try self.fmt(
            "        for (u32 r = 0u; r < {d}u; ++r) {{\n" ++
                "            if (word_eql(word_and(cur, K_BIT_RULES[r].gmask),\n" ++
                "                    K_BIT_RULES[r].gval)) {{\n" ++
                "                StateWord nxt = word_or(\n" ++
                "                    word_and(cur, K_BIT_RULES[r].wkeep),\n" ++
                "                    K_BIT_RULES[r].wset);\n" ++
                "                emit_candidate(cur, nxt, K_BIT_RULES[r].inv_mask, 1u,\n" ++
                "                    " ++ tail_args ++ "\n" ++
                "            }}\n" ++
                "        }}\n",
            .{p.bit_rules.len},
        );
    }
    for (p.delta_rules, 0..) |dr, idx| {
        try self.fmt(
            "        {{ StateWord nxt = word_zero();\n" ++
                "          int drc = eval_delta_{d}(cur, nxt);\n" ++
                "          if (drc < 0) {{\n" ++
                "              record_violation(violation_flag, violation_out,\n" ++
                "                  TTLA_VIOL_BAIL, cur, cur, 0xFFFFFFFFu);\n" ++
                "          }} else if (drc > 0) {{\n" ++
                "              emit_candidate(cur, nxt, 0x{x:0>16}ULL, 1u,\n" ++
                "                    " ++ tail_args ++ "\n" ++
                "          }} }}\n",
            .{ idx, dr.rule.check_inv_mask },
        );
    }
    for (p.actions, 0..) |act, idx| {
        try self.emit_kernel_action_call(act, idx);
    }
    try self.str(
        "        if (params.check_deadlock != 0u && local_emitted == 0u) {\n" ++
            "            record_violation(violation_flag, violation_out,\n" ++
            "                TTLA_VIOL_DEADLOCK, cur, word_zero(), 0xFFFFFFFFu);\n" ++
            "        }\n    }\n",
    );
}

pub fn emit_kernel_action_call(
    self: *Emitter,
    act: gpu_ir.GpuAction,
    idx: usize,
) Allocator.Error!void {
    assert(idx < self.prog.actions.len);
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    const tail_args =
        "params, frontier_out, out_count, violation_flag, violation_out,\n" ++
        "                    visited_primary, visited_slots, tg_stage, &tg_count,\n" ++
        "                    local_gen, local_emitted);";
    if (act.pop_grid) |range| {
        try self.fmt(
            "        {{ StateWord nxt = word_zero();\n" ++
                "          for (u32 ci = {d}u; ci < {d}u; ++ci) {{\n" ++
                "              PopCellSpec c = K_POP_CELLS[ci];\n" ++
                "              u32 n = word_popcount(cur, c.nbr_mask);\n" ++
                "              u64 lut = test_bit(cur, c.self_bit)\n" ++
                "                  ? c.alive_lut : c.dead_lut;\n" ++
                "              if (((lut >> n) & 1ULL) != 0ULL)\n" ++
                "                  nxt = set_bit(nxt, c.out_bit);\n" ++
                "          }}\n" ++
                "          emit_candidate(cur, nxt, 0x{x:0>16}ULL, 1u,\n" ++
                "                    " ++ tail_args ++ " }}\n",
            .{ range.start, range.start + range.len, act.inv_mask },
        );
        return;
    }
    try self.str("        do {\n");
    if (act.has_guard_mask and
        (!gpu_ir.word_eql(self.prog.word_kind, act.guard_mask, gpu_ir.word_zero) or
            !gpu_ir.word_eql(self.prog.word_kind, act.guard_val, gpu_ir.word_zero)))
    {
        try self.str("            if (!word_eql(word_and(cur, ");
        try self.emit_word_lit(act.guard_mask);
        try self.str("), ");
        try self.emit_word_lit(act.guard_val);
        try self.str(")) break;\n");
    }
    try self.emit_compact_guards_opt(
        self.prog.compact_guards[act.compact_start..][0..act.compact_len],
        "cur",
        "            ",
        "break;",
    );
    if (self.direct_plans[idx] != null) {
        try self.fmt(
            "            exec_act_{d}(cur, 0x{x:0>16}ULL,\n" ++
                "                " ++ tail_args ++ "\n        }} while (0);\n",
            .{ idx, act.inv_mask },
        );
    } else {
        try self.fmt(
            "            vm_exec_action({d}u, {d}u, {d}u, cur, 0x{x:0>16}ULL,\n" ++
                "                " ++ tail_args ++ "\n        }} while (0);\n",
            .{ act.ops.start, act.ops.len, act.entry, act.inv_mask },
        );
    }
}
