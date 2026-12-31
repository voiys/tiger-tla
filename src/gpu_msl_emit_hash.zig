//! Visited-table, violation-recorder, and slot-helper emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const Allocator = std.mem.Allocator;

const src_core = @import("gpu_msl_src_core.zig");
const src_helpers = @import("gpu_msl_src_helpers.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const k_structs_common = src_core.k_structs_common;
const probe_loop_head = src_helpers.probe_loop_head;

pub fn emit_structs_and_hash_table(self: *Emitter) Allocator.Error!void {
    const strat = self.prog.hash_layout.strategy;
    assert(@backingInt(strat) <= @backingInt(gpu_ir.HashStrategy.fp64_verify_slot));
    assert(self.buf.items.len > 0);
    try self.str(k_structs_common);
    try self.emit_violation_recorder();
    if (self.visited_mode == .dense_bitmap) {
        try self.emit_hash_dense();
        return;
    }
    if (self.visited_mode == .quotient_u32) {
        try self.emit_hash_quotient();
        return;
    }
    if (self.target == .msl) {
        if (strat == .exact_u32) {
            try self.emit_hash_exact(true);
        } else {
            try self.emit_hash_wide_msl();
        }
        return;
    }
    switch (strat) {
        .exact_u32 => try self.emit_hash_exact(true),
        .exact_u64 => try self.emit_hash_exact(false),
        .fp64_verify_slot => try self.emit_hash_wide(),
    }
}

pub fn emit_violation_recorder(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(fq.len > 0);
    assert(@backingInt(self.target) <= 1);
    if (self.target == .msl) {
        try self.fmt(
            "{s} void record_violation(\n" ++
                "    device atomic_uint* violation_flag,\n" ++
                "    device ViolationRecord* violation_out,\n" ++
                "    u32 kind, StateWord st, StateWord par, u32 inv_idx\n" ++
                ") {{\n" ++
                "    u32 exp = 0u;\n" ++
                "    u32 tries = 0u;\n" ++
                "    while (exp == 0u && tries < 65536u) {{\n" ++
                "        if (atomic_compare_exchange_weak_explicit(\n" ++
                "                violation_flag, &exp, kind,\n" ++
                "                memory_order_relaxed, memory_order_relaxed)) {{\n" ++
                "            violation_out->state = st; violation_out->parent = par;\n" ++
                "            violation_out->inv_idx = inv_idx;\n" ++
                "            return;\n" ++
                "        }}\n" ++
                "        ++tries;\n" ++
                "    }}\n" ++
                "}}\n\n",
            .{fq},
        );
    } else {
        try self.fmt(
            "{s} void record_violation(\n" ++
                "    u32* violation_flag, ViolationRecord* violation_out,\n" ++
                "    u32 kind, StateWord st, StateWord par, u32 inv_idx\n" ++
                ") {{\n" ++
                "    if (atomicCAS(violation_flag, 0u, kind) == 0u) {{\n" ++
                "        violation_out->state = st; violation_out->parent = par;\n" ++
                "        violation_out->inv_idx = inv_idx;\n" ++
                "    }}\n" ++
                "}}\n\n",
            .{fq},
        );
    }
}

pub fn emit_hash_exact(self: *Emitter, is_u32: bool) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(fq.len > 0);
    assert(is_u32 == (self.prog.word_kind == .w32));
    const empty_v = if (is_u32) "0xFFFFFFFFu" else "0xFFFFFFFFFFFFFFFFULL";
    if (self.target == .msl) {
        assert(is_u32);
        try self.fmt(
            "{s} int visited_insert(\n" ++
                "    device atomic_uint* vis, const device StateWord* slots,\n" ++
                "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                ") {{\n" ++
                "    (void)slots;\n" ++
                "    u32 slot = hash_word(key) & table_mask;\n" ++
                "    u32 limit = (max_probe <= table_mask)\n" ++
                "        ? max_probe : (table_mask + 1u);\n" ++
                "    for (u32 p = 0u; p < limit; ++p) {{\n" ++
                "        u32 cur = atomic_load_explicit(&vis[slot], memory_order_relaxed);\n" ++
                "        if (cur == (u32)key) return 0;\n" ++
                "        if (cur == 0xFFFFFFFFu) {{\n" ++
                "            u32 exp = 0xFFFFFFFFu;\n" ++
                "            u32 tries = 0u;\n" ++
                "            while (exp == 0xFFFFFFFFu && tries < 65536u) {{\n" ++
                "                if (atomic_compare_exchange_weak_explicit(\n" ++
                "                        &vis[slot], &exp, (u32)key,\n" ++
                "                        memory_order_relaxed, memory_order_relaxed)) {{\n" ++
                "                    return 1;\n" ++
                "                }}\n" ++
                "                ++tries;\n" ++
                "            }}\n" ++
                "            if (exp == (u32)key) return 0;\n" ++
                "            if (exp == 0xFFFFFFFFu) return -1;\n" ++
                "        }}\n" ++
                "        slot = (slot + 1u) & table_mask;\n" ++
                "    }}\n" ++
                "    return -1;\n" ++
                "}}\n\n",
            .{fq},
        );
    } else {
        const pty = if (is_u32) "u32" else "unsigned long long";
        try self.fmt(
            "{s} int visited_insert(\n" ++
                "    {s}* vis, StateWord* slots,\n" ++
                "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                ") {{\n" ++
                "    (void)slots;\n" ++
                "    u32 slot = hash_word(key) & table_mask;\n" ++
                "    u32 limit = (max_probe <= table_mask)\n" ++
                "        ? max_probe : (table_mask + 1u);\n" ++
                "    for (u32 p = 0u; p < limit; ++p) {{\n" ++
                "        {s} cur = ((volatile {s}*)vis)[slot];\n" ++
                "        if (cur == ({s})key) return 0;\n" ++
                "        if (cur == {s}) {{\n" ++
                "            {s} old = atomicCAS(&vis[slot], ({s}){s}, ({s})key);\n" ++
                "            if (old == ({s}){s}) return 1;\n" ++
                "            if (old == ({s})key) return 0;\n" ++
                "        }}\n" ++
                "        slot = (slot + 1u) & table_mask;\n" ++
                "    }}\n" ++
                "    return -1;\n" ++
                "}}\n\n",
            .{ fq, pty, pty, pty, pty, empty_v, pty, pty, empty_v, pty, pty, empty_v, pty },
        );
    }
}

/// Dense 1-bit-per-state visited bitmap: `bitmap[key >> 5] |= 1 << (key & 31)`.
/// Out-of-range keys (impossible for eligible programs) report table-full, never alias.
pub fn emit_hash_dense(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    const bits = self.prog.total_bits;
    assert(gpu_ir.dense_visited_eligible(self.prog));
    assert(bits >= 1);
    assert(bits <= gpu_ir.dense_visited_max_bits);
    if (self.target == .msl) {
        try self.fmt(
            "{s} int visited_insert(\n" ++
                "    device atomic_uint* vis, const device StateWord* slots,\n" ++
                "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                ") {{\n" ++
                "    (void)slots; (void)table_mask; (void)max_probe;\n" ++
                "    u32 k = (u32)key;\n" ++
                "    if ((k >> {d}u) != 0u) return -1;\n" ++
                "    u32 bit = 1u << (k & 31u);\n" ++
                "    device atomic_uint* word = &vis[k >> 5u];\n" ++
                "    if ((atomic_load_explicit(word, memory_order_relaxed) & bit) != 0u)\n" ++
                "        return 0;\n" ++
                "    u32 old = atomic_fetch_or_explicit(word, bit, memory_order_relaxed);\n" ++
                "    return ((old & bit) == 0u) ? 1 : 0;\n" ++
                "}}\n\n",
            .{ fq, bits },
        );
        return;
    }
    try self.fmt(
        "{s} int visited_insert(\n" ++
            "    u32* vis, StateWord* slots,\n" ++
            "    StateWord key, u32 table_mask, u32 max_probe\n" ++
            ") {{\n" ++
            "    (void)slots; (void)table_mask; (void)max_probe;\n" ++
            "    u32 k = (u32)key;\n" ++
            "    if ((k >> {d}u) != 0u) return -1;\n" ++
            "    u32 bit = 1u << (k & 31u);\n" ++
            "    if ((((volatile u32*)vis)[k >> 5u] & bit) != 0u) return 0;\n" ++
            "    u32 old = atomicOr(&vis[k >> 5u], bit);\n" ++
            "    return ((old & bit) == 0u) ? 1 : 0;\n" ++
            "}}\n\n",
        .{ fq, bits },
    );
}

fn emit_quotient_mix_msl(self: *Emitter, fq: []const u8, bits: u32) Allocator.Error!void {
    assert(bits >= 2);
    assert(bits <= 63);
    const mask: u64 = (@as(u64, 1) << @intCast(bits)) - 1;
    const sh = gpu_ir.quotient_shifts(bits);
    try self.fmt(
        "#define K_QUOT_BITS {d}u\n" ++
            "#define K_QUOT_MASK 0x{x:0>16}ULL\n" ++
            "#define K_QUOT_SH1  {d}u\n" ++
            "#define K_QUOT_SH2  {d}u\n" ++
            "#define K_QUOT_SH3  {d}u\n\n" ++
            "{s} u64 mix_quot(u64 x) {{\n" ++
            "    u64 m = K_QUOT_MASK;\n" ++
            "    u64 v = (x ^ (x >> K_QUOT_SH1)) & m;\n" ++
            "    v = (v * 0x{x:0>16}ULL) & m;\n" ++
            "    v = (v ^ (v >> K_QUOT_SH2)) & m;\n" ++
            "    v = (v * 0x{x:0>16}ULL) & m;\n" ++
            "    return (v ^ (v >> K_QUOT_SH3)) & m;\n" ++
            "}}\n\n",
        .{ bits, mask, sh[0], sh[1], sh[2], fq, gpu_ir.quot_mul1, gpu_ir.quot_mul2 },
    );
}

pub fn emit_hash_quotient(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    const bits = self.prog.total_bits;
    assert(self.prog.word_kind == .w64);
    try emit_quotient_mix_msl(self, fq, bits);
    if (self.target == .msl) {
        try emit_hash_quotient_msl_body(self, fq);
    } else {
        try emit_hash_quotient_cuda_body(self, fq);
    }
}

fn emit_hash_quotient_msl_body(self: *Emitter, fq: []const u8) Allocator.Error!void {
    assert(self.target == .msl);
    assert(fq.len > 0);
    try self.fmt(
        "{s} int visited_insert(\n" ++
            "    device atomic_uint* vis, const device StateWord* slots,\n" ++
            "    StateWord key, u32 table_mask, u32 max_probe\n" ++
            ") {{\n" ++
            "    (void)slots;\n" ++
            "    u64 k = (u64)key;\n" ++
            "    if ((k >> K_QUOT_BITS) != 0ULL) return -1;\n" ++
            "    u32 tpow = (u32)popcount(table_mask);\n" ++
            "    if (tpow + {d}u < K_QUOT_BITS) return -1;\n" ++
            "    u64 y = mix_quot(k);\n" ++
            "    u32 h = (u32)y & table_mask;\n" ++
            "    u32 q_shifted = ((u32)(y >> tpow)) << {d}u;\n" ++
            "    u32 limit = (max_probe <= {d}u) ? max_probe : {d}u;\n" ++
            "    if (limit > table_mask + 1u) limit = table_mask + 1u;\n" ++
            "    for (u32 d = 0u; d < limit; ++d) {{\n" ++
            "        u32 slot = (h + d) & table_mask;\n" ++
            "        u32 want = q_shifted | (d + 1u);\n" ++
            "        u32 cur = atomic_load_explicit(&vis[slot], memory_order_relaxed);\n" ++
            "        if (cur == want) return 0;\n" ++
            "        if (cur == 0u) {{\n" ++
            "            u32 exp = 0u;\n" ++
            "            u32 tries = 0u;\n" ++
            "            while (exp == 0u && tries < 65536u) {{\n" ++
            "                if (atomic_compare_exchange_weak_explicit(\n" ++
            "                        &vis[slot], &exp, want,\n" ++
            "                        memory_order_relaxed, memory_order_relaxed)) {{\n" ++
            "                    return 1;\n" ++
            "                }}\n" ++
            "                ++tries;\n" ++
            "            }}\n" ++
            "            if (exp == want) return 0;\n" ++
            "            if (exp == 0u) return -1;\n" ++
            "        }}\n" ++
            "    }}\n" ++
            "    return -1;\n" ++
            "}}\n\n",
        .{
            fq,
            gpu_ir.quot_q_bits,
            gpu_ir.quot_d_bits,
            gpu_ir.quot_max_disp + 1,
            gpu_ir.quot_max_disp + 1,
        },
    );
}

fn emit_hash_quotient_cuda_body(self: *Emitter, fq: []const u8) Allocator.Error!void {
    assert(self.target == .cuda);
    assert(fq.len > 0);
    try self.fmt(
        "{s} int visited_insert(\n" ++
            "    u32* vis, StateWord* slots,\n" ++
            "    StateWord key, u32 table_mask, u32 max_probe\n" ++
            ") {{\n" ++
            "    (void)slots;\n" ++
            "    u64 k = (u64)key;\n" ++
            "    if ((k >> K_QUOT_BITS) != 0ULL) return -1;\n" ++
            "    u32 tpow = (u32)__popc(table_mask);\n" ++
            "    if (tpow + {d}u < K_QUOT_BITS) return -1;\n" ++
            "    u64 y = mix_quot(k);\n" ++
            "    u32 h = (u32)y & table_mask;\n" ++
            "    u32 q_hi = ((u32)(y >> tpow)) << {d}u;\n" ++
            "    u32 lim = (max_probe <= {d}u) ? max_probe : {d}u;\n" ++
            "    if (lim > table_mask + 1u) lim = table_mask + 1u;\n" ++
            "    for (u32 d = 0u; d < lim; ++d) {{\n" ++
            "        u32 slot = (h + d) & table_mask;\n" ++
            "        u32 want = q_hi | (d + 1u);\n" ++
            "        u32 cur = ((volatile u32*)vis)[slot];\n" ++
            "        if (cur == want) return 0;\n" ++
            "        if (cur == 0u) {{\n" ++
            "            u32 old = atomicCAS(&vis[slot], 0u, want);\n" ++
            "            if (old == 0u) return 1;\n" ++
            "            if (old == want) return 0;\n" ++
            "        }}\n" ++
            "    }}\n" ++
            "    return -1;\n" ++
            "}}\n\n",
        .{
            fq,
            gpu_ir.quot_q_bits,
            gpu_ir.quot_d_bits,
            gpu_ir.quot_max_disp + 1,
            gpu_ir.quot_max_disp + 1,
        },
    );
}

pub fn emit_hash_wide(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(fq.len > 0);
    assert(self.target == .cuda);
    try self.fmt(
        "{s} u64 fp62_tag(u64 mix) {{\n" ++
            "    u64 fp = mix & ~3ULL;\n" ++
            "    return (fp == 0ULL) ? 4ULL : fp;\n" ++
            "}}\n\n",
        .{fq},
    );
    try self.emit_hash_wide_cuda();
}

pub fn emit_msl_slot_helpers(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    const kind = self.prog.word_kind;
    assert(self.target == .msl);
    assert(kind != .w32);
    try self.fmt(
        "{s} void store_slot_msl(\n" ++
            "    device StateWord* slots, u32 slot, StateWord k\n) {{\n" ++
            "    slots[slot] = k;\n" ++
            "}}\n" ++
            "{s} bool eql_slot_msl(\n" ++
            "    const device StateWord* slots, u32 slot, StateWord k\n) {{\n" ++
            "    return word_eql(slots[slot], k);\n" ++
            "}}\n",
        .{ fq, fq },
    );
    try self.emit_msl_load_slot();
}

/// `load_slot_msl`: reads an exact multi-word key back out of a wide slot (GPU rehash).
pub fn emit_msl_load_slot(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    const kind = self.prog.word_kind;
    assert(self.target == .msl);
    assert(kind != .w32);
    assert(fq.len > 0);
    try self.fmt(
        "{s} StateWord load_slot_msl(const device StateWord* slots, u32 slot) {{\n" ++
            "    return slots[slot];\n" ++
            "}}\n\n",
        .{fq},
    );
}

pub fn emit_hash_wide_msl(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(self.target == .msl);
    assert(fq.len > 0);
    try self.emit_msl_slot_helpers();
    try self.fmt(
        "{s} u32 fp30_tag(u64 mix) {{\n" ++
            "    u32 fp = (u32)(mix ^ (mix >> 32)) & ~3u;\n" ++
            "    return (fp == 0u) ? 4u : fp;\n" ++
            "}}\n\n" ++
            "{s} int visited_insert(\n" ++
            "    device atomic_uint* tags, const device StateWord* slots,\n" ++
            "    StateWord key, u32 table_mask, u32 max_probe\n" ++
            ") {{\n" ++
            "    u64 mix = mix_word(key); u32 ready = fp30_tag(mix) | 2u;\n" ++
            probe_loop_head ++
            "        u32 cur = atomic_load_explicit(&tags[slot], memory_order_relaxed);\n" ++
            "        if (cur == 0u) return 1;\n" ++
            "        if (cur == ready && eql_slot_msl(slots, slot, key)) return 0;\n" ++
            "        slot = (slot + 1u) & table_mask;\n" ++
            "    }}\n" ++
            "    return -1;\n" ++
            "}}\n\n",
        .{ fq, fq },
    );
}

pub fn emit_cuda_slot_helpers(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    const lanes = gpu_ir.kind_lanes(self.prog.word_kind);
    assert(self.target == .cuda);
    assert(lanes == 2 or lanes == 4 or lanes == 8);
    try self.fmt(
        "{s} void store_slot_cuda(StateWord* slots, u32 slot, StateWord k) {{\n" ++
            "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
            "#ifdef __HIPCC_RTC__\n" ++
            "        __hip_atomic_store((unsigned long long*)&slots[slot].w[i],\n" ++
            "            (unsigned long long)k.w[i], __ATOMIC_RELAXED,\n" ++
            "            __HIP_MEMORY_SCOPE_AGENT);\n" ++
            "#else\n" ++
            "        atomicExch((unsigned long long*)&slots[slot].w[i],\n" ++
            "            (unsigned long long)k.w[i]);\n" ++
            "#endif\n" ++
            "    }}\n" ++
            "}}\n" ++
            "{s} bool eql_slot_cuda(StateWord* slots, u32 slot, StateWord k) {{\n" ++
            "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
            "#ifdef __HIPCC_RTC__\n" ++
            "        u64 cur = (u64)__hip_atomic_load((unsigned long long*)&slots[slot].w[i],\n" ++
            "            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);\n" ++
            "#else\n" ++
            "        u64 cur = (u64)atomicAdd(\n" ++
            "            (unsigned long long*)&slots[slot].w[i], 0ULL);\n" ++
            "#endif\n" ++
            "        if (cur != k.w[i]) return false;\n" ++
            "    }}\n" ++
            "    return true;\n" ++
            "}}\n\n",
        .{ fq, lanes, fq, lanes },
    );
}

pub fn emit_hash_wide_cuda(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(self.target == .cuda);
    assert(fq.len > 0);
    try self.emit_cuda_slot_helpers();
    try self.fmt(
        "{s} unsigned long long load_tag_acq(unsigned long long* p) {{\n" ++
            "#ifdef __HIPCC_RTC__\n" ++
            "    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);\n" ++
            "#else\n" ++
            "    return atomicAdd(p, 0ULL);\n" ++
            "#endif\n" ++
            "}}\n" ++
            "{s} int visited_insert(\n" ++
            "    unsigned long long* tags, StateWord* slots,\n" ++
            "    StateWord key, u32 table_mask, u32 max_probe\n" ++
            ") {{\n" ++
            "    u64 mix = mix_word(key); u64 fp = fp62_tag(mix);\n" ++
            "    unsigned long long writing = (unsigned long long)(fp | 1ULL);\n" ++
            "    unsigned long long ready = (unsigned long long)(fp | 2ULL);\n" ++
            probe_loop_head ++
            "        unsigned long long cur = load_tag_acq(&tags[slot]);\n" ++
            "        if (cur == 0ULL) {{\n" ++
            "            unsigned long long old = atomicCAS(&tags[slot], 0ULL, writing);\n" ++
            "            if (old == 0ULL) {{\n" ++
            "                store_slot_cuda(slots, slot, key);\n" ++
            "#ifdef __HIPCC_RTC__\n" ++
            "                __hip_atomic_store(&tags[slot], ready,\n" ++
            "                    __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);\n" ++
            "#else\n" ++
            "                __threadfence();\n" ++
            "                atomicExch(&tags[slot], ready);\n" ++
            "#endif\n" ++
            "                return 1;\n" ++
            "            }}\n" ++
            "            cur = old;\n" ++
            "        }}\n" ++
            "        if ((((u64)cur) & ~3ULL) == fp) {{\n" ++
            "            for (u32 sp = 0u; sp < 4096u && (cur & 3ULL) == 1ULL; ++sp)\n" ++
            "                cur = load_tag_acq(&tags[slot]);\n" ++
            "            if ((cur & 3ULL) == 1ULL) return -1;\n" ++
            "#ifndef __HIPCC_RTC__\n" ++
            "            __threadfence();\n" ++
            "#endif\n" ++
            "            if (cur == ready && eql_slot_cuda(slots, slot, key)) return 0;\n" ++
            "        }}\n" ++
            "        slot = (slot + 1u) & table_mask;\n" ++
            "    }}\n" ++
            "    return -1;\n" ++
            "}}\n\n",
        .{ fq, fq },
    );
}
