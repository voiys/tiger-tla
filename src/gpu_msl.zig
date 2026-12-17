//! Portable GPU Compute Kernel Emitter for Apple Silicon Metal Shading Language (MSL 3.1)
//! and NVIDIA CUDA C++ / NVRTC.
//!
//! Lowers `gpu_ir.GpuProgram` into a self-contained, syntactically valid GPU BFS step kernel
//! featuring:
//! - Exact bit-packing helpers matching `bitpack_ir.PackedOps` bit-for-bit (`w32`..`w512`).
//! - Lock-free open-addressing visited table (`atomic_compare_exchange_weak_explicit` in MSL,
//!   `atomicCAS` in CUDA): exact slots for <=64-bit states, 62-bit fingerprint + device fence +
//!   exact multi-word slot verification for 128/256/512-bit states.
//! - Divergence-free threadgroup/shared-memory frontier staging & generated-count aggregation.
//! - Direct inline emission of bit rules, delta rules, pop-grid rules, fast predicates, and a
//!   zero-recursion constant-table GPU bytecode VM for general actions and invariants.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");

const Allocator = std.mem.Allocator;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuFastPred = gpu_ir.GpuFastPred;
const GpuPredTest = gpu_ir.GpuPredTest;
const GpuOp = gpu_ir.GpuOp;

pub const Target = enum {
    msl,
    cuda,

    pub fn parse(text: []const u8) ?Target {
        assert(text.len < std.math.maxInt(u32));
        if (std.mem.eql(u8, text, "msl") or std.mem.eql(u8, text, "metal")) return .msl;
        if (std.mem.eql(u8, text, "cuda") or std.mem.eql(u8, text, "cu")) return .cuda;
        assert(!std.mem.eql(u8, text, "msl") and !std.mem.eql(u8, text, "cuda"));
        return null;
    }

    pub fn label(self: Target) []const u8 {
        assert(@backingInt(self) <= 1);
        const s = switch (self) {
            .msl => "Metal Shading Language (MSL 3.1)",
            .cuda => "CUDA C++ / NVRTC",
        };
        assert(s.len > 0);
        return s;
    }
};

// =========================================================================
// Static MSL 3.1 / CUDA C++ Code Templates (all lines <= 96 columns)
// =========================================================================

const k_preamble_common =
    \\typedef uint8_t  u8;
    \\typedef uint16_t u16;
    \\typedef uint32_t u32;
    \\typedef uint64_t u64;
    \\typedef int32_t  i32;
    \\typedef int64_t  i64;
    \\
    \\#define TTLA_VIOL_NONE      0u
    \\#define TTLA_VIOL_INVARIANT 1u
    \\#define TTLA_VIOL_DEADLOCK  2u
    \\#define TTLA_VIOL_TAB_FULL  3u
    \\#define TTLA_VIOL_FRONT_OVF 4u
    \\#define TTLA_VIOL_BAIL      5u
    \\#define TTLA_VIOL_IMP_ACT   6u
    \\#define TTLA_VM_BAIL() do { \
    \\    record_violation(violation_flag, violation_out, TTLA_VIOL_BAIL, cur, cur, 0xFFFFFFFFu); \
    \\    return; \
    \\} while (0)
    \\
    \\
;

const k_structs_common =
    \\struct BfsParams {
    \\    u32 frontier_in_len;
    \\    u32 frontier_out_cap;
    \\    u32 table_mask;
    \\    u32 check_deadlock;
    \\    u32 max_probe;
    \\    u32 _pad0;
    \\};
    \\
    \\struct ViolationRecord {
    \\    StateWord state;
    \\    StateWord parent;
    \\    u32 inv_idx;
    \\    u32 _pad0;
    \\};
    \\
    \\
;

const k_op_enum =
    \\enum GpuOpTag : u8 {
    \\    OP_PUSH=0, OP_DROP=1, OP_DUP=2, OP_LOAD_LOC=3, OP_STORE_LOC=4,
    \\    OP_READ_BIT=5, OP_READ_FIELD=6, OP_POP_COUNT=7, OP_POP_RULE=8,
    \\    OP_EQ=9, OP_NOT=10, OP_INT_CMP=11, OP_INT_ADD=12, OP_INT_SUB=13,
    \\    OP_INT_MUL=14, OP_INT_DIV=15, OP_INT_MOD=16, OP_INT_NEG=17,
    \\    OP_INT_RANGE=18, OP_INT_MASK=19, OP_INT_SLICE=20, OP_SET_UNION=21,
    \\    OP_SET_INTER=22, OP_SET_DIFF=23, OP_SET_CARD=24, OP_SET_SUBEQ=25,
    \\    OP_SET_TEST=26, OP_SET_ADD=27, OP_SET_REM=28, OP_SEQ_LEN=29,
    \\    OP_SEQ_HEAD=30, OP_SEQ_INDEX=31, OP_SEQ_TAIL=32, OP_SEQ_APPEND=33,
    \\    OP_SEQ_COPY=34, OP_FCN_INDEX=35, OP_EXCEPT_UPD=36, OP_AT=37,
    \\    OP_SAVE_AT=38, OP_JUMP=39, OP_JFALSE=40, OP_JTRUE=41,
    \\    OP_LOOP_INT=42, OP_LOOP_IDX=43, OP_LOOP_SET=44, OP_LOOP_END=45,
    \\    OP_GUARD_BAIL=46, OP_ASSIGN_F=47, OP_PATCH_F=48, OP_OR_BIT=49,
    \\    OP_CLR_BIT=50, OP_PBIT_SET=51, OP_PBIT_CLR=52, OP_PBIT_DYN=53,
    \\    OP_RNEXT_BIT=54, OP_UNCHANGED=55, OP_COPY_UNCH=56, OP_MARK_ASN=57,
    \\    OP_LUT=58, OP_MASK_ANY=59, OP_MASK_ALL=60, OP_MASK_NONE=61,
    \\    OP_WZERO=62, OP_EMIT=63, OP_BAIL=64, OP_POP_GRID=65
    \\};
    \\
    \\struct GpuOpRec {
    \\    u8 tag; u8 flags; u16 u16_a; u32 u32_a; u32 u32_b;
    \\    i32 i32_a; u64 imm0; u64 imm1; StateWord mask;
    \\};
    \\
;

const k_vm_eval_body_a =
    \\    u64 stk[64]; u32 sp = 0u; u32 floor = 0u;
    \\    u64 locs[16]; u16 loc_mask = 0u;
    \\    VmLoopFrame loops[8]; u32 lc = 0u;
    \\    u32 pc = 0u; u32 steps = 0u;
    \\    while (pc < op_len && steps < 65536u) {
    \\        steps += 1u;
    \\        GpuOpRec op = K_OPS[op_start + pc]; pc += 1u;
    \\        switch (op.tag) {
    \\            case OP_PUSH:
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = op.imm0; break;
    \\            case OP_DROP:
    \\                if (sp <= floor) return false;
    \\                sp--; break;
    \\            case OP_DUP:
    \\                if (sp <= floor || sp >= 64u) return false;
    \\                stk[sp] = stk[sp - 1u]; sp++; break;
    \\            case OP_LOAD_LOC:
    \\                if (!(loc_mask & (1u << op.flags)) || sp >= 64u) return false;
    \\                stk[sp++] = locs[op.flags]; break;
    \\            case OP_STORE_LOC:
    \\                if (sp <= floor) return false;
    \\                locs[op.flags] = stk[--sp]; loc_mask |= (1u << op.flags); break;
    \\            case OP_READ_BIT:
    \\                if (sp >= 64u || op.u16_a >= K_TOTAL_BITS) return false;
    \\                stk[sp++] = test_bit(cur, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_RNEXT_BIT:
    \\                if (!has_nxt || sp >= 64u || op.u16_a >= K_TOTAL_BITS) return false;
    \\                stk[sp++] = test_bit(nxt, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_READ_FIELD: {
    \\                if ((op.flags & 1u) != 0u && !has_nxt) return false;
    \\                if (op.u32_a > 64u || op.u16_a > K_TOTAL_BITS ||
    \\                    op.u32_a > K_TOTAL_BITS - op.u16_a) return false;
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                u64 raw = get_field(sw, op.u16_a, op.u32_a); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, op.imm0, (op.flags & 2u) != 0u, op.i32_a, dec))
    \\                    return false;
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_EQ: {
    \\                if (sp < floor + 2u) return false;
    \\                u64 r = stk[--sp]; u64 l = stk[--sp];
    \\                stk[sp++] = (l == r) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_NOT:
    \\                if (sp <= floor || stk[sp - 1u] > 1ULL) return false;
    \\                stk[sp - 1u] = (stk[sp - 1u] == 0ULL) ? 1ULL : 0ULL; break;
    \\            case OP_INT_CMP: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = 0, l = 0;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) return false;
    \\                stk[sp++] = vm_int_cmp(op.flags, l, r) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_ADD: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) return false;
    \\                if (!vm_fit_i32((i64)l + (i64)r, res)) return false;
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_SUB: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) return false;
    \\                if (!vm_fit_i32((i64)l - (i64)r, res)) return false;
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_MUL: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) return false;
    \\                if (!vm_fit_i32((i64)l * (i64)r, res)) return false;
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_DIV: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) return false;
    \\                if (r == 0 || !vm_fit_i32(vm_div_floor((i64)l, (i64)r), res)) return false;
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_MOD: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) return false;
    \\                if (r <= 0 || !vm_fit_i32(vm_mod_euclid((i64)l, (i64)r), res)) return false;
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_NEG: {
    \\                if (sp <= floor) return false;
    \\                i32 v = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[sp - 1u], v) || !vm_fit_i32(-(i64)v, res)) return false;
    \\                stk[sp - 1u] = res;
    \\            } break;
    \\            case OP_INT_RANGE: {
    \\                if (sp <= floor) return false;
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[sp - 1u], v)) return false;
    \\                stk[sp - 1u] = (v >= op.i32_a && v <= (i32)(i64)op.imm0) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_MASK: {
    \\                if (sp <= floor) return false;
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[sp - 1u], v)) return false;
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = d >= 0LL && d < 64LL && ((op.imm0 >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp - 1u] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_UNION:
    \\                if (sp < floor + 2u) return false;
    \\                stk[sp - 2u] |= stk[sp - 1u]; sp--; break;
    \\            case OP_SET_INTER:
    \\                if (sp < floor + 2u) return false;
    \\                stk[sp - 2u] &= stk[sp - 1u]; sp--; break;
    \\            case OP_SET_DIFF:
    \\                if (sp < floor + 2u) return false;
    \\                stk[sp - 2u] &= ~stk[sp - 1u]; sp--; break;
    \\            case OP_SET_SUBEQ: {
    \\                if (sp < floor + 2u) return false;
    \\                u64 r = stk[--sp]; u64 l = stk[--sp];
    \\                stk[sp++] = ((l & ~r) == 0ULL) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_CARD:
    \\                if (sp <= floor) return false;
    \\                stk[sp - 1u] = (u64)popcnt64(stk[sp - 1u]); break;
    \\            case OP_SET_TEST: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) return false;
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL &&
    \\                    ((s >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp++] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_ADD: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) return false;
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                if (v > (i32)(i64)op.imm0 || d < 0LL || d >= 64LL) return false;
    \\                stk[sp++] = s | (1ULL << (u32)d);
    \\            } break;
    \\            case OP_SET_REM: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) return false;
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                u64 b = (v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL)
    \\                    ? (1ULL << (u32)d) : 0ULL;
    \\                stk[sp++] = s & ~b;
    \\            } break;
    \\            case OP_MASK_ANY:
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = !word_eql(word_and(cur, op.mask), word_zero()) ? 1ULL : 0ULL;
    \\                break;
    \\            case OP_MASK_ALL:
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = word_eql(word_and(cur, op.mask), op.mask) ? 1ULL : 0ULL; break;
    \\            case OP_MASK_NONE:
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = word_eql(word_and(cur, op.mask), word_zero()) ? 1ULL : 0ULL;
    \\                break;
    \\            case OP_POP_COUNT:
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = (u64)word_popcount(cur, op.mask); break;
    \\            case OP_POP_RULE: {
    \\                if (sp >= 64u) return false;
    \\                u32 n = word_popcount(cur, op.mask);
    \\                if (n >= 64u) return false;
    \\                u64 lut = test_bit(cur, op.u16_a) ? op.imm0 : op.imm1;
    \\                stk[sp++] = (lut >> n) & 1ULL;
    \\            } break;
    \\            case OP_BAIL: return false;
    \\            case OP_JUMP: pc = op.u32_a; break;
    \\            case OP_JFALSE: {
    \\                if (sp <= floor) return false;
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) return false;
    \\                if (cond == 0ULL) pc = op.u32_a;
    \\            } break;
    \\            case OP_JTRUE: {
    \\                if (sp <= floor) return false;
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) return false;
    \\                if (cond != 0ULL) pc = op.u32_a;
    \\            } break;
    \\
;

const k_vm_eval_vals =
    \\            case OP_LUT: {
    \\                if (sp <= floor) return false;
    \\                u64 idx = stk[--sp];
    \\                if (idx >= op.u32_b) return false;
    \\                stk[sp++] = K_VALUES[op.u32_a + (u32)idx];
    \\            } break;
    \\            case OP_INT_SLICE: {
    \\                if (sp <= floor) return false;
    \\                i32 v = 0; u64 hit = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], v)) return false;
    \\                for (u32 i = 0u; i < op.u32_b; ++i) {
    \\                    if (v == (i32)(i64)K_VALUES[op.u32_a + i]) { hit = 1ULL; break; }
    \\                }
    \\                stk[sp++] = hit;
    \\            } break;
    \\            case OP_LOOP_IDX: {
    \\                if (lc >= 8u) return false;
    \\                if (op.imm0 == 0ULL) {
    \\                    if (sp >= 64u) return false;
    \\                    pc = op.u32_a; stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL; break;
    \\                }
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 1u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].idx_pos = op.u32_b + 1u;
    \\                loops[lc].idx_end = op.u32_b + (u32)op.imm0;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                locs[op.u16_a] = K_VALUES[op.u32_b]; loc_mask |= (1u << op.u16_a);
    \\                floor = sp; lc++;
    \\            } break;
    \\
;

const k_vm_eval_seqs =
    \\            case OP_SEQ_LEN: {
    \\                if (sp >= 64u) return false;
    \\                u64 out = 0ULL;
    \\                if (!vm_seq_read(0u, op.flags, op.u32_a, 0, cur, nxt, word_zero(),
    \\                        has_nxt, false, out)) return false;
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_HEAD: {
    \\                if (sp >= 64u) return false;
    \\                u64 out = 0ULL;
    \\                if (!vm_seq_read(1u, op.flags, op.u32_a, 0, cur, nxt, word_zero(),
    \\                        has_nxt, false, out)) return false;
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_INDEX: {
    \\                if (sp <= floor) return false;
    \\                i32 idx = 0; u64 out = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], idx)) return false;
    \\                if (!vm_seq_read(2u, op.flags, op.u32_a, idx, cur, nxt, word_zero(),
    \\                        has_nxt, false, out)) return false;
    \\                stk[sp++] = out;
    \\            } break;
    \\
;

const k_vm_eval_fcns_nokeys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) return false;
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                i32 ki = 0;
    \\                if (!vm_as_i32(k, ki)) return false;
    \\                i64 d = (i64)ki - (i64)fc.key_base;
    \\                if (d < 0LL || d >= (i64)fc.count) return false;
    \\                if ((op.flags & 1u) != 0u && !has_nxt) return false;
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                u32 off = (u32)fc.first_off + (u32)d * (u32)fc.stride;
    \\                if (fc.elem_w > 64u || off > K_TOTAL_BITS ||
    \\                    fc.elem_w > K_TOTAL_BITS - off) return false;
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    return false;
    \\                stk[sp++] = dec;
    \\            } break;
    \\
;

const k_vm_eval_fcns_keys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) return false;
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                u32 idx = fc.count;
    \\                if (fc.has_keys != 0u) {
    \\                    for (u32 i = 0u; i < fc.count; ++i) {
    \\                        if (K_VALUES[fc.keys_start + i] == k) { idx = i; break; }
    \\                    }
    \\                } else {
    \\                    i32 ki = 0;
    \\                    if (!vm_as_i32(k, ki)) return false;
    \\                    i64 d = (i64)ki - (i64)fc.key_base;
    \\                    if (d >= 0LL && d < (i64)fc.count) idx = (u32)d;
    \\                }
    \\                if (idx >= fc.count) return false;
    \\                if ((op.flags & 1u) != 0u && !has_nxt) return false;
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
    \\                if (fc.elem_w > 64u || off > K_TOTAL_BITS ||
    \\                    fc.elem_w > K_TOTAL_BITS - off) return false;
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    return false;
    \\                stk[sp++] = dec;
    \\            } break;
    \\
;

const k_vm_eval_loops_head =
    \\            case OP_LOOP_INT: {
    \\                if (sp < floor + 2u || lc >= 8u) return false;
    \\                i32 hi = 0, lo = 0;
    \\                if (!vm_as_i32(stk[--sp], hi) || !vm_as_i32(stk[--sp], lo)) return false;
    \\                if (lo > hi) {
    \\                    pc = op.u32_a; stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL; break;
    \\                }
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 0u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].int_next = (i64)lo + 1LL; loops[lc].int_last = hi;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                locs[op.u16_a] = (u64)(i64)lo; loc_mask |= (1u << op.u16_a);
    \\                floor = sp; lc++;
    \\            } break;
    \\            case OP_LOOP_SET: {
    \\                if (sp <= floor || lc >= 8u) return false;
    \\                u64 bits = stk[--sp];
    \\                if (bits == 0ULL) {
    \\                    pc = op.u32_a; stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL; break;
    \\                }
    \\                u32 b = ctz64(bits); bits &= (bits - 1ULL);
    \\                u64 elem = 0ULL;
    \\                if (!vm_fit_i32((i64)op.i32_a + (i64)b, elem)) return false;
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 2u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].set_bits = bits; loops[lc].int_last = op.i32_a;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                locs[op.u16_a] = elem;
    \\                loc_mask |= (1u << op.u16_a); floor = sp; lc++;
    \\            } break;
    \\            case OP_LOOP_END: {
    \\                if (lc == 0u || sp <= floor) return false;
    \\                u64 pred = stk[--sp];
    \\                if (pred > 1ULL) return false;
    \\                VmLoopFrame f = loops[lc - 1u]; sp = f.stack_len;
    \\                bool ex = (f.mode == 1u); bool sc = ((pred != 0ULL) == ex);
    \\                if (!sc && f.kind == 0u && f.int_next <= (i64)f.int_last) {
    \\                    locs[f.slot] = (u64)f.int_next;
    \\                    loops[lc - 1u].int_next += 1LL; pc = f.body; break;
    \\                }
    \\                if (!sc && f.kind == 2u && f.set_bits != 0ULL) {
    \\                    u32 b = ctz64(f.set_bits); u64 elem = 0ULL;
    \\                    if (!vm_fit_i32((i64)f.int_last + (i64)b, elem)) return false;
    \\                    loops[lc - 1u].set_bits = f.set_bits & (f.set_bits - 1ULL);
    \\                    locs[f.slot] = elem;
    \\                    pc = f.body; break;
    \\                }
    \\
;

const k_vm_eval_loops_idx_step =
    \\                if (!sc && f.kind == 1u && f.idx_pos < f.idx_end) {
    \\                    locs[f.slot] = K_VALUES[f.idx_pos];
    \\                    loops[lc - 1u].idx_pos += 1u; pc = f.body; break;
    \\                }
    \\
;

const k_vm_eval_loops_tail =
    \\                lc--; floor = f.stack_floor;
    \\                if (f.prev_had) locs[f.slot] = f.prev_local;
    \\                else loc_mask &= (u16)~(1u << f.slot);
    \\                stk[sp++] = (sc ? (pred != 0ULL) : !ex) ? 1ULL : 0ULL;
    \\            } break;
    \\            default: return false;
    \\        }
    \\    }
    \\    if (sp != 1u || lc != 0u) return false;
    \\    out_val = stk[0];
    \\    return true;
    \\}
    \\
    \\
;

const k_vm_act_body_a =
    \\    u64 stk[64]; u32 sp = 0u; u32 floor = 0u;
    \\    u64 locs[16]; u16 loc_mask = 0u;
    \\    StateWord st = word_zero(); StateWord asgn = word_zero();
    \\    u64 logical = 0ULL; u64 at_val = 0ULL; bool has_at = false; bool can_emit = true;
    \\    u32 pc = entry; u32 steps = 0u;
    \\    while (pc < op_len && steps < 65536u) {
    \\        steps += 1u; GpuOpRec op = K_OPS[op_start + pc]; pc += 1u;
    \\        switch (op.tag) {
    \\            case OP_PUSH: if (sp >= 64u) TTLA_VM_BAIL(); stk[sp++] = op.imm0; break;
    \\            case OP_DROP: if (sp <= floor) TTLA_VM_BAIL(); sp--; break;
    \\            case OP_DUP:
    \\                if (sp <= floor || sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp] = stk[sp - 1u]; sp++; break;
    \\            case OP_LOAD_LOC:
    \\                if (!(loc_mask & (1u << op.flags)) || sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = locs[op.flags]; break;
    \\            case OP_STORE_LOC:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                locs[op.flags] = stk[--sp]; loc_mask |= (1u << op.flags); break;
    \\            case OP_READ_BIT:
    \\                if (sp >= 64u || op.u16_a >= K_TOTAL_BITS) TTLA_VM_BAIL();
    \\                stk[sp++] = test_bit(cur, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_RNEXT_BIT:
    \\                if (sp >= 64u || op.u16_a >= K_TOTAL_BITS ||
    \\                    !test_bit(asgn, op.u16_a)) TTLA_VM_BAIL();
    \\                stk[sp++] = test_bit(st, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_READ_FIELD: {
    \\                if (op.u32_a > 64u || op.u16_a > K_TOTAL_BITS ||
    \\                    op.u32_a > K_TOTAL_BITS - op.u16_a) TTLA_VM_BAIL();
    \\                if ((op.flags & 1u) != 0u) {
    \\                    if (op.u32_a > 0u) {
    \\                        if (get_field(asgn, op.u16_a, op.u32_a) != mask64(op.u32_a))
    \\                            TTLA_VM_BAIL();
    \\                    } else if ((op.flags & 4u) != 0u &&
    \\                        (logical & (1ULL << op.u32_b)) == 0ULL) {
    \\                        TTLA_VM_BAIL();
    \\                    }
    \\                }
    \\                StateWord sw = (op.flags & 1u) ? st : cur; u64 dec = 0ULL;
    \\                u64 raw = get_field(sw, op.u16_a, op.u32_a);
    \\                if (!vm_decode_field(raw, op.imm0, (op.flags & 2u) != 0u, op.i32_a, dec))
    \\                    TTLA_VM_BAIL();
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_EQ:
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                stk[sp - 2u] = (stk[sp - 2u] == stk[sp - 1u]) ? 1ULL : 0ULL; sp--; break;
    \\            case OP_NOT:
    \\                if (sp <= floor || stk[sp - 1u] > 1ULL) TTLA_VM_BAIL();
    \\                stk[sp - 1u] = (stk[sp - 1u] == 0ULL) ? 1ULL : 0ULL; break;
    \\            case OP_INT_CMP: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = 0, l = 0;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) TTLA_VM_BAIL();
    \\                stk[sp++] = vm_int_cmp(op.flags, l, r) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_ADD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) TTLA_VM_BAIL();
    \\                if (!vm_fit_i32((i64)l + (i64)r, res)) TTLA_VM_BAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_SUB: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) TTLA_VM_BAIL();
    \\                if (!vm_fit_i32((i64)l - (i64)r, res)) TTLA_VM_BAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_MUL: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) TTLA_VM_BAIL();
    \\                if (!vm_fit_i32((i64)l * (i64)r, res)) TTLA_VM_BAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_DIV: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) TTLA_VM_BAIL();
    \\                if (r == 0 || !vm_fit_i32(vm_div_floor((i64)l, (i64)r), res))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_MOD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) TTLA_VM_BAIL();
    \\                if (r <= 0 || !vm_fit_i32(vm_mod_euclid((i64)l, (i64)r), res))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_NEG: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 v = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[sp - 1u], v) || !vm_fit_i32(-(i64)v, res))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp - 1u] = res;
    \\            } break;
    \\            case OP_INT_RANGE: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[sp - 1u], v)) TTLA_VM_BAIL();
    \\                stk[sp - 1u] = (v >= op.i32_a && v <= (i32)(i64)op.imm0) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_MASK: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[sp - 1u], v)) TTLA_VM_BAIL();
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = d >= 0LL && d < 64LL && ((op.imm0 >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp - 1u] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_UNION:
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                stk[sp - 2u] |= stk[sp - 1u]; sp--; break;
    \\            case OP_SET_INTER:
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                stk[sp - 2u] &= stk[sp - 1u]; sp--; break;
    \\            case OP_SET_DIFF:
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                stk[sp - 2u] &= ~stk[sp - 1u]; sp--; break;
    \\            case OP_SET_SUBEQ: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 r = stk[--sp]; u64 l = stk[--sp];
    \\                stk[sp++] = ((l & ~r) == 0ULL) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_CARD:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                stk[sp - 1u] = (u64)popcnt64(stk[sp - 1u]); break;
    \\            case OP_SET_TEST: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) TTLA_VM_BAIL();
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL &&
    \\                    ((s >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp++] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_ADD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) TTLA_VM_BAIL();
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                if (v > (i32)(i64)op.imm0 || d < 0LL || d >= 64LL) TTLA_VM_BAIL();
    \\                stk[sp++] = s | (1ULL << (u32)d);
    \\            } break;
    \\            case OP_SET_REM: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) TTLA_VM_BAIL();
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                u64 b = (v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL)
    \\                    ? (1ULL << (u32)d) : 0ULL;
    \\                stk[sp++] = s & ~b;
    \\            } break;
    \\            case OP_POP_COUNT:
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = (u64)word_popcount(cur, op.mask); break;
    \\            case OP_POP_RULE: {
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                u32 n = word_popcount(cur, op.mask);
    \\                if (n >= 64u) TTLA_VM_BAIL();
    \\                u64 lut = test_bit(cur, op.u16_a) ? op.imm0 : op.imm1;
    \\                stk[sp++] = (lut >> n) & 1ULL;
    \\            } break;
    \\            case OP_MASK_ANY:
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = !word_eql(word_and(cur, op.mask), word_zero()) ? 1ULL : 0ULL;
    \\                break;
    \\            case OP_MASK_ALL:
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = word_eql(word_and(cur, op.mask), op.mask) ? 1ULL : 0ULL; break;
    \\            case OP_MASK_NONE:
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = word_eql(word_and(cur, op.mask), word_zero()) ? 1ULL : 0ULL;
    \\                break;
    \\            case OP_AT:
    \\                if (!has_at || sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = at_val; break;
    \\            case OP_SAVE_AT:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                at_val = stk[--sp]; has_at = true; break;
    \\            case OP_JUMP: pc = op.u32_a; break;
    \\            case OP_JFALSE: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) TTLA_VM_BAIL();
    \\                if (cond == 0ULL) pc = op.u32_a;
    \\            } break;
    \\            case OP_JTRUE: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) TTLA_VM_BAIL();
    \\                if (cond != 0ULL) pc = op.u32_a;
    \\            } break;
    \\            case OP_ASSIGN_F: case OP_PATCH_F: {
    \\                if (!can_emit || sp <= floor) TTLA_VM_BAIL();
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(stk[--sp], op.u32_a, op.imm0,
    \\                        (op.flags & 2u) != 0u, op.i32_a, enc)) TTLA_VM_BAIL();
    \\                if (!vm_write_range(st, asgn, op.u16_a, op.u32_a, enc,
    \\                        op.tag == OP_PATCH_F)) TTLA_VM_BAIL();
    \\                if ((op.flags & 4u) != 0u) logical |= (1ULL << op.u32_b);
    \\            } break;
    \\            case OP_OR_BIT: case OP_PBIT_SET:
    \\                if (!can_emit || !vm_write_range(st, asgn, op.u16_a, 1u, 1ULL,
    \\                        op.tag == OP_PBIT_SET)) TTLA_VM_BAIL();
    \\                break;
    \\            case OP_CLR_BIT: case OP_PBIT_CLR:
    \\                if (!can_emit || !vm_write_range(st, asgn, op.u16_a, 1u, 0ULL,
    \\                        op.tag == OP_PBIT_CLR)) TTLA_VM_BAIL();
    \\                break;
    \\            case OP_PBIT_DYN: {
    \\                if (!can_emit || sp <= floor) TTLA_VM_BAIL();
    \\                u64 b = stk[--sp];
    \\                if (b >= K_TOTAL_BITS ||
    \\                    !vm_write_range(st, asgn, (u32)b, 1u, 1ULL, true))
    \\                    TTLA_VM_BAIL();
    \\            } break;
    \\            case OP_UNCHANGED:
    \\                if (!can_emit || !vm_write_mask(st, asgn, cur, op.mask)) TTLA_VM_BAIL();
    \\                break;
    \\            case OP_COPY_UNCH:
    \\                if (!can_emit || !vm_write_mask(st, asgn, cur, op.mask)) TTLA_VM_BAIL();
    \\                logical |= op.imm0; break;
    \\            case OP_MARK_ASN:
    \\                if (!can_emit) TTLA_VM_BAIL();
    \\                logical |= (1ULL << op.flags); break;
    \\            case OP_WZERO:
    \\                if (!can_emit || !vm_write_mask(st, asgn, word_zero(), op.mask))
    \\                    TTLA_VM_BAIL();
    \\                break;
    \\            case OP_BAIL: TTLA_VM_BAIL();
    \\
;

const k_vm_act_vals =
    \\            case OP_LUT: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 idx = stk[--sp];
    \\                if (idx >= op.u32_b) TTLA_VM_BAIL();
    \\                stk[sp++] = K_VALUES[op.u32_a + (u32)idx];
    \\            } break;
    \\            case OP_INT_SLICE: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 v = 0; u64 hit = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], v)) TTLA_VM_BAIL();
    \\                for (u32 i = 0u; i < op.u32_b; ++i) {
    \\                    if (v == (i32)(i64)K_VALUES[op.u32_a + i]) { hit = 1ULL; break; }
    \\                }
    \\                stk[sp++] = hit;
    \\            } break;
    \\
;

const k_vm_act_seqs =
    \\            case OP_SEQ_LEN: {
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                u64 out = 0ULL;
    \\                if (!vm_seq_read(0u, op.flags, op.u32_a, 0, cur, st, asgn,
    \\                        true, true, out)) TTLA_VM_BAIL();
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_HEAD: {
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                u64 out = 0ULL;
    \\                if (!vm_seq_read(1u, op.flags, op.u32_a, 0, cur, st, asgn,
    \\                        true, true, out)) TTLA_VM_BAIL();
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 idx = 0; u64 out = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], idx)) TTLA_VM_BAIL();
    \\                if (!vm_seq_read(2u, op.flags, op.u32_a, idx, cur, st, asgn,
    \\                        true, true, out)) TTLA_VM_BAIL();
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_TAIL:
    \\                if (!can_emit || !vm_seq_write(0u, op.flags, op.u32_a, op.u32_b, 0ULL,
    \\                        cur, st, asgn, logical)) TTLA_VM_BAIL();
    \\                break;
    \\            case OP_SEQ_APPEND:
    \\                if (!can_emit || sp <= floor) TTLA_VM_BAIL();
    \\                if (!vm_seq_write(1u, op.flags, op.u32_a, op.u32_b, stk[--sp],
    \\                        cur, st, asgn, logical)) TTLA_VM_BAIL();
    \\                break;
    \\            case OP_SEQ_COPY:
    \\                if (!can_emit || !vm_seq_write(2u, op.flags, op.u32_a, op.u32_b, 0ULL,
    \\                        cur, st, asgn, logical)) TTLA_VM_BAIL();
    \\                break;
    \\
;

const k_vm_act_fcns_nokeys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                i32 ki = 0;
    \\                if (!vm_as_i32(k, ki)) TTLA_VM_BAIL();
    \\                i64 d = (i64)ki - (i64)fc.key_base;
    \\                if (d < 0LL || d >= (i64)fc.count) TTLA_VM_BAIL();
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 off = (u32)fc.first_off + (u32)d * (u32)fc.stride;
    \\                if (fc.elem_w > 64u || off > K_TOTAL_BITS ||
    \\                    fc.elem_w > K_TOTAL_BITS - off) TTLA_VM_BAIL();
    \\                if ((op.flags & 1u) != 0u) {
    \\                    if (fc.elem_w > 0u) {
    \\                        if (get_field(asgn, off, fc.elem_w) != mask64(fc.elem_w))
    \\                            TTLA_VM_BAIL();
    \\                    } else if (fc.has_assign != 0u &&
    \\                        (logical & (1ULL << fc.assign_slot)) == 0ULL) {
    \\                        TTLA_VM_BAIL();
    \\                    }
    \\                }
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_EXCEPT_UPD: {
    \\                if (!can_emit || sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 val = stk[--sp]; u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                i32 ki = 0;
    \\                if (!vm_as_i32(k, ki)) TTLA_VM_BAIL();
    \\                i64 d = (i64)ki - (i64)fc.key_base;
    \\                if (d < 0LL || d >= (i64)fc.count) TTLA_VM_BAIL();
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(val, fc.elem_w, fc.max_code,
    \\                        fc.has_base != 0u, fc.elem_base, enc)) TTLA_VM_BAIL();
    \\                u32 off = (u32)fc.first_off + (u32)d * (u32)fc.stride;
    \\                if (!vm_write_range(st, asgn, off, fc.elem_w, enc, true)) TTLA_VM_BAIL();
    \\                if (fc.has_assign != 0u) logical |= (1ULL << fc.assign_slot);
    \\            } break;
    \\
;

const k_vm_act_fcns_keys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                u32 idx = fc.count;
    \\                if (fc.has_keys != 0u) {
    \\                    for (u32 i = 0u; i < fc.count; ++i) {
    \\                        if (K_VALUES[fc.keys_start + i] == k) { idx = i; break; }
    \\                    }
    \\                } else {
    \\                    i32 ki = 0;
    \\                    if (!vm_as_i32(k, ki)) TTLA_VM_BAIL();
    \\                    i64 d = (i64)ki - (i64)fc.key_base;
    \\                    if (d >= 0LL && d < (i64)fc.count) idx = (u32)d;
    \\                }
    \\                if (idx >= fc.count) TTLA_VM_BAIL();
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
    \\                if (fc.elem_w > 64u || off > K_TOTAL_BITS ||
    \\                    fc.elem_w > K_TOTAL_BITS - off) TTLA_VM_BAIL();
    \\                if ((op.flags & 1u) != 0u) {
    \\                    if (fc.elem_w > 0u) {
    \\                        if (get_field(asgn, off, fc.elem_w) != mask64(fc.elem_w))
    \\                            TTLA_VM_BAIL();
    \\                    } else if (fc.has_assign != 0u &&
    \\                        (logical & (1ULL << fc.assign_slot)) == 0ULL) {
    \\                        TTLA_VM_BAIL();
    \\                    }
    \\                }
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_EXCEPT_UPD: {
    \\                if (!can_emit || sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 val = stk[--sp]; u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                u32 idx = fc.count;
    \\                if (fc.has_keys != 0u) {
    \\                    for (u32 i = 0u; i < fc.count; ++i) {
    \\                        if (K_VALUES[fc.keys_start + i] == k) { idx = i; break; }
    \\                    }
    \\                } else {
    \\                    i32 ki = 0;
    \\                    if (!vm_as_i32(k, ki)) TTLA_VM_BAIL();
    \\                    i64 d = (i64)ki - (i64)fc.key_base;
    \\                    if (d >= 0LL && d < (i64)fc.count) idx = (u32)d;
    \\                }
    \\                if (idx >= fc.count) TTLA_VM_BAIL();
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(val, fc.elem_w, fc.max_code,
    \\                        fc.has_base != 0u, fc.elem_base, enc)) TTLA_VM_BAIL();
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
    \\                if (!vm_write_range(st, asgn, off, fc.elem_w, enc, true)) TTLA_VM_BAIL();
    \\                if (fc.has_assign != 0u) logical |= (1ULL << fc.assign_slot);
    \\            } break;
    \\
;

const k_vm_act_popgrid =
    \\            case OP_POP_GRID: {
    \\                if (!can_emit) TTLA_VM_BAIL();
    \\                for (u32 ci = op.u32_a; ci < op.u32_a + op.u32_b; ++ci) {
    \\                    PopCellSpec c = K_POP_CELLS[ci];
    \\                    if (c.self_bit >= K_TOTAL_BITS) TTLA_VM_BAIL();
    \\                    u32 n = word_popcount(cur, c.nbr_mask);
    \\                    if (n >= 64u) TTLA_VM_BAIL();
    \\                    u64 lut = test_bit(cur, c.self_bit) ? c.alive_lut : c.dead_lut;
    \\                    if (!vm_write_range(st, asgn, c.out_bit, 1u, (lut >> n) & 1ULL, false))
    \\                        TTLA_VM_BAIL();
    \\                }
    \\            } break;
    \\
;

const k_vm_act_end_noloop =
    \\            case OP_GUARD_BAIL: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) TTLA_VM_BAIL();
    \\                if (cond == 0ULL) return;
    \\            } break;
    \\            case OP_EMIT:
    \\                if (!word_eql(asgn, K_STATE_MASK) ||
    \\                    (logical & K_REQUIRED_ASSIGNMENTS) != K_REQUIRED_ASSIGNMENTS) {
    \\                    TTLA_VM_BAIL();
    \\                }
    \\                emit_candidate(cur, st, inv_mask, params, frontier_out, out_count,
    \\                    violation_flag, violation_out, visited_primary, visited_slots,
    \\                    tg_stage, tg_count, local_gen, local_emitted);
    \\                return;
    \\            default: TTLA_VM_BAIL();
    \\        }
    \\    }
    \\    if (steps >= 65536u) TTLA_VM_BAIL();
    \\}
    \\
    \\
;

const k_vm_act_loops_decl =
    \\    VmActLoopFrame loops[8]; u32 lc = 0u;
    \\
;

const k_vm_act_loops_idx =
    \\            case OP_LOOP_IDX: {
    \\                if (lc >= 8u || (op.flags == 2u && !can_emit)) TTLA_VM_BAIL();
    \\                if (op.imm0 == 0ULL) {
    \\                    pc = op.u32_a;
    \\                    if (op.flags != 2u) {
    \\                        if (sp >= 64u) TTLA_VM_BAIL();
    \\                        stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL;
    \\                    }
    \\                    break;
    \\                }
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 1u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].idx_pos = op.u32_b + 1u;
    \\                loops[lc].idx_end = op.u32_b + (u32)op.imm0;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                loops[lc].saved_at = at_val; loops[lc].saved_has_at = has_at ? 1u : 0u;
    \\                loops[lc].saved_st = st; loops[lc].saved_asgn = asgn;
    \\                loops[lc].saved_logical = logical;
    \\                locs[op.u16_a] = K_VALUES[op.u32_b]; loc_mask |= (1u << op.u16_a);
    \\                floor = sp; lc++; can_emit = (op.flags == 2u);
    \\            } break;
    \\
;

const k_vm_act_loops_core =
    \\            case OP_GUARD_BAIL: {
    \\                if (!can_emit || sp <= floor) TTLA_VM_BAIL();
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) TTLA_VM_BAIL();
    \\                if (cond == 0ULL) {
    \\                    if (lc == 0u) return;
    \\                    pc = loops[lc - 1u].end_pc - 1u;
    \\                }
    \\            } break;
    \\            case OP_LOOP_INT: {
    \\                if (sp < floor + 2u || lc >= 8u || (op.flags == 2u && !can_emit))
    \\                    TTLA_VM_BAIL();
    \\                i32 hi = 0, lo = 0;
    \\                if (!vm_as_i32(stk[--sp], hi) || !vm_as_i32(stk[--sp], lo)) TTLA_VM_BAIL();
    \\                if (lo > hi) {
    \\                    pc = op.u32_a;
    \\                    if (op.flags != 2u) stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL;
    \\                    break;
    \\                }
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 0u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].int_next = (i64)lo + 1LL; loops[lc].int_last = hi;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                loops[lc].saved_at = at_val; loops[lc].saved_has_at = has_at ? 1u : 0u;
    \\                loops[lc].saved_st = st; loops[lc].saved_asgn = asgn;
    \\                loops[lc].saved_logical = logical;
    \\                locs[op.u16_a] = (u64)(i64)lo; loc_mask |= (1u << op.u16_a);
    \\                floor = sp; lc++; can_emit = (op.flags == 2u);
    \\            } break;
    \\            case OP_LOOP_SET: {
    \\                if (sp <= floor || lc >= 8u || (op.flags == 2u && !can_emit))
    \\                    TTLA_VM_BAIL();
    \\                u64 bits = stk[--sp];
    \\                if (bits == 0ULL) {
    \\                    pc = op.u32_a;
    \\                    if (op.flags != 2u) stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL;
    \\                    break;
    \\                }
    \\                u32 b = ctz64(bits); bits &= (bits - 1ULL);
    \\                u64 elem = 0ULL;
    \\                if (!vm_fit_i32((i64)op.i32_a + (i64)b, elem)) TTLA_VM_BAIL();
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 2u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].set_bits = bits; loops[lc].int_last = op.i32_a;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                loops[lc].saved_at = at_val; loops[lc].saved_has_at = has_at ? 1u : 0u;
    \\                loops[lc].saved_st = st; loops[lc].saved_asgn = asgn;
    \\                loops[lc].saved_logical = logical;
    \\                locs[op.u16_a] = elem;
    \\                loc_mask |= (1u << op.u16_a); floor = sp; lc++;
    \\                can_emit = (op.flags == 2u);
    \\            } break;
    \\            case OP_LOOP_END: {
    \\                if (lc == 0u) TTLA_VM_BAIL();
    \\                VmActLoopFrame f = loops[lc - 1u];
    \\                bool is_emit = (f.mode == 2u);
    \\                u64 pred = 0ULL;
    \\                if (!is_emit) {
    \\                    if (sp <= floor) TTLA_VM_BAIL();
    \\                    pred = stk[--sp];
    \\                    if (pred > 1ULL) TTLA_VM_BAIL();
    \\                }
    \\                sp = f.stack_len;
    \\                at_val = f.saved_at; has_at = (f.saved_has_at != 0u);
    \\                if (is_emit) {
    \\                    st = f.saved_st; asgn = f.saved_asgn; logical = f.saved_logical;
    \\                }
    \\                bool ex = (f.mode == 1u);
    \\                bool sc = !is_emit && ((pred != 0ULL) == ex);
    \\                if (!sc && f.kind == 0u && f.int_next <= (i64)f.int_last) {
    \\                    locs[f.slot] = (u64)f.int_next;
    \\                    loops[lc - 1u].int_next += 1LL; pc = f.body; break;
    \\                }
    \\                if (!sc && f.kind == 2u && f.set_bits != 0ULL) {
    \\                    u32 b = ctz64(f.set_bits); u64 elem = 0ULL;
    \\                    if (!vm_fit_i32((i64)f.int_last + (i64)b, elem)) TTLA_VM_BAIL();
    \\                    loops[lc - 1u].set_bits = f.set_bits & (f.set_bits - 1ULL);
    \\                    locs[f.slot] = elem;
    \\                    pc = f.body; break;
    \\                }
    \\
;

const k_vm_act_loops_end =
    \\                lc--; floor = f.stack_floor;
    \\                can_emit = (lc == 0u || loops[lc - 1u].mode == 2u);
    \\                if (f.prev_had) locs[f.slot] = f.prev_local;
    \\                else loc_mask &= (u16)~(1u << f.slot);
    \\                if (!is_emit) stk[sp++] = (sc ? (pred != 0ULL) : !ex) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_EMIT:
    \\                if (!can_emit || !word_eql(asgn, K_STATE_MASK) ||
    \\                    (logical & K_REQUIRED_ASSIGNMENTS) != K_REQUIRED_ASSIGNMENTS) {
    \\                    TTLA_VM_BAIL();
    \\                }
    \\                emit_candidate(cur, st, inv_mask, params, frontier_out, out_count,
    \\                    violation_flag, violation_out, visited_primary, visited_slots,
    \\                    tg_stage, tg_count, local_gen, local_emitted);
    \\                if (lc == 0u) return;
    \\                break;
    \\            default: TTLA_VM_BAIL();
    \\        }
    \\    }
    \\    if (steps >= 65536u) TTLA_VM_BAIL();
    \\}
    \\
    \\
;

const k_flush_msl =
    \\    u32 sg_gen = simd_sum(local_gen);
    \\    if (simd_is_first() && sg_gen > 0u) {
    \\        atomic_fetch_add_explicit(&tg_gen, sg_gen, memory_order_relaxed);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    u32 staged = atomic_load_explicit(&tg_count, memory_order_relaxed);
    \\    if (staged > TTLA_TG_STAGE_CAP) staged = TTLA_TG_STAGE_CAP;
    \\    if (lid == 0u) {
    \\        u32 gsum = atomic_load_explicit(&tg_gen, memory_order_relaxed);
    \\        if (gsum > 0u) {
    \\            u32 prev = atomic_fetch_add_explicit(
    \\                &generated_count[0], gsum, memory_order_relaxed
    \\            );
    \\            if (prev + gsum < prev) {
    \\                atomic_fetch_add_explicit(
    \\                    &generated_count[1], 1u, memory_order_relaxed
    \\                );
    \\            }
    \\        }
    \\        tg_base = (staged > 0u)
    \\            ? atomic_fetch_add_explicit(out_count, staged, memory_order_relaxed)
    \\            : 0u;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (u32 i = lid; i < staged; i += tg_size) {
    \\        u32 dst = tg_base + i;
    \\        if (dst < params.frontier_out_cap) {
    \\            frontier_out[dst] = tg_stage[i];
    \\        } else {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\                tg_stage[i], word_zero(), 0xFFFFFFFFu);
    \\        }
    \\    }
    \\}
    \\
;

const k_flush_cuda =
    \\    if (local_gen > 0u) atomicAdd(&tg_gen, local_gen);
    \\    __syncthreads();
    \\    u32 staged = tg_count;
    \\    if (staged > TTLA_TG_STAGE_CAP) staged = TTLA_TG_STAGE_CAP;
    \\    if (lid == 0u) {
    \\        if (tg_gen > 0u) atomicAdd(generated_count, (unsigned long long)tg_gen);
    \\        tg_base = (staged > 0u) ? atomicAdd(out_count, staged) : 0u;
    \\    }
    \\    __syncthreads();
    \\    for (u32 i = lid; i < staged; i += tg_size) {
    \\        u32 dst = tg_base + i;
    \\        if (dst < params.frontier_out_cap) {
    \\            frontier_out[dst] = tg_stage[i];
    \\        } else {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\                tg_stage[i], word_zero(), 0xFFFFFFFFu);
    \\        }
    \\    }
    \\}
    \\
;

const k_cand_body_prefix =
    \\    local_gen += 1u; local_emitted += 1u;
    \\    int imp_rc = check_implied_actions(cur, nxt);
    \\    if (imp_rc < 0) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_BAIL,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\        return;
    \\    }
    \\    if (imp_rc == 0) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_IMP_ACT,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\        return;
    \\    }
    \\    if (word_eql(nxt, cur)) return;
    \\    u32 fail_inv = 0u;
    \\    int con_rc = check_constraints(nxt);
    \\    if (con_rc < 0) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_BAIL,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\        return;
    \\    }
    \\    if (con_rc == 0) {
    \\        int inv_rc = check_all_invariants(nxt, inv_mask, fail_inv);
    \\        if (inv_rc < 0) {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_BAIL,
    \\                nxt, cur, 0xFFFFFFFFu);
    \\        } else if (inv_rc == 0) {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_INVARIANT,
    \\                nxt, cur, fail_inv);
    \\        }
    \\        return;
    \\    }
    \\    StateWord key = canonicalize_key(nxt);
    \\    int ins = visited_insert(
    \\        visited_primary, visited_slots, key, params.table_mask, params.max_probe
    \\    );
    \\    if (ins < 0) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_TAB_FULL,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\        return;
    \\    }
    \\    if (ins == 0) return;
    \\    int inv_rc = check_all_invariants(nxt, inv_mask, fail_inv);
    \\    if (inv_rc < 0) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_BAIL,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\        return;
    \\    }
    \\    if (inv_rc == 0) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_INVARIANT,
    \\            nxt, cur, fail_inv);
    \\        return;
    \\    }
    \\
;

const k_cand_stage_msl =
    \\    if (atomic_load_explicit(tg_count, memory_order_relaxed) < TTLA_TG_STAGE_CAP) {
    \\        u32 pos = simd_alloc_tg(tg_count);
    \\        if (pos < TTLA_TG_STAGE_CAP) {
    \\            tg_stage[pos] = nxt;
    \\            return;
    \\        }
    \\    }
    \\    u32 gpos = simd_alloc_dev(out_count);
    \\    if (gpos < params.frontier_out_cap) frontier_out[gpos] = nxt;
    \\    else record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\        nxt, cur, 0xFFFFFFFFu);
    \\}
    \\
    \\
;

const k_cand_stage_cuda =
    \\    u32 pos = atomicAdd(tg_count, 1u);
    \\    if (pos < TTLA_TG_STAGE_CAP) {
    \\        tg_stage[pos] = nxt;
    \\    } else {
    \\        u32 gpos = atomicAdd(out_count, 1u);
    \\        if (gpos < params.frontier_out_cap) frontier_out[gpos] = nxt;
    \\        else record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\    }
    \\}
    \\
    \\
;

const k_msl_wide_commit =
    \\struct CommitParams {
    \\    u32 active_len;
    \\    u32 frontier_out_cap;
    \\    u32 table_mask;
    \\    u32 max_probe;
    \\    u32 use_active;
    \\    u32 _pad0;
    \\};
    \\
    \\struct CommitIndirectState {
    \\    u32 tg_x;
    \\    u32 tg_y;
    \\    u32 tg_z;
    \\    u32 active_len;
    \\    u32 use_active;
    \\    u32 rounds_done;
    \\    u32 tg_size;
    \\    u32 _pad0;
    \\};
    \\
    \\static inline void commit_claim_one(
    \\    u32 active_len, u32 use_active, constant CommitParams& params,
    \\    const device StateWord* cand, device u32* cand_slot,
    \\    const device u32* active_in, device atomic_uint* violation_flag,
    \\    device ViolationRecord* violation_out, device atomic_uint* tags,
    \\    device StateWord* slots, uint gid
    \\) {
    \\    if (gid >= active_len) return;
    \\    u32 idx = (use_active != 0u) ? active_in[gid] : gid;
    \\    StateWord st = cand[idx];
    \\    StateWord key = canonicalize_key(st);
    \\    u64 mix = mix_word(key);
    \\    u32 ready = fp30_tag(mix) | 2u;
    \\    u32 claim = (idx << 1u) | 1u;
    \\    u32 slot = (use_active != 0u)
    \\        ? cand_slot[idx]
    \\        : ((u32)(mix ^ (mix >> 32)) & params.table_mask);
    \\    u32 limit = (params.max_probe <= params.table_mask)
    \\        ? params.max_probe : (params.table_mask + 1u);
    \\    for (u32 p = 0u; p < limit; ++p) {
    \\        u32 cur = atomic_load_explicit(&tags[slot], memory_order_relaxed);
    \\        if (cur == 0u) {
    \\            u32 exp = 0u; u32 tries = 0u;
    \\            while (exp == 0u && tries < 65536u) {
    \\                if (atomic_compare_exchange_weak_explicit(&tags[slot], &exp,
    \\                        claim, memory_order_relaxed, memory_order_relaxed)) {
    \\                    store_slot_msl(slots, slot, key);
    \\                    cand_slot[idx] = slot;
    \\                    return;
    \\                }
    \\                ++tries;
    \\            }
    \\            if (exp == 0u) {
    \\                cand_slot[idx] = 0xFFFFFFFFu;
    \\                record_violation(violation_flag, violation_out, TTLA_VIOL_TAB_FULL,
    \\                    st, word_zero(), 0xFFFFFFFFu);
    \\                return;
    \\            }
    \\            cur = exp;
    \\        }
    \\        if ((cur & 1u) != 0u) { cand_slot[idx] = slot; return; }
    \\        if (cur == ready && eql_slot_msl(slots, slot, key)) {
    \\            cand_slot[idx] = 0xFFFFFFFFu;
    \\            return;
    \\        }
    \\        slot = (slot + 1u) & params.table_mask;
    \\    }
    \\    cand_slot[idx] = 0xFFFFFFFFu;
    \\    record_violation(violation_flag, violation_out, TTLA_VIOL_TAB_FULL,
    \\        st, word_zero(), 0xFFFFFFFFu);
    \\}
    \\
    \\static inline void commit_finalize_one(
    \\    u32 active_len, u32 use_active, constant CommitParams& params,
    \\    const device StateWord* cand, device u32* cand_slot,
    \\    const device u32* active_in, device u32* active_out,
    \\    device atomic_uint* residual_count, device StateWord* frontier_out,
    \\    device atomic_uint* out_count, device atomic_uint* violation_flag,
    \\    device ViolationRecord* violation_out, device atomic_uint* tags,
    \\    const device StateWord* slots, uint gid
    \\) {
    \\    bool is_winner = false;
    \\    bool is_residual = false;
    \\    u32 idx = 0u;
    \\    StateWord st = word_zero();
    \\    if (gid < active_len) {
    \\        idx = (use_active != 0u) ? active_in[gid] : gid;
    \\        u32 slot = cand_slot[idx];
    \\        if (slot != 0xFFFFFFFFu) {
    \\            st = cand[idx];
    \\            StateWord key = canonicalize_key(st);
    \\            u32 claim = (idx << 1u) | 1u;
    \\            u32 cur = atomic_load_explicit(&tags[slot], memory_order_relaxed);
    \\            if (cur == claim) {
    \\                u64 mix = mix_word(key);
    \\                u32 ready = fp30_tag(mix) | 2u;
    \\                atomic_store_explicit(&tags[slot], ready, memory_order_relaxed);
    \\                is_winner = true;
    \\            } else if (!eql_slot_msl(slots, slot, key)) {
    \\                cand_slot[idx] = (slot + 1u) & params.table_mask;
    \\                is_residual = true;
    \\            }
    \\        }
    \\    }
    \\    u64 w_mask = (u64)(simd_vote::vote_t)simd_ballot(is_winner);
    \\    u32 w_total = popcnt64(w_mask);
    \\    if (w_total > 0u) {
    \\        u32 w_rank = simd_prefix_exclusive_sum(is_winner ? 1u : 0u);
    \\        u32 w_base = 0u;
    \\        if (simd_is_first()) {
    \\            w_base = atomic_fetch_add_explicit(out_count, w_total, memory_order_relaxed);
    \\        }
    \\        w_base = simd_broadcast_first(w_base);
    \\        if (is_winner) {
    \\            u32 dst = w_base + w_rank;
    \\            if (dst < params.frontier_out_cap) {
    \\                frontier_out[dst] = st;
    \\            } else {
    \\                record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\                    st, word_zero(), 0xFFFFFFFFu);
    \\            }
    \\        }
    \\    }
    \\    u64 r_mask = (u64)(simd_vote::vote_t)simd_ballot(is_residual);
    \\    u32 r_total = popcnt64(r_mask);
    \\    if (r_total > 0u) {
    \\        u32 r_rank = simd_prefix_exclusive_sum(is_residual ? 1u : 0u);
    \\        u32 r_base = 0u;
    \\        if (simd_is_first()) {
    \\            r_base = atomic_fetch_add_explicit(
    \\                residual_count, r_total, memory_order_relaxed);
    \\        }
    \\        r_base = simd_broadcast_first(r_base);
    \\        if (is_residual) active_out[r_base + r_rank] = idx;
    \\    }
    \\}
    \\
    \\kernel void commit_claim_indirect(
    \\    constant CommitParams& params [[buffer(0)]],
    \\    const device StateWord* cand [[buffer(1)]],
    \\    device u32* cand_slot [[buffer(2)]],
    \\    const device u32* active_in [[buffer(3)]],
    \\    device u32* active_out [[buffer(4)]],
    \\    device atomic_uint* residual_count [[buffer(5)]],
    \\    device StateWord* frontier_out [[buffer(6)]],
    \\    device atomic_uint* out_count [[buffer(7)]],
    \\    device atomic_uint* violation_flag [[buffer(8)]],
    \\    device ViolationRecord* violation_out [[buffer(9)]],
    \\    device atomic_uint* tags [[buffer(10)]],
    \\    device StateWord* slots [[buffer(11)]],
    \\    const device CommitIndirectState* ind [[buffer(12)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    (void)active_out; (void)residual_count; (void)frontier_out; (void)out_count;
    \\    commit_claim_one(ind->active_len, ind->use_active, params, cand, cand_slot,
    \\        active_in, violation_flag, violation_out, tags, slots, gid);
    \\}
    \\
    \\kernel void commit_finalize_indirect(
    \\    constant CommitParams& params [[buffer(0)]],
    \\    const device StateWord* cand [[buffer(1)]],
    \\    device u32* cand_slot [[buffer(2)]],
    \\    const device u32* active_in [[buffer(3)]],
    \\    device u32* active_out [[buffer(4)]],
    \\    device atomic_uint* residual_count [[buffer(5)]],
    \\    device StateWord* frontier_out [[buffer(6)]],
    \\    device atomic_uint* out_count [[buffer(7)]],
    \\    device atomic_uint* violation_flag [[buffer(8)]],
    \\    device ViolationRecord* violation_out [[buffer(9)]],
    \\    device atomic_uint* tags [[buffer(10)]],
    \\    const device StateWord* slots [[buffer(11)]],
    \\    const device CommitIndirectState* ind [[buffer(12)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    commit_finalize_one(ind->active_len, ind->use_active, params, cand, cand_slot,
    \\        active_in, active_out, residual_count, frontier_out, out_count, violation_flag,
    \\        violation_out, tags, slots, gid);
    \\}
    \\
    \\kernel void commit_step_indirect(
    \\    device atomic_uint* residual_count [[buffer(5)]],
    \\    const device atomic_uint* violation_flag [[buffer(8)]],
    \\    device CommitIndirectState* st [[buffer(12)]]
    \\) {
    \\    if (st->active_len == 0u) return;
    \\    st->rounds_done += 1u;
    \\    u32 v = atomic_load_explicit(violation_flag, memory_order_relaxed);
    \\    u32 next_len = (v == 0u)
    \\        ? atomic_load_explicit(residual_count, memory_order_relaxed)
    \\        : 0u;
    \\    atomic_store_explicit(residual_count, 0u, memory_order_relaxed);
    \\    st->active_len = next_len;
    \\    st->use_active = 1u;
    \\    u32 tg = st->tg_size;
    \\    st->tg_x = (next_len > 0u) ? ((next_len - 1u) / tg + 1u) : 0u;
    \\}
    \\
    \\
;

const k_msl_bfs_indirect =
    \\struct BfsIndirectState {
    \\    u32 tg_x;
    \\    u32 tg_y;
    \\    u32 tg_z;
    \\    u32 frontier_in_len;
    \\    u32 waves_done;
    \\    u32 peak_frontier;
    \\    u32 tg_size;
    \\    u32 grow_thresh;
    \\    u32 table_grow_lo;
    \\    u32 table_grow_hi;
    \\    u32 distinct_lo;
    \\    u32 distinct_hi;
    \\};
    \\
    \\kernel void bfs_step_indirect(
    \\    constant BfsParams& params [[buffer(0)]],
    \\    const device StateWord* frontier_in [[buffer(1)]],
    \\    device StateWord* frontier_out [[buffer(2)]],
    \\    device atomic_uint* out_count [[buffer(3)]],
    \\    device atomic_uint* generated_count [[buffer(4)]],
    \\    device atomic_uint* violation_flag [[buffer(5)]],
    \\    device ViolationRecord* violation_out [[buffer(6)]],
    \\    device atomic_uint* visited_primary [[buffer(7)]],
    \\    const device StateWord* visited_slots [[buffer(8)]],
    \\    const device BfsIndirectState* ind [[buffer(9)]],
    \\    uint gid [[thread_position_in_grid]],
    \\    uint lid [[thread_position_in_threadgroup]],
    \\    uint tg_size [[threads_per_threadgroup]]
    \\) {
    \\    threadgroup StateWord tg_stage[TTLA_TG_STAGE_CAP];
    \\    threadgroup atomic_uint tg_count;
    \\    threadgroup atomic_uint tg_gen;
    \\    threadgroup u32 tg_base;
    \\    bfs_step_impl(ind->frontier_in_len, params, frontier_in, frontier_out, out_count,
    \\        generated_count, violation_flag, violation_out, visited_primary, visited_slots,
    \\        tg_stage, tg_count, tg_gen, tg_base, gid, lid, tg_size);
    \\}
    \\
    \\kernel void bfs_advance_indirect(
    \\    constant BfsParams& params [[buffer(0)]],
    \\    device atomic_uint* out_count [[buffer(3)]],
    \\    const device atomic_uint* violation_flag [[buffer(5)]],
    \\    device BfsIndirectState* st [[buffer(9)]]
    \\) {
    \\    if (st->frontier_in_len == 0u || st->tg_x == 0u) return;
    \\    st->waves_done += 1u;
    \\    if (st->frontier_in_len > st->peak_frontier) {
    \\        st->peak_frontier = st->frontier_in_len;
    \\    }
    \\    u32 next_len = atomic_load_explicit(out_count, memory_order_relaxed);
    \\    u32 add = (next_len < params.frontier_out_cap) ? next_len : params.frontier_out_cap;
    \\    u64 dist = ((u64)st->distinct_hi << 32u) | (u64)st->distinct_lo;
    \\    dist += (u64)add;
    \\    st->distinct_lo = (u32)dist;
    \\    st->distinct_hi = (u32)(dist >> 32u);
    \\    u32 v = atomic_load_explicit(violation_flag, memory_order_relaxed);
    \\    if (v != 0u) {
    \\        st->frontier_in_len = 0u;
    \\        st->tg_x = 0u;
    \\        return;
    \\    }
    \\    st->frontier_in_len = next_len;
    \\    if (next_len == 0u) {
    \\        st->tg_x = 0u;
    \\        return;
    \\    }
    \\    u64 tgrow = ((u64)st->table_grow_hi << 32u) | (u64)st->table_grow_lo;
    \\    if (next_len >= st->grow_thresh || dist >= tgrow) {
    \\        st->tg_x = 0u;
    \\        return;
    \\    }
    \\    atomic_store_explicit(out_count, 0u, memory_order_relaxed);
    \\    u32 tg = st->tg_size;
    \\    st->tg_x = (next_len - 1u) / tg + 1u;
    \\}
    \\
    \\
;

/// Parallel visited-table growth: one thread per old slot re-inserts its exact key into the
/// zero-filled (blit) new table. Keys are unique, so claiming an empty slot is sufficient;
/// `counters[0]` counts moved keys and `counters[1]` probe exhaustion (host verifies both).
const k_msl_rehash_params =
    \\struct RehashParams {
    \\    u32 old_cap;
    \\    u32 new_mask;
    \\    u32 max_probe;
    \\    u32 _pad0;
    \\};
    \\
    \\
;

const k_msl_rehash_exact =
    \\kernel void rehash_table(
    \\    constant RehashParams& params [[buffer(0)]],
    \\    const device u32* old_primary [[buffer(1)]],
    \\    const device u32* old_slots [[buffer(2)]],
    \\    device atomic_uint* new_primary [[buffer(3)]],
    \\    device atomic_uint* new_slots [[buffer(4)]],
    \\    device atomic_uint* counters [[buffer(5)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    (void)old_slots; (void)new_slots;
    \\    bool moved = false;
    \\    bool failed = false;
    \\    if (gid < params.old_cap) {
    \\        u32 k = old_primary[gid];
    \\        if (k != 0xFFFFFFFFu) {
    \\            u32 slot = hash_word((StateWord)k) & params.new_mask;
    \\            u32 limit = (params.max_probe <= params.new_mask)
    \\                ? params.max_probe : (params.new_mask + 1u);
    \\            for (u32 p = 0u; p < limit; ++p) {
    \\                u32 exp = 0xFFFFFFFFu; u32 tries = 0u;
    \\                while (exp == 0xFFFFFFFFu && tries < 65536u) {
    \\                    if (atomic_compare_exchange_weak_explicit(&new_primary[slot], &exp, k,
    \\                            memory_order_relaxed, memory_order_relaxed)) {
    \\                        moved = true;
    \\                        break;
    \\                    }
    \\                    ++tries;
    \\                }
    \\                if (moved) break;
    \\                if (exp == 0xFFFFFFFFu) break;
    \\                slot = (slot + 1u) & params.new_mask;
    \\            }
    \\            if (!moved) failed = true;
    \\        }
    \\    }
    \\    u32 m_cnt = popcnt64((u64)(simd_vote::vote_t)simd_ballot(moved));
    \\    if (m_cnt > 0u && simd_is_first()) {
    \\        atomic_fetch_add_explicit(&counters[0], m_cnt, memory_order_relaxed);
    \\    }
    \\    u32 f_cnt = popcnt64((u64)(simd_vote::vote_t)simd_ballot(failed));
    \\    if (f_cnt > 0u && simd_is_first()) {
    \\        atomic_fetch_add_explicit(&counters[1], f_cnt, memory_order_relaxed);
    \\    }
    \\}
    \\
    \\
;

const k_msl_rehash_wide =
    \\kernel void rehash_table(
    \\    constant RehashParams& params [[buffer(0)]],
    \\    const device u32* old_primary [[buffer(1)]],
    \\    const device StateWord* old_slots [[buffer(2)]],
    \\    device atomic_uint* new_primary [[buffer(3)]],
    \\    device StateWord* new_slots [[buffer(4)]],
    \\    device atomic_uint* counters [[buffer(5)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    bool moved = false;
    \\    bool failed = false;
    \\    if (gid < params.old_cap) {
    \\        u32 tag = old_primary[gid];
    \\        if (tag != 0u) {
    \\            StateWord key = load_slot_msl(old_slots, gid);
    \\            u64 mix = mix_word(key);
    \\            u32 ready = fp30_tag(mix) | 2u;
    \\            if (tag != ready) {
    \\                failed = true;
    \\            } else {
    \\                u32 slot = (u32)(mix ^ (mix >> 32)) & params.new_mask;
    \\                u32 limit = (params.max_probe <= params.new_mask)
    \\                    ? params.max_probe : (params.new_mask + 1u);
    \\                for (u32 p = 0u; p < limit; ++p) {
    \\                    u32 exp = 0u; u32 tries = 0u;
    \\                    while (exp == 0u && tries < 65536u) {
    \\                        if (atomic_compare_exchange_weak_explicit(&new_primary[slot], &exp,
    \\                                ready, memory_order_relaxed, memory_order_relaxed)) {
    \\                            store_slot_msl(new_slots, slot, key);
    \\                            moved = true;
    \\                            break;
    \\                        }
    \\                        ++tries;
    \\                    }
    \\                    if (moved) break;
    \\                    if (exp == 0u) break;
    \\                    slot = (slot + 1u) & params.new_mask;
    \\                }
    \\                if (!moved) failed = true;
    \\            }
    \\        }
    \\    }
    \\    u32 m_cnt = popcnt64((u64)(simd_vote::vote_t)simd_ballot(moved));
    \\    if (m_cnt > 0u && simd_is_first()) {
    \\        atomic_fetch_add_explicit(&counters[0], m_cnt, memory_order_relaxed);
    \\    }
    \\    u32 f_cnt = popcnt64((u64)(simd_vote::vote_t)simd_ballot(failed));
    \\    if (f_cnt > 0u && simd_is_first()) {
    \\        atomic_fetch_add_explicit(&counters[1], f_cnt, memory_order_relaxed);
    \\    }
    \\}
    \\
    \\
;

// =========================================================================
// Emitter Implementation
// =========================================================================

const max_direct_ops: usize = 384;
const max_pat_opt: usize = 512;

const MaskPat = struct {
    m: WordVal,
    v: WordVal,
};

const SwarDisj = struct {
    width: u8,
    lane_lo: [8]u64,
    lane_xor: [8]u64,
    active_lanes: u8,
};

const DirectActPlan = struct {
    max_sp: u8 = 0,
    used_locs: u16 = 0,
    uses_at: bool = false,
    uses_loops: bool = false,
    uses_jumps: bool = false,
    labels: [max_direct_ops + 1]bool = @splat(false),
    sp_at: [max_direct_ops + 1]?u8 = @splat(null),
    loop_depth: [max_direct_ops]u8 = @splat(0),
    loop_mode_at: [max_direct_ops]u8 = @splat(0),
    fast_chk: [max_direct_ops]bool = @splat(false),
};

const ProgUsage = struct {
    needs_vm_eval: bool = false,
    needs_vm_act: bool = false,
    needs_vm_helpers: bool = false,
    needs_k_ops: bool = false,
    needs_k_values: bool = false,
    needs_k_patterns: bool = false,
    needs_k_seqs: bool = false,
    needs_k_fcns: bool = false,
    vm_act_has_loops: bool = false,
};

/// MSL `simd_alloc_*` helper template: (fn qualifier, name suffix, atomic address space).
const simd_alloc_fmt =
    "{s} u32 simd_alloc_{s}({s} atomic_uint* ctr) {{\n" ++
    "    u64 mask = (u64)(simd_vote::vote_t)simd_ballot(true);\n" ++
    "    u32 total = popcnt64(mask);\n" ++
    "    u32 rank = simd_prefix_exclusive_sum(1u);\n" ++
    "    u32 base = 0u;\n" ++
    "    if (simd_is_first()) {{\n" ++
    "        base = atomic_fetch_add_explicit(ctr, total, memory_order_relaxed);\n" ++
    "    }}\n" ++
    "    return simd_broadcast_first(base) + rank;\n" ++
    "}}\n\n";

/// Linear-probe loop head shared by the MSL and CUDA `visited_insert` emitters.
const probe_loop_head =
    "    u32 slot = (u32)(mix ^ (mix >> 32)) & table_mask;\n" ++
    "    u32 limit = (max_probe <= table_mask) ? max_probe : (table_mask + 1u);\n" ++
    "    for (u32 p = 0u; p < limit; ++p) {{\n";

const Emitter = struct {
    gpa: Allocator,
    buf: std.ArrayList(u8) = .empty,
    prog: *const GpuProgram,
    target: Target,
    visited_mode: gpu_ir.VisitedMode = .hash,
    usage: ProgUsage = .{},
    direct_plans: []?DirectActPlan = &.{},

    fn deinit(self: *Emitter) void {
        assert(self.buf.items.len <= self.buf.capacity);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        if (self.direct_plans.len > 0) self.gpa.free(self.direct_plans);
        self.buf.deinit(self.gpa);
    }

    fn str(self: *Emitter, text: []const u8) Allocator.Error!void {
        assert(text.len <= 1024 * 1024);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.buf.appendSlice(self.gpa, text);
    }

    fn fmt(self: *Emitter, comptime pattern: []const u8, args: anytype) Allocator.Error!void {
        assert(pattern.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.buf.print(self.gpa, pattern, args);
    }

    fn fn_qual(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl) "static inline" else "__device__ __forceinline__";
        assert(q.len > 0);
        return q;
    }

    fn const_qual(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl) "constant" else "static __constant__";
        assert(q.len > 0);
        return q;
    }

    fn thr_ref(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl) "thread " else "";
        assert(self.target != .cuda or q.len == 0);
        return q;
    }

    fn vis_param_type(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        if (self.target == .msl) {
            assert(self.target == .msl);
            return "device atomic_uint*";
        }
        const s = switch (self.prog.hash_layout.strategy) {
            .exact_u32 => "u32*",
            .exact_u64, .fp64_verify_slot => "unsigned long long*",
        };
        assert(s.len > 0);
        return s;
    }

    fn emit_word_lit(self: *Emitter, val: WordVal) Allocator.Error!void {
        const kind = self.prog.word_kind;
        assert(@backingInt(kind) <= @backingInt(WordKind.w512));
        assert(self.buf.items.len <= self.buf.capacity);
        switch (kind) {
            .w32 => try self.fmt("0x{x:0>8}u", .{@as(u32, @truncate(val[0]))}),
            .w64 => try self.fmt("0x{x:0>16}ULL", .{val[0]}),
            .w128 => try self.fmt("StateWord{{{{0x{x:0>16}ULL, 0x{x:0>16}ULL}}}}", .{
                val[0], val[1],
            }),
            .w256 => try self.fmt(
                "StateWord{{{{0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL}}}}",
                .{ val[0], val[1], val[2], val[3] },
            ),
            .w512 => try self.fmt(
                "StateWord{{{{0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL," ++
                    " 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL}}}}",
                .{ val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7] },
            ),
        }
    }

    fn emit_banner(self: *Emitter) Allocator.Error!void {
        const p = self.prog;
        assert(p.spec_name.len > 0);
        assert(p.vars.len > 0);
        try self.fmt(
            "// =========================================================================\n" ++
                "// tiger-tla (ttla) Generated GPU Bit-Packed BFS Compute Kernel\n" ++
                "// Target:   {s}\n" ++
                "// Module:   {s}\n" ++
                "// WordKind: {s} ({d} active bits / {d}-bit word, hash={s}, visited={s})\n" ++
                "// Rules:    bit={d}, delta={d}, actions={d}, invariants={d}, init={d}\n" ++
                "// State Layout:\n",
            .{
                self.target.label(),
                p.spec_name,
                @tagName(p.word_kind),
                p.total_bits,
                gpu_ir.kind_bits(p.word_kind),
                @tagName(p.hash_layout.strategy),
                @tagName(self.visited_mode),
                p.bit_rules.len,
                p.delta_rules.len,
                p.actions.len,
                p.invariants.len,
                p.init_states.len,
            },
        );
        for (p.vars) |v| {
            try self.fmt("//   {s}: bits [{d}..{d}) (width={d})\n", .{
                v.name, v.offset, v.offset + v.width, v.width,
            });
        }
        assert(self.buf.items.len > 0);
        try self.str(
            "// =========================================================================\n\n",
        );
    }

    fn emit_preamble(self: *Emitter) Allocator.Error!void {
        assert(@backingInt(self.target) <= 1);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        if (self.target == .msl) {
            try self.str("#include <metal_stdlib>\nusing namespace metal;\n\n");
        } else {
            try self.str("#include <stdint.h>\n#include <stddef.h>\n\n");
        }
        const stage_cap: u32 = switch (self.prog.word_kind) {
            .w32 => 2048,
            .w64 => 1024,
            .w128 => 512,
            .w256 => 256,
            .w512 => 128,
        };
        try self.str(k_preamble_common);
        try self.fmt("#define TTLA_TG_STAGE_CAP {d}u\n\n", .{stage_cap});
    }

    fn emit_word_type_and_ops(self: *Emitter) Allocator.Error!void {
        const kind = self.prog.word_kind;
        const fq = self.fn_qual();
        assert(@backingInt(kind) <= @backingInt(WordKind.w512));
        assert(fq.len > 0);
        const pop_expr = if (self.target == .msl) "(u32)popcount(v)" else "(u32)__popcll(v)";
        const ctz_expr = if (self.target == .msl)
            "(u32)ctz(v)"
        else
            "(u32)__ffsll((long long)v) - 1u";
        try self.fmt(
            "{s} u64 mask64(u32 w) {{ return (w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL); }}\n" ++
                "{s} u32 popcnt64(u64 v) {{ return {s}; }}\n" ++
                "{s} u32 ctz64(u64 v) {{ return {s}; }}\n" ++
                "{s} u64 mix64(u64 v) {{\n" ++
                "    u64 lo = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;\n" ++
                "    u64 hi = (lo ^ (lo >> 27)) * 0x94d049bb133111ebULL;\n" ++
                "    return hi ^ (hi >> 31);\n" ++
                "}}\n\n",
            .{ fq, fq, pop_expr, fq, ctz_expr, fq },
        );
        if (self.target == .msl) {
            try self.emit_msl_simd_helpers();
        }
        if (kind == .w32 or kind == .w64) {
            try self.emit_scalar_word_ops(kind);
        } else {
            try self.emit_wide_word_ops(kind);
        }
    }

    fn emit_msl_simd_helpers(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        assert(self.target == .msl);
        assert(fq.len > 0);
        const spaces = [_][2][]const u8{ .{ "dev", "device" }, .{ "tg", "threadgroup" } };
        inline for (spaces) |space| {
            try self.fmt(simd_alloc_fmt, .{ fq, space[0], space[1] });
        }
    }

    fn emit_scalar_word_ops(self: *Emitter, kind: WordKind) Allocator.Error!void {
        assert(kind == .w32 or kind == .w64);
        const fq = self.fn_qual();
        assert(fq.len > 0);
        const ty = if (kind == .w32) "u32" else "u64";
        const empty_lit = if (kind == .w32) "0xFFFFFFFFu" else "0xFFFFFFFFFFFFFFFFULL";
        try self.fmt(
            "typedef {s} StateWord;\n\n" ++
                "{s} StateWord word_zero() {{ return (StateWord)0; }}\n" ++
                "{s} StateWord word_empty() {{ return {s}; }}\n" ++
                "{s} bool word_eql(StateWord a, StateWord b) {{ return a == b; }}\n" ++
                "{s} bool word_lt(StateWord a, StateWord b) {{ return a < b; }}\n" ++
                "{s} StateWord word_and(StateWord a, StateWord b) {{ return a & b; }}\n" ++
                "{s} StateWord word_or(StateWord a, StateWord b) {{ return a | b; }}\n" ++
                "{s} StateWord word_not(StateWord a) {{ return ~a; }}\n" ++
                "{s} u64 get_field(StateWord v, u32 off, u32 w) {{\n" ++
                "    return (w == 0u) ? 0ULL : (((u64)v >> off) & mask64(w));\n" ++
                "}}\n" ++
                "{s} StateWord set_field(StateWord v, u32 off, u32 w, u64 raw) {{\n" ++
                "    if (w == 0u) return v;\n" ++
                "    StateWord m = (StateWord)mask64(w) << off;\n" ++
                "    return (v & ~m) | (((StateWord)raw << off) & m);\n" ++
                "}}\n" ++
                "{s} bool test_bit(StateWord v, u32 b) {{\n" ++
                "    return (((u64)v >> b) & 1ULL) != 0ULL;\n" ++
                "}}\n" ++
                "{s} StateWord set_bit(StateWord v, u32 b) {{\n" ++
                "    return v | ((StateWord)1 << b);\n" ++
                "}}\n" ++
                "{s} StateWord clear_bit(StateWord v, u32 b) {{\n" ++
                "    return v & ~((StateWord)1 << b);\n" ++
                "}}\n" ++
                "{s} u32 word_popcount(StateWord v, StateWord m) {{\n" ++
                "    return popcnt64((u64)(v & m));\n" ++
                "}}\n" ++
                "{s} u64 mix_word(StateWord v) {{ return mix64((u64)v); }}\n" ++
                "{s} u32 hash_word(StateWord v) {{\n" ++
                "    u64 m = mix_word(v); return (u32)(m ^ (m >> 32));\n" ++
                "}}\n\n",
            .{ ty, fq, fq, empty_lit, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq },
        );
    }

    fn emit_wide_word_ops(self: *Emitter, kind: WordKind) Allocator.Error!void {
        const lanes = gpu_ir.kind_lanes(kind);
        assert(lanes == 2 or lanes == 4 or lanes == 8);
        const fq = self.fn_qual();
        assert(fq.len > 0);
        try self.fmt(
            "struct StateWord {{ u64 w[{d}]; }};\n\n" ++
                "{s} StateWord word_zero() {{\n" ++
                "    StateWord r; for (u32 i = 0u; i < {d}u; ++i) r.w[i] = 0ULL; return r;\n" ++
                "}}\n" ++
                "{s} StateWord word_empty() {{\n" ++
                "    StateWord r; for (u32 i = 0u; i < {d}u; ++i) r.w[i] = ~0ULL; return r;\n" ++
                "}}\n" ++
                "{s} bool word_eql(StateWord a, StateWord b) {{\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) if (a.w[i] != b.w[i]) return false;\n" ++
                "    return true;\n" ++
                "}}\n" ++
                "{s} bool word_lt(StateWord a, StateWord b) {{\n" ++
                "    for (int i = {d} - 1; i >= 0; --i)\n" ++
                "        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];\n" ++
                "    return false;\n" ++
                "}}\n" ++
                "{s} StateWord word_and(StateWord a, StateWord b) {{\n" ++
                "    StateWord r;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) r.w[i] = a.w[i] & b.w[i];\n" ++
                "    return r;\n" ++
                "}}\n" ++
                "{s} StateWord word_or(StateWord a, StateWord b) {{\n" ++
                "    StateWord r;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) r.w[i] = a.w[i] | b.w[i];\n" ++
                "    return r;\n" ++
                "}}\n" ++
                "{s} StateWord word_not(StateWord a) {{\n" ++
                "    StateWord r; for (u32 i = 0u; i < {d}u; ++i) r.w[i] = ~a.w[i]; return r;\n" ++
                "}}\n",
            .{ lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes },
        );
        try self.emit_wide_field_ops(lanes);
    }

    fn emit_wide_field_ops(self: *Emitter, lanes: u8) Allocator.Error!void {
        const fq = self.fn_qual();
        assert(lanes == 2 or lanes == 4 or lanes == 8);
        assert(fq.len > 0);
        try self.fmt(
            "{s} u64 get_field(StateWord v, u32 off, u32 w) {{\n" ++
                "    if (w == 0u) return 0ULL;\n" ++
                "    u32 lane = off >> 6u; u32 sh = off & 63u;\n" ++
                "    u64 raw = v.w[lane] >> sh;\n" ++
                "    if (sh + w > 64u) raw |= v.w[lane + 1u] << (64u - sh);\n" ++
                "    return raw & mask64(w);\n" ++
                "}}\n" ++
                "{s} StateWord set_field(StateWord v, u32 off, u32 w, u64 raw) {{\n" ++
                "    if (w == 0u) return v;\n" ++
                "    u32 lane = off >> 6u; u32 sh = off & 63u;\n" ++
                "    u64 m = mask64(w); u64 rv = raw & m;\n" ++
                "    v.w[lane] = (v.w[lane] & ~(m << sh)) | (rv << sh);\n" ++
                "    if (sh + w > 64u) {{\n" ++
                "        u32 rem = 64u - sh; u64 hm = mask64(w - rem);\n" ++
                "        v.w[lane + 1u] = (v.w[lane + 1u] & ~hm) | ((rv >> rem) & hm);\n" ++
                "    }}\n" ++
                "    return v;\n" ++
                "}}\n" ++
                "{s} bool test_bit(StateWord v, u32 b) {{\n" ++
                "    return get_field(v, b, 1u) != 0ULL;\n" ++
                "}}\n" ++
                "{s} StateWord set_bit(StateWord v, u32 b) {{\n" ++
                "    return set_field(v, b, 1u, 1ULL);\n" ++
                "}}\n" ++
                "{s} StateWord clear_bit(StateWord v, u32 b) {{\n" ++
                "    return set_field(v, b, 1u, 0ULL);\n" ++
                "}}\n" ++
                "{s} u32 word_popcount(StateWord v, StateWord m) {{\n" ++
                "    u32 c = 0u;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) c += popcnt64(v.w[i] & m.w[i]);\n" ++
                "    return c;\n" ++
                "}}\n" ++
                "{s} u64 mix_word(StateWord v) {{\n" ++
                "    u64 h = 0x9e3779b97f4a7c15ULL;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) h = mix64(h ^ v.w[i]);\n" ++
                "    return h;\n" ++
                "}}\n" ++
                "{s} u32 hash_word(StateWord v) {{\n" ++
                "    u64 m = mix_word(v); return (u32)(m ^ (m >> 32));\n" ++
                "}}\n\n",
            .{ fq, fq, fq, fq, fq, fq, lanes, fq, lanes, fq },
        );
    }

    fn emit_structs_and_hash_table(self: *Emitter) Allocator.Error!void {
        const strat = self.prog.hash_layout.strategy;
        assert(@backingInt(strat) <= @backingInt(gpu_ir.HashStrategy.fp64_verify_slot));
        assert(self.buf.items.len > 0);
        try self.str(k_structs_common);
        try self.emit_violation_recorder();
        if (self.visited_mode == .dense_bitmap) {
            try self.emit_hash_dense();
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

    fn emit_violation_recorder(self: *Emitter) Allocator.Error!void {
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

    fn emit_hash_exact(self: *Emitter, is_u32: bool) Allocator.Error!void {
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
    fn emit_hash_dense(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const bits = self.prog.total_bits;
        assert(gpu_ir.dense_visited_eligible(self.prog));
        assert(bits >= 1 and bits <= gpu_ir.dense_visited_max_bits);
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

    fn emit_hash_wide(self: *Emitter) Allocator.Error!void {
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

    fn emit_msl_slot_helpers(self: *Emitter) Allocator.Error!void {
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
    fn emit_msl_load_slot(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const kind = self.prog.word_kind;
        assert(self.target == .msl and kind != .w32);
        assert(fq.len > 0);
        try self.fmt(
            "{s} StateWord load_slot_msl(const device StateWord* slots, u32 slot) {{\n" ++
                "    return slots[slot];\n" ++
                "}}\n\n",
            .{fq},
        );
    }

    fn emit_hash_wide_msl(self: *Emitter) Allocator.Error!void {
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

    fn emit_cuda_slot_helpers(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const lanes = gpu_ir.kind_lanes(self.prog.word_kind);
        assert(self.target == .cuda);
        assert(lanes == 2 or lanes == 4 or lanes == 8);
        try self.fmt(
            "{s} void store_slot_cuda(StateWord* slots, u32 slot, StateWord k) {{\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
                "        atomicExch((unsigned long long*)&slots[slot].w[i],\n" ++
                "            (unsigned long long)k.w[i]);\n" ++
                "    }}\n" ++
                "}}\n" ++
                "{s} bool eql_slot_cuda(StateWord* slots, u32 slot, StateWord k) {{\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
                "        u64 cur = (u64)atomicAdd(\n" ++
                "            (unsigned long long*)&slots[slot].w[i], 0ULL);\n" ++
                "        if (cur != k.w[i]) return false;\n" ++
                "    }}\n" ++
                "    return true;\n" ++
                "}}\n\n",
            .{ fq, lanes, fq, lanes },
        );
    }

    fn emit_hash_wide_cuda(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        assert(self.target == .cuda);
        assert(fq.len > 0);
        try self.emit_cuda_slot_helpers();
        try self.fmt(
            "{s} int visited_insert(\n" ++
                "    unsigned long long* tags, StateWord* slots,\n" ++
                "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                ") {{\n" ++
                "    u64 mix = mix_word(key); u64 fp = fp62_tag(mix);\n" ++
                "    unsigned long long writing = (unsigned long long)(fp | 1ULL);\n" ++
                "    unsigned long long ready = (unsigned long long)(fp | 2ULL);\n" ++
                probe_loop_head ++
                "        unsigned long long cur = atomicAdd(&tags[slot], 0ULL);\n" ++
                "        if (cur == 0ULL) {{\n" ++
                "            unsigned long long old = atomicCAS(&tags[slot], 0ULL, writing);\n" ++
                "            if (old == 0ULL) {{\n" ++
                "                store_slot_cuda(slots, slot, key);\n" ++
                "                __threadfence();\n" ++
                "                atomicExch(&tags[slot], ready);\n" ++
                "                return 1;\n" ++
                "            }}\n" ++
                "            cur = old;\n" ++
                "        }}\n" ++
                "        if ((((u64)cur) & ~3ULL) == fp) {{\n" ++
                "            for (u32 sp = 0u; sp < 4096u && (cur & 3ULL) == 1ULL; ++sp)\n" ++
                "                cur = atomicAdd(&tags[slot], 0ULL);\n" ++
                "            if ((cur & 3ULL) == 1ULL) return -1;\n" ++
                "            __threadfence();\n" ++
                "            if (cur == ready && eql_slot_cuda(slots, slot, key)) return 0;\n" ++
                "        }}\n" ++
                "        slot = (slot + 1u) & table_mask;\n" ++
                "    }}\n" ++
                "    return -1;\n" ++
                "}}\n\n",
            .{fq},
        );
    }

    fn emit_model_constants(self: *Emitter) Allocator.Error!void {
        const p = self.prog;
        const cq = self.const_qual();
        assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
        assert(cq.len > 0);
        const sq = if (self.target == .msl) "constant" else "static constexpr";
        try self.fmt(
            "{s} u32 K_TOTAL_BITS = {d}u;\n" ++
                "{s} u64 K_REQUIRED_ASSIGNMENTS = 0x{x:0>16}ULL;\n" ++
                "{s} u32 K_NUM_INVARIANTS = {d}u;\n" ++
                "{s} bool K_TRUSTED_DOMAINS = {s};\n",
            .{
                sq,
                p.total_bits,
                sq,
                p.required_assignments,
                sq,
                p.invariants.len,
                sq,
                if (p.trusted_domains) "true" else "false",
            },
        );
        try self.fmt("{s} StateWord K_STATE_MASK = ", .{cq});
        try self.emit_word_lit(p.state_mask);
        try self.str(";\n\n");
        if (self.usage.needs_k_values) try self.emit_u64_table("K_VALUES", p.values);
        try self.emit_u64_table("K_REJECT_BITS", p.reject_bits);
        if (self.usage.needs_k_patterns) {
            try self.emit_word_table("K_PATTERN_MASKS", p.pattern_masks);
            try self.emit_word_table("K_PATTERN_VALUES", p.pattern_values);
        }
        if (self.usage.needs_k_seqs) try self.emit_seq_table();
        if (self.usage.needs_k_fcns) try self.emit_fcn_table();
        try self.emit_bit_rule_tables();
        try self.emit_pop_grid_table();
        if (self.usage.needs_k_ops and p.ops.len > 0) try self.emit_bytecode_table();
    }

    fn emit_u64_table(self: *Emitter, name: []const u8, items: []const u64) Allocator.Error!void {
        assert(name.len > 0);
        if (items.len == 0) return;
        const cq = self.const_qual();
        assert(cq.len > 0);
        try self.fmt("{s} u64 {s}[{d}] = {{\n", .{ cq, name, items.len });
        for (items, 0..) |v, i| {
            if (i % 4 == 0) try self.str("    ");
            try self.fmt("0x{x:0>16}ULL", .{v});
            if (i + 1 < items.len) try self.str(", ");
            if (i % 4 == 3 or i + 1 == items.len) try self.str("\n");
        }
        try self.str("};\n\n");
    }

    fn emit_word_table(
        self: *Emitter,
        name: []const u8,
        items: []const WordVal,
    ) Allocator.Error!void {
        assert(name.len > 0);
        if (items.len == 0) return;
        const cq = self.const_qual();
        assert(cq.len > 0);
        try self.fmt("{s} StateWord {s}[{d}] = {{\n", .{ cq, name, items.len });
        for (items, 0..) |v, i| {
            try self.str("    ");
            try self.emit_word_lit(v);
            try self.str(if (i + 1 < items.len) ",\n" else "\n");
        }
        try self.str("};\n\n");
    }

    fn emit_seq_table(self: *Emitter) Allocator.Error!void {
        const seqs = self.prog.sequences;
        if (seqs.len == 0) return;
        const cq = self.const_qual();
        assert(cq.len > 0);
        assert(seqs.len <= std.math.maxInt(u32));
        try self.str(
            "struct SeqSpec { u16 len_off; u8 len_w; u8 elem_w; u16 first_off; u16 cap;\n" ++
                "    u16 stride; u16 len_max; u8 has_base; u8 _p0; u16 _p1;\n" ++
                "    i32 int_base; u32 _p2; u64 max_code; u64 assign_mask; };\n",
        );
        try self.fmt("{s} SeqSpec K_SEQUENCES[{d}] = {{\n", .{ cq, seqs.len });
        for (seqs, 0..) |s, i| {
            const stride = if (s.stride == 0) s.first.width else s.stride;
            const lmax: u16 = @intCast(@min(s.len.max_code, @as(u64, s.capacity)));
            var amask: u64 = 0;
            if (s.len.assignment) |slot| amask |= @as(u64, 1) << slot;
            if (s.first.assignment) |slot| amask |= @as(u64, 1) << slot;
            try self.fmt(
                "    {{{d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, " ++
                    "0u, 0u, {d}, 0u, 0x{x}ULL, 0x{x}ULL}}",
                .{
                    s.len.offset,
                    s.len.width,
                    s.first.width,
                    s.first.offset,
                    s.capacity,
                    stride,
                    lmax,
                    @as(u8, @intFromBool(s.first.int_base != null)),
                    s.first.int_base orelse 0,
                    s.first.max_code,
                    amask,
                },
            );
            try self.str(if (i + 1 < seqs.len) ",\n" else "\n");
        }
        try self.str("};\n\n");
    }

    fn emit_fcn_table(self: *Emitter) Allocator.Error!void {
        const fcns = self.prog.functions;
        if (fcns.len == 0) return;
        const cq = self.const_qual();
        assert(cq.len > 0);
        assert(fcns.len <= std.math.maxInt(u32));
        try self.str(
            "struct FcnSpec { u16 first_off; u8 elem_w; u8 has_keys; u16 stride;\n" ++
                "    u8 has_base; u8 has_assign; u8 assign_slot; u8 _p; u32 count;\n" ++
                "    u32 keys_start; i32 key_base; i32 elem_base; u64 max_code; };\n",
        );
        try self.fmt("{s} FcnSpec K_FUNCTIONS[{d}] = {{\n", .{ cq, fcns.len });
        for (fcns, 0..) |f, i| {
            const stride = if (f.stride == 0) f.first.width else f.stride;
            try self.fmt(
                "    {{{d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, 0u, " ++
                    "{d}u, {d}u, {d}, {d}, 0x{x}ULL}}",
                .{
                    f.first.offset,
                    f.first.width,
                    @as(u8, @intFromBool(f.keys != null)),
                    stride,
                    @as(u8, @intFromBool(f.first.int_base != null)),
                    @as(u8, @intFromBool(f.first.assignment != null)),
                    f.first.assignment orelse 0,
                    f.count,
                    if (f.keys) |kr| kr.start else 0,
                    f.key_base,
                    f.first.int_base orelse 0,
                    f.first.max_code,
                },
            );
            try self.str(if (i + 1 < fcns.len) ",\n" else "\n");
        }
        try self.str("};\n\n");
    }

    fn emit_bit_rule_tables(self: *Emitter) Allocator.Error!void {
        const rules = self.prog.bit_rules;
        if (rules.len == 0) return;
        const cq = self.const_qual();
        assert(cq.len > 0);
        assert(rules.len <= std.math.maxInt(u32));
        try self.str(
            "struct BitRuleSpec { StateWord gmask; StateWord gval; StateWord wkeep;\n" ++
                "    StateWord wset; u64 inv_mask; u32 action_id; u32 _pad; };\n",
        );
        try self.fmt("{s} BitRuleSpec K_BIT_RULES[{d}] = {{\n", .{ cq, rules.len });
        for (rules, 0..) |r, i| {
            try self.str("    {");
            try self.emit_word_lit(r.guard_mask);
            try self.str(", ");
            try self.emit_word_lit(r.guard_val);
            try self.str(", ");
            try self.emit_word_lit(r.write_keep);
            try self.str(", ");
            try self.emit_word_lit(r.write_set);
            try self.fmt(", 0x{x:0>16}ULL, {d}u, 0u}}", .{ r.check_inv_mask, r.action_id });
            try self.str(if (i + 1 < rules.len) ",\n" else "\n");
        }
        try self.str("};\n\n");
    }

    fn emit_pop_grid_table(self: *Emitter) Allocator.Error!void {
        const cells = self.prog.pop_grid_cells;
        if (cells.len == 0) return;
        const cq = self.const_qual();
        assert(cq.len > 0);
        assert(cells.len <= std.math.maxInt(u32));
        try self.str(
            "struct PopCellSpec { u16 out_bit; u16 self_bit; StateWord nbr_mask;\n" ++
                "    u64 alive_lut; u64 dead_lut; };\n",
        );
        try self.fmt("{s} PopCellSpec K_POP_CELLS[{d}] = {{\n", .{ cq, cells.len });
        for (cells, 0..) |c, i| {
            try self.fmt("    {{{d}u, {d}u, ", .{ c.output_bit, c.rule.self_bit });
            try self.emit_word_lit(c.rule.nbr_mask);
            try self.fmt(
                ", 0x{x:0>16}ULL, 0x{x:0>16}ULL}}",
                .{ c.rule.alive_lut, c.rule.dead_lut },
            );
            try self.str(if (i + 1 < cells.len) ",\n" else "\n");
        }
        try self.str("};\n\n");
    }

    fn emit_bytecode_table(self: *Emitter) Allocator.Error!void {
        const ops = self.prog.ops;
        const cq = self.const_qual();
        assert(ops.len > 0);
        assert(cq.len > 0);
        try self.str(k_op_enum);
        try self.fmt("{s} GpuOpRec K_OPS[{d}] = {{\n", .{ cq, ops.len });
        for (ops, 0..) |op, i| {
            try self.emit_one_op_rec(op);
            try self.str(if (i + 1 < ops.len) ",\n" else "\n");
        }
        try self.str("};\n\n");
    }

    fn emit_field_op(
        self: *Emitter,
        tag_name: []const u8,
        flags: u8,
        f: ir.Field,
    ) Allocator.Error!void {
        assert(tag_name.len > 0);
        assert(f.width <= 64);
        const f2: u8 = flags |
            (@as(u8, @intFromBool(f.int_base != null)) << 1) |
            (@as(u8, @intFromBool(f.assignment != null)) << 2);
        try self.fmt(
            "    {{{s}, {d}u, {d}u, {d}u, {d}u, {d}, 0x{x}ULL, 0ULL, ",
            .{
                tag_name,
                f2,
                f.offset,
                @as(u32, f.width),
                @as(u32, f.assignment orelse 0),
                f.int_base orelse 0,
                f.max_code,
            },
        );
        try self.emit_word_lit(gpu_ir.word_zero);
        try self.str("}");
    }

    fn emit_simple_op(
        self: *Emitter,
        tag_name: []const u8,
        flags: u8,
        u16_a: u16,
        u32_a: u32,
        u32_b: u32,
        i32_a: i32,
        imm0: u64,
        imm1: u64,
        mask: WordVal,
    ) Allocator.Error!void {
        assert(tag_name.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.fmt(
            "    {{{s}, {d}u, {d}u, {d}u, {d}u, {d}, 0x{x}ULL, 0x{x}ULL, ",
            .{ tag_name, flags, u16_a, u32_a, u32_b, i32_a, imm0, imm1 },
        );
        try self.emit_word_lit(mask);
        try self.str("}");
    }

    fn emit_zop(self: *Emitter, tag: []const u8) Allocator.Error!void {
        assert(tag.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.emit_simple_op(tag, 0, 0, 0, 0, 0, 0, 0, gpu_ir.word_zero);
    }

    fn emit_fop(self: *Emitter, tag: []const u8, fl: u8) Allocator.Error!void {
        assert(tag.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.emit_simple_op(tag, fl, 0, 0, 0, 0, 0, 0, gpu_ir.word_zero);
    }

    fn emit_mop(self: *Emitter, tag: []const u8, m: WordVal) Allocator.Error!void {
        assert(tag.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.emit_simple_op(tag, 0, 0, 0, 0, 0, 0, 0, m);
    }

    fn emit_rop(self: *Emitter, tag: []const u8, r: ir.Range) Allocator.Error!void {
        assert(tag.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.emit_simple_op(tag, 0, 0, r.start, r.len, 0, 0, 0, gpu_ir.word_zero);
    }

    fn emit_loop_op(
        self: *Emitter,
        tag: []const u8,
        l: ir.Loop,
        u32_b: u32,
        i32_a: i32,
        imm0: u64,
    ) Allocator.Error!void {
        assert(tag.len > 0);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.emit_simple_op(
            tag,
            @backingInt(l.mode),
            l.slot,
            l.end,
            u32_b,
            i32_a,
            imm0,
            0,
            gpu_ir.word_zero,
        );
    }

    fn emit_range_op(self: *Emitter, tag: []const u8, r: ir.IntRange) Allocator.Error!void {
        assert(tag.len > 0);
        assert(r.lo <= r.hi);
        const hi_u: u64 = @bitCast(@as(i64, r.hi));
        try self.emit_simple_op(tag, 0, 0, 0, 0, r.lo, hi_u, 0, gpu_ir.word_zero);
    }

    fn emit_one_op_rec(self: *Emitter, op: GpuOp) Allocator.Error!void {
        const z = gpu_ir.word_zero;
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .push => |v| try self.emit_simple_op("OP_PUSH", 0, 0, 0, 0, 0, v, 0, z),
            .drop => try self.emit_zop("OP_DROP"),
            .dup => try self.emit_zop("OP_DUP"),
            .load_local => |l| try self.emit_fop("OP_LOAD_LOC", l),
            .store_local => |l| try self.emit_fop("OP_STORE_LOC", l),
            .read_bit => |b| try self.emit_simple_op("OP_READ_BIT", 0, b, 0, 0, 0, 0, 0, z),
            .read_next_bit => |b| try self.emit_simple_op("OP_RNEXT_BIT", 0, b, 0, 0, 0, 0, 0, z),
            .read_field => |r| try self.emit_field_op(
                "OP_READ_FIELD",
                @intFromBool(r.source == .next),
                r.field,
            ),
            .pop_count => |m| try self.emit_mop("OP_POP_COUNT", m),
            .pop_rule => |r| try self.emit_simple_op(
                "OP_POP_RULE",
                0,
                r.self_bit,
                0,
                0,
                0,
                r.alive_lut,
                r.dead_lut,
                r.nbr_mask,
            ),
            .bool_pop_grid => |r| try self.emit_rop("OP_POP_GRID", r),
            .eq => try self.emit_zop("OP_EQ"),
            .bool_not => try self.emit_zop("OP_NOT"),
            .int_cmp => |c| try self.emit_fop("OP_INT_CMP", @backingInt(c)),
            .int_add => try self.emit_zop("OP_INT_ADD"),
            .int_sub => try self.emit_zop("OP_INT_SUB"),
            .int_mul => try self.emit_zop("OP_INT_MUL"),
            .int_div_floor => try self.emit_zop("OP_INT_DIV"),
            .int_mod => try self.emit_zop("OP_INT_MOD"),
            .int_neg => try self.emit_zop("OP_INT_NEG"),
            .int_in_range => |r| try self.emit_range_op("OP_INT_RANGE", r),
            .int_in_bit_mask => |m| try self.emit_simple_op(
                "OP_INT_MASK",
                0,
                0,
                0,
                0,
                m.base,
                m.mask,
                0,
                z,
            ),
            .int_in_slice => |r| try self.emit_rop("OP_INT_SLICE", r),
            else => try self.emit_one_op_rec_mid(op),
        }
    }

    fn emit_one_op_rec_mid(self: *Emitter, op: GpuOp) Allocator.Error!void {
        const z = gpu_ir.word_zero;
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .set_union => try self.emit_zop("OP_SET_UNION"),
            .set_inter => try self.emit_zop("OP_SET_INTER"),
            .set_diff => try self.emit_zop("OP_SET_DIFF"),
            .set_card => try self.emit_zop("OP_SET_CARD"),
            .set_subseteq => try self.emit_zop("OP_SET_SUBEQ"),
            .set_bit_test => |r| try self.emit_range_op("OP_SET_TEST", r),
            .set_add_int => |r| try self.emit_range_op("OP_SET_ADD", r),
            .set_rem_int => |r| try self.emit_range_op("OP_SET_REM", r),
            .seq_len => |r| try self.emit_simple_op(
                "OP_SEQ_LEN",
                @intFromBool(r.source == .next),
                0,
                r.layout,
                0,
                0,
                0,
                0,
                z,
            ),
            .seq_head => |r| try self.emit_simple_op(
                "OP_SEQ_HEAD",
                @intFromBool(r.source == .next),
                0,
                r.layout,
                0,
                0,
                0,
                0,
                z,
            ),
            .seq_index => |r| try self.emit_simple_op(
                "OP_SEQ_INDEX",
                @intFromBool(r.source == .next),
                0,
                r.layout,
                0,
                0,
                0,
                0,
                z,
            ),
            .seq_tail => |w| try self.emit_seq_write_op("OP_SEQ_TAIL", w),
            .seq_append => |w| try self.emit_seq_write_op("OP_SEQ_APPEND", w),
            .seq_copy => |w| try self.emit_seq_write_op("OP_SEQ_COPY", w),
            .fcn_index => |r| try self.emit_simple_op(
                "OP_FCN_INDEX",
                @intFromBool(r.source == .next),
                0,
                r.layout,
                0,
                0,
                0,
                0,
                z,
            ),
            .except_update => |l| try self.emit_simple_op("OP_EXCEPT_UPD", 0, 0, l, 0, 0, 0, 0, z),
            .at => try self.emit_zop("OP_AT"),
            .save_at => try self.emit_zop("OP_SAVE_AT"),
            else => try self.emit_one_op_rec_hi(op),
        }
    }

    fn emit_seq_write_op(
        self: *Emitter,
        tag: []const u8,
        w: ir.SequenceWrite,
    ) Allocator.Error!void {
        assert(tag.len > 0);
        assert(w.to <= std.math.maxInt(u32));
        const fl: u8 = @as(u8, @intFromBool(w.from.source == .next)) |
            (@as(u8, @intFromBool(w.patch)) << 1);
        try self.emit_simple_op(tag, fl, 0, w.from.layout, w.to, 0, 0, 0, gpu_ir.word_zero);
    }

    fn emit_one_op_rec_hi(self: *Emitter, op: GpuOp) Allocator.Error!void {
        const z = gpu_ir.word_zero;
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .jump => |t| try self.emit_simple_op("OP_JUMP", 0, 0, t, 0, 0, 0, 0, z),
            .jump_if_false => |t| try self.emit_simple_op("OP_JFALSE", 0, 0, t, 0, 0, 0, 0, z),
            .jump_if_true => |t| try self.emit_simple_op("OP_JTRUE", 0, 0, t, 0, 0, 0, 0, z),
            .loop_int => |l| try self.emit_loop_op("OP_LOOP_INT", l, 0, 0, 0),
            .loop_idx => |l| try self.emit_loop_op(
                "OP_LOOP_IDX",
                l.loop,
                l.values.start,
                0,
                l.values.len,
            ),
            .loop_set_bit => |l| try self.emit_loop_op("OP_LOOP_SET", l.loop, 0, l.base, 0),
            .loop_end => try self.emit_zop("OP_LOOP_END"),
            .guard_bail_if_false => try self.emit_zop("OP_GUARD_BAIL"),
            .assign_field => |f| try self.emit_field_op("OP_ASSIGN_F", 0, f),
            .patch_field => |f| try self.emit_field_op("OP_PATCH_F", 1, f),
            .or_bit => |b| try self.emit_simple_op("OP_OR_BIT", 0, b, 0, 0, 0, 0, 0, z),
            .clear_bit => |b| try self.emit_simple_op("OP_CLR_BIT", 0, b, 0, 0, 0, 0, 0, z),
            .patch_bit_set => |b| try self.emit_simple_op("OP_PBIT_SET", 0, b, 0, 0, 0, 0, 0, z),
            .patch_bit_clear => |b| try self.emit_simple_op("OP_PBIT_CLR", 0, b, 0, 0, 0, 0, 0, z),
            .patch_bit_set_dyn => try self.emit_zop("OP_PBIT_DYN"),
            .unchanged => |m| try self.emit_mop("OP_UNCHANGED", m),
            .copy_unchanged => |c| try self.emit_simple_op(
                "OP_COPY_UNCH",
                0,
                0,
                0,
                0,
                0,
                c.logical,
                0,
                c.mask,
            ),
            .mark_assigned => |l| try self.emit_fop("OP_MARK_ASN", l),
            .lut_lookup => |r| try self.emit_rop("OP_LUT", r),
            .test_mask_any => |m| try self.emit_mop("OP_MASK_ANY", m),
            .test_mask_all => |m| try self.emit_mop("OP_MASK_ALL", m),
            .test_mask_none => |m| try self.emit_mop("OP_MASK_NONE", m),
            .write_zero_mask => |m| try self.emit_mop("OP_WZERO", m),
            .emit_state => try self.emit_zop("OP_EMIT"),
            .emit_state_mult, .host_eval_scalar, .host_write_place => try self.emit_zop("OP_BAIL"),
            .bail => try self.emit_zop("OP_BAIL"),
            else => unreachable,
        }
    }

    fn emit_pred_test_expr(self: *Emitter, pt: GpuPredTest, svar: []const u8) Allocator.Error!void {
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

    fn emit_fast_pred_fn(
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

    fn emit_vm_helpers(self: *Emitter) Allocator.Error!void {
        if (!self.usage.needs_vm_helpers) return;
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(self.usage.needs_vm_helpers);
        try self.fmt(
            "{s} bool vm_decode_field(\n" ++
                "    u64 raw, u64 max_code, bool has_base, i32 base, {s}u64& out\n" ++
                ") {{\n" ++
                "    if (raw > max_code) return false;\n" ++
                "    if (!has_base) {{ out = raw; return true; }}\n" ++
                "    i64 v = (i64)base + (i64)raw;\n" ++
                "    if (v < -2147483648LL || v > 2147483647LL) return false;\n" ++
                "    out = (u64)v; return true;\n" ++
                "}}\n\n" ++
                "{s} bool vm_encode_field(\n" ++
                "    u64 val, u32 width, u64 max_code, bool has_base,\n" ++
                "    i32 base, {s}u64& out\n" ++
                ") {{\n" ++
                "    u64 raw = val;\n" ++
                "    if (has_base) {{\n" ++
                "        i64 s = (i64)val;\n" ++
                "        if (s < -2147483648LL || s > 2147483647LL) return false;\n" ++
                "        i64 d = s - (i64)base;\n" ++
                "        if (d < 0LL) return false;\n" ++
                "        raw = (u64)d;\n" ++
                "    }}\n" ++
                "    if (raw > max_code || raw > mask64(width)) return false;\n" ++
                "    out = raw; return true;\n" ++
                "}}\n\n" ++
                "{s} bool vm_int_cmp(u8 cmp, i32 a, i32 b) {{\n" ++
                "    switch (cmp) {{\n" ++
                "        case 0u: return a == b; case 1u: return a != b;\n" ++
                "        case 2u: return a < b;  case 3u: return a <= b;\n" ++
                "        case 4u: return a > b;  default: return a >= b;\n" ++
                "    }}\n" ++
                "}}\n\n" ++
                "{s} i64 vm_div_floor(i64 a, i64 b) {{\n" ++
                "    i64 q = a / b; i64 r = a % b;\n" ++
                "    if (r != 0LL && ((r < 0LL) != (b < 0LL))) q -= 1LL;\n" ++
                "    return q;\n" ++
                "}}\n\n" ++
                "{s} i64 vm_mod_euclid(i64 a, i64 b) {{\n" ++
                "    i64 r = a % b; return (r < 0LL) ? (r + b) : r;\n" ++
                "}}\n\n",
            .{ fq, tr, fq, tr, fq, fq, fq },
        );
        try self.emit_vm_int_helpers();
        try self.emit_vm_write_helpers();
        if (self.usage.needs_k_seqs) try self.emit_seq_vm_helpers();
        if (self.usage.needs_vm_eval) try self.emit_vm_eval_fn();
    }

    fn emit_vm_int_helpers(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(self.usage.needs_vm_helpers);
        try self.fmt(
            "{s} bool vm_as_i32(u64 raw, {s}i32& out) {{\n" ++
                "    i64 s = (i64)raw;\n" ++
                "    if (s < -2147483648LL || s > 2147483647LL) return false;\n" ++
                "    out = (i32)s; return true;\n" ++
                "}}\n\n" ++
                "{s} bool vm_fit_i32(i64 s, {s}u64& out) {{\n" ++
                "    if (s < -2147483648LL || s > 2147483647LL) return false;\n" ++
                "    out = (u64)s; return true;\n" ++
                "}}\n\n",
            .{ fq, tr, fq, tr },
        );
    }

    fn emit_vm_write_helpers(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(self.usage.needs_vm_helpers);
        try self.fmt(
            "{s} bool vm_write_range(\n" ++
                "    {s}StateWord& st, {s}StateWord& asgn,\n" ++
                "    u32 off, u32 w, u64 raw, bool patch\n) {{\n" ++
                "    if (w > 64u || off > K_TOTAL_BITS ||\n" ++
                "        w > K_TOTAL_BITS - off) return false;\n" ++
                "    if (w == 0u) return true;\n" ++
                "    u64 m = mask64(w);\n" ++
                "    if (get_field(K_STATE_MASK, off, w) != m) return false;\n" ++
                "    u64 ov = get_field(asgn, off, w);\n" ++
                "    if (patch) {{ if (ov != m) return false; }}\n" ++
                "    else if (ov != 0ULL && (get_field(st, off, w) & ov) != (raw & ov))\n" ++
                "        return false;\n" ++
                "    st = set_field(st, off, w, raw & m);\n" ++
                "    asgn = set_field(asgn, off, w, m);\n" ++
                "    return true;\n" ++
                "}}\n\n" ++
                "{s} bool vm_write_mask(\n" ++
                "    {s}StateWord& st, {s}StateWord& asgn,\n" ++
                "    StateWord val, StateWord mask\n) {{\n" ++
                "    if (!word_eql(word_and(mask, K_STATE_MASK), mask)) return false;\n" ++
                "    StateWord ov = word_and(asgn, mask);\n" ++
                "    if (!word_eql(word_and(ov, val), word_and(ov, st))) return false;\n" ++
                "    st = word_or(word_and(st, word_not(mask)), word_and(val, mask));\n" ++
                "    asgn = word_or(asgn, mask);\n" ++
                "    return true;\n" ++
                "}}\n\n",
            .{ fq, tr, tr, fq, tr, tr },
        );
    }

    fn emit_seq_vm_helpers(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(self.prog.sequences.len > 0);
        try self.fmt(
            "{s} bool vm_seq_read(\n" ++
                "    u8 mode, u8 flags, u32 seq_id, i32 idx, StateWord cur, StateWord nxt,\n" ++
                "    StateWord asgn, bool has_nxt, bool chk_asgn, {s}u64& out\n) {{\n" ++
                "    bool from_nxt = (flags & 1u) != 0u;\n" ++
                "    if (from_nxt && !has_nxt) return false;\n" ++
                "    SeqSpec sq = K_SEQUENCES[seq_id];\n" ++
                "    StateWord sw = from_nxt ? nxt : cur;\n" ++
                "    if (from_nxt && chk_asgn && sq.len_w > 0u &&\n" ++
                "        get_field(asgn, sq.len_off, sq.len_w) != mask64(sq.len_w))\n" ++
                "        return false;\n" ++
                "    u64 l = get_field(sw, sq.len_off, sq.len_w);\n" ++
                "    if (l > (u64)sq.len_max) return false;\n" ++
                "    if (mode == 0u) {{ out = l; return true; }}\n" ++
                "    u32 ei = (mode == 1u) ? 1u : (u32)idx;\n" ++
                "    if ((mode == 2u && idx < 1) || (u64)ei > l) return false;\n" ++
                "    u32 off = (u32)sq.first_off + (ei - 1u) * (u32)sq.stride;\n" ++
                "    if (from_nxt && chk_asgn && sq.elem_w > 0u &&\n" ++
                "        get_field(asgn, off, sq.elem_w) != mask64(sq.elem_w)) return false;\n" ++
                "    u64 raw = get_field(sw, off, sq.elem_w);\n" ++
                "    return vm_decode_field(raw, sq.max_code, sq.has_base != 0u,\n" ++
                "        sq.int_base, out);\n" ++
                "}}\n\n",
            .{ fq, tr },
        );
        try self.emit_seq_write_helper();
    }

    fn emit_seq_write_helper(self: *Emitter) Allocator.Error!void {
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

    fn emit_vm_eval_fn(self: *Emitter) Allocator.Error!void {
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
        try self.str(k_vm_eval_body_a);
        if (self.usage.needs_k_values) try self.str(k_vm_eval_vals);
        if (self.usage.needs_k_seqs) try self.str(k_vm_eval_seqs);
        if (self.usage.needs_k_fcns) {
            try self.str(
                if (self.usage.needs_k_values) k_vm_eval_fcns_keys else k_vm_eval_fcns_nokeys,
            );
        }
        try self.str(k_vm_eval_loops_head);
        if (self.usage.needs_k_values) try self.str(k_vm_eval_loops_idx_step);
        try self.str(k_vm_eval_loops_tail);
    }

    /// `vm_exec_action` is the general bytecode interpreter invoked once per VM action; forcing
    /// it out of line keeps one copy instead of one inlined copy per action call site, which
    /// otherwise exhausts the Metal backend compiler's memory on specs with many VM actions.
    fn noinline_qual(self: *const Emitter) []const u8 {
        assert(@backingInt(self.target) <= 1);
        const q = if (self.target == .msl)
            "__attribute__((noinline)) static"
        else
            "__device__ __noinline__";
        assert(q.len > 0);
        return q;
    }

    fn emit_vm_action_sig(self: *Emitter, has_loops: bool) Allocator.Error!void {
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

    fn emit_vm_action_fn(self: *Emitter) Allocator.Error!void {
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
        if (has_loops) try self.str(k_vm_act_loops_decl);
        try self.str(k_vm_act_body_a);
        if (self.usage.needs_k_values) try self.str(k_vm_act_vals);
        if (self.usage.needs_k_seqs) try self.str(k_vm_act_seqs);
        if (self.usage.needs_k_fcns) {
            try self.str(
                if (self.usage.needs_k_values) k_vm_act_fcns_keys else k_vm_act_fcns_nokeys,
            );
        }
        if (self.prog.pop_grid_cells.len > 0) try self.str(k_vm_act_popgrid);
        if (has_loops) {
            if (self.usage.needs_k_values) try self.str(k_vm_act_loops_idx);
            try self.str(k_vm_act_loops_core);
            if (self.usage.needs_k_values) try self.str(k_vm_eval_loops_idx_step);
            try self.str(k_vm_act_loops_end);
        } else {
            try self.str(k_vm_act_end_noloop);
        }
    }

    fn emit_invariants_and_constraints(self: *Emitter) Allocator.Error!void {
        const p = self.prog;
        const fq = self.fn_qual();
        assert(fq.len > 0);
        assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));

        if (p.constraints_fast) |cf| try self.emit_fast_pred_fn("check_constraint_fast", cf);
        try self.fmt("{s} int check_constraints(StateWord s) {{\n", .{fq});
        if (p.constraints_fast != null) {
            try self.str("    return check_constraint_fast(s) ? 1 : 0;\n");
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

    fn emit_check_all_invariants(self: *Emitter) Allocator.Error!void {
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

    fn emit_implied_actions_and_key(self: *Emitter) Allocator.Error!void {
        const p = self.prog;
        const fq = self.fn_qual();
        assert(fq.len > 0);
        assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
        try self.fmt("{s} int check_implied_actions(StateWord cur, StateWord nxt) {{\n", .{fq});
        if (p.implied_actions.len == 0) {
            try self.str("    (void)cur; (void)nxt; return 1;\n}\n\n");
        } else {
            for (p.implied_actions) |r| {
                try self.fmt(
                    "    {{ u64 ok = 0ULL;\n" ++
                        "      if (!vm_eval_value({d}u, {d}u, cur, nxt, true, ok) ||\n" ++
                        "          ok > 1ULL) return -1;\n" ++
                        "      if (ok == 0ULL) return 0; }}\n",
                    .{ r.start, r.len },
                );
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

    fn emit_delta_helpers(self: *Emitter) Allocator.Error!void {
        const p = self.prog;
        assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
        assert(self.buf.items.len > 0);
        for (p.rule_guards, 0..) |rg, idx| {
            var nbuf: [48]u8 = undefined;
            const name = std.fmt.bufPrint(&nbuf, "rule_guard_{d}", .{idx}) catch unreachable;
            try self.emit_fast_pred_fn(name, rg);
        }
        for (p.rule_updates, 0..) |upd, idx| {
            switch (upd) {
                .field => |fu| if (fu.condition) |c| {
                    var nbuf: [48]u8 = undefined;
                    const name = std.fmt.bufPrint(&nbuf, "upd_cond_{d}", .{idx}) catch unreachable;
                    try self.emit_fast_pred_fn(name, c);
                },
                .conditional => |cw| {
                    var nbuf: [48]u8 = undefined;
                    const name = std.fmt.bufPrint(&nbuf, "upd_cond_{d}", .{idx}) catch unreachable;
                    try self.emit_fast_pred_fn(name, cw.condition);
                },
                .sequence => {},
            }
        }
        for (p.delta_rules, 0..) |dr, idx| {
            try self.emit_one_delta_fn(dr, idx);
        }
    }

    fn emit_compact_guard_cond(
        self: *Emitter,
        cg: ir.CompactGuard,
        svar: []const u8,
    ) Allocator.Error!void {
        assert(cg.width_a > 0 and cg.width_a <= 64);
        assert(svar.len > 0);
        if (cg.kind == .membership and cg.width_a <= 6) {
            try self.fmt(
                "((0x{x:0>16}ULL >> (u32)get_field({s}, {d}u, {d}u)) & 1ULL) != 0ULL",
                .{ cg.imm, svar, cg.off_a, cg.width_a },
            );
            return;
        }
        try self.fmt("get_field({s}, {d}u, {d}u)", .{ svar, cg.off_a, cg.width_a });
        switch (cg.kind) {
            .membership => try self.fmt(
                " < 64ULL && ((0x{x:0>16}ULL >> (u32)get_field({s}, {d}u, {d}u)) & 1ULL) != 0ULL",
                .{ cg.imm, svar, cg.off_a, cg.width_a },
            ),
            .limit_lt => try self.fmt(" < {d}ULL", .{cg.imm}),
            .limit_ge => try self.fmt(" >= {d}ULL", .{cg.imm}),
            .rel_eq => try self.fmt(
                " == get_field({s}, {d}u, {d}u)",
                .{ svar, cg.off_b, cg.width_b },
            ),
            .rel_ne => try self.fmt(
                " != get_field({s}, {d}u, {d}u)",
                .{ svar, cg.off_b, cg.width_b },
            ),
            .rel_lt => try self.fmt(
                " < get_field({s}, {d}u, {d}u)",
                .{ svar, cg.off_b, cg.width_b },
            ),
            .rel_le => try self.fmt(
                " <= get_field({s}, {d}u, {d}u)",
                .{ svar, cg.off_b, cg.width_b },
            ),
        }
    }

    fn emit_lane_expr(self: *Emitter, svar: []const u8, lane: u8) Allocator.Error!void {
        assert(svar.len > 0);
        assert(lane < gpu_ir.kind_lanes(self.prog.word_kind));
        if (self.prog.word_kind == .w32) {
            try self.fmt("(u64){s}", .{svar});
        } else if (self.prog.word_kind == .w64) {
            try self.str(svar);
        } else {
            try self.fmt("{s}.w[{d}u]", .{ svar, lane });
        }
    }

    fn emit_swar_2bit_all(
        self: *Emitter,
        svar: []const u8,
        lane: u8,
        imm4: u4,
        lo_mask: u64,
        indent: []const u8,
        fail_stmt: []const u8,
    ) Allocator.Error!void {
        assert(lo_mask != 0);
        assert(indent.len > 0 and fail_stmt.len > 0);
        const full: u64 = lo_mask * 3;
        const hi_m: u64 = lo_mask << 1;
        try self.fmt("{s}{{ u64 lw = ", .{indent});
        try self.emit_lane_expr(svar, lane);
        try self.str("; ");
        switch (imm4) {
            0x0 => try self.fmt("{s} }}\n", .{fail_stmt}),
            0xF => try self.str("(void)lw; }\n"),
            0x1, 0x2, 0x4, 0x8 => {
                const v: u64 = @ctz(imm4);
                try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n", .{
                    full, lo_mask * v, fail_stmt,
                });
            },
            0x3 => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
                hi_m, fail_stmt,
            }),
            0xC => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n", .{
                hi_m, hi_m, fail_stmt,
            }),
            0x5 => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
                lo_mask, fail_stmt,
            }),
            0xA => try self.fmt("if ((lw & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n", .{
                lo_mask, lo_mask, fail_stmt,
            }),
            0x6 => try self.fmt(
                "if (((lw ^ (lw >> 1u)) & 0x{x:0>16}ULL) != 0x{x:0>16}ULL) {s} }}\n",
                .{ lo_mask, lo_mask, fail_stmt },
            ),
            0x9 => try self.fmt("if (((lw ^ (lw >> 1u)) & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
                lo_mask, fail_stmt,
            }),
            0x7, 0xB, 0xD, 0xE => {
                const bad: u64 = @ctz(~imm4);
                const xorm: u64 = lo_mask * (3 ^ bad);
                if (xorm != 0) {
                    try self.fmt("u64 t = lw ^ 0x{x:0>16}ULL; ", .{xorm});
                } else {
                    try self.str("u64 t = lw; ");
                }
                try self.fmt("if (((t & (t >> 1u)) & 0x{x:0>16}ULL) != 0ULL) {s} }}\n", .{
                    lo_mask, fail_stmt,
                });
            },
        }
    }

    fn emit_compact_guards_opt(
        self: *Emitter,
        guards: []const ir.CompactGuard,
        svar: []const u8,
        indent: []const u8,
        fail_stmt: []const u8,
    ) Allocator.Error!void {
        assert(svar.len > 0 and fail_stmt.len > 0);
        assert(indent.len > 0);
        var i: usize = 0;
        while (i < guards.len) {
            const g = guards[i];
            if (g.kind == .membership and g.width_a == 2 and (g.off_a & 63) <= 62) {
                const lane: u8 = @intCast(g.off_a >> 6);
                const imm4: u4 = @truncate(g.imm);
                var lo_m: u64 = @as(u64, 1) << @intCast(g.off_a & 63);
                var used: u64 = @as(u64, 3) << @intCast(g.off_a & 63);
                var j: usize = i + 1;
                while (j < guards.len) : (j += 1) {
                    const g2 = guards[j];
                    if (g2.kind != .membership or g2.width_a != 2 or g2.imm != g.imm) break;
                    if ((g2.off_a >> 6) != lane or (g2.off_a & 63) > 62) break;
                    const bit2: u64 = @as(u64, 3) << @intCast(g2.off_a & 63);
                    if ((used & bit2) != 0) break;
                    used |= bit2;
                    lo_m |= @as(u64, 1) << @intCast(g2.off_a & 63);
                }
                if (j - i >= 2) {
                    try self.emit_swar_2bit_all(svar, lane, imm4, lo_m, indent, fail_stmt);
                    i = j;
                    continue;
                }
            }
            try self.fmt("{s}if (!(", .{indent});
            try self.emit_compact_guard_cond(g, svar);
            try self.fmt(")) {s}\n", .{fail_stmt});
            i += 1;
        }
    }

    fn emit_swar_disj_check(
        self: *Emitter,
        svar: []const u8,
        swar: SwarDisj,
        out_var: []const u8,
    ) Allocator.Error!void {
        assert(swar.width >= 1 and swar.width <= 8);
        assert(swar.active_lanes != 0 and out_var.len > 0);
        try self.fmt("    bool {s} = false;\n", .{out_var});
        const lanes = gpu_ir.kind_lanes(self.prog.word_kind);
        for (0..lanes) |li| {
            const lane: u8 = @intCast(li);
            if ((swar.active_lanes & (@as(u8, 1) << @intCast(lane))) == 0) continue;
            try self.fmt("    {{ u64 t = ", .{});
            try self.emit_lane_expr(svar, lane);
            if (swar.lane_xor[li] != 0) try self.fmt(" ^ 0x{x:0>16}ULL", .{swar.lane_xor[li]});
            try self.str("; u64 u = t;");
            var k: u8 = 1;
            while (k < swar.width) : (k += 1) {
                try self.fmt(" u &= (t >> {d}u);", .{k});
            }
            try self.fmt(
                " if ((u & 0x{x:0>16}ULL) != 0ULL) {s} = true; }}\n",
                .{ swar.lane_lo[li], out_var },
            );
        }
    }

    fn emit_pat_group_any(
        self: *Emitter,
        svar: []const u8,
        pats: []const MaskPat,
        out_var: []const u8,
    ) Allocator.Error!void {
        assert(pats.len > 0 and out_var.len > 0);
        assert(svar.len > 0);
        if (try_swar_lane_disj(self.prog.word_kind, pats)) |swar| {
            try self.emit_swar_disj_check(svar, swar, out_var);
            return;
        }
        try self.fmt("    bool {s} = false;\n", .{out_var});
        for (pats) |p| {
            try self.fmt("    if (word_eql(word_and({s}, ", .{svar});
            try self.emit_word_lit(p.m);
            try self.str("), ");
            try self.emit_word_lit(p.v);
            try self.fmt(")) {s} = true;\n", .{out_var});
        }
    }

    fn emit_reject_patterns_body(self: *Emitter, r: ir.Range) Allocator.Error!void {
        assert(r.start + r.len <= self.prog.pattern_masks.len);
        assert(self.prog.pattern_masks.len == self.prog.pattern_values.len);
        var pats: [max_pat_opt]MaskPat = undefined;
        const n_opt = dedup_live_patterns(self.prog, r, &pats);
        if (n_opt) |n| {
            if (n == 0) {
                try self.str("    (void)s; return true;\n");
                return;
            }
            var a_buf: [max_pat_opt]MaskPat = undefined;
            var b_buf: [max_pat_opt]MaskPat = undefined;
            if (try_bipartite_factor(self.prog.word_kind, pats[0..n], &a_buf, &b_buf)) |ab| {
                try self.emit_pat_group_any("s", a_buf[0..ab[0]], "ha");
                try self.str("    if (!ha) return true;\n");
                try self.emit_pat_group_any("s", b_buf[0..ab[1]], "hb");
                try self.str("    return !hb;\n");
                return;
            }
            if (try_swar_lane_disj(self.prog.word_kind, pats[0..n])) |swar| {
                try self.emit_swar_disj_check("s", swar, "hit");
                try self.str("    return !hit;\n");
                return;
            }
        }
        try self.fmt(
            "    for (u32 i = {d}u; i < {d}u; ++i) {{\n" ++
                "        if (word_eql(word_and(s, K_PATTERN_MASKS[i]),\n" ++
                "                K_PATTERN_VALUES[i])) return false;\n" ++
                "    }}\n    return true;\n",
            .{ r.start, r.start + r.len },
        );
    }

    fn emit_one_delta_fn(
        self: *Emitter,
        dr: gpu_ir.GpuDeltaRule,
        idx: usize,
    ) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(idx < self.prog.delta_rules.len);
        try self.fmt("{s} int eval_delta_{d}(StateWord cur, {s}StateWord& nxt) {{\n", .{
            fq, idx, tr,
        });
        if (!gpu_ir.word_eql(self.prog.word_kind, dr.rule.guard_mask, gpu_ir.word_zero) or
            !gpu_ir.word_eql(self.prog.word_kind, dr.rule.guard_val, gpu_ir.word_zero))
        {
            try self.str("    if (!word_eql(word_and(cur, ");
            try self.emit_word_lit(dr.rule.guard_mask);
            try self.str("), ");
            try self.emit_word_lit(dr.rule.guard_val);
            try self.str(")) return 0;\n");
        }
        try self.emit_compact_guards_opt(
            self.prog.compact_guards[dr.compact_start..][0..dr.compact_len],
            "cur",
            "    ",
            "return 0;",
        );
        for (0..dr.slow_len) |si| {
            try self.fmt("    if (!rule_guard_{d}(cur)) return 0;\n", .{dr.slow_start + si});
        }
        try self.str("    nxt = word_or(word_and(cur, ");
        try self.emit_word_lit(dr.rule.write_keep);
        try self.str("), ");
        try self.emit_word_lit(dr.rule.write_set);
        try self.str(");\n");
        for (0..dr.update_len) |ui| {
            const uidx: u32 = dr.update_start + @as(u32, @intCast(ui));
            try self.emit_rule_update_stmt(self.prog.rule_updates[uidx], uidx);
        }
        try self.str("    return 1;\n}\n\n");
    }

    fn emit_rule_update_stmt(
        self: *Emitter,
        upd: gpu_ir.GpuRuleUpdate,
        uidx: u32,
    ) Allocator.Error!void {
        assert(uidx < self.prog.rule_updates.len);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        switch (upd) {
            .field => |fu| {
                if (fu.condition != null) {
                    try self.fmt("    if (upd_cond_{d}(cur)) {{\n", .{uidx});
                    try self.emit_update_val_assign(fu.field, fu.yes);
                    try self.str("    } else {\n");
                    try self.emit_update_val_assign(fu.field, fu.no);
                    try self.str("    }\n");
                } else {
                    try self.emit_update_val_assign(fu.field, fu.yes);
                }
            },
            .conditional => |cw| {
                try self.fmt("    if (upd_cond_{d}(cur)) {{\n", .{uidx});
                try self.str("        nxt = word_or(word_and(nxt, word_not(");
                try self.emit_word_lit(cw.mask);
                try self.str(")), word_or(word_and(cur, ");
                try self.emit_word_lit(cw.yes_keep);
                try self.str("), ");
                try self.emit_word_lit(cw.yes_set);
                try self.str("));\n    } else {\n");
                try self.str("        nxt = word_or(word_and(nxt, word_not(");
                try self.emit_word_lit(cw.mask);
                try self.str(")), word_or(word_and(cur, ");
                try self.emit_word_lit(cw.no_keep);
                try self.str("), ");
                try self.emit_word_lit(cw.no_set);
                try self.str("));\n    }\n");
            },
            .sequence => |su| try self.emit_seq_update_stmt(su),
        }
    }

    fn emit_update_val_assign(
        self: *Emitter,
        field: ir.Field,
        uv: ir.UpdateValue,
    ) Allocator.Error!void {
        assert(field.width <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (uv) {
            .keep => {},
            .constant => |c| try self.fmt(
                "        nxt = set_field(nxt, {d}u, {d}u, {d}ULL);\n",
                .{ field.offset, field.width, c },
            ),
            .copy => |src| {
                if (src.int_base == field.int_base) {
                    try self.fmt(
                        "        {{ u64 v = get_field(cur, {d}u, {d}u);\n" ++
                            "          if (v > {d}ULL) return -1;\n" ++
                            "          nxt = set_field(nxt, {d}u, {d}u, v); }}\n",
                        .{ src.offset, src.width, field.max_code, field.offset, field.width },
                    );
                } else {
                    try self.fmt(
                        "        {{ i64 v = (i64)get_field(cur, {d}u, {d}u) +\n" ++
                            "            ({d}LL) - ({d}LL);\n" ++
                            "          if (v < 0LL || (u64)v > {d}ULL) return -1;\n" ++
                            "          nxt = set_field(nxt, {d}u, {d}u, (u64)v); }}\n",
                        .{
                            src.offset,
                            src.width,
                            src.int_base orelse 0,
                            field.int_base orelse 0,
                            field.max_code,
                            field.offset,
                            field.width,
                        },
                    );
                }
            },
            .delta => |d| try self.fmt(
                "        {{ i64 v = (i64)get_field(cur, {d}u, {d}u) +\n" ++
                    "            ({d}LL) + ({d}LL) - ({d}LL);\n" ++
                    "          if (v < 0LL || (u64)v > {d}ULL) return -1;\n" ++
                    "          nxt = set_field(nxt, {d}u, {d}u, (u64)v); }}\n",
                .{
                    d.source.offset,
                    d.source.width,
                    d.source.int_base orelse 0,
                    d.step,
                    field.int_base orelse 0,
                    field.max_code,
                    field.offset,
                    field.width,
                },
            ),
        }
    }

    fn emit_seq_update_stmt(self: *Emitter, su: ir.SequenceUpdate) Allocator.Error!void {
        assert(su.write.from.layout < self.prog.sequences.len);
        assert(su.write.to < self.prog.sequences.len);
        const src = self.prog.sequences[su.write.from.layout];
        const dst = self.prog.sequences[su.write.to];
        const src_lmax: u32 = @intCast(@min(src.len.max_code, @as(u64, src.capacity)));
        const dst_lmax: u32 = @intCast(@min(dst.len.max_code, @as(u64, dst.capacity)));
        const src_str = if (src.stride == 0) src.first.width else src.stride;
        const dst_str = if (dst.stride == 0) dst.first.width else dst.stride;
        const sw_init = if (su.write.from.source == .next) "nxt" else "cur";
        try self.fmt(
            "    {{ StateWord sw = {s};\n" ++
                "      u64 l64 = get_field(sw, {d}u, {d}u);\n" ++
                "      if (l64 > {d}ULL) return -1; u32 len = (u32)l64;\n",
            .{ sw_init, src.len.offset, src.len.width, src_lmax },
        );
        const tot_w: u32 = @as(u32, dst.len.width) + @as(u32, dst.capacity) * dst.first.width;
        const dense = src_str == src.first.width and dst_str == dst.first.width and
            src.first.width == dst.first.width and src.first.int_base == dst.first.int_base and
            src.first.max_code <= dst.first.max_code and
            (self.prog.trusted_domains or src.first.max_code == ir.mask64(src.first.width)) and
            tot_w <= 64 and dst.first.offset == @as(u32, dst.len.offset) + dst.len.width;
        if (dense) {
            try self.emit_seq_update_dense(su, src, dst, dst_lmax, tot_w);
        } else {
            try self.emit_seq_update_slow(su, src, dst, dst_lmax, src_str, dst_str);
        }
    }

    fn emit_seq_update_dense(
        self: *Emitter,
        su: ir.SequenceUpdate,
        src: ir.Sequence,
        dst: ir.Sequence,
        dst_lmax: u32,
        tot_w: u32,
    ) Allocator.Error!void {
        assert(tot_w <= 64 and src.first.width == dst.first.width);
        assert(dst.first.offset == @as(u32, dst.len.offset) + dst.len.width);
        const ew: u32 = dst.first.width;
        const doff = dst.len.offset;
        const dlw = dst.len.width;
        switch (su.operation) {
            .tail => try self.fmt(
                "      if (len == 0u) return -1; u32 nlen = len - 1u;\n" ++
                    "      if (nlen > {d}u) return -1; u32 kb = nlen * {d}u;\n" ++
                    "      u64 pl = (kb > 0u) ? get_field(sw, {d}u, kb) : 0ULL;\n" ++
                    "      nxt = set_field(nxt, {d}u, {d}u, (u64)nlen | (pl << {d}u)); }}\n",
                .{ dst_lmax, ew, @as(u32, src.first.offset) + ew, doff, tot_w, dlw },
            ),
            .append_constant => |c| {
                const raw = encode_const_field(dst.first, c) orelse {
                    try self.str("      return -1; }\n");
                    return;
                };
                try self.fmt(
                    "      if (len >= {d}u) return -1; u32 kb = len * {d}u;\n" ++
                        "      u64 pl = (kb > 0u) ? get_field(sw, {d}u, kb) : 0ULL;\n" ++
                        "      if ({d}u > 0u) pl |= (0x{x}ULL << kb);\n" ++
                        "      nxt = set_field(nxt, {d}u, {d}u,\n" ++
                        "          (u64)(len + 1u) | (pl << {d}u)); }}\n",
                    .{ dst_lmax, ew, src.first.offset, ew, raw, doff, tot_w, dlw },
                );
            },
            .append_head => |hs_id| {
                const hs = self.prog.sequences[hs_id];
                const hlmax: u32 = @intCast(@min(hs.len.max_code, @as(u64, hs.capacity)));
                const ho = hs.first.offset;
                const hw = hs.first.width;
                try self.fmt(
                    "      u64 hl = get_field(cur, {d}u, {d}u);\n" ++
                        "      if (len >= {d}u || hl == 0ULL || hl > {d}ULL) return -1;\n" ++
                        "      u64 hraw = get_field(cur, {d}u, {d}u);\n",
                    .{ hs.len.offset, hs.len.width, dst_lmax, hlmax, ho, hw },
                );
                try self.emit_reencode_elem("hraw", hs.first, dst.first, "hv");
                try self.fmt(
                    "      u32 kb = len * {d}u;\n" ++
                        "      u64 pl = (kb > 0u) ? get_field(sw, {d}u, kb) : 0ULL;\n" ++
                        "      if ({d}u > 0u) pl |= (hv << kb);\n" ++
                        "      nxt = set_field(nxt, {d}u, {d}u,\n" ++
                        "          (u64)(len + 1u) | (pl << {d}u)); }}\n",
                    .{ ew, src.first.offset, ew, doff, tot_w, dlw },
                );
            },
        }
    }

    fn emit_reencode_elem(
        self: *Emitter,
        raw_expr: []const u8,
        sf: ir.Field,
        df: ir.Field,
        out_var: []const u8,
    ) Allocator.Error!void {
        assert(raw_expr.len > 0 and out_var.len > 0);
        assert(sf.width <= 64 and df.width <= 64);
        if (sf.int_base == df.int_base) {
            const lim = @min(sf.max_code, @min(df.max_code, ir.mask64(df.width)));
            try self.fmt(
                "      if ({s} > 0x{x}ULL) return -1; u64 {s} = {s};\n",
                .{ raw_expr, lim, out_var, raw_expr },
            );
            return;
        }
        try self.fmt(
            "      u64 dec_v = 0ULL; u64 {s} = 0ULL;\n" ++
                "      if (!vm_decode_field({s}, 0x{x}ULL, {s}, {d}, dec_v)) return -1;\n" ++
                "      if (!vm_encode_field(dec_v, {d}u, 0x{x}ULL, {s}, {d}, {s})) return -1;\n",
            .{
                out_var,
                raw_expr,
                sf.max_code,
                if (sf.int_base != null) "true" else "false",
                sf.int_base orelse 0,
                df.width,
                df.max_code,
                if (df.int_base != null) "true" else "false",
                df.int_base orelse 0,
                out_var,
            },
        );
    }

    fn emit_seq_update_slow_hdr(
        self: *Emitter,
        su: ir.SequenceUpdate,
        dst: ir.Sequence,
        dst_lmax: u32,
    ) Allocator.Error!bool {
        assert(dst_lmax <= dst.capacity);
        assert(dst.first.width <= 64);
        switch (su.operation) {
            .tail => try self.fmt(
                "      if (len == 0u) return -1; u32 nlen = len - 1u;\n" ++
                    "      if (nlen > {d}u) return -1; u32 kept = nlen; u64 app_e = 0ULL;\n",
                .{dst_lmax},
            ),
            .append_constant => |c| {
                const raw = encode_const_field(dst.first, c) orelse {
                    try self.str("      return -1; }\n");
                    return false;
                };
                try self.fmt(
                    "      if (len >= {d}u) return -1;\n" ++
                        "      u32 nlen = len + 1u; u32 kept = len; u64 app_e = 0x{x}ULL;\n",
                    .{ dst_lmax, raw },
                );
            },
            .append_head => |hs_id| {
                const hs = self.prog.sequences[hs_id];
                const hlmax: u32 = @intCast(@min(hs.len.max_code, @as(u64, hs.capacity)));
                try self.fmt(
                    "      u64 hl = get_field(cur, {d}u, {d}u);\n" ++
                        "      if (len >= {d}u || hl == 0ULL || hl > {d}ULL) return -1;\n" ++
                        "      u64 hraw = get_field(cur, {d}u, {d}u);\n",
                    .{
                        hs.len.offset,
                        hs.len.width,
                        dst_lmax,
                        hlmax,
                        hs.first.offset,
                        hs.first.width,
                    },
                );
                try self.emit_reencode_elem("hraw", hs.first, dst.first, "app_e");
                try self.str("      u32 nlen = len + 1u; u32 kept = len;\n");
            },
        }
        return true;
    }

    fn emit_seq_update_slow(
        self: *Emitter,
        su: ir.SequenceUpdate,
        src: ir.Sequence,
        dst: ir.Sequence,
        dst_lmax: u32,
        src_str: u32,
        dst_str: u32,
    ) Allocator.Error!void {
        assert(src_str <= 512 and dst_str <= 512);
        assert(dst_lmax <= dst.capacity);
        if (!try self.emit_seq_update_slow_hdr(su, dst, dst_lmax)) return;
        const is_tail = su.operation == .tail;
        try self.fmt(
            "      nxt = set_field(nxt, {d}u, {d}u, (u64)nlen);\n" ++
                "      for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
                "          u32 doff = {d}u + i * {d}u; u64 ev = 0ULL;\n" ++
                "          if (i < kept) {{\n" ++
                "              u32 soff = {d}u + (i + {d}u) * {d}u;\n" ++
                "              u64 eraw = get_field(sw, soff, {d}u);\n",
            .{
                dst.len.offset,
                dst.len.width,
                dst.capacity,
                dst.first.offset,
                dst_str,
                src.first.offset,
                @as(u32, @intFromBool(is_tail)),
                src_str,
                src.first.width,
            },
        );
        try self.emit_reencode_elem("eraw", src.first, dst.first, "enc_e");
        try self.fmt(
            "              ev = enc_e;\n" ++
                "          }} else if ({s} && i == len) {{ ev = app_e; }}\n" ++
                "          nxt = set_field(nxt, doff, {d}u, ev);\n      }} }}\n",
            .{ if (is_tail) "false" else "true", dst.first.width },
        );
    }

    fn emit_candidate_helper(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        const vp = self.vis_param_type();
        assert(fq.len > 0);
        assert(vp.len > 0);
        if (self.target == .msl) {
            try self.fmt(
                "{s} void emit_candidate(\n" ++
                    "    StateWord cur, StateWord nxt, u64 inv_mask,\n" ++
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
            try self.str(k_cand_body_prefix);
            try self.str(k_cand_stage_msl);
        } else {
            try self.fmt(
                "{s} void emit_candidate(\n" ++
                    "    StateWord cur, StateWord nxt, u64 inv_mask,\n" ++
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
            try self.str(k_cand_body_prefix);
            try self.str(k_cand_stage_cuda);
        }
    }

    fn emit_kernel_entry(self: *Emitter) Allocator.Error!void {
        const vp = self.vis_param_type();
        assert(vp.len > 0);
        assert(@backingInt(self.target) <= 1);
        if (self.target == .msl) {
            try self.emit_kernel_entry_msl(vp);
        } else {
            try self.emit_kernel_entry_cuda(vp);
        }
    }

    fn emit_kernel_entry_msl(self: *Emitter, vp: []const u8) Allocator.Error!void {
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
        try self.str(k_flush_msl);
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
                "    threadgroup StateWord tg_stage[TTLA_TG_STAGE_CAP];\n" ++
                "    threadgroup atomic_uint tg_count;\n" ++
                "    threadgroup atomic_uint tg_gen;\n" ++
                "    threadgroup u32 tg_base;\n" ++
                "    bfs_step_impl(params.frontier_in_len, params, frontier_in,\n" ++
                "        frontier_out, out_count, generated_count, violation_flag,\n" ++
                "        violation_out, visited_primary, visited_slots,\n" ++
                "        tg_stage, tg_count, tg_gen, tg_base, gid, lid, tg_size);\n" ++
                "}}\n\n",
            .{vp},
        );
        try self.emit_msl_aux_kernels();
    }

    fn emit_kernel_entry_cuda(self: *Emitter, vp: []const u8) Allocator.Error!void {
        assert(self.target == .cuda);
        assert(vp.len > 0);
        try self.fmt(
            "extern \"C\" __global__ void bfs_step(\n" ++
                "    BfsParams params,\n" ++
                "    const StateWord* __restrict__ frontier_in,\n" ++
                "    StateWord* __restrict__ frontier_out,\n" ++
                "    u32* __restrict__ out_count,\n" ++
                "    unsigned long long* __restrict__ generated_count,\n" ++
                "    u32* __restrict__ violation_flag,\n" ++
                "    ViolationRecord* __restrict__ violation_out,\n" ++
                "    {s} visited_primary,\n" ++
                "    StateWord* __restrict__ visited_slots\n" ++
                ") {{\n" ++
                "    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;\n" ++
                "    u32 lid = threadIdx.x; u32 tg_size = blockDim.x;\n" ++
                "    __shared__ StateWord tg_stage[TTLA_TG_STAGE_CAP];\n" ++
                "    __shared__ u32 tg_count; __shared__ u32 tg_gen;\n" ++
                "    __shared__ u32 tg_base;\n" ++
                "    if (lid == 0u) {{ tg_count = 0u; tg_gen = 0u; }}\n" ++
                "    __syncthreads();\n" ++
                "    u32 local_gen = 0u; u32 local_emitted = 0u;\n" ++
                "    if (gid < params.frontier_in_len && *violation_flag == 0u) {{\n" ++
                "        StateWord cur = frontier_in[gid];\n",
            .{vp},
        );
        try self.emit_kernel_expand_body();
        try self.str(k_flush_cuda);
    }

    /// MSL-only auxiliary kernels: indirect BFS batch, wide commit, and parallel rehash.
    fn emit_msl_aux_kernels(self: *Emitter) Allocator.Error!void {
        assert(@backingInt(self.target) <= 1);
        assert(self.buf.items.len > 0);
        if (self.target != .msl) return;
        const exact = self.prog.hash_layout.strategy == .exact_u32;
        if (exact or self.visited_mode == .dense_bitmap) {
            try self.str(k_msl_bfs_indirect);
        } else {
            try self.str(k_msl_wide_commit);
        }
        if (self.visited_mode == .hash) {
            try self.str(k_msl_rehash_params);
            try self.str(if (exact) k_msl_rehash_exact else k_msl_rehash_wide);
        }
    }

    fn emit_kernel_expand_body(self: *Emitter) Allocator.Error!void {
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
                    "                emit_candidate(cur, nxt, K_BIT_RULES[r].inv_mask,\n" ++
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
                    "              emit_candidate(cur, nxt, 0x{x:0>16}ULL,\n" ++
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

    fn emit_direct_action_sig(self: *Emitter, idx: usize) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        const vp = self.vis_param_type();
        assert(fq.len > 0 and vp.len > 0);
        assert(idx < self.prog.actions.len);
        if (self.target == .msl) {
            try self.fmt(
                "{s} void exec_act_{d}(\n" ++
                    "    StateWord cur, u64 inv_mask,\n" ++
                    "    constant BfsParams& params, device StateWord* frontier_out,\n" ++
                    "    device atomic_uint* out_count, device atomic_uint* violation_flag,\n" ++
                    "    device ViolationRecord* violation_out, {s} visited_primary,\n" ++
                    "    const device StateWord* visited_slots,\n" ++
                    "    threadgroup StateWord* tg_stage,\n" ++
                    "    threadgroup atomic_uint* tg_count, {s}u32& local_gen,\n" ++
                    "    {s}u32& local_emitted\n) {{\n",
                .{ fq, idx, vp, tr, tr },
            );
        } else {
            try self.fmt(
                "{s} void exec_act_{d}(\n" ++
                    "    StateWord cur, u64 inv_mask,\n" ++
                    "    BfsParams params, StateWord* frontier_out, u32* out_count,\n" ++
                    "    u32* violation_flag, ViolationRecord* violation_out,\n" ++
                    "    {s} visited_primary, StateWord* visited_slots,\n" ++
                    "    StateWord* tg_stage, u32* tg_count,\n" ++
                    "    u32& local_gen, u32& local_emitted\n) {{\n",
                .{ fq, idx, vp },
            );
        }
    }

    fn emit_direct_action_fn(
        self: *Emitter,
        act: gpu_ir.GpuAction,
        idx: usize,
        plan: *const DirectActPlan,
    ) Allocator.Error!void {
        assert(idx < self.prog.actions.len);
        assert(act.entry < act.ops.len);
        try self.emit_direct_action_sig(idx);
        try self.str("    StateWord st = word_zero(); StateWord asgn = word_zero();\n");
        try self.str("    u64 logical = 0ULL;\n");
        if (plan.uses_at) try self.str("    u64 at_val = 0ULL; bool has_at = false;\n");
        if (plan.used_locs != 0) {
            try self.str("    u16 loc_mask = 0u;\n");
            for (0..16) |slot| {
                if ((plan.used_locs & (@as(u16, 1) << @intCast(slot))) != 0) {
                    try self.fmt("    u64 loc{d} = 0ULL;\n", .{slot});
                }
            }
        }
        for (0..plan.max_sp) |si| {
            try self.fmt("    u64 s{d} = 0ULL;\n", .{si});
        }
        try self.emit_direct_action_body(act, plan);
        try self.str("}\n\n");
    }

    fn emit_direct_action_body(
        self: *Emitter,
        act: gpu_ir.GpuAction,
        plan: *const DirectActPlan,
    ) Allocator.Error!void {
        const tape = self.prog.ops[act.ops.start..][0..act.ops.len];
        assert(act.entry < tape.len and tape.len <= max_direct_ops);
        assert(plan.sp_at[act.entry] == 0);
        if (plan.uses_jumps) {
            try self.emit_direct_action_cfg(tape, act.entry, plan);
            return;
        }
        var lstack: [8]DirectLoopEmit = undefined;
        var lc: u8 = 0;
        var pc: usize = act.entry;
        while (pc < tape.len) {
            const sp = plan.sp_at[pc] orelse {
                pc += 1;
                continue;
            };
            if (tape[pc] == .loop_end) {
                assert(lc > 0);
                lc -= 1;
                try self.emit_direct_loop_close(lstack[lc], sp);
                pc += 1;
                continue;
            }
            if (try self.try_emit_direct_ne_run(tape, plan, pc, lc > 0)) |adv| {
                pc += adv;
                continue;
            }
            switch (tape[pc]) {
                .loop_int, .loop_idx, .loop_set_bit => {
                    lstack[lc] = try self.emit_direct_loop_open(tape[pc], pc, sp, lc, plan);
                    lc += 1;
                },
                else => try self.emit_direct_op_lo(tape[pc], sp, lc > 0, plan.fast_chk[pc]),
            }
            pc += 1;
        }
    }

    fn emit_direct_action_cfg(
        self: *Emitter,
        tape: []const GpuOp,
        entry: u32,
        plan: *const DirectActPlan,
    ) Allocator.Error!void {
        assert(!plan.uses_loops and plan.uses_jumps);
        assert(entry < tape.len and tape.len <= max_direct_ops);
        try self.fmt(
            "    u32 bb = {d}u;\n    while (true) {{\n    switch (bb) {{\n    case {d}u:\n",
            .{ entry, entry },
        );
        var block_open = true;
        var pc: usize = entry;
        while (pc < tape.len) {
            const sp = plan.sp_at[pc] orelse {
                pc += 1;
                continue;
            };
            if (plan.labels[pc] and pc > entry) {
                if (block_open) try self.fmt("    bb = {d}u; break;\n", .{pc});
                try self.fmt("    case {d}u:\n", .{pc});
                block_open = true;
            }
            assert(block_open);
            if (try self.try_emit_direct_ne_run(tape, plan, pc, false)) |adv| {
                pc += adv;
                continue;
            }
            switch (tape[pc]) {
                .jump => |t| {
                    try self.fmt("    bb = {d}u; break;\n", .{t});
                    block_open = false;
                },
                .jump_if_false => |t| try self.fmt(
                    "    if (s{d} > 1ULL) TTLA_VM_BAIL();\n" ++
                        "    if (s{d} == 0ULL) {{ bb = {d}u; break; }}\n",
                    .{ sp - 1, sp - 1, t },
                ),
                .jump_if_true => |t| try self.fmt(
                    "    if (s{d} > 1ULL) TTLA_VM_BAIL();\n" ++
                        "    if (s{d} != 0ULL) {{ bb = {d}u; break; }}\n",
                    .{ sp - 1, sp - 1, t },
                ),
                .emit_state, .bail => {
                    try self.emit_direct_op_hi(tape[pc], sp, false, plan.fast_chk[pc]);
                    block_open = false;
                },
                else => try self.emit_direct_op_lo(tape[pc], sp, false, plan.fast_chk[pc]),
            }
            pc += 1;
        }
        if (block_open) try self.str("    return;\n");
        if (plan.labels[tape.len]) try self.fmt("    case {d}u: return;\n", .{tape.len});
        try self.str("    default: return;\n    } }\n");
    }

    fn try_emit_direct_ne_run(
        self: *Emitter,
        tape: []const GpuOp,
        plan: *const DirectActPlan,
        start: usize,
        in_loop: bool,
    ) Allocator.Error!?usize {
        assert(start < tape.len);
        assert(tape.len <= max_direct_ops);
        if (start + 5 > tape.len) return null;
        const first = match_ne_guard5(tape, plan, start) orelse return null;
        const bail_stmt = if (in_loop) "continue;" else "return;";
        var pats: [64]MaskPat = undefined;
        var count: usize = 0;
        var cur_pc = start;
        while (cur_pc + 5 <= tape.len and count < pats.len) {
            if (cur_pc > start and plan.labels[cur_pc]) break;
            const m5 = match_ne_guard5(tape, plan, cur_pc) orelse break;
            if (m5.w != first.w or m5.val != first.val) break;
            const kind = self.prog.word_kind;
            const pm = gpu_ir.word_set_field(kind, gpu_ir.word_zero, m5.off, m5.w, ir.mask64(m5.w));
            const pv = gpu_ir.word_set_field(kind, gpu_ir.word_zero, m5.off, m5.w, m5.val);
            pats[count] = .{ .m = pm, .v = pv };
            count += 1;
            cur_pc += 5;
        }
        if (count >= 2) {
            if (try_swar_lane_disj(self.prog.word_kind, pats[0..count])) |swar| {
                try self.str("    {\n");
                try self.emit_swar_disj_check("cur", swar, "ne_hit");
                try self.fmt("    if (ne_hit) {s} }}\n", .{bail_stmt});
                return count * 5;
            }
        }
        try self.fmt(
            "    if (get_field(cur, {d}u, {d}u) == 0x{x}ULL) {s}\n",
            .{ first.off, first.w, first.val, bail_stmt },
        );
        return 5;
    }

    fn emit_direct_loop_hdr(
        self: *Emitter,
        op: GpuOp,
        pc: usize,
        sp: u8,
        slot: u4,
    ) Allocator.Error!void {
        assert(pc < max_direct_ops);
        assert(sp <= 64);
        switch (op) {
            .loop_int => try self.fmt(
                "      i32 lp_lo_{d} = 0, lp_hi_{d} = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, lp_hi_{d}) ||\n" ++
                    "          !vm_as_i32(s{d}, lp_lo_{d})) TTLA_VM_BAIL();\n" ++
                    "      if ((i64)lp_hi_{d} - (i64)lp_lo_{d} >= 65536LL) TTLA_VM_BAIL();\n" ++
                    "      for (i64 li_{d} = (i64)lp_lo_{d}; li_{d} <= (i64)lp_hi_{d};\n" ++
                    "           ++li_{d}) {{\n" ++
                    "          loc{d} = (u64)li_{d}; loc_mask |= (1u << {d}u);\n",
                .{
                    pc, pc, sp - 1, pc, sp - 2, pc, pc, pc, pc, pc, pc, pc, pc, slot, pc, slot,
                },
            ),
            .loop_idx => |lx| try self.fmt(
                "      for (u32 li_{d} = {d}u; li_{d} < {d}u; ++li_{d}) {{\n" ++
                    "          loc{d} = K_VALUES[li_{d}]; loc_mask |= (1u << {d}u);\n",
                .{
                    pc,
                    lx.values.start,
                    pc,
                    lx.values.start + lx.values.len,
                    pc,
                    slot,
                    pc,
                    slot,
                },
            ),
            .loop_set_bit => |ls| try self.fmt(
                "      u64 lb_{d} = s{d};\n" ++
                    "      while (lb_{d} != 0ULL) {{\n" ++
                    "          u32 b_{d} = ctz64(lb_{d}); lb_{d} &= (lb_{d} - 1ULL);\n" ++
                    "          u64 le_{d} = 0ULL;\n" ++
                    "          if (!vm_fit_i32((i64)({d}) + (i64)b_{d}, le_{d}))\n" ++
                    "              TTLA_VM_BAIL();\n" ++
                    "          loc{d} = le_{d}; loc_mask |= (1u << {d}u);\n",
                .{
                    pc, sp - 1, pc, pc, pc, pc, pc, pc, ls.base, pc, pc, slot, pc, slot,
                },
            ),
            else => unreachable,
        }
    }

    fn emit_direct_loop_open(
        self: *Emitter,
        op: GpuOp,
        pc: usize,
        sp: u8,
        depth: u8,
        plan: *const DirectActPlan,
    ) Allocator.Error!DirectLoopEmit {
        assert(depth < 8);
        assert(pc < max_direct_ops);
        const l: ir.Loop = switch (op) {
            .loop_int => |x| x,
            .loop_idx => |x| x.loop,
            .loop_set_bit => |x| x.loop,
            else => unreachable,
        };
        const pops: u8 = switch (op) {
            .loop_int => 2,
            .loop_set_bit => 1,
            .loop_idx => 0,
            else => unreachable,
        };
        const is_emit = l.mode == .emit;
        try self.fmt(
            "    {{ u64 lp_prev_{d} = loc{d}; u8 lp_had_{d} = (u8)((loc_mask >> {d}u) & 1u);\n",
            .{ pc, l.slot, pc, l.slot },
        );
        if (plan.uses_at) {
            try self.fmt("      u64 lp_at_{d} = at_val; bool lp_hat_{d} = has_at;\n", .{ pc, pc });
        }
        if (is_emit) {
            try self.fmt(
                "      StateWord lp_st_{d} = st; StateWord lp_as_{d} = asgn;\n" ++
                    "      u64 lp_lg_{d} = logical;\n",
                .{ pc, pc, pc },
            );
        } else {
            try self.fmt("      u64 lp_res_{d} = {d}ULL;\n", .{
                pc, @as(u64, @intFromBool(l.mode == .all)),
            });
        }
        try self.emit_direct_loop_hdr(op, pc, sp, l.slot);
        if (is_emit) {
            try self.fmt(
                "          st = lp_st_{d}; asgn = lp_as_{d}; logical = lp_lg_{d};\n",
                .{ pc, pc, pc },
            );
        }
        if (plan.uses_at) {
            try self.fmt("          at_val = lp_at_{d}; has_at = lp_hat_{d};\n", .{ pc, pc });
        }
        return .{
            .pc = pc,
            .slot = l.slot,
            .mode = l.mode,
            .base_sp = sp - pops,
            .uses_at = plan.uses_at,
        };
    }

    fn emit_direct_loop_close(
        self: *Emitter,
        le: DirectLoopEmit,
        sp: u8,
    ) Allocator.Error!void {
        assert(le.pc < max_direct_ops);
        assert(le.mode == .emit or sp == le.base_sp + 1);
        if (le.mode != .emit) {
            const sc_cond = if (le.mode == .any) "pred != 0ULL" else "pred == 0ULL";
            try self.fmt(
                "          {{ u64 pred = s{d}; if (pred > 1ULL) TTLA_VM_BAIL();\n" ++
                    "            if ({s}) {{ lp_res_{d} = pred; break; }} }}\n",
                .{ sp - 1, sc_cond, le.pc },
            );
        }
        try self.str("      }\n");
        if (le.mode == .emit) {
            try self.fmt(
                "      st = lp_st_{d}; asgn = lp_as_{d}; logical = lp_lg_{d};\n",
                .{ le.pc, le.pc, le.pc },
            );
        }
        if (le.uses_at) {
            try self.fmt("      at_val = lp_at_{d}; has_at = lp_hat_{d};\n", .{ le.pc, le.pc });
        }
        try self.fmt(
            "      if (lp_had_{d}) loc{d} = lp_prev_{d}; else loc_mask &= (u16)~(1u << {d}u);\n",
            .{ le.pc, le.slot, le.pc, le.slot },
        );
        if (le.mode != .emit) {
            try self.fmt("      s{d} = lp_res_{d};\n", .{ le.base_sp, le.pc });
        }
        try self.str("    }\n");
    }

    fn emit_direct_op_lo(
        self: *Emitter,
        op: GpuOp,
        sp: u8,
        in_loop: bool,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .push => |v| try self.fmt("    s{d} = 0x{x}ULL;\n", .{ sp, v }),
            .drop => {},
            .dup => try self.fmt("    s{d} = s{d};\n", .{ sp, sp - 1 }),
            .load_local => |l| try self.fmt(
                "    if (!(loc_mask & (1u << {d}u))) TTLA_VM_BAIL(); s{d} = loc{d};\n",
                .{ l, sp, l },
            ),
            .store_local => |l| try self.fmt(
                "    loc{d} = s{d}; loc_mask |= (1u << {d}u);\n",
                .{ l, sp - 1, l },
            ),
            .read_bit => |b| {
                if (b >= self.prog.total_bits) {
                    try self.str("    TTLA_VM_BAIL();\n");
                } else {
                    try self.fmt("    s{d} = test_bit(cur, {d}u) ? 1ULL : 0ULL;\n", .{ sp, b });
                }
            },
            .read_next_bit => |b| {
                if (b >= self.prog.total_bits) {
                    try self.str("    TTLA_VM_BAIL();\n");
                } else if (fast) {
                    try self.fmt("    s{d} = test_bit(st, {d}u) ? 1ULL : 0ULL;\n", .{ sp, b });
                } else {
                    try self.fmt(
                        "    if (!test_bit(asgn, {d}u)) TTLA_VM_BAIL();\n" ++
                            "    s{d} = test_bit(st, {d}u) ? 1ULL : 0ULL;\n",
                        .{ b, sp, b },
                    );
                }
            },
            .read_field => |r| try self.emit_direct_read_field(r, sp, fast),
            .eq => try self.fmt(
                "    s{d} = (s{d} == s{d}) ? 1ULL : 0ULL;\n",
                .{ sp - 2, sp - 2, sp - 1 },
            ),
            .bool_not => try self.fmt(
                "    if (s{d} > 1ULL) TTLA_VM_BAIL(); s{d} = (s{d} == 0ULL) ? 1ULL : 0ULL;\n",
                .{ sp - 1, sp - 1, sp - 1 },
            ),
            else => try self.emit_direct_op_arith(op, sp, in_loop, fast),
        }
    }

    fn emit_direct_read_field(
        self: *Emitter,
        r: ir.FieldRead,
        sp: u8,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp < 64);
        assert(self.buf.items.len <= self.buf.capacity);
        const f = r.field;
        if (f.width > 64 or f.offset > self.prog.total_bits or
            f.width > self.prog.total_bits - f.offset)
        {
            try self.str("    TTLA_VM_BAIL();\n");
            return;
        }
        if (r.source == .next and !fast) {
            if (f.width > 0) {
                try self.fmt(
                    "    if (get_field(asgn, {d}u, {d}u) != 0x{x}ULL) TTLA_VM_BAIL();\n",
                    .{ f.offset, f.width, ir.mask64(f.width) },
                );
            } else if (f.assignment) |slot| {
                try self.fmt(
                    "    if ((logical & (1ULL << {d}u)) == 0ULL) TTLA_VM_BAIL();\n",
                    .{slot},
                );
            }
        }
        const sw = if (r.source == .next) "st" else "cur";
        if (f.int_base == null and f.max_code == ir.mask64(f.width)) {
            try self.fmt("    s{d} = get_field({s}, {d}u, {d}u);\n", .{
                sp, sw, f.offset, f.width,
            });
        } else {
            try self.fmt(
                "    if (!vm_decode_field(get_field({s}, {d}u, {d}u), 0x{x}ULL,\n" ++
                    "        {s}, {d}, s{d})) TTLA_VM_BAIL();\n",
                .{
                    sw,
                    f.offset,
                    f.width,
                    f.max_code,
                    if (f.int_base != null) "true" else "false",
                    f.int_base orelse 0,
                    sp,
                },
            );
        }
    }

    fn emit_direct_op_arith(
        self: *Emitter,
        op: GpuOp,
        sp: u8,
        in_loop: bool,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .int_cmp => |c| try self.fmt(
                "    {{ i32 r = 0, l = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                    "      s{d} = (l {s} r) ? 1ULL : 0ULL; }}\n",
                .{ sp - 1, sp - 2, sp - 2, cmp_str(c) },
            ),
            .int_add => try self.fmt(
                "    {{ i32 r = 0, l = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                    "      if (!vm_fit_i32((i64)l + (i64)r, s{d})) TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, sp - 2, sp - 2 },
            ),
            .int_sub => try self.fmt(
                "    {{ i32 r = 0, l = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                    "      if (!vm_fit_i32((i64)l - (i64)r, s{d})) TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, sp - 2, sp - 2 },
            ),
            .int_mul => try self.fmt(
                "    {{ i32 r = 0, l = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                    "      if (!vm_fit_i32((i64)l * (i64)r, s{d})) TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, sp - 2, sp - 2 },
            ),
            .int_div_floor => try self.fmt(
                "    {{ i32 r = 0, l = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                    "      if (r == 0 || !vm_fit_i32(vm_div_floor((i64)l, (i64)r), s{d}))\n" ++
                    "          TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, sp - 2, sp - 2 },
            ),
            .int_mod => try self.fmt(
                "    {{ i32 r = 0, l = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, r) || !vm_as_i32(s{d}, l)) TTLA_VM_BAIL();\n" ++
                    "      if (r <= 0 || !vm_fit_i32(vm_mod_euclid((i64)l, (i64)r), s{d}))\n" ++
                    "          TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, sp - 2, sp - 2 },
            ),
            .int_neg => try self.fmt(
                "    {{ i32 v = 0;\n" ++
                    "      if (!vm_as_i32(s{d}, v) ||\n" ++
                    "          !vm_fit_i32(-(i64)v, s{d})) TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, sp - 1 },
            ),
            else => try self.emit_direct_op_mid(op, sp, in_loop, fast),
        }
    }

    fn emit_direct_op_mid(
        self: *Emitter,
        op: GpuOp,
        sp: u8,
        in_loop: bool,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .int_in_range => |r| try self.fmt(
                "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                    "      s{d} = (v >= {d} && v <= {d}) ? 1ULL : 0ULL; }}\n",
                .{ sp - 1, sp - 1, r.lo, r.hi },
            ),
            .int_in_bit_mask => |m| try self.fmt(
                "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                    "      i64 d = (i64)v - (i64)({d});\n" ++
                    "      bool hit = d >= 0LL && d < 64LL && ((0x{x}ULL >> (u32)d) & 1ULL);\n" ++
                    "      s{d} = hit ? 1ULL : 0ULL; }}\n",
                .{ sp - 1, m.base, m.mask, sp - 1 },
            ),
            .int_in_slice => |r| try self.fmt(
                "    {{ i32 v = 0; u64 hit = 0ULL; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                    "      for (u32 i = 0u; i < {d}u; ++i)\n" ++
                    "          if (v == (i32)(i64)K_VALUES[{d}u + i]) {{ hit = 1ULL; break; }}\n" ++
                    "      s{d} = hit; }}\n",
                .{ sp - 1, r.len, r.start, sp - 1 },
            ),
            .set_union => try self.fmt("    s{d} |= s{d};\n", .{ sp - 2, sp - 1 }),
            .set_inter => try self.fmt("    s{d} &= s{d};\n", .{ sp - 2, sp - 1 }),
            .set_diff => try self.fmt("    s{d} &= ~s{d};\n", .{ sp - 2, sp - 1 }),
            .set_subseteq => try self.fmt(
                "    s{d} = ((s{d} & ~s{d}) == 0ULL) ? 1ULL : 0ULL;\n",
                .{ sp - 2, sp - 2, sp - 1 },
            ),
            .set_card => try self.fmt("    s{d} = (u64)popcnt64(s{d});\n", .{ sp - 1, sp - 1 }),
            .set_bit_test => |r| try self.fmt(
                "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                    "      i64 d = (i64)v - (i64)({d});\n" ++
                    "      bool hit = v <= {d} && d >= 0LL && d < 64LL &&\n" ++
                    "          ((s{d} >> (u32)d) & 1ULL) != 0ULL;\n" ++
                    "      s{d} = hit ? 1ULL : 0ULL; }}\n",
                .{ sp - 1, r.lo, r.hi, sp - 2, sp - 2 },
            ),
            .set_add_int => |r| try self.fmt(
                "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                    "      i64 d = (i64)v - (i64)({d});\n" ++
                    "      if (v > {d} || d < 0LL || d >= 64LL) TTLA_VM_BAIL();\n" ++
                    "      s{d} |= (1ULL << (u32)d); }}\n",
                .{ sp - 1, r.lo, r.hi, sp - 2 },
            ),
            .set_rem_int => |r| try self.fmt(
                "    {{ i32 v = 0; if (!vm_as_i32(s{d}, v)) TTLA_VM_BAIL();\n" ++
                    "      i64 d = (i64)v - (i64)({d});\n" ++
                    "      u64 b = (v <= {d} && d >= 0LL && d < 64LL)\n" ++
                    "          ? (1ULL << (u32)d) : 0ULL;\n" ++
                    "      s{d} &= ~b; }}\n",
                .{ sp - 1, r.lo, r.hi, sp - 2 },
            ),
            else => try self.emit_direct_op_seq(op, sp, in_loop, fast),
        }
    }

    fn emit_direct_op_seq(
        self: *Emitter,
        op: GpuOp,
        sp: u8,
        in_loop: bool,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .seq_len => |r| try self.fmt(
                "    if (!vm_seq_read(0u, {d}u, {d}u, 0, cur, st, asgn, true, true, s{d}))\n" ++
                    "        TTLA_VM_BAIL();\n",
                .{ @as(u8, @intFromBool(r.source == .next)), r.layout, sp },
            ),
            .seq_head => |r| try self.fmt(
                "    if (!vm_seq_read(1u, {d}u, {d}u, 0, cur, st, asgn, true, true, s{d}))\n" ++
                    "        TTLA_VM_BAIL();\n",
                .{ @as(u8, @intFromBool(r.source == .next)), r.layout, sp },
            ),
            .seq_index => |r| try self.fmt(
                "    {{ i32 idx = 0; if (!vm_as_i32(s{d}, idx)) TTLA_VM_BAIL();\n" ++
                    "      if (!vm_seq_read(2u, {d}u, {d}u, idx, cur, st, asgn,\n" ++
                    "          true, true, s{d})) TTLA_VM_BAIL(); }}\n",
                .{ sp - 1, @as(u8, @intFromBool(r.source == .next)), r.layout, sp - 1 },
            ),
            .seq_tail => |w| try self.fmt(
                "    if (!vm_seq_write(0u, {d}u, {d}u, {d}u, 0ULL, cur, st, asgn, logical))\n" ++
                    "        TTLA_VM_BAIL();\n",
                .{ seq_write_flags(w), w.from.layout, w.to },
            ),
            .seq_append => |w| try self.fmt(
                "    if (!vm_seq_write(1u, {d}u, {d}u, {d}u, s{d}, cur, st, asgn, logical))\n" ++
                    "        TTLA_VM_BAIL();\n",
                .{ seq_write_flags(w), w.from.layout, w.to, sp - 1 },
            ),
            .seq_copy => |w| try self.fmt(
                "    if (!vm_seq_write(2u, {d}u, {d}u, {d}u, 0ULL, cur, st, asgn, logical))\n" ++
                    "        TTLA_VM_BAIL();\n",
                .{ seq_write_flags(w), w.from.layout, w.to },
            ),
            else => try self.emit_direct_op_hi(op, sp, in_loop, fast),
        }
    }

    fn emit_direct_op_hi(
        self: *Emitter,
        op: GpuOp,
        sp: u8,
        in_loop: bool,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        const bail_stmt = if (in_loop) "continue;" else "return;";
        switch (op) {
            .fcn_index => |r| try self.emit_direct_fcn_index(r, sp),
            .except_update => |l| try self.emit_direct_except_upd(l, sp),
            .at => try self.fmt("    if (!has_at) TTLA_VM_BAIL(); s{d} = at_val;\n", .{sp}),
            .save_at => try self.fmt("    at_val = s{d}; has_at = true;\n", .{sp - 1}),
            .guard_bail_if_false => try self.fmt(
                "    if (s{d} > 1ULL) TTLA_VM_BAIL(); if (s{d} == 0ULL) {s}\n",
                .{ sp - 1, sp - 1, bail_stmt },
            ),
            .emit_state => {
                try self.str(
                    "    if (!word_eql(asgn, K_STATE_MASK) ||\n" ++
                        "        (logical & K_REQUIRED_ASSIGNMENTS) != K_REQUIRED_ASSIGNMENTS)\n" ++
                        "        TTLA_VM_BAIL();\n" ++
                        "    emit_candidate(cur, st, inv_mask, params, frontier_out,\n" ++
                        "        out_count, violation_flag, violation_out,\n" ++
                        "        visited_primary, visited_slots, tg_stage, tg_count,\n" ++
                        "        local_gen, local_emitted);\n",
                );
                if (!in_loop) try self.str("    return;\n");
            },
            .bail => try self.str("    TTLA_VM_BAIL();\n"),
            else => try self.emit_direct_op_write(op, sp, fast),
        }
    }

    fn emit_direct_field_write(
        self: *Emitter,
        f: ir.Field,
        sp: u8,
        is_patch: bool,
        fast: bool,
    ) Allocator.Error!void {
        assert(sp >= 1 and sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        try self.fmt(
            "    {{ u64 enc = 0ULL;\n" ++
                "      if (!vm_encode_field(s{d}, {d}u, 0x{x}ULL,\n" ++
                "          {s}, {d}, enc)) TTLA_VM_BAIL();\n",
            .{
                sp - 1,
                f.width,
                f.max_code,
                if (f.int_base != null) "true" else "false",
                f.int_base orelse 0,
            },
        );
        if (fast) {
            try self.fmt("      st = set_field(st, {d}u, {d}u, enc);\n", .{ f.offset, f.width });
            if (!is_patch) {
                try self.fmt("      asgn = set_field(asgn, {d}u, {d}u, 0x{x}ULL);\n", .{
                    f.offset, f.width, ir.mask64(f.width),
                });
            }
            try self.str("    }\n");
        } else {
            try self.fmt(
                "      if (!vm_write_range(st, asgn, {d}u, {d}u, enc, {s}))\n" ++
                    "          TTLA_VM_BAIL(); }}\n",
                .{ f.offset, f.width, if (is_patch) "true" else "false" },
            );
        }
        if (f.assignment) |slot| try self.fmt("    logical |= (1ULL << {d}u);\n", .{slot});
    }

    fn emit_direct_op_write(self: *Emitter, op: GpuOp, sp: u8, fast: bool) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .assign_field, .patch_field => |f| try self.emit_direct_field_write(
                f,
                sp,
                op == .patch_field,
                fast,
            ),
            .or_bit, .patch_bit_set => |b| {
                if (fast) {
                    try self.fmt("    st = set_bit(st, {d}u);", .{b});
                    if (op == .or_bit) try self.fmt(" asgn = set_bit(asgn, {d}u);", .{b});
                    try self.str("\n");
                } else {
                    try self.fmt(
                        "    if (!vm_write_range(st, asgn, {d}u, 1u, 1ULL, {s})) TTLA_VM_BAIL();\n",
                        .{ b, if (op == .patch_bit_set) "true" else "false" },
                    );
                }
            },
            .clear_bit, .patch_bit_clear => |b| {
                if (fast) {
                    try self.fmt("    st = clear_bit(st, {d}u);", .{b});
                    if (op == .clear_bit) try self.fmt(" asgn = set_bit(asgn, {d}u);", .{b});
                    try self.str("\n");
                } else {
                    try self.fmt(
                        "    if (!vm_write_range(st, asgn, {d}u, 1u, 0ULL, {s})) TTLA_VM_BAIL();\n",
                        .{ b, if (op == .patch_bit_clear) "true" else "false" },
                    );
                }
            },
            .patch_bit_set_dyn => try self.fmt(
                "    if (s{d} >= K_TOTAL_BITS ||\n" ++
                    "        !vm_write_range(st, asgn, (u32)s{d}, 1u, 1ULL, true))\n" ++
                    "        TTLA_VM_BAIL();\n",
                .{ sp - 1, sp - 1 },
            ),
            .unchanged, .copy_unchanged, .write_zero_mask => try self.emit_direct_mask_write(
                op,
                fast,
            ),
            .mark_assigned => |l| try self.fmt("    logical |= (1ULL << {d}u);\n", .{l}),
            else => try self.emit_direct_op_extra(op, sp),
        }
    }

    fn emit_direct_mask_write(self: *Emitter, op: GpuOp, fast: bool) Allocator.Error!void {
        assert(op == .unchanged or op == .copy_unchanged or op == .write_zero_mask);
        assert(self.buf.items.len <= self.buf.capacity);
        const m = switch (op) {
            .unchanged => |mask| mask,
            .copy_unchanged => |c| c.mask,
            .write_zero_mask => |mask| mask,
            else => unreachable,
        };
        if (fast) {
            if (op == .write_zero_mask) {
                try self.str("    st = word_and(st, word_not(");
                try self.emit_word_lit(m);
                try self.str(")); asgn = word_or(asgn, ");
                try self.emit_word_lit(m);
                try self.str(");\n");
            } else {
                try self.str("    st = word_or(word_and(st, word_not(");
                try self.emit_word_lit(m);
                try self.str(")), word_and(cur, ");
                try self.emit_word_lit(m);
                try self.str("));\n    asgn = word_or(asgn, ");
                try self.emit_word_lit(m);
                try self.str(");\n");
            }
        } else {
            const val_expr = if (op == .write_zero_mask) "word_zero()" else "cur";
            try self.fmt("    if (!vm_write_mask(st, asgn, {s}, ", .{val_expr});
            try self.emit_word_lit(m);
            try self.str(")) TTLA_VM_BAIL();\n");
        }
        if (op == .copy_unchanged) {
            try self.fmt("    logical |= 0x{x}ULL;\n", .{op.copy_unchanged.logical});
        }
    }

    fn emit_direct_op_extra(self: *Emitter, op: GpuOp, sp: u8) Allocator.Error!void {
        assert(sp <= 64);
        assert(self.buf.items.len <= self.buf.capacity);
        switch (op) {
            .lut_lookup => |r| try self.fmt(
                "    if (s{d} >= {d}ULL) TTLA_VM_BAIL(); s{d} = K_VALUES[{d}u + (u32)s{d}];\n",
                .{ sp - 1, r.len, sp - 1, r.start, sp - 1 },
            ),
            .pop_count => |m| {
                try self.fmt("    s{d} = (u64)word_popcount(cur, ", .{sp});
                try self.emit_word_lit(m);
                try self.str(");\n");
            },
            .pop_rule => |r| {
                try self.str("    { u32 n = word_popcount(cur, ");
                try self.emit_word_lit(r.nbr_mask);
                try self.fmt(
                    "); if (n >= 64u) TTLA_VM_BAIL();\n" ++
                        "      u64 lut = test_bit(cur, {d}u) ? 0x{x}ULL : 0x{x}ULL;\n" ++
                        "      s{d} = (lut >> n) & 1ULL; }}\n",
                    .{ r.self_bit, r.alive_lut, r.dead_lut, sp },
                );
            },
            .test_mask_any => |m| {
                try self.fmt("    s{d} = !word_eql(word_and(cur, ", .{sp});
                try self.emit_word_lit(m);
                try self.str("), word_zero()) ? 1ULL : 0ULL;\n");
            },
            .test_mask_all => |m| {
                try self.fmt("    s{d} = word_eql(word_and(cur, ", .{sp});
                try self.emit_word_lit(m);
                try self.str("), ");
                try self.emit_word_lit(m);
                try self.str(") ? 1ULL : 0ULL;\n");
            },
            .test_mask_none => |m| {
                try self.fmt("    s{d} = word_eql(word_and(cur, ", .{sp});
                try self.emit_word_lit(m);
                try self.str("), word_zero()) ? 1ULL : 0ULL;\n");
            },
            .bool_pop_grid => |r| try self.fmt(
                "    for (u32 ci = {d}u; ci < {d}u; ++ci) {{\n" ++
                    "        PopCellSpec c = K_POP_CELLS[ci];\n" ++
                    "        if (c.self_bit >= K_TOTAL_BITS) TTLA_VM_BAIL();\n" ++
                    "        u32 n = word_popcount(cur, c.nbr_mask);\n" ++
                    "        if (n >= 64u) TTLA_VM_BAIL();\n" ++
                    "        u64 lut = test_bit(cur, c.self_bit) ? c.alive_lut : c.dead_lut;\n" ++
                    "        if (!vm_write_range(st, asgn, c.out_bit, 1u,\n" ++
                    "            (lut >> n) & 1ULL, false)) TTLA_VM_BAIL();\n    }}\n",
                .{ r.start, r.start + r.len },
            ),
            else => unreachable,
        }
    }

    fn emit_direct_fcn_index(self: *Emitter, r: ir.FunctionRead, sp: u8) Allocator.Error!void {
        assert(r.layout < self.prog.functions.len and sp >= 1);
        const fc = self.prog.functions[r.layout];
        const sw = if (r.source == .next) "st" else "cur";
        const stride = if (fc.stride == 0) fc.first.width else fc.stride;
        try self.fmt("    {{ u32 idx = {d}u;\n", .{fc.count});
        if (fc.keys) |kr| {
            try self.fmt(
                "      for (u32 i = 0u; i < {d}u; ++i)\n" ++
                    "          if (K_VALUES[{d}u + i] == s{d}) {{ idx = i; break; }}\n",
                .{ fc.count, kr.start, sp - 1 },
            );
        } else {
            try self.fmt(
                "      i32 ki = 0; if (!vm_as_i32(s{d}, ki)) TTLA_VM_BAIL();\n" ++
                    "      i64 d = (i64)ki - (i64)({d});\n" ++
                    "      if (d >= 0LL && d < (i64){d}u) idx = (u32)d;\n",
                .{ sp - 1, fc.key_base, fc.count },
            );
        }
        try self.fmt(
            "      if (idx >= {d}u) TTLA_VM_BAIL();\n" ++
                "      u32 off = {d}u + idx * {d}u;\n" ++
                "      if ({d}u > 64u || off > K_TOTAL_BITS ||\n" ++
                "          {d}u > K_TOTAL_BITS - off) TTLA_VM_BAIL();\n",
            .{ fc.count, fc.first.offset, stride, fc.first.width, fc.first.width },
        );
        if (r.source == .next) {
            if (fc.first.width > 0) {
                try self.fmt(
                    "      if (get_field(asgn, off, {d}u) != 0x{x}ULL) TTLA_VM_BAIL();\n",
                    .{ fc.first.width, ir.mask64(fc.first.width) },
                );
            } else if (fc.first.assignment) |slot| {
                try self.fmt(
                    "      if ((logical & (1ULL << {d}u)) == 0ULL) TTLA_VM_BAIL();\n",
                    .{slot},
                );
            }
        }
        try self.fmt(
            "      u64 raw = get_field({s}, off, {d}u);\n" ++
                "      if (!vm_decode_field(raw, 0x{x}ULL, {s}, {d}, s{d})) TTLA_VM_BAIL(); }}\n",
            .{
                sw,
                fc.first.width,
                fc.first.max_code,
                if (fc.first.int_base != null) "true" else "false",
                fc.first.int_base orelse 0,
                sp - 1,
            },
        );
    }

    fn emit_direct_except_upd(self: *Emitter, layout: u32, sp: u8) Allocator.Error!void {
        assert(layout < self.prog.functions.len and sp >= 2);
        const fc = self.prog.functions[layout];
        const stride = if (fc.stride == 0) fc.first.width else fc.stride;
        try self.fmt("    {{ u32 idx = {d}u;\n", .{fc.count});
        if (fc.keys) |kr| {
            try self.fmt(
                "      for (u32 i = 0u; i < {d}u; ++i)\n" ++
                    "          if (K_VALUES[{d}u + i] == s{d}) {{ idx = i; break; }}\n",
                .{ fc.count, kr.start, sp - 2 },
            );
        } else {
            try self.fmt(
                "      i32 ki = 0; if (!vm_as_i32(s{d}, ki)) TTLA_VM_BAIL();\n" ++
                    "      i64 d = (i64)ki - (i64)({d});\n" ++
                    "      if (d >= 0LL && d < (i64){d}u) idx = (u32)d;\n",
                .{ sp - 2, fc.key_base, fc.count },
            );
        }
        try self.fmt(
            "      if (idx >= {d}u) TTLA_VM_BAIL(); u64 enc = 0ULL;\n" ++
                "      if (!vm_encode_field(s{d}, {d}u, 0x{x}ULL,\n" ++
                "          {s}, {d}, enc)) TTLA_VM_BAIL();\n" ++
                "      u32 off = {d}u + idx * {d}u;\n" ++
                "      if (!vm_write_range(st, asgn, off, {d}u, enc, true))\n" ++
                "          TTLA_VM_BAIL(); }}\n",
            .{
                fc.count,
                sp - 1,
                fc.first.width,
                fc.first.max_code,
                if (fc.first.int_base != null) "true" else "false",
                fc.first.int_base orelse 0,
                fc.first.offset,
                stride,
                fc.first.width,
            },
        );
        if (fc.first.assignment) |slot| try self.fmt("    logical |= (1ULL << {d}u);\n", .{slot});
    }

    fn emit_kernel_action_call(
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
                    "          emit_candidate(cur, nxt, 0x{x:0>16}ULL,\n" ++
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
};

const DirectLoopEmit = struct {
    pc: usize,
    slot: u4,
    mode: ir.LoopMode,
    base_sp: u8,
    uses_at: bool,
};

const NeGuardMatch = struct {
    off: u16,
    w: u8,
    val: u64,
};

fn match_ne_guard5(
    tape: []const GpuOp,
    plan: *const DirectActPlan,
    pc: usize,
) ?NeGuardMatch {
    assert(pc + 5 <= tape.len);
    assert(tape.len <= max_direct_ops);
    if (plan.labels[pc + 1] or plan.labels[pc + 2] or
        plan.labels[pc + 3] or plan.labels[pc + 4]) return null;
    const rf = switch (tape[pc]) {
        .read_field => |r| r,
        else => return null,
    };
    if (rf.source != .current or rf.field.int_base != null) return null;
    if (rf.field.width == 0 or rf.field.width > 8) return null;
    if (rf.field.max_code != ir.mask64(rf.field.width)) return null;
    const val = switch (tape[pc + 1]) {
        .push => |v| v,
        else => return null,
    };
    if (val > rf.field.max_code) return null;
    if (tape[pc + 2] != .eq or tape[pc + 3] != .bool_not or
        tape[pc + 4] != .guard_bail_if_false) return null;
    return .{ .off = rf.field.offset, .w = rf.field.width, .val = val };
}

fn seq_write_flags(w: ir.SequenceWrite) u8 {
    assert(w.to <= std.math.maxInt(u32));
    assert(w.from.layout <= std.math.maxInt(u32));
    return @as(u8, @intFromBool(w.from.source == .next)) |
        (@as(u8, @intFromBool(w.patch)) << 1);
}

fn encode_const_field(f: ir.Field, c: u64) ?u64 {
    assert(f.width <= 64);
    const raw: u64 = if (f.int_base) |base| blk: {
        const s: i64 = @bitCast(c);
        if (s < std.math.minInt(i32) or s > std.math.maxInt(i32)) return null;
        const d = s - base;
        if (d < 0) return null;
        break :blk @intCast(d);
    } else c;
    if (raw > f.max_code or raw > ir.mask64(f.width)) return null;
    assert(raw <= ir.mask64(f.width));
    return raw;
}

fn dedup_live_patterns(
    prog: *const GpuProgram,
    r: ir.Range,
    out: *[max_pat_opt]MaskPat,
) ?usize {
    const kind = prog.word_kind;
    assert(r.start + r.len <= prog.pattern_masks.len);
    assert(prog.pattern_masks.len == prog.pattern_values.len);
    const outside = gpu_ir.word_not(kind, prog.state_mask);
    var n: usize = 0;
    for (0..r.len) |i| {
        const m = prog.pattern_masks[r.start + i];
        const v = prog.pattern_values[r.start + i];
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, m, v), v)) continue;
        const req_out = gpu_ir.word_and(kind, gpu_ir.word_and(kind, m, outside), v);
        if (!gpu_ir.word_eql(kind, req_out, gpu_ir.word_zero)) continue;
        var dup = false;
        for (out[0..n]) |ex| {
            if (gpu_ir.word_eql(kind, ex.m, m) and gpu_ir.word_eql(kind, ex.v, v)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (n >= max_pat_opt) return null;
        out[n] = .{ .m = m, .v = v };
        n += 1;
    }
    return n;
}

fn add_unique_pat(kind: WordKind, buf: *[max_pat_opt]MaskPat, len: *usize, p: MaskPat) bool {
    assert(len.* <= max_pat_opt);
    assert(!gpu_ir.word_eql(kind, p.m, gpu_ir.word_zero));
    for (buf[0..len.*]) |ex| {
        if (gpu_ir.word_eql(kind, ex.m, p.m) and gpu_ir.word_eql(kind, ex.v, p.v)) return true;
    }
    if (len.* >= max_pat_opt) return false;
    buf[len.*] = p;
    len.* += 1;
    return true;
}

fn collect_partners(
    kind: WordKind,
    pats: []const MaskPat,
    seeds: []const MaskPat,
    out: *[max_pat_opt]MaskPat,
    out_len: *usize,
) bool {
    assert(pats.len <= max_pat_opt and out_len.* <= max_pat_opt);
    assert(seeds.len > 0);
    for (seeds) |s| {
        for (pats) |p| {
            if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, p.m, s.m), s.m)) continue;
            if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, p.v, s.m), s.v)) continue;
            const pm = gpu_ir.word_and(kind, p.m, gpu_ir.word_not(kind, s.m));
            if (gpu_ir.word_eql(kind, pm, gpu_ir.word_zero)) continue;
            const part: MaskPat = .{ .m = pm, .v = gpu_ir.word_and(kind, p.v, pm) };
            if (!add_unique_pat(kind, out, out_len, part)) return false;
        }
    }
    return true;
}

fn try_bipartite_factor(
    kind: WordKind,
    pats: []const MaskPat,
    out_a: *[max_pat_opt]MaskPat,
    out_b: *[max_pat_opt]MaskPat,
) ?[2]usize {
    assert(pats.len <= max_pat_opt);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    if (pats.len < 4) return null;
    const p0 = pats[0];
    var seed_a: ?MaskPat = null;
    for (pats[1..]) |pj| {
        const c = gpu_ir.word_and(kind, p0.m, pj.m);
        if (gpu_ir.word_eql(kind, c, gpu_ir.word_zero) or gpu_ir.word_eql(kind, c, p0.m)) continue;
        const va = gpu_ir.word_and(kind, p0.v, c);
        if (gpu_ir.word_eql(kind, va, gpu_ir.word_and(kind, pj.v, c))) {
            seed_a = .{ .m = c, .v = va };
            break;
        }
    }
    const a0 = seed_a orelse return null;
    var nb: usize = 0;
    if (!collect_partners(kind, pats, &.{a0}, out_b, &nb) or nb < 2) return null;
    var na: usize = 0;
    if (!collect_partners(kind, pats, out_b[0..@min(nb, 2)], out_a, &na) or na < 2) return null;
    if (!collect_partners(kind, pats, out_a[0..@min(na, 2)], out_b, &nb)) return null;
    if (na + nb > pats.len) return null;
    if (!verify_bipartite(kind, pats, out_a[0..na], out_b[0..nb])) return null;
    return .{ na, nb };
}

fn verify_bipartite(
    kind: WordKind,
    pats: []const MaskPat,
    a_set: []const MaskPat,
    b_set: []const MaskPat,
) bool {
    assert(pats.len <= max_pat_opt);
    assert(a_set.len >= 2 and b_set.len >= 2);
    var covered: [max_pat_opt]bool = @splat(false);
    for (a_set) |a| {
        for (b_set) |b| {
            const ov = gpu_ir.word_and(kind, a.m, b.m);
            if (!gpu_ir.word_eql(kind, ov, gpu_ir.word_zero)) {
                const av = gpu_ir.word_and(kind, a.v, ov);
                const bv = gpu_ir.word_and(kind, b.v, ov);
                if (gpu_ir.word_eql(kind, av, bv)) return false;
                continue;
            }
            const cm = gpu_ir.word_or(kind, a.m, b.m);
            const cv = gpu_ir.word_or(kind, a.v, b.v);
            var found = false;
            for (pats, 0..) |p, pi| {
                if (gpu_ir.word_eql(kind, p.m, cm) and gpu_ir.word_eql(kind, p.v, cv)) {
                    covered[pi] = true;
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
    }
    for (covered[0..pats.len]) |c| if (!c) return false;
    return true;
}

fn try_swar_lane_disj(kind: WordKind, pats: []const MaskPat) ?SwarDisj {
    assert(pats.len > 0);
    const lanes = gpu_ir.kind_lanes(kind);
    assert(lanes >= 1 and lanes <= 8);
    var res: SwarDisj = .{
        .width = 0,
        .lane_lo = @splat(0),
        .lane_xor = @splat(0),
        .active_lanes = 0,
    };
    var lane_used: [8]u64 = @splat(0);
    var ref_val: u64 = 0;
    for (pats, 0..) |p, idx| {
        var hit_lane: ?u8 = null;
        for (0..lanes) |li| {
            if (p.m[li] != 0) {
                if (hit_lane != null) return null;
                hit_lane = @intCast(li);
            }
        }
        const lane = hit_lane orelse return null;
        const ml = p.m[lane];
        const vl = p.v[lane];
        if ((lane_used[lane] & ml) != 0) return null;
        const off: u6 = @intCast(@ctz(ml));
        const shifted_m = ml >> off;
        const w: u8 = @intCast(@popCount(shifted_m));
        if (w == 0 or w > 8 or shifted_m != ir.mask64(w)) return null;
        if (@as(u32, off) + w > 64) return null;
        const val = (vl >> off) & ir.mask64(w);
        if (idx == 0) {
            res.width = w;
            ref_val = val;
        } else if (w != res.width or val != ref_val) {
            return null;
        }
        lane_used[lane] |= ml;
        res.lane_lo[lane] |= @as(u64, 1) << off;
        res.lane_xor[lane] |= (ir.mask64(w) ^ val) << off;
        res.active_lanes |= @as(u8, 1) << @intCast(lane);
    }
    return res;
}

fn fast_pred_needs_patterns(prog: *const GpuProgram, fp: GpuFastPred) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.pattern_masks.len == prog.pattern_values.len);
    const r = switch (fp) {
        .reject_patterns => |rng| rng,
        else => return false,
    };
    var pats: [max_pat_opt]MaskPat = undefined;
    const n = dedup_live_patterns(prog, r, &pats) orelse return true;
    if (n == 0) return false;
    var a_buf: [max_pat_opt]MaskPat = undefined;
    var b_buf: [max_pat_opt]MaskPat = undefined;
    if (try_bipartite_factor(prog.word_kind, pats[0..n], &a_buf, &b_buf) != null) return false;
    if (try_swar_lane_disj(prog.word_kind, pats[0..n]) != null) return false;
    return true;
}

const LoopAnaInfo = struct {
    end_pc: u32,
    mode: ir.LoopMode,
    entry_sp: u8,
    id: u16,
};

fn analyze_direct_loops(
    tape: []const GpuOp,
    entry: u32,
    loop_id_at: *[max_direct_ops + 1]u16,
    plan: *DirectActPlan,
) bool {
    assert(entry < tape.len and tape.len <= max_direct_ops);
    assert(loop_id_at.len == max_direct_ops + 1);
    var lstack: [8]LoopAnaInfo = undefined;
    var lc: u8 = 0;
    var next_id: u16 = 1;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        const cur_id: u16 = if (lc > 0) lstack[lc - 1].id else 0;
        loop_id_at[pc] = cur_id;
        plan.loop_depth[pc] = lc;
        plan.loop_mode_at[pc] = if (lc > 0) @backingInt(lstack[lc - 1].mode) else 0;
        switch (tape[pc]) {
            .loop_int, .loop_idx, .loop_set_bit => {
                if (lc >= 8) return false;
                const l: ir.Loop = switch (tape[pc]) {
                    .loop_int => |x| x,
                    .loop_idx => |x| x.loop,
                    .loop_set_bit => |x| x.loop,
                    else => unreachable,
                };
                if (l.end <= pc + 1 or l.end > tape.len) return false;
                if (tape[l.end - 1] != .loop_end) return false;
                plan.uses_loops = true;
                plan.used_locs |= @as(u16, 1) << l.slot;
                lstack[lc] = .{ .end_pc = l.end, .mode = l.mode, .entry_sp = 0, .id = next_id };
                next_id += 1;
                lc += 1;
            },
            .loop_end => {
                if (lc == 0 or pc != lstack[lc - 1].end_pc - 1) return false;
                lc -= 1;
            },
            else => {},
        }
    }
    loop_id_at[tape.len] = 0;
    return lc == 0;
}

fn merge_sp(slot: *?u8, sp: u8) bool {
    assert(sp <= 64);
    if (slot.*) |cur| {
        assert(cur <= 64);
        return cur == sp;
    }
    slot.* = sp;
    return true;
}

fn op_stack_io(op: GpuOp) ?[2]u8 {
    assert(@backingInt(op) <= @backingInt(GpuOp.bail));
    return switch (op) {
        .push,
        .load_local,
        .read_bit,
        .read_next_bit,
        .read_field,
        .pop_count,
        .pop_rule,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        .seq_len,
        .seq_head,
        .at,
        => .{ 0, 1 },
        .drop,
        .store_local,
        .save_at,
        .seq_append,
        .assign_field,
        .patch_field,
        .patch_bit_set_dyn,
        => .{ 1, 0 },
        .dup => .{ 1, 2 },
        .bool_not,
        .int_neg,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .set_card,
        .seq_index,
        .fcn_index,
        .lut_lookup,
        => .{ 1, 1 },
        .eq,
        .int_cmp,
        .int_add,
        .int_sub,
        .int_mul,
        .int_div_floor,
        .int_mod,
        .set_union,
        .set_inter,
        .set_diff,
        .set_subseteq,
        .set_bit_test,
        .set_add_int,
        .set_rem_int,
        => .{ 2, 1 },
        .except_update => .{ 2, 0 },
        .seq_tail,
        .seq_copy,
        .or_bit,
        .clear_bit,
        .patch_bit_set,
        .patch_bit_clear,
        .unchanged,
        .copy_unchanged,
        .mark_assigned,
        .write_zero_mask,
        .bool_pop_grid,
        => .{ 0, 0 },
        .emit_state_mult, .host_eval_scalar, .host_write_place => null,
        else => null,
    };
}

fn is_direct_write_op(op: GpuOp) bool {
    assert(@backingInt(op) <= @backingInt(GpuOp.bail));
    assert(@sizeOf(GpuOp) > 0);
    return switch (op) {
        .assign_field,
        .patch_field,
        .or_bit,
        .clear_bit,
        .patch_bit_set,
        .patch_bit_clear,
        .patch_bit_set_dyn,
        .except_update,
        .unchanged,
        .copy_unchanged,
        .mark_assigned,
        .write_zero_mask,
        .bool_pop_grid,
        .seq_tail,
        .seq_append,
        .seq_copy,
        => true,
        else => false,
    };
}

fn direct_field_mask(prog: *const GpuProgram, f: ir.Field) ?WordVal {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    if (f.width > 64 or f.offset > prog.total_bits or f.width > prog.total_bits - f.offset) {
        return null;
    }
    assert(@as(u32, f.offset) + f.width <= prog.total_bits);
    return gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, ir.mask64(f.width));
}

fn direct_fcn_write_mask(prog: *const GpuProgram, layout: u32) WordVal {
    const kind = prog.word_kind;
    assert(layout < prog.functions.len);
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    const fc = prog.functions[layout];
    const stride: u32 = if (fc.stride == 0) fc.first.width else fc.stride;
    var mask = gpu_ir.word_zero;
    for (0..fc.count) |i| {
        const off: u64 = @as(u64, fc.first.offset) + @as(u64, @intCast(i)) * stride;
        if (off > prog.total_bits or fc.first.width > prog.total_bits - off) return prog.state_mask;
        var f = fc.first;
        f.offset = @intCast(off);
        const fm = direct_field_mask(prog, f) orelse return prog.state_mask;
        mask = gpu_ir.word_or(kind, mask, fm);
    }
    return mask;
}

fn direct_seq_write_mask(prog: *const GpuProgram, layout: u32) WordVal {
    const kind = prog.word_kind;
    assert(layout < prog.sequences.len);
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    const sq = prog.sequences[layout];
    var mask = direct_field_mask(prog, sq.len) orelse return prog.state_mask;
    const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
    for (0..sq.capacity) |i| {
        const off: u64 = @as(u64, sq.first.offset) + @as(u64, @intCast(i)) * stride;
        if (off > prog.total_bits or sq.first.width > prog.total_bits - off) return prog.state_mask;
        var f = sq.first;
        f.offset = @intCast(off);
        const fm = direct_field_mask(prog, f) orelse return prog.state_mask;
        mask = gpu_ir.word_or(kind, mask, fm);
    }
    return mask;
}

fn step_direct_asgn_write(
    prog: *const GpuProgram,
    wm: WordVal,
    patch: bool,
    may: *WordVal,
    must: *WordVal,
) bool {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    const in_mask = gpu_ir.word_eql(kind, gpu_ir.word_and(kind, wm, prog.state_mask), wm);
    const ok = if (patch)
        gpu_ir.word_eql(kind, gpu_ir.word_and(kind, must.*, wm), wm)
    else
        gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may.*, wm), gpu_ir.word_zero);
    may.* = gpu_ir.word_or(kind, may.*, wm);
    must.* = gpu_ir.word_or(kind, must.*, wm);
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may.*, must.*), must.*));
    return in_mask and ok;
}

fn step_direct_asgn_op(
    prog: *const GpuProgram,
    op: GpuOp,
    may: *WordVal,
    must: *WordVal,
    must_log: *u64,
) bool {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may.*, must.*), must.*));
    switch (op) {
        .read_next_bit => |b| {
            if (b >= prog.total_bits) return false;
            const rm = gpu_ir.word_set_bit(kind, gpu_ir.word_zero, b);
            return gpu_ir.word_eql(kind, gpu_ir.word_and(kind, must.*, rm), rm);
        },
        .read_field => |r| {
            if (r.source != .next) return false;
            const rm = direct_field_mask(prog, r.field) orelse return false;
            if (r.field.width > 0) {
                return gpu_ir.word_eql(kind, gpu_ir.word_and(kind, must.*, rm), rm);
            }
            if (r.field.assignment) |slot| return (must_log.* & (@as(u64, 1) << slot)) != 0;
            return true;
        },
        .assign_field, .patch_field => |f| {
            const wm = direct_field_mask(prog, f) orelse {
                may.* = prog.state_mask;
                return false;
            };
            const fast = step_direct_asgn_write(prog, wm, op == .patch_field, may, must);
            if (f.assignment) |slot| must_log.* |= @as(u64, 1) << slot;
            return fast;
        },
        .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| {
            if (b >= prog.total_bits) {
                may.* = prog.state_mask;
                return false;
            }
            const wm = gpu_ir.word_set_bit(kind, gpu_ir.word_zero, b);
            const patch = op == .patch_bit_set or op == .patch_bit_clear;
            return step_direct_asgn_write(prog, wm, patch, may, must);
        },
        .unchanged => |m| return step_direct_asgn_write(prog, m, false, may, must),
        .copy_unchanged => |c| {
            const fast = step_direct_asgn_write(prog, c.mask, false, may, must);
            must_log.* |= c.logical;
            return fast;
        },
        .write_zero_mask => |m| return step_direct_asgn_write(prog, m, false, may, must),
        .mark_assigned => |slot| {
            must_log.* |= @as(u64, 1) << slot;
            return false;
        },
        .except_update => |l| {
            may.* = gpu_ir.word_or(kind, may.*, direct_fcn_write_mask(prog, l));
            return false;
        },
        .seq_tail, .seq_append, .seq_copy => |w| {
            may.* = gpu_ir.word_or(kind, may.*, direct_seq_write_mask(prog, w.to));
            return false;
        },
        .patch_bit_set_dyn, .bool_pop_grid => {
            may.* = prog.state_mask;
            return false;
        },
        else => return false,
    }
}

fn merge_asgn_edge(
    kind: WordKind,
    target: usize,
    may: WordVal,
    must: WordVal,
    log: u64,
    seen: *[max_direct_ops + 1]bool,
    may_arr: []WordVal,
    must_arr: []WordVal,
    log_arr: *[max_direct_ops + 1]u64,
) void {
    assert(target < may_arr.len and may_arr.len == must_arr.len);
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may, must), must));
    if (!seen[target]) {
        seen[target] = true;
        may_arr[target] = may;
        must_arr[target] = must;
        log_arr[target] = log;
        return;
    }
    may_arr[target] = gpu_ir.word_or(kind, may_arr[target], may);
    must_arr[target] = gpu_ir.word_and(kind, must_arr[target], must);
    log_arr[target] &= log;
}

fn analyze_direct_asgn_cfg(
    gpa: Allocator,
    prog: *const GpuProgram,
    tape: []const GpuOp,
    entry: u32,
    plan: *DirectActPlan,
) Allocator.Error!void {
    const kind = prog.word_kind;
    assert(plan.uses_jumps and !plan.uses_loops);
    assert(entry < tape.len and tape.len <= max_direct_ops);
    const may_arr = try gpa.alloc(WordVal, tape.len + 1);
    defer gpa.free(may_arr);
    const must_arr = try gpa.alloc(WordVal, tape.len + 1);
    defer gpa.free(must_arr);
    var seen: [max_direct_ops + 1]bool = @splat(false);
    var log_arr: [max_direct_ops + 1]u64 = @splat(0);
    seen[entry] = true;
    may_arr[entry] = gpu_ir.word_zero;
    must_arr[entry] = gpu_ir.word_zero;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        if (!seen[pc]) continue;
        var may = may_arr[pc];
        var must = must_arr[pc];
        var log = log_arr[pc];
        plan.fast_chk[pc] = step_direct_asgn_op(prog, tape[pc], &may, &must, &log);
        switch (tape[pc]) {
            .jump => |t| merge_asgn_edge(
                kind,
                t,
                may,
                must,
                log,
                &seen,
                may_arr,
                must_arr,
                &log_arr,
            ),
            .jump_if_false, .jump_if_true => |t| {
                merge_asgn_edge(kind, t, may, must, log, &seen, may_arr, must_arr, &log_arr);
                merge_asgn_edge(kind, pc + 1, may, must, log, &seen, may_arr, must_arr, &log_arr);
            },
            .emit_state, .bail => {},
            else => merge_asgn_edge(
                kind,
                pc + 1,
                may,
                must,
                log,
                &seen,
                may_arr,
                must_arr,
                &log_arr,
            ),
        }
    }
}

fn analyze_direct_asgn_linear(
    prog: *const GpuProgram,
    tape: []const GpuOp,
    entry: u32,
    plan: *DirectActPlan,
) void {
    assert(!plan.uses_jumps);
    assert(entry < tape.len and tape.len <= max_direct_ops);
    var may = gpu_ir.word_zero;
    var must = gpu_ir.word_zero;
    var log: u64 = 0;
    var saved_may: [8]WordVal = undefined;
    var saved_must: [8]WordVal = undefined;
    var saved_log: [8]u64 = undefined;
    var lc: u8 = 0;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        if (plan.sp_at[pc] == null) continue;
        switch (tape[pc]) {
            .loop_int, .loop_idx, .loop_set_bit => {
                assert(lc < 8);
                saved_may[lc] = may;
                saved_must[lc] = must;
                saved_log[lc] = log;
                lc += 1;
            },
            .loop_end => {
                assert(lc > 0);
                lc -= 1;
                may = saved_may[lc];
                must = saved_must[lc];
                log = saved_log[lc];
            },
            else => plan.fast_chk[pc] = step_direct_asgn_op(prog, tape[pc], &may, &must, &log),
        }
    }
}

fn analyze_direct_action(
    gpa: Allocator,
    prog: *const GpuProgram,
    act: gpu_ir.GpuAction,
) Allocator.Error!?DirectActPlan {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(act.ops.start + act.ops.len <= prog.ops.len);
    if (act.pop_grid != null or act.entry >= act.ops.len or act.ops.len > max_direct_ops) {
        return null;
    }
    const tape = prog.ops[act.ops.start..][0..act.ops.len];
    var plan: DirectActPlan = .{};
    var loop_id_at: [max_direct_ops + 1]u16 = @splat(0);
    if (!analyze_direct_loops(tape, act.entry, &loop_id_at, &plan)) return null;
    if (!analyze_direct_stack(prog, tape, act.entry, &loop_id_at, &plan)) return null;
    if (plan.uses_jumps and plan.uses_loops) return null;
    if (plan.uses_jumps) {
        try analyze_direct_asgn_cfg(gpa, prog, tape, act.entry, &plan);
    } else {
        analyze_direct_asgn_linear(prog, tape, act.entry, &plan);
    }
    return plan;
}

fn step_direct_stack_op(
    prog: *const GpuProgram,
    tape: []const GpuOp,
    pc: usize,
    sp: u8,
    lstack: *[8]LoopAnaInfo,
    lc: *u8,
    loop_id_at: *const [max_direct_ops + 1]u16,
    plan: *DirectActPlan,
) bool {
    assert(pc < tape.len and tape.len <= max_direct_ops);
    assert(lc.* <= 8);
    const floor: u8 = if (lc.* > 0) lstack[lc.* - 1].entry_sp else 0;
    const can_emit = lc.* == 0 or lstack[lc.* - 1].mode == .emit;
    switch (tape[pc]) {
        .jump => |t| {
            if (t <= pc or t > tape.len or loop_id_at[t] != loop_id_at[pc]) return false;
            plan.uses_jumps = true;
            plan.labels[t] = true;
            return merge_sp(&plan.sp_at[t], sp);
        },
        .jump_if_false, .jump_if_true => |t| {
            if (sp < floor + 1 or t <= pc or t > tape.len) return false;
            if (loop_id_at[t] != loop_id_at[pc]) return false;
            plan.uses_jumps = true;
            plan.labels[t] = true;
            return merge_sp(&plan.sp_at[t], sp - 1) and merge_sp(&plan.sp_at[pc + 1], sp - 1);
        },
        .guard_bail_if_false => return sp >= floor + 1 and can_emit and
            merge_sp(&plan.sp_at[pc + 1], sp - 1),
        .loop_int, .loop_idx, .loop_set_bit => {
            const pops: u8 = switch (tape[pc]) {
                .loop_int => 2,
                .loop_set_bit => 1,
                else => 0,
            };
            const l: ir.Loop = switch (tape[pc]) {
                .loop_int => |x| x,
                .loop_idx => |x| x.loop,
                .loop_set_bit => |x| x.loop,
                else => unreachable,
            };
            if (sp < floor + pops or (l.mode == .emit and !can_emit)) return false;
            lstack[lc.*] = .{ .end_pc = l.end, .mode = l.mode, .entry_sp = sp - pops, .id = 0 };
            lc.* += 1;
            return merge_sp(&plan.sp_at[pc + 1], sp - pops);
        },
        .loop_end => {
            lc.* -= 1;
            const top = lstack[lc.*];
            const want: u8 = if (top.mode == .emit) top.entry_sp else top.entry_sp + 1;
            if (sp != want) return false;
            plan.max_sp = @max(plan.max_sp, want);
            return merge_sp(&plan.sp_at[pc + 1], want);
        },
        .emit_state => return lc.* == 0 or
            (can_emit and merge_sp(&plan.sp_at[pc + 1], sp)),
        .bail => return true,
        else => {
            if (!can_emit and is_direct_write_op(tape[pc])) return false;
            const io = op_stack_io(tape[pc]) orelse return false;
            if (!validate_direct_op_refs(prog, tape[pc], plan) or sp < floor + io[0]) return false;
            const nsp = sp - io[0] + io[1];
            if (nsp > 64) return false;
            plan.max_sp = @max(plan.max_sp, nsp);
            return merge_sp(&plan.sp_at[pc + 1], nsp);
        },
    }
}

fn analyze_direct_stack(
    prog: *const GpuProgram,
    tape: []const GpuOp,
    entry: u32,
    loop_id_at: *const [max_direct_ops + 1]u16,
    plan: *DirectActPlan,
) bool {
    assert(entry < tape.len and tape.len <= max_direct_ops);
    assert(plan.sp_at[entry] == null);
    var lstack: [8]LoopAnaInfo = undefined;
    var lc: u8 = 0;
    plan.sp_at[entry] = 0;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        const sp = plan.sp_at[pc] orelse {
            switch (tape[pc]) {
                .loop_int, .loop_idx, .loop_set_bit, .loop_end => return false,
                else => continue,
            }
        };
        if (!step_direct_stack_op(prog, tape, pc, sp, &lstack, &lc, loop_id_at, plan)) return false;
    }
    return lc == 0;
}

fn validate_direct_op_refs(prog: *const GpuProgram, op: GpuOp, plan: *DirectActPlan) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(plan.max_sp <= 64);
    switch (op) {
        .load_local, .store_local => |slot| plan.used_locs |= @as(u16, 1) << slot,
        .at, .save_at => plan.uses_at = true,
        .seq_len, .seq_head, .seq_index => |r| if (r.layout >= prog.sequences.len) return false,
        .seq_tail, .seq_append, .seq_copy => |w| {
            if (w.from.layout >= prog.sequences.len or w.to >= prog.sequences.len) return false;
        },
        .fcn_index => |r| if (r.layout >= prog.functions.len) return false,
        .except_update => |l| if (l >= prog.functions.len) return false,
        else => {},
    }
    return true;
}

fn scan_ops_usage(prog: *const GpuProgram, ops: []const GpuOp, u: *ProgUsage) void {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(ops.len <= prog.ops.len);
    for (ops) |op| {
        switch (op) {
            .lut_lookup, .int_in_slice, .loop_idx => u.needs_k_values = true,
            .seq_len, .seq_head, .seq_index, .seq_tail, .seq_append, .seq_copy => {
                u.needs_k_seqs = true;
            },
            .fcn_index => |r| {
                u.needs_k_fcns = true;
                if (r.layout < prog.functions.len and prog.functions[r.layout].keys != null) {
                    u.needs_k_values = true;
                }
            },
            .except_update => |l| {
                u.needs_k_fcns = true;
                if (l < prog.functions.len and prog.functions[l].keys != null) {
                    u.needs_k_values = true;
                }
            },
            else => {},
        }
    }
}

fn scan_actions_usage(
    gpa: Allocator,
    prog: *const GpuProgram,
    direct_plans: []?DirectActPlan,
    u: *ProgUsage,
) Allocator.Error!bool {
    assert(direct_plans.len == prog.actions.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    var has_direct = false;
    for (prog.actions, 0..) |act, idx| {
        direct_plans[idx] = try analyze_direct_action(gpa, prog, act);
        if (act.pop_grid != null) continue;
        if (direct_plans[idx] != null) {
            has_direct = true;
            const start = act.ops.start + act.entry;
            scan_ops_usage(prog, prog.ops[start .. act.ops.start + act.ops.len], u);
        } else {
            u.needs_vm_act = true;
            const slice = prog.ops[act.ops.start..][0..act.ops.len];
            scan_ops_usage(prog, slice, u);
            for (slice) |op| {
                if (op == .loop_int or op == .loop_idx or op == .loop_set_bit) {
                    u.vm_act_has_loops = true;
                }
            }
        }
    }
    return has_direct;
}

fn compute_prog_usage(
    gpa: Allocator,
    prog: *const GpuProgram,
    direct_plans: []?DirectActPlan,
) Allocator.Error!ProgUsage {
    assert(direct_plans.len == prog.actions.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    var u: ProgUsage = .{};
    if (prog.constraints_fast) |cf| {
        if (fast_pred_needs_patterns(prog, cf)) u.needs_k_patterns = true;
    } else if (prog.constraints) |cr| {
        u.needs_vm_eval = true;
        scan_ops_usage(prog, prog.ops[cr.start..][0..cr.len], &u);
    }
    for (prog.invariants) |inv| {
        if (inv.fast) |fp| {
            if (fast_pred_needs_patterns(prog, fp)) u.needs_k_patterns = true;
        } else {
            u.needs_vm_eval = true;
            scan_ops_usage(prog, prog.ops[inv.ops.start..][0..inv.ops.len], &u);
        }
    }
    for (prog.implied_actions) |r| {
        u.needs_vm_eval = true;
        scan_ops_usage(prog, prog.ops[r.start..][0..r.len], &u);
    }
    for (prog.rule_guards) |rg| {
        if (fast_pred_needs_patterns(prog, rg)) u.needs_k_patterns = true;
    }
    for (prog.rule_updates) |upd| {
        switch (upd) {
            .field => |fu| if (fu.condition) |c| {
                if (fast_pred_needs_patterns(prog, c)) u.needs_k_patterns = true;
            },
            .conditional => |cw| {
                if (fast_pred_needs_patterns(prog, cw.condition)) u.needs_k_patterns = true;
            },
            .sequence => |su| {
                const src = prog.sequences[su.write.from.layout];
                const dst = prog.sequences[su.write.to];
                if (src.first.int_base != dst.first.int_base) u.needs_vm_helpers = true;
                if (su.operation == .append_head) {
                    const hs = prog.sequences[su.operation.append_head];
                    if (hs.first.int_base != dst.first.int_base) u.needs_vm_helpers = true;
                }
            },
        }
    }
    const has_direct = try scan_actions_usage(gpa, prog, direct_plans, &u);
    u.needs_k_ops = u.needs_vm_eval or u.needs_vm_act;
    u.needs_vm_helpers = u.needs_vm_helpers or u.needs_k_ops or has_direct;
    return u;
}

fn cmp_str(c: ir.IntCmp) []const u8 {
    assert(@backingInt(c) <= @backingInt(ir.IntCmp.ge));
    const s = switch (c) {
        .eq => "==",
        .ne => "!=",
        .lt => "<",
        .le => "<=",
        .gt => ">",
        .ge => ">=",
    };
    assert(s.len >= 1 and s.len <= 2);
    return s;
}

/// Emits a complete, self-contained MSL 3.1 or CUDA C++ compute kernel for `prog`, using the
/// dense visited bitmap whenever `gpu_ir.dense_visited_eligible(prog)`.
pub fn emit_kernel(gpa: Allocator, prog: *const GpuProgram, target: Target) Allocator.Error![]u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    return emit_kernel_mode(gpa, prog, target, gpu_ir.select_visited_mode(prog, false));
}

/// Emits the kernel with an explicit visited-set representation (`.dense_bitmap` requires
/// `gpu_ir.dense_visited_eligible(prog)`).
pub fn emit_kernel_mode(
    gpa: Allocator,
    prog: *const GpuProgram,
    target: Target,
    mode: gpu_ir.VisitedMode,
) Allocator.Error![]u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(mode == .hash or gpu_ir.dense_visited_eligible(prog));
    var em: Emitter = .{ .gpa = gpa, .prog = prog, .target = target, .visited_mode = mode };
    errdefer em.deinit();
    em.direct_plans = try gpa.alloc(?DirectActPlan, prog.actions.len);
    defer {
        gpa.free(em.direct_plans);
        em.direct_plans = &.{};
    }
    em.usage = try compute_prog_usage(gpa, prog, em.direct_plans);
    try em.emit_banner();
    try em.emit_preamble();
    try em.emit_word_type_and_ops();
    try em.emit_structs_and_hash_table();
    try em.emit_model_constants();
    try em.emit_vm_helpers();
    try em.emit_invariants_and_constraints();
    try em.emit_delta_helpers();
    try em.emit_candidate_helper();
    try em.emit_vm_action_fn();
    try em.emit_kernel_entry();
    return em.buf.toOwnedSlice(gpa);
}

// =========================================================================
// Tests
// =========================================================================

test "gpu_msl: emits complete MSL 3.1 and CUDA C++ kernels for example specs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const specs = [_][]const u8{
        "examples/tlaplus-examples/transaction_commit/TCommit.tla",
        "examples/tlaplus-examples/transaction_commit/TwoPhase.tla",
        "examples/tlaplus-examples/transaction_commit/PaxosCommit.tla",
        "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
        "examples/tlaplus-examples/PaxosHowToWinATuringAward/MCVoting.tla",
        "examples/fast-suite/Commit/Commit.tla",
        "examples/fast-suite/Pipeline36/Pipeline36.tla",
        "examples/fast-suite/Queue/Queue.tla",
        "examples/fast-suite/GameOfLife/GameOfLife.tla",
        "examples/fast-suite/Philosophers/Philosophers.tla",
    };
    for (specs) |spec_path| {
        std.Io.Dir.cwd().access(io, spec_path, .{}) catch continue;
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_file(gpa, io, spec_path, null, &.{});
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);

        const msl_src = try emit_kernel(gpa, &prog, .msl);
        defer gpa.free(msl_src);
        try testing.expect(std.mem.indexOf(u8, msl_src, "#include <metal_stdlib>") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_step(") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "threadgroup StateWord tg_stage") != null);
        try testing.expect(std.mem.indexOf(
            u8,
            msl_src,
            "atomic_compare_exchange_weak_explicit",
        ) != null);

        const cuda_src = try emit_kernel(gpa, &prog, .cuda);
        defer gpa.free(cuda_src);
        try testing.expect(std.mem.indexOf(
            u8,
            cuda_src,
            "extern \"C\" __global__ void bfs_step(",
        ) != null);
        try testing.expect(std.mem.indexOf(u8, cuda_src, "__shared__ StateWord tg_stage") != null);
        try testing.expect(std.mem.indexOf(u8, cuda_src, "atomicCAS") != null);
    }
}

test "gpu_msl: dense bitmap, hash rehash kernels, and noinline VM emitted per visited mode" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const specs = [_][]const u8{
        "examples/tlaplus-examples/transaction_commit/TCommit.tla",
        "examples/fast-suite/Commit/Commit.tla",
        "examples/tlaplus-examples/lamport_mutex/MCLamportMutex.tla",
    };
    for (specs) |spec_path| {
        std.Io.Dir.cwd().access(io, spec_path, .{}) catch continue;
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_file(gpa, io, spec_path, null, &.{});
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const hash_src = try emit_kernel_mode(gpa, &prog, .msl, .hash);
        defer gpa.free(hash_src);
        try testing.expect(std.mem.indexOf(u8, hash_src, "visited=hash") != null);
        try testing.expect(std.mem.indexOf(u8, hash_src, "kernel void rehash_table(") != null);
        if (prog.hash_layout.strategy != .exact_u32) {
            try testing.expect(std.mem.indexOf(u8, hash_src, "load_slot_msl(old_slots") != null);
        }
        if (prog.actions.len > 0) {
            const ni = "__attribute__((noinline)) static void vm_exec_action(";
            const da = "exec_act_0(";
            const has_act = std.mem.indexOf(u8, hash_src, ni) != null or
                std.mem.indexOf(u8, hash_src, da) != null;
            try testing.expect(has_act);
        }
        if (!gpu_ir.dense_visited_eligible(&prog)) continue;
        const auto_src = try emit_kernel(gpa, &prog, .msl);
        defer gpa.free(auto_src);
        try testing.expect(std.mem.indexOf(u8, auto_src, "visited=dense_bitmap") != null);
        const fetch_or = "atomic_fetch_or_explicit(word, bit";
        try testing.expect(std.mem.indexOf(u8, auto_src, fetch_or) != null);
        try testing.expect(std.mem.indexOf(u8, auto_src, "kernel void rehash_table(") == null);
        const cuda_src = try emit_kernel(gpa, &prog, .cuda);
        defer gpa.free(cuda_src);
        try testing.expect(std.mem.indexOf(u8, cuda_src, "atomicOr(&vis[k >> 5u], bit)") != null);
    }
}

test "gpu_msl: record_violation and exact visited_insert retry weak CAS on expected value" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE MslRetrySpec ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x' = (x + 1) % 4
        \\Inv == x < 3
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const msl_src = try emit_kernel_mode(gpa, &prog, .msl, .hash);
    defer gpa.free(msl_src);

    const rv_hdr = "void record_violation(";
    const rv_start = std.mem.indexOf(u8, msl_src, rv_hdr) orelse return error.TestUnexpectedResult;
    const rv_end_rel = std.mem.indexOf(u8, msl_src[rv_start..], "\n}\n") orelse
        return error.TestUnexpectedResult;
    const rv_fn = msl_src[rv_start .. rv_start + rv_end_rel];
    const retry_pos = std.mem.indexOf(u8, rv_fn, "while (exp == 0u") orelse
        return error.TestUnexpectedResult;
    const cas_pos = std.mem.indexOf(
        u8,
        rv_fn,
        "atomic_compare_exchange_weak_explicit(",
    ) orelse return error.TestUnexpectedResult;
    try testing.expect(retry_pos < cas_pos);
    try testing.expect(std.mem.indexOf(u8, rv_fn, "violation_flag, &exp, kind") != null);
    try testing.expect(std.mem.indexOf(u8, rv_fn, "tries <") != null);

    const vi_hdr = "int visited_insert(";
    const vi_start = std.mem.indexOf(u8, msl_src, vi_hdr) orelse return error.TestUnexpectedResult;
    const vi_end_rel = std.mem.indexOf(u8, msl_src[vi_start..], "\n}\n") orelse
        return error.TestUnexpectedResult;
    const vi_fn = msl_src[vi_start .. vi_start + vi_end_rel];
    try testing.expect(std.mem.indexOf(u8, vi_fn, "while (exp == 0xFFFFFFFFu") != null);
    try testing.expect(std.mem.indexOf(u8, vi_fn, "if (exp == 0xFFFFFFFFu) continue;") == null);
}

test "gpu_msl: div/mod zero, i32 overflow, and tri-state predicate bail emit TTLA_VIOL_BAIL" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE DivZeroBailSpec ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..3
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\BadInv == (1 \div x) = 1
        \\BadCon == (x % (x - x)) = 0
        \\====
    ;
    const cfg_src =
        \\INIT Init
        \\NEXT Next
        \\CONSTRAINT BadCon
        \\INVARIANT TypeOK
        \\INVARIANT BadInv
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const msl_src = try emit_kernel_mode(gpa, &prog, .msl, .hash);
    defer gpa.free(msl_src);

    // Checked i32 narrowing & overflow helpers emitted and used by arithmetic ops.
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_as_i32(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_fit_i32(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_fit_i32((i64)l + (i64)r, res)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_div_floor((i64)l, (i64)r)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_mod_euclid((i64)l, (i64)r)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "(i32)(l + r)") == null);

    // Tri-state predicate returns (-1 = bail, 0 = false, 1 = true) propagate to TTLA_VIOL_BAIL.
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_constraints(StateWord s)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int eval_invariant(StateWord s,") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_all_invariants(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "int check_implied_actions(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "if (con_rc < 0)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "if (inv_rc < 0)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "TTLA_VIOL_BAIL") != null);

    // Cold bytecode interpreter stays noinline to avoid Metal compiler OOM.
    try testing.expect(std.mem.indexOf(
        u8,
        msl_src,
        "__attribute__((noinline)) static bool vm_eval_value(",
    ) != null);
}

test "gpu_msl: MSL SIMD-group ballot compaction, indirect commit kernels, and CUDA wide spin bail" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE WideCompactSpec ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d, e, f, g
        \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023
        \\          /\ d \in 0..1023 /\ e \in 0..1023 /\ f \in 0..1023 /\ g \in 0..1023
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0 /\ f = 0 /\ g = 0
        \\Next ==
        \\  \/ (a < 15 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e, f, g>>)
        \\  \/ (b < 15 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e, f, g>>)
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    const msl_src = try emit_kernel_mode(gpa, &prog, .msl, .hash);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_ballot(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_prefix_exclusive_sum(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_is_first()") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_broadcast_first(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_sum(local_gen)") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_alloc_tg(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "simd_alloc_dev(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void commit_claim_indirect(") != null);
    try testing.expect(
        std.mem.indexOf(u8, msl_src, "kernel void commit_finalize_indirect(") != null,
    );
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void commit_step_indirect(") != null);

    // CUDA wide table: coherent slot helpers and clean -1 bail on 4096-spin timeout.
    const cuda_src = try emit_kernel_mode(gpa, &prog, .cuda, .hash);
    defer gpa.free(cuda_src);
    try testing.expect(std.mem.indexOf(u8, cuda_src, "store_slot_cuda(") != null);
    try testing.expect(std.mem.indexOf(u8, cuda_src, "eql_slot_cuda(") != null);
    const spin_bail = "if ((cur & 3ULL) == 1ULL) return -1;";
    try testing.expect(std.mem.indexOf(u8, cuda_src, spin_bail) != null);
}

test "gpu_msl: asgn conflict/patch checks, unassigned next-reads, and indirect distinct count" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const direct_tla =
        \\---- MODULE MslAsgnDirect ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x' = 1 /\ UNCHANGED x /\ y' = 1)
        \\  \/ (x' = 1 /\ x' = 2 /\ y' = y)
        \\  \/ (y' = x' /\ x' = 1)
        \\  \/ (x' = 0 /\ y' = 0)
        \\====
    ;
    const vm_tla =
        \\---- MODULE MslAsgnVm ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 1
        \\Next == (\A i \in 0..y : i >= 0) /\ x' = (IF y = 1 THEN 1 ELSE 0)
        \\     /\ UNCHANGED x /\ y' = 1
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    // Direct action path: helpers always emitted, overlapping writes & unassigned next-reads
    // checked, and bfs_advance_indirect adds final-wave distinct states before violation exit.
    {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, io, direct_tla, cfg_src);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);

        const msl_src = try emit_kernel_mode(gpa, &prog, .msl, .dense_bitmap);
        defer gpa.free(msl_src);
        try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_write_range(") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_write_mask(") != null);
        try testing.expect(
            std.mem.indexOf(u8, msl_src, "if (!vm_write_mask(st, asgn, cur,") != null,
        );
        try testing.expect(std.mem.indexOf(u8, msl_src, "if (!vm_write_range(st, asgn,") != null);
        try testing.expect(std.mem.indexOf(u8, msl_src, "if (get_field(asgn,") != null);

        // Moderate #2: dist += (u64)add runs before early violation exit in bfs_advance_indirect.
        const adv_hdr = "kernel void bfs_advance_indirect(";
        const adv_start = std.mem.indexOf(u8, msl_src, adv_hdr) orelse
            return error.TestUnexpectedResult;
        const adv_fn = msl_src[adv_start..];
        const add_pos = std.mem.indexOf(u8, adv_fn, "dist += (u64)add;") orelse
            return error.TestUnexpectedResult;
        const viol_pos = std.mem.indexOf(u8, adv_fn, "if (v != 0u)") orelse
            return error.TestUnexpectedResult;
        try testing.expect(add_pos < viol_pos);
    }

    // VM interpreter path (`uses_loops && uses_jumps` forces `vm_exec_action`).
    {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, io, vm_tla, cfg_src);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);

        const msl_src = try emit_kernel_mode(gpa, &prog, .msl, .hash);
        defer gpa.free(msl_src);
        const vm_hdr = "void vm_exec_action(";
        const vm_start = std.mem.indexOf(u8, msl_src, vm_hdr) orelse
            return error.TestUnexpectedResult;
        const vm_fn = msl_src[vm_start..];
        try testing.expect(std.mem.indexOf(u8, vm_fn, "!vm_write_range(st, asgn,") != null);
        try testing.expect(std.mem.indexOf(u8, vm_fn, "!vm_write_mask(st, asgn, cur,") != null);
        try testing.expect(std.mem.indexOf(u8, vm_fn, "!test_bit(asgn, op.u16_a)") != null);
        try testing.expect(std.mem.indexOf(u8, vm_fn, "get_field(asgn, op.u16_a,") != null);
    }
}

test "gpu_msl: OP_SEQ_* helpers emit bounds checks, dense fast path, and indirect BFS" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_src =
        \\---- MODULE SeqOpsMsl ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, last
        \\TypeOK == /\ q \in Seq(1..3) /\ Len(q) <= 4 /\ last \in 0..3
        \\Init == q = <<>> /\ last = 0
        \\Enq == \E v \in 1..3 : /\ Len(q) < 4
        \\                       /\ ~(\E i \in 1..Len(q) : q[i] = v)
        \\                       /\ q' = Append(q, v)
        \\                       /\ last' = last
        \\Deq == Len(q) > 0 /\ last' = Head(q) /\ q' = Tail(q)
        \\Copy == q' = q /\ last' = last
        \\Next == Enq \/ Deq \/ Copy
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.sequences.len > 0);
    const msl_src = try emit_kernel(gpa, &prog, .msl);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_seq_read(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_seq_write(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool vm_write_range(") != null);
    const rd_bnd = "if (l > (u64)sq.len_max) return false;";
    const wr_bnd = "if (l >= (u32)dst.len_max) return false;";
    try testing.expect(std.mem.indexOf(u8, msl_src, rd_bnd) != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, wr_bnd) != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "bool dense_ok =") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_step_indirect(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_advance_indirect(") != null);
}

test "gpu_msl: TCommit collapses bipartite patterns to SWAR and direct-compiles actions" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const spec_path = "examples/tlaplus-examples/transaction_commit/TCommit.tla";
    std.Io.Dir.cwd().access(io, spec_path, .{}) catch return error.SkipZigTest;
    const tla_src = try std.Io.Dir.cwd().readFileAlloc(io, spec_path, gpa, .limited(256 * 1024));
    defer gpa.free(tla_src);
    const cfg_src =
        \\CONSTANT RM = {r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12}
        \\INIT TCInit
        \\NEXT TCNext
        \\INVARIANTS TCTypeOK TCConsistent
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla_src, cfg_src);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const msl_src = try emit_kernel(gpa, &prog, .msl);
    defer gpa.free(msl_src);
    try testing.expect(std.mem.indexOf(u8, msl_src, "K_PATTERN_MASKS") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "exec_act_0(") != null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "K_OPS[") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "vm_exec_action(") == null);
    try testing.expect(std.mem.indexOf(u8, msl_src, "kernel void bfs_step_indirect(") != null);
}
