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
        assert(@intFromEnum(self) <= 1);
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
    \\#define TTLA_TG_STAGE_CAP 256u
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
    \\                if (sp >= 64u) return false;
    \\                stk[sp++] = test_bit(cur, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_RNEXT_BIT:
    \\                if (!has_nxt || sp >= 64u) return false;
    \\                stk[sp++] = test_bit(nxt, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_READ_FIELD: {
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
    \\                if (sp <= floor) return false;
    \\                stk[sp - 1u] = (stk[sp - 1u] == 0ULL) ? 1ULL : 0ULL; break;
    \\            case OP_INT_CMP: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 r = (i32)(i64)stk[--sp]; i32 l = (i32)(i64)stk[--sp];
    \\                stk[sp++] = vm_int_cmp(op.flags, l, r) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_ADD: {
    \\                if (sp < floor + 2u) return false;
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                stk[sp++] = (u64)(i64)(i32)(l + r);
    \\            } break;
    \\            case OP_INT_SUB: {
    \\                if (sp < floor + 2u) return false;
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                stk[sp++] = (u64)(i64)(i32)(l - r);
    \\            } break;
    \\            case OP_INT_MUL: {
    \\                if (sp < floor + 2u) return false;
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                stk[sp++] = (u64)(i64)(i32)(l * r);
    \\            } break;
    \\            case OP_INT_DIV: {
    \\                if (sp < floor + 2u) return false;
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                if (r == 0LL) return false;
    \\                stk[sp++] = (u64)(i64)(i32)vm_div_floor(l, r);
    \\            } break;
    \\            case OP_INT_MOD: {
    \\                if (sp < floor + 2u) return false;
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                if (r <= 0LL) return false;
    \\                stk[sp++] = (u64)(i64)(i32)vm_mod_euclid(l, r);
    \\            } break;
    \\            case OP_INT_NEG:
    \\                if (sp <= floor) return false;
    \\                stk[sp - 1u] = (u64)(i64)(i32)(-(i64)stk[sp - 1u]); break;
    \\            case OP_INT_RANGE: {
    \\                if (sp <= floor) return false;
    \\                i32 v = (i32)(i64)stk[sp - 1u];
    \\                stk[sp - 1u] = (v >= op.i32_a && v <= (i32)(i64)op.imm0) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_MASK: {
    \\                if (sp <= floor) return false;
    \\                i64 d = (i64)(i32)(i64)stk[sp - 1u] - (i64)op.i32_a;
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
    \\                i32 v = (i32)(i64)stk[--sp]; u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL &&
    \\                    ((s >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp++] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_ADD: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 v = (i32)(i64)stk[--sp]; u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                if (v > (i32)(i64)op.imm0 || d < 0LL || d >= 64LL) return false;
    \\                stk[sp++] = s | (1ULL << (u32)d);
    \\            } break;
    \\            case OP_SET_REM: {
    \\                if (sp < floor + 2u) return false;
    \\                i32 v = (i32)(i64)stk[--sp]; u64 s = stk[--sp];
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
    \\            case OP_JFALSE:
    \\                if (sp <= floor) return false;
    \\                if (stk[--sp] == 0ULL) pc = op.u32_a; break;
    \\            case OP_JTRUE:
    \\                if (sp <= floor) return false;
    \\                if (stk[--sp] != 0ULL) pc = op.u32_a; break;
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
    \\                i32 v = (i32)(i64)stk[--sp]; u64 hit = 0ULL;
    \\                for (u32 i = 0u; i < op.u32_b; ++i) {
    \\                    if (v == (i32)(i64)K_VALUES[op.u32_a + i]) { hit = 1ULL; break; }
    \\                }
    \\                stk[sp++] = hit;
    \\            } break;
    \\            case OP_LOOP_IDX: {
    \\                if (lc >= 8u) return false;
    \\                if (op.imm0 == 0ULL) {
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
    \\                SeqSpec sq = K_SEQUENCES[op.u32_a];
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                stk[sp++] = get_field(sw, sq.len_off, sq.len_w);
    \\            } break;
    \\            case OP_SEQ_HEAD: {
    \\                if (sp >= 64u) return false;
    \\                SeqSpec sq = K_SEQUENCES[op.u32_a];
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                if (get_field(sw, sq.len_off, sq.len_w) == 0ULL) return false;
    \\                u64 dec = 0ULL;
    \\                u64 raw = get_field(sw, sq.first_off, sq.elem_w);
    \\                if (!vm_decode_field(raw, sq.max_code, sq.has_base != 0u, sq.int_base, dec))
    \\                    return false;
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_SEQ_INDEX: {
    \\                if (sp <= floor) return false;
    \\                i32 idx = (i32)(i64)stk[--sp];
    \\                SeqSpec sq = K_SEQUENCES[op.u32_a];
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                u32 l = (u32)get_field(sw, sq.len_off, sq.len_w);
    \\                if (idx < 1 || (u32)idx > l) return false;
    \\                u32 off = (u32)sq.first_off + (u32)(idx - 1) * (u32)sq.stride;
    \\                u64 raw = get_field(sw, off, sq.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, sq.max_code, sq.has_base != 0u, sq.int_base, dec))
    \\                    return false;
    \\                stk[sp++] = dec;
    \\            } break;
    \\
;

const k_vm_eval_fcns_nokeys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) return false;
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                i64 d = (i64)(i32)(i64)k - (i64)fc.key_base;
    \\                if (d < 0LL || (u32)d >= fc.count) return false;
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                u32 off = (u32)fc.first_off + (u32)d * (u32)fc.stride;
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
    \\                    i64 d = (i64)(i32)(i64)k - (i64)fc.key_base;
    \\                    if (d >= 0LL && (u32)d < fc.count) idx = (u32)d;
    \\                }
    \\                if (idx >= fc.count) return false;
    \\                StateWord sw = (op.flags & 1u) ? nxt : cur;
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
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
    \\                i32 hi = (i32)(i64)stk[--sp]; i32 lo = (i32)(i64)stk[--sp];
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
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 2u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].set_bits = bits; loops[lc].int_last = op.i32_a;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                locs[op.u16_a] = (u64)(i64)(i32)((i64)op.i32_a + (i64)b);
    \\                loc_mask |= (1u << op.u16_a); floor = sp; lc++;
    \\            } break;
    \\            case OP_LOOP_END: {
    \\                if (lc == 0u || sp <= floor) return false;
    \\                u64 pred = stk[--sp]; VmLoopFrame f = loops[lc - 1u]; sp = f.stack_len;
    \\                bool ex = (f.mode == 1u); bool sc = ((pred != 0ULL) == ex);
    \\                if (!sc && f.kind == 0u && f.int_next <= (i64)f.int_last) {
    \\                    locs[f.slot] = (u64)f.int_next;
    \\                    loops[lc - 1u].int_next += 1LL; pc = f.body; break;
    \\                }
    \\                if (!sc && f.kind == 2u && f.set_bits != 0ULL) {
    \\                    u32 b = ctz64(f.set_bits);
    \\                    loops[lc - 1u].set_bits = f.set_bits & (f.set_bits - 1ULL);
    \\                    locs[f.slot] = (u64)(i64)(i32)((i64)f.int_last + (i64)b);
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
    \\    u64 logical = 0ULL; u64 at_val = 0ULL; bool has_at = false;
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
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = test_bit(cur, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_RNEXT_BIT:
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = test_bit(st, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_READ_FIELD: {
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
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                stk[sp - 1u] = (stk[sp - 1u] == 0ULL) ? 1ULL : 0ULL; break;
    \\            case OP_INT_CMP: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 r = (i32)(i64)stk[--sp]; i32 l = (i32)(i64)stk[--sp];
    \\                stk[sp++] = vm_int_cmp(op.flags, l, r) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_ADD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                stk[sp++] = (u64)(i64)(i32)(l + r);
    \\            } break;
    \\            case OP_INT_SUB: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                stk[sp++] = (u64)(i64)(i32)(l - r);
    \\            } break;
    \\            case OP_INT_MUL: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                stk[sp++] = (u64)(i64)(i32)(l * r);
    \\            } break;
    \\            case OP_INT_DIV: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                if (r == 0LL) TTLA_VM_BAIL();
    \\                stk[sp++] = (u64)(i64)(i32)vm_div_floor(l, r);
    \\            } break;
    \\            case OP_INT_MOD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i64 r = (i64)stk[--sp]; i64 l = (i64)stk[--sp];
    \\                if (r <= 0LL) TTLA_VM_BAIL();
    \\                stk[sp++] = (u64)(i64)(i32)vm_mod_euclid(l, r);
    \\            } break;
    \\            case OP_INT_NEG:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                stk[sp - 1u] = (u64)(i64)(i32)(-(i64)stk[sp - 1u]); break;
    \\            case OP_INT_RANGE: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 v = (i32)(i64)stk[sp - 1u];
    \\                stk[sp - 1u] = (v >= op.i32_a && v <= (i32)(i64)op.imm0) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_MASK: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i64 d = (i64)(i32)(i64)stk[sp - 1u] - (i64)op.i32_a;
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
    \\                i32 v = (i32)(i64)stk[--sp]; u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL &&
    \\                    ((s >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp++] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_ADD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 v = (i32)(i64)stk[--sp]; u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                if (v > (i32)(i64)op.imm0 || d < 0LL || d >= 64LL) TTLA_VM_BAIL();
    \\                stk[sp++] = s | (1ULL << (u32)d);
    \\            } break;
    \\            case OP_SET_REM: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                i32 v = (i32)(i64)stk[--sp]; u64 s = stk[--sp];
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
    \\            case OP_JFALSE:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                if (stk[--sp] == 0ULL) pc = op.u32_a; break;
    \\            case OP_JTRUE:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                if (stk[--sp] != 0ULL) pc = op.u32_a; break;
    \\            case OP_ASSIGN_F: case OP_PATCH_F: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(stk[--sp], op.u32_a, op.imm0,
    \\                        (op.flags & 2u) != 0u, op.i32_a, enc)) TTLA_VM_BAIL();
    \\                st = set_field(st, op.u16_a, op.u32_a, enc);
    \\                asgn = set_field(asgn, op.u16_a, op.u32_a, mask64(op.u32_a));
    \\                if ((op.flags & 4u) != 0u) logical |= (1ULL << op.u32_b);
    \\            } break;
    \\            case OP_OR_BIT: case OP_PBIT_SET:
    \\                st = set_bit(st, op.u16_a); asgn = set_bit(asgn, op.u16_a); break;
    \\            case OP_CLR_BIT: case OP_PBIT_CLR:
    \\                st = clear_bit(st, op.u16_a); asgn = set_bit(asgn, op.u16_a); break;
    \\            case OP_PBIT_DYN: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 b = stk[--sp];
    \\                if (b >= K_TOTAL_BITS) TTLA_VM_BAIL();
    \\                st = set_bit(st, (u32)b); asgn = set_bit(asgn, (u32)b);
    \\            } break;
    \\            case OP_UNCHANGED:
    \\                st = word_or(word_and(st, word_not(op.mask)), word_and(cur, op.mask));
    \\                asgn = word_or(asgn, op.mask); break;
    \\            case OP_COPY_UNCH:
    \\                st = word_or(word_and(st, word_not(op.mask)), word_and(cur, op.mask));
    \\                asgn = word_or(asgn, op.mask); logical |= op.imm0; break;
    \\            case OP_MARK_ASN: logical |= (1ULL << op.flags); break;
    \\            case OP_WZERO:
    \\                st = word_and(st, word_not(op.mask)); asgn = word_or(asgn, op.mask); break;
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
    \\                i32 v = (i32)(i64)stk[--sp]; u64 hit = 0ULL;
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
    \\                SeqSpec sq = K_SEQUENCES[op.u32_a];
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                stk[sp++] = get_field(sw, sq.len_off, sq.len_w);
    \\            } break;
    \\            case OP_SEQ_HEAD: {
    \\                if (sp >= 64u) TTLA_VM_BAIL();
    \\                SeqSpec sq = K_SEQUENCES[op.u32_a];
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                if (get_field(sw, sq.len_off, sq.len_w) == 0ULL) TTLA_VM_BAIL();
    \\                u64 dec = 0ULL;
    \\                u64 raw = get_field(sw, sq.first_off, sq.elem_w);
    \\                if (!vm_decode_field(raw, sq.max_code, sq.has_base != 0u, sq.int_base, dec))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_SEQ_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                i32 idx = (i32)(i64)stk[--sp];
    \\                SeqSpec sq = K_SEQUENCES[op.u32_a];
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 l = (u32)get_field(sw, sq.len_off, sq.len_w);
    \\                if (idx < 1 || (u32)idx > l) TTLA_VM_BAIL();
    \\                u32 off = (u32)sq.first_off + (u32)(idx - 1) * (u32)sq.stride;
    \\                u64 raw = get_field(sw, off, sq.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, sq.max_code, sq.has_base != 0u, sq.int_base, dec))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_SEQ_TAIL: {
    \\                SeqSpec src = K_SEQUENCES[op.u32_a]; SeqSpec dst = K_SEQUENCES[op.u32_b];
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 l = (u32)get_field(sw, src.len_off, src.len_w);
    \\                if (l == 0u) TTLA_VM_BAIL();
    \\                u32 nl = l - 1u;
    \\                st = set_field(st, dst.len_off, dst.len_w, nl);
    \\                asgn = set_field(asgn, dst.len_off, dst.len_w, mask64(dst.len_w));
    \\                if (dst.has_assign != 0u) logical |= (1ULL << dst.assign_slot);
    \\                for (u32 i = 0u; i < dst.cap; ++i) {
    \\                    u32 soff = (u32)src.first_off + (i + 1u) * (u32)src.stride;
    \\                    u32 doff = (u32)dst.first_off + i * (u32)dst.stride;
    \\                    u64 ev = (i < nl) ? get_field(sw, soff, src.elem_w) : 0ULL;
    \\                    st = set_field(st, doff, dst.elem_w, ev);
    \\                    asgn = set_field(asgn, doff, dst.elem_w, mask64(dst.elem_w));
    \\                }
    \\            } break;
    \\            case OP_SEQ_APPEND: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 app_enc = 0ULL;
    \\                SeqSpec src = K_SEQUENCES[op.u32_a]; SeqSpec dst = K_SEQUENCES[op.u32_b];
    \\                if (!vm_encode_field(stk[--sp], dst.elem_w, dst.max_code,
    \\                        dst.has_base != 0u, dst.int_base, app_enc)) TTLA_VM_BAIL();
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 l = (u32)get_field(sw, src.len_off, src.len_w);
    \\                if (l + 1u > dst.cap) TTLA_VM_BAIL();
    \\                st = set_field(st, dst.len_off, dst.len_w, l + 1u);
    \\                asgn = set_field(asgn, dst.len_off, dst.len_w, mask64(dst.len_w));
    \\                if (dst.has_assign != 0u) logical |= (1ULL << dst.assign_slot);
    \\                for (u32 i = 0u; i < dst.cap; ++i) {
    \\                    u32 soff = (u32)src.first_off + i * (u32)src.stride;
    \\                    u32 doff = (u32)dst.first_off + i * (u32)dst.stride;
    \\                    u64 ev = (i < l) ? get_field(sw, soff, src.elem_w)
    \\                        : ((i == l) ? app_enc : 0ULL);
    \\                    st = set_field(st, doff, dst.elem_w, ev);
    \\                    asgn = set_field(asgn, doff, dst.elem_w, mask64(dst.elem_w));
    \\                }
    \\            } break;
    \\            case OP_SEQ_COPY: {
    \\                SeqSpec src = K_SEQUENCES[op.u32_a]; SeqSpec dst = K_SEQUENCES[op.u32_b];
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 l = (u32)get_field(sw, src.len_off, src.len_w);
    \\                if (l > dst.cap) TTLA_VM_BAIL();
    \\                st = set_field(st, dst.len_off, dst.len_w, l);
    \\                asgn = set_field(asgn, dst.len_off, dst.len_w, mask64(dst.len_w));
    \\                if (dst.has_assign != 0u) logical |= (1ULL << dst.assign_slot);
    \\                for (u32 i = 0u; i < dst.cap; ++i) {
    \\                    u32 soff = (u32)src.first_off + i * (u32)src.stride;
    \\                    u32 doff = (u32)dst.first_off + i * (u32)dst.stride;
    \\                    u64 ev = (i < l) ? get_field(sw, soff, src.elem_w) : 0ULL;
    \\                    st = set_field(st, doff, dst.elem_w, ev);
    \\                    asgn = set_field(asgn, doff, dst.elem_w, mask64(dst.elem_w));
    \\                }
    \\            } break;
    \\
;

const k_vm_act_fcns_nokeys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                i64 d = (i64)(i32)(i64)k - (i64)fc.key_base;
    \\                if (d < 0LL || (u32)d >= fc.count) TTLA_VM_BAIL();
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 off = (u32)fc.first_off + (u32)d * (u32)fc.stride;
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_EXCEPT_UPD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 val = stk[--sp]; u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                i64 d = (i64)(i32)(i64)k - (i64)fc.key_base;
    \\                if (d < 0LL || (u32)d >= fc.count) TTLA_VM_BAIL();
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(val, fc.elem_w, fc.max_code,
    \\                        fc.has_base != 0u, fc.elem_base, enc)) TTLA_VM_BAIL();
    \\                u32 off = (u32)fc.first_off + (u32)d * (u32)fc.stride;
    \\                st = set_field(st, off, fc.elem_w, enc);
    \\                asgn = set_field(asgn, off, fc.elem_w, mask64(fc.elem_w));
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
    \\                    i64 d = (i64)(i32)(i64)k - (i64)fc.key_base;
    \\                    if (d >= 0LL && (u32)d < fc.count) idx = (u32)d;
    \\                }
    \\                if (idx >= fc.count) TTLA_VM_BAIL();
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    TTLA_VM_BAIL();
    \\                stk[sp++] = dec;
    \\            } break;
    \\            case OP_EXCEPT_UPD: {
    \\                if (sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 val = stk[--sp]; u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\                u32 idx = fc.count;
    \\                if (fc.has_keys != 0u) {
    \\                    for (u32 i = 0u; i < fc.count; ++i) {
    \\                        if (K_VALUES[fc.keys_start + i] == k) { idx = i; break; }
    \\                    }
    \\                } else {
    \\                    i64 d = (i64)(i32)(i64)k - (i64)fc.key_base;
    \\                    if (d >= 0LL && (u32)d < fc.count) idx = (u32)d;
    \\                }
    \\                if (idx >= fc.count) TTLA_VM_BAIL();
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(val, fc.elem_w, fc.max_code,
    \\                        fc.has_base != 0u, fc.elem_base, enc)) TTLA_VM_BAIL();
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
    \\                st = set_field(st, off, fc.elem_w, enc);
    \\                asgn = set_field(asgn, off, fc.elem_w, mask64(fc.elem_w));
    \\                if (fc.has_assign != 0u) logical |= (1ULL << fc.assign_slot);
    \\            } break;
    \\
;

const k_vm_act_popgrid =
    \\            case OP_POP_GRID: {
    \\                for (u32 ci = op.u32_a; ci < op.u32_a + op.u32_b; ++ci) {
    \\                    PopCellSpec c = K_POP_CELLS[ci];
    \\                    u32 n = word_popcount(cur, c.nbr_mask);
    \\                    u64 lut = test_bit(cur, c.self_bit) ? c.alive_lut : c.dead_lut;
    \\                    if (((lut >> n) & 1ULL) != 0ULL) st = set_bit(st, c.out_bit);
    \\                    else st = clear_bit(st, c.out_bit);
    \\                    asgn = set_bit(asgn, c.out_bit);
    \\                }
    \\            } break;
    \\
;

const k_vm_act_end_noloop =
    \\            case OP_GUARD_BAIL:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                if (stk[--sp] == 0ULL) return;
    \\                break;
    \\            case OP_EMIT:
    \\                if (word_eql(asgn, K_STATE_MASK) &&
    \\                    (logical & K_REQUIRED_ASSIGNMENTS) == K_REQUIRED_ASSIGNMENTS) {
    \\                    emit_candidate(cur, st, inv_mask, params, frontier_out, out_count,
    \\                        violation_flag, violation_out, visited_primary, visited_slots,
    \\                        tg_stage, tg_count, local_gen, local_emitted);
    \\                }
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
    \\                if (lc >= 8u) TTLA_VM_BAIL();
    \\                if (op.imm0 == 0ULL) {
    \\                    pc = op.u32_a;
    \\                    if (op.flags != 2u) stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL;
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
    \\                floor = sp; lc++;
    \\            } break;
    \\
;

const k_vm_act_loops_core =
    \\            case OP_GUARD_BAIL:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                if (stk[--sp] == 0ULL) {
    \\                    if (lc == 0u) return;
    \\                    pc = loops[lc - 1u].end_pc - 1u;
    \\                }
    \\                break;
    \\            case OP_LOOP_INT: {
    \\                if (sp < floor + 2u || lc >= 8u) TTLA_VM_BAIL();
    \\                i32 hi = (i32)(i64)stk[--sp]; i32 lo = (i32)(i64)stk[--sp];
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
    \\                floor = sp; lc++;
    \\            } break;
    \\            case OP_LOOP_SET: {
    \\                if (sp <= floor || lc >= 8u) TTLA_VM_BAIL();
    \\                u64 bits = stk[--sp];
    \\                if (bits == 0ULL) {
    \\                    pc = op.u32_a;
    \\                    if (op.flags != 2u) stk[sp++] = (op.flags == 0u) ? 1ULL : 0ULL;
    \\                    break;
    \\                }
    \\                u32 b = ctz64(bits); bits &= (bits - 1ULL);
    \\                loops[lc].mode = op.flags; loops[lc].slot = (u8)op.u16_a;
    \\                loops[lc].kind = 2u; loops[lc].body = pc; loops[lc].end_pc = op.u32_a;
    \\                loops[lc].stack_len = sp; loops[lc].stack_floor = floor;
    \\                loops[lc].set_bits = bits; loops[lc].int_last = op.i32_a;
    \\                loops[lc].prev_had = (u8)((loc_mask >> op.u16_a) & 1u);
    \\                loops[lc].prev_local = locs[op.u16_a];
    \\                loops[lc].saved_at = at_val; loops[lc].saved_has_at = has_at ? 1u : 0u;
    \\                loops[lc].saved_st = st; loops[lc].saved_asgn = asgn;
    \\                loops[lc].saved_logical = logical;
    \\                locs[op.u16_a] = (u64)(i64)(i32)((i64)op.i32_a + (i64)b);
    \\                loc_mask |= (1u << op.u16_a); floor = sp; lc++;
    \\            } break;
    \\            case OP_LOOP_END: {
    \\                if (lc == 0u) TTLA_VM_BAIL();
    \\                VmActLoopFrame f = loops[lc - 1u];
    \\                bool is_emit = (f.mode == 2u);
    \\                u64 pred = 0ULL;
    \\                if (!is_emit) { if (sp <= floor) TTLA_VM_BAIL(); pred = stk[--sp]; }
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
    \\                    u32 b = ctz64(f.set_bits);
    \\                    loops[lc - 1u].set_bits = f.set_bits & (f.set_bits - 1ULL);
    \\                    locs[f.slot] = (u64)(i64)(i32)((i64)f.int_last + (i64)b);
    \\                    pc = f.body; break;
    \\                }
    \\
;

const k_vm_act_loops_end =
    \\                lc--; floor = f.stack_floor;
    \\                if (f.prev_had) locs[f.slot] = f.prev_local;
    \\                else loc_mask &= (u16)~(1u << f.slot);
    \\                if (!is_emit) stk[sp++] = (sc ? (pred != 0ULL) : !ex) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_EMIT:
    \\                if (word_eql(asgn, K_STATE_MASK) &&
    \\                    (logical & K_REQUIRED_ASSIGNMENTS) == K_REQUIRED_ASSIGNMENTS) {
    \\                    emit_candidate(cur, st, inv_mask, params, frontier_out, out_count,
    \\                        violation_flag, violation_out, visited_primary, visited_slots,
    \\                        tg_stage, tg_count, local_gen, local_emitted);
    \\                }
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
    \\    if (local_gen > 0u) {
    \\        atomic_fetch_add_explicit(&tg_gen, local_gen, memory_order_relaxed);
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
    \\    if (!check_implied_actions(cur, nxt)) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_IMP_ACT,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\        return;
    \\    }
    \\    u32 fail_inv = 0u;
    \\    if (!check_constraints(nxt)) {
    \\        if (!check_all_invariants(nxt, inv_mask, fail_inv)) {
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
    \\    if (!check_all_invariants(nxt, inv_mask, fail_inv)) {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_INVARIANT,
    \\            nxt, cur, fail_inv);
    \\        return;
    \\    }
    \\
;

const k_cand_stage_msl =
    \\    u32 pos = atomic_fetch_add_explicit(tg_count, 1u, memory_order_relaxed);
    \\    if (pos < TTLA_TG_STAGE_CAP) {
    \\        tg_stage[pos] = nxt;
    \\    } else {
    \\        u32 gpos = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
    \\        if (gpos < params.frontier_out_cap) frontier_out[gpos] = nxt;
    \\        else record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\    }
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
    \\kernel void commit_claim(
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
    \\    device atomic_uint* slots [[buffer(11)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    (void)active_out; (void)residual_count; (void)frontier_out; (void)out_count;
    \\    if (gid >= params.active_len) return;
    \\    u32 idx = (params.use_active != 0u) ? active_in[gid] : gid;
    \\    StateWord st = cand[idx];
    \\    StateWord key = canonicalize_key(st);
    \\    u64 mix = mix_word(key);
    \\    u32 ready = fp30_tag(mix) | 2u;
    \\    u32 claim = (idx << 1u) | 1u;
    \\    u32 slot = (params.use_active != 0u)
    \\        ? cand_slot[idx]
    \\        : ((u32)(mix ^ (mix >> 32)) & params.table_mask);
    \\    for (u32 p = 0u; p < params.max_probe; ++p) {
    \\        u32 cur = atomic_load_explicit(&tags[slot], memory_order_relaxed);
    \\        if (cur == 0u) {
    \\            u32 exp = 0u;
    \\            while (exp == 0u) {
    \\                if (atomic_compare_exchange_weak_explicit(&tags[slot], &exp,
    \\                        claim, memory_order_relaxed, memory_order_relaxed)) {
    \\                    store_slot_msl(slots, slot, key);
    \\                    cand_slot[idx] = slot;
    \\                    return;
    \\                }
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
    \\kernel void commit_finalize(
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
    \\    device atomic_uint* slots [[buffer(11)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= params.active_len) return;
    \\    u32 idx = (params.use_active != 0u) ? active_in[gid] : gid;
    \\    u32 slot = cand_slot[idx];
    \\    if (slot == 0xFFFFFFFFu) return;
    \\    StateWord st = cand[idx];
    \\    StateWord key = canonicalize_key(st);
    \\    u32 claim = (idx << 1u) | 1u;
    \\    u32 cur = atomic_load_explicit(&tags[slot], memory_order_relaxed);
    \\    if (cur == claim) {
    \\        u64 mix = mix_word(key);
    \\        u32 ready = fp30_tag(mix) | 2u;
    \\        atomic_store_explicit(&tags[slot], ready, memory_order_relaxed);
    \\        u32 dst = atomic_fetch_add_explicit(out_count, 1u, memory_order_relaxed);
    \\        if (dst < params.frontier_out_cap) {
    \\            frontier_out[dst] = st;
    \\        } else {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\                st, word_zero(), 0xFFFFFFFFu);
    \\        }
    \\        return;
    \\    }
    \\    if (eql_slot_msl(slots, slot, key)) return;
    \\    cand_slot[idx] = (slot + 1u) & params.table_mask;
    \\    u32 rpos = atomic_fetch_add_explicit(residual_count, 1u, memory_order_relaxed);
    \\    active_out[rpos] = idx;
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
    \\    if (gid >= params.old_cap) return;
    \\    u32 k = old_primary[gid];
    \\    if (k == 0xFFFFFFFFu) return;
    \\    u32 slot = hash_word((StateWord)k) & params.new_mask;
    \\    for (u32 p = 0u; p < params.max_probe; ++p) {
    \\        u32 exp = 0xFFFFFFFFu;
    \\        while (exp == 0xFFFFFFFFu) {
    \\            if (atomic_compare_exchange_weak_explicit(&new_primary[slot], &exp, k,
    \\                    memory_order_relaxed, memory_order_relaxed)) {
    \\                atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
    \\                return;
    \\            }
    \\        }
    \\        slot = (slot + 1u) & params.new_mask;
    \\    }
    \\    atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
    \\}
    \\
    \\
;

const k_msl_rehash_wide =
    \\kernel void rehash_table(
    \\    constant RehashParams& params [[buffer(0)]],
    \\    const device u32* old_primary [[buffer(1)]],
    \\    device atomic_uint* old_slots [[buffer(2)]],
    \\    device atomic_uint* new_primary [[buffer(3)]],
    \\    device atomic_uint* new_slots [[buffer(4)]],
    \\    device atomic_uint* counters [[buffer(5)]],
    \\    uint gid [[thread_position_in_grid]]
    \\) {
    \\    if (gid >= params.old_cap) return;
    \\    u32 tag = old_primary[gid];
    \\    if (tag == 0u) return;
    \\    StateWord key = load_slot_msl(old_slots, gid);
    \\    u64 mix = mix_word(key);
    \\    u32 ready = fp30_tag(mix) | 2u;
    \\    if (tag != ready) {
    \\        atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
    \\        return;
    \\    }
    \\    u32 slot = (u32)(mix ^ (mix >> 32)) & params.new_mask;
    \\    for (u32 p = 0u; p < params.max_probe; ++p) {
    \\        u32 exp = 0u;
    \\        while (exp == 0u) {
    \\            if (atomic_compare_exchange_weak_explicit(&new_primary[slot], &exp, ready,
    \\                    memory_order_relaxed, memory_order_relaxed)) {
    \\                store_slot_msl(new_slots, slot, key);
    \\                atomic_fetch_add_explicit(&counters[0], 1u, memory_order_relaxed);
    \\                return;
    \\            }
    \\        }
    \\        slot = (slot + 1u) & params.new_mask;
    \\    }
    \\    atomic_fetch_add_explicit(&counters[1], 1u, memory_order_relaxed);
    \\}
    \\
    \\
;

// =========================================================================
// Emitter Implementation
// =========================================================================

const Emitter = struct {
    gpa: Allocator,
    buf: std.ArrayList(u8) = .empty,
    prog: *const GpuProgram,
    target: Target,
    visited_mode: gpu_ir.VisitedMode = .hash,

    fn deinit(self: *Emitter) void {
        assert(self.buf.items.len <= self.buf.capacity);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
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
        assert(@intFromEnum(self.target) <= 1);
        const q = if (self.target == .msl) "static inline" else "__device__ __forceinline__";
        assert(q.len > 0);
        return q;
    }

    fn const_qual(self: *const Emitter) []const u8 {
        assert(@intFromEnum(self.target) <= 1);
        const q = if (self.target == .msl) "constant" else "static __constant__";
        assert(q.len > 0);
        return q;
    }

    fn thr_ref(self: *const Emitter) []const u8 {
        assert(@intFromEnum(self.target) <= 1);
        const q = if (self.target == .msl) "thread " else "";
        assert(self.target != .cuda or q.len == 0);
        return q;
    }

    fn vis_param_type(self: *const Emitter) []const u8 {
        assert(@intFromEnum(self.target) <= 1);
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
        assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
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
        assert(@intFromEnum(self.target) <= 1);
        assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
        if (self.target == .msl) {
            try self.str("#include <metal_stdlib>\nusing namespace metal;\n\n");
        } else {
            try self.str("#include <stdint.h>\n#include <stddef.h>\n\n");
        }
        try self.str(k_preamble_common);
    }

    fn emit_word_type_and_ops(self: *Emitter) Allocator.Error!void {
        const kind = self.prog.word_kind;
        const fq = self.fn_qual();
        assert(@intFromEnum(kind) <= @intFromEnum(WordKind.w512));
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
        if (kind == .w32 or kind == .w64) {
            try self.emit_scalar_word_ops(kind);
        } else {
            try self.emit_wide_word_ops(kind);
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
                "    v.w[lane] = (v.w[lane] & ~(mask64(w) << sh)) | (raw << sh);\n" ++
                "    if (sh + w > 64u) {{\n" ++
                "        u32 rem = 64u - sh; u64 hm = mask64(w - rem);\n" ++
                "        v.w[lane + 1u] = (v.w[lane + 1u] & ~hm) | (raw >> rem);\n" ++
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
        assert(@intFromEnum(strat) <= @intFromEnum(gpu_ir.HashStrategy.fp64_verify_slot));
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
        assert(@intFromEnum(self.target) <= 1);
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
                    "    device atomic_uint* vis, device atomic_uint* slots,\n" ++
                    "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                    ") {{\n" ++
                    "    (void)slots;\n" ++
                    "    u32 slot = hash_word(key) & table_mask;\n" ++
                    "    for (u32 p = 0u; p < max_probe; ++p) {{\n" ++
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
                    "    for (u32 p = 0u; p < max_probe; ++p) {{\n" ++
                    "        {s} cur = vis[slot];\n" ++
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
                .{ fq, pty, pty, pty, empty_v, pty, pty, empty_v, pty, pty, empty_v, pty },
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
                    "    device atomic_uint* vis, device atomic_uint* slots,\n" ++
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
        if (kind == .w64) {
            try self.fmt(
                "{s} void store_slot_msl(\n" ++
                    "    device atomic_uint* slots, u32 slot, StateWord k\n) {{\n" ++
                    "    u32 base = slot * 2u;\n" ++
                    "    atomic_store_explicit(&slots[base], (u32)k, memory_order_relaxed);\n" ++
                    "    atomic_store_explicit(&slots[base + 1u], (u32)(k >> 32u),\n" ++
                    "        memory_order_relaxed);\n" ++
                    "}}\n" ++
                    "{s} bool eql_slot_msl(\n" ++
                    "    device atomic_uint* slots, u32 slot, StateWord k\n) {{\n" ++
                    "    u32 base = slot * 2u;\n" ++
                    "    u32 lo = atomic_load_explicit(&slots[base],\n" ++
                    "        memory_order_relaxed);\n" ++
                    "    u32 hi = atomic_load_explicit(&slots[base + 1u],\n" ++
                    "        memory_order_relaxed);\n" ++
                    "    return (((u64)hi << 32u) | (u64)lo) == k;\n" ++
                    "}}\n",
                .{ fq, fq },
            );
            try self.emit_msl_load_slot();
            return;
        }
        const lanes = gpu_ir.kind_lanes(kind);
        try self.fmt(
            "{s} void store_slot_msl(\n" ++
                "    device atomic_uint* slots, u32 slot, StateWord k\n) {{\n" ++
                "    u32 base = slot * {d}u;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
                "        atomic_store_explicit(&slots[base + i * 2u], (u32)k.w[i],\n" ++
                "            memory_order_relaxed);\n" ++
                "        atomic_store_explicit(&slots[base + i * 2u + 1u],\n" ++
                "            (u32)(k.w[i] >> 32u), memory_order_relaxed);\n" ++
                "    }}\n" ++
                "}}\n" ++
                "{s} bool eql_slot_msl(\n" ++
                "    device atomic_uint* slots, u32 slot, StateWord k\n) {{\n" ++
                "    u32 base = slot * {d}u;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
                "        u32 lo = atomic_load_explicit(&slots[base + i * 2u],\n" ++
                "            memory_order_relaxed);\n" ++
                "        u32 hi = atomic_load_explicit(&slots[base + i * 2u + 1u],\n" ++
                "            memory_order_relaxed);\n" ++
                "        if ((((u64)hi << 32u) | (u64)lo) != k.w[i]) return false;\n" ++
                "    }}\n" ++
                "    return true;\n" ++
                "}}\n",
            .{ fq, lanes * 2, lanes, fq, lanes * 2, lanes },
        );
        try self.emit_msl_load_slot();
    }

    /// `load_slot_msl`: reads an exact multi-word key back out of a wide slot (GPU rehash).
    fn emit_msl_load_slot(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        const kind = self.prog.word_kind;
        assert(self.target == .msl and kind != .w32);
        if (kind == .w64) {
            try self.fmt(
                "{s} StateWord load_slot_msl(device atomic_uint* slots, u32 slot) {{\n" ++
                    "    u32 base = slot * 2u;\n" ++
                    "    u32 lo = atomic_load_explicit(&slots[base], memory_order_relaxed);\n" ++
                    "    u32 hi = atomic_load_explicit(&slots[base + 1u],\n" ++
                    "        memory_order_relaxed);\n" ++
                    "    return ((u64)hi << 32u) | (u64)lo;\n" ++
                    "}}\n\n",
                .{fq},
            );
            return;
        }
        const lanes = gpu_ir.kind_lanes(kind);
        assert(lanes == 2 or lanes == 4 or lanes == 8);
        try self.fmt(
            "{s} StateWord load_slot_msl(device atomic_uint* slots, u32 slot) {{\n" ++
                "    StateWord r; u32 base = slot * {d}u;\n" ++
                "    for (u32 i = 0u; i < {d}u; ++i) {{\n" ++
                "        u32 lo = atomic_load_explicit(&slots[base + i * 2u],\n" ++
                "            memory_order_relaxed);\n" ++
                "        u32 hi = atomic_load_explicit(&slots[base + i * 2u + 1u],\n" ++
                "            memory_order_relaxed);\n" ++
                "        r.w[i] = ((u64)hi << 32u) | (u64)lo;\n" ++
                "    }}\n" ++
                "    return r;\n" ++
                "}}\n\n",
            .{ fq, lanes * 2, lanes },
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
                "    device atomic_uint* tags, device atomic_uint* slots,\n" ++
                "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                ") {{\n" ++
                "    u64 mix = mix_word(key); u32 ready = fp30_tag(mix) | 2u;\n" ++
                "    u32 slot = (u32)(mix ^ (mix >> 32)) & table_mask;\n" ++
                "    for (u32 p = 0u; p < max_probe; ++p) {{\n" ++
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

    fn emit_hash_wide_cuda(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
        assert(self.target == .cuda);
        assert(fq.len > 0);
        try self.fmt(
            "{s} int visited_insert(\n" ++
                "    unsigned long long* tags, StateWord* slots,\n" ++
                "    StateWord key, u32 table_mask, u32 max_probe\n" ++
                ") {{\n" ++
                "    u64 mix = mix_word(key); u64 fp = fp62_tag(mix);\n" ++
                "    unsigned long long writing = (unsigned long long)(fp | 1ULL);\n" ++
                "    unsigned long long ready = (unsigned long long)(fp | 2ULL);\n" ++
                "    u32 slot = (u32)(mix ^ (mix >> 32)) & table_mask;\n" ++
                "    for (u32 p = 0u; p < max_probe; ++p) {{\n" ++
                "        unsigned long long cur = atomicAdd(&tags[slot], 0ULL);\n" ++
                "        if (cur == 0ULL) {{\n" ++
                "            unsigned long long old = atomicCAS(&tags[slot], 0ULL, writing);\n" ++
                "            if (old == 0ULL) {{\n" ++
                "                slots[slot] = key;\n" ++
                "                __threadfence();\n" ++
                "                atomicExch(&tags[slot], ready);\n" ++
                "                return 1;\n" ++
                "            }}\n" ++
                "            cur = old;\n" ++
                "        }}\n" ++
                "        if ((((u64)cur) & ~3ULL) == fp) {{\n" ++
                "            for (u32 sp = 0u; sp < 4096u && (cur & 3ULL) == 1ULL; ++sp)\n" ++
                "                cur = atomicAdd(&tags[slot], 0ULL);\n" ++
                "            __threadfence();\n" ++
                "            if (cur == ready && word_eql(slots[slot], key)) return 0;\n" ++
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
        try self.emit_u64_table("K_VALUES", p.values);
        try self.emit_u64_table("K_REJECT_BITS", p.reject_bits);
        try self.emit_word_table("K_PATTERN_MASKS", p.pattern_masks);
        try self.emit_word_table("K_PATTERN_VALUES", p.pattern_values);
        try self.emit_seq_table();
        try self.emit_fcn_table();
        try self.emit_bit_rule_tables();
        try self.emit_pop_grid_table();
        if (p.ops.len > 0) try self.emit_bytecode_table();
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
                "    u16 stride; u8 has_base; u8 has_assign; u8 assign_slot; u8 _p;\n" ++
                "    i32 int_base; u64 max_code; };\n",
        );
        try self.fmt("{s} SeqSpec K_SEQUENCES[{d}] = {{\n", .{ cq, seqs.len });
        for (seqs, 0..) |s, i| {
            const stride = if (s.stride == 0) s.first.width else s.stride;
            try self.fmt(
                "    {{{d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, {d}u, " ++
                    "{d}u, 0u, {d}, 0x{x}ULL}}",
                .{
                    s.len.offset,
                    s.len.width,
                    s.first.width,
                    s.first.offset,
                    s.capacity,
                    stride,
                    @as(u8, @intFromBool(s.first.int_base != null)),
                    @as(u8, @intFromBool(s.len.assignment != null)),
                    s.len.assignment orelse 0,
                    s.first.int_base orelse 0,
                    s.first.max_code,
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
            @intFromEnum(l.mode),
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
            .int_cmp => |c| try self.emit_fop("OP_INT_CMP", @intFromEnum(c)),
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
            .reject_patterns => |r| try self.fmt(
                "    for (u32 i = {d}u; i < {d}u; ++i) {{\n" ++
                    "        if (word_eql(word_and(s, K_PATTERN_MASKS[i]),\n" ++
                    "                K_PATTERN_VALUES[i])) return false;\n" ++
                    "    }}\n    return true;\n",
                .{ r.start, r.start + r.len },
            ),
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
        if (self.prog.ops.len == 0) return;
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(self.prog.ops.len > 0);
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
        try self.emit_vm_eval_fn();
    }

    fn emit_vm_eval_fn(self: *Emitter) Allocator.Error!void {
        const fq = self.fn_qual();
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
        if (self.prog.values.len > 0) try self.str(k_vm_eval_vals);
        if (self.prog.sequences.len > 0) try self.str(k_vm_eval_seqs);
        if (self.prog.functions.len > 0) {
            try self.str(
                if (self.prog.values.len > 0) k_vm_eval_fcns_keys else k_vm_eval_fcns_nokeys,
            );
        }
        try self.str(k_vm_eval_loops_head);
        if (self.prog.values.len > 0) try self.str(k_vm_eval_loops_idx_step);
        try self.str(k_vm_eval_loops_tail);
    }

    /// `vm_exec_action` is the general bytecode interpreter invoked once per VM action; forcing
    /// it out of line keeps one copy instead of one inlined copy per action call site, which
    /// otherwise exhausts the Metal backend compiler's memory on specs with many VM actions.
    fn noinline_qual(self: *const Emitter) []const u8 {
        assert(@intFromEnum(self.target) <= 1);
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
                    "    device atomic_uint* visited_slots, threadgroup StateWord* tg_stage,\n" ++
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
        if (self.prog.actions.len == 0 or self.prog.ops.len == 0) return;
        assert(self.prog.actions.len > 0);
        assert(self.prog.ops.len > 0);
        const has_loops = prog_has_action_loops(self.prog);
        try self.emit_vm_action_sig(has_loops);
        if (has_loops) try self.str(k_vm_act_loops_decl);
        try self.str(k_vm_act_body_a);
        if (self.prog.values.len > 0) try self.str(k_vm_act_vals);
        if (self.prog.sequences.len > 0) try self.str(k_vm_act_seqs);
        if (self.prog.functions.len > 0) {
            try self.str(
                if (self.prog.values.len > 0) k_vm_act_fcns_keys else k_vm_act_fcns_nokeys,
            );
        }
        if (self.prog.pop_grid_cells.len > 0) try self.str(k_vm_act_popgrid);
        if (has_loops) {
            if (self.prog.values.len > 0) try self.str(k_vm_act_loops_idx);
            try self.str(k_vm_act_loops_core);
            if (self.prog.values.len > 0) try self.str(k_vm_eval_loops_idx_step);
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
        try self.fmt("{s} bool check_constraints(StateWord s) {{\n", .{fq});
        if (p.constraints_fast != null) {
            try self.str("    return check_constraint_fast(s);\n");
        } else if (p.constraints) |cr| {
            try self.fmt(
                "    u64 r = 0ULL;\n" ++
                    "    return vm_eval_value({d}u, {d}u, s, word_zero(),\n" ++
                    "        false, r) && r != 0ULL;\n",
                .{ cr.start, cr.len },
            );
        } else {
            try self.str("    (void)s; return true;\n");
        }
        try self.str("}\n\n");

        for (p.invariants, 0..) |inv, idx| {
            if (inv.fast) |fp| {
                var nbuf: [48]u8 = undefined;
                const name = std.fmt.bufPrint(&nbuf, "inv_fast_{d}", .{idx}) catch unreachable;
                try self.emit_fast_pred_fn(name, fp);
            }
        }
        try self.fmt("{s} bool eval_invariant(StateWord s, u32 idx) {{\n", .{fq});
        if (p.invariants.len == 0) {
            try self.str("    (void)s; (void)idx; return true;\n}\n\n");
        } else {
            try self.str("    switch (idx) {\n");
            for (p.invariants, 0..) |inv, idx| {
                if (inv.fast != null) {
                    try self.fmt("        case {d}u: return inv_fast_{d}(s);\n", .{ idx, idx });
                } else {
                    try self.fmt(
                        "        case {d}u: {{\n" ++
                            "            u64 r = 0ULL;\n" ++
                            "            return vm_eval_value({d}u, {d}u, s, word_zero(),\n" ++
                            "                false, r) " ++
                            "&& r != 0ULL;\n" ++
                            "        }}\n",
                        .{ idx, inv.ops.start, inv.ops.len },
                    );
                }
            }
            try self.str("        default: return true;\n    }\n}\n\n");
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
                "{s} bool check_all_invariants(\n" ++
                    "    StateWord s, u64 inv_mask, {s}u32& failed_idx\n) {{\n" ++
                    "    (void)s; (void)inv_mask; (void)failed_idx; return true;\n}}\n\n",
                .{ fq, tr },
            );
            return;
        }
        try self.fmt(
            "{s} bool check_all_invariants(\n" ++
                "    StateWord s, u64 inv_mask, {s}u32& failed_idx\n) {{\n" ++
                "    if (inv_mask == 0ULL) return true;\n" ++
                "    for (u32 i = 0u; i < K_NUM_INVARIANTS; ++i) {{\n" ++
                "        if (inv_mask != ~0ULL && i < 64u &&\n" ++
                "            ((inv_mask >> i) & 1ULL) == 0ULL)\n" ++
                "            continue;\n" ++
                "        if (!eval_invariant(s, i)) {{ failed_idx = i; return false; }}\n" ++
                "    }}\n    return true;\n}}\n\n",
            .{ fq, tr },
        );
    }

    fn emit_implied_actions_and_key(self: *Emitter) Allocator.Error!void {
        const p = self.prog;
        const fq = self.fn_qual();
        assert(fq.len > 0);
        assert(p.total_bits < gpu_ir.kind_bits(p.word_kind));
        try self.fmt("{s} bool check_implied_actions(StateWord cur, StateWord nxt) {{\n", .{fq});
        if (p.implied_actions.len == 0) {
            try self.str("    (void)cur; (void)nxt; return true;\n}\n\n");
        } else {
            for (p.implied_actions) |r| {
                try self.fmt(
                    "    {{ u64 ok = 0ULL;\n" ++
                        "      if (!vm_eval_value({d}u, {d}u, cur, nxt, true, ok) ||\n" ++
                        "          ok == 0ULL)\n" ++
                        "          return false; }}\n",
                    .{ r.start, r.len },
                );
            }
            try self.str("    return true;\n}\n\n");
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

    fn emit_one_delta_fn(
        self: *Emitter,
        dr: gpu_ir.GpuDeltaRule,
        idx: usize,
    ) Allocator.Error!void {
        const fq = self.fn_qual();
        const tr = self.thr_ref();
        assert(fq.len > 0);
        assert(idx < self.prog.delta_rules.len);
        try self.fmt("{s} bool eval_delta_{d}(StateWord cur, {s}StateWord& nxt) {{\n", .{
            fq, idx, tr,
        });
        try self.str("    if (!word_eql(word_and(cur, ");
        try self.emit_word_lit(dr.rule.guard_mask);
        try self.str("), ");
        try self.emit_word_lit(dr.rule.guard_val);
        try self.str(")) return false;\n");
        for (self.prog.compact_guards[dr.compact_start..][0..dr.compact_len]) |cg| {
            try self.str("    if (!(");
            try self.emit_compact_guard_cond(cg, "cur");
            try self.str(")) return false;\n");
        }
        for (0..dr.slow_len) |si| {
            try self.fmt("    if (!rule_guard_{d}(cur)) return false;\n", .{dr.slow_start + si});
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
        try self.str("    return true;\n}\n\n");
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
            .copy => |src| try self.fmt(
                "        nxt = set_field(nxt, {d}u, {d}u, get_field(cur, {d}u, {d}u));\n",
                .{ field.offset, field.width, src.offset, src.width },
            ),
            .delta => |d| try self.fmt(
                "        {{ i64 v = (i64)get_field(cur, {d}u, {d}u) +\n" ++
                    "            ({d}LL) + ({d}LL) - ({d}LL);\n" ++
                    "          if (v < 0LL || (u64)v > {d}ULL) return false;\n" ++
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
        const sw = if (su.write.from.source == .next) "nxt" else "cur";
        try self.fmt(
            "    {{ SeqSpec src = K_SEQUENCES[{d}u]; SeqSpec dst = K_SEQUENCES[{d}u];\n" ++
                "      u32 len = (u32)get_field({s}, src.len_off, src.len_w);\n",
            .{ su.write.from.layout, su.write.to, sw },
        );
        switch (su.operation) {
            .tail => try self.fmt(
                "      if (len == 0u) return false; u32 nlen = len - 1u;\n" ++
                    "      nxt = set_field(nxt, dst.len_off, dst.len_w, (u64)nlen);\n" ++
                    "      for (u32 i = 0u; i < dst.cap; ++i) {{\n" ++
                    "          u32 soff = (u32)src.first_off + (i + 1u) * (u32)src.stride;\n" ++
                    "          u32 doff = (u32)dst.first_off + i * (u32)dst.stride;\n" ++
                    "          u64 ev = (i < nlen) ? get_field({s}, soff, src.elem_w) : 0ULL;\n" ++
                    "          nxt = set_field(nxt, doff, dst.elem_w, ev);\n" ++
                    "      }} }}\n",
                .{sw},
            ),
            .append_constant => |c| {
                const dst = self.prog.sequences[su.write.to];
                const raw = if (dst.first.int_base) |base|
                    @as(u64, @intCast(@as(i64, @bitCast(c)) - base))
                else
                    c;
                try self.fmt(
                    "      if (len + 1u > dst.cap) return false;\n" ++
                        "      nxt = set_field(nxt, dst.len_off, dst.len_w, (u64)(len + 1u));\n" ++
                        "      for (u32 i = 0u; i < dst.cap; ++i) {{\n" ++
                        "          u32 soff = (u32)src.first_off + i * (u32)src.stride;\n" ++
                        "          u32 doff = (u32)dst.first_off + i * (u32)dst.stride;\n" ++
                        "          u64 ev = (i < len) ? get_field({s}, soff, src.elem_w)\n" ++
                        "              : ((i == len) ? {d}ULL : 0ULL);\n" ++
                        "          nxt = set_field(nxt, doff, dst.elem_w, ev);\n" ++
                        "      }} }}\n",
                    .{ sw, raw },
                );
            },
            .append_head => |hs_id| try self.fmt(
                "      SeqSpec hs = K_SEQUENCES[{d}u];\n" ++
                    "      if (len + 1u > dst.cap ||\n" ++
                    "          get_field(cur, hs.len_off, hs.len_w) == 0ULL) return false;\n" ++
                    "      u64 hv = get_field(cur, hs.first_off, hs.elem_w);\n" ++
                    "      nxt = set_field(nxt, dst.len_off, dst.len_w, (u64)(len + 1u));\n" ++
                    "      for (u32 i = 0u; i < dst.cap; ++i) {{\n" ++
                    "          u32 soff = (u32)src.first_off + i * (u32)src.stride;\n" ++
                    "          u32 doff = (u32)dst.first_off + i * (u32)dst.stride;\n" ++
                    "          u64 ev = (i < len) ? get_field({s}, soff, src.elem_w)\n" ++
                    "              : ((i == len) ? hv : 0ULL);\n" ++
                    "          nxt = set_field(nxt, doff, dst.elem_w, ev);\n" ++
                    "      }} }}\n",
                .{ hs_id, sw },
            ),
        }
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
                    "    device atomic_uint* visited_slots,\n" ++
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
        assert(@intFromEnum(self.target) <= 1);
        if (self.target == .msl) {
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
                    "    device atomic_uint* visited_slots [[buffer(8)]],\n" ++
                    "    uint gid [[thread_position_in_grid]],\n" ++
                    "    uint lid [[thread_position_in_threadgroup]],\n" ++
                    "    uint tg_size [[threads_per_threadgroup]]\n" ++
                    ") {{\n" ++
                    "    threadgroup StateWord tg_stage[TTLA_TG_STAGE_CAP];\n" ++
                    "    threadgroup atomic_uint tg_count;\n" ++
                    "    threadgroup atomic_uint tg_gen;\n" ++
                    "    threadgroup u32 tg_base;\n" ++
                    "    if (lid == 0u) {{\n" ++
                    "        atomic_store_explicit(&tg_count, 0u, memory_order_relaxed);\n" ++
                    "        atomic_store_explicit(&tg_gen, 0u, memory_order_relaxed);\n" ++
                    "    }}\n" ++
                    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" ++
                    "    u32 local_gen = 0u; u32 local_emitted = 0u;\n" ++
                    "    if (gid < params.frontier_in_len &&\n" ++
                    "        atomic_load_explicit(violation_flag,\n" ++
                    "            memory_order_relaxed) == 0u) {{\n" ++
                    "        StateWord cur = frontier_in[gid];\n",
                .{vp},
            );
        } else {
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
        }
        try self.emit_kernel_expand_body();
        try self.str(if (self.target == .msl) k_flush_msl else k_flush_cuda);
        try self.emit_msl_aux_kernels();
    }

    /// MSL-only auxiliary kernels: wide two-phase commit and parallel visited-table rehash.
    fn emit_msl_aux_kernels(self: *Emitter) Allocator.Error!void {
        assert(@intFromEnum(self.target) <= 1);
        assert(self.buf.items.len > 0);
        if (self.target != .msl) return;
        const exact = self.prog.hash_layout.strategy == .exact_u32;
        if (!exact) try self.str(k_msl_wide_commit);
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
                    "          if (eval_delta_{d}(cur, nxt)) {{\n" ++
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
        try self.str("        {\n");
        if (act.has_guard_mask) {
            try self.str("            bool ok = word_eql(word_and(cur, ");
            try self.emit_word_lit(act.guard_mask);
            try self.str("), ");
            try self.emit_word_lit(act.guard_val);
            try self.str(");\n");
        } else {
            try self.str("            bool ok = true;\n");
        }
        for (self.prog.compact_guards[act.compact_start..][0..act.compact_len]) |cg| {
            try self.str("            if (ok) ok = (");
            try self.emit_compact_guard_cond(cg, "cur");
            try self.str(");\n");
        }
        try self.fmt(
            "            if (ok) {{\n" ++
                "                vm_exec_action({d}u, {d}u, {d}u, cur, 0x{x:0>16}ULL,\n" ++
                "                    " ++ tail_args ++ "\n" ++
                "            }}\n" ++
                "        }}\n",
            .{ act.ops.start, act.ops.len, act.entry, act.inv_mask },
        );
    }
};

fn cmp_str(c: ir.IntCmp) []const u8 {
    assert(@intFromEnum(c) <= @intFromEnum(ir.IntCmp.ge));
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

fn prog_has_action_loops(prog: *const GpuProgram) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.actions.len <= std.math.maxInt(u32));
    for (prog.actions) |act| {
        for (prog.ops[act.ops.start..][0..act.ops.len]) |op| {
            switch (op) {
                .loop_int, .loop_idx, .loop_set_bit => return true,
                else => {},
            }
        }
    }
    return false;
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
            try testing.expect(std.mem.indexOf(u8, hash_src, ni) != null);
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
