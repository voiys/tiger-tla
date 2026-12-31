//! Static MSL/CUDA template text, part 1: preamble, op enum, and the shared
//! VM case bodies and `vm_eval` fragments.

pub const k_preamble_common =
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

pub const k_structs_common =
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

pub const k_op_enum =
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
    \\    OP_WZERO=62, OP_EMIT=63, OP_BAIL=64, OP_POP_GRID=65, OP_EMIT_MULT=66
    \\};
    \\
    \\struct GpuOpRec {
    \\    u8 tag; u8 flags; u16 u16_a; u32 u32_a; u32 u32_b;
    \\    i32 i32_a; u64 imm0; u64 imm1; StateWord mask;
    \\};
    \\
;

/// Opcode cases whose C text is identical in `vm_eval_value` and `vm_exec_action`; the
/// caller defines `VM_FAIL()` (plain `return false` or the violation-recording bail) first.
pub const k_vm_cases_common =
    \\            case OP_PUSH: if (sp >= 64u) VM_FAIL(); stk[sp++] = op.imm0; break;
    \\            case OP_DROP: if (sp <= floor) VM_FAIL(); sp--; break;
    \\            case OP_DUP:
    \\                if (sp <= floor || sp >= 64u) VM_FAIL();
    \\                stk[sp] = stk[sp - 1u]; sp++; break;
    \\            case OP_LOAD_LOC:
    \\                if (!(loc_mask & (1u << op.flags)) || sp >= 64u) VM_FAIL();
    \\                stk[sp++] = locs[op.flags]; break;
    \\            case OP_STORE_LOC:
    \\                if (sp <= floor) VM_FAIL();
    \\                locs[op.flags] = stk[--sp]; loc_mask |= (1u << op.flags); break;
    \\            case OP_READ_BIT:
    \\                if (sp >= 64u || op.u16_a >= K_TOTAL_BITS) VM_FAIL();
    \\                stk[sp++] = test_bit(cur, op.u16_a) ? 1ULL : 0ULL; break;
    \\            case OP_EQ:
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                stk[sp - 2u] = (stk[sp - 2u] == stk[sp - 1u]) ? 1ULL : 0ULL; sp--; break;
    \\            case OP_NOT:
    \\                if (sp <= floor || stk[sp - 1u] > 1ULL) VM_FAIL();
    \\                stk[sp - 1u] = (stk[sp - 1u] == 0ULL) ? 1ULL : 0ULL; break;
    \\            case OP_INT_CMP: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 r = 0, l = 0;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) VM_FAIL();
    \\                stk[sp++] = vm_int_cmp(op.flags, l, r) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_ADD: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) VM_FAIL();
    \\                if (!vm_fit_i32((i64)l + (i64)r, res)) VM_FAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_SUB: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) VM_FAIL();
    \\                if (!vm_fit_i32((i64)l - (i64)r, res)) VM_FAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_MUL: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) VM_FAIL();
    \\                if (!vm_fit_i32((i64)l * (i64)r, res)) VM_FAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_DIV: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) VM_FAIL();
    \\                if (r == 0 || !vm_fit_i32(vm_div_floor((i64)l, (i64)r), res))
    \\                    VM_FAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_MOD: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 r = 0, l = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], r) || !vm_as_i32(stk[--sp], l)) VM_FAIL();
    \\                if (r <= 0 || !vm_fit_i32(vm_mod_euclid((i64)l, (i64)r), res))
    \\                    VM_FAIL();
    \\                stk[sp++] = res;
    \\            } break;
    \\            case OP_INT_NEG: {
    \\                if (sp <= floor) VM_FAIL();
    \\                i32 v = 0; u64 res = 0ULL;
    \\                if (!vm_as_i32(stk[sp - 1u], v) || !vm_fit_i32(-(i64)v, res))
    \\                    VM_FAIL();
    \\                stk[sp - 1u] = res;
    \\            } break;
    \\            case OP_INT_RANGE: {
    \\                if (sp <= floor) VM_FAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[sp - 1u], v)) VM_FAIL();
    \\                stk[sp - 1u] = (v >= op.i32_a && v <= (i32)(i64)op.imm0) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_INT_MASK: {
    \\                if (sp <= floor) VM_FAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[sp - 1u], v)) VM_FAIL();
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = d >= 0LL && d < 64LL && ((op.imm0 >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp - 1u] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_UNION:
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                stk[sp - 2u] |= stk[sp - 1u]; sp--; break;
    \\            case OP_SET_INTER:
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                stk[sp - 2u] &= stk[sp - 1u]; sp--; break;
    \\            case OP_SET_DIFF:
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                stk[sp - 2u] &= ~stk[sp - 1u]; sp--; break;
    \\            case OP_SET_SUBEQ: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                u64 r = stk[--sp]; u64 l = stk[--sp];
    \\                stk[sp++] = ((l & ~r) == 0ULL) ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_CARD:
    \\                if (sp <= floor) VM_FAIL();
    \\                stk[sp - 1u] = (u64)popcnt64(stk[sp - 1u]); break;
    \\            case OP_SET_TEST: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) VM_FAIL();
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                bool hit = v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL &&
    \\                    ((s >> (u32)d) & 1ULL) != 0ULL;
    \\                stk[sp++] = hit ? 1ULL : 0ULL;
    \\            } break;
    \\            case OP_SET_ADD: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) VM_FAIL();
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                if (v > (i32)(i64)op.imm0 || d < 0LL || d >= 64LL) VM_FAIL();
    \\                stk[sp++] = s | (1ULL << (u32)d);
    \\            } break;
    \\            case OP_SET_REM: {
    \\                if (sp < floor + 2u) VM_FAIL();
    \\                i32 v = 0;
    \\                if (!vm_as_i32(stk[--sp], v)) VM_FAIL();
    \\                u64 s = stk[--sp];
    \\                i64 d = (i64)v - (i64)op.i32_a;
    \\                u64 b = (v <= (i32)(i64)op.imm0 && d >= 0LL && d < 64LL)
    \\                    ? (1ULL << (u32)d) : 0ULL;
    \\                stk[sp++] = s & ~b;
    \\            } break;
    \\            case OP_MASK_ANY:
    \\                if (sp >= 64u) VM_FAIL();
    \\                stk[sp++] = !word_eql(word_and(cur, op.mask), word_zero()) ? 1ULL : 0ULL;
    \\                break;
    \\            case OP_MASK_ALL:
    \\                if (sp >= 64u) VM_FAIL();
    \\                stk[sp++] = word_eql(word_and(cur, op.mask), op.mask) ? 1ULL : 0ULL; break;
    \\            case OP_MASK_NONE:
    \\                if (sp >= 64u) VM_FAIL();
    \\                stk[sp++] = word_eql(word_and(cur, op.mask), word_zero()) ? 1ULL : 0ULL;
    \\                break;
    \\            case OP_POP_COUNT:
    \\                if (sp >= 64u) VM_FAIL();
    \\                stk[sp++] = (u64)word_popcount(cur, op.mask); break;
    \\            case OP_POP_RULE: {
    \\                if (sp >= 64u) VM_FAIL();
    \\                u32 n = word_popcount(cur, op.mask);
    \\                if (n >= 64u) VM_FAIL();
    \\                u64 lut = test_bit(cur, op.u16_a) ? op.imm0 : op.imm1;
    \\                stk[sp++] = (lut >> n) & 1ULL;
    \\            } break;
    \\            case OP_JUMP: pc = op.u32_a; break;
    \\            case OP_JFALSE: {
    \\                if (sp <= floor) VM_FAIL();
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) VM_FAIL();
    \\                if (cond == 0ULL) pc = op.u32_a;
    \\            } break;
    \\            case OP_JTRUE: {
    \\                if (sp <= floor) VM_FAIL();
    \\                u64 cond = stk[--sp];
    \\                if (cond > 1ULL) VM_FAIL();
    \\                if (cond != 0ULL) pc = op.u32_a;
    \\            } break;
    \\            case OP_BAIL: VM_FAIL();
    \\
;

/// Sequence-read opcode cases shared by both interpreters; `VM_SEQ_CTX` supplies the trailing
/// `cur, next, assigned, has_next, strict` arguments of `vm_seq_read`.
pub const k_vm_cases_seqs =
    \\            case OP_SEQ_LEN: {
    \\                if (sp >= 64u) VM_FAIL();
    \\                u64 out = 0ULL;
    \\                if (!vm_seq_read(0u, op.flags, op.u32_a, 0, VM_SEQ_CTX, out)) VM_FAIL();
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_HEAD: {
    \\                if (sp >= 64u) VM_FAIL();
    \\                u64 out = 0ULL;
    \\                if (!vm_seq_read(1u, op.flags, op.u32_a, 0, VM_SEQ_CTX, out)) VM_FAIL();
    \\                stk[sp++] = out;
    \\            } break;
    \\            case OP_SEQ_INDEX: {
    \\                if (sp <= floor) VM_FAIL();
    \\                i32 idx = 0; u64 out = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], idx)) VM_FAIL();
    \\                if (!vm_seq_read(2u, op.flags, op.u32_a, idx, VM_SEQ_CTX, out)) VM_FAIL();
    \\                stk[sp++] = out;
    \\            } break;
    \\
;

pub const k_vm_eval_body_a =
    \\    u64 stk[64]; u32 sp = 0u; u32 floor = 0u;
    \\    u64 locs[16]; u16 loc_mask = 0u;
    \\    VmLoopFrame loops[8]; u32 lc = 0u;
    \\    u32 pc = 0u; u32 steps = 0u;
    \\    while (pc < op_len && steps < 65536u) {
    \\        steps += 1u;
    \\        GpuOpRec op = K_OPS[op_start + pc]; pc += 1u;
    \\        switch (op.tag) {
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
    \\
;

pub const k_vm_eval_vals =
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

pub const k_vm_eval_fcns_tail =
    \\                if (fc.elem_w > 64u || off > K_TOTAL_BITS ||
    \\                    fc.elem_w > K_TOTAL_BITS - off) return false;
    \\                u64 raw = get_field(sw, off, fc.elem_w); u64 dec = 0ULL;
    \\                if (!vm_decode_field(raw, fc.max_code, fc.has_base != 0u, fc.elem_base, dec))
    \\                    return false;
    \\                stk[sp++] = dec;
    \\            } break;
    \\
;

pub const k_vm_eval_fcns_nokeys =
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
    \\
++ k_vm_eval_fcns_tail;

pub const k_vm_eval_fcns_keys =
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
    \\
++ k_vm_eval_fcns_tail;

pub const k_vm_eval_loops_head =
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

pub const k_vm_eval_loops_idx_step =
    \\                if (!sc && f.kind == 1u && f.idx_pos < f.idx_end) {
    \\                    locs[f.slot] = K_VALUES[f.idx_pos];
    \\                    loops[lc - 1u].idx_pos += 1u; pc = f.body; break;
    \\                }
    \\
;

pub const k_vm_eval_loops_tail =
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
