//! Static MSL/CUDA template text, part 2: `vm_action` fragments, queue flush
//! and candidate-staging bodies.

pub const k_vm_act_body_a =
    \\    u64 stk[64]; u32 sp = 0u; u32 floor = 0u;
    \\    u64 locs[16]; u16 loc_mask = 0u;
    \\    StateWord st = word_zero(); StateWord asgn = word_zero();
    \\    u64 logical = 0ULL; u64 at_val = 0ULL; bool has_at = false; bool can_emit = true;
    \\    u32 pc = entry; u32 steps = 0u;
    \\    while (pc < op_len && steps < 65536u) {
    \\        steps += 1u; GpuOpRec op = K_OPS[op_start + pc]; pc += 1u;
    \\        switch (op.tag) {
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
    \\            case OP_AT:
    \\                if (!has_at || sp >= 64u) TTLA_VM_BAIL();
    \\                stk[sp++] = at_val; break;
    \\            case OP_SAVE_AT:
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                at_val = stk[--sp]; has_at = true; break;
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
    \\
;

pub const k_vm_cases_values =
    \\            case OP_LUT: {
    \\                if (sp <= floor) VM_FAIL();
    \\                u64 idx = stk[--sp];
    \\                if (idx >= op.u32_b) VM_FAIL();
    \\                stk[sp++] = K_VALUES[op.u32_a + (u32)idx];
    \\            } break;
    \\            case OP_INT_SLICE: {
    \\                if (sp <= floor) VM_FAIL();
    \\                i32 v = 0; u64 hit = 0ULL;
    \\                if (!vm_as_i32(stk[--sp], v)) VM_FAIL();
    \\                for (u32 i = 0u; i < op.u32_b; ++i) {
    \\                    if (v == (i32)(i64)K_VALUES[op.u32_a + i]) { hit = 1ULL; break; }
    \\                }
    \\                stk[sp++] = hit;
    \\            } break;
    \\
;

pub const k_vm_act_seqs =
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

pub const k_vm_act_fcn_key_lookup =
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
    \\
;

pub const k_vm_act_fcn_read_tail =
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
    \\
;

pub const k_vm_act_except_tail =
    \\                u64 enc = 0ULL;
    \\                if (!vm_encode_field(val, fc.elem_w, fc.max_code,
    \\                        fc.has_base != 0u, fc.elem_base, enc)) TTLA_VM_BAIL();
    \\                u32 off = (u32)fc.first_off + idx * (u32)fc.stride;
    \\                if (!vm_write_range(st, asgn, off, fc.elem_w, enc, true)) TTLA_VM_BAIL();
    \\                if (fc.has_assign != 0u) logical |= (1ULL << fc.assign_slot);
    \\            } break;
    \\
;

pub const k_vm_act_fcn_nokey_idx =
    \\                i32 ki = 0;
    \\                if (!vm_as_i32(k, ki)) TTLA_VM_BAIL();
    \\                i64 d = (i64)ki - (i64)fc.key_base;
    \\                if (d < 0LL || d >= (i64)fc.count) TTLA_VM_BAIL();
    \\                u32 idx = (u32)d;
    \\
;

pub const k_vm_act_fcns_nokeys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\
++ k_vm_act_fcn_nokey_idx ++
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\
++ k_vm_act_fcn_read_tail ++
    \\            case OP_EXCEPT_UPD: {
    \\                if (!can_emit || sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 val = stk[--sp]; u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\
++ k_vm_act_fcn_nokey_idx ++ k_vm_act_except_tail;

pub const k_vm_act_fcns_keys =
    \\            case OP_FCN_INDEX: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\                u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\
++ k_vm_act_fcn_key_lookup ++
    \\                StateWord sw = (op.flags & 1u) ? st : cur;
    \\
++ k_vm_act_fcn_read_tail ++
    \\            case OP_EXCEPT_UPD: {
    \\                if (!can_emit || sp < floor + 2u) TTLA_VM_BAIL();
    \\                u64 val = stk[--sp]; u64 k = stk[--sp]; FcnSpec fc = K_FUNCTIONS[op.u32_a];
    \\
++ k_vm_act_fcn_key_lookup ++ k_vm_act_except_tail;

pub const k_vm_act_popgrid =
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

pub const k_vm_emit_mult_body =
    \\                u64 mult = stk[--sp];
    \\                if (mult > 0x00FFFFFFULL) TTLA_VM_BAIL();
    \\                if (mult > 0ULL) {
    \\                    if (!word_eql(asgn, K_STATE_MASK) ||
    \\                        (logical & K_REQUIRED_ASSIGNMENTS) != K_REQUIRED_ASSIGNMENTS) {
    \\                        TTLA_VM_BAIL();
    \\                    }
    \\                    emit_candidate(cur, st, inv_mask, (u32)mult, params, frontier_out,
    \\                        out_count, violation_flag, violation_out, visited_primary,
    \\                        visited_slots, tg_stage, tg_count, local_gen, local_emitted);
    \\                }
    \\
;

pub const k_vm_act_end_noloop =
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
    \\                emit_candidate(cur, st, inv_mask, 1u, params, frontier_out, out_count,
    \\                    violation_flag, violation_out, visited_primary, visited_slots,
    \\                    tg_stage, tg_count, local_gen, local_emitted);
    \\                return;
    \\            case OP_EMIT_MULT: {
    \\                if (sp <= floor) TTLA_VM_BAIL();
    \\
++ k_vm_emit_mult_body ++
    \\                return;
    \\            }
    \\            default: TTLA_VM_BAIL();
    \\        }
    \\    }
    \\    if (steps >= 65536u) TTLA_VM_BAIL();
    \\}
    \\
    \\
;

pub const k_vm_act_loops_decl =
    \\    VmActLoopFrame loops[8]; u32 lc = 0u;
    \\
;

pub const k_vm_act_loops_idx =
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

pub const k_vm_act_loops_core =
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

pub const k_vm_act_loops_end =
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
    \\                emit_candidate(cur, st, inv_mask, 1u, params, frontier_out, out_count,
    \\                    violation_flag, violation_out, visited_primary, visited_slots,
    \\                    tg_stage, tg_count, local_gen, local_emitted);
    \\                if (lc == 0u) return;
    \\                break;
    \\            case OP_EMIT_MULT: {
    \\                if (!can_emit || sp <= floor) TTLA_VM_BAIL();
    \\
++ k_vm_emit_mult_body ++
    \\                if (lc == 0u) return;
    \\            } break;
    \\            default: TTLA_VM_BAIL();
    \\        }
    \\    }
    \\    if (steps >= 65536u) TTLA_VM_BAIL();
    \\}
    \\
    \\
;

pub const k_flush_drain_loop_trace =
    \\    for (u32 i = lid; i < staged; i += tg_size) {
    \\        u32 dst = tg_base + i;
    \\        if (dst < params.frontier_out_cap) {
    \\            frontier_out[dst * 2u] = tg_stage[i * 2u];
    \\            frontier_out[dst * 2u + 1u] = tg_stage[i * 2u + 1u];
    \\        } else {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\                tg_stage[i * 2u], word_zero(), 0xFFFFFFFFu);
    \\        }
    \\    }
    \\}
    \\
;

pub const k_flush_msl_head =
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
    \\
;

pub const k_flush_msl = k_flush_msl_head ++ k_flush_drain_loop;
pub const k_flush_msl_trace = k_flush_msl_head ++ k_flush_drain_loop_trace;

pub const k_flush_drain_loop =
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

pub const k_flush_cuda_head =
    \\    if (local_gen > 0u) atomicAdd(&tg_gen, local_gen);
    \\    __syncthreads();
    \\    u32 staged = tg_count;
    \\    if (staged > TTLA_TG_STAGE_CAP) staged = TTLA_TG_STAGE_CAP;
    \\    if (lid == 0u) {
    \\        if (tg_gen > 0u) atomicAdd(generated_count, (unsigned long long)tg_gen);
    \\        tg_base = (staged > 0u) ? atomicAdd(out_count, staged) : 0u;
    \\    }
    \\    __syncthreads();
    \\
;

pub const k_flush_cuda = k_flush_cuda_head ++ k_flush_drain_loop;
pub const k_flush_cuda_trace = k_flush_cuda_head ++ k_flush_drain_loop_trace;

pub const k_cand_body_prefix =
    \\    local_gen += mult; local_emitted += 1u;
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

pub const k_cand_stage_msl =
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

pub const k_cand_stage_msl_trace =
    \\    if (atomic_load_explicit(tg_count, memory_order_relaxed) < TTLA_TG_STAGE_CAP) {
    \\        u32 pos = simd_alloc_tg(tg_count);
    \\        if (pos < TTLA_TG_STAGE_CAP) {
    \\            tg_stage[pos * 2u] = nxt;
    \\            tg_stage[pos * 2u + 1u] = cur;
    \\            return;
    \\        }
    \\    }
    \\    u32 gpos = simd_alloc_dev(out_count);
    \\    if (gpos < params.frontier_out_cap) {
    \\        frontier_out[gpos * 2u] = nxt;
    \\        frontier_out[gpos * 2u + 1u] = cur;
    \\    } else {
    \\        record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\            nxt, cur, 0xFFFFFFFFu);
    \\    }
    \\}
    \\
    \\
;

pub const k_cand_stage_cuda =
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
