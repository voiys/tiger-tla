//! Static MSL template text, part 3: wide-state commit, indirect BFS, and rehash kernels.

pub const k_msl_wide_commit =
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
    \\#ifdef TTLA_TRACE_PARENTS
    \\    StateWord st = cand[idx * 2u];
    \\#else
    \\    StateWord st = cand[idx];
    \\#endif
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
    \\#ifdef TTLA_TRACE_PARENTS
    \\            st = cand[idx * 2u];
    \\#else
    \\            st = cand[idx];
    \\#endif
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
    \\#ifdef TTLA_TRACE_PARENTS
    \\                frontier_out[dst * 2u] = st;
    \\                frontier_out[dst * 2u + 1u] = cand[idx * 2u + 1u];
    \\#else
    \\                frontier_out[dst] = st;
    \\#endif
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

pub const k_msl_bfs_step_indirect =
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
    \\
;

pub const k_msl_bfs_advance_indirect =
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
    \\    if (next_len >= st->grow_thresh || dist + (u64)next_len * 2ULL >= tgrow) {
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

pub const k_msl_bfs_indirect = k_msl_bfs_step_indirect ++ k_msl_bfs_advance_indirect;

pub const k_msl_wide_batch =
    \\struct WideBatchState {
    \\    u32 tg_x;
    \\    u32 tg_y;
    \\    u32 tg_z;
    \\    u32 frontier_in_len;
    \\    u32 waves_done;
    \\    u32 peak_frontier;
    \\    u32 tg_size;
    \\    u32 cand_cap;
    \\    u32 frontier_out_cap;
    \\    u32 frontier_grow_cap;
    \\    u32 grow_thresh;
    \\    u32 table_grow_use_cand;
    \\    u32 table_grow_lo;
    \\    u32 table_grow_hi;
    \\    u32 distinct_lo;
    \\    u32 distinct_hi;
    \\    u32 gen_latched_lo;
    \\    u32 gen_latched_hi;
    \\    u32 bail_reason;
    \\    u32 residual_len;
    \\    u32 residual_rounds;
    \\    u32 _pad0;
    \\};
    \\
    \\static inline void wide_stop_batch(
    \\    device WideBatchState* st, device CommitIndirectState* cind, u32 reason
    \\) {
    \\    st->bail_reason = reason;
    \\    st->tg_x = 0u;
    \\    cind->tg_x = 0u;
    \\    cind->active_len = 0u;
    \\}
    \\
    \\static inline void wide_latch_gen(device WideBatchState* st, device atomic_uint* gen_count) {
    \\    u64 wg = ((u64)atomic_load_explicit(&gen_count[1], memory_order_relaxed) << 32u) |
    \\             (u64)atomic_load_explicit(&gen_count[0], memory_order_relaxed);
    \\    u64 gl = ((u64)st->gen_latched_hi << 32u) | (u64)st->gen_latched_lo;
    \\    gl += wg;
    \\    st->gen_latched_lo = (u32)gl;
    \\    st->gen_latched_hi = (u32)(gl >> 32u);
    \\    atomic_store_explicit(&gen_count[0], 0u, memory_order_relaxed);
    \\    atomic_store_explicit(&gen_count[1], 0u, memory_order_relaxed);
    \\}
    \\
    \\static inline u64 wide_record_wave(
    \\    device WideBatchState* st, device atomic_uint* gen_count,
    \\    device atomic_uint* out_count, thread u32& next_len_out
    \\) {
    \\    wide_latch_gen(st, gen_count);
    \\    st->waves_done += 1u;
    \\    if (st->frontier_in_len > st->peak_frontier) st->peak_frontier = st->frontier_in_len;
    \\    u32 nl = atomic_load_explicit(out_count, memory_order_relaxed);
    \\    next_len_out = nl;
    \\    u64 dist = ((u64)st->distinct_hi << 32u) | (u64)st->distinct_lo;
    \\    dist += (u64)((nl < st->frontier_out_cap) ? nl : st->frontier_out_cap);
    \\    st->distinct_lo = (u32)dist;
    \\    st->distinct_hi = (u32)(dist >> 32u);
    \\    return dist;
    \\}
    \\
    \\kernel void wide_gate_indirect(
    \\    device CommitIndirectState* cind [[buffer(12)]],
    \\    device WideBatchState* st [[buffer(13)]],
    \\    device atomic_uint* cand_count [[buffer(14)]],
    \\    device atomic_uint* gen_count [[buffer(15)]],
    \\    device atomic_uint* residual_count [[buffer(16)]],
    \\    device atomic_uint* out_count [[buffer(17)]],
    \\    const device atomic_uint* violation_flag [[buffer(18)]]
    \\) {
    \\    if (st->tg_x == 0u || st->bail_reason != 0u) {
    \\        cind->tg_x = 0u; cind->active_len = 0u;
    \\        return;
    \\    }
    \\    u32 clen = atomic_load_explicit(cand_count, memory_order_relaxed);
    \\    u32 v = atomic_load_explicit(violation_flag, memory_order_relaxed);
    \\    if (v == TTLA_VIOL_FRONT_OVF && clen > st->cand_cap) {
    \\        wide_stop_batch(st, cind, 1u);
    \\        return;
    \\    }
    \\    if (v != 0u) {
    \\        wide_latch_gen(st, gen_count);
    \\        st->waves_done += 1u;
    \\        if (st->frontier_in_len > st->peak_frontier) st->peak_frontier = st->frontier_in_len;
    \\        st->frontier_in_len = 0u;
    \\        wide_stop_batch(st, cind, 5u);
    \\        return;
    \\    }
    \\    if (clen == 0u) {
    \\        atomic_store_explicit(out_count, 0u, memory_order_relaxed);
    \\        atomic_store_explicit(residual_count, 0u, memory_order_relaxed);
    \\        cind->tg_x = 0u; cind->active_len = 0u; cind->use_active = 0u; cind->rounds_done = 0u;
    \\        return;
    \\    }
    \\    u64 dist = ((u64)st->distinct_hi << 32u) | (u64)st->distinct_lo;
    \\    u64 tgrow = ((u64)st->table_grow_hi << 32u) | (u64)st->table_grow_lo;
    \\    if (((st->table_grow_use_cand != 0u) ? (dist + (u64)clen) : dist) >= tgrow) {
    \\        wide_stop_batch(st, cind, 2u);
    \\        return;
    \\    }
    \\    if (clen > st->frontier_grow_cap) {
    \\        wide_stop_batch(st, cind, 3u);
    \\        return;
    \\    }
    \\    atomic_store_explicit(out_count, 0u, memory_order_relaxed);
    \\    atomic_store_explicit(residual_count, 0u, memory_order_relaxed);
    \\    cind->active_len = clen; cind->use_active = 0u; cind->rounds_done = 0u;
    \\    u32 tg = st->tg_size;
    \\    cind->tg_size = tg;
    \\    cind->tg_x = (clen - 1u) / tg + 1u; cind->tg_y = 1u; cind->tg_z = 1u;
    \\}
    \\
    \\kernel void wide_advance_indirect(
    \\    device CommitIndirectState* cind [[buffer(12)]],
    \\    device WideBatchState* st [[buffer(13)]],
    \\    device atomic_uint* cand_count [[buffer(14)]],
    \\    device atomic_uint* gen_count [[buffer(15)]],
    \\    device atomic_uint* out_count [[buffer(17)]],
    \\    const device atomic_uint* violation_flag [[buffer(18)]]
    \\) {
    \\    if (st->tg_x == 0u || st->bail_reason != 0u) return;
    \\    u32 v = atomic_load_explicit(violation_flag, memory_order_relaxed);
    \\    u32 rem = cind->active_len;
    \\    if (v == 0u && rem > 0u) {
    \\        st->residual_len = rem;
    \\        st->residual_rounds = cind->rounds_done;
    \\        wide_stop_batch(st, cind, 4u);
    \\        return;
    \\    }
    \\    u32 next_len = 0u;
    \\    u64 dist = wide_record_wave(st, gen_count, out_count, next_len);
    \\    if (v != 0u) {
    \\        st->frontier_in_len = 0u;
    \\        wide_stop_batch(st, cind, 5u);
    \\        return;
    \\    }
    \\    st->frontier_in_len = next_len;
    \\    atomic_store_explicit(cand_count, 0u, memory_order_relaxed);
    \\    u64 tgrow = ((u64)st->table_grow_hi << 32u) | (u64)st->table_grow_lo;
    \\    if (next_len == 0u || next_len >= st->grow_thresh ||
    \\        dist + (u64)next_len * 2ULL >= tgrow) {
    \\        st->tg_x = 0u;
    \\        return;
    \\    }
    \\    atomic_store_explicit(out_count, 0u, memory_order_relaxed);
    \\    st->tg_x = (next_len - 1u) / st->tg_size + 1u;
    \\}
    \\
    \\
;

/// Parallel visited-table growth: one thread per old slot re-inserts its exact key into the
/// zero-filled (blit) new table. Keys are unique, so claiming an empty slot is sufficient;
/// `counters[0]` counts moved keys and `counters[1]` probe exhaustion (host verifies both).
pub const k_msl_rehash_params =
    \\struct RehashParams {
    \\    u32 old_cap;
    \\    u32 new_mask;
    \\    u32 max_probe;
    \\    u32 _pad0;
    \\};
    \\
    \\
;

pub const k_msl_rehash_exact =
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
    \\
++ k_msl_rehash_counters;

pub const k_msl_rehash_counters =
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

pub const k_msl_rehash_head_word =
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
    \\
;

pub const k_msl_rehash_quotient = k_msl_rehash_head_word ++
    \\    (void)old_slots; (void)new_slots;
    \\    if (gid < params.old_cap) {
    \\        u32 entry = old_primary[gid];
    \\        if (entry != 0u) {
    \\            u32 old_mask = params.old_cap - 1u;
    \\            u32 old_pow2 = (u32)popcount(old_mask);
    \\            u32 new_pow2 = (u32)popcount(params.new_mask);
    \\            u32 d_old = (entry & 127u) - 1u;
    \\            u32 q_old = entry >> 7u;
    \\            u32 h_old = (gid - d_old) & old_mask;
    \\            u64 y = ((u64)q_old << old_pow2) | (u64)h_old;
    \\            u32 h_new = (u32)y & params.new_mask;
    \\            u32 q_shifted = ((u32)(y >> new_pow2)) << 7u;
    \\            u32 limit = (params.max_probe <= 127u) ? params.max_probe : 127u;
    \\            if (limit > params.new_mask + 1u) limit = params.new_mask + 1u;
    \\            for (u32 d = 0u; d < limit; ++d) {
    \\                u32 slot = (h_new + d) & params.new_mask;
    \\                u32 want = q_shifted | (d + 1u);
    \\                u32 exp = 0u; u32 tries = 0u;
    \\                while (exp == 0u && tries < 65536u) {
    \\                    if (atomic_compare_exchange_weak_explicit(&new_primary[slot], &exp, want,
    \\                            memory_order_relaxed, memory_order_relaxed)) {
    \\                        moved = true;
    \\                        break;
    \\                    }
    \\                    ++tries;
    \\                }
    \\                if (moved || exp == 0u) break;
    \\            }
    \\            if (!moved) failed = true;
    \\        }
    \\    }
    \\
++ k_msl_rehash_counters;

pub const k_msl_rehash_wide = k_msl_rehash_head_word ++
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
    \\
++ k_msl_rehash_counters;
