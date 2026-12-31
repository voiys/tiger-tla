//! Static CUDA/HIP template text: trace-parent staging, `seed_visited`, and `rehash_table`.

pub const k_cand_stage_cuda_trace =
    \\    u32 pos = atomicAdd(tg_count, 1u);
    \\    if (pos < TTLA_TG_STAGE_CAP) {
    \\        tg_stage[pos * 2u] = nxt;
    \\        tg_stage[pos * 2u + 1u] = cur;
    \\    } else {
    \\        u32 gpos = atomicAdd(out_count, 1u);
    \\        if (gpos < params.frontier_out_cap) {
    \\            frontier_out[gpos * 2u] = nxt;
    \\            frontier_out[gpos * 2u + 1u] = cur;
    \\        } else {
    \\            record_violation(violation_flag, violation_out, TTLA_VIOL_FRONT_OVF,
    \\                nxt, cur, 0xFFFFFFFFu);
    \\        }
    \\    }
    \\}
    \\
    \\
;

pub const k_cuda_seed_head =
    \\extern "C" __global__ void seed_visited(
    \\    BfsParams params,
    \\    const StateWord* __restrict__ frontier_in,
    \\    
;

pub const k_cuda_seed_tail =
    \\ visited_primary,
    \\    StateWord* __restrict__ visited_slots,
    \\    u32* __restrict__ violation_flag
    \\) {
    \\    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (gid >= params.frontier_in_len) return;
    \\    StateWord key = canonicalize_key(frontier_in[gid]);
    \\    int ins = visited_insert(
    \\        visited_primary, visited_slots, key, params.table_mask, params.max_probe
    \\    );
    \\    if (ins < 0) atomicExch(violation_flag, 1u);
    \\}
    \\
    \\
;

pub const k_cuda_rehash_params =
    \\struct RehashParams {
    \\    u32 old_cap;
    \\    u32 new_mask;
    \\    u32 max_probe;
    \\    u32 _pad0;
    \\};
    \\
    \\
;

pub const k_cuda_rehash_counters =
    \\    if (moved != 0u) atomicAdd(&sm, 1u);
    \\    if (failed != 0u) atomicAdd(&sf, 1u);
    \\    __syncthreads();
    \\    if (threadIdx.x == 0u) {
    \\        if (sm > 0u) atomicAdd(&counters[0], sm);
    \\        if (sf > 0u) atomicAdd(&counters[1], sf);
    \\    }
    \\}
    \\
    \\
;

pub const k_cuda_rehash_prolog =
    \\    __shared__ u32 sm; __shared__ u32 sf;
    \\    if (threadIdx.x == 0u) { sm = 0u; sf = 0u; }
    \\    __syncthreads();
    \\    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    u32 moved = 0u; u32 failed = 0u;
    \\
;

pub const k_cuda_rehash_quotient =
    \\extern "C" __global__ void rehash_table(
    \\    RehashParams params,
    \\    const u32* __restrict__ old_primary,
    \\    const StateWord* __restrict__ old_slots,
    \\    u32* __restrict__ new_primary,
    \\    StateWord* __restrict__ new_slots,
    \\    u32* __restrict__ counters
    \\) {
    \\    (void)old_slots; (void)new_slots;
    \\
++ k_cuda_rehash_prolog ++
    \\    if (gid < params.old_cap) {
    \\        u32 ent = old_primary[gid];
    \\        if (ent != 0u) {
    \\            u32 omask = params.old_cap - 1u;
    \\            u32 opow = (u32)__popc(omask);
    \\            u32 npow = (u32)__popc(params.new_mask);
    \\            u32 h_old = (gid - ((ent & 127u) - 1u)) & omask;
    \\            u64 y = ((u64)(ent >> 7u) << opow) | (u64)h_old;
    \\            u32 h_new = (u32)y & params.new_mask;
    \\            u32 q_hi = ((u32)(y >> npow)) << 7u;
    \\            u32 lim = (params.max_probe <= 127u) ? params.max_probe : 127u;
    \\            if (lim > params.new_mask + 1u) lim = params.new_mask + 1u;
    \\            for (u32 d = 0u; d < lim; ++d) {
    \\                u32 slot = (h_new + d) & params.new_mask;
    \\                if (atomicCAS(&new_primary[slot], 0u, q_hi | (d + 1u)) == 0u) {
    \\                    moved = 1u; break;
    \\                }
    \\            }
    \\            if (moved == 0u) failed = 1u;
    \\        }
    \\    }
    \\
++ k_cuda_rehash_counters;

pub const k_cuda_rehash_wide =
    \\extern "C" __global__ void rehash_table(
    \\    RehashParams params,
    \\    const unsigned long long* __restrict__ old_primary,
    \\    const StateWord* __restrict__ old_slots,
    \\    unsigned long long* __restrict__ new_primary,
    \\    StateWord* __restrict__ new_slots,
    \\    u32* __restrict__ counters
    \\) {
    \\
++ k_cuda_rehash_prolog ++
    \\    if (gid < params.old_cap) {
    \\        unsigned long long tag = old_primary[gid];
    \\        if (tag != 0ULL) {
    \\            StateWord key = old_slots[gid];
    \\            u64 mix = mix_word(key);
    \\            unsigned long long ready = (unsigned long long)(fp62_tag(mix) | 2ULL);
    \\            if (tag != ready) {
    \\                failed = 1u;
    \\            } else {
    \\                u32 slot = (u32)(mix ^ (mix >> 32)) & params.new_mask;
    \\                u32 limit = (params.max_probe <= params.new_mask)
    \\                    ? params.max_probe : (params.new_mask + 1u);
    \\                for (u32 p = 0u; p < limit; ++p) {
    \\                    if (atomicCAS(&new_primary[slot], 0ULL, ready) == 0ULL) {
    \\                        new_slots[slot] = key;
    \\                        moved = 1u; break;
    \\                    }
    \\                    slot = (slot + 1u) & params.new_mask;
    \\                }
    \\                if (moved == 0u) failed = 1u;
    \\            }
    \\        }
    \\    }
    \\
++ k_cuda_rehash_counters;
