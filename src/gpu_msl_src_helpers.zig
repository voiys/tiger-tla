//! Static MSL/CUDA template text, part 4: wide-field ops, VM helpers, CUDA entry,
//! and shared format templates.

pub const k_wide_field_ops = [_][]const u8{
    \\@FQ@ u64 get_field(StateWord v, u32 off, u32 w) {
    \\    if (w == 0u) return 0ULL;
    \\    u32 lane = off >> 6u; u32 sh = off & 63u;
    \\    u64 raw = v.w[lane] >> sh;
    \\    if (sh + w > 64u) raw |= v.w[lane + 1u] << (64u - sh);
    \\    return raw & mask64(w);
    \\}
    \\
    ,
    \\@FQ@ StateWord set_field(StateWord v, u32 off, u32 w, u64 raw) {
    \\    if (w == 0u) return v;
    \\    u32 lane = off >> 6u; u32 sh = off & 63u;
    \\    u64 m = mask64(w); u64 rv = raw & m;
    \\    v.w[lane] = (v.w[lane] & ~(m << sh)) | (rv << sh);
    \\    if (sh + w > 64u) {
    \\        u32 rem = 64u - sh; u64 hm = mask64(w - rem);
    \\        v.w[lane + 1u] = (v.w[lane + 1u] & ~hm) | ((rv >> rem) & hm);
    \\    }
    \\    return v;
    \\}
    \\
    ,
    \\@FQ@ bool test_bit(StateWord v, u32 b) {
    \\    return get_field(v, b, 1u) != 0ULL;
    \\}
    \\@FQ@ StateWord set_bit(StateWord v, u32 b) {
    \\    return set_field(v, b, 1u, 1ULL);
    \\}
    \\@FQ@ StateWord clear_bit(StateWord v, u32 b) {
    \\    return set_field(v, b, 1u, 0ULL);
    \\}
    \\
    ,
    \\@FQ@ u32 word_popcount(StateWord v, StateWord m) {
    \\    u32 c = 0u;
    \\    for (u32 i = 0u; i < @L@u; ++i) c += popcnt64(v.w[i] & m.w[i]);
    \\    return c;
    \\}
    \\@FQ@ u64 mix_word(StateWord v) {
    \\    u64 h = 0x9e3779b97f4a7c15ULL;
    \\    for (u32 i = 0u; i < @L@u; ++i) h = mix64(h ^ v.w[i]);
    \\    return h;
    \\}
    \\@FQ@ u32 hash_word(StateWord v) {
    \\    u64 m = mix_word(v); return (u32)(m ^ (m >> 32));
    \\}
    \\
    \\
    ,
};

pub const k_vm_core_helpers = [_][]const u8{
    \\@FQ@ bool vm_decode_field(
    \\    u64 raw, u64 max_code, bool has_base, i32 base, @TR@u64& out
    \\) {
    \\    if (raw > max_code) return false;
    \\    if (!has_base) { out = raw; return true; }
    \\    i64 v = (i64)base + (i64)raw;
    \\    if (v < -2147483648LL || v > 2147483647LL) return false;
    \\    out = (u64)v; return true;
    \\}
    \\
    \\
    ,
    \\@FQ@ bool vm_encode_field(
    \\    u64 val, u32 width, u64 max_code, bool has_base,
    \\    i32 base, @TR@u64& out
    \\) {
    \\    u64 raw = val;
    \\    if (has_base) {
    \\        i64 s = (i64)val;
    \\        if (s < -2147483648LL || s > 2147483647LL) return false;
    \\        i64 d = s - (i64)base;
    \\        if (d < 0LL) return false;
    \\        raw = (u64)d;
    \\    }
    \\    if (raw > max_code || raw > mask64(width)) return false;
    \\    out = raw; return true;
    \\}
    \\
    \\
    ,
    \\@FQ@ bool vm_int_cmp(u8 cmp, i32 a, i32 b) {
    \\    switch (cmp) {
    \\        case 0u: return a == b; case 1u: return a != b;
    \\        case 2u: return a < b;  case 3u: return a <= b;
    \\        case 4u: return a > b;  default: return a >= b;
    \\    }
    \\}
    \\
    \\@FQ@ i64 vm_div_floor(i64 a, i64 b) {
    \\    i64 q = a / b; i64 r = a % b;
    \\    if (r != 0LL && ((r < 0LL) != (b < 0LL))) q -= 1LL;
    \\    return q;
    \\}
    \\
    \\@FQ@ i64 vm_mod_euclid(i64 a, i64 b) {
    \\    i64 r = a % b; return (r < 0LL) ? (r + b) : r;
    \\}
    \\
    \\
    ,
};

pub const k_vm_int_helpers = [_][]const u8{
    \\@FQ@ bool vm_as_i32(u64 raw, @TR@i32& out) {
    \\    i64 s = (i64)raw;
    \\    if (s < -2147483648LL || s > 2147483647LL) return false;
    \\    out = (i32)s; return true;
    \\}
    \\
    \\@FQ@ bool vm_fit_i32(i64 s, @TR@u64& out) {
    \\    if (s < -2147483648LL || s > 2147483647LL) return false;
    \\    out = (u64)s; return true;
    \\}
    \\
    \\
    ,
};

pub const k_vm_write_helpers = [_][]const u8{
    \\@FQ@ bool vm_write_range(
    \\    @TR@StateWord& st, @TR@StateWord& asgn,
    \\    u32 off, u32 w, u64 raw, bool patch
    \\) {
    \\    if (w > 64u || off > K_TOTAL_BITS ||
    \\        w > K_TOTAL_BITS - off) return false;
    \\    if (w == 0u) return true;
    \\    u64 m = mask64(w);
    \\    if (get_field(K_STATE_MASK, off, w) != m) return false;
    \\    u64 ov = get_field(asgn, off, w);
    \\    if (patch) { if (ov != m) return false; }
    \\    else if (ov != 0ULL && (get_field(st, off, w) & ov) != (raw & ov))
    \\        return false;
    \\    st = set_field(st, off, w, raw & m);
    \\    asgn = set_field(asgn, off, w, m);
    \\    return true;
    \\}
    \\
    \\@FQ@ bool vm_write_mask(
    \\    @TR@StateWord& st, @TR@StateWord& asgn,
    \\    StateWord val, StateWord mask
    \\) {
    \\    if (!word_eql(word_and(mask, K_STATE_MASK), mask)) return false;
    \\    StateWord ov = word_and(asgn, mask);
    \\    if (!word_eql(word_and(ov, val), word_and(ov, st))) return false;
    \\    st = word_or(word_and(st, word_not(mask)), word_and(val, mask));
    \\    asgn = word_or(asgn, mask);
    \\    return true;
    \\}
    \\
    \\
    ,
};

pub const k_vm_seq_read_helper = [_][]const u8{
    \\@FQ@ bool vm_seq_read(
    \\    u8 mode, u8 flags, u32 seq_id, i32 idx, StateWord cur, StateWord nxt,
    \\    StateWord asgn, bool has_nxt, bool chk_asgn, @TR@u64& out
    \\) {
    \\    bool from_nxt = (flags & 1u) != 0u;
    \\    if (from_nxt && !has_nxt) return false;
    \\    SeqSpec sq = K_SEQUENCES[seq_id];
    \\    StateWord sw = from_nxt ? nxt : cur;
    \\    if (from_nxt && chk_asgn && sq.len_w > 0u &&
    \\        get_field(asgn, sq.len_off, sq.len_w) != mask64(sq.len_w))
    \\        return false;
    \\    u64 l = get_field(sw, sq.len_off, sq.len_w);
    \\    if (l > (u64)sq.len_max) return false;
    \\    if (mode == 0u) { out = l; return true; }
    \\    u32 ei = (mode == 1u) ? 1u : (u32)idx;
    \\    if ((mode == 2u && idx < 1) || (u64)ei > l) return false;
    \\    u32 off = (u32)sq.first_off + (ei - 1u) * (u32)sq.stride;
    \\    if (from_nxt && chk_asgn && sq.elem_w > 0u &&
    \\        get_field(asgn, off, sq.elem_w) != mask64(sq.elem_w)) return false;
    \\    u64 raw = get_field(sw, off, sq.elem_w);
    \\    return vm_decode_field(raw, sq.max_code, sq.has_base != 0u,
    \\        sq.int_base, out);
    \\}
    \\
    \\
    ,
};

pub const k_bfs_step_entry_cuda_head =
    \\extern "C" __global__ void bfs_step(
    \\    BfsParams params,
    \\    const StateWord* __restrict__ frontier_in,
    \\    StateWord* __restrict__ frontier_out,
    \\    u32* __restrict__ out_count,
    \\    unsigned long long* __restrict__ generated_count,
    \\    u32* __restrict__ violation_flag,
    \\    ViolationRecord* __restrict__ violation_out,
    \\    
;

pub const k_bfs_step_entry_cuda_body =
    \\ visited_primary,
    \\    StateWord* __restrict__ visited_slots
    \\) {
    \\    u32 gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\    u32 lid = threadIdx.x; u32 tg_size = blockDim.x;
    \\    __shared__ StateWord tg_stage[TTLA_TG_STAGE_CAP];
    \\    __shared__ u32 tg_count; __shared__ u32 tg_gen;
    \\    __shared__ u32 tg_base;
    \\    if (lid == 0u) { tg_count = 0u; tg_gen = 0u; }
    \\    __syncthreads();
    \\    u32 local_gen = 0u; u32 local_emitted = 0u;
    \\    if (gid < params.frontier_in_len && *violation_flag == 0u) {
    \\        StateWord cur = frontier_in[gid];
    \\
;

/// MSL `simd_alloc_*` helper template: (fn qualifier, name suffix, atomic address space).
pub const simd_alloc_fmt =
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
pub const probe_loop_head =
    "    u32 slot = (u32)(mix ^ (mix >> 32)) & table_mask;\n" ++
    "    u32 limit = (max_probe <= table_mask) ? max_probe : (table_mask + 1u);\n" ++
    "    for (u32 p = 0u; p < limit; ++p) {{\n";
