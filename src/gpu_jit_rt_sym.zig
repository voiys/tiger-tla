//! Small-group (`|G| <= 24`) exact packed symmetry canonicalization.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const rt_fields = @import("gpu_jit_rt_fields.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const JitSym = rt_types.JitSym;
const SymInstr = rt_types.SymInstr;
const get_bits = rt_fields.get_bits;
const max_sym_perms = rt_types.max_sym_perms;
const topk = rt_types.topk;

// =========================================================================
// Small-Group (|G| <= 24) Exact Packed Symmetry Canonicalization
// =========================================================================

inline fn lanes_less_than(comptime L: usize, a: *const [L]u64, b: *const [L]u64) bool {
    var i: usize = L;
    while (i > 0) {
        i -= 1;
        if (a[i] != b[i]) return a[i] < b[i];
    }
    return false;
}

inline fn or_bits_lanes(comptime L: usize, dst: *[L]u64, off: u16, wd: u8, val: u64) void {
    assert(wd > 0);
    assert(wd <= 64);
    assert(@as(u32, off) + wd <= L * 64);
    assert((val & ~ir.mask64(wd)) == 0);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    dst[ln] |= val << sh;
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        dst[ln + 1] |= val >> rem;
    }
}

inline fn exec_sym_leaf(
    comptime L: usize,
    sym: *const JitSym,
    state: *const [L]u64,
    cand: *[L]u64,
    instr: SymInstr,
    shift: u16,
) bool {
    assert(L >= 1);
    assert(L <= 8);
    assert(shift < L * 64);
    switch (instr) {
        .copy_field => |cf| {
            const raw = get_bits(state, cf.src_off + shift, cf.width);
            or_bits_lanes(L, cand, cf.dst_off + shift, cf.width, raw);
            return true;
        },
        .map_enum => |me| {
            const raw = get_bits(state, me.src_off + shift, me.width);
            if (raw >= me.domain_len) return false;
            const mapped: u64 = sym.maps[me.table_start + @as(usize, @intCast(raw))];
            or_bits_lanes(L, cand, me.dst_off + shift, me.width, mapped);
            return true;
        },
        .map_subset => |ms| {
            var bits = get_bits(state, ms.src_off + shift, ms.len);
            while (bits != 0) {
                const b: usize = @intCast(@ctz(bits));
                bits &= bits - 1;
                const db: u16 = sym.maps[ms.map_start + b] + shift;
                assert(db < L * 64);
                cand[db >> 6] |= @as(u64, 1) << @truncate(db);
            }
            return true;
        },
        .map_wide_subset => |mw| {
            var pos: u16 = 0;
            while (pos < mw.len) : (pos += 64) {
                const chunk: u8 = @intCast(@min(@as(u16, 64), mw.len - pos));
                var bits = get_bits(state, mw.src_off + shift + pos, chunk);
                while (bits != 0) {
                    const b: u16 = @intCast(@ctz(bits));
                    bits &= bits - 1;
                    const db: u16 = sym.maps[mw.map_start + pos + b] + shift;
                    assert(db < L * 64);
                    cand[db >> 6] |= @as(u64, 1) << @truncate(db);
                }
            }
            return true;
        },
        .map_seq => unreachable,
    }
}

/// Executes one `map_seq` instruction: remaps the length field, then every live element slot.
/// Returns `false` if the length exceeds the capacity or an element is out of its closed domain.
inline fn exec_sym_seq(
    comptime L: usize,
    sym: *const JitSym,
    state: *const [L]u64,
    cand: *[L]u64,
    sq: @FieldType(SymInstr, "map_seq"),
) bool {
    assert(L >= 1);
    assert(L <= 8);
    assert(sq.body_start + sq.body_len <= sym.seq_body.len);
    const len = get_bits(state, sq.src_len_off, sq.len_width);
    if (len > sq.capacity) return false;
    if (sq.len_width > 0) or_bits_lanes(L, cand, sq.dst_len_off, sq.len_width, len);
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    var idx: u16 = 0;
    while (idx < len) : (idx += 1) {
        const sh: u16 = idx * sq.stride;
        for (body) |bi| {
            if (!exec_sym_leaf(L, sym, state, cand, bi, sh)) return false;
        }
    }
    assert(idx == len);
    return true;
}

/// Applies the instruction range of permutation `p` to `cand` (pre-seeded with `perm_inv`).
/// Returns `false` if any field or sequence length is outside its closed domain.
inline fn exec_sym_perm(
    comptime L: usize,
    sym: *const JitSym,
    state: *const [L]u64,
    cand: *[L]u64,
    p: usize,
) bool {
    assert(p < sym.perm_count);
    const r = sym.perm_ranges[p];
    assert(r.start + r.len <= sym.instrs.len);
    for (sym.instrs[r.start..][0..r.len]) |instr| {
        const ok = if (instr == .map_seq)
            exec_sym_seq(L, sym, state, cand, instr.map_seq)
        else
            exec_sym_leaf(L, sym, state, cand, instr, 0);
        if (!ok) return false;
    }
    return true;
}

/// Computes exact lexicographic minimum across all `g \in G` (`id` + `sym.perm_count` perms).
/// Returns `false` if any packed field or sequence length is out of its closed domain.
pub fn canonicalize_lanes(
    comptime L: usize,
    sym: *const JitSym,
    state: *const [L]u64,
    out: *[L]u64,
) bool {
    assert(sym.perm_count >= 1);
    assert(sym.perm_count <= max_sym_perms);
    assert((state[L - 1] & topk) == 0);
    var best: [L]u64 = state.*;
    for (0..sym.perm_count) |p| {
        var cand: [L]u64 = undefined;
        inline for (0..L) |i| cand[i] = state[i] & sym.perm_inv[p][i];
        if (!exec_sym_perm(L, sym, state, &cand, p)) return false;
        assert((cand[L - 1] & topk) == 0);
        if (lanes_less_than(L, &cand, &best)) best = cand;
    }
    out.* = best;
    return true;
}
