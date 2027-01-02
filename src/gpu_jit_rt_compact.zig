//! Compact visited-table hot kernels (insert, prefetch, rehash) for `gpu_jit_rt`.
//!
//! Modes:
//! - `dense_bitmap`: exact 1-bit-per-state bitmap (`atomicRmw .Or .acq_rel`).
//! - `exact_u32`: exact 4B/slot open addressing (`bit31 = occupied`, `total_bits <= 31`).
//! - `quotient_u32`: exact 4B/slot bijective triangular-probed table (`5b disp + 27b quot`) +
//!   lock-free 32 KiB exact `u64` overflow stash.
//! - `fp128`: 4-way 64B cache-line 127-bit FP table (`0=empty, 1=claiming, bit1=1 published`).
//! - `fp_quot64`: 8B/slot triangular-probed 82-bit FP table (`5b disp + 59b quot`) +
//!   lock-free 32 KiB exact `u128` overflow stash.
//!
//! Every atomic CAS/RMW uses `.acq_rel` (never `.monotonic`). Zero recursion, zero allocation.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const compact = @import("aot_compact.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const is_wasm_or_freestanding = rt_types.is_wasm_or_freestanding;
const TabMode = compact.TabMode;
const topk = rt_types.topk;
const busyk = rt_types.busyk;
const emptyk = rt_types.emptyk;

const wy_s0: u64 = 0xa076_1d64_78bd_642f;
const wy_s1: u64 = 0xe703_7ed1_a0b4_28db;

pub inline fn wymix(a: u64, b: u64) u64 {
    comptime assert((wy_s0 & 1) == 1);
    comptime assert((wy_s1 & 1) == 1);
    const p: u128 = @as(u128, a) * @as(u128, b);
    return @as(u64, @truncate(p)) ^ @as(u64, @truncate(p >> 64));
}

pub inline fn hash_lanes(comptime L: usize, k: *const [L]u64) u64 {
    comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
    comptime assert((wy_s0 & 1) == 1);
    if (comptime is_wasm_or_freestanding) {
        var h: u64 = ir.mix64(k[0] ^ 0x9e3779b97f4a7c15);
        inline for (1..L) |i| h = ir.mix64(h ^ k[i]);
        return h;
    }
    return switch (L) {
        1 => wymix(k[0] ^ wy_s0, wy_s1),
        2 => wymix(k[0] ^ wy_s0, wy_s1) ^ wymix(k[1] ^ wy_s1, wy_s0),
        4 => blk: {
            const a = wymix(k[0] ^ wy_s0, k[1] ^ wy_s1);
            const b = wymix(k[2] ^ ~wy_s0, k[3] ^ ~wy_s1);
            break :blk wymix(a ^ b, wy_s0);
        },
        8 => blk: {
            const a = wymix(k[0] ^ wy_s0, k[1] ^ wy_s1);
            const b = wymix(k[2] ^ ~wy_s0, k[3] ^ ~wy_s1);
            const c = wymix(k[4] ^ (wy_s0 +% 2), k[5] ^ (wy_s1 +% 2));
            const d = wymix(k[6] ^ ~(wy_s0 +% 2), k[7] ^ ~(wy_s1 +% 2));
            break :blk wymix((a ^ b) ^ (c ^ d), wy_s0);
        },
        else => comptime unreachable,
    };
}

/// 128-bit Davies-Meyer wyhash fingerprint using only `wy_s0`/`wy_s1` (same mul count as 64b;
/// `lo >= 2` via conditional clamp so `0=empty`/`1=claiming` never collide without losing a bit).
pub inline fn hash_fp128_lanes(comptime L: usize, k: *const [L]u64) [2]u64 {
    comptime assert(L == 2 or L == 4 or L == 8);
    comptime assert((wy_s0 & 1) == 1);
    const s2 = ~wy_s0;
    const s3 = ~wy_s1;
    const raw: [2]u64 = switch (L) {
        2 => blk: {
            const p0: u128 = @as(u128, k[0] ^ wy_s0) * @as(u128, wy_s1);
            const p1: u128 = @as(u128, k[1] ^ wy_s1) * @as(u128, wy_s0);
            const p0l: u64 = @truncate(p0);
            const p0h: u64 = @truncate(p0 >> 64);
            const p1l: u64 = @truncate(p1);
            const p1h: u64 = @truncate(p1 >> 64);
            break :blk .{ (p0l ^ p0h) ^ (p1l ^ p1h), (p0l +% p1h) ^ (p1l +% p0h) };
        },
        4 => blk: {
            const x0 = k[0] ^ wy_s0;
            const x1 = k[1] ^ wy_s1;
            const x2 = k[2] ^ s2;
            const x3 = k[3] ^ s3;
            const p0: u128 = @as(u128, x0) * @as(u128, x1);
            const p1: u128 = @as(u128, x2) * @as(u128, x3);
            const a = @as(u64, @truncate(p0)) ^ @as(u64, @truncate(p0 >> 64)) ^ x0 ^ x2;
            const b = @as(u64, @truncate(p1)) ^ @as(u64, @truncate(p1 >> 64)) ^ x1 ^ x3;
            const p2: u128 = @as(u128, a ^ wy_s1) * @as(u128, b ^ s2);
            break :blk .{ @as(u64, @truncate(p2)) ^ b, @as(u64, @truncate(p2 >> 64)) ^ a };
        },
        8 => blk: {
            const a = wymix(k[0] ^ wy_s0, k[1] ^ wy_s1) ^ k[0] ^ k[4];
            const b = wymix(k[2] ^ s2, k[3] ^ s3) ^ k[1] ^ k[5];
            const c = wymix(k[4] ^ (wy_s0 +% 2), k[5] ^ (wy_s1 +% 2)) ^ k[2] ^ k[6];
            const d = wymix(k[6] ^ (s2 +% 2), k[7] ^ (s3 +% 2)) ^ k[3] ^ k[7];
            const p: u128 = @as(u128, (a ^ c) ^ wy_s0) * @as(u128, (b ^ d) ^ s3);
            break :blk .{
                @as(u64, @truncate(p)) ^ b ^ c,
                @as(u64, @truncate(p >> 64)) ^ a ^ d,
            };
        },
        else => comptime unreachable,
    };
    const lo = if (raw[0] < 2) @as(u64, 2) else raw[0];
    return .{ lo, raw[1] };
}

/// Fast precomputed-schedule `quotient_mix`: bit-for-bit identical to `gpu_ir.quotient_mix`.
pub inline fn quotient_mix_pre(x: u64, qmask: u64, qsh: [3]u8) u64 {
    comptime assert((gpu_ir.quot_mul1 & 1) == 1);
    comptime assert((gpu_ir.quot_mul2 & 1) == 1);
    var v = x ^ (x >> @as(u6, @truncate(qsh[0])));
    v = (v *% gpu_ir.quot_mul1) & qmask;
    v = v ^ (v >> @as(u6, @truncate(qsh[1])));
    v = (v *% gpu_ir.quot_mul2) & qmask;
    return v ^ (v >> @as(u6, @truncate(qsh[2])));
}

/// Packs the low 82 bits `(lo64, hi18)` of a 128-bit fingerprint into `u128`.
pub const fp_d_bits: u6 = gpu_ir.quot_cpu_d_bits;
pub const fp_disp_mask: u64 = gpu_ir.quot_cpu_disp_mask;
pub const fp_max_disp: u64 = gpu_ir.quot_cpu_max_disp;
pub const fp_hi_mask: u64 = (@as(u64, 1) << 18) - 1;

pub inline fn y82_from_fp128(fp_lo: u64, fp_hi: u64) u128 {
    comptime assert((wy_s0 & 1) == 1);
    comptime assert(compact.fp_quot64_min_pow2 == 23);
    const hi18: u64 = fp_hi & fp_hi_mask;
    return (@as(u128, hi18) << 64) | @as(u128, fp_lo);
}

// ========================================================================= Mode 1: dense_bitmap

/// Caller guarantees `(key & ~valid_key_mask) == 0`.
pub inline fn insert_dense_bitmap(
    comptime atomic: bool,
    tab: [*]u64,
    key: u64,
) c_int {
    comptime assert(compact.dense_grow_max_bits <= 28);
    comptime assert(@sizeOf(u64) == 8);
    const w_idx: usize = @intCast(key >> 6);
    const bit: u64 = @as(u64, 1) << @as(u6, @truncate(key));
    if (!atomic) {
        const w = tab[w_idx];
        if ((w & bit) != 0) return 0;
        tab[w_idx] = w | bit;
        return 1;
    }
    if (comptime is_wasm_or_freestanding) unreachable;
    if ((@atomicLoad(u64, &tab[w_idx], .monotonic) & bit) != 0) return 0;
    const old = @atomicRmw(u64, &tab[w_idx], .Or, bit, .acq_rel);
    return if ((old & bit) == 0) 1 else 0;
}

const SlotClaim = enum(u8) { hit, inserted, collide };

inline fn claim_slot(
    T: type,
    comptime atomic: bool,
    slot_ptr: *T,
    want: T,
) SlotClaim {
    comptime assert(T == u32 or T == u64);
    comptime assert(@sizeOf(T) >= 4);
    if (comptime is_wasm_or_freestanding) if (atomic) unreachable;
    var cur = if (atomic) @atomicLoad(T, slot_ptr, .acquire) else slot_ptr.*;
    if (cur == want) return .hit;
    if (cur == 0) {
        if (!atomic) {
            slot_ptr.* = want;
            return .inserted;
        }
        if (comptime is_wasm_or_freestanding) unreachable;
        cur = @cmpxchgStrong(T, slot_ptr, 0, want, .acq_rel, .acquire) orelse return .inserted;
        if (cur == want) return .hit;
    }
    return .collide;
}

// ========================================================================= Mode 2: exact_u32

/// Caller guarantees `mask` is `2^k - 1` and `(key >> 31) == 0`.
pub inline fn insert_exact_u32(
    comptime atomic: bool,
    tab: [*]u64,
    mask: usize,
    key: u64,
    h: u64,
) c_int {
    comptime assert(@sizeOf(u32) == 4);
    comptime assert(@backingInt(TabMode.exact_u32) == 2);
    const tab32: [*]u32 = @ptrCast(tab);
    const tag: u32 = @as(u32, @truncate(key)) | 0x8000_0000;
    var slot: usize = @as(usize, @truncate(h)) & mask;
    var p: usize = 0;
    while (true) {
        switch (claim_slot(u32, atomic, &tab32[slot], tag)) {
            .hit => return 0,
            .inserted => return 1,
            .collide => {},
        }
        if (p == mask) return -1;
        p +%= 1;
        slot = (slot +% 1) & mask;
    }
}

// ========================================================================= Mode 3: quotient_u32

noinline fn ovf_insert_u64(comptime atomic: bool, sh: *const aot.Shared, key: u64) c_int {
    const ovf = sh.ovf_tab orelse return -1;
    const mask: usize = @intCast(sh.ovf_mask);
    assert(mask > 0);
    assert((key & topk) == 0);
    const tag = key | topk;
    var slot: usize = @as(usize, @truncate(wymix(key ^ wy_s0, wy_s1))) & mask;
    var p: usize = 0;
    while (true) {
        if (comptime is_wasm_or_freestanding) if (atomic) unreachable;
        var cur = if (atomic) @atomicLoad(u64, &ovf[slot], .acquire) else ovf[slot];
        if (cur == tag) return 0;
        if (cur == 0) {
            if (!atomic) {
                ovf[slot] = tag;
                if (sh.ovf_used) |u| u.* += 1;
                return 1;
            }
            if (comptime is_wasm_or_freestanding) unreachable;
            cur = @cmpxchgStrong(u64, &ovf[slot], 0, tag, .acq_rel, .acquire) orelse {
                if (sh.ovf_used) |u| _ = @atomicRmw(u64, u, .Add, 1, .acq_rel);
                return 1;
            };
            if (cur == tag) return 0;
        }
        if (p == mask) return -1;
        p +%= 1;
        slot = (slot +% 1) & mask;
    }
}

/// Inserts a 1-lane key into a 4B/slot triangular-probed quotient table (`y = quotient_mix(B, k)`).
/// Caller (`TabView.init` + `valid_key_mask`) validates `pow2`, `total_bits`, and `key`.
pub inline fn insert_quotient_u32(
    comptime atomic: bool,
    sh: *const aot.Shared,
    tab: [*]u64,
    mask: usize,
    pow2: u6,
    key: u64,
    y: u64,
) c_int {
    comptime assert(gpu_ir.quot_cpu_d_bits == 5);
    comptime assert(gpu_ir.quot_cpu_max_disp == 30);
    const tab32: [*]u32 = @ptrCast(tab);
    var slot: usize = @as(usize, @truncate(y)) & mask;
    const q: u32 = @truncate(y >> pow2);
    var want: u32 = (q << gpu_ir.quot_cpu_d_bits) | 1;
    var step: usize = 1;
    while (step <= gpu_ir.quot_cpu_max_disp + 1) : (step += 1) {
        switch (claim_slot(u32, atomic, &tab32[slot], want)) {
            .hit => return 0,
            .inserted => return 1,
            .collide => {},
        }
        want +%= 1;
        slot = (slot +% step) & mask;
    }
    return ovf_insert_u64(atomic, sh, key);
}

// ========================================================================= Mode 4: fp128 (4-way)

inline fn fp128_way_mask(l0: u64, l1: u64, l2: u64, l3: u64, val: u64) u32 {
    comptime assert(emptyk == 0);
    comptime assert(busyk == 1);
    return @as(u32, @intFromBool(l0 == val)) |
        (@as(u32, @intFromBool(l1 == val)) << 1) |
        (@as(u32, @intFromBool(l2 == val)) << 2) |
        (@as(u32, @intFromBool(l3 == val)) << 3);
}

noinline fn insert_fp128_bucket_atomic_slow(base: [*]u64, fp_lo: u64, fp_hi: u64) ?c_int {
    comptime assert(emptyk == 0);
    comptime assert(busyk == 1);
    if (comptime is_wasm_or_freestanding) unreachable;
    inline for (0..4) |way| {
        const e = base + way * 2;
        var lo = @atomicLoad(u64, &e[0], .acquire);
        if (lo == emptyk) {
            if (@cmpxchgStrong(u64, &e[0], emptyk, busyk, .acq_rel, .acquire)) |prev| {
                lo = prev;
            } else {
                @atomicStore(u64, &e[1], fp_hi, .monotonic);
                @atomicStore(u64, &e[0], fp_lo, .release);
                return 1;
            }
        }
        while (lo == busyk) {
            std.atomic.spinLoopHint();
            lo = @atomicLoad(u64, &e[0], .acquire);
        }
        if (lo == fp_lo and @atomicLoad(u64, &e[1], .monotonic) == fp_hi) return 0;
    }
    return null;
}

pub inline fn insert_fp128(
    comptime atomic: bool,
    tab: [*]u64,
    slot_mask: usize,
    fp_lo: u64,
    fp_hi: u64,
) c_int {
    comptime assert(emptyk == 0);
    comptime assert(busyk == 1);
    const bmask: usize = slot_mask >> 2;
    var b: usize = @as(usize, @truncate(fp_lo >> 2)) & bmask;
    var p: usize = 0;
    while (true) {
        const base = tab + (b *% 8);
        if (comptime is_wasm_or_freestanding) if (atomic) unreachable;
        const l0 = if (atomic) @atomicLoad(u64, &base[0], .acquire) else base[0];
        const l1 = if (atomic) @atomicLoad(u64, &base[2], .acquire) else base[2];
        const l2 = if (atomic) @atomicLoad(u64, &base[4], .acquire) else base[4];
        const l3 = if (atomic) @atomicLoad(u64, &base[6], .acquire) else base[6];
        var hm = fp128_way_mask(l0, l1, l2, l3, fp_lo);
        while (hm != 0) {
            const way: usize = @ctz(hm);
            const hi = if (atomic)
                @atomicLoad(u64, &base[way * 2 + 1], .monotonic)
            else
                base[way * 2 + 1];
            if (hi == fp_hi) return 0;
            hm &= hm - 1;
        }
        const em = fp128_way_mask(l0, l1, l2, l3, emptyk);
        if (!atomic) {
            if (em != 0) {
                const way: usize = @ctz(em);
                base[way * 2 + 1] = fp_hi;
                base[way * 2] = fp_lo;
                return 1;
            }
        } else {
            if (comptime is_wasm_or_freestanding) unreachable;
            const bm = fp128_way_mask(l0, l1, l2, l3, busyk);
            if (bm == 0 and em != 0) {
                const way: usize = @ctz(em);
                const e = base + way * 2;
                if (@cmpxchgStrong(u64, &e[0], emptyk, busyk, .acq_rel, .acquire) == null) {
                    @atomicStore(u64, &e[1], fp_hi, .monotonic);
                    @atomicStore(u64, &e[0], fp_lo, .release);
                    return 1;
                }
                if (insert_fp128_bucket_atomic_slow(base, fp_lo, fp_hi)) |r| return r;
            } else if (bm != 0) {
                if (insert_fp128_bucket_atomic_slow(base, fp_lo, fp_hi)) |r| return r;
            }
        }
        if (p == bmask) return -1;
        p +%= 1;
        b = (b +% 1) & bmask;
    }
}

// ========================================================================= Mode 5: fp_quot64

noinline fn ovf_insert_u128(
    comptime atomic: bool,
    sh: *const aot.Shared,
    lo64: u64,
    hi18: u64,
) c_int {
    const ovf = sh.ovf_tab orelse return -1;
    const mask: usize = @intCast(sh.ovf_mask);
    assert(mask > 0);
    assert(hi18 < (@as(u64, 1) << 18));
    const y_lo: u64 = lo64;
    const y_hi: u64 = hi18;
    const tag: u64 = y_hi | topk;
    var slot: usize = @as(usize, @truncate(wymix(y_lo ^ wy_s0, y_hi ^ wy_s1))) & mask;
    var p: usize = 0;
    while (true) {
        if (comptime is_wasm_or_freestanding) if (atomic) unreachable;
        const e = ovf + (slot *% 2);
        var ctl = if (atomic) @atomicLoad(u64, &e[1], .acquire) else e[1];
        if (ctl == emptyk) {
            if (!atomic) {
                e[0] = y_lo;
                e[1] = tag;
                if (sh.ovf_used) |u| u.* += 1;
                return 1;
            }
            if (comptime is_wasm_or_freestanding) unreachable;
            if (@cmpxchgStrong(u64, &e[1], emptyk, busyk, .acq_rel, .acquire)) |prev| {
                ctl = prev;
            } else {
                @atomicStore(u64, &e[0], y_lo, .monotonic);
                @atomicStore(u64, &e[1], tag, .release);
                if (sh.ovf_used) |u| _ = @atomicRmw(u64, u, .Add, 1, .acq_rel);
                return 1;
            }
        }
        if (atomic) {
            if (comptime is_wasm_or_freestanding) unreachable;
            while (ctl == busyk) {
                std.atomic.spinLoopHint();
                ctl = @atomicLoad(u64, &e[1], .acquire);
            }
        }
        if (ctl == tag) {
            const lo = if (atomic) @atomicLoad(u64, &e[0], .monotonic) else e[0];
            if (lo == y_lo) return 0;
        }
        if (p == mask) return -1;
        p +%= 1;
        slot = (slot +% 1) & mask;
    }
}

/// Inserts an 82-bit fingerprint `(fp_lo, fp_hi & 0x3ffff)` with 5-bit triangular displacement.
pub inline fn insert_fp_quot64_parts(
    comptime atomic: bool,
    sh: *const aot.Shared,
    tab: [*]u64,
    mask: usize,
    pow2: u6,
    rsh64: u6,
    fp_lo: u64,
    fp_hi: u64,
) c_int {
    comptime assert(fp_d_bits == 5);
    comptime assert(fp_max_disp == 30);
    var slot: usize = @as(usize, @truncate(fp_lo)) & mask;
    const hi18: u64 = fp_hi & fp_hi_mask;
    const q: u64 = (fp_lo >> pow2) | (hi18 << rsh64);
    var want: u64 = (q << fp_d_bits) | 1;
    var step: usize = 1;
    while (step <= fp_max_disp + 1) : (step += 1) {
        switch (claim_slot(u64, atomic, &tab[slot], want)) {
            .hit => return 0,
            .inserted => return 1,
            .collide => {},
        }
        want +%= 1;
        slot = (slot +% step) & mask;
    }
    return ovf_insert_u128(atomic, sh, fp_lo, hi18);
}

pub inline fn insert_fp_quot64(
    comptime atomic: bool,
    sh: *const aot.Shared,
    tab: [*]u64,
    mask: usize,
    pow2: u7,
    y: u128,
) c_int {
    assert(pow2 >= compact.fp_quot64_min_pow2);
    assert((y >> 82) == 0);
    const p2: u6 = @intCast(pow2);
    const rsh64: u6 = @intCast(64 - pow2);
    const lo64: u64 = @truncate(y);
    const hi18: u64 = @intCast(y >> 64);
    return insert_fp_quot64_parts(atomic, sh, tab, mask, p2, rsh64, lo64, hi18);
}

// ========================================================================= Rehash Helpers

pub fn insert_1lane_any(sh: *aot.Shared, key: u64, single: bool) c_int {
    const mode = compact.decode_mode(sh.tab_mode);
    const mask: usize = @intCast(sh.tab_mask);
    assert((key & topk) == 0);
    if ((key & ~sh.valid_key_mask) != 0) return -1;
    switch (mode) {
        .dense_bitmap => return if (single)
            insert_dense_bitmap(false, sh.tab, key)
        else
            insert_dense_bitmap(true, sh.tab, key),
        .exact_u32 => {
            if ((key >> 31) != 0) return -1;
            const k: [1]u64 = .{key};
            const h = hash_lanes(1, &k);
            return if (single)
                insert_exact_u32(false, sh.tab, mask, key, h)
            else
                insert_exact_u32(true, sh.tab, mask, key, h);
        },
        .quotient_u32 => {
            const y = quotient_mix_pre(key, sh.valid_key_mask, sh.quot_sh);
            const p2: u6 = @intCast(sh.tab_pow2);
            return if (single)
                insert_quotient_u32(false, sh, sh.tab, mask, p2, key, y)
            else
                insert_quotient_u32(true, sh, sh.tab, mask, p2, key, y);
        },
        .u64_lanes => {
            const k: [1]u64 = .{key};
            const h = hash_lanes(1, &k);
            return @import("gpu_jit_rt_tab.zig").tab_insert_u64_lanes(1, sh, &k, h, single);
        },
        .fp128, .fp_quot64 => unreachable,
    }
}

pub fn rehash_compact(
    comptime L: usize,
    sh: *aot.Shared,
    old: [*]const u64,
    lo: u64,
    hi: u64,
) c_int {
    const old_mode = compact.decode_mode(sh.old_tab_mode);
    const new_mode = compact.decode_mode(sh.tab_mode);
    const single = sh.single_worker != 0;
    assert(lo <= hi);
    assert(old_mode != .dense_bitmap);
    return switch (old_mode) {
        .dense_bitmap => unreachable,
        .exact_u32 => rehash_from_exact_u32(sh, old, lo, hi, single),
        .quotient_u32 => rehash_from_quotient_u32(sh, old, lo, hi, single),
        .fp128 => rehash_from_fp128(sh, new_mode, old, lo, hi, single),
        .fp_quot64 => rehash_from_fp_quot64(sh, old, lo, hi, single),
        .u64_lanes => rehash_from_u64(L, sh, old, lo, hi, single),
    };
}

fn rehash_from_exact_u32(
    sh: *aot.Shared,
    old: [*]const u64,
    lo: u64,
    hi: u64,
    single: bool,
) c_int {
    assert(lo <= hi);
    const old32: [*]const u32 = @ptrCast(old);
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const v = old32[i];
        if (v == 0) continue;
        const k: u64 = v & 0x7fff_ffff;
        if (insert_1lane_any(sh, k, single) != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}

fn rehash_from_quotient_u32(
    sh: *aot.Shared,
    old: [*]const u64,
    lo: u64,
    hi: u64,
    single: bool,
) c_int {
    assert(lo <= hi);
    const old_pow2: u6 = @intCast(sh.old_tab_pow2);
    const old_mask: u64 = (@as(u64, 1) << old_pow2) - 1;
    const old32: [*]const u32 = @ptrCast(old);
    const bits = sh.total_bits;
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const v = old32[i];
        if (v == 0) continue;
        const d: u64 = (v & gpu_ir.quot_cpu_disp_mask) - 1;
        const q: u64 = v >> gpu_ir.quot_cpu_d_bits;
        const h: u64 = (@as(u64, i) -% ((d * (d + 1)) >> 1)) & old_mask;
        const y: u64 = (q << old_pow2) | h;
        const k = gpu_ir.quotient_unmix(bits, y);
        if (insert_1lane_any(sh, k, single) != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}

fn rehash_from_u64(
    comptime L: usize,
    sh: *aot.Shared,
    old: [*]const u64,
    lo: u64,
    hi: u64,
    single: bool,
) c_int {
    assert(lo <= hi);
    assert(L == 1);
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const v = old[i];
        if (v == emptyk) continue;
        const k = v & ~topk;
        if (insert_1lane_any(sh, k, single) != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}

fn rehash_from_fp128(
    sh: *aot.Shared,
    new_mode: TabMode,
    old: [*]const u64,
    lo: u64,
    hi: u64,
    single: bool,
) c_int {
    assert(lo <= hi);
    assert(new_mode == .fp128 or new_mode == .fp_quot64);
    const mask: usize = @intCast(sh.tab_mask);
    const new_pow2: u7 = @intCast(sh.tab_pow2);
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const e = old + i * 2;
        const fp_lo = e[0];
        if (fp_lo == emptyk) continue;
        const fp_hi = e[1];
        const r = if (new_mode == .fp128)
            (if (single)
                insert_fp128(false, sh.tab, mask, fp_lo, fp_hi)
            else
                insert_fp128(true, sh.tab, mask, fp_lo, fp_hi))
        else blk: {
            const y = y82_from_fp128(fp_lo, fp_hi);
            break :blk if (single)
                insert_fp_quot64(false, sh, sh.tab, mask, new_pow2, y)
            else
                insert_fp_quot64(true, sh, sh.tab, mask, new_pow2, y);
        };
        if (r != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}

fn rehash_from_fp_quot64(
    sh: *aot.Shared,
    old: [*]const u64,
    lo: u64,
    hi: u64,
    single: bool,
) c_int {
    assert(lo <= hi);
    assert(compact.decode_mode(sh.tab_mode) == .fp_quot64);
    const old_pow2: u7 = @intCast(sh.old_tab_pow2);
    const old_mask: u64 = (@as(u64, 1) << @intCast(old_pow2)) - 1;
    const new_mask: usize = @intCast(sh.tab_mask);
    const new_pow2: u7 = @intCast(sh.tab_pow2);
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const v = old[i];
        if (v == 0) continue;
        const d: u64 = (v & fp_disp_mask) - 1;
        const q: u64 = v >> fp_d_bits;
        const h: u64 = (@as(u64, i) -% ((d * (d + 1)) >> 1)) & old_mask;
        const y: u128 = (@as(u128, q) << old_pow2) | h;
        const r = if (single)
            insert_fp_quot64(false, sh, sh.tab, new_mask, new_pow2, y)
        else
            insert_fp_quot64(true, sh, sh.tab, new_mask, new_pow2, y);
        if (r != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}

/// Rehashes overflow stash entries after parallel chunk rehash completes (serial, in `grow`).
pub fn rehash_overflow(sh: *aot.Shared, old_mode: TabMode, old_ovf: []const u64) c_int {
    assert(old_ovf.len == compact.ovf_tab_words);
    assert(old_mode == .quotient_u32 or old_mode == .fp_quot64);
    if (old_mode == .quotient_u32) {
        for (old_ovf) |v| {
            if (v == emptyk) continue;
            if (insert_1lane_any(sh, v & ~topk, true) != 1) return aot.status_bail;
        }
        return 0;
    }
    const new_mode = compact.decode_mode(sh.tab_mode);
    assert(new_mode == .fp_quot64);
    const new_mask: usize = @intCast(sh.tab_mask);
    const new_pow2: u7 = @intCast(sh.tab_pow2);
    var i: usize = 0;
    while (i < old_ovf.len) : (i += 2) {
        const ctl = old_ovf[i + 1];
        if (ctl == emptyk) continue;
        const y: u128 = (@as(u128, ctl & ~topk) << 64) | old_ovf[i];
        if (insert_fp_quot64(false, sh, sh.tab, new_mask, new_pow2, y) != 1) {
            return aot.status_bail;
        }
    }
    return 0;
}
