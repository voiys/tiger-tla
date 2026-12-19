//! Packed-word (de)serialization and host-side visited-set helpers for the Metal driver.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;

pub fn word_bytes(kind: WordKind) usize {
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const b: usize = gpu_ir.kind_bits(kind) / 8;
    assert(b == 4 or b == 8 or b == 16 or b == 32 or b == 64);
    return b;
}

pub fn store_word_at(kind: WordKind, dst: [*]u8, index: usize, w: WordVal) void {
    const stride = word_bytes(kind);
    assert(stride >= 4);
    assert(stride <= 64);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const ptr = dst + index * stride;
    switch (kind) {
        .w32 => {
            const v: u32 = @truncate(w[0]);
            @memcpy(ptr[0..4], std.mem.asBytes(&v));
        },
        .w64 => @memcpy(ptr[0..8], std.mem.asBytes(&w[0])),
        .w128 => @memcpy(ptr[0..16], std.mem.sliceAsBytes(w[0..2])),
        .w256 => @memcpy(ptr[0..32], std.mem.sliceAsBytes(w[0..4])),
        .w512 => @memcpy(ptr[0..64], std.mem.sliceAsBytes(w[0..8])),
    }
}

pub fn load_word_at(kind: WordKind, src: [*]const u8, index: usize) WordVal {
    const stride = word_bytes(kind);
    assert(stride >= 4);
    assert(stride <= 64);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const ptr = src + index * stride;
    var w = gpu_ir.word_zero;
    switch (kind) {
        .w32 => {
            var v: u32 = 0;
            @memcpy(std.mem.asBytes(&v), ptr[0..4]);
            w[0] = v;
        },
        .w64 => @memcpy(std.mem.asBytes(&w[0]), ptr[0..8]),
        .w128 => @memcpy(std.mem.sliceAsBytes(w[0..2]), ptr[0..16]),
        .w256 => @memcpy(std.mem.sliceAsBytes(w[0..4]), ptr[0..32]),
        .w512 => @memcpy(std.mem.sliceAsBytes(w[0..8]), ptr[0..64]),
    }
    return w;
}

/// Returns `true` if freshly inserted, `false` if already present, `null` if probe limit hit.
pub fn insert_visited_slot(
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    p_ptr: [*]u8,
    s_ptr: [*]u8,
    mask: usize,
    st: WordVal,
) ?bool {
    assert(mask > 0);
    assert((mask & (mask + 1)) == 0);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    const mix = gpu_ir.word_mix64(kind, st);
    var slot: usize = @as(usize, @truncate(mix ^ (mix >> 32))) & mask;
    for (0..4096) |_| {
        if (strategy == .exact_u32) {
            const arr: [*]u32 = @ptrCast(@alignCast(p_ptr));
            const k: u32 = @truncate(st[0]);
            if (arr[slot] == k) return false;
            if (arr[slot] == std.math.maxInt(u32)) {
                arr[slot] = k;
                return true;
            }
        } else {
            const tags: [*]u32 = @ptrCast(@alignCast(p_ptr));
            const h32: u32 = @truncate(mix ^ (mix >> 32));
            const fp = h32 & ~@as(u32, 3);
            const ready = (if (fp == 0) @as(u32, 4) else fp) | 2;
            if (tags[slot] == ready) {
                const existing = load_word_at(kind, s_ptr, slot);
                if (gpu_ir.word_eql(kind, existing, st)) return false;
            } else if (tags[slot] == 0) {
                store_word_at(kind, s_ptr, slot, st);
                tags[slot] = ready;
                return true;
            }
        }
        slot = (slot + 1) & mask;
    }
    return null;
}

pub fn rehash_visited_entries(
    kind: WordKind,
    strategy: gpu_ir.HashStrategy,
    old_p: [*]const u8,
    old_s: [*]const u8,
    old_cap: usize,
    new_p: [*]u8,
    new_s: [*]u8,
    new_cap: usize,
) void {
    assert(new_cap > old_cap);
    assert((new_cap & (new_cap - 1)) == 0);
    assert(old_cap > 0);
    assert((old_cap & (old_cap - 1)) == 0);
    const mask = new_cap - 1;
    if (strategy == .exact_u32) {
        const old_arr: [*]const u32 = @ptrCast(@alignCast(old_p));
        for (0..old_cap) |i| {
            const k = old_arr[i];
            if (k == std.math.maxInt(u32)) continue;
            var st = gpu_ir.word_zero;
            st[0] = k;
            const placed = insert_visited_slot(kind, strategy, new_p, new_s, mask, st);
            assert(placed == true);
        }
    } else {
        const old_tags: [*]const u32 = @ptrCast(@alignCast(old_p));
        for (0..old_cap) |i| {
            const tag = old_tags[i];
            if (tag == 0) continue;
            assert((tag & 3) == 2);
            const st = load_word_at(kind, old_s, i);
            const placed = insert_visited_slot(kind, strategy, new_p, new_s, mask, st);
            assert(placed == true);
        }
    }
}

/// Host-side dense bitmap claim, bit-identical to the emitted `atomic_fetch_or` kernel path.
/// Returns null for an out-of-range key (the kernel reports that as table-full).
pub fn dense_bitmap_claim(words: []u32, total_bits: u32, key: u32) ?bool {
    assert(total_bits >= 1);
    assert(total_bits <= gpu_ir.dense_visited_max_bits);
    assert(words.len == gpu_ir.dense_visited_words(total_bits));
    if ((key >> @intCast(total_bits)) != 0) return null;
    const idx: usize = key >> 5;
    assert(idx < words.len);
    const bit: u32 = @as(u32, 1) << @intCast(key & 31);
    const fresh = (words[idx] & bit) == 0;
    words[idx] |= bit;
    return fresh;
}
