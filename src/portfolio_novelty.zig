//! Novelty and diversity scorer steering the guided hunters (fingerprint + bloom filters).
const std = @import("std");
const assert = std.debug.assert;
const eval = @import("eval.zig");
const simulate = @import("simulate.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;

const seen_fp_slots: usize = 16_384;
const depth_bloom_words: usize = 4096;
const bigram_bloom_words: usize = 64;

comptime {
    assert(std.math.isPowerOfTwo(seen_fp_slots));
    assert(std.math.isPowerOfTwo(depth_bloom_words));
    assert(std.math.isPowerOfTwo(bigram_bloom_words));
}

pub const NoveltyScorer = struct {
    seen_fps: [seen_fp_slots]u64 = @splat(0),
    depth_bloom: [depth_bloom_words]u64 = @splat(0),
    bigram_bloom: [bigram_bloom_words]u64 = @splat(0),
    action_visits: []u32,
    int_min: [64]i64 = @splat(std.math.maxInt(i64)),
    int_max: [64]i64 = @splat(std.math.minInt(i64)),
    int_seen: [64]bool = @splat(false),
    weight_novelty: u32 = 220,
    weight_extremum: u32 = 320,
    weight_action: u32 = 450,

    pub fn init(gpa: Allocator, nact: usize, profile: u32) error{OutOfMemory}!*NoveltyScorer {
        assert(nact >= 1);
        const s = try gpa.create(NoveltyScorer);
        errdefer gpa.destroy(s);
        const visits = try gpa.alloc(u32, nact);
        @memset(visits, 0);
        s.* = .{ .action_visits = visits };
        s.apply_profile(profile);
        assert(s.action_visits.len == nact);
        return s;
    }

    pub fn deinit(self: *NoveltyScorer, gpa: Allocator) void {
        assert(self.action_visits.len >= 1);
        assert(self.weight_novelty > 0);
        gpa.free(self.action_visits);
        gpa.destroy(self);
    }

    pub fn apply_profile(self: *NoveltyScorer, profile: u32) void {
        assert(self.action_visits.len >= 1);
        switch (profile % 3) {
            0 => {
                self.weight_novelty = 240;
                self.weight_extremum = 340;
                self.weight_action = 460;
            },
            1 => {
                self.weight_novelty = 160;
                self.weight_extremum = 520;
                self.weight_action = 320;
            },
            else => {
                self.weight_novelty = 320;
                self.weight_extremum = 200;
                self.weight_action = 640;
            },
        }
        assert(self.weight_extremum > 0);
    }

    pub fn row_hash(env: *ModelEnv, row: []const ValueId) u64 {
        assert(row.len == env.var_count());
        assert(row.len > 0);
        var h: u64 = 0x9E37_79B9_7F4A_7C15;
        for (row, 0..) |v, i| {
            const fp = env.pool.value_fp(v) catch value.Fp128{ .lo = v, .hi = i + 1 };
            h = mix64(h ^ fp.fold64() ^ (@as(u64, i) *% 0xBF58_476D_1CE4_E5B9));
        }
        return if (h == 0) 1 else h;
    }

    fn probe_seen(self: *const NoveltyScorer, fp: u64) bool {
        assert(fp != 0);
        const mask = seen_fp_slots - 1;
        var slot: usize = @intCast(fp & mask);
        var probe: usize = 0;
        while (probe < 8) : (probe += 1) {
            const cur = self.seen_fps[slot];
            if (cur == fp) return true;
            if (cur == 0) return false;
            slot = (slot + 1) & mask;
        }
        assert(probe == 8);
        return false;
    }

    pub fn insert_seen(self: *NoveltyScorer, fp: u64) void {
        assert(fp != 0);
        const mask = seen_fp_slots - 1;
        var slot: usize = @intCast(fp & mask);
        var probe: usize = 0;
        while (probe < 8) : (probe += 1) {
            const cur = self.seen_fps[slot];
            if (cur == 0 or cur == fp) {
                self.seen_fps[slot] = fp;
                return;
            }
            slot = (slot + 1) & mask;
        }
        self.seen_fps[@intCast(fp & mask)] = fp;
        assert(self.seen_fps[@intCast(fp & mask)] == fp);
    }

    pub fn score(
        self: *const NoveltyScorer,
        env: *ModelEnv,
        row: []const ValueId,
        depth: u32,
        prev_act: i32,
        act: u32,
        rng: *simulate.Rng,
    ) u32 {
        assert(row.len == env.var_count());
        assert(act < self.action_visits.len);
        const res = self.hash_and_score(env, row, depth, prev_act, act, rng);
        return res.score;
    }

    pub fn hash_and_score(
        self: *const NoveltyScorer,
        env: *ModelEnv,
        row: []const ValueId,
        depth: u32,
        prev_act: i32,
        act: u32,
        rng: *simulate.Rng,
    ) struct { fp: u64, score: u32 } {
        assert(row.len == env.var_count());
        assert(act < self.action_visits.len);
        var h: u64 = 0x9E37_79B9_7F4A_7C15;
        var pts: u32 = @intCast(rng.below(96));
        const dbucket: u64 = @min(depth / 2, 63);
        const limit = @min(row.len, 64);
        for (row, 0..) |v, vi| {
            const vfp = env.pool.value_fp(v) catch value.Fp128{ .lo = v, .hi = vi + 1 };
            const folded = vfp.fold64();
            h = mix64(h ^ folded ^ (@as(u64, vi) *% 0xBF58_476D_1CE4_E5B9));
            if (vi >= limit) continue;
            const fh = mix64(folded ^ (dbucket << 32) ^ (@as(u64, vi) << 48));
            if (!bloom_has(&self.depth_bloom, fh)) pts += self.weight_novelty;
            if (env.pool.tag(v) == .int_v) {
                const iv = env.pool.int_of(v);
                if (!self.int_seen[vi] or iv < self.int_min[vi] or iv > self.int_max[vi]) {
                    pts += self.weight_extremum;
                }
            }
        }
        const fp = if (h == 0) 1 else h;
        if (!self.probe_seen(fp)) pts += 1000;
        pts += self.weight_action / (1 + self.action_visits[act]);
        if (prev_act >= 0) {
            const bh = mix64((@as(u64, @intCast(prev_act)) << 32) | act);
            if (!bloom_has(&self.bigram_bloom, bh)) pts += 180;
        }
        return .{ .fp = fp, .score = pts };
    }

    pub fn record(
        self: *NoveltyScorer,
        env: *ModelEnv,
        row: []const ValueId,
        depth: u32,
        prev_act: i32,
        act: u32,
    ) void {
        assert(row.len == env.var_count());
        assert(act < self.action_visits.len);
        const fp = row_hash(env, row);
        self.record_with_fp(env, row, fp, depth, prev_act, act);
    }

    pub fn record_with_fp(
        self: *NoveltyScorer,
        env: *ModelEnv,
        row: []const ValueId,
        fp: u64,
        depth: u32,
        prev_act: i32,
        act: u32,
    ) void {
        assert(row.len == env.var_count());
        assert(act < self.action_visits.len);
        assert(fp != 0);
        self.insert_seen(fp);
        self.action_visits[act] +|= 1;
        if (prev_act >= 0) {
            const bh = mix64((@as(u64, @intCast(prev_act)) << 32) | act);
            bloom_set(&self.bigram_bloom, bh);
        }
        const dbucket: u64 = @min(depth / 2, 63);
        const limit = @min(row.len, 64);
        for (0..limit) |vi| {
            const vfp = env.pool.value_fp(row[vi]) catch value.Fp128{ .lo = row[vi], .hi = 1 };
            const fh = mix64(vfp.fold64() ^ (dbucket << 32) ^ (@as(u64, vi) << 48));
            bloom_set(&self.depth_bloom, fh);
            if (env.pool.tag(row[vi]) == .int_v) {
                const iv = env.pool.int_of(row[vi]);
                if (!self.int_seen[vi]) {
                    self.int_seen[vi] = true;
                    self.int_min[vi] = iv;
                    self.int_max[vi] = iv;
                } else {
                    self.int_min[vi] = @min(self.int_min[vi], iv);
                    self.int_max[vi] = @max(self.int_max[vi], iv);
                }
            }
        }
    }
};

fn mix64(x: u64) u64 {
    var z = x +% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    const out = z ^ (z >> 31);
    assert(out != 0 or x != 0 or z == 0);
    return out;
}

fn bloom_has(words: []const u64, h: u64) bool {
    assert(std.math.isPowerOfTwo(words.len));
    const total_bits: u64 = @as(u64, words.len) * 64;
    const bit_idx: usize = @intCast(h & (total_bits - 1));
    const w = bit_idx >> 6;
    const sh: u6 = @intCast(bit_idx & 63);
    assert(w < words.len);
    return ((words[w] >> sh) & 1) != 0;
}

fn bloom_set(words: []u64, h: u64) void {
    assert(std.math.isPowerOfTwo(words.len));
    const total_bits: u64 = @as(u64, words.len) * 64;
    const bit_idx: usize = @intCast(h & (total_bits - 1));
    const w = bit_idx >> 6;
    const sh: u6 = @intCast(bit_idx & 63);
    words[w] |= @as(u64, 1) << sh;
    assert(bloom_has(words, h));
}
