//! Pattern analysis for the MSL/CUDA emitter: live-pattern dedup, bipartite
//! factoring, and SWAR lane-disjunction detection.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const WordKind = gpu_ir.WordKind;
const GpuProgram = gpu_ir.GpuProgram;
const GpuFastPred = gpu_ir.GpuFastPred;

const types = @import("gpu_msl_types.zig");

const MaskPat = types.MaskPat;
const SwarDisj = types.SwarDisj;
const max_pat_opt = types.max_pat_opt;

pub fn seq_write_flags(w: ir.SequenceWrite) u8 {
    assert(w.to <= std.math.maxInt(u32));
    assert(w.from.layout <= std.math.maxInt(u32));
    return @as(u8, @intFromBool(w.from.source == .next)) |
        (@as(u8, @intFromBool(w.patch)) << 1);
}

pub fn encode_const_field(f: ir.Field, c: u64) ?u64 {
    assert(f.width <= 64);
    const raw: u64 = if (f.int_base) |base| blk: {
        const s: i64 = @bitCast(c);
        if (s < std.math.minInt(i32) or s > std.math.maxInt(i32)) return null;
        const d = s - base;
        if (d < 0) return null;
        break :blk @intCast(d);
    } else c;
    if (raw > f.max_code or raw > ir.mask64(f.width)) return null;
    assert(raw <= ir.mask64(f.width));
    return raw;
}

pub fn dedup_live_patterns(
    prog: *const GpuProgram,
    r: ir.Range,
    out: *[max_pat_opt]MaskPat,
) ?usize {
    const kind = prog.word_kind;
    assert(r.start + r.len <= prog.pattern_masks.len);
    assert(prog.pattern_masks.len == prog.pattern_values.len);
    const outside = gpu_ir.word_not(kind, prog.state_mask);
    var n: usize = 0;
    for (0..r.len) |i| {
        const m = prog.pattern_masks[r.start + i];
        const v = prog.pattern_values[r.start + i];
        if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, m, v), v)) continue;
        const req_out = gpu_ir.word_and(kind, gpu_ir.word_and(kind, m, outside), v);
        if (!gpu_ir.word_eql(kind, req_out, gpu_ir.word_zero)) continue;
        var dup = false;
        for (out[0..n]) |ex| {
            if (gpu_ir.word_eql(kind, ex.m, m) and gpu_ir.word_eql(kind, ex.v, v)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (n >= max_pat_opt) return null;
        out[n] = .{ .m = m, .v = v };
        n += 1;
    }
    return n;
}

pub fn add_unique_pat(kind: WordKind, buf: *[max_pat_opt]MaskPat, len: *usize, p: MaskPat) bool {
    assert(len.* <= max_pat_opt);
    assert(!gpu_ir.word_eql(kind, p.m, gpu_ir.word_zero));
    for (buf[0..len.*]) |ex| {
        if (gpu_ir.word_eql(kind, ex.m, p.m) and gpu_ir.word_eql(kind, ex.v, p.v)) return true;
    }
    if (len.* >= max_pat_opt) return false;
    buf[len.*] = p;
    len.* += 1;
    return true;
}

pub fn collect_partners(
    kind: WordKind,
    pats: []const MaskPat,
    seeds: []const MaskPat,
    out: *[max_pat_opt]MaskPat,
    out_len: *usize,
) bool {
    assert(pats.len <= max_pat_opt);
    assert(out_len.* <= max_pat_opt);
    assert(seeds.len > 0);
    for (seeds) |s| {
        for (pats) |p| {
            if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, p.m, s.m), s.m)) continue;
            if (!gpu_ir.word_eql(kind, gpu_ir.word_and(kind, p.v, s.m), s.v)) continue;
            const pm = gpu_ir.word_and(kind, p.m, gpu_ir.word_not(kind, s.m));
            if (gpu_ir.word_eql(kind, pm, gpu_ir.word_zero)) continue;
            const part: MaskPat = .{ .m = pm, .v = gpu_ir.word_and(kind, p.v, pm) };
            if (!add_unique_pat(kind, out, out_len, part)) return false;
        }
    }
    return true;
}

pub fn try_bipartite_factor(
    kind: WordKind,
    pats: []const MaskPat,
    out_a: *[max_pat_opt]MaskPat,
    out_b: *[max_pat_opt]MaskPat,
) ?[2]usize {
    assert(pats.len <= max_pat_opt);
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    if (pats.len < 4) return null;
    const p0 = pats[0];
    var seed_a: ?MaskPat = null;
    for (pats[1..]) |pj| {
        const c = gpu_ir.word_and(kind, p0.m, pj.m);
        if (gpu_ir.word_eql(kind, c, gpu_ir.word_zero) or gpu_ir.word_eql(kind, c, p0.m)) continue;
        const va = gpu_ir.word_and(kind, p0.v, c);
        if (gpu_ir.word_eql(kind, va, gpu_ir.word_and(kind, pj.v, c))) {
            seed_a = .{ .m = c, .v = va };
            break;
        }
    }
    const a0 = seed_a orelse return null;
    var nb: usize = 0;
    if (!collect_partners(kind, pats, &.{a0}, out_b, &nb) or nb < 2) return null;
    var na: usize = 0;
    if (!collect_partners(kind, pats, out_b[0..@min(nb, 2)], out_a, &na) or na < 2) return null;
    if (!collect_partners(kind, pats, out_a[0..@min(na, 2)], out_b, &nb)) return null;
    if (na + nb > pats.len) return null;
    if (!verify_bipartite(kind, pats, out_a[0..na], out_b[0..nb])) return null;
    return .{ na, nb };
}

pub fn verify_bipartite(
    kind: WordKind,
    pats: []const MaskPat,
    a_set: []const MaskPat,
    b_set: []const MaskPat,
) bool {
    assert(pats.len <= max_pat_opt);
    assert(a_set.len >= 2);
    assert(b_set.len >= 2);
    var covered: [max_pat_opt]bool = @splat(false);
    for (a_set) |a| {
        for (b_set) |b| {
            const ov = gpu_ir.word_and(kind, a.m, b.m);
            if (!gpu_ir.word_eql(kind, ov, gpu_ir.word_zero)) {
                const av = gpu_ir.word_and(kind, a.v, ov);
                const bv = gpu_ir.word_and(kind, b.v, ov);
                if (gpu_ir.word_eql(kind, av, bv)) return false;
                continue;
            }
            const cm = gpu_ir.word_or(kind, a.m, b.m);
            const cv = gpu_ir.word_or(kind, a.v, b.v);
            var found = false;
            for (pats, 0..) |p, pi| {
                if (gpu_ir.word_eql(kind, p.m, cm) and gpu_ir.word_eql(kind, p.v, cv)) {
                    covered[pi] = true;
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
    }
    for (covered[0..pats.len]) |c| if (!c) return false;
    return true;
}

pub fn try_swar_lane_disj(kind: WordKind, pats: []const MaskPat) ?SwarDisj {
    assert(pats.len > 0);
    const lanes = gpu_ir.kind_lanes(kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    var res: SwarDisj = .{
        .width = 0,
        .lane_lo = @splat(0),
        .lane_xor = @splat(0),
        .active_lanes = 0,
    };
    var lane_used: [8]u64 = @splat(0);
    var ref_val: u64 = 0;
    for (pats, 0..) |p, idx| {
        var hit_lane: ?u8 = null;
        for (0..lanes) |li| {
            if (p.m[li] != 0) {
                if (hit_lane != null) return null;
                hit_lane = @intCast(li);
            }
        }
        const lane = hit_lane orelse return null;
        const ml = p.m[lane];
        const vl = p.v[lane];
        if ((lane_used[lane] & ml) != 0) return null;
        const off: u6 = @intCast(@ctz(ml));
        const shifted_m = ml >> off;
        const w: u8 = @intCast(@popCount(shifted_m));
        if (w == 0 or w > 8 or shifted_m != ir.mask64(w)) return null;
        if (@as(u32, off) + w > 64) return null;
        const val = (vl >> off) & ir.mask64(w);
        if (idx == 0) {
            res.width = w;
            ref_val = val;
        } else if (w != res.width or val != ref_val) {
            return null;
        }
        lane_used[lane] |= ml;
        res.lane_lo[lane] |= @as(u64, 1) << off;
        res.lane_xor[lane] |= (ir.mask64(w) ^ val) << off;
        res.active_lanes |= @as(u8, 1) << @intCast(lane);
    }
    return res;
}

pub fn fast_pred_needs_patterns(prog: *const GpuProgram, fp: GpuFastPred) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.pattern_masks.len == prog.pattern_values.len);
    const r = switch (fp) {
        .reject_patterns => |rng| rng,
        else => return false,
    };
    var pats: [max_pat_opt]MaskPat = undefined;
    const n = dedup_live_patterns(prog, r, &pats) orelse return true;
    if (n == 0) return false;
    var a_buf: [max_pat_opt]MaskPat = undefined;
    var b_buf: [max_pat_opt]MaskPat = undefined;
    if (try_bipartite_factor(prog.word_kind, pats[0..n], &a_buf, &b_buf) != null) return false;
    if (try_swar_lane_disj(prog.word_kind, pats[0..n]) != null) return false;
    return true;
}
