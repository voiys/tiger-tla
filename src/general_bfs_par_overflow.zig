//! Parallel FastFpSet128 overflow resolution (T1626) and parallel team rehash (T1627).
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const plan = @import("plan.zig");
const general_bfs = @import("general_bfs.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_pool = @import("general_bfs_pool.zig");
const no_parent = @import("general_bfs_fpset.zig").no_parent;

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const FastFpBucket = fast_fpset_mod.FastFpBucket;
const FastFpSet128 = fast_fpset_mod.FastFpSet128;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;

pub const ResolveOutcome = struct {
    ok: bool,
    special_won: u32 = 0,
    overflow_unique: u32 = 0,
};

fn count_overflow_contenders(pool: *const GeneralWorkerPool) usize {
    assert(pool.workers.len >= 1);
    assert(pool.num_chunks == pool.chunks.items.len);
    var total: usize = 0;
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        if (!w.had_table_full) continue;
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        for (ps_slice) |pp| {
            for (w.packed_succs.items[pp.succ_start..][0..pp.succ_len]) |ps| {
                if (ps.fp_slot == no_parent) total += 1;
            }
        }
    }
    return total;
}

/// Resolves `AtomicLevelSet` overflow contenders and special (`fp.lo <= 1`) keys in exact FIFO
/// `(sid, ordinal)` order using a bounded coordinator table. Returns `ok = false` on memory
/// pressure or overflow-cap/OOM so the caller falls back cleanly to serial commit.
pub fn resolve_fast_fp_overflows(
    ck: *Checker,
    pool: *GeneralWorkerPool,
) BfsError!ResolveOutcome {
    assert(ck.packed_active);
    assert(ck.fast_fps_active);
    assert(pool.fast_fps != null);
    var any_full = false;
    for (pool.workers) |*w| {
        if (w.had_table_full) {
            any_full = true;
            break;
        }
    }
    if (!any_full) return .{ .ok = true };
    if (ck.mem.pressure() != .ok) return .{ .ok = false };
    const contenders = count_overflow_contenders(pool);
    if (contenders == 0) return .{ .ok = true };
    const max_ovf: usize = @max(pool.level_set.slots.len, 1 << 16);
    if (contenders > max_ovf) return .{ .ok = false };
    pool.ovf_fps.clear();
    pool.ovf_fps.ensureTotalCapacity(ck.gpa, contenders) catch return .{ .ok = false };
    var special_won: u32 = 0;
    var overflow_unique: u32 = 0;
    for (pool.chunks.items) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &pool.workers[cm.worker_id];
        if (!w.had_table_full) continue;
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        for (ps_slice) |pp| {
            for (w.packed_succs.items[pp.succ_start..][0..pp.succ_len]) |*ps| {
                if (ps.fp_slot != no_parent) continue;
                const dup = try pool.ovf_fps.put(ck.gpa, ps.fp);
                if (dup) continue;
                overflow_unique += 1;
                if (ps.fp.lo <= 1) {
                    const already = try ck.fast_fps.put(ck.gpa, ps.fp);
                    assert(!already);
                    ps.fp_slot = gb_common.special_winner_slot;
                    special_won += 1;
                } else {
                    ps.fp_slot = gb_common.ovf_winner_slot;
                }
            }
        }
    }
    if (pool.ovf_fps.byte_len() > 1024 * 1024) {
        pool.ovf_fps.deinit(ck.gpa);
    } else {
        pool.ovf_fps.clear();
    }
    return .{ .ok = true, .special_won = special_won, .overflow_unique = overflow_unique };
}

/// Computes `AtomicLevelSet` sizing hint incorporating recent fanout and measured overflow.
pub fn compute_level_set_hint(
    ck: *const Checker,
    pool: *const GeneralWorkerPool,
    batch_len: u32,
) u32 {
    assert(ck.packed_active);
    assert(batch_len > 0);
    if (ck.mem.pressure() != .ok) return batch_len;
    const last = pool.packed_growth;
    if (last.parents == 0) return batch_len;
    const est_children: u64 =
        (@as(u64, batch_len) * @max(@as(u64, last.fresh), 1) + last.parents - 1) / last.parents;
    var want_slots: u64 = @max(@as(u64, batch_len) * 4, est_children * 2);
    if (last.had_overflow) {
        const tot_keys = @as(u64, last.fresh) + @as(u64, last.overflow_unique);
        const ovf_est = (@as(u64, batch_len) * @max(tot_keys, 1) + last.parents - 1) / last.parents;
        want_slots = @max(want_slots, @max(ovf_est * 2, @as(u64, pool.level_set.slots.len) * 2));
    }
    const hint_u64 = @min(@as(u64, 1 << 18), @max(@as(u64, batch_len), (want_slots + 3) / 4));
    return @intCast(hint_u64);
}

fn select_rehash_chunk_buckets(
    total_buckets: usize,
    wcount: usize,
    use_dontneed: bool,
) usize {
    assert(total_buckets > 0);
    assert(wcount >= 1);
    const min_page_buckets: usize = 65_536 / @sizeOf(FastFpBucket); // 1024 buckets = 64 KiB
    if (use_dontneed) {
        const max_in_flight: usize = 16 * 1024 * 1024;
        const raw_b = @min(
            fast_fpset_mod.rehash_chunk_bytes,
            @max(@as(usize, 65_536), max_in_flight / wcount),
        );
        var chunk_b: usize = 65_536;
        while (chunk_b * 2 <= raw_b) : (chunk_b *= 2) {}
        return @min(total_buckets, chunk_b / @sizeOf(FastFpBucket));
    }
    const target = total_buckets / (wcount * 4);
    const aligned = (target / min_page_buckets) * min_page_buckets;
    return @min(total_buckets, @max(min_page_buckets, aligned));
}

/// Thresholded parallel team rehash of `FastFpSet128` over disjoint source chunks (T1627).
/// Preserves serial path for `1w`, non-atomic targets, and tables below threshold.
pub fn ensure_fast_fps_capacity_parallel(
    ck: *Checker,
    pool: *GeneralWorkerPool,
    fps: *FastFpSet128,
    target: u64,
) BfsError!void {
    assert(ck.packed_active);
    assert(pool.workers.len >= 1);
    if (comptime !fast_fpset_mod.can_atomic64) {
        return fps.ensureTotalCapacity(ck.gpa, target);
    }
    const min_b = plan.GeneralThresholds.parallel_fast_fp_rehash_min_buckets;
    if (pool.workers.len <= 1 or fps.buckets.len < min_b) {
        return fps.ensureTotalCapacity(ck.gpa, target);
    }
    var next = (try fps.begin_parallel_rehash(ck.gpa, target)) orelse {
        return fps.ensureTotalCapacity(ck.gpa, target);
    };
    errdefer FastFpSet128.discard_parallel_rehash(&next, ck.gpa);
    const old_bytes = fps.buckets.len * @sizeOf(FastFpBucket);
    const use_dontneed = (comptime builtin.target.os.tag == .linux) and fps.mmap_len > 0 and
        old_bytes >= fast_fpset_mod.rehash_dontneed_min_bytes;
    const chunk_b = select_rehash_chunk_buckets(fps.buckets.len, pool.workers.len, use_dontneed);
    pool.rehash_src = fps.buckets;
    pool.rehash_dst = &next;
    pool.rehash_chunk_buckets = chunk_b;
    pool.rehash_dontneed = use_dontneed;
    pool.rehash_cursor.store(0, .monotonic);
    pool.rehash_moved.store(0, .monotonic);
    const num_chunks: u32 = @intCast((fps.buckets.len + chunk_b - 1) / chunk_b);
    pool.dispatch_subset(.rehash_fast_fps, @min(@as(u32, @intCast(pool.workers.len)), num_chunks));
    const moved = pool.rehash_moved.load(.acquire);
    pool.rehash_src = &.{};
    pool.rehash_dst = null;
    fps.finish_parallel_rehash(ck.gpa, &next, moved);
}
