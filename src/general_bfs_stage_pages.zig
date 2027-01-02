//! Bounded lazy 2-level paged epoch remap for unpacked parallel worker staging (T1619).
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_worker = @import("general_bfs_worker.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

const BfsError = fpset_mod.BfsError;
const GeneralWorker = gb_worker.GeneralWorker;
const StageSlot = gb_common.StageSlot;
const ValueId = value.ValueId;
const none = value.none;

pub const page_shift: u5 = 9;
pub const page_len: usize = 1 << page_shift; // 512 StageSlots = 4 KiB
pub const page_mask: usize = page_len - 1;

comptime {
    assert(page_len == 512);
    assert(page_len * @sizeOf(StageSlot) == 4096);
}

pub fn worker_budget_slots(wcount: u32) usize {
    assert(wcount >= 1);
    assert(wcount <= plan.GeneralThresholds.max_general_workers);
    return plan.stage_remap_budget_bytes(wcount, .ok) / @sizeOf(StageSlot);
}

pub fn paged_dir_len(curr_entries: u32, wcount: u32) usize {
    assert(wcount >= 1);
    assert(wcount <= plan.GeneralThresholds.max_general_workers);
    if (curr_entries == 0) return 0;
    const pages: usize = (@as(usize, curr_entries) + page_len - 1) >> page_shift;
    const budget = worker_budget_slots(wcount);
    if (pages + page_len > budget) return 0;
    return pages;
}

pub inline fn resolve_paged(
    curr_stage: []const StageSlot,
    remap: *const value.EpochMap(u32, ValueId),
    curr_epoch: u32,
    curr_entries: u32,
    wcount: u32,
    slot: u32,
) ValueId {
    assert(curr_epoch != 0);
    assert(slot < curr_entries);
    const dir_len = paged_dir_len(curr_entries, wcount);
    if (dir_len > 0 and curr_stage.len >= dir_len) {
        const page_id: usize = @as(usize, slot) >> page_shift;
        assert(page_id < dir_len);
        const dir = curr_stage[page_id];
        if (dir.epoch == curr_epoch) {
            const idx = @as(usize, dir.val) + (@as(usize, slot) & page_mask);
            assert(idx < curr_stage.len);
            const s = curr_stage[idx];
            return if (s.epoch == curr_epoch) s.val else none;
        }
    }
    return remap.get(slot) orelse none;
}

pub fn put_paged(
    gpa: std.mem.Allocator,
    curr_stage: *std.ArrayList(StageSlot),
    remap: *value.EpochMap(u32, ValueId),
    curr_epoch: u32,
    curr_entries: u32,
    wcount: u32,
    slot: u32,
    copy: ValueId,
) BfsError!void {
    assert(curr_epoch != 0);
    assert(slot < curr_entries);
    assert(copy != none);
    const dir_len = paged_dir_len(curr_entries, wcount);
    if (dir_len > 0) {
        const budget_slots = worker_budget_slots(wcount);
        if (curr_stage.items.len == 0) {
            try curr_stage.resize(gpa, dir_len);
            @memset(curr_stage.items, .{});
        }
        assert(curr_stage.items.len >= dir_len);
        const page_id: usize = @as(usize, slot) >> page_shift;
        assert(page_id < dir_len);
        const off: usize = @as(usize, slot) & page_mask;
        const dir = curr_stage.items[page_id];
        if (dir.epoch == curr_epoch) {
            const idx = @as(usize, dir.val) + off;
            assert(idx < curr_stage.items.len);
            curr_stage.items[idx] = .{ .val = copy, .epoch = curr_epoch };
            return;
        }
        if (curr_stage.items.len + page_len <= budget_slots) {
            const base: u32 = @intCast(curr_stage.items.len);
            try curr_stage.resize(gpa, @as(usize, base) + page_len);
            @memset(curr_stage.items[base..][0..page_len], .{});
            curr_stage.items[page_id] = .{ .val = base, .epoch = curr_epoch };
            curr_stage.items[@as(usize, base) + off] = .{ .val = copy, .epoch = curr_epoch };
            return;
        }
    }
    try remap.put(gpa, slot, copy);
}

pub fn trim_worker_remaps(w: *GeneralWorker, pressure: plan.Pressure) void {
    assert(w.initialized);
    assert(w.worker_count >= 1);
    const gt = plan.GeneralThresholds;
    const retain_b = if (pressure != .ok)
        gt.curr_stage_pressure_retain_bytes
    else
        gt.curr_stage_retain_bytes;
    const retain_slots = @min(worker_budget_slots(w.worker_count), retain_b / @sizeOf(StageSlot));
    if (!w.curr_stage_flat) value.truncate_list(&w.curr_stage, 0);
    if (w.curr_stage.capacity > retain_slots) w.curr_stage.clearAndFree(w.gpa);
    if (w.temp_stage.capacity > retain_slots) w.temp_stage.clearAndFree(w.gpa);
    w.curr_stage_remap.clear();
    w.curr_stage_remap.trim_if_over(w.gpa, if (w.curr_stage_flat) 0 else retain_b);
}

pub fn prepare_worker_curr_stage(w: *GeneralWorker, pressure: plan.Pressure) void {
    assert(w.initialized);
    assert(w.worker_count >= 1);
    const cutoff = plan.stage_flat_cutoff_entries(w.worker_count, pressure);
    const next_flat = w.env.pool.curr_entries <= cutoff;
    if (next_flat != w.curr_stage_flat) {
        w.curr_stage_flat = next_flat;
        value.truncate_list(&w.curr_stage, 0);
    }
    trim_worker_remaps(w, pressure);
}

pub fn worker_remap_allocated_bytes(w: *const GeneralWorker) usize {
    assert(w.initialized);
    assert(w.curr_stage.items.len <= w.curr_stage.capacity);
    return w.curr_stage.capacity * @sizeOf(StageSlot) +
        w.curr_stage_remap.allocated_bytes();
}
