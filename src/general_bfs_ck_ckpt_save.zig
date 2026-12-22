//! Checker checkpoint serialization extracted from `general_bfs_ck_run.zig`.
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValueArena = frontier_mod.ValueArena;
const Frontier = frontier_mod.Frontier;

const gb_checker = @import("general_bfs_checker.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const Failure = gb_sym_util.Failure;

const ckpt_format_version = Checker.ckpt_format_version;
const ckpt_flag_frontier = Checker.ckpt_flag_frontier;
const ckpt_flag_disk_fp = Checker.ckpt_flag_disk_fp;
const ckpt_flag_trace_log = Checker.ckpt_flag_trace_log;

pub fn model_signature(self: *const Checker) u64 {
    assert(self.env.frozen);
    assert(self.n == self.env.var_count());
    var h = std.hash.Wyhash.init(0x7469_6765_725f_636b);
    const hdr: [4]u32 = .{
        self.n,
        @intCast(self.env.init_preds.items.len),
        @intCast(self.env.actions.items.len),
        @intCast(self.env.invariants.items.len),
    };
    var b4: [4]u8 = undefined;
    for (hdr) |v| {
        std.mem.writeInt(u32, &b4, v, .little);
        h.update(&b4);
    }
    for (self.env.vars.items) |v| {
        h.update(self.env.name_text(v));
        h.update(&.{0});
    }
    const flags: u8 = (@as(u8, @intFromBool(self.has_symmetry())) << 0) |
        (@as(u8, @intFromBool(self.env.view != null)) << 1) |
        (@as(u8, @intFromBool(self.por_plan.active())) << 2) |
        (@as(u8, @intFromBool(self.frontier != null)) << 3) |
        (@as(u8, @intFromBool(self.opts.check_deadlock)) << 4) |
        (@as(u8, @intFromBool(self.env.check_deadlock)) << 5) |
        (@as(u8, @intFromBool(self.effective_deadlock_check())) << 6) |
        (@as(u8, @intFromBool(self.opts.continue_on_error)) << 7);
    const extra: u8 = (@as(u8, @intFromBool(self.exact_keys_active())) << 0) |
        (@as(u8, @intFromBool(self.opts.force_zero_fp)) << 1) |
        (@as(u8, @intFromBool(self.opts.sim_seed_set)) << 2);
    h.update(&.{ flags, extra, self.opts.fp_index });
    var b8: [8]u8 = undefined;
    for ([3]u64{ self.opts.sim_seed, self.opts.sim_aril, self.content_sig }) |v| {
        std.mem.writeInt(u64, &b8, v, .little);
        h.update(&b8);
    }
    return h.final();
}

pub fn maybe_save_checkpoint(self: *Checker, completed_lvl: u32) BfsError!?Failure {
    assert(self.metadata_valid());
    if (comptime disk_store.is_wasm) return null;
    const dir = self.opts.checkpoint_dir orelse return null;
    if (self.env.ctx.io == null) return null;
    var due = false;
    if (self.opts.checkpoint_levels > 0 and completed_lvl % self.opts.checkpoint_levels == 0) {
        due = true;
    }
    const now = self.now_ms();
    if (self.opts.checkpoint_mins > 0) {
        const iv_ms: i64 = @as(i64, self.opts.checkpoint_mins) * 60_000;
        if (now - self.last_ckpt_ms >= iv_ms) due = true;
    }
    if (!due) return null;
    save_checkpoint(self, dir) catch |err| {
        return try self.store_failure("Checkpoint write failed", err);
    };
    self.last_ckpt_ms = now;
    assert(self.last_ckpt_ms >= 0);
    return null;
}

pub fn save_checkpoint(self: *Checker, dir: []const u8) disk_store.StoreError!void {
    assert(dir.len > 0);
    assert(self.metadata_valid());
    if (self.checkpoint_blocked_for_graph()) return error.Unsupported;
    if (self.disk_fp) |*dfp| {
        if (dfp.on_disk_count > 0) try dfp.save_checkpoint(self.gpa, dir);
    }
    if (self.trace_log) |*tl| {
        try tl.write_checkpoint_snapshot(self.gpa, dir, "ckpt_trace.tgrd");
    }
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(self.gpa);
    try encode_ckpt_header(self, &out);
    try encode_ckpt_meta(self, &out);
    try encode_ckpt_fps(self, &out);
    try encode_ckpt_states(self, &out);
    try disk_store.write_atomic_file(
        self.gpa,
        self.env.ctx.io,
        dir,
        "checkpoint.tgrd",
        .checkpoint,
        out.items,
    );
}

pub fn encode_ckpt_header(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
    assert(self.metadata_valid());
    const gpa = self.gpa;
    var flags: u8 = 0;
    if (self.frontier != null) flags |= ckpt_flag_frontier;
    if (self.has_spilled_fps()) flags |= ckpt_flag_disk_fp;
    if (self.trace_log != null) flags |= ckpt_flag_trace_log;
    try disk_store.put_u32(gpa, out, ckpt_format_version);
    try disk_store.put_u64(gpa, out, model_signature(self));
    try disk_store.put_u32(gpa, out, self.n);
    try disk_store.put_u8(gpa, out, flags);
    try disk_store.put_u64(gpa, out, self.generated);
    try disk_store.put_u64(gpa, out, self.init_generated);
    try disk_store.put_u64(gpa, out, self.init_distinct);
    try disk_store.put_u32(gpa, out, self.depth);
    try disk_store.put_u32(gpa, out, self.head);
    try disk_store.put_u32(gpa, out, self.count());
    try disk_store.put_u32(gpa, out, self.outdeg_count);
    try disk_store.put_u64(gpa, out, self.outdeg_sum);
    const fl: u32 = if (self.frontier) |*fr| fr.level else 0;
    const ff: u32 = if (self.frontier) |*fr| fr.first else 0;
    const fe: u32 = if (self.frontier) |*fr| fr.end else 0;
    try disk_store.put_u32(gpa, out, fl);
    try disk_store.put_u32(gpa, out, ff);
    try disk_store.put_u32(gpa, out, fe);
    assert(out.items.len > 0);
}

pub inline fn put_u32_slice(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    items: anytype,
) error{OutOfMemory}!void {
    try disk_store.put_u32(gpa, out, @intCast(items.len));
    for (items) |v| try disk_store.put_u32(gpa, out, v);
}

pub fn encode_ckpt_meta(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
    assert(self.metadata_valid());
    const gpa = self.gpa;
    if (self.trace_log == null) {
        for (self.parent.items) |p| try disk_store.put_u32(gpa, out, p);
        if (self.frontier != null) {
            try put_u32_slice(gpa, out, self.step.items);
            try put_u32_slice(gpa, out, self.step_act.items);
        } else {
            for (self.level.items) |l| try disk_store.put_u32(gpa, out, l);
            for (self.act.items) |a| try disk_store.put_i32(gpa, out, a);
        }
    }
    try put_u32_slice(gpa, out, self.state_perm.items);
    try put_u32_slice(gpa, out, self.outdeg.items);
    assert(out.items.len > 0);
}

pub fn encode_ckpt_fps(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    const gpa = self.gpa;
    const has_ids = self.fps.ids.len != 0;
    try disk_store.put_u32(gpa, out, @intCast(self.fps.size));
    try disk_store.put_u8(gpa, out, @intFromBool(has_ids));
    var written: usize = 0;
    for (self.fps.groups, 0..) |*grp, g| {
        for (0..fpset_mod.group_width) |lane| {
            if (grp.ctrl[lane] == 0) continue;
            try disk_store.put_u64(gpa, out, grp.fps[lane].lo);
            try disk_store.put_u64(gpa, out, grp.fps[lane].hi);
            if (has_ids) {
                const sid = self.fps.ids[g * fpset_mod.group_width + lane];
                try disk_store.put_u32(gpa, out, sid);
            }
            written += 1;
        }
    }
    assert(written == self.fps.size);
}

fn encode_ckpt_disk_frontier(
    self: *Checker,
    front: *Frontier,
    out: *std.ArrayList(u8),
) disk_store.StoreError!void {
    const n = self.n;
    const gpa = self.gpa;
    var tmp_rd = try disk_store.DiskLevelReader.init(
        gpa,
        self.env.ctx.io,
        self.opts.store_dir.?,
        front.level,
    );
    defer tmp_rd.deinit(gpa);
    var dec_arena: ValueArena = .{};
    std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
    defer {
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        self.direct_sym.begin_level();
        std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
    }
    const row_buf = try gpa.alloc(ValueId, n);
    defer gpa.free(row_buf);
    var idx: u32 = front.first;
    while (idx < front.end) : (idx += 1) {
        const ok = try tmp_rd.next_row(gpa, &self.env.pool, n, row_buf);
        if (!ok) return error.TruncatedStream;
        if (idx >= self.head) {
            try disk_store.encode_row(gpa, &self.env.pool, row_buf, out);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        self.direct_sym.begin_level();
    }
}

pub fn encode_ckpt_states(self: *Checker, out: *std.ArrayList(u8)) disk_store.StoreError!void {
    assert(self.metadata_valid());
    const n = self.n;
    const gpa = self.gpa;
    // Initial states (always permanent in self.states).
    var i: usize = 0;
    while (i < self.init_distinct) : (i += 1) {
        const r = self.states.items[i * n .. (i + 1) * n];
        try disk_store.encode_row(gpa, &self.env.pool, r, out);
    }
    if (self.frontier) |*front| {
        if (front.level <= 1 or self.head >= front.end) return;
        if (self.disk_reader != null) return encode_ckpt_disk_frontier(self, front, out);
        for (0..(front.end - self.head)) |k| {
            const r = front.curr_rows.items[(self.head - front.first + k) * n ..][0..n];
            try disk_store.encode_row(gpa, &self.env.pool, r, out);
        }
    } else {
        for (@as(usize, @intCast(self.init_distinct))..self.count()) |sid| {
            const r = self.states.items[sid * n ..][0..n];
            try disk_store.encode_row(gpa, &self.env.pool, r, out);
        }
    }
}
