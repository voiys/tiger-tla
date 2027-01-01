//! macOS Apple Silicon Metal Runtime Host Driver (`gpu_metal.zig`).
//!
//! Comptime-gated on macOS non-wasm (`builtin.target`), so Linux
//! and WASM builds compile cleanly with zero ObjC/Metal framework dependencies. On macOS,
//! `gpu_metal_host.zig` lazy-loads Metal via `dlopen`, compiles emitted MSL 3.1/3.2 kernels
//! via `newLibraryWithSource`, and drives zero-copy unified-memory frontier ping-pong BFS.
//!
//! The implementation lives in `gpu_metal_*.zig` siblings; this file re-exports the public
//! surface and keeps the Metal unit tests.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const types = @import("types.zig");
const WordKind = gpu_ir.WordKind;
const GpuProgram = gpu_ir.GpuProgram;
const mabi = @import("gpu_metal_abi.zig");
const mbufs = @import("gpu_metal_bufs.zig");
const mcache = @import("gpu_metal_cache.zig");
const mrun = @import("gpu_metal_run.zig");
const mwords = @import("gpu_metal_words.zig");

pub const is_supported_platform = mabi.is_supported_platform;
pub const MetalError = mabi.MetalError;
pub const CacheStatus = mabi.CacheStatus;
pub const is_available = mabi.is_available;
pub const device_name = mabi.device_name;
pub const max_metal_table_pow2 = mbufs.max_metal_table_pow2;
pub const max_metal_frontier_cap = mbufs.max_metal_frontier_cap;
pub const initial_metal_frontier_cap = mbufs.initial_metal_frontier_cap;
pub const initial_metal_commit_cap = mbufs.initial_metal_commit_cap;
pub const cache_version_tag = mcache.cache_version_tag;
pub const CacheEnv = mcache.CacheEnv;
pub const cache_key_hex = mcache.cache_key_hex;
pub const resolve_archive_path = mcache.resolve_archive_path;
pub const ArchiveSel = mcache.ArchiveSel;
pub const run_metal = mrun.run_metal;
pub const run_metal_archive = mrun.run_metal_archive;

const BfsIndirectStateC = mabi.BfsIndirectStateC;
const CommitIndirectStateC = mabi.CommitIndirectStateC;
const WideBatchStateC = mabi.WideBatchStateC;
const MetalBridge = mabi.MetalBridge;
const MetalBuffers = mbufs.MetalBuffers;
const MetalCtx = mabi.MetalCtx;
const buf_as = mbufs.buf_as;
const cache_status_of = mcache.cache_status_of;
const create_metal_ctx = mcache.create_metal_ctx;
const dense_bitmap_claim = mwords.dense_bitmap_claim;
const insert_visited_slot = mwords.insert_visited_slot;
const load_word_at = mwords.load_word_at;
const rehash_visited_entries = mwords.rehash_visited_entries;
const store_word_at = mwords.store_word_at;

test "gpu_metal: platform gate and word serialization roundtrip on non-macOS" {
    const testing = std.testing;
    if (comptime !is_supported_platform) {
        try testing.expect(!is_available());
    }
    var raw_buf: [128]u8 = @splat(0);
    inline for (.{ WordKind.w32, WordKind.w64, WordKind.w128, WordKind.w256, WordKind.w512 }) |k| {
        var w = gpu_ir.word_zero;
        w[0] = 0x1234_5678;
        if (gpu_ir.kind_lanes(k) >= 2) w[1] = 0xDEAD_BEEF_CAFE_BABE;
        if (gpu_ir.kind_lanes(k) >= 4) w[3] = 0x0123_4567_89AB_CDEF;
        store_word_at(k, &raw_buf, 1, w);
        const back = load_word_at(k, &raw_buf, 1);
        try testing.expect(gpu_ir.word_eql(k, w, back));
    }
}

test "gpu_metal: visited table rehash preserves exact_u32 and wide fp30 entries" {
    const testing = std.testing;
    const old_cap: usize = 256;
    const new_cap: usize = 512;
    var old_u32: [old_cap]u32 = @splat(std.math.maxInt(u32));
    var new_u32: [new_cap]u32 = @splat(std.math.maxInt(u32));
    var dummy: [64]u8 = @splat(0);
    for (0..150) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @intCast(i * 17 + 3);
        try testing.expectEqual(@as(?bool, true), insert_visited_slot(
            .w32,
            .exact_u32,
            std.mem.sliceAsBytes(&old_u32).ptr,
            &dummy,
            old_cap - 1,
            st,
        ));
    }
    rehash_visited_entries(
        .w32,
        .exact_u32,
        std.mem.sliceAsBytes(&old_u32).ptr,
        &dummy,
        old_cap,
        std.mem.sliceAsBytes(&new_u32).ptr,
        &dummy,
        new_cap,
    );
    for (0..150) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @intCast(i * 17 + 3);
        try testing.expectEqual(@as(?bool, false), insert_visited_slot(
            .w32,
            .exact_u32,
            std.mem.sliceAsBytes(&new_u32).ptr,
            &dummy,
            new_cap - 1,
            st,
        ));
    }
    var old_tags: [old_cap]u32 = @splat(0);
    var old_slots: [old_cap * 16]u8 = @splat(0);
    var new_tags: [new_cap]u32 = @splat(0);
    var new_slots: [new_cap * 16]u8 = @splat(0);
    for (0..120) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, i) *% 0x9E37_79B9_7F4A_7C15 +% 1;
        st[1] = @as(u64, i) ^ 0xCAFE_BABE;
        try testing.expectEqual(@as(?bool, true), insert_visited_slot(
            .w128,
            .fp64_verify_slot,
            std.mem.sliceAsBytes(&old_tags).ptr,
            &old_slots,
            old_cap - 1,
            st,
        ));
    }
    rehash_visited_entries(
        .w128,
        .fp64_verify_slot,
        std.mem.sliceAsBytes(&old_tags).ptr,
        &old_slots,
        old_cap,
        std.mem.sliceAsBytes(&new_tags).ptr,
        &new_slots,
        new_cap,
    );
    for (0..120) |i| {
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, i) *% 0x9E37_79B9_7F4A_7C15 +% 1;
        st[1] = @as(u64, i) ^ 0xCAFE_BABE;
        try testing.expectEqual(@as(?bool, false), insert_visited_slot(
            .w128,
            .fp64_verify_slot,
            std.mem.sliceAsBytes(&new_tags).ptr,
            &new_slots,
            new_cap - 1,
            st,
        ));
    }
}

test "gpu_metal: archive cache key and path honor XDG_CACHE_HOME, HOME, TTLA_NO_GPU_CACHE" {
    const testing = std.testing;
    const k1 = cache_key_hex("kernel void a() {}", "Apple M4 Max");
    const k2 = cache_key_hex("kernel void a() {}", "Apple M4 Max");
    const k_dev = cache_key_hex("kernel void a() {}", "Apple M3");
    const k_src = cache_key_hex("kernel void b() {}", "Apple M4 Max");
    try testing.expectEqualSlices(u8, &k1, &k2);
    try testing.expect(!std.mem.eql(u8, &k1, &k_dev));
    try testing.expect(!std.mem.eql(u8, &k1, &k_src));
    var buf: [512]u8 = undefined;
    const xdg = (try resolve_archive_path(&buf, .{ .xdg_cache_home = "/x", .home = "/h" }, &k1)).?;
    try testing.expect(std.mem.startsWith(u8, xdg, "/x/ttla/metal/"));
    try testing.expect(std.mem.endsWith(u8, xdg, ".metalarchive"));
    try testing.expect(std.mem.indexOf(u8, xdg, &k1) != null);
    const home = (try resolve_archive_path(&buf, .{ .home = "/h" }, &k1)).?;
    try testing.expect(std.mem.startsWith(u8, home, "/h/.cache/ttla/metal/"));
    const rel = (try resolve_archive_path(&buf, .{ .xdg_cache_home = "r", .home = "/h" }, &k1)).?;
    try testing.expect(std.mem.startsWith(u8, rel, "/h/.cache/ttla/metal/"));
    const off_env: CacheEnv = .{ .home = "/h", .no_cache = "1" };
    const zero_env: CacheEnv = .{ .home = "/h", .no_cache = "0" };
    try testing.expect((try resolve_archive_path(&buf, off_env, &k1)) == null);
    try testing.expect((try resolve_archive_path(&buf, zero_env, &k1)) != null);
    try testing.expect((try resolve_archive_path(&buf, .{}, &k1)) == null);
    var small: [128]u8 = undefined;
    const long_home = "/" ++ @as([120]u8, @splat('a'));
    const long_env: CacheEnv = .{ .home = long_home };
    try testing.expectError(error.NameTooLong, resolve_archive_path(&small, long_env, &k1));
}

test "gpu_metal: host dense bitmap claim is exact and rejects out-of-range keys" {
    const testing = std.testing;
    var words: [32]u32 = @splat(0);
    try testing.expectEqual(@as(usize, 32), gpu_ir.dense_visited_words(10));
    for (0..1024) |k| {
        try testing.expectEqual(@as(?bool, true), dense_bitmap_claim(&words, 10, @intCast(k)));
    }
    for (0..1024) |k| {
        try testing.expectEqual(@as(?bool, false), dense_bitmap_claim(&words, 10, @intCast(k)));
    }
    try testing.expectEqual(@as(?bool, null), dense_bitmap_claim(&words, 10, 1024));
    for (words) |w| try testing.expectEqual(std.math.maxInt(u32), w);
    var one: [1]u32 = @splat(0);
    try testing.expectEqual(@as(?bool, true), dense_bitmap_claim(&one, 3, 7));
    try testing.expectEqual(@as(?bool, null), dense_bitmap_claim(&one, 3, 8));
}

const test_grid3_tla =
    \\---- MODULE Grid3 ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c
    \\TypeOK == a \in 0..63 /\ b \in 0..63 /\ c \in 0..63
    \\Init == a = 0 /\ b = 0 /\ c = 0
    \\Next ==
    \\  \/ (a < 63 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
    \\  \/ (b < 63 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
    \\  \/ (c < 63 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
    \\====
;
const test_grid3_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

const test_wide50_tla =
    \\---- MODULE Wide50 ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c, d, e
    \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023
    \\          /\ d \in 0..1023 /\ e \in 0..1023
    \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0
    \\Next ==
    \\  \/ (a < 299 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e>>)
    \\  \/ (b < 299 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e>>)
    \\====
;
const test_wide50_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

const test_diehard_tla =
    \\---- MODULE DieHard ----
    \\EXTENDS Naturals
    \\VARIABLES small, big
    \\TypeOK == small \in 0..3 /\ big \in 0..5
    \\Init == small = 0 /\ big = 0
    \\FillSmall == small' = 3 /\ big' = big
    \\FillBig == big' = 5 /\ small' = small
    \\EmptySmall == small' = 0 /\ big' = big
    \\EmptyBig == big' = 0 /\ small' = small
    \\SmallToBig ==
    \\    IF big + small <= 5
    \\    THEN /\ big' = big + small /\ small' = 0
    \\    ELSE /\ big' = 5 /\ small' = small - (5 - big)
    \\BigToSmall ==
    \\    IF small + big <= 3
    \\    THEN /\ small' = small + big /\ big' = 0
    \\    ELSE /\ small' = 3 /\ big' = big - (3 - small)
    \\Next == FillSmall \/ FillBig \/ EmptySmall \/ EmptyBig \/ SmallToBig \/ BigToSmall
    \\NotSolved == big /= 4
    \\====
;
const test_diehard_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NotSolved\n";

const test_deadlock_tla =
    \\---- MODULE DeadlockSpec ----
    \\EXTENDS Naturals
    \\VARIABLE x
    \\TypeOK == x \in 0..3
    \\Init == x = 0
    \\Next == x < 3 /\ x' = x + 1
    \\====
;
const test_deadlock_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

/// Re-inserts `n` synthetic keys through repeated GPU `rehash_table` growth and verifies
/// that the final table holds exactly those keys (CPU probe oracle) with no duplicates.
fn expect_gpu_rehash_preserves(ctx: *MetalCtx, prog: *const GpuProgram, n: u32) !void {
    const testing = std.testing;
    assert(n > 0);
    assert(n < (1 << 20));
    var bufs = try MetalBuffers.init(ctx, prog, .hash, 8, 1024);
    defer bufs.deinit();
    const kind = prog.word_kind;
    const strat = prog.hash_layout.strategy;
    // Distinct keys that stay below the exact_u32 empty sentinel (0xFFFFFFFF).
    const mul: u64 = if (kind == .w32) 7919 else 1_000_003;
    var grows: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const cap: u64 = @as(u64, 1) << bufs.table_pow2;
        if ((@as(u64, i) + 1) * 2 > cap) {
            const step: u6 = if (grows % 2 == 0) 1 else 3;
            try bufs.grow_table(ctx, prog, bufs.table_pow2 + step, i);
            grows += 1;
        }
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, i) * mul + 17;
        const p_ptr = buf_as([*]u8, bufs.vis_primary);
        const s_ptr = buf_as([*]u8, bufs.vis_slots);
        const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
        try testing.expectEqual(
            @as(?bool, true),
            insert_visited_slot(kind, strat, p_ptr, s_ptr, mask, st),
        );
    }
    try testing.expect(grows >= 4);
    const mask: usize = (@as(usize, 1) << bufs.table_pow2) - 1;
    const p_ptr = buf_as([*]u8, bufs.vis_primary);
    const s_ptr = buf_as([*]u8, bufs.vis_slots);
    for (0..n) |k| {
        var st = gpu_ir.word_zero;
        st[0] = @as(u64, k) * mul + 17;
        try testing.expectEqual(
            @as(?bool, false),
            insert_visited_slot(kind, strat, p_ptr, s_ptr, mask, st),
        );
    }
    const empty: u32 = if (strat == .exact_u32) std.math.maxInt(u32) else 0;
    var occupied: u32 = 0;
    for (buf_as([*]const u32, bufs.vis_primary)[0 .. mask + 1]) |v| {
        occupied += @intFromBool(v != empty);
    }
    try testing.expectEqual(n, occupied);
}

test "gpu_metal: parallel GPU rehash_table preserves every exact_u32 and wide key" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const specs = [_][2][]const u8{
        .{ test_grid3_tla, test_grid3_cfg },
        .{ test_wide50_tla, test_wide50_cfg },
    };
    for (specs) |spec| {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, testing.io, spec[0], spec[1]);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const msl = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
        defer gpa.free(msl);
        try testing.expect(std.mem.indexOf(u8, msl, "kernel void rehash_table(") != null);
        const ctx = try create_metal_ctx(gpa, msl, .none, null);
        defer MetalBridge.ttla_metal_destroy(ctx);
        try expect_gpu_rehash_preserves(ctx, &prog, 70_000);
    }
}

fn expect_metal_matches_sim(
    tla: []const u8,
    cfg_text: []const u8,
    pref: gpu_sim.VisitedPref,
) !void {
    const testing = std.testing;
    const gpa = testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, tla, cfg_text);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
    const gpu = try run_metal_archive(gpa, &prog, .{
        .initial_table_pow2 = 8,
        .max_table_pow2 = max_metal_table_pow2,
        .visited_mode = pref,
    }, .none, null);
    try testing.expectEqual(sim.status, gpu.status);
    try testing.expectEqual(sim.violation, gpu.violation);
    try testing.expectEqual(sim.depth, gpu.depth);
    try testing.expectEqual(sim.init_distinct, gpu.init_distinct);
    const mode = gpu_ir.select_visited_mode_msl(
        &prog,
        pref == .hash,
        pref != .hash,
        max_metal_table_pow2,
    );
    if (sim.status == .ok) {
        try testing.expectEqual(sim.distinct, gpu.distinct);
        try testing.expectEqual(sim.generated, gpu.generated);
        if (mode == .dense_bitmap) try testing.expectEqual(@as(u32, 0), gpu.table_resizes);
        if (mode == .hash and gpu.distinct > 1024) try testing.expect(gpu.table_resizes > 0);
        return;
    }
    try testing.expect(gpu.violation_state != null);
    if (sim.violated_name) |name| try testing.expectEqualStrings(name, gpu.violated_name.?);
    if (sim.status == .deadlock) try testing.expectEqual(sim.distinct, gpu.distinct);
}

test "gpu_metal: dense bitmap and hash table Metal runs match gpu_sim (pass, invariant, deadlock)" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const specs = [_][2][]const u8{
        .{ test_grid3_tla, test_grid3_cfg },
        .{ test_wide50_tla, test_wide50_cfg },
        .{ test_diehard_tla, test_diehard_cfg },
        .{ test_deadlock_tla, test_deadlock_cfg },
    };
    for (specs) |spec| {
        try expect_metal_matches_sim(spec[0], spec[1], .auto);
        try expect_metal_matches_sim(spec[0], spec[1], .hash);
    }
}

test "gpu_metal: MTLBinaryArchive cache writes on miss, hits on reuse, rebuilds when corrupt" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    // Apple Metal shader validation disables binary-archive hits to instrument shader IR.
    if (std.c.getenv("MTL_SHADER_VALIDATION")) |v| {
        if (v[0] != 0 and v[0] != '0') return error.SkipZigTest;
    }
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(
        &path_buf,
        ".zig-cache/tmp/{s}/m/k.metalarchive",
        .{&tmp.sub_path},
        0,
    );
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, test_wide50_tla, test_wide50_cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const msl = try gpu_msl.emit_kernel(gpa, &prog, .msl);
    defer gpa.free(msl);
    const expect = [_]CacheStatus{ .written, .hit };
    for (expect) |want| {
        const ctx = try create_metal_ctx(gpa, msl, .{ .path = path }, null);
        defer MetalBridge.ttla_metal_destroy(ctx);
        try testing.expectEqual(want, cache_status_of(ctx));
    }
    const garbage: std.Io.Dir.WriteFileOptions = .{
        .sub_path = "m/k.metalarchive",
        .data = "not an archive",
    };
    try tmp.dir.writeFile(testing.io, garbage);
    const ctx_bad = try create_metal_ctx(gpa, msl, .{ .path = path }, null);
    const bad = cache_status_of(ctx_bad);
    MetalBridge.ttla_metal_destroy(ctx_bad);
    try testing.expect(bad == .rebuilt or bad == .written);
    const ctx_again = try create_metal_ctx(gpa, msl, .{ .path = path }, null);
    defer MetalBridge.ttla_metal_destroy(ctx_again);
    try testing.expectEqual(CacheStatus.hit, cache_status_of(ctx_again));
    const off = try create_metal_ctx(gpa, msl, .none, null);
    defer MetalBridge.ttla_metal_destroy(off);
    try testing.expectEqual(CacheStatus.disabled, cache_status_of(off));
}

test "gpu_metal: initial-state invariant violation is caught on both dense and hash paths" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const init_viol_tla =
        \\---- MODULE InitViol ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\TypeOK == x \in 0..2
        \\Init == x = 0
        \\Next == x' = 1
        \\Inv == x > 0
        \\====
    ;
    const init_viol_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(init_viol_tla, init_viol_cfg, .auto);
    try expect_metal_matches_sim(init_viol_tla, init_viol_cfg, .hash);
}

test "gpu_metal: initial staging caps start at 64k and CommitIndirectStateC ABI is 32 bytes" {
    const testing = std.testing;
    try testing.expectEqual(@as(u32, 1 << 16), initial_metal_frontier_cap);
    try testing.expectEqual(@as(u32, 1 << 16), initial_metal_commit_cap);
    try testing.expectEqual(@as(usize, 32), @sizeOf(CommitIndirectStateC));
    try testing.expectEqual(@as(usize, 0), @offsetOf(CommitIndirectStateC, "tg_x"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(CommitIndirectStateC, "active_len"));
    try testing.expectEqual(@as(usize, 20), @offsetOf(CommitIndirectStateC, "rounds_done"));
    try testing.expectEqual(@as(usize, 48), @sizeOf(BfsIndirectStateC));
    try testing.expectEqual(@as(usize, 0), @offsetOf(BfsIndirectStateC, "tg_x"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(BfsIndirectStateC, "frontier_in_len"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(BfsIndirectStateC, "waves_done"));
    try testing.expectEqual(@as(usize, 40), @offsetOf(BfsIndirectStateC, "distinct_lo"));
    try testing.expectEqual(@as(usize, 44), @offsetOf(BfsIndirectStateC, "distinct_hi"));
    try testing.expectEqual(@as(usize, 88), @sizeOf(WideBatchStateC));
    try testing.expectEqual(@as(usize, 0), @offsetOf(WideBatchStateC, "tg_x"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(WideBatchStateC, "frontier_in_len"));
    try testing.expectEqual(@as(usize, 16), @offsetOf(WideBatchStateC, "waves_done"));
    try testing.expectEqual(@as(usize, 72), @offsetOf(WideBatchStateC, "bail_reason"));
    try testing.expectEqual(@as(usize, 76), @offsetOf(WideBatchStateC, "residual_len"));
}

test "gpu_metal: div-by-zero in invariant reports runtime_bail (not invariant) matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const div0_tla =
        \\---- MODULE DivZeroMetal ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\TypeOK == x \in 0..2
        \\Init == x = 1
        \\Next == x' = (x + 1) % 3
        \\Inv == (1 \div x) >= 0
        \\====
    ;
    const div0_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(div0_tla, div0_cfg, .auto);
    try expect_metal_matches_sim(div0_tla, div0_cfg, .hash);
}

test "gpu_metal: OP_SEQ_* bounded queue with Len, Head, index, Tail, Append, Copy matches gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const seq_tla =
        \\---- MODULE SeqOpsParity ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, q2, last
        \\TypeOK == /\ q \in Seq(1..3) /\ Len(q) <= 4
        \\          /\ q2 \in Seq(1..3) /\ Len(q2) <= 4
        \\          /\ last \in 0..3
        \\Init == q = <<>> /\ q2 = <<>> /\ last = 0
        \\Enq == \E v \in 1..3 : /\ Len(q) < 4
        \\                       /\ ~(\E i \in 1..Len(q) : q[i] = v)
        \\                       /\ q' = Append(q, v)
        \\                       /\ q2' = q2
        \\                       /\ last' = last
        \\Deq == /\ Len(q) > 0
        \\       /\ last' = Head(q)
        \\       /\ q' = Tail(q)
        \\       /\ q2' = q2
        \\Snap == q' = q /\ q2' = q /\ last' = last
        \\Next == Enq \/ Deq \/ Snap
        \\Inv == Len(q) <= 4 /\ Len(q2) <= 4
        \\====
    ;
    const seq_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(seq_tla, seq_cfg, .auto);
    try expect_metal_matches_sim(seq_tla, seq_cfg, .hash);
}

test "gpu_metal: OP_SEQ_* capacity overflow, empty Head/Tail, and OOB index bail matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const cap_ovf_tla =
        \\---- MODULE SeqCapOvf ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2
        \\Init == q = <<1, 2>>
        \\Next == q' = Append(q, 1)
        \\====
    ;
    const empty_head_tla =
        \\---- MODULE SeqEmptyHead ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, x
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2 /\ x \in 0..2
        \\Init == q = <<>> /\ x = 0
        \\Next == x' = Head(q) /\ q' = q
        \\====
    ;
    const empty_tail_tla =
        \\---- MODULE SeqEmptyTail ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2
        \\Init == q = <<>>
        \\Next == q' = Tail(q)
        \\====
    ;
    const oob_idx_tla =
        \\---- MODULE SeqOobIdx ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, x
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2 /\ x \in 0..2
        \\Init == q = <<1>> /\ x = 0
        \\Next == x' = q[Len(q) + 1] /\ q' = q
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    for ([_][]const u8{ cap_ovf_tla, empty_head_tla, empty_tail_tla, oob_idx_tla }) |spec| {
        try expect_metal_matches_sim(spec, cfg, .auto);
        try expect_metal_matches_sim(spec, cfg, .hash);
    }
}

test "gpu_metal: OP_SEQ_* multi-word boundary crossing (w128) matches gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const wide_seq_tla =
        \\---- MODULE SeqWideWord ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES p1, p2, p3, p4, p5, p6, q, out
        \\TypeOK == /\ p1 \in 0..1023 /\ p2 \in 0..1023 /\ p3 \in 0..1023
        \\          /\ p4 \in 0..1023 /\ p5 \in 0..1023 /\ p6 \in 0..1023
        \\          /\ q \in Seq(1..7) /\ Len(q) <= 4 /\ out \in 0..7
        \\Init == p1 = 0 /\ p2 = 0 /\ p3 = 0 /\ p4 = 0 /\ p5 = 0 /\ p6 = 0
        \\        /\ q = <<>> /\ out = 0
        \\Enq == \E v \in 1..3 : /\ Len(q) < 4
        \\                       /\ ~(\E i \in 1..Len(q) : q[i] = v)
        \\                       /\ q' = Append(q, v)
        \\                       /\ p1' = (p1 + 1) % 3
        \\                       /\ UNCHANGED <<p2, p3, p4, p5, p6, out>>
        \\Deq == /\ Len(q) > 0
        \\       /\ out' = Head(q)
        \\       /\ q' = Tail(q)
        \\       /\ UNCHANGED <<p1, p2, p3, p4, p5, p6>>
        \\Next == Enq \/ Deq
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(wide_seq_tla, cfg, .hash);
}

test "gpu_metal: bipartite SWAR invariant catches real violations matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const buggy_tc_tla =
        \\---- MODULE BuggyTCommit ----
        \\EXTENDS Naturals
        \\VARIABLES r1, r2, r3, r4
        \\S == {"working", "prepared", "committed", "aborted"}
        \\TypeOK == r1 \in S /\ r2 \in S /\ r3 \in S /\ r4 \in S
        \\Init == r1 = "working" /\ r2 = "working" /\ r3 = "working" /\ r4 = "working"
        \\Consistent == /\ ~(r1 = "aborted" /\ r2 = "committed")
        \\              /\ ~(r1 = "aborted" /\ r3 = "committed")
        \\              /\ ~(r1 = "aborted" /\ r4 = "committed")
        \\              /\ ~(r2 = "aborted" /\ r1 = "committed")
        \\              /\ ~(r2 = "aborted" /\ r3 = "committed")
        \\              /\ ~(r2 = "aborted" /\ r4 = "committed")
        \\              /\ ~(r3 = "aborted" /\ r1 = "committed")
        \\              /\ ~(r3 = "aborted" /\ r2 = "committed")
        \\              /\ ~(r3 = "aborted" /\ r4 = "committed")
        \\              /\ ~(r4 = "aborted" /\ r1 = "committed")
        \\              /\ ~(r4 = "aborted" /\ r2 = "committed")
        \\              /\ ~(r4 = "aborted" /\ r3 = "committed")
        \\Next ==
        \\  \/ (r1 = "working" /\ r1' = "prepared" /\ UNCHANGED <<r2, r3, r4>>)
        \\  \/ (r2 = "working" /\ r2' = "prepared" /\ UNCHANGED <<r1, r3, r4>>)
        \\  \/ (r1 = "prepared" /\ r1' = "committed" /\ UNCHANGED <<r2, r3, r4>>)
        \\  \/ (r2 = "working" /\ r2' = "aborted" /\ UNCHANGED <<r1, r3, r4>>)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Consistent\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(buggy_tc_tla, cfg, .auto);
    try expect_metal_matches_sim(buggy_tc_tla, cfg, .hash);
}

test "gpu_metal: Critical #2 conflicting writes and unassigned next-reads bail matching gpu_sim" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    const repro1_tla =
        \\---- MODULE Crit2Repro1 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (x' = 1 /\ UNCHANGED x /\ y' = 1) \/ (x' = 0 /\ y' = 0)
        \\NoY1 == y /= 1
        \\====
    ;
    const repro1_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NoY1\nCHECK_DEADLOCK FALSE\n";

    const repro2_tla =
        \\---- MODULE Crit2Repro2 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (x' = 1 /\ x' = 2 /\ y' = y)
        \\     \/ (x' = 1 /\ UNCHANGED x /\ y' = y)
        \\     \/ (x < 2 /\ x' = x + 1 /\ y' = y)
        \\====
    ;
    const repro2_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    const repro3_tla =
        \\---- MODULE Crit2Repro3 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (y' = x' /\ x' = 1) \/ (x' = 0 /\ y' = 0)
        \\Inv == (x = 1 => y = 1)
        \\====
    ;
    const repro3_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\nCHECK_DEADLOCK FALSE\n";

    // VM interpreter (`vm_exec_action`) versions: dynamic loop + jump forces VM path.
    const vm_repro1_tla =
        \\---- MODULE Crit2VmRepro1 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 1
        \\Next == ((\A i \in 0..y : i >= 0) /\ x' = (IF y = 1 THEN 1 ELSE 0)
        \\          /\ UNCHANGED x /\ y' = 2)
        \\     \/ (x' = 0 /\ y' = 1)
        \\NoY2 == y /= 2
        \\====
    ;
    const vm_repro1_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK NoY2\nCHECK_DEADLOCK FALSE\n";
    const vm_repro3_tla =
        \\---- MODULE Crit2VmRepro3 ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 1
        \\Next == ((\A i \in 0..y : i >= 0) /\ y' = (IF y = 1 THEN x' ELSE 1) /\ x' = 1)
        \\     \/ (x' = 0 /\ y' = 1)
        \\Inv == (x = 1 => y = 1)
        \\====
    ;

    // Function `.next` read before assignment must bail (both direct and VM).
    const fcn_next_tla =
        \\---- MODULE Crit2FcnNext ----
        \\EXTENDS Naturals
        \\VARIABLES f, y
        \\TypeOK == f \in [1..2 -> 0..2] /\ y \in 0..2
        \\Init == f = [i \in 1..2 |-> 0] /\ y = 0
        \\Next == (y' = f'[1] /\ f' = [i \in 1..2 |-> 1]) \/ (f' = f /\ y' = y)
        \\Inv == (f[1] = 1 => y = 1)
        \\====
    ;

    // Wide-word (`w128`) conflicting write must also bail cleanly.
    const wide_conflict_tla =
        \\---- MODULE Crit2Wide ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c, d, e, f, g
        \\TypeOK == /\ a \in 0..1023 /\ b \in 0..1023 /\ c \in 0..1023
        \\          /\ d \in 0..1023 /\ e \in 0..1023 /\ f \in 0..1023 /\ g \in 0..1023
        \\Init == a = 0 /\ b = 0 /\ c = 0 /\ d = 0 /\ e = 0 /\ f = 0 /\ g = 0
        \\Next == (a' = 1 /\ UNCHANGED a /\ UNCHANGED <<b, c, d, e, f, g>>)
        \\     \/ UNCHANGED <<a, b, c, d, e, f, g>>
        \\====
    ;
    const wide_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";

    // Repeated primed writes lower as guarded equality checks (`expected_distinct != null`);
    // unassigned `.next` reads still bail (`expected_distinct == null`).
    const specs = [_]struct { []const u8, []const u8, ?u64, bool }{
        .{ repro1_tla, repro1_cfg, 1, false },
        .{ repro2_tla, repro2_cfg, 3, false },
        .{ repro3_tla, repro3_cfg, null, false },
        .{ vm_repro1_tla, vm_repro1_cfg, null, true },
        .{ vm_repro3_tla, repro3_cfg, null, true },
        .{ fcn_next_tla, repro3_cfg, null, false },
    };
    for (specs) |spec| {
        for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
            var loaded: gpu_ir.LoadedEnv = undefined;
            try loaded.load_buffers(gpa, testing.io, spec[0], spec[1]);
            defer loaded.deinit(gpa);
            var diag: gpu_ir.LowerDiag = .{};
            var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
            defer prog.deinit(gpa);
            if (spec[3]) {
                const src = try gpu_msl.emit_kernel_mode(gpa, &prog, .msl, .hash);
                defer gpa.free(src);
                try testing.expect(std.mem.indexOf(u8, src, "void vm_exec_action(") != null);
            }
            const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
            const gpu = try run_metal_archive(gpa, &prog, .{
                .initial_table_pow2 = 8,
                .max_table_pow2 = max_metal_table_pow2,
                .visited_mode = pref,
            }, .none, null);
            try testing.expectEqual(sim.status, gpu.status);
            if (spec[2]) |want_distinct| {
                try testing.expectEqual(types.CheckStatus.ok, sim.status);
                try testing.expectEqual(want_distinct, sim.distinct);
                try testing.expectEqual(sim.distinct, gpu.distinct);
            } else {
                try testing.expectEqual(types.CheckStatus.runtime_error, sim.status);
                try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, sim.violation);
                try testing.expectEqual(sim.violation, gpu.violation);
            }
        }
    }

    // Synthetic overlapping-write IR tapes still trigger Metal `vm_write_mask`/`vm_write_range`
    // runtime conflict bails matching `gpu_sim`.
    {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, testing.io, repro1_tla, repro1_cfg);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var base = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer base.deinit(gpa);
        const f0: @FieldType(gpu_ir.GpuOp, "assign_field") = .{
            .offset = base.vars[0].offset,
            .width = @intCast(base.vars[0].width),
            .max_code = 2,
            .int_base = 0,
        };
        const f0_mask = gpu_ir.word_set_field(
            base.word_kind,
            gpu_ir.word_zero,
            f0.offset,
            f0.width,
            (@as(u64, 1) << @intCast(f0.width)) - 1,
        );
        const cases = [_][]const gpu_ir.GpuOp{
            &.{ .{ .push = 1 }, .{ .assign_field = f0 }, .{ .unchanged = f0_mask }, .emit_state },
            &.{
                .{ .push = 1 },          .{ .assign_field = f0 }, .{ .push = 2 },
                .{ .assign_field = f0 }, .emit_state,
            },
        };
        for (cases) |tape| {
            const acts = [_]gpu_ir.GpuAction{
                .{ .ops = .{ .start = 0, .len = @intCast(tape.len) }, .action_id = 0 },
            };
            var synth = base;
            synth.ops = tape;
            synth.actions = &acts;
            synth.delta_rules = &.{};
            synth.bit_rules = &.{};
            synth.invariants = &.{};
            synth.action_inv_indices = &.{};
            synth.constraints = null;
            synth.constraints_fast = null;
            synth.state_domain = null;
            for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
                const sim = try gpu_sim.run_sim(gpa, &synth, .{ .visited_mode = pref });
                const gpu = try run_metal_archive(gpa, &synth, .{
                    .initial_table_pow2 = 8,
                    .max_table_pow2 = max_metal_table_pow2,
                    .visited_mode = pref,
                }, .none, null);
                try testing.expectEqual(types.CheckStatus.runtime_error, sim.status);
                try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, sim.violation);
                try testing.expectEqual(sim.status, gpu.status);
                try testing.expectEqual(sim.violation, gpu.violation);
            }
        }
    }
    try expect_metal_matches_sim(wide_conflict_tla, wide_cfg, .hash);

    // Consistent re-assignment (`x' = 1 /\ x' = 1` and `x = 1 /\ x' = 1 /\ UNCHANGED x`) must
    // still succeed cleanly on Metal without false bails.
    const consistent_tla =
        \\---- MODULE Crit2Consistent ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next == (x = 0 /\ x' = 1 /\ x' = 1 /\ y' = 1)
        \\     \/ (x = 1 /\ x' = 1 /\ UNCHANGED x /\ y' = 2)
        \\     \/ (x = 1 /\ y = 2 /\ UNCHANGED <<x, y>>)
        \\====
    ;
    try expect_metal_matches_sim(consistent_tla, repro2_cfg, .auto);
    try expect_metal_matches_sim(consistent_tla, repro2_cfg, .hash);
}

test "gpu_metal: Moderate #2 indirect BFS counts final-wave distinct states on violation exit" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const mod2_tla =
        \\---- MODULE Mod2ViolTest ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\TypeOK == x \in 0..2 /\ y \in 0..10
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x = 0 /\ x' = 1 /\ y' = 0)
        \\  \/ (x = 0 /\ x' = 2 /\ y' = 0)
        \\  \/ (x = 1 /\ y < 5 /\ x' = 1 /\ y' = y + 1)
        \\====
    ;
    const mod2_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    for ([_]gpu_sim.VisitedPref{ .auto, .hash }) |pref| {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, testing.io, mod2_tla, mod2_cfg);
        defer loaded.deinit(gpa);
        var diag: gpu_ir.LowerDiag = .{};
        var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
        defer prog.deinit(gpa);
        const sim = try gpu_sim.run_sim(gpa, &prog, .{ .visited_mode = pref });
        const gpu = try run_metal_archive(gpa, &prog, .{
            .initial_table_pow2 = 8,
            .max_table_pow2 = max_metal_table_pow2,
            .visited_mode = pref,
        }, .none, null);
        try testing.expectEqual(types.CheckStatus.deadlock, sim.status);
        try testing.expectEqual(@as(u64, 4), sim.distinct);
        try testing.expectEqual(sim.status, gpu.status);
        try testing.expectEqual(sim.distinct, gpu.distinct);
        try testing.expectEqual(sim.depth, gpu.depth);
    }
}

test "gpu_metal: quotient_u32 bijective mix, GPU rehash_table growth, and hw_profile" {
    const testing = std.testing;
    // Exhaustive bijectivity of quotient_mix on 10-bit domain (2^10 = 1024 keys).
    var seen: [1024]bool = @splat(false);
    for (0..1024) |x| {
        const y = gpu_ir.quotient_mix(10, @intCast(x));
        try testing.expect(y < 1024);
        try testing.expect(!seen[@intCast(y)]);
        seen[@intCast(y)] = true;
    }
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const hw = mabi.hw_profile();
    try testing.expect(hw.recommended_working_set > 0);
    try testing.expect(hw.max_table_pow2_4b >= 27);

    // 34-bit w64 model (>28b -> quotient_u32), starts at 2^12=4096 slots and explores 5,000
    // states so GPU rehash_table executes at least once and matches CPU sim exactly.
    const quot_grow_tla =
        \\---- MODULE QuotGrow ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, c
        \\TypeOK == a \in 0..99 /\ b \in 0..49 /\ c \in 0..16777215
        \\Init == a = 0 /\ b = 0 /\ c = 0
        \\Next == (a < 99 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
        \\     \/ (b < 49 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
        \\====
    ;
    const quot_grow_cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    try expect_metal_matches_sim(quot_grow_tla, quot_grow_cfg, .auto);
    const gpa = testing.allocator;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, quot_grow_tla, quot_grow_cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(gpu_ir.WordKind.w64, prog.word_kind);
    try testing.expectEqual(
        gpu_ir.VisitedMode.quotient_u32,
        gpu_ir.select_visited_mode_msl(&prog, false, true, 28),
    );
    const gpu = try run_metal_archive(gpa, &prog, .{
        .initial_table_pow2 = 12,
        .max_table_pow2 = 24,
        .visited_mode = .auto,
    }, .none, null);
    try testing.expectEqual(@as(u64, 5000), gpu.distinct);
    try testing.expect(gpu.table_resizes >= 1);
}

test "gpu_metal: fresh shared buffers are zero-filled and wide batch matches gpu_sim under stress" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const cut = std.mem.lastIndexOf(u8, test_wide50_tla, "====").?;
    const wide_viol_tla = try std.fmt.allocPrint(
        gpa,
        "{s}Safe == a + b < 15\n====\n",
        .{test_wide50_tla[0..cut]},
    );
    defer gpa.free(wide_viol_tla);
    try expect_metal_matches_sim(
        wide_viol_tla,
        "INIT Init\nNEXT Next\nINVARIANTS TypeOK Safe\nCHECK_DEADLOCK FALSE\n",
        .hash,
    );
    const trivial_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void bfs_step(device uint* p [[buffer(0)]]) { p[0] = 0u; }
        \\
    ;
    const ctx = try create_metal_ctx(gpa, trivial_msl, .none, null);
    defer MetalBridge.ttla_metal_destroy(ctx);
    for ([_]usize{ 4096, 4 * 1024 * 1024 }) |sz| {
        const b = try MetalBuffers.alloc_one(ctx, sz);
        defer MetalBridge.ttla_metal_buf_free(b);
        for (buf_as([*]const u8, b)[0..sz]) |v| try testing.expectEqual(@as(u8, 0), v);
    }
}
