//! AMD ROCm/HIP Runtime Host Driver (`gpu_hip.zig`).
//!
//! Pure-Zig `std.DynLib` driver comptime-gated to Linux glibc non-WASM (zero link-time ROCm
//! dependency). macOS, Windows, musl, and WASM builds compile cleanly with zero HIP deps.

const std = @import("std");
const gpu_ir = @import("gpu_ir.zig");
const gpu_msl = @import("gpu_msl.zig");
const gpu_sim = @import("gpu_sim.zig");
const habi = @import("gpu_hip_abi.zig");
const hbufs = @import("gpu_hip_bufs.zig");
const hcache = @import("gpu_hip_cache.zig");
const hrun = @import("gpu_hip_run.zig");
const htrace = @import("gpu_hip_trace.zig");

pub const is_supported_platform = habi.is_supported_platform;
pub const is_available = habi.is_available;
pub const max_hip_table_pow2 = hbufs.max_hip_table_pow2;
pub const run_hip = hrun.run_hip;
pub const reconstruct_witness_words = htrace.reconstruct_witness_words;

test "gpu_hip: platform gate and HSACO cache key/path resolution" {
    const testing = std.testing;
    if (comptime !is_supported_platform) try testing.expect(!is_available());
    const k1 = hcache.cache_key_hex("kernel_a", "Radeon 8060S", "gfx1151");
    const k2 = hcache.cache_key_hex("kernel_a", "Radeon 8060S", "gfx1151");
    const ka = hcache.cache_key_hex("kernel_a", "Radeon 8060S", "gfx1100");
    try testing.expectEqualSlices(u8, &k1, &k2);
    try testing.expect(!std.mem.eql(u8, &k1, &ka));
    var buf: [512]u8 = undefined;
    const xdg_opt = try hcache.resolve_cache_path(
        &buf,
        .{ .xdg_cache_home = "/x", .home = "/h" },
        &k1,
    );
    const xdg = xdg_opt.?;
    try testing.expect(std.mem.startsWith(u8, xdg, "/x/ttla/hip/"));
    try testing.expect(std.mem.endsWith(u8, xdg, ".hsaco"));
    const dis = try hcache.resolve_cache_path(&buf, .{ .home = "/h", .no_cache = "1" }, &k1);
    try testing.expect(dis == null);
}

test "gpu_hip: live ROCm/HIP modes, violations, rerun trace, and HSACO cache" {
    if (comptime !is_supported_platform) return error.SkipZigTest;
    if (!is_available()) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    const specs = [_]struct { tla: []const u8, cfg: []const u8, pref: gpu_sim.VisitedPref }{
        .{
            .tla = "---- MODULE HG3 ----\nEXTENDS Naturals\nVARIABLES a,b,c\n" ++
                "TypeOK == a \\in 0..15 /\\ b \\in 0..15 /\\ c \\in 0..15\n" ++
                "Init == a=0 /\\ b=0 /\\ c=0\n" ++
                "Next == (a<15 /\\ a'=a+1 /\\ b'=b /\\ c'=c) \\/ " ++
                "(b<15 /\\ b'=b+1 /\\ a'=a /\\ c'=c) \\/ (c<15 /\\ c'=c+1 /\\ a'=a /\\ b'=b)\n====",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n",
            .pref = .auto,
        },
        .{
            .tla = "---- MODULE HG3H ----\nEXTENDS Naturals\nVARIABLES a,b,c\n" ++
                "TypeOK == a \\in 0..15 /\\ b \\in 0..15 /\\ c \\in 0..15\n" ++
                "Init == a=0 /\\ b=0 /\\ c=0\n" ++
                "Next == (a<15 /\\ a'=a+1 /\\ b'=b /\\ c'=c) \\/ " ++
                "(b<15 /\\ b'=b+1 /\\ a'=a /\\ c'=c)\n====",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n",
            .pref = .hash,
        },
        .{
            .tla = "---- MODULE HQ50 ----\nEXTENDS Naturals\nVARIABLES a,b,c,d,e\n" ++
                "TypeOK == a \\in 0..1023 /\\ b \\in 0..1023 /\\ c \\in 0..1023 " ++
                "/\\ d \\in 0..1023 /\\ e \\in 0..1023\n" ++
                "Init == a=0 /\\ b=0 /\\ c=0 /\\ d=0 /\\ e=0\n" ++
                "Next == (a<63 /\\ a'=a+1 /\\ UNCHANGED <<b,c,d,e>>) \\/ " ++
                "(b<63 /\\ b'=b+1 /\\ UNCHANGED <<a,c,d,e>>)\n====",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n",
            .pref = .auto,
        },
        .{
            .tla = "---- MODULE HW128 ----\nEXTENDS Naturals\nVARIABLES a,b,c,d,e,f,g\n" ++
                "TypeOK == a \\in 0..1023 /\\ b \\in 0..1023 /\\ c \\in 0..1023 " ++
                "/\\ d \\in 0..1023 /\\ e \\in 0..1023 /\\ f \\in 0..1023 /\\ g \\in 0..1023\n" ++
                "Init == a=0 /\\ b=0 /\\ c=0 /\\ d=0 /\\ e=0 /\\ f=0 /\\ g=0\n" ++
                "Next == (a<31 /\\ a'=a+1 /\\ UNCHANGED <<b,c,d,e,f,g>>) \\/ " ++
                "(b<31 /\\ b'=b+1 /\\ UNCHANGED <<a,c,d,e,f,g>>)\n====",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n",
            .pref = .hash,
        },
        .{
            .tla = "---- MODULE HDL ----\nEXTENDS Naturals\nVARIABLE x\n" ++
                "TypeOK == x \\in 0..4\nInit == x=0\nNext == x<4 /\\ x'=x+1\n====",
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
            .pref = .auto,
        },
    };
    for (specs) |s| {
        var ld: gpu_ir.LoadedEnv = undefined;
        try ld.load_buffers(gpa, testing.io, s.tla, s.cfg);
        defer ld.deinit(gpa);
        var dg: gpu_ir.LowerDiag = .{};
        var p = try gpu_ir.lower_env(gpa, &ld.env, .{}, &dg);
        defer p.deinit(gpa);
        const sim = try gpu_sim.run_sim(gpa, &p, .{ .visited_mode = s.pref });
        const gpu = try hrun.run_hip_cached(gpa, &p, .{
            .initial_table_pow2 = 8,
            .max_table_pow2 = max_hip_table_pow2,
            .visited_mode = s.pref,
        }, .none, null);
        try testing.expectEqual(sim.status, gpu.status);
        try testing.expectEqual(sim.violation, gpu.violation);
        try testing.expectEqual(sim.depth, gpu.depth);
        if (sim.status == .ok) {
            try testing.expectEqual(sim.distinct, gpu.distinct);
            try testing.expectEqual(sim.generated, gpu.generated);
        } else {
            try testing.expect(gpu.violation_state != null);
        }
    }

    const inv_tla =
        "---- MODULE HInv ----\nEXTENDS Naturals\nVARIABLE x\n" ++
        "TypeOK == x \\in 0..7\nInit == x=0\nNext == x'= (x+1)%8\nBad == x # 5\n====";
    const inv_cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Bad\nCHECK_DEADLOCK FALSE\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, testing.io, inv_tla, inv_cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const r = try hrun.run_hip_cached(gpa, &prog, .{
        .initial_table_pow2 = 8,
        .max_table_pow2 = max_hip_table_pow2,
    }, .none, null);
    try testing.expectEqual(gpu_sim.GpuViolationKind.invariant, r.violation);
    const words = (try reconstruct_witness_words(gpa, &prog, .{
        .initial_table_pow2 = 8,
        .max_table_pow2 = max_hip_table_pow2,
    }, &r)) orelse return error.TestUnexpectedResult;
    defer gpa.free(words);
    try testing.expectEqual(@as(usize, 6), words.len);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const cpath = try std.fmt.bufPrintSentinel(
        &pbuf,
        ".zig-cache/tmp/{s}/h/k.hsaco",
        .{&tmp.sub_path},
        0,
    );
    const ksrc = try gpu_msl.emit_kernel(gpa, &prog, .cuda);
    defer gpa.free(ksrc);
    const hw = habi.hw_profile();
    const arch = habi.gcn_arch_slice(&hw);
    var c1 = try hcache.create_hip_ctx(gpa, ksrc, arch, .{ .path = cpath }, false, null);
    defer habi.ctx_destroy(&c1);
    try testing.expectEqual(habi.CacheStatus.written, c1.cache_status);
    var c2 = try hcache.create_hip_ctx(gpa, ksrc, arch, .{ .path = cpath }, false, null);
    defer habi.ctx_destroy(&c2);
    try testing.expectEqual(habi.CacheStatus.hit, c2.cache_status);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "h/k.hsaco", .data = "corrupt" });
    var c3 = try hcache.create_hip_ctx(gpa, ksrc, arch, .{ .path = cpath }, false, null);
    defer habi.ctx_destroy(&c3);
    try testing.expectEqual(habi.CacheStatus.rebuilt, c3.cache_status);
}
