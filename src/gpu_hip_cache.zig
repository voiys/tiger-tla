//! Pure-Zig HIPRTC compiler, atomic HSACO disk cache, and `HipCtx` creation.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const habi = @import("gpu_hip_abi.zig");
const mcache = @import("gpu_metal_cache.zig");
const mem_util = @import("mem_util.zig");

const CacheStatus = habi.CacheStatus;
const HipCtx = habi.HipCtx;
const HipError = habi.HipError;
const HipFns = habi.HipFns;

pub const cache_version_tag = "ttla-hip-v1";
pub const CacheEnv = mcache.CacheEnv;
pub const env_flag_set = mcache.env_flag_set;

pub const EnvBridge = if (habi.is_supported_platform) struct {
    pub fn get(name: [*:0]const u8) ?[]const u8 {
        assert(habi.is_supported_platform);
        const raw = std.c.getenv(name) orelse return null;
        const val = std.mem.span(raw);
        assert(val.len < std.math.maxInt(u32));
        return val;
    }
} else struct {
    pub fn get(name: [*:0]const u8) ?[]const u8 {
        assert(!habi.is_supported_platform);
        assert(std.mem.span(name).len > 0);
        return null;
    }
};

pub fn cache_key_hex(src: []const u8, dev_name: []const u8, gcn_arch: []const u8) [64]u8 {
    assert(src.len > 0);
    assert(dev_name.len < 4096);
    return mcache.cache_key_hex_ext(src, dev_name, gcn_arch, cache_version_tag);
}

pub fn resolve_cache_path(
    buf: []u8,
    env: CacheEnv,
    key_hex: []const u8,
) error{NameTooLong}!?[:0]const u8 {
    assert(buf.len >= 128);
    assert(key_hex.len == 64);
    return mcache.resolve_cache_path_ext(buf, env, key_hex, "ttla/hip", ".hsaco");
}

fn cache_path_for(buf: []u8, src: []const u8, gcn_arch: []const u8) ?[:0]const u8 {
    assert(buf.len >= 128);
    assert(src.len > 0);
    const env: CacheEnv = .{
        .xdg_cache_home = EnvBridge.get("XDG_CACHE_HOME"),
        .home = EnvBridge.get("HOME"),
        .no_cache = EnvBridge.get("TTLA_NO_GPU_CACHE"),
    };
    var name_buf: [256]u8 = @splat(0);
    const dev = habi.device_name(&name_buf) orelse "unknown-hip-device";
    const key = cache_key_hex(src, dev, gcn_arch);
    return resolve_cache_path(buf, env, &key) catch {
        std.debug.print("ttla-hip: warning: GPU cache path too long; cache disabled\n", .{});
        return null;
    };
}

pub const CacheSel = union(enum) {
    from_env,
    none,
    path: [:0]const u8,
};

fn write_atomic_hsaco(
    gpa: Allocator,
    io: std.Io,
    path: []const u8,
    data: []const u8,
) error{OutOfMemory}!bool {
    assert(path.len > 0);
    assert(data.len > 0);
    const cwd = std.Io.Dir.cwd();
    if (std.fs.path.dirname(path)) |dir| {
        if (mem_util.ensure_dir_path(io, dir)) |_| {} else |_| return false;
    }
    const ts = std.Io.Timestamp.now(io, .awake).nanoseconds;
    const tmp = try std.fmt.allocPrint(gpa, "{s}.tmp.{d}", .{ path, ts });
    defer gpa.free(tmp);
    var file = cwd.createFile(io, tmp, .{ .truncate = true }) catch |err| switch (err) {
        else => return false,
    };
    file.writePositionalAll(io, data, 0) catch {
        file.close(io);
        cwd.deleteFile(io, tmp) catch {};
        return false;
    };
    file.close(io);
    std.Io.Dir.rename(cwd, tmp, cwd, path, io) catch {
        cwd.deleteFile(io, tmp) catch {};
        return false;
    };
    return true;
}

fn compile_hiprtc(
    gpa: Allocator,
    src: []const u8,
    gcn_arch: []const u8,
    err_out: ?*[]u8,
) HipError![]u8 {
    assert(src.len > 0);
    assert(habi.is_supported_platform);
    const f = habi.rtc_fns_or_null() orelse return error.HipCompileFailed;
    const src_z = try gpa.allocSentinel(u8, src.len, 0);
    defer gpa.free(src_z);
    @memcpy(src_z, src);
    var prog: ?*anyopaque = null;
    if (f.hiprtc_create_program(&prog, src_z.ptr, "ttla_bfs.hip", 0, null, null) != 0 or
        prog == null)
    {
        return error.HipCompileFailed;
    }
    defer _ = f.hiprtc_destroy_program(&prog);

    var arch_buf: [96]u8 = undefined;
    var opts_arr: [2][*:0]const u8 = undefined;
    var n_opts: c_int = 0;
    if (gcn_arch.len > 0) {
        if (std.fmt.bufPrintSentinel(&arch_buf, "--offload-arch={s}", .{gcn_arch}, 0)) |a| {
            opts_arr[@intCast(n_opts)] = a.ptr;
            n_opts += 1;
        } else |_| {}
    }
    opts_arr[@intCast(n_opts)] = "-O3";
    n_opts += 1;

    if (f.hiprtc_compile_program(prog, n_opts, &opts_arr) != 0) {
        var log_sz: usize = 0;
        if (f.hiprtc_get_program_log_size(prog, &log_sz) == 0 and log_sz > 1) {
            const log = try gpa.alloc(u8, log_sz);
            if (f.hiprtc_get_program_log(prog, log.ptr) == 0) {
                const len = std.mem.indexOfScalar(u8, log, 0) orelse log.len;
                if (err_out) |eo| {
                    eo.* = try gpa.dupe(u8, log[0..len]);
                } else {
                    std.debug.print("ttla-hip: HIPRTC error: {s}\n", .{log[0..len]});
                }
            }
            gpa.free(log);
        }
        return error.HipCompileFailed;
    }
    var code_sz: usize = 0;
    if (f.hiprtc_get_code_size(prog, &code_sz) != 0 or code_sz == 0) return error.HipCompileFailed;
    const code = try gpa.alloc(u8, code_sz);
    errdefer gpa.free(code);
    if (f.hiprtc_get_code(prog, code.ptr) != 0) return error.HipCompileFailed;
    return code;
}

fn load_or_compile_mod(
    gpa: Allocator,
    io: std.Io,
    f: *const HipFns,
    src: []const u8,
    gcn_arch: []const u8,
    cache_path: ?[]const u8,
    err_out: ?*[]u8,
    cstat_out: *CacheStatus,
) HipError!*anyopaque {
    assert(src.len > 0);
    var had_corrupt = false;
    cstat_out.* = .disabled;
    if (cache_path) |cp| {
        if (std.Io.Dir.cwd().readFileAlloc(io, cp, gpa, .limited(64 * 1024 * 1024))) |bytes| {
            defer gpa.free(bytes);
            var mod: ?*anyopaque = null;
            if (bytes.len > 0 and f.hip_module_load_data(&mod, bytes.ptr) == 0 and mod != null) {
                cstat_out.* = .hit;
                return mod.?;
            }
            had_corrupt = true;
        } else |_| {}
    }
    const code = try compile_hiprtc(gpa, src, gcn_arch, err_out);
    defer gpa.free(code);
    var mod: ?*anyopaque = null;
    if (f.hip_module_load_data(&mod, code.ptr) != 0 or mod == null) return error.HipCompileFailed;
    if (cache_path) |cp| {
        cstat_out.* = if (try write_atomic_hsaco(gpa, io, cp, code))
            (if (had_corrupt) .rebuilt else .written)
        else
            .write_failed;
    }
    assert(mod != null);
    return mod.?;
}

pub fn create_hip_ctx(
    gpa: Allocator,
    src: []const u8,
    gcn_arch: []const u8,
    sel: CacheSel,
    enable_profile: bool,
    err_out: ?*[]u8,
) HipError!HipCtx {
    assert(src.len > 0);
    const f = habi.fns_or_null() orelse return error.HipUnavailable;
    if (f.hip_set_device(0) != 0) return error.HipUnavailable;
    const io = std.Io.Threaded.global_single_threaded.io();
    const t0 = std.Io.Timestamp.now(io, .awake);

    var path_buf: [4096]u8 = undefined;
    const cache_path: ?[]const u8 = switch (sel) {
        .from_env => if (cache_path_for(&path_buf, src, gcn_arch)) |p| p else null,
        .none => null,
        .path => |p| p,
    };
    var cstat: CacheStatus = .disabled;
    const mod = try load_or_compile_mod(gpa, io, f, src, gcn_arch, cache_path, err_out, &cstat);
    errdefer _ = f.hip_module_unload(mod);

    var fn_bfs: ?*anyopaque = null;
    if (f.hip_module_get_function(&fn_bfs, mod, "bfs_step") != 0 or fn_bfs == null) {
        return error.HipCompileFailed;
    }
    var fn_seed: ?*anyopaque = null;
    _ = f.hip_module_get_function(&fn_seed, mod, "seed_visited");
    var fn_rehash: ?*anyopaque = null;
    _ = f.hip_module_get_function(&fn_rehash, mod, "rehash_table");

    var stream: ?*anyopaque = null;
    if (f.hip_stream_create(&stream) != 0 or stream == null) return error.HipCompileFailed;
    const compile_ns: u64 = @intCast(
        @max(t0.durationTo(std.Io.Timestamp.now(io, .awake)).toNanoseconds(), 0),
    );
    var ctx: HipCtx = .{
        .stream = stream,
        .mod = mod,
        .fn_bfs = fn_bfs,
        .fn_seed = fn_seed,
        .fn_rehash = fn_rehash,
        .cache_status = cstat,
        .profile_enabled = enable_profile,
        .prof = .{ .compile_ns = compile_ns },
    };
    if (enable_profile) {
        _ = f.hip_event_create(&ctx.ev_start);
        _ = f.hip_event_create(&ctx.ev_stop);
    }
    if (cstat == .write_failed) {
        std.debug.print("ttla-hip: warning: could not write HSACO cache\n", .{});
    }
    return ctx;
}
