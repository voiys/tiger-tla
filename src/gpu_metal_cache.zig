//! MTLBinaryArchive pipeline cache keying and Metal context creation.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const mabi = @import("gpu_metal_abi.zig");

const CacheStatus = mabi.CacheStatus;
const MetalBridge = mabi.MetalBridge;
const MetalCtx = mabi.MetalCtx;
const MetalError = mabi.MetalError;
const device_name = mabi.device_name;
const is_supported_platform = mabi.is_supported_platform;

// =========================================================================
// MTLBinaryArchive Pipeline Cache Keying (compiled shader binaries ONLY)
// =========================================================================

/// Bumped whenever the archive contents or host ABI change incompatibly.
pub const cache_version_tag = "ttla-metal-v5";

/// Environment inputs for the archive location (injected so tests stay hermetic).
pub const CacheEnv = struct {
    xdg_cache_home: ?[]const u8 = null,
    home: ?[]const u8 = null,
    no_cache: ?[]const u8 = null,
};

/// Reads process environment variables; compiled to `null` off the Metal platform.
pub const EnvBridge = if (is_supported_platform) struct {
    pub fn get(name: [*:0]const u8) ?[]const u8 {
        assert(is_supported_platform);
        const raw = std.c.getenv(name) orelse return null;
        const val = std.mem.span(raw);
        assert(val.len < std.math.maxInt(u32));
        return val;
    }
} else struct {
    pub fn get(name: [*:0]const u8) ?[]const u8 {
        assert(!is_supported_platform);
        assert(std.mem.span(name).len > 0);
        return null;
    }
};

pub fn env_flag_set(val: ?[]const u8) bool {
    const v = val orelse return false;
    assert(v.len < std.math.maxInt(u32));
    return v.len > 0 and !std.mem.eql(u8, v, "0");
}

pub fn cache_key_hex_ext(
    src: []const u8,
    dev_name: []const u8,
    extra: ?[]const u8,
    version_tag: []const u8,
) [64]u8 {
    assert(src.len > 0);
    assert(dev_name.len < 4096);
    var hasher = std.crypto.hash.Blake3.init(.{});
    hasher.update(src);
    hasher.update(&.{0});
    hasher.update(dev_name);
    hasher.update(&.{0});
    if (extra) |ex| {
        hasher.update(ex);
        hasher.update(&.{0});
    }
    hasher.update(version_tag);
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

/// `BLAKE3(msl_source || 0 || device_name || 0 || cache_version_tag)` as lowercase hex.
pub fn cache_key_hex(msl_source: []const u8, dev_name: []const u8) [64]u8 {
    assert(msl_source.len > 0);
    assert(dev_name.len < 4096);
    return cache_key_hex_ext(msl_source, dev_name, null, cache_version_tag);
}

pub fn resolve_cache_path_ext(
    buf: []u8,
    env: CacheEnv,
    key_hex: []const u8,
    sub_dir: []const u8,
    ext: []const u8,
) error{NameTooLong}!?[:0]const u8 {
    assert(buf.len >= 128);
    assert(key_hex.len == 64);
    if (env_flag_set(env.no_cache)) return null;
    const xdg = env.xdg_cache_home orelse "";
    const home = env.home orelse "";
    const base, const pfx = if (xdg.len > 0 and xdg[0] == '/')
        .{ xdg, "" }
    else if (home.len > 0)
        .{ home, ".cache/" }
    else
        return null;
    return std.fmt.bufPrintSentinel(
        buf,
        "{s}/{s}{s}/{s}{s}",
        .{ base, pfx, sub_dir, key_hex, ext },
        0,
    ) catch error.NameTooLong;
}

/// Resolves `$XDG_CACHE_HOME/ttla/metal/<key>.metalarchive` (fallback `$HOME/.cache/...`).
/// Returns null when `TTLA_NO_GPU_CACHE` is set or no cache base directory exists.
pub fn resolve_archive_path(
    buf: []u8,
    env: CacheEnv,
    key_hex: []const u8,
) error{NameTooLong}!?[:0]const u8 {
    assert(buf.len >= 128);
    assert(key_hex.len == 64);
    return resolve_cache_path_ext(buf, env, key_hex, "ttla/metal", ".metalarchive");
}

fn archive_path_for(buf: []u8, msl_source: []const u8) ?[:0]const u8 {
    assert(buf.len >= 128);
    assert(msl_source.len > 0);
    const env: CacheEnv = .{
        .xdg_cache_home = EnvBridge.get("XDG_CACHE_HOME"),
        .home = EnvBridge.get("HOME"),
        .no_cache = EnvBridge.get("TTLA_NO_GPU_CACHE"),
    };
    var name_buf: [256]u8 = @splat(0);
    const dev = device_name(&name_buf) orelse "unknown-metal-device";
    const key = cache_key_hex(msl_source, dev);
    return resolve_archive_path(buf, env, &key) catch {
        std.debug.print("ttla-metal: warning: GPU cache path too long; cache disabled\n", .{});
        return null;
    };
}

pub fn cache_status_of(ctx: *const MetalCtx) CacheStatus {
    const raw = MetalBridge.ttla_metal_cache_status(ctx);
    assert(raw >= 0);
    assert(raw <= @backingInt(CacheStatus.write_failed));
    return @fromBackingInt(@intCast(raw));
}

/// Where the MTLBinaryArchive lives: resolved from the environment, disabled, or explicit.
pub const ArchiveSel = union(enum) {
    from_env,
    none,
    path: [:0]const u8,
};

pub fn create_metal_ctx(
    gpa: Allocator,
    msl_src: []const u8,
    sel: ArchiveSel,
    err_out: ?*[]u8,
) MetalError!*MetalCtx {
    assert(msl_src.len > 0);
    assert(is_supported_platform);
    var path_buf: [4096]u8 = undefined;
    const archive: ?[:0]const u8 = switch (sel) {
        .from_env => archive_path_for(&path_buf, msl_src),
        .none => null,
        .path => |p| p,
    };
    var err_buf: [512]u8 = @splat(0);
    var ctx_opt: ?*MetalCtx = null;
    const rc = MetalBridge.ttla_metal_create(
        gpa,
        msl_src.ptr,
        msl_src.len,
        "bfs_step",
        if (archive) |a| a.ptr else null,
        &err_buf,
        err_buf.len,
        &ctx_opt,
    );
    if (rc != 0 or ctx_opt == null) {
        const len = std.mem.indexOfScalar(u8, &err_buf, 0) orelse err_buf.len;
        if (err_out) |eo| {
            eo.* = try gpa.dupe(u8, err_buf[0..len]);
        } else {
            const stage = if (rc == -4) "pipeline creation" else "MSL compile";
            std.debug.print("ttla-metal: {s} failed (rc={d}): {s}\n", .{
                stage,
                rc,
                err_buf[0..len],
            });
        }
        return error.MetalCompileFailed;
    }
    const status = cache_status_of(ctx_opt.?);
    if (status == .write_failed) {
        std.debug.print("ttla-metal: warning: could not write MTLBinaryArchive {s}\n", .{
            archive orelse "",
        });
    }
    if (env_flag_set(EnvBridge.get("TTLA_METAL_VERBOSE"))) {
        std.debug.print("ttla-metal: cache={s}\n", .{@tagName(status)});
    }
    return ctx_opt.?;
}
