//! Metal C ABI: opaque handles, `extern struct` argument blocks, and the `MetalBridge`
//! extern declarations (with their non-macOS stubs), kept verbatim from the host driver.

const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

pub const is_supported_platform: bool = build_options.enable_metal and
    builtin.target.os.tag == .macos and builtin.target.cpu.arch != .wasm32;

pub const MetalError = error{
    MetalUnavailable,
    MetalCompileFailed,
    MetalDispatchFailed,
    OutOfMemory,
};

pub const MetalCtx = opaque {};
pub const MetalBuf = opaque {};

const BfsParamsC = extern struct {
    frontier_in_len: u32,
    frontier_out_cap: u32,
    table_mask: u32,
    check_deadlock: u32,
    max_probe: u32,
    _pad0: u32 = 0,
};

pub const WaveArgsC = extern struct {
    params: BfsParamsC,
    frontier_in: *MetalBuf,
    frontier_out: *MetalBuf,
    out_count: *MetalBuf,
    generated_count: *MetalBuf,
    violation_flag: *MetalBuf,
    violation_out: *MetalBuf,
    visited_primary: *MetalBuf,
    visited_slots: *MetalBuf,
    threadgroup_size: u32 = 0,
    frontier_in_offset: u64 = 0,
};

const CommitParamsC = extern struct {
    active_len: u32,
    frontier_out_cap: u32,
    table_mask: u32,
    max_probe: u32,
    use_active: u32,
    _pad0: u32 = 0,
};

pub const CommitArgsC = extern struct {
    params: CommitParamsC,
    cand: *MetalBuf,
    cand_slot: *MetalBuf,
    active_in: *MetalBuf,
    active_out: *MetalBuf,
    residual_count: *MetalBuf,
    frontier_out: *MetalBuf,
    out_count: *MetalBuf,
    violation_flag: *MetalBuf,
    violation_out: *MetalBuf,
    visited_primary: *MetalBuf,
    visited_slots: *MetalBuf,
    threadgroup_size: u32 = 0,
};

pub const CommitIndirectStateC = extern struct {
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
    active_len: u32,
    use_active: u32,
    rounds_done: u32,
    tg_size: u32,
    _pad0: u32 = 0,
};

pub const BfsIndirectStateC = extern struct {
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
    frontier_in_len: u32,
    waves_done: u32,
    peak_frontier: u32,
    tg_size: u32,
    grow_thresh: u32,
    table_grow_lo: u32,
    table_grow_hi: u32,
    distinct_lo: u32,
    distinct_hi: u32,
};

const RehashParamsC = extern struct {
    old_cap: u32,
    new_mask: u32,
    max_probe: u32,
    _pad0: u32 = 0,
};

pub const RehashArgsC = extern struct {
    params: RehashParamsC,
    old_primary: *MetalBuf,
    old_slots: *MetalBuf,
    new_primary: *MetalBuf,
    new_slots: *MetalBuf,
    counters: *MetalBuf,
    empty_byte: u32,
};

pub const HwProfileC = extern struct {
    apple_family: u32 = 0,
    has_unified_memory: u32 = 0,
    max_table_pow2_4b: u32 = 27,
    max_table_pow2_wide: u32 = 27,
    recommended_working_set: u64 = 0,
    max_buffer_length: u64 = 0,
};

pub const MetalProfileC = extern struct {
    compile_ns: u64 = 0,
    fill_gpu_ns: u64 = 0,
    bfs_gpu_ns: u64 = 0,
    commit_gpu_ns: u64 = 0,
    rehash_gpu_ns: u64 = 0,
    trace_gpu_ns: u64 = 0,
    fill_calls: u32 = 0,
    bfs_calls: u32 = 0,
    commit_calls: u32 = 0,
    rehash_calls: u32 = 0,
    trace_calls: u32 = 0,
    _pad0: u32 = 0,
};

/// Mirrors `ttla_metal_cache_status_t` in `include/ttla_metal.h`.
pub const CacheStatus = enum(c_int) {
    disabled = 0,
    hit = 1,
    written = 2,
    rebuilt = 3,
    write_failed = 4,
    _,
};

pub const MetalBridge = if (is_supported_platform) struct {
    pub extern fn ttla_metal_is_available() c_int;
    pub extern fn ttla_metal_device_name(buf: [*]u8, cap: usize) c_int;
    pub extern fn ttla_metal_hw_profile(out: *HwProfileC) c_int;
    pub extern fn ttla_metal_get_profile(ctx: *const MetalCtx, out: *MetalProfileC) void;
    pub extern fn ttla_metal_reset_profile(ctx: *MetalCtx) void;
    pub extern fn ttla_metal_create(
        msl_source: [*]const u8,
        msl_len: usize,
        kernel_name: [*:0]const u8,
        archive_path: ?[*:0]const u8,
        err_buf: [*]u8,
        err_cap: usize,
        out_ctx: *?*MetalCtx,
    ) c_int;
    pub extern fn ttla_metal_cache_status(ctx: *const MetalCtx) c_int;
    pub extern fn ttla_metal_destroy(ctx: *MetalCtx) void;
    pub extern fn ttla_metal_alloc_shared(
        ctx: *MetalCtx,
        byte_len: usize,
        out_buf: *?*MetalBuf,
    ) c_int;
    pub extern fn ttla_metal_buf_contents(buf: *MetalBuf) ?*anyopaque;
    pub extern fn ttla_metal_buf_free(buf: *MetalBuf) void;
    pub extern fn ttla_metal_dispatch_wave(ctx: *MetalCtx, args: *const WaveArgsC) c_int;
    pub extern fn ttla_metal_bfs_batch(
        ctx: *MetalCtx,
        args: *const WaveArgsC,
        indirect_buf: *MetalBuf,
        max_waves: u32,
    ) c_int;
    pub extern fn ttla_metal_commit_batch(
        ctx: *MetalCtx,
        args: *const CommitArgsC,
        indirect_buf: *MetalBuf,
        max_rounds: u32,
    ) c_int;
    pub extern fn ttla_metal_fill(ctx: *MetalCtx, buf: *MetalBuf, byte: u32) c_int;
    pub extern fn ttla_metal_rehash(ctx: *MetalCtx, args: *const RehashArgsC) c_int;
} else struct {
    pub fn ttla_metal_is_available() c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 0;
    }
    pub fn ttla_metal_device_name(_: [*]u8, _: usize) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_hw_profile(out: *HwProfileC) c_int {
        assert(!is_supported_platform);
        out.* = .{};
        return 1;
    }
    pub fn ttla_metal_get_profile(_: *const MetalCtx, out: *MetalProfileC) void {
        assert(!is_supported_platform);
        out.* = .{};
    }
    pub fn ttla_metal_reset_profile(_: *MetalCtx) void {
        assert(!is_supported_platform);
    }
    pub fn ttla_metal_create(
        _: [*]const u8,
        _: usize,
        _: [*:0]const u8,
        _: ?[*:0]const u8,
        _: [*]u8,
        _: usize,
        _: *?*MetalCtx,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_cache_status(_: *const MetalCtx) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 0;
    }
    pub fn ttla_metal_destroy(_: *MetalCtx) void {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
    }
    pub fn ttla_metal_alloc_shared(_: *MetalCtx, _: usize, _: *?*MetalBuf) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_buf_contents(_: *MetalBuf) ?*anyopaque {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return null;
    }
    pub fn ttla_metal_buf_free(_: *MetalBuf) void {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
    }
    pub fn ttla_metal_dispatch_wave(_: *MetalCtx, _: *const WaveArgsC) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_bfs_batch(
        _: *MetalCtx,
        _: *const WaveArgsC,
        _: *MetalBuf,
        _: u32,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_commit_batch(
        _: *MetalCtx,
        _: *const CommitArgsC,
        _: *MetalBuf,
        _: u32,
    ) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_fill(_: *MetalCtx, _: *MetalBuf, _: u32) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
    pub fn ttla_metal_rehash(_: *MetalCtx, _: *const RehashArgsC) c_int {
        assert(!is_supported_platform);
        assert(!build_options.enable_metal or builtin.target.os.tag != .macos);
        return 1;
    }
};

pub fn is_available() bool {
    const plat_ok = build_options.enable_metal and builtin.target.os.tag == .macos and
        builtin.target.cpu.arch != .wasm32;
    assert(is_supported_platform == plat_ok);
    if (comptime !is_supported_platform) {
        assert(!is_supported_platform);
        return false;
    }
    return MetalBridge.ttla_metal_is_available() != 0;
}

pub fn device_name(buf: []u8) ?[]const u8 {
    assert(buf.len > 0);
    if (comptime !is_supported_platform) {
        assert(!is_supported_platform);
        return null;
    }
    if (MetalBridge.ttla_metal_device_name(buf.ptr, buf.len) != 0) return null;
    const len = std.mem.indexOfScalar(u8, buf, 0) orelse buf.len;
    return buf[0..len];
}

pub fn hw_profile() HwProfileC {
    var prof: HwProfileC = .{};
    if (comptime !is_supported_platform) return prof;
    if (MetalBridge.ttla_metal_hw_profile(&prof) != 0) return .{};
    assert(prof.max_table_pow2_4b >= 27);
    assert(prof.max_table_pow2_4b <= 29);
    return prof;
}
