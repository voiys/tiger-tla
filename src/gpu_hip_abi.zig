//! Pure-Zig dynamic AMD ROCm/HIP runtime & HIPRTC loader (`std.DynLib`, zero link-time deps).
//!
//! Comptime-gated to Linux glibc non-WASM (`is_supported_platform`). macOS, Windows, musl,
//! and WASM builds compile cleanly with zero dynamic-loading or ROCm references.

const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

pub const is_supported_platform: bool = build_options.enable_hip and
    builtin.target.os.tag == .linux and
    !builtin.target.abi.isMusl() and
    builtin.target.cpu.arch != .wasm32;

pub const HipError = error{
    HipUnavailable,
    HipCompileFailed,
    HipDispatchFailed,
    OutOfMemory,
};

pub const CacheStatus = enum(c_int) {
    disabled = 0,
    hit = 1,
    written = 2,
    rebuilt = 3,
    write_failed = 4,
    _,
};

pub const BfsParamsC = extern struct {
    frontier_in_len: u32,
    frontier_out_cap: u32,
    table_mask: u32,
    check_deadlock: u32,
    max_probe: u32,
    _pad0: u32 = 0,
};

pub const RehashParamsC = extern struct {
    old_cap: u32,
    new_mask: u32,
    max_probe: u32,
    _pad0: u32 = 0,
};

pub const HwProfileC = struct {
    compute_units: u32 = 1,
    warp_size: u32 = 32,
    is_integrated: u32 = 0,
    max_threads_per_block: u32 = 256,
    max_table_pow2_4b: u32 = 27,
    max_table_pow2_8b: u32 = 27,
    max_table_pow2_wide: u32 = 26,
    total_global_mem: u64 = 0,
    gcn_arch: [64]u8 = @splat(0),
};

pub const HipProfileC = struct {
    compile_ns: u64 = 0,
    fill_gpu_ns: u64 = 0,
    bfs_gpu_ns: u64 = 0,
    rehash_gpu_ns: u64 = 0,
    seed_gpu_ns: u64 = 0,
    fill_calls: u32 = 0,
    bfs_calls: u32 = 0,
    rehash_calls: u32 = 0,
    seed_calls: u32 = 0,
};

pub const HipBuf = struct {
    dev_ptr: ?*anyopaque = null,
    byte_len: usize = 0,
};

pub const HipCtx = struct {
    stream: ?*anyopaque = null,
    mod: ?*anyopaque = null,
    fn_bfs: ?*anyopaque = null,
    fn_seed: ?*anyopaque = null,
    fn_rehash: ?*anyopaque = null,
    ev_start: ?*anyopaque = null,
    ev_stop: ?*anyopaque = null,
    cache_status: CacheStatus = .disabled,
    profile_enabled: bool = false,
    prof: HipProfileC = .{},
};

pub const WaveArgs = struct {
    params: BfsParamsC,
    frontier_in: HipBuf,
    frontier_out: HipBuf,
    out_count: HipBuf,
    generated_count: HipBuf,
    violation_flag: HipBuf,
    violation_out: HipBuf,
    visited_primary: HipBuf,
    visited_slots: HipBuf,
    block_size: u32 = 256,
    frontier_in_offset: usize = 0,
    out_count_val: u32 = 0,
    violation_flag_val: u32 = 0,
    generated_count_val: u64 = 0,
};

pub const RehashArgs = struct {
    params: RehashParamsC,
    old_primary: HipBuf,
    old_slots: HipBuf,
    new_primary: HipBuf,
    new_slots: HipBuf,
    counters: HipBuf,
    empty_byte: u8,
    moved_out: u32 = 0,
    failed_out: u32 = 0,
};

pub const SeedArgs = struct {
    params: BfsParamsC,
    frontier_in: HipBuf,
    visited_primary: HipBuf,
    visited_slots: HipBuf,
    violation_flag: HipBuf,
    failed_out: u32 = 0,
};

const hip_memcpy_h2d: c_int = 1;
const hip_memcpy_d2h: c_int = 2;
const hip_memcpy_d2d: c_int = 3;
const hip_attr_max_threads: c_int = 56;
const hip_attr_mp_count: c_int = 63;
const hip_attr_warp_size: c_int = 87;
const hip_attr_integrated: c_int = 16;
const hip_prop_r0600_size: usize = 1472;
const hip_prop_r0600_off_arch: usize = 1160;

pub const HipFns = struct {
    hip_get_device_count: *const fn (*c_int) callconv(.c) c_int,
    hip_set_device: *const fn (c_int) callconv(.c) c_int,
    hip_device_get_name: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
    hip_device_get_attribute: *const fn (*c_int, c_int, c_int) callconv(.c) c_int,
    hip_device_total_mem: *const fn (*usize, c_int) callconv(.c) c_int,
    hip_get_dev_props: ?*const fn ([*]u8, c_int) callconv(.c) c_int,
    hip_malloc: *const fn (*?*anyopaque, usize) callconv(.c) c_int,
    hip_free: *const fn (?*anyopaque) callconv(.c) c_int,
    hip_memcpy: *const fn (?*anyopaque, ?*const anyopaque, usize, c_int) callconv(.c) c_int,
    hip_memcpy_async: *const fn (
        ?*anyopaque,
        ?*const anyopaque,
        usize,
        c_int,
        ?*anyopaque,
    ) callconv(.c) c_int,
    hip_memset_async: *const fn (?*anyopaque, c_int, usize, ?*anyopaque) callconv(.c) c_int,
    hip_stream_create: *const fn (*?*anyopaque) callconv(.c) c_int,
    hip_stream_destroy: *const fn (?*anyopaque) callconv(.c) c_int,
    hip_stream_synchronize: *const fn (?*anyopaque) callconv(.c) c_int,
    hip_event_create: *const fn (*?*anyopaque) callconv(.c) c_int,
    hip_event_destroy: *const fn (?*anyopaque) callconv(.c) c_int,
    hip_event_record: *const fn (?*anyopaque, ?*anyopaque) callconv(.c) c_int,
    hip_event_synchronize: *const fn (?*anyopaque) callconv(.c) c_int,
    hip_event_elapsed_time: *const fn (*f32, ?*anyopaque, ?*anyopaque) callconv(.c) c_int,
    hip_module_load_data: *const fn (*?*anyopaque, ?*const anyopaque) callconv(.c) c_int,
    hip_module_unload: *const fn (?*anyopaque) callconv(.c) c_int,
    hip_module_get_function: *const fn (
        *?*anyopaque,
        ?*anyopaque,
        [*:0]const u8,
    ) callconv(.c) c_int,
    hip_module_launch_kernel: *const fn (
        ?*anyopaque,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        ?*anyopaque,
        [*]?*anyopaque,
        ?*anyopaque,
    ) callconv(.c) c_int,
};

pub const HiprtcFns = struct {
    hiprtc_create_program: *const fn (
        *?*anyopaque,
        [*:0]const u8,
        [*:0]const u8,
        c_int,
        ?*const anyopaque,
        ?*const anyopaque,
    ) callconv(.c) c_int,
    hiprtc_compile_program: *const fn (
        ?*anyopaque,
        c_int,
        [*]const [*:0]const u8,
    ) callconv(.c) c_int,
    hiprtc_get_program_log_size: *const fn (?*anyopaque, *usize) callconv(.c) c_int,
    hiprtc_get_program_log: *const fn (?*anyopaque, [*]u8) callconv(.c) c_int,
    hiprtc_get_code_size: *const fn (?*anyopaque, *usize) callconv(.c) c_int,
    hiprtc_get_code: *const fn (?*anyopaque, [*]u8) callconv(.c) c_int,
    hiprtc_destroy_program: *const fn (*?*anyopaque) callconv(.c) c_int,
};

fn snake_to_camel(comptime name: []const u8) [:0]const u8 {
    comptime {
        var buf: [name.len + 1]u8 = undefined;
        var out_len: usize = 0;
        var upper = false;
        for (name) |ch| {
            if (ch == '_') {
                upper = true;
            } else {
                buf[out_len] = if (upper) std.ascii.toUpper(ch) else ch;
                out_len += 1;
                upper = false;
            }
        }
        buf[out_len] = 0;
        const final = buf[0..out_len :0].*;
        return &final;
    }
}

var g_state: std.atomic.Value(u8) = .init(0);
var g_fns: HipFns = undefined;
var g_rtc_state: std.atomic.Value(u8) = .init(0);
var g_rtc_fns: HiprtcFns = undefined;

fn open_any(names: []const []const u8) ?std.DynLib {
    assert(names.len > 0);
    assert(is_supported_platform);
    for (names) |name| {
        if (std.DynLib.open(name)) |lib| return lib else |_| {}
    }
    return null;
}

fn load_hip_symbols() bool {
    if (comptime !is_supported_platform) return false;
    var hip_lib = open_any(&.{ "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so" }) orelse
        return false;
    const info = @typeInfo(HipFns).@"struct";
    var loaded: HipFns = undefined;
    inline for (info.field_names, info.field_types) |fname, FType| {
        const sym = if (comptime std.mem.eql(u8, fname, "hip_get_dev_props"))
            "hipGetDevicePropertiesR0600"
        else
            comptime snake_to_camel(fname);
        if (@typeInfo(FType) == .optional) {
            const Inner = @typeInfo(FType).optional.child;
            @field(loaded, fname) = hip_lib.lookup(Inner, sym);
        } else {
            @field(loaded, fname) = hip_lib.lookup(FType, sym) orelse {
                hip_lib.close();
                return false;
            };
        }
    }
    var count: c_int = 0;
    if (loaded.hip_get_device_count(&count) != 0 or count <= 0) {
        hip_lib.close();
        return false;
    }
    g_fns = loaded;
    assert(count > 0);
    return true;
}

fn load_hiprtc_symbols() bool {
    if (comptime !is_supported_platform) return false;
    var rtc_lib = open_any(&.{ "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so" }) orelse
        return false;
    const info = @typeInfo(HiprtcFns).@"struct";
    var loaded: HiprtcFns = undefined;
    inline for (info.field_names, info.field_types) |fname, FType| {
        const sym = comptime snake_to_camel(fname);
        @field(loaded, fname) = rtc_lib.lookup(FType, sym) orelse {
            rtc_lib.close();
            return false;
        };
    }
    g_rtc_fns = loaded;
    assert(is_supported_platform);
    return true;
}

fn lazy_load_fns(
    T: type,
    state: *std.atomic.Value(u8),
    slot: *const T,
    comptime loader: fn () bool,
) ?*const T {
    if (comptime !is_supported_platform) return null;
    var spins: u32 = 0;
    while (spins < 1_000_000) : (spins += 1) {
        const st = state.load(.acquire);
        if (st == 2) return slot;
        if (st == 3) return null;
        if (st == 0 and state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
            const ok = loader();
            state.store(if (ok) 2 else 3, .release);
            assert(state.load(.acquire) >= 2);
            return if (ok) slot else null;
        }
        std.atomic.spinLoopHint();
    }
    return null;
}

pub fn fns_or_null() ?*const HipFns {
    return lazy_load_fns(HipFns, &g_state, &g_fns, load_hip_symbols);
}

/// Lazily loads `libhiprtc.so` on first shader compile (HSACO cache hits never touch it).
pub fn rtc_fns_or_null() ?*const HiprtcFns {
    return lazy_load_fns(HiprtcFns, &g_rtc_state, &g_rtc_fns, load_hiprtc_symbols);
}

pub fn is_available() bool {
    const plat_ok = build_options.enable_hip and
        builtin.target.os.tag == .linux and
        !builtin.target.abi.isMusl() and
        builtin.target.cpu.arch != .wasm32;
    assert(is_supported_platform == plat_ok);
    return fns_or_null() != null;
}

pub fn device_name(buf: []u8) ?[]const u8 {
    assert(buf.len > 0);
    const f = fns_or_null() orelse return null;
    var tmp: [256]u8 = @splat(0);
    if (f.hip_device_get_name(&tmp, @intCast(tmp.len), 0) != 0) return null;
    const src_len = std.mem.indexOfScalar(u8, &tmp, 0) orelse tmp.len;
    const n = @min(src_len, buf.len);
    @memcpy(buf[0..n], tmp[0..n]);
    return buf[0..n];
}

pub fn hw_profile() HwProfileC {
    var out: HwProfileC = .{};
    const f = fns_or_null() orelse return out;
    var cu: c_int = 0;
    var warp: c_int = 32;
    var integ: c_int = 0;
    var max_thr: c_int = 256;
    var mem: usize = 0;
    _ = f.hip_device_get_attribute(&cu, hip_attr_mp_count, 0);
    _ = f.hip_device_get_attribute(&warp, hip_attr_warp_size, 0);
    _ = f.hip_device_get_attribute(&integ, hip_attr_integrated, 0);
    _ = f.hip_device_get_attribute(&max_thr, hip_attr_max_threads, 0);
    _ = f.hip_device_total_mem(&mem, 0);
    out.compute_units = if (cu > 0) @intCast(cu) else 1;
    out.warp_size = if (warp > 0) @intCast(warp) else 32;
    out.is_integrated = if (integ != 0) 1 else 0;
    out.max_threads_per_block = if (max_thr > 0) @intCast(max_thr) else 256;
    out.total_global_mem = mem;
    const gib: u64 = mem / (1024 * 1024 * 1024);
    out.max_table_pow2_4b = if (gib >= 16) 30 else if (gib >= 8) 29 else if (gib >= 4) 28 else 27;
    out.max_table_pow2_8b = if (gib >= 16) 29 else if (gib >= 8) 28 else 27;
    out.max_table_pow2_wide = if (gib >= 24) 28 else if (gib >= 12) 27 else 26;
    read_gcn_arch(f, &out.gcn_arch);
    assert(out.compute_units >= 1);
    return out;
}

fn read_gcn_arch(f: *const HipFns, dst: *[64]u8) void {
    assert(dst.len == 64);
    const get_props = f.hip_get_dev_props orelse return;
    var prop: [hip_prop_r0600_size]u8 = @splat(0);
    if (get_props(&prop, 0) != 0) return;
    const raw = prop[hip_prop_r0600_off_arch..];
    if (!std.mem.startsWith(u8, raw, "gfx")) return;
    var k: usize = 0;
    while (k + 1 < dst.len and raw[k] != 0 and raw[k] != ':') : (k += 1) {
        dst[k] = raw[k];
    }
    dst[k] = 0;
    assert(k >= 3);
}

pub fn gcn_arch_slice(hw: *const HwProfileC) []const u8 {
    assert(hw.gcn_arch.len == 64);
    const len = std.mem.indexOfScalar(u8, &hw.gcn_arch, 0) orelse hw.gcn_arch.len;
    assert(len <= hw.gcn_arch.len);
    return hw.gcn_arch[0..len];
}

pub fn ctx_destroy(ctx: *HipCtx) void {
    assert(is_supported_platform);
    const f = fns_or_null() orelse return;
    if (ctx.ev_start) |e| _ = f.hip_event_destroy(e);
    if (ctx.ev_stop) |e| _ = f.hip_event_destroy(e);
    if (ctx.stream) |s| _ = f.hip_stream_destroy(s);
    if (ctx.mod) |m| _ = f.hip_module_unload(m);
    ctx.* = .{};
}

pub fn buf_alloc(bytes: usize) HipError!HipBuf {
    assert(bytes > 0);
    const f = fns_or_null() orelse return error.HipUnavailable;
    var ptr: ?*anyopaque = null;
    if (f.hip_malloc(&ptr, bytes) != 0 or ptr == null) return error.OutOfMemory;
    return .{ .dev_ptr = ptr, .byte_len = bytes };
}

pub fn buf_free(buf: HipBuf) void {
    assert(buf.byte_len > 0 or buf.dev_ptr == null);
    const f = fns_or_null() orelse return;
    if (buf.dev_ptr) |p| _ = f.hip_free(p);
}

pub fn buf_upload(dst: HipBuf, dst_off: usize, src: []const u8) HipError!void {
    assert(dst_off <= dst.byte_len);
    assert(src.len <= dst.byte_len - dst_off);
    if (src.len == 0) return;
    const f = fns_or_null() orelse return error.HipUnavailable;
    const base: [*]u8 = @ptrCast(dst.dev_ptr orelse return error.HipDispatchFailed);
    if (f.hip_memcpy(base + dst_off, src.ptr, src.len, hip_memcpy_h2d) != 0) {
        return error.HipDispatchFailed;
    }
}

pub fn buf_download(src: HipBuf, src_off: usize, dst: []u8) HipError!void {
    assert(src_off <= src.byte_len);
    assert(dst.len <= src.byte_len - src_off);
    if (dst.len == 0) return;
    const f = fns_or_null() orelse return error.HipUnavailable;
    const base: [*]const u8 = @ptrCast(src.dev_ptr orelse return error.HipDispatchFailed);
    if (f.hip_memcpy(dst.ptr, base + src_off, dst.len, hip_memcpy_d2h) != 0) {
        return error.HipDispatchFailed;
    }
}

pub fn buf_copy_d2d(ctx: *HipCtx, dst: HipBuf, src: HipBuf, bytes: usize) HipError!void {
    assert(bytes <= dst.byte_len);
    assert(bytes <= src.byte_len);
    if (bytes == 0) return;
    const f = fns_or_null() orelse return error.HipUnavailable;
    if (f.hip_memcpy_async(dst.dev_ptr, src.dev_ptr, bytes, hip_memcpy_d2d, ctx.stream) != 0) {
        return error.HipDispatchFailed;
    }
    if (f.hip_stream_synchronize(ctx.stream) != 0) return error.HipDispatchFailed;
}

fn prof_begin(f: *const HipFns, ctx: *HipCtx) void {
    assert(ctx.stream != null);
    if (ctx.profile_enabled and ctx.ev_start != null) {
        _ = f.hip_event_record(ctx.ev_start, ctx.stream);
    }
}

fn prof_end(f: *const HipFns, ctx: *HipCtx, accum_ns: *u64, calls: *u32) void {
    assert(ctx.stream != null);
    calls.* += 1;
    if (ctx.profile_enabled and ctx.ev_start != null and ctx.ev_stop != null) {
        if (f.hip_event_record(ctx.ev_stop, ctx.stream) == 0 and
            f.hip_event_synchronize(ctx.ev_stop) == 0)
        {
            var ms: f32 = 0;
            if (f.hip_event_elapsed_time(&ms, ctx.ev_start, ctx.ev_stop) == 0 and ms >= 0) {
                accum_ns.* += @intFromFloat(@as(f64, ms) * 1_000_000.0);
            }
        }
    }
}

pub fn buf_fill(ctx: *HipCtx, buf: HipBuf, byte: u8) HipError!void {
    assert(buf.byte_len > 0);
    const f = fns_or_null() orelse return error.HipUnavailable;
    prof_begin(f, ctx);
    if (f.hip_memset_async(buf.dev_ptr, byte, buf.byte_len, ctx.stream) != 0) {
        return error.HipDispatchFailed;
    }
    if (f.hip_stream_synchronize(ctx.stream) != 0) return error.HipDispatchFailed;
    prof_end(f, ctx, &ctx.prof.fill_gpu_ns, &ctx.prof.fill_calls);
}

fn launch_1d(
    f: *const HipFns,
    ctx: *HipCtx,
    func: ?*anyopaque,
    gsz: c_uint,
    bsz: c_uint,
    kargs: [*]?*anyopaque,
) HipError!void {
    assert(func != null);
    assert(gsz > 0);
    assert(bsz > 0);
    if (f.hip_module_launch_kernel(func, gsz, 1, 1, bsz, 1, 1, 0, ctx.stream, kargs, null) != 0) {
        return error.HipDispatchFailed;
    }
}

pub fn dispatch_seed(ctx: *HipCtx, args: *SeedArgs) HipError!void {
    assert(ctx.fn_seed != null);
    const n = args.params.frontier_in_len;
    if (n == 0) {
        args.failed_out = 0;
        return;
    }
    const f = fns_or_null() orelse return error.HipUnavailable;
    if (f.hip_memset_async(args.violation_flag.dev_ptr, 0, 4, ctx.stream) != 0) {
        return error.HipDispatchFailed;
    }
    var params = args.params;
    var p_in = args.frontier_in.dev_ptr;
    var p_vp = args.visited_primary.dev_ptr;
    var p_vs = args.visited_slots.dev_ptr;
    var p_vf = args.violation_flag.dev_ptr;
    var kargs = [_]?*anyopaque{
        &params,
        @ptrCast(&p_in),
        @ptrCast(&p_vp),
        @ptrCast(&p_vs),
        @ptrCast(&p_vf),
    };
    const gsz: c_uint = @intCast((n + 255) / 256);
    prof_begin(f, ctx);
    try launch_1d(f, ctx, ctx.fn_seed, gsz, 256, &kargs);
    var failed: u32 = 0;
    if (f.hip_memcpy_async(&failed, p_vf, 4, hip_memcpy_d2h, ctx.stream) != 0) {
        return error.HipDispatchFailed;
    }
    if (f.hip_stream_synchronize(ctx.stream) != 0) return error.HipDispatchFailed;
    prof_end(f, ctx, &ctx.prof.seed_gpu_ns, &ctx.prof.seed_calls);
    args.failed_out = failed;
}

pub fn dispatch_wave(ctx: *HipCtx, args: *WaveArgs) HipError!void {
    assert(ctx.fn_bfs != null);
    const n = args.params.frontier_in_len;
    if (n == 0) {
        args.out_count_val = 0;
        args.violation_flag_val = 0;
        args.generated_count_val = 0;
        return;
    }
    assert(args.frontier_in_offset <= args.frontier_in.byte_len);
    const f = fns_or_null() orelse return error.HipUnavailable;
    if (f.hip_memset_async(args.out_count.dev_ptr, 0, 4, ctx.stream) != 0 or
        f.hip_memset_async(args.generated_count.dev_ptr, 0, 8, ctx.stream) != 0)
    {
        return error.HipDispatchFailed;
    }
    var params = args.params;
    const base_in: [*]u8 = @ptrCast(args.frontier_in.dev_ptr orelse return error.HipDispatchFailed);
    var p_in: ?*anyopaque = base_in + args.frontier_in_offset;
    var p_out = args.frontier_out.dev_ptr;
    var p_oc = args.out_count.dev_ptr;
    var p_gc = args.generated_count.dev_ptr;
    var p_vf = args.violation_flag.dev_ptr;
    var p_vo = args.violation_out.dev_ptr;
    var p_vp = args.visited_primary.dev_ptr;
    var p_vs = args.visited_slots.dev_ptr;
    var kargs = [_]?*anyopaque{
        &params,
        @ptrCast(&p_in),
        @ptrCast(&p_out),
        @ptrCast(&p_oc),
        @ptrCast(&p_gc),
        @ptrCast(&p_vf),
        @ptrCast(&p_vo),
        @ptrCast(&p_vp),
        @ptrCast(&p_vs),
    };
    const bsz: c_uint = if (args.block_size > 0 and args.block_size <= 1024)
        args.block_size
    else
        256;
    const gsz: c_uint = @intCast((@as(u64, n) + bsz - 1) / bsz);
    prof_begin(f, ctx);
    try launch_1d(f, ctx, ctx.fn_bfs, gsz, bsz, &kargs);
    var oc: u32 = 0;
    var vf: u32 = 0;
    var gc: u64 = 0;
    if (f.hip_memcpy_async(&oc, p_oc, 4, hip_memcpy_d2h, ctx.stream) != 0 or
        f.hip_memcpy_async(&gc, p_gc, 8, hip_memcpy_d2h, ctx.stream) != 0 or
        f.hip_memcpy_async(&vf, p_vf, 4, hip_memcpy_d2h, ctx.stream) != 0)
    {
        return error.HipDispatchFailed;
    }
    if (f.hip_stream_synchronize(ctx.stream) != 0) return error.HipDispatchFailed;
    prof_end(f, ctx, &ctx.prof.bfs_gpu_ns, &ctx.prof.bfs_calls);
    args.out_count_val = oc;
    args.generated_count_val = gc;
    args.violation_flag_val = vf;
}

pub fn dispatch_rehash(ctx: *HipCtx, args: *RehashArgs) HipError!void {
    assert(ctx.fn_rehash != null);
    const old_cap = args.params.old_cap;
    assert(old_cap > 0);
    const f = fns_or_null() orelse return error.HipUnavailable;
    if (f.hip_memset_async(
        args.new_primary.dev_ptr,
        args.empty_byte,
        args.new_primary.byte_len,
        ctx.stream,
    ) != 0 or f.hip_memset_async(args.counters.dev_ptr, 0, 8, ctx.stream) != 0) {
        return error.HipDispatchFailed;
    }
    var params = args.params;
    var p_op = args.old_primary.dev_ptr;
    var p_os = args.old_slots.dev_ptr;
    var p_np = args.new_primary.dev_ptr;
    var p_ns = args.new_slots.dev_ptr;
    var p_ct = args.counters.dev_ptr;
    var kargs = [_]?*anyopaque{
        &params,
        @ptrCast(&p_op),
        @ptrCast(&p_os),
        @ptrCast(&p_np),
        @ptrCast(&p_ns),
        @ptrCast(&p_ct),
    };
    const gsz: c_uint = @intCast((@as(u64, old_cap) + 255) / 256);
    prof_begin(f, ctx);
    try launch_1d(f, ctx, ctx.fn_rehash, gsz, 256, &kargs);
    var ctr: [2]u32 = .{ 0, 0 };
    if (f.hip_memcpy_async(&ctr, p_ct, 8, hip_memcpy_d2h, ctx.stream) != 0) {
        return error.HipDispatchFailed;
    }
    if (f.hip_stream_synchronize(ctx.stream) != 0) return error.HipDispatchFailed;
    prof_end(f, ctx, &ctx.prof.rehash_gpu_ns, &ctx.prof.rehash_calls);
    args.moved_out = ctr[0];
    args.failed_out = ctr[1];
}
