//! Metal device selection (`MTLCopyAllDevices`), archive caching, and PSO creation
//! built purely on `gpu_metal_objc.zig` (zero ObjC source files or eager framework links).

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const mabi = @import("gpu_metal_abi.zig");
const mem_util = @import("mem_util.zig");
const objc = @import("gpu_metal_objc.zig");

const Id = objc.Id;
const OnceCell = objc.OnceCell;
const Runtime = objc.Runtime;

pub const ok: c_int = 0;
pub const err_no_device: c_int = 1;
pub const err_compile: c_int = 2;
pub const err_pipeline: c_int = 3;
pub const err_alloc: c_int = 4;
pub const err_dispatch: c_int = 5;
pub const err_invalid: c_int = 6;

const cache_disabled: c_int = 0;
const cache_hit: c_int = 1;
const cache_written: c_int = 2;
const cache_rebuilt: c_int = 3;
const cache_write_failed: c_int = 4;

pub const MetalCtxImpl = struct {
    gpa: Allocator,
    device: Id,
    queue: Id,
    residency_set: ?Id = null,
    pipeline: ?Id = null,
    bfs_indirect_pipeline: ?Id = null,
    bfs_advance_pipeline: ?Id = null,
    claim_indirect_pipeline: ?Id = null,
    finalize_indirect_pipeline: ?Id = null,
    step_indirect_pipeline: ?Id = null,
    wide_gate_pipeline: ?Id = null,
    wide_advance_pipeline: ?Id = null,
    rehash_pipeline: ?Id = null,
    max_threads_per_tg: u32 = 64,
    cache_status: c_int = cache_disabled,
    profile: mabi.MetalProfileC = .{},
};

pub const MetalBufImpl = struct {
    gpa: Allocator,
    buffer: Id,
    residency_set: ?Id = null,
    contents: *anyopaque,
    length: usize,
};

var g_dev_cell: OnceCell(?Id) = .{};
var g_queue_cell: OnceCell(?Id) = .{};
var g_avail_cell: OnceCell(bool) = .{};

fn ascii_contains_ci(hay: []const u8, needle: []const u8) bool {
    assert(needle.len > 0);
    if (hay.len < needle.len) return false;
    assert(hay.len >= needle.len);
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub fn is_virtual_gpu(rt: *const Runtime, dev: Id) bool {
    const ns = rt.msg(?Id, dev, rt.sel.name, .{}) orelse return true;
    const name = rt.nsstring_utf8(ns) orelse return true;
    return ascii_contains_ci(name, "paravirtual") or ascii_contains_ci(name, "virtual");
}

pub fn is_native_apple_silicon_gpu(rt: *const Runtime, dev: Id) bool {
    if (rt.msg(u8, dev, rt.sel.supports_family, .{objc.gpu_family_apple7}) == 0) return false;
    return !is_virtual_gpu(rt, dev);
}

fn select_default_device(rt: *const Runtime) ?Id {
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    if (rt.copy_all_devices) |copy_all| {
        if (copy_all()) |arr| {
            defer rt.release(arr);
            const n = rt.msg(usize, arr, rt.sel.count, .{});
            var fallback: ?Id = null;
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const dev = rt.msg(?Id, arr, rt.sel.object_at_index, .{i}) orelse continue;
                if (is_native_apple_silicon_gpu(rt, dev)) return rt.retain(dev);
                if (fallback == null and !is_virtual_gpu(rt, dev)) fallback = dev;
            }
            if (fallback) |fb| return rt.retain(fb);
            return null;
        }
    }
    if (rt.create_sys_default_dev) |create_sys| {
        const dev = create_sys() orelse return null;
        if (is_virtual_gpu(rt, dev)) {
            rt.release(dev);
            return null;
        }
        return dev;
    }
    assert(rt.copy_all_devices == null);
    return null;
}

pub fn get_default_device(rt: *const Runtime) ?Id {
    return g_dev_cell.get_or_init(rt, select_default_device);
}

fn create_default_queue(rt: *const Runtime) ?Id {
    const dev = get_default_device(rt) orelse return null;
    return rt.msg(?Id, dev, rt.sel.new_command_queue, .{});
}

pub fn get_default_queue(rt: *const Runtime) ?Id {
    return g_queue_cell.get_or_init(rt, create_default_queue);
}

fn probe_availability(rt: *const Runtime) bool {
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const dev = get_default_device(rt) orelse return false;
    if (is_native_apple_silicon_gpu(rt, dev)) return get_default_queue(rt) != null;
    if (is_virtual_gpu(rt, dev)) return false;
    const opts = rt.alloc_init(rt.cls_compile_opts) orelse return false;
    defer rt.release(opts);
    rt.msg(void, opts, rt.sel.set_language_version, .{objc.lang_v3_1});
    const probe_src: [*:0]const u8 =
        "#include <metal_stdlib>\nusing namespace metal;\n" ++
        "kernel void _ttla_probe(device atomic_uint* b [[buffer(0)]]) {\n" ++
        "    atomic_fetch_add_explicit(b, 1u, memory_order_relaxed);\n" ++
        "}\n";
    const src_ns = rt.nsstring_cstr(probe_src) orelse return false;
    var err_obj: ?Id = null;
    const lib = rt.msg(
        ?Id,
        dev,
        rt.sel.new_library_with_source,
        .{ src_ns, opts, &err_obj },
    ) orelse return false;
    defer rt.release(lib);
    const fn_ns = rt.nsstring_cstr("_ttla_probe") orelse return false;
    const fn_obj = rt.msg(?Id, lib, rt.sel.new_function_with_name, .{fn_ns}) orelse return false;
    defer rt.release(fn_obj);
    const pso = rt.msg(?Id, dev, rt.sel.new_pso_with_fn, .{ fn_obj, &err_obj }) orelse
        return false;
    defer rt.release(pso);
    return get_default_queue(rt) != null;
}

pub fn check_available() bool {
    const rt = objc.runtime() orelse return false;
    return g_avail_cell.get_or_init(rt, probe_availability);
}

const ArchiveTally = struct {
    requested: u32 = 0,
    hits: u32 = 0,
    added: u32 = 0,
    add_failed: u32 = 0,
    rebuilt: bool = false,
};

fn open_archive(rt: *const Runtime, dev: Id, path: [*:0]const u8, t: *ArchiveTally) ?Id {
    const desc = rt.alloc_init(rt.cls_bin_arch_desc) orelse return null;
    defer rt.release(desc);
    const path_slice = std.mem.span(path);
    assert(path_slice.len > 0);
    assert(t.requested == 0);
    var err_obj: ?Id = null;
    const io = std.Io.Threaded.global_single_threaded.io();
    const exists = if (std.Io.Dir.cwd().access(io, path_slice, .{})) |_| true else |_| false;
    if (exists) {
        const p_ns = rt.nsstring_cstr(path) orelse return null;
        const url = rt.msg(?Id, rt.cls_nsurl, rt.sel.file_url_with_path, .{p_ns});
        rt.msg(void, desc, rt.sel.set_url, .{url});
        if (rt.msg(?Id, dev, rt.sel.new_binary_archive, .{ desc, &err_obj })) |loaded| {
            return loaded;
        }
        t.rebuilt = true;
        rt.msg(void, desc, rt.sel.set_url, .{@as(?Id, null)});
        err_obj = null;
    }
    return rt.msg(?Id, dev, rt.sel.new_binary_archive, .{ desc, &err_obj });
}

fn save_archive(rt: *const Runtime, archive: Id, path: [*:0]const u8) bool {
    const path_slice = std.mem.span(path);
    assert(path_slice.len > 0);
    assert(path_slice.len < 4096);
    const io = std.Io.Threaded.global_single_threaded.io();
    if (std.fs.path.dirname(path_slice)) |dir| {
        if (dir.len > 0) {
            if (mem_util.ensure_dir_path(io, dir)) |_| {} else |_| return false;
        }
    }
    var tmp_buf: [4200]u8 = undefined;
    const pid = std.c.getpid();
    const tmp = std.fmt.bufPrintSentinel(
        &tmp_buf,
        "{s}.tmp.{d}",
        .{ path_slice, pid },
        0,
    ) catch |err| switch (err) {
        error.NoSpaceLeft => return false,
    };
    const tmp_ns = rt.nsstring_cstr(tmp.ptr) orelse return false;
    const url = rt.msg(?Id, rt.cls_nsurl, rt.sel.file_url_with_path, .{tmp_ns}) orelse
        return false;
    var err_obj: ?Id = null;
    if (rt.msg(u8, archive, rt.sel.serialize_to_url, .{ url, &err_obj }) == 0) {
        _ = std.c.unlink(tmp.ptr);
        return false;
    }
    if (std.c.rename(tmp.ptr, path) != 0) {
        _ = std.c.unlink(tmp.ptr);
        return false;
    }
    return true;
}

fn build_pso(
    rt: *const Runtime,
    dev: Id,
    fn_obj: Id,
    archive: ?Id,
    t: *ArchiveTally,
    err_out: *?Id,
) ?Id {
    assert(t.hits <= t.requested);
    const pd = rt.alloc_init(rt.cls_pso_desc) orelse return null;
    defer rt.release(pd);
    rt.msg(void, pd, rt.sel.set_compute_function, .{fn_obj});
    if (archive) |arch| {
        t.requested += 1;
        const arr = rt.msg(?Id, rt.cls_nsarray, rt.sel.array_with_object, .{arch});
        rt.msg(void, pd, rt.sel.set_binary_archives, .{arr});
        var miss: ?Id = null;
        if (rt.msg(?Id, dev, rt.sel.new_pso_with_desc, .{
            pd,
            objc.pipe_opt_fail_archive_miss,
            @as(?*anyopaque, null),
            &miss,
        })) |hit| {
            t.hits += 1;
            return hit;
        }
        var add_err: ?Id = null;
        if (rt.msg(u8, arch, rt.sel.add_compute_pso_to_archive, .{ pd, &add_err }) != 0) {
            t.added += 1;
        } else {
            t.add_failed += 1;
            rt.msg(void, pd, rt.sel.set_binary_archives, .{@as(?Id, null)});
        }
    }
    assert(t.hits <= t.requested);
    return rt.msg(?Id, dev, rt.sel.new_pso_with_desc, .{
        pd,
        objc.pipe_opt_none,
        @as(?*anyopaque, null),
        err_out,
    });
}

fn build_opt_pso(
    rt: *const Runtime,
    dev: Id,
    lib: Id,
    name: [*:0]const u8,
    archive: ?Id,
    t: *ArchiveTally,
    out: *?Id,
    err_out: *?Id,
) bool {
    assert(std.mem.span(name).len > 0);
    assert(t.hits <= t.requested);
    out.* = null;
    const ns = rt.nsstring_cstr(name) orelse return false;
    const fn_obj = rt.msg(?Id, lib, rt.sel.new_function_with_name, .{ns}) orelse return true;
    defer rt.release(fn_obj);
    out.* = build_pso(rt, dev, fn_obj, archive, t, err_out);
    return out.* != null;
}

fn finish_cache_status(
    rt: *const Runtime,
    archive: ?Id,
    path: ?[*:0]const u8,
    t: *ArchiveTally,
) c_int {
    assert(t.hits <= t.requested);
    const arch = archive orelse return cache_disabled;
    const p = path orelse return cache_disabled;
    assert(p[0] != 0);
    if (t.requested > 0 and t.hits == t.requested) return cache_hit;
    if (t.add_failed > 0 or t.added == 0) return cache_write_failed;
    if (!save_archive(rt, arch, p)) return cache_write_failed;
    return if (t.rebuilt) cache_rebuilt else cache_written;
}

const BuiltPsos = struct {
    main: ?Id = null,
    bfs_ind: ?Id = null,
    bfs_adv: ?Id = null,
    claim_ind: ?Id = null,
    fin_ind: ?Id = null,
    step_ind: ?Id = null,
    wide_gate: ?Id = null,
    wide_adv: ?Id = null,
    rehash: ?Id = null,

    fn release_all(self: *BuiltPsos, rt: *const Runtime) void {
        const list = [_]?Id{
            self.rehash,    self.wide_adv, self.wide_gate, self.step_ind, self.fin_ind,
            self.claim_ind, self.bfs_adv,  self.bfs_ind,   self.main,
        };
        for (list) |p| rt.release(p);
        self.* = .{};
        assert(self.main == null);
        assert(self.bfs_ind == null);
    }

    fn min_max_tg(self: *const BuiltPsos, rt: *const Runtime) u32 {
        assert(self.main != null or self.bfs_ind != null);
        var min_tg: usize = 256;
        const list = [_]?Id{ self.main, self.bfs_ind, self.claim_ind, self.fin_ind, self.rehash };
        for (list) |opt| {
            if (opt) |pso| {
                const m = rt.msg(usize, pso, rt.sel.max_threads_per_tg, .{});
                if (m > 0 and m < min_tg) min_tg = m;
            }
        }
        assert(min_tg <= 256);
        return if (min_tg == 0) 64 else @intCast(min_tg);
    }
};

fn build_all_psos(
    rt: *const Runtime,
    dev: Id,
    lib: Id,
    kernel_name: [*:0]const u8,
    archive: ?Id,
    tally: *ArchiveTally,
    err_buf: [*]u8,
    err_cap: usize,
    psos: *BuiltPsos,
) c_int {
    assert(std.mem.span(kernel_name).len > 0);
    assert(tally.hits <= tally.requested);
    var err_obj: ?Id = null;
    const opt_specs = [_]struct { name: [*:0]const u8, slot: *?Id }{
        .{ .name = "bfs_step_indirect", .slot = &psos.bfs_ind },
        .{ .name = "bfs_advance_indirect", .slot = &psos.bfs_adv },
        .{ .name = "commit_claim_indirect", .slot = &psos.claim_ind },
        .{ .name = "commit_finalize_indirect", .slot = &psos.fin_ind },
        .{ .name = "commit_step_indirect", .slot = &psos.step_ind },
        .{ .name = "wide_gate_indirect", .slot = &psos.wide_gate },
        .{ .name = "wide_advance_indirect", .slot = &psos.wide_adv },
        .{ .name = "rehash_table", .slot = &psos.rehash },
    };
    for (opt_specs) |sp| {
        if (!build_opt_pso(rt, dev, lib, sp.name, archive, tally, sp.slot, &err_obj)) {
            rt.copy_err_msg(err_buf, err_cap, err_obj, "aux PSO failed");
            return err_pipeline;
        }
    }
    const wide_pair_ok = (psos.wide_gate == null) == (psos.wide_adv == null);
    const bfs_pair_ok = (psos.bfs_ind == null) == (psos.bfs_adv == null and psos.wide_gate == null);
    const commit_ok = (psos.claim_ind == null) == (psos.fin_ind == null) and
        (psos.claim_ind == null) == (psos.step_ind == null);
    if (!wide_pair_ok or !bfs_pair_ok or !commit_ok) {
        rt.copy_err_msg(err_buf, err_cap, null, "indirect Metal kernel set mismatch");
        return err_pipeline;
    }
    const is_bfs = std.mem.eql(u8, std.mem.span(kernel_name), "bfs_step");
    if (!(psos.bfs_ind != null and is_bfs)) {
        const fn_ns = rt.nsstring_cstr(kernel_name) orelse return err_pipeline;
        const fn_obj = rt.msg(?Id, lib, rt.sel.new_function_with_name, .{fn_ns}) orelse {
            rt.copy_err_msg(err_buf, err_cap, null, "Metal kernel function not found");
            return err_pipeline;
        };
        defer rt.release(fn_obj);
        psos.main = build_pso(rt, dev, fn_obj, archive, tally, &err_obj);
        if (psos.main == null) {
            rt.copy_err_msg(err_buf, err_cap, err_obj, "PSO creation failed");
            return err_pipeline;
        }
    }
    return ok;
}

fn attach_residency_set(rt: *const Runtime, dev: Id, queue: Id) ?Id {
    const cls = rt.cls_residency_desc orelse return null;
    if (!rt.responds(dev, rt.sel.new_residency_set)) return null;
    const rsd = rt.alloc_init(cls) orelse return null;
    defer rt.release(rsd);
    rt.msg(void, rsd, rt.sel.set_initial_capacity, .{@as(usize, 32)});
    var rs_err: ?Id = null;
    const rs = rt.msg(?Id, dev, rt.sel.new_residency_set, .{ rsd, &rs_err }) orelse return null;
    rt.msg(void, rs, rt.sel.request_residency, .{});
    rt.msg(void, queue, rt.sel.add_residency_set, .{rs});
    return rs;
}

fn compile_msl_lib(
    rt: *const Runtime,
    dev: Id,
    msl_source: [*]const u8,
    msl_len: usize,
    err_buf: [*]u8,
    err_cap: usize,
    out_lib: *?Id,
) c_int {
    assert(msl_len > 0);
    assert(err_cap > 0);
    out_lib.* = null;
    const src_ns = rt.nsstring_bytes_owned(msl_source, msl_len) orelse {
        rt.copy_err_msg(err_buf, err_cap, null, "invalid UTF-8 in MSL source");
        return err_invalid;
    };
    defer rt.release(src_ns);
    const opts = rt.alloc_init(rt.cls_compile_opts) orelse return err_alloc;
    defer rt.release(opts);
    const lang = if (rt.cls_residency_desc != null) objc.lang_v3_2 else objc.lang_v3_1;
    rt.msg(void, opts, rt.sel.set_language_version, .{lang});
    var err_obj: ?Id = null;
    out_lib.* = rt.msg(?Id, dev, rt.sel.new_library_with_source, .{ src_ns, opts, &err_obj });
    if (out_lib.* == null) {
        rt.copy_err_msg(err_buf, err_cap, err_obj, "MSL compile failed");
        return err_compile;
    }
    return ok;
}

pub fn create_ctx(
    gpa: Allocator,
    msl_source: [*]const u8,
    msl_len: usize,
    kernel_name: [*:0]const u8,
    archive_path: ?[*:0]const u8,
    err_buf: [*]u8,
    err_cap: usize,
    out_ctx: *?*mabi.MetalCtx,
) c_int {
    out_ctx.* = null;
    if (msl_len == 0) return err_invalid;
    const rt = objc.runtime() orelse return err_no_device;
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    const dev = get_default_device(rt) orelse {
        rt.copy_err_msg(err_buf, err_cap, null, "no Metal GPU device available");
        return err_no_device;
    };
    const t0 = objc.uptime_ns();
    var lib_opt: ?Id = null;
    const lrc = compile_msl_lib(rt, dev, msl_source, msl_len, err_buf, err_cap, &lib_opt);
    if (lrc != ok) return lrc;
    const lib = lib_opt.?;
    defer rt.release(lib);
    const apath: ?[*:0]const u8 = if (archive_path) |p| (if (p[0] != 0) p else null) else null;
    var tally: ArchiveTally = .{};
    const archive = if (apath) |p| open_archive(rt, dev, p, &tally) else null;
    defer rt.release(archive);
    var psos: BuiltPsos = .{};
    const rc = build_all_psos(rt, dev, lib, kernel_name, archive, &tally, err_buf, err_cap, &psos);
    if (rc != ok) {
        psos.release_all(rt);
        return rc;
    }
    const queue = get_default_queue(rt) orelse {
        psos.release_all(rt);
        rt.copy_err_msg(err_buf, err_cap, null, "failed to create MTLCommandQueue");
        return err_pipeline;
    };
    const ctx = gpa.create(MetalCtxImpl) catch {
        psos.release_all(rt);
        return err_alloc;
    };
    const t1 = objc.uptime_ns();
    ctx.* = .{
        .gpa = gpa,
        .device = rt.retain(dev),
        .queue = rt.retain(queue),
        .residency_set = attach_residency_set(rt, dev, queue),
        .pipeline = psos.main,
        .bfs_indirect_pipeline = psos.bfs_ind,
        .bfs_advance_pipeline = psos.bfs_adv,
        .claim_indirect_pipeline = psos.claim_ind,
        .finalize_indirect_pipeline = psos.fin_ind,
        .step_indirect_pipeline = psos.step_ind,
        .wide_gate_pipeline = psos.wide_gate,
        .wide_advance_pipeline = psos.wide_adv,
        .rehash_pipeline = psos.rehash,
        .max_threads_per_tg = psos.min_max_tg(rt),
        .cache_status = finish_cache_status(rt, archive, apath, &tally),
        .profile = .{ .compile_ns = if (t1 > t0) t1 - t0 else 0 },
    };
    out_ctx.* = @ptrCast(ctx);
    assert(out_ctx.* != null);
    assert(ctx.max_threads_per_tg > 0);
    return ok;
}

pub fn destroy_ctx(raw: *mabi.MetalCtx) void {
    const ctx: *MetalCtxImpl = @ptrCast(@alignCast(raw));
    assert(ctx.max_threads_per_tg > 0);
    const gpa = ctx.gpa;
    const rt = objc.runtime() orelse {
        gpa.destroy(ctx);
        return;
    };
    const pool = rt.pool_push();
    defer rt.pool_pop(pool);
    if (ctx.residency_set) |rs| {
        rt.msg(void, ctx.queue, rt.sel.remove_residency_set, .{rs});
        rt.msg(void, rs, rt.sel.end_residency, .{});
        rt.release(rs);
    }
    const objs = [_]?Id{
        ctx.rehash_pipeline,            ctx.wide_advance_pipeline,
        ctx.wide_gate_pipeline,         ctx.step_indirect_pipeline,
        ctx.finalize_indirect_pipeline, ctx.claim_indirect_pipeline,
        ctx.bfs_advance_pipeline,       ctx.bfs_indirect_pipeline,
        ctx.pipeline,                   ctx.queue,
        ctx.device,
    };
    for (objs) |o| rt.release(o);
    gpa.destroy(ctx);
    assert(objs.len == 11);
}
