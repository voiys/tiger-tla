//! Pure-Zig lazy Objective-C runtime + Metal/Foundation `std.DynLib` loader (macOS only).
//!
//! Eliminates eager `-framework Metal -framework Foundation` linking so CPU-only `ttla`
//! runs pay zero ObjC/Metal/SkyLight/Network dyld initializer cost while keeping a single
//! self-contained binary with zero companion `.dylib` files.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;

pub const Id = *anyopaque;
pub const Sel = *anyopaque;
pub const Cls = *anyopaque;

pub const MTLSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const NSRange = extern struct {
    location: usize,
    length: usize,
};

pub const gpu_family_apple7: isize = 1007;
pub const gpu_family_apple8: isize = 1008;
pub const gpu_family_apple9: isize = 1009;
pub const gpu_family_apple10: isize = 1010;
pub const lang_v3_1: usize = 0x30001;
pub const lang_v3_2: usize = 0x30002;
pub const res_storage_shared: usize = 0;
pub const pipe_opt_none: usize = 0;
pub const pipe_opt_fail_archive_miss: usize = 4;
pub const barrier_scope_buffers: usize = 1;
pub const cmd_status_completed: usize = 4;
pub const utf8_encoding: usize = 4;

extern "c" fn clock_gettime_nsec_np(clock_id: u32) u64;

pub fn uptime_ns() u64 {
    const clock_uptime_raw: u32 = 8;
    const ns = clock_gettime_nsec_np(clock_uptime_raw);
    assert(ns < std.math.maxInt(u64));
    assert(clock_uptime_raw == 8);
    return ns;
}

/// Thread-safe one-shot lazy initializer (reused for runtime, device, queue, and probe).
pub fn OnceCell(T: type) type {
    return struct {
        state: std.atomic.Value(u8) = .init(0),
        value: T = undefined,

        pub fn get_or_init(self: *@This(), ctx: anytype, comptime init_fn: fn (@TypeOf(ctx)) T) T {
            var spins: u32 = 0;
            while (spins < 1_000_000) : (spins += 1) {
                const st = self.state.load(.acquire);
                if (st == 2) return self.value;
                if (st == 0 and self.state.cmpxchgWeak(0, 1, .acq_rel, .acquire) == null) {
                    self.value = init_fn(ctx);
                    self.state.store(2, .release);
                    assert(self.state.load(.acquire) == 2);
                    return self.value;
                }
                std.atomic.spinLoopHint();
            }
            assert(spins == 1_000_000);
            return self.value;
        }
    };
}

const sel_spec_text =
    "alloc=alloc,init=init,count=count,object_at_index=objectAtIndex:,name=name," ++
    "utf8_string=UTF8String,string_with_utf8=stringWithUTF8String:," ++
    "init_with_bytes_len_enc=initWithBytes:length:encoding:," ++
    "array_with_object=arrayWithObject:,file_url_with_path=fileURLWithPath:," ++
    "responds_to_selector=respondsToSelector:,supports_family=supportsFamily:," ++
    "has_unified_memory=hasUnifiedMemory,recommended_working_set=recommendedMaxWorkingSetSize," ++
    "max_buffer_length=maxBufferLength,new_command_queue=newCommandQueue," ++
    "set_language_version=setLanguageVersion:," ++
    "new_library_with_source=newLibraryWithSource:options:error:," ++
    "new_function_with_name=newFunctionWithName:," ++
    "new_pso_with_fn=newComputePipelineStateWithFunction:error:,set_url=setUrl:," ++
    "new_binary_archive=newBinaryArchiveWithDescriptor:error:," ++
    "set_compute_function=setComputeFunction:,set_binary_archives=setBinaryArchives:," ++
    "new_pso_with_desc=newComputePipelineStateWithDescriptor:options:reflection:error:," ++
    "add_compute_pso_to_archive=addComputePipelineFunctionsWithDescriptor:error:," ++
    "serialize_to_url=serializeToURL:error:,max_threads_per_tg=maxTotalThreadsPerThreadgroup," ++
    "set_initial_capacity=setInitialCapacity:," ++
    "new_residency_set=newResidencySetWithDescriptor:error:," ++
    "request_residency=requestResidency,end_residency=endResidency," ++
    "add_residency_set=addResidencySet:,remove_residency_set=removeResidencySet:," ++
    "add_allocation=addAllocation:,remove_allocation=removeAllocation:," ++
    "new_buffer_with_len=newBufferWithLength:options:,contents=contents," ++
    "command_buffer=commandBuffer,compute_encoder=computeCommandEncoder," ++
    "blit_encoder=blitCommandEncoder,set_compute_pso=setComputePipelineState:," ++
    "set_bytes_at_idx=setBytes:length:atIndex:,set_buffer_offset_idx=setBuffer:offset:atIndex:," ++
    "dispatch_threads=dispatchThreads:threadsPerThreadgroup:," ++
    "dispatch_indirect=" ++
    "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:," ++
    "memory_barrier=memoryBarrierWithScope:,end_encoding=endEncoding," ++
    "fill_buffer=fillBuffer:range:value:,commit=commit,wait_until_completed=waitUntilCompleted," ++
    "status=status,error=error,localized_description=localizedDescription," ++
    "gpu_start_time=GPUStartTime,gpu_end_time=GPUEndTime";

const sel_count: usize = blk: {
    @setEvalBranchQuota(100_000);
    var n: usize = 1;
    for (sel_spec_text) |ch| n += @intFromBool(ch == ',');
    break :blk n;
};

const SelEntry = struct { field: [:0]const u8, objc_name: [:0]const u8 };

const sel_entries: [sel_count]SelEntry = blk: {
    @setEvalBranchQuota(100_000);
    var out: [sel_count]SelEntry = undefined;
    var it = std.mem.splitScalar(u8, sel_spec_text, ',');
    var idx: usize = 0;
    while (it.next()) |item| : (idx += 1) {
        const eq = std.mem.indexOfScalar(u8, item, '=').?;
        out[idx] = .{
            .field = item[0..eq] ++ "",
            .objc_name = item[eq + 1 ..] ++ "",
        };
    }
    break :blk out;
};

pub const Sels = struct {
    alloc: Sel,
    init: Sel,
    count: Sel,
    object_at_index: Sel,
    name: Sel,
    utf8_string: Sel,
    string_with_utf8: Sel,
    init_with_bytes_len_enc: Sel,
    array_with_object: Sel,
    file_url_with_path: Sel,
    responds_to_selector: Sel,
    supports_family: Sel,
    has_unified_memory: Sel,
    recommended_working_set: Sel,
    max_buffer_length: Sel,
    new_command_queue: Sel,
    set_language_version: Sel,
    new_library_with_source: Sel,
    new_function_with_name: Sel,
    new_pso_with_fn: Sel,
    set_url: Sel,
    new_binary_archive: Sel,
    set_compute_function: Sel,
    set_binary_archives: Sel,
    new_pso_with_desc: Sel,
    add_compute_pso_to_archive: Sel,
    serialize_to_url: Sel,
    max_threads_per_tg: Sel,
    set_initial_capacity: Sel,
    new_residency_set: Sel,
    request_residency: Sel,
    end_residency: Sel,
    add_residency_set: Sel,
    remove_residency_set: Sel,
    add_allocation: Sel,
    remove_allocation: Sel,
    new_buffer_with_len: Sel,
    contents: Sel,
    command_buffer: Sel,
    compute_encoder: Sel,
    blit_encoder: Sel,
    set_compute_pso: Sel,
    set_bytes_at_idx: Sel,
    set_buffer_offset_idx: Sel,
    dispatch_threads: Sel,
    dispatch_indirect: Sel,
    memory_barrier: Sel,
    end_encoding: Sel,
    fill_buffer: Sel,
    commit: Sel,
    wait_until_completed: Sel,
    status: Sel,
    @"error": Sel,
    localized_description: Sel,
    gpu_start_time: Sel,
    gpu_end_time: Sel,
};

pub const Runtime = struct {
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Cls,
    sel_reg: *const fn ([*:0]const u8) callconv(.c) Sel,
    msg_send: *const anyopaque,
    msg_send_fpret: *const anyopaque,
    retain_fn: *const fn (?Id) callconv(.c) ?Id,
    release_fn: *const fn (?Id) callconv(.c) void,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    copy_all_devices: ?*const fn () callconv(.c) ?Id,
    create_sys_default_dev: ?*const fn () callconv(.c) ?Id,
    cls_nsstring: Cls,
    cls_nsarray: Cls,
    cls_nsurl: Cls,
    cls_compile_opts: Cls,
    cls_bin_arch_desc: Cls,
    cls_pso_desc: Cls,
    cls_residency_desc: ?Cls,
    sel: Sels,

    pub fn retain(self: *const Runtime, obj: Id) Id {
        const res = self.retain_fn(obj);
        assert(res != null);
        return res.?;
    }

    pub fn release(self: *const Runtime, obj: ?Id) void {
        if (obj) |o| self.release_fn(o);
    }

    pub fn msg(self: *const Runtime, Ret: type, obj: Id, s: Sel, args: anytype) Ret {
        const types = @typeInfo(@TypeOf(args)).@"struct".field_types;
        const ptr = if (comptime Ret == f64 and builtin.cpu.arch == .x86_64)
            self.msg_send_fpret
        else
            self.msg_send;
        return switch (comptime types.len) {
            0 => @as(*const fn (Id, Sel) callconv(.c) Ret, @ptrCast(@alignCast(ptr)))(obj, s),
            1 => @as(*const fn (Id, Sel, types[0]) callconv(.c) Ret, @ptrCast(@alignCast(ptr)))(
                obj,
                s,
                args[0],
            ),
            2 => @as(
                *const fn (Id, Sel, types[0], types[1]) callconv(.c) Ret,
                @ptrCast(@alignCast(ptr)),
            )(obj, s, args[0], args[1]),
            3 => @as(
                *const fn (Id, Sel, types[0], types[1], types[2]) callconv(.c) Ret,
                @ptrCast(@alignCast(ptr)),
            )(obj, s, args[0], args[1], args[2]),
            4 => @as(
                *const fn (Id, Sel, types[0], types[1], types[2], types[3]) callconv(.c) Ret,
                @ptrCast(@alignCast(ptr)),
            )(obj, s, args[0], args[1], args[2], args[3]),
            else => @compileError("unsupported objc_msgSend arity"),
        };
    }

    pub fn alloc_init(self: *const Runtime, cls: Cls) ?Id {
        const raw = self.msg(?Id, cls, self.sel.alloc, .{}) orelse return null;
        return self.msg(?Id, raw, self.sel.init, .{});
    }

    pub fn nsstring_cstr(self: *const Runtime, s: [*:0]const u8) ?Id {
        assert(std.mem.span(s).len < std.math.maxInt(u32));
        return self.msg(?Id, self.cls_nsstring, self.sel.string_with_utf8, .{s});
    }

    pub fn nsstring_bytes_owned(self: *const Runtime, bytes: [*]const u8, len: usize) ?Id {
        assert(len > 0);
        assert(len < std.math.maxInt(u32));
        const raw = self.msg(?Id, self.cls_nsstring, self.sel.alloc, .{}) orelse return null;
        return self.msg(?Id, raw, self.sel.init_with_bytes_len_enc, .{
            @as(*const anyopaque, @ptrCast(bytes)),
            len,
            utf8_encoding,
        });
    }

    pub fn nsstring_utf8(self: *const Runtime, ns: Id) ?[]const u8 {
        const p = self.msg(?[*:0]const u8, ns, self.sel.utf8_string, .{}) orelse return null;
        const s = std.mem.span(p);
        assert(s.len < std.math.maxInt(u32));
        return s;
    }

    pub fn responds(self: *const Runtime, obj: Id, s: Sel) bool {
        return self.msg(u8, obj, self.sel.responds_to_selector, .{s}) != 0;
    }

    pub fn copy_err_msg(
        self: *const Runtime,
        dst: [*]u8,
        cap: usize,
        err_obj: ?Id,
        fallback: []const u8,
    ) void {
        assert(fallback.len > 0);
        if (cap == 0) return;
        const text: []const u8 = blk: {
            if (err_obj) |e| {
                if (self.msg(?Id, e, self.sel.localized_description, .{})) |desc| {
                    if (self.nsstring_utf8(desc)) |u| break :blk u;
                }
            }
            break :blk fallback;
        };
        const n = @min(text.len, cap - 1);
        @memcpy(dst[0..n], text[0..n]);
        dst[n] = 0;
        assert(dst[n] == 0);
    }
};

fn register_sels(sel_reg: *const fn ([*:0]const u8) callconv(.c) Sel) Sels {
    var s: Sels = undefined;
    inline for (sel_entries) |entry| {
        @field(s, entry.field) = sel_reg(entry.objc_name);
    }
    return s;
}

fn lookup_rt_from_libs(objc_lib: *std.DynLib, metal_lib: *std.DynLib) ?Runtime {
    assert(builtin.target.os.tag == .macos);
    const get_class = objc_lib.lookup(
        *const fn ([*:0]const u8) callconv(.c) ?Cls,
        "objc_getClass",
    ) orelse return null;
    const sel_reg = objc_lib.lookup(
        *const fn ([*:0]const u8) callconv(.c) Sel,
        "sel_registerName",
    ) orelse return null;
    const msg_send = objc_lib.lookup(*const anyopaque, "objc_msgSend") orelse return null;
    const msg_fpret = if (comptime builtin.cpu.arch == .x86_64)
        objc_lib.lookup(*const anyopaque, "objc_msgSend_fpret") orelse msg_send
    else
        msg_send;
    const retain_fn = objc_lib.lookup(*const fn (?Id) callconv(.c) ?Id, "objc_retain") orelse
        return null;
    const release_fn = objc_lib.lookup(*const fn (?Id) callconv(.c) void, "objc_release") orelse
        return null;
    const pool_push = objc_lib.lookup(
        *const fn () callconv(.c) ?*anyopaque,
        "objc_autoreleasePoolPush",
    ) orelse return null;
    const pool_pop = objc_lib.lookup(
        *const fn (?*anyopaque) callconv(.c) void,
        "objc_autoreleasePoolPop",
    ) orelse return null;
    const cls_nsstring = get_class("NSString") orelse return null;
    const cls_nsarray = get_class("NSArray") orelse return null;
    const cls_nsurl = get_class("NSURL") orelse return null;
    const cls_compile_opts = get_class("MTLCompileOptions") orelse return null;
    const cls_bin_arch_desc = get_class("MTLBinaryArchiveDescriptor") orelse return null;
    const cls_pso_desc = get_class("MTLComputePipelineDescriptor") orelse return null;
    return .{
        .get_class = get_class,
        .sel_reg = sel_reg,
        .msg_send = msg_send,
        .msg_send_fpret = msg_fpret,
        .retain_fn = retain_fn,
        .release_fn = release_fn,
        .pool_push = pool_push,
        .pool_pop = pool_pop,
        .copy_all_devices = metal_lib.lookup(*const fn () callconv(.c) ?Id, "MTLCopyAllDevices"),
        .create_sys_default_dev = metal_lib.lookup(
            *const fn () callconv(.c) ?Id,
            "MTLCreateSystemDefaultDevice",
        ),
        .cls_nsstring = cls_nsstring,
        .cls_nsarray = cls_nsarray,
        .cls_nsurl = cls_nsurl,
        .cls_compile_opts = cls_compile_opts,
        .cls_bin_arch_desc = cls_bin_arch_desc,
        .cls_pso_desc = cls_pso_desc,
        .cls_residency_desc = get_class("MTLResidencySetDescriptor"),
        .sel = register_sels(sel_reg),
    };
}

fn open_dylib(path: []const u8) ?std.DynLib {
    assert(path.len > 0);
    assert(path[0] == '/');
    return if (std.DynLib.open(path)) |lib| lib else |_| null;
}

var g_rt_cell: OnceCell(?Runtime) = .{};

fn init_runtime(_: void) ?Runtime {
    assert(builtin.target.os.tag == .macos);
    assert(builtin.target.cpu.arch != .wasm32);
    var objc_lib = open_dylib("/usr/lib/libobjc.A.dylib") orelse return null;
    var found_lib = open_dylib(
        "/System/Library/Frameworks/Foundation.framework/Foundation",
    ) orelse {
        objc_lib.close();
        return null;
    };
    var metal_lib = open_dylib("/System/Library/Frameworks/Metal.framework/Metal") orelse {
        found_lib.close();
        objc_lib.close();
        return null;
    };
    return lookup_rt_from_libs(&objc_lib, &metal_lib);
}

pub fn runtime() ?*const Runtime {
    assert(builtin.target.os.tag == .macos);
    assert(builtin.target.cpu.arch != .wasm32);
    _ = g_rt_cell.get_or_init({}, init_runtime);
    return if (g_rt_cell.value != null) &g_rt_cell.value.? else null;
}
