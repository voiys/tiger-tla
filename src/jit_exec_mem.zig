//! Executable-memory mapping and instruction-cache maintenance shared by all native JIT backends
//! (`jit_a64`, `jit_x64`, `gpu_jit_a64`, `gpu_jit_x64`).
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;

pub const page_size: usize = std.heap.page_size_min;
pub const ExecMem = struct { ptr: [*]align(page_size) u8, len: usize };

// macOS Apple Silicon W^X / icache APIs (always available via libSystem on darwin).
const darwin_jit = if (builtin.target.os.tag == .macos) struct {
    extern "c" fn pthread_jit_write_protect_np(enabled: c_int) void;
    extern "c" fn sys_icache_invalidate(start: *anyopaque, len: usize) void;
} else struct {};

/// Maps `bytes` read+execute on Linux via `mmap(RW)` + `mprotect(RX)` (null on failure).
pub fn map_linux_exec(bytes: []const u8) ?ExecMem {
    assert(bytes.len > 0);
    const page = std.heap.pageSize();
    assert(page >= page_size);
    const map_len = std.mem.alignForward(usize, bytes.len, page);
    const raw = std.os.linux.mmap(
        null,
        map_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (std.os.linux.errno(raw) != .SUCCESS) return null;
    const ptr: [*]align(page_size) u8 = @ptrFromInt(raw);
    @memcpy(ptr[0..bytes.len], bytes);
    const mp = std.os.linux.mprotect(ptr, map_len, .{ .READ = true, .EXEC = true });
    if (std.os.linux.errno(mp) != .SUCCESS) {
        _ = std.os.linux.munmap(ptr, map_len);
        return null;
    }
    return .{ .ptr = ptr, .len = map_len };
}

pub fn free_linux_exec_mem(ptr: [*]align(page_size) u8, len: usize) void {
    assert(len > 0);
    assert(len % page_size == 0);
    assert(@intFromPtr(ptr) % page_size == 0);
    _ = std.os.linux.munmap(ptr, len);
}

pub fn alloc_exec_mem(bytes: []const u8) ?ExecMem {
    assert(bytes.len > 0);
    assert(page_size >= 4096);
    if (comptime builtin.target.os.tag == .macos and builtin.target.cpu.arch == .aarch64) {
        const map_len = std.mem.alignForward(usize, bytes.len, std.heap.pageSize());
        const raw = std.c.mmap(
            null,
            map_len,
            .{ .READ = true, .WRITE = true, .EXEC = true },
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .JIT = true },
            -1,
            0,
        );
        if (raw == std.c.MAP_FAILED) return null;
        const ptr: [*]align(page_size) u8 = @ptrCast(@alignCast(raw));
        {
            darwin_jit.pthread_jit_write_protect_np(0);
            defer darwin_jit.pthread_jit_write_protect_np(1);
            @memcpy(ptr[0..bytes.len], bytes);
        }
        darwin_jit.sys_icache_invalidate(@ptrCast(ptr), bytes.len);
        return .{ .ptr = ptr, .len = map_len };
    } else if (comptime builtin.target.os.tag == .linux and builtin.target.cpu.arch == .aarch64) {
        const mem = map_linux_exec(bytes) orelse return null;
        flush_icache_linux_a64(@intFromPtr(mem.ptr), @intFromPtr(mem.ptr) + bytes.len);
        return mem;
    }
    return null;
}

pub fn free_a64_exec_mem(ptr: [*]align(page_size) u8, len: usize) void {
    assert(len > 0);
    assert(len % page_size == 0);
    assert(@intFromPtr(ptr) % page_size == 0);
    if (comptime builtin.target.os.tag == .macos) {
        _ = std.c.munmap(@ptrCast(ptr), len);
    } else if (comptime builtin.target.os.tag == .linux) {
        _ = std.os.linux.munmap(ptr, len);
    }
}

fn flush_icache_linux_a64(start: usize, end: usize) void {
    assert(start < end);
    assert(builtin.target.cpu.arch == .aarch64);
    if (comptime builtin.target.cpu.arch == .aarch64) {
        const ctr = asm volatile ("mrs %[c], ctr_el0"
            : [c] "=r" (-> u64),
        );
        const dline: usize = @as(usize, 4) << @intCast((ctr >> 16) & 0xF);
        const iline: usize = @as(usize, 4) << @intCast(ctr & 0xF);
        var addr = start & ~(dline - 1);
        while (addr < end) : (addr += dline) {
            asm volatile ("dc cvau, %[a]"
                :
                : [a] "r" (addr),
                : .{ .memory = true });
        }
        asm volatile ("dsb ish" ::: .{ .memory = true });
        addr = start & ~(iline - 1);
        while (addr < end) : (addr += iline) {
            asm volatile ("ic ivau, %[a]"
                :
                : [a] "r" (addr),
                : .{ .memory = true });
        }
        asm volatile ("dsb ish\nisb" ::: .{ .memory = true });
    }
}
