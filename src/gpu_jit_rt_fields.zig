//! Packed field readers/writers shared by the JIT runtime (exact parity with `gpu_sim.zig`).

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const GpuProgram = gpu_ir.GpuProgram;

// =========================================================================
// Internal Field Helpers (Exact Parity with gpu_sim.zig)
// =========================================================================

pub fn as_int(v: u64) ?i32 {
    const s: i64 = @bitCast(v);
    if (s < std.math.minInt(i32) or s > std.math.maxInt(i32)) return null;
    return @intCast(s);
}

fn field_ok(prog: *const GpuProgram, f: ir.Field) bool {
    assert(prog.total_bits <= 511);
    assert(f.width <= 64);
    return @as(u32, f.offset) + f.width <= prog.total_bits;
}

pub fn get_bits(src: [*]const u64, off: u16, wd: u8) u64 {
    if (wd == 0) return 0;
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    var r = src[ln] >> sh;
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        r |= src[ln + 1] << rem;
    }
    return r & ir.mask64(wd);
}

fn check_assigned(oa: [*]const u64, off: u16, wd: u8) bool {
    if (wd == 0) return true;
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(wd);
    const lo = m << sh;
    if ((oa[ln] & lo) != lo) return false;
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        const hi = m >> rem;
        if ((oa[ln + 1] & hi) != hi) return false;
    }
    return true;
}

pub fn get_raw_checked(
    prog: *const GpuProgram,
    src: [*]const u64,
    oa: ?[*]const u64,
    f: ir.Field,
) ?u64 {
    if (!field_ok(prog, f)) return null;
    if (oa) |a| if (!check_assigned(a, f.offset, f.width)) return null;
    const raw = get_bits(src, f.offset, f.width);
    if (raw > f.max_code) return null;
    return raw;
}

pub fn read_field_rt(
    prog: *const GpuProgram,
    src: [*]const u64,
    oa: ?[*]const u64,
    f: ir.Field,
) ?u64 {
    const raw = get_raw_checked(prog, src, oa, f) orelse return null;
    const base = f.int_base orelse return raw;
    if (raw > std.math.maxInt(u32)) return null;
    const x = @as(i64, base) + @as(i64, @intCast(raw));
    const x32 = std.math.cast(i32, x) orelse return null;
    return ir.int_value(x32);
}

pub fn encode_field(f: ir.Field, v: u64) ?u64 {
    assert(f.width <= 64);
    const raw: u64 = if (f.int_base) |base| blk: {
        const iv = as_int(v) orelse return null;
        const d = @as(i64, iv) - @as(i64, base);
        if (d < 0) return null;
        break :blk @intCast(d);
    } else v;
    if (raw > f.max_code or raw > ir.mask64(f.width)) return null;
    assert(raw <= ir.mask64(f.width));
    return raw;
}

pub fn write_raw_field(
    prog: *const GpuProgram,
    os: *[8]u64,
    oa: *[8]u64,
    f: ir.Field,
    raw: u64,
    patch: bool,
) bool {
    if (!field_ok(prog, f)) return false;
    if (f.width == 0) return true;
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    const lo_m = m << sh;
    const lo_v = raw << sh;
    if ((lo_m & ~prog.state_mask[ln]) != 0) return false;
    const ov0 = oa[ln] & lo_m;
    if (patch) {
        if (ov0 != lo_m) return false;
    } else if ((ov0 & lo_v) != (ov0 & os[ln])) {
        return false;
    }
    const cross = @as(u32, sh) + f.width > 64;
    var hi_m: u64 = 0;
    var hi_v: u64 = 0;
    if (cross) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        hi_m = m >> rem;
        hi_v = raw >> rem;
        if ((hi_m & ~prog.state_mask[ln + 1]) != 0) return false;
        const ov1 = oa[ln + 1] & hi_m;
        if (patch) {
            if (ov1 != hi_m) return false;
        } else if ((ov1 & hi_v) != (ov1 & os[ln + 1])) {
            return false;
        }
    }
    os[ln] = (os[ln] & ~lo_m) | (lo_v & lo_m);
    oa[ln] |= lo_m;
    if (cross) {
        os[ln + 1] = (os[ln + 1] & ~hi_m) | (hi_v & hi_m);
        oa[ln + 1] |= hi_m;
    }
    assert(ln < 8);
    return true;
}

pub fn seq_elem_field(seq: ir.Sequence, idx: u32) ?ir.Field {
    assert(seq.first.width <= 64);
    if (idx >= seq.capacity) return null;
    const stride: u32 = if (seq.stride == 0) seq.first.width else seq.stride;
    const off = @as(u64, seq.first.offset) + @as(u64, idx) * stride;
    var f = seq.first;
    f.offset = std.math.cast(u16, off) orelse return null;
    assert(idx < seq.capacity);
    return f;
}

pub fn set_mask_bits(mask: *[8]u64, off: u16, width: u8) void {
    assert(width > 0);
    assert(width <= 64);
    assert(@as(u32, off) + width <= 512);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(width);
    mask[ln] |= m << sh;
    if (@as(u32, sh) + width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        mask[ln + 1] |= m >> rem;
    }
}

pub fn fcn_field_rt(prog: *const GpuProgram, layout: u32, key_v: u64) ?ir.Field {
    assert(prog.total_bits <= 511);
    if (layout >= prog.functions.len) return null;
    const fcn = prog.functions[layout];
    var idx: u32 = 0;
    if (fcn.keys) |kr| {
        var found = false;
        for (prog.values[kr.start..][0..kr.len], 0..) |kv, i| {
            if (kv == key_v) {
                idx = @intCast(i);
                found = true;
                break;
            }
        }
        if (!found) return null;
    } else {
        const ki = as_int(key_v) orelse return null;
        const d = @as(i64, ki) - @as(i64, fcn.key_base);
        if (d < 0 or d >= fcn.count) return null;
        idx = @intCast(d);
    }
    const stride: u32 = if (fcn.stride == 0) fcn.first.width else fcn.stride;
    const off = @as(u64, fcn.first.offset) + @as(u64, idx) * stride;
    var f = fcn.first;
    f.offset = std.math.cast(u16, off) orelse return null;
    assert(idx < fcn.count);
    return f;
}
