//! Word-type, banner, preamble, and word-op template emission for the MSL/CUDA emitter.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const Allocator = std.mem.Allocator;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;

const src_core = @import("gpu_msl_src_core.zig");
const src_helpers = @import("gpu_msl_src_helpers.zig");

const Emitter = @import("gpu_msl_emitter.zig").Emitter;
const k_preamble_common = src_core.k_preamble_common;
const k_wide_field_ops = src_helpers.k_wide_field_ops;
const simd_alloc_fmt = src_helpers.simd_alloc_fmt;

pub fn emit_word_lit(self: *Emitter, val: WordVal) Allocator.Error!void {
    const kind = self.prog.word_kind;
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    assert(self.buf.items.len <= self.buf.capacity);
    switch (kind) {
        .w32 => try self.fmt("0x{x:0>8}u", .{@as(u32, @truncate(val[0]))}),
        .w64 => try self.fmt("0x{x:0>16}ULL", .{val[0]}),
        .w128 => try self.fmt("StateWord{{{{0x{x:0>16}ULL, 0x{x:0>16}ULL}}}}", .{
            val[0], val[1],
        }),
        .w256 => try self.fmt(
            "StateWord{{{{0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL}}}}",
            .{ val[0], val[1], val[2], val[3] },
        ),
        .w512 => try self.fmt(
            "StateWord{{{{0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL," ++
                " 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL, 0x{x:0>16}ULL}}}}",
            .{ val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7] },
        ),
    }
}

pub fn emit_banner(self: *Emitter) Allocator.Error!void {
    const p = self.prog;
    assert(p.spec_name.len > 0);
    assert(p.vars.len > 0);
    try self.fmt(
        "// =========================================================================\n" ++
            "// tiger-tla (ttla) Generated GPU Bit-Packed BFS Compute Kernel\n" ++
            "// Target:   {s}\n" ++
            "// Module:   {s}\n" ++
            "// WordKind: {s} ({d} active bits / {d}-bit word, hash={s}, visited={s})\n" ++
            "// Rules:    bit={d}, delta={d}, actions={d}, invariants={d}, init={d}\n" ++
            "// State Layout:\n",
        .{
            self.target.label(),
            p.spec_name,
            @tagName(p.word_kind),
            p.total_bits,
            gpu_ir.kind_bits(p.word_kind),
            @tagName(p.hash_layout.strategy),
            @tagName(self.visited_mode),
            p.bit_rules.len,
            p.delta_rules.len,
            p.actions.len,
            p.invariants.len,
            p.init_states.len,
        },
    );
    for (p.vars) |v| {
        try self.fmt("//   {s}: bits [{d}..{d}) (width={d})\n", .{
            v.name, v.offset, v.offset + v.width, v.width,
        });
    }
    assert(self.buf.items.len > 0);
    try self.str(
        "// =========================================================================\n\n",
    );
}

pub fn emit_preamble(self: *Emitter) Allocator.Error!void {
    assert(@backingInt(self.target) <= 1);
    assert(self.prog.total_bits < gpu_ir.kind_bits(self.prog.word_kind));
    if (self.target == .msl) {
        try self.str("#include <metal_stdlib>\nusing namespace metal;\n\n");
    } else {
        try self.str(
            "#if !defined(__HIPCC_RTC__) && !defined(__CUDACC_RTC__)\n" ++
                "#include <stdint.h>\n#include <stddef.h>\n" ++
                "#else\n" ++
                "typedef unsigned char uint8_t;\n" ++
                "typedef unsigned short uint16_t;\n" ++
                "typedef unsigned int uint32_t;\n" ++
                "typedef unsigned long long uint64_t;\n" ++
                "typedef signed int int32_t;\n" ++
                "typedef signed long long int64_t;\n" ++
                "#endif\n\n",
        );
    }
    const base_stage_cap: u32 = switch (self.prog.word_kind) {
        .w32 => 2048,
        .w64 => 1024,
        .w128 => 512,
        .w256 => 256,
        .w512 => 128,
    };
    const stage_cap: u32 = if (self.trace_parents) base_stage_cap / 2 else base_stage_cap;
    try self.str(k_preamble_common);
    try self.fmt("#define TTLA_TG_STAGE_CAP {d}u\n\n", .{stage_cap});
}

pub fn emit_word_type_and_ops(self: *Emitter) Allocator.Error!void {
    const kind = self.prog.word_kind;
    const fq = self.fn_qual();
    assert(@backingInt(kind) <= @backingInt(WordKind.w512));
    assert(fq.len > 0);
    const pop_expr = if (self.target == .msl) "(u32)popcount(v)" else "(u32)__popcll(v)";
    const ctz_expr = if (self.target == .msl)
        "(u32)ctz(v)"
    else
        "(u32)__ffsll((long long)v) - 1u";
    try self.fmt(
        "{s} u64 mask64(u32 w) {{ return (w >= 64u) ? ~0ULL : ((1ULL << w) - 1ULL); }}\n" ++
            "{s} u32 popcnt64(u64 v) {{ return {s}; }}\n" ++
            "{s} u32 ctz64(u64 v) {{ return {s}; }}\n" ++
            "{s} u64 mix64(u64 v) {{\n" ++
            "    u64 lo = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;\n" ++
            "    u64 hi = (lo ^ (lo >> 27)) * 0x94d049bb133111ebULL;\n" ++
            "    return hi ^ (hi >> 31);\n" ++
            "}}\n\n",
        .{ fq, fq, pop_expr, fq, ctz_expr, fq },
    );
    if (self.target == .msl) {
        try self.emit_msl_simd_helpers();
    }
    if (kind == .w32 or kind == .w64) {
        try self.emit_scalar_word_ops(kind);
    } else {
        try self.emit_wide_word_ops(kind);
    }
}

pub fn emit_msl_simd_helpers(self: *Emitter) Allocator.Error!void {
    const fq = self.fn_qual();
    assert(self.target == .msl);
    assert(fq.len > 0);
    const spaces = [_][2][]const u8{ .{ "dev", "device" }, .{ "tg", "threadgroup" } };
    inline for (spaces) |space| {
        try self.fmt(simd_alloc_fmt, .{ fq, space[0], space[1] });
    }
}

pub fn emit_scalar_word_ops(self: *Emitter, kind: WordKind) Allocator.Error!void {
    assert(kind == .w32 or kind == .w64);
    const fq = self.fn_qual();
    assert(fq.len > 0);
    const ty = if (kind == .w32) "u32" else "u64";
    const empty_lit = if (kind == .w32) "0xFFFFFFFFu" else "0xFFFFFFFFFFFFFFFFULL";
    try self.fmt(
        "typedef {s} StateWord;\n\n" ++
            "{s} StateWord word_zero() {{ return (StateWord)0; }}\n" ++
            "{s} StateWord word_empty() {{ return {s}; }}\n" ++
            "{s} bool word_eql(StateWord a, StateWord b) {{ return a == b; }}\n" ++
            "{s} bool word_lt(StateWord a, StateWord b) {{ return a < b; }}\n" ++
            "{s} StateWord word_and(StateWord a, StateWord b) {{ return a & b; }}\n" ++
            "{s} StateWord word_or(StateWord a, StateWord b) {{ return a | b; }}\n" ++
            "{s} StateWord word_not(StateWord a) {{ return ~a; }}\n" ++
            "{s} u64 get_field(StateWord v, u32 off, u32 w) {{\n" ++
            "    return (w == 0u) ? 0ULL : (((u64)v >> off) & mask64(w));\n" ++
            "}}\n" ++
            "{s} StateWord set_field(StateWord v, u32 off, u32 w, u64 raw) {{\n" ++
            "    if (w == 0u) return v;\n" ++
            "    StateWord m = (StateWord)mask64(w) << off;\n" ++
            "    return (v & ~m) | (((StateWord)raw << off) & m);\n" ++
            "}}\n" ++
            "{s} bool test_bit(StateWord v, u32 b) {{\n" ++
            "    return (((u64)v >> b) & 1ULL) != 0ULL;\n" ++
            "}}\n" ++
            "{s} StateWord set_bit(StateWord v, u32 b) {{\n" ++
            "    return v | ((StateWord)1 << b);\n" ++
            "}}\n" ++
            "{s} StateWord clear_bit(StateWord v, u32 b) {{\n" ++
            "    return v & ~((StateWord)1 << b);\n" ++
            "}}\n" ++
            "{s} u32 word_popcount(StateWord v, StateWord m) {{\n" ++
            "    return popcnt64((u64)(v & m));\n" ++
            "}}\n" ++
            "{s} u64 mix_word(StateWord v) {{ return mix64((u64)v); }}\n" ++
            "{s} u32 hash_word(StateWord v) {{\n" ++
            "    u64 m = mix_word(v); return (u32)(m ^ (m >> 32));\n" ++
            "}}\n\n",
        .{ ty, fq, fq, empty_lit, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq, fq },
    );
}

pub fn emit_wide_word_ops(self: *Emitter, kind: WordKind) Allocator.Error!void {
    const lanes = gpu_ir.kind_lanes(kind);
    assert(lanes == 2 or lanes == 4 or lanes == 8);
    const fq = self.fn_qual();
    assert(fq.len > 0);
    try self.fmt(
        "struct StateWord {{ u64 w[{d}]; }};\n\n" ++
            "{s} StateWord word_zero() {{\n" ++
            "    StateWord r; for (u32 i = 0u; i < {d}u; ++i) r.w[i] = 0ULL; return r;\n" ++
            "}}\n" ++
            "{s} StateWord word_empty() {{\n" ++
            "    StateWord r; for (u32 i = 0u; i < {d}u; ++i) r.w[i] = ~0ULL; return r;\n" ++
            "}}\n" ++
            "{s} bool word_eql(StateWord a, StateWord b) {{\n" ++
            "    for (u32 i = 0u; i < {d}u; ++i) if (a.w[i] != b.w[i]) return false;\n" ++
            "    return true;\n" ++
            "}}\n" ++
            "{s} bool word_lt(StateWord a, StateWord b) {{\n" ++
            "    for (int i = {d} - 1; i >= 0; --i)\n" ++
            "        if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];\n" ++
            "    return false;\n" ++
            "}}\n" ++
            "{s} StateWord word_and(StateWord a, StateWord b) {{\n" ++
            "    StateWord r;\n" ++
            "    for (u32 i = 0u; i < {d}u; ++i) r.w[i] = a.w[i] & b.w[i];\n" ++
            "    return r;\n" ++
            "}}\n" ++
            "{s} StateWord word_or(StateWord a, StateWord b) {{\n" ++
            "    StateWord r;\n" ++
            "    for (u32 i = 0u; i < {d}u; ++i) r.w[i] = a.w[i] | b.w[i];\n" ++
            "    return r;\n" ++
            "}}\n" ++
            "{s} StateWord word_not(StateWord a) {{\n" ++
            "    StateWord r; for (u32 i = 0u; i < {d}u; ++i) r.w[i] = ~a.w[i]; return r;\n" ++
            "}}\n",
        .{ lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes, fq, lanes },
    );
    try self.emit_wide_field_ops(lanes);
}

/// Emits a template substituting `@FQ@` (fn qualifier), `@TR@` (thread addr space),
/// and `@L@` (wide StateWord lane count when non-zero).
pub fn emit_tpl(self: *Emitter, tpl: []const u8, lanes: u8) Allocator.Error!void {
    const fq = self.fn_qual();
    const tr = self.thr_ref();
    assert(fq.len > 0);
    assert(lanes == 0 or lanes == 2 or lanes == 4 or lanes == 8);
    var i: usize = 0;
    var seg_start: usize = 0;
    while (i < tpl.len) {
        if (tpl[i] != '@') {
            i += 1;
            continue;
        }
        if (std.mem.startsWith(u8, tpl[i..], "@FQ@")) {
            try self.str(tpl[seg_start..i]);
            try self.str(fq);
            i += 4;
            seg_start = i;
        } else if (std.mem.startsWith(u8, tpl[i..], "@TR@")) {
            try self.str(tpl[seg_start..i]);
            try self.str(tr);
            i += 4;
            seg_start = i;
        } else if (std.mem.startsWith(u8, tpl[i..], "@L@")) {
            assert(lanes > 0);
            try self.str(tpl[seg_start..i]);
            try self.fmt("{d}", .{lanes});
            i += 3;
            seg_start = i;
        } else {
            i += 1;
        }
    }
    try self.str(tpl[seg_start..]);
}

pub fn emit_tpl_table(
    self: *Emitter,
    entries: []const []const u8,
    lanes: u8,
) Allocator.Error!void {
    assert(entries.len > 0);
    assert(lanes == 0 or lanes == 2 or lanes == 4 or lanes == 8);
    for (entries) |entry| try self.emit_tpl(entry, lanes);
}

pub fn emit_wide_field_ops(self: *Emitter, lanes: u8) Allocator.Error!void {
    assert(lanes == 2 or lanes == 4 or lanes == 8);
    assert(self.buf.items.len > 0);
    try self.emit_tpl_table(&k_wide_field_ops, lanes);
}
